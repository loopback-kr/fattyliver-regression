import generative.networks.nets.diffusion_model_unet as diff_unet
from collections.abc import Sequence
import torch, torch.nn as nn, torch.nn.functional as F
from monai.networks.layers.factories import Pool
from monai.utils import ensure_tuple_rep
# from captum.attr import IntegratedGradients


class DownsampleAniso(diff_unet.Downsample):
    """Anisotropic downsampling layer for diffusion models."""
    
    def __init__(
        self, spatial_dims: int, num_channels: int, use_conv: bool, iso_conv_down: bool, out_channels: int | None = None, padding: int = 1
    ) -> None:
        super().__init__(spatial_dims=spatial_dims, num_channels=num_channels, use_conv=use_conv, out_channels=out_channels, padding=padding)
        self.num_channels = num_channels
        self.out_channels = out_channels or num_channels
        self.use_conv = use_conv
        self.iso_conv_down = iso_conv_down
        
        if use_conv:
            self.op = diff_unet.Convolution(
                spatial_dims=spatial_dims,
                in_channels=self.num_channels,
                out_channels=self.out_channels,
                strides=2 if self.iso_conv_down else (2, 2, 1),
                kernel_size=3,
                padding=padding,
                conv_only=True,
            )
        else:
            if self.num_channels != self.out_channels:
                raise ValueError("num_channels and out_channels must be equal when use_conv=False")
            self.op = Pool[Pool.AVG, spatial_dims](kernel_size=2, stride=2 if self.iso_conv_down else (2, 2, 1))

class UpsampleAniso(diff_unet.Upsample):
    """Anisotropic upsampling layer for diffusion models."""

    def __init__(
        self, spatial_dims: int, num_channels: int, use_conv: bool, iso_conv_up: bool, out_channels: int | None = None, padding: int = 1
    ) -> None:
        super().__init__(spatial_dims=spatial_dims, num_channels=num_channels, use_conv=use_conv, out_channels=out_channels, padding=padding)
        self.iso_conv_up = iso_conv_up
        
    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        del emb
        if x.shape[1] != self.num_channels:
            raise ValueError("Input channels should be equal to num_channels")

        # Cast to float32 to as 'upsample_nearest2d_out_frame' op does not support bfloat16
        # https://github.com/pytorch/pytorch/issues/86679
        dtype = x.dtype
        if dtype == torch.bfloat16:
            x = x.to(torch.float32)

        x = F.interpolate(x, scale_factor=2.0 if self.iso_conv_up else (2, 2, 1), mode="nearest")

        # If the input is bfloat16, we cast back to bfloat16
        if dtype == torch.bfloat16:
            x = x.to(dtype)

        if self.use_conv:
            x = self.conv(x)
        return x

class ResnetBlockAniso(diff_unet.ResnetBlock):
    """Anisotropic ResNet block for diffusion models."""
    
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        temb_channels: int,
        out_channels: int | None = None,
        up: bool = False,
        down: bool = False,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            temb_channels=temb_channels,
            out_channels=out_channels,
            up=up,
            down=down,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )
        self.spatial_dims = spatial_dims
        self.channels = in_channels
        self.emb_channels = temb_channels
        self.out_channels = out_channels or in_channels
        self.up = up
        self.down = down

        self.norm1 = nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=norm_eps, affine=True)
        self.nonlinearity = nn.SiLU()
        self.conv1 = diff_unet.Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=self.out_channels,
            strides=1,
            kernel_size=3,
            padding=1,
            conv_only=True,
        )

        self.upsample = self.downsample = None
        if self.up:
            self.upsample = UpsampleAniso(spatial_dims, in_channels, use_conv=False) # TODO: 이건 aniso bool이 있어야 실행되는데....
        elif down:
            self.downsample = DownsampleAniso(spatial_dims, in_channels, use_conv=False) # TODO: 이건 aniso bool이 있어야 실행되는데....

        if self.emb_channels is not None:
            self.time_emb_proj = nn.Linear(temb_channels, self.out_channels * 2)

        self.norm2 = nn.GroupNorm(num_groups=norm_num_groups, num_channels=self.out_channels, eps=norm_eps, affine=True)
        self.conv2 = diff_unet.zero_module(
            diff_unet.Convolution(
                spatial_dims=spatial_dims,
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                strides=1,
                kernel_size=3,
                padding=1,
                conv_only=True,
            )
        )

        if self.out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = diff_unet.Convolution(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=self.out_channels,
                strides=1,
                kernel_size=1,
                padding=0,
                conv_only=True,
            )

        self.drop_out = nn.Dropout(p=0.1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = x
        h = self.norm1(h)
        h = self.nonlinearity(h)

        if self.upsample is not None:
            if h.shape[0] >= 64:
                x = x.contiguous()
                h = h.contiguous()
            x = self.upsample(x)
            h = self.upsample(h)
        elif self.downsample is not None:
            x = self.downsample(x)
            h = self.downsample(h)
        
        h = self.conv1(h)
        
        #GN
        h = self.norm2(h)
        # print(f'for conditioning h.shape : {h.shape}')

        #SiLU
        h = self.nonlinearity(h)
        if h.shape[2] <= 64:
            h = self.drop_out(h)
            
        #Conv3*3
        h = self.conv2(h)

        return self.skip_connection(x) + h

class DownBlockAniso(diff_unet.DownBlock):
    """Anisotropic downsampling block for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_down: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_downsample: bool = True,
        resblock_updown: bool = False,
        downsample_padding: int = 1,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )
        self.resblock_updown = resblock_updown

        resnets = []

        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )

        self.resnets = nn.ModuleList(resnets)

        if add_downsample:
            if resblock_updown:
                self.downsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True,
                )
            else:
                self.downsampler = DownsampleAniso(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding,
                    iso_conv_down=iso_conv_down
                )
        else:
            self.downsampler = None

class AttnDownBlockAniso(diff_unet.AttnDownBlock):
    """Anisotropic downsampling block with attention for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_down: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_downsample: bool = True,
        resblock_updown: bool = False,
        downsample_padding: int = 1,
        num_head_channels: int = 1,
        use_flash_attention: bool = False,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )
        self.resblock_updown = resblock_updown

        resnets = []
        attentions = []

        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )
            attentions.append(
                diff_unet.AttentionBlock(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    num_head_channels=num_head_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    use_flash_attention=use_flash_attention,
                )
            )

        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        if add_downsample:
            if resblock_updown:
                self.downsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True,
                )
            else:
                self.downsampler = DownsampleAniso(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding,
                    iso_conv_down=iso_conv_down,
                )
        else:
            self.downsampler = None

class CrossAttnDownBlockAniso(diff_unet.CrossAttnDownBlock):
    """Anisotropic downsampling block with cross-attention for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_down: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_downsample: bool = True,
        resblock_updown: bool = False,
        downsample_padding: int = 1,
        num_head_channels: int = 1,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        upcast_attention: bool = False,
        use_flash_attention: bool = False,
        dropout_cattn: float = 0.0,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )
        self.resblock_updown = resblock_updown

        resnets = []
        attentions = []

        for i in range(num_res_blocks):
            in_channels = in_channels if i == 0 else out_channels
            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )

            attentions.append(
                diff_unet.SpatialTransformer(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    num_attention_heads=out_channels // num_head_channels,
                    num_head_channels=num_head_channels,
                    num_layers=transformer_num_layers,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    cross_attention_dim=cross_attention_dim,
                    upcast_attention=upcast_attention,
                    use_flash_attention=use_flash_attention,
                    dropout=dropout_cattn,
                )
            )

        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        if add_downsample:
            if resblock_updown:
                self.downsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    down=True,
                )
            else:
                self.downsampler = DownsampleAniso(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    padding=downsample_padding,
                    iso_conv_down=iso_conv_down,
                )
        else:
            self.downsampler = None

class UpBlockAniso(diff_unet.UpBlock):
    """Anisotropic upsampling block for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_up: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_upsample: bool = True,
        resblock_updown: bool = False,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
            resblock_updown=resblock_updown,
        )
        self.resblock_updown = resblock_updown
        resnets = []

        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels

            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=resnet_in_channels + res_skip_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )

        self.resnets = nn.ModuleList(resnets)

        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True,
                )
            else:
                self.upsampler = UpsampleAniso(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    iso_conv_up=iso_conv_up,
                )
        else:
            self.upsampler = None

class AttnUpBlockAniso(diff_unet.AttnUpBlock):
    """Anisotropic upsampling block with attention for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_up: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_upsample: bool = True,
        resblock_updown: bool = False,
        num_head_channels: int = 1,
        use_flash_attention: bool = False,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
        )
        self.resblock_updown = resblock_updown

        resnets = []
        attentions = []

        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels

            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=resnet_in_channels + res_skip_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )
            attentions.append(
                diff_unet.AttentionBlock(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    num_head_channels=num_head_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    use_flash_attention=use_flash_attention,
                )
            )

        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(attentions)

        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True,
                )
            else:
                self.upsampler = UpsampleAniso(
                    spatial_dims=spatial_dims, 
                    num_channels=out_channels, 
                    use_conv=True, 
                    out_channels=out_channels,
                    iso_conv_up=iso_conv_up
                )
        else:
            self.upsampler = None

class CrossAttnUpBlockAniso(diff_unet.CrossAttnUpBlock):
    """Anisotropic upsampling block with cross-attention for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        iso_conv_up: bool,
        num_res_blocks: int = 1,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        add_upsample: bool = True,
        resblock_updown: bool = False,
        num_head_channels: int = 1,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        upcast_attention: bool = False,
        use_flash_attention: bool = False,
        dropout_cattn: float = 0.0,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
        )
        self.resblock_updown = resblock_updown

        resnets = []
        attentions = []

        for i in range(num_res_blocks):
            res_skip_channels = in_channels if (i == num_res_blocks - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels

            resnets.append(
                ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=resnet_in_channels + res_skip_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                )
            )
            attentions.append(
                diff_unet.SpatialTransformer(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    num_attention_heads=out_channels // num_head_channels,
                    num_head_channels=num_head_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    num_layers=transformer_num_layers,
                    cross_attention_dim=cross_attention_dim,
                    upcast_attention=upcast_attention,
                    use_flash_attention=use_flash_attention,
                    dropout=dropout_cattn,
                )
            )

        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        if add_upsample:
            if resblock_updown:
                self.upsampler = ResnetBlockAniso(
                    spatial_dims=spatial_dims,
                    in_channels=out_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    up=True,
                )
            else:
                self.upsampler = UpsampleAniso(
                    spatial_dims=spatial_dims,
                    num_channels=out_channels,
                    use_conv=True,
                    out_channels=out_channels,
                    iso_conv_up=iso_conv_up,
                )
        else:
            self.upsampler = None


def get_down_block_aniso(
    spatial_dims: int,
    in_channels: int,
    out_channels: int,
    temb_channels: int,
    num_res_blocks: int,
    norm_num_groups: int,
    norm_eps: float,
    add_downsample: bool,
    resblock_updown: bool,
    with_attn: bool,
    with_cross_attn: bool,
    num_head_channels: int,
    transformer_num_layers: int,
    iso_conv_down: bool,
    cross_attention_dim: int | None,
    upcast_attention: bool = False,
    use_flash_attention: bool = False,
    dropout_cattn: float = 0.0,
) -> nn.Module:
    if with_attn:
        return AttnDownBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_downsample=add_downsample,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            use_flash_attention=use_flash_attention,
            iso_conv_down=iso_conv_down,
        )
    elif with_cross_attn:
        return CrossAttnDownBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_downsample=add_downsample,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            iso_conv_down=iso_conv_down,
            dropout_cattn=dropout_cattn,
        )
    else:
        return DownBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_downsample=add_downsample,
            resblock_updown=resblock_updown,
            iso_conv_down=iso_conv_down,
        )


def get_up_block_aniso(
    spatial_dims: int,
    in_channels: int,
    prev_output_channel: int,
    out_channels: int,
    temb_channels: int,
    num_res_blocks: int,
    norm_num_groups: int,
    norm_eps: float,
    add_upsample: bool,
    resblock_updown: bool,
    with_attn: bool,
    with_cross_attn: bool,
    num_head_channels: int,
    transformer_num_layers: int,
    cross_attention_dim: int | None,
    iso_conv_up: bool,
    upcast_attention: bool = False,
    use_flash_attention: bool = False,
    dropout_cattn: float = 0.0,
) -> nn.Module:
    if with_attn:
        return AttnUpBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            use_flash_attention=use_flash_attention,
            iso_conv_up=iso_conv_up,
        )
    elif with_cross_attn:
        return CrossAttnUpBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            iso_conv_up=iso_conv_up,
            dropout_cattn=dropout_cattn,
        )
    else:
        return UpBlockAniso(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            prev_output_channel=prev_output_channel,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_res_blocks=num_res_blocks,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            add_upsample=add_upsample,
            resblock_updown=resblock_updown,
            iso_conv_up=iso_conv_up,
        )

class DiffusionModelUNetAnisoRegression(diff_unet.DiffusionModelUNet):
    """Anisotropic U-Net architecture for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        #below line is the way for uniso
        iso_conv_down : Sequence[bool] =(False, False, True, True),
        iso_conv_up : Sequence[bool] =(True, True, False, False),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        resblock_updown: bool = False,
        num_head_channels: int | Sequence[int] = 8,
        with_conditioning: bool = False,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        num_class_embeds: int | None = None,
        upcast_attention: bool = False,
        use_flash_attention: bool = False,
        dropout_cattn: float = 0.0,
        use_self_attn: bool = False,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            num_channels=num_channels,
            attention_levels=attention_levels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            with_conditioning=with_conditioning,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            num_class_embeds=num_class_embeds,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn
        )
        if with_conditioning is True and cross_attention_dim is None:
            raise ValueError(
                "DiffusionModelUNet expects dimension of the cross-attention conditioning (cross_attention_dim) "
                "when using with_conditioning."
            )
        if cross_attention_dim is not None and with_conditioning is False:
            raise ValueError(
                "DiffusionModelUNet expects with_conditioning=True when specifying the cross_attention_dim."
            )
        if dropout_cattn > 1.0 or dropout_cattn < 0.0:
            raise ValueError("Dropout cannot be negative or >1.0!")

        # All number of channels should be multiple of num_groups
        if any((out_channel % norm_num_groups) != 0 for out_channel in num_channels):
            raise ValueError("DiffusionModelUNet expects all num_channels being multiple of norm_num_groups")

        if len(num_channels) != len(attention_levels):
            raise ValueError("DiffusionModelUNet expects num_channels being same size of attention_levels")

        if isinstance(num_head_channels, int):
            num_head_channels = ensure_tuple_rep(num_head_channels, len(attention_levels))

        if len(num_head_channels) != len(attention_levels):
            raise ValueError(
                "num_head_channels should have the same length as attention_levels. For the i levels without attention,"
                " i.e. `attention_level[i]=False`, the num_head_channels[i] will be ignored."
            )

        if isinstance(num_res_blocks, int):
            num_res_blocks = ensure_tuple_rep(num_res_blocks, len(num_channels))

        if len(num_res_blocks) != len(num_channels):
            raise ValueError(
                "`num_res_blocks` should be a single integer or a tuple of integers with the same length as "
                "`num_channels`."
            )

        if use_flash_attention and not diff_unet.has_xformers:
            raise ValueError("use_flash_attention is True but xformers is not installed.")

        if use_flash_attention is True and not torch.cuda.is_available():
            raise ValueError(
                "torch.cuda.is_available() should be True but is False. Flash attention is only available for GPU."
            )

        self.in_channels = in_channels
        self.block_out_channels = num_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        #below line is the way for uniso
        self.iso_conv_down = iso_conv_down
        self.iso_conv_up = iso_conv_up
        self.attention_levels = attention_levels
        self.num_head_channels = num_head_channels
        self.with_conditioning = with_conditioning

        # input
        self.conv_in = diff_unet.Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=num_channels[0],
            strides=1,
            kernel_size=3,
            padding=1,
            conv_only=True,
        )

        # time
        time_embed_dim = num_channels[0] * 4
        self.time_embed = nn.Sequential(
            nn.Linear(num_channels[0], time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, time_embed_dim)
        )

        # class embedding
        self.num_class_embeds = num_class_embeds
        if num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)

        # down
        self.down_blocks = nn.ModuleList([])
        output_channel = num_channels[0]
        for i in range(len(num_channels)):
            input_channel = output_channel
            output_channel = num_channels[i]
            is_final_block = i == len(num_channels) - 1

            down_block = get_down_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=num_res_blocks[i],
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_downsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_down=iso_conv_down[i],
                with_attn=(attention_levels[i] and not with_conditioning),
                with_cross_attn=(attention_levels[i] and with_conditioning),
                num_head_channels=num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.down_blocks.append(down_block)

        # mid
        self.middle_block = get_mid_block(
            spatial_dims=spatial_dims,
            in_channels=num_channels[-1],
            temb_channels=time_embed_dim,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            with_conditioning=with_conditioning,
            num_head_channels=num_head_channels[-1],
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn,
        )

        # up
        self.up_blocks = nn.ModuleList([])
        reversed_block_out_channels = list(reversed(num_channels))
        reversed_num_res_blocks = list(reversed(num_res_blocks))
        reversed_attention_levels = list(reversed(attention_levels))
        reversed_num_head_channels = list(reversed(num_head_channels))
        output_channel = reversed_block_out_channels[0]
        for i in range(len(reversed_block_out_channels)):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            input_channel = reversed_block_out_channels[min(i + 1, len(num_channels) - 1)]

            is_final_block = i == len(num_channels) - 1

            up_block = get_up_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                prev_output_channel=prev_output_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=reversed_num_res_blocks[i] + 1,
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_upsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_up=iso_conv_up[i],
                with_attn=(reversed_attention_levels[i] and not with_conditioning),
                with_cross_attn=(reversed_attention_levels[i] and with_conditioning),
                num_head_channels=reversed_num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.up_blocks.append(up_block)

        # out
        self.out = nn.Sequential(
            nn.GroupNorm(num_groups=norm_num_groups, num_channels=num_channels[0], eps=norm_eps, affine=True),
            nn.SiLU(),
            diff_unet.zero_module(
                diff_unet.Convolution(
                    spatial_dims=spatial_dims,
                    in_channels=num_channels[0],
                    out_channels=out_channels,
                    strides=1,
                    kernel_size=3,
                    padding=1,
                    conv_only=True,
                )
            ),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self._linear_projects = nn.ModuleList([
            nn.Linear(128, 128),
            nn.Linear(128, 128),
            nn.Linear(256, 128),
            nn.Linear(512, 128),
            nn.Linear(512, 128),
        ])

        self.attn_mlp = nn.Sequential(
            nn.Linear(128 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
            nn.Softmax(dim=1)  # attention weights for 5 scale features
        )
        self.reg_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)  # or out_dim
        )
        self.self_attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.use_self_attn = use_self_attn

    def forward(self, batch) -> torch.Tensor:

        x = batch['image_wavelet']
        
        # Initial conv
        h = self.conv_in(x)

        # Down blocks
        feats = []
        for down_block in self.down_blocks:
            h, res_samples = down_block(hidden_states=h, temb=None, context=None)
            feats.append(h)

        # Middle block
        h = self.middle_block(hidden_states=h, temb=None, context=None)
        feats.append(h)

        # 각 scale에서 GAP → FC(→128)
        proj_feats = []
        for f, projtor in zip(feats, self._linear_projects):
            f_pooled = nn.functional.adaptive_avg_pool3d(f, 1)  # B, C, 1, 1, 1
            f_flat = f_pooled.view(f_pooled.size(0), -1)        # B, C
            f_proj = projtor(f_flat)               # B, 128
            proj_feats.append(f_proj)

        
        # Attention Pooling or Self-Attention + Regression
        stacked = torch.stack(proj_feats, dim=1)          # (B, 5, 128)

        if self.use_self_attn:
            attn_out, _ = self.self_attn(stacked, stacked, stacked)
            pooled = attn_out.mean(dim=1)
        else:
            feats_cat = torch.cat(proj_feats, dim=1)
            weights = self.attn_mlp(feats_cat).unsqueeze(-1)
            pooled = (stacked * weights).sum(dim=1)           # (B, 128)

        out = self.reg_head(pooled)
        return out

        # # Global average pooling + regression
        # h = self.global_avg_pool(h)  # (B, C, 1, 1, 1)
        # h = h.view(h.size(0), -1)    # (B, C)
        # h = self.regressor(h)       # (B, out_dim)
        # return h

        # 3. initial convolution
        h = self.conv_in(x)

        # 4. down
        if context is not None and self.with_conditioning is False:
            raise ValueError("model should have with_conditioning = True if context is provided")
        down_block_res_samples: list[torch.Tensor] = [h]
        # down_num = 0
        for downsample_block in self.down_blocks:
            h, res_samples = downsample_block(hidden_states=h, temb=emb, context=context)
            # print(f"{down_num}_down_block_tensor.shape : {h.shape}")
            # down_num += 1
            for residual in res_samples:
                down_block_res_samples.append(residual)
                # print(f"{down_num} residual_shape : {residual.shape}")
        # Additional residual conections for Controlnets
        if down_block_additional_residuals is not None:
            new_down_block_res_samples = ()
            for down_block_res_sample, down_block_additional_residual in zip(
                down_block_res_samples, down_block_additional_residuals
            ):
                down_block_res_sample = down_block_res_sample + down_block_additional_residual
                new_down_block_res_samples += (down_block_res_sample,)

            down_block_res_samples = new_down_block_res_samples

        # 5. mid
        h = self.middle_block(hidden_states=h, temb=emb, context=context)
        #print(f"mid_block_tensor.shape : {h.shape}")
        # Additional residual conections for Controlnets
        if mid_block_additional_residual is not None:
            h = h + mid_block_additional_residual

       

        # 7. output block
        h = self.out(h)

        return h

from tab_transformer_pytorch import TabTransformer, FTTransformer

class DiffusionModelUNetAnisoRegressionWithFTTransformer(diff_unet.DiffusionModelUNet):
    """Anisotropic U-Net architecture for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        #below line is the way for uniso
        iso_conv_down : Sequence[bool] =(False, False, True, True),
        iso_conv_up : Sequence[bool] =(True, True, False, False),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        resblock_updown: bool = False,
        num_head_channels: int | Sequence[int] = 8,
        with_conditioning: bool = False,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        num_class_embeds: int | None = None,
        upcast_attention: bool = False,
        use_flash_attention: bool = False,
        dropout_cattn: float = 0.0,
        use_self_attn: bool = False,
        tabular_num_categories=None,
        tabular_continuous=None,
        tabular_dims=None,
        fusion_type=None,
        num_classes=1,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            num_channels=num_channels,
            attention_levels=attention_levels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            with_conditioning=with_conditioning,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            num_class_embeds=num_class_embeds,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn
        )
        if with_conditioning is True and cross_attention_dim is None:
            raise ValueError(
                "DiffusionModelUNet expects dimension of the cross-attention conditioning (cross_attention_dim) "
                "when using with_conditioning."
            )
        if cross_attention_dim is not None and with_conditioning is False:
            raise ValueError(
                "DiffusionModelUNet expects with_conditioning=True when specifying the cross_attention_dim."
            )
        if dropout_cattn > 1.0 or dropout_cattn < 0.0:
            raise ValueError("Dropout cannot be negative or >1.0!")

        # All number of channels should be multiple of num_groups
        if any((out_channel % norm_num_groups) != 0 for out_channel in num_channels):
            raise ValueError("DiffusionModelUNet expects all num_channels being multiple of norm_num_groups")

        if len(num_channels) != len(attention_levels):
            raise ValueError("DiffusionModelUNet expects num_channels being same size of attention_levels")

        if isinstance(num_head_channels, int):
            num_head_channels = ensure_tuple_rep(num_head_channels, len(attention_levels))

        if len(num_head_channels) != len(attention_levels):
            raise ValueError(
                "num_head_channels should have the same length as attention_levels. For the i levels without attention,"
                " i.e. `attention_level[i]=False`, the num_head_channels[i] will be ignored."
            )

        if isinstance(num_res_blocks, int):
            num_res_blocks = ensure_tuple_rep(num_res_blocks, len(num_channels))

        if len(num_res_blocks) != len(num_channels):
            raise ValueError(
                "`num_res_blocks` should be a single integer or a tuple of integers with the same length as "
                "`num_channels`."
            )

        if use_flash_attention and not diff_unet.has_xformers:
            raise ValueError("use_flash_attention is True but xformers is not installed.")

        if use_flash_attention is True and not torch.cuda.is_available():
            raise ValueError(
                "torch.cuda.is_available() should be True but is False. Flash attention is only available for GPU."
            )

        self.in_channels = in_channels
        self.block_out_channels = num_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        #below line is the way for uniso
        self.iso_conv_down = iso_conv_down
        self.iso_conv_up = iso_conv_up
        self.attention_levels = attention_levels
        self.num_head_channels = num_head_channels
        self.with_conditioning = with_conditioning

        # input
        self.conv_in = diff_unet.Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=num_channels[0],
            strides=1,
            kernel_size=3,
            padding=1,
            conv_only=True,
        )

        # time
        time_embed_dim = num_channels[0] * 4
        self.time_embed = nn.Sequential(
            nn.Linear(num_channels[0], time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, time_embed_dim)
        )

        # class embedding
        self.num_class_embeds = num_class_embeds
        if num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)

        # down
        self.down_blocks = nn.ModuleList([])
        output_channel = num_channels[0]
        for i in range(len(num_channels)):
            input_channel = output_channel
            output_channel = num_channels[i]
            is_final_block = i == len(num_channels) - 1

            down_block = get_down_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=num_res_blocks[i],
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_downsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_down=iso_conv_down[i],
                with_attn=(attention_levels[i] and not with_conditioning),
                with_cross_attn=(attention_levels[i] and with_conditioning),
                num_head_channels=num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.down_blocks.append(down_block)

        # mid
        self.middle_block = get_mid_block(
            spatial_dims=spatial_dims,
            in_channels=num_channels[-1],
            temb_channels=time_embed_dim,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            with_conditioning=with_conditioning,
            num_head_channels=num_head_channels[-1],
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn,
        )

        # up
        self.up_blocks = nn.ModuleList([])
        reversed_block_out_channels = list(reversed(num_channels))
        reversed_num_res_blocks = list(reversed(num_res_blocks))
        reversed_attention_levels = list(reversed(attention_levels))
        reversed_num_head_channels = list(reversed(num_head_channels))
        output_channel = reversed_block_out_channels[0]
        for i in range(len(reversed_block_out_channels)):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            input_channel = reversed_block_out_channels[min(i + 1, len(num_channels) - 1)]

            is_final_block = i == len(num_channels) - 1

            up_block = get_up_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                prev_output_channel=prev_output_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=reversed_num_res_blocks[i] + 1,
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_upsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_up=iso_conv_up[i],
                with_attn=(reversed_attention_levels[i] and not with_conditioning),
                with_cross_attn=(reversed_attention_levels[i] and with_conditioning),
                num_head_channels=reversed_num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.up_blocks.append(up_block)

        # out
        self.out = nn.Sequential(
            nn.GroupNorm(num_groups=norm_num_groups, num_channels=num_channels[0], eps=norm_eps, affine=True),
            nn.SiLU(),
            diff_unet.zero_module(
                diff_unet.Convolution(
                    spatial_dims=spatial_dims,
                    in_channels=num_channels[0],
                    out_channels=out_channels,
                    strides=1,
                    kernel_size=3,
                    padding=1,
                    conv_only=True,
                )
            ),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self._linear_projects = nn.ModuleList([
            nn.Linear(128, 128),
            nn.Linear(128, 128),
            nn.Linear(256, 128),
            nn.Linear(512, 128),
            nn.Linear(512, 128),
        ])

        self.attn_mlp = nn.Sequential(
            nn.Linear(128 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
            nn.Softmax(dim=1)  # attention weights for 5 scale features
        )
        self.self_attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.use_self_attn = use_self_attn

        self.tab = FTTransformerLatent(
            categories = tuple(tabular_num_categories.values()),              # tuple containing the number of unique values within each category
            num_continuous = len(tabular_continuous),      # number of continuous values
            dim = tabular_dims,                   # dimension, paper set at 32
            dim_out = 1,                          # binary prediction, but could be anything
            depth = 6,                            # depth, paper recommended 6
            heads = 8,                            # heads, paper recommends 8
            attn_dropout = 0.1,                   # post-attention dropout
            ff_dropout = 0.1,                     # feed forward dropout
        )
        self.tabular_num_categories = tabular_num_categories
        self.tabular_continuous = tabular_continuous
        self.tabular_dims = tabular_dims
        self.fusion_type = fusion_type

        if self.fusion_type == 'concat':
            self.reg_head = nn.Sequential(
                nn.Linear(128 + self.tabular_dims, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        elif self.fusion_type == 'gate':
            self.tab_proj = nn.Linear(self.tabular_dims, 128)
            self.gate_layer = nn.Sequential(
                nn.LayerNorm(128 * 2),
                nn.Linear(128 * 2, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.Sigmoid()
            )
            self.reg_head = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        elif self.fusion_type == 'attention':
            self.cnn_proj = nn.Linear(128, 32)  # CNN token projection
            self.tab_proj = nn.Linear(self.tabular_dims, 32)  # Tab token projection
            self.attn = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
            self.reg_head = nn.Sequential(
                nn.Linear(32, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        elif self.fusion_type == 'attngate':
            self.cnn_proj = nn.Linear(128, 64)  # CNN token projection
            self.tab_proj = nn.Linear(self.tabular_dims, 64)  # Tab token projection
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.gate_mlp = nn.Sequential(
                nn.LayerNorm(64 * 2),
                nn.Linear(64 * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.Sigmoid()
            )
            self.reg_head = nn.Sequential(
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        elif 'only' in self.fusion_type:
            self.tab_proj = nn.Linear(self.tabular_dims, 128)
            self.reg_head = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes)
            )
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")
        
        self.num_classes = num_classes

    def forward(self, batch, **kwargs) -> torch.Tensor:

        if isinstance(batch, dict):
            x = batch['image_wavelet']
        else:
            x = batch
            batch = kwargs

        # Initial conv
        h = self.conv_in(x)

        # Down blocks
        feats = []
        for down_block in self.down_blocks:
            h, res_samples = down_block(hidden_states=h, temb=None, context=None)
            feats.append(h)

        # Middle block
        h = self.middle_block(hidden_states=h, temb=None, context=None)
        feats.append(h)

        # 각 scale에서 GAP → FC(→128)
        proj_feats = []
        for f, projtor in zip(feats, self._linear_projects):
            f_pooled = nn.functional.adaptive_avg_pool3d(f, 1)  # B, C, 1, 1, 1
            f_flat = f_pooled.view(f_pooled.size(0), -1)        # B, C
            f_proj = projtor(f_flat)               # B, 128
            proj_feats.append(f_proj)

        # Attention Pooling or Self-Attention + Regression
        stacked = torch.stack(proj_feats, dim=1)          # (B, 5, 128)

        if self.use_self_attn:
            attn_out, _ = self.self_attn(stacked, stacked, stacked)
            pooled = attn_out.mean(dim=1)
        else:
            feats_cat = torch.cat(proj_feats, dim=1)
            weights = self.attn_mlp(feats_cat).unsqueeze(-1)
            pooled = (stacked * weights).sum(dim=1)           # (B, 128)

        # Tabular latent (B, fttrans_dims)
        if 'attnmap' in kwargs and kwargs['attnmap']:
            tab_output, tab_attn = self.tab(
                torch.stack([batch[x] for x in self.tabular_num_categories], dim=-1).long(),
                torch.stack([batch[x] for x in self.tabular_continuous], dim=-1),
                return_attn=True)  # (B, fttrans_dims)
            return tab_attn
        else:
            tab_latent = self.tab(
                torch.stack([batch[x] for x in self.tabular_num_categories], dim=-1).long(),
                torch.stack([batch[x] for x in self.tabular_continuous], dim=-1),
                return_latent=True)  # (B, fttrans_dims)
        
        if self.fusion_type == 'concat':
            fused_latent = torch.cat([tab_latent, pooled], dim=1)
        elif self.fusion_type == 'gate':
            tab_proj = self.tab_proj(tab_latent)
            gate_input = torch.cat([tab_proj, pooled], dim=1)
            gate = torch.sigmoid(self.gate_layer(gate_input))  # (B, cnn_dim)
            fused_latent = gate * pooled + (1 - gate) * tab_proj
        elif self.fusion_type == 'attention':
            cnn_tokens = self.cnn_proj(stacked)
            tab_tokens = self.tab_proj(tab_latent).unsqueeze(1)  # (B, 1, embed_dim)
            tokens = torch.cat([cnn_tokens, tab_tokens], dim=1)
            attn_out, _ = self.attn(tokens, tokens, tokens)            # (B, 1, D)
            fused_latent = attn_out.mean(dim=1)
        elif self.fusion_type == 'attngate':
            cnn_tokens = self.cnn_proj(stacked)
            tab_tokens = self.tab_proj(tab_latent).unsqueeze(1)  # (B, 1, embed_dim)
            tokens = torch.cat([cnn_tokens, tab_tokens], dim=1)
            attn_out, _ = self.attn(tokens, tokens, tokens)            # (B, 1, D)
            attn_pooled = attn_out.mean(dim=1)               # (B, embed_dim)
            gate_input = torch.cat([attn_pooled, tab_tokens.squeeze(1)], dim=1)
            gate = self.gate_mlp(gate_input)                  
            fused_latent = gate * attn_pooled + (1 - gate) * tab_tokens.squeeze(1)
        elif self.fusion_type == 'cnnonly':
            fused_latent = pooled
        elif self.fusion_type == 'tabonly':
            tab_proj = self.tab_proj(tab_latent)
            fused_latent = tab_proj
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        out = self.reg_head(fused_latent)
        return out

from einops import repeat
class FTTransformerLatent(FTTransformer):
    def forward(self, x_categ, x_numer, return_attn = False, return_latent = False):
        assert x_categ.shape[-1] == self.num_categories, f'you must pass in {self.num_categories} values for your categories input'

        xs = []
        if self.num_unique_categories > 0:
            x_categ = x_categ + self.categories_offset

            x_categ = self.categorical_embeds(x_categ)

            xs.append(x_categ)

        # add numerically embedded tokens
        if self.num_continuous > 0:
            x_numer = self.numerical_embedder(x_numer)

            xs.append(x_numer)

        # concat categorical and numerical

        x = torch.cat(xs, dim = 1)

        # append cls tokens
        b = x.shape[0]
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim = 1)

        # attend

        x, attns = self.transformer(x, return_attn = True)

        # get cls token

        x = x[:, 0]

        if return_latent:
            return x

        # out in the paper is linear(relu(ln(cls)))

        logits = self.to_logits(x)

        if not return_attn:
            return logits

        return logits, attns


def get_mid_block(
    spatial_dims: int,
    in_channels: int,
    temb_channels: int,
    norm_num_groups: int,
    norm_eps: float,
    with_conditioning: bool,
    num_head_channels: int,
    transformer_num_layers: int,
    cross_attention_dim: int | None,
    upcast_attention: bool = False,
    use_flash_attention: bool = False,
    dropout_cattn: float = 0.0,
) -> nn.Module:
    if with_conditioning:
        return CrossAttnMidBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            temb_channels=temb_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            num_head_channels=num_head_channels,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn,
        )
    else:
        return AttnMidBlock(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            temb_channels=temb_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            num_head_channels=num_head_channels,
            use_flash_attention=use_flash_attention,
        )

class AttnMidBlock(nn.Module):
    """
    Unet's mid block containing resnet and self-attention blocks.

    Args:
        spatial_dims: The number of spatial dimensions.
        in_channels: number of input channels.
        temb_channels: number of timestep embedding channels.
        norm_num_groups: number of groups for the group normalization.
        norm_eps: epsilon for the group normalization.
        num_head_channels: number of channels in each attention head.
        use_flash_attention: if True, use flash attention for a memory efficient attention mechanism.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        temb_channels: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        num_head_channels: int = 1,
        use_flash_attention: bool = False,
    ) -> None:
        super().__init__()
        self.attention = None

        self.resnet_1 = ResnetBlockWoTimeemb(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=in_channels,
            temb_channels=temb_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )
        self.attention = diff_unet.AttentionBlock(
            spatial_dims=spatial_dims,
            num_channels=in_channels,
            num_head_channels=num_head_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            use_flash_attention=use_flash_attention,
        )

        self.resnet_2 = ResnetBlockWoTimeemb(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=in_channels,
            temb_channels=temb_channels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
        )

    def forward(
        self, hidden_states: torch.Tensor, temb: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        del context
        hidden_states = self.resnet_1(hidden_states, temb)
        hidden_states = self.attention(hidden_states)
        hidden_states = self.resnet_2(hidden_states, temb)

        return hidden_states

class ResnetBlockWoTimeemb(nn.Module):
    """
    Residual block with timestep conditioning.

    Args:
        spatial_dims: The number of spatial dimensions.
        in_channels: number of input channels.
        temb_channels: number of timestep embedding  channels.
        out_channels: number of output channels.
        up: if True, performs upsampling.
        down: if True, performs downsampling.
        norm_num_groups: number of groups for the group normalization.
        norm_eps: epsilon for the group normalization.
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        temb_channels: int,
        out_channels: int | None = None,
        up: bool = False,
        down: bool = False,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.channels = in_channels
        self.emb_channels = temb_channels
        self.out_channels = out_channels or in_channels
        self.up = up
        self.down = down

        self.norm1 = nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=norm_eps, affine=True)
        self.nonlinearity = nn.SiLU()
        self.conv1 = diff_unet.Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=self.out_channels,
            strides=1,
            kernel_size=3,
            padding=1,
            conv_only=True,
        )

        self.upsample = self.downsample = None
        if self.up:
            self.upsample = diff_unet.Upsample(spatial_dims, in_channels, use_conv=False)
        elif down:
            self.downsample = diff_unet.Downsample(spatial_dims, in_channels, use_conv=False)

        self.time_emb_proj = nn.Linear(temb_channels, self.out_channels)

        self.norm2 = nn.GroupNorm(num_groups=norm_num_groups, num_channels=self.out_channels, eps=norm_eps, affine=True)
        self.conv2 = diff_unet.zero_module(
            diff_unet.Convolution(
                spatial_dims=spatial_dims,
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                strides=1,
                kernel_size=3,
                padding=1,
                conv_only=True,
            )
        )

        if self.out_channels == in_channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = diff_unet.Convolution(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=self.out_channels,
                strides=1,
                kernel_size=1,
                padding=0,
                conv_only=True,
            )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = x
        h = self.norm1(h)
        h = self.nonlinearity(h)

        if self.upsample is not None:
            if h.shape[0] >= 64:
                x = x.contiguous()
                h = h.contiguous()
            x = self.upsample(x)
            h = self.upsample(h)
        elif self.downsample is not None:
            x = self.downsample(x)
            h = self.downsample(h)

        h = self.conv1(h)

        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.conv2(h)

        return self.skip_connection(x) + h

class DiffusionModelUNetAnisoRegressionWithSTiL(diff_unet.DiffusionModelUNet):
    """Anisotropic U-Net architecture for diffusion models."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        attention_levels: Sequence[bool] = (False, False, True, True),
        #below line is the way for uniso
        iso_conv_down : Sequence[bool] =(False, False, True, True),
        iso_conv_up : Sequence[bool] =(True, True, False, False),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        resblock_updown: bool = False,
        num_head_channels: int | Sequence[int] = 8,
        with_conditioning: bool = False,
        transformer_num_layers: int = 1,
        cross_attention_dim: int | None = None,
        num_class_embeds: int | None = None,
        upcast_attention: bool = False,
        use_flash_attention: bool = False,
        dropout_cattn: float = 0.0,
        use_self_attn: bool = False,
        tabular_model:str='fttrans',
        tabular_num_categories=None,
        tabular_continuous=None,
        tabular_dims=None,
        fusion_type=None,
        alpha: float = 0.2,
        beta: float = 1.0,
        gamma: float = 1.0,
    ) -> None:
        super().__init__(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            num_channels=num_channels,
            attention_levels=attention_levels,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            with_conditioning=with_conditioning,
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            num_class_embeds=num_class_embeds,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn
        )
        if with_conditioning is True and cross_attention_dim is None:
            raise ValueError(
                "DiffusionModelUNet expects dimension of the cross-attention conditioning (cross_attention_dim) "
                "when using with_conditioning."
            )
        if cross_attention_dim is not None and with_conditioning is False:
            raise ValueError(
                "DiffusionModelUNet expects with_conditioning=True when specifying the cross_attention_dim."
            )
        if dropout_cattn > 1.0 or dropout_cattn < 0.0:
            raise ValueError("Dropout cannot be negative or >1.0!")

        # All number of channels should be multiple of num_groups
        if any((out_channel % norm_num_groups) != 0 for out_channel in num_channels):
            raise ValueError("DiffusionModelUNet expects all num_channels being multiple of norm_num_groups")

        if len(num_channels) != len(attention_levels):
            raise ValueError("DiffusionModelUNet expects num_channels being same size of attention_levels")

        if isinstance(num_head_channels, int):
            num_head_channels = ensure_tuple_rep(num_head_channels, len(attention_levels))

        if len(num_head_channels) != len(attention_levels):
            raise ValueError(
                "num_head_channels should have the same length as attention_levels. For the i levels without attention,"
                " i.e. `attention_level[i]=False`, the num_head_channels[i] will be ignored."
            )

        if isinstance(num_res_blocks, int):
            num_res_blocks = ensure_tuple_rep(num_res_blocks, len(num_channels))

        if len(num_res_blocks) != len(num_channels):
            raise ValueError(
                "`num_res_blocks` should be a single integer or a tuple of integers with the same length as "
                "`num_channels`."
            )

        if use_flash_attention and not diff_unet.has_xformers:
            raise ValueError("use_flash_attention is True but xformers is not installed.")

        if use_flash_attention is True and not torch.cuda.is_available():
            raise ValueError(
                "torch.cuda.is_available() should be True but is False. Flash attention is only available for GPU."
            )

        self.in_channels = in_channels
        self.block_out_channels = num_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        #below line is the way for uniso
        self.iso_conv_down = iso_conv_down
        self.iso_conv_up = iso_conv_up
        self.attention_levels = attention_levels
        self.num_head_channels = num_head_channels
        self.with_conditioning = with_conditioning

        # input
        self.conv_in = diff_unet.Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=num_channels[0],
            strides=1,
            kernel_size=3,
            padding=1,
            conv_only=True,
        )

        # time
        time_embed_dim = num_channels[0] * 4
        self.time_embed = nn.Sequential(
            nn.Linear(num_channels[0], time_embed_dim), nn.SiLU(), nn.Linear(time_embed_dim, time_embed_dim)
        )

        # class embedding
        self.num_class_embeds = num_class_embeds
        if num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)

        # down
        self.down_blocks = nn.ModuleList([])
        output_channel = num_channels[0]
        for i in range(len(num_channels)):
            input_channel = output_channel
            output_channel = num_channels[i]
            is_final_block = i == len(num_channels) - 1

            down_block = get_down_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=num_res_blocks[i],
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_downsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_down=iso_conv_down[i],
                with_attn=(attention_levels[i] and not with_conditioning),
                with_cross_attn=(attention_levels[i] and with_conditioning),
                num_head_channels=num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.down_blocks.append(down_block)

        # mid
        self.middle_block = get_mid_block(
            spatial_dims=spatial_dims,
            in_channels=num_channels[-1],
            temb_channels=time_embed_dim,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            with_conditioning=with_conditioning,
            num_head_channels=num_head_channels[-1],
            transformer_num_layers=transformer_num_layers,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            use_flash_attention=use_flash_attention,
            dropout_cattn=dropout_cattn,
        )

        # up
        self.up_blocks = nn.ModuleList([])
        reversed_block_out_channels = list(reversed(num_channels))
        reversed_num_res_blocks = list(reversed(num_res_blocks))
        reversed_attention_levels = list(reversed(attention_levels))
        reversed_num_head_channels = list(reversed(num_head_channels))
        output_channel = reversed_block_out_channels[0]
        for i in range(len(reversed_block_out_channels)):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            input_channel = reversed_block_out_channels[min(i + 1, len(num_channels) - 1)]

            is_final_block = i == len(num_channels) - 1

            up_block = get_up_block_aniso(
                spatial_dims=spatial_dims,
                in_channels=input_channel,
                prev_output_channel=prev_output_channel,
                out_channels=output_channel,
                temb_channels=time_embed_dim,
                num_res_blocks=reversed_num_res_blocks[i] + 1,
                norm_num_groups=norm_num_groups,
                norm_eps=norm_eps,
                add_upsample=not is_final_block,
                resblock_updown=resblock_updown,
                #below line is the way for uniso
                iso_conv_up=iso_conv_up[i],
                with_attn=(reversed_attention_levels[i] and not with_conditioning),
                with_cross_attn=(reversed_attention_levels[i] and with_conditioning),
                num_head_channels=reversed_num_head_channels[i],
                transformer_num_layers=transformer_num_layers,
                cross_attention_dim=cross_attention_dim,
                upcast_attention=upcast_attention,
                use_flash_attention=use_flash_attention,
                dropout_cattn=dropout_cattn,
            )

            self.up_blocks.append(up_block)

        # out
        self.out = nn.Sequential(
            nn.GroupNorm(num_groups=norm_num_groups, num_channels=num_channels[0], eps=norm_eps, affine=True),
            nn.SiLU(),
            diff_unet.zero_module(
                diff_unet.Convolution(
                    spatial_dims=spatial_dims,
                    in_channels=num_channels[0],
                    out_channels=out_channels,
                    strides=1,
                    kernel_size=3,
                    padding=1,
                    conv_only=True,
                )
            ),
        )

        self.global_avg_pool = nn.AdaptiveAvgPool3d(1)
        self.regressor = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self._linear_projects = nn.ModuleList([
            nn.Linear(65536, 4096),
            nn.Linear(16384, 4096),
            nn.Linear(4096, 4096),
            nn.Linear(4096, 4096),
            nn.Linear(4096, 4096),
        ])

        self.attn_mlp = nn.Sequential(
            nn.Linear(128 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
            nn.Softmax(dim=1)  # attention weights for 5 scale features
        )
        self.self_attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.use_self_attn = use_self_attn

        if tabular_model == 'fttrans':
            self.tab = FTTransformerLatent(
                categories = tuple(tabular_num_categories.values()),              # tuple containing the number of unique values within each category
                num_continuous = len(tabular_continuous),      # number of continuous values
                dim = tabular_dims,                   # dimension, paper set at 32
                dim_out = 1,                          # binary prediction, but could be anything
                depth = 6,                            # depth, paper recommended 6
                heads = 8,                            # heads, paper recommends 8
                attn_dropout = 0.1,                   # post-attention dropout
                ff_dropout = 0.1,                     # feed forward dropout
            )
        elif tabular_model == 'bert':
            from libs.models.STiL.transformer import TabularTransformerEncoder
            self.tab = TabularTransformerEncoder(tabular_num_categories, tabular_continuous)
        else:
            raise ValueError(f"Unknown tabular model: {tabular_model}")
        self.tabular_num_categories = tabular_num_categories
        self.tabular_continuous = tabular_continuous
        self.tabular_dims = tabular_dims
        self.fusion_type = fusion_type
        self.tabular_model = tabular_model

        self.projection_si = MLP(512, 512, 512)
        self.projection_ai = MLP(512, 512, 512)
        self.projection_st = MLP(512, 512, 512)
        self.projection_at = MLP(512, 512, 512)
        self.reduce = nn.Linear(512*2, 512)
        self.transformer = nn.ModuleList([MITransformerLayer(dim=512, num_heads=4, mlp_ratio=1.0, qkv_bias=True, attn_drop=0.1, proj_drop=0.1, drop_path=0.1) for i in range(1)])

        self.classifier_multimodal = nn.Linear(512*3, 1)
        self.classifier_imaging = nn.Linear(512*2, 1)
        self.classifier_tabular = nn.Linear(512*2, 1)

        self.projector_multimodal = SimCLRProjectionHead(512*3, 512*3, 128)
        self.projector_imaging = SimCLRProjectionHead(512, 512, 128)
        self.projector_tabular = SimCLRProjectionHead(512, 512, 128)

        self.CLUB_imaging = CLUBMean(512, 512)
        self.CLUB_tabular = CLUBMean(512, 512)

        self.criterion_mse = torch.nn.MSELoss()
        self.criterion_itc = CLIPLoss(temperature=0.1, lambda_0=0.5)

        if self.fusion_type == 'concat':
            self.reg_head = nn.Sequential(
                nn.Linear(128 + self.tabular_dims, 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )
        elif self.fusion_type == 'gate':
            self.tab_proj = nn.Linear(self.tabular_dims, 128)
            self.gate_layer = nn.Sequential(
                nn.LayerNorm(128 * 2),
                nn.Linear(128 * 2, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.Sigmoid()
            )
            self.reg_head = nn.Sequential(
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )
        elif self.fusion_type == 'attention':
            self.cnn_proj = nn.Linear(128, 32)  # CNN token projection
            self.tab_proj = nn.Linear(self.tabular_dims, 32)  # Tab token projection
            self.attn = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
            self.reg_head = nn.Sequential(
                nn.Linear(32, 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )
        elif self.fusion_type == 'attngate':
            self.cnn_proj = nn.Linear(128, 64)  # CNN token projection
            self.tab_proj = nn.Linear(self.tabular_dims, 64)  # Tab token projection
            self.attn = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
            self.gate_mlp = nn.Sequential(
                nn.LayerNorm(64 * 2),
                nn.Linear(64 * 2, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.Sigmoid()
            )
            self.reg_head = nn.Sequential(
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, 1)
            )
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.image_projs = nn.ModuleList([
            nn.Linear(C, 512) for C in [128,128,256,512,512]
        ])

    def forward(self, batch) -> torch.Tensor:

        x = batch['image_wavelet']

        # Initial conv
        h = self.conv_in(x)

        # Down blocks
        feats = []
        for down_block in self.down_blocks:
            h, res_samples = down_block(hidden_states=h, temb=None, context=None)
            feats.append(h)

        # Middle block
        h = self.middle_block(hidden_states=h, temb=None, context=None)
        feats.append(h)


        # 각 scale에서 GAP → FC(→128)
        proj_feats = []
        for f, projt in zip(feats, self.image_projs):
            B,C,D,H,W = f.shape
            f_flat = f.view(f.size(0), f.size(1), -1)
            f_proj = projt(f_flat)               # B, 128
            proj_feats.append(f_proj)

        # Attention Pooling or Self-Attention + Regression
        stacked = torch.stack(proj_feats, dim=1)          # (B, 5, 128)

        if self.use_self_attn:
            attn_out, _ = self.self_attn(stacked, stacked, stacked)
            pooled = attn_out.mean(dim=1)
        else:
            feats_cat = torch.cat(proj_feats, dim=1)
            weights = self.attn_mlp(feats_cat).unsqueeze(-1)
            pooled = (stacked * weights).sum(dim=1)           # (B, 128)

        # Tabular latent (B, fttrans_dims)
        if self.tabular_model == 'fttrans':
            tab_latent = self.tab(
                torch.stack([batch[x] for x in self.tabular_num_categories], dim=-1).long(),
                torch.stack([batch[x] for x in self.tabular_continuous], dim=-1),
                return_latent=True)  # (B, fttrans_dims)
        elif self.tabular_model == 'bert':
            tab_latent = self.tab(torch.stack([batch[x] for x in self.tabular_num_categories] + [batch[x] for x in self.tabular_continuous], dim=-1)) # add cls token
        else:
            raise ValueError(f"Unknown tabular model: {self.tabular_model}")


        # prepare for multimodal
        if len(feats[-1].shape) == 5:
            B,C,D,H,W = feats[-1].shape
            x_i = feats[-1].reshape(B,C,D*H*W).permute(0,2,1)

        # disentangle image
        x_si = self.projection_si(x_i)  # (B, N_i, C)
        x_ai = self.projection_ai(torch.mean(x_i, dim=1))  # (B, C)
        # disentangle tabular
        x_st = self.projection_st(tab_latent[:,1:,:])   # (B, N_t, C)
        x_at = self.projection_at(tab_latent[:,0,:])   # (B, N_t, C) # only cls token

        # multimodal features
        x_c = self.reduce(torch.cat([x_ai, x_at], dim=1)).unsqueeze(1)   # (B, C)
        # attention
        x_si_enhance = x_si.clone()
        x_st_enhance = x_st.clone()
        for block in self.transformer:
            x_si_enhance, x_st_enhance, x_c = block(x_si_enhance, x_st_enhance, x_c)
        # aggregate 
        x_si_enhance = torch.mean(x_si_enhance, dim=1)
        x_st_enhance = torch.mean(x_st_enhance, dim=1)
        x_c = torch.mean(x_c, dim=1)
        
        out_m = self.classifier_multimodal(torch.cat([x_si_enhance, x_c, x_st_enhance], dim=1))
        out_i = self.classifier_imaging(torch.cat([x_si_enhance, x_ai], dim=1))
        out_t = self.classifier_tabular(torch.cat([x_st_enhance, x_at], dim=1))

        # return out_m, out_i, out_t, x_si_enhance, torch.mean(x_si,dim=1), x_ai, x_st_enhance, torch.mean(x_st,dim=1), x_at, x_c
        y_hat_m, y_hat_i, y_hat_t, x_si_enhance, x_si, x_ai, x_st_enhance, x_st, x_at, x_c = out_m, out_i, out_t, x_si_enhance, torch.mean(x_si,dim=1), x_ai, x_st_enhance, torch.mean(x_st,dim=1), x_at, x_c

        feat_m = torch.cat((x_si_enhance, x_c, x_st_enhance), dim=1)
        feat_m, feat_i, feat_t = self.project_3features(feat_m, x_ai, x_at)
        loss_ce = self.criterion_mse(y_hat_m[:], batch['label'].unsqueeze(-1)) + self.criterion_mse(y_hat_i[:], batch['label'].unsqueeze(-1)) + self.criterion_mse(y_hat_t[:], batch['label'].unsqueeze(-1))

        loss_clubi = self.CLUB_imaging(x_si, x_ai)
        loss_club_i_est = self.CLUB_imaging.learning_loss(x_si, x_ai)
        loss_club_t = self.CLUB_tabular(x_st, x_at)
        loss_club_t_est = self.CLUB_tabular.learning_loss(x_st, x_at)

        # return feat_i, feat_t, loss_ce, loss_clubi, loss_club_i_est, loss_club_t, loss_club_t_est
        loss_itc, logits, labels = self.criterion_itc(feat_i, feat_t)
        
        alpha = self.alpha
        beta = self.beta
        gamma = self.gamma

        loss = alpha*loss_ce + beta*loss_itc + gamma*(loss_clubi + loss_club_i_est + loss_club_t + loss_club_t_est)

        return y_hat_m, loss

        if self.fusion_type == 'concat':
            fused_latent = torch.cat([tab_latent, pooled], dim=1)
        elif self.fusion_type == 'gate':
            tab_proj = self.tab_proj(tab_latent)
            gate_input = torch.cat([tab_proj, pooled], dim=1)
            gate = torch.sigmoid(self.gate_layer(gate_input))  # (B, cnn_dim)
            fused_latent = gate * pooled + (1 - gate) * tab_proj
        elif self.fusion_type == 'attention':
            cnn_tokens = self.cnn_proj(stacked)
            tab_tokens = self.tab_proj(tab_latent).unsqueeze(1)  # (B, 1, embed_dim)
            tokens = torch.cat([cnn_tokens, tab_tokens], dim=1)
            attn_out, _ = self.attn(tokens, tokens, tokens)            # (B, 1, D)
            fused_latent = attn_out.mean(dim=1)
        elif self.fusion_type == 'attngate':
            cnn_tokens = self.cnn_proj(stacked)
            tab_tokens = self.tab_proj(tab_latent).unsqueeze(1)  # (B, 1, embed_dim)
            tokens = torch.cat([cnn_tokens, tab_tokens], dim=1)
            attn_out, _ = self.attn(tokens, tokens, tokens)            # (B, 1, D)
            attn_pooled = attn_out.mean(dim=1)               # (B, embed_dim)
            gate_input = torch.cat([attn_pooled, tab_tokens.squeeze(1)], dim=1)
            gate = self.gate_mlp(gate_input)                  
            fused_latent = gate * attn_pooled + (1 - gate) * tab_tokens.squeeze(1)
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion_type}")

        out = self.reg_head(fused_latent)
        return out
    def project_3features(self, feat_m=None, feat_i=None, feat_t=None):
        if feat_m is not None:
            feat_m = self.projector_multimodal(feat_m)
            feat_m = F.normalize(feat_m)
        if feat_i is not None:
            feat_i = self.projector_imaging(feat_i)
            feat_i = F.normalize(feat_i)
        if feat_t is not None:
            feat_t = self.projector_tabular(feat_t)
            feat_t = F.normalize(feat_t)
        return feat_m, feat_i, feat_t





class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(MLP, self).__init__()
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.model = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=True),
        )

    def forward(self, x):
        x = self.model(x)
        return x

from lightly.models.modules import SimCLRProjectionHead

class MITransformerLayer(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            mlp_ratio=1.,
            qkv_bias=False,
            qk_scale=None,
            attn_drop=0.,
            proj_drop=0.,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
        ):
        super(MITransformerLayer, self).__init__()
        self.norm1 = norm_layer(dim)

        self.attn = MIAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=proj_drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, out_features=mlp_hidden_dim,act_layer=act_layer, drop=drop_path)

    def forward(self, histology, pathways, global_feature, return_attn = False):
        if return_attn:
            [attn_histology_x, attn_pathways_x, attn_global_x], \
            [attn_histology,attn_pathways,] = self.attn(self.norm1(histology), self.norm1(pathways), self.norm1(global_feature),return_attn)
        else:
            attn_histology_x, attn_pathways_x, attn_global_x = self.attn(self.norm1(histology), self.norm1(pathways), self.norm1(global_feature),return_attn)

        histology = histology + self.drop_path(attn_histology_x)
        pathways = pathways + self.drop_path(attn_pathways_x)
        global_feature = global_feature + self.drop_path(attn_global_x)

        histology = histology + self.drop_path(self.mlp(self.norm2(histology)))
        pathways = pathways + self.drop_path(self.mlp(self.norm2(pathways)))
        global_feature = global_feature + self.drop_path(self.mlp(self.norm2(global_feature)))

        if return_attn:
            return histology, pathways,  global_feature, [attn_histology,attn_pathways]
        else:
            return histology, pathways, global_feature


class CLUBMean(nn.Module):  # Set variance of q(y|x) to 1, logvar = 0. Update 11/26/2022
    def __init__(self, x_dim, y_dim, hidden_size=512):
        # p_mu outputs mean of q(Y|X)
        # print("create CLUB with dim {}, {}, hiddensize {}".format(x_dim, y_dim, hidden_size))

        super(CLUBMean, self).__init__()

        if hidden_size is None:
            self.p_mu = nn.Linear(x_dim, y_dim)
        else:
            self.p_mu = nn.Sequential(nn.Linear(x_dim, int(hidden_size)),
                                      nn.ReLU(),
                                      nn.Linear(int(hidden_size), y_dim))

    def get_mu_logvar(self, x_samples):
        # variance is set to 1, which means logvar=0
        mu = self.p_mu(x_samples)
        return mu, 0

    def forward(self, x_samples, y_samples):

        mu, logvar = self.get_mu_logvar(x_samples)

        # log of conditional probability of positive sample pairs
        positive = - (mu - y_samples) ** 2 / 2.

        prediction_1 = mu.unsqueeze(1)  # shape [nsample,1,dim]
        y_samples_1 = y_samples.unsqueeze(0)  # shape [1,nsample,dim]

        # log of conditional probability of negative sample pairs
        negative = - ((y_samples_1 - prediction_1) ** 2).mean(dim=1) / 2.
        positive = positive.sum(dim=-1)
        negative = negative.sum(dim=-1)
        return (positive - negative).mean()

        # return (positive.sum(dim=-1) - negative.sum(dim=-1)).mean()

    def loglikeli(self, x_samples, y_samples):  # unnormalized loglikelihood
        mu, logvar = self.get_mu_logvar(x_samples)
        return (-(mu - y_samples) ** 2).sum(dim=1).mean(dim=0)

    def learning_loss(self, x_samples, y_samples):
        return - self.loglikeli(x_samples, y_samples)

from typing import Tuple, List
class CLIPLoss(torch.nn.Module):
  """
  Loss function for multimodal contrastive learning based off of the CLIP paper.
  
  Embeddings are taken, L2 normalized and dot product between modalities is calculated to generate a cosine
  similarity between all combinations of subjects in a cross-modal fashion. Tempered by temperature.
  Loss is calculated attempting to match each subject's embeddings between the modalities i.e. the diagonal. 
  """
  def __init__(self, 
               temperature: float,
               lambda_0: float = 0.5) -> None:
    super(CLIPLoss, self).__init__()

    self.temperature = temperature
    self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    if lambda_0 > 1 or lambda_0 < 0:
      raise ValueError('lambda_0 must be a float between 0 and 1.')
    self.lambda_0 = lambda_0
    self.lambda_1 = 1-lambda_0

  def forward(self, out0: torch.Tensor, out1: torch.Tensor, indices: List[int] = None) -> Tuple:
    # normalize the embedding onto the unit hypersphere
    out0 = nn.functional.normalize(out0, dim=1)
    out1 = nn.functional.normalize(out1, dim=1)

    #logits = torch.matmul(out0, out1.T) * torch.exp(torch.tensor(self.temperature))
    logits = torch.matmul(out0, out1.T) / self.temperature
    labels = torch.arange(len(out0), device=out0.device)
    
    loss_0 = self.lambda_0 * self.cross_entropy(logits, labels)
    loss_1 = self.lambda_1 * self.cross_entropy(logits.T, labels)
    loss = loss_0 + loss_1
  
    return loss, logits, labels


class MIAttention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_scale=None,
            attn_drop=0.,
            proj_drop=0.,
    ):
        super(MIAttention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, histology, pathways, global_feature,return_attn = False):
        B,N_histology,C = histology.shape
        _,N_pathways,_ = pathways.shape
        _,N_global,_ = global_feature.shape

        qkv_histology = self.qkv(histology).reshape(B, N_histology, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q_histology, k_histology, v_histology = qkv_histology[0], qkv_histology[1], qkv_histology[2]

        qkv_pathways = self.qkv(pathways).reshape(B, N_pathways, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q_pathways, k_pathways, v_pathways = qkv_pathways[0], qkv_pathways[1], qkv_pathways[2]

        # qkv_global = self.qkv(global_feature).reshape(B, 1, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv_global = self.qkv(global_feature).reshape(B, N_global, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q_global, k_global, v_global = qkv_global[0], qkv_global[1], qkv_global[2]

        # self-attention for modality-specific features
        attn_histology = (q_histology @ k_histology.transpose(-2, -1)) * self.scale
        attn_pathways = (q_pathways @ k_pathways.transpose(-2, -1)) * self.scale

        # cross-attention for modality-common features
        attn_global = (q_global @ torch.cat((k_global,k_histology,k_pathways),dim = 2).transpose(-2, -1)) * self.scale

        attn_histology = attn_histology.softmax(dim=-1)
        attn_pathways = attn_pathways.softmax(dim=-1)
        attn_global = attn_global.softmax(dim=-1)

        attn_histology = self.attn_drop(attn_histology)
        attn_pathways = self.attn_drop(attn_pathways)
        attn_global = self.attn_drop(attn_global)

        attn_histology_x = (attn_histology @ v_histology).transpose(1, 2).reshape(B, N_histology, C)
        attn_pathways_x = (attn_pathways @ v_pathways).transpose(1, 2).reshape(B, N_pathways, C)
        attn_global_x = (attn_global @ torch.cat((v_global,v_histology,v_pathways),dim = 2)).transpose(1, 2).reshape(B, N_global, C)

        attn_histology_x = self.proj(attn_histology_x)
        attn_pathways_x = self.proj(attn_pathways_x)
        attn_global_x = self.proj(attn_global_x)

        attn_histology_x = self.proj_drop(attn_histology_x)
        attn_pathways_x = self.proj_drop(attn_pathways_x)
        attn_global_x = self.proj_drop(attn_global_x)

        if return_attn:
            return [attn_histology_x, attn_pathways_x, attn_global_x], [attn_histology, attn_pathways]
        else:
            return [attn_histology_x, attn_pathways_x, attn_global_x]

class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


'''Disentangled Transformer'''
class Mlp(nn.Module):
    # two mlp, fc-relu-drop-fc-relu-drop
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x