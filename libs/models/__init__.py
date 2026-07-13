from functools import partial
import torch.nn as nn
import timm.models
from libs.transform import ToTensorTabular, FilterNonTensor


def inception_v3(in_chans, num_classes, global_pool, pretrained, **kwargs):
    model = timm.models.inception_v3(pretrained=pretrained, in_chans=in_chans, num_classes=num_classes, global_pool=global_pool)
    return model

def inception_v4(in_chans, num_classes, global_pool, pretrained, **kwargs):
    model = timm.models.inception_v4(pretrained=pretrained, in_chans=in_chans, num_classes=num_classes, global_pool=global_pool)
    return model

def resnet_50(in_chans, num_classes, global_pool, pretrained, **kwargs):
    model = timm.models.resnet.resnet50(pretrained=pretrained, in_chans=in_chans, num_classes=num_classes, global_pool=global_pool)
    return model

def resnet_101(in_chans, num_classes, global_pool, pretrained, **kwargs):
    model = timm.models.resnet.resnet101(pretrained=pretrained, in_chans=in_chans, num_classes=num_classes, global_pool=global_pool)
    return model

def diff_unet_3d(**kwargs):
    from libs.models.diff_unet import DiffusionModelUNetAnisoRegression
    model = DiffusionModelUNetAnisoRegression(
        spatial_dims=3,
        in_channels=8,
        out_channels=8,
        num_channels=[128, 128, 256, 512],
        attention_levels=[False, False, False, True],
        num_head_channels=[0, 0, 0, 32],
        norm_num_groups=32,
        use_flash_attention=True,
        iso_conv_down=[False, False, False, None],
        iso_conv_up=[False, False, False, None],
        num_res_blocks=2,
        with_conditioning=False,
        use_self_attn=kwargs.get('use_self_attn', False),
    )
    return model

def diff_unet_3d_with_tftrans(**kwargs):
    from libs.models.diff_unet import DiffusionModelUNetAnisoRegressionWithFTTransformer
    model = DiffusionModelUNetAnisoRegressionWithFTTransformer(
        spatial_dims=3,
        in_channels=8,
        out_channels=8,
        num_channels=[128, 128, 256, 512],
        attention_levels=[False, False, False, True],
        num_head_channels=[0, 0, 0, 32],
        norm_num_groups=32,
        use_flash_attention=True,
        iso_conv_down=[False, False, False, None],
        iso_conv_up=[False, False, False, None],
        num_res_blocks=2,
        with_conditioning=False,
        use_self_attn=kwargs.get('use_self_attn', False),
        tabular_num_categories=kwargs['tabular_num_categories'],
        tabular_continuous=kwargs['tabular_continuous'],
        tabular_dims=kwargs['tabular_dims'],
        fusion_type=kwargs['fusion_type'],
        num_classes=kwargs['num_classes'],
    )
    return model

def diff_unet_3d_with_STiL(**kwargs):
    from libs.models.diff_unet import DiffusionModelUNetAnisoRegressionWithSTiL
    model = DiffusionModelUNetAnisoRegressionWithSTiL(
        spatial_dims=3,
        in_channels=8,
        out_channels=8,
        num_channels=[128, 128, 256, 512],
        attention_levels=[False, False, False, True],
        num_head_channels=[0, 0, 0, 32],
        norm_num_groups=32,
        use_flash_attention=True,
        iso_conv_down=[False, False, False, None],
        iso_conv_up=[False, False, False, None],
        num_res_blocks=2,
        with_conditioning=False,
        use_self_attn=kwargs.get('use_self_attn', False),
        tabular_num_categories=kwargs['tabular_num_categories'],
        tabular_continuous=kwargs['tabular_continuous'],
        tabular_dims=kwargs['tabular_dims'],
        fusion_type=kwargs['fusion_type'],
        tabular_model=kwargs['tabular_model'],
        alpha=kwargs['alpha'],
        beta=kwargs['beta'],
        gamma=kwargs['gamma'],
    )
    return model