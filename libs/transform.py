import torch, numpy as np, pandas as pd, monai.transforms
from monai.utils.enums import InterpolateMode
import pywt, ptwt


class ToTensorTabular:
    def __init__(self, label_type: str, norm_type: str, norm_manifest_path:str, label_key: str, label_aug: str):
        self.label_cols = ['biopsy_1st', 'biopsy_1st_macro', 'biopsy_1st_micro', 'biopsy_avg', 'biopsy_avg_macro', 'biopsy_avg_micro']
        self.categorical_cols = ['sex', 'alcohol', 'dm', 'htn']
        self.numerical_cols = ['age', 'ast', 'alt', 'protein', 'albumin', 'cholesterol', 'glucose', 'ct_biopsy_date_delta'] + self.label_cols
        self.norm_type = norm_type
        self.sex_map = {'M': 0, 'F': 1}
        self.alcohol_map = {
            'no-drinking': 0,
            'past-drinking': 1,
            'mild to moderate drinking': 2,
            'heavy drinking': 3,
            'unknown': -1,
        }
        self.label_key = label_key
        self.label_aug = label_aug
        self.label_type = label_type

        df = pd.read_csv(norm_manifest_path)
        self.mean_std_dict = {
            col: {
                'mean': df[col].mean(),
                'std': df[col].std()
            }
            for col in self.numerical_cols
        }
        self.num_categories = {col: len(df[col].unique()) for col in self.categorical_cols}

    def __call__(self, data):
        d = dict(data)

        if self.label_type == 'classification':
            d['label'] = torch.tensor(
                0 if d[self.label_key] < 5 else 1 if d[self.label_key] < 33 else 2 if d[self.label_key] < 66 else 3,
                dtype=torch.int64
            )

        for key in self.categorical_cols + self.numerical_cols:
            if key in d:
                if isinstance(d[key], str):
                    if key == 'sex':
                        d[key] = torch.tensor(self.sex_map.get(d[key], -1), dtype=torch.int64)
                    elif key == 'alcohol':
                        d[key] = torch.tensor(self.alcohol_map.get(d[key], -1), dtype=torch.int64)
                    else:
                        raise ValueError(f"Unknown key: {key}")
                else:
                    if key in self.label_cols:
                        if self.label_aug:
                            d[key] = np.clip(d[key] + np.random.uniform(-3, 3, size=np.array(d[key]).shape), a_min=0, a_max=70)
                        if self.norm_type == 'divide_by_70':
                            d[key] = torch.tensor(d[key]/70, dtype=torch.float32)
                    else:
                        if key in self.numerical_cols:
                            mean = self.mean_std_dict[key]['mean']
                            std = self.mean_std_dict[key]['std'] or 1e-8
                            d[key] = torch.tensor((d[key] - mean) / std, dtype=torch.float32)
                        else:
                            d[key] = torch.tensor(d[key], dtype=torch.float32)
        if self.label_type == 'regression':
            d['label'] = d[self.label_key]
       
        return d

def build_transform(strategy: str, args=None, **kwargs) -> monai.transforms.Compose:
    if strategy == "LiverSpleen-resize256":
        tfs = [
            monai.transforms.LoadImaged(keys=['image'], ensure_channel_first=True),
            monai.transforms.RandSpatialCropd(keys=['image'], roi_size=[512,512,32], random_size=False),
            monai.transforms.SpatialPadd(keys=['image'], spatial_size=[512,512,32], method='symmetric', mode='constant', constant_values=-1024),
            monai.transforms.Resized(keys=['image'], spatial_size=(256,256,32), size_mode='all', mode=InterpolateMode.AREA),
            monai.transforms.ScaleIntensityRanged(keys=['image'], a_min=-45.0, a_max=105.0, b_min=0.0, b_max=1.0, clip=True),
            ToTensorTabular(label_type=kwargs['label_type'], norm_type='divide_by_70', norm_manifest_path=kwargs['norm_manifest_path'], label_key=kwargs['label_key'], label_aug=kwargs['label_aug']),
            FilterNonTensor(),
        ]
    elif strategy == "LiverSpleen-resize256-rotate-zoom":
        tfs = [
            monai.transforms.LoadImaged(keys=['image'], ensure_channel_first=True),
            monai.transforms.RandSpatialCropd(keys=['image'], roi_size=[512,512,32], random_size=False),
            monai.transforms.SpatialPadd(keys=['image'], spatial_size=[512,512,32], method='symmetric', mode='constant', constant_values=-1024),
            monai.transforms.Resized(keys=['image'], spatial_size=(256,256,32), size_mode='all', mode=InterpolateMode.AREA),
            monai.transforms.ScaleIntensityRanged(keys=['image'], a_min=-45.0, a_max=105.0, b_min=0.0, b_max=1.0, clip=True),
            monai.transforms.RandRotated(keys=['image'], range_x=0.0, range_y=0.0, range_z=(-np.deg2rad(15), np.deg2rad(15)), prob=1.0, keep_size=True, mode='bilinear', padding_mode='border', align_corners=False),
            monai.transforms.RandZoomd(keys=['image'], min_zoom=1.0, max_zoom=1.3, mode=InterpolateMode.NEAREST, prob=1.0),
            # monai.transforms.RandGaussianSharpend(keys=["image"], prob=0.5, alpha=(1, 3)),
            ToTensorTabular(label_type=kwargs['label_type'], norm_type='divide_by_70', norm_manifest_path=kwargs['norm_manifest_path'], label_key=kwargs['label_key'], label_aug=kwargs['label_aug']),
            FilterNonTensor(),
        ]
    elif strategy == "LiverSpleen-resize256-rotate-zoom-affine":
        tfs = [
            monai.transforms.LoadImaged(keys=['image'], ensure_channel_first=True),
            monai.transforms.RandSpatialCropd(keys=['image'], roi_size=[512,512,32], random_size=False),
            monai.transforms.SpatialPadd(keys=['image'], spatial_size=[512,512,32], method='symmetric', mode='constant', constant_values=-1024),
            monai.transforms.Resized(keys=['image'], spatial_size=(256,256,32), size_mode='all', mode=InterpolateMode.AREA),
            monai.transforms.ScaleIntensityRanged(keys=['image'], a_min=-45.0, a_max=105.0, b_min=0.0, b_max=1.0, clip=True),
            monai.transforms.RandRotated(keys=['image'], range_x=0.0, range_y=0.0, range_z=(-np.deg2rad(10), np.deg2rad(10)), prob=1.0, keep_size=True, mode='bilinear', padding_mode='border', align_corners=False),
            monai.transforms.RandZoomd(keys=['image'], min_zoom=1.0, max_zoom=1.2, mode=InterpolateMode.NEAREST, prob=1.0),
            monai.transforms.RandAffined(keys=['image'], shear_range=(0.1, 0.1), prob=1.0, mode='bilinear', padding_mode='zeros'),
            ToTensorTabular(label_type=kwargs['label_type'], norm_type='divide_by_70', norm_manifest_path=kwargs['norm_manifest_path'], label_key=kwargs['label_key'], label_aug=kwargs['label_aug']),
            FilterNonTensor(),
        ]
    else:
        raise ValueError(f"Invalid transform key: {strategy}")

    return monai.transforms.Compose(tfs)

class FilterNonTensor:
    def __call__(self, data):
        d = dict(data)

        for key in list(d.keys()):
            if not isinstance(d[key], (torch.Tensor,)):
                del d[key]
        return d

def wavelet_transform(image: torch.Tensor, wavelet: str = 'haar', level: int = 1, mode: str = 'zero') -> torch.Tensor:
    """
    Apply wavelet transform to the input image.
    
    Args:
        image (torch.Tensor): Input image tensor.
        wavelet (str): Wavelet type to use for transformation.
        level (int): Level of decomposition.
    
    Returns:
        torch.Tensor: Transformed image tensor.
    """
    coeffs3 = ptwt.wavedec3(image, pywt.Wavelet(wavelet), level=level, mode=mode)
    return torch.cat((coeffs3[0], *coeffs3[1].values()), dim=1)
