from libs.common import *
import cv2 as cv
import omegaconf


def add_weight_decay(model: nn.Module, weight_decay=1e-5):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if name.endswith("bias") or "norm" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def add_binary_lr_decay_and_weight_decay(model: nn.Module, weight_decay=1e-5, small_lr_layers=[], lr=None, small_lr=None, skip_list=("bias", "norm")):
    decay_small = []
    no_decay_small = []
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights

        is_small = any(name.startswith(enc_name) for enc_name in small_lr_layers)
        is_skip = any(skip_key in name.lower() for skip_key in skip_list)

        if is_small:
            if is_skip:
                no_decay_small.append(param)
            else:
                decay_small.append(param)
        else:
            if is_skip:
                no_decay.append(param)
            else:
                decay.append(param)

    return [
        {"params": decay_small, "lr": small_lr, "weight_decay": weight_decay},
        {"params": no_decay_small, "lr": small_lr, "weight_decay": 0.0},
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]

def convert_to_hparams(cfg: omegaconf.DictConfig, exclude_keys=['knowledgebase']):
    hparams = {}

    def flatten_dict(cfg, prefix=''):
        nonlocal hparams
        
        if isinstance(cfg, (int, float, str, bool)):
            hparams[prefix] = cfg
        elif isinstance(cfg, omegaconf.DictConfig):
            for k, v in cfg.items():
                if k in exclude_keys:
                    continue
                flatten_dict(v, prefix=f"{prefix}.{k}" if prefix else k)
        elif isinstance(cfg, list):
            for i, item in enumerate(cfg):
                flatten_dict(item, prefix=f"{prefix}{i}.")

    flatten_dict(cfg, prefix='')
    return hparams

def set_seed(seed: int = 0, benchmark: bool = True, deterministic: bool = False, strict_deterministic: bool = False, warn_only: bool = False, logger:logging.Logger=None, **kwargs):
    """
    Fix the seed for reproducibility
    Args:
        seed: Seed value
    Note:
        For full reproducibility with DataLoader (with num_workers > 0),
        you must also set 'worker_init_fn' and 'generator' when creating DataLoader.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # for current GPU
    torch.cuda.manual_seed_all(seed)  # for multi-GPUs
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(strict_deterministic, warn_only=warn_only)
    if logger is not None:
        logger.info(f"Set seed to {seed}", main_process_only=False)

    if kwargs['load_rng_state']:
        load_rng_state(kwargs['rng_state_path'], logger=logger)

def load_rng_state(rng_state_path: str, logger: logging.Logger = None):
    states_paths = sorted(glob(rng_state_path))
    if len(states_paths) == 0:
        raise FileNotFoundError(f"Random states file not found at {rng_state_path}")
    random_states = torch.load(states_paths[0], weights_only=False)
    random.setstate(random_states['random_state'])
    np.random.set_state(random_states['numpy_random_seed'])
    torch.random.set_rng_state(random_states['torch_manual_seed'])
    if logger is not None:
        logger.info(f"Loaded random states from {states_paths[0]}", main_process_only=False)
    if torch.cuda.is_available():
        for device_cnt, states_path in zip(range(torch.cuda.device_count()), states_paths):
            random_states_for_device = torch.load(states_path, weights_only=False)
            if logger is not None and torch.sum(random_states_for_device['torch_cuda_manual_seed'][device_cnt]) == 0:
                logger.warning(f"torch_cuda_manual_seed for device cuda:{device_cnt} is all zeros, this may cause issues with reproducibility", main_process_only=False)
            torch.cuda.set_rng_state(random_states_for_device['torch_cuda_manual_seed'][device_cnt], device=f"cuda:{device_cnt}")
            if logger is not None:
                logger.info(f"Loaded random states for device=cuda:{device_cnt} from {states_path}", main_process_only=False)

def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == np.inf:
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    return total_norm

def add_weight_decay(model: nn.Module, weight_decay=1e-5, skip_list=()):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {'params': no_decay, 'weight_decay': 0.},
        {'params': decay, 'weight_decay': weight_decay}]

def create_grad_cam(model, x, y, mask):
    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], requires_grad=False) # TODO: norm for visionfm
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], requires_grad=False) # TODO: norm for visionfm

    # Visualize the input data
    data = torch.einsum('nchw->nhwc', x).cpu()

    # Visualize the 
    y = model.unpatchify(y) # [B, 196, 3072] -> [B, 3, 448, 448]
    y = torch.einsum('nchw->nhwc', y).detach().cpu() # [B, 448, 448, 3]

    # visualize the mask
    mask = mask.detach().unsqueeze(-1).repeat(1, 1, model.patch_embed.patch_size[0]**2*model.dec_patch_scale*model.dec_patch_scale *3)  # (N, H*W, p*p*3)
    mask = model.unpatchify(mask)  # 1 is removing, 0 is keeping
    mask = torch.einsum('nchw->nhwc', mask).detach().cpu()

    # masked image
    im_masked = data * (1 - mask)

    # MAE reconstruction pasted with visible patches
    im_paste = data * (1 - mask) + y * mask

    # make the plt figure larger
    concat_candidates = []
    for i in range(y.shape[0]):
        img_origin = torch.clip((data[i] * IMAGENET_STD + IMAGENET_MEAN) * 255, 0, 255).int().numpy().astype(np.uint8)
        img_origin = cv.putText(img_origin.copy(), 'Origin', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        img_masked = torch.clip((im_masked[i] * IMAGENET_STD + IMAGENET_MEAN) * 255, 0, 255).int().numpy().astype(np.uint8)
        img_masked = cv.putText(img_masked.copy(), 'Masked', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        img_y_reconstruction = torch.clip((y[i] * IMAGENET_STD + IMAGENET_MEAN) * 255, 0, 255).int().numpy().astype(np.uint8)
        img_y_reconstruction = cv.putText(img_y_reconstruction.copy(), 'Recon', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        img_paste_rec_visible = torch.clip((im_paste[i] * IMAGENET_STD + IMAGENET_MEAN) * 255, 0, 255).int().numpy().astype(np.uint8)
        img_paste_rec_visible = cv.putText(img_paste_rec_visible.copy(), 'Recon+Visible', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        img_concat = cv.hconcat([img_origin, img_masked, img_y_reconstruction, img_paste_rec_visible])
        concat_candidates.append(img_concat)
    
    return np.stack(concat_candidates, axis=0)

def create_segmentation(x, pred, y, max_batch_size=8):
    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], requires_grad=False) # TODO: norm for visionfm
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], requires_grad=False) # TODO: norm for visionfm
    VISIONFM_CFP_MEAN = torch.tensor([0.423737496137619, 0.2609460651874542, 0.128403902053833], requires_grad=False)
    VISIONFM_CFP_STD = torch.tensor([0.29482534527778625, 0.20167365670204163, 0.13668020069599152], requires_grad=False)
    VISIONFM_OCT_MEAN = torch.tensor([0.21091926, 0.21091926, 0.21091919], requires_grad=False)
    VISIONFM_OCT_STD = torch.tensor([0.17598894, 0.17598891, 0.17598893], requires_grad=False)

    # Visualize the input data
    x = torch.einsum('nchw->nhwc', x).cpu()
    y = torch.einsum('nchw->nhwc', y).cpu()
    pred = torch.einsum('nchw->nhwc', pred).cpu()

    # make the plt figure larger
    concat_candidates = []
    for i in range(min(y.shape[0], max_batch_size)):
        img_origin = torch.clip((x[i] * VISIONFM_CFP_STD + VISIONFM_CFP_MEAN) * 255, 0, 255).int().numpy().astype(np.uint8)
        img_origin = cv.putText(img_origin.copy(), 'Origin', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        pred_segment = torch.clip((pred[i]) * 255, 0, 255).int().numpy().astype(np.uint8)
        pred_segment = cv.putText(pred_segment.copy(), 'predicted_segm', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        seg_origin = torch.clip((y[i]) * 255, 0, 255).int().numpy().astype(np.uint8)
        seg_origin = cv.putText(seg_origin.copy(), 'Ground-Truth', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        img_concat = cv.hconcat([img_origin, cv.cvtColor(pred_segment, cv.COLOR_GRAY2BGR), cv.cvtColor(seg_origin, cv.COLOR_GRAY2BGR)])
        concat_candidates.append(img_concat)
    
    return np.stack(concat_candidates, axis=0)


# Ref: https://github.dev/rmaphoh/RETFound_MAE/blob/91915d6a141061358ecaacea758cbb8e28333933/util/lr_sched.py#L8-L20
class CosineAnnealingWithWarmup:
    def __init__(self, optimizer, base_lr, min_lr, warmup_epochs, total_epochs):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.last_epoch = -1  # Optional, for logging or tracking

    def step(self, epoch):
        self.last_epoch = epoch
        if epoch < self.warmup_epochs:
            lr = self.base_lr * epoch / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            scale = param_group.get("lr_scale", 1.0)
            param_group["lr"] = lr * scale

        return lr  # Optional: useful for logging

    def get_last_lr(self):
        # Returns current learning rates (e.g., for logging)
        return [group['lr'] for group in self.optimizer.param_groups]

class GradualUnfreeze:
    def __init__(self, layer_groups: list, num_epochs: int):
        self.layer_groups = layer_groups
        self.num_epochs = num_epochs
        self.frozen = [True] * len(layer_groups)

        for group in self.layer_groups:
            for p in group.parameters():
                p.requires_grad = False
    
    def step(self, epoch: int):
        stage = min(epoch // (self.num_epochs // len(self.layer_groups)), len(self.layer_groups) - 1)

        for i in range(stage + 1):
            if self.frozen[i]:
                for p in self.layer_groups[i].parameters():
                    p.requires_grad = True
                self.frozen[i] = False

from scipy.stats import pearsonr
import seaborn as sns
import matplotlib.pyplot as plt
from libs.common import *


def get_evaluation_metrics2(preds, targets, filename):
    # Data
    plt.figure()
    sns.set(style="white", palette="colorblind")
    palette = sns.color_palette("colorblind", 10)

    # Create a jointplot with regression lines
    g = sns.jointplot(x=np.array([p for p in preds] + [70]).squeeze(), y=np.array([p for p in targets] + [70]).squeeze(), kind="reg", height=8, ratio=5, scatter_kws={"alpha": 0.3}, marginal_kws=dict(bins=15, fill=True), color=palette[0])
    # g.plot_joint(sns.kdeplot, color=palette[2], fill=True, zorder=10, levels=10, log_scale=False, alpha=0.3)

    # Calculate the correlation coefficient and p-value
    r, p = pearsonr(targets, preds)

    from scipy.stats import linregress
    stats = linregress(np.array([p for p in preds] + [70]).squeeze(), np.array([p for p in targets] + [70]).squeeze())
    stats.pvalue
    print('P-value: ', p, stats.pvalue)

    # Add the text annotation
    # optimal_x = np.mean(pred_list)
    # optimal_y = np.max(target_list) - 0.5

    # g.ax_joint.text(2, 20, f'R={r:.2f}; p<0.05', fontsize=25, color="black")

    # Set axis labels

    # Set the background color to light gray
    # g.ax_joint.patch.set_facecolor('lightgray')

    # Ensure the axes have the same unit and length
    max_lim = 0.75
    min_lim = 0.0
    # g.ax_joint.set_xlim(target_list.min(), target_list.max())
    # g.ax_joint.set_ylim(pred_list.min(), pred_list.max())
    g.ax_joint.set_xlim(0, 70)
    g.ax_joint.set_ylim(0, 70)
    # g.ax_joint.set_ylim(pred_list.max(), pred_list.min())

    # Add the x=y dotted line
    # g.ax_joint.plot([target_list.min(), target_list.max()], [pred_list.max(), pred_list.min()], linestyle="--", color="gray")
    # g.ax_joint.plot([target_list.min(), target_list.max()], [pred_list.min(), pred_list.max()], linestyle="--", color="gray")
    g.ax_joint.plot([0, 70], [0, 70], linestyle="--", color="gray")

    # Add the grid with white dotted lines
    g.ax_joint.grid(True, linestyle=':', linewidth=2.5, color='lightgray')
    g.ax_joint.xaxis.set_major_locator(plt.MultipleLocator(5))
    # g.ax_joint.yaxis.set_major_locator(plt.MultipleLocator(10))
    g.ax_joint.yaxis.set_major_locator(plt.MultipleLocator(5))
    g.set_axis_labels("Prediction", "Ground-Truth (Biopsy 1st)", fontsize=20)
    g.ax_joint.tick_params(axis='x', labelsize=20)
    g.ax_joint.tick_params(axis='y', labelsize=20)
    os.makedirs(dirname(filename), exist_ok=True)
    plt.savefig(join(f'{filename}.png'), dpi=600, bbox_inches='tight')
    plt.close()

def get_sampling_weights(dataset):
    labels = [l['biopsy_1st'] for l in dataset.data] # TODO: argument 할것
    bin_edges = np.histogram_bin_edges(labels, bins=70)
    bin_indices = np.digitize(labels, bins=bin_edges, right=True)
    bin_weights = 1.0 / (np.bincount(bin_indices, minlength=70) + 1e-6)
    sample_weights = bin_weights[bin_indices]
    return sample_weights