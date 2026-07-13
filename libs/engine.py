from libs.common import *
from typing import Iterable
import torch, torch.nn as nn, accelerate, SimpleITK as sitk, torchmetrics
from tqdm.auto import tqdm
from libs.transform import wavelet_transform
import torch.nn.functional as F
# from captum.attr import IntegratedGradients
import matplotlib.pyplot as plt


class ModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_img, x_categ, x_numer) -> torch.Tensor:

        tab_output = self.model(
            x_categ.long(),
            x_numer,
            return_latent=True)
        return tab_output


class Engine:
    def __init__(self, accelerator:accelerate.Accelerator, model:nn.Module|nn.parallel.DistributedDataParallel, criterion:str, optimizer:torch.optim.Optimizer=None, scheduler:torch.optim.lr_scheduler.LRScheduler=None, unfreezer=None, num_classes=None, **kwargs):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.accelerator = accelerator
        self.kwargs = kwargs
        self.unfreezer = unfreezer

        self.criterion = nn.__dict__[criterion]()
        self.labels = torchmetrics.CatMetric(sync_on_compute=True).to(accelerator.device)
        self.logits = torchmetrics.CatMetric(sync_on_compute=True).to(accelerator.device)
        self.loss = torchmetrics.MeanMetric(sync_on_compute=True).to(accelerator.device)

        if num_classes == 1:
            self.metrics = torchmetrics.MetricCollection({
                'MSE': torchmetrics.MeanSquaredError(sync_on_compute=True).to(accelerator.device),
                'MAE': torchmetrics.MeanAbsoluteError(sync_on_compute=True).to(accelerator.device),
                'R2': torchmetrics.R2Score(sync_on_compute=True).to(accelerator.device),
            }).to(accelerator.device)
        else:
            self.metrics = torchmetrics.MetricCollection({
                "Accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=num_classes).to(accelerator.device),
                "Precision": torchmetrics.Precision(task="multiclass", num_classes=num_classes, average="macro").to(accelerator.device),
                "Recall": torchmetrics.Recall(task="multiclass", num_classes=num_classes, average="macro").to(accelerator.device),
                "F1": torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average="macro").to(accelerator.device),
            }).to(accelerator.device)
        self.tabular_cat=['sex','alcohol','htn','dm']
        self.tabular_con=['age','ast','alt','protein','albumin','cholesterol','glucose','biopsy_1st']
        self.num_classes = num_classes

    def train(self, dataloader: Iterable, **kwargs):
        self.model.train()
        loss_ema = None

        progress_bar:Iterable = tqdm(dataloader, disable=not self.accelerator.is_main_process, desc='Train :: Initialize dataloader...', dynamic_ncols=True)
        for i, batch in enumerate(progress_bar):

            # Check if nan values are present in the batch
            if torch.isnan(batch['image']).any() or torch.isinf(batch['image']).any() or torch.isnan(batch['label']).any() or torch.isinf(batch['label']).any():
                raise ValueError(f"Batch {i} in epoch {kwargs['epoch']} contains NaN or Inf values in the image tensor.")

            # Wavelet transform on CUDA
            if self.kwargs['use_wavelet']:
                batch['image_wavelet'] = wavelet_transform(batch['image'], wavelet='haar', level=1, mode='zero')
            # Collate tabular data
            # categ = torch.cat([batch[c].unsqueeze(-1).to('cuda') for c in self.tabular_cat], dim=1).long()
            # cont = torch.cat([batch[c].unsqueeze(-1).to('cuda') for c in self.tabular_con], dim=1).float()

            with self.accelerator.accumulate(self.model):

                if self.kwargs['model_arch'] == 'diff_unet_3d_with_STiL':
                    logit, loss = self.model(batch)
                else:
                    if 'inception' in self.kwargs['model_arch'] or 'resnet' in self.kwargs['model_arch']:
                        logit = self.model(batch['image'])
                    else:
                        logit = self.model(batch)
                    loss = self.criterion(logit, batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])

                if loss.isnan().any() or loss.isinf().any():
                    raise ValueError(f"Loss is NaN or Inf at batch {i} in epoch {kwargs['epoch']}. Logit: {logit}, Label: {batch['label']}")

                self.accelerator.backward(loss)

                if self.kwargs['clip_grad'] and self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=1.0, norm_type=2)

                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step(epoch=kwargs['epoch'] + i/len(dataloader)) # we use a per iteration (instead of per epoch) lr scheduler

                # Update EMA model
                if self.accelerator.sync_gradients:
                    self.accelerator.wait_for_everyone()
                    mean_loss = self.accelerator.reduce(loss, reduction="mean")
                    if self.kwargs['ema'] is not None and self.accelerator.is_main_process:
                        self.kwargs['ema'].update()
                        if loss_ema is None:
                            loss_ema = mean_loss.item()
                        else:
                            loss_ema = 0.95 * loss_ema + 0.05 * mean_loss.item()

            self.accelerator.log({
                'train/lr': self.optimizer.param_groups[0]['lr'],
                'train/loss': loss.item(),
                'train/loss_ema': loss_ema,
            }, step=kwargs['epoch']*len(dataloader) + i)

            progress_bar.set_description(f"Train :: Epoch: {kwargs['epoch']+1}/{self.kwargs['epochs']}, LR: {self.optimizer.param_groups[0]['lr']:.6f}, Loss: {loss.item():.4f}")

    def valid(self, dataloader: Iterable, **kwargs):
        self.model.eval()
        self.logits.reset()
        self.labels.reset()
        self.loss.reset()
        self.metrics.reset()

        # with torch.no_grad():
        #     data = [batch for batch in dataloader][:2]

        #     x_img = torch.cat([wavelet_transform(d[k], wavelet='haar', level=1, mode='zero') for k in ['image'] for d in data], dim=0)
        #     x_categ = torch.cat([torch.stack([d[k] for k in self.model.tabular_num_categories], dim=-1) for d in data], dim=0).long()
        #     x_numer = torch.cat([torch.stack([d[k] for k in self.model.tabular_continuous], dim=-1) for d in data], dim=0)
        #     x_img_baseline = torch.zeros_like(x_img)
        #     x_categ_baseline = torch.zeros_like(x_categ)
        #     x_numer_baseline = x_numer.mean(dim=0, keepdim=True).repeat(x_numer.shape[0], 1)

        #     model_wrapper = ModelWrapper(self.model)
        #     ig = IntegratedGradients(model_wrapper)
        #     attributions, delta = ig.attribute(
        #         inputs=(x_img, x_categ, x_numer),
        #         baselines=(x_img_baseline, x_categ_baseline, x_numer_baseline),
        #         target=None, # regression
        #         return_convergence_delta=True
        #     )

        num_features = len(self.model.tabular_num_categories) + len(self.model.tabular_continuous)
        feature_sum = torch.zeros(num_features)
        count = 0

        with torch.no_grad():
            progress_bar:Iterable = tqdm(dataloader, disable=not self.accelerator.is_main_process, desc='Valid :: Initialize dataloader...', dynamic_ncols=True)
            for i, batch in enumerate(progress_bar):

                # Wavelet transform on CUDA
                if self.kwargs['use_wavelet']:
                    batch['image_wavelet'] = wavelet_transform(batch['image'], wavelet='haar', level=1, mode='zero')

                if self.kwargs['model_arch'] == 'diff_unet_3d_with_STiL':
                    if kwargs['ema_eval']:
                        model = self.kwargs['ema'].model
                        logit, loss = model(batch)
                    else:
                        logit, loss = model(batch)

                    self.logits.update(torch.clip(logit.detach(), 0.0, 1.0))
                    self.labels.update(batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])
                    self.loss.update(loss.item())
                    self.metrics.update(torch.clip(logit.detach(), 0.0, 1.0), batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])
                else:
                    if kwargs['ema_eval']:
                        if 'inception' in self.kwargs['model_arch'] or 'resnet' in self.kwargs['model_arch']:
                            logit = self.kwargs['ema'].model(batch['image'])
                        else:
                            logit = self.kwargs['ema'].model(batch) # batch['image'] if not self.kwargs['use_wavelet'] else batch['image_wavelet']
                    else:
                        # logit = self.model(batch) # batch['image'] if not self.kwargs['use_wavelet'] else batch['image_wavelet']
                        if 'inception' in self.kwargs['model_arch'] or 'resnet' in self.kwargs['model_arch']:
                            logit = self.model(batch['image'])
                        else:
                            logit = self.model(batch)
                    loss = self.criterion(logit, batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])

                    self.logits.update(torch.clip(logit.detach(), 0.0, 1.0))
                    self.labels.update(batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])
                    self.loss.update(loss.item())
                    self.metrics.update(torch.clip(logit.detach(), 0.0, 1.0), batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'])

                          
                                    
                if self.kwargs['model_explain']:
                    os.makedirs(kwargs['filename'], exist_ok=True)
                    with open(join(kwargs['filename'], f"label_preds-{kwargs['stage']}-device{self.accelerator.process_index}.txt"), 'a') as f:
                        for fname, label, pred in zip(batch['image'].meta['filename_or_obj'], batch['label'].unsqueeze(-1) if self.num_classes == 1 else batch['label'], logit.detach()):
                            f.write(f"{basename(fname)}\t{label.item()}\t{pred.item() if self.num_classes == 1 else torch.argmax(torch.softmax(pred, dim=-1), dim=-1).item()}\n")
                # feature importance based on attention score
                tab_attn = self.model(batch, attnmap=True)
                attn_mean = tab_attn.mean(dim=2) # mean head
                attn_last = attn_mean[-1] # last layer
                # tokens = ['[CLS]'] + list(self.model.tabular_num_categories) + list(self.model.tabular_continuous)
                cls_attn = attn_last[:, 0, 1:]   # [batch, num_features]
                # # feature_importance = cls_attn.mean(dim=0)  # [num_features]

                feature_sum += cls_attn.sum(dim=0).cpu()               # feature별 합
                count += cls_attn.shape[0]                       # 배치 내 sample 수

                # values = feature_importance.detach().cpu().numpy()
                # labels = tokens[1:]  # [CLS] 제외
                # sorted_idx = np.argsort(values)[::-1]
                # values_sorted = values[sorted_idx]
                # labels_sorted = [labels[i] for i in sorted_idx]

                # Occ Sens
                # occ_sens = monai.visualize.OcclusionSensitivity(self.model, mask_size=5, n_batch=batch['image'].shape[0], activate=False)
                # occ_sens_b_box = [-1, -1, -1, -1, -1, -1]
                # sensitivity_im, most_probable_class = occ_sens(x=batch['image_wavelet' if self.kwargs['use_wavelet'] else 'image'], b_box=occ_sens_b_box, **batch)
                # sensitivity_im_batch = sensitivity_im

                # os.makedirs(kwargs['filename'], exist_ok=True)
                # for i, sens in enumerate(sensitivity_im_batch):
                #     sens = sens.squeeze(0)
                #     sens = sens.permute(2, 1, 0)
                #     sens = sitk.GetImageFromArray(sens.cpu())
                #     sitk.WriteImage(sens, join(kwargs['filename'], f"OcclusionSensitivity-{kwargs['stage']}-{basename(batch['image'].meta['filename_or_obj'][i])}.nii.gz"))

                progress_bar.set_description(f"Valid :: Epoch: {kwargs['epoch']+1}/{self.kwargs['epochs']}, Loss: {loss.item():.4f}")

            if self.num_classes == 1:
                self.accelerator.log({ # 한번만 로그 찍히게해야하지 않나.. 근데 왜 두번 찍으면 바뀌지..?
                    f"{kwargs['stage']}/loss": self.loss.compute(),
                    **{f"{kwargs['stage']}/" + k:v.compute() for k, v in self.metrics.items()},
                    f"{kwargs['stage']}/CCC": torchmetrics.functional.concordance_corrcoef(self.logits.compute()*100, self.labels.compute()*100).item(),
                }, step=kwargs['epoch'])
            else:
                self.accelerator.log({ # 한번만 로그 찍히게해야하지 않나.. 근데 왜 두번 찍으면 바뀌지..?
                    f"{kwargs['stage']}/loss": self.loss.compute(),
                    **{f"{kwargs['stage']}/" + k:v.compute() for k, v in self.metrics.items()},
                }, step=kwargs['epoch'])

            self.accelerator.wait_for_everyone()

        
        if self.kwargs['model_explain']:
            if self.accelerator.is_main_process:
                if self.num_classes == 1:
                    from libs.misc import get_evaluation_metrics2
                    get_evaluation_metrics2(self.logits.compute().cpu().numpy().squeeze()*70, self.labels.compute().cpu().numpy().squeeze()*70, filename=join(kwargs['filename'], f"scatterplot-{kwargs['stage']}"))


        feature_importance = feature_sum / count           # [num_features]
        
        values = feature_importance.detach().cpu().numpy()
        labels = list(self.model.tabular_num_categories) + list(self.model.tabular_continuous)
        display_name_map = {
            'age': 'Age',
            'sex': 'Sex',
            'alcohol': 'Alcohol',
            'dm': 'DM',
            'htn': 'HTN',
            'protein': 'Protein',
            'ast': 'AST',
            'alt': 'ALT',
            'cholesterol': 'Cholesterol',
            'albumin': 'Albumin',
            'glucose': 'Glucose',
        }
        labels = [display_name_map.get(label, label.replace('_', ' ').title()) for label in labels]
        sorted_idx = np.argsort(values)[::1]
        values_sorted = values[sorted_idx]
        labels_sorted = [labels[i] for i in sorted_idx]


        plt.barh(labels_sorted, values_sorted, color='skyblue')
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        # # plt.xticks(rotation=30)
        plt.xlim(0.06, 0.1)
        plt.grid(axis='x', linestyle='--', alpha=1.0)  # x축 격자만, 점선, 투명도 조절
        plt.tight_layout()
        plt.savefig(f"feature_importance-{kwargs['stage']}.png")
        plt.close()

        # Grad-CAM
        # from pytorch_grad_cam import GradCAM
        # from pytorch_grad_cam.utils.image import show_cam_on_image
        # import matplotlib.pyplot as plt, torch.nn.functional as F

        # cam = GradCAM(model=self.accelerator.unwrap_model(self.model), target_layers=[self.accelerator.unwrap_model(self.model).middle_block.resnet_2.conv2])
        
        # batch = next(iter(dataloader))
        # if self.kwargs['use_wavelet']:
        #     sample = wavelet_transform(batch['image'], wavelet='haar', level=1, mode='zero')

        # grayscale_cam = cam(input_tensor=sample, targets=None)
        # grayscale_cam_resize = F.interpolate(torch.tensor(grayscale_cam).unsqueeze(1), size=(256, 256, 32), mode='trilinear', align_corners=False).squeeze(1)

        # for origin_img, cam_resize in zip(batch['image'], grayscale_cam_resize):
        #     input_image = origin_img.cpu().numpy().squeeze().transpose(1, 0, 2)[:, :, 10:11]
        #     gray_cam = cam_resize.cpu().numpy().squeeze()[:, :, 10:11]

        #     cam_image = show_cam_on_image(input_image, gray_cam, use_rgb=True)
        #     plt.imshow(cam_image)
        #     plt.axis('off')
        #     plt.savefig(join(kwargs['filename'], f"Grad-CAM-{basename(origin_img.meta['filename_or_obj'])}.png"))


        # # Occlusion Sensitivity
        # if self.kwargs['model_explain']:
        #     if self.accelerator.is_main_process:
        #         occ_sens = OcclusionSensitivity(nn_module=self.accelerator.unwrap_model(self.model), mask_size=3, n_batch=21, mode="gaussian", overlap=0.6)
        #         occ_sens_b_box = [-1, -1, -1, -1, -1, -1]
        #         occ_result, _ = occ_sens(x=batch['image_wavelet'][:1], b_box=occ_sens_b_box)

        return self.loss.compute(), self.metrics.compute() | {"CCC": torchmetrics.functional.concordance_corrcoef(self.logits.compute()*100, self.labels.compute()*100).item()} if self.num_classes == 1 else self.metrics.compute()