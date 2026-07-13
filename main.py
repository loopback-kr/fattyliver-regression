import hydra
from omegaconf import DictConfig
from libs.common import *
import ema_pytorch, peft
from libs import models
from libs.engine import Engine
from libs.misc import set_seed, CosineAnnealingWithWarmup, get_sampling_weights, GradualUnfreeze, add_weight_decay, add_binary_lr_decay_and_weight_decay
from libs.transform import build_transform
import accelerate, accelerate.logging, torchmetrics
from safetensors.torch import load_file
from torch.utils.data import WeightedRandomSampler


@hydra.main(config_path="configs", config_name="base", version_base=None)
def main(cfg: DictConfig):
    accelerator = accelerate.Accelerator(
        mixed_precision=cfg['training']['mixed_precision'],
        gradient_accumulation_steps=cfg['training']['gradient_accumulation_steps'],
        log_with='tensorboard',
        project_dir=cfg['logging']['log_dir'],
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=cfg['training']['find_unused_parameters']), accelerate.InitProcessGroupKwargs(timeout=datetime.timedelta(hours=1))],
    )
    accelerator.init_trackers(project_name='.', init_kwargs=cfg['logging']['init_kwargs'])
    logger = accelerate.logging.get_logger(__name__)

    # Set reproducibility
    set_seed(**cfg["determinism"], logger=logger)

    # Create dataloaders
    logger.info(f"Read dataset...", main_process_only=True)
    train_dataset = monai.data.CSVDataset(cfg['data']['train']['manifest_path'], transform=build_transform(cfg['data']['train']['transform'], norm_manifest_path=cfg['data']['norm_manifest_path'], label_type=cfg['data']['label_type'], label_key=cfg['data']['train']['label_key'], label_aug=cfg['data']['train']['label_aug']))
    train_dataloader = monai.data.DataLoader(train_dataset, **cfg["data"]['train']["dataloader"],
                                             sampler=torch.utils.data.WeightedRandomSampler(
                                                 weights=get_sampling_weights(train_dataset), num_samples=len(train_dataset), replacement=True
                                             ) if cfg['data']['train']['weighted_sampling'] else None)
    logger.info(f"Train dataset: {len(train_dataset)}, dataloader: {cfg['data']['train']['dataloader']}", main_process_only=False)
    valid_dataset = monai.data.CSVDataset(cfg['data']['valid']['manifest_path'], transform=build_transform(cfg['data']['valid']['transform'], norm_manifest_path=cfg['data']['norm_manifest_path'], label_type=cfg['data']['label_type'], label_key=cfg['data']['valid']['label_key'], label_aug=cfg['data']['valid']['label_aug']))
    valid_dataloader = monai.data.DataLoader(valid_dataset, **cfg["data"]['valid']["dataloader"])
    logger.info(f"Valid dataset: {len(valid_dataset)}, dataloader: {cfg['data']['valid']['dataloader']}", main_process_only=False)
    test_dataset = monai.data.CSVDataset(cfg['data']['test']['manifest_path'], transform=build_transform(cfg['data']['valid']['transform'], norm_manifest_path=cfg['data']['norm_manifest_path'], label_type=cfg['data']['label_type'], label_key=cfg['data']['valid']['label_key'], label_aug=cfg['data']['valid']['label_aug']))
    test_dataloader = monai.data.DataLoader(test_dataset, **cfg["data"]['valid']["dataloader"])
    logger.info(f"Test dataset: {len(test_dataset)}, dataloader: {cfg['data']['valid']['dataloader']}", main_process_only=False)
    test_external_dataset = monai.data.CSVDataset(cfg['data']['test-external']['manifest_path'], transform=build_transform(cfg['data']['valid']['transform'], norm_manifest_path=cfg['data']['norm_manifest_path'], label_type=cfg['data']['label_type'], label_key=cfg['data']['valid']['label_key'], label_aug=cfg['data']['valid']['label_aug']))
    test_external_dataloader = monai.data.DataLoader(test_external_dataset, **cfg["data"]['valid']["dataloader"])
    logger.info(f"Test External dataset: {len(test_external_dataset)}, dataloader: {cfg['data']['valid']['dataloader']}", main_process_only=False)
    test_after_2022_dataset = monai.data.CSVDataset(cfg['data']['test-after_2022']['manifest_path'], transform=build_transform(cfg['data']['valid']['transform'], norm_manifest_path=cfg['data']['norm_manifest_path'], label_type=cfg['data']['label_type'], label_key=cfg['data']['valid']['label_key'], label_aug=cfg['data']['valid']['label_aug']))
    test_after_2022_dataloader = monai.data.DataLoader(test_after_2022_dataset, **cfg["data"]['valid']["dataloader"])
    logger.info(f"Test After 2022 dataset: {len(test_after_2022_dataset)}, dataloader: {cfg['data']['valid']['dataloader']}", main_process_only=False)

    # Build model
    model:nn.Module = models.__dict__[cfg["model_arch"]](**cfg['model_params'])
    logger.info(model, main_process_only=True)

    # Switch to inference mode
    if cfg['inference']:
        logger.info(f"Load checkpoint from: {cfg['model_path']}", main_process_only=True)
        assert isfile(cfg['model_path']), ValueError(f"Invalid model path, model_path must be a file: {cfg['model_path']}")
        ckpt = torch.load(cfg['model_path'], map_location='cpu', weights_only=True)
        ckpt = {k[len('ema_model.'):] if k.startswith('ema_model.') else k: v for k, v in ckpt.items() if not k.startswith('online_model.')}

        missing_keys, unexpected_keys = model.load_state_dict(ckpt, strict=False)
        logger.info(f"Missing keys: {missing_keys}", main_process_only=True) # missing_keys: keys that exist in model but not in checkpoint
        logger.info(f"Unexpected keys: {unexpected_keys}", main_process_only=True) # unexpected_keys: keys that exist in checkpoint but not in model

        model, test_dataloader, test_after_2022_dataloader, test_external_dataloader = accelerator.prepare(model, test_dataloader, test_after_2022_dataloader, test_external_dataloader)
        start_time = time.time()
        engine = Engine(accelerator, model, criterion=cfg['optimizer']['criterion'], epochs=0, ema=None, use_wavelet=cfg['data']['use_wavelet'], **cfg['model_params'], model_arch=cfg['model_arch'], model_explain=cfg['logging']['model_explain'])

        engine.valid(test_dataloader, epoch=-1, save_dir=join(cfg['logging']['ckpt_save_dir'], 'inference'), stage='test', use_ema=False, ema_eval=False, filename=join(cfg['logging']['ckpt_save_dir']))
        engine.valid(test_after_2022_dataloader, epoch=-1, save_dir=join(cfg['logging']['ckpt_save_dir'], 'inference'), stage='test_after_2022', use_ema=False, ema_eval=False, filename=join(cfg['logging']['ckpt_save_dir']))
        engine.valid(test_external_dataloader, epoch=-1, save_dir=join(cfg['logging']['ckpt_save_dir'], 'inference'), stage='test_external', use_ema=False, ema_eval=False, filename=join(cfg['logging']['ckpt_save_dir']))

        logger.info(f"Inference completed, Elapsed: {str(datetime.timedelta(seconds=int(time.time() - start_time)))}", main_process_only=True)
        exit(0)

    # Check if ddp is enabled
    if accelerator.distributed_type == accelerate.DistributedType.MULTI_GPU and accelerator.num_processes > 1 and cfg['training']['sync_batchnorm']:
        logger.info(f"Using DDP with sync batch norm", main_process_only=True)
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    # Build EMA model
    if cfg['model_params']['use_ema']: #and accelerator.is_main_process: for multi-gpu validation
        ema = ema_pytorch.EMA(model, beta=0.9999, update_after_step=100, update_every=10)
        ema.to(accelerator.device)
    else:
        ema = None
    
    if cfg['model_path']:
        logger.info(f"Load checkpoint from: {cfg['model_path']}", main_process_only=True)
        assert isfile(cfg['model_path']), ValueError(f"Invalid model path, model_path must be a file: {cfg['model_path']}")

        raw_ckpt = torch.load(cfg['model_path'], map_location='cpu', weights_only=True)
        filt_ckpt = {k.replace('model.', ''): v for k, v in raw_ckpt.items()}

        # missing_keys: keys that exist in model but not in checkpoint
        # unexpected_keys: keys that exist in checkpoint but not in model
        missing_keys, unexpected_keys = model.load_state_dict(raw_ckpt if cfg['inference'] else filt_ckpt, strict=True if cfg['inference'] else False)
        logger.info(f"Missing keys: {missing_keys}", main_process_only=True)
        logger.info(f"Unexpected keys: {unexpected_keys}", main_process_only=True)
    # elif cfg['model_path'] and cfg['inference']:
    #     logger.info(f"Load checkpoint from: {cfg['model_path']}", main_process_only=True)
    #     assert isfile(cfg['model_path']), ValueError(f"Invalid model path, model_path must be a file: {cfg['model_path']}")
    #     accelerator.load_state(dirname(cfg['model_path']))
    
    n_parameters = sum(p.numel() for p in model.parameters())
    n_trainables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_p = (n_trainables / n_parameters * 100) if n_parameters != 0 else 0
    logger.info(f"Number of trainable parameters: {n_trainables / 1.e6:.2f}/{n_parameters / 1.e6:.2f}M ({trainable_p:.2f}%)", main_process_only=True)

    # Create optimizer and scheduler
    if cfg['optimizer']['efficient_lrate']:
        lrate = cfg['optimizer']['lrate'] * accelerator.num_processes
        logger.info(f"Effective learning rate: {cfg['optimizer']['lrate']} * Num Processes({accelerator.num_processes}) = {lrate}", main_process_only=True)
    else:
        lrate = cfg['optimizer']['lrate']
        logger.info(f"Learning rate: {lrate}", main_process_only=True)
    
    if cfg['optimizer']['binary_layer_decay']:
        optimizer = torch.optim.AdamW(add_binary_lr_decay_and_weight_decay(model, cfg['optimizer']['weight_decay'], small_lr_layers=['conv_in', 'down_blocks', 'mid_block'], small_lr=cfg['optimizer']['small_lrate'], lr=cfg['optimizer']['lrate']), betas=(0.9, 0.95))
    else:
        optimizer = torch.optim.AdamW(add_weight_decay(model, cfg['optimizer']['weight_decay']), lr=lrate, betas=(0.9, 0.95))
    logger.info(optimizer)
    scheduler = CosineAnnealingWithWarmup(optimizer, lrate, cfg['optimizer']['min_lrate'], cfg['training']['warmup_epochs'], cfg['training']['epochs'])
    logger.info(scheduler)

    # Wrap modules with accelerator
    logger.info(f"Preparing model and dataloaders with accelerator...", main_process_only=False)
    model, train_dataloader, valid_dataloader, test_dataloader, test_external_dataloader, test_after_2022_dataloader, optimizer, scheduler = accelerator.prepare(
        model, train_dataloader, valid_dataloader, test_dataloader, test_external_dataloader, test_after_2022_dataloader, optimizer, scheduler)

    start_time = time.time()
    start_epoch = 0
    engine = Engine(accelerator, model, cfg['optimizer']['criterion'], optimizer, scheduler, epochs=cfg['training']['epochs'], clip_grad=cfg['optimizer']['clip_grad'], ema=ema, use_wavelet=cfg['data']['use_wavelet'], model_explain=cfg['logging']['model_explain'], model_arch=cfg['model_arch'], num_classes=cfg['model_params']['num_classes'] if 'num_classes' in cfg['model_params'] else 1)

    for epoch in range(start_epoch, cfg['training']['epochs']):
        epoch_time = time.time()
        accelerator.log({'train/epoch': epoch}, step=epoch)

        engine.train(train_dataloader, epoch=epoch)
        
        if cfg['logging']['valid_first_epoch'] <= epoch and cfg['logging']['valid_per_epoch'] != 0 and (epoch % cfg['logging']['valid_per_epoch'] == 0 or (epoch + 1) == cfg['training']['epochs']):
            engine.valid(valid_dataloader, epoch=epoch, stage='valid', filename=join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), ema_eval=cfg['training']['ema_eval'])

            test_loss, test_metric = engine.valid(test_dataloader, epoch=epoch, stage='test', filename=join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), ema_eval=cfg['training']['ema_eval'])
            test_after_2022_loss, test_after_2022_metric = engine.valid(test_external_dataloader, epoch=epoch, stage='test_external', filename=join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), ema_eval=cfg['training']['ema_eval'])
            test_ext_loss, test_ext_metric = engine.valid(test_after_2022_dataloader, epoch=epoch, stage='test_after_2022', filename=join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), ema_eval=cfg['training']['ema_eval'])

            accelerator.wait_for_everyone()
            accelerator.save_state(join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'))
            accelerator.save_model(accelerator.unwrap_model(model), join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), safe_serialization=False)
            if ema is not None and accelerator.is_main_process:
                torch.save(ema.state_dict(), join(join(cfg['logging']['ckpt_save_dir'], f'epoch={epoch}'), 'ema.pth'))

        accelerator.wait_for_everyone()
        logger.info(f"Epoch {epoch} completed, Elapsed: {str(datetime.timedelta(seconds=int(time.time() - epoch_time)))}, Total: {str(datetime.timedelta(seconds=int(time.time() - start_time)))}, ETA: {str(datetime.timedelta(seconds=int((time.time() - start_time) / (epoch - start_epoch + 1) * ((cfg['training']['epochs']-start_epoch) - (epoch - start_epoch + 1)))))}", main_process_only=True)
    logger.info(f"Training completed, Elapsed: {str(datetime.timedelta(seconds=int(time.time() - start_time)))}", main_process_only=True)

    # Log hparams and metrics to tensorboard
    if accelerator.is_main_process:
        writer = accelerator.get_tracker('tensorboard').writer
        writer.add_hparams(hparam_dict={"lrate": lrate}, metric_dict={'hparam/test/'+k:v for k,v in test_metric.items()} | {'hparam/test-after_2022/'+k:v for k,v in test_after_2022_metric.items()} | {'hparam/test-external/'+k:v for k,v in test_ext_metric.items()}, run_name='.')
    #     writer.add_hparams(convert_to_hparams(cfg), metric_dict={f"metric/{k}@{cfg['data']['dataset_name']}":v for k, v in test_stats.items()}, run_name='.')

    accelerator.wait_for_everyone()
    accelerator.end_training()

if __name__ == '__main__':
    main()
