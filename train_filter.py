import os
import warnings
from typing import Dict
import importlib

import torch
import wandb
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from data.dataset import CTTrainDataset, CTValidationDataset
from models.model import Model
from models.base import DenoisingModel
from utils.processing import interior
from utils.metrics import DenoisingMetrics

warnings.filterwarnings('ignore', category=DeprecationWarning)

LUNG_LO, LUNG_HI = -1250.0, 250.0
SOFT_LO, SOFT_HI = -160.0, 240.0
def to_display(x, lo, hi):
    hu = x * 4024.0 - 1024.0
    return ((hu - lo) / (hi - lo)).clamp(0.0, 1.0)

def resolve_amp(config: Dict, model: DenoisingModel):
    amp_cfg = config.get('amp', False)
    if amp_cfg is False:
        return None

    if not model.supports_half_precision:
        print(f'amp disabled for model {type(model)}. The model has not half-precision CUDA dispatch')
        return None
    
    return {'float16': torch.float16, 'bfloat16': torch.bfloat16}[config.get('amp_dtype', 'float16')]


def learning_rates(config):
    lr_cfg = config.get('learning_rates', {})
    return {
        'spatial': lr_cfg.get('lr_sp', 0.01),
        'temporal': lr_cfg.get('lr_t', 0.01),
        'spatiotemporal': lr_cfg.get('lr_spt', 0.01),
        'range': lr_cfg.get('lr_r', 0.005),
        'center': lr_cfg.get('lr_center', 0.01),
        'kernel': lr_cfg.get('lr_kernel', 1e-3),
        'lut': lr_cfg.get('lr_lut', 1e-3),
        'network': lr_cfg.get('lr_network', 1e-4),
        'embedding': lr_cfg.get('lr_embedding', 1e-3)
    }

def build_optimizer(model: DenoisingModel, optimizer_config: Dict) -> torch.optim.Optimizer:
    groups = model.optimizer_groups(learning_rates(optimizer_config))
    for g in groups:
        print(f'optimizer group {g['name']}: {sum(p.numel() for p in g['params'])} values, lr {g['lr']}')

    optimizer = getattr(importlib.import_module('torch.optim'), optimizer_config.get('class'))
    return optimizer(groups)

def build_scheduler(optimizer, scheduler_config: Dict) -> torch.optim.lr_scheduler.LRScheduler:
    scheduler = getattr(importlib.import_module('torch.optim.lr_scheduler'), scheduler_config.get('class'))
    return scheduler(optimizer, **scheduler_config.get('params'))

def find_checkpoint(parameter_dir: str, source: str):
    if source.endswith('.pth'):
        return source
    matches = [f for f in os.listdir(parameter_dir) if f.startswith(f'{source}_epoch') and f.endswith('.pth')]
    if not matches:
        raise FileNotFoundError(f'no checkpoint of run {source!r} in {parameter_dir}')
    if len(matches) > 1:
        raise RuntimeError(f'several checkpoints of run {source!r}, pass a .pth path instead: {sorted(matches)}')
    return os.path.join(parameter_dir, matches[0])
    

def build_model(config: Dict, device):
    model = Model(config['model']['stages']).to(device)
    optimizer = build_optimizer(model, config.get('optimizer'))

    if not config.get('resume', False) and not config.get('pretrained_mlp', False):
        return model, optimizer

    if config.get('pretrained_mlp', False):
        path = find_checkpoint(config.get('parameter_dir'), config.get('pretrained_mlp'))
        state = torch.load(path, map_location=device)
        model.load_state_dict(state['model'], strict=False)
        print(f'using pretrained MLP weights')
        return model, optimizer

    path = find_checkpoint(config.get('parameter_dir', ''), config.get('resume_from', '') or config.get('name'))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state['model'])

    if 'optimizer' not in state:
        print(f'{path} has not optimizer state, continuing with fresh optimizer')
    else:
        saved = [g['name'] for g in state['optimizer']['param_groups']]
        fresh = [g['name'] for g in optimizer.param_groups]

        if saved != fresh:
            raise ValueError(f'optimizer groups differ from checkpoint: {saved} vs {fresh}')

        #config might have set different hyper params compared to saved state, use these instead
        hyper = [{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups]
        optimizer.load_state_dict(state['optimizer'])
        for group, h in zip(optimizer.param_groups, hyper):
            group.update(h)
            group.pop('initial_lr', None)

    print(f'resumed from {path}')
    return model, optimizer


def preview_grid(model, validation_dataset, device, crop=192):
    """Centre slice of ground truth, prediction and input, side by side."""
    clean, noisy = validation_dataset.get_whole_slice()
    H, W = clean.shape[-2:]
    y0, x0 = max((H - crop) // 2, 0), max((W - crop) // 2, 0)
    clean, noisy = clean[..., y0:y0 + crop, x0:x0 + crop].to(device), noisy[..., y0:y0 + crop, x0:x0 + crop].to(device)
    pred = model.forward_volume(noisy)
    t = pred.shape[2] // 2
    d = pred.shape[3] // 2

    panel = torch.cat([clean[:, :, t, d], pred[:, :, t, d], noisy[:, :, t, d]], dim=0)
    grid_lung = make_grid(to_display(panel, lo=LUNG_LO, hi=LUNG_HI), nrow=3, normalize=False, pad_value=1.0)
    grid_soft = make_grid(to_display(panel, lo=SOFT_LO, hi=SOFT_HI), nrow=3, normalize=False, pad_value=1.0)
    return (grid_lung * 255).round().to(torch.uint8).cpu(), (grid_soft * 255).round().to(torch.uint8).cpu()

def validate(model, dataloader, dataset, metrics, device, amp_dtype, epoch, epochs, margin, chunk=8):
    model.eval()
    metrics.reset()
    grid_lung = grid_soft = None
    pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{epochs} [VALIDATION]')

    with torch.no_grad():
        for i, (clean, noisy) in enumerate(pbar):
            for c, n in zip(clean.split(chunk), noisy.split(chunk)):
                c, n = c.to(device), n.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    prediction = model(n)
                metrics.update(interior(prediction, margin), interior(c, margin), interior(n, margin))

            pbar.set_postfix(Image=i + 1)
            if grid_lung is None:
                grid_lung, grid_soft = preview_grid(model, dataset, device)

    model.train()
    return metrics.compute(), grid_lung, grid_soft


def train(config: Dict):
    wandb.init(entity=config.get('wandb_entity', 'ipmi'),
               project=config.get('wandb_project', '4DCT-Denoising'),
               name=config['name'], config=config)
    
    device = torch.device('cuda')
    model, optimizer = build_model(config, device)
    print(model)
    scheduler = build_scheduler(optimizer, config.get('scheduler'))
    amp_dtype = resolve_amp(config, model)
    scaler = torch.amp.GradScaler(device=device.type, enabled=amp_dtype == torch.float16)

    transform_params = config.get('crop')
    margin = transform_params.get('margin')
    dataframe = CTTrainDataset.generate_dataframe(config['train_data'])
    dataframe = dataframe.sample(frac=1.0, random_state=config.get('split_seed', 0))
    n_train = int(config.get('num_train_scans', 30))
    huber_delta_hu = config.get('huber_delta_hu', 50.0)

    train_dataset = CTTrainDataset(dataframe=dataframe.iloc[:n_train],
                                   transforms=CTTrainDataset.get_train_transforms(**transform_params))
    
    validation_dataset = CTValidationDataset(dataframe=dataframe[n_train:],
                                             transforms=CTValidationDataset.get_validation_transforms(**transform_params),
                                             scan_transforms=CTValidationDataset.get_scan_transforms())
    wandb.config.update({'validation_scans': list(dataframe.index[n_train:])})

    batch_size = config.get('batch_size', 1)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=config.get('num_workers', 4),
                                  collate_fn=CTTrainDataset.collate_fn)
    validation_dataloader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False,
                                       num_workers=2, collate_fn=CTValidationDataset.collate_fn)



    criterion = torch.nn.HuberLoss(delta=huber_delta_hu / 4024.0).to(device)
    metrics = DenoisingMetrics()

    reg_weight = config.get('reg_weight', 0.0)
    clip_norm = config.get('clip_grad_norm', 1.0)
    validate_every = config.get('validate_every', 2)
    epochs = config.get('epochs', 10)
    parameter_dir = config['parameter_dir']
    os.makedirs(parameter_dir, exist_ok=True)

    best_loss, best_checkpoint = float('inf'), ''
    model.train()

    for epoch in range(epochs):

        pbar = tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{epochs} [TRAINING]')
        epoch_loss = 0.0

        for i, (clean, noisy) in enumerate(pbar):
            clean, noisy = clean.to(device), noisy.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                prediction = model(noisy)
                loss = criterion(interior(prediction, margin), interior(clean, margin))
                if reg_weight:
                    penalty = model.regularisation()
                    if penalty is not None:
                        loss = loss + reg_weight * penalty

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            scaler.step(optimizer)
            scaler.update()
            model.clamp_(config.get('clamp', {}))

            logged = {f'Parameters/{k}': v for k, v in model.scalar_parameters().items()}
            logged['Train/Loss'] = loss.item()
            wandb.log(logged)

            pbar.set_postfix(Loss=f'{loss.item():.6f}')
            epoch_loss += loss.item()

        logged = {
            'Train/Mean-Loss-Epoch': epoch_loss / len(train_dataloader),
            'Train/Epoch': epoch + 1,
        }
        logged.update({f'LR/{g["name"].split("/")[-1]}': g['lr'] for g in optimizer.param_groups})
        wandb.log(logged)
        
        scheduler.step()
    
        if epoch % validate_every and epoch != epochs - 1:
            continue

        results, grid_lung, grid_soft = validate(
            model, validation_dataloader, validation_dataset, metrics,
            device, amp_dtype, epoch, epochs, margin
        )
        val_loss = results['rmse_pred']

        wandb.log({**{f'Validation/{k}': v for k, v in results.items()},
                   'Validation/Epoch': epoch + 1,
                   'Validation/Lung': wandb.Image(grid_lung, caption=f'Epoch {epoch + 1} | Lung Window'),
                   'Validation/SoftTissue': wandb.Image(grid_soft, caption=f'Epoch {epoch + 1} | Soft Tissue Window')})

        print(f'\nEpoch {epoch + 1}: RMSE {results["rmse_pred"]:.1f} HU (noisy {results["rmse_noisy"]:.1f}) | '
              f'bias {results["bias_pred"]:+.1f} HU | PSNR {results["psnr_pred"]:.2f} (noisy {results["psnr_noisy"]:.2f}) | '
              f'SSIM {results["ssim_pred"]:.4f} (noisy {results["ssim_noisy"]:.4f})')

        if val_loss < best_loss:
            best_loss = val_loss
            new_checkpoint = os.path.join(
                parameter_dir, f'{config.get('name')}_epoch{epoch + 1}_loss{val_loss:.6f}.pth'
            )
            torch.save({
                'model': model.state_dict(), 'config': config,
                'optimizer': optimizer.state_dict(),
                'epoch': epoch, 'val_loss': val_loss,
            }, new_checkpoint)
            if best_checkpoint and os.path.exists(best_checkpoint):
                os.remove(best_checkpoint)
            best_checkpoint = new_checkpoint
    
    wandb.finish()
    return best_checkpoint
