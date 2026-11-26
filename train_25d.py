import os
import warnings
import importlib
from collections import defaultdict
from typing import Dict

import torch
import wandb
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from data.dataset import CTTrainDataset, CTValidationDataset
from models.RedCNN.red_cnn import REDCNN25D
from models.WGAN.wgan import WGAN
from utils.metrics import DenoisingMetrics

warnings.filterwarnings('ignore', category=DeprecationWarning)
torch.random.manual_seed(67)

SLICE_MODELS = {'wgan': WGAN, 'redcnn25d': REDCNN25D}

LUNG_LO, LUNG_HI = -1250.0, 250.0
SOFT_LO, SOFT_HI = -160.0, 240.0
def to_display(x, lo, hi):
    hu = x * 4024.0 - 1024.0
    return ((hu - lo) / (hi - lo)).clamp(0.0, 1.0)


def learning_rates(config: Dict):
    lr_cfg = config.get('learning_rates', {})
    return {
        'generator': lr_cfg.get('lr_generator', 1e-5),
        'discriminator': lr_cfg.get('lr_discriminator', 1e-5),
        'network': lr_cfg.get('lr_network', 1e-4),
    }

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

def restore_optimizer(optimizer, saved):
    saved_names = [g['name'] for g in saved['param_groups']]
    fresh_names = [g['name'] for g in optimizer.param_groups]
    if saved_names != fresh_names:
        raise ValueError(f'optimizer groups differ from checkpoint: {saved_names} vs {fresh_names}')
    # keep the hyperparameters from the config, take only the state from the checkpoint
    hyper = [{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups]
    optimizer.load_state_dict(saved)
    for group, h in zip(optimizer.param_groups, hyper):
        group.update(h)
        group.pop('initial_lr', None)

def build_model(config: Dict, device):
    stage = config['model']['stages'][0]
    if stage['type'] not in SLICE_MODELS:
        raise KeyError(f'Unknown 2.5D model {stage["type"]!r}. Known: {sorted(SLICE_MODELS)}')
    model = SLICE_MODELS[stage['type']](**stage.get('params', [{}])[0]).to(device)

    optimizer_config = config['optimizer']
    lr = learning_rates(optimizer_config)
    model.optimizer_groups(lr)  # validates that every trainable parameter belongs to exactly one group
    optimizer_cls = getattr(importlib.import_module('torch.optim'), optimizer_config['class'])
    params = optimizer_config.get('params', {})

    optimizers = {}
    for name, groups in model.optimizer_specs(lr).items():
        for g in groups:
            print(f'optimizer {name}, group {g["name"]}: {sum(p.numel() for p in g["params"])} values, lr {g["lr"]}')
        optimizers[name] = optimizer_cls(groups, **params)

    if not config.get('resume', False):
        return model, optimizers

    path = find_checkpoint(config.get('parameter_dir', ''), config.get('resume_from', '') or config.get('name'))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state['model'])
    for name, optimizer in optimizers.items():
        saved = state.get('optimizers', {}).get(name)
        if saved is None:
            print(f'{path} has no state for optimizer {name!r}, continuing with a fresh one')
            continue
        restore_optimizer(optimizer, saved)
    print(f'resumed from {path}')
    return model, optimizers


def preview_grid(model, validation_dataset, device, crop=192):
    """Centre slice of ground truth, prediction and input, side by side."""
    clean, noisy = validation_dataset.get_whole_slice()
    H, W = clean.shape[-2:]
    y0, x0 = max((H - crop) // 2, 0), max((W - crop) // 2, 0)
    clean = clean[..., y0:y0 + crop, x0:x0 + crop].to(device)
    noisy = noisy[..., y0:y0 + crop, x0:x0 + crop].to(device)
    pred = model(noisy)

    c = model.target_channel
    panel = torch.cat([model.inner(clean), model.inner(pred), model.inner(noisy[:, c:c+1])], dim=0)
    grid_lung = make_grid(to_display(panel, lo=LUNG_LO, hi=LUNG_HI), nrow=3, normalize=False, pad_value=1.0)
    grid_soft = make_grid(to_display(panel, lo=SOFT_LO, hi=SOFT_HI), nrow=3, normalize=False, pad_value=1.0)
    return (grid_lung * 255).round().to(torch.uint8).cpu(), (grid_soft * 255).round().to(torch.uint8).cpu()

def validate(model, dataloader, dataset, metrics, device, epoch, epochs, chunk=256):
    model.eval()
    metrics.reset()
    grid_lung = grid_soft = None
    pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1}/{epochs} [VALIDATION]')

    with torch.no_grad():
        for i, (clean, noisy) in enumerate(pbar):
            for c, n in zip(clean.split(chunk), noisy.split(chunk)):
                c, n = c.to(device), n.to(device)
                t = model.target_channel
                metrics.update(model.inner(model(n)), model.inner(c), model.inner(n[:, t:t + 1]))

            pbar.set_postfix(Image=i + 1)
            if grid_lung is None:
                grid_lung, grid_soft = preview_grid(model, dataset, device)

    return metrics.compute(), grid_lung, grid_soft

def train(config: Dict):
    wandb.init(entity=config.get('wandb_entity', 'ipmi'),
               project=config.get('wandb_project', '4DCT-Denoising'),
               name=config['name'], config=config)

    device = torch.device('cuda')
    model, optimizers = build_model(config, device)
    print(model)
    schedulers = {name: build_scheduler(opt, config['scheduler']) for name, opt in optimizers.items()}

    subset_size = config.get('subset_size', 128)
    step_cfg = {
        'subset_size': subset_size,
        'n_critic': config.get('n_critic', 4),
        'reg_weight': config.get('reg_weight', 10.0),
        'perceptual_weight': config.get('perceptual_weight', 0.1),
        'clip_grad_norm': config.get('clip_grad_norm', 100.0),
    }

    transform_params = config['transforms']
    dataframe = CTTrainDataset.generate_dataframe(config['train_data'])
    dataframe = dataframe.sample(frac=1.0, random_state=config.get('split_seed', 0))
    n_train = int(config.get('num_train_scans', 30))

    train_dataset = CTTrainDataset(dataframe=dataframe.iloc[:n_train],
                                   transforms=CTTrainDataset.get_train_transforms(**transform_params))
    validation_dataset = CTValidationDataset(dataframe=dataframe[n_train:],
                                             transforms=CTValidationDataset.get_validation_transforms(**transform_params),
                                             scan_transforms=CTValidationDataset.get_scan_transforms(**transform_params))
    wandb.config.update({'validation_scans': list(dataframe.index[n_train:])})

    batch_size = config.get('batch_size', 1)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=config.get('num_workers', 4),
                                  collate_fn=CTTrainDataset.collate_fn)
    validation_dataloader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False,
                                       num_workers=2, collate_fn=CTValidationDataset.collate_fn)

    metrics = DenoisingMetrics()

    validate_every = config.get('validate_every', 2)
    epochs = config.get('epochs', 10)
    parameter_dir = config['parameter_dir']
    os.makedirs(parameter_dir, exist_ok=True)
    best_loss, best_checkpoint = float('inf'), ''

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{epochs} [TRAINING]')
        sums, steps = defaultdict(float), 0

        for clean_all, noisy_all in pbar:
            clean_all, noisy_all = clean_all.to(device), noisy_all.to(device)
            order = torch.randperm(clean_all.shape[0], device=device)

            for start in range(0, len(order), subset_size):
                chunk = order[start:start + subset_size]
                logged = model.train_step(clean_all, noisy_all, chunk, optimizers, step_cfg)
                wandb.log({f'Train/{k}': v for k, v in logged.items()})

                for k, v in logged.items():
                    sums[k] += v
                steps += 1
                pbar.set_postfix(RMSE_HU=f'{logged["RMSE-HU"]:.1f}', Bias_HU=f'{logged["Bias-HU"]:+.1f}')

        logged = {f'Train/Epoch-{k}': v / max(steps, 1) for k, v in sums.items()}
        logged['Train/Epoch'] = epoch + 1
        for optimizer in optimizers.values():
            for g in optimizer.param_groups:
                logged[f'LR/{g["name"]}'] = g['lr']
        wandb.log(logged)

        for scheduler in schedulers.values():
            scheduler.step()

        if epoch % validate_every and epoch != epochs - 1:
            continue

        results, grid_lung, grid_soft = validate(model, validation_dataloader, validation_dataset,
                                                 metrics, device, epoch, epochs)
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
            new_checkpoint = os.path.join(parameter_dir, f'{config["name"]}_epoch{epoch + 1}_loss{val_loss:.6f}.pth')
            torch.save({
                'model': model.state_dict(), 'config': config,
                'optimizers': {name: opt.state_dict() for name, opt in optimizers.items()},
                'epoch': epoch, 'val_loss': val_loss,
            }, new_checkpoint)
            if best_checkpoint and os.path.exists(best_checkpoint):
                os.remove(best_checkpoint)
            best_checkpoint = new_checkpoint

    wandb.finish()
    return best_checkpoint