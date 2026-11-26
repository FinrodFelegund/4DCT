import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from monai.transforms import Compose, LoadImaged, ConcatItemsd, DeleteItemsd, EnsureTyped
from scipy.ndimage import binary_fill_holes, label
from tqdm import tqdm

from data.dataset import CTTrainDataset
from data.CustomTransforms import EnsureChannelDimension, ForegroundBBox
from models.model import Model
from train_25d import SLICE_MODELS
from utils.metrics import DenoisingMetrics, HU_SCALE


def volume_transforms():
    """Whole 4D volumes, cropped in-plane to the body bounding box (full D)."""
    clean_keys = [f'phase_0{i}' for i in range(10)]
    noise_keys = [f'noise_phase_0{i}' for i in range(10)]
    return Compose([
        LoadImaged(keys=clean_keys + noise_keys),
        ConcatItemsd(keys=clean_keys, name='clean', dim=0),
        ConcatItemsd(keys=noise_keys, name='noise', dim=0),
        DeleteItemsd(keys=clean_keys + noise_keys),
        EnsureChannelDimension(keys=['clean', 'noise']),
        EnsureTyped(keys=['clean', 'noise']),
        ForegroundBBox(keys=['clean', 'noise']),
    ])


def load_model(spec: Dict, device):
    state = torch.load(spec['checkpoint'], map_location=device)
    stages = state['config']['model']['stages']
    if spec['family'] == 'Slice':
        stage = stages[0]
        model = SLICE_MODELS[stage['type']](**stage.get('params', [{}])[0])
    else:
        model = Model(stages)
    model.load_state_dict(state['model'])
    return model.to(device).eval()


@torch.no_grad()
def denoise_volume(model, x: torch.Tensor, chunk_d: int, overlap: int) -> torch.Tensor:
    """x: [1, 1, T, D, H, W]. Denoised slab-wise along D; each slab gets `overlap` extra slices of context on both sides."""
    D = x.shape[3]
    out = torch.empty_like(x)
    for d0 in range(0, D, chunk_d):
        d1 = min(d0 + chunk_d, D)
        lo, hi = max(d0 - overlap, 0), min(d1 + overlap, D)
        pred = model.forward_volume(x[:, :, :, lo:hi])
        out[:, :, :, d0:d1] = pred[:, :, :, d0 - lo:d1 - lo]
    return out


def body_mask(clean: torch.Tensor, threshold: float, edge_slices: int) -> torch.Tensor:
    """Largest connected component above threshold per slice, holes (lungs) filled, first/last slices excluded."""
    fg = (clean[0, 0] > threshold).numpy()            # [T, D, H, W]
    mask = np.zeros_like(fg)
    for t in range(fg.shape[0]):
        for d in range(fg.shape[1]):
            labels, n = label(fg[t, d])
            if n == 0:
                continue
            largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
            mask[t, d] = binary_fill_holes(labels == largest)
    if edge_slices > 0:
        mask[:, :edge_slices] = False
        mask[:, -edge_slices:] = False
    return torch.from_numpy(mask)[None, None]


def evaluate(config: Dict):
    device = torch.device('cuda')
    out_dir = config['output_dir']
    os.makedirs(out_dir, exist_ok=True)

    dataframe = CTTrainDataset.generate_dataframe(config['test_data'])
    if config.get('scans'):
        dataframe = dataframe.loc[config['scans']]
    dataset = CTTrainDataset(dataframe=dataframe, transforms=volume_transforms())

    threshold = (config.get('body_threshold_hu', -500.0) + 1024.0) / HU_SCALE
    edge = config.get('edge_slices', 2)
    rows = []

    for spec in config['models']:
        model = load_model(spec, device)
        total = DenoisingMetrics()

        for i in tqdm(range(len(dataset)), desc=spec['name']):
            sample = dataset[i]
            clean = sample['clean'].as_tensor()[None]     # [1, 1, T, D, H, W]
            noisy = sample['noise'].as_tensor()[None]

            pred = denoise_volume(model, noisy.to(device), spec.get('chunk_d', 16), spec.get('overlap', 8))
            mask = body_mask(clean, threshold, edge)

            scan_metrics = DenoisingMetrics()
            scan_metrics.update(pred, clean.to(device), noisy.to(device), mask.to(device))
            total.merge(scan_metrics)
            rows.append({'model': spec['name'], 'scan': sample['scan'], **scan_metrics.compute()})

            if config.get('save_volumes', False):
                vol_dir = os.path.join(out_dir, 'volumes', spec['name'])
                os.makedirs(vol_dir, exist_ok=True)
                hu = (pred[0, 0].cpu() * HU_SCALE - 1024.0).round().clamp(-1024, 3071).to(torch.int16)
                np.save(os.path.join(vol_dir, f'{sample["scan"]}.npy'), hu.numpy())

        rows.append({'model': spec['name'], 'scan': 'ALL', **total.compute()})
        del model
        torch.cuda.empty_cache()

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False)
    print(results[results['scan'] == 'ALL'].to_string(index=False))
    return results