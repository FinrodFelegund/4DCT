import os
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import plotly.express as px
import pandas as pd

#from data.dataset import 

DATASETPATH = r'/home/dpietsch/Pictures/Inhouse1'

def create_folder(name: str):
    dirs = os.listdir(DATASETPATH)

    for dir in dirs:
        Path(os.path.join(DATASETPATH, dir, name)).mkdir(parents=True, exist_ok=True)


def move_images():
    dirs = os.listdir(DATASETPATH)

    for dir in dirs:
        files = os.listdir(os.path.join(DATASETPATH, dir))
        for file in files:
            if file != 'images' and file != 'noise':
                source = os.path.join(DATASETPATH, dir, file)
                dest = os.path.join(DATASETPATH, dir, 'images', file)
                os.rename(source, dest)


DATASETPATHS = [r'/home/dpietsch/Pictures/Inhouse1', r'/home/dpietsch/Pictures/Inhouse2']


                
        

def compute_patch_offsets(D: int, H: int, W: int, patch_size: int = 32, window_step: int = 16):
    def axis_offset(d: int):
        offsets = []
        for i in range(0, d - patch_size, window_step):
            if i + patch_size != d:
                offsets.append(d - patch_size)
            else: 
                offsets.append(i)
        return offsets
    
    D_offsets = axis_offset(D)
    H_offsets = axis_offset(H)
    W_offsets = axis_offset(W)
    num_patches = len(D_offsets) * len(H_offsets) * len(W_offsets)

    return D_offsets, H_offsets, W_offsets, num_patches

def make_sigma_plot(sigma_dict, title):
    rows = [
        {'type': label, 'sigma': v}
        for label, values in sigma_dict.items()
        for v in values
    ]

    if not rows:
        return None
    
    df = pd.DataFrame(rows)

    fig = px.violin(
        df, x='type', y='sigma',
        box=True,
        points='all',
        title=title
    )

    fig.update_traces(meanline_visible=True)
    means = df.groupby('type', sort=False)['sigma'].mean().reset_index()
    fig.add_scatter(
        x=means['type'], y=means['sigma'],
        mode='markers',
        marker=dict(color='red', symbol='diamond', size=11, line=dict(width=1, color='black')),
        name='mean',
    )

    fig.update_layout(
        yaxis_title='σ (activated)',
        xaxis_title=None,
        showlegend=True,
    )

    return fig

BODY_THRESH = 0.018 #should be about -950HU excludes outside air
def body_box(volume, pad=0, thresh=BODY_THRESH):
    fg = (volume > thresh).reshape(-1, *volume.shape[-2:]).any(axis=0)
    H, W = fg.shape
    ys, xs = np.where(fg.any(axis=1))[0], np.where(fg.any(axis=0))[0]
    if ys.size == 0:
        return 0, H, 0, W
    
    return (max(int(ys[0]) - pad, 0), min(int(ys[-1]) + 1 + pad, H),
            max(int(xs[0]) - pad, 0), min(int(xs[-1]) + 1 + pad, W))

def interior(x: torch.Tensor, margin: Tuple):
    if np.any(np.array(margin) <= 0):
        return x
    return x[..., margin[0]:-margin[0], margin[1]:-margin[1], margin[2]:-margin[2]]

def inplane_interior(x: torch.Tensor, margin: Tuple):
    if np.any(np.array(margin) <= 0):
        return x
    return x[..., margin[0]:-margin[0], margin[1]:-margin[1], margin[2]:-margin[2]]

def phase_slice_stack(x: torch.Tensor, num_z: int = 3) -> torch.Tensor:
    """[B, C, T, D, H, W] gets transformed to [B x T x D, C x T x num_z, H, W]"""

    assert x.dim() == 6, 'Input must be of shape [B, C, T, D, H, W]'
    assert num_z % 2 == 1, 'Number of neighbouring slices must be odd'
    B, C, T, D, H, W = x.shape
    s = num_z // 2

    t_idx = (torch.arange(T)[:, None] + torch.arange(-(T // 2), (T - T // 2))[None, :]) % T
    d_idx = (torch.arange(D)[:, None] + torch.arange(-s, s + 1)[None, :]).clamp(0, D -1)
    t_idx, d_idx = t_idx.to(x.device), d_idx.to(x.device)

    out = x[:, :, t_idx]
    out = out[:, :, :, :, d_idx]
    out = out.permute(0, 2, 4, 1, 3, 5, 6, 7)
    return out.reshape(B * T * D, C * T * num_z, H, W)

def target_channel(num_t: int, num_z: int) -> int:
    return (num_t // 2) * num_z + num_z // 2

