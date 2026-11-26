"""
Author: Daniel Pietsch
Contact: daniel.pietsch@studium.uni-hamburg.de

Implementation of Red CNN by Chen et al., incorporating time dimension
"""

from typing import Tuple

import torch
import torch.nn.functional as F

from models.slice_base import SliceModel
from utils.processing import phase_slice_stack, target_channel

class REDCNN3D(torch.nn.Module):
    def __init__(self, phases: int = 10, channels: int = 96, kernel: Tuple = (5, 5, 5)):
        super().__init__()

        self.convs = torch.nn.ModuleList([torch.nn.Conv3d(
            in_channels=phases if i == 0 else channels,
            out_channels=channels,
            kernel_size=kernel,
            stride=1,
            padding=0
        ) for i in range(5)])

        self.deconvs = torch.nn.ModuleList([torch.nn.ConvTranspose3d(
            in_channels=channels,
            out_channels=phases if i == 4 else channels,
            kernel_size=kernel,
            stride=1,
            padding=0
        ) for i in range(5)])

        self.init_weights()


    def init_weights(self):
        for layer in [*self.convs, *self.deconvs]:
            torch.nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            torch.nn.init.zeros_(layer.bias)
        torch.nn.init.zeros_(self.deconvs[-1].weight)

    def forward(self, x: torch.Tensor):
        """
        No final relu, unlike the paper the paper, since the voxels in target and noisy can be negative by design of the noise projection
        """
        assert x.dim() == 6, 'Input shape must be [B, C, T, D, H, W]'
        assert x.shape[1] == 1, 'Currently only one channel images are supported'

        B, C, T, D, H, W = x.shape
        x = x.permute(0, 1, 2, 4, 5, 3).reshape((B, C * T, H, W, D)).contiguous()

        r1 = x
        h = F.relu(self.convs[0](x))
        h = F.relu(self.convs[1](h))
        r2 = h
        h = F.relu(self.convs[2](h))
        h = F.relu(self.convs[3](h))
        r3 = h
        h = F.relu(self.convs[4](h))

        h = self.deconvs[0](h) + r3
        h = self.deconvs[1](F.relu(h))
        h = self.deconvs[2](F.relu(h)) + r2
        h = self.deconvs[3](F.relu(h))
        h = self.deconvs[4](F.relu(h)) + r1

        h = h.reshape(B, C, T, H, W, D).permute(0, 1, 2, 5, 3, 4).contiguous()
        return h

    def parameter_groups(self, lr):
        return [
            {'name': 'network', 'params': list(self.parameters()), 'lr': lr['network'], 'weight_decay': 1e-5}
        ]




class REDCNN2D(torch.nn.Module):
    def __init__(self, channels: int = 96, kernel: Tuple = (5, 5)):
        super().__init__()
        self.convs = torch.nn.ModuleList([torch.nn.Conv2d(1 if i == 0 else channels, channels, kernel) for i in range(5)])
        self.deconvs = torch.nn.ModuleList([torch.nn.ConvTranspose2d(channels, 1 if i == 4 else channels, kernel) for i in range(5)])

        self.init_weights()

    def init_weights(self):
        """
        Initialisation as described in Chen et al.
        """
        for layer in [*self.convs, *self.deconvs]:
            torch.nn.init.normal_(layer.weight, 0, 0.01)
            torch.nn.init.zeros_(layer.bias)
        torch.nn.init.zeros_(self.deconvs[-1].weight)

    def forward(self, x: torch.Tensor):
        """No final relu same reason as above"""
        assert x.dim() == 6, 'Input shape must be [B, C, T, D, H, W]'
        assert x.shape[1] == 1, 'Currently only one channel images are supported'

        B, C, T, D, H, W = x.shape
        x = x.permute(0, 2, 3, 1, 4, 5).reshape(B * T * D, C, H, W).contiguous()

        r1 = x
        h = F.relu(self.convs[0](x))
        h = F.relu(self.convs[1](h))
        r2 = h
        h = F.relu(self.convs[2](h))
        h = F.relu(self.convs[3](h))
        r3 = h
        h = F.relu(self.convs[4](h))

        h = self.deconvs[0](h) + r3
        h = self.deconvs[1](F.relu(h))
        h = self.deconvs[2](F.relu(h)) + r2
        h = self.deconvs[3](F.relu(h))
        h = self.deconvs[4](F.relu(h)) + r1

        h = h.reshape(B, T, D, C, H, W).permute(0, 3, 1, 2, 4, 5).contiguous()
        return h

    def parameter_groups(self, lr):
        return [
            {'name': 'network', 'params': list(self.parameters()), 'lr': lr['network'], 'weight_decay': 1e-5}
        ]

    def scalar_parameters(self):
        return {}

    def regularisation(self):
        return None

class REDCNN25D(SliceModel):
    def __init__(self, num_t: int = 10, num_z: int = 3, channels: int = 96, kernel: Tuple = (5, 5),
                 margin: int = 8, weight_decay: float = 1e-5, loss: str = 'huber', huber_delta_hu: float = 50.0, **kwargs):
        super().__init__(num_t=num_t, num_z=num_z, margin=margin)
        self.weight_decay = weight_decay
        self.criterion = {
            'huber': torch.nn.HuberLoss(delta=huber_delta_hu / 4024.0),
            'mse': torch.nn.MSELoss(),
            'l1': torch.nn.L1Loss()
        }[loss]
        
        in_channels = num_t * num_z
        self.convs = torch.nn.ModuleList([torch.nn.Conv2d(in_channels if i == 0 else channels, channels, kernel) for i in range(5)])
        self.deconvs = torch.nn.ModuleList([torch.nn.ConvTranspose2d(channels, 1 if i == 4 else channels, kernel) for i in range(5)])
        self.init_weights()

    def init_weights(self):
        for layer in [*self.convs, *self.deconvs]:
            torch.nn.init.normal_(layer.weight, 0, 0.01)
            torch.nn.init.zeros_(layer.bias)
        torch.nn.init.zeros_(self.deconvs[-1].weight)

    def forward(self, x: torch.Tensor):
        assert x.dim() == 4 and x.shape[1] == self.num_t * self.num_z, \
            f'Input must be of shape [N, {self.num_t * self.num_z}, H, W], got {tuple(x.shape)}'
        r1 = x[:, self.target_channel:self.target_channel + 1]

        h = F.relu(self.convs[0](x))
        h = F.relu(self.convs[1](h))
        r2 = h
        h = F.relu(self.convs[2](h))
        h = F.relu(self.convs[3](h))
        r3 = h
        h = F.relu(self.convs[4](h))

        h = self.deconvs[0](h) + r3
        h = self.deconvs[1](F.relu(h))
        h = self.deconvs[2](F.relu(h)) + r2
        h = self.deconvs[3](F.relu(h))
        return self.deconvs[4](F.relu(h)) + r1

    def optimizer_specs(self, lr):
        return {
            'network': [{'name': 'network', 'params': list(self.parameters()), 'lr': lr['network'], 'weight_decay': self.weight_decay}]
        }

    def train_step(self, clean_all, noisy_all, chunk, optimizers, cfg):
        optimizer = optimizers['network']
        clip_grad_norm = cfg['clip_grad_norm']
        self.train()
        clean, noisy = clean_all[chunk], noisy_all[chunk]

        optimizer.zero_grad(set_to_none=True)
        pred = self(noisy)
        loss = self.criterion(self.inner(pred), self.inner(clean))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), clip_grad_norm)
        optimizer.step()

        with torch.no_grad():
            diff = self.inner(pred) - self.inner(clean)
            rmse_hu = torch.sqrt(torch.mean(diff ** 2)).item() * 4024.0
            bias_hu = torch.mean(diff).item() * 4024.0

        return {'Loss': loss.item(), 'RMSE-HU': rmse_hu, 'Bias-HU': bias_hu}