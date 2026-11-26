from abc import abstractmethod
from typing import Dict, List

import torch

from models.base import DenoisingModel
from utils.processing import phase_slice_stack, target_channel

class SliceModel(DenoisingModel):
    """2.5D model: Input [N, T*Z, H, W], Output [N, 1, H, W]."""

    supports_half_precision = False

    def __init__(self, num_t: int = 10, num_z: int = 3, margin: int = 8):
        super().__init__()
        self.num_t, self.num_z, self.margin = num_t, num_z, margin
        self.target_channel = target_channel(num_t, num_z)

    def inner(self, t: torch.Tensor) -> torch.Tensor:
        m = self.margin
        return t[..., m:-m, m:-m] if m > 0 else t

    @abstractmethod
    def optimizer_specs(self, lr: Dict[str, float]) -> Dict[str, List[Dict]]:
        """"""

    def parameter_groups(self, lr):
        return [g for groups in self.optimizer_specs(lr).values() for g in groups]

    @abstractmethod
    def train_step(self, clean_all, noisy_all, chunk, optimizers, cfg) -> Dict[str, float]:
        """"""

    @torch.no_grad()
    def forward_volume(self, x: torch.Tensor, chunk: int = 256) -> torch.Tensor:
        B, C, T, D, H, W = x.shape
        stack = phase_slice_stack(x, self.num_z)
        out = torch.cat([self(s) for s in stack.split(chunk)], dim=0)
        return out.reshape(B, T, D, 1, H, W).permute(0, 3, 1, 2, 4, 5).contiguous()