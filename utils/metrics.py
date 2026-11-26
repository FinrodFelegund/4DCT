import math

import torch
import torch.nn.functional as F

HU_SCALE = 4024.0

def _gaussian_window(size: int, sigma: float, device, dtype):
    g = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]

def ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0, size: int = 11, sigma: float = 1.5):
    w = _gaussian_window(size, sigma, x.device, x.dtype)
    pad = size // 2
    blur = lambda t: F.conv2d(F.pad(t, [pad] * 4, mode='reflect'), w)
    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x ** 2
    var_y = blur(y * y) - mu_y ** 2
    cov = blur(x * y) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))

class DenoisingMetrics:
    KEYS = ('pred', 'noisy')

    def __init__(self, data_range: float = 1.0, hu_scale: float = HU_SCALE, chunk: int = 64):
        self.data_range, self.hu_scale, self.chunk = data_range, hu_scale, chunk
        self.reset()

    def reset(self):
        self.sums = {f'{q}_{k}': 0.0 for q in ('se', 'bias', 'ssim') for k in self.KEYS}
        self.sums['n'] = 0.0

    def merge(self, other: 'DenoisingMetrics'):
        for k, v in other.sums.items():
            self.sums[k] += v

    @torch.no_grad()
    def update(self, pred, clean, noisy, mask=None):
        H, W = clean.shape[-2:]
        pred, clean, noisy = (t.reshape(-1, 1, H, W).float() for t in (pred, clean, noisy))
        mask = torch.ones_like(clean) if mask is None else mask.reshape(-1, 1, H, W).to(clean.dtype)

        for s in range(0, clean.shape[0], self.chunk):
            c, m = clean[s:s + self.chunk], mask[s:s + self.chunk]
            self.sums['n'] += m.sum().item()
            for key, x in (('pred', pred[s:s + self.chunk]), ('noisy', noisy[s:s + self.chunk])):
                diff = x - c
                self.sums[f'se_{key}'] += (diff ** 2 * m).sum().item()
                self.sums[f'bias_{key}'] += (diff * m).sum().item()
                self.sums[f'ssim_{key}'] += (ssim_map(x, c, self.data_range) * m).sum().item()

    def compute(self):
        n = max(self.sums['n'], 1.0)
        out = {}
        for key in self.KEYS:
            mse = self.sums[f'se_{key}'] / n
            out[f'rmse_{key}'] = math.sqrt(mse) * self.hu_scale
            out[f'bias_{key}'] = self.sums[f'bias_{key}'] / n * self.hu_scale
            out[f'psnr_{key}'] = 10 * math.log10(self.data_range ** 2 / max(mse, 1e-20))
            out[f'ssim_{key}'] = self.sums[f'ssim_{key}'] / n
        return out