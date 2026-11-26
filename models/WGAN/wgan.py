from typing import OrderedDict

import torch
import torchvision

from models.slice_base import SliceModel
from utils.processing import target_channel

class WGAN_Generator(torch.nn.Module):
    def __init__(self, num_c: int = 1, num_t: int = 3, num_z: int = 3):
        super().__init__()

        self.num_c = num_c
        self.num_t = num_t
        self.num_z = num_z
        input_channels = num_c * num_t * num_z
        layer_list = [
                ('conv1', torch.nn.Conv2d(input_channels, 32, 3, 1, 1)),
                ('relu1', torch.nn.ReLU())
            ]
        


        for i in range(2, 8):
            layer_list.extend([
                (f'conv{i}', torch.nn.Conv2d(32, 32, 3, 1, 1)),
                (f'relu{i}', torch.nn.ReLU())
            ])


        layer_list.extend([
            ('conv8', torch.nn.Conv2d(32, 1, 3, 1, 1)), 
            ('relu8', torch.nn.ReLU())
        ])

        layers = OrderedDict(layer_list)

        self.init_weights(layers)

        self.layers = torch.nn.Sequential(layers)

    def init_weights(self, layers: OrderedDict):
        for name, layer in layers.items():
            if name.startswith('conv'):
                torch.nn.init.xavier_normal_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, center: bool = False):
        assert x.dim() == 4, 'Input must be of shape [B, C, H, W]'
        out = self.layers(x)
        return out

    def parameter_groups(self, lr):
        return [
            {'name': 'generator', 'params': list(self.parameters()), 'lr': lr['generator'], 'weight_decay': 0.0}
        ]

    def scalar_parameters(self):
        return {}

    def regularisation(self):
        return None

class WGAN_Discriminator(torch.nn.Module):
    def __init__(self, input_size: int = 64):
        super().__init__()

        def output_size(input_size, kernel_sizes, strides):
            k, s = kernel_sizes[0], strides[0]
            n = (input_size - k) // s + 1

            for k, s in zip(kernel_sizes[1:], strides[1:]):
                n = (n - k) // s + 1

            return n

        layer_list = []
        channel_strides = [(1, 64, 1), (64, 64, 2), (64, 128, 1), (128, 128, 2), (128, 256, 1), (256, 256, 2)]
        for i, (in_channel, out_channel, stride) in enumerate(channel_strides):
            layer_list.extend([
                (f'conv{i+1}', torch.nn.Conv2d(in_channel, out_channel, 3, stride, 0)),
                (f'leakyrelu{i+1}', torch.nn.LeakyReLU())
            ])
        self.output_size = output_size(input_size, [3] * 6, [1, 2] * 3)
        layer_list.extend([
            ('flatten', torch.nn.modules.flatten.Flatten()),
            ('linear1', torch.nn.Linear(256*self.output_size*self.output_size, 1024)),
            (f'leakyrelu{len(channel_strides)+1}', torch.nn.LeakyReLU()),
            ('linear2', torch.nn.Linear(1024, 1))
        ])

        layers = OrderedDict(layer_list)
        self.init_weights(layers)

        self.layers = torch.nn.Sequential(layers)

    def init_weights(self, layers: OrderedDict):
        for name, layer in layers.items():
            if name.startswith('conv') or name.startswith('linear'):
                torch.nn.init.xavier_normal_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor):
        assert x.dim() == 4, 'Input must be of shape [B, C, H , W]'
        out = self.layers(x)
        return out

    def parameter_groups(self, lr):
        return [
            {'name': 'discriminator', 'params': list(self.parameters()), 'lr': lr['discriminator'], 'weight_decay': 0.0}
        ]

    def scalar_parameters(self):
        return {}

    def regularisation(self, y: torch.Tensor, fake: torch.Tensor, weight=10):
        assert y.dim() == 4, 'Input must be of shape [B, C, H, W]'
        assert fake.dim() == 4, 'Input must be of shape [B, C H, W]'
        assert y.size() == fake.size(), 'target and prediction must be of same size to compute gradient panelty'

        a = torch.rand(y.size(0), 1, 1, 1, device=y.device)
        interp = (a * y + (1 - a) * fake).requires_grad_(True)
        d_interp = self(interp)
        fake_ = torch.ones(size=d_interp.size(), dtype=y.dtype, device=y.device).requires_grad_(False)
        gradients = torch.autograd.grad(
            outputs=d_interp, inputs=interp, grad_outputs=fake_,
            create_graph=True, retain_graph=True, only_inputs=True
        )[0]

        gradients = gradients.view(gradients.size(0), -1)
        gradient_panelty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * weight
        return gradient_panelty

class WGAN_FeatureExtractor(torch.nn.Module):
    def __init__(self, shift=0):
        super().__init__()
        vgg19 = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1)
        self.feature_extractor = torch.nn.Sequential(*list(vgg19.features.children())[:35]).eval()
        self.feature_extractor.requires_grad_(False)
        self.normalize = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                          std=[0.229, 0.224, 0.225])
        self.shift = shift


    def train(self, mode: bool = True):
        self.training = mode

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        assert x.dim() == y.dim() == 4, 'Input must be of shape [B, C, H, W]'
        assert x.shape[1] == y.shape[1] == 1, 'Currently only one channel images are supported'

        x = x.repeat(1, 3, 1, 1)
        y = y.repeat(1, 3, 1, 1)

        concatinated = torch.cat([x, y], dim=0)
        concatinated = self.normalize(concatinated)
        if self.shift and self.training:
            padded = torch.nn.functional.pad(concatinated, [self.shift] * 4, mode='replicate')
            concatinated = torchvision.transforms.RandomCrop(size=concatinated.shape[2:])(padded)

        return self.feature_extractor(concatinated)



class WGAN(SliceModel):
    def __init__(self, num_c: int = 1, num_t: int = 10, num_z: int = 3, input_size: int = 64,
                 shift: int = 0, margin: int = 8, **kwargs):

        super().__init__(num_t=num_t, num_z=num_z, margin=margin)
        self.num_c = num_c
        self.generator = WGAN_Generator(num_c, num_t, num_z)
        self.discriminator = WGAN_Discriminator(input_size)
        self.feature_extractor = WGAN_FeatureExtractor(shift=shift)

    def generator_loss(self, x: torch.Tensor, y: torch.Tensor, reg_weight: float):
        fake = self.generator(x)
        d_fake = self.discriminator(self.inner(fake))
        g_loss = -torch.mean(d_fake)
        p_loss = self.perceptual_loss(fake, y, reg_weight)
        loss = g_loss + p_loss

        with torch.no_grad():
            diff = self.inner(fake) - self.inner(y)
            rmse_hu = torch.sqrt(torch.mean(diff ** 2)) * 4024.0
            bias_hu = torch.mean(diff) * 4024.0

        return loss, g_loss, p_loss, rmse_hu, bias_hu

    def discriminator_loss(self, x: torch.Tensor, y: torch.Tensor, reg_weight: int = 10):
        d_real = self.discriminator(self.inner(y))
        with torch.no_grad():
            fake = self.generator(x)
        d_fake = self.discriminator(self.inner(fake))
        d_loss = -torch.mean(d_real) + torch.mean(d_fake)
        gp_loss = self.discriminator.regularisation(self.inner(y), self.inner(fake), reg_weight)
        loss = d_loss + gp_loss
        return loss, d_loss, gp_loss
        

    def perceptual_loss(self, x: torch.Tensor, y: torch.Tensor, reg_weight: float = 5):
        offset = x.shape[0]
        features = self.feature_extractor(self.inner(x), self.inner(y))
        loss = torch.nn.functional.mse_loss(features[:offset], features[offset:], reduction='mean')
        return loss * reg_weight

    def generator_mode(self):
        self.generator.train(True)
        self.generator.requires_grad_(True)
        self.feature_extractor.train(True)
        self.discriminator.train(False)
        self.discriminator.requires_grad_(False)

    def discriminator_mode(self):
        self.generator.train(False)
        self.generator.requires_grad_(False)
        self.discriminator.train(True)
        self.discriminator.requires_grad_(True)

    def optimizer_specs(self, lr):
        return {
            'generator': self.generator.parameter_groups(lr),
            'discriminator': self.discriminator.parameter_groups(lr),
        }

    def train_step(self, clean_all, noisy_all, chunk, optimizers, cfg):
        opt_d, opt_g = optimizers['discriminator'], optimizers['generator']
        N, n_critic, subset = clean_all.shape[0], cfg['n_critic'], cfg['subset_size']
        reg_weight, p_weight, max_norm = cfg['reg_weight'], cfg['perceptual_weight'], cfg['clip_grad_norm']
        logged = {'D-TotalLoss': 0.0, 'D-DiscriminatorLoss': 0.0, 'D-GPLoss': 0.0, 'D-Wasserstein': 0.0}

        self.discriminator_mode()
        for _ in range(n_critic):
            idx = torch.randperm(N, device=clean_all.device)[:subset]
            opt_d.zero_grad(set_to_none=True)
            loss, d_loss, gp_loss = self.discriminator_loss(noisy_all[idx], clean_all[idx], reg_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=max_norm)
            opt_d.step()
            logged['D-TotalLoss'] += loss.item() / n_critic
            logged['D-DiscriminatorLoss'] += d_loss.item() / n_critic
            logged['D-GPLoss'] += gp_loss.item() / n_critic
            logged['D-Wasserstein'] += -d_loss.item() / n_critic

        self.generator_mode()
        opt_g.zero_grad(set_to_none=True)
        loss, g_loss, p_loss, rmse_hu, bias_hu = self.generator_loss(noisy_all[chunk], clean_all[chunk], p_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=max_norm)
        opt_g.step()

        logged.update({'G-TotalLoss': loss.item(), 'G-GeneratorLoss': g_loss.item(),
                       'G-PerceptionLoss': p_loss.item(), 'RMSE-HU': rmse_hu.item(), 'Bias-HU': bias_hu.item()})

        return logged

    def forward(self, x: torch.Tensor):
        assert x.dim() == 4, 'Input must be of shape [N, T*Z, H, W]'
        return self.generator(x)




    

