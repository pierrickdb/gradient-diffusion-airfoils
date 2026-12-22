from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, 3, padding=1, padding_mode="circular"),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)

class SimpleGradientUNet1D(nn.Module):
    def __init__(self, z_channels: int, n_points: int, cond_dim: int = 4, alpha_dim: int = 1,
                 base: int = 64, time_dim: int = 64, self_condition: bool = False,
                 use_z_initial_condition: bool = False, use_z_from_initial_condition: bool = False):
        super().__init__()
        self.z_channels = z_channels
        self.n_points = n_points
        self.cond_dim = cond_dim
        self.alpha_dim = alpha_dim
        self.time_dim = time_dim
        self.self_condition = bool(self_condition)
        self.use_z_initial_condition = bool(use_z_initial_condition)
        self.use_z_from_initial_condition = bool(use_z_from_initial_condition)

        scalar_channels = cond_dim + alpha_dim + time_dim
        n_latent_inputs = 3
        if self.self_condition:
            n_latent_inputs += 1
        if self.use_z_initial_condition:
            n_latent_inputs += 1
        if self.use_z_from_initial_condition:
            n_latent_inputs += 1
        latent_channels = n_latent_inputs * z_channels
        in_ch = latent_channels + scalar_channels

        self.time = SinusoidalTimeEmbedding(time_dim)
        self.down1 = ConvBlock(in_ch, base)
        self.down2 = ConvBlock(base, base * 2)
        self.mid = ConvBlock(base * 2, base * 2)

        self.up1 = ConvBlock(base * 3, base)
        self.out = nn.Conv1d(base, z_channels, 1)
        self.pool = nn.AvgPool1d(2)

    @staticmethod
    def _match_len(x, target_len: int):
        if x.shape[-1] == target_len:
            return x
        if x.shape[-1] > target_len:
            return x[..., :target_len]
        return F.pad(x, (0, target_len - x.shape[-1]))

    def forward(self, delta_t, grad, z_current, c, alpha, t, self_cond=None,
                z_initial=None, z_from_initial=None):
        b, _, n = delta_t.shape
        t_emb = self.time(t).unsqueeze(-1).repeat(1, 1, n)
        c_map = c.unsqueeze(-1).repeat(1, 1, n)
        a_map = alpha.unsqueeze(-1).repeat(1, 1, n)
        parts = [delta_t, grad, z_current]
        if self.self_condition:
            if self_cond is None:
                self_cond = torch.zeros_like(delta_t)
            parts.append(self_cond)
        if self.use_z_initial_condition:
            if z_initial is None:
                z_initial = torch.zeros_like(delta_t)
            parts.append(z_initial)
        if self.use_z_from_initial_condition:
            if z_from_initial is None:
                z_from_initial = torch.zeros_like(delta_t)
            parts.append(z_from_initial)
        x = torch.cat([*parts, c_map, a_map, t_emb], dim=1)

        s1 = self.down1(x)
        x = self.pool(s1)
        x = self.down2(x)
        x = self.mid(x)
        x = F.interpolate(x, size=s1.shape[-1], mode="nearest")
        x = torch.cat([x, s1], dim=1)
        x = self.up1(x)
        return self.out(x)
