
import math
import torch
from torch import nn
from ddm.utils import convert_str_to_activ

class TimeEmbedding(nn.Module):

    def __init__(self, emb_dim: int, base: int = 10000):
        super().__init__()
        self.emb_dim = emb_dim
        self.half_dim = emb_dim // 2
        self.base = base

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freq_id = torch.arange(self.half_dim, dtype=torch.float32, device=t.device)
        angles = t.unsqueeze(-1) * torch.exp(-math.log(self.base) * freq_id / self.half_dim).unsqueeze(0)
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


def _choose_num_heads(channels: int, preferred: int = 4) -> int:
    for heads in [preferred, 2, 1]:
        if channels % heads == 0:
            return heads
    return 1


class ConditionCrossAttention(nn.Module):

    def __init__(
        self,
        feature_dim: int,
        cond_dim: int,
        cond_emb_dim: int,
        token_dim: int,
        activation: nn.Module = nn.GELU(),
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.scalar_proj = nn.Linear(1, token_dim)
        self.cond_index_emb = nn.Parameter(torch.randn(cond_dim, token_dim))
        self.cond_context_proj = nn.Linear(cond_emb_dim, token_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=_choose_num_heads(feature_dim),
            kdim=token_dim,
            vdim=token_dim,
            batch_first=True,
        )
        self.out_proj = nn.Sequential(nn.Linear(feature_dim, feature_dim), activation)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x: torch.Tensor, c_raw: torch.Tensor, cond_emb: torch.Tensor):
        if c_raw is None or cond_emb is None:
            return x
        cond_tokens = self.scalar_proj(c_raw.unsqueeze(-1))
        cond_tokens = cond_tokens + self.cond_index_emb.unsqueeze(0)
        cond_tokens = cond_tokens + self.cond_context_proj(cond_emb).unsqueeze(1)
        x_seq = x.transpose(1, 2)
        attn_out, _ = self.attn(x_seq, cond_tokens, cond_tokens, need_weights=False)
        x_seq = self.norm(x_seq + self.out_proj(attn_out))
        return x_seq.transpose(1, 2)


class DownBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        film_dim: int | None = None,
        cross_attn_cond_dim: int | None = None,
        cross_attn_token_dim: int | None = None,
    ):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.time_proj = nn.Sequential(nn.Linear(time_dim, out_channels), activation)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.film_proj = nn.Linear(film_dim, 2 * out_channels) if film_dim is not None else None
        self.cross_attn = (
            ConditionCrossAttention(out_channels, cross_attn_cond_dim, film_dim, cross_attn_token_dim, activation)
            if cross_attn_cond_dim is not None and film_dim is not None and cross_attn_token_dim is not None
            else None
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond_emb: torch.Tensor | None = None, c_raw: torch.Tensor | None = None):
        x = self.conv1(x)
        if self.use_norm:
            x = self.norm1(x)

        x = x + self.time_proj(t_emb).unsqueeze(-1)

        x = self.conv2(x)
        if self.use_norm:
            x = self.norm2(x)

        if self.film_proj is not None and cond_emb is not None:
            scale, shift = torch.chunk(self.film_proj(cond_emb), 2, dim=1)
            x = x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        if self.cross_attn is not None:
            x = self.cross_attn(x, c_raw, cond_emb)

        return self.pool(x), x


class MidBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        film_dim: int | None = None,
        cross_attn_cond_dim: int | None = None,
        cross_attn_token_dim: int | None = None,
    ):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.time_proj = nn.Sequential(nn.Linear(time_dim, hidden_channels), activation)
        self.up = nn.ConvTranspose1d(hidden_channels, out_channels, kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.norm1 = nn.BatchNorm1d(hidden_channels)
        self.norm2 = nn.BatchNorm1d(hidden_channels)
        self.film_proj = nn.Linear(film_dim, 2 * hidden_channels) if film_dim is not None else None
        self.cross_attn = (
            ConditionCrossAttention(hidden_channels, cross_attn_cond_dim, film_dim, cross_attn_token_dim, activation)
            if cross_attn_cond_dim is not None and film_dim is not None and cross_attn_token_dim is not None
            else None
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond_emb: torch.Tensor | None = None, c_raw: torch.Tensor | None = None):
        x = self.conv1(x)
        if self.use_norm:
            x = self.norm1(x)

        x = self.conv2(x)
        if self.use_norm:
            x = self.norm2(x)

        x = x + self.time_proj(t_emb).unsqueeze(-1)
        if self.film_proj is not None and cond_emb is not None:
            scale, shift = torch.chunk(self.film_proj(cond_emb), 2, dim=1)
            x = x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        if self.cross_attn is not None:
            x = self.cross_attn(x, c_raw, cond_emb)
        return self.up(x)


class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        kernel_size: int = 3,
        padding: int = 1,
        padding_mode: str = "circular",
        activation: nn.Module = nn.GELU(),
        use_norm: bool = True,
        is_last: bool = False,
        film_dim: int | None = None,
        cross_attn_cond_dim: int | None = None,
        cross_attn_token_dim: int | None = None,
    ):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * in_channels, in_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.refine = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=padding, padding_mode=padding_mode),
            activation,
        )
        self.time_proj = nn.Sequential(nn.Linear(time_dim, in_channels), activation)
        self.up = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=2, stride=2)
        self.use_norm = use_norm
        self.is_last = is_last
        self.norm1 = nn.BatchNorm1d(in_channels)
        self.norm2 = nn.BatchNorm1d(in_channels)
        self.film_proj = nn.Linear(film_dim, 2 * in_channels) if film_dim is not None else None
        self.cross_attn = (
            ConditionCrossAttention(in_channels, cross_attn_cond_dim, film_dim, cross_attn_token_dim, activation)
            if cross_attn_cond_dim is not None and film_dim is not None and cross_attn_token_dim is not None
            else None
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond_emb: torch.Tensor | None = None, c_raw: torch.Tensor | None = None):
        x = self.fuse(x)
        if self.use_norm:
            x = self.norm1(x)

        x = x + self.time_proj(t_emb).unsqueeze(-1)

        x = self.refine(x)
        if self.use_norm:
            x = self.norm2(x)

        if self.film_proj is not None and cond_emb is not None:
            scale, shift = torch.chunk(self.film_proj(cond_emb), 2, dim=1)
            x = x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        if self.cross_attn is not None:
            x = self.cross_attn(x, c_raw, cond_emb)

        if not self.is_last:
            x = self.up(x)
        return x


class UNET(nn.Module):

    def __init__(
        self,
        N_dim=30,
        latent_channels=4,
        down_channels=[16, 32, 64, 128],
        middle_channel=64,
        up_channels=[128, 64, 32, 16],
        time_emb_dim=64,
        upsampling_factor=1,
        kernel_size=3,
        c_dim=4,
        c_dim_latent=16,
        c_net_hidden_layers=[16, 16],
        c_net_activation="GELU",
        c_net_last_activation="GELU",
        time_net_activation="GELU",
        time_net_last_activation="GELU",
        block_activation="GELU",
        padding_mode="circular",
        block_norms=[False, False, False],
        embed_c=True,
        film_conditioning=False,
        cross_attention_conditioning=False,
        special_condition_indices=None,
    ):
        super().__init__()

        cond_act = convert_str_to_activ(c_net_activation)
        cond_last_act = nn.Identity() if c_net_last_activation is None else convert_str_to_activ(c_net_last_activation)
        time_act = convert_str_to_activ(time_net_activation)
        time_last_act = convert_str_to_activ(time_net_last_activation)
        block_act = convert_str_to_activ(block_activation)

        self.upsampling = upsampling_factor > 1
        self.embed_c = embed_c
        self.film_conditioning = film_conditioning
        self.cross_attention_conditioning = cross_attention_conditioning
        self.N_dim = int(N_dim)
        self.c_dim_latent = c_dim_latent
        self.extra_x_channels = latent_channels
        self.special_condition_indices = sorted({int(i) for i in (special_condition_indices or []) if 0 <= int(i) < int(c_dim)})
        self.primary_condition_indices = [idx for idx in range(int(c_dim)) if idx not in self.special_condition_indices]

        self.null_c_emb = nn.Parameter(torch.randn(c_dim))
        self.null_x0_emb = nn.Parameter(torch.randn((latent_channels, N_dim)))

        def _build_cond_net(input_dim: int):
            layers = nn.ModuleList()
            layers.append(nn.Sequential(nn.Linear(input_dim, c_net_hidden_layers[0]), cond_act))
            for idx in range(len(c_net_hidden_layers) - 1):
                layers.append(nn.Sequential(nn.Linear(c_net_hidden_layers[idx], c_net_hidden_layers[idx + 1]), cond_act))
            layers.append(nn.Sequential(nn.Linear(c_net_hidden_layers[-1], c_dim_latent), cond_last_act))
            return layers

        self.cond_net = _build_cond_net(len(self.primary_condition_indices) if self.primary_condition_indices else c_dim)
        self.special_cond_net = _build_cond_net(len(self.special_condition_indices)) if self.special_condition_indices else None
        self.cond_fuse = (
            nn.Sequential(
                nn.Linear(2 * c_dim_latent, c_dim_latent),
                cond_act,
                nn.Linear(c_dim_latent, c_dim_latent),
                cond_last_act,
            )
            if self.special_cond_net is not None and self.primary_condition_indices
            else None
        )

        self.time_embed = TimeEmbedding(emb_dim=time_emb_dim)
        merged_time_dim = time_emb_dim + c_dim_latent if embed_c else time_emb_dim
        self.time_net = nn.Sequential(
            nn.Linear(merged_time_dim, merged_time_dim),
            time_act,
            nn.Linear(merged_time_dim, merged_time_dim),
            time_last_act,
        )

        pad_mode = padding_mode
        self.input_proj = nn.Conv1d(latent_channels + c_dim_latent + self.extra_x_channels + 1, down_channels[0], kernel_size=3, padding=1, padding_mode=pad_mode)
        self.input_pad = nn.ConstantPad1d(1, 1)
        self.input_upsample = nn.Upsample(scale_factor=upsampling_factor, mode="nearest")
        self.x0_proj = nn.Conv1d(self.extra_x_channels, self.extra_x_channels, kernel_size=1)
        self.input_film = nn.Linear(c_dim_latent, 2 * down_channels[0]) if film_conditioning else None
        self.input_cross_attn = (
            ConditionCrossAttention(down_channels[0], c_dim, c_dim_latent, c_dim_latent, block_act)
            if cross_attention_conditioning
            else None
        )

        self.down_blocks = nn.ModuleList()
        for idx in range(len(down_channels) - 1):
            self.down_blocks.append(
                DownBlock(
                    in_channels=down_channels[idx],
                    out_channels=down_channels[idx + 1],
                    time_dim=merged_time_dim,
                    kernel_size=kernel_size,
                    padding_mode=pad_mode,
                    activation=block_act,
                    use_norm=block_norms[0],
                    film_dim=c_dim_latent if film_conditioning else None,
                    cross_attn_cond_dim=c_dim if cross_attention_conditioning else None,
                    cross_attn_token_dim=c_dim_latent if cross_attention_conditioning else None,
                )
            )

        self.mid_block = MidBlock(
            in_channels=down_channels[-1],
            hidden_channels=middle_channel,
            out_channels=up_channels[0],
            time_dim=merged_time_dim,
            kernel_size=kernel_size,
            padding_mode=pad_mode,
            activation=block_act,
            use_norm=block_norms[1],
            film_dim=c_dim_latent if film_conditioning else None,
            cross_attn_cond_dim=c_dim if cross_attention_conditioning else None,
            cross_attn_token_dim=c_dim_latent if cross_attention_conditioning else None,
        )

        self.up_blocks = nn.ModuleList()
        for idx in range(len(up_channels) - 1):
            is_last = idx == len(up_channels) - 2
            next_channels = up_channels[idx] if is_last else up_channels[idx + 1]
            self.up_blocks.append(
                UpBlock(
                    in_channels=up_channels[idx],
                    out_channels=next_channels,
                    time_dim=merged_time_dim,
                    kernel_size=kernel_size,
                    padding_mode=pad_mode,
                    activation=block_act,
                    use_norm=block_norms[2],
                    is_last=is_last,
                    film_dim=c_dim_latent if film_conditioning else None,
                    cross_attn_cond_dim=c_dim if cross_attention_conditioning else None,
                    cross_attn_token_dim=c_dim_latent if cross_attention_conditioning else None,
                )
            )

        self.out_proj = nn.Sequential(
            nn.Conv1d(up_channels[-2], up_channels[-1], kernel_size=1),
            block_act,
        )
        self.out_head = nn.Conv1d(up_channels[-1], latent_channels + 1, kernel_size=1)
        self.out_pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def infer(self, x, alpha, c, x0, t):
        with torch.no_grad():
            return self.forward(x, alpha, c, x0, t)

    def _encode_condition(self, c: torch.Tensor) -> torch.Tensor:
        if self.special_cond_net is None:
            for layer in self.cond_net:
                c = layer(c)
            return c

        branch_outputs = []
        if self.primary_condition_indices:
            c_primary = c[:, self.primary_condition_indices]
            for layer in self.cond_net:
                c_primary = layer(c_primary)
            branch_outputs.append(c_primary)

        c_special = c[:, self.special_condition_indices]
        for layer in self.special_cond_net:
            c_special = layer(c_special)
        branch_outputs.append(c_special)

        if len(branch_outputs) == 1:
            return branch_outputs[0]

        fused = torch.cat(branch_outputs, dim=1)
        return self.cond_fuse(fused)

    def _pad_airfoil_like(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_pad(x)
        x[:, 2, -1] = 0
        x[:, 2, 0] = 0
        return x

    @staticmethod
    def _center_crop_or_pad(x: torch.Tensor, target: int) -> torch.Tensor:
        if x.shape[-1] == target:
            return x
        if x.shape[-1] > target:
            start = max(0, (x.shape[-1] - target) // 2)
            return x[..., start : start + target]
        pad_total = target - x.shape[-1]
        left = pad_total // 2
        right = pad_total - left
        return F.pad(x, (left, right))

    @classmethod
    def _match_length(cls, a: torch.Tensor, b: torch.Tensor):
        if a.shape[-1] == b.shape[-1]:
            return a, b
        target = min(a.shape[-1], b.shape[-1])
        return cls._center_crop_or_pad(a, target), cls._center_crop_or_pad(b, target)

    def forward(self, x, alpha, c, x0, t):

        x = self._pad_airfoil_like(x)
        x0 = self._pad_airfoil_like(x0)
        x0 = self.x0_proj(x0)
        x = torch.cat((x, x0), dim=1)

        if self.upsampling:
            x = self.input_upsample(x)

        alpha = alpha.unsqueeze(1).repeat(1, 1, x.shape[2])
        x = torch.cat((x, alpha), dim=1)

        cond_emb = self._encode_condition(c)
        time_emb = self.time_embed(t)
        if self.embed_c:
            time_emb = torch.cat((time_emb, cond_emb), dim=1)
        time_emb = self.time_net(time_emb)

        cond_map = cond_emb.unsqueeze(2).repeat(1, 1, x.shape[2])
        x = torch.cat((x, cond_map), dim=1)
        x = self.input_proj(x)
        if self.input_film is not None:
            scale, shift = torch.chunk(self.input_film(cond_emb), 2, dim=1)
            x = x * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        if self.input_cross_attn is not None:
            x = self.input_cross_attn(x, c, cond_emb)

        residuals = []
        for block in self.down_blocks:
            x, skip = block(
                x,
                time_emb,
                cond_emb if self.film_conditioning or self.cross_attention_conditioning else None,
                c if self.cross_attention_conditioning else None,
            )
            residuals.append(skip)

        x = self.mid_block(
            x,
            time_emb,
            cond_emb if self.film_conditioning or self.cross_attention_conditioning else None,
            c if self.cross_attention_conditioning else None,
        )

        for block in self.up_blocks:
            skip = residuals.pop()
            x, skip = self._match_length(x, skip)
            x = torch.cat((x, skip), dim=1)
            x = block(
                x,
                time_emb,
                cond_emb if self.film_conditioning or self.cross_attention_conditioning else None,
                c if self.cross_attention_conditioning else None,
            )

        x = self.out_proj(x)
        x = self.out_head(x)

        if self.upsampling:
            x = self.out_pool(x)

        alpha_out = torch.mean(x[:, -1, :], dim=1, keepdim=True)
        x_out = x[:, :-1, :]

        x_out = self._center_crop_or_pad(x_out, self.N_dim)
        return x_out, alpha_out
