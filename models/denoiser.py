import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import TemporalResidualBlock


def timestep_embedding(timesteps, dim, max_period=10000):
    half_dim = int(dim) // 2
    exponent = -math.log(float(max_period)) * torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
    exponent = exponent / max(half_dim - 1, 1)
    freqs = torch.exp(exponent)
    angles = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if int(dim) % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResidualDiffusionDenoiser(nn.Module):
    def __init__(self, feature_dim, hidden_dim, cond_dim, depth=4):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.input_proj = nn.Linear(int(feature_dim), self.hidden_dim)
        self.token_proj = nn.Linear(int(cond_dim), self.hidden_dim)
        self.global_proj = nn.Linear(int(cond_dim), self.hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.blocks = nn.ModuleList([
            TemporalResidualBlock(self.hidden_dim, self.hidden_dim, kernel_size=3, dropout=0.0)
            for _ in range(int(depth))
        ])
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.output_proj = nn.Linear(self.hidden_dim, int(feature_dim))

    def forward(self, noisy_residual, timesteps, token_cond, global_cond):
        assert noisy_residual.ndim == 3, 'Expected (B, horizon, feature), got {0}'.format(tuple(noisy_residual.shape))
        hidden = self.input_proj(noisy_residual) + self.token_proj(token_cond)
        hidden = hidden.transpose(1, 2)

        time_cond = self.time_mlp(timestep_embedding(timesteps, self.hidden_dim))
        cond = time_cond + self.global_proj(global_cond)
        for block in self.blocks:
            hidden = block(hidden, cond)

        hidden = hidden.transpose(1, 2)
        hidden = self.output_norm(hidden)
        return self.output_proj(hidden)
