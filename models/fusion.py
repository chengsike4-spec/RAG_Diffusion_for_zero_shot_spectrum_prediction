import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(hidden_dim):
    for groups in (8, 4, 2):
        if int(hidden_dim) % groups == 0:
            return groups
    return 1


class FeatureFiLM(nn.Module):
    def __init__(self, cond_dim, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(int(cond_dim), int(hidden_dim) * 2)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return x * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)


class TemporalResidualBlock(nn.Module):
    def __init__(self, hidden_dim, cond_dim, kernel_size=3, dropout=0.0):
        super().__init__()
        padding = int(kernel_size) // 2
        groups = _num_groups(hidden_dim)
        self.norm1 = nn.GroupNorm(groups, int(hidden_dim))
        self.norm2 = nn.GroupNorm(groups, int(hidden_dim))
        self.conv1 = nn.Conv1d(int(hidden_dim), int(hidden_dim), kernel_size=int(kernel_size), padding=padding)
        self.conv2 = nn.Conv1d(
            int(hidden_dim),
            int(hidden_dim),
            kernel_size=int(kernel_size),
            padding=padding,
            groups=1,
        )
        self.film = FeatureFiLM(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x, cond):
        residual = x
        hidden = self.conv1(F.gelu(self.norm1(x)))
        hidden = self.film(hidden, cond)
        hidden = self.conv2(F.gelu(self.norm2(hidden)))
        hidden = self.dropout(hidden)
        return residual + hidden


class ResidualConditionFusion(nn.Module):
    def __init__(self, feature_dim, z_dim, cond_dim):
        super().__init__()
        token_input_dim = int(feature_dim) * 3
        global_input_dim = int(z_dim) * 2 + int(feature_dim)
        self.token_proj = nn.Sequential(
            nn.Linear(token_input_dim, int(cond_dim)),
            nn.GELU(),
            nn.LayerNorm(int(cond_dim)),
            nn.Linear(int(cond_dim), int(cond_dim)),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_input_dim, int(cond_dim)),
            nn.GELU(),
            nn.LayerNorm(int(cond_dim)),
            nn.Linear(int(cond_dim), int(cond_dim)),
        )

    def forward(self, y_base, z_inv, z_dom, r_full, r_proto):
        if r_full is None:
            r_full = r_proto
        assert y_base.shape == r_proto.shape == r_full.shape
        token_input = torch.cat([y_base, r_proto, r_full], dim=-1)
        token_cond = self.token_proj(token_input)
        base_summary = y_base.mean(dim=1)
        global_input = torch.cat([z_inv, z_dom, base_summary], dim=-1)
        global_cond = self.global_proj(global_input)
        return {
            'token_cond': token_cond,
            'global_cond': global_cond,
        }
