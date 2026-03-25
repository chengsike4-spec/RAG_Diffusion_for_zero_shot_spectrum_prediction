from __future__ import annotations

import torch
import torch.nn as nn


class RetrievalAdapter(nn.Module):
    def __init__(self, feature_dim: int, z_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, hidden_dim)
        self.film = nn.Linear(z_dim, hidden_dim * 2)
        self.norm = nn.LayerNorm(hidden_dim)
        self.residual = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.output_proj = nn.Linear(hidden_dim, feature_dim)

    def forward(self, retrieval_prior: torch.Tensor, z_dom: torch.Tensor) -> torch.Tensor:
        hidden = self.input_proj(retrieval_prior)
        gamma, beta = self.film(z_dom).chunk(2, dim=-1)
        hidden = self.norm(hidden * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1))
        hidden = hidden + self.residual(hidden)
        return self.output_proj(hidden)
