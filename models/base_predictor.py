import torch
import torch.nn as nn

from models.fusion import TemporalResidualBlock


def extrapolate_linear_trend(x_his, horizon):
    assert x_his.ndim == 3, 'Expected (B, history, feature), got {0}'.format(tuple(x_his.shape))
    history = int(x_his.shape[1])
    recent = x_his[:, -5:, :].mean(dim=1)
    previous = x_his[:, max(0, history - 10): max(0, history - 5), :]
    if previous.shape[1] == 0:
        previous = x_his[:, :5, :]
    previous = previous.mean(dim=1)
    slope = (recent - previous) / max(1.0, float(previous.shape[1]))
    steps = torch.arange(1, int(horizon) + 1, device=x_his.device, dtype=x_his.dtype).view(1, int(horizon), 1)
    trend = recent.unsqueeze(1) + steps * slope.unsqueeze(1)
    return trend


class BasePredictor(nn.Module):
    def __init__(self, feature_dim, horizon, token_dim, z_dim, hidden_dim):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        context_dim = self.feature_dim * 3 + int(token_dim) * 2 + int(z_dim)

        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.prior_weight_head = nn.Linear(self.hidden_dim, 3)
        self.token_proj = nn.Linear(self.feature_dim * 3, self.hidden_dim)
        self.context_to_token = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.dom_to_cond = nn.Sequential(
            nn.Linear(int(z_dim), self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, self.horizon, self.hidden_dim))
        self.blocks = nn.ModuleList([
            TemporalResidualBlock(self.hidden_dim, self.hidden_dim, kernel_size=3, dropout=0.0)
            for _ in range(3)
        ])
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.output_proj = nn.Linear(self.hidden_dim, self.feature_dim)

    def forward(self, x_his, hidden_tokens, pooled_embedding, z_dom, r_proto, r_full=None):
        assert x_his.ndim == 3 and x_his.shape[-1] == self.feature_dim
        assert hidden_tokens.ndim == 3
        assert pooled_embedding.ndim == 2
        assert z_dom.ndim == 2
        assert r_proto.shape[1:] == (self.horizon, self.feature_dim)
        if r_full is None:
            r_full = r_proto
        assert r_full.shape == r_proto.shape

        trend_prior = extrapolate_linear_trend(x_his, self.horizon)
        history_summary = torch.cat([
            x_his.mean(dim=1),
            x_his[:, -1, :],
            x_his[:, -5:, :].mean(dim=1),
        ], dim=-1)
        token_summary = hidden_tokens.mean(dim=1)
        context_input = torch.cat([history_summary, pooled_embedding, token_summary, z_dom], dim=-1)
        context = self.context_mlp(context_input)

        prior_weights = torch.softmax(self.prior_weight_head(context), dim=-1)
        prior = (
            prior_weights[:, 0].view(-1, 1, 1) * r_proto
            + prior_weights[:, 1].view(-1, 1, 1) * trend_prior
            + prior_weights[:, 2].view(-1, 1, 1) * r_full
        )

        token_input = torch.cat([prior, r_proto, trend_prior], dim=-1)
        hidden = self.token_proj(token_input)
        hidden = hidden + self.context_to_token(context).unsqueeze(1) + self.position_embedding
        hidden = hidden.transpose(1, 2)

        cond = context + self.dom_to_cond(z_dom)
        for block in self.blocks:
            hidden = block(hidden, cond)

        hidden = hidden.transpose(1, 2)
        correction = 0.35 * torch.tanh(self.output_proj(self.output_norm(hidden)))
        y_base = prior + correction
        return {
            'y_base': y_base,
            'trend_prior': trend_prior,
            'prior': prior,
            'mixture_weights': prior_weights,
        }
