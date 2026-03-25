import torch
import torch.nn as nn
import torch.nn.functional as F

from models.denoiser import ResidualDiffusionDenoiser
from models.fusion import ResidualConditionFusion


def _extract(buffer, timesteps, x_shape):
    gathered = buffer.gather(0, timesteps)
    return gathered.view(timesteps.shape[0], *([1] * (len(x_shape) - 1)))


class ResidualDiffusionRefiner(nn.Module):
    def __init__(self, feature_dim, horizon, z_dim, cond_dim, hidden_dim, num_steps=50, denoiser_depth=4):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.horizon = int(horizon)
        self.num_steps = int(num_steps)
        self.conditioner = ResidualConditionFusion(feature_dim=feature_dim, z_dim=z_dim, cond_dim=cond_dim)
        self.denoiser = ResidualDiffusionDenoiser(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            cond_dim=cond_dim,
            depth=denoiser_depth,
        )

        betas = torch.linspace(1e-4, 2e-2, steps=self.num_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1.0))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance.clamp(min=1e-8))
        self.register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            'posterior_mean_coef2',
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def q_sample(self, x_start, timesteps, noise):
        return (
            _extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
            + _extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * noise
        )

    def predict_start_from_noise(self, x_t, timesteps, noise):
        return (
            _extract(self.sqrt_recip_alphas_cumprod, timesteps, x_t.shape) * x_t
            - _extract(self.sqrt_recipm1_alphas_cumprod, timesteps, x_t.shape) * noise
        )

    def q_posterior(self, x_start, x_t, timesteps):
        mean = (
            _extract(self.posterior_mean_coef1, timesteps, x_t.shape) * x_start
            + _extract(self.posterior_mean_coef2, timesteps, x_t.shape) * x_t
        )
        variance = _extract(self.posterior_variance, timesteps, x_t.shape)
        return mean, variance

    def build_condition(self, y_base, z_inv, z_dom, r_full, r_proto):
        return self.conditioner(y_base=y_base, z_inv=z_inv, z_dom=z_dom, r_full=r_full, r_proto=r_proto)

    def training_loss(self, y_true, y_base, z_inv, z_dom, r_full, r_proto):
        residual_target = y_true - y_base.detach()
        noise = torch.randn_like(residual_target)
        timesteps = torch.randint(0, self.num_steps, (y_true.shape[0],), device=y_true.device, dtype=torch.long)
        noisy_residual = self.q_sample(residual_target, timesteps, noise)
        cond = self.build_condition(y_base=y_base.detach(), z_inv=z_inv, z_dom=z_dom, r_full=r_full, r_proto=r_proto)
        pred_noise = self.denoiser(noisy_residual, timesteps, cond['token_cond'], cond['global_cond'])
        loss = F.mse_loss(pred_noise, noise)
        return loss, {
            'residual_target': residual_target,
            'pred_noise': pred_noise,
            'noise': noise,
            'timesteps': timesteps,
        }

    @torch.no_grad()
    def sample(self, y_base, z_inv, z_dom, r_full, r_proto):
        cond = self.build_condition(y_base=y_base, z_inv=z_inv, z_dom=z_dom, r_full=r_full, r_proto=r_proto)
        current = torch.randn_like(y_base)

        for step in reversed(range(self.num_steps)):
            timesteps = torch.full((current.shape[0],), step, device=current.device, dtype=torch.long)
            pred_noise = self.denoiser(current, timesteps, cond['token_cond'], cond['global_cond'])
            x_start = self.predict_start_from_noise(current, timesteps, pred_noise)
            x_start = torch.clamp(x_start, -4.0, 4.0)
            model_mean, model_variance = self.q_posterior(x_start, current, timesteps)
            if step > 0:
                current = model_mean + torch.sqrt(model_variance) * torch.randn_like(current)
            else:
                current = model_mean
        return current
