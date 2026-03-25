import os
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('USE_TORCH', '1')

from pathlib import Path

import torch
import torch.nn as nn


AUTO_TSFM_KEYWORDS = ('chronos', 'timesfm', 'tsfm')


def _dedupe_keep_order(values):
    result = []
    seen = set()
    for value in values:
        if (not value) or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def discover_local_tsfm_candidates():
    candidates = []
    env_candidate = os.environ.get('TSFM_MODEL')
    if env_candidate:
        candidates.append(env_candidate)

    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        for repo in cache.repos:
            repo_id = getattr(repo, 'repo_id', '') or ''
            if any(keyword in repo_id.lower() for keyword in AUTO_TSFM_KEYWORDS):
                candidates.append(repo_id)
    except Exception:
        pass

    cwd = Path.cwd()
    for pattern in ('*chronos*', '*timesfm*', '*tsfm*'):
        for path in cwd.glob(pattern):
            if path.is_dir() and (path / 'config.json').exists():
                candidates.append(str(path))

    return _dedupe_keep_order(candidates)


class BaseTSFMEncoder(nn.Module):
    def __init__(self, pooling='mean'):
        super().__init__()
        self.pooling = str(pooling)
        self.output_dim = None
        self.is_fallback = False
        self.resolved_name = None

    def pool_tokens(self, hidden_tokens):
        if self.pooling == 'mean':
            return hidden_tokens.mean(dim=1)
        if self.pooling == 'last':
            return hidden_tokens[:, -1]
        if self.pooling == 'attention':
            weights = torch.softmax(hidden_tokens.pow(2).mean(dim=-1), dim=1)
            return torch.sum(weights.unsqueeze(-1) * hidden_tokens, dim=1)
        raise ValueError('Unsupported pooling mode: {0}'.format(self.pooling))

    def get_trainable_blocks(self):
        return []


class ChronosEncoderWrapper(BaseTSFMEncoder):
    def __init__(self, model_name, input_dim, pooling='mean'):
        super().__init__(pooling=pooling)
        from transformers import AutoConfig, T5EncoderModel

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        self.backbone = T5EncoderModel.from_pretrained(model_name, local_files_only=True)
        hidden_size = int(getattr(config, 'd_model', getattr(config, 'hidden_size', 512)))
        self.input_projection = nn.Linear(int(input_dim), hidden_size)
        self.pre_norm = nn.LayerNorm(hidden_size)
        self.output_dim = hidden_size
        self.resolved_name = str(model_name)

    def get_trainable_blocks(self):
        if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'block'):
            return list(self.backbone.encoder.block)
        if hasattr(self.backbone, 'block'):
            return list(self.backbone.block)
        return []

    def forward(self, x):
        assert x.ndim == 3, 'Expected (B, H, F), got {0}'.format(tuple(x.shape))
        inputs_embeds = self.pre_norm(self.input_projection(x))
        outputs = self.backbone(inputs_embeds=inputs_embeds, output_hidden_states=True, return_dict=True)
        hidden_tokens = outputs.last_hidden_state
        pooled_embedding = self.pool_tokens(hidden_tokens)
        return {
            'hidden_tokens': hidden_tokens,
            'pooled_embedding': pooled_embedding,
        }


class HFLocalEncoderWrapper(BaseTSFMEncoder):
    def __init__(self, model_name, input_dim, pooling='mean'):
        super().__init__(pooling=pooling)
        from transformers import AutoConfig, AutoModel

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        self.backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        hidden_size = int(getattr(config, 'hidden_size', getattr(config, 'd_model', 256)))
        self.input_projection = nn.Linear(int(input_dim), hidden_size)
        self.pre_norm = nn.LayerNorm(hidden_size)
        self.output_dim = hidden_size
        self.resolved_name = str(model_name)

    def get_trainable_blocks(self):
        if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layer'):
            return list(self.backbone.encoder.layer)
        if hasattr(self.backbone, 'layers'):
            return list(self.backbone.layers)
        return []

    def forward(self, x):
        assert x.ndim == 3, 'Expected (B, H, F), got {0}'.format(tuple(x.shape))
        inputs_embeds = self.pre_norm(self.input_projection(x))
        outputs = self.backbone(inputs_embeds=inputs_embeds, output_hidden_states=True, return_dict=True)
        hidden_tokens = outputs.last_hidden_state
        pooled_embedding = self.pool_tokens(hidden_tokens)
        return {
            'hidden_tokens': hidden_tokens,
            'pooled_embedding': pooled_embedding,
        }


class FallbackTransformerEncoder(BaseTSFMEncoder):
    def __init__(self, input_dim, model_dim=256, pooling='mean', max_length=512, num_layers=2, num_heads=8):
        super().__init__(pooling=pooling)
        self.is_fallback = True
        self.resolved_name = 'fallback_transformer'
        self.output_dim = int(model_dim)
        self.input_projection = nn.Linear(int(input_dim), int(model_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, int(max_length), int(model_dim)))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(model_dim),
            nhead=max(1, min(int(num_heads), int(model_dim))),
            dim_feedforward=int(model_dim) * 4,
            dropout=0.0,
            batch_first=True,
            activation='gelu',
            norm_first=True,
        )
        self.contextualizer = nn.TransformerEncoder(encoder_layer, num_layers=int(num_layers))

    def get_trainable_blocks(self):
        return list(self.contextualizer.layers)

    def forward(self, x):
        assert x.ndim == 3, 'Expected (B, H, F), got {0}'.format(tuple(x.shape))
        hidden_tokens = self.input_projection(x)
        hidden_tokens = hidden_tokens + self.position_embedding[:, : x.shape[1], :]
        hidden_tokens = self.contextualizer(hidden_tokens)
        pooled_embedding = self.pool_tokens(hidden_tokens)
        return {
            'hidden_tokens': hidden_tokens,
            'pooled_embedding': pooled_embedding,
        }


def _load_hf_encoder(model_name, input_dim, pooling):
    wrapper_cls = ChronosEncoderWrapper if 'chronos' in str(model_name).lower() else HFLocalEncoderWrapper
    return wrapper_cls(model_name=model_name, input_dim=input_dim, pooling=pooling)


def _configure_trainability(encoder, freeze_tsfm, unfreeze_last_n_layers):
    if getattr(encoder, 'is_fallback', False):
        return encoder

    if hasattr(encoder, 'backbone'):
        for parameter in encoder.backbone.parameters():
            parameter.requires_grad = not bool(freeze_tsfm)

        if bool(freeze_tsfm) and int(unfreeze_last_n_layers) > 0:
            blocks = encoder.get_trainable_blocks()
            for block in blocks[-int(unfreeze_last_n_layers):]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

    for module_name in ('input_projection', 'pre_norm'):
        module = getattr(encoder, module_name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad = True
    return encoder


def build_tsfm_encoder(tsfm_name, input_dim, model_dim, pooling, freeze_tsfm, unfreeze_last_n_layers=0):
    requested_name = str(tsfm_name)
    lowered_name = requested_name.lower()
    encoder = None

    if lowered_name == 'fallback':
        encoder = FallbackTransformerEncoder(input_dim=input_dim, model_dim=model_dim, pooling=pooling)
        return encoder

    candidates = []
    if lowered_name == 'auto':
        candidates = discover_local_tsfm_candidates()
    else:
        candidates = [requested_name]

    errors = []
    for candidate in candidates:
        try:
            encoder = _load_hf_encoder(candidate, input_dim=input_dim, pooling=pooling)
            break
        except Exception as exc:
            errors.append('{0}: {1}'.format(candidate, exc))

    if encoder is None:
        warning = 'TSFM load failed; using fallback encoder.'
        if errors:
            warning = warning + ' Errors: ' + ' | '.join(errors)
        print(warning)
        encoder = FallbackTransformerEncoder(input_dim=input_dim, model_dim=model_dim, pooling=pooling)

    return _configure_trainability(encoder, freeze_tsfm=freeze_tsfm, unfreeze_last_n_layers=unfreeze_last_n_layers)
