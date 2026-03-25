import torch
from torch.utils.data import DataLoader

from data.preprocessing import prepare_data_bundle
from models.base_predictor import BasePredictor
from models.diffusion import ResidualDiffusionRefiner
from models.domain_adv import DomainClassifier
from models.heads import DomainHead, InvariantHead
from models.system import BaseResidualSpectrumModel
from models.tsfm_encoder import build_tsfm_encoder


FEATURE_DIM = 250


def resolve_device(device_name):
    device_name = str(device_name)
    if device_name.startswith('cuda') and not torch.cuda.is_available():
        print('CUDA requested but unavailable. Falling back to CPU.')
        return torch.device('cpu')
    return torch.device(device_name)


def create_data_objects(args, device):
    datasets, normalizer, metadata = prepare_data_bundle(
        csv_path=args.csv_path,
        source_locs=args.source_locs,
        target_loc=args.target_loc,
        history=args.history,
        horizon=args.horizon,
        train_stride=args.train_stride,
        eval_stride=args.eval_stride,
        norm_type=args.norm_type,
        use_source_val=args.use_source_val,
        source_val_ratio=args.source_val_ratio,
    )
    pin_memory = bool(device.type == 'cuda')
    loaders = {
        'source_train': DataLoader(
            datasets['source_train'],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
        'source_memory': DataLoader(
            datasets['source_train'],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
        'source_val': DataLoader(
            datasets['source_val'],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
        'target_test': DataLoader(
            datasets['target_test'],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
    }
    return datasets, normalizer, metadata, loaders


def build_model(args):
    encoder = build_tsfm_encoder(
        tsfm_name=args.tsfm_name,
        input_dim=FEATURE_DIM,
        model_dim=args.base_hidden_dim,
        pooling=args.tsfm_pooling,
        freeze_tsfm=args.freeze_tsfm,
        unfreeze_last_n_layers=args.unfreeze_last_n_layers,
    )
    if encoder.output_dim is None:
        raise RuntimeError('TSFM encoder did not expose output_dim.')

    model = BaseResidualSpectrumModel(
        encoder=encoder,
        invariant_head=InvariantHead(encoder.output_dim, args.z_dim),
        domain_head=DomainHead(encoder.output_dim, args.z_dim),
        base_predictor=BasePredictor(
            feature_dim=FEATURE_DIM,
            horizon=args.horizon,
            token_dim=encoder.output_dim,
            z_dim=args.z_dim,
            hidden_dim=args.base_hidden_dim,
        ),
        diffusion_refiner=ResidualDiffusionRefiner(
            feature_dim=FEATURE_DIM,
            horizon=args.horizon,
            z_dim=args.z_dim,
            cond_dim=args.diff_hidden_dim,
            hidden_dim=args.diff_hidden_dim,
            num_steps=args.diff_num_steps,
        ),
        domain_classifier=DomainClassifier(input_dim=args.z_dim, num_domains=len(args.source_locs)),
        topk=args.topk,
        use_time_filter=args.use_time_filter,
    )
    return model


def build_optimizers(model, args):
    base_parameters = model.base_trainable_parameters()
    if not base_parameters:
        raise RuntimeError('No trainable parameters found for base phase.')
    base_optimizer = torch.optim.AdamW(base_parameters, lr=args.lr_base, weight_decay=args.weight_decay)

    diffusion_optimizer = None
    if (not args.train_base_only) and args.train_with_residual_diffusion and args.epochs_diff > 0:
        diff_parameters = model.diffusion_trainable_parameters()
        if not diff_parameters:
            raise RuntimeError('No trainable parameters found for diffusion phase.')
        diffusion_optimizer = torch.optim.AdamW(diff_parameters, lr=args.lr_diff, weight_decay=args.weight_decay)
    return base_optimizer, diffusion_optimizer


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {'total': int(total), 'trainable': int(trainable)}
