import argparse

from engine.factory import build_model, build_optimizers, count_parameters, create_data_objects, resolve_device
from engine.trainer import Trainer
from utils.cli import build_train_parser, load_defaults, namespace_to_dict
from utils.io import ensure_dir, save_json, save_yaml
from utils.seed import set_seed


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=str, default='configs/default.yaml')
    known_args, _ = config_parser.parse_known_args()
    defaults = load_defaults(known_args.config)
    parser = build_train_parser(defaults)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.train_base_only:
        args.train_with_residual_diffusion = False
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)
    ensure_dir(output_dir / 'metrics')
    ensure_dir(output_dir / 'figures')
    ensure_dir(output_dir / 'checkpoints')
    save_yaml(namespace_to_dict(args), output_dir / 'config_snapshot.yaml')

    datasets, normalizer, metadata, loaders = create_data_objects(args, device)
    model = build_model(args).to(device)
    base_optimizer, diffusion_optimizer = build_optimizers(model, args)

    parameter_stats = count_parameters(model)
    data_overview = {
        'dataset_sizes': {split: len(dataset) for split, dataset in datasets.items()},
        'boundaries': metadata['boundaries'],
        'parameter_stats': parameter_stats,
        'normalizer': normalizer.to_dict(),
    }
    save_json(data_overview, output_dir / 'metrics' / 'data_overview.json')

    print('Device: {0}'.format(device))
    print('Dataset sizes: {0}'.format(data_overview['dataset_sizes']))
    print('Parameters: total={0}, trainable={1}'.format(parameter_stats['total'], parameter_stats['trainable']))
    print('Resolved TSFM encoder: {0}'.format(getattr(model.encoder, 'resolved_name', type(model.encoder).__name__)))
    print('Encoder fallback mode: {0}'.format(getattr(model.encoder, 'is_fallback', False)))
    print('Source locs: {0} | Target loc: {1}'.format(args.source_locs, args.target_loc))

    trainer = Trainer(
        model=model,
        base_optimizer=base_optimizer,
        diffusion_optimizer=diffusion_optimizer,
        loaders=loaders,
        normalizer=normalizer,
        args=args,
        device=device,
    )
    trainer.train()


if __name__ == '__main__':
    main()
