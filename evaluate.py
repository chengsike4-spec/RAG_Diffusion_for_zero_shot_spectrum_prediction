import argparse
from pathlib import Path
from types import SimpleNamespace

from engine.evaluator import Evaluator
from engine.factory import build_model, create_data_objects, resolve_device
from utils.io import ensure_dir, load_checkpoint, save_json
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a trained checkpoint.')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    return parser.parse_args()


def resolve_checkpoint_path(checkpoint):
    if checkpoint is not None:
        return Path(checkpoint)
    default_path = Path('outputs') / 'checkpoints' / 'best.pt'
    if default_path.exists():
        return default_path
    raise FileNotFoundError('Checkpoint was not provided and outputs/checkpoints/best.pt does not exist.')


def main():
    cli_args = parse_args()
    checkpoint_path = resolve_checkpoint_path(cli_args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, map_location='cpu')
    config = dict(checkpoint['config'])
    if cli_args.device is not None:
        config['device'] = cli_args.device
    if cli_args.batch_size is not None:
        config['batch_size'] = cli_args.batch_size
    if cli_args.num_workers is not None:
        config['num_workers'] = cli_args.num_workers
    if cli_args.output_dir is None:
        config['output_dir'] = str(checkpoint_path.parent.parent / 'eval')
    else:
        config['output_dir'] = cli_args.output_dir

    args = SimpleNamespace(**config)
    set_seed(getattr(args, 'seed', 42))
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)

    _, normalizer, _, loaders = create_data_objects(args, device)
    model = build_model(args).to(device)
    model.load_state_dict(checkpoint['model_state'])

    evaluator = Evaluator(model=model, normalizer=normalizer, device=device, args=args)
    memory_bank = evaluator.build_memory_bank(loaders['source_memory'])
    source_loader = loaders['source_val'] if len(loaders['source_val'].dataset) > 0 else loaders['source_memory']
    use_diffusion = bool(config.get('diffusion_trained', False))

    source_metrics, _, _ = evaluator.evaluate(
        source_loader,
        memory_bank,
        split_name='source_val',
        output_dir=output_dir,
        save_plots=False,
        use_diffusion=use_diffusion,
    )
    target_metrics, _, _ = evaluator.evaluate(
        loaders['target_test'],
        memory_bank,
        split_name='target_test',
        output_dir=output_dir,
        save_plots=True,
        use_diffusion=use_diffusion,
    )

    summary = {
        'checkpoint': str(checkpoint_path),
        'diffusion_trained': use_diffusion,
        'source_metrics': source_metrics,
        'target_metrics': target_metrics,
    }
    save_json(summary, output_dir / 'metrics' / 'evaluation_summary.json')
    print('Checkpoint: {0}'.format(checkpoint_path))
    print('Source-val base/final RMSE: {0:.6f} / {1:.6f}'.format(
        source_metrics['stitched_metrics']['base']['RMSE'],
        source_metrics['stitched_metrics']['final']['RMSE'],
    ))
    print('Target-test base/final RMSE: {0:.6f} / {1:.6f}'.format(
        target_metrics['stitched_metrics']['base']['RMSE'],
        target_metrics['stitched_metrics']['final']['RMSE'],
    ))


if __name__ == '__main__':
    main()
