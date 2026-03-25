import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from engine.evaluator import Evaluator
from engine.factory import build_model, create_data_objects, resolve_device
from utils.io import ensure_dir, load_checkpoint, save_json
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference on the target-domain test windows.')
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
        config['output_dir'] = str(checkpoint_path.parent.parent / 'infer')
    else:
        config['output_dir'] = cli_args.output_dir

    args = SimpleNamespace(**config)
    set_seed(getattr(args, 'seed', 42))
    device = resolve_device(args.device)
    output_dir = ensure_dir(args.output_dir)
    predictions_dir = ensure_dir(output_dir / 'predictions')

    _, normalizer, _, loaders = create_data_objects(args, device)
    model = build_model(args).to(device)
    model.load_state_dict(checkpoint['model_state'])

    evaluator = Evaluator(model=model, normalizer=normalizer, device=device, args=args)
    memory_bank = evaluator.build_memory_bank(loaders['source_memory'])
    use_diffusion = bool(config.get('diffusion_trained', False))
    predictions = evaluator.predict_windows(
        loaders['target_test'],
        memory_bank,
        use_diffusion=use_diffusion,
        desc='Infer target_test',
    )
    metrics, artifacts = evaluator.summarize_predictions(
        predictions,
        split_name='target_test',
        output_dir=output_dir,
        save_plots=True,
    )

    np.savez(
        predictions_dir / 'target_window_predictions.npz',
        base_windows=predictions['base_windows'],
        final_windows=predictions['final_windows'],
        target_windows=predictions['target_windows'],
        loc_ids=predictions['loc_ids'],
        future_starts=predictions['future_starts'],
        sample_ids=predictions['sample_ids'],
    )

    target_loc = int(args.target_loc)
    if target_loc in artifacts['final_series'] and target_loc in artifacts['base_series']:
        np.savez(
            predictions_dir / 'target_stitched_predictions.npz',
            target_series=artifacts['final_series'][target_loc]['target'],
            base_series=artifacts['base_series'][target_loc]['pred'],
            final_series=artifacts['final_series'][target_loc]['pred'],
            time_index=artifacts['final_series'][target_loc]['time_index'],
        )

    summary = {
        'checkpoint': str(checkpoint_path),
        'diffusion_trained': use_diffusion,
        'metrics': metrics,
    }
    save_json(summary, output_dir / 'metrics' / 'inference_summary.json')
    print('Inference output saved to {0}'.format(output_dir))
    print('Target-test base/final RMSE: {0:.6f} / {1:.6f}'.format(
        metrics['stitched_metrics']['base']['RMSE'],
        metrics['stitched_metrics']['final']['RMSE'],
    ))


if __name__ == '__main__':
    main()
