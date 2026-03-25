from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models.memory_bank import SourceMemoryBank, smooth_future
from utils.io import ensure_dir, save_json
from utils.metrics import compute_grouped_stitched_metrics, compute_window_metrics
from utils.plotting import plot_target_curves, plot_target_heatmaps


class Evaluator(object):
    def __init__(self, model, normalizer, device, args):
        self.model = model
        self.normalizer = normalizer
        self.device = device
        self.args = args

    def _inverse_batch(self, tensor, loc_ids):
        values = tensor.detach().cpu().numpy()
        loc_ids = loc_ids.detach().cpu().numpy()
        restored = np.empty_like(values)
        for loc_id in np.unique(loc_ids):
            mask = loc_ids == loc_id
            restored[mask] = self.normalizer.inverse_transform(values[mask], int(loc_id))
        return restored.astype(np.float32)

    @torch.no_grad()
    def build_memory_bank(self, loader):
        self.model.eval()
        sample_ids = []
        loc_ids = []
        t_indices = []
        histories = []
        futures = []
        prototypes = []
        embeddings = []

        for batch in tqdm(loader, desc='Build source memory', leave=False):
            x_his = batch['x_his'].to(self.device)
            y_fut = batch['y_fut'].to(self.device)
            encoded = self.model.encode_history(x_his)
            sample_ids.append(batch['sample_id'])
            loc_ids.append(batch['loc_id'])
            t_indices.append(batch['t_index'])
            histories.append(batch['x_his'])
            futures.append(batch['y_fut'])
            prototypes.append(
                smooth_future(
                    y_fut,
                    time_kernel=self.args.proto_time_kernel,
                    freq_kernel=self.args.proto_freq_kernel,
                ).cpu()
            )
            embeddings.append(encoded['z_inv'].detach().cpu())

        if not sample_ids:
            raise RuntimeError('Source memory loader is empty; cannot build retrieval memory.')

        memory_bank = SourceMemoryBank(
            device=self.device,
            proto_time_kernel=self.args.proto_time_kernel,
            proto_freq_kernel=self.args.proto_freq_kernel,
        )
        memory_bank.update(
            sample_ids=torch.cat(sample_ids, dim=0),
            loc_ids=torch.cat(loc_ids, dim=0),
            t_indices=torch.cat(t_indices, dim=0),
            histories=torch.cat(histories, dim=0),
            futures=torch.cat(futures, dim=0),
            prototypes=torch.cat(prototypes, dim=0),
            embeddings=torch.cat(embeddings, dim=0),
        )
        return memory_bank

    @torch.no_grad()
    def predict_windows(self, loader, memory_bank, use_diffusion, desc='Predict'):
        self.model.eval()
        base_windows = []
        final_windows = []
        target_windows = []
        loc_ids = []
        future_starts = []
        sample_ids = []

        for batch in tqdm(loader, desc=desc, leave=False):
            x_his = batch['x_his'].to(self.device)
            prediction = self.model.predict(
                x_his=x_his,
                memory_bank=memory_bank,
                sample_ids=batch['sample_id'].to(self.device),
                t_indices=batch['t_index'].to(self.device),
                use_diffusion=use_diffusion,
            )
            base_windows.append(self._inverse_batch(prediction['y_base'], batch['loc_id']))
            final_windows.append(self._inverse_batch(prediction['y_final'], batch['loc_id']))
            target_windows.append(self._inverse_batch(batch['y_fut'], batch['loc_id']))
            loc_ids.append(batch['loc_id'].cpu().numpy())
            future_starts.append(batch['future_start'].cpu().numpy())
            sample_ids.append(batch['sample_id'].cpu().numpy())

        if not base_windows:
            raise RuntimeError('Prediction loader is empty.')

        return {
            'base_windows': np.concatenate(base_windows, axis=0),
            'final_windows': np.concatenate(final_windows, axis=0),
            'target_windows': np.concatenate(target_windows, axis=0),
            'loc_ids': np.concatenate(loc_ids, axis=0),
            'future_starts': np.concatenate(future_starts, axis=0),
            'sample_ids': np.concatenate(sample_ids, axis=0),
        }

    def summarize_predictions(self, predictions, split_name, output_dir=None, save_plots=False):
        base_window_metrics = compute_window_metrics(predictions['base_windows'], predictions['target_windows'])
        final_window_metrics = compute_window_metrics(predictions['final_windows'], predictions['target_windows'])

        base_stitched_macro, base_stitched_per_loc, base_series = compute_grouped_stitched_metrics(
            predictions['base_windows'],
            predictions['target_windows'],
            predictions['future_starts'],
            predictions['loc_ids'],
            self.args.horizon,
        )
        final_stitched_macro, final_stitched_per_loc, final_series = compute_grouped_stitched_metrics(
            predictions['final_windows'],
            predictions['target_windows'],
            predictions['future_starts'],
            predictions['loc_ids'],
            self.args.horizon,
        )

        metrics = {
            'window_metrics': {
                'base': base_window_metrics,
                'final': final_window_metrics,
            },
            'stitched_metrics': {
                'base': base_stitched_macro,
                'final': final_stitched_macro,
            },
            'per_loc_stitched': {
                'base': base_stitched_per_loc,
                'final': final_stitched_per_loc,
            },
            'num_windows': int(predictions['base_windows'].shape[0]),
        }

        if output_dir is not None:
            output_dir = Path(output_dir)
            metrics_dir = ensure_dir(output_dir / 'metrics')
            save_json(metrics, metrics_dir / '{0}_metrics.json'.format(split_name))

        if save_plots:
            target_loc = int(self.args.target_loc)
            if target_loc in final_series and target_loc in base_series:
                figures_dir = ensure_dir(Path(output_dir) / 'figures')
                target_series = final_series[target_loc]['target']
                base_pred = base_series[target_loc]['pred']
                final_pred = final_series[target_loc]['pred']
                time_index = final_series[target_loc]['time_index']
                plot_target_curves(
                    target_series=target_series,
                    base_series=base_pred,
                    final_series=final_pred,
                    time_index=time_index,
                    freq_indices=self.args.plot_freq_indices,
                    save_path=figures_dir / '{0}_curves.png'.format(split_name),
                    title='{0} curves on target loc {1}'.format(split_name, target_loc),
                )
                plot_target_heatmaps(
                    target_series=target_series,
                    base_series=base_pred,
                    final_series=final_pred,
                    save_dir=figures_dir,
                    prefix=split_name,
                )

        artifacts = {
            'base_series': base_series,
            'final_series': final_series,
        }
        return metrics, artifacts

    def evaluate(self, loader, memory_bank, split_name, output_dir=None, save_plots=False, use_diffusion=True):
        predictions = self.predict_windows(
            loader=loader,
            memory_bank=memory_bank,
            use_diffusion=use_diffusion,
            desc='Eval {0}'.format(split_name),
        )
        metrics, artifacts = self.summarize_predictions(
            predictions=predictions,
            split_name=split_name,
            output_dir=output_dir,
            save_plots=save_plots,
        )
        return metrics, artifacts, predictions
