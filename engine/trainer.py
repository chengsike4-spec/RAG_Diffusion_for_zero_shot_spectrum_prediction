from pathlib import Path

import torch
from tqdm import tqdm

from engine.evaluator import Evaluator
from engine.losses import compute_base_loss, compute_domain_adv_loss, compute_smoothness_loss
from models.domain_adv import grad_reverse
from utils.io import ensure_dir, load_checkpoint, save_checkpoint, save_json


class Trainer(object):
    def __init__(self, model, base_optimizer, diffusion_optimizer, loaders, normalizer, args, device):
        self.model = model
        self.base_optimizer = base_optimizer
        self.diffusion_optimizer = diffusion_optimizer
        self.loaders = loaders
        self.normalizer = normalizer
        self.args = args
        self.device = device
        self.output_dir = ensure_dir(args.output_dir)
        self.checkpoint_dir = ensure_dir(Path(self.output_dir) / 'checkpoints')
        self.metrics_dir = ensure_dir(Path(self.output_dir) / 'metrics')
        self.figures_dir = ensure_dir(Path(self.output_dir) / 'figures')
        self.evaluator = Evaluator(model=model, normalizer=normalizer, device=device, args=args)
        self.history = []
        self.best_source_rmse = float('inf')

    def _use_diffusion_for_phase(self, phase_name):
        if self.args.train_base_only:
            return False
        if not self.args.train_with_residual_diffusion:
            return False
        return phase_name == 'diff'

    def _source_eval_loader(self):
        source_val_loader = self.loaders['source_val']
        if len(source_val_loader.dataset) > 0:
            return source_val_loader, 'source_val'
        return self.loaders['source_memory'], 'source_train_proxy'

    def _train_one_epoch(self, phase_name, optimizer, memory_bank):
        self.model.train()
        meters = {
            'total': 0.0,
            'base': 0.0,
            'diff': 0.0,
            'adv': 0.0,
            'smooth': 0.0,
        }
        num_batches = 0
        iterator = tqdm(self.loaders['source_train'], desc='Train {0}'.format(phase_name), leave=False)

        for batch in iterator:
            x_his = batch['x_his'].to(self.device)
            y_fut = batch['y_fut'].to(self.device)
            sample_ids = batch['sample_id'].to(self.device)
            t_indices = batch['t_index'].to(self.device)
            domain_labels = batch['domain_label'].to(self.device)

            encoded = self.model.encode_history(x_his)
            retrieval = self.model.retrieve(
                encoded['z_inv'],
                memory_bank,
                sample_ids=sample_ids,
                t_indices=t_indices,
            )
            base_output = self.model.predict_base(x_his, encoded, retrieval)
            y_base = base_output['y_base']

            base_loss = compute_base_loss(y_base, y_fut)
            smooth_loss = compute_smoothness_loss(y_base, y_fut)
            domain_logits = self.model.domain_classifier(grad_reverse(encoded['z_inv'], 1.0))
            adv_loss = compute_domain_adv_loss(domain_logits, domain_labels)
            diff_loss = y_base.new_zeros(())

            total_loss = base_loss + self.args.lambda_adv * adv_loss + self.args.lambda_smooth * smooth_loss
            if self._use_diffusion_for_phase(phase_name):
                diff_loss, _ = self.model.diffusion_refiner.training_loss(
                    y_true=y_fut,
                    y_base=y_base,
                    z_inv=encoded['z_inv'],
                    z_dom=encoded['z_dom'],
                    r_full=retrieval.r_full,
                    r_proto=retrieval.r_proto,
                )
                total_loss = total_loss + self.args.lambda_diff * diff_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            meters['total'] += float(total_loss.detach().item())
            meters['base'] += float(base_loss.detach().item())
            meters['diff'] += float(diff_loss.detach().item())
            meters['adv'] += float(adv_loss.detach().item())
            meters['smooth'] += float(smooth_loss.detach().item())
            num_batches += 1

        if num_batches == 0:
            raise RuntimeError('Source train loader is empty.')

        for key in meters:
            meters[key] /= float(num_batches)
        return meters

    def _save_checkpoint(self, checkpoint_name, epoch_index, phase_name, source_metrics, target_metrics):
        state = {
            'epoch': int(epoch_index),
            'phase': str(phase_name),
            'model_state': self.model.state_dict(),
            'config': dict(vars(self.args), diffusion_trained=self._use_diffusion_for_phase(phase_name)),
            'source_metrics': source_metrics,
            'target_metrics': target_metrics,
        }
        save_checkpoint(state, self.checkpoint_dir / checkpoint_name)

    def _evaluate_after_epoch(self, phase_name, epoch_index):
        memory_bank = self.evaluator.build_memory_bank(self.loaders['source_memory'])
        source_loader, source_split_name = self._source_eval_loader()
        use_diffusion = self._use_diffusion_for_phase(phase_name)
        source_metrics, _, _ = self.evaluator.evaluate(
            source_loader,
            memory_bank,
            split_name=source_split_name,
            output_dir=None,
            save_plots=False,
            use_diffusion=use_diffusion,
        )
        target_metrics, _, _ = self.evaluator.evaluate(
            self.loaders['target_test'],
            memory_bank,
            split_name='target_test',
            output_dir=None,
            save_plots=False,
            use_diffusion=use_diffusion,
        )

        current_source_rmse = float(source_metrics['stitched_metrics']['final']['RMSE'])
        self._save_checkpoint('latest.pt', epoch_index, phase_name, source_metrics, target_metrics)
        if current_source_rmse < self.best_source_rmse:
            self.best_source_rmse = current_source_rmse
            self._save_checkpoint('best.pt', epoch_index, phase_name, source_metrics, target_metrics)

        return memory_bank, source_metrics, target_metrics

    def _log_epoch(self, phase_name, epoch_index, total_epochs, train_stats, source_metrics, target_metrics):
        source_base_rmse = source_metrics['stitched_metrics']['base']['RMSE']
        source_final_rmse = source_metrics['stitched_metrics']['final']['RMSE']
        target_base_rmse = target_metrics['stitched_metrics']['base']['RMSE']
        target_final_rmse = target_metrics['stitched_metrics']['final']['RMSE']

        print(
            '[{phase}] epoch {epoch}/{total} | '
            'train total={total_loss:.6f} base={base_loss:.6f} diff={diff_loss:.6f} adv={adv_loss:.6f} smooth={smooth_loss:.6f} | '
            'source-val base/final RMSE={source_base:.6f}/{source_final:.6f} | '
            'target-test base/final RMSE={target_base:.6f}/{target_final:.6f} | '
            'best source-val final RMSE={best_source:.6f}'.format(
                phase=phase_name,
                epoch=epoch_index,
                total=total_epochs,
                total_loss=train_stats['total'],
                base_loss=train_stats['base'],
                diff_loss=train_stats['diff'],
                adv_loss=train_stats['adv'],
                smooth_loss=train_stats['smooth'],
                source_base=source_base_rmse,
                source_final=source_final_rmse,
                target_base=target_base_rmse,
                target_final=target_final_rmse,
                best_source=self.best_source_rmse,
            )
        )

    def _finalize(self):
        best_checkpoint_path = self.checkpoint_dir / 'best.pt'
        checkpoint = load_checkpoint(best_checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        use_diffusion = bool(checkpoint['config'].get('diffusion_trained', False))
        memory_bank = self.evaluator.build_memory_bank(self.loaders['source_memory'])
        source_loader, source_split_name = self._source_eval_loader()
        source_metrics, _, _ = self.evaluator.evaluate(
            source_loader,
            memory_bank,
            split_name=source_split_name,
            output_dir=self.output_dir,
            save_plots=False,
            use_diffusion=use_diffusion,
        )
        target_metrics, _, _ = self.evaluator.evaluate(
            self.loaders['target_test'],
            memory_bank,
            split_name='target_test',
            output_dir=self.output_dir,
            save_plots=True,
            use_diffusion=use_diffusion,
        )
        summary = {
            'best_checkpoint': str(best_checkpoint_path),
            'diffusion_trained': use_diffusion,
            'source_metrics': source_metrics,
            'target_metrics': target_metrics,
            'history': self.history,
        }
        save_json(summary, self.metrics_dir / 'training_summary.json')

    def train(self):
        epoch_counter = 0
        train_memory_bank = self.evaluator.build_memory_bank(self.loaders['source_memory'])

        for local_epoch in range(1, int(self.args.epochs_base) + 1):
            epoch_counter += 1
            train_stats = self._train_one_epoch('base', self.base_optimizer, train_memory_bank)
            train_memory_bank, source_metrics, target_metrics = self._evaluate_after_epoch('base', epoch_counter)
            self._log_epoch('base', local_epoch, self.args.epochs_base, train_stats, source_metrics, target_metrics)
            self.history.append({
                'phase': 'base',
                'epoch': int(epoch_counter),
                'train': train_stats,
                'source_metrics': source_metrics,
                'target_metrics': target_metrics,
            })
            save_json(self.history, self.metrics_dir / 'training_history.json')

        if self._use_diffusion_for_phase('diff') and self.diffusion_optimizer is not None:
            for local_epoch in range(1, int(self.args.epochs_diff) + 1):
                epoch_counter += 1
                train_stats = self._train_one_epoch('diff', self.diffusion_optimizer, train_memory_bank)
                train_memory_bank, source_metrics, target_metrics = self._evaluate_after_epoch('diff', epoch_counter)
                self._log_epoch('diff', local_epoch, self.args.epochs_diff, train_stats, source_metrics, target_metrics)
                self.history.append({
                    'phase': 'diff',
                    'epoch': int(epoch_counter),
                    'train': train_stats,
                    'source_metrics': source_metrics,
                    'target_metrics': target_metrics,
                })
                save_json(self.history, self.metrics_dir / 'training_history.json')

        self._finalize()
