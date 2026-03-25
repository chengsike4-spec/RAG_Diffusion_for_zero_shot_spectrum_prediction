# Cross-Domain Spectrum Forecasting: Base Predictor + Residual Diffusion

## Project Goal

This project rebuilds the spectrum forecasting pipeline around a more stable two-stage predictor:

1. A deterministic `BasePredictor` learns the smooth low-frequency future structure.
2. A `ResidualDiffusionRefiner` only models the residual `y_true - y_base`.

The objective is to reduce the high-variance, point-wise jitter that appeared in the earlier direct-diffusion design.

## Data Format

The only required input file is:

- `merged_power_data_sub6GHz_avg_per_minute.csv`

The CSV is interpreted as:

- rows: time steps
- columns `0:250`: `loc0`
- columns `250:500`: `loc1`
- columns `500:750`: `loc2`

Each location contains 250 spectrum bins.

## Default Domain Protocol

The rebuilt default experiment is:

- source domains: `loc0`, `loc2`
- target domain: `loc1`
- history length: `50`
- horizon: `10`
- training stride: `1`
- evaluation stride: `10`

Strict zero-shot constraints:

- target windows are never used for optimization
- target windows never enter the source memory bank
- target windows never affect checkpoint selection
- checkpoint selection uses only source-domain validation windows

If `--use_source_val true`, the tail of each source location is held out as a small source-only validation subset.

## Model Structure

### 1. TSFM encoder

`models/tsfm_encoder.py` provides a unified encoder interface:

- input: `(B, 50, 250)`
- output: `hidden_tokens`, `pooled_embedding`

`--tsfm_name auto` first searches local TSFM checkpoints such as Chronos / TimesFM in:

- `TSFM_MODEL`
- HuggingFace local cache
- the current working directory

If the requested TSFM cannot be loaded, the project falls back to a lightweight local transformer wrapper with the same interface. The fallback path is logged by `Encoder fallback mode: True`.

Current wrapper design keeps the TSFM backbone frozen by default, while the input projection adapter remains trainable.

### 2. Invariant / domain split

From the pooled TSFM embedding:

- `z_inv`: used for source retrieval and domain adversarial learning
- `z_dom`: used to condition the deterministic base predictor and the residual diffusion model

### 3. Source-only retrieval memory

The memory bank stores only source-domain windows and their embeddings. Each entry keeps:

- `sample_id`
- `loc_id`
- `t_index`
- `x_his`
- `y_fut`
- `z_inv`
- `y_proto`

`y_proto` is a smoothed low-frequency prototype of `y_fut`. Retrieval returns:

- `r_full`: weighted average of retrieved futures
- `r_proto`: weighted average of retrieved prototypes

### 4. Deterministic base predictor

`models/base_predictor.py` combines:

- history statistics
- TSFM hidden states / pooled embedding
- `z_dom`
- `r_proto`
- `r_full`
- a simple extrapolated trend prior

The base predictor outputs `y_base` and is intentionally biased toward smooth, stable forecasts.

### 5. Residual diffusion refiner

`models/diffusion.py` predicts only the residual:

- residual target: `delta = y_true - y_base`
- final prediction: `y_final = y_base + delta_hat`

The diffusion condition includes:

- `y_base`
- `z_inv`
- `z_dom`
- `r_full`
- `r_proto`

## Losses

Training uses:

- `L_base`: `MAE + 0.5 * MSE` on `y_base`
- `L_diff`: diffusion noise prediction loss on the residual
- `L_adv`: source-only domain adversarial loss on `z_inv`
- `L_smooth`: time-difference consistency plus frequency-difference consistency on `y_base`

The total objective is:

- `L = L_base + lambda_diff * L_diff + lambda_adv * L_adv + lambda_smooth * L_smooth`

## Training Flow

Two stages are supported:

1. Base-only training
2. Base + residual diffusion training

Key switches:

- `--train_base_only true`: train only the deterministic base predictor stage
- `--train_with_residual_diffusion true`: after base training, continue with residual diffusion refinement

During every epoch the trainer:

- rebuilds the source memory bank
- logs base/diffusion/adversarial/smooth losses
- reports source-val and target-test stitched RMSE for both base and final predictions
- saves `latest.pt` and `best.pt`

## Commands

### Train on the default protocol

```bash
TSFM_MODEL=/home/csk/PycharmProjects/RAG+Diffusion/chronos-t5-small python train.py   --csv_path merged_power_data_sub6GHz_avg_per_minute.csv   --source_locs 0 2   --target_loc 1   --history 50   --horizon 10   --train_stride 1   --eval_stride 10   --batch_size 32   --epochs_base 30   --epochs_diff 20   --lr_base 2e-4   --lr_diff 1e-4   --norm_type zscore   --tsfm_name auto   --freeze_tsfm true   --z_dim 256   --topk 5   --lambda_adv 0.1   --lambda_diff 1.0   --lambda_smooth 0.1   --diff_num_steps 50   --device cuda   --output_dir outputs
```

### Train base predictor only

```bash
TSFM_MODEL=/home/csk/PycharmProjects/RAG+Diffusion/chronos-t5-small python train.py   --csv_path merged_power_data_sub6GHz_avg_per_minute.csv   --source_locs 0 2   --target_loc 1   --train_base_only true   --epochs_base 30   --device cuda   --output_dir outputs/base_only
```

### Evaluate

```bash
TSFM_MODEL=/home/csk/PycharmProjects/RAG+Diffusion/chronos-t5-small python evaluate.py   --checkpoint outputs/checkpoints/best.pt   --device cuda   --output_dir outputs/eval
```

### Inference export

```bash
TSFM_MODEL=/home/csk/PycharmProjects/RAG+Diffusion/chronos-t5-small python infer.py   --checkpoint outputs/checkpoints/best.pt   --device cuda   --output_dir outputs/infer
```

## Outputs

Training and evaluation artifacts are written under `outputs/`:

- `checkpoints/best.pt`
- `checkpoints/latest.pt`
- `config_snapshot.yaml`
- `metrics/data_overview.json`
- `metrics/training_history.json`
- `metrics/training_summary.json`
- `metrics/source_val_metrics.json`
- `metrics/target_test_metrics.json`
- `figures/target_test_curves.png`
- `figures/target_test_gt_heatmap.png`
- `figures/target_test_base_heatmap.png`
- `figures/target_test_final_heatmap.png`
- `figures/target_test_error_heatmap.png`

`infer.py` also saves:

- `predictions/target_window_predictions.npz`
- `predictions/target_stitched_predictions.npz`

## Evaluation and Visualization

All final metrics and all plots are computed after inverse-transforming back to the original power scale.

The target-domain report contains:

- window-level `MSE`, `MAE`, `RMSE`
- stitched `MSE`, `MAE`, `RMSE`
- long curves for `GT`, `Base`, `Final`
- GT / Base / Final / Error heatmaps

## Current Limitations

- The TSFM wrapper uses a trainable projection from 250 spectrum bins into the TSFM hidden space. This is practical and stable, but it is still a compatibility wrapper rather than a native spectrum tokenizer.
- The fallback encoder is provided for robustness, but it is not a pretrained TSFM and should only be treated as a backup path.
- The prototype smoothing and base predictor are intentionally lightweight to prioritize stability over maximal complexity.
- Diffusion step count is kept moderate by default so the project remains runnable on CPU when necessary.
- Per-location normalization is fit independently on each location series. This keeps inverse-scaling consistent, but it is still a pragmatic preprocessing choice rather than a domain-adaptation method.
