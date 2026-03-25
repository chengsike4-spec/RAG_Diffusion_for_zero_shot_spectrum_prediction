# Architecture Extraction From Current Codebase

## Scope Analyzed

The following files were read directly from the current repository:

- `train.py:19-60`
- `evaluate.py:30-92`
- `infer.py:32-104`
- `data/preprocessing.py:12-187`
- `data/dataset.py:6-35`
- `engine/factory.py:24-127`
- `engine/trainer.py:12-241`
- `engine/evaluator.py:13-199`
- `engine/losses.py:5-28`
- `models/system.py:5-113`
- `models/tsfm_encoder.py:52-229`
- `models/heads.py:4-23`
- `models/memory_bank.py:7-102`
- `models/base_predictor.py:7-95`
- `models/fusion.py:13-80`
- `models/denoiser.py:10-53`
- `models/diffusion.py:14-105`
- `models/domain_adv.py:6-32`
- `configs/default.yaml:1-38`

## Current Structural Understanding

### 1. Data protocol actually implemented

- CSV is split into 3 locations, each with 250 frequency bins.
- Default configuration is `source_locs=[0, 2]`, `target_loc=1`, `history=50`, `horizon=10`, `train_stride=1`, `eval_stride=10`.
- `source_train` and `source_val` are built only from source locations.
- `target_test` is built only from the target location.
- `source_memory` loader is exactly `datasets['source_train']`, so the memory bank never includes `source_val` or `target_test`.

Relevant code:

- `data/preprocessing.py:54-126`
- `engine/factory.py:38-67`

### 2. Normalization actually implemented

- There is one normalizer per location.
- Normalizer statistics are fit on the full raw series for each location, including the target location.
- This affects scaling only; target windows are still excluded from optimization and memory-bank construction.
- Evaluation and plotting are done after inverse transform.

Relevant code:

- `data/normalizer.py:13-66`
- `data/preprocessing.py:159-187`
- `engine/evaluator.py:20-27`

### 3. High-level runtime data flow

#### Training-time forward path

1. `x_his` from `source_train` has shape `(B, 50, 250)`.
2. TSFM encoder produces:
   - `hidden_tokens`: `(B, 50, D_tsfm)`
   - `pooled_embedding`: `(B, D_tsfm)`
3. Two MLP heads produce:
   - `z_inv`: `(B, 256)`
   - `z_dom`: `(B, 256)`
4. `z_inv` queries the source-only memory bank and returns:
   - `retrieved_full`: `(B, K, 10, 250)`
   - `retrieved_proto`: `(B, K, 10, 250)`
   - `r_full`: `(B, 10, 250)`
   - `r_proto`: `(B, 10, 250)`
5. Base predictor consumes `x_his`, `hidden_tokens`, `pooled_embedding`, `z_dom`, `r_proto`, `r_full` and outputs:
   - `y_base`: `(B, 10, 250)`
6. In diffusion phase only, residual diffusion consumes `y_base`, `z_inv`, `z_dom`, `r_full`, `r_proto` and models:
   - residual target `delta = y_true - y_base.detach()` with shape `(B, 10, 250)`
7. Final prediction is:
   - `y_final = y_base + delta_hat`

Relevant code:

- `models/system.py:27-82`
- `engine/trainer.py:54-87`
- `models/base_predictor.py:51-95`
- `models/diffusion.py:72-105`

#### Evaluation / inference path

1. Build memory bank from `source_memory` only.
2. Query batches come from `target_test` during target evaluation/inference.
3. `model.predict(...)` runs:
   - encode history
   - source-only retrieval
   - deterministic base predictor
   - optional residual diffusion sampling
4. Outputs are inverse-transformed to original scale before metrics and plots.

Relevant code:

- `engine/evaluator.py:29-75`
- `engine/evaluator.py:77-113`
- `models/system.py:58-82`
- `evaluate.py:55-75`
- `infer.py:58-72`

## Core Modules And Real Responsibilities

### TSFM encoder

Implemented in `models/tsfm_encoder.py`.

- Preferred runtime path: `ChronosEncoderWrapper` or `HFLocalEncoderWrapper`
- Fallback path: `FallbackTransformerEncoder`
- The TSFM backbone can be frozen, but the compatibility adapter layers `input_projection` and `pre_norm` remain trainable.
- Runtime output dimension is model-dependent:
  - Chronos path: typically `D_tsfm = 512`
  - fallback path: `D_tsfm = model_dim`, defaulting to `base_hidden_dim`

Relevant code:

- `models/tsfm_encoder.py:74-135`
- `models/tsfm_encoder.py:138-169`
- `models/tsfm_encoder.py:177-229`

### Invariant / domain split

- `z_inv = InvariantHead(pooled_embedding)`
- `z_dom = DomainHead(pooled_embedding)`
- Both heads are MLPs: `Linear -> GELU -> LayerNorm -> Linear`

Relevant code:

- `models/system.py:27-37`
- `models/heads.py:4-23`

### Source-only memory bank

- Memory entries store `sample_id`, `loc_id`, `t_index`, `histories`, `futures`, `prototypes`, `embeddings`
- `prototypes` are smoothed futures created by `smooth_future(...)`
- Query key is normalized `z_inv`
- Self retrieval is masked when `query_sample_ids` are provided
- Optional time filter exists but defaults to off

Relevant code:

- `models/memory_bank.py:17-29`
- `models/memory_bank.py:32-102`
- `engine/evaluator.py:29-75`

### Deterministic base predictor

Actual inputs:

- `x_his`
- `hidden_tokens`
- `pooled_embedding`
- `z_dom`
- `r_proto`
- `r_full`

Internal structure actually implemented:

1. Build `trend_prior` by linear extrapolation from history tail
2. Build a global `context` from:
   - history summary `(mean, last, recent-mean)`
   - `pooled_embedding`
   - mean pooled `hidden_tokens`
   - `z_dom`
3. Predict 3 mixture weights over:
   - `r_proto`
   - `trend_prior`
   - `r_full`
4. Build token features from `[prior, r_proto, trend_prior]`
5. Apply 3 FiLM-conditioned temporal residual blocks
6. Predict a bounded correction and add it to `prior`

Relevant code:

- `models/base_predictor.py:7-18`
- `models/base_predictor.py:21-95`

### Residual diffusion refiner

Actual condition inputs:

- `y_base`
- `z_inv`
- `z_dom`
- `r_full`
- `r_proto`

Actual conditioning structure:

- `ResidualConditionFusion` creates:
  - `token_cond` from `[y_base, r_proto, r_full]`
  - `global_cond` from `[z_inv, z_dom, mean(y_base)]`
- `ResidualDiffusionDenoiser` predicts diffusion noise for a noisy residual sequence
- Residual target is detached from `y_base`

Relevant code:

- `models/fusion.py:50-80`
- `models/diffusion.py:72-105`
- `models/denoiser.py:22-53`

## Most Important Tensor Shapes

### Data tensors

- `x_his`: `(B, 50, 250)`
- `y_fut`: `(B, 10, 250)`
- `loc_id`: `(B,)`
- `sample_id`: `(B,)`
- `t_index`: `(B,)`

### Encoder and split heads

- `hidden_tokens`: `(B, 50, D_tsfm)`
- `pooled_embedding`: `(B, D_tsfm)`
- `z_inv`: `(B, 256)`
- `z_dom`: `(B, 256)`
- `domain_logits`: `(B, num_source_domains)` which is `(B, 2)` under the default config

### Retrieval

- `retrieved_full`: `(B, K, 10, 250)`
- `retrieved_proto`: `(B, K, 10, 250)`
- `r_full`: `(B, 10, 250)`
- `r_proto`: `(B, 10, 250)`

### Base / residual / final output

- `y_base`: `(B, 10, 250)`
- `residual_target`: `(B, 10, 250)`
- `noisy_residual`: `(B, 10, 250)`
- `pred_noise`: `(B, 10, 250)`
- `delta_hat`: `(B, 10, 250)`
- `y_final`: `(B, 10, 250)`

## Training-Only Components To Mark In The Figure

### Losses

These are training-only and should be visually separated from the inference path.

- `L_base = L1(y_base, y_true) + 0.5 * MSE(y_base, y_true)`
- `L_smooth` is computed on `y_base` only
- `L_adv` uses `GRL(z_inv) -> DomainClassifier`
- `L_diff` is active only in diffusion phase

Relevant code:

- `engine/losses.py:5-28`
- `engine/trainer.py:71-87`
- `models/domain_adv.py:6-32`

### Training phases actually implemented

#### Phase A: base phase

- Optimizer: `base_optimizer`
- Trainable parameter groups come from:
  - encoder
  - invariant head
  - domain head
  - base predictor
  - domain classifier
- Diffusion is disabled for prediction and loss.
- In this phase, `y_final = y_base` effectively.

Relevant code:

- `engine/factory.py:109-121`
- `models/system.py:97-104`
- `engine/trainer.py:29-34`

#### Phase B: diffusion phase

- Optimizer: `diffusion_optimizer`
- Trainable parameter groups come from:
  - encoder
  - invariant head
  - domain head
  - diffusion refiner
  - domain classifier
- Base predictor is still executed to produce `y_base`, and base/smooth losses are still computed.
- However, `diffusion_optimizer` does **not** include `base_predictor` parameters.

This is an implementation fact that should be reflected as a note in the architecture figure or caption.

Relevant code:

- `models/system.py:106-113`
- `engine/factory.py:115-121`
- `engine/trainer.py:77-87`

## Source-Only Memory And Target-Time Query

The diagram should explicitly show two different query contexts:

### Source-train query

- Used during training
- Query batch comes from `source_train`
- Memory bank is built from `source_train`
- Self-retrieval is masked by `sample_id`

### Target-time query

- Used during evaluation and inference
- Query batch comes from `target_test`
- Memory bank is still built only from `source_train`
- No target sample ever enters memory-bank construction

Relevant code:

- `engine/trainer.py:54-67`
- `engine/evaluator.py:29-75`
- `engine/evaluator.py:87-98`
- `models/memory_bank.py:63-102`

## Diagram-Oriented Interpretation

For the SVG, the cleanest horizontal layout based on the code is:

1. **Input / Protocol**
   - source train windows
   - target test windows
   - per-location normalization
2. **Shared Encoder**
   - TSFM encoder
   - invariant/domain split
3. **Source Retrieval Branch**
   - source-only memory bank
   - target/source query by `z_inv`
   - outputs `r_full`, `r_proto`
4. **Deterministic Prediction Branch**
   - base predictor
   - `y_base`
5. **Residual Refinement Branch**
   - residual diffusion refiner
   - `delta_hat`
   - `y_final = y_base + delta_hat`
6. **Training-only supervision area**
   - `L_base`
   - `L_smooth`
   - `L_adv`
   - `L_diff`

## Ambiguities / Implementation-Specific Notes

These are not guesses; they are current code-dependent branches that the SVG should annotate carefully.

1. `D_tsfm` is runtime-dependent.
   - Chronos / HF TSFM path uses the backbone hidden size.
   - Fallback path uses `model_dim`.
   - The SVG should write `D_tsfm` instead of hard-coding one number.

2. The code supports both real TSFM and fallback encoder.
   - If the final figure is meant for a paper, we should decide whether to show only the intended TSFM path or explicitly note the fallback as an engineering backup.

3. In diffusion training, `base_predictor` is still used, but its parameters are not part of `diffusion_optimizer`.
   - This is a real implementation detail and may deserve a footnote in the figure caption.

4. Normalization uses full per-location series statistics, including the target location.
   - This does not leak target labels into training loops, but it is still a preprocessing choice that may deserve a note if the figure includes preprocessing.

## Proposed SVG Caption Skeleton

A paper-style caption consistent with the current code would be:

> A source-only retrieval-conditioned cross-domain spectrum forecaster. A shared TSFM encoder maps the historical window into invariant and domain-specific embeddings. The invariant branch queries a source-only memory bank to retrieve both full futures and smoothed prototypes. A deterministic base predictor first produces a smooth future estimate, which is then refined by a residual diffusion model that only predicts the residual correction. Training additionally uses source-only domain adversarial loss on the invariant embedding, a smoothness loss on the base prediction, and diffusion loss on residual denoising.
