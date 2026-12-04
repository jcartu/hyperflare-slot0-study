# Stage-2 `ShadowRecurDepthAttn` Slot-0 (`s_ctx`) Kit

Standalone PyTorch implementation, real autoregressive decode trace collector,
Stage-2 Slot-0 (`s_ctx`) trainer, and exact 4-metric evaluator for context-conditioned
early MoE expert prefetching in Flare's tiered MoE offload pipeline.

## Background & Credits

This kit builds directly on two community foundations:

- **Luke Alonso** (`local-inference-lab/hyperflare-offload-predictors`, PRs `#150` and `#156`):
  the `ShadowRecurDepthAttn` v1 depth-recurrent shadow predictor, knapsack-weighted expert
  residency profiles, published v1 checkpoints (`1ce9d152`), and the exact 4-metric
  evaluation protocol (`m16_rec`, `miss_pr_auc`, `w4_cov_at_5pct_fp`, `w4_cov_at_10pct_fp`,
  and row-relative top-K margin Platt calibration).
- **Brandon Music**: the DSpark `head_hidden` early-prefetch study showing that the
  speculative drafter's pre-head hidden state provides strong cross-token signal for
  early MoE layers (`L00..L03` and early NVMe prefetch horizons) before backbone depth
  context accumulates.

Companion runtime / CUDA kernel prototype branch:
[hyperflare-recipes: `feat/tiered-moe-slot0-draft-context`](https://github.com/local-inference-lab/hyperflare-recipes/compare/main...jcartu:hyperflare-recipes:feat/tiered-moe-slot0-draft-context)

## Repository Contents

| File | Description |
| :--- | :--- |
| `shadow_v2_model.py` | Exact PyTorch mirror of Stage-2 `ShadowRecurDepthAttn` v2 (`ctx_mode 0/1/2`, `embed_L0..L3` context adapter, NaN-safe `router_score_activate`, FP32 depth attention, bit-exact v1 safetensors warm-start & v2 export). |
| `collect_traces.py` | Live Flare CUDA-graph trace collector for DeepSeek-V4.1 (TP4 DSpark) and Qwen3.8 (TP1 DFlash2), capturing aligned `embed_states`, `draft_head_hidden`, `layer_hidden_states`, `layer_router_logits`, and `layer_topk_ids/weights`. |
| `train_slot0_v2.py` | Stage-2 trainer supporting adapter-only (frozen v1) and two-stage joint fine-tuning, true-router-threshold anchored BCE+KL loss, `ctx_dropout`, non-finite loss/grad guards, and held-out Platt calibration. |
| `metrics_eval.py` | Exact tie-aware VRAM-miss PR-AUC, top-16 recall, W=4 draft-window union coverage at 5%/10% FP overhead, knapsack residency masking, Platt calibration, and CLI evaluator. |
| `prompts_multidomain.json` | Domain-disjoint multi-domain prompt suite (8 train domains x 6 prompts = 48 train; 4 OOD validation domains x 4 prompts = 16 val). |
| `tests/test_shadow_v2_parity.py` | CPU and optional SM120 CUDA parity test suite covering real v1 warm-start, bit-exact `has_ctx=0` fallback, `ctx_dropout` equivalence, zero-init gradient flow, shard readers, and synthetic smoke training. |

## Verified Results

All experiments below warm-start from `local-inference-lab/hyperflare-offload-predictors`
(revision `1ce9d152`) and evaluate on held-out out-of-domain (OOD) validation splits with
BF16 runtime quantization simulation and held-out Platt calibration.

### DeepSeek-V4.1-Flash (TP4, DSpark `logit_offset=0`, 40k Real Decode Tokens)

Traces were collected with `collect_traces.py` over real `W=4` speculative verification
blocks: 30,000 train tokens across 39 prompts in 7 domains and 10,000 OOD validation tokens
across 12 prompts in 3 held-out domains (51 prompts total; first-block router parity
`min_logit_cos = 0.9999985`, `topk_overlap = 1.0000`, `route_weight_sum_mean = 1.5`,
`col0_col1_ctx_diff = 0.0`, `col1_col2_ctx_diff = 29.28125`).

#### 1. Adapter-Only Ablation (`runs_ds41_adapter`: v1 Trunk Frozen, `R=512`, `embed_rank=512`, 8 Epochs, `lr=5e-4`)

| Run | Eval Ctx | `embed_L00_L03` m16 / PR-AUC / W4@5% / W4@10% | `nvme_L04_L08` m16 / PR-AUC / W4@5% / W4@10% | `dma_all` m16 / PR-AUC / W4@5% / W4@10% | `nvme_all` m16 / PR-AUC / W4@5% / W4@10% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` (`1ce9d152`) | none | 0.5161 / 0.1035 / 0.0787 / 0.0982 | 0.7231 / 0.3469 / 0.2016 / 0.2470 | 0.9384 / 0.7396 / 0.4967 / 0.5701 | 0.8422 / 0.5532 / 0.3251 / 0.3909 |
| `no_ctx_control` (`dropout=1.0`) | ctx=1 | 0.5959 / 0.1935 / 0.1230 / 0.1597 | 0.7227 / 0.3467 / 0.2016 / 0.2472 | 0.9383 / 0.7396 / 0.4967 / 0.5704 | 0.8421 / 0.5531 / 0.3250 / 0.3909 |
| **`ctx_mode_0` (Slot-0 KV + Embed)** | **ctx=1** | **0.6473 / 0.2424 / 0.1668 / 0.2112** | **0.7231 / 0.3387 / 0.1951 / 0.2416** | **0.9363 / 0.7347 / 0.4935 / 0.5651** | **0.8378 / 0.5451 / 0.3196 / 0.3849** |
| `ctx_mode_0` (fallback check) | ctx=0 | 0.5904 / 0.2011 / 0.1287 / 0.1683 | 0.7231 / 0.3469 / 0.2014 / 0.2470 | 0.9384 / 0.7396 / 0.4967 / 0.5703 | 0.8422 / 0.5532 / 0.3251 / 0.3909 |
| `ctx_mode_1` (Slot-0 + L0 GRU) | ctx=1 | 0.6475 / 0.2423 / 0.1658 / 0.2107 | 0.4860 / 0.0600 / 0.0398 / 0.0603 | 0.8695 / 0.6409 / 0.4250 / 0.4914 | 0.7593 / 0.4389 / 0.2530 / 0.3102 |
| `ctx_mode_2` (Slot-0 + L0 gated add) | ctx=1 | 0.6473 / 0.2424 / 0.1668 / 0.2112 | 0.4949 / 0.0656 / 0.0427 / 0.0633 | 0.8769 / 0.6504 / 0.4313 / 0.4974 | 0.7648 / 0.4459 / 0.2573 / 0.3139 |

Key findings on DeepSeek-V4.1:
- **`ctx_mode_0` adapter-only** lifts `embed_L00_L03` from **0.5161 to 0.6473 `m16_rec`** (+13.12 pp over v1, +5.14 pp over the capacity-matched `no_ctx_control`), more than **2.3x `miss_pr_auc`** (0.1035 to 0.2424, +25.3% over `no_ctx_control` at 0.1935), and **>2.1x `w4_cov@5%` / `w4_cov@10%`** (0.0787 to 0.1668; 0.0982 to 0.2112), while preserving exact v1 depth-loop parity when `has_ctx=0`.
- On frozen v1 depth-loop buckets (`nvme_L04_L08`, `nvme_all`, `dma_all`), prepending Slot 0 causes a slight softmax dilution dip (~0.5-0.8 pp PR-AUC), indicating that depth-loop attention wants co-training on a large multi-domain corpus.
- Unregularized rank-512 **`ctx_mode_1` / `ctx_mode_2`** overfit prompt identity on 39 prompts and perturb the frozen v1 GRU hidden state at `L0`; lowering rank and adding weight decay stabilizes them (see below).

#### 2. Regularized Adapter-Only Sweep (`runs_ds41_reg`: `embed_rank=256`, `ctx_dropout=0.15`, Frozen v1 Trunk)

| Run (`eval_ctx1`) | Config | `embed_L00_L03` m16 / PR-AUC / W4@5% / W4@10% | `nvme_L04_L08` m16 / PR-AUC / W4@5% / W4@10% | `dma_all` m16 / PR-AUC | `nvme_all` m16 / PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `m0_r64` | mode=0, R=64, wd=0.05, lr=2e-4, 3 ep | 0.6011 / 0.2166 / 0.1478 / 0.1837 | 0.7228 / 0.3368 / 0.1924 / 0.2392 | 0.9366 / 0.7351 | 0.8387 / 0.5461 |
| `m0_r128` | mode=0, R=128, wd=0.05, lr=2e-4, 3 ep | 0.6011 / 0.2166 / 0.1478 / 0.1837 | 0.7229 / 0.3374 / 0.1945 / 0.2410 | 0.9367 / 0.7354 | 0.8389 / 0.5464 |
| `m2_r64` | mode=2, R=64, wd=0.05, lr=1e-4, 3 ep | 0.5849 / 0.1928 / 0.1316 / 0.1648 | 0.7226 / 0.3364 / 0.1919 / 0.2388 | 0.9366 / 0.7352 | 0.8388 / 0.5463 |
| `m2_r128_wd01` | mode=2, R=128, wd=0.10, lr=5e-5, 2 ep | 0.5633 / 0.1471 / 0.1119 / 0.1466 | 0.7224 / 0.3372 / 0.1945 / 0.2400 | 0.9367 / 0.7355 | 0.8389 / 0.5466 |

#### 3. Two-Stage Joint Fine-Tuning Ablation (`runs_ds41_v3`: 2 Frozen + 2 Joint Epochs, `lr=2e-4 / joint_lr=5e-5`, `R=512`)

Unfreezing the full v1 trunk on 30k tokens overfits the deeper layers compared to the large-corpus v1 checkpoint (`dma_all` drops from 0.9384 to ~0.844 across all runs including `no_ctx_control`), while `ctx_mode_0` still outperforms the matched `no_ctx_control` on early NVMe (`nvme_L04_L08` PR-AUC 0.2020 vs 0.1909):

| Run (`eval_ctx1`) | `embed_L00_L03` m16 / PR-AUC / W4@5% / W4@10% | `nvme_L04_L08` m16 / PR-AUC / W4@5% / W4@10% | `dma_all` m16 / PR-AUC | `nvme_all` m16 / PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `no_ctx_control` | 0.5871 / 0.2056 / 0.1342 / 0.1724 | 0.6460 / 0.1909 / 0.1136 / 0.1592 | 0.8456 / 0.5538 | 0.7790 / 0.4324 |
| `ctx_mode_0` | 0.6189 / 0.2363 / 0.1619 / 0.1975 | 0.6506 / 0.2020 / 0.1267 / 0.1685 | 0.8437 / 0.5510 | 0.7779 / 0.4310 |
| `ctx_mode_1` | 0.6194 / 0.2370 / 0.1621 / 0.1982 | 0.6001 / 0.1634 / 0.1080 / 0.1397 | 0.8322 / 0.5393 | 0.7601 / 0.4148 |
| `ctx_mode_2` | 0.6189 / 0.2363 / 0.1619 / 0.1975 | 0.6270 / 0.1759 / 0.1047 / 0.1419 | 0.8383 / 0.5448 | 0.7700 / 0.4226 |

### Qwen3.8-Flash-Next (TP1, DFlash2 `W=4`, 42k Real Decode Tokens)

Traces were collected across 4 parallel TP1 workers (`--num-shards 4`, ~5m 41s wall time):
32,000 train tokens across 41 prompts in 8 domains and 10,000 OOD validation tokens across
15 prompts in 4 held-out domains (56 prompts total; first-block router parity across shards
`min_logit_cos = 0.9999988..0.9999989`, `topk_overlap = 0.9821..0.9929`,
`route_weight_sum_mean = 1.0`). Unlike DSpark (where speculative columns 0 and 1 share the
anchor state, `col0_col1_ctx_diff = 0.0`), DFlash2 provides a distinct per-column
`head_hidden` representation for every speculative position (`col0_col1_ctx_diff = 53.9..59.5`,
`col1_col2_ctx_diff = 15.1..18.3`).

#### Regularized Adapter-Only & Joint Ablation (`runs_qwen38`: `ctx_rank=128`, `embed_rank=256`, `wd=0.05`, `ctx_dropout=0.10`)

- `adapter_m0`: v1 trunk frozen, `ctx_mode=0`, 6 epochs, `lr=3e-4`
- `adapter_m2`: v1 trunk frozen, `ctx_mode=2`, 6 epochs, `lr=2e-4`
- `no_ctx_control`: v1 trunk frozen, `ctx_dropout=1.0`, 6 epochs, `lr=3e-4`
- `joint_m0`: 2 frozen + 2 joint epochs, `ctx_mode=0`, `lr=3e-4`, `joint_lr=3e-5`

| Run | Eval Ctx | `embed_L00_L03` m16 / PR-AUC / W4@5% / W4@10% | `nvme_L04_L08` m16 / PR-AUC / W4@5% / W4@10% | `dma_L04_L08` m16 / PR-AUC / W4@5% / W4@10% | `dma_all` m16 / PR-AUC / W4@5% / W4@10% | `nvme_all` m16 / PR-AUC / W4@5% / W4@10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1_baseline` (`1ce9d152`) | none | 0.5255 / 0.2754 / 0.1563 / 0.1983 | 0.7297 / 0.5692 / 0.3056 / 0.3842 | 0.8396 / 0.7249 / 0.4299 / 0.5144 | 0.8650 / 0.7885 / 0.5148 / 0.5999 | 0.8142 / 0.7210 / 0.4424 / 0.5289 |
| `no_ctx_control` (`dropout=1.0`) | ctx=1 | 0.6053 / 0.3530 / 0.1660 / 0.2142 | 0.7290 / 0.5684 / 0.3053 / 0.3838 | 0.8398 / 0.7248 / 0.4310 / 0.5159 | 0.8642 / 0.7875 / 0.5147 / 0.6003 | 0.8131 / 0.7195 / 0.4417 / 0.5285 |
| `adapter_m0` (Slot-0 KV + Embed) | ctx=1 | 0.6846 / 0.4617 / 0.2302 / 0.3017 | 0.7374 / 0.5770 / 0.3090 / 0.3917 | 0.8446 / 0.7302 / 0.4348 / 0.5237 | 0.8655 / 0.7890 / 0.5154 / 0.6024 | 0.8159 / 0.7224 / 0.4425 / 0.5315 |
| **`adapter_m2` (Slot-0 + Gated L0)** | **ctx=1** | **0.6835 / 0.4627 / 0.2345 / 0.3038** | **0.7379 / 0.5789 / 0.3111 / 0.3925** | **0.8452 / 0.7311 / 0.4350 / 0.5240** | **0.8662 / 0.7899 / 0.5166 / 0.6031** | **0.8168 / 0.7236 / 0.4439 / 0.5330** |
| `adapter_m2` (fallback check) | ctx=0 | 0.6022 / 0.3482 / 0.1632 / 0.2083 | 0.7297 / 0.5692 / 0.3063 / 0.3844 | 0.8396 / 0.7249 / 0.4316 / 0.5158 | 0.8650 / 0.7885 / 0.5156 / 0.6014 | 0.8142 / 0.7210 / 0.4429 / 0.5295 |
| `joint_m0` (2 frozen + 2 joint) | ctx=1 | 0.6817 / 0.4593 / 0.2293 / 0.3008 | 0.7750 / 0.6307 / 0.3619 / 0.4465 | 0.8662 / 0.7622 / 0.4845 / 0.5719 | 0.8905 / 0.8207 / 0.5608 / 0.6471 | 0.8457 / 0.7593 / 0.4899 / 0.5786 |
| `joint_m0` (fallback check) | ctx=0 | 0.6028 / 0.3515 / 0.1652 / 0.2158 | 0.7750 / 0.6314 / 0.3608 / 0.4471 | 0.8685 / 0.7666 / 0.4870 / 0.5754 | 0.8923 / 0.8236 / 0.5638 / 0.6503 | 0.8477 / 0.7629 / 0.4937 / 0.5825 |

Per-layer `embed_L0..L3` OOD `miss_pr_auc` (`v1_baseline` -> `no_ctx_control` -> `adapter_m2`):
- `embed_L0`: `0.4125 -> 0.4533 -> 0.5656`
- `embed_L1`: `0.2062 -> 0.3643 -> 0.4715`
- `embed_L2`: `0.3465 -> 0.4031 -> 0.5158`
- `embed_L3`: `0.1365 -> 0.1911 -> 0.2976` (2.18x `v1_baseline`, +55.7% over `no_ctx_control`)

Key findings on Qwen3.8-Flash-Next (DFlash2):
- **Positive on every bucket even with the v1 trunk 100% frozen:** Both `adapter_m0` and `adapter_m2` beat `v1_baseline` and `no_ctx_control` across all buckets (`embed_L00_L03` PR-AUC `0.2754 -> 0.4627`, +68.0% vs v1 and +31.1% vs `no_ctx_control`; `w4@5%` +41.3% and `w4@10%` +41.8% vs `no_ctx_control`; `nvme_L04_L08` PR-AUC `0.5692 -> 0.5789`, `dma_L04_L08` `0.7249 -> 0.7311`, `nvme_all` `0.7210 -> 0.7236`, `dma_all` `0.7885 -> 0.7899`) while preserving bit-exact v1 depth-loop logits, m16, and PR-AUC parity when `has_ctx=0`.
- **Regularized `adapter_m2` (`ctx_rank=128`, `wd=0.05`) beats `adapter_m0` cleanly** on DFlash2 without overfitting, because DFlash2 gives every speculative column distinct draft context and the low-rank regularized adapter avoids prompt memorization.
- **Joint fine-tuning (`joint_m0`)** lifts all depth buckets substantially (`nvme_L04_L08` `0.5692 -> 0.6307`, `nvme_all` `0.7210 -> 0.7593`, `dma_all` `0.7885 -> 0.8207`), though comparing `eval_ctx1` vs `eval_ctx0` within `joint_m0` shows that the depth-bucket lift comes primarily from adapting the unfrozen trunk to the 32k distribution while `eval_ctx1` retains the full +0.1078 PR-AUC advantage on `embed_L00_L03`.

## Quickstart

### Installation

```bash
pip install -e ".[test]"
```

### (a) Collect Real Autoregressive Decode Traces

Point `--checkpoint` (or `FLARE_CHECKPOINT_PATH`) at your local target model directory
and optionally `--recipes-root` (or `HYPERFLARE_RECIPES_ROOT`) at a `hyperflare-recipes`
checkout if not already installed in your environment.

**DeepSeek-V4.1 (TP4 DSpark):**

```bash
export FLARE_CHECKPOINT_PATH=/path/to/deepseek41-checkpoint
python collect_traces.py \
  --model deepseek41 \
  --gpus 0,1,2,3 \
  --width 4 \
  --record-mode block \
  --max-train-tokens 30000 \
  --max-val-tokens 10000 \
  --out-dir traces_ds41
```

**Qwen3.8-Flash-Next (TP1 DFlash2, parallel sharded workers):**

```bash
export FLARE_CHECKPOINT_PATH=/path/to/qwen38-checkpoint
export FLARE_DRAFT_CHECKPOINT_PATH=/path/to/Qwen3.8-Flash-Next-DFlash2
python collect_traces.py \
  --model qwen38 \
  --gpus 0 \
  --shard-index 0 \
  --num-shards 4 \
  --width 4 \
  --record-mode block \
  --out-dir traces_qwen38
```

### (b) Train `ctx_mode 0 / 1 / 2` and Matched `no_ctx` Control

Download the v1 baseline checkpoint and knapsack profile from
`local-inference-lab/hyperflare-offload-predictors` (revision `1ce9d152`), then train
adapter-only models (v1 trunk frozen, recommended):

```bash
# Train ctx_mode 0, 1, 2
for MODE in 0 1 2; do
  python train_slot0_v2.py \
    --v1-checkpoint /path/to/qwen38/model.safetensors \
    --knapsack-profile /path/to/qwen38/knapsack_profile.json \
    --router-weights traces_qwen38/router_weights.pt \
    --train-shards traces_qwen38/train \
    --val-shards traces_qwen38/val \
    --ctx-mode "$MODE" \
    --ctx-rank 128 \
    --embed-rank 256 \
    --adapter-only \
    --unfreeze-embed-all \
    --epochs 6 \
    --batch-size 64 \
    --lr 3e-4 \
    --weight-decay 5e-2 \
    --warmup-steps 50 \
    --ctx-dropout 0.10 \
    --device cuda \
    --output-dir "runs/ctx_mode_${MODE}"
done

# Matched no_ctx control (ctx_dropout=1.0)
python train_slot0_v2.py \
  --v1-checkpoint /path/to/qwen38/model.safetensors \
  --knapsack-profile /path/to/qwen38/knapsack_profile.json \
  --router-weights traces_qwen38/router_weights.pt \
  --train-shards traces_qwen38/train \
  --val-shards traces_qwen38/val \
  --ctx-mode 2 \
  --ctx-rank 128 \
  --embed-rank 256 \
  --adapter-only \
  --unfreeze-embed-all \
  --epochs 6 \
  --batch-size 64 \
  --lr 3e-4 \
  --weight-decay 5e-2 \
  --warmup-steps 50 \
  --ctx-dropout 1.0 \
  --device cuda \
  --output-dir runs/no_ctx_control
```

### (c) Evaluate All 4 Metrics + Platt Calibration

```bash
python metrics_eval.py \
  --checkpoint runs/ctx_mode_2/model_v2.safetensors \
  --val-shards traces_qwen38/val \
  --router-weights traces_qwen38/router_weights.pt \
  --knapsack-profile /path/to/qwen38/knapsack_profile.json \
  --calib-shards traces_qwen38/train \
  --compare-ctx0 \
  --device cuda \
  --out-json runs/ctx_mode_2/eval_cli.json
```

### (d) Run the Parity Test Suite (`pytest`)

**Standalone CPU-only (zero GPU, no `hyperflare_recipes` required):**

```bash
CUDA_VISIBLE_DEVICES="" pytest -v tests/test_shadow_v2_parity.py
```

**With `hyperflare_recipes` validator enabled (CPU-only):**

```bash
CUDA_VISIBLE_DEVICES="" HYPERFLARE_RECIPES_ROOT=/path/to/hyperflare-recipes \
  pytest -v tests/test_shadow_v2_parity.py
```

## License

Apache License 2.0. See [LICENSE](LICENSE) for details and prior-art attributions.
