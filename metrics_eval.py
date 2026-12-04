# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exact 4-metric evaluator and row-relative top-k margin Platt calibrator.

Implements the exact evaluation protocol from local-inference-lab/hyperflare-offload-predictors:
  - m16_rec: top-16 recall of ground-truth top-K routed experts
  - miss_pr_auc: per-token VRAM-miss Precision-Recall AUC under knapsack.priority_order
  - w4_cov_at_5pct_fp: W=4 draft-window union VRAM-miss coverage at <= 5% FP/true-miss overhead
  - w4_cov_at_10pct_fp: W=4 draft-window union VRAM-miss coverage at <= 10% FP/true-miss overhead
  - row_relative_top_k_margin_platt: exact Platt (alpha, beta) calibration fit on held-out slice
  - Bucketed reports: L00..L03 (embed), L04..L08 (early NVMe k=4), L09..L39 (mid/late), ctx=0 fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

DEFAULT_SURVIVAL_WEIGHTS_W4: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
RUNTIME_SURVIVAL_WEIGHTS_W4: tuple[float, float, float, float] = (1.0, 0.72, 0.52, 0.37)


@dataclass(frozen=True)
class FourMetrics:
    """Exact 4 metrics reported by hyperflare-offload-predictors."""

    m16_rec: float
    miss_pr_auc: float
    w4_cov_at_5pct_fp: float
    w4_cov_at_10pct_fp: float
    calib_alpha: float = 0.0
    calib_beta: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_layer_alloc_slots(
    layer_weights: Tensor | np.ndarray | Sequence[float],
    persist_slots: int,
    num_experts: int,
) -> list[int]:
    """Exact mirror of tiered_moe_init_kernel non-uniform VRAM slot allocation."""
    w = np.asarray(
        layer_weights.detach().cpu().numpy() if isinstance(layer_weights, Tensor) else layer_weights,
        dtype=np.float64,
    ).reshape(-1)
    L = int(w.shape[0])
    w_eff = np.where(w > 0.0, w, 1.0 / float(L))
    w_sum = float(w_eff.sum())
    caps = np.floor((w_eff / w_sum) * float(persist_slots)).astype(np.int64)
    caps = np.clip(caps, 0, num_experts)
    assigned = int(caps.sum())
    for _ in range(4):
        if assigned >= persist_slots:
            break
        for l in range(L):
            if assigned >= persist_slots:
                break
            if caps[l] < num_experts:
                caps[l] += 1
                assigned += 1
    return [int(c) for c in caps.tolist()]


def load_layer_alloc_slots(
    knapsack_profile_path: str | Path,
    *,
    alloc_key: str | None = None,
) -> list[int]:
    """Load per-layer resident slot counts from a published knapsack_profile.json."""
    kp = json.loads(Path(knapsack_profile_path).read_text())
    if alloc_key is not None:
        return [int(x) for x in kp[alloc_key]]
    for candidate in ("layer_alloc_slots", "alloc_50pct", "alloc_35pct", "alloc_20pct"):
        if candidate in kp:
            return [int(x) for x in kp[candidate]]
    if "layer_weights" in kp and "persist_slots" in kp and "num_experts" in kp:
        return compute_layer_alloc_slots(kp["layer_weights"], int(kp["persist_slots"]), int(kp["num_experts"]))
    raise KeyError(f"could not determine per-layer slot counts from {knapsack_profile_path}")


def build_residency_mask(
    priority_order: Tensor | np.ndarray,
    layer_alloc_slots: Sequence[int],
) -> np.ndarray:
    """Build boolean [L, E] VRAM residency mask from knapsack.priority_order and alloc counts.

    True marks resident experts; False marks non-resident (VRAM-miss candidate) experts.
    """
    prio = (
        priority_order.detach().cpu().numpy()
        if isinstance(priority_order, Tensor)
        else np.asarray(priority_order)
    )
    L, E = prio.shape
    if len(layer_alloc_slots) != L:
        raise ValueError(f"layer_alloc_slots length {len(layer_alloc_slots)} != num_layers {L}")
    resident = np.zeros((L, E), dtype=bool)
    for l in range(L):
        cap = max(0, min(E, int(layer_alloc_slots[l])))
        if cap > 0:
            resident[l, prio[l, :cap]] = True
    return resident


def compute_row_relative_margin(scores: Tensor | np.ndarray, top_k: int) -> np.ndarray:
    """Compute exact row-relative top-k margin: score - 0.5 * (s_(k) + s_(k+1)).

    Matches issue_prefetch_kernel in tiered_moe_offload.cu lines 2256-2290.
    """
    arr = (
        scores.detach().float().cpu().numpy()
        if isinstance(scores, Tensor)
        else np.asarray(scores, dtype=np.float32)
    )
    if arr.ndim != 2:
        raise ValueError(f"expected 2D scores [N, E], got shape {arr.shape}")
    _, E = arr.shape
    if top_k <= 0 or top_k >= E:
        return arr.astype(np.float32, copy=True)
    # Partition to get top-(k+1) descending values in O(E)
    idx = E - (top_k + 1)
    part = np.partition(arr, idx, axis=1)[:, idx:]
    part_sorted = np.sort(part, axis=1)
    # part_sorted[:, 0] is s_(k+1), part_sorted[:, 1] is s_(k)
    thresh = 0.5 * (part_sorted[:, 0] + part_sorted[:, 1])
    return (arr - thresh[:, None]).astype(np.float32)


def _topk_binary_matrix(topk_ids: Tensor | np.ndarray, num_experts: int) -> np.ndarray:
    """Convert [N, K] top-k expert IDs into [N, E] binary uint8 indicator matrix."""
    ids = (
        topk_ids.detach().cpu().numpy()
        if isinstance(topk_ids, Tensor)
        else np.asarray(topk_ids)
    )
    N = ids.shape[0]
    y = np.zeros((N, num_experts), dtype=np.uint8)
    valid = (ids >= 0) & (ids < num_experts)
    rows = np.broadcast_to(np.arange(N)[:, None], ids.shape)
    y[rows[valid], ids[valid]] = 1
    return y


def fit_platt_calibration(
    scores: Tensor | np.ndarray,
    topk_ids: Tensor | np.ndarray,
    top_k: int,
    *,
    resident_mask_layer: np.ndarray | None = None,
    miss_only: bool = False,
    reg: float = 1e-6,
    max_iter: int = 35,
) -> tuple[float, float]:
    """Fit Platt (alpha, beta) via exact FP64 Newton-Raphson on row-relative top-k margins.

    Maximizes log-likelihood of y_topk ~ Bernoulli(sigmoid(alpha * margin + beta))
    with L2 regularization and strict alpha > 0 positivity constraint.
    """
    margin = compute_row_relative_margin(scores, top_k)
    N, E = margin.shape
    y = _topk_binary_matrix(topk_ids, E)

    if miss_only and resident_mask_layer is not None:
        keep = ~np.asarray(resident_mask_layer, dtype=bool)
        x_flat = margin[:, keep].reshape(-1).astype(np.float64)
        y_flat = y[:, keep].reshape(-1).astype(np.float64)
    else:
        x_flat = margin.reshape(-1).astype(np.float64)
        y_flat = y.reshape(-1).astype(np.float64)

    n_total = x_flat.size
    if n_total == 0:
        return 1.0, 0.0
    pos_rate = float(np.clip(y_flat.mean(), 1e-6, 1.0 - 1e-6))

    # Initialize alpha from scale of margin, beta from log-odds
    x_std = float(np.std(x_flat))
    alpha = 1.0 / max(x_std, 1e-3)
    beta = math.log(pos_rate / (1.0 - pos_rate))

    def _loss(a: float, b: float) -> float:
        z = np.clip(a * x_flat + b, -40.0, 40.0)
        # log(1 + exp(z)) - y * z
        ll = np.logaddexp(0.0, z) - y_flat * z
        return float(ll.mean() + 0.5 * reg * (a * a + b * b))

    cur_loss = _loss(alpha, beta)
    inv_n = 1.0 / float(n_total)

    for _ in range(max_iter):
        z = np.clip(alpha * x_flat + beta, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = p - y_flat
        w = np.maximum(p * (1.0 - p), 1e-12)

        g0 = float(np.dot(diff, x_flat) * inv_n + reg * alpha)
        g1 = float(diff.sum() * inv_n + reg * beta)

        h00 = float(np.dot(w, x_flat * x_flat) * inv_n + reg)
        h01 = float(np.dot(w, x_flat) * inv_n)
        h11 = float(w.sum() * inv_n + reg)

        det = h00 * h11 - h01 * h01
        if det <= 1e-18:
            break
        da = -(h11 * g0 - h01 * g1) / det
        db = -(-h01 * g0 + h00 * g1) / det

        step = 1.0
        accepted = False
        while step >= 1e-4:
            na = alpha + step * da
            nb = beta + step * db
            if na > 1e-4:
                nl = _loss(na, nb)
                if nl <= cur_loss + 1e-12:
                    alpha, beta, cur_loss = na, nb, nl
                    accepted = True
                    break
            step *= 0.5
        if not accepted or (abs(step * da) < 1e-7 and abs(step * db) < 1e-7):
            break

    return float(max(alpha, 1e-4)), float(beta)


def compute_m16_recall(
    scores: Tensor | np.ndarray,
    topk_ids: Tensor | np.ndarray,
    m: int = 16,
) -> float:
    """Compute top-m (default m=16) recall of ground-truth top-K routed experts."""
    arr = (
        scores.detach().float().cpu().numpy()
        if isinstance(scores, Tensor)
        else np.asarray(scores, dtype=np.float32)
    )
    ids = (
        topk_ids.detach().cpu().numpy()
        if isinstance(topk_ids, Tensor)
        else np.asarray(topk_ids)
    )
    N, E = arr.shape
    if N == 0:
        return 0.0
    m_eff = min(m, E)
    if m_eff == E:
        return 1.0
    # Top-m expert indices per token
    topm = np.argpartition(-arr, m_eff - 1, axis=1)[:, :m_eff]
    # Vectorized membership test: [N, K, 1] == [N, 1, m_eff]
    hits = (ids[:, :, None] == topm[:, None, :]).any(axis=2)
    valid = (ids >= 0) & (ids < E)
    denom = int(valid.sum())
    if denom == 0:
        return 0.0
    return float((hits & valid).sum()) / float(denom)


def average_precision_exact(scores_flat: np.ndarray, labels_flat: np.ndarray) -> float:
    """Exact tie-aware Average Precision (matches sklearn.metrics.average_precision_score)."""
    s = np.asarray(scores_flat, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels_flat).reshape(-1) > 0).astype(np.int64)
    total_pos = int(y.sum())
    if total_pos == 0 or s.size == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]

    tps = np.cumsum(y_ord, dtype=np.float64)
    fps = np.cumsum(1 - y_ord, dtype=np.float64)

    distinct = np.where(np.diff(s_ord) != 0.0)[0]
    idxs = np.concatenate([distinct, np.array([s_ord.size - 1], dtype=np.int64)])

    tps = tps[idxs]
    fps = fps[idxs]
    recall = tps / float(total_pos)
    precision = tps / np.maximum(tps + fps, 1.0)
    prev_recall = np.concatenate([np.array([0.0], dtype=np.float64), recall[:-1]])
    return float(np.sum((recall - prev_recall) * precision))


def compute_w4_coverage_at_fp_overhead(
    probs_miss: np.ndarray,
    labels_miss: np.ndarray,
    *,
    window_size: int = 4,
    fp_budgets: tuple[float, ...] = (0.05, 0.10),
    survival_weights: Sequence[float] | None = None,
) -> dict[float, float]:
    """Compute W=4 draft-window union VRAM-miss coverage at FP/true-miss overhead budgets.

    Matches README.md of local-inference-lab/hyperflare-offload-predictors:
      P_union(b, e) = 1 - prod_{w=0..W-1} (1 - surv[w] * p[b, w, e])
      y_block(b, e) = max_{w=0..W-1} y[b, w, e]
      Coverage(tau) = TP(tau) / sum(y_block)
      FP_overhead(tau) = FP(tau) / sum(y_block)
    Returns max Coverage(tau) subject to FP_overhead(tau) <= budget for each budget.
    """
    N, E_miss = probs_miss.shape
    if N == 0 or E_miss == 0:
        return {b: 0.0 for b in fp_budgets}
    W = min(window_size, N)
    n_blocks = N // W
    p_blk = probs_miss[: n_blocks * W].reshape(n_blocks, W, E_miss).astype(np.float64)
    y_blk = (labels_miss[: n_blocks * W].reshape(n_blocks, W, E_miss) > 0).any(axis=1).astype(np.int64)

    if survival_weights is None:
        surv = np.ones((W,), dtype=np.float64)
    else:
        surv = np.asarray(list(survival_weights)[:W], dtype=np.float64)
    p_eff = np.clip(p_blk * surv[None, :, None], 0.0, 1.0)
    p_union = 1.0 - np.prod(1.0 - p_eff, axis=1)

    s = p_union.reshape(-1)
    y = y_blk.reshape(-1)
    total_pos = int(y.sum())
    if total_pos == 0:
        return {b: 0.0 for b in fp_budgets}

    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    tps = np.cumsum(y_ord, dtype=np.float64)
    fps = np.cumsum(1 - y_ord, dtype=np.float64)

    distinct = np.where(np.diff(s_ord) != 0.0)[0]
    idxs = np.concatenate([distinct, np.array([s_ord.size - 1], dtype=np.int64)])
    tps = tps[idxs]
    fps = fps[idxs]

    cov = tps / float(total_pos)
    fp_ratio = fps / float(total_pos)

    out: dict[float, float] = {}
    for b in fp_budgets:
        ok = fp_ratio <= (b + 1e-12)
        out[b] = float(cov[ok].max()) if np.any(ok) else 0.0
    return out


def evaluate_layer_predictions(
    scores: Tensor | np.ndarray,
    topk_ids: Tensor | np.ndarray,
    resident_mask_layer: np.ndarray,
    *,
    top_k: int,
    calib_alpha: float | None = None,
    calib_beta: float | None = None,
    cal_scores: Tensor | np.ndarray | None = None,
    cal_topk_ids: Tensor | np.ndarray | None = None,
    window_size: int = 4,
    survival_weights: Sequence[float] | None = None,
) -> FourMetrics:
    """Evaluate all 4 metrics for one target layer / horizon."""
    arr = (
        scores.detach().float().cpu().numpy()
        if isinstance(scores, Tensor)
        else np.asarray(scores, dtype=np.float32)
    )
    _, E = arr.shape

    if calib_alpha is None or calib_beta is None:
        fit_s = arr if cal_scores is None else cal_scores
        fit_y = topk_ids if cal_topk_ids is None else cal_topk_ids
        alpha, beta = fit_platt_calibration(fit_s, fit_y, top_k)
    else:
        alpha, beta = float(calib_alpha), float(calib_beta)

    m16 = compute_m16_recall(arr, topk_ids, m=16)

    margin = compute_row_relative_margin(arr, top_k)
    z = np.clip(alpha * margin.astype(np.float64) + beta, -40.0, 40.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    y_bin = _topk_binary_matrix(topk_ids, E)

    miss_cols = ~np.asarray(resident_mask_layer, dtype=bool)
    if not np.any(miss_cols):
        return FourMetrics(
            m16_rec=m16,
            miss_pr_auc=0.0,
            w4_cov_at_5pct_fp=0.0,
            w4_cov_at_10pct_fp=0.0,
            calib_alpha=alpha,
            calib_beta=beta,
        )

    probs_miss = probs[:, miss_cols]
    margin_miss = margin[:, miss_cols]
    y_miss = y_bin[:, miss_cols]

    # Margin and Platt probability share identical ranking for alpha > 0; use margin for FP64 precision
    pr_auc = average_precision_exact(margin_miss.reshape(-1), y_miss.reshape(-1))
    w4 = compute_w4_coverage_at_fp_overhead(
        probs_miss,
        y_miss,
        window_size=window_size,
        fp_budgets=(0.05, 0.10),
        survival_weights=survival_weights,
    )
    return FourMetrics(
        m16_rec=m16,
        miss_pr_auc=pr_auc,
        w4_cov_at_5pct_fp=w4[0.05],
        w4_cov_at_10pct_fp=w4[0.10],
        calib_alpha=alpha,
        calib_beta=beta,
    )


def _mean_metrics(items: Sequence[FourMetrics]) -> dict[str, float]:
    if not items:
        return {
            "count": 0,
            "m16_rec": 0.0,
            "miss_pr_auc": 0.0,
            "w4_cov_at_5pct_fp": 0.0,
            "w4_cov_at_10pct_fp": 0.0,
        }
    return {
        "count": len(items),
        "m16_rec": float(np.mean([m.m16_rec for m in items])),
        "miss_pr_auc": float(np.mean([m.miss_pr_auc for m in items])),
        "w4_cov_at_5pct_fp": float(np.mean([m.w4_cov_at_5pct_fp for m in items])),
        "w4_cov_at_10pct_fp": float(np.mean([m.w4_cov_at_10pct_fp for m in items])),
    }


def summarize_buckets(
    *,
    embed_metrics: Mapping[int, FourMetrics],
    dma_metrics: Mapping[int, FourMetrics],
    nvme_metrics: Mapping[int, FourMetrics],
    k_dma: int,
    k_nvme: int,
    num_layers: int,
) -> dict[str, dict[str, float]]:
    """Aggregate metrics into Brandon's standard layer buckets:

      - embed_L00_L03: embed_reshaper targeting L00..L03
      - dma_L04_L08: DMA lookahead targeting L04..L08
      - nvme_L04_L08: early NVMe k=4 lookahead from source l=0..4 targeting L04..L08
      - dma_L09_end: mid/late DMA lookahead targeting L09..L{L-1} (zero-regression check)
      - nvme_L09_end: mid/late NVMe lookahead targeting L09..L{L-1} (zero-regression check)
      - dma_all: mean across all DMA source layers
      - nvme_all: mean across all NVMe source layers
    """
    embed_0_3 = [embed_metrics[el] for el in sorted(embed_metrics) if 0 <= el <= 3]

    dma_4_8: list[FourMetrics] = []
    dma_9_end: list[FourMetrics] = []
    for src_l, m in sorted(dma_metrics.items()):
        tl = (src_l + k_dma) if (src_l + k_dma < num_layers) else (src_l + 1)
        if 4 <= tl <= 8:
            dma_4_8.append(m)
        elif tl >= 9:
            dma_9_end.append(m)

    nvme_4_8: list[FourMetrics] = []
    nvme_9_end: list[FourMetrics] = []
    for src_l, m in sorted(nvme_metrics.items()):
        tl = src_l + k_nvme
        if 4 <= tl <= 8:
            nvme_4_8.append(m)
        elif tl >= 9:
            nvme_9_end.append(m)

    return {
        "embed_L00_L03": _mean_metrics(embed_0_3),
        "dma_L04_L08": _mean_metrics(dma_4_8),
        "nvme_L04_L08": _mean_metrics(nvme_4_8),
        "dma_L09_end": _mean_metrics(dma_9_end),
        "nvme_L09_end": _mean_metrics(nvme_9_end),
        "dma_all": _mean_metrics(list(dma_metrics.values())),
        "nvme_all": _mean_metrics(list(nvme_metrics.values())),
    }


def format_eval_report(
    summary_with_ctx: Mapping[str, Mapping[str, float]],
    summary_no_ctx: Mapping[str, Mapping[str, float]] | None = None,
    *,
    title: str = "ShadowRecurDepthAttn v2 Offline Evaluation",
) -> str:
    """Format a readable Markdown summary table comparing ctx=1 and ctx=0 fallback."""
    lines = [
        f"## {title}",
        "",
        "| Bucket | Mode | Layers | m16_rec | miss_pr_auc | w4@5% FP | w4@10% FP |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    bucket_order = [
        "embed_L00_L03",
        "nvme_L04_L08",
        "dma_L04_L08",
        "dma_L09_end",
        "nvme_L09_end",
        "dma_all",
        "nvme_all",
    ]
    for b in bucket_order:
        if b in summary_with_ctx and summary_with_ctx[b]["count"] > 0:
            r = summary_with_ctx[b]
            lines.append(
                f"| `{b}` | `ctx=1` | {int(r['count'])} | {r['m16_rec']:.4f} | "
                f"{r['miss_pr_auc']:.4f} | {r['w4_cov_at_5pct_fp']:.4f} | {r['w4_cov_at_10pct_fp']:.4f} |"
            )
        if summary_no_ctx is not None and b in summary_no_ctx and summary_no_ctx[b]["count"] > 0:
            r0 = summary_no_ctx[b]
            lines.append(
                f"| `{b}` | `ctx=0` | {int(r0['count'])} | {r0['m16_rec']:.4f} | "
                f"{r0['miss_pr_auc']:.4f} | {r0['w4_cov_at_5pct_fp']:.4f} | {r0['w4_cov_at_10pct_fp']:.4f} |"
            )
    return "\n".join(lines)


@torch.no_grad()
def collect_model_scores(
    model: Any,
    *,
    layer_hidden_states: Tensor,
    layer_route_ids: Tensor,
    layer_route_weights: Tensor,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None] | None = None,
    embed_states: Tensor | None = None,
    draft_ctx: Tensor | None = None,
    batch_size: int = 256,
    runtime_bf16: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, dict[int, np.ndarray]]:
    """Run batched inference over a rollout tensor set and gather CPU float32 scores."""
    model.eval()
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    N = int(layer_hidden_states.shape[0])
    rw_dev = [w.to(dev) for w in router_weights]
    rb_dev = None if router_biases is None else [None if b is None else b.to(dev) for b in router_biases]

    dma_chunks: dict[int, list[np.ndarray]] = {}
    nvme_chunks: dict[int, list[np.ndarray]] = {}
    embed_chunks: dict[int, list[np.ndarray]] = {}

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        h_b = layer_hidden_states[start:end].to(dev)
        ids_b = layer_route_ids[start:end].to(dev)
        wts_b = layer_route_weights[start:end].to(dev)
        emb_b = None if embed_states is None else embed_states[start:end].to(dev)
        ctx_b = None if draft_ctx is None else draft_ctx[start:end].to(dev)

        out = model.forward_sequence(
            h_b,
            ids_b,
            wts_b,
            rw_dev,
            rb_dev,
            draft_ctx=ctx_b,
            embed_states=emb_b,
            runtime_bf16=runtime_bf16,
        )
        for l, t in out["dma_scores"].items():
            dma_chunks.setdefault(l, []).append(t.float().cpu().numpy())
        for l, t in out["nvme_scores"].items():
            nvme_chunks.setdefault(l, []).append(t.float().cpu().numpy())
        for el, t in out["embed_scores"].items():
            embed_chunks.setdefault(el, []).append(t.float().cpu().numpy())

    return {
        "dma": {l: np.concatenate(v, axis=0) for l, v in dma_chunks.items()},
        "nvme": {l: np.concatenate(v, axis=0) for l, v in nvme_chunks.items()},
        "embed": {el: np.concatenate(v, axis=0) for el, v in embed_chunks.items()},
    }


def calibrate_model_platt_from_rollout(
    model: Any,
    *,
    layer_hidden_states: Tensor,
    layer_route_ids: Tensor,
    layer_route_weights: Tensor,
    layer_topk_ids: Tensor,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None] | None = None,
    embed_states: Tensor | None = None,
    draft_ctx: Tensor | None = None,
    batch_size: int = 256,
    runtime_bf16: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, dict[int, tuple[float, float]]]:
    """Fit held-out Platt (alpha, beta) for every DMA, NVMe, and embed_L head and update model buffers."""
    scores = collect_model_scores(
        model,
        layer_hidden_states=layer_hidden_states,
        layer_route_ids=layer_route_ids,
        layer_route_weights=layer_route_weights,
        router_weights=router_weights,
        router_biases=router_biases,
        embed_states=embed_states,
        draft_ctx=draft_ctx,
        batch_size=batch_size,
        runtime_bf16=runtime_bf16,
        device=device,
    )
    topk_np = (
        layer_topk_ids.detach().cpu().numpy()
        if isinstance(layer_topk_ids, Tensor)
        else np.asarray(layer_topk_ids)
    )
    K = int(model.cfg.top_k)
    fitted: dict[str, dict[int, tuple[float, float]]] = {"dma": {}, "nvme": {}, "embed": {}}

    with torch.no_grad():
        for l, sc in scores["dma"].items():
            tl_dma, _ = model.horizons_for_layer(l)
            a, b = fit_platt_calibration(sc, topk_np[:, tl_dma, :], K)
            model.layers[l].cal_alpha_dma.fill_(a)
            model.layers[l].cal_beta_dma.fill_(b)
            fitted["dma"][l] = (a, b)

        for l, sc in scores["nvme"].items():
            _, tl_nvme = model.horizons_for_layer(l)
            a, b = fit_platt_calibration(sc, topk_np[:, tl_nvme, :], K)
            model.layers[l].cal_alpha_nvme.fill_(a)
            model.layers[l].cal_beta_nvme.fill_(b)
            fitted["nvme"][l] = (a, b)

        for el, sc in scores["embed"].items():
            a, b = fit_platt_calibration(sc, topk_np[:, el, :], K)
            em = model.embed_reshapers[str(el)]
            em.cal_alpha.fill_(a)
            em.cal_beta.fill_(b)
            em.top_k_margin.fill_(float(K))
            fitted["embed"][el] = (a, b)

    return fitted


def evaluate_model_on_rollout(
    model: Any,
    *,
    layer_hidden_states: Tensor,
    layer_route_ids: Tensor,
    layer_route_weights: Tensor,
    layer_topk_ids: Tensor,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None] | None = None,
    resident_mask: np.ndarray,
    embed_states: Tensor | None = None,
    draft_ctx: Tensor | None = None,
    use_model_calibration: bool = True,
    batch_size: int = 256,
    runtime_bf16: bool = True,
    device: torch.device | str | None = None,
    window_size: int = 4,
    survival_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a ShadowRecurDepthAttnV2 model across all horizons and return per-layer + bucket metrics."""
    scores = collect_model_scores(
        model,
        layer_hidden_states=layer_hidden_states,
        layer_route_ids=layer_route_ids,
        layer_route_weights=layer_route_weights,
        router_weights=router_weights,
        router_biases=router_biases,
        embed_states=embed_states,
        draft_ctx=draft_ctx,
        batch_size=batch_size,
        runtime_bf16=runtime_bf16,
        device=device,
    )
    topk_np = (
        layer_topk_ids.detach().cpu().numpy()
        if isinstance(layer_topk_ids, Tensor)
        else np.asarray(layer_topk_ids)
    )
    K = int(model.cfg.top_k)

    dma_m: dict[int, FourMetrics] = {}
    nvme_m: dict[int, FourMetrics] = {}
    embed_m: dict[int, FourMetrics] = {}

    for l, sc in scores["dma"].items():
        tl_dma, _ = model.horizons_for_layer(l)
        lm = model.layers[l]
        a = float(lm.cal_alpha_dma.item()) if (use_model_calibration and float(lm.cal_alpha_dma.item()) > 0.0) else None
        b = float(lm.cal_beta_dma.item()) if a is not None else None
        dma_m[l] = evaluate_layer_predictions(
            sc,
            topk_np[:, tl_dma, :],
            resident_mask[tl_dma],
            top_k=K,
            calib_alpha=a,
            calib_beta=b,
            window_size=window_size,
            survival_weights=survival_weights,
        )

    for l, sc in scores["nvme"].items():
        _, tl_nvme = model.horizons_for_layer(l)
        lm = model.layers[l]
        a = float(lm.cal_alpha_nvme.item()) if (use_model_calibration and float(lm.cal_alpha_nvme.item()) > 0.0) else None
        b = float(lm.cal_beta_nvme.item()) if a is not None else None
        nvme_m[l] = evaluate_layer_predictions(
            sc,
            topk_np[:, tl_nvme, :],
            resident_mask[tl_nvme],
            top_k=K,
            calib_alpha=a,
            calib_beta=b,
            window_size=window_size,
            survival_weights=survival_weights,
        )

    for el, sc in scores["embed"].items():
        em = model.embed_reshapers[str(el)]
        a = float(em.cal_alpha.item()) if (use_model_calibration and float(em.cal_alpha.item()) > 0.0) else None
        b = float(em.cal_beta.item()) if a is not None else None
        embed_m[el] = evaluate_layer_predictions(
            sc,
            topk_np[:, el, :],
            resident_mask[el],
            top_k=K,
            calib_alpha=a,
            calib_beta=b,
            window_size=window_size,
            survival_weights=survival_weights,
        )

    buckets = summarize_buckets(
        embed_metrics=embed_m,
        dma_metrics=dma_m,
        nvme_metrics=nvme_m,
        k_dma=model.cfg.k_dma,
        k_nvme=model.cfg.k_nvme,
        num_layers=model.cfg.num_layers,
    )
    return {
        "per_layer": {
            "embed": {f"embed_L{el}": m.to_dict() for el, m in sorted(embed_m.items())},
            "dma": {f"L{l:02d}": m.to_dict() for l, m in sorted(dma_m.items())},
            "nvme": {f"L{l:02d}": m.to_dict() for l, m in sorted(nvme_m.items())},
        },
        "buckets": buckets,
        "_raw": {"embed": embed_m, "dma": dma_m, "nvme": nvme_m},
    }


def build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        description="Evaluate a v1 or v2 ShadowRecurDepthAttn checkpoint with exact 4-metric + Platt reporting."
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Path to v1 or v2 model.safetensors.")
    p.add_argument("--val-shards", type=str, nargs="+", required=True, help="Validation rollout shard path(s).")
    p.add_argument("--router-weights", type=str, required=True, help="Path to router_weights.pt.")
    p.add_argument("--knapsack-profile", type=str, default=None, help="Path to knapsack_profile.json.")
    p.add_argument(
        "--calib-shards",
        type=str,
        nargs="*",
        default=None,
        help="Optional calibration shard path(s) to refit held-out Platt (alpha, beta) before evaluation.",
    )
    p.add_argument("--batch-size", type=int, default=128, help="Evaluation batch size.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-runtime-bf16", action="store_true", help="Disable BF16 runtime quantization simulation.")
    p.add_argument("--compare-ctx0", action="store_true", help="Also evaluate with draft_ctx=None (ctx=0 fallback).")
    p.add_argument("--out-json", type=str, default=None, help="Optional path to write JSON metrics output.")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    from shadow_v2_model import ShadowRecurDepthAttnV2
    from train_slot0_v2 import load_rollout_shards, load_router_weights

    args = build_arg_parser().parse_args(argv)
    ckpt_path = Path(args.checkpoint)
    dev = torch.device(args.device)
    model = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, enable_ctx=False, enable_embed_ctx=False
    ).to(dev).eval()

    router_w, router_b = load_router_weights(args.router_weights, model.cfg.num_layers)
    val_data = load_rollout_shards(args.val_shards, score_mode=model.cfg.score_mode)

    kp_path = Path(args.knapsack_profile) if args.knapsack_profile else ckpt_path.parent / "knapsack_profile.json"
    if kp_path.exists():
        alloc = load_layer_alloc_slots(kp_path)
    else:
        alloc = compute_layer_alloc_slots(
            model.knapsack_layer_weights,
            int(model.cfg.num_layers * model.cfg.num_experts * 0.5),
            model.cfg.num_experts,
        )
    resident_mask = build_residency_mask(model.knapsack_priority_order, alloc)

    platt_counts: dict[str, int] | None = None
    if args.calib_shards:
        cal_data = load_rollout_shards(args.calib_shards, score_mode=model.cfg.score_mode)
        fitted = calibrate_model_platt_from_rollout(
            model,
            layer_hidden_states=cal_data.layer_hidden_states,
            layer_route_ids=cal_data.layer_topk_ids,
            layer_route_weights=cal_data.layer_topk_weights,
            layer_topk_ids=cal_data.layer_topk_ids,
            router_weights=router_w,
            router_biases=router_b,
            embed_states=cal_data.embed_states,
            draft_ctx=cal_data.draft_head_hidden,
            batch_size=args.batch_size,
            runtime_bf16=not args.no_runtime_bf16,
            device=dev,
        )
        platt_counts = {k: len(v) for k, v in fitted.items()}

    eval_ctx1 = evaluate_model_on_rollout(
        model,
        layer_hidden_states=val_data.layer_hidden_states,
        layer_route_ids=val_data.layer_topk_ids,
        layer_route_weights=val_data.layer_topk_weights,
        layer_topk_ids=val_data.layer_topk_ids,
        router_weights=router_w,
        router_biases=router_b,
        resident_mask=resident_mask,
        embed_states=val_data.embed_states,
        draft_ctx=val_data.draft_head_hidden if model.cfg.has_ctx else None,
        use_model_calibration=True,
        batch_size=args.batch_size,
        runtime_bf16=not args.no_runtime_bf16,
        device=dev,
    )
    eval_ctx0 = None
    if args.compare_ctx0:
        eval_ctx0 = evaluate_model_on_rollout(
            model,
            layer_hidden_states=val_data.layer_hidden_states,
            layer_route_ids=val_data.layer_topk_ids,
            layer_route_weights=val_data.layer_topk_weights,
            layer_topk_ids=val_data.layer_topk_ids,
            router_weights=router_w,
            router_biases=router_b,
            resident_mask=resident_mask,
            embed_states=val_data.embed_states,
            draft_ctx=None,
            use_model_calibration=True,
            batch_size=args.batch_size,
            runtime_bf16=not args.no_runtime_bf16,
            device=dev,
        )

    report_md = format_eval_report(
        eval_ctx1["buckets"],
        eval_ctx0["buckets"] if eval_ctx0 is not None else None,
    )
    print(report_md)

    payload: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "platt_counts": platt_counts,
        "eval_ctx1": {k: v for k, v in eval_ctx1.items() if k != "_raw"},
        "eval_ctx0": {k: v for k, v in eval_ctx0.items() if k != "_raw"} if eval_ctx0 is not None else None,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    main()
