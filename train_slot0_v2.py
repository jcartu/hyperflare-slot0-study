# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 ShadowRecurDepthAttn Slot-0 (s_ctx) trainer, calibrator, and v2 exporter.

Supports:
  - Warm-start from published v1 safetensors (deepseek41, qwen38, glm53)
  - All 3 ctx_modes (0=Slot-0 KV only, 1=GRU at l=0 with h0_null, 2=Slot-0 KV + gated residual)
  - Two-stage schedule (--freeze-v1-epochs N then joint fine-tune, or --adapter-only)
  - Context dropout (--ctx-dropout 0.05) for strong ctx=0 fallback
  - Multi-horizon miss-weighted BCE + listwise KL loss matching router miss targets
  - Held-out 10% Platt (alpha, beta) calibration, validated v2 safetensors export, and 4-metric eval
  - Synthetic dry-run mode (--synthetic-smoke) for fast end-to-end CPU/GPU verification
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.torch import load_file
import torch
from torch import Tensor
import torch.nn.functional as F

from metrics_eval import (
    build_residency_mask,
    calibrate_model_platt_from_rollout,
    compute_layer_alloc_slots,
    evaluate_model_on_rollout,
    format_eval_report,
    load_layer_alloc_slots,
)
from shadow_v2_model import (
    ShadowRecurDepthAttnV2,
    ShadowV2Config,
    router_score_activate,
)


@dataclass
class RolloutData:
    """In-memory or shard-loaded decode rollout tensors."""

    embed_states: Tensor          # [N, H]
    draft_head_hidden: Tensor     # [N, H]
    layer_hidden_states: Tensor   # [N, L, H]
    layer_topk_ids: Tensor        # [N, L, K] int32
    layer_topk_weights: Tensor    # [N, L, K] float32
    layer_router_logits: Tensor | None = None  # [N, L, E] optional
    token_ids: Tensor | None = None            # [N] optional

    @property
    def num_tokens(self) -> int:
        return int(self.layer_hidden_states.shape[0])

    def slice(self, start: int, end: int) -> RolloutData:
        return RolloutData(
            embed_states=self.embed_states[start:end],
            draft_head_hidden=self.draft_head_hidden[start:end],
            layer_hidden_states=self.layer_hidden_states[start:end],
            layer_topk_ids=self.layer_topk_ids[start:end],
            layer_topk_weights=self.layer_topk_weights[start:end],
            layer_router_logits=None if self.layer_router_logits is None else self.layer_router_logits[start:end],
            token_ids=None if self.token_ids is None else self.token_ids[start:end],
        )


def _to_tensor(v: Any, dtype: torch.dtype | None = None) -> Tensor:
    if isinstance(v, Tensor):
        t = v
    else:
        arr = np.asarray(v)
        if not arr.flags.writeable:
            arr = np.array(arr, copy=True)
        t = torch.from_numpy(arr)
    return t if dtype is None else t.to(dtype)


def _derive_route_weights(
    topk_ids: Tensor,
    router_logits: Tensor | None,
    score_mode: int,
) -> Tensor:
    """Derive normalized top-K routing weights when not explicitly stored in a shard."""
    if router_logits is None:
        K = int(topk_ids.shape[-1])
        return torch.full(topk_ids.shape, 1.0 / max(K, 1), dtype=torch.float32)
    scores = router_score_activate(router_logits.float(), None, score_mode)
    gathered = torch.gather(scores, dim=-1, index=topk_ids.long())
    if score_mode == 0:
        return torch.softmax(gathered, dim=-1)
    denom = gathered.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return gathered / denom


def _load_single_shard(path: Path, *, score_mode: int) -> RolloutData:
    if path.suffix == ".pt":
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
    elif path.suffix == ".npz":
        npz = np.load(str(path), allow_pickle=False)
        raw = {k: npz[k] for k in npz.files}
    elif path.is_dir():
        # Memory-mapped directory of .npy arrays
        raw = {}
        for npy in sorted(path.glob("*.npy")):
            raw[npy.stem] = np.load(str(npy), mmap_mode="r")
    else:
        raise ValueError(f"unsupported rollout shard format: {path}")

    draft_key = next((k for k in ("draft_head_hidden", "head_hidden", "draft_ctx") if k in raw), None)
    if draft_key is None:
        raise KeyError(f"shard {path} missing draft_head_hidden / head_hidden / draft_ctx")

    h_states = _to_tensor(raw["layer_hidden_states"])
    topk_ids = _to_tensor(raw["layer_topk_ids"], torch.int32)
    r_logits = _to_tensor(raw["layer_router_logits"]) if "layer_router_logits" in raw else None
    if "layer_topk_weights" in raw:
        topk_wts = _to_tensor(raw["layer_topk_weights"], torch.float32)
    elif "layer_route_weights" in raw:
        topk_wts = _to_tensor(raw["layer_route_weights"], torch.float32)
    else:
        topk_wts = _derive_route_weights(topk_ids, r_logits, score_mode)

    embed = _to_tensor(raw["embed_states"]) if "embed_states" in raw else h_states[:, 0, :]
    tok_ids = _to_tensor(raw["token_ids"], torch.int64) if "token_ids" in raw else None
    return RolloutData(
        embed_states=embed,
        draft_head_hidden=_to_tensor(raw[draft_key]),
        layer_hidden_states=h_states,
        layer_topk_ids=topk_ids,
        layer_topk_weights=topk_wts,
        layer_router_logits=r_logits,
        token_ids=tok_ids,
    )


def load_rollout_shards(paths: str | Path | Sequence[str | Path], *, score_mode: int = 2) -> RolloutData:
    """Load one or more .pt / .npz / mmap .npy rollout shards and concatenate along token axis."""
    raw_paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(x) for x in paths]
    shard_paths: list[Path] = []
    for p in raw_paths:
        if p.is_dir() and not any(p.glob("*.npy")):
            shard_paths.extend(sorted([*p.glob("*.pt"), *p.glob("*.npz")]))
        else:
            shard_paths.append(p)
    if not shard_paths:
        raise FileNotFoundError(f"no rollout shards found in {paths}")
    shards = [_load_single_shard(sp, score_mode=score_mode) for sp in shard_paths]
    if len(shards) == 1:
        return shards[0]
    has_logits = all(s.layer_router_logits is not None for s in shards)
    has_tok = all(s.token_ids is not None for s in shards)
    return RolloutData(
        embed_states=torch.cat([s.embed_states for s in shards], dim=0),
        draft_head_hidden=torch.cat([s.draft_head_hidden for s in shards], dim=0),
        layer_hidden_states=torch.cat([s.layer_hidden_states for s in shards], dim=0),
        layer_topk_ids=torch.cat([s.layer_topk_ids for s in shards], dim=0),
        layer_topk_weights=torch.cat([s.layer_topk_weights for s in shards], dim=0),
        layer_router_logits=(
            torch.cat([s.layer_router_logits for s in shards if s.layer_router_logits is not None], dim=0)
            if has_logits
            else None
        ),
        token_ids=(
            torch.cat([s.token_ids for s in shards if s.token_ids is not None], dim=0)
            if has_tok
            else None
        ),
    )


def load_router_weights(
    path: str | Path,
    num_layers: int,
) -> tuple[list[Tensor], list[Tensor | None]]:
    """Load frozen backbone router weights [E, H] and optional biases [E] from .safetensors or .pt."""
    p = Path(path)
    if p.suffix == ".safetensors":
        raw = load_file(str(p))
    else:
        raw = torch.load(str(p), map_location="cpu", weights_only=True)

    if isinstance(raw, Mapping) and "router_weights" in raw:
        w_list = [w.to(torch.bfloat16).contiguous() for w in raw["router_weights"]]
        b_raw = raw.get("router_biases")
        b_list = (
            [None if b is None else b.float().contiguous() for b in b_raw]
            if b_raw is not None
            else [None] * num_layers
        )
        return w_list, b_list

    weights: list[Tensor] = []
    biases: list[Tensor | None] = []
    for l in range(num_layers):
        w_key = next(
            (
                k
                for k in (
                    f"L{l}.router",
                    f"L{l}.router_w",
                    f"layers.{l}.router",
                    f"layers.{l}.router_weight",
                    f"model.layers.{l}.mlp.gate.weight",
                )
                if k in raw
            ),
            None,
        )
        if w_key is None:
            raise KeyError(f"missing router weight for layer {l} in {p}")
        weights.append(raw[w_key].to(torch.bfloat16).contiguous())
        b_key = next(
            (
                k
                for k in (
                    f"L{l}.bias",
                    f"L{l}.correction",
                    f"L{l}.router_b",
                    f"layers.{l}.correction",
                    f"layers.{l}.router_bias",
                    f"model.layers.{l}.mlp.gate.e_score_correction_bias",
                )
                if k in raw
            ),
            None,
        )
        biases.append(None if b_key is None else raw[b_key].float().contiguous())
    return weights, biases


def make_synthetic_rollout_and_routers(
    *,
    num_tokens: int,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    top_k: int,
    score_mode: int = 2,
    seed: int = 42,
) -> tuple[RolloutData, list[Tensor], list[Tensor]]:
    """Generate correlated synthetic decode rollouts where draft_head_hidden carries early-layer signal."""
    gen = torch.Generator().manual_seed(seed)

    # Low-rank latent sequence context + token embedding structure
    z_ctx = torch.randn((num_tokens, 32), generator=gen)
    z_tok = torch.randn((num_tokens, 32), generator=gen)
    proj_ctx = torch.randn((32, hidden_size), generator=gen) / math.sqrt(32.0)
    proj_tok = torch.randn((32, hidden_size), generator=gen) / math.sqrt(32.0)

    embed_states = (z_tok @ proj_tok + 0.1 * torch.randn((num_tokens, hidden_size), generator=gen)).to(torch.bfloat16)
    draft_ctx = (z_ctx @ proj_ctx + 0.1 * torch.randn((num_tokens, hidden_size), generator=gen)).to(torch.bfloat16)

    router_weights: list[Tensor] = []
    router_biases: list[Tensor] = []
    layer_h = torch.empty((num_tokens, num_layers, hidden_size), dtype=torch.bfloat16)
    layer_logits = torch.empty((num_tokens, num_layers, num_experts), dtype=torch.float32)
    layer_topk_ids = torch.empty((num_tokens, num_layers, top_k), dtype=torch.int32)
    layer_topk_wts = torch.empty((num_tokens, num_layers, top_k), dtype=torch.float32)

    cur_h = embed_states.float().clone()
    ctx_f = draft_ctx.float()
    for l in range(num_layers):
        # Early layers L0..L8 depend strongly on draft_ctx; deeper layers drift into backbone residual stream
        ctx_mix = 0.65 * math.exp(-l / 5.0)
        cur_h = 0.85 * cur_h + ctx_mix * ctx_f + 0.25 * torch.randn((num_tokens, hidden_size), generator=gen)
        cur_h_bf16 = cur_h.to(torch.bfloat16)
        layer_h[:, l, :] = cur_h_bf16

        w_r = (torch.randn((num_experts, hidden_size), generator=gen) * (1.0 / math.sqrt(hidden_size))).to(
            torch.bfloat16
        )
        b_r = torch.randn((num_experts,), generator=gen) * 0.05
        router_weights.append(w_r)
        router_biases.append(b_r)

        logits = cur_h_bf16.float() @ w_r.float().T
        layer_logits[:, l, :] = logits
        scores = router_score_activate(logits, b_r, score_mode)
        vals, idx = torch.topk(scores, k=top_k, dim=-1)
        layer_topk_ids[:, l, :] = idx.to(torch.int32)
        if score_mode == 0:
            wts = torch.softmax(vals, dim=-1)
        else:
            wts = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        layer_topk_wts[:, l, :] = wts

    token_ids = torch.arange(num_tokens, dtype=torch.int64)
    data = RolloutData(
        embed_states=embed_states,
        draft_head_hidden=draft_ctx,
        layer_hidden_states=layer_h,
        layer_topk_ids=layer_topk_ids,
        layer_topk_weights=layer_topk_wts,
        layer_router_logits=layer_logits,
        token_ids=token_ids,
    )
    return data, router_weights, router_biases


def compute_horizon_loss(
    pred_scores: Tensor,
    pred_raw_logits: Tensor,
    target_topk_ids: Tensor,
    target_router_logits: Tensor | None,
    *,
    target_bias: Tensor | None,
    score_mode: int,
    top_k: int,
    miss_expert_mask: Tensor | None = None,
    miss_weight: float = 2.0,
    bce_weight: float = 1.0,
    kl_weight: float = 0.5,
    huber_weight: float = 0.0,
    kl_temp: float = 1.0,
    bce_scale: float = 4.0,
) -> Tensor:
    """Multi-objective router loss anchored to true router score scale (no detached-pred scale drift)."""
    B, E = pred_scores.shape
    device = pred_scores.device

    # 1. Row-relative top-K margin BCE loss anchored to true router top-K threshold when available
    y = torch.zeros((B, E), dtype=torch.float32, device=device)
    valid = (target_topk_ids >= 0) & (target_topk_ids < E)
    safe_ids = target_topk_ids.clamp(0, E - 1).long()
    y.scatter_(1, safe_ids, valid.float())

    ps = pred_scores.float()
    tgt_scores: Tensor | None = None
    if target_router_logits is not None:
        with torch.no_grad():
            tgt_scores = router_score_activate(target_router_logits.float(), target_bias, score_mode)

    if tgt_scores is not None and 0 < top_k < E:
        with torch.no_grad():
            tgt_top = torch.topk(tgt_scores, k=top_k + 1, dim=-1).values
            thresh = 0.5 * (tgt_top[:, top_k - 1 : top_k] + tgt_top[:, top_k : top_k + 1])
    elif 0 < top_k < E:
        # Differentiable threshold (NOT detached) so global score shifts cancel out cleanly
        top_vals = torch.topk(ps, k=top_k + 1, dim=-1).values
        thresh = 0.5 * (top_vals[:, top_k - 1 : top_k] + top_vals[:, top_k : top_k + 1])
    else:
        thresh = ps.mean(dim=-1, keepdim=True)
    margin_logits = bce_scale * (ps - thresh)

    # Positive class balancing + miss-expert emphasis
    pos_w = torch.tensor(max(1.0, float(E - top_k) / float(max(top_k, 1)) * 0.25), device=device)
    bce_elem = F.binary_cross_entropy_with_logits(margin_logits, y, pos_weight=pos_w, reduction="none")
    if miss_expert_mask is not None and miss_weight != 1.0:
        ew = torch.where(
            miss_expert_mask.to(device=device, dtype=torch.bool),
            torch.tensor(miss_weight, dtype=torch.float32, device=device),
            torch.tensor(1.0, dtype=torch.float32, device=device),
        )
        bce_loss = (bce_elem * ew.unsqueeze(0)).mean()
    else:
        bce_loss = bce_elem.mean()

    total = bce_weight * bce_loss

    # 2. Direct Smooth-L1 score anchor + listwise KL distillation against true router scores
    if tgt_scores is not None:
        if huber_weight > 0.0:
            total = total + huber_weight * F.smooth_l1_loss(ps, tgt_scores, beta=0.5)
        if kl_weight > 0.0:
            with torch.no_grad():
                tgt_probs = torch.softmax(tgt_scores / kl_temp, dim=-1)
            log_pred = F.log_softmax(ps / kl_temp, dim=-1)
            kl_loss = F.kl_div(log_pred, tgt_probs, reduction="batchmean") * (kl_temp * kl_temp)
            total = total + kl_weight * kl_loss
        del pred_raw_logits

    return total


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_v)


def train_slot0_v2(
    model: ShadowRecurDepthAttnV2,
    train_data: RolloutData,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None] | None,
    resident_mask: np.ndarray,
    *,
    val_data: RolloutData | None = None,
    epochs: int = 4,
    freeze_v1_epochs: int = 2,
    adapter_only: bool = False,
    unfreeze_embed_all: bool = False,
    batch_size: int = 64,
    lr: float = 2e-3,
    joint_lr: float = 2e-4,
    min_lr_ratio: float = 0.05,
    warmup_steps: int = 10,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    ctx_dropout: float = 0.05,
    dma_loss_weight: float = 1.0,
    nvme_loss_weight: float = 1.0,
    embed_loss_weight: float = 1.0,
    early_layer_boost: float = 2.0,
    miss_weight: float = 2.0,
    calib_frac: float = 0.10,
    amp_bf16: bool = False,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Train ShadowRecurDepthAttnV2, fit held-out Platt calibration, and return history + eval."""
    dev = torch.device(device)
    model.to(dev)
    torch.manual_seed(seed)

    # Strict held-out 10% calibration slice carved from the tail of train_data
    N_all = train_data.num_tokens
    n_cal = max(8, int(round(N_all * calib_frac))) if calib_frac > 0.0 and N_all >= 24 else 0
    if n_cal > 0 and n_cal < N_all:
        fit_data = train_data.slice(0, N_all - n_cal)
        cal_data = train_data.slice(N_all - n_cal, N_all)
    else:
        fit_data = train_data
        cal_data = train_data

    rw_dev = [w.to(dev) for w in router_weights]
    rb_dev = None if router_biases is None else [None if b is None else b.to(dev) for b in router_biases]
    miss_masks_dev = [
        torch.from_numpy(~np.asarray(resident_mask[l], dtype=bool)).to(dev)
        for l in range(model.cfg.num_layers)
    ]

    N_fit = fit_data.num_tokens
    steps_per_epoch = max(1, math.ceil(N_fit / batch_size))
    total_steps = max(1, epochs * steps_per_epoch)
    use_amp = bool(amp_bf16) and dev.type in ("cuda", "cpu")

    history: list[dict[str, float]] = []
    global_step = 0
    optimizer: torch.optim.Optimizer | None = None
    cur_stage: str = ""

    for epoch in range(epochs):
        is_frozen = adapter_only or (epoch < freeze_v1_epochs)
        stage_name = "stage2a_ctx_only" if is_frozen else "stage2b_joint"
        if stage_name != cur_stage:
            model.freeze_v1_parameters(
                freeze=is_frozen,
                unfreeze_embed_ctx=True,
                unfreeze_embed_all=unfreeze_embed_all,
            )
            trainable = [p for p in model.parameters() if p.requires_grad]
            if not trainable:
                raise RuntimeError("no trainable parameters selected for training")
            stage_lr = lr if is_frozen else joint_lr
            optimizer = torch.optim.AdamW(trainable, lr=stage_lr, weight_decay=weight_decay)
            cur_stage = stage_name

        assert optimizer is not None
        stage_base_lr = lr if is_frozen else joint_lr
        model.train()
        perm = torch.randperm(N_fit)
        ep_loss = 0.0
        ep_batches = 0

        for b0 in range(0, N_fit, batch_size):
            idx = perm[b0 : b0 + batch_size]
            h_b = fit_data.layer_hidden_states[idx].to(dev)
            ids_b = fit_data.layer_topk_ids[idx].to(dev)
            wts_b = fit_data.layer_topk_weights[idx].to(dev)
            emb_b = fit_data.embed_states[idx].to(dev)
            ctx_b = fit_data.draft_head_hidden[idx].to(dev)
            lg_b = None if fit_data.layer_router_logits is None else fit_data.layer_router_logits[idx].to(dev)

            B = int(h_b.shape[0])
            if ctx_dropout > 0.0:
                ctx_mask = torch.rand((B,), device=dev) >= ctx_dropout
            else:
                ctx_mask = torch.ones((B,), dtype=torch.bool, device=dev)

            step_lr = _cosine_lr(global_step, total_steps, stage_base_lr, warmup_steps, min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = step_lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_sequence(
                    h_b,
                    ids_b,
                    wts_b,
                    rw_dev,
                    rb_dev,
                    draft_ctx=ctx_b,
                    ctx_mask=ctx_mask,
                    embed_states=emb_b,
                    runtime_bf16=False,
                )

                loss_acc = torch.zeros((), dtype=torch.float32, device=dev)
                weight_sum = 0.0

                # Embed-Reshaper losses (L00..L03)
                if embed_loss_weight > 0.0:
                    for el, sc in out["embed_scores"].items():
                        tgt_lg = None if lg_b is None else lg_b[:, el, :]
                        tgt_b = None if rb_dev is None else rb_dev[el]
                        l_e = compute_horizon_loss(
                            sc,
                            out["embed_logits"][el],
                            ids_b[:, el, :],
                            tgt_lg,
                            target_bias=tgt_b,
                            score_mode=model.cfg.score_mode,
                            top_k=model.cfg.top_k,
                            miss_expert_mask=miss_masks_dev[el],
                            miss_weight=miss_weight,
                        )
                        loss_acc = loss_acc + embed_loss_weight * l_e
                        weight_sum += embed_loss_weight

                # DMA lookahead losses
                if dma_loss_weight > 0.0:
                    for l, sc in out["dma_scores"].items():
                        tl_dma, _ = model.horizons_for_layer(l)
                        w_h = dma_loss_weight * (early_layer_boost if 4 <= tl_dma <= 8 else 1.0)
                        tgt_lg = None if lg_b is None else lg_b[:, tl_dma, :]
                        tgt_b = None if rb_dev is None else rb_dev[tl_dma]
                        l_d = compute_horizon_loss(
                            sc,
                            out["dma_logits"][l],
                            ids_b[:, tl_dma, :],
                            tgt_lg,
                            target_bias=tgt_b,
                            score_mode=model.cfg.score_mode,
                            top_k=model.cfg.top_k,
                            miss_expert_mask=miss_masks_dev[tl_dma],
                            miss_weight=miss_weight,
                        )
                        loss_acc = loss_acc + w_h * l_d
                        weight_sum += w_h

                # NVMe lookahead losses
                if nvme_loss_weight > 0.0:
                    for l, sc in out["nvme_scores"].items():
                        _, tl_nvme = model.horizons_for_layer(l)
                        w_h = nvme_loss_weight * (early_layer_boost if 4 <= tl_nvme <= 8 else 1.0)
                        tgt_lg = None if lg_b is None else lg_b[:, tl_nvme, :]
                        tgt_b = None if rb_dev is None else rb_dev[tl_nvme]
                        l_n = compute_horizon_loss(
                            sc,
                            out["nvme_logits"][l],
                            ids_b[:, tl_nvme, :],
                            tgt_lg,
                            target_bias=tgt_b,
                            score_mode=model.cfg.score_mode,
                            top_k=model.cfg.top_k,
                            miss_expert_mask=miss_masks_dev[tl_nvme],
                            miss_weight=miss_weight,
                        )
                        loss_acc = loss_acc + w_h * l_n
                        weight_sum += w_h

                loss = loss_acc / max(weight_sum, 1.0)

            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch={epoch} step={global_step}: {loss.item()}")
            loss.backward()
            trainable_grads = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            if grad_clip > 0.0:
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_grads, grad_clip))
            else:
                gn = 0.0
            if not math.isfinite(gn):
                raise RuntimeError(f"non-finite grad norm at epoch={epoch} step={global_step}: {gn}")
            optimizer.step()
            ep_loss += float(loss.detach().item())
            ep_batches += 1
            global_step += 1
            if ep_batches % 100 == 0:
                print(
                    f"[train] ep={epoch} ({stage_name}) batch={ep_batches}/{steps_per_epoch} "
                    f"loss={ep_loss / ep_batches:.5f} gn={gn:.4f} lr={step_lr:.2e}",
                    flush=True,
                )

        ep_avg = ep_loss / max(ep_batches, 1)
        print(f"[epoch] ep={epoch} ({stage_name}) avg_loss={ep_avg:.5f} lr={step_lr:.2e}", flush=True)
        history.append(
            {
                "epoch": float(epoch),
                "stage": stage_name,  # type: ignore[dict-item]
                "train_loss": ep_avg,
                "lr": step_lr,
            }
        )

    # Fit held-out Platt calibration (alpha, beta) strictly on calibration slice
    platt_fitted = calibrate_model_platt_from_rollout(
        model,
        layer_hidden_states=cal_data.layer_hidden_states,
        layer_route_ids=cal_data.layer_topk_ids,
        layer_route_weights=cal_data.layer_topk_weights,
        layer_topk_ids=cal_data.layer_topk_ids,
        router_weights=router_weights,
        router_biases=router_biases,
        embed_states=cal_data.embed_states,
        draft_ctx=cal_data.draft_head_hidden,
        batch_size=max(batch_size, 128),
        runtime_bf16=True,
        device=dev,
    )

    eval_target = val_data if val_data is not None else cal_data
    eval_ctx1 = evaluate_model_on_rollout(
        model,
        layer_hidden_states=eval_target.layer_hidden_states,
        layer_route_ids=eval_target.layer_topk_ids,
        layer_route_weights=eval_target.layer_topk_weights,
        layer_topk_ids=eval_target.layer_topk_ids,
        router_weights=router_weights,
        router_biases=router_biases,
        resident_mask=resident_mask,
        embed_states=eval_target.embed_states,
        draft_ctx=eval_target.draft_head_hidden,
        use_model_calibration=True,
        batch_size=max(batch_size, 128),
        runtime_bf16=True,
        device=dev,
    )
    eval_ctx0 = evaluate_model_on_rollout(
        model,
        layer_hidden_states=eval_target.layer_hidden_states,
        layer_route_ids=eval_target.layer_topk_ids,
        layer_route_weights=eval_target.layer_topk_weights,
        layer_topk_ids=eval_target.layer_topk_ids,
        router_weights=router_weights,
        router_biases=router_biases,
        resident_mask=resident_mask,
        embed_states=eval_target.embed_states,
        draft_ctx=None,
        use_model_calibration=True,
        batch_size=max(batch_size, 128),
        runtime_bf16=True,
        device=dev,
    )
    report_md = format_eval_report(eval_ctx1["buckets"], eval_ctx0["buckets"])
    return {
        "history": history,
        "platt_counts": {k: len(v) for k, v in platt_fitted.items()},
        "eval_ctx1": {k: v for k, v in eval_ctx1.items() if k != "_raw"},
        "eval_ctx0": {k: v for k, v in eval_ctx0.items() if k != "_raw"},
        "report_md": report_md,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Stage-2 ShadowRecurDepthAttn Slot-0 (s_ctx) v2 predictor.")
    p.add_argument("--v1-checkpoint", type=str, default=None, help="Path to published v1 model.safetensors.")
    p.add_argument("--knapsack-profile", type=str, default=None, help="Path to knapsack_profile.json.")
    p.add_argument("--router-weights", type=str, default=None, help="Path to frozen backbone router weights.")
    p.add_argument("--train-shards", type=str, nargs="*", default=None, help="Train rollout shard path(s).")
    p.add_argument("--val-shards", type=str, nargs="*", default=None, help="OOD validation rollout shard path(s).")
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for v2 checkpoint and metrics.")
    p.add_argument("--ctx-mode", type=int, choices=(0, 1, 2), default=2, help="Slot-0 context mode (0, 1, or 2).")
    p.add_argument("--ctx-rank", type=int, default=512, help="Slot-0 context MLP rank (multiple of 8).")
    p.add_argument("--embed-rank", type=int, default=None, help="Optional Embed-Reshaper rank upgrade (e.g. 512).")
    p.add_argument("--no-embed-ctx", action="store_true", help="Disable embed_L0..L3 context adapter.")
    p.add_argument("--epochs", type=int, default=6, help="Total training epochs.")
    p.add_argument("--freeze-v1-epochs", type=int, default=2, help="Epochs to freeze v1 weights before joint tuning.")
    p.add_argument("--adapter-only", action="store_true", help="Freeze v1 weights for all epochs.")
    p.add_argument("--unfreeze-embed-all", action="store_true", help="Also train embed_L0..L3 base weights when frozen.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--joint-lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ctx-dropout", type=float, default=0.05)
    p.add_argument("--dma-loss-weight", type=float, default=1.0)
    p.add_argument("--nvme-loss-weight", type=float, default=1.0)
    p.add_argument("--embed-loss-weight", type=float, default=1.0)
    p.add_argument("--early-layer-boost", type=float, default=2.0)
    p.add_argument("--miss-weight", type=float, default=2.0)
    p.add_argument("--calib-frac", type=float, default=0.10)
    p.add_argument("--amp-bf16", action="store_true")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true", help="Run fast self-contained synthetic smoke pipeline.")
    p.add_argument("--smoke-tokens", type=int, default=160)
    p.add_argument("--smoke-layers", type=int, default=10)
    p.add_argument("--smoke-experts", type=int, default=32)
    p.add_argument("--smoke-hidden", type=int, default=64)
    p.add_argument("--smoke-d-model", type=int, default=32)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_smoke:
        L = args.smoke_layers
        E = args.smoke_experts
        H = args.smoke_hidden
        D = args.smoke_d_model
        K = min(4, E // 4)
        cfg = ShadowV2Config(
            num_layers=L,
            num_experts=E,
            hidden_size=H,
            top_k=K,
            d_model=D,
            lora_rank=min(16, D),
            expert_embed_dim=min(16, D),
            k_dma=1,
            k_nvme=4,
            score_mode=2,
            has_ctx=True,
            ctx_mode=args.ctx_mode,
            ctx_rank=min(args.ctx_rank, 64),
            use_h0_null=(args.ctx_mode == 1),
            embed_layers=tuple(i for i in (0, 1, 2, 3) if i < L),
            embed_rank=min(args.embed_rank or 32, 64),
            embed_has_ctx=not args.no_embed_ctx,
        )
        torch.manual_seed(args.seed)
        model = ShadowRecurDepthAttnV2(cfg)
        model.has_knapsack_buffers = True
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("nw") or name.endswith("norm_w") or "gru_n" in name:
                    p.fill_(1.0)
                elif name.endswith("h0_gate") or name.endswith("fc2_w") or name.endswith("fc1_ctx_w"):
                    p.zero_()
                elif p.ndim >= 2:
                    p.normal_(0.0, 0.05)

        train_data, router_w, router_b = make_synthetic_rollout_and_routers(
            num_tokens=args.smoke_tokens,
            num_layers=L,
            num_experts=E,
            hidden_size=H,
            top_k=K,
            score_mode=cfg.score_mode,
            seed=args.seed,
        )
        val_data, _, _ = make_synthetic_rollout_and_routers(
            num_tokens=max(48, args.smoke_tokens // 2),
            num_layers=L,
            num_experts=E,
            hidden_size=H,
            top_k=K,
            score_mode=cfg.score_mode,
            seed=args.seed + 101,
        )
        # Re-score val_data with the same routers so train/val share target router geometry
        with torch.no_grad():
            for l in range(L):
                lg = val_data.layer_hidden_states[:, l, :].float() @ router_w[l].float().T
                val_data.layer_router_logits[:, l, :] = lg  # type: ignore[index]
                sc = router_score_activate(lg, router_b[l], cfg.score_mode)
                vals, idx = torch.topk(sc, k=K, dim=-1)
                val_data.layer_topk_ids[:, l, :] = idx.to(torch.int32)
                val_data.layer_topk_weights[:, l, :] = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        alloc = compute_layer_alloc_slots(model.knapsack_layer_weights, int(L * E * 0.5), E)
        resident_mask = build_residency_mask(model.knapsack_priority_order, alloc)
    else:
        if not args.v1_checkpoint:
            raise ValueError("--v1-checkpoint is required unless --synthetic-smoke is set")
        if not args.train_shards:
            raise ValueError("--train-shards is required unless --synthetic-smoke is set")
        if not args.router_weights:
            raise ValueError("--router-weights is required unless --synthetic-smoke is set")

        model = ShadowRecurDepthAttnV2.from_v1_safetensors(
            args.v1_checkpoint,
            ctx_mode=args.ctx_mode,
            ctx_rank=args.ctx_rank,
            enable_ctx=True,
            enable_embed_ctx=not args.no_embed_ctx,
            embed_rank=args.embed_rank,
            zero_init_ctx_fc2=True,
            use_h0_null=(args.ctx_mode == 1),
            seed=args.seed,
        )
        router_w, router_b = load_router_weights(args.router_weights, model.cfg.num_layers)
        train_data = load_rollout_shards(args.train_shards, score_mode=model.cfg.score_mode)
        val_data = (
            load_rollout_shards(args.val_shards, score_mode=model.cfg.score_mode)
            if args.val_shards
            else None
        )
        kp_path = (
            Path(args.knapsack_profile)
            if args.knapsack_profile
            else Path(args.v1_checkpoint).parent / "knapsack_profile.json"
        )
        if kp_path.exists():
            alloc = load_layer_alloc_slots(kp_path)
        else:
            alloc = compute_layer_alloc_slots(
                model.knapsack_layer_weights,
                int(model.cfg.num_layers * model.cfg.num_experts * 0.5),
                model.cfg.num_experts,
            )
        resident_mask = build_residency_mask(model.knapsack_priority_order, alloc)

    result = train_slot0_v2(
        model,
        train_data,
        router_w,
        router_b,
        resident_mask,
        val_data=val_data,
        epochs=args.epochs,
        freeze_v1_epochs=args.freeze_v1_epochs,
        adapter_only=args.adapter_only,
        unfreeze_embed_all=args.unfreeze_embed_all,
        batch_size=args.batch_size,
        lr=args.lr,
        joint_lr=args.joint_lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ctx_dropout=args.ctx_dropout,
        dma_loss_weight=args.dma_loss_weight,
        nvme_loss_weight=args.nvme_loss_weight,
        embed_loss_weight=args.embed_loss_weight,
        early_layer_boost=args.early_layer_boost,
        miss_weight=args.miss_weight,
        calib_frac=args.calib_frac,
        amp_bf16=args.amp_bf16,
        device=args.device,
        seed=args.seed,
    )

    ckpt_out = out_dir / "model_v2.safetensors"
    model.export_v2_safetensors(ckpt_out, include_knapsack=True, validate=True)

    summary_payload = {
        "checkpoint": str(ckpt_out),
        "ctx_mode": model.cfg.ctx_mode,
        "ctx_rank": model.cfg.ctx_rank,
        "embed_rank": model.cfg.embed_rank,
        "history": result["history"],
        "platt_counts": result["platt_counts"],
        "eval_ctx1": result["eval_ctx1"],
        "eval_ctx0": result["eval_ctx0"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    (out_dir / "eval_report.md").write_text(result["report_md"] + "\n")
    print(result["report_md"])
    print(f"\nExported validated v2 checkpoint to {ckpt_out}")
    return summary_payload


if __name__ == "__main__":
    main()
