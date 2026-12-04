# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Real autoregressive decode trace collector for Stage-2 Slot-0 ShadowRecurDepthAttn training.

Captures exact, bit-accurate target + drafter activations directly from live Flare
CUDA-graph execution (zero modifications to hyperflare_recipes) in the exact shard
format expected by train_slot0_v2.py and metrics_eval.py:

  - token_ids            [N]          int64
  - embed_states         [N, H]       bfloat16   (exact target token embedding emb(tok_t))
  - draft_head_hidden    [N, H]       bfloat16   (exact aligned drafter head_hidden:
                                                  dspark_prev logit_offset=0 for DeepSeek-V4.1,
                                                  dflash2 logit_offset=1 for Qwen3.8)
  - layer_hidden_states  [N, L, H]    bfloat16   (exact pre-MoE normalized hidden state passed
                                                  as `source` to router_projection and
                                                  PreparedTieredRoutedExperts at every layer l)
  - layer_router_logits  [N, L, E]    bf16/fp32  (exact pre-activation raw router logits
                                                  source @ W_r^T BEFORE activation/bias)
  - layer_topk_ids       [N, L, K]    int16      (exact top-K expert IDs selected by model router)
  - layer_topk_weights   [N, L, K]    float32    (exact routing weights passed into MoE/predictor)
  - router_weights.pt                            (extracted directly from checkpoint safetensors)

Supported models:
  - deepseek41: DeepSeek-V4.1-Flash (TP4 across 4x 96 GB SM120 GPUs, DSpark 3-layer drafter)
  - qwen38:     Qwen3.8-Flash-Next  (TP1 on 1x 96 GB SM120 GPU, or 4 parallel TP1 workers via
                                     --shard-index 0..3 --num-shards 4, DFlash2 drafter)

CPU-only utility modes (never touch CUDA):
  - --extract-router-weights-only: extract router_weights.pt directly from safetensors on CPU.
  - --dry-run-cpu: full CPU-only schema, hook-proxy, shard-IO, and train_slot0_v2 parity check.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
from safetensors import safe_open
import torch
from torch import Tensor


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    num_experts: int
    hidden_size: int
    top_k: int
    score_mode: int
    routed_scaling_factor: float
    logit_offset: int
    default_gpus: str
    router_w_templates: tuple[str, ...]
    router_b_templates: tuple[str, ...]
    predictor_hf_repo: str = "local-inference-lab/hyperflare-offload-predictors"
    predictor_hf_rev: str = "1ce9d152dbce94db317fa7314e11530b0d27520d"
    predictor_subdir: str = ""
    draft_hf_repo: str | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek41": ModelSpec(
        name="deepseek41",
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        top_k=6,
        score_mode=2,
        routed_scaling_factor=1.5,
        logit_offset=0,
        default_gpus="0,1,2,3",
        router_w_templates=(
            "layers.{l}.ffn.gate.weight",
            "model.layers.{l}.mlp.gate.weight",
        ),
        router_b_templates=(
            "layers.{l}.ffn.gate.bias",
            "model.layers.{l}.mlp.gate.e_score_correction_bias",
        ),
        predictor_subdir="deepseek41",
        draft_hf_repo=None,
    ),
    "qwen38": ModelSpec(
        name="qwen38",
        num_layers=48,
        num_experts=512,
        hidden_size=2560,
        top_k=10,
        score_mode=0,
        routed_scaling_factor=1.0,
        logit_offset=1,
        default_gpus="0",
        router_w_templates=(
            "model.language_model.layers.{l}.mlp.gate.weight",
            "model.layers.{l}.mlp.gate.weight",
            "layers.{l}.mlp.gate.weight",
        ),
        router_b_templates=(),
        predictor_subdir="qwen38",
        draft_hf_repo="incoai/Qwen3.8-Flash-Next-DFlash2",
    ),
}


def _resolve_weight_map(snapshot: Path) -> dict[str, Path]:
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text())
        wmap = data["weight_map"]
        return {k: snapshot / v for k, v in wmap.items()}
    single = snapshot / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    wmap_out: dict[str, Path] = {}
    for sf in sorted(snapshot.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                wmap_out[k] = sf
    if not wmap_out:
        raise FileNotFoundError(f"no safetensors weights found in {snapshot}")
    return wmap_out


def extract_router_weights(
    snapshot: Path,
    spec: ModelSpec,
    out_path: Path | None = None,
) -> tuple[list[Tensor], list[Tensor | None]]:
    """Extract exact backbone router weights [E, H] (bf16) and optional biases [E] (fp32) on CPU."""
    wmap = _resolve_weight_map(snapshot)
    needed_by_file: dict[Path, list[tuple[str, int, str]]] = {}
    for l in range(spec.num_layers):
        w_key = next((tpl.format(l=l) for tpl in spec.router_w_templates if tpl.format(l=l) in wmap), None)
        if w_key is None:
            raise KeyError(
                f"router weight missing for layer {l} in {snapshot} (tried {spec.router_w_templates})"
            )
        needed_by_file.setdefault(wmap[w_key], []).append(("w", l, w_key))
        if spec.router_b_templates:
            b_key = next((tpl.format(l=l) for tpl in spec.router_b_templates if tpl.format(l=l) in wmap), None)
            if b_key is None:
                raise KeyError(
                    f"router bias missing for layer {l} in {snapshot} (tried {spec.router_b_templates})"
                )
            needed_by_file.setdefault(wmap[b_key], []).append(("b", l, b_key))

    weights: list[Tensor | None] = [None] * spec.num_layers
    biases: list[Tensor | None] = [None] * spec.num_layers

    for sf_path, entries in sorted(needed_by_file.items()):
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for kind, l, key in entries:
                tensor = f.get_tensor(key)
                if kind == "w":
                    if tuple(tensor.shape) != (spec.num_experts, spec.hidden_size):
                        raise ValueError(
                            f"{key} shape {tuple(tensor.shape)} != {(spec.num_experts, spec.hidden_size)}"
                        )
                    w = tensor.to(torch.bfloat16).contiguous()
                    if not bool(torch.isfinite(w.float()).all()):
                        raise ValueError(f"non-finite values in {key}")
                    weights[l] = w
                else:
                    if tuple(tensor.shape) != (spec.num_experts,):
                        raise ValueError(f"{key} shape {tuple(tensor.shape)} != {(spec.num_experts,)}")
                    b = tensor.to(torch.float32).contiguous()
                    if not bool(torch.isfinite(b).all()):
                        raise ValueError(f"non-finite values in {key}")
                    biases[l] = b

    final_weights = [w for w in weights if w is not None]
    if len(final_weights) != spec.num_layers:
        raise RuntimeError(f"extracted {len(final_weights)} router weights, expected {spec.num_layers}")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".pt.tmp")
        payload = {
            "router_weights": final_weights,
            "router_biases": biases if any(b is not None for b in biases) else None,
            "model": spec.name,
            "snapshot": str(snapshot),
            "num_layers": spec.num_layers,
            "num_experts": spec.num_experts,
            "hidden_size": spec.hidden_size,
            "top_k": spec.top_k,
            "score_mode": spec.score_mode,
            "routed_scaling_factor": spec.routed_scaling_factor,
        }
        torch.save(payload, str(tmp))
        os.replace(tmp, out_path)
    return final_weights, biases


def load_prompt_items(
    prompts_path: Path,
    split: str,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
) -> list[tuple[str, int, dict[str, Any]]]:
    """Load prompts for requested split(s) and optionally partition across parallel workers."""
    raw = json.loads(prompts_path.read_text())
    splits = ("train", "val") if split == "both" else (split,)
    items: list[tuple[str, int, dict[str, Any]]] = []
    for sp in splits:
        entries = raw.get(sp, [])
        for idx, entry in enumerate(entries):
            if (idx % num_shards) == shard_index:
                items.append((sp, idx, entry))
    return items


def tokenize_prompt(
    spec: ModelSpec,
    snapshot: Path,
    prompt_text: str,
    *,
    thinking_mode: str = "thinking",
    _cache: dict[str, Any] | None = None,
) -> list[int]:
    """Render and tokenize one user prompt using the model's exact chat encoding."""
    cache = {} if _cache is None else _cache
    if spec.name == "deepseek41":
        tok = cache.get("ds41_tok")
        enc_mod = cache.get("ds41_enc")
        if tok is None or enc_mod is None:
            from tokenizers import Tokenizer

            enc_dir = snapshot / "encoding"
            if str(enc_dir) not in sys.path:
                sys.path.insert(0, str(enc_dir))
            import encoding as ds_encoding

            tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
            cache["ds41_tok"] = tok
            cache["ds41_enc"] = ds_encoding
            enc_mod = ds_encoding
        rendered = enc_mod.encode_messages(
            [{"role": "user", "content": prompt_text}],
            thinking_mode=thinking_mode,
        )
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False).ids]

    if spec.name == "qwen38":
        tok = cache.get("q38_tok")
        if tok is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
            cache["q38_tok"] = tok
        out = tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            enable_thinking=(thinking_mode == "thinking"),
        )
        if hasattr(out, "input_ids"):
            out = out.input_ids
        elif isinstance(out, dict):
            out = out["input_ids"]
        return [int(x) for x in out]

    raise ValueError(f"unsupported model spec: {spec.name}")


# ---------------------------------------------------------------------------
# CUDA-Graph-Safe Persistent Tap Buffers & Transparent Hook Proxies
# ---------------------------------------------------------------------------


class TapBuffers:
    """Fixed-address persistent GPU buffers populated in-place inside captured CUDA graphs."""

    def __init__(
        self,
        spec: ModelSpec,
        max_tokens: int,
        *,
        device: torch.device,
        logits_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.spec = spec
        self.max_tokens = int(max_tokens)
        self.device = device
        self.logits_dtype = logits_dtype

        L, H, E, K = spec.num_layers, spec.hidden_size, spec.num_experts, spec.top_k
        T = self.max_tokens

        self.token_ids = torch.zeros((T,), dtype=torch.int64, device=device)
        self.positions = torch.full((T,), -1, dtype=torch.int64, device=device)
        self.live_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self.step_capacity = torch.zeros((1,), dtype=torch.int32, device=device)
        self.has_draft_ctx = torch.zeros((1,), dtype=torch.int32, device=device)
        self.accepted_drafts = torch.zeros((1,), dtype=torch.int32, device=device)
        self.emitted_count = torch.zeros((1,), dtype=torch.int32, device=device)

        self.embed = torch.zeros((T, H), dtype=torch.bfloat16, device=device)
        self.draft_ctx = torch.zeros((T, H), dtype=torch.bfloat16, device=device)
        self.layer_hidden = torch.zeros((L, T, H), dtype=torch.bfloat16, device=device)
        self.layer_router_logits = torch.zeros((L, T, E), dtype=logits_dtype, device=device)
        self.layer_topk_ids = torch.zeros((L, T, K), dtype=torch.int32, device=device)
        self.layer_topk_weights = torch.zeros((L, T, K), dtype=torch.float32, device=device)

    @property
    def nbytes(self) -> int:
        tensors = (
            self.token_ids,
            self.positions,
            self.live_count,
            self.step_capacity,
            self.has_draft_ctx,
            self.accepted_drafts,
            self.emitted_count,
            self.embed,
            self.draft_ctx,
            self.layer_hidden,
            self.layer_router_logits,
            self.layer_topk_ids,
            self.layer_topk_weights,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)

    def snapshot_cpu(self) -> dict[str, Any]:
        """Read the latest captured verification step back to CPU (layout [T, L, ...])."""
        cap = int(self.step_capacity.item())
        live = int(self.live_count.item())
        n = min(cap, live, self.max_tokens)
        if n <= 0:
            return {"n": 0}
        pos = self.positions[:n].cpu()
        valid = pos >= 0
        if not bool(valid.all()):
            n = int(valid.sum().item())
            if n <= 0:
                return {"n": 0}
            idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
            idx_dev = idx.to(self.device)
            return {
                "n": n,
                "has_draft_ctx": int(self.has_draft_ctx.item()),
                "accepted_drafts": int(self.accepted_drafts[0].item()),
                "emitted_count": int(self.emitted_count[0].item()),
                "token_ids": self.token_ids[:cap].index_select(0, idx_dev).cpu(),
                "positions": pos[idx].to(torch.int32),
                "embed_states": self.embed[:cap].index_select(0, idx_dev).cpu(),
                "draft_head_hidden": self.draft_ctx[:cap].index_select(0, idx_dev).cpu(),
                "layer_hidden_states": (
                    self.layer_hidden[:, :cap, :].index_select(1, idx_dev).transpose(0, 1).contiguous().cpu()
                ),
                "layer_router_logits": (
                    self.layer_router_logits[:, :cap, :].index_select(1, idx_dev).transpose(0, 1).contiguous().cpu()
                ),
                "layer_topk_ids": (
                    self.layer_topk_ids[:, :cap, :]
                    .index_select(1, idx_dev)
                    .transpose(0, 1)
                    .to(torch.int16)
                    .contiguous()
                    .cpu()
                ),
                "layer_topk_weights": (
                    self.layer_topk_weights[:, :cap, :].index_select(1, idx_dev).transpose(0, 1).contiguous().cpu()
                ),
            }
        return {
            "n": n,
            "has_draft_ctx": int(self.has_draft_ctx.item()),
            "accepted_drafts": int(self.accepted_drafts[0].item()),
            "emitted_count": int(self.emitted_count[0].item()),
            "token_ids": self.token_ids[:n].cpu().clone(),
            "positions": pos.to(torch.int32).clone(),
            "embed_states": self.embed[:n].cpu().clone(),
            "draft_head_hidden": self.draft_ctx[:n].cpu().clone(),
            "layer_hidden_states": self.layer_hidden[:, :n, :].transpose(0, 1).contiguous().cpu(),
            "layer_router_logits": self.layer_router_logits[:, :n, :].transpose(0, 1).contiguous().cpu(),
            "layer_topk_ids": self.layer_topk_ids[:, :n, :].transpose(0, 1).to(torch.int16).contiguous().cpu(),
            "layer_topk_weights": self.layer_topk_weights[:, :n, :].transpose(0, 1).contiguous().cpu(),
        }


_ACTIVE_TAP: TapBuffers | None = None


def _set_active_tap(tap: TapBuffers | None) -> TapBuffers | None:
    global _ACTIVE_TAP
    prev = _ACTIVE_TAP
    _ACTIVE_TAP = tap
    return prev


class _TappedEmbedding:
    """Transparent proxy around PreparedEmbedding recording exact target token embeddings."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        emb = self._inner(*args, **kwargs)
        tap = _ACTIVE_TAP
        if tap is not None:
            t = int(emb.shape[0])
            if t <= tap.max_tokens:
                tap.embed[:t].copy_(emb)
        return emb


class _TappedRouterProj:
    """Transparent proxy around Qwen3.8 router_projection recording raw pre-activation logits."""

    def __init__(self, inner: Any, layer_idx: int) -> None:
        self._inner = inner
        self._layer_idx = int(layer_idx)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        logits = self._inner(*args, **kwargs)
        tap = _ACTIVE_TAP
        if tap is not None:
            t = int(logits.shape[0])
            if t <= tap.max_tokens:
                tap.layer_router_logits[self._layer_idx, :t].copy_(
                    logits.to(tap.layer_router_logits.dtype)
                )
        return logits


class _TappedExperts:
    """Transparent proxy around PreparedRoutedExperts recording exact MoE input + routing."""

    def __init__(self, inner: Any, layer_idx: int) -> None:
        self._inner = inner
        self._layer_idx = int(layer_idx)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _record(
        self,
        source: Tensor,
        ids: Tensor,
        weights: Tensor,
        router_logits: Tensor | None = None,
    ) -> None:
        tap = _ACTIVE_TAP
        if tap is None:
            return
        t = int(source.shape[0])
        if t > tap.max_tokens:
            return
        l = self._layer_idx
        tap.layer_hidden[l, :t].copy_(source)
        if router_logits is not None:
            tap.layer_router_logits[l, :t].copy_(router_logits.to(tap.layer_router_logits.dtype))
        tap.layer_topk_ids[l, :t].copy_(ids)
        tap.layer_topk_weights[l, :t].copy_(weights)

    def __call__(
        self,
        source: Tensor,
        ids: Tensor,
        weights: Tensor,
        *args: Any,
        router_logits: Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        self._record(source, ids, weights, router_logits=router_logits)
        return self._inner(source, ids, weights, *args, router_logits=router_logits, **kwargs)

    def stage_rows(
        self,
        source: Tensor,
        ids: Tensor,
        weights: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        self._record(source, ids, weights, router_logits=None)
        return self._inner.stage_rows(source, ids, weights, *args, **kwargs)


class _TappedDecoderProxy:
    """Short-lived proxy around PreparedParallelDraftRound.decoder during verify()."""

    def __init__(
        self,
        inner: Any,
        tap: TapBuffers,
        proposal: Any,
        *,
        batch: int,
        logit_offset: int,
        gather_fn: Callable[..., Tensor | None],
    ) -> None:
        self._inner = inner
        self._tap = tap
        self._proposal = proposal
        self._batch = int(batch)
        self._logit_offset = int(logit_offset)
        self._gather_fn = gather_fn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, metadata: Any, *args: Any, **kwargs: Any) -> Any:
        tap = self._tap
        t = int(metadata.positions.shape[0])
        if t <= tap.max_tokens:
            tap.token_ids[:t].copy_(metadata.token_ids)
            tap.positions[:t].copy_(metadata.positions)
            tap.live_count.copy_(metadata.live_counts[:1])
            tap.step_capacity.fill_(t)
            ctx = self._gather_fn(
                self._proposal.features,
                metadata,
                batch=self._batch,
                logit_offset=self._logit_offset,
            )
            if ctx is not None:
                tap.draft_ctx[:t].copy_(ctx.to(torch.bfloat16))
                tap.has_draft_ctx.fill_(1)
            else:
                tap.draft_ctx[:t].zero_()
                tap.has_draft_ctx.fill_(0)
            prev = _set_active_tap(tap)
            try:
                return self._inner(metadata, *args, **kwargs)
            finally:
                _set_active_tap(prev)
        return self._inner(metadata, *args, **kwargs)


@contextmanager
def install_trace_hooks(spec: ModelSpec, tap: TapBuffers):
    """Install rank-0 CUDA-graph-safe trace hooks into hyperflare_recipes without modifying source."""
    from hyperflare_recipes.components import parallel_draft

    orig_verify = parallel_draft.PreparedParallelDraftRound.verify
    gather_fn = parallel_draft.gather_packed_draft_ctx

    def hooked_verify(self, proposal_valid=None, *, probabilities, proposal, token_limits=None):
        o = self.owner
        rank = int(getattr(getattr(o.weights, "shard", None), "rank", 0))
        if rank == 0 and self.width > 1 and self.batch == 1:
            orig_decoder = self.decoder
            self.decoder = _TappedDecoderProxy(
                orig_decoder,
                tap,
                proposal,
                batch=self.batch,
                logit_offset=o.logit_offset,
                gather_fn=gather_fn,
            )
            try:
                result = orig_verify(
                    self,
                    proposal_valid,
                    probabilities=probabilities,
                    proposal=proposal,
                    token_limits=token_limits,
                )
            finally:
                self.decoder = orig_decoder
            _, acceptance, committed = result
            tap.accepted_drafts[:1].copy_(acceptance.accepted_drafts[:1])
            tap.emitted_count[:1].copy_(committed.emitted_count[:1])
            return result
        return orig_verify(
            self,
            proposal_valid,
            probabilities=probabilities,
            proposal=proposal,
            token_limits=token_limits,
        )

    parallel_draft.PreparedParallelDraftRound.verify = hooked_verify

    if spec.name == "deepseek41":
        from hyperflare_recipes.recipes.deepseek41 import decoder as ds_decoder

        orig_init = ds_decoder.PreparedDecoder.__init__

        def hooked_ds_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            rank = int(getattr(getattr(self.weights, "shard", None), "rank", 0))
            if rank == 0 and getattr(self, "mode", None) in ("verify", "decode"):
                self.embedding = _TappedEmbedding(self.embedding)
                for layer_idx, layer in enumerate(self.layers):
                    if getattr(layer, "experts", None) is not None:
                        layer.experts = _TappedExperts(layer.experts, layer_idx)

        ds_decoder.PreparedDecoder.__init__ = hooked_ds_init
        try:
            yield
        finally:
            ds_decoder.PreparedDecoder.__init__ = orig_init
            parallel_draft.PreparedParallelDraftRound.verify = orig_verify

    elif spec.name == "qwen38":
        from hyperflare_recipes.recipes.qwen38 import decoder as q_decoder

        orig_init = q_decoder.PreparedDecoder.__init__

        def hooked_q_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            rank = int(getattr(getattr(self.weights, "shard", None), "rank", 0))
            if rank == 0 and bool(getattr(self, "verification", False)):
                self.embedding = _TappedEmbedding(self.embedding)
                for layer_idx, layer_tuple in enumerate(self.layers):
                    moe = layer_tuple[3]
                    if moe is not None:
                        moe.router_projection = _TappedRouterProj(moe.router_projection, layer_idx)
                        moe.experts = _TappedExperts(moe.experts, layer_idx)

        q_decoder.PreparedDecoder.__init__ = hooked_q_init
        try:
            yield
        finally:
            q_decoder.PreparedDecoder.__init__ = orig_init
            parallel_draft.PreparedParallelDraftRound.verify = orig_verify
    else:
        try:
            yield
        finally:
            parallel_draft.PreparedParallelDraftRound.verify = orig_verify


# ---------------------------------------------------------------------------
# Mathematical Parity Verification & Shard Writer
# ---------------------------------------------------------------------------


def verify_captured_block_parity(
    snap: dict[str, Any],
    spec: ModelSpec,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None],
) -> dict[str, float]:
    """Verify tapped layer_hidden_states, layer_router_logits, topk_ids, and draft_head_hidden."""
    from shadow_v2_model import router_score_activate

    n = int(snap["n"])
    if n <= 0:
        raise RuntimeError("verify_captured_block_parity called on empty snapshot")
    if int(snap["has_draft_ctx"]) != 1:
        raise RuntimeError("captured speculative step did not receive draft_head_hidden (has_draft_ctx=0)")

    h = snap["layer_hidden_states"]  # [n, L, H]
    lg = snap["layer_router_logits"]  # [n, L, E]
    ids = snap["layer_topk_ids"].long()  # [n, L, K]
    wts = snap["layer_topk_weights"].float()  # [n, L, K]
    emb = snap["embed_states"].float()  # [n, H]
    ctx = snap["draft_head_hidden"].float()  # [n, H]

    if not bool(torch.isfinite(emb).all()) or float(emb.norm()) == 0.0:
        raise RuntimeError("embed_states is non-finite or identically zero")
    if not bool(torch.isfinite(ctx).all()) or float(ctx.norm()) == 0.0:
        raise RuntimeError("draft_head_hidden is non-finite or identically zero")

    max_logit_err = 0.0
    min_cos = 1.0
    topk_matches = 0
    topk_total = 0

    check_layers = sorted({0, 1, 2, 3, 4, spec.num_layers // 2, spec.num_layers - 1})
    for l in check_layers:
        recomp = h[:, l, :].float() @ router_weights[l].float().T
        tapped = lg[:, l, :].float()
        diff = float((recomp - tapped).abs().max().item())
        cos = float(
            torch.nn.functional.cosine_similarity(recomp.reshape(-1), tapped.reshape(-1), dim=0).item()
        )
        max_logit_err = max(max_logit_err, diff)
        min_cos = min(min_cos, cos)

        scores = router_score_activate(recomp, router_biases[l], spec.score_mode)
        ref_ids = torch.topk(scores, k=spec.top_k, dim=-1).indices
        for row in range(n):
            ref_set = set(ref_ids[row].tolist())
            tap_set = set(ids[row, l].tolist())
            topk_matches += len(ref_set & tap_set)
            topk_total += spec.top_k

    wt_sum_mean = float(wts.sum(dim=-1).mean().item())
    topk_overlap = float(topk_matches) / float(max(topk_total, 1))

    # Check draft_head_hidden alignment signature for dspark_prev (logit_offset=0):
    # col 0 -> head_hidden[:, 0] and col 1 -> head_hidden[:, 0] must match exactly.
    col0_col1_diff = float((ctx[0] - ctx[1]).abs().max().item()) if n >= 2 else 0.0
    col1_col2_diff = float((ctx[1] - ctx[2]).abs().max().item()) if n >= 3 else 0.0

    if min_cos < 0.995:
        raise RuntimeError(
            f"router logit parity check FAILED: min_cos={min_cos:.6f}, max_logit_err={max_logit_err:.4f}. "
            "Check layer_hidden_states tap point vs router_projection input!"
        )
    if topk_overlap < 0.95:
        raise RuntimeError(
            f"router top-K overlap check FAILED: overlap={topk_overlap:.4f} (< 0.95). "
            "Check score_mode and router_biases!"
        )
    if spec.logit_offset == 0 and n >= 2 and col0_col1_diff > 1e-4:
        raise RuntimeError(
            f"dspark_prev alignment check FAILED: col0 vs col1 max diff = {col0_col1_diff:.5f} (expected 0.0)"
        )

    return {
        "max_logit_err": max_logit_err,
        "min_logit_cos": min_cos,
        "topk_overlap": topk_overlap,
        "route_weight_sum_mean": wt_sum_mean,
        "col0_col1_ctx_diff": col0_col1_diff,
        "col1_col2_ctx_diff": col1_col2_diff,
    }


class ShardWriter:
    """Accumulate tapped tokens on CPU and flush atomic .pt shards aligned to train_slot0_v2.py."""

    def __init__(
        self,
        out_dir: Path,
        split: str,
        *,
        shard_tokens: int,
        worker_tag: str = "w0",
        block_align: int = 4,
    ) -> None:
        self.out_dir = out_dir / split
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.block_align = max(1, int(block_align))
        # Ensure shard_tokens is an exact multiple of block_align (e.g. W=4)
        aligned = max(self.block_align, (int(shard_tokens) // self.block_align) * self.block_align)
        self.shard_tokens = aligned
        self.worker_tag = worker_tag
        self._buf: dict[str, list[Tensor]] = {}
        self._buffered = 0
        self.total_tokens = 0
        self.shard_paths: list[Path] = []

    def append(
        self,
        *,
        token_ids: Tensor,
        embed_states: Tensor,
        draft_head_hidden: Tensor,
        layer_hidden_states: Tensor,
        layer_router_logits: Tensor,
        layer_topk_ids: Tensor,
        layer_topk_weights: Tensor,
        positions: Tensor,
        block_col: Tensor,
        is_accepted: Tensor,
        prompt_ids: Tensor,
    ) -> None:
        n = int(token_ids.shape[0])
        if n <= 0:
            return
        items = {
            "token_ids": token_ids.to(torch.int64).contiguous(),
            "embed_states": embed_states.to(torch.bfloat16).contiguous(),
            "draft_head_hidden": draft_head_hidden.to(torch.bfloat16).contiguous(),
            "layer_hidden_states": layer_hidden_states.to(torch.bfloat16).contiguous(),
            "layer_router_logits": layer_router_logits.contiguous(),
            "layer_topk_ids": layer_topk_ids.to(torch.int16).contiguous(),
            "layer_topk_weights": layer_topk_weights.to(torch.float32).contiguous(),
            "positions": positions.to(torch.int32).contiguous(),
            "block_col": block_col.to(torch.int8).contiguous(),
            "is_accepted": is_accepted.to(torch.bool).contiguous(),
            "prompt_ids": prompt_ids.to(torch.int32).contiguous(),
        }
        for k, v in items.items():
            self._buf.setdefault(k, []).append(v)
        self._buffered += n
        self.total_tokens += n
        if self._buffered >= self.shard_tokens:
            self.flush()

    def flush(self) -> Path | None:
        if self._buffered <= 0:
            return None
        payload = {k: torch.cat(vs, dim=0).contiguous() for k, vs in self._buf.items()}
        self._buf.clear()
        n = int(payload["token_ids"].shape[0])
        self._buffered = 0

        shard_idx = len(self.shard_paths)
        path = self.out_dir / f"{self.split}_{self.worker_tag}_shard_{shard_idx:03d}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, path)
        self.shard_paths.append(path)
        size_mb = path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[shard] wrote {path} (N={n}, {size_mb:.1f} MiB, split_total={self.total_tokens})",
            flush=True,
        )
        return path


def _select_record_rows(
    snap: dict[str, Any],
    *,
    width: int,
    record_mode: str,
    prompt_idx: int,
) -> dict[str, Tensor] | None:
    n = int(snap["n"])
    if n <= 0:
        return None
    acc = int(snap["accepted_drafts"])
    if record_mode == "block":
        # Require full contiguous W-token verification blocks so metrics_eval.py W=4 windows align 1-to-1.
        if n != width:
            return None
        keep = n
    elif record_mode == "accepted":
        keep = max(1, min(n, acc + 1))
    else:
        raise ValueError(f"unsupported record_mode: {record_mode}")

    cols = torch.arange(keep, dtype=torch.int8)
    is_acc = cols <= acc
    return {
        "token_ids": snap["token_ids"][:keep],
        "embed_states": snap["embed_states"][:keep],
        "draft_head_hidden": snap["draft_head_hidden"][:keep],
        "layer_hidden_states": snap["layer_hidden_states"][:keep],
        "layer_router_logits": snap["layer_router_logits"][:keep],
        "layer_topk_ids": snap["layer_topk_ids"][:keep],
        "layer_topk_weights": snap["layer_topk_weights"][:keep],
        "positions": snap["positions"][:keep],
        "block_col": cols,
        "is_accepted": is_acc,
        "prompt_ids": torch.full((keep,), int(prompt_idx), dtype=torch.int32),
    }


# ---------------------------------------------------------------------------
# Direct / Native Scheduler Rollout Loop (Shared Between DeepSeek-V4.1 & Qwen3.8)
# ---------------------------------------------------------------------------


def _find_fixed_spec_shape(layout: Any, target_width: int) -> tuple[Any, str] | None:
    """Locate the batch=1 speculative graph matching target_width (packed or dense)."""
    # Exact packed graph: ("speculative", 1, W, W, W-1)
    packed_key = ("speculative", 1, target_width, target_width, target_width - 1)
    if packed_key in layout.graphs:
        return packed_key, layout.graphs[packed_key]
    # Exact dense graph: ("speculative", 1, W, 0, None) or ("speculative", 1, W, 0, W-1)
    for key, name in layout.graphs.items():
        if key[0] == "speculative" and key[1] == 1 and key[2] == target_width:
            if len(key) >= 4 and key[3] in (0, target_width):
                return key, name
    return None


def _plan_next_step(
    scheduler: Any,
    request: Any,
    fixed_spec: tuple[Any, str] | None,
    target_width: int,
) -> Any:
    """Force deterministic W-wide speculative verification during decode while remaining >= W."""
    from ignition.direct.scheduler import Lane, Step

    if request.phase == "decode" and fixed_spec is not None:
        rem = min(
            scheduler.layout.context - request.consumed,
            request.max_new_tokens - len(request.generated),
        )
        if rem >= target_width:
            key, graph_name = fixed_spec
            packed_tokens = int(key[3]) if len(key) >= 4 else 0
            draft_tokens = key[4] if len(key) >= 5 else None
            step = Step(
                "speculative",
                graph_name,
                1,
                target_width,
                (Lane(request, request.consumed, target_width),),
                0,
                packed_tokens=packed_tokens,
                draft_tokens=draft_tokens,
            )
            return scheduler._commit(step)
    return scheduler.plan()


def _run_prompt_rollout(
    *,
    prompt_tokens: list[int],
    prompt_idx: int,
    max_new_tokens: int,
    width: int,
    record_mode: str,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    ignore_eos: bool,
    scheduler: Any,
    fixed_spec: tuple[Any, str] | None,
    run_step_fn: Callable[[Any, Any], tuple[np.ndarray, int, Any]],
    tap: TapBuffers,
    writer: ShardWriter,
    max_split_tokens: int | None,
    spec: ModelSpec,
    router_weights: Sequence[Tensor],
    router_biases: Sequence[Tensor | None],
    verified_flag: list[bool],
    parity_out: dict[str, float],
) -> dict[str, Any]:
    """Run one full autoregressive prompt rollout and stream captured blocks into ShardWriter."""
    from ignition.direct.scheduler import Request, SamplingParameters

    # Add small tail cushion in block mode so we get clean full W-token blocks up to max_new_tokens.
    effective_budget = max_new_tokens + (width if record_mode == "block" else 0)
    req_id = prompt_idx + 1
    sampling = SamplingParameters(
        seed=int(seed),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
    )
    request = Request(
        req_id,
        prompt_tokens,
        effective_budget,
        sampling,
        ignore_eos=bool(ignore_eos),
    )
    scheduler.advance_to(time.monotonic_ns())
    scheduler.submit(request)

    spec_rounds = 0
    total_offered = 0
    total_accepted = 0
    recorded_tokens = 0
    t0 = time.monotonic()

    while not request.done:
        scheduler.advance_to(time.monotonic_ns())
        step = _plan_next_step(scheduler, request, fixed_spec, width)
        if step is None:
            raise RuntimeError(f"scheduler returned None before request {req_id} finished")
        uploads = scheduler.pack(step)
        records, graph_ns, confidence = run_step_fn(step, uploads)
        scheduler.advance_to(time.monotonic_ns())
        scheduler.complete(step, records, graph_ns, confidence=confidence)

        if request.error is not None:
            raise RuntimeError(f"device error {request.error} during prompt {prompt_idx}")

        if step.kind == "speculative" and step.width > 1:
            torch.cuda.synchronize(tap.device)
            snap = tap.snapshot_cpu()
            rec_row = records[request.slot]
            offered = int(rec_row[9])
            accepted = int(rec_row[10])
            spec_rounds += 1
            total_offered += offered
            total_accepted += accepted

            if snap["n"] > 0 and not verified_flag[0]:
                stats = verify_captured_block_parity(snap, spec, router_weights, router_biases)
                parity_out.update(stats)
                verified_flag[0] = True
                print(
                    "[verify] FIRST-BLOCK PARITY OK: "
                    f"min_logit_cos={stats['min_logit_cos']:.6f}, "
                    f"max_logit_err={stats['max_logit_err']:.4f}, "
                    f"topk_overlap={stats['topk_overlap']:.4f}, "
                    f"wt_sum={stats['route_weight_sum_mean']:.4f}, "
                    f"ctx_diff(0,1)={stats['col0_col1_ctx_diff']:.5f}, "
                    f"ctx_diff(1,2)={stats['col1_col2_ctx_diff']:.5f}",
                    flush=True,
                )

            rows = _select_record_rows(snap, width=width, record_mode=record_mode, prompt_idx=prompt_idx)
            if rows is not None:
                if max_split_tokens is not None:
                    rem_cap = max_split_tokens - writer.total_tokens
                    if record_mode == "block":
                        rem_cap = (rem_cap // width) * width
                    if rem_cap <= 0:
                        break
                    take = min(int(rows["token_ids"].shape[0]), rem_cap)
                    if take <= 0:
                        break
                    if take < int(rows["token_ids"].shape[0]):
                        rows = {k: v[:take] for k, v in rows.items()}
                writer.append(**rows)
                recorded_tokens += int(rows["token_ids"].shape[0])

            if len(request.generated) >= max_new_tokens:
                # Drain cleanly without letting the request sit active in the scheduler.
                scheduler._retire(request)
                break
            if max_split_tokens is not None and writer.total_tokens >= max_split_tokens:
                scheduler._retire(request)
                break

    elapsed = max(time.monotonic() - t0, 1e-6)
    return {
        "prompt_idx": prompt_idx,
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": len(request.generated),
        "recorded_tokens": recorded_tokens,
        "spec_rounds": spec_rounds,
        "mean_accept_len": (float(total_accepted) / float(spec_rounds) + 1.0) if spec_rounds > 0 else 0.0,
        "accept_rate": (float(total_accepted) / float(max(total_offered, 1))) if total_offered > 0 else 0.0,
        "elapsed_sec": elapsed,
        "gen_tok_s": float(len(request.generated)) / elapsed,
        "rec_tok_s": float(recorded_tokens) / elapsed,
    }


_SAMPLING_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)


def _get_manifest_buffer_names(model: Any) -> set[str]:
    if hasattr(model, "manifest"):
        manifest = model.manifest()
        if isinstance(manifest, dict) and "buffers" in manifest:
            return {b["name"] for b in manifest["buffers"]}
    if hasattr(model, "buffers") and isinstance(model.buffers, dict):
        return set(model.buffers.keys())
    return set()


def _ensure_logprob_uploads(
    step: Any,
    uploads: Sequence[tuple[str, int, bytes]],
    manifest_buffers: set[str],
    capacity: int,
) -> list[tuple[str, int, bytes]]:
    out = list(uploads)
    if getattr(step, "kind", None) in _SAMPLING_KINDS:
        present = {u[0] for u in out}
        for lp_buf in ("logprob_requested", "logprob_token_id_counts"):
            if lp_buf in manifest_buffers and lp_buf not in present:
                out.append((lp_buf, 0, bytes(capacity * 4)))
                present.add(lp_buf)
    return out


def _collect_deepseek41(
    args: argparse.Namespace,
    spec: ModelSpec,
    snapshot: Path,
    prompt_items: list[tuple[str, int, dict[str, Any]]],
    router_weights: list[Tensor],
    router_biases: list[Tensor | None],
) -> dict[str, Any]:
    from ignition.cli.config import Configuration
    from ignition.cli.environment import apply as apply_gpu_env

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_list) not in (3, 4, 6):
        raise ValueError(f"deepseek41 resident collection requires 3, 4, or 6 GPUs, got {gpu_list}")
    apply_gpu_env(Configuration.load(None), [SimpleNamespace(uuid=str(g), index=int(g)) for g in gpu_list])

    from ignition.direct.scheduler import Layout, Scheduler
    from ignition.parameters import SpeculationParameters, VisionParameters
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.rank_group import prepare_group
    from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig, prepare_rank
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE

    world = len(gpu_list)
    torch.cuda.set_device(0)
    dev0 = torch.device("cuda:0")
    logits_dtype = torch.float32 if args.logits_dtype == "fp32" else torch.bfloat16
    tap = TapBuffers(spec, max_tokens=args.width, device=dev0, logits_dtype=logits_dtype)
    print(f"[deepseek41] allocated rank-0 tap buffers: {tap.nbytes / (1024 * 1024):.2f} MiB on cuda:0", flush=True)

    # Pre-tokenize all prompts on CPU before starting multi-rank processes.
    tok_cache: dict[str, Any] = {}
    encoded_items = [
        (sp, idx, entry, tokenize_prompt(spec, snapshot, entry["prompt"], thinking_mode=args.thinking_mode, _cache=tok_cache))
        for sp, idx, entry in prompt_items
    ]

    configuration = Configuration.load(None)
    params = DeepSeek41Parameters(
        max_concurrency=4,
        prefill_chunk=args.prefill_chunk,
        compiled_forwards=False,
        vision=VisionParameters(image_concurrency=1, language_model_only=False),
        speculation=SpeculationParameters(
            draft_tokens=args.width - 1,
            max_draft_tokens=7,
            token_capacity=max(16, args.width),
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=16,
            mtp_only=True,
        ),
    )
    config = PreparationConfig(
        parameters=params,
        context=args.context,
        devices=tuple(range(world)),
        kernel_cache=configuration.directory("kernel_cache"),
        snapshot_budget_bytes=2 * RECIPE.ranks[world].state_row_bytes,
        headroom_bytes=1 << 30,
        retain_graphs=False,
    )

    storage = CoreStorage(world=world)
    with install_trace_hooks(spec, tap), storage:
        group = prepare_group(
            snapshot,
            config,
            prepare_rank,
            core_storage=storage,
            progress=lambda msg: print(f"[prep] {msg}", flush=True),
        )

    out_dir = Path(args.out_dir)
    writers: dict[str, ShardWriter] = {}
    prompt_stats: list[dict[str, Any]] = []
    verified_flag = [False]
    parity_stats: dict[str, float] = {}

    with group:
        model = group.model
        layout = Layout.of(model)
        fixed_spec = _find_fixed_spec_shape(layout, args.width)
        print(f"[deepseek41] fixed W={args.width} speculative graph: {fixed_spec}", flush=True)
        manifest = model.manifest()
        indices = {g["name"]: i for i, g in enumerate(manifest["graphs"])}
        manifest_buffers = _get_manifest_buffer_names(model)
        executor = group.start_executor()
        scheduler = Scheduler(layout, prefix_cache=False)

        def run_step(step, uploads):
            uploads = _ensure_logprob_uploads(step, uploads, manifest_buffers, layout.capacity)
            fence = executor.submit(indices[step.graph], uploads)
            if fence is None:
                raise RuntimeError(f"executor refused step {step.graph}")
            while (res := executor.poll()) is None:
                time.sleep(0.00001)
            if res.fence != fence:
                raise RuntimeError(f"fence mismatch: got {res.fence}, expected {fence}")
            ranks_ns = [v for v in res.gpu_ns if v is not None]
            gpu_ns = max(ranks_ns) if ranks_ns else 0
            records = np.asarray(res.records)
            confidence = None
            if step.graph in layout.confidence_widths:
                if hasattr(model, "proposal_confidence") and model.proposal_confidence is not None:
                    confidence = model.proposal_confidence[step.frame].tolist()
                elif "proposal_confidence" in model.buffers:
                    confidence = model.buffers["proposal_confidence"][step.frame].cpu().tolist()
            return records, gpu_ns, confidence

        for sp, idx, entry, toks in encoded_items:
            max_cap = args.max_train_tokens if sp == "train" else args.max_val_tokens
            if sp not in writers:
                writers[sp] = ShardWriter(
                    out_dir,
                    sp,
                    shard_tokens=args.shard_tokens,
                    worker_tag=f"tp{world}_s{args.shard_index}",
                    block_align=args.width if args.record_mode == "block" else 1,
                )
            writer = writers[sp]
            if max_cap is not None and writer.total_tokens >= max_cap:
                continue
            st = _run_prompt_rollout(
                prompt_tokens=toks,
                prompt_idx=idx,
                max_new_tokens=args.max_new_tokens,
                width=args.width,
                record_mode=args.record_mode,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed + idx * 17,
                ignore_eos=args.ignore_eos,
                scheduler=scheduler,
                fixed_spec=fixed_spec,
                run_step_fn=run_step,
                tap=tap,
                writer=writer,
                max_split_tokens=max_cap,
                spec=spec,
                router_weights=router_weights,
                router_biases=router_biases,
                verified_flag=verified_flag,
                parity_out=parity_stats,
            )
            st["split"] = sp
            st["id"] = entry["id"]
            st["domain"] = entry["domain"]
            prompt_stats.append(st)
            print(
                f"[{sp}:{entry['id']}] gen={st['generated_tokens']} rec={st['recorded_tokens']} "
                f"accept={st['mean_accept_len']:.2f} ({st['gen_tok_s']:.1f} gen tok/s, {st['rec_tok_s']:.1f} rec tok/s) "
                f"split_total={writer.total_tokens}",
                flush=True,
            )

        for writer in writers.values():
            writer.flush()

    return {
        "parity": parity_stats,
        "splits": {sp: {"tokens": w.total_tokens, "shards": [str(p) for p in w.shard_paths]} for sp, w in writers.items()},
        "prompts": prompt_stats,
    }


def _collect_qwen38(
    args: argparse.Namespace,
    spec: ModelSpec,
    snapshot: Path,
    prompt_items: list[tuple[str, int, dict[str, Any]]],
    router_weights: list[Tensor],
    router_biases: list[Tensor | None],
) -> dict[str, Any]:
    from ignition.cli.config import Configuration
    from ignition.cli.environment import apply as apply_gpu_env

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_list) != 1:
        raise ValueError(
            f"qwen38 collector runs TP1 per process (launch 4 parallel workers with --shard-index 0..3 --num-shards 4); got --gpus={args.gpus}"
        )
    apply_gpu_env(Configuration.load(None), [SimpleNamespace(uuid=str(gpu_list[0]), index=int(gpu_list[0]))])

    from ignition.direct.executor import RankSteps
    from ignition.direct.scheduler import Layout, Scheduler
    from ignition.parameters import SpeculationParameters, VisionParameters
    from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, prepare_model
    from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters

    torch.cuda.set_device(0)
    dev0 = torch.device("cuda:0")
    logits_dtype = torch.float32 if args.logits_dtype == "fp32" else torch.bfloat16
    tap = TapBuffers(spec, max_tokens=args.width, device=dev0, logits_dtype=logits_dtype)
    print(
        f"[qwen38 gpu={gpu_list[0]} shard={args.shard_index}/{args.num_shards}] "
        f"allocated tap buffers: {tap.nbytes / (1024 * 1024):.2f} MiB",
        flush=True,
    )

    draft_arg = args.draft_checkpoint or os.environ.get("FLARE_DRAFT_CHECKPOINT_PATH")
    if not draft_arg:
        raise ValueError(
            "--draft-checkpoint is required for qwen38 (or set FLARE_DRAFT_CHECKPOINT_PATH; "
            f"e.g. a local snapshot of {spec.draft_hf_repo})"
        )
    draft_snapshot = Path(draft_arg)
    if not draft_snapshot.is_dir():
        raise FileNotFoundError(f"Qwen3.8 DFlash2 draft checkpoint directory not found: {draft_snapshot}")

    tok_cache: dict[str, Any] = {}
    encoded_items = [
        (sp, idx, entry, tokenize_prompt(spec, snapshot, entry["prompt"], thinking_mode=args.thinking_mode, _cache=tok_cache))
        for sp, idx, entry in prompt_items
    ]

    configuration = Configuration.load(None)
    params = Qwen38Parameters(
        max_concurrency=1,
        prefill_chunk=args.prefill_chunk,
        compiled_forwards=False,
        vision=VisionParameters(image_concurrency=1, language_model_only=False),
        speculation=SpeculationParameters(
            method="dflash2",
            draft_tokens=args.width - 1,
            max_draft_tokens=7,
            token_capacity=max(16, args.width),
            adaptive=False,
            graph_budget=8,
            mtp_only=True,
        ),
    )
    config = PreparationConfig(
        parameters=params,
        context=args.context,
        device=0,
        draft_snapshot=draft_snapshot,
        kernel_cache=configuration.directory("kernel_cache"),
        retain_graphs=False,
    )

    out_dir = Path(args.out_dir)
    writers: dict[str, ShardWriter] = {}
    prompt_stats: list[dict[str, Any]] = []
    verified_flag = [False]
    parity_stats: dict[str, float] = {}

    with install_trace_hooks(spec, tap), prepare_model(
        snapshot,
        config,
        compile_decoder=False,
        progress=lambda msg: print(f"[prep] {msg}", flush=True),
    ) as model:
        layout = Layout.of(model)
        fixed_spec = _find_fixed_spec_shape(layout, args.width)
        print(f"[qwen38] fixed W={args.width} speculative graph: {fixed_spec}", flush=True)
        manifest_buffers = _get_manifest_buffer_names(model)
        steps = RankSteps(model, (), eager=False)
        scheduler = Scheduler(layout, prefix_cache=False)

        def run_step(step, uploads):
            uploads = _ensure_logprob_uploads(step, uploads, manifest_buffers, layout.capacity)
            graph_ns = steps.run(
                {
                    "graph": step.graph,
                    "uploads": uploads,
                    "frame": step.frame,
                    "sequence": step.sequence,
                }
            )
            records = steps.records(step.frame)
            confidence = steps.confidence(step.graph, step.frame)
            return records, graph_ns, confidence

        try:
            for sp, idx, entry, toks in encoded_items:
                max_cap = args.max_train_tokens if sp == "train" else args.max_val_tokens
                if sp not in writers:
                    writers[sp] = ShardWriter(
                        out_dir,
                        sp,
                        shard_tokens=args.shard_tokens,
                        worker_tag=f"gpu{gpu_list[0]}_s{args.shard_index}",
                        block_align=args.width if args.record_mode == "block" else 1,
                    )
                writer = writers[sp]
                if max_cap is not None and writer.total_tokens >= max_cap:
                    continue
                st = _run_prompt_rollout(
                    prompt_tokens=toks,
                    prompt_idx=idx,
                    max_new_tokens=args.max_new_tokens,
                    width=args.width,
                    record_mode=args.record_mode,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=args.seed + idx * 17,
                    ignore_eos=args.ignore_eos,
                    scheduler=scheduler,
                    fixed_spec=fixed_spec,
                    run_step_fn=run_step,
                    tap=tap,
                    writer=writer,
                    max_split_tokens=max_cap,
                    spec=spec,
                    router_weights=router_weights,
                    router_biases=router_biases,
                    verified_flag=verified_flag,
                    parity_out=parity_stats,
                )
                st["split"] = sp
                st["id"] = entry["id"]
                st["domain"] = entry["domain"]
                prompt_stats.append(st)
                print(
                    f"[{sp}:{entry['id']}] gen={st['generated_tokens']} rec={st['recorded_tokens']} "
                    f"accept={st['mean_accept_len']:.2f} ({st['gen_tok_s']:.1f} gen tok/s, {st['rec_tok_s']:.1f} rec tok/s) "
                    f"split_total={writer.total_tokens}",
                    flush=True,
                )
        finally:
            steps.stop()

        for writer in writers.values():
            writer.flush()

    return {
        "parity": parity_stats,
        "splits": {sp: {"tokens": w.total_tokens, "shards": [str(p) for p in w.shard_paths]} for sp, w in writers.items()},
        "prompts": prompt_stats,
    }


# ---------------------------------------------------------------------------
# Strict CPU-Only End-to-End Dry Run (Zero CUDA!)
# ---------------------------------------------------------------------------


def run_cpu_dry_run(args: argparse.Namespace, spec: ModelSpec, snapshot: Path) -> dict[str, Any]:
    """Verify prompt loading, real router weight extraction, tap proxies, shard schema, and train_slot0_v2."""
    from shadow_v2_model import ShadowRecurDepthAttnV2, ShadowV2Config, router_score_activate
    from train_slot0_v2 import load_rollout_shards, load_router_weights, train_slot0_v2
    from metrics_eval import build_residency_mask, compute_layer_alloc_slots

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rw_path = out_dir / "router_weights.pt"

    print(f"[dry-run-cpu] model={spec.name} snapshot={snapshot}", flush=True)
    # 1. Verify prompts + domain disjointness + tokenization
    items = load_prompt_items(Path(args.prompts), "both")
    tr_doms = {e["domain"] for sp, _, e in items if sp == "train"}
    va_doms = {e["domain"] for sp, _, e in items if sp == "val"}
    assert tr_doms and va_doms and not (tr_doms & va_doms), "train/val domains must be non-empty and disjoint"
    tok_cache: dict[str, Any] = {}
    sample_tr = tokenize_prompt(spec, snapshot, items[0][2]["prompt"], thinking_mode=args.thinking_mode, _cache=tok_cache)
    sample_va = tokenize_prompt(spec, snapshot, items[-1][2]["prompt"], thinking_mode=args.thinking_mode, _cache=tok_cache)
    print(f"[dry-run-cpu] prompts OK: total={len(items)} sample_toks=({len(sample_tr)}, {len(sample_va)})", flush=True)

    # 2. Extract REAL router weights directly from the actual model safetensors on CPU!
    t0 = time.monotonic()
    rw, rb = extract_router_weights(snapshot, spec, rw_path)
    rw_loaded, rb_loaded = load_router_weights(rw_path, spec.num_layers)
    assert len(rw_loaded) == spec.num_layers
    for l in range(spec.num_layers):
        assert torch.equal(rw[l], rw_loaded[l])
        if rb[l] is not None:
            assert rb_loaded[l] is not None and torch.equal(rb[l], rb_loaded[l])
    print(
        f"[dry-run-cpu] extracted & verified REAL router_weights.pt in {time.monotonic() - t0:.2f}s "
        f"(L={spec.num_layers}, E={spec.num_experts}, H={spec.hidden_size}, bias={rb[0] is not None})",
        flush=True,
    )

    # 3. Exercise TapBuffers + _TappedEmbedding + _TappedExperts + _TappedRouterProj + parity check on CPU!
    W = int(args.width)
    logits_dtype = torch.float32 if args.logits_dtype == "fp32" else torch.bfloat16
    tap = TapBuffers(spec, max_tokens=W, device=torch.device("cpu"), logits_dtype=logits_dtype)
    gen = torch.Generator().manual_seed(args.seed)

    def _simulate_split(split_name: str, n_blocks: int) -> ShardWriter:
        writer = ShardWriter(
            out_dir,
            split_name,
            shard_tokens=max(W * 4, args.shard_tokens),
            worker_tag="drycpu",
            block_align=W,
        )
        for blk in range(n_blocks):
            raw_hh = torch.randn((1, max(W, 5), spec.hidden_size), generator=gen, dtype=torch.bfloat16)
            cols = torch.arange(W, dtype=torch.int64)
            src_col = (cols - 1 + spec.logit_offset).clamp(0, raw_hh.shape[1] - 1)
            aligned_ctx = raw_hh[0, src_col].contiguous()

            emb_fn = _TappedEmbedding(lambda x: x)
            tap.token_ids[:W].copy_(torch.randint(10, 1000, (W,), generator=gen, dtype=torch.int64))
            tap.positions[:W].copy_(torch.arange(blk * W, (blk + 1) * W, dtype=torch.int64))
            tap.live_count.fill_(W)
            tap.step_capacity.fill_(W)
            tap.draft_ctx[:W].copy_(aligned_ctx)
            tap.has_draft_ctx.fill_(1)
            tap.accepted_drafts.fill_(min(W - 1, 2))
            tap.emitted_count.fill_(min(W, 3))

            prev = _set_active_tap(tap)
            try:
                emb_t = torch.randn((W, spec.hidden_size), generator=gen, dtype=torch.bfloat16)
                _ = emb_fn(emb_t)
                for l in range(spec.num_layers):
                    h_l = (0.8 * emb_t.float() + 0.2 * aligned_ctx.float() + 0.1 * torch.randn((W, spec.hidden_size), generator=gen)).to(torch.bfloat16)
                    lg_l = h_l.float() @ rw[l].float().T
                    sc_l = router_score_activate(lg_l, rb[l], spec.score_mode)
                    top_vals, top_ids = torch.topk(sc_l, k=spec.top_k, dim=-1)
                    if spec.score_mode == 0:
                        top_wts = torch.softmax(top_vals, dim=-1)
                    else:
                        top_wts = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)) * spec.routed_scaling_factor
                    if spec.name == "qwen38":
                        rp = _TappedRouterProj(lambda _x, _lg=lg_l: _lg.to(torch.bfloat16), l)
                        _ = rp(h_l)
                        exp_proxy = _TappedExperts(lambda *a, **kw: None, l)
                        exp_proxy(h_l, top_ids.to(torch.int32), top_wts)
                    else:
                        exp_proxy = _TappedExperts(lambda *a, **kw: None, l)
                        exp_proxy(h_l, top_ids.to(torch.int32), top_wts, router_logits=lg_l)
            finally:
                _set_active_tap(prev)

            snap = tap.snapshot_cpu()
            if blk == 0:
                p_stats = verify_captured_block_parity(snap, spec, rw, rb)
                print(f"[dry-run-cpu] {split_name} parity check OK: {p_stats}", flush=True)
            rows = _select_record_rows(snap, width=W, record_mode=args.record_mode, prompt_idx=blk)
            assert rows is not None
            writer.append(**rows)
        writer.flush()
        return writer

    tr_writer = _simulate_split("train", n_blocks=6)  # 24 tokens (6 W=4 blocks)
    va_writer = _simulate_split("val", n_blocks=4)    # 16 tokens (4 W=4 blocks)

    # 4. Load shards through train_slot0_v2.load_rollout_shards and run 1-epoch mini training + metrics_eval!
    tr_data = load_rollout_shards(out_dir / "train", score_mode=spec.score_mode)
    va_data = load_rollout_shards(out_dir / "val", score_mode=spec.score_mode)
    assert tr_data.num_tokens == 6 * W and va_data.num_tokens == 4 * W
    assert tuple(tr_data.embed_states.shape) == (6 * W, spec.hidden_size)
    assert tuple(tr_data.draft_head_hidden.shape) == (6 * W, spec.hidden_size)
    assert tuple(tr_data.layer_hidden_states.shape) == (6 * W, spec.num_layers, spec.hidden_size)
    assert tr_data.layer_router_logits is not None
    assert tuple(tr_data.layer_router_logits.shape) == (6 * W, spec.num_layers, spec.num_experts)
    assert tuple(tr_data.layer_topk_ids.shape) == (6 * W, spec.num_layers, spec.top_k)
    assert tuple(tr_data.layer_topk_weights.shape) == (6 * W, spec.num_layers, spec.top_k)

    # Build a compact ShadowRecurDepthAttnV2 with exact target (L, E, H, K, score_mode) to verify full train+eval pipeline!
    cfg = ShadowV2Config(
        num_layers=spec.num_layers,
        num_experts=spec.num_experts,
        hidden_size=spec.hidden_size,
        top_k=spec.top_k,
        d_model=64,
        lora_rank=16,
        expert_embed_dim=16,
        k_dma=1 if spec.name == "deepseek41" else 2,
        k_nvme=4,
        score_mode=spec.score_mode,
        has_ctx=True,
        ctx_mode=2,
        ctx_rank=32,
        use_h0_null=False,
        embed_layers=(0, 1, 2, 3),
        embed_rank=32,
        embed_has_ctx=True,
    )
    model = ShadowRecurDepthAttnV2(cfg)
    alloc = compute_layer_alloc_slots(
        model.knapsack_layer_weights,
        int(spec.num_layers * spec.num_experts * 0.5),
        spec.num_experts,
    )
    res_mask = build_residency_mask(model.knapsack_priority_order, alloc)

    res = train_slot0_v2(
        model,
        tr_data,
        rw_loaded,
        rb_loaded,
        res_mask,
        val_data=va_data,
        epochs=1,
        freeze_v1_epochs=1,
        adapter_only=True,
        batch_size=8,
        calib_frac=0.25,
        device="cpu",
        seed=args.seed,
    )
    print(f"[dry-run-cpu] train_slot0_v2 + metrics_eval PASS! train_loss={res['history'][0]['train_loss']:.4f}", flush=True)
    return {
        "status": "PASS",
        "model": spec.name,
        "train_tokens": tr_writer.total_tokens,
        "val_tokens": va_writer.total_tokens,
        "router_weights": str(rw_path),
        "train_loss": res["history"][0]["train_loss"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(MODEL_SPECS.keys()), default="deepseek41")
    p.add_argument(
        "--checkpoint",
        "--snapshot",
        dest="checkpoint",
        type=str,
        default=os.environ.get("FLARE_CHECKPOINT_PATH"),
        help="Path to target model checkpoint directory (required unless FLARE_CHECKPOINT_PATH is set)",
    )
    p.add_argument(
        "--draft-checkpoint",
        "--draft-snapshot",
        dest="draft_checkpoint",
        type=str,
        default=os.environ.get("FLARE_DRAFT_CHECKPOINT_PATH"),
        help="Path to Qwen3.8 DFlash2 draft checkpoint directory (or set FLARE_DRAFT_CHECKPOINT_PATH)",
    )
    p.add_argument(
        "--prompts",
        type=str,
        default=str(Path(__file__).resolve().parent / "prompts_multidomain.json"),
    )
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--split", choices=("both", "train", "val"), default="both")
    p.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU IDs (default: 0,1,2,3 for DS41, 0 for Qwen3.8)")
    p.add_argument("--width", type=int, default=4, help="Speculative verification block width W (default 4 -> 3 drafts)")
    p.add_argument("--max-new-tokens", type=int, default=512, help="Target generated tokens per prompt")
    p.add_argument("--max-train-tokens", type=int, default=None, help="Optional cap on recorded train tokens")
    p.add_argument("--max-val-tokens", type=int, default=None, help="Optional cap on recorded val tokens")
    p.add_argument("--shard-tokens", type=int, default=4096, help="Tokens per flushed .pt shard (aligned to W)")
    p.add_argument(
        "--record-mode",
        choices=("block", "accepted"),
        default="block",
        help="block: record all W contiguous verified rows per step (exact W=4 eval); accepted: accepted rows only",
    )
    p.add_argument("--logits-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--thinking-mode", choices=("thinking", "chat"), default="thinking")
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--prefill-chunk", type=int, default=2048)
    p.add_argument("--shard-index", type=int, default=0, help="Worker index for multi-process TP1 sharding")
    p.add_argument("--num-shards", type=int, default=1, help="Total workers for multi-process TP1 sharding")
    p.add_argument(
        "--recipes-root",
        type=str,
        default=os.environ.get("HYPERFLARE_RECIPES_ROOT"),
        help="Optional path to hyperflare_recipes checkout (or set HYPERFLARE_RECIPES_ROOT)",
    )
    p.add_argument("--extract-router-weights-only", action="store_true", help="CPU-only: extract router_weights.pt and exit")
    p.add_argument("--dry-run-cpu", action="store_true", help="CPU-only end-to-end schema/hook/trainer verification")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    spec = MODEL_SPECS[args.model]
    if args.gpus is None:
        args.gpus = spec.default_gpus

    study_dir = str(Path(__file__).resolve().parent)
    if study_dir not in sys.path:
        sys.path.insert(0, study_dir)
    if args.recipes_root and args.recipes_root not in sys.path:
        sys.path.insert(0, args.recipes_root)

    checkpoint_arg = args.checkpoint or os.environ.get("FLARE_CHECKPOINT_PATH")
    if not checkpoint_arg:
        raise ValueError("--checkpoint is required (or set the FLARE_CHECKPOINT_PATH environment variable)")
    snapshot = Path(checkpoint_arg)
    if not snapshot.is_dir():
        raise FileNotFoundError(f"model checkpoint directory not found: {snapshot}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rw_path = out_dir / "router_weights.pt"

    if args.dry_run_cpu:
        return run_cpu_dry_run(args, spec, snapshot)

    if args.extract_router_weights_only:
        t0 = time.monotonic()
        rw, rb = extract_router_weights(snapshot, spec, rw_path)
        print(
            f"[router] saved {rw_path} in {time.monotonic() - t0:.2f}s "
            f"(model={spec.name}, L={len(rw)}, E={spec.num_experts}, H={spec.hidden_size}, bias={rb[0] is not None})",
            flush=True,
        )
        return {"router_weights": str(rw_path), "num_layers": len(rw)}

    if args.width < 2 or args.width > 8:
        raise ValueError(f"--width must be in [2, 8], got {args.width}")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"invalid shard-index {args.shard_index} for num-shards {args.num_shards}")

    # Extract router weights once (worker 0 writes; other parallel workers wait/read if already present)
    if args.shard_index == 0 or not rw_path.is_file():
        rw, rb = extract_router_weights(snapshot, spec, rw_path if args.shard_index == 0 else None)
    else:
        from train_slot0_v2 import load_router_weights

        rw, rb = load_router_weights(rw_path, spec.num_layers)

    prompt_items = load_prompt_items(
        Path(args.prompts),
        args.split,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if not prompt_items:
        raise RuntimeError(
            f"no prompts selected for split={args.split} shard={args.shard_index}/{args.num_shards}"
        )

    t_start = time.monotonic()
    if spec.name == "deepseek41":
        result = _collect_deepseek41(args, spec, snapshot, prompt_items, rw, rb)
    elif spec.name == "qwen38":
        result = _collect_qwen38(args, spec, snapshot, prompt_items, rw, rb)
    else:
        raise ValueError(f"unsupported model: {spec.name}")

    manifest = {
        "model": spec.name,
        "checkpoint": str(snapshot),
        "draft_checkpoint": args.draft_checkpoint or os.environ.get("FLARE_DRAFT_CHECKPOINT_PATH"),
        "width": args.width,
        "record_mode": args.record_mode,
        "logits_dtype": args.logits_dtype,
        "gpus": args.gpus,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "router_weights": str(rw_path),
        "predictor_hf_repo": spec.predictor_hf_repo,
        "predictor_hf_rev": spec.predictor_hf_rev,
        "predictor_subdir": spec.predictor_subdir,
        "elapsed_sec": time.monotonic() - t_start,
        **result,
    }
    manifest_name = (
        f"collection_manifest_s{args.shard_index}.json"
        if args.num_shards > 1
        else "collection_manifest.json"
    )
    (out_dir / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[done] wrote {out_dir / manifest_name} in {manifest['elapsed_sec']:.1f}s", flush=True)
    return manifest


if __name__ == "__main__":
    main()
