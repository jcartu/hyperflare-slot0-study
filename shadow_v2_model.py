# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 ShadowRecurDepthAttn v2 PyTorch model, v1 warm-start loader, and exporter.

Implements bit-accurate PyTorch forward passes for both v1 and v2
ShadowRecurDepthAttn (Slot-0 draft context s_ctx across ctx_mode 0/1/2)
and early-layer Embed-Reshapers (embed_L0..L3 with optional fc1_ctx_w and
gamma_ctx), matching tiered_moe_offload.cu and validate_offload_checkpoint().
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import Tensor, nn
import torch.nn.functional as F

SHADOW_ATTN_DIM = 256
SHADOW_ATTN_HEADS = 4
SHADOW_HEAD_DIM = 64
MAX_SUPPORTED_EXPERTS = 1024
MAX_SHADOW_LAYERS = 128

ROUTER_KIND_TO_SCORE_MODE: dict[str, int] = {
    "softmax": 0,
    "sigmoid": 1,
    "sigmoid_bias": 1,
    "sqrtsoftplus": 2,
    "sqrtsoftplus_bias": 2,
}

SCORE_MODE_TO_ROUTER_KIND: dict[int, str] = {
    0: "softmax",
    1: "sigmoid_bias",
    2: "sqrtsoftplus_bias",
}

SHADOW_SHARED_KEYS: tuple[str, ...] = (
    "shared.p_in",
    "shared.e_up",
    "shared.gru_ns",
    "shared.gru_nu",
    "shared.gru_gz_w",
    "shared.gru_gz_b",
    "shared.gru_gr_w",
    "shared.gru_gr_b",
    "shared.gru_gc_w",
    "shared.gru_gc_b",
    "shared.da_nw",
    "shared.da_qw",
    "shared.da_kvw",
    "shared.da_ow",
    *(
        f"shared.b{bi}.{suf}"
        for bi in range(4)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw")
    ),
    *(f"shared.nv.{suf}" for suf in ("nw", "gw", "gb", "uw", "ub", "dw")),
)

SHADOW_LAYER_REQUIRED_KEYS: tuple[str, ...] = (
    "lora_a",
    "lora_b",
    "p_in_b",
    "e_emb",
    "film_g",
    "film_b",
    "q_dma_w",
    "q_dma_b",
)

SHADOW_LAYER_NVME_KEYS: tuple[str, ...] = (
    "nv_film_g",
    "nv_film_b",
    "q_nvme_w",
    "q_nvme_b",
)

SHADOW_LAYER_KEYS: tuple[str, ...] = (*SHADOW_LAYER_REQUIRED_KEYS, *SHADOW_LAYER_NVME_KEYS)
EMBED_RESHAPER_KEYS: tuple[str, ...] = ("fc1_w", "fc1_b", "fc2_w", "fc2_b")
SHADOW_CTX_KEYS: tuple[str, ...] = (
    "ctx.norm_w",
    "ctx.fc1_w",
    "ctx.fc1_b",
    "ctx.fc2_w",
    "ctx.fc2_b",
)
SHADOW_CTX_OPTIONAL_KEYS: tuple[str, ...] = (
    "ctx.h0_gate",
    "ctx.h0_null",
    "ctx.meta",
)


def _q_bf16(x: Tensor, enabled: bool) -> Tensor:
    """Round tensor through BF16 into FP32 when simulating runtime BF16 arithmetic."""
    if enabled:
        return x.to(torch.bfloat16).float()
    return x.float()


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5, *, runtime_bf16: bool = False) -> Tensor:
    """FP32 Pre-RMSNorm matching tiered_moe_offload.cu (eps=1e-5)."""
    xf = x.float()
    wf = _q_bf16(weight, runtime_bf16)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * wf


def router_score_activate(
    logits: Tensor,
    bias: Tensor | None,
    score_mode: int,
) -> Tensor:
    """Exact mirror of router_score_activate() in tiered_moe_offload.cu.

    score_mode:
      0 = softmax (raw logit, no bias)
      1 = sigmoid + bias
      2 = sqrt(softplus(logit)) + bias
    """
    lg = logits.float()
    if score_mode == 0:
        return lg
    rb = 0.0 if bias is None else bias.float()
    if score_mode == 1:
        return torch.sigmoid(lg) + rb
    if score_mode == 2:
        sp = torch.clamp_min(lg, 0.0) + torch.log1p(torch.exp(-torch.abs(lg)))
        return torch.sqrt(sp.clamp_min(1e-12)) + rb
    raise ValueError(f"unsupported score_mode: {score_mode}")


def router_kind_to_score_mode(router_kind: str | None) -> int:
    """Convert checkpoint router_kind string into integer score_mode."""
    if not router_kind:
        return 0
    key = router_kind.strip().lower()
    if key not in ROUTER_KIND_TO_SCORE_MODE:
        raise ValueError(f"unsupported router_kind: {router_kind!r}")
    return ROUTER_KIND_TO_SCORE_MODE[key]


@dataclass
class ShadowV2Config:
    """Geometry and v2 context configuration for ShadowRecurDepthAttn."""

    num_layers: int
    num_experts: int
    hidden_size: int
    top_k: int = 6
    d_model: int = 1024
    lora_rank: int = 128
    expert_embed_dim: int = 128
    depth_attn_dim: int = SHADOW_ATTN_DIM
    k_dma: int = 1
    k_nvme: int = 4
    score_mode: int = 2
    has_ctx: bool = True
    ctx_mode: int = 2
    ctx_rank: int = 512
    use_h0_null: bool = True
    embed_layers: tuple[int, ...] = (0, 1, 2, 3)
    embed_rank: int = 256
    embed_has_ctx: bool = True

    def __post_init__(self) -> None:
        if not (2 <= self.num_layers <= MAX_SHADOW_LAYERS):
            raise ValueError(f"num_layers must be in [2, {MAX_SHADOW_LAYERS}], got {self.num_layers}")
        if not (1 <= self.num_experts <= MAX_SUPPORTED_EXPERTS):
            raise ValueError(f"num_experts must be in [1, {MAX_SUPPORTED_EXPERTS}], got {self.num_experts}")
        if self.hidden_size <= 0 or (self.hidden_size % 8) != 0:
            raise ValueError(f"hidden_size must be a positive multiple of 8, got {self.hidden_size}")
        if self.d_model <= 0 or self.d_model > 1024 or (self.d_model % 8) != 0:
            raise ValueError(f"d_model must be a multiple of 8 in (0, 1024], got {self.d_model}")
        if self.lora_rank <= 0 or self.lora_rank > 512 or (self.lora_rank % 8) != 0:
            raise ValueError(f"lora_rank must be a multiple of 8 in (0, 512], got {self.lora_rank}")
        if self.expert_embed_dim <= 0 or self.expert_embed_dim > 512 or (self.expert_embed_dim % 8) != 0:
            raise ValueError(f"expert_embed_dim must be a multiple of 8 in (0, 512], got {self.expert_embed_dim}")
        if self.depth_attn_dim != SHADOW_ATTN_DIM:
            raise ValueError(f"depth_attn_dim must be {SHADOW_ATTN_DIM}, got {self.depth_attn_dim}")
        if self.ctx_mode not in (0, 1, 2):
            raise ValueError(f"ctx_mode must be 0, 1, or 2, got {self.ctx_mode}")
        if self.has_ctx and (self.ctx_rank <= 0 or self.ctx_rank > 1024 or (self.ctx_rank % 8) != 0):
            raise ValueError(f"ctx_rank must be a multiple of 8 in (0, 1024], got {self.ctx_rank}")
        if self.embed_layers and (self.embed_rank <= 0 or self.embed_rank > 1024 or (self.embed_rank % 8) != 0):
            raise ValueError(f"embed_rank must be a multiple of 8 in (0, 1024], got {self.embed_rank}")
        if self.score_mode not in (0, 1, 2):
            raise ValueError(f"score_mode must be 0, 1, or 2, got {self.score_mode}")


class SwiGLUBlock(nn.Module):
    """Shared Pre-RMSNorm FiLM-modulated SwiGLU block."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.nw = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.gw = nn.Parameter(torch.zeros(d_model, d_model, dtype=torch.float32))
        self.gb = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.uw = nn.Parameter(torch.zeros(d_model, d_model, dtype=torch.float32))
        self.ub = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.dw = nn.Parameter(torch.zeros(d_model, d_model, dtype=torch.float32))

    def forward(
        self,
        cur: Tensor,
        film_g: Tensor,
        film_b: Tensor,
        *,
        runtime_bf16: bool = False,
    ) -> Tensor:
        xn = rms_norm(cur, self.nw, eps=1e-5, runtime_bf16=runtime_bf16)
        fg = _q_bf16(film_g, runtime_bf16)
        fb = _q_bf16(film_b, runtime_bf16)
        xm = xn * (1.0 + fg) + fb
        gw = _q_bf16(self.gw, runtime_bf16)
        gb = _q_bf16(self.gb, runtime_bf16)
        uw = _q_bf16(self.uw, runtime_bf16)
        ub = _q_bf16(self.ub, runtime_bf16)
        dw = _q_bf16(self.dw, runtime_bf16)
        gate = F.silu(F.linear(xm, gw, gb))
        up = F.linear(xm, uw, ub)
        return cur.float() + F.linear(gate * up, dw)


class ShadowCtxModule(nn.Module):
    """Slot-0 draft context encoder matching shadow_ctx_lo/hi and shadow_init_h0_null kernels."""

    def __init__(
        self,
        hidden_size: int,
        d_model: int,
        ctx_rank: int,
        ctx_mode: int,
        *,
        use_h0_null: bool = True,
        zero_init_fc2: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.d_model = d_model
        self.ctx_rank = ctx_rank
        self.ctx_mode = ctx_mode

        self.norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.fc1_w = nn.Parameter(torch.empty(ctx_rank, hidden_size, dtype=torch.float32))
        self.fc1_b = nn.Parameter(torch.zeros(ctx_rank, dtype=torch.float32))
        self.fc2_w = nn.Parameter(torch.empty(d_model, ctx_rank, dtype=torch.float32))
        self.fc2_b = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))

        if ctx_mode == 2:
            self.h0_gate: nn.Parameter | None = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        else:
            self.register_parameter("h0_gate", None)

        if ctx_mode == 1 and use_h0_null:
            self.h0_null: nn.Parameter | None = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        else:
            self.register_parameter("h0_null", None)

        self.reset_parameters(zero_init_fc2=zero_init_fc2)

    def reset_parameters(self, *, zero_init_fc2: bool = True) -> None:
        with torch.no_grad():
            self.norm_w.fill_(1.0)
            nn.init.normal_(self.fc1_w, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
            self.fc1_b.zero_()
            if zero_init_fc2:
                self.fc2_w.zero_()
            else:
                nn.init.normal_(self.fc2_w, mean=0.0, std=0.02 / math.sqrt(self.ctx_rank))
            self.fc2_b.zero_()
            if self.h0_gate is not None:
                self.h0_gate.zero_()
            if self.h0_null is not None:
                self.h0_null.zero_()

    def encode(self, ctx_in: Tensor, *, runtime_bf16: bool = False) -> Tensor:
        """Compute un-gated Slot-0 context vector s_ctx [B, D] in FP32."""
        x = _q_bf16(ctx_in, runtime_bf16)
        xn = rms_norm(x, self.norm_w, eps=1e-5, runtime_bf16=runtime_bf16)
        w1 = _q_bf16(self.fc1_w, runtime_bf16)
        b1 = _q_bf16(self.fc1_b, runtime_bf16)
        a = F.silu(F.linear(xn, w1, b1))
        w2 = _q_bf16(self.fc2_w, runtime_bf16)
        b2 = _q_bf16(self.fc2_b, runtime_bf16)
        return F.linear(a, w2, b2)

    def init_step(
        self,
        ctx_in: Tensor | None,
        da_nw: Tensor,
        da_kvw: Tensor,
        *,
        batch_size: int,
        device: torch.device,
        ctx_mask: Tensor | None = None,
        runtime_bf16: bool = False,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        """Mirror tiered_moe_shadow_init_ctx.

        Returns (k0, v0, s_state_init, s_ctx).
        When ctx_mask [B] is provided with ctx_in, False rows fall back to
        ctx=0 semantics (Slot-0 masked out in attention, h0_null in ctx_mode=1,
        zero residual in ctx_mode=2).
        """
        if ctx_in is not None:
            s_ctx = self.encode(ctx_in, runtime_bf16=runtime_bf16)
            x_da = rms_norm(s_ctx, da_nw, eps=1e-5, runtime_bf16=runtime_bf16)
            kvw = _q_bf16(da_kvw, runtime_bf16)
            k0 = F.linear(x_da, kvw[:SHADOW_ATTN_DIM])
            v0 = F.linear(x_da, kvw[SHADOW_ATTN_DIM:])
            if self.ctx_mode == 1:
                s_state = s_ctx
                if ctx_mask is not None:
                    mask_f = ctx_mask.to(device=s_ctx.device, dtype=torch.bool).unsqueeze(-1)
                    if self.h0_null is not None:
                        null_v = _q_bf16(self.h0_null, runtime_bf16).unsqueeze(0).expand_as(s_ctx)
                        s_state = torch.where(mask_f, s_ctx, null_v)
                    else:
                        s_state = torch.where(mask_f, s_ctx, torch.zeros_like(s_ctx))
            elif self.ctx_mode == 2:
                if self.h0_gate is not None:
                    g = _q_bf16(self.h0_gate, runtime_bf16).unsqueeze(0)
                    s_state = s_ctx * g
                else:
                    s_state = s_ctx
                if ctx_mask is not None:
                    mask_f = ctx_mask.to(device=s_ctx.device, dtype=torch.bool).unsqueeze(-1)
                    s_state = torch.where(mask_f, s_state, torch.zeros_like(s_state))
            else:
                s_state = None
            return k0, v0, s_state, s_ctx

        if self.ctx_mode == 1 and self.h0_null is not None:
            null_v = _q_bf16(self.h0_null, runtime_bf16).to(device=device)
            return None, None, null_v.unsqueeze(0).expand(batch_size, -1).clone(), None
        return None, None, None, None


class ShadowLayerModule(nn.Module):
    """Per-layer adapter, expert embedding, FiLM modulation, and folded horizon heads."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        d_model: int,
        lora_rank: int,
        expert_embed_dim: int,
        *,
        has_nvme: bool,
    ) -> None:
        super().__init__()
        self.has_nvme = has_nvme
        self.lora_a = nn.Parameter(torch.zeros(lora_rank, hidden_size, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(d_model, lora_rank, dtype=torch.float32))
        self.p_in_b = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
        self.e_emb = nn.Parameter(torch.zeros(num_experts, expert_embed_dim, dtype=torch.float32))
        self.film_g = nn.Parameter(torch.zeros(4, d_model, dtype=torch.float32))
        self.film_b = nn.Parameter(torch.zeros(4, d_model, dtype=torch.float32))
        self.q_dma_w = nn.Parameter(torch.zeros(num_experts, d_model, dtype=torch.float32))
        self.q_dma_b = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))

        if has_nvme:
            self.nv_film_g: nn.Parameter | None = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
            self.nv_film_b: nn.Parameter | None = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
            self.q_nvme_w: nn.Parameter | None = nn.Parameter(torch.zeros(num_experts, d_model, dtype=torch.float32))
            self.q_nvme_b: nn.Parameter | None = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))
        else:
            self.register_parameter("nv_film_g", None)
            self.register_parameter("nv_film_b", None)
            self.register_parameter("q_nvme_w", None)
            self.register_parameter("q_nvme_b", None)

        self.gamma_dma = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.gamma_nvme = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_alpha_dma", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_beta_dma", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_alpha_nvme", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_beta_nvme", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("inv_h_scale", torch.tensor(1.0, dtype=torch.float32))

    def meta_tensor(self) -> Tensor:
        return torch.tensor(
            [
                float(self.gamma_dma.detach().item()),
                float(self.gamma_nvme.detach().item()),
                float(self.cal_alpha_dma.item()),
                float(self.cal_beta_dma.item()),
                float(self.cal_alpha_nvme.item()),
                float(self.cal_beta_nvme.item()),
                float(self.inv_h_scale.item()),
            ],
            dtype=torch.float32,
        )


class EmbedReshaperModule(nn.Module):
    """Early-layer Embed-Reshaper (embed_L0..L3) supporting v1 and v2 context inputs."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        rank: int,
        *,
        has_ctx: bool = True,
        top_k_margin: int = 6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.rank = rank
        self.has_ctx = has_ctx

        self.fc1_w = nn.Parameter(torch.zeros(rank, hidden_size, dtype=torch.float32))
        self.fc1_b = nn.Parameter(torch.zeros(rank, dtype=torch.float32))
        self.fc2_w = nn.Parameter(torch.zeros(num_experts, rank, dtype=torch.float32))
        self.fc2_b = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))
        if has_ctx:
            self.fc1_ctx_w: nn.Parameter | None = nn.Parameter(torch.zeros(rank, hidden_size, dtype=torch.float32))
            self.gamma_ctx: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.register_parameter("fc1_ctx_w", None)
            self.register_parameter("gamma_ctx", None)

        self.gamma_e = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("cal_alpha", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("cal_beta", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("top_k_margin", torch.tensor(float(top_k_margin), dtype=torch.float32))

    def forward(
        self,
        emb_in: Tensor,
        w_router: Tensor,
        bias: Tensor | None = None,
        *,
        ctx_in: Tensor | None = None,
        ctx_mask: Tensor | None = None,
        score_mode: int = 2,
        runtime_bf16: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute (scores, raw_logits, feat) matching embed_reshaper_feat + score_horizons_dual."""
        emb = _q_bf16(emb_in, runtime_bf16)
        w1 = _q_bf16(self.fc1_w, runtime_bf16)
        b1 = _q_bf16(self.fc1_b, runtime_bf16)
        pre = F.linear(emb, w1, b1)

        eff_ctx: Tensor | None = None
        if ctx_in is not None and (self.fc1_ctx_w is not None or self.gamma_ctx is not None):
            eff_ctx = _q_bf16(ctx_in, runtime_bf16)
            if ctx_mask is not None:
                eff_ctx = eff_ctx * ctx_mask.to(device=eff_ctx.device, dtype=eff_ctx.dtype).unsqueeze(-1)
            if self.fc1_ctx_w is not None:
                w1c = _q_bf16(self.fc1_ctx_w, runtime_bf16)
                pre = pre + F.linear(eff_ctx, w1c)

        feat = F.silu(pre)
        feat_for_score = _q_bf16(feat, runtime_bf16)

        wr = _q_bf16(w_router, runtime_bf16)
        w2 = _q_bf16(self.fc2_w, runtime_bf16)
        b2 = _q_bf16(self.fc2_b, runtime_bf16)
        raw_logits = self.gamma_e * F.linear(emb, wr) + F.linear(feat_for_score, w2, b2)
        if eff_ctx is not None and self.gamma_ctx is not None:
            raw_logits = raw_logits + self.gamma_ctx * F.linear(eff_ctx, wr)

        scores = router_score_activate(raw_logits, bias, score_mode)
        return scores, raw_logits, feat_for_score

    def meta_tensor(self) -> Tensor:
        vals = [
            float(self.gamma_e.detach().item()),
            float(self.cal_alpha.item()),
            float(self.cal_beta.item()),
            float(self.top_k_margin.item()),
        ]
        if self.has_ctx and self.gamma_ctx is not None:
            vals.append(float(self.gamma_ctx.detach().item()))
        return torch.tensor(vals, dtype=torch.float32)


class ShadowRecurDepthAttnV2(nn.Module):
    """Exact PyTorch implementation of ShadowRecurDepthAttn v1 and v2 (Slot-0 s_ctx)."""

    def __init__(self, cfg: ShadowV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.hidden_size
        E = cfg.num_experts
        E_dim = cfg.expert_embed_dim
        R_in = cfg.lora_rank
        D_attn = cfg.depth_attn_dim

        # Shared canonical parameters (44 tensors in exact SHADOW_SHARED_KEYS order)
        self.shared_p_in = nn.Parameter(torch.zeros(D, H, dtype=torch.float32))
        self.shared_e_up = nn.Parameter(torch.zeros(D, E_dim, dtype=torch.float32))
        self.shared_gru_ns = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.shared_gru_nu = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.shared_gru_gz_w = nn.Parameter(torch.zeros(D, 2 * D, dtype=torch.float32))
        self.shared_gru_gz_b = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.shared_gru_gr_w = nn.Parameter(torch.zeros(D, 2 * D, dtype=torch.float32))
        self.shared_gru_gr_b = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.shared_gru_gc_w = nn.Parameter(torch.zeros(D, 2 * D, dtype=torch.float32))
        self.shared_gru_gc_b = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        self.shared_da_nw = nn.Parameter(torch.ones(D, dtype=torch.float32))
        self.shared_da_qw = nn.Parameter(torch.zeros(D_attn, D, dtype=torch.float32))
        self.shared_da_kvw = nn.Parameter(torch.zeros(2 * D_attn, D, dtype=torch.float32))
        self.shared_da_ow = nn.Parameter(torch.zeros(D, D_attn, dtype=torch.float32))

        self.blocks = nn.ModuleList([SwiGLUBlock(D) for _ in range(4)])
        self.nv_block = SwiGLUBlock(D)

        # Per-layer modules for source layers 0..L-2
        self.layers = nn.ModuleList(
            [
                ShadowLayerModule(
                    hidden_size=H,
                    num_experts=E,
                    d_model=D,
                    lora_rank=R_in,
                    expert_embed_dim=E_dim,
                    has_nvme=(l + cfg.k_nvme < cfg.num_layers),
                )
                for l in range(cfg.num_layers - 1)
            ]
        )

        # Optional Slot-0 draft context encoder
        self.ctx_mod: ShadowCtxModule | None = (
            ShadowCtxModule(
                hidden_size=H,
                d_model=D,
                ctx_rank=cfg.ctx_rank,
                ctx_mode=cfg.ctx_mode,
                use_h0_null=cfg.use_h0_null,
            )
            if cfg.has_ctx
            else None
        )

        # Optional early-layer Embed-Reshapers (0..3)
        self.embed_reshapers = nn.ModuleDict(
            {
                str(el): EmbedReshaperModule(
                    hidden_size=H,
                    num_experts=E,
                    rank=cfg.embed_rank,
                    has_ctx=cfg.embed_has_ctx,
                    top_k_margin=cfg.top_k,
                )
                for el in cfg.embed_layers
                if el < cfg.num_layers
            }
        )

        # Preserved knapsack tensors and safetensors metadata headers
        self.register_buffer(
            "knapsack_layer_weights",
            torch.full((cfg.num_layers,), 1.0 / cfg.num_layers, dtype=torch.float32),
        )
        self.register_buffer(
            "knapsack_priority_order",
            torch.arange(E, dtype=torch.int32).unsqueeze(0).expand(cfg.num_layers, E).contiguous().clone(),
        )
        self.has_knapsack_buffers: bool = False
        self.source_metadata: dict[str, str] = {}

    @property
    def has_ctx_predictor(self) -> bool:
        return self.ctx_mod is not None

    @property
    def has_ctx_h0_null(self) -> bool:
        return self.ctx_mod is not None and self.ctx_mod.h0_null is not None

    def horizons_for_layer(self, layer: int) -> tuple[int, int]:
        L = self.cfg.num_layers
        tl_dma = (layer + self.cfg.k_dma) if (layer + self.cfg.k_dma < L) else ((layer + 1) if (layer + 1 < L) else -1)
        tl_nvme = (layer + self.cfg.k_nvme) if (layer + self.cfg.k_nvme < L) else -1
        return tl_dma, tl_nvme

    def step_shadow_params(self, has_draft_ctx: bool) -> tuple[int, int, int, int]:
        """Exact mirror of TieredMoeRuntime.step_shadow_params()."""
        if not self.has_ctx_predictor:
            return (0, 0, 0, 0)
        if has_draft_ctx:
            return (
                1,
                0,
                1 if self.cfg.ctx_mode == 1 else 0,
                1 if self.cfg.ctx_mode == 2 else 0,
            )
        return (
            1,
            1,
            1 if (self.cfg.ctx_mode == 1 and self.has_ctx_h0_null) else 0,
            0,
        )

    def init_ctx(
        self,
        draft_ctx: Tensor | None,
        *,
        batch_size: int,
        device: torch.device | None = None,
        ctx_mask: Tensor | None = None,
        runtime_bf16: bool = False,
    ) -> tuple[dict[int, tuple[Tensor, Tensor]], Tensor | None, Tensor | None]:
        """Initialize Slot-0 KV cache entry and initial recurrent state before layer 0."""
        kv_slots: dict[int, tuple[Tensor, Tensor]] = {}
        if self.ctx_mod is None:
            return kv_slots, None, None
        dev = draft_ctx.device if draft_ctx is not None else (device or self.shared_p_in.device)
        k0, v0, s_init, s_ctx = self.ctx_mod.init_step(
            draft_ctx,
            self.shared_da_nw,
            self.shared_da_kvw,
            batch_size=batch_size,
            device=dev,
            ctx_mask=ctx_mask,
            runtime_bf16=runtime_bf16,
        )
        if k0 is not None and v0 is not None:
            kv_slots[0] = (k0, v0)
        return kv_slots, s_init, s_ctx

    def _encode_layer_input(
        self,
        layer_mod: ShadowLayerModule,
        h_in: Tensor,
        route_ids: Tensor,
        route_weights: Tensor,
        *,
        runtime_bf16: bool = False,
    ) -> Tensor:
        hf = _q_bf16(h_in, runtime_bf16)
        lora_a = _q_bf16(layer_mod.lora_a, runtime_bf16)
        lora_b = _q_bf16(layer_mod.lora_b, runtime_bf16)
        p_in = _q_bf16(self.shared_p_in, runtime_bf16)
        e_up = _q_bf16(self.shared_e_up, runtime_bf16)
        p_in_b = _q_bf16(layer_mod.p_in_b, runtime_bf16)
        e_emb = _q_bf16(layer_mod.e_emb, runtime_bf16)

        a_in = F.linear(hf, lora_a)
        valid = (route_ids >= 0) & (route_ids < self.cfg.num_experts)
        safe_ids = route_ids.clamp(0, self.cfg.num_experts - 1).long()
        rw = route_weights.float() * valid.float()
        e_in = (rw.unsqueeze(-1) * e_emb[safe_ids]).sum(dim=1)

        inv_h = float(layer_mod.inv_h_scale.item())
        return inv_h * F.linear(hf, p_in) + F.linear(a_in, lora_b) + F.linear(e_in, e_up) + p_in_b

    def _gru_step(self, s_prev: Tensor, u: Tensor, *, runtime_bf16: bool = False) -> Tensor:
        sn = rms_norm(s_prev, self.shared_gru_ns, eps=1e-5, runtime_bf16=runtime_bf16)
        un = rms_norm(u, self.shared_gru_nu, eps=1e-5, runtime_bf16=runtime_bf16)
        cat_su = torch.cat([sn, un], dim=-1)
        wz = _q_bf16(self.shared_gru_gz_w, runtime_bf16)
        bz = _q_bf16(self.shared_gru_gz_b, runtime_bf16)
        wr = _q_bf16(self.shared_gru_gr_w, runtime_bf16)
        br = _q_bf16(self.shared_gru_gr_b, runtime_bf16)
        wc = _q_bf16(self.shared_gru_gc_w, runtime_bf16)
        bc = _q_bf16(self.shared_gru_gc_b, runtime_bf16)
        z = torch.sigmoid(F.linear(cat_su, wz, bz))
        r = torch.sigmoid(F.linear(cat_su, wr, br))
        cand = F.silu(F.linear(torch.cat([r * sn, un], dim=-1), wc, bc))
        return (1.0 - z) * s_prev.float() + z * cand

    def forward_layer(
        self,
        layer: int,
        h_in: Tensor,
        route_ids: Tensor,
        route_weights: Tensor,
        w_router_dma: Tensor | None = None,
        bias_dma: Tensor | None = None,
        w_router_nvme: Tensor | None = None,
        bias_nvme: Tensor | None = None,
        *,
        s_prev: Tensor | None = None,
        kv_slots: dict[int, tuple[Tensor, Tensor]] | None = None,
        kv_slot_offset: int = 0,
        start_slot: int = 0,
        run_l0_gru: int = 0,
        l0_add_ctx: int = 0,
        ctx_mask: Tensor | None = None,
        runtime_bf16: bool = False,
    ) -> dict[str, Tensor | None]:
        """Execute one layer of ShadowRecurDepthAttn matching tiered_moe_predict_shadow_recur_and_issue."""
        if kv_slots is None:
            kv_slots = {}
        layer_mod = self.layers[layer]
        B = h_in.shape[0]
        hf = _q_bf16(h_in, runtime_bf16)

        # 1. Input encoding
        u = self._encode_layer_input(layer_mod, h_in, route_ids, route_weights, runtime_bf16=runtime_bf16)

        # 2. Cross-layer GRU or Layer-0 initialization
        do_gru = (layer > 0) or (run_l0_gru != 0)
        do_l0_add = (layer == 0) and (not do_gru) and (l0_add_ctx != 0)
        if do_gru:
            if s_prev is None:
                raise RuntimeError(f"s_prev is required when do_gru is True at layer {layer}")
            if layer == 0 and ctx_mask is not None and not self.has_ctx_h0_null:
                s_gru = self._gru_step(s_prev, u, runtime_bf16=runtime_bf16)
                mask_f = ctx_mask.to(device=u.device, dtype=torch.bool).unsqueeze(-1)
                s = torch.where(mask_f, s_gru, u)
            else:
                s = self._gru_step(s_prev, u, runtime_bf16=runtime_bf16)
        elif do_l0_add:
            if s_prev is None:
                raise RuntimeError("s_prev is required when l0_add_ctx is non-zero at layer 0")
            s = s_prev.float() + u
        else:
            s = u

        # 3. 4-head causal depth self-attention over [start_slot .. kv_slot]
        kv_slot = layer + kv_slot_offset
        x_da = rms_norm(s, self.shared_da_nw, eps=1e-5, runtime_bf16=runtime_bf16)
        qw = _q_bf16(self.shared_da_qw, runtime_bf16)
        kvw = _q_bf16(self.shared_da_kvw, runtime_bf16)
        ow = _q_bf16(self.shared_da_ow, runtime_bf16)

        q = F.linear(x_da, qw)
        k = F.linear(x_da, kvw[:SHADOW_ATTN_DIM])
        v = F.linear(x_da, kvw[SHADOW_ATTN_DIM:])
        kv_slots[kv_slot] = (k, v)

        qh = q.view(B, SHADOW_ATTN_HEADS, SHADOW_HEAD_DIM)
        slot_indices = list(range(start_slot, kv_slot + 1))
        ks = torch.stack([kv_slots[j][0].view(B, SHADOW_ATTN_HEADS, SHADOW_HEAD_DIM) for j in slot_indices], dim=0)
        vs = torch.stack([kv_slots[j][1].view(B, SHADOW_ATTN_HEADS, SHADOW_HEAD_DIM) for j in slot_indices], dim=0)
        attn_scores = torch.einsum("bhd,jbhd->bhj", qh.float(), ks.float()) * 0.125
        if ctx_mask is not None and start_slot == 0 and kv_slot_offset == 1 and len(slot_indices) > 1:
            drop_slot0 = (~ctx_mask.to(device=attn_scores.device, dtype=torch.bool)).view(B, 1, 1)
            slot0_bias = torch.zeros_like(attn_scores)
            slot0_bias[:, :, :1] = torch.where(
                drop_slot0,
                torch.full_like(slot0_bias[:, :, :1], -1e9),
                torch.zeros_like(slot0_bias[:, :, :1]),
            )
            attn_scores = attn_scores + slot0_bias
        probs = torch.softmax(attn_scores, dim=-1)
        attn = torch.einsum("bhj,jbhd->bhd", probs.float(), vs.float()).reshape(B, SHADOW_ATTN_DIM)
        cur = s + F.linear(attn, ow)

        # 4. Shared 4-block FiLM-modulated SwiGLU trunk
        for bi, block in enumerate(self.blocks):
            cur = block(cur, layer_mod.film_g[bi], layer_mod.film_b[bi], runtime_bf16=runtime_bf16)

        feat_dma = _q_bf16(cur, runtime_bf16)

        # 5. Optional NVMe block (takes FP32 cur from block 3)
        feat_nvme: Tensor | None = None
        if layer_mod.has_nvme and layer_mod.nv_film_g is not None and layer_mod.nv_film_b is not None:
            nv_cur = self.nv_block(cur, layer_mod.nv_film_g, layer_mod.nv_film_b, runtime_bf16=runtime_bf16)
            feat_nvme = _q_bf16(nv_cur, runtime_bf16)

        # 6. Dual-horizon folded Q_eff scoring
        logits_dma: Tensor | None = None
        scores_dma: Tensor | None = None
        if w_router_dma is not None:
            wr_d = _q_bf16(w_router_dma, runtime_bf16)
            qd_w = _q_bf16(layer_mod.q_dma_w, runtime_bf16)
            qd_b = _q_bf16(layer_mod.q_dma_b, runtime_bf16)
            logits_dma = layer_mod.gamma_dma * F.linear(hf, wr_d) + F.linear(feat_dma, qd_w, qd_b)
            scores_dma = router_score_activate(logits_dma, bias_dma, self.cfg.score_mode)

        logits_nvme: Tensor | None = None
        scores_nvme: Tensor | None = None
        if (
            feat_nvme is not None
            and w_router_nvme is not None
            and layer_mod.q_nvme_w is not None
            and layer_mod.q_nvme_b is not None
        ):
            wr_n = _q_bf16(w_router_nvme, runtime_bf16)
            qn_w = _q_bf16(layer_mod.q_nvme_w, runtime_bf16)
            qn_b = _q_bf16(layer_mod.q_nvme_b, runtime_bf16)
            logits_nvme = layer_mod.gamma_nvme * F.linear(hf, wr_n) + F.linear(feat_nvme, qn_w, qn_b)
            scores_nvme = router_score_activate(logits_nvme, bias_nvme, self.cfg.score_mode)

        return {
            "s_state": s,
            "feat_dma": feat_dma,
            "feat_nvme": feat_nvme,
            "logits_dma": logits_dma,
            "scores_dma": scores_dma,
            "logits_nvme": logits_nvme,
            "scores_nvme": scores_nvme,
        }

    def forward_embed(
        self,
        layer_idx: int,
        emb_in: Tensor,
        w_router: Tensor,
        bias: Tensor | None = None,
        *,
        draft_ctx: Tensor | None = None,
        ctx_mask: Tensor | None = None,
        runtime_bf16: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        key = str(layer_idx)
        if key not in self.embed_reshapers:
            raise KeyError(f"embed_L{layer_idx} is not present in this model")
        mod: EmbedReshaperModule = self.embed_reshapers[key]  # type: ignore[assignment]
        return mod(
            emb_in,
            w_router,
            bias,
            ctx_in=draft_ctx,
            ctx_mask=ctx_mask,
            score_mode=self.cfg.score_mode,
            runtime_bf16=runtime_bf16,
        )

    def forward_sequence(
        self,
        layer_hidden_states: Tensor,
        layer_route_ids: Tensor,
        layer_route_weights: Tensor,
        router_weights: Sequence[Tensor],
        router_biases: Sequence[Tensor | None] | None = None,
        *,
        draft_ctx: Tensor | None = None,
        ctx_mask: Tensor | None = None,
        embed_states: Tensor | None = None,
        max_layer: int | None = None,
        runtime_bf16: bool = False,
    ) -> dict[str, Any]:
        """Run full depth recurrence over layers 0..max_layer-1 plus optional embed_L0..L3.

        Args:
            layer_hidden_states: [B, L, H] (or [B, >=max_layer, H])
            layer_route_ids: [B, L, K] int32/int64
            layer_route_weights: [B, L, K] float32
            router_weights: sequence of L tensors [E, H]
            router_biases: optional sequence of L tensors [E] or None
            draft_ctx: optional [B, H] DSpark head_hidden
            ctx_mask: optional [B] bool (True = context present, False = ctx=0 fallback)
            embed_states: optional [B, H] token embeddings for embed_L0..L3
            max_layer: number of source layers to run (default L - 1)
            runtime_bf16: simulate runtime BF16 weight/feature quantization
        """
        B = layer_hidden_states.shape[0]
        n_src = (self.cfg.num_layers - 1) if max_layer is None else min(max_layer, self.cfg.num_layers - 1)
        biases: Sequence[Tensor | None] = (
            router_biases if router_biases is not None else [None] * self.cfg.num_layers
        )

        # Determine step shadow params
        has_draft_ctx = draft_ctx is not None and (ctx_mask is None or bool(ctx_mask.any().item()))
        if not self.has_ctx_predictor:
            kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = (0, 0, 0, 0)
            kv_slots: dict[int, tuple[Tensor, Tensor]] = {}
            s_state: Tensor | None = None
        else:
            if ctx_mask is not None and draft_ctx is not None:
                if not bool(ctx_mask.any().item()):
                    kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = self.step_shadow_params(False)
                    kv_slots, s_state, _ = self.init_ctx(
                        None, batch_size=B, device=layer_hidden_states.device, runtime_bf16=runtime_bf16
                    )
                else:
                    kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = self.step_shadow_params(True)
                    kv_slots, s_state, _ = self.init_ctx(
                        draft_ctx,
                        batch_size=B,
                        device=layer_hidden_states.device,
                        ctx_mask=ctx_mask,
                        runtime_bf16=runtime_bf16,
                    )
            else:
                kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = self.step_shadow_params(has_draft_ctx)
                kv_slots, s_state, _ = self.init_ctx(
                    draft_ctx if has_draft_ctx else None,
                    batch_size=B,
                    device=layer_hidden_states.device,
                    runtime_bf16=runtime_bf16,
                )

        dma_scores: dict[int, Tensor] = {}
        dma_logits: dict[int, Tensor] = {}
        nvme_scores: dict[int, Tensor] = {}
        nvme_logits: dict[int, Tensor] = {}
        states: dict[int, Tensor] = {}

        for l in range(n_src):
            tl_dma, tl_nvme = self.horizons_for_layer(l)
            w_dma = router_weights[tl_dma] if tl_dma >= 0 else None
            b_dma = biases[tl_dma] if tl_dma >= 0 else None
            w_nvme = router_weights[tl_nvme] if tl_nvme >= 0 else None
            b_nvme = biases[tl_nvme] if tl_nvme >= 0 else None

            out = self.forward_layer(
                l,
                layer_hidden_states[:, l, :],
                layer_route_ids[:, l, :],
                layer_route_weights[:, l, :],
                w_dma,
                b_dma,
                w_nvme,
                b_nvme,
                s_prev=s_state,
                kv_slots=kv_slots,
                kv_slot_offset=kv_slot_offset,
                start_slot=start_slot,
                run_l0_gru=run_l0_gru if l == 0 else 0,
                l0_add_ctx=l0_add_ctx if l == 0 else 0,
                ctx_mask=ctx_mask if (draft_ctx is not None and has_draft_ctx) else None,
                runtime_bf16=runtime_bf16,
            )
            s_state = out["s_state"]
            assert s_state is not None
            states[l] = s_state
            if out["scores_dma"] is not None:
                dma_scores[l] = out["scores_dma"]
                assert out["logits_dma"] is not None
                dma_logits[l] = out["logits_dma"]
            if out["scores_nvme"] is not None:
                nvme_scores[l] = out["scores_nvme"]
                assert out["logits_nvme"] is not None
                nvme_logits[l] = out["logits_nvme"]

        embed_scores: dict[int, Tensor] = {}
        embed_logits: dict[int, Tensor] = {}
        if embed_states is not None:
            for key in sorted(self.embed_reshapers.keys(), key=int):
                el = int(key)
                sc, lg, _ = self.forward_embed(
                    el,
                    embed_states,
                    router_weights[el],
                    biases[el],
                    draft_ctx=draft_ctx,
                    ctx_mask=ctx_mask,
                    runtime_bf16=runtime_bf16,
                )
                embed_scores[el] = sc
                embed_logits[el] = lg

        return {
            "dma_scores": dma_scores,
            "dma_logits": dma_logits,
            "nvme_scores": nvme_scores,
            "nvme_logits": nvme_logits,
            "embed_scores": embed_scores,
            "embed_logits": embed_logits,
            "states": states,
            "kv_slots": kv_slots,
        }

    def freeze_v1_parameters(
        self,
        freeze: bool = True,
        *,
        unfreeze_embed_ctx: bool = True,
        unfreeze_embed_all: bool = False,
    ) -> None:
        """Freeze or unfreeze v1 parameters while keeping new v2 ctx parameters trainable."""
        for p in self.parameters():
            p.requires_grad = not freeze
        if freeze:
            if self.ctx_mod is not None:
                for p in self.ctx_mod.parameters():
                    p.requires_grad = True
            for mod in self.embed_reshapers.values():
                assert isinstance(mod, EmbedReshaperModule)
                if unfreeze_embed_all:
                    for p in mod.parameters():
                        p.requires_grad = True
                elif unfreeze_embed_ctx:
                    if mod.fc1_ctx_w is not None:
                        mod.fc1_ctx_w.requires_grad = True
                    if mod.gamma_ctx is not None:
                        mod.gamma_ctx.requires_grad = True

    def _shared_param_map(self) -> dict[str, nn.Parameter]:
        out: dict[str, nn.Parameter] = {
            "shared.p_in": self.shared_p_in,
            "shared.e_up": self.shared_e_up,
            "shared.gru_ns": self.shared_gru_ns,
            "shared.gru_nu": self.shared_gru_nu,
            "shared.gru_gz_w": self.shared_gru_gz_w,
            "shared.gru_gz_b": self.shared_gru_gz_b,
            "shared.gru_gr_w": self.shared_gru_gr_w,
            "shared.gru_gr_b": self.shared_gru_gr_b,
            "shared.gru_gc_w": self.shared_gru_gc_w,
            "shared.gru_gc_b": self.shared_gru_gc_b,
            "shared.da_nw": self.shared_da_nw,
            "shared.da_qw": self.shared_da_qw,
            "shared.da_kvw": self.shared_da_kvw,
            "shared.da_ow": self.shared_da_ow,
        }
        for bi, block in enumerate(self.blocks):
            assert isinstance(block, SwiGLUBlock)
            for suf in ("nw", "gw", "gb", "uw", "ub", "dw"):
                out[f"shared.b{bi}.{suf}"] = getattr(block, suf)
        for suf in ("nw", "gw", "gb", "uw", "ub", "dw"):
            out[f"shared.nv.{suf}"] = getattr(self.nv_block, suf)
        return out

    def cuda_shared_weights(self, device: torch.device | str) -> list[Tensor]:
        """Return the 44 shared BF16 tensors in exact SHADOW_SHARED_KEYS order for CUDA kernels."""
        pmap = self._shared_param_map()
        return [pmap[k].detach().to(device=device, dtype=torch.bfloat16).contiguous() for k in SHADOW_SHARED_KEYS]

    def cuda_layer_weights(self, layer: int, device: torch.device | str) -> list[Tensor | None]:
        """Return the 12 per-layer BF16 tensors in exact SHADOW_LAYER_KEYS order for CUDA kernels."""
        lm = self.layers[layer]
        assert isinstance(lm, ShadowLayerModule)
        out: list[Tensor | None] = []
        for k in SHADOW_LAYER_KEYS:
            p = getattr(lm, k, None)
            if p is None:
                out.append(None)
            else:
                out.append(p.detach().to(device=device, dtype=torch.bfloat16).contiguous())
        return out

    def cuda_ctx_weights(self, device: torch.device | str) -> list[Tensor | None]:
        """Return [norm_w, fc1_w, fc1_b, fc2_w, fc2_b, h0_gate, h0_null] BF16 tensors for CUDA kernels."""
        if self.ctx_mod is None:
            return [None] * 7
        cm = self.ctx_mod
        attrs = ("norm_w", "fc1_w", "fc1_b", "fc2_w", "fc2_b", "h0_gate", "h0_null")
        out: list[Tensor | None] = []
        for a in attrs:
            p = getattr(cm, a, None)
            out.append(None if p is None else p.detach().to(device=device, dtype=torch.bfloat16).contiguous())
        return out

    @classmethod
    def from_v1_safetensors(
        cls,
        path: str | Path,
        *,
        ctx_mode: int = 2,
        ctx_rank: int = 512,
        enable_ctx: bool = True,
        enable_embed_ctx: bool = True,
        embed_rank: int | None = None,
        zero_init_ctx_fc2: bool = True,
        use_h0_null: bool = True,
        seed: int = 0,
        config_path: str | Path | None = None,
    ) -> ShadowRecurDepthAttnV2:
        """Warm-start ShadowRecurDepthAttnV2 from a published v1 (or existing v2) safetensors checkpoint.

        Loads all v1 weights bit-exact (BF16 -> FP32 master copy, lossless roundtrip)
        and cleanly initializes new ctx.* and embed_L{0..3}.fc1_ctx_w / gamma_ctx tensors.
        """
        ckpt_path = Path(path)
        raw: dict[str, Tensor] = {}
        metadata: dict[str, str] = {}
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            metadata = dict(f.metadata() or {})
            for k in f.keys():
                raw[k] = f.get_tensor(k)

        ext_cfg: dict[str, Any] = {}
        if config_path is not None and Path(config_path).exists():
            ext_cfg = json.loads(Path(config_path).read_text())
        elif (ckpt_path.parent / "config.json").exists():
            ext_cfg = json.loads((ckpt_path.parent / "config.json").read_text())

        # Infer geometry directly from tensors + metadata
        d_model, hidden_size = int(raw["shared.p_in"].shape[0]), int(raw["shared.p_in"].shape[1])
        e_dim = int(raw["shared.e_up"].shape[1])
        lora_rank = int(raw["L0.lora_a"].shape[0])
        num_experts = int(raw["L0.e_emb"].shape[0])

        layer_indices = sorted(
            {
                int(k.split(".", 1)[0][1:])
                for k in raw
                if k.startswith("L") and "." in k and k.split(".", 1)[0][1:].isdigit()
            }
        )
        num_layers = (max(layer_indices) + 2) if layer_indices else int(metadata.get("num_moe_layers", 40))
        if "knapsack.layer_weights" in raw:
            num_layers = int(raw["knapsack.layer_weights"].shape[0])

        k_dma = int(raw["predictor.k_dma"].reshape(-1)[0].item()) if "predictor.k_dma" in raw else int(metadata.get("k_dma", 1))
        k_nvme = int(raw["predictor.k_nvme"].reshape(-1)[0].item()) if "predictor.k_nvme" in raw else int(metadata.get("k_nvme", 4))

        top_k = int(
            metadata.get(
                "top_k",
                ext_cfg.get("target_model", {}).get("top_k", 6),
            )
        )
        router_kind = metadata.get("router_kind", ext_cfg.get("target_model", {}).get("router_kind", "softmax"))
        score_mode = router_kind_to_score_mode(router_kind)

        embed_layers_found = tuple(el for el in (0, 1, 2, 3) if f"embed_L{el}.fc1_w" in raw)
        orig_embed_rank = (
            int(raw[f"embed_L{embed_layers_found[0]}.fc1_w"].shape[0])
            if embed_layers_found
            else 256
        )
        target_embed_rank = orig_embed_rank if embed_rank is None else int(embed_rank)
        if embed_layers_found and target_embed_rank < orig_embed_rank:
            raise ValueError(
                f"embed_rank ({target_embed_rank}) cannot be smaller than checkpoint embed rank ({orig_embed_rank})"
            )

        has_existing_ctx = "ctx.norm_w" in raw
        effective_has_ctx = enable_ctx or has_existing_ctx
        effective_ctx_mode = ctx_mode
        effective_ctx_rank = ctx_rank
        effective_use_h0_null = use_h0_null
        if has_existing_ctx:
            effective_ctx_rank = int(raw["ctx.fc1_w"].shape[0])
            if "ctx.meta" in raw:
                effective_ctx_mode = int(round(float(raw["ctx.meta"].float().reshape(-1)[0].item())))
            else:
                effective_ctx_mode = 0
            effective_use_h0_null = "ctx.h0_null" in raw

        has_existing_embed_ctx = any(f"embed_L{el}.fc1_ctx_w" in raw for el in embed_layers_found)
        effective_embed_has_ctx = enable_embed_ctx or has_existing_embed_ctx

        cfg = ShadowV2Config(
            num_layers=num_layers,
            num_experts=num_experts,
            hidden_size=hidden_size,
            top_k=top_k,
            d_model=d_model,
            lora_rank=lora_rank,
            expert_embed_dim=e_dim,
            depth_attn_dim=SHADOW_ATTN_DIM,
            k_dma=k_dma,
            k_nvme=k_nvme,
            score_mode=score_mode,
            has_ctx=effective_has_ctx,
            ctx_mode=effective_ctx_mode,
            ctx_rank=effective_ctx_rank,
            use_h0_null=effective_use_h0_null,
            embed_layers=embed_layers_found,
            embed_rank=target_embed_rank,
            embed_has_ctx=effective_embed_has_ctx,
        )

        # Deterministic init for newly added weights
        cpu_rng_state = torch.get_rng_state()
        torch.manual_seed(seed)
        try:
            model = cls(cfg)
            if model.ctx_mod is not None and not has_existing_ctx:
                model.ctx_mod.reset_parameters(zero_init_fc2=zero_init_ctx_fc2)
        finally:
            torch.set_rng_state(cpu_rng_state)

        model.source_metadata = dict(metadata)

        with torch.no_grad():
            # 1. Shared weights
            pmap = model._shared_param_map()
            for sk in SHADOW_SHARED_KEYS:
                pmap[sk].copy_(raw[sk].float())

            # 2. Per-layer weights & meta
            for l in range(num_layers - 1):
                lm = model.layers[l]
                assert isinstance(lm, ShadowLayerModule)
                for k in SHADOW_LAYER_REQUIRED_KEYS:
                    getattr(lm, k).copy_(raw[f"L{l}.{k}"].float())
                if lm.has_nvme:
                    for k in SHADOW_LAYER_NVME_KEYS:
                        full_k = f"L{l}.{k}"
                        if full_k in raw:
                            getattr(lm, k).copy_(raw[full_k].float())
                meta_k = f"L{l}.meta"
                if meta_k in raw:
                    m = raw[meta_k].float().tolist()
                    lm.gamma_dma.fill_(float(m[0]))
                    lm.gamma_nvme.fill_(float(m[1]))
                    lm.cal_alpha_dma.fill_(float(m[2]))
                    lm.cal_beta_dma.fill_(float(m[3]))
                    lm.cal_alpha_nvme.fill_(float(m[4]))
                    lm.cal_beta_nvme.fill_(float(m[5]))
                    if len(m) >= 7:
                        lm.inv_h_scale.fill_(float(m[6]))

            # 3. Existing ctx.* if loading a v2 checkpoint
            if has_existing_ctx and model.ctx_mod is not None:
                model.ctx_mod.norm_w.copy_(raw["ctx.norm_w"].float())
                model.ctx_mod.fc1_w.copy_(raw["ctx.fc1_w"].float())
                model.ctx_mod.fc1_b.copy_(raw["ctx.fc1_b"].float())
                model.ctx_mod.fc2_w.copy_(raw["ctx.fc2_w"].float())
                model.ctx_mod.fc2_b.copy_(raw["ctx.fc2_b"].float())
                if "ctx.h0_gate" in raw and model.ctx_mod.h0_gate is not None:
                    model.ctx_mod.h0_gate.copy_(raw["ctx.h0_gate"].float())
                if "ctx.h0_null" in raw and model.ctx_mod.h0_null is not None:
                    model.ctx_mod.h0_null.copy_(raw["ctx.h0_null"].float())

            # 4. Embed-Reshapers (preserving v1 bit-exact even if expanding rank R_orig -> R_target)
            gen = torch.Generator().manual_seed(seed + 17)
            for el in embed_layers_found:
                em = model.embed_reshapers[str(el)]
                assert isinstance(em, EmbedReshaperModule)
                r0 = int(raw[f"embed_L{el}.fc1_w"].shape[0])
                em.fc1_w.zero_()
                em.fc1_b.zero_()
                em.fc2_w.zero_()
                em.fc2_b.zero_()
                em.fc1_w[:r0].copy_(raw[f"embed_L{el}.fc1_w"].float())
                em.fc1_b[:r0].copy_(raw[f"embed_L{el}.fc1_b"].float())
                em.fc2_w[:, :r0].copy_(raw[f"embed_L{el}.fc2_w"].float())
                em.fc2_b.copy_(raw[f"embed_L{el}.fc2_b"].float())
                if target_embed_rank > r0:
                    # Extra rows get small random fc1_w and zero fc2_w so step-0 output is bit-exact v1
                    extra = torch.randn((target_embed_rank - r0, hidden_size), generator=gen) / math.sqrt(hidden_size)
                    em.fc1_w[r0:].copy_(extra)

                if em.fc1_ctx_w is not None:
                    em.fc1_ctx_w.zero_()
                    ctx_wk = f"embed_L{el}.fc1_ctx_w"
                    if ctx_wk in raw:
                        em.fc1_ctx_w[:r0].copy_(raw[ctx_wk].float())

                em_k = f"embed_L{el}.meta"
                if em_k in raw:
                    mv = raw[em_k].float().tolist()
                    em.gamma_e.fill_(float(mv[0]))
                    em.cal_alpha.fill_(float(mv[1]))
                    em.cal_beta.fill_(float(mv[2]))
                    if len(mv) >= 4:
                        em.top_k_margin.fill_(float(mv[3]))
                    if len(mv) >= 5 and em.gamma_ctx is not None:
                        em.gamma_ctx.fill_(float(mv[4]))

            # 5. Knapsack buffers
            if "knapsack.layer_weights" in raw:
                model.knapsack_layer_weights.copy_(raw["knapsack.layer_weights"].float())
                model.has_knapsack_buffers = True
            if "knapsack.priority_order" in raw:
                model.knapsack_priority_order.copy_(raw["knapsack.priority_order"].to(torch.int32))
                model.has_knapsack_buffers = True

        return model

    def to_state_dict_safetensors(
        self,
        *,
        include_knapsack: bool = True,
    ) -> tuple[dict[str, Tensor], dict[str, str]]:
        """Serialize model weights, meta tensors, knapsack tables, and __metadata__ headers."""
        tensors: dict[str, Tensor] = {}

        if include_knapsack and self.has_knapsack_buffers:
            tensors["knapsack.layer_weights"] = self.knapsack_layer_weights.detach().cpu().to(torch.float32).contiguous()
            tensors["knapsack.priority_order"] = self.knapsack_priority_order.detach().cpu().to(torch.int32).contiguous()
        tensors["predictor.k_dma"] = torch.tensor([self.cfg.k_dma], dtype=torch.int32)
        tensors["predictor.k_nvme"] = torch.tensor([self.cfg.k_nvme], dtype=torch.int32)

        pmap = self._shared_param_map()
        for sk in SHADOW_SHARED_KEYS:
            tensors[sk] = pmap[sk].detach().cpu().to(torch.bfloat16).contiguous()

        for l, lm in enumerate(self.layers):
            assert isinstance(lm, ShadowLayerModule)
            for k in SHADOW_LAYER_REQUIRED_KEYS:
                tensors[f"L{l}.{k}"] = getattr(lm, k).detach().cpu().to(torch.bfloat16).contiguous()
            if lm.has_nvme:
                for k in SHADOW_LAYER_NVME_KEYS:
                    tensors[f"L{l}.{k}"] = getattr(lm, k).detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"L{l}.meta"] = lm.meta_tensor().cpu().contiguous()

        if self.ctx_mod is not None:
            cm = self.ctx_mod
            tensors["ctx.norm_w"] = cm.norm_w.detach().cpu().to(torch.bfloat16).contiguous()
            tensors["ctx.fc1_w"] = cm.fc1_w.detach().cpu().to(torch.bfloat16).contiguous()
            tensors["ctx.fc1_b"] = cm.fc1_b.detach().cpu().to(torch.bfloat16).contiguous()
            tensors["ctx.fc2_w"] = cm.fc2_w.detach().cpu().to(torch.bfloat16).contiguous()
            tensors["ctx.fc2_b"] = cm.fc2_b.detach().cpu().to(torch.bfloat16).contiguous()
            if cm.h0_gate is not None:
                tensors["ctx.h0_gate"] = cm.h0_gate.detach().cpu().to(torch.bfloat16).contiguous()
            if cm.h0_null is not None:
                tensors["ctx.h0_null"] = cm.h0_null.detach().cpu().to(torch.bfloat16).contiguous()
            tensors["ctx.meta"] = torch.tensor([float(cm.ctx_mode)], dtype=torch.float32)

        for key in sorted(self.embed_reshapers.keys(), key=int):
            el = int(key)
            em = self.embed_reshapers[key]
            assert isinstance(em, EmbedReshaperModule)
            prefix = f"embed_L{el}."
            for k in EMBED_RESHAPER_KEYS:
                tensors[f"{prefix}{k}"] = getattr(em, k).detach().cpu().to(torch.bfloat16).contiguous()
            if em.fc1_ctx_w is not None:
                tensors[f"{prefix}fc1_ctx_w"] = em.fc1_ctx_w.detach().cpu().to(torch.bfloat16).contiguous()
            tensors[f"{prefix}meta"] = em.meta_tensor().cpu().contiguous()

        metadata = dict(self.source_metadata)
        is_v2 = self.ctx_mod is not None or any(
            isinstance(m, EmbedReshaperModule) and m.has_ctx for m in self.embed_reshapers.values()
        )
        metadata["format"] = "pt"
        metadata["architecture"] = "ShadowRecurDepthAttn"
        metadata["schema"] = (
            "hyperflare.shadow_recur_depth_attn.v2" if is_v2 else "hyperflare.shadow_recur_depth_attn.v1"
        )
        metadata["num_moe_layers"] = str(self.cfg.num_layers)
        metadata["num_experts"] = str(self.cfg.num_experts)
        metadata["hidden_size"] = str(self.cfg.hidden_size)
        metadata["top_k"] = str(self.cfg.top_k)
        metadata["d_model"] = str(self.cfg.d_model)
        metadata["lora_rank"] = str(self.cfg.lora_rank)
        metadata["expert_embed_dim"] = str(self.cfg.expert_embed_dim)
        metadata["depth_attn_dim"] = str(self.cfg.depth_attn_dim)
        metadata["depth_attn_heads"] = str(SHADOW_ATTN_HEADS)
        metadata["k_dma"] = str(self.cfg.k_dma)
        metadata["k_nvme"] = str(self.cfg.k_nvme)
        metadata["router_kind"] = metadata.get("router_kind", SCORE_MODE_TO_ROUTER_KIND[self.cfg.score_mode])
        metadata["calibration"] = "row_relative_top_k_margin_platt"
        if self.embed_reshapers:
            metadata["embed_reshaper_layers"] = ",".join(sorted(self.embed_reshapers.keys(), key=int))
            metadata["embed_reshaper_rank"] = str(self.cfg.embed_rank)
        if self.ctx_mod is not None:
            metadata["ctx_mode"] = str(self.ctx_mod.ctx_mode)
            metadata["ctx_rank"] = str(self.ctx_mod.ctx_rank)
        return tensors, metadata

    def export_v2_safetensors(
        self,
        out_path: str | Path,
        *,
        include_knapsack: bool = True,
        validate: bool = True,
        validator: Any = None,
    ) -> Path:
        """Write a complete self-contained safetensors checkpoint and validate its contract."""
        tensors, metadata = self.to_state_dict_safetensors(include_knapsack=include_knapsack)
        if validate:
            val_fn = validator or _resolve_validate_offload_checkpoint()
            val_fn(
                tensors,
                num_layers=self.cfg.num_layers,
                num_experts=self.cfg.num_experts,
                hidden_size=self.cfg.hidden_size,
                require_shadow_recur=True,
            )
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(dst), metadata=metadata)
        return dst


def _recipes_validator_supports_v2(fn: Any) -> bool:
    """Return True iff an imported validate_offload_checkpoint supports Stage-2 ctx.* tensors."""
    import inspect

    try:
        return "ctx.meta" in inspect.getsource(fn)
    except Exception:
        return False


def _resolve_validate_offload_checkpoint():
    """Import Stage-2 validate_offload_checkpoint from hyperflare_recipes if available.

    Falls back to validate_offload_checkpoint_standalone when hyperflare_recipes is not
    installed or is an upstream v1-only build without Stage-2 ctx.* support.
    """
    try:
        from hyperflare_recipes.components.tiered_moe_offload import validate_offload_checkpoint

        if _recipes_validator_supports_v2(validate_offload_checkpoint):
            return validate_offload_checkpoint
    except Exception:
        pass
    return validate_offload_checkpoint_standalone


def validate_offload_checkpoint_standalone(
    raw: Mapping[str, Tensor],
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int,
    require_shadow_recur: bool = True,
) -> dict[str, int]:
    """Standalone exact mirror of hyperflare_recipes validate_offload_checkpoint for CPU-only envs."""
    def _expect_shape(key: str, expected: tuple[int, ...]) -> None:
        actual = tuple(raw[key].shape)
        if actual != expected:
            raise ValueError(f"predictor checkpoint tensor {key!r} has shape {actual}, expected {expected}")

    allowed_keys: set[str] = {
        "knapsack.layer_weights",
        "knapsack.priority_order",
        "predictor.k_dma",
        "predictor.k_nvme",
    }
    if "knapsack.layer_weights" in raw:
        _expect_shape("knapsack.layer_weights", (num_layers,))
    if "knapsack.priority_order" in raw:
        _expect_shape("knapsack.priority_order", (num_layers, num_experts))
    for hk in ("predictor.k_dma", "predictor.k_nvme"):
        if hk in raw and raw[hk].numel() < 1:
            raise ValueError(f"predictor checkpoint tensor {hk!r} must have at least 1 element")
    if not require_shadow_recur:
        return {"d_model": 0, "e_dim": 0, "d_attn": 0, "max_embed_r": 0}

    missing_shared = [k for k in SHADOW_SHARED_KEYS if k not in raw]
    if missing_shared:
        raise ValueError(f"missing shared tensors: {missing_shared[:5]}")
    allowed_keys.update(SHADOW_SHARED_KEYS)

    d_model = int(raw["shared.p_in"].shape[0])
    _expect_shape("shared.p_in", (d_model, hidden_size))
    e_dim = int(raw["shared.e_up"].shape[1])
    _expect_shape("shared.e_up", (d_model, e_dim))
    for k in ("shared.gru_ns", "shared.gru_nu", "shared.gru_gz_b", "shared.gru_gr_b", "shared.gru_gc_b", "shared.da_nw"):
        _expect_shape(k, (d_model,))
    for k in ("shared.gru_gz_w", "shared.gru_gr_w", "shared.gru_gc_w"):
        _expect_shape(k, (d_model, 2 * d_model))
    _expect_shape("shared.da_qw", (SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_kvw", (2 * SHADOW_ATTN_DIM, d_model))
    _expect_shape("shared.da_ow", (d_model, SHADOW_ATTN_DIM))
    for prefix in ("shared.b0", "shared.b1", "shared.b2", "shared.b3", "shared.nv"):
        for suf in ("nw", "gb", "ub"):
            _expect_shape(f"{prefix}.{suf}", (d_model,))
        for suf in ("gw", "uw", "dw"):
            _expect_shape(f"{prefix}.{suf}", (d_model, d_model))

    for l in range(num_layers - 1):
        for k in SHADOW_LAYER_REQUIRED_KEYS:
            if f"L{l}.{k}" not in raw:
                raise ValueError(f"missing L{l}.{k}")
        allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_REQUIRED_KEYS)
        allowed_keys.add(f"L{l}.meta")
        r_in = int(raw[f"L{l}.lora_a"].shape[0])
        _expect_shape(f"L{l}.lora_a", (r_in, hidden_size))
        _expect_shape(f"L{l}.lora_b", (d_model, r_in))
        _expect_shape(f"L{l}.p_in_b", (d_model,))
        _expect_shape(f"L{l}.e_emb", (num_experts, e_dim))
        _expect_shape(f"L{l}.film_g", (4, d_model))
        _expect_shape(f"L{l}.film_b", (4, d_model))
        _expect_shape(f"L{l}.q_dma_w", (num_experts, d_model))
        _expect_shape(f"L{l}.q_dma_b", (num_experts,))
        nvme_present = [k for k in SHADOW_LAYER_NVME_KEYS if f"L{l}.{k}" in raw]
        if nvme_present:
            if len(nvme_present) != len(SHADOW_LAYER_NVME_KEYS):
                raise ValueError(f"partial NVMe tensors for L{l}")
            allowed_keys.update(f"L{l}.{k}" for k in SHADOW_LAYER_NVME_KEYS)
            _expect_shape(f"L{l}.nv_film_g", (d_model,))
            _expect_shape(f"L{l}.nv_film_b", (d_model,))
            _expect_shape(f"L{l}.q_nvme_w", (num_experts, d_model))
            _expect_shape(f"L{l}.q_nvme_b", (num_experts,))

    max_embed_r = 0
    for el in (0, 1, 2, 3):
        prefix = f"embed_L{el}."
        if not any(k.startswith(prefix) for k in raw):
            continue
        allowed_keys.update(f"{prefix}{k}" for k in EMBED_RESHAPER_KEYS)
        allowed_keys.add(f"{prefix}meta")
        allowed_keys.add(f"{prefix}fc1_ctx_w")
        r_e = int(raw[f"{prefix}fc1_w"].shape[0])
        _expect_shape(f"{prefix}fc1_w", (r_e, hidden_size))
        _expect_shape(f"{prefix}fc1_b", (r_e,))
        _expect_shape(f"{prefix}fc2_w", (num_experts, r_e))
        _expect_shape(f"{prefix}fc2_b", (num_experts,))
        if f"{prefix}fc1_ctx_w" in raw:
            _expect_shape(f"{prefix}fc1_ctx_w", (r_e, hidden_size))
        max_embed_r = max(max_embed_r, r_e)

    if any(k.startswith("ctx.") for k in raw):
        for ck in SHADOW_CTX_KEYS:
            if ck not in raw:
                raise ValueError(f"missing {ck}")
        allowed_keys.update(SHADOW_CTX_KEYS)
        allowed_keys.update(SHADOW_CTX_OPTIONAL_KEYS)
        _expect_shape("ctx.norm_w", (hidden_size,))
        ctx_r = int(raw["ctx.fc1_w"].shape[0])
        _expect_shape("ctx.fc1_w", (ctx_r, hidden_size))
        _expect_shape("ctx.fc1_b", (ctx_r,))
        _expect_shape("ctx.fc2_w", (d_model, ctx_r))
        _expect_shape("ctx.fc2_b", (d_model,))
        for opt_vec in ("ctx.h0_gate", "ctx.h0_null"):
            if opt_vec in raw:
                _expect_shape(opt_vec, (d_model,))
        if "ctx.meta" in raw:
            raw_mode = float(raw["ctx.meta"].float().reshape(-1)[0].item())
            if raw_mode not in (0.0, 1.0, 2.0):
                raise ValueError(f"invalid ctx_mode {raw_mode}")

    unexpected = sorted(set(raw.keys()) - allowed_keys)
    if unexpected:
        raise ValueError(f"unexpected tensors: {unexpected[:5]}")
    return {"d_model": d_model, "e_dim": e_dim, "d_attn": SHADOW_ATTN_DIM, "max_embed_r": max_embed_r}
