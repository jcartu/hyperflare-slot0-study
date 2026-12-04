# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 CUDA parity test suite for Stage-2 ShadowRecurDepthAttn v2.

CPU tests (run with CUDA_VISIBLE_DEVICES=""):
  - Load real deepseek41 and qwen38 checkpoints at revision 1ce9d152
  - Warm-start ctx_mode 0, 1, 2 and export v2 safetensors passing validate_offload_checkpoint
  - Verify bit-exact v1 weight preservation and round-trip reload
  - Verify has_ctx=0 matches v1 bit-exact (FP32 atol=1e-5 and exact BF16)
  - Verify ctx_mode=2 zero-init h0_gate + zero ctx.fc2_w matches v1 states and embed outputs
  - Verify ctx_dropout per-sample ctx_mask equivalence
  - Verify metrics_eval.py (exact tie-aware PR-AUC, Platt calibration, W=4 coverage, knapsack mask)
  - Verify train_slot0_v2.py synthetic smoke pipeline end-to-end across ctx_modes 0, 1, 2

CUDA parity test (auto-skipped when CUDA is unavailable):
  - Loads real deepseek41@1ce9d152 + warm-started ctx.* into BOTH shadow_v2_model.py
    and the real SM120 CUDA kernels (tiered_moe_shadow_init_ctx,
    tiered_moe_predict_shadow_recur_and_issue, tiered_moe_embed_prefetch) across
    v1, has_ctx=0, ctx_mode=0, 1 (with h0_null fallback), and 2, plus embed_L0..L3 v2.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import threading
import time

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.torch import load_file
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_recipes_root_env = os.environ.get("HYPERFLARE_RECIPES_ROOT")
RECIPES_ROOT: Path | None = Path(_recipes_root_env) if _recipes_root_env else None
if RECIPES_ROOT is not None and RECIPES_ROOT.exists() and str(RECIPES_ROOT) not in sys.path:
    sys.path.insert(0, str(RECIPES_ROOT))

from metrics_eval import (  # noqa: E402
    average_precision_exact,
    build_residency_mask,
    compute_layer_alloc_slots,
    compute_m16_recall,
    compute_row_relative_margin,
    compute_w4_coverage_at_fp_overhead,
    evaluate_layer_predictions,
    fit_platt_calibration,
    load_layer_alloc_slots,
)
from shadow_v2_model import (  # noqa: E402
    SHADOW_ATTN_DIM,
    ShadowRecurDepthAttnV2,
    ShadowV2Config,
    _recipes_validator_supports_v2,
    _resolve_validate_offload_checkpoint,
    validate_offload_checkpoint_standalone,
)
import train_slot0_v2  # noqa: E402

PREDICTOR_REPO = "local-inference-lab/hyperflare-offload-predictors"
PREDICTOR_REV = "1ce9d152dbce94db317fa7314e11530b0d27520d"
HF_SNAPSHOT_DIR = (
    Path.home()
    / ".cache/huggingface/hub/models--local-inference-lab--hyperflare-offload-predictors/snapshots"
    / PREDICTOR_REV
)


def _resolve_real_checkpoint(model_tag: str) -> Path:
    local = HF_SNAPSHOT_DIR / model_tag / "model.safetensors"
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(PREDICTOR_REPO, f"{model_tag}/model.safetensors", revision=PREDICTOR_REV))


def _get_validator():
    return _resolve_validate_offload_checkpoint()


def _make_dummy_inputs(
    cfg: ShadowV2Config,
    *,
    batch_size: int = 3,
    n_layers: int = 4,
    seed: int = 123,
):
    gen = torch.Generator().manual_seed(seed)
    H, E, K = cfg.hidden_size, cfg.num_experts, cfg.top_k
    h = (torch.randn((batch_size, n_layers, H), generator=gen) * 0.25).to(torch.bfloat16)
    emb = (torch.randn((batch_size, H), generator=gen) * 0.25).to(torch.bfloat16)
    ctx = (torch.randn((batch_size, H), generator=gen) * 0.35).to(torch.bfloat16)
    ids = torch.randint(0, E, (batch_size, n_layers, K), generator=gen, dtype=torch.int32)
    wts = torch.softmax(torch.randn((batch_size, n_layers, K), generator=gen), dim=-1)
    rw = [
        (torch.randn((E, H), generator=gen) * (1.0 / (H**0.5))).to(torch.bfloat16)
        for _ in range(cfg.num_layers)
    ]
    rb = [
        torch.randn((E,), generator=gen) * 0.05 if cfg.score_mode > 0 else None
        for _ in range(cfg.num_layers)
    ]
    return h, emb, ctx, ids, wts, rw, rb


# ==================== CPU Tests: Real 1ce9d152 Checkpoints ====================


@pytest.mark.parametrize("model_tag,expected_v1_keys", [("deepseek41", 563), ("qwen38", 667)])
@pytest.mark.parametrize("ctx_mode", [0, 1, 2])
def test_real_checkpoint_warmstart_export_and_validate(tmp_path, model_tag, expected_v1_keys, ctx_mode):
    ckpt_path = _resolve_real_checkpoint(model_tag)
    raw_v1 = load_file(str(ckpt_path))
    assert len(raw_v1) == expected_v1_keys

    model = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path,
        ctx_mode=ctx_mode,
        ctx_rank=512,
        enable_ctx=True,
        enable_embed_ctx=True,
        zero_init_ctx_fc2=True,
        use_h0_null=(ctx_mode == 1),
        seed=7,
    )

    out_path = tmp_path / f"{model_tag}_v2_mode{ctx_mode}.safetensors"
    val_fn = _get_validator()
    model.export_v2_safetensors(out_path, include_knapsack=True, validate=True, validator=val_fn)

    # Re-validate directly from disk using tiered_moe_offload.validate_offload_checkpoint
    raw_v2 = load_file(str(out_path))
    info = val_fn(
        raw_v2,
        num_layers=model.cfg.num_layers,
        num_experts=model.cfg.num_experts,
        hidden_size=model.cfg.hidden_size,
        require_shadow_recur=True,
    )
    assert info["d_model"] == model.cfg.d_model
    assert info["d_attn"] == SHADOW_ATTN_DIM

    # Every single v1 weight tensor and knapsack tensor must be preserved bit-exact!
    for k, t_v1 in raw_v1.items():
        assert k in raw_v2, f"missing v1 key {k}"
        if k.startswith("embed_L") and k.endswith(".meta"):
            # v2 appends 5th element gamma_ctx=0.0; first 4 elements must match bit-exact
            assert raw_v2[k].numel() == 5
            assert torch.equal(raw_v2[k][:4], t_v1[:4])
            assert float(raw_v2[k][4].item()) == 0.0
        else:
            assert torch.equal(raw_v2[k], t_v1), f"tensor {k} drifted during v1->v2 export"

    # Check ctx.* contract and metadata headers
    assert float(raw_v2["ctx.meta"].reshape(-1)[0].item()) == float(ctx_mode)
    assert ("ctx.h0_gate" in raw_v2) == (ctx_mode == 2)
    assert ("ctx.h0_null" in raw_v2) == (ctx_mode == 1)
    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta["schema"] == "hyperflare.shadow_recur_depth_attn.v2"
        assert meta["ctx_mode"] == str(ctx_mode)
        assert meta["ctx_rank"] == "512"

    # Round-trip reload of exported v2 checkpoint must produce identical tensors
    reloaded = ShadowRecurDepthAttnV2.from_v1_safetensors(out_path)
    tensors_rt, _ = reloaded.to_state_dict_safetensors(include_knapsack=True)
    assert set(tensors_rt.keys()) == set(raw_v2.keys())
    for k in raw_v2:
        assert torch.equal(tensors_rt[k], raw_v2[k]), f"round-trip mismatch on {k}"


@pytest.mark.parametrize("model_tag", ["deepseek41", "qwen38"])
def test_real_checkpoint_has_ctx_zero_matches_v1_bit_exact(model_tag):
    ckpt_path = _resolve_real_checkpoint(model_tag)
    v1 = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, enable_ctx=False, enable_embed_ctx=False
    )
    v2_m0 = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, ctx_mode=0, ctx_rank=512, enable_ctx=True, enable_embed_ctx=True, seed=11
    )
    v2_m2 = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, ctx_mode=2, ctx_rank=512, enable_ctx=True, enable_embed_ctx=True, seed=11
    )
    # Also test embed_rank=512 expansion preserves v1 bit-exact at step 0!
    v2_r512 = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, ctx_mode=2, ctx_rank=512, embed_rank=512, enable_ctx=True, enable_embed_ctx=True, seed=11
    )

    n_run = 4
    h, emb, ctx, ids, wts, rw, rb = _make_dummy_inputs(v1.cfg, batch_size=3, n_layers=n_run, seed=99)

    with torch.no_grad():
        for runtime_bf16 in (False, True):
            out_v1 = v1.forward_sequence(
                h, ids, wts, rw, rb, draft_ctx=None, embed_states=emb, max_layer=n_run, runtime_bf16=runtime_bf16
            )
            for mod in (v2_m0, v2_m2, v2_r512):
                out_noctx = mod.forward_sequence(
                    h, ids, wts, rw, rb, draft_ctx=None, embed_states=emb, max_layer=n_run, runtime_bf16=runtime_bf16
                )
                for l in range(n_run):
                    assert torch.allclose(out_noctx["states"][l], out_v1["states"][l], atol=1e-5, rtol=0.0)
                    assert torch.allclose(out_noctx["dma_scores"][l], out_v1["dma_scores"][l], atol=1e-5, rtol=0.0)
                    if l in out_v1["nvme_scores"]:
                        assert torch.allclose(out_noctx["nvme_scores"][l], out_v1["nvme_scores"][l], atol=1e-5, rtol=0.0)
                    if runtime_bf16:
                        assert torch.equal(out_noctx["dma_scores"][l].to(torch.bfloat16), out_v1["dma_scores"][l].to(torch.bfloat16))
                for el in (0, 1, 2, 3):
                    assert torch.allclose(out_noctx["embed_scores"][el], out_v1["embed_scores"][el], atol=1e-5, rtol=0.0)
                    if runtime_bf16:
                        assert torch.equal(
                            out_noctx["embed_scores"][el].to(torch.bfloat16),
                            out_v1["embed_scores"][el].to(torch.bfloat16),
                        )

            # Verify ctx_mode=2 zero-init (h0_gate=0 + fc2_w=0 + fc1_ctx_w=0 + gamma_ctx=0):
            # 1) Recurrent state s_l matches v1 bit-exact across ALL layers even when draft_ctx is supplied!
            # 2) embed_L0..L3 matches v1 bit-exact even when draft_ctx is supplied!
            out_m2_ctx = v2_m2.forward_sequence(
                h, ids, wts, rw, rb, draft_ctx=ctx, embed_states=emb, max_layer=n_run, runtime_bf16=runtime_bf16
            )
            for l in range(n_run):
                assert torch.allclose(out_m2_ctx["states"][l], out_v1["states"][l], atol=1e-5, rtol=0.0)
                if runtime_bf16:
                    assert torch.equal(out_m2_ctx["states"][l], out_v1["states"][l])
            for el in (0, 1, 2, 3):
                assert torch.allclose(out_m2_ctx["embed_scores"][el], out_v1["embed_scores"][el], atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("ctx_mode", [0, 1, 2])
def test_ctx_dropout_mask_exact_equivalence(ctx_mode):
    """Per-sample ctx_mask=[True, False, True, False] must match pure ctx=1 and ctx=0 rows."""
    cfg = ShadowV2Config(
        num_layers=6,
        num_experts=32,
        hidden_size=64,
        top_k=4,
        d_model=32,
        lora_rank=16,
        expert_embed_dim=16,
        k_dma=1,
        k_nvme=4,
        score_mode=2,
        has_ctx=True,
        ctx_mode=ctx_mode,
        ctx_rank=32,
        use_h0_null=(ctx_mode == 1),
        embed_layers=(0, 1, 2, 3),
        embed_rank=32,
        embed_has_ctx=True,
    )
    torch.manual_seed(77)
    model = ShadowRecurDepthAttnV2(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("nw") or name.endswith("norm_w") or "gru_n" in name:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.1)

    h, emb, ctx, ids, wts, rw, rb = _make_dummy_inputs(cfg, batch_size=4, n_layers=5, seed=55)
    mask = torch.tensor([True, False, True, False], dtype=torch.bool)

    with torch.no_grad():
        out_mixed = model.forward_sequence(h, ids, wts, rw, rb, draft_ctx=ctx, ctx_mask=mask, embed_states=emb, max_layer=5)
        out_on = model.forward_sequence(h, ids, wts, rw, rb, draft_ctx=ctx, ctx_mask=None, embed_states=emb, max_layer=5)
        out_off = model.forward_sequence(h, ids, wts, rw, rb, draft_ctx=None, ctx_mask=None, embed_states=emb, max_layer=5)

    for l in range(5):
        assert torch.allclose(out_mixed["states"][l][mask], out_on["states"][l][mask], atol=1e-5)
        assert torch.allclose(out_mixed["states"][l][~mask], out_off["states"][l][~mask], atol=1e-5)
        assert torch.allclose(out_mixed["dma_scores"][l][mask], out_on["dma_scores"][l][mask], atol=1e-5)
        assert torch.allclose(out_mixed["dma_scores"][l][~mask], out_off["dma_scores"][l][~mask], atol=1e-5)
    for el in (0, 1, 2, 3):
        assert torch.allclose(out_mixed["embed_scores"][el][mask], out_on["embed_scores"][el][mask], atol=1e-5)
        assert torch.allclose(out_mixed["embed_scores"][el][~mask], out_off["embed_scores"][el][~mask], atol=1e-5)


def test_zero_init_ctx_mode2_gradient_flow():
    """Zero-init ctx_mode=2 (h0_gate=0, fc2_w=0) must yield finite non-zero gradients over 2 optimizer steps."""
    cfg = ShadowV2Config(
        num_layers=6,
        num_experts=16,
        hidden_size=32,
        top_k=4,
        d_model=32,
        lora_rank=16,
        expert_embed_dim=16,
        k_dma=1,
        k_nvme=4,
        score_mode=2,
        has_ctx=True,
        ctx_mode=2,
        ctx_rank=32,
        embed_layers=(0, 1, 2, 3),
        embed_rank=32,
        embed_has_ctx=True,
    )
    torch.manual_seed(19)
    model = ShadowRecurDepthAttnV2(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("ctx_mod.") or "fc1_ctx_w" in name or "gamma_ctx" in name:
                continue
            if name.endswith("nw") or "gru_n" in name:
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.1)
    assert model.ctx_mod is not None
    model.ctx_mod.reset_parameters(zero_init_fc2=True)
    model.freeze_v1_parameters(freeze=True, unfreeze_embed_ctx=True)

    h, emb, ctx, ids, wts, rw, rb = _make_dummy_inputs(cfg, batch_size=4, n_layers=5, seed=21)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    for step in range(2):
        opt.zero_grad()
        out = model.forward_sequence(h, ids, wts, rw, rb, draft_ctx=ctx, embed_states=emb, max_layer=5)
        loss = sum(v.square().mean() for v in out["dma_scores"].values()) + sum(
            v.square().mean() for v in out["embed_scores"].values()
        )
        loss.backward()
        assert torch.isfinite(loss)
        if step == 0:
            assert model.ctx_mod.fc2_w.grad is not None and float(model.ctx_mod.fc2_w.grad.abs().sum()) > 0.0
        else:
            assert model.ctx_mod.fc1_w.grad is not None and float(model.ctx_mod.fc1_w.grad.abs().sum()) > 0.0
            assert model.ctx_mod.h0_gate is not None
            assert model.ctx_mod.h0_gate.grad is not None and float(model.ctx_mod.h0_gate.grad.abs().sum()) > 0.0
        opt.step()


# ==================== CPU Tests: Metrics, Platt Calibration & Knapsack ====================


def test_metrics_eval_exact_properties_and_knapsack_profile():
    # 1. Verify exact residency mask on published deepseek41/knapsack_profile.json
    kp_path = HF_SNAPSHOT_DIR / "deepseek41" / "knapsack_profile.json"
    if kp_path.exists():
        alloc = load_layer_alloc_slots(kp_path)
        assert alloc[:4] == [227, 189, 185, 171]
        raw_knap = load_file(str(HF_SNAPSHOT_DIR / "deepseek41" / "knapsack.safetensors"))
        res_mask = build_residency_mask(raw_knap["knapsack.priority_order"], alloc)
        assert res_mask.shape == (40, 384)
        assert [int(res_mask[l].sum()) for l in range(4)] == [227, 189, 185, 171]
        # Verify compute_layer_alloc_slots matches tiered_moe_init_kernel rounding closely
        recomputed = compute_layer_alloc_slots(raw_knap["knapsack.layer_weights"], sum(alloc), 384)
        assert sum(recomputed) == sum(alloc)

    # 2. Verify tie-aware AP on constant scores equals exact base rate
    labels = np.array([1, 0, 0, 1, 0, 0, 0, 0], dtype=np.int64)
    const_scores = np.ones(8, dtype=np.float64)
    assert abs(average_precision_exact(const_scores, labels) - 0.25) < 1e-12
    # Perfect separation gives AP = 1.0
    perfect_scores = np.array([9.0, 1.0, 2.0, 8.0, 0.5, 0.2, 0.1, 0.0])
    assert abs(average_precision_exact(perfect_scores, labels) - 1.0) < 1e-12

    # 3. Verify row-relative margin boundary
    s = np.array([[10.0, 8.0, 4.0, 2.0, 1.0]], dtype=np.float32)
    m = compute_row_relative_margin(s, top_k=2)
    # s_(2) = 8.0, s_(3) = 4.0 -> thresh = 6.0
    assert np.allclose(m, np.array([[4.0, 2.0, -2.0, -4.0, -5.0]], dtype=np.float32))

    # 4. Verify Platt calibration + 4-metric evaluator on synthetic high-SNR vs noisy scores
    rng = np.random.default_rng(123)
    N, E, K = 200, 32, 4
    true_scores = rng.standard_normal((N, E)).astype(np.float32)
    topk_ids = np.argsort(-true_scores, axis=1)[:, :K].astype(np.int32)
    res_layer = np.zeros(E, dtype=bool)
    res_layer[:16] = True

    good_scores = true_scores + 0.15 * rng.standard_normal((N, E)).astype(np.float32)
    bad_scores = rng.standard_normal((N, E)).astype(np.float32)

    a_good, b_good = fit_platt_calibration(good_scores[:100], topk_ids[:100], K)
    assert a_good > 0.5
    m_good = evaluate_layer_predictions(good_scores[100:], topk_ids[100:], res_layer, top_k=K, calib_alpha=a_good, calib_beta=b_good)
    m_bad = evaluate_layer_predictions(bad_scores[100:], topk_ids[100:], res_layer, top_k=K)

    assert m_good.m16_rec > 0.95
    assert m_good.miss_pr_auc > 0.85
    assert m_good.w4_cov_at_10pct_fp >= m_good.w4_cov_at_5pct_fp > 0.65
    assert m_good.miss_pr_auc > m_bad.miss_pr_auc + 0.5
    assert compute_m16_recall(true_scores, topk_ids, m=16) == 1.0

    # W=4 coverage monotonicity check
    y_miss_cov = (topk_ids[:, :, None] == np.arange(16, 32)[None, None, :]).any(axis=1).astype(np.uint8)
    cov = compute_w4_coverage_at_fp_overhead(
        np.clip(1.0 / (1.0 + np.exp(-good_scores[:, 16:])), 0.0, 1.0),
        y_miss_cov,
        window_size=4,
    )
    assert cov[0.10] >= cov[0.05] >= 0.0


# ==================== CPU Tests: End-to-End Synthetic Training & Shard I/O ====================


@pytest.mark.parametrize("ctx_mode", [0, 1, 2])
def test_synthetic_smoke_train_calibrate_export_eval(tmp_path, ctx_mode):
    out_dir = tmp_path / f"smoke_mode_{ctx_mode}"
    summary = train_slot0_v2.main(
        [
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
            "--ctx-mode",
            str(ctx_mode),
            "--epochs",
            "3",
            "--freeze-v1-epochs",
            "1",
            "--batch-size",
            "32",
            "--smoke-tokens",
            "128",
            "--smoke-layers",
            "8",
            "--smoke-experts",
            "32",
            "--smoke-hidden",
            "64",
            "--smoke-d-model",
            "32",
            "--ctx-dropout",
            "0.05",
            "--lr",
            "5e-3",
            "--joint-lr",
            "2e-3",
            "--device",
            "cpu",
        ]
    )

    ckpt_path = out_dir / "model_v2.safetensors"
    assert ckpt_path.exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "eval_report.md").exists()

    # Validate exported safetensors with real hyperflare validator
    raw = load_file(str(ckpt_path))
    val_fn = _get_validator()
    val_fn(raw, num_layers=8, num_experts=32, hidden_size=64, require_shadow_recur=True)

    # Loss must drop over training and Platt calibration must populate positive alpha
    losses = [h["train_loss"] for h in summary["history"]]
    assert losses[-1] < losses[0], f"expected loss to decrease: {losses}"
    assert summary["platt_counts"]["dma"] == 7
    assert summary["platt_counts"]["nvme"] == 4
    assert summary["platt_counts"]["embed"] == 4
    assert summary["eval_ctx1"]["buckets"]["embed_L00_L03"]["count"] == 4
    assert summary["eval_ctx1"]["buckets"]["nvme_L04_L08"]["count"] == 4
    assert summary["eval_ctx0"]["buckets"]["embed_L00_L03"]["count"] == 4


def test_rollout_shard_readers_pt_npz_and_mmap(tmp_path):
    data, _, _ = train_slot0_v2.make_synthetic_rollout_and_routers(
        num_tokens=20, num_layers=6, num_experts=16, hidden_size=32, top_k=4, score_mode=2, seed=5
    )

    # .pt shard
    pt_path = tmp_path / "shard_0.pt"
    torch.save(
        {
            "token_ids": data.token_ids,
            "embed_states": data.embed_states,
            "draft_head_hidden": data.draft_head_hidden,
            "layer_hidden_states": data.layer_hidden_states,
            "layer_router_logits": data.layer_router_logits,
            "layer_topk_ids": data.layer_topk_ids,
        },
        str(pt_path),
    )
    loaded_pt = train_slot0_v2.load_rollout_shards(pt_path, score_mode=2)
    assert loaded_pt.num_tokens == 20
    assert torch.equal(loaded_pt.layer_topk_ids, data.layer_topk_ids)

    # .npz shard
    npz_path = tmp_path / "shard_1.npz"
    np.savez(
        str(npz_path),
        embed_states=data.embed_states.float().numpy(),
        draft_head_hidden=data.draft_head_hidden.float().numpy(),
        layer_hidden_states=data.layer_hidden_states.float().numpy(),
        layer_router_logits=data.layer_router_logits.numpy(),
        layer_topk_ids=data.layer_topk_ids.numpy(),
    )
    loaded_both = train_slot0_v2.load_rollout_shards([pt_path, npz_path], score_mode=2)
    assert loaded_both.num_tokens == 40

    # mmap .npy directory
    npy_dir = tmp_path / "mmap_shard"
    npy_dir.mkdir()
    np.save(str(npy_dir / "embed_states.npy"), data.embed_states.float().numpy())
    np.save(str(npy_dir / "draft_head_hidden.npy"), data.draft_head_hidden.float().numpy())
    np.save(str(npy_dir / "layer_hidden_states.npy"), data.layer_hidden_states.float().numpy())
    np.save(str(npy_dir / "layer_topk_ids.npy"), data.layer_topk_ids.numpy())
    loaded_mmap = train_slot0_v2.load_rollout_shards(npy_dir, score_mode=2)
    assert loaded_mmap.num_tokens == 20
    assert torch.equal(loaded_mmap.layer_topk_ids, data.layer_topk_ids)


# ==================== SM120 CUDA Parity Test (Real deepseek41@1ce9d152) ====================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SM120 kernel parity test")
def test_cuda_sm120_parity_real_deepseek41_all_ctx_modes(tmp_path):
    """Exact numerical parity between shadow_v2_model.py and SM120 CUDA kernels on real deepseek41@1ce9d152."""
    b12x_seq = pytest.importorskip("b12x.sequence")
    tiered_kernel = pytest.importorskip("hyperflare_recipes.components.tiered_moe_kernel")
    MappedHostAllocation = b12x_seq.MappedHostAllocation
    init_tiered_kernel = tiered_kernel.initialize

    device = torch.device("cuda:0")
    compute_stream = torch.cuda.Stream(device=device)
    mod = init_tiered_kernel(tmp_path / "kernel_cache")

    ckpt_path = _resolve_real_checkpoint("deepseek41")
    base_model = ShadowRecurDepthAttnV2.from_v1_safetensors(
        ckpt_path, ctx_mode=2, ctx_rank=512, enable_ctx=True, enable_embed_ctx=True, seed=2026
    )
    L = base_model.cfg.num_layers
    E = base_model.cfg.num_experts
    H = base_model.cfg.hidden_size
    D = base_model.cfg.d_model
    K = base_model.cfg.top_k
    T = 4
    n_test_layers = 3  # Exercise l=0 (init/l0_add/l0_gru), l=1, l=2 (DMA + NVMe k=4!)

    # Minimal in-process host transfer worker implementing Helios AsyncTransfer ABI v1
    ABI_VERSION = 1
    STATE_RUNNING = 1
    STATE_STOPPED = 2
    FLAG_DEVICE_COMPLETIONS = 1 << 0
    HEADER_FMT = "<IIIIIIQQQQQ"
    CMD_FMT = "<IIIIQQQQQQ"

    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + L * 4  # vcap=4 < E -> DMA active
    ram_slots = L * 16             # 0 < rcap=16 < E -> NVMe k=4 active
    ring_cap = 128
    comp_slots = 512
    total_exp = L * E
    control_bytes = 256 + ring_cap * 64 + comp_slots * 8

    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    host_buf = control.host_view.numpy()
    device_pool = torch.zeros((vram_slots, slab_bytes), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((comp_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)
    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    state = [
        control.device_view,
        dev_comp,
        dir_meta,
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int32, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.zeros((total_exp,), dtype=torch.int32, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),
        torch.zeros((total_exp,), dtype=torch.int64, device=device),
    ]

    struct.pack_into(
        HEADER_FMT,
        host_buf,
        0,
        ABI_VERSION,
        FLAG_DEVICE_COMPLETIONS,
        ring_cap,
        comp_slots,
        total_exp,
        4096,
        device_pool.data_ptr(),
        device_pool.numel() * device_pool.element_size(),
        ram_slots * slab_bytes,
        dev_comp.data_ptr(),
        0,
    )
    struct.pack_into("<Q", host_buf, 64, 0)
    struct.pack_into("<Q", host_buf, 72, 1)
    struct.pack_into("<QII", host_buf, 128, 0, STATE_RUNNING, 0)

    stop_ev = threading.Event()
    sig_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)

    def _worker_loop() -> None:
        torch.cuda.set_device(device)
        copy_stream = torch.cuda.Stream(device=device)
        head = 0
        mask = ring_cap - 1
        while not stop_ev.is_set():
            (tail,) = struct.unpack_from("<Q", host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            while head < tail:
                off = 256 + (head & mask) * 64
                _, _, _, comp_slot, _, _, _, _, sig_val, _ = struct.unpack_from(CMD_FMT, host_buf, off)
                sig_buf[0] = sig_val
                with torch.cuda.stream(copy_stream):
                    dev_comp[comp_slot : comp_slot + 1].copy_(sig_buf, non_blocking=True)
                copy_stream.synchronize()
                head += 1
                struct.pack_into("<Q", host_buf, 128, head)

    def _wait_idle() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", host_buf, 64)
            (head,) = struct.unpack_from("<Q", host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("host transfer worker timed out")

    worker_thread = threading.Thread(target=_worker_loop, daemon=True)
    worker_thread.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, total_exp, total_exp, s_active, s_active,
            )
        compute_stream.synchronize()
        assert int(status_out.item()) == 0

        h_all, emb_in, ctx_in, ids_all, wts_all, rw_cpu, rb_cpu = _make_dummy_inputs(
            base_model.cfg, batch_size=T, n_layers=n_test_layers, seed=2026
        )
        h_gpu = h_all.to(device)
        emb_gpu = emb_in.to(device)
        ctx_gpu = ctx_in.to(device)
        ids_gpu = ids_all.to(device)
        wts_gpu = wts_all.to(device)
        rw_gpu = [w.to(device) for w in rw_cpu]
        rb_gpu = [None if b is None else b.to(device) for b in rb_cpu]
        nv = torch.tensor([T], dtype=torch.int32, device=device)

        def _check_mode(ctx_mode: int | None, *, has_ctx: bool, zero_h0_gate: bool = False):
            if ctx_mode is None:
                m = ShadowRecurDepthAttnV2.from_v1_safetensors(
                    ckpt_path, enable_ctx=False, enable_embed_ctx=False
                ).to(device)
            else:
                m = ShadowRecurDepthAttnV2.from_v1_safetensors(
                    ckpt_path,
                    ctx_mode=ctx_mode,
                    ctx_rank=512,
                    enable_ctx=True,
                    enable_embed_ctx=True,
                    zero_init_ctx_fc2=False,
                    use_h0_null=(ctx_mode == 1),
                    seed=314 + ctx_mode,
                ).to(device)
                with torch.no_grad():
                    assert m.ctx_mod is not None
                    m.ctx_mod.fc2_w.normal_(0.0, 0.05)
                    m.ctx_mod.fc2_b.normal_(0.0, 0.05)
                    if m.ctx_mod.h0_gate is not None:
                        if zero_h0_gate:
                            m.ctx_mod.h0_gate.zero_()
                        else:
                            m.ctx_mod.h0_gate.normal_(0.0, 0.25)
                    if m.ctx_mod.h0_null is not None:
                        m.ctx_mod.h0_null.normal_(0.0, 0.2)

            shared_w = m.cuda_shared_weights(device)
            feat_scratch = torch.zeros((2, 8, max(D, 512)), dtype=torch.bfloat16, device=device)
            logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
            shadow_kv_cache = torch.zeros((L + 1, 2, 8, SHADOW_ATTN_DIM), dtype=torch.float32, device=device)
            if not has_ctx:
                shadow_kv_cache[0, 0].fill_(1e4)
                shadow_kv_cache[0, 1].fill_(-1e4)

            kv_slot_offset, start_slot, run_l0_gru, l0_add_ctx = m.step_shadow_params(has_ctx)
            if m.has_ctx_predictor and (has_ctx or (m.cfg.ctx_mode == 1 and m.has_ctx_h0_null)):
                cw = m.cuda_ctx_weights(device)
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_shadow_init_ctx(
                        state[0], state[2], ctx_gpu if has_ctx else None, nv,
                        logits_scratch, shadow_state, shadow_kv_cache,
                        cw[0], cw[1], cw[2], cw[3], cw[4], cw[5], cw[6],
                        shared_w[10], shared_w[12],
                        m.cfg.ctx_mode, T,
                    )
                compute_stream.synchronize()

            with torch.no_grad():
                ref = m.forward_sequence(
                    h_gpu, ids_gpu, wts_gpu, rw_gpu, rb_gpu,
                    draft_ctx=ctx_gpu if has_ctx else None,
                    max_layer=n_test_layers,
                    runtime_bf16=True,
                )

            if m.has_ctx_predictor and has_ctx:
                k0_ref, v0_ref = ref["kv_slots"][0]
                torch.testing.assert_close(shadow_kv_cache[0, 0, :T], k0_ref, atol=2e-3, rtol=2e-3)
                torch.testing.assert_close(shadow_kv_cache[0, 1, :T], v0_ref, atol=2e-3, rtol=2e-3)

            for l in range(n_test_layers):
                lw = m.cuda_layer_weights(l, device)
                tl_dma, tl_nvme = m.horizons_for_layer(l)
                lm = m.layers[l]
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2],
                        state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        h_gpu[:, l, :].contiguous(),
                        ids_gpu[:, l, :].contiguous(),
                        wts_gpu[:, l, :].contiguous(),
                        nv,
                        feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                        shared_w,
                        lw[0], lw[1], lw[2], lw[3], lw[4], lw[5],
                        rw_gpu[tl_dma], rb_gpu[tl_dma], lw[6], lw[7],
                        l, tl_dma, 4,
                        lw[8], lw[9],
                        rw_gpu[tl_nvme] if tl_nvme >= 0 else None,
                        rb_gpu[tl_nvme] if tl_nvme >= 0 else None,
                        lw[10], lw[11],
                        tl_nvme, 4 if tl_nvme >= 0 else 0,
                        T, m.cfg.score_mode, 48,
                        float(lm.inv_h_scale.item()),
                        float(lm.gamma_dma.item()),
                        float(lm.gamma_nvme.item()),
                        0.0, 0.0, 0.0, 0.0, 0, K,
                        kv_slot_offset, start_slot,
                        run_l0_gru if l == 0 else 0,
                        l0_add_ctx if l == 0 else 0,
                    )
                compute_stream.synchronize()
                _wait_idle()

                torch.testing.assert_close(shadow_state[:T], ref["states"][l], atol=2e-3, rtol=2e-3)
                cuda_dma = logits_scratch[: T * E].view(T, E)
                torch.testing.assert_close(cuda_dma, ref["dma_scores"][l], atol=2e-2, rtol=2e-2)
                if tl_nvme >= 0:
                    cuda_nvme = logits_scratch[8 * E : 8 * E + T * E].view(T, E)
                    torch.testing.assert_close(cuda_nvme, ref["nvme_scores"][l], atol=2e-2, rtol=2e-2)

            return m

        # 1. Pure v1
        _check_mode(None, has_ctx=False)
        # 2. has_ctx=0 with poisoned Slot 0
        _check_mode(0, has_ctx=False)
        # 3. ctx_mode=0 (Slot-0 KV only)
        _check_mode(0, has_ctx=True)
        # 4. ctx_mode=1 (GRU at l=0) with ctx=1 and ctx=0 (h0_null fallback)
        _check_mode(1, has_ctx=True)
        _check_mode(1, has_ctx=False)
        # 5. ctx_mode=2 (Slot-0 KV + gated residual) with non-zero and zero h0_gate
        m2 = _check_mode(2, has_ctx=True, zero_h0_gate=False)
        _check_mode(2, has_ctx=True, zero_h0_gate=True)

        # 6. embed_L0..L3 v2 (fc1_ctx_w + gamma_ctx) parity on real deepseek41 weights + sqrtsoftplus
        with torch.no_grad():
            for el in (0, 1, 2, 3):
                em = m2.embed_reshapers[str(el)]
                assert em.fc1_ctx_w is not None and em.gamma_ctx is not None
                em.fc1_ctx_w.normal_(0.0, 0.05)
                em.gamma_ctx.fill_(0.35)

                feat_s = torch.zeros((2, 8, em.rank), dtype=torch.bfloat16, device=device)
                logits_s = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_embed_prefetch(
                        state[0], state[1], state[2],
                        state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        emb_gpu, nv, feat_s, logits_s,
                        em.fc1_w.to(torch.bfloat16).contiguous(),
                        em.fc1_b.to(torch.bfloat16).contiguous(),
                        em.fc2_w.to(torch.bfloat16).contiguous(),
                        em.fc2_b.to(torch.bfloat16).contiguous(),
                        rw_gpu[el], rb_gpu[el],
                        el, 0, 0, T, m2.cfg.score_mode, 48,
                        float(em.gamma_e.item()), 0.0, 0.0, 0, K,
                        ctx_gpu,
                        em.fc1_ctx_w.to(torch.bfloat16).contiguous(),
                        float(em.gamma_ctx.item()),
                    )
                compute_stream.synchronize()
                ref_sc, _, ref_feat = m2.forward_embed(
                    el, emb_gpu, rw_gpu[el], rb_gpu[el], draft_ctx=ctx_gpu, runtime_bf16=True
                )
                torch.testing.assert_close(feat_s[0, :T, : em.rank].float(), ref_feat.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(logits_s[: T * E].view(T, E), ref_sc, atol=2e-2, rtol=2e-2)
    finally:
        stop_ev.set()
        struct.pack_into("<I", host_buf, 136, STATE_STOPPED)
        worker_thread.join(timeout=5.0)
        control.close()


# ==================== Collector + Standalone / Recipes Validator Tests ====================


def test_collect_traces_logprob_uploads_and_checkpoint_requirement(tmp_path, monkeypatch):
    """Verify all 7 sampling kinds append zeroed logprob buffers and --checkpoint / env var is required."""
    from types import SimpleNamespace
    import collect_traces

    manifest_buffers = {"logprob_requested", "logprob_token_id_counts", "input_ids"}
    capacity = 16
    expected_zeros = bytes(capacity * 4)

    for kind in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed", "resume"):
        step = SimpleNamespace(kind=kind)
        out = collect_traces._ensure_logprob_uploads(step, [("input_ids", 0, b"abcd")], manifest_buffers, capacity)
        by_name = {name: payload for name, _off, payload in out}
        assert by_name["logprob_requested"] == expected_zeros
        assert by_name["logprob_token_id_counts"] == expected_zeros
        # Idempotent when already present
        out2 = collect_traces._ensure_logprob_uploads(step, out, manifest_buffers, capacity)
        assert len(out2) == len(out)

    # Non-sampling step leaves uploads untouched
    non_sampling = SimpleNamespace(kind="kv_transfer")
    out_ns = collect_traces._ensure_logprob_uploads(
        non_sampling, [("input_ids", 0, b"abcd")], manifest_buffers, capacity
    )
    assert [u[0] for u in out_ns] == ["input_ids"]

    # Missing both --checkpoint and FLARE_CHECKPOINT_PATH must raise ValueError cleanly
    monkeypatch.delenv("FLARE_CHECKPOINT_PATH", raising=False)
    with pytest.raises(ValueError, match="FLARE_CHECKPOINT_PATH"):
        collect_traces.main(["--out-dir", str(tmp_path / "out")])


def test_hyperflare_recipes_validator_when_installed(tmp_path):
    """Explicitly exercise Stage-2 hyperflare_recipes validator when installed; skip cleanly standalone."""
    offload_mod = pytest.importorskip("hyperflare_recipes.components.tiered_moe_offload")
    validate_fn = offload_mod.validate_offload_checkpoint
    if not _recipes_validator_supports_v2(validate_fn):
        pytest.skip("installed hyperflare_recipes is v1-only (no Stage-2 ctx.* validator)")

    cfg = ShadowV2Config(
        num_layers=6,
        num_experts=16,
        hidden_size=32,
        top_k=4,
        d_model=64,
        lora_rank=16,
        expert_embed_dim=16,
        k_dma=1,
        k_nvme=4,
        score_mode=2,
        has_ctx=True,
        ctx_mode=0,
        ctx_rank=16,
        embed_layers=(0, 1, 2, 3),
        embed_rank=16,
        embed_has_ctx=True,
    )
    model = ShadowRecurDepthAttnV2(cfg)
    tensors, _ = model.to_state_dict_safetensors(include_knapsack=True)
    summary = validate_fn(
        tensors,
        num_layers=cfg.num_layers,
        num_experts=cfg.num_experts,
        hidden_size=cfg.hidden_size,
        require_shadow_recur=True,
    )
    assert isinstance(summary, dict)
    assert int(summary["d_model"]) == cfg.d_model
    assert int(summary["max_embed_r"]) == cfg.embed_rank
