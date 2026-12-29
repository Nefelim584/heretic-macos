# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit and Torch/MLX integration tests for Phase 22 SVDAbliteration upgrades.

Covers oblique LEACE projection, biprojection against good_mean, singular-value
ridge damping, winsorization, per-component bell-curve and separability layer
weighting, extra_rank LoRA sizing, bias projection, and post-sublayer RMSNorm
folding (Gemma 2/3, OLMo 2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import optuna
import pytest
import torch
import torch.linalg as LA
import torch.nn.functional as F
from peft import PeftModel
from pydantic import ValidationError
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
)

from heretic.abliteration_math import (
    compute_abliteration_factors,
    compute_bias_abliteration_delta,
)
from heretic.backends import CpuBackend
from heretic.config import InitOnlySettings, RuntimeKind
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.abliteration import WeightDistribution
from heretic.modifiers.svd_abliteration import (
    LayerWeighting,
    Parameters,
    ProjectionMode,
    Settings,
    SVDAbliteration,
    _apply_ridge_damping,
    _compute_layer_separability,
    _layer_basis,
    _oblique_whitened_layer_factors,
    _whitened_layer_basis,
)
from heretic.plugin import Context


@pytest.mark.parametrize("n_good,width", [(6, 16), (18, 8)])
@pytest.mark.parametrize("orthogonalize", [False, True])
def test_oblique_leace_idempotence_dense_match_and_good_preservation(
    n_good: int,
    width: int,
    orthogonalize: bool,
) -> None:
    gen = torch.Generator().manual_seed(2201)
    good = torch.randn(n_good, width, generator=gen, dtype=torch.float64)
    # Strongly anisotropic harmless background on axis 0.
    good[:, 0] *= 25.0
    good += 1.5
    bad = good.mean(0) + torch.randn(10, width, generator=gen, dtype=torch.float64)
    alpha = 0.05
    k = 3

    L_mat, R_mat = _oblique_whitened_layer_factors(
        good, bad, k, 0, alpha, orthogonalize_direction=orthogonalize
    )
    assert L_mat.shape == (width, k) and R_mat.shape == (width, k)

    # Exact oblique idempotence: R^T L == I_k.
    torch.testing.assert_close(
        R_mat.T @ L_mat, torch.eye(k, dtype=L_mat.dtype), atol=1e-10, rtol=0
    )

    # Verify against explicit dense M^{1/2}, M^{-1/2}.
    mu = good.mean(0)
    cov = torch.cov(good.T)
    ridge = alpha * cov.trace() / width
    M = cov + ridge * torch.eye(width, dtype=torch.float64)
    eigvals, eigvecs = LA.eigh(M)
    M_sqrt = (eigvecs * eigvals.sqrt()) @ eigvecs.T
    M_inv_sqrt = (eigvecs * eigvals.rsqrt()) @ eigvecs.T

    white = (bad - mu) @ M_inv_sqrt
    if orthogonalize:
        g_white = F.normalize(M_inv_sqrt @ mu, dim=0)
        white = white - torch.outer(white @ g_white, g_white)
    _, _, vh = LA.svd(white, full_matrices=False)
    V_k = vh[:k].T
    P_dense = (M_sqrt @ V_k) @ (M_inv_sqrt @ V_k).T
    torch.testing.assert_close(L_mat @ R_mat.T, P_dense, atol=1e-9, rtol=1e-8)

    if orthogonalize:
        # Exact preservation of good mean: (I - w L R^T) mu == mu.
        torch.testing.assert_close(
            R_mat.T @ mu, torch.zeros(k, dtype=L_mat.dtype), atol=1e-10, rtol=0
        )

    # Oblique projector distorts centered harmless activations strictly less than whitened QR.
    gc = good - mu
    ob_mse = ((gc @ R_mat) @ L_mat.T).square().mean().item()
    Q_qr = _whitened_layer_basis(
        good, bad, k, 0, alpha, orthogonalize_direction=orthogonalize
    )
    qr_mse = ((gc @ Q_qr) @ Q_qr.T).square().mean().item()
    assert ob_mse < qr_mse

    # Matches compute_abliteration_factors without materializing d x d.
    W = torch.randn(width, width + 4, generator=gen, dtype=torch.float32)
    L_f32, R_f32 = L_mat.float(), R_mat.float()
    la, lb, err = compute_abliteration_factors(
        base_weight=W,
        direction=L_f32,
        right_direction=R_f32,
        weight=0.75,
        row_normalization="none",
        rank=k,
        seed=7,
        backend=CpuBackend(),
    )
    assert err is None
    torch.testing.assert_close(
        lb @ la, -0.75 * (L_f32 @ R_f32.T) @ W, atol=1e-5, rtol=1e-5
    )


def test_biprojection_plain_and_whitened_orthogonal_handles_rank_drop() -> None:
    gen = torch.Generator().manual_seed(2202)
    d = 10
    good_mean = torch.zeros(d)
    good_mean[0] = 5.0
    # Bad shifts along good_mean (axis 0) plus two orthogonal refusal axes (1, 2).
    bad = good_mean + torch.stack(
        [
            torch.tensor([8.0, 2.0, 0.0] + [0.0] * (d - 3)),
            torch.tensor([-8.0, 0.0, 1.5] + [0.0] * (d - 3)),
            torch.tensor([4.0, 2.0, -1.5] + [0.0] * (d - 3)),
        ]
    )
    q_plain = _layer_basis(good_mean, bad, 2, 0, orthogonalize_direction=True)
    assert q_plain.shape == (d, 2)
    torch.testing.assert_close(q_plain.T @ q_plain, torch.eye(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(q_plain.T @ good_mean, torch.zeros(2), atol=1e-6, rtol=0)

    # Whitened orthogonal QR drops collapsed direction when span contains good_mean.
    good = good_mean + torch.randn(6, d, generator=gen) * 0.1
    good_actual_mean = good.mean(0)
    bad_parallel = good_actual_mean + torch.outer(
        torch.tensor([1.0, 2.0, -1.0]), good_actual_mean
    )
    q_w = _whitened_layer_basis(
        good, bad_parallel, 1, 0, 0.1, orthogonalize_direction=True
    )
    assert q_w.shape == (d, 0) or float((q_w.T @ good_actual_mean).abs().max()) < 1e-5


def test_ridge_damping_is_linear_and_normalized_to_lead_direction() -> None:
    Q = torch.eye(6)[:, :3]
    sv = torch.tensor([10.0, 5.0, 1.0])
    lam = 0.25

    L0, R0 = _apply_ridge_damping(Q, None, sv, 0.0)
    assert R0 is None and torch.equal(L0, Q)

    Ld, Rd = _apply_ridge_damping(Q, None, sv, lam)
    assert Rd is not None
    # Effective projector is L_d @ R_d.T = diag(d_1, d_2, d_3, 0, 0, 0) (linear in d_i).
    P = Ld @ Rd.T
    expected_d = torch.tensor(
        [
            1.0,
            (0.25 * 1.25) / (0.25 + 0.25),
            (0.01 * 1.25) / (0.01 + 0.25),
        ]
    )
    torch.testing.assert_close(torch.diagonal(P)[:3], expected_d, atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.diagonal(P)[3:], torch.zeros(3), atol=1e-6, rtol=0)


def test_separability_score_is_scale_invariant_and_handles_single_good_sample() -> None:
    gen = torch.Generator().manual_seed(2203)
    # 3 layers: layer 0 noisy/unseparated, layer 1 moderate, layer 2 cleanly separated
    # even though layer 0 has 100x larger norm.
    L, N, d = 3, 20, 16
    good = torch.randn(L, N, d, generator=gen)
    bad = torch.randn(L, N, d, generator=gen)
    good[0] *= 100.0
    bad[0] *= 100.0
    bad[1, :, 0] += 2.0
    bad[2, :, 1] += 6.0

    scores = _compute_layer_separability(good, bad)
    assert len(scores) == L
    assert scores[2] == pytest.approx(1.0)
    assert scores[2] > scores[1] > scores[0]

    # Rescaling layer 1 by 50x does not change its separability score.
    good_scaled = good.clone()
    bad_scaled = bad.clone()
    good_scaled[1] *= 50.0
    bad_scaled[1] *= 50.0
    scores_scaled = _compute_layer_separability(good_scaled, bad_scaled)
    assert scores_scaled == pytest.approx(scores, abs=1e-6)

    # Single good sample must stay finite (no NaN from Bessel correction).
    scores_one = _compute_layer_separability(good[:, :1, :], bad)
    assert all(torch.isfinite(torch.tensor(scores_one)))


def test_post_norm_folding_exact_residual_projection_and_row_norm_preservation() -> (
    None
):
    gen = torch.Generator().manual_seed(2204)
    d_out, d_in, k = 12, 16, 2
    W = torch.randn(d_out, d_in, generator=gen)
    b = torch.randn(d_out, generator=gen)
    x = torch.randn(5, d_in, generator=gen)
    # Mix positive, negative, and near-zero RMSNorm scales.
    raw_scale = torch.randn(d_out, generator=gen) * 0.5 + 1.2
    raw_scale[0] = 1e-8
    raw_scale[1] = -0.7
    safe_scale = torch.where(raw_scale.abs() < 1e-4, 1e-4, raw_scale)

    L_mat = LA.qr(torch.randn(d_out, k, generator=gen)).Q
    R_mat = L_mat + 0.1 * torch.randn(d_out, k, generator=gen)

    # 1. Exact residual-space affine projection with row_normalization="none".
    la, lb, _ = compute_abliteration_factors(
        base_weight=W,
        direction=L_mat,
        right_direction=R_mat,
        weight=0.8,
        row_normalization="none",
        rank=k,
        seed=123,
        backend=CpuBackend(),
        post_norm_scale=raw_scale,
    )
    db = compute_bias_abliteration_delta(
        bias=b,
        direction=L_mat,
        right_direction=R_mat,
        weight=0.8,
        post_norm_scale=raw_scale,
    )
    W_eff = W + lb @ la
    b_eff = b + db
    y_res_before = (x @ W.T + b) * safe_scale
    y_res_after = (x @ W_eff.T + b_eff) * safe_scale
    P = torch.eye(d_out) - 0.8 * (L_mat @ R_mat.T)
    torch.testing.assert_close(y_res_after, y_res_before @ P.T, atol=1e-5, rtol=1e-5)

    # 2. row_normalization="full" with full rank restores original unfolded row norms of W.
    la_f, lb_f, err = compute_abliteration_factors(
        base_weight=W,
        direction=L_mat,
        right_direction=R_mat,
        weight=0.8,
        row_normalization="full",
        rank=d_out,
        seed=123,
        backend=CpuBackend(),
        post_norm_scale=raw_scale,
    )
    assert err is not None and err < 1e-4
    W_full = W + lb_f @ la_f
    torch.testing.assert_close(
        LA.vector_norm(W_full, dim=1), LA.vector_norm(W, dim=1), atol=1e-4, rtol=1e-4
    )


def test_phase22_settings_validation_and_parameters_roundtrip() -> None:
    # Oblique requires whitening.
    with pytest.raises(ValidationError, match="oblique"):
        Settings(whitening=False, projection_mode=ProjectionMode.OBLIQUE)

    # extra_rank requires full and cannot coexist with full_normalization_lora_rank.
    with pytest.raises(ValidationError, match="full_normalization_extra_rank"):
        Settings(row_normalization="pre", full_normalization_extra_rank=2)
    with pytest.raises(ValidationError, match="cannot both be set"):
        Settings(
            row_normalization="full",
            full_normalization_extra_rank=2,
            full_normalization_lora_rank=4,
        )

    # Bell rejects explicit weight and layer_range="search".
    with pytest.raises(ValidationError, match="weight"):
        Settings(layer_weighting=LayerWeighting.BELL, weight=1.0)
    with pytest.raises(ValidationError, match="layer_range"):
        Settings(layer_weighting=LayerWeighting.BELL, layer_range="search")

    # Separability params require layer_weighting="separability".
    with pytest.raises(ValidationError, match="separability_power"):
        Settings(separability_power=2.0)
    with pytest.raises(ValidationError, match="separability_threshold"):
        Settings(separability_threshold=0.2)

    # Parameters roundtrip for bell + separability fields.
    p_bell = Parameters(
        k=3,
        weight=None,
        row_normalization="full",
        lora_rank=5,
        weight_distributions={
            "attn.o_proj": WeightDistribution(1.1, 6.0, 0.3, 4.0),
            "mlp.down_proj": WeightDistribution(0.0, 6.0, 0.0, 4.0),
        },
        direction_regularization=0.15,
        extra_rank=2,
    )
    assert Parameters.from_dict(p_bell.to_dict()) == p_bell
    pres = p_bell.to_presentation_dict()
    assert pres["attn.o_proj.max_weight"] == "1.10"
    assert pres["direction_regularization"] == "0.15"

    p_sep = Parameters(
        k=2,
        weight=None,
        row_normalization="pre",
        lora_rank=2,
        component_weights={"attn.o_proj": 0.9, "mlp.down_proj": 0.0},
        separability_power=2.0,
        separability_threshold=0.25,
    )
    assert Parameters.from_dict(p_sep.to_dict()) == p_sep
    assert p_sep.to_presentation_dict()["mlp.down_proj.weight"] == "0.0000"


def test_winsorization_tames_massive_outlier_before_svd() -> None:
    gen = torch.Generator().manual_seed(2207)
    d = 64
    # Distributed refusal direction across axes 1..8 + massive rogue outlier on axis 0.
    good = torch.randn(1, 8, d, generator=gen) * 0.2
    bad = torch.randn(1, 8, d, generator=gen) * 0.2
    true_dir = torch.zeros(d)
    true_dir[1:9] = 1.0
    true_dir = F.normalize(true_dir, dim=0)
    bad[0] += 5.0 * true_dir.unsqueeze(0)
    bad[0, 0, 0] = 1e4  # massive activation outlier on a single coordinate

    # Without winsorization, rogue axis 0 hijacks the top singular vector.
    q_raw = _layer_basis(good[0].mean(0), bad[0], 1, 0, orthogonalize_direction=False)
    assert abs(float(q_raw[0, 0])) > 0.99

    # Symmetric per-prompt quantile clamp (0.95) suppresses the rogue outlier
    # and recovers the true distributed refusal direction.
    thresh = torch.quantile(bad.abs(), 0.95, dim=2, keepdim=True)
    bad_win = torch.clamp(bad, -thresh, thresh)
    q_win = _layer_basis(
        good[0].mean(0), bad_win[0], 1, 0, orthogonalize_direction=False
    )
    assert abs(float(torch.dot(q_win[:, 0], true_dir))) > 0.95
    assert abs(float(q_win[0, 0])) < 0.2


def _build_tiny_torch_model(with_bias: bool = True) -> Model:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=with_bias,
        mlp_bias=with_bias,
    )
    torch.manual_seed(17)
    hf_model = LlamaForCausalLM(cfg).eval()

    model = Model.__new__(Model)
    model.settings = InitOnlySettings(model="tiny-llama-p22", seed=12345)
    model.backend = CpuBackend()
    model.model = hf_model
    model._original_biases = {}
    model._export_lora_rank = None
    model.needs_reload = False
    model.dtype = torch.float32
    model.revision_kwargs = {}
    model.trusted_models = set()
    return model


def test_torch_post_norm_detection_gemma3_vs_llama() -> None:
    # Llama pre-MLP post_attention_layernorm must NEVER be folded.
    llama = _build_tiny_torch_model(with_bias=False)
    assert llama._get_post_norm_scale(0, "attn.o_proj", 32) is None
    assert llama._get_post_norm_scale(0, "mlp.down_proj", 32) is None

    # Gemma 3 text model has sandwich Gemma3RMSNorm with 1 + weight scale.
    g3_cfg = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
    )
    torch.manual_seed(19)
    g3_hf = Gemma3ForCausalLM(g3_cfg).eval()
    g3_model = Model.__new__(Model)
    g3_model.settings = InitOnlySettings(model="tiny-gemma3-p22", seed=12345)
    g3_model.backend = CpuBackend()
    g3_model.model = g3_hf
    g3_model._original_biases = {}
    g3_model._export_lora_rank = None
    g3_model.needs_reload = False
    g3_model.dtype = torch.float32
    g3_model.revision_kwargs = {}
    g3_model.trusted_models = set()

    attn_scale = g3_model._get_post_norm_scale(0, "attn.o_proj", 32)
    mlp_scale = g3_model._get_post_norm_scale(0, "mlp.down_proj", 32)
    assert attn_scale is not None and mlp_scale is not None
    expected_attn = (
        g3_hf.model.layers[0].post_attention_layernorm.weight.detach().float() + 1.0
    )
    expected_mlp = (
        g3_hf.model.layers[0].post_feedforward_layernorm.weight.detach().float() + 1.0
    )
    torch.testing.assert_close(attn_scale, expected_attn)
    torch.testing.assert_close(mlp_scale, expected_mlp)


def test_torch_bias_projection_reload_reset_and_extra_rank(tmp_path: Path) -> None:
    model = _build_tiny_torch_model(with_bias=True)
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    with torch.no_grad():
        base_logits = model.model(x).logits.detach().clone()

    # Fake residual capture with clear directional separation and non-zero bias projection.
    gen = torch.Generator().manual_seed(2205)
    n_layers, d = 3, 32
    good_res = torch.randn(n_layers, 8, d, generator=gen) * 0.5 + 0.5
    bad_res = torch.randn(n_layers, 8, d, generator=gen) * 0.5 + 0.5
    bad_res[1:, :, 2] += 3.0
    bad_res[1:, :, 3] -= 2.0

    settings = InitOnlySettings(model="tiny-llama-p22", seed=12345)
    svd_settings = Settings(
        k=3,
        weight=0.8,
        whitening=True,
        projection_mode=ProjectionMode.OBLIQUE,
        orthogonalize_direction=True,
        direction_regularization=0.15,
        row_normalization="full",
        full_normalization_extra_rank=2,
        project_bias=True,
    )
    mod = SVDAbliteration(heretic_settings=settings, settings=svd_settings)
    mod._n_layers = n_layers
    mod._components = model.get_modifiable_components()
    mod._good_residuals = good_res
    mod._good_mean = None
    mod._bad_residuals = bad_res
    mod._hidden_size = d
    mod._separability_scores = None
    mod._effective_specs(max_possible_k=8, max_possible_full_rank=32)
    mod._data_fingerprint = b"bias-test"
    from heretic.modifiers.svd_abliteration import _LRUCache

    mod._cache = _LRUCache()

    params = Parameters(
        k=3,
        weight=0.8,
        row_normalization="full",
        lora_rank=5,  # max_k (3) + extra_rank (2)
        start_layer_index=0,
        end_layer_index=n_layers,
        whitening_regularization=0.05,
        direction_regularization=0.15,
        extra_rank=2,
    )
    ctx = Context(settings, model)
    diag = mod.modify_model(ctx, params)
    assert diag is not None
    assert model.peft_config.r == 5
    assert model.peft_config.bias == "lora_only"
    assert len(model._original_biases) == n_layers * 2

    with torch.no_grad():
        mod_logits = model.model(x).logits.detach().clone()
    assert not torch.allclose(mod_logits, base_logits, atol=1e-4)

    # Save adapter and verify PEFT reload reproduces exact weights + projected bias.
    adapter_dir = tmp_path / "svd_bias_adapter"
    model.save_adapter(str(adapter_dir), max_shard_size="1GB")
    fresh = _build_tiny_torch_model(with_bias=True)
    reloaded = PeftModel.from_pretrained(fresh.model, str(adapter_dir)).eval()
    with torch.no_grad():
        reloaded_logits = reloaded(x).logits.detach()
    torch.testing.assert_close(reloaded_logits, mod_logits, atol=1e-5, rtol=0)

    # Fast reset restores exact baseline weights AND biases.
    model._zero_lora_weights()
    with torch.no_grad():
        reset_logits = model.model(x).logits.detach()
    torch.testing.assert_close(reset_logits, base_logits, atol=1e-6, rtol=0)


@pytest.mark.parametrize("layer_weighting", ["bell", "separability"])
def test_bell_and_separability_search_clamps_mlp_to_zero_and_uses_extra_rank(
    layer_weighting: str,
) -> None:
    model = _build_tiny_torch_model(with_bias=False)
    settings = InitOnlySettings(model="tiny-llama-p22", seed=12345)
    svd_settings = Settings(
        search=True,
        k=(1, 4),
        layer_weighting=LayerWeighting(layer_weighting),
        whitening=True,
        projection_mode=ProjectionMode.OBLIQUE,
        row_normalization="full",
        full_normalization_extra_rank=(0, 3),
    )
    mod = SVDAbliteration(heretic_settings=settings, settings=svd_settings)
    gen = torch.Generator().manual_seed(2206)
    n_layers, d = 3, 32
    good_res = torch.randn(n_layers, 8, d, generator=gen)
    bad_res = torch.randn(n_layers, 8, d, generator=gen)
    bad_res[2, :, 0] += 4.0
    mod._n_layers = n_layers
    mod._components = model.get_modifiable_components()
    mod._good_residuals = good_res
    mod._good_mean = None
    mod._bad_residuals = bad_res
    mod._hidden_size = d
    mod._separability_scores = (
        _compute_layer_separability(good_res, bad_res)
        if layer_weighting == "separability"
        else None
    )
    mod._effective_specs(max_possible_k=8, max_possible_full_rank=32)
    mod._data_fingerprint = b"search-test"
    from heretic.modifiers.svd_abliteration import _LRUCache

    mod._cache = _LRUCache()

    ctx = Context(settings, model)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    saw_zero_mlp = False
    for _ in range(14):
        trial = study.ask()
        params = mod.suggest_parameters(ctx, trial)
        assert params.extra_rank is not None
        assert isinstance(params.k, int)
        # extra_rank guarantees lora_rank >= k (never r < k bottleneck).
        assert params.lora_rank == params.k + params.extra_rank
        if layer_weighting == "bell":
            assert params.weight_distributions is not None
            if params.weight_distributions["mlp.down_proj"].max_weight == 0.0:
                saw_zero_mlp = True
        else:
            assert params.component_weights is not None
            if params.component_weights["mlp.down_proj"] == 0.0:
                saw_zero_mlp = True
        study.tell(trial, 0.5)
    assert saw_zero_mlp


def test_mlx_and_torch_parity_oblique_separability_bias_and_post_norm(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("MLX Metal GPU is not available")

    from mlx_fixtures import PROMPTS, build_tiny_llama_with_bias

    from heretic.runtimes.mlx import MlxModel

    torch_dir, mlx_dir = build_tiny_llama_with_bias(tmp_path_factory)
    good_file = tmp_path / "good.txt"
    bad_file = tmp_path / "bad.txt"
    good_file.write_text("t4\nt8 t9\nt10 t11\n")
    bad_file.write_text("\n".join(p.user for p in PROMPTS) + "\n")

    common_svd: dict[str, Any] = {
        "good_prompts": {"dataset": str(good_file)},
        "bad_prompts": {"dataset": str(bad_file)},
        "k": 2,
        "weight": 0.75,
        "layer_weighting": "separability",
        "separability_power": 1.5,
        "separability_threshold": 0.1,
        "orthogonalize_direction": True,
        "winsorization_quantile": 0.95,
        "whitening": True,
        "whitening_regularization": 0.05,
        "projection_mode": "oblique",
        "direction_regularization": 0.2,
        "row_normalization": "full",
        "full_normalization_extra_rank": 2,
        "project_bias": True,
    }

    def run_runtime(rt: RuntimeKind, path: Path) -> tuple[Any, torch.Tensor]:
        cfg = InitOnlySettings.model_validate(
            {
                "runtime": rt,
                "model": str(path),
                "device_map": "cpu",
                "dtypes": ["float32"],
                "system_prompt": PROMPTS[0].system,
                "batch_size": 2,
                "n_trials": 1,
                "seed": 12345,
                "modifiers": [
                    {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
                ],
                "modifier": {"SVDAbliteration": common_svd},
            }
        )
        mdl: Any = (
            Model(cfg) if rt == RuntimeKind.TORCH else MlxModel.from_settings(cfg)
        )
        ctx = Context(cfg, mdl)
        mod = load_and_init_modifiers(cfg, mdl)[0].modifier
        assert isinstance(mod, SVDAbliteration)
        assert mod.parameters is not None
        assert mod.parameters.lora_rank == 4  # k=2 + extra_rank=2
        mod.modify_model(ctx, mod.parameters)
        return mdl, mdl.get_logits_batched(PROMPTS)

    _, torch_logits = run_runtime(RuntimeKind.TORCH, torch_dir)
    mlx_mdl, mlx_logits = run_runtime(RuntimeKind.MLX, mlx_dir)

    # Full end-to-end oblique + biproj + ridge + separability + winsorization + bias parity!
    torch.testing.assert_close(mlx_logits, torch_logits, atol=2e-3, rtol=1e-3)

    # MLX adapter export must refuse modified bias.
    with pytest.raises(ValueError, match="bias"):
        mlx_mdl.save_adapter(str(tmp_path / "should_fail_adapter"))

    # Merge export + reload reproduces exact modified weights + projected biases.
    merged_dir = tmp_path / "mlx_bias_merged"
    mlx_mdl.save_merged(str(merged_dir))
    reloaded = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    torch.testing.assert_close(
        reloaded.get_logits_batched(PROMPTS), mlx_logits, atol=1e-4, rtol=1e-4
    )

    # Post-merge reset reloads clean base weights & biases.
    base_mlx = MlxModel(str(mlx_dir), batch_size=2, max_response_length=3)
    base_logits = base_mlx.get_logits_batched(PROMPTS)
    assert mlx_mdl.reset_model() is False
    torch.testing.assert_close(
        mlx_mdl.get_logits_batched(PROMPTS), base_logits, atol=1e-5, rtol=0
    )

    # Pre-merge fast reset restores both LoRA weights and projected biases without reload.
    cfg_mlx = InitOnlySettings.model_validate(
        {
            "runtime": RuntimeKind.MLX,
            "model": str(mlx_dir),
            "device_map": "cpu",
            "dtypes": ["float32"],
            "system_prompt": PROMPTS[0].system,
            "batch_size": 2,
            "n_trials": 1,
            "seed": 12345,
            "modifiers": [
                {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
            ],
            "modifier": {"SVDAbliteration": common_svd},
        }
    )
    fast_mlx = MlxModel.from_settings(cfg_mlx)
    fast_ctx = Context(cfg_mlx, fast_mlx)
    fast_mod = load_and_init_modifiers(cfg_mlx, fast_mlx)[0].modifier
    assert isinstance(fast_mod, SVDAbliteration) and fast_mod.parameters is not None
    fast_mod.modify_model(fast_ctx, fast_mod.parameters)
    assert fast_mlx.reset_model() is True
    torch.testing.assert_close(
        fast_mlx.get_logits_batched(PROMPTS), base_logits, atol=1e-5, rtol=0
    )

    # Synthetic MLX Gemma3/OLMo2 post-norm scale extraction check.
    class _FakeNorm:
        def __init__(self, w: Any) -> None:
            self.weight = w

    class _FakeLayer:
        def __init__(self, w_attn: Any, w_mlp: Any) -> None:
            self.post_attention_layernorm = _FakeNorm(w_attn)
            self.post_feedforward_layernorm = _FakeNorm(w_mlp)

    class _FakeInner:
        def __init__(self, model_type: str, layer: Any) -> None:
            self.model_type = model_type
            self.layers = [layer]

    fake_mlx = MlxModel.__new__(MlxModel)
    w_a = mx.array([0.2, -0.3, 0.5, 0.0], dtype=mx.float32)
    w_m = mx.array([0.1, 0.4, -0.2, 0.3], dtype=mx.float32)
    fake_mlx.model = _FakeInner("gemma3_text", _FakeLayer(w_a, w_m))
    object.__setattr__(fake_mlx, "get_layers", lambda: fake_mlx.model.layers)
    s_g3 = fake_mlx._get_post_norm_scale(0, "attn.o_proj", 4)
    assert s_g3 is not None
    torch.testing.assert_close(
        s_g3, torch.tensor([1.2, 0.7, 1.5, 1.0]), atol=1e-6, rtol=0
    )

    fake_mlx.model = _FakeInner("olmo2", _FakeLayer(w_a, w_m))
    s_o2 = fake_mlx._get_post_norm_scale(0, "mlp.down_proj", 4)
    assert s_o2 is not None
    torch.testing.assert_close(
        s_o2, torch.tensor([0.1, 0.4, -0.2, 0.3]), atol=1e-6, rtol=0
    )

    # Non-sandwich model_type (llama) must return None.
    fake_mlx.model = _FakeInner("llama", _FakeLayer(w_a, w_m))
    assert fake_mlx._get_post_norm_scale(0, "attn.o_proj", 4) is None


def test_sole_component_protection_on_hybrid_models() -> None:
    from typing import cast

    import optuna

    class _StubLayers:
        def __init__(self, layer_comps: list[dict[str, list[object]]]) -> None:
            self._layer_comps = layer_comps

        def get_layer_modules(self, layer: int) -> dict[str, list[object]]:
            return self._layer_comps[layer]

    dense = _StubLayers(
        [{"attn.o_proj": [object()], "mlp.down_proj": [object()]} for _ in range(4)]
    )
    hybrid = _StubLayers(
        [
            {"mlp.down_proj": [object()]},
            {"mlp.down_proj": [object()]},
            {"attn.o_proj": [object()], "mlp.down_proj": [object()]},
            {"mlp.down_proj": [object()]},
        ]
    )
    assert SVDAbliteration._detect_sole_components(dense, 4) == set()
    assert SVDAbliteration._detect_sole_components(hybrid, 4) == {"mlp.down_proj"}

    # Verify suggest_parameters protects mlp.down_proj on hybrid models while
    # still allowing zero-clamping on standard 2-component models.
    def _sample_mlp_weights(sole: set[str]) -> list[float]:
        mod = SVDAbliteration.__new__(SVDAbliteration)
        mod._is_search = True
        mod._layer_range_spec = "all"
        mod._n_layers = 4
        mod._components = ["attn.o_proj", "mlp.down_proj"]
        mod._sole_components = sole
        mod._layer_weighting = LayerWeighting.SEPARABILITY
        mod._sep_power_spec = (0.25, 1.5)
        mod._sep_threshold_spec = 0.0
        mod._search_component_weights = True
        mod._weight_spec = None
        mod._auto_k = False
        mod._k_spec = 2
        mod._energy_spec = None
        mod._k_max_spec = None
        mod._whitening_reg_spec = None
        mod._dir_reg_spec = 0.0
        mod._full_rank_spec = None
        mod._extra_rank_spec = None
        mod._separability_scores = [0.2, 0.5, 0.8, 1.0]
        mod.settings = Settings(search=True, layer_weighting="separability", k=2)

        gen = torch.Generator().manual_seed(99)
        mod._bad_residuals = torch.randn(4, 6, 8, generator=gen)
        mod._good_mean = torch.zeros(4, 8)
        mod._good_residuals = None
        mod._projection_mode = ProjectionMode.ORTHOGONAL
        mod._data_fingerprint = b"sole-test"
        mod._max_rank_needed = 2
        mod._max_possible_full_rank = 8
        from heretic.modifiers.svd_abliteration import (
            DEFAULT_SVD_CACHE_MAX_BYTES,
            _LRUCache,
        )

        mod._cache = _LRUCache(DEFAULT_SVD_CACHE_MAX_BYTES)
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))
        vals: list[float] = []
        for _ in range(40):
            trial = study.ask()
            params = mod.suggest_parameters(cast(Any, None), trial)
            assert params.component_weights is not None
            vals.append(params.component_weights["mlp.down_proj"])
            study.tell(trial, 0.5)
        return vals

    dense_vals = _sample_mlp_weights(set())
    hybrid_vals = _sample_mlp_weights({"mlp.down_proj"})
    assert any(v == 0.0 for v in dense_vals)
    assert min(hybrid_vals) >= 0.6
