# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Unit and Torch integration tests for Phase 21 ARA improvements.

Covers real row-norm preservation (penalty vs reproject vs loss_only), L-BFGS
stability guards and TrialPruned on divergence, bounded overcorrection modes,
per-component weights, rank-0 bias optimization, and post-hoc SVD truncation
with compact PEFT adapter export.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import pytest
import torch
import torch.linalg as LA
from peft import PeftModel
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.ara_math import (
    AraDivergenceError,
    AraOvercorrectionMode,
    AraRowNormMode,
    ara_loss,
    optimize_ara_projection,
    reproject_row_normalized_factors,
    truncate_lora_factors_svd,
)
from heretic.backends import CpuBackend
from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context


def _make_problem(
    out_f: int = 48,
    in_f: int = 96,
    *,
    with_bias: bool = False,
    zero_row: bool = False,
    seed: int = 7,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn((out_f, in_f), generator=gen, dtype=torch.float32) * 0.08
    if zero_row:
        W[0].zero_()
    bias = (
        torch.randn((out_f,), generator=gen, dtype=torch.float32) * 0.1
        if with_bias
        else None
    )
    good_in = torch.randn((16, in_f), generator=gen, dtype=torch.float32) * 0.5
    bad_in = torch.randn((16, in_f), generator=gen, dtype=torch.float32) * 0.5 + 0.35
    good_out = good_in @ W.T + (bias if bias is not None else 0.0)
    bad_out = bad_in @ W.T + (bias if bias is not None else 0.0)
    return W, bias, good_in, good_out, bad_in, bad_out


def test_row_norm_penalty_and_reproject_preserve_actual_inference_norms() -> None:
    W, _, good_in, good_out, bad_in, bad_out = _make_problem(zero_row=True)
    W_norms = LA.vector_norm(W, dim=1)
    rank = 12

    results: dict[str, tuple[float, float]] = {}
    for mode in ("loss_only", "reproject", "penalty"):
        A = torch.empty((rank, W.shape[1]), dtype=torch.float32, requires_grad=True)
        B = torch.zeros((W.shape[0], rank), dtype=torch.float32, requires_grad=True)
        A_opt, B_opt, _, stats = optimize_ara_projection(
            base_weight=W,
            bias=None,
            good_input=good_in,
            good_output=good_out,
            bad_input=bad_in,
            bad_output=bad_out,
            lora_A=A,
            lora_B=B,
            preserve_row_magnitudes=True,
            row_norm_mode=mode,
            row_norm_penalty_weight=2.0,
            preserve_good_behavior_weight=0.3,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.7,
            overcorrection_mode="hinge",
            neighbor_count=4,
            n_optimization_steps=4,
            learning_rate=1.0,
            max_iter=15,
            history_size=10,
            generator=torch.Generator().manual_seed(12345),
            seed=12345,
        )
        assert torch.isfinite(A_opt).all()
        assert torch.isfinite(B_opt).all()
        assert (stats.reprojection_error is not None) == (mode == "reproject")

        W_eff = W + B_opt @ A_opt
        eff_norms = LA.vector_norm(W_eff, dim=1)
        # Exclude the synthetic zero row from relative error.
        rel_err = (eff_norms[1:] - W_norms[1:]).abs() / W_norms[1:]
        good_mse = ((good_in @ W_eff.T - good_out) ** 2).mean().item()
        results[mode] = (float(rel_err.median().item()), good_mse)

    # Penalty must keep actual weight row norms much tighter than legacy loss_only.
    assert results["penalty"][0] < results["loss_only"][0]
    assert results["penalty"][0] < 0.05
    # Reproject must also strictly tighten row norms relative to loss_only.
    assert results["reproject"][0] < results["loss_only"][0]


def test_reproject_row_normalized_factors_deterministic_and_zero_delta() -> None:
    W = torch.randn((32, 64), generator=torch.Generator().manual_seed(3))
    A = torch.randn((6, 64), generator=torch.Generator().manual_seed(4)) * 0.2
    B = torch.randn((32, 6), generator=torch.Generator().manual_seed(5)) * 0.2

    A1, B1, err1 = reproject_row_normalized_factors(
        base_weight=W, lora_A=A, lora_B=B, rank=6, seed=99, backend=CpuBackend()
    )
    A2, B2, err2 = reproject_row_normalized_factors(
        base_weight=W, lora_A=A, lora_B=B, rank=6, seed=99, backend=CpuBackend()
    )
    assert torch.equal(A1, A2)
    assert torch.equal(B1, B2)
    assert err1 == err2
    assert 0.0 <= err1 < 1.0

    # Zero update returns zero factors and zero error.
    Az, Bz, err_z = reproject_row_normalized_factors(
        base_weight=W,
        lora_A=A,
        lora_B=torch.zeros_like(B),
        rank=6,
        seed=99,
    )
    assert float(Az.abs().max().item()) == 0.0
    assert float(Bz.abs().max().item()) == 0.0
    assert err_z == 0.0


@pytest.mark.parametrize("mode", ["triplet", "hinge", "cosine"])
def test_bounded_overcorrection_stays_coercive_and_finite_above_one(mode: str) -> None:
    W, _, good_in, good_out, bad_in, bad_out = _make_problem(seed=13)
    # Verify loss stays non-negative and coercive even for huge activations at oc=1.3.
    far_bad = bad_out * 1000.0
    near_loss = ara_loss(
        good_out,
        bad_out,
        good_out,
        good_out,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=1.3,
        neighbor_count=4,
        overcorrection_mode=mode,
    )
    far_loss = ara_loss(
        good_out,
        bad_out,
        good_out,
        far_bad,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=1.3,
        neighbor_count=4,
        overcorrection_mode=mode,
    )
    assert float(near_loss.item()) >= 0.0
    assert float(far_loss.item()) > float(near_loss.item()) * 10.0

    # At oc == 0.0, every mode matches unbounded identically.
    zero_mode = ara_loss(
        good_out,
        bad_out,
        good_out,
        bad_out,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.0,
        neighbor_count=4,
        overcorrection_mode=mode,
    )
    zero_unbounded = ara_loss(
        good_out,
        bad_out,
        good_out,
        bad_out,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.0,
        neighbor_count=4,
        overcorrection_mode="unbounded",
    )
    assert abs(float(zero_mode.item()) - float(zero_unbounded.item())) < 1e-7

    # Full L-BFGS solve at oc=1.3 stays bounded on-manifold with finite weights.
    rank = 10
    A = torch.empty((rank, W.shape[1]), dtype=torch.float32, requires_grad=True)
    B = torch.zeros((W.shape[0], rank), dtype=torch.float32, requires_grad=True)
    A_opt, B_opt, _, _ = optimize_ara_projection(
        base_weight=W,
        bias=None,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=A,
        lora_B=B,
        preserve_row_magnitudes=True,
        row_norm_mode="penalty",
        row_norm_penalty_weight=1.0,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=1.3,
        overcorrection_mode=mode,
        neighbor_count=4,
        n_optimization_steps=4,
        learning_rate=1.0,
        max_iter=15,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
    )
    assert torch.isfinite(A_opt).all()
    assert torch.isfinite(B_opt).all()
    bad_after = bad_in @ (W + B_opt @ A_opt).T
    orig_norm = float(LA.vector_norm(bad_out, dim=1).mean().item())
    after_norm = float(LA.vector_norm(bad_after, dim=1).mean().item())
    assert after_norm < orig_norm * 5.0


def test_lbfgs_divergence_raises_and_ara_modifier_prunes_trial() -> None:
    W, _, good_in, good_out, bad_in, bad_out = _make_problem()
    bad_out_nan = bad_out.clone()
    bad_out_nan[0, 0] = float("nan")

    A = torch.empty((4, W.shape[1]), dtype=torch.float32, requires_grad=True)
    B = torch.zeros((W.shape[0], 4), dtype=torch.float32, requires_grad=True)
    with pytest.raises(AraDivergenceError):
        optimize_ara_projection(
            base_weight=W,
            bias=None,
            good_input=good_in,
            good_output=good_out,
            bad_input=bad_in,
            bad_output=bad_out_nan,
            lora_A=A,
            lora_B=B,
            preserve_row_magnitudes=True,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.5,
            neighbor_count=2,
            n_optimization_steps=2,
            learning_rate=1.0,
            max_iter=5,
            history_size=5,
            generator=torch.Generator().manual_seed(1),
        )

    # Verify ARA.modify_model resets the model and raises optuna.TrialPruned on divergence.
    class _DivergingFakeModel:
        def __init__(self) -> None:
            self.reset_calls = 0

        def get_layers(self) -> list[int]:
            return [0, 1]

        def get_layer_modules(self, layer_index: int) -> dict[str, list[object]]:
            _ = layer_index
            return {"attn.o_proj": [object()]}

        def get_modifiable_components(self) -> list[str]:
            return ["attn.o_proj"]

        def apply_lora(self, lora_rank: int, *, optimize_bias: bool = False) -> None:
            _ = lora_rank, optimize_bias

        def set_export_lora_rank(self, rank: int | None) -> None:
            _ = rank

        def reset_model(self) -> bool:
            self.reset_calls += 1
            return True

        def ara_projection(self, **_kwargs: Any) -> Any:
            raise AraDivergenceError("synthetic divergence")

    fake_model = _DivergingFakeModel()
    settings = InitOnlySettings(model="unused", seed=123)
    modifier = ARA(heretic_settings=settings, settings=ARASettings(lora_rank=4))
    modifier.good_module_io = [
        {"attn.o_proj": {0: (good_in, good_out)}},
        {"attn.o_proj": {0: (good_in, good_out)}},
    ]
    modifier.bad_module_io = [
        {"attn.o_proj": {0: (bad_in, bad_out)}},
        {"attn.o_proj": {0: (bad_in, bad_out)}},
    ]
    ctx = Context(settings, fake_model)  # type: ignore[arg-type]
    params = Parameters(
        start_layer_index=0,
        end_layer_index=2,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
    )
    with pytest.raises(optuna.TrialPruned):
        modifier.modify_model(ctx, params)
    assert fake_model.reset_calls == 1


def test_truncate_lora_factors_svd_recovers_exact_low_rank() -> None:
    gen = torch.Generator().manual_seed(42)
    out_f, in_f, full_r, true_r = 64, 96, 16, 2
    U = torch.randn((out_f, true_r), generator=gen)
    V = torch.randn((true_r, in_f), generator=gen)
    # Embed rank-2 product inside rank-16 factors with tiny noise tail.
    A = torch.zeros((full_r, in_f))
    B = torch.zeros((out_f, full_r))
    A[:true_r] = V
    B[:, :true_r] = U
    A[true_r:] = torch.randn((full_r - true_r, in_f), generator=gen) * 1e-4
    B[:, true_r:] = torch.randn((out_f, full_r - true_r), generator=gen) * 1e-4

    A_t, B_t, k = truncate_lora_factors_svd(A, B, energy_threshold=0.999)
    assert k == true_r
    assert A_t.shape == A.shape
    assert B_t.shape == B.shape
    assert float(A_t[k:].abs().max().item()) == 0.0
    assert float(B_t[:, k:].abs().max().item()) == 0.0
    assert torch.allclose(B_t @ A_t, U @ V, atol=1e-4)


def test_ara_parameters_serialization_and_component_weights_validation() -> None:
    # Backward compatibility with legacy 6-field Parameters dicts.
    legacy_dict = {
        "start_layer_index": 2,
        "end_layer_index": 6,
        "preserve_good_behavior_weight": 0.4,
        "steer_bad_behavior_weight": 0.1,
        "overcorrect_relative_weight": 0.5,
        "neighbor_count": 3,
    }
    legacy = Parameters.from_dict(legacy_dict)
    assert isinstance(legacy, Parameters)
    assert legacy.component_weights is None
    assert legacy.to_dict() == legacy_dict

    with_cw = Parameters(
        **legacy_dict,
        component_weights={"attn.o_proj": 1.0, "mlp.down_proj": 0.0},
    )
    roundtrip = Parameters.from_dict(with_cw.to_dict())
    assert roundtrip == with_cw
    presented = with_cw.to_presentation_dict()
    assert presented["attn.o_proj.weight"] == "1.0000"
    assert presented["mlp.down_proj.weight"] == "0.0000"

    with pytest.raises(ValueError):
        ARASettings(component_weights={"mlp.down_proj": -0.1})

    with pytest.raises(ValueError):
        ARASettings(svd_energy_threshold=0.0)


def _build_tiny_torch_model(with_bias: bool = True) -> Model:
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=with_bias,
        mlp_bias=with_bias,
    )
    torch.manual_seed(0)
    hf_model = LlamaForCausalLM(cfg).eval()

    model = Model.__new__(Model)
    model.settings = InitOnlySettings(model="tiny-llama-test", seed=12345)
    model.backend = CpuBackend()
    model.model = hf_model
    model._original_biases = {}
    model._export_lora_rank = None
    model.needs_reload = False
    model.dtype = torch.float32
    model.revision_kwargs = {}
    model.trusted_models = set()
    return model


def test_torch_bias_opt_compact_svd_export_and_component_skip(tmp_path: Path) -> None:
    model = _build_tiny_torch_model(with_bias=True)
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    with torch.no_grad():
        base_logits = model.model(x).logits.detach().clone()

    # Build synthetic I/O with a strong constant shift on bad outputs so bias & LoRA activate.
    gen = torch.Generator().manual_seed(11)
    good_io: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = []
    bad_io: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = []
    for li in range(2):
        layer_g: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        layer_b: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        for comp, mods in model.get_layer_modules(li).items():
            lin: Any = mods[0]
            W = lin.weight.detach().float()
            b = lin.bias.detach().float()
            g_in = torch.randn((10, W.shape[1]), generator=gen) * 0.5
            b_in = torch.randn((10, W.shape[1]), generator=gen) * 0.5 + 0.3
            layer_g[comp] = {0: (g_in, g_in @ W.T + b)}
            layer_b[comp] = {0: (b_in, b_in @ W.T + b + 0.8)}
        good_io.append(layer_g)
        bad_io.append(layer_b)

    settings = InitOnlySettings(model="tiny-llama-test", seed=12345)
    ara_settings = ARASettings(
        lora_rank=12,
        preserve_row_magnitudes=True,
        row_norm_mode=AraRowNormMode.PENALTY,
        overcorrection_mode=AraOvercorrectionMode.TRIPLET,
        component_weights={"attn.o_proj": 1.0, "mlp.down_proj": 0.0},
        optimize_bias=True,
        svd_energy_threshold=0.95,
        n_optimization_steps=3,
        max_iter=10,
    )
    modifier = ARA(heretic_settings=settings, settings=ara_settings)
    modifier.good_prompt_count = 10
    modifier.bad_prompt_count = 10
    modifier.good_module_io = good_io
    modifier.bad_module_io = bad_io

    model.apply_lora(ara_settings.lora_rank, optimize_bias=ara_settings.optimize_bias)
    ctx = Context(settings, model)

    # Verify Optuna suggest_parameters respects fixed component_weights and optimize_component_weights.
    study = optuna.create_study()
    trial = study.ask()
    params = modifier.suggest_parameters(ctx, trial)
    assert params.component_weights == {"attn.o_proj": 1.0, "mlp.down_proj": 0.0}
    params.start_layer_index = 0
    params.end_layer_index = 2
    params.preserve_good_behavior_weight = 0.3
    params.steer_bad_behavior_weight = 0.5
    params.overcorrect_relative_weight = 0.8
    params.neighbor_count = 3

    diagnostics = modifier.modify_model(ctx, params)
    assert diagnostics is not None
    export_rank = diagnostics["effective_rank_max"]
    assert 1 <= export_rank < ara_settings.lora_rank

    # mlp.down_proj was disabled -> its LoRA weights and bias must remain untouched.
    for li in range(2):
        mlp_mod: Any = model.get_layer_modules(li)["mlp.down_proj"][0]
        assert float(mlp_mod.lora_A["default"].weight.abs().max().item()) == 0.0
        assert float(mlp_mod.lora_B["default"].weight.abs().max().item()) == 0.0
        assert (li, "mlp.down_proj", 0) not in model._original_biases

        # attn.o_proj was modified, including bias.
        attn_mod: Any = model.get_layer_modules(li)["attn.o_proj"][0]
        assert float(attn_mod.lora_B["default"].weight.abs().max().item()) > 0.0
        assert (li, "attn.o_proj", 0) in model._original_biases

    with torch.no_grad():
        mod_logits = model.model(x).logits.detach().clone()
    assert not torch.allclose(mod_logits, base_logits, atol=1e-4)

    # Compact adapter export: rank on disk matches export_rank, and PEFT reloads exact logits + bias.
    adapter_dir = tmp_path / "compact_bias_adapter"
    model.save_adapter(str(adapter_dir), max_shard_size="1GB")
    saved_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert saved_cfg["r"] == export_rank
    assert saved_cfg["lora_alpha"] == export_rank
    assert saved_cfg["bias"] == "lora_only"

    # In-memory rank must be restored after export.
    assert model.peft_config.r == ara_settings.lora_rank
    assert model.peft_config.lora_alpha == ara_settings.lora_rank

    # Reload onto fresh base model and verify exact logits match.
    fresh = _build_tiny_torch_model(with_bias=True)
    reloaded = PeftModel.from_pretrained(fresh.model, str(adapter_dir)).eval()
    with torch.no_grad():
        reloaded_logits = reloaded(x).logits.detach()
    assert torch.allclose(reloaded_logits, mod_logits, atol=1e-5)

    # Fast reset must restore both LoRA weights AND original biases to exact baseline logits.
    model._zero_lora_weights()
    with torch.no_grad():
        reset_logits = model.model(x).logits.detach()
    assert torch.allclose(reset_logits, base_logits, atol=1e-6)


def test_optimize_component_weights_optuna_search_space() -> None:
    model = _build_tiny_torch_model(with_bias=False)
    settings = InitOnlySettings(model="tiny-llama-test", seed=12345)
    modifier = ARA(
        heretic_settings=settings,
        settings=ARASettings(lora_rank=4, optimize_component_weights=True),
    )
    modifier.good_prompt_count = 6
    modifier.bad_prompt_count = 6
    ctx = Context(settings, model)

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    saw_zero_mlp = False
    for _ in range(12):
        trial = study.ask()
        params = modifier.suggest_parameters(ctx, trial)
        assert params.component_weights is not None
        assert set(params.component_weights.keys()) == {"attn.o_proj", "mlp.down_proj"}
        assert params.component_weights["attn.o_proj"] >= 0.1
        assert params.component_weights["mlp.down_proj"] >= 0.0
        if params.component_weights["mlp.down_proj"] == 0.0:
            saw_zero_mlp = True
        study.tell(trial, 0.5)
    assert saw_zero_mlp
