# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Parity and edge-case tests for the MLX-native ARA solver."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)

from mlx import nn
from mlx_lm.convert import convert
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.tuner.utils import load_adapters

import heretic.runtimes.mlx.model as mlx_model_mod
from heretic.ara_math import (
    AraDivergenceError,
    optimize_ara_factors,
    optimize_ara_projection,
)
from heretic.runtimes.mlx.ara_math import (
    _quantized_row_norms,
    linear_projection_shape,
    optimize_ara_factors_mlx,
    optimize_ara_projection_mlx,
)
from heretic.runtimes.mlx.model import (
    MlxModel,
    _dequantize_linear_weight,
    _extract_linear_bias_mlx,
)
from tests.mlx_fixtures import (
    PROMPTS,
    build_tiny_llama_with_bias,
    build_tiny_qwen2,
    build_tiny_qwen2_moe,
)

GOOD_PROMPTS = PROMPTS[:2]
BAD_PROMPTS = PROMPTS[2:]


def _make_dense_problem(
    out_f: int, in_f: int, *, with_bias: bool, seed: int = 11
) -> tuple[
    nn.Linear,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    torch.manual_seed(seed)
    W_t = torch.randn(out_f, in_f, dtype=torch.float32) * 0.05
    bias_t = torch.randn(out_f, dtype=torch.float32) * 0.1 if with_bias else None

    lin = nn.Linear(in_f, out_f, bias=with_bias)
    lin.weight = mx.array(W_t.numpy())
    if bias_t is not None:
        lin.bias = mx.array(bias_t.numpy())
        mx.eval(lin.weight, lin.bias)
    else:
        mx.eval(lin.weight)

    good_in = torch.randn(12, in_f, dtype=torch.float32) * 0.5
    bad_in = torch.randn(12, in_f, dtype=torch.float32) * 0.5 + 0.2
    # Match real bf16 module captures so step-0 does not sit on the
    # non-differentiable ||x - y||_2 = 0 cusp where 1-ULP GEMM diffs flip subgradients.
    good_out = (
        (good_in @ W_t.T + (bias_t if bias_t is not None else 0.0))
        .to(torch.bfloat16)
        .float()
    )
    bad_out = (
        (bad_in @ W_t.T + (bias_t if bias_t is not None else 0.0))
        .to(torch.bfloat16)
        .float()
    )
    return lin, W_t, bias_t, good_in, good_out, bad_in, bad_out


@pytest.mark.parametrize("preserve_row_magnitudes", [True, False])
@pytest.mark.parametrize("with_bias", [False, True])
def test_mlx_ara_dense_matches_cpu_reference(
    preserve_row_magnitudes: bool, with_bias: bool
) -> None:
    lin, W_t, bias_t, good_in, good_out, bad_in, bad_out = _make_dense_problem(
        64, 128, with_bias=with_bias
    )
    rank = 8
    ref_losses: list[float] = []
    la_ref = torch.empty((rank, 128), dtype=torch.float32, requires_grad=True)
    lb_ref = torch.zeros((64, rank), dtype=torch.float32, requires_grad=True)
    gen_ref = torch.Generator().manual_seed(12345)
    optimize_ara_factors(
        base_weight=W_t,
        bias=bias_t,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=la_ref,
        lora_B=lb_ref,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=gen_ref,
        on_step=lambda _s, loss: ref_losses.append(loss),
    )

    mlx_losses: list[float] = []
    gen_mlx = torch.Generator().manual_seed(12345)
    la_mx, lb_mx = optimize_ara_factors_mlx(
        linear=lin,
        expert_index=None,
        dequantize_weight=_dequantize_linear_weight,
        bias=_extract_linear_bias_mlx(lin, None),
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=rank,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=gen_mlx,
        on_step=lambda _s, loss: mlx_losses.append(loss),
    )

    # Identical RNG consumption across CPU and MLX paths.
    assert torch.equal(gen_ref.get_state(), gen_mlx.get_state())
    assert len(mlx_losses) == len(ref_losses) == 3
    assert abs(mlx_losses[0] - ref_losses[0]) < 1e-6
    assert mlx_losses[-1] < mlx_losses[0]
    # Non-convex kNN L-BFGS trajectories can diverge slightly across 30 steps
    # due to float32 GEMM rounding; verify both reach the same loss basin.
    assert abs(mlx_losses[-1] - ref_losses[-1]) < 3e-2
    assert np.all(np.isfinite(np.array(la_mx)))
    assert np.all(np.isfinite(np.array(lb_mx)))

    # Single-iteration step verifies exact gradient + strong-Wolfe step parity.
    one_ref: list[float] = []
    one_mlx: list[float] = []
    la1 = torch.empty((rank, 128), dtype=torch.float32, requires_grad=True)
    lb1 = torch.zeros((64, rank), dtype=torch.float32, requires_grad=True)
    optimize_ara_factors(
        base_weight=W_t,
        bias=bias_t,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=la1,
        lora_B=lb1,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=1,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _s, loss: one_ref.append(loss),
    )
    optimize_ara_factors_mlx(
        linear=lin,
        expert_index=None,
        dequantize_weight=_dequantize_linear_weight,
        bias=_extract_linear_bias_mlx(lin, None),
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=rank,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=1,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _s, loss: one_mlx.append(loss),
    )
    assert abs(one_mlx[1] - one_ref[1]) < 1e-5


@pytest.mark.parametrize("preserve_row_magnitudes", [True, False])
def test_mlx_ara_quantized_matches_cpu_dequantized_reference(
    preserve_row_magnitudes: bool,
) -> None:
    lin, _, _, good_in, _, bad_in, _ = _make_dense_problem(128, 128, with_bias=False)
    qlin = lin.to_quantized(group_size=32, bits=4, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)

    assert linear_projection_shape(qlin, None) == (128, 128)
    W_deq = _dequantize_linear_weight(qlin, None)
    W_t = torch.from_numpy(np.array(W_deq))

    # Verify chunked quantized row norms match full dequantization exactly.
    chunked = _quantized_row_norms(
        qlin.weight,
        qlin.scales,
        qlin.biases,
        group_size=qlin.group_size,
        bits=qlin.bits,
        mode=qlin.mode,
    )
    direct = mx.sqrt(mx.sum(W_deq * W_deq, axis=1))
    mx.eval(direct)
    assert float(mx.max(mx.abs(chunked - direct)).item()) < 1e-6

    good_out = (good_in @ W_t.T).to(torch.bfloat16).float()
    bad_out = (bad_in @ W_t.T).to(torch.bfloat16).float()
    rank = 8

    ref_losses: list[float] = []
    la_ref = torch.empty((rank, 128), dtype=torch.float32, requires_grad=True)
    lb_ref = torch.zeros((128, rank), dtype=torch.float32, requires_grad=True)
    optimize_ara_factors(
        base_weight=W_t,
        bias=None,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=la_ref,
        lora_B=lb_ref,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _s, loss: ref_losses.append(loss),
    )

    mlx_losses: list[float] = []
    la_mx, lb_mx = optimize_ara_factors_mlx(
        linear=qlin,
        expert_index=None,
        dequantize_weight=_dequantize_linear_weight,
        bias=None,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=rank,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=4,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _s, loss: mlx_losses.append(loss),
    )

    assert len(mlx_losses) == len(ref_losses) == 3
    assert abs(mlx_losses[0] - ref_losses[0]) < 1e-5
    assert mlx_losses[-1] < mlx_losses[0]
    assert abs(mlx_losses[-1] - ref_losses[-1]) < 3e-2
    assert np.all(np.isfinite(np.array(la_mx)))
    assert np.all(np.isfinite(np.array(lb_mx)))


def test_mlx_ara_quantized_switch_expert_and_edge_cases() -> None:
    slin = SwitchLinear(128, 64, 4, bias=True)
    qslin = slin.to_quantized(group_size=32, bits=4, mode="affine")
    mx.eval(qslin.weight, qslin.scales, qslin.biases, qslin.bias)

    assert linear_projection_shape(slin, 2) == (64, 128)
    assert linear_projection_shape(qslin, 2) == (64, 128)

    W_t = torch.from_numpy(np.array(_dequantize_linear_weight(qslin, 2)))
    bias_t = torch.from_numpy(np.array(_extract_linear_bias_mlx(qslin, 2)))
    torch.manual_seed(5)
    good_in = torch.randn(3, 128) * 0.5
    bad_in = torch.randn(2, 128) * 0.5 + 0.2
    good_out = good_in @ W_t.T + bias_t
    bad_out = bad_in @ W_t.T + bias_t

    # neighbor_count > sample count (sparse MoE expert)
    losses: list[float] = []
    la_mx, lb_mx = optimize_ara_factors_mlx(
        linear=qslin,
        expert_index=2,
        dequantize_weight=_dequantize_linear_weight,
        bias=_extract_linear_bias_mlx(qslin, 2),
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=4,
        preserve_row_magnitudes=True,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=10,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=8,
        history_size=10,
        generator=torch.Generator().manual_seed(99),
        on_step=lambda _s, loss: losses.append(loss),
    )
    assert len(losses) == 2
    assert losses[-1] <= losses[0]
    assert np.all(np.isfinite(np.array(la_mx)))
    assert np.all(np.isfinite(np.array(lb_mx)))

    # n_optimization_steps == 0 returns initial A and zero B without calling on_step.
    called = False

    def _on_step(_s: int, _l: float) -> None:
        nonlocal called
        called = True

    la0, lb0 = optimize_ara_factors_mlx(
        linear=qslin,
        expert_index=2,
        dequantize_weight=_dequantize_linear_weight,
        bias=None,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=4,
        preserve_row_magnitudes=False,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=0,
        learning_rate=1.0,
        max_iter=8,
        history_size=10,
        generator=torch.Generator().manual_seed(99),
        on_step=_on_step,
    )
    assert not called
    assert float(mx.max(mx.abs(lb0)).item()) == 0.0
    assert la0.shape == (4, 128)


def test_mlx_ara_fast_path_e2e_reset_and_adapter_reload(
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_dir, _ = build_tiny_qwen2(tmp_path_factory)
    quant_dir = tmp_path / "tiny-qwen2-q4"
    convert(str(torch_dir), str(quant_dir), quantize=True, q_group_size=32, q_bits=4)

    # Force the MLX ARA path on the tiny quantized model.
    monkeypatch.setattr(mlx_model_mod, "MLX_ARA_MIN_ELEMENTS", 0)

    model = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    base_logits = model.get_logits(PROMPTS)

    # MLX-native ARA on quantized projection + reset + reload.
    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)
    model.apply_lora(4)
    losses: list[float] = []
    model.ara_projection(
        layer_index=0,
        component="mlp.down_proj",
        module_index=0,
        good_input=good_io[0]["mlp.down_proj"][0][0],
        good_output=good_io[0]["mlp.down_proj"][0][1],
        bad_input=bad_io[0]["mlp.down_proj"][0][0],
        bad_output=bad_io[0]["mlp.down_proj"][0][1],
        preserve_row_magnitudes=True,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _s, loss: losses.append(loss),
    )
    assert len(losses) == 3
    assert losses[-1] < losses[0]
    ara_logits = model.get_logits(PROMPTS)
    assert not torch.allclose(ara_logits, base_logits, atol=1e-4)

    ara_dir = tmp_path / "ara_adapter"
    model.save_adapter(str(ara_dir))
    reloaded_ara = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    load_adapters(reloaded_ara.model, str(ara_dir))
    assert torch.allclose(reloaded_ara.get_logits(PROMPTS), ara_logits, atol=1e-5)

    assert model.reset_model() is True
    assert torch.allclose(model.get_logits(PROMPTS), base_logits, atol=1e-6)


def test_mlx_ara_and_svd_quantized_moe_e2e(
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_dir, _ = build_tiny_qwen2_moe(tmp_path_factory)
    quant_dir = tmp_path / "tiny-qwen2-moe-q4"
    convert(str(torch_dir), str(quant_dir), quantize=True, q_group_size=32, q_bits=4)

    # 1. Force MLX-native ARA on quantized SwitchLinear + shared expert + attn.o_proj.
    monkeypatch.setattr(mlx_model_mod, "MLX_ARA_MIN_ELEMENTS", 0)
    model = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    base_logits = model.get_logits(PROMPTS)
    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)
    model.apply_lora(4)
    modified = 0
    for comp, mod_map in good_io[0].items():
        for idx, (g_in, g_out) in mod_map.items():
            if idx not in bad_io[0].get(comp, {}):
                continue
            b_in, b_out = bad_io[0][comp][idx]
            model.ara_projection(
                layer_index=0,
                component=comp,
                module_index=idx,
                good_input=g_in,
                good_output=g_out,
                bad_input=b_in,
                bad_output=b_out,
                preserve_row_magnitudes=True,
                preserve_good_behavior_weight=0.5,
                steer_bad_behavior_weight=0.5,
                overcorrect_relative_weight=0.5,
                neighbor_count=2,
                n_optimization_steps=2,
                learning_rate=1.0,
                max_iter=10,
                history_size=10,
                generator=torch.Generator().manual_seed(12345),
            )
            modified += 1
    assert modified > 1
    ara_logits = model.get_logits(PROMPTS)
    assert not torch.allclose(ara_logits, base_logits, atol=1e-4)

    ara_dir = tmp_path / "moe_ara_adapter"
    model.save_adapter(str(ara_dir))
    reloaded = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    load_adapters(reloaded.model, str(ara_dir))
    assert torch.allclose(reloaded.get_logits(PROMPTS), ara_logits, atol=1e-5)

    merged_dir = tmp_path / "moe_ara_merged"
    model.save_merged(str(merged_dir))
    merged = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    assert torch.isfinite(merged.get_logits(PROMPTS)).all()

    # 2. Multi-direction (SVDAbliteration-style) abliteration on 4-bit SwitchGLU MoE.
    h_dim = reloaded.get_residuals(GOOD_PROMPTS).shape[-1]
    Q = torch.linalg.qr(
        torch.randn(h_dim, 2, generator=torch.Generator().manual_seed(7)),
        mode="reduced",
    ).Q
    for norm in ("none", "pre", "full"):
        m_svd = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
        base_l = m_svd.get_logits(PROMPTS)
        m_svd.apply_lora(2)
        for comp, mods in m_svd.get_layer_modules(0).items():
            for idx in range(len(mods)):
                err = m_svd.abliterate_projection(
                    layer_index=0,
                    component=comp,
                    module_index=idx,
                    direction=Q,
                    weight=0.5,
                    row_normalization=norm,
                    seed=12345,
                )
                assert (err is not None) == (norm == "full")
        mod_l = m_svd.get_logits(PROMPTS)
        assert not torch.allclose(mod_l, base_l, atol=1e-4)
        ad_dir = tmp_path / f"moe_svd_{norm}"
        m_svd.save_adapter(str(ad_dir))
        m_re = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
        load_adapters(m_re.model, str(ad_dir))
        assert torch.allclose(m_re.get_logits(PROMPTS), mod_l, atol=1e-5)
        assert m_svd.reset_model() is True
        assert torch.allclose(m_svd.get_logits(PROMPTS), base_l, atol=1e-6)


@pytest.mark.parametrize("row_norm_mode", ["penalty", "reproject", "loss_only"])
@pytest.mark.parametrize(
    "overcorrection_mode", ["triplet", "hinge", "cosine", "unbounded"]
)
def test_mlx_ara_phase21_modes_match_torch_reference(
    row_norm_mode: str,
    overcorrection_mode: str,
) -> None:
    lin, W_t, bias_t, good_in, good_out, bad_in, bad_out = _make_dense_problem(
        64, 128, with_bias=True, seed=21
    )
    rank = 8
    ref_losses: list[float] = []
    la_ref = torch.empty((rank, 128), dtype=torch.float32, requires_grad=True)
    lb_ref = torch.zeros((64, rank), dtype=torch.float32, requires_grad=True)
    ref_A, ref_B, _, ref_stats = optimize_ara_projection(
        base_weight=W_t,
        bias=bias_t,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=la_ref,
        lora_B=lb_ref,
        preserve_row_magnitudes=True,
        row_norm_mode=row_norm_mode,
        row_norm_penalty_weight=1.0,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.6,
        overcorrection_mode=overcorrection_mode,
        neighbor_count=4,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=1,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        seed=12345,
        on_step=lambda _s, loss: ref_losses.append(loss),
    )

    mlx_losses: list[float] = []
    la_mx, lb_mx, _, mlx_stats = optimize_ara_projection_mlx(
        linear=lin,
        expert_index=None,
        dequantize_weight=_dequantize_linear_weight,
        bias=_extract_linear_bias_mlx(lin, None),
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=rank,
        preserve_row_magnitudes=True,
        row_norm_mode=row_norm_mode,
        row_norm_penalty_weight=1.0,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.6,
        overcorrection_mode=overcorrection_mode,
        neighbor_count=4,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=1,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        seed=12345,
        on_step=lambda _s, loss: mlx_losses.append(loss),
    )
    assert len(mlx_losses) == len(ref_losses) == 2
    assert abs(mlx_losses[0] - ref_losses[0]) < 1e-5
    assert abs(mlx_losses[1] - ref_losses[1]) < 1e-4
    assert np.all(np.isfinite(np.array(la_mx)))
    assert np.all(np.isfinite(np.array(lb_mx)))
    assert (mlx_stats.reprojection_error is not None) == (
        ref_stats.reprojection_error is not None
    )
    if row_norm_mode == "reproject":
        assert mlx_stats.reprojection_error is not None
        assert ref_stats.reprojection_error is not None
        assert abs(mlx_stats.reprojection_error - ref_stats.reprojection_error) < 1e-3
    assert np.allclose(np.array(la_mx), ref_A.numpy(), atol=5e-3)
    assert np.allclose(np.array(lb_mx), ref_B.numpy(), atol=5e-3)


def test_mlx_ara_divergence_and_bounded_oc_above_one() -> None:
    lin, _, _, good_in, good_out, bad_in, bad_out = _make_dense_problem(
        64, 128, with_bias=False, seed=31
    )
    qlin = lin.to_quantized(group_size=32, bits=4, mode="affine")
    mx.eval(qlin.weight, qlin.scales, qlin.biases)

    bad_out_nan = bad_out.clone()
    bad_out_nan[0, 0] = float("nan")
    with pytest.raises(AraDivergenceError):
        optimize_ara_projection_mlx(
            linear=qlin,
            expert_index=None,
            dequantize_weight=_dequantize_linear_weight,
            bias=None,
            good_input=good_in,
            good_output=good_out,
            bad_input=bad_in,
            bad_output=bad_out_nan,
            rank=8,
            preserve_row_magnitudes=True,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.5,
            neighbor_count=4,
            n_optimization_steps=2,
            learning_rate=1.0,
            max_iter=5,
            history_size=5,
            generator=torch.Generator().manual_seed(1),
        )

    # oc=1.3 with penalty + triplet stays finite and preserves actual row norms.
    W_deq = torch.from_numpy(np.array(_dequantize_linear_weight(qlin, None)))
    W_norms = torch.linalg.vector_norm(W_deq, dim=1)
    la_mx, lb_mx, _, _ = optimize_ara_projection_mlx(
        linear=qlin,
        expert_index=None,
        dequantize_weight=_dequantize_linear_weight,
        bias=None,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        rank=8,
        preserve_row_magnitudes=True,
        row_norm_mode="penalty",
        row_norm_penalty_weight=2.0,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=1.3,
        overcorrection_mode="triplet",
        neighbor_count=4,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(7),
    )
    A_t = torch.from_numpy(np.array(la_mx))
    B_t = torch.from_numpy(np.array(lb_mx))
    assert torch.isfinite(A_t).all() and torch.isfinite(B_t).all()
    eff_norms = torch.linalg.vector_norm(W_deq + B_t @ A_t, dim=1)
    rel_err = ((eff_norms - W_norms).abs() / W_norms).median().item()
    assert rel_err < 0.05


def test_mlx_ara_bias_opt_reset_merge_and_adapter_guard(
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, mlx_bias_dir = build_tiny_llama_with_bias(tmp_path_factory)
    monkeypatch.setattr(mlx_model_mod, "MLX_ARA_MIN_ELEMENTS", 0)

    model = MlxModel(str(mlx_bias_dir), batch_size=2, max_response_length=3)
    base_logits = model.get_logits(PROMPTS)
    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)

    model.apply_lora(6, optimize_bias=True)
    stats = model.ara_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        good_input=good_io[0]["attn.o_proj"][0][0],
        good_output=good_io[0]["attn.o_proj"][0][1],
        bad_input=bad_io[0]["attn.o_proj"][0][0],
        bad_output=bad_io[0]["attn.o_proj"][0][1] + 0.5,
        preserve_row_magnitudes=True,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        optimize_bias=True,
    )
    assert stats.bias_modified is True
    mod_logits = model.get_logits(PROMPTS)
    assert not torch.allclose(mod_logits, base_logits, atol=1e-4)

    # Adapter export rejects modified biases loudly instead of silently dropping them.
    with pytest.raises(ValueError, match="bias"):
        model.save_adapter(str(tmp_path / "should_fail"))

    # Merged export preserves modified biases exactly.
    merged_dir = tmp_path / "bias_merged"
    model.save_merged(str(merged_dir))
    reloaded = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    assert torch.allclose(reloaded.get_logits(PROMPTS), mod_logits, atol=1e-4)

    # Reload model and verify fast reset restores original biases cleanly.
    model2 = MlxModel(str(mlx_bias_dir), batch_size=2, max_response_length=3)
    model2.apply_lora(6, optimize_bias=True)
    model2.ara_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        good_input=good_io[0]["attn.o_proj"][0][0],
        good_output=good_io[0]["attn.o_proj"][0][1],
        bad_input=bad_io[0]["attn.o_proj"][0][0],
        bad_output=bad_io[0]["attn.o_proj"][0][1] + 0.5,
        preserve_row_magnitudes=True,
        preserve_good_behavior_weight=0.3,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=2,
        learning_rate=1.0,
        max_iter=8,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        optimize_bias=True,
    )
    assert not torch.allclose(model2.get_logits(PROMPTS), base_logits, atol=1e-4)
    assert model2.reset_model() is True
    assert torch.allclose(model2.get_logits(PROMPTS), base_logits, atol=1e-6)


def test_mlx_ara_compact_svd_adapter_export_dense_and_moe(
    tmp_path_factory: pytest.TempPathFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_dir, _ = build_tiny_qwen2_moe(tmp_path_factory)
    quant_dir = tmp_path / "tiny-qwen2-moe-q4-svd"
    convert(str(torch_dir), str(quant_dir), quantize=True, q_group_size=32, q_bits=4)
    monkeypatch.setattr(mlx_model_mod, "MLX_ARA_MIN_ELEMENTS", 0)

    model = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)

    full_rank = 12
    model.apply_lora(full_rank)
    max_eff = 0
    for comp, mod_map in good_io[0].items():
        for idx, (g_in, g_out) in mod_map.items():
            if idx not in bad_io[0].get(comp, {}):
                continue
            b_in, b_out = bad_io[0][comp][idx]
            stats = model.ara_projection(
                layer_index=0,
                component=comp,
                module_index=idx,
                good_input=g_in,
                good_output=g_out,
                bad_input=b_in,
                bad_output=b_out,
                preserve_row_magnitudes=True,
                preserve_good_behavior_weight=0.3,
                steer_bad_behavior_weight=0.5,
                overcorrect_relative_weight=0.5,
                neighbor_count=2,
                n_optimization_steps=2,
                learning_rate=1.0,
                max_iter=8,
                history_size=10,
                generator=torch.Generator().manual_seed(12345),
                svd_energy_threshold=0.95,
            )
            max_eff = max(max_eff, stats.effective_rank)
    assert 1 <= max_eff < full_rank

    model.set_export_lora_rank(max_eff)
    before_logits = model.get_logits(PROMPTS)

    compact_dir = tmp_path / "compact_moe_adapter"
    model.save_adapter(str(compact_dir))
    cfg = json.loads((compact_dir / "adapter_config.json").read_text())
    assert cfg["lora_parameters"]["rank"] == max_eff

    reloaded = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    load_adapters(reloaded.model, str(compact_dir))
    assert torch.allclose(reloaded.get_logits(PROMPTS), before_logits, atol=1e-5)
