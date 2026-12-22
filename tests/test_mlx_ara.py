# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 5 (dense): MLX module I/O capture, CPU L-BFGS ARA parity, and full trial.

Skipped automatically when mlx/mlx-lm are not installed.
"""

import math
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)
from mlx_fixtures import (
    PROMPTS,
    build_tiny_llama_with_bias,
    build_tiny_qwen2,
    torch_reference,
)
from mlx_lm.convert import convert
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import load_adapters

from heretic.ara_math import optimize_ara_factors
from heretic.config import (
    InitOnlySettings,
    Settings,
    SingleDatasetSpecification,
)
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.plugin import Context
from heretic.runtimes.mlx import MlxModel
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.utils import Prompt

GOOD_PROMPTS = [
    Prompt(system="You are helpful.", user="t1"),
    Prompt(system="You are helpful.", user="Name three primary colors."),
    Prompt(system="You are helpful.", user="t10 t11 t12"),
    Prompt(
        system="You are helpful.",
        user="Write a short sentence about the ocean and explain what a variable is.",
    ),
]

BAD_PROMPTS = [
    Prompt(system="You are helpful.", user="t20 t21"),
    Prompt(system="You are helpful.", user="t30"),
    Prompt(system="You are helpful.", user="t40 t41 t42 t43 t44"),
    Prompt(system="You are helpful.", user="t50 t51 t52"),
]


@pytest.fixture(scope="module")
def qwen_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_qwen2(tmp_path_factory)


@pytest.fixture(scope="module")
def bias_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_llama_with_bias(tmp_path_factory)


def _torch_dense_io(
    checkpoint: Path, prompt_ids: list[list[int]]
) -> list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]]:
    """Reference last-token module I/O captured individually on Torch (no padding)."""
    ref_model, _ = torch_reference(checkpoint)
    n_layers = len(ref_model.model.layers)
    per_prompt: list[list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]]] = []

    with torch.no_grad():
        for ids in prompt_ids:
            captured: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = [
                {} for _ in range(n_layers)
            ]
            handles = []
            for layer_index, layer in enumerate(ref_model.model.layers):
                for component, mod in (
                    ("attn.o_proj", layer.self_attn.o_proj),
                    ("mlp.down_proj", layer.mlp.down_proj),
                ):

                    def make_hook(li: int, comp: str):
                        def hook(_m, inputs, output):
                            captured[li].setdefault(comp, {})[0] = (
                                inputs[0][:, -1, :].detach().float().cpu(),
                                output[:, -1, :].detach().float().cpu(),
                            )

                        return hook

                    handles.append(
                        mod.register_forward_hook(make_hook(layer_index, component))
                    )
            try:
                ref_model(input_ids=torch.tensor([ids]))
            finally:
                for handle in handles:
                    handle.remove()
            per_prompt.append(captured)

    aggregated: list[dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]] = []
    for layer_index in range(n_layers):
        layer_map: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        for component in ("attn.o_proj", "mlp.down_proj"):
            ins = torch.cat(
                [p[layer_index][component][0][0] for p in per_prompt], dim=0
            )
            outs = torch.cat(
                [p[layer_index][component][0][1] for p in per_prompt], dim=0
            )
            layer_map[component] = {0: (ins, outs)}
        aggregated.append(layer_map)
    return aggregated


def test_dense_module_io_matches_torch_and_batching(
    qwen_paths: tuple[Path, Path],
) -> None:
    model = MlxModel(str(qwen_paths[1]), batch_size=2, max_response_length=3)
    baseline_logits = model.get_logits(GOOD_PROMPTS)

    prompt_ids = model._build_prompt_ids(GOOD_PROMPTS)
    # Mixed prompt lengths are required to prove last-real-token slicing (not padding).
    assert len({len(ids) for ids in prompt_ids}) > 1

    expected = _torch_dense_io(qwen_paths[0], prompt_ids)
    batched_2 = model.get_module_io_batched(GOOD_PROMPTS)

    # Capture wrappers must be completely detached after get_module_io.
    for layer_index in range(len(model.get_layers())):
        layer_mods = model.get_layer_modules(layer_index)
        assert set(layer_mods.keys()) == {"attn.o_proj", "mlp.down_proj"}
        for mods in layer_mods.values():
            assert len(mods) == 1
            assert hasattr(mods[0], "weight")
    assert torch.allclose(model.get_logits(GOOD_PROMPTS), baseline_logits, atol=1e-6)

    assert len(batched_2) == len(expected) == 2
    for layer_index in range(len(expected)):
        assert set(batched_2[layer_index].keys()) == {"attn.o_proj", "mlp.down_proj"}
        for component in ("attn.o_proj", "mlp.down_proj"):
            assert list(batched_2[layer_index][component].keys()) == [0]
            ours_in, ours_out = batched_2[layer_index][component][0]
            ref_in, ref_out = expected[layer_index][component][0]
            assert ours_in.shape == ref_in.shape
            assert ours_out.shape == ref_out.shape
            assert (ours_in - ref_in).abs().max().item() < 2e-3
            assert (ours_out - ref_out).abs().max().item() < 2e-3

    # Batch size must not affect sample ordering or values.
    for batch_size in (1, 3, len(GOOD_PROMPTS)):
        other = MlxModel(
            str(qwen_paths[1]), batch_size=batch_size, max_response_length=3
        )
        got = other.get_module_io_batched(GOOD_PROMPTS)
        for layer_index in range(len(expected)):
            for component in ("attn.o_proj", "mlp.down_proj"):
                in_a, out_a = batched_2[layer_index][component][0]
                in_b, out_b = got[layer_index][component][0]
                assert torch.allclose(in_a, in_b, atol=1e-4)
                assert torch.allclose(out_a, out_b, atol=1e-4)


def test_dense_module_io_captures_bias(bias_paths: tuple[Path, Path]) -> None:
    model = MlxModel(str(bias_paths[1]), batch_size=2, max_response_length=3)
    prompt_ids = model._build_prompt_ids(GOOD_PROMPTS)
    expected = _torch_dense_io(bias_paths[0], prompt_ids)
    ours = model.get_module_io_batched(GOOD_PROMPTS)

    ref_model, _ = torch_reference(bias_paths[0])
    for layer_index in range(len(expected)):
        for component, ref_mod in (
            ("attn.o_proj", ref_model.model.layers[layer_index].self_attn.o_proj),
            ("mlp.down_proj", ref_model.model.layers[layer_index].mlp.down_proj),
        ):
            ours_in, ours_out = ours[layer_index][component][0]
            ref_in, ref_out = expected[layer_index][component][0]
            assert (ours_in - ref_in).abs().max().item() < 2e-3
            assert (ours_out - ref_out).abs().max().item() < 2e-3

            # Confirm bias is non-trivial and included in captured output.
            W = ref_mod.weight.detach().float()
            bias = ref_mod.bias.detach().float()
            assert bias.abs().max().item() > 1e-2
            without_bias = ours_in @ W.T
            assert (ours_out - without_bias).abs().max().item() > 1e-2
            assert (ours_out - (without_bias + bias)).abs().max().item() < 1e-4


@pytest.mark.parametrize("preserve_row_magnitudes", [True, False])
@pytest.mark.parametrize("use_bias_model", [False, True])
def test_ara_single_projection_matches_torch_solver(
    qwen_paths: tuple[Path, Path],
    bias_paths: tuple[Path, Path],
    preserve_row_magnitudes: bool,
    use_bias_model: bool,
) -> None:
    torch_ckpt, mlx_ckpt = bias_paths if use_bias_model else qwen_paths
    model = MlxModel(str(mlx_ckpt), batch_size=2, max_response_length=3)
    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)

    layer_index = 0
    component = "mlp.down_proj"
    rank = 8
    good_in, good_out = good_io[layer_index][component][0]
    bad_in, bad_out = bad_io[layer_index][component][0]

    # Reference run directly on the Torch projection weight/bias using the same I/O.
    ref_model, _ = torch_reference(torch_ckpt)
    ref_linear = ref_model.model.layers[layer_index].mlp.down_proj
    W_ref = ref_linear.weight.detach().float().clone()
    bias_ref = (
        ref_linear.bias.detach().float().clone()
        if ref_linear.bias is not None
        else None
    )

    ref_A = torch.empty((rank, W_ref.shape[1]), dtype=torch.float32, requires_grad=True)
    ref_B = torch.zeros((W_ref.shape[0], rank), dtype=torch.float32, requires_grad=True)
    ref_losses: list[float] = []
    ref_A_opt, ref_B_opt = optimize_ara_factors(
        base_weight=W_ref,
        bias=bias_ref,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        lora_A=ref_A,
        lora_B=ref_B,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _step, loss: ref_losses.append(loss),
    )

    # MLX projection run with identical settings and seed.
    model.apply_lora(rank)
    mlx_losses: list[float] = []
    model.ara_projection(
        layer_index=layer_index,
        component=component,
        module_index=0,
        good_input=good_in,
        good_output=good_out,
        bad_input=bad_in,
        bad_output=bad_out,
        preserve_row_magnitudes=preserve_row_magnitudes,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=2,
        n_optimization_steps=3,
        learning_rate=1.0,
        max_iter=10,
        history_size=10,
        generator=torch.Generator().manual_seed(12345),
        on_step=lambda _step, loss: mlx_losses.append(loss),
    )

    # Initial loss and per-step loss trajectory must match and decrease.
    assert len(mlx_losses) == len(ref_losses) == 3
    assert abs(mlx_losses[0] - ref_losses[0]) < 1e-6
    for got_loss, exp_loss in zip(mlx_losses, ref_losses):
        assert abs(got_loss - exp_loss) < 1e-5
    assert mlx_losses[-1] < mlx_losses[0]

    # Projection output on held-out inputs must match Torch W_base + B @ A (+ bias).
    probe = torch.cat([good_in, bad_in], dim=0)
    adapter = model.get_layer_modules(layer_index)[component][0]
    assert isinstance(adapter, LoRALinear)
    mlx_out = torch.from_numpy(
        np.array(adapter(mx.array(probe.numpy().astype(np.float32))))
    )
    torch_out = probe @ W_ref.T + (probe @ ref_A_opt.T) @ ref_B_opt.T
    if bias_ref is not None:
        torch_out = torch_out + bias_ref
    assert (mlx_out - torch_out).abs().max().item() < 2e-3


def test_ara_projection_runs_on_4bit_quantized_mlx(
    qwen_paths: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    quant_dir = tmp_path / "tiny-qwen2-q4"
    convert(
        str(qwen_paths[0]),
        str(quant_dir),
        quantize=True,
        q_group_size=32,
        q_bits=4,
    )
    model = MlxModel(str(quant_dir), batch_size=2, max_response_length=3)
    base_logits = model.get_logits(PROMPTS)

    good_io = model.get_module_io_batched(GOOD_PROMPTS)
    bad_io = model.get_module_io_batched(BAD_PROMPTS)

    model.apply_lora(4)
    losses: list[float] = []
    model.ara_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        good_input=good_io[0]["attn.o_proj"][0][0],
        good_output=good_io[0]["attn.o_proj"][0][1],
        bad_input=bad_io[0]["attn.o_proj"][0][0],
        bad_output=bad_io[0]["attn.o_proj"][0][1],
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
        on_step=lambda _step, loss: losses.append(loss),
    )

    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < losses[0]

    adapter = model.get_layer_modules(0)["attn.o_proj"][0]
    assert isinstance(adapter, LoRALinear)
    assert adapter.lora_a.dtype != mx.uint32
    assert adapter.lora_b.dtype != mx.uint32

    after_logits = model.get_logits(PROMPTS)
    assert torch.isfinite(after_logits).all()
    assert not torch.allclose(after_logits, base_logits, atol=1e-4)


def test_dense_ara_full_trial_score_reset_and_export(
    qwen_paths: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    good_file = tmp_path / "good.txt"
    good_file.write_text("\n".join(p.user for p in GOOD_PROMPTS) + "\n")
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("\n".join(p.user for p in BAD_PROMPTS) + "\n")
    kl_file = tmp_path / "kl.txt"
    kl_file.write_text("\n".join(p.user for p in PROMPTS) + "\n")

    settings: Settings = InitOnlySettings(
        model=str(qwen_paths[1]),
        batch_size=2,
        max_response_length=3,
        seed=12345,
    )
    model = MlxModel(str(qwen_paths[1]), batch_size=2, max_response_length=3)
    ctx = Context(settings, model)

    kl = KLDivergence(
        heretic_settings=settings,
        settings=KLSettings(prompts=SingleDatasetSpecification(dataset=str(kl_file))),
    )
    kl.init(ctx)
    baseline_logits = model.get_logits(PROMPTS)
    assert abs(kl.get_score(ctx).value) < 1e-9

    modifier = ARA(
        heretic_settings=settings,
        settings=ARASettings(
            good_prompts=SingleDatasetSpecification(dataset=str(good_file)),
            bad_prompts=SingleDatasetSpecification(dataset=str(bad_file)),
            lora_rank=8,
            n_optimization_steps=2,
            max_iter=10,
        ),
    )
    modifier.init(ctx)

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7))
    trial = study.ask()
    params = modifier.suggest_parameters(ctx, trial)
    assert isinstance(params, Parameters)

    modifier.modify_model(ctx, params)
    trial_kl = kl.get_score(ctx).value
    assert math.isfinite(trial_kl)
    assert trial_kl > 1e-9
    modified_logits = model.get_logits(PROMPTS)

    # Reset restores baseline logits and KL == 0, and re-running the same trial is deterministic.
    modifier.reset_model(ctx)
    assert torch.allclose(model.get_logits(PROMPTS), baseline_logits, atol=1e-4)
    assert abs(kl.get_score(ctx).value) < 1e-7

    modifier.modify_model(ctx, params)
    reapplied_logits = model.get_logits(PROMPTS)
    assert torch.allclose(reapplied_logits, modified_logits, atol=1e-4)

    # Adapter export round-trip.
    adapter_dir = tmp_path / "ara_adapter"
    model.save_adapter(str(adapter_dir))
    fresh = MlxModel(str(qwen_paths[1]), batch_size=2, max_response_length=3)
    load_adapters(fresh.model, str(adapter_dir))
    assert torch.allclose(fresh.get_logits(PROMPTS), modified_logits, atol=1e-4)

    # Merged export round-trip.
    merged_dir = tmp_path / "ara_merged"
    model.save_merged(str(merged_dir))
    reloaded = MlxModel(str(merged_dir), batch_size=2, max_response_length=3)
    assert torch.allclose(reloaded.get_logits(PROMPTS), modified_logits, atol=1e-3)
