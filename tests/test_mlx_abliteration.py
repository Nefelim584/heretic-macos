# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX runtime: abliteration primitives, reset semantics, adapter/merged export.

Skipped automatically when mlx/mlx-lm are not installed. The reference factors
are computed with the exact Torch math from ``heretic.modifiers.abliteration``
(rank-1 for row_normalization none/pre, low-rank SVD for full) and written into
the MLX adapter; the module outputs are then compared against the Torch
formula, not against absolute constants.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)
from mlx_fixtures import PROMPTS, build_tiny_qwen2, torch_reference
from mlx_lm.tuner.utils import load_adapters

from heretic.backends import lowrank_svd
from heretic.runtimes.mlx import MlxModel

LAYER = 0
COMPONENT = "attn.o_proj"


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_qwen2(tmp_path_factory)


def make_model(paths: tuple[Path, Path]) -> MlxModel:
    return MlxModel(str(paths[1]), batch_size=1, max_response_length=3)


def base_weight(paths: tuple[Path, Path]) -> torch.Tensor:
    model, _ = torch_reference(paths[0])
    return model.model.layers[LAYER].self_attn.o_proj.weight.detach().float().clone()


def module_output(model: MlxModel, x: torch.Tensor) -> torch.Tensor:
    module = model.get_layer_modules(LAYER)[COMPONENT][0]
    y = module(mx.array(x.numpy().astype(np.float32)))
    return torch.from_numpy(np.array(y))


def rank1_factors(
    W: torch.Tensor, direction: torch.Tensor, weight: float, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact abliteration math for row_normalization none/pre."""
    W = W.clone()
    if mode != "none":
        row_norms = torch.linalg.vector_norm(W, dim=1, keepdim=True)
        W = F.normalize(W, p=2, dim=1)
    lora_A = (direction @ W).view(1, -1)
    lora_B = (-weight * direction).view(-1, 1)
    if mode == "pre":
        lora_B = row_norms * lora_B
    return lora_A, lora_B


def full_factors(
    W0: torch.Tensor,
    direction: torch.Tensor,
    weight: float,
    rank: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact abliteration math for row_normalization full (torch SVD on CPU)."""
    W = W0.clone()
    row_norms = torch.linalg.vector_norm(W, dim=1, keepdim=True)
    W_normalized = F.normalize(W, p=2, dim=1)

    lora_A = (direction @ W_normalized).view(1, -1)
    lora_B = (-weight * direction).view(-1, 1)

    adjusted = F.normalize(W_normalized + lora_B @ lora_A, p=2, dim=1)
    adjusted = adjusted * row_norms
    delta = adjusted - W

    torch.manual_seed(seed)
    U, S, Vh = torch.svd_lowrank(delta, q=2 * rank + 4, niter=6)
    U, S, Vh = U[:, :rank], S[:rank], Vh[:, :rank].T
    sqrt_S = torch.sqrt(S)
    return (torch.diag(sqrt_S) @ Vh), (U @ torch.diag(sqrt_S))


def test_layer_components_are_discovered(paths: tuple[Path, Path]) -> None:
    model = make_model(paths)

    assert len(model.get_layers()) == 2
    assert model.get_modifiable_components() == ["attn.o_proj", "mlp.down_proj"]
    for component in ("attn.o_proj", "mlp.down_proj"):
        modules = model.get_layer_modules(0)[component]
        assert len(modules) == 1
        assert hasattr(modules[0], "weight")


@pytest.mark.parametrize("mode", ["none", "pre"])
def test_rank1_correction_matches_torch(paths: tuple[Path, Path], mode: str) -> None:
    W0 = base_weight(paths)
    torch.manual_seed(7)
    direction = F.normalize(torch.randn(W0.shape[0]), dim=0)
    weight = 0.8

    lora_A, lora_B = rank1_factors(W0, direction, weight, mode)

    model = make_model(paths)
    model.apply_lora(1)
    model.set_lora_factors(LAYER, COMPONENT, 0, lora_A.T.numpy(), lora_B.T.numpy())

    torch.manual_seed(11)
    x = torch.randn(2, 3, W0.shape[1])
    ours = module_output(model, x)
    expected = x @ W0.T + (x @ lora_A.T) @ lora_B.T

    diff = (ours - expected).abs().max().item()
    assert diff < 2e-3, f"max|d| {diff}"


def test_full_normalization_uses_torch_svd(paths: tuple[Path, Path]) -> None:
    W0 = base_weight(paths)
    torch.manual_seed(7)
    direction = F.normalize(torch.randn(W0.shape[0]), dim=0)
    rank = 2
    lora_A, lora_B = full_factors(W0, direction, 0.8, rank, seed=12345)

    model = make_model(paths)
    model.apply_lora(rank)
    model.abliterate_projection(
        layer_index=LAYER,
        component=COMPONENT,
        module_index=0,
        direction=direction,
        weight=0.8,
        row_normalization="full",
        seed=12345,
    )
    adapter = model.get_layer_modules(LAYER)[COMPONENT][0]
    np.testing.assert_array_equal(np.asarray(adapter.linear.weight), W0.numpy())
    np.testing.assert_array_equal(np.asarray(adapter.lora_a), lora_A.T.numpy())
    np.testing.assert_array_equal(np.asarray(adapter.lora_b), lora_B.T.numpy())

    torch.manual_seed(11)
    x = torch.randn(2, 3, W0.shape[1])
    ours = module_output(model, x)
    expected = x @ W0.T + (x @ (lora_B @ lora_A).T)

    diff = (ours - expected).abs().max().item()
    assert diff < 2e-3, f"max|d| {diff}"


def test_reset_discards_and_reapply_is_deterministic(paths: tuple[Path, Path]) -> None:
    model = make_model(paths)
    base = model.get_logits(PROMPTS)

    W0 = base_weight(paths)
    torch.manual_seed(7)
    direction = F.normalize(torch.randn(W0.shape[0]), dim=0)
    lora_A, lora_B = rank1_factors(W0, direction, 0.8, "pre")

    model.apply_lora(1)
    model.set_lora_factors(LAYER, COMPONENT, 0, lora_A.T.numpy(), lora_B.T.numpy())
    corrected = model.get_logits(PROMPTS)
    assert not torch.allclose(base, corrected, atol=1e-3)

    adapter = model.get_layer_modules(LAYER)[COMPONENT][0]
    assert model.reset_model() is True
    assert model.get_layer_modules(LAYER)[COMPONENT][0] is adapter
    assert float(mx.abs(adapter.lora_a).max()) == 0.0
    assert float(mx.abs(adapter.lora_b).max()) == 0.0
    after_reset = model.get_logits(PROMPTS)
    assert torch.allclose(after_reset, base, atol=1e-4)

    # A fast reset must leave the adapter ready to write without apply_lora().
    model.set_lora_factors(LAYER, COMPONENT, 0, lora_A.T.numpy(), lora_B.T.numpy())
    reapplied = model.get_logits(PROMPTS)
    assert torch.allclose(reapplied, corrected, atol=1e-4)


def test_adapter_roundtrip(paths: tuple[Path, Path], tmp_path: Path) -> None:
    model = make_model(paths)
    W0 = base_weight(paths)
    torch.manual_seed(7)
    direction = F.normalize(torch.randn(W0.shape[0]), dim=0)
    lora_A, lora_B = rank1_factors(W0, direction, 0.8, "pre")

    model.apply_lora(1)
    model.set_lora_factors(LAYER, COMPONENT, 0, lora_A.T.numpy(), lora_B.T.numpy())
    before = model.get_logits(PROMPTS)

    adapter_dir = tmp_path / "adapter"
    model.save_adapter(str(adapter_dir))

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert config["num_layers"] == 2
    assert set(config["lora_parameters"]["keys"]) == {
        "self_attn.o_proj",
        "mlp.down_proj",
    }

    fresh = make_model(paths)
    load_adapters(fresh.model, str(adapter_dir))
    after = fresh.get_logits(PROMPTS)
    assert torch.allclose(before, after, atol=1e-4)


def test_merged_export_reloads(paths: tuple[Path, Path], tmp_path: Path) -> None:
    model = make_model(paths)
    W0 = base_weight(paths)
    torch.manual_seed(7)
    direction = F.normalize(torch.randn(W0.shape[0]), dim=0)
    lora_A, lora_B = rank1_factors(W0, direction, 0.8, "pre")

    model.apply_lora(1)
    model.set_lora_factors(LAYER, COMPONENT, 0, lora_A.T.numpy(), lora_B.T.numpy())
    before = model.get_logits(PROMPTS)

    merged_dir = tmp_path / "merged"
    model.save_merged(str(merged_dir))

    reloaded = MlxModel(str(merged_dir), batch_size=1, max_response_length=3)
    after = reloaded.get_logits(PROMPTS)
    assert torch.allclose(before, after, atol=1e-3)


def test_residuals_mean_matches_float64_reference(paths: tuple[Path, Path]) -> None:
    model = make_model(paths)
    residuals = model.get_residuals(PROMPTS)
    expected = residuals.to(torch.float64).mean(dim=0).to(torch.float32)

    ours = model.get_residuals_mean(PROMPTS)
    assert torch.allclose(ours, expected, atol=1e-6)

    # Batch size must not change the result (float64 accumulation).
    batched = MlxModel(str(paths[1]), batch_size=3, max_response_length=3)
    assert torch.allclose(batched.get_residuals_mean(PROMPTS), ours, atol=1e-6)


def test_backend_shim_for_torch_math(paths: tuple[Path, Path]) -> None:
    model = make_model(paths)
    assert model.backend.lowrank_svd_device(torch.device("cpu")) == torch.device("cpu")

    torch.manual_seed(3)
    weight = torch.randn(16, 16)
    first = lowrank_svd(weight, q=6, niter=4, seed=12345, backend=model.backend)
    second = lowrank_svd(weight, q=6, niter=4, seed=12345, backend=model.backend)

    for left, right in zip(first, second):
        assert torch.equal(left, right)
