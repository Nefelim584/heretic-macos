# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import Tensor

from heretic.abliteration_math import compute_abliteration_factors
from heretic.backends import CpuBackend
from heretic.modifiers.svd_abliteration import Settings, _layer_basis


def test_shift_is_not_centered_away() -> None:
    mean = torch.tensor([2.0, -3.0, 5.0])
    shift = torch.tensor([1.0, 2.0, 2.0])
    bad = (mean + shift).repeat(3, 1)
    q = _layer_basis(mean, bad, 1, 0)
    torch.testing.assert_close(q @ q.T, torch.outer(shift, shift) / 9)
    with pytest.raises(ValueError, match="k=2 exceeds numerical rank 1 at layer 4"):
        _layer_basis(mean, bad, 2, 4)


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_rank_two_including_repeated_singular_values(scale: float) -> None:
    mean = torch.tensor([5.0, 5.0, 5.0, 5.0])
    axes = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, -1]])
    bad = mean + torch.stack([scale * axes[0], axes[1], -scale * axes[0], -axes[1]])
    q = _layer_basis(mean, bad, 2, 0)
    torch.testing.assert_close(q.T @ q, torch.eye(2))
    torch.testing.assert_close(q @ q.T, axes.T @ axes / 2)


def test_degenerate_or_nonfinite_activations_are_rejected() -> None:
    mean = torch.ones(3)
    bad = torch.ones(4, 3)
    with pytest.raises(ValueError, match="numerical rank 0"):
        _layer_basis(mean, bad, 1, 0)
    bad[0, 1] = torch.inf
    with pytest.raises(ValueError, match="Non-finite.*layer 1"):
        _layer_basis(mean, bad, 1, 1)
    with pytest.raises(ValueError, match="Non-finite.*layer 2"):
        _layer_basis(mean * torch.nan, bad[1:], 1, 2)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k) -> None:
    with pytest.raises(ValidationError, match="k"):
        Settings(k=k)


def factors(w: Tensor, q: Tensor, mode: str, rank: int) -> tuple[Tensor, Tensor]:
    return compute_abliteration_factors(
        base_weight=w,
        direction=q,
        weight=0.8,
        row_normalization=mode,
        rank=rank,
        seed=12345,
        backend=CpuBackend(),
    )


@pytest.mark.parametrize("mode", ["none", "pre", "full"])
def test_single_column_matches_classic_direction(mode: str) -> None:
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(8, 11, generator=gen)
    v = F.normalize(torch.randn(8, generator=gen), dim=0)
    rank = 3 if mode == "full" else 1
    a, b = factors(w, v[:, None], mode, rank)
    old_a, old_b = factors(w, v, mode, rank)
    torch.testing.assert_close(b @ a, old_b @ old_a, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "mode,rank", [("none", 2), ("pre", 2), ("full", 3), ("full", 7)]
)
def test_delta_matches_explicit_projection_and_svd_error(mode: str, rank: int) -> None:
    gen = torch.Generator().manual_seed(42)
    w = torch.randn(7, 11, generator=gen)
    w[0].zero_()
    original = w.clone()
    q = torch.linalg.qr(torch.randn(7, 2, generator=gen)).Q
    a, b = factors(w, q, mode, rank)
    assert a.shape == (rank, 11) and b.shape == (7, rank)
    assert torch.equal(w, original)

    norms = w.norm(dim=1, keepdim=True)
    source = w if mode == "none" else F.normalize(w, dim=1)
    adjusted = (torch.eye(7) - 0.8 * (q @ q.T)) @ source
    if mode == "full":
        adjusted = F.normalize(adjusted, dim=1)
    if mode != "none":
        adjusted *= norms
    target = adjusted - w
    if mode == "full":
        torch.testing.assert_close(adjusted.norm(dim=1, keepdim=True), norms)
        # The randomized sketch spans this tiny matrix, so the discarded
        # singular values give the expected Frobenius reconstruction error.
        u, s, vh = torch.linalg.svd(target, full_matrices=False)
        error = torch.linalg.vector_norm(target - b @ a)
        torch.testing.assert_close(error, s[rank:].norm(), atol=3e-6, rtol=1e-5)
        target = (u[:, :rank] * s[:rank]) @ vh[:rank]
    torch.testing.assert_close(b @ a, target, atol=3e-6, rtol=1e-5)


def test_full_rejects_unrepresentable_adapter_rank() -> None:
    with pytest.raises(ValueError, match="LoRA rank 4"):
        factors(torch.ones(5, 3), torch.eye(5)[:, :2], "full", 4)
