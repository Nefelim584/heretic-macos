# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import Tensor

from heretic.abliteration_math import compute_abliteration_factors
from heretic.backends import CpuBackend
from heretic.modifiers.svd_abliteration import (
    LayerDecision,
    Parameters,
    Settings,
    _AutoRank,
    _layer_basis,
    _whitened_layer_basis,
)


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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"energy_threshold": 0.0},
        {"energy_threshold": 1.1},
        {"energy_threshold": float("nan")},
        {"energy_threshold": True},
        {"k_max": 0},
        {"k_max": 1.5},
        {"k_max": True},
    ],
)
def test_invalid_auto_rank_settings(kwargs) -> None:
    with pytest.raises(ValidationError):
        Settings(k="auto", **kwargs)


@pytest.mark.parametrize(
    "spectrum,threshold,cap,k,rank,fraction,reason",
    [
        ([4, 3, 0], 0.64, 3, 1, 2, 0.64, "threshold"),
        ([4, 3, 0], 0.640001, 3, 2, 2, 1, "threshold"),
        ([4, 3, 0], 0.9, 1, 1, 2, 0.64, "k_max"),
        ([4, 3, 3], 0.7, 3, 3, 3, 1, "tie_expanded"),
        ([4, 3, 3], 0.7, 2, 1, 3, 16 / 34, "tie_capped"),
        ([3, 3, 1], 0.3, 1, 0, 3, 0, "tie_capped"),
        ([1, 1e-7], 1, 2, 1, 1, 1 / (1 + 1e-14), "numerical_rank"),
        ([0, 0], 0.9, 2, 0, 0, 0, "zero_signal"),
    ],
)
def test_auto_rank_decisions(
    spectrum, threshold, cap, k, rank, fraction, reason
) -> None:
    selector = _AutoRank(threshold, cap)
    d = torch.diag(torch.tensor(spectrum, dtype=torch.float32))
    q = _layer_basis(torch.zeros(len(spectrum)), d, selector, 0)
    expected = torch.eye(len(spectrum))[:, :k]
    torch.testing.assert_close(q @ q.T, expected @ expected.T)
    assert selector.layers == [
        {
            "k": k,
            "numerical_rank": rank,
            "energy_fraction": pytest.approx(fraction, abs=1e-12),
            "reason": reason,
        }
    ]


def test_auto_rank_is_monotone_across_ties_and_caps() -> None:
    d = torch.diag(torch.tensor([5.0, 4, 4, 2, 1]))
    for cap in range(1, 6):
        ranks = [
            _layer_basis(torch.zeros(5), d, _AutoRank(t, cap), 0).shape[1]
            for t in (0.01, 0.4, 0.5, 0.9, 0.95, 1.0)
        ]
        assert ranks == sorted(ranks)
        assert ranks[-1] == (1 if cap == 2 else cap)


def test_auto_rank_uses_whitened_energy_not_raw_energy() -> None:
    good = torch.tensor([[10.0, 0, 0], [-10.0, 0, 0]])
    bad = torch.diag(torch.tensor([10.0, 1, 0]))
    selector = _AutoRank(0.9, 3)
    q = _whitened_layer_basis(good, bad, selector, 0, 0.03)
    # The first axis is attenuated by sqrt(1 + 3 / 0.03).
    assert selector.layers[0]["k"] == 2
    torch.testing.assert_close(q @ q.T, torch.diag(torch.tensor([1.0, 1, 0])))
    empty = _whitened_layer_basis(good, torch.zeros_like(bad), selector, 1, 0.03)
    assert empty.shape == (3, 0)
    assert selector.layers[1]["reason"] == "zero_signal"


@pytest.mark.parametrize("strength", [0.0, -0.1, float("inf"), float("nan")])
def test_invalid_regularization(strength: float) -> None:
    with pytest.raises(ValidationError, match="whitening_regularization"):
        Settings(whitening=True, whitening_regularization=strength)


@pytest.mark.parametrize("n_good,width", [(4, 13), (15, 5)])
def test_whitening_matches_dense_cholesky(n_good: int, width: int) -> None:
    gen = torch.Generator().manual_seed(1516)
    good = torch.randn(n_good, width, generator=gen, dtype=torch.float64)
    good[0] = good[1]
    bad = torch.randn(7, width, generator=gen, dtype=torch.float64)
    alpha = 0.03
    q = _whitened_layer_basis(good, bad, 2, 0, alpha)

    # An independent whitening factor differs from ZCA by an orthogonal
    # change of coordinates. The restored subspace must be the same.
    cov = torch.cov(good.T)
    ridge = alpha * cov.trace() / width
    root = torch.linalg.cholesky(cov + ridge * torch.eye(width, dtype=good.dtype))
    white = torch.linalg.solve_triangular(root, (bad - good.mean(0)).T, upper=False)
    directions = torch.linalg.svd(white, full_matrices=False).U[:, :2]
    ref = torch.linalg.qr(root @ directions).Q
    torch.testing.assert_close(q.T @ q, torch.eye(2, dtype=q.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(q @ q.T, ref @ ref.T, atol=1e-10, rtol=0)


@pytest.mark.parametrize("variance", [0.0, 1.0])
def test_isotropic_or_constant_background_preserves_subspace(variance: float) -> None:
    eye = torch.eye(4)
    mean = torch.tensor([2.0, -2.0, 1.0, 3.0])
    good = mean + variance * torch.cat([eye, -eye])
    bad = mean + torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    q = _whitened_layer_basis(good, bad, 2, 0, 0.01)
    torch.testing.assert_close(q @ q.T, eye[:, :2] @ eye[:2])


def test_whitening_suppresses_high_variance_background() -> None:
    # Plain SVD selects the first axis; whitening exposes the weaker shift
    # in the zero-variance complement, even with fewer samples than features.
    good = torch.tensor([[1e5, 0, 0, 0], [-1e5, 0, 0, 0]])
    bad = torch.tensor([[10.0, 0, 0, 0], [0, 1.0, 0, 0]])
    plain = _layer_basis(good.mean(0), bad, 1, 0)
    q = _whitened_layer_basis(good, bad, 1, 0, 0.01)
    torch.testing.assert_close(
        plain @ plain.T, torch.diag(torch.tensor([1.0, 0, 0, 0]))
    )
    torch.testing.assert_close(q @ q.T, torch.diag(torch.tensor([0.0, 1, 0, 0])))


def test_whitening_rejects_nonfinite_inputs_and_insufficient_rank() -> None:
    good = torch.eye(3)
    bad = torch.ones(4, 3)
    with pytest.raises(ValueError, match="Non-finite good.*layer 3"):
        _whitened_layer_basis(good * torch.nan, bad, 1, 3, 0.01)
    with pytest.raises(ValueError, match="Non-finite.*layer 4"):
        _whitened_layer_basis(good, bad * torch.inf, 1, 4, 0.01)
    with pytest.raises(ValueError, match="numerical rank 1 at layer 5"):
        _whitened_layer_basis(good, bad, 2, 5, 0.01)


def factors(
    w: Tensor, q: Tensor, mode: str, rank: int
) -> tuple[Tensor, Tensor, float | None]:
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
    a, b, _ = factors(w, v[:, None], mode, rank)
    old_a, old_b, _ = factors(w, v, mode, rank)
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
    a, b, relative_error = factors(w, q, mode, rank)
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
        assert relative_error == pytest.approx(float(error / target.norm()), abs=2e-6)
        torch.testing.assert_close(error, s[rank:].norm(), atol=3e-6, rtol=1e-5)
        target = (u[:, :rank] * s[:rank]) @ vh[:rank]
    torch.testing.assert_close(b @ a, target, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["none", "pre"])
def test_padding_preserves_smaller_layer_and_never_truncates(mode: str) -> None:
    w = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    q = torch.eye(4)[:, :2]
    a, b, _ = factors(w, q, mode, 3)
    assert a.shape == (3, 5) and b.shape == (4, 3)
    assert torch.count_nonzero(a[2]) == torch.count_nonzero(b[:, 2]) == 0
    torch.testing.assert_close(b @ a, -0.8 * q @ q.T @ w)
    with pytest.raises(ValueError, match="cannot hold"):
        factors(w, q, mode, 1)


def test_full_reports_actual_randomized_error_and_repeats_with_seed() -> None:
    gen = torch.Generator().manual_seed(1517)
    w = torch.randn(24, 32, generator=gen)
    q = torch.linalg.qr(torch.randn(24, 10, generator=gen)).Q
    a, b, error = factors(w, q, "full", 2)
    normalized = F.normalize(w, dim=1)
    target = F.normalize(normalized - 0.8 * q @ (q.T @ normalized), dim=1)
    delta = target * w.norm(dim=1, keepdim=True) - w
    assert error == pytest.approx(
        float((delta - b @ a).norm() / delta.norm()), abs=2e-6
    )
    again_a, again_b, again_error = factors(w, q, "full", 2)
    assert torch.equal(a, again_a) and torch.equal(b, again_b)
    assert error == again_error
    assert factors(torch.zeros_like(w), q, "full", 2)[2] == 0


def test_full_rejects_unrepresentable_adapter_rank() -> None:
    with pytest.raises(ValueError, match="LoRA rank 4"):
        factors(torch.ones(5, 3), torch.eye(5)[:, :2], "full", 4)


def test_parameters_roundtrip_and_presentation() -> None:
    decisions: list[LayerDecision] = [
        {
            "k": 1,
            "numerical_rank": 3,
            "energy_fraction": 0.91,
            "reason": "threshold",
        },
        {
            "k": 0,
            "numerical_rank": 0,
            "energy_fraction": 0.0,
            "reason": "zero_signal",
        },
    ]
    params = Parameters(
        k="auto",
        weight=0.7,
        row_normalization="full",
        lora_rank=4,
        energy_threshold=0.9,
        k_max=8,
        layers=decisions,
    )
    assert Parameters.from_dict(params.to_dict()) == params
    assert params.to_presentation_dict()["layers"] == "1, 0"
    assert "whitening_regularization" not in params.to_dict()
