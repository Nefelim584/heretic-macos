# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json

import optuna
import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from torch import Tensor

from heretic.abliteration_math import compute_abliteration_factors
from heretic.backends import CpuBackend
from heretic.config import InitOnlySettings, RuntimeKind
from heretic.modifier import validate_modifiers
from heretic.modifiers.svd_abliteration import (
    LayerDecision,
    Parameters,
    Settings,
    SVDAbliteration,
    _AutoRank,
    _layer_basis,
    _LRUCache,
    _tensor_fingerprint,
    _whitened_layer_basis,
)
from heretic.plugin import Context
from heretic.utils import Prompt, generate_config_toml, generate_reproduce_json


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


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"k": 2, "energy_threshold": 0.9}, "energy_threshold"),
        ({"k": 2, "k_max": 4}, "k_max"),
        ({"k": (1, 4), "energy_threshold": (0.7, 0.9)}, "energy_threshold"),
        ({"whitening": False, "whitening_regularization": 0.01}, "whitening"),
        (
            {"row_normalization": "none", "full_normalization_lora_rank": 3},
            "full_normalization_lora_rank",
        ),
        (
            {"row_normalization": "pre", "full_normalization_lora_rank": (2, 4)},
            "full_normalization_lora_rank",
        ),
        ({"k": (4, 2)}, "lower bound"),
        ({"k": "auto", "energy_threshold": (0.9, 0.5)}, "lower bound"),
        ({"k": "auto", "k_max": (5, 2)}, "lower bound"),
        ({"weight": (2.0, 0.5)}, "lower bound"),
        ({"whitening": True, "whitening_regularization": (0.5, 0.01)}, "lower bound"),
        (
            {"row_normalization": "full", "full_normalization_lora_rank": (5, 2)},
            "lower bound",
        ),
        ({"layer_range": (2, 2)}, "layer_range"),
        ({"layer_range": (3, 1)}, "layer_range"),
    ],
)
def test_incompatible_and_inverted_settings_rejected(kwargs, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        Settings(**kwargs)


def test_validate_modifiers_rejects_incompatible_config_before_model_load() -> None:
    bad_settings = InitOnlySettings.model_validate(
        {
            "runtime": RuntimeKind.TORCH,
            "model": "does-not-exist-locally",
            "modifiers": [
                {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
            ],
            "modifier": {
                "SVDAbliteration": {
                    "k": 2,
                    "energy_threshold": 0.9,
                }
            },
        }
    )
    with pytest.raises(ValidationError, match="energy_threshold"):
        validate_modifiers(bad_settings)


class _StubModel:
    def __init__(self, n_layers: int = 4, hidden: int = 12, seed: int = 18) -> None:
        self.n_layers = n_layers
        self.hidden = hidden
        self._gen = torch.Generator().manual_seed(seed)
        self.residual_calls = 0
        self.mean_calls = 0
        self.applied_ranks: list[int] = []
        self._cache: dict[tuple[str, ...], Tensor] = {}

    def get_layers(self) -> list[int]:
        return list(range(self.n_layers))

    def get_layer_modules(self, layer_index: int) -> dict[str, list[object]]:
        class _Proj:
            in_features = self.hidden
            out_features = self.hidden

        return {"attn.o_proj": [_Proj()]}

    def get_residuals_batched(self, prompts: list[Prompt]) -> Tensor:
        self.residual_calls += 1
        key = tuple(p.user for p in prompts)
        if key not in self._cache:
            # Shape: (batch, n_layers + 1, hidden), distinct per prompt & layer.
            self._cache[key] = torch.randn(
                len(prompts),
                self.n_layers + 1,
                self.hidden,
                generator=self._gen,
            )
        return self._cache[key]

    def get_residuals_mean(self, prompts: list[Prompt]) -> Tensor:
        self.mean_calls += 1
        return self.get_residuals_batched(prompts).mean(dim=0)

    def apply_lora(self, lora_rank: int) -> None:
        self.applied_ranks.append(lora_rank)

    def reset_model(self) -> bool:
        return True


def _make_stub_modifier(
    tmp_path,
    modifier_cfg: dict,
    *,
    model: _StubModel | None = None,
) -> tuple[SVDAbliteration, Context, _StubModel]:
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    good.write_text("\n".join(f"g{i}" for i in range(6)) + "\n")
    bad.write_text("\n".join(f"b{i}" for i in range(6)) + "\n")
    full_cfg = {
        "good_prompts": {"dataset": str(good)},
        "bad_prompts": {"dataset": str(bad)},
        **modifier_cfg,
    }
    heretic_settings = InitOnlySettings.model_validate(
        {
            "runtime": RuntimeKind.TORCH,
            "model": "stub-model",
            "seed": 12345,
            "modifiers": [
                {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
            ],
            "modifier": {"SVDAbliteration": full_cfg},
        }
    )
    stub = model or _StubModel()
    ctx = Context(heretic_settings, stub)
    mod = SVDAbliteration(
        heretic_settings=heretic_settings,
        settings=Settings.model_validate(full_cfg),
    )
    mod.init(ctx)
    return mod, ctx, stub


@pytest.mark.parametrize(
    "cfg,expected_trial_keys",
    [
        (
            {"search": True},
            {
                "attn.o_proj.max_weight",
                "attn.o_proj.max_weight_position",
                "attn.o_proj.min_weight",
                "attn.o_proj.min_weight_distance",
                "k",
            },
        ),
        (
            {
                "search": True,
                "layer_weighting": "uniform",
                "k": "auto",
                "whitening": True,
                "row_normalization": "full",
            },
            {
                "start_layer_index",
                "end_layer_index",
                "weight",
                "energy_threshold",
                "k_max",
                "whitening_regularization",
            },
        ),
        (
            {
                "search": True,
                "layer_weighting": "separability",
                "k": 1,
            },
            {
                "attn.o_proj.weight",
                "separability_power",
            },
        ),
        (
            {
                "search": True,
                "layer_weighting": "separability",
                "k": (1, 3),
                "separability_threshold": (0.0, 0.4),
                "direction_regularization": (0.0, 0.15),
                "row_normalization": "full",
                "full_normalization_extra_rank": (0, 3),
            },
            {
                "attn.o_proj.weight",
                "separability_power",
                "separability_threshold",
                "k",
                "direction_regularization",
                "full_normalization_extra_rank",
            },
        ),
        (
            {
                "search": True,
                "k": 2,
                "weight": 0.8,
                "direction_regularization": 0.0,
                "layer_range": (0, 2),
            },
            set(),
        ),
        (
            {"weight": (0.5, 1.5)},
            {"weight"},
        ),
    ],
)
def test_optuna_active_parameter_separation(
    tmp_path, cfg: dict, expected_trial_keys: set[str]
) -> None:
    mod, ctx, stub = _make_stub_modifier(tmp_path, cfg)
    init_residual_calls = stub.residual_calls
    init_mean_calls = stub.mean_calls

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=12345))
    for _ in range(3):
        trial = study.ask()
        params = mod.suggest_parameters(ctx, trial)
        assert set(trial.params.keys()) == expected_trial_keys
        score = params.weight if params.weight is not None else 0.5
        study.tell(trial, score)

    # Activations must only be extracted once in init, never inside trials.
    assert stub.residual_calls == init_residual_calls
    assert stub.mean_calls == init_mean_calls


def test_svd_cache_reuse_invalidation_bounds_and_study_isolation(tmp_path) -> None:
    # 1. Reuse across trials with unchanged data/transform; invalidate on alpha or data change.
    mod, _, _ = _make_stub_modifier(
        tmp_path,
        {
            "search": True,
            "k": "auto",
            "whitening": True,
            "whitening_regularization": 0.05,
        },
    )
    b1, _ = mod._resolve_bases(
        start_layer=0,
        end_layer=4,
        k="auto",
        energy_threshold=0.8,
        k_max=4,
        regularization=0.05,
    )
    misses_after_first = mod._cache.misses
    hits_after_first = mod._cache.hits

    # Different energy_threshold / k_max with same alpha -> 100% spectrum cache hit.
    b2, _ = mod._resolve_bases(
        start_layer=0,
        end_layer=4,
        k="auto",
        energy_threshold=0.9,
        k_max=3,
        regularization=0.05,
    )
    assert mod._cache.misses == misses_after_first
    assert mod._cache.hits == hits_after_first + 4
    assert len(b1) == len(b2) == 4

    # Different alpha -> spectrum cache miss, but background metric cache HIT.
    hits_before_alpha = mod._cache.hits
    misses_before_alpha = mod._cache.misses
    mod._resolve_bases(
        start_layer=0,
        end_layer=4,
        k="auto",
        energy_threshold=0.9,
        k_max=3,
        regularization=0.2,
    )
    assert mod._cache.misses == misses_before_alpha + 4
    assert mod._cache.hits == hits_before_alpha + 4

    # Changed data fingerprint -> cache miss (never reuses stale spectrum).
    mod._data_fingerprint = _tensor_fingerprint(torch.ones(2, 2), whitening=True)
    misses_before_fp = mod._cache.misses
    mod._resolve_bases(
        start_layer=0,
        end_layer=1,
        k="auto",
        energy_threshold=0.9,
        k_max=3,
        regularization=0.05,
    )
    assert mod._cache.misses > misses_before_fp

    # 2. Byte-bounded LRU eviction.
    cache = _LRUCache(max_bytes=100)
    cache.put("a", "va", 60)
    cache.put("b", "vb", 60)
    assert cache.bytes_used == 60
    assert cache.evictions == 1
    assert cache.get("a") is None
    assert cache.get("b") == "vb"
    # Entry larger than max_bytes is never stored and does not corrupt budget.
    cache.put("huge", "vh", 200)
    assert cache.bytes_used == 60

    # 3. Separate modifier instances do not share cache state across studies.
    mod_a, _, _ = _make_stub_modifier(
        tmp_path, {"search": True}, model=_StubModel(seed=1)
    )
    mod_b, _, _ = _make_stub_modifier(
        tmp_path, {"search": True}, model=_StubModel(seed=1)
    )
    mod_a._resolve_bases(
        start_layer=0,
        end_layer=2,
        k=2,
        energy_threshold=None,
        k_max=None,
        regularization=None,
    )
    assert mod_a._cache.bytes_used > 0
    assert mod_b._cache.bytes_used == 0 and mod_b._cache.hits == 0


def test_config_toml_and_reproduce_json_roundtrip(tmp_path) -> None:
    mod, _, _ = _make_stub_modifier(
        tmp_path,
        {
            "search": True,
            "k": "auto",
            "energy_threshold": (0.7, 0.95),
            "k_max": (2, 5),
            "weight": (0.5, 1.5),
            "whitening": True,
            "whitening_regularization": (0.001, 0.1),
            "row_normalization": "full",
            "full_normalization_lora_rank": (2, 4),
        },
    )
    mod.write_settings_to_config("modifier", None)
    toml_str = generate_config_toml(mod.heretic_settings)
    assert 'k = "auto"' in toml_str
    assert "search = true" in toml_str

    trial = optuna.trial.create_trial(
        values=[0.1],
        user_attrs={
            "parameters": Parameters(
                k="auto",
                weight=0.9,
                row_normalization="full",
                lora_rank=3,
                start_layer_index=1,
                end_layer_index=4,
                whitening_regularization=0.02,
                energy_threshold=0.85,
                k_max=4,
                layers=[
                    {
                        "k": 2,
                        "numerical_rank": 6,
                        "energy_fraction": 0.9,
                        "reason": "threshold",
                    }
                ]
                * 3,
            ).to_dict(),
            "scores": [],
        },
    )
    payload = json.loads(
        generate_reproduce_json(
            mod.heretic_settings,
            trial,
            timestamp="2026-12-23T00:00:00",
            uploaded_model_hashes={},
            include_system_information=False,
        )
    )
    restored_settings = Settings.model_validate(
        payload["settings"]["modifier"]["SVDAbliteration"]
    )
    assert restored_settings == mod.settings
    restored_params = Parameters.from_dict(payload["parameters"])
    assert restored_params.start_layer_index == 1
    assert restored_params.end_layer_index == 4
    assert restored_params.lora_rank == 3
    assert len(restored_params.layers or []) == 3
