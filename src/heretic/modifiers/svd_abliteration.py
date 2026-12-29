# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Annotated, Any, Literal, TypedDict, cast

import torch
from optuna import Trial, TrialPruned
from pydantic import Field, PositiveInt, model_validator
from torch import Tensor

from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import (
    PromptSettings,
    RowNormalization,
    WeightDistribution,
)
from heretic.utils import print

StrictPositiveInt = Annotated[PositiveInt, Field(strict=True)]
StrictNonNegInt = Annotated[int, Field(ge=0, strict=True)]
StrictPositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]
StrictNonNegFloat = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]
StrictUnitFloat = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False, strict=True)]
StrictUnitOpenFloat = Annotated[
    float, Field(ge=0, lt=1, allow_inf_nan=False, strict=True)
]

IntRange = tuple[StrictPositiveInt, StrictPositiveInt]
NonNegIntRange = tuple[StrictNonNegInt, StrictNonNegInt]
FloatRange = tuple[StrictPositiveFloat, StrictPositiveFloat]
NonNegFloatRange = tuple[StrictNonNegFloat, StrictNonNegFloat]
UnitFloatRange = tuple[StrictUnitFloat, StrictUnitFloat]
UnitOpenFloatRange = tuple[StrictUnitOpenFloat, StrictUnitOpenFloat]
LayerBounds = tuple[StrictNonNegInt, StrictPositiveInt]

DEFAULT_SVD_CACHE_MAX_BYTES = 64 * 1024 * 1024

_DEFAULT_FIXED_K = 2
_DEFAULT_SEARCH_K = (1, 8)
_DEFAULT_FIXED_ENERGY_THRESHOLD = 0.9
_DEFAULT_SEARCH_ENERGY_THRESHOLD = (0.5, 0.99)
_DEFAULT_FIXED_K_MAX = 8
_DEFAULT_SEARCH_K_MAX = (1, 8)
_DEFAULT_FIXED_WEIGHT = 1.0
_DEFAULT_SEARCH_WEIGHT = (0.5, 2.0)
_DEFAULT_FIXED_WHITENING_REG = 0.01
_DEFAULT_SEARCH_WHITENING_REG = (1e-3, 0.5)
_DEFAULT_FIXED_DIRECTION_REG = 0.0
_DEFAULT_FIXED_EXTRA_RANK = 2
_DEFAULT_FIXED_SEP_POWER = 1.0
_DEFAULT_SEARCH_SEP_POWER = (0.25, 1.5)
_DEFAULT_FIXED_SEP_THRESHOLD = 0.0


class ProjectionMode(str, Enum):
    """How the extracted subspace projects weights."""

    ORTHOGONAL = "orthogonal"
    OBLIQUE = "oblique"


class LayerWeighting(str, Enum):
    """How ablation strength varies across decoder layers and components."""

    UNIFORM = "uniform"
    BELL = "bell"
    SEPARABILITY = "separability"


def _validate_range(name: str, value: Any) -> None:
    if isinstance(value, tuple) and value[0] > value[1]:
        raise ValueError(
            f"{name} range lower bound ({value[0]}) must not exceed upper bound ({value[1]})"
        )


class Settings(PromptSettings):
    search: bool = False
    k: StrictPositiveInt | IntRange | Literal["auto"] | None = None
    energy_threshold: StrictUnitFloat | UnitFloatRange | None = None
    k_max: StrictPositiveInt | IntRange | None = None
    weight: StrictPositiveFloat | FloatRange | None = None
    layer_weighting: LayerWeighting | None = None
    separability_power: StrictNonNegFloat | NonNegFloatRange | None = None
    separability_threshold: StrictUnitOpenFloat | UnitOpenFloatRange | None = None
    orthogonalize_direction: bool = True
    winsorization_quantile: StrictUnitFloat = 1.0
    whitening: bool = False
    whitening_regularization: StrictPositiveFloat | FloatRange | None = None
    projection_mode: ProjectionMode | None = None
    direction_regularization: StrictNonNegFloat | NonNegFloatRange | None = None
    row_normalization: RowNormalization = RowNormalization.NONE
    full_normalization_extra_rank: StrictNonNegInt | NonNegIntRange | None = None
    full_normalization_lora_rank: StrictPositiveInt | IntRange | None = None
    project_bias: bool = False
    fold_post_norms: bool = True
    layer_range: Literal["all", "search"] | LayerBounds | None = None

    def resolved_layer_weighting(self) -> LayerWeighting:
        if self.layer_weighting is not None:
            return self.layer_weighting
        if self.search and self.weight is None and self.layer_range is None:
            return LayerWeighting.BELL
        return LayerWeighting.UNIFORM

    def resolved_projection_mode(self) -> ProjectionMode:
        if self.projection_mode is not None:
            return self.projection_mode
        return ProjectionMode.OBLIQUE if self.whitening else ProjectionMode.ORTHOGONAL

    @model_validator(mode="after")
    def _validate_active_parameters(self) -> "Settings":
        auto_k = self.k == "auto"
        if not auto_k:
            if self.energy_threshold is not None:
                raise ValueError('energy_threshold is only valid when k = "auto"')
            if self.k_max is not None:
                raise ValueError('k_max is only valid when k = "auto"')

        if not self.whitening:
            if self.whitening_regularization is not None:
                raise ValueError(
                    "whitening_regularization is only valid when whitening = true"
                )
            if self.projection_mode == ProjectionMode.OBLIQUE:
                raise ValueError(
                    'projection_mode = "oblique" is only valid when whitening = true'
                )

        if self.row_normalization != RowNormalization.FULL:
            if self.full_normalization_lora_rank is not None:
                raise ValueError(
                    'full_normalization_lora_rank is only valid when row_normalization = "full"'
                )
            if self.full_normalization_extra_rank is not None:
                raise ValueError(
                    'full_normalization_extra_rank is only valid when row_normalization = "full"'
                )
        elif (
            self.full_normalization_lora_rank is not None
            and self.full_normalization_extra_rank is not None
        ):
            raise ValueError(
                "full_normalization_extra_rank and full_normalization_lora_rank "
                "cannot both be set"
            )

        weighting = self.resolved_layer_weighting()
        if weighting == LayerWeighting.BELL:
            if self.weight is not None:
                raise ValueError('weight is not valid when layer_weighting = "bell"')
            if self.layer_range == "search":
                raise ValueError(
                    'layer_range = "search" is not valid when layer_weighting = "bell"'
                )
        if weighting != LayerWeighting.SEPARABILITY:
            if self.separability_power is not None:
                raise ValueError(
                    'separability_power is only valid when layer_weighting = "separability"'
                )
            if self.separability_threshold is not None:
                raise ValueError(
                    'separability_threshold is only valid when layer_weighting = "separability"'
                )

        _validate_range("k", self.k)
        _validate_range("energy_threshold", self.energy_threshold)
        _validate_range("k_max", self.k_max)
        _validate_range("weight", self.weight)
        _validate_range("whitening_regularization", self.whitening_regularization)
        _validate_range("direction_regularization", self.direction_regularization)
        _validate_range(
            "full_normalization_extra_rank", self.full_normalization_extra_rank
        )
        _validate_range(
            "full_normalization_lora_rank", self.full_normalization_lora_rank
        )
        _validate_range("separability_power", self.separability_power)
        _validate_range("separability_threshold", self.separability_threshold)
        if isinstance(self.layer_range, tuple) and (
            self.layer_range[0] >= self.layer_range[1]
        ):
            raise ValueError(
                f"layer_range start ({self.layer_range[0]}) must be less than end ({self.layer_range[1]})"
            )
        return self


class LayerDecision(TypedDict):
    k: int
    numerical_rank: int
    energy_fraction: float
    reason: str


@dataclass(frozen=True)
class Parameters(Serializable):
    k: int | Literal["auto"]
    weight: float | None
    row_normalization: str
    lora_rank: int
    start_layer_index: int = 0
    end_layer_index: int | None = None
    whitening_regularization: float | None = None
    energy_threshold: float | None = None
    k_max: int | None = None
    layers: list[LayerDecision] | None = None
    weight_distributions: dict[str, WeightDistribution] | None = None
    component_weights: dict[str, float] | None = None
    separability_power: float | None = None
    separability_threshold: float | None = None
    direction_regularization: float | None = None
    extra_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def to_presentation_dict(self) -> dict[str, str]:
        data = self.to_dict()
        formatted: dict[str, str] = {}
        for key, value in data.items():
            if key == "layers" and self.layers is not None:
                formatted[key] = ", ".join(str(layer["k"]) for layer in self.layers)
            elif (
                key == "weight_distributions" and self.weight_distributions is not None
            ):
                for component, dist in self.weight_distributions.items():
                    for field_name, field_val in asdict(dist).items():
                        formatted[f"{component}.{field_name}"] = f"{field_val:.2f}"
            elif key == "component_weights" and self.component_weights is not None:
                for component, comp_weight in self.component_weights.items():
                    formatted[f"{component}.weight"] = f"{comp_weight:.4f}"
            elif key in (
                "whitening_regularization",
                "direction_regularization",
            ) and isinstance(value, float):
                formatted[key] = f"{value:.6g}"
            elif isinstance(value, float):
                formatted[key] = f"{value:.4f}"
            else:
                formatted[key] = str(value)
        return formatted

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        payload = dict(data)
        if "weight" not in payload:
            payload["weight"] = None
        raw_dists = payload.get("weight_distributions")
        if raw_dists is not None:
            payload["weight_distributions"] = {
                str(component): (
                    dist
                    if isinstance(dist, WeightDistribution)
                    else WeightDistribution(**dist)
                )
                for component, dist in raw_dists.items()
            }
        raw_comp_weights = payload.get("component_weights")
        if raw_comp_weights is not None:
            payload["component_weights"] = {
                str(component): float(comp_weight)
                for component, comp_weight in raw_comp_weights.items()
            }
        return cls(**payload)


@dataclass
class _AutoRank:
    """Choose one complete spectral block at a time, in decoder layer order."""

    energy_threshold: float
    k_max: int
    layers: list[LayerDecision] = field(default_factory=list)

    def select(self, values: Tensor, rank: int, tolerance: float) -> int:
        if rank == 0:
            self.layers.append(
                LayerDecision(
                    k=0, numerical_rank=0, energy_fraction=0.0, reason="zero_signal"
                )
            )
            return 0

        # The thin SVD returns *all* singular values. Their squared sum is
        # ||D||_F², including the tail beyond k_max and the numerical rank.
        energy = values.double().square().cumsum(0)
        fractions = energy / energy[-1]
        limit = min(rank, self.k_max)
        k = 0
        reason = "k_max" if limit < rank else "numerical_rank"
        for end in range(1, limit + 1):
            # Do not let an arbitrary rotation inside a tied block determine
            # the projection, even if the hard cap falls inside that block.
            if end < rank and values[end - 1] - values[end] <= tolerance:
                if end == limit:
                    reason = "tie_capped"
                continue
            k = end
            if fractions[k - 1] >= self.energy_threshold:
                reason = "threshold"
                if k > 1 and fractions[k - 2] >= self.energy_threshold:
                    reason = "tie_expanded"
                break

        self.layers.append(
            LayerDecision(
                k=k,
                numerical_rank=rank,
                energy_fraction=float(fractions[k - 1]) if k else 0.0,
                reason=reason,
            )
        )
        return k


@dataclass(frozen=True)
class _BackgroundMetric:
    mean: Tensor
    variances: Tensor | None
    axes: Tensor | None
    nbytes: int


@dataclass(frozen=True)
class _CachedSpectrum:
    values: Tensor
    rank: int
    tolerance: float
    vectors: Tensor
    right_vectors: Tensor | None
    whitened: bool
    oblique: bool
    nbytes: int


@dataclass(frozen=True)
class _LayerProjection:
    left: Tensor
    right: Tensor | None


class _LRUCache:
    """Instance-local byte-bounded LRU cache for per-layer SVD artifacts."""

    def __init__(self, max_bytes: int = DEFAULT_SVD_CACHE_MAX_BYTES) -> None:
        self.max_bytes = max_bytes
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self.bytes_used = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[0]

    def put(self, key: Any, value: Any, nbytes: int) -> None:
        if key in self._entries:
            _, old_bytes = self._entries.pop(key)
            self.bytes_used -= old_bytes
        if nbytes > self.max_bytes:
            return
        while self._entries and self.bytes_used + nbytes > self.max_bytes:
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self.bytes_used -= evicted_bytes
            self.evictions += 1
        self._entries[key] = (value, nbytes)
        self.bytes_used += nbytes

    def clear(self) -> None:
        self._entries.clear()
        self.bytes_used = 0


def _tensor_nbytes(tensor: Tensor | None) -> int:
    return 0 if tensor is None else tensor.numel() * tensor.element_size()


def _tensor_fingerprint(
    *tensors: Tensor,
    whitening: bool,
    orthogonalize_direction: bool = False,
    projection_mode: str = "orthogonal",
) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(b"1" if whitening else b"0")
    digest.update(b"1" if orthogonalize_direction else b"0")
    digest.update(projection_mode.encode())
    for tensor in tensors:
        cpu = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.digest()


def _projection_min_dim(module: Any) -> int | None:
    if hasattr(module, "in_features") and hasattr(module, "out_features"):
        return min(int(module.in_features), int(module.out_features))
    base = getattr(module, "linear", module)
    weight = getattr(base, "weight", None)
    if weight is None or len(weight.shape) < 2:
        return None
    out_dim = int(weight.shape[-2])
    in_dim = int(weight.shape[-1])
    bits = getattr(base, "bits", None)
    if bits is not None:
        in_dim = in_dim * 32 // int(bits)
    return min(out_dim, in_dim)


def _model_min_projection_dim(model: Any) -> int | None:
    dims: list[int] = []
    for layer_index in range(len(model.get_layers())):
        for modules in model.get_layer_modules(layer_index).values():
            for module in modules:
                dim = _projection_min_dim(module)
                if dim is not None:
                    dims.append(dim)
    return min(dims) if dims else None


def _compute_svd_spectrum(
    differences: Tensor, layer: int
) -> tuple[Tensor, Tensor, int, float]:
    if not torch.isfinite(differences).all():
        raise ValueError(f"Non-finite residual differences at layer {layer}")
    _, values, vh = torch.linalg.svd(differences, full_matrices=False)
    # Use the torch.linalg.matrix_rank default tolerance without a second SVD.
    tolerance = float(
        values[0] * (max(differences.shape) * torch.finfo(values.dtype).eps)
    )
    rank = int((values > tolerance).sum())
    return values, vh, rank, tolerance


def _top_directions(differences: Tensor, k: int | _AutoRank, layer: int) -> Tensor:
    """Return the leading right singular vectors as rows, without recentering."""
    values, vh, rank, tolerance = _compute_svd_spectrum(differences, layer)
    if isinstance(k, _AutoRank):
        k = k.select(values, rank, tolerance)
    elif k > rank:
        raise ValueError(f"k={k} exceeds numerical rank {rank} at layer {layer}")

    return vh[:k]


def _project_rows_orthogonal_to(rows: Tensor, vector: Tensor) -> Tensor:
    """Remove the component along ``vector`` from each row of ``rows``."""
    v = vector.to(dtype=rows.dtype, device=rows.device)
    norm = torch.linalg.vector_norm(v)
    if float(norm) <= torch.finfo(rows.dtype).eps:
        return rows
    v_hat = v / norm
    return rows - torch.outer(rows @ v_hat, v_hat)


def _orthonormalize_columns_orthogonal_to(
    cols: Tensor,
    vector: Tensor,
    *,
    out_dtype: torch.dtype,
) -> Tensor:
    """Project columns orthogonal to ``vector`` and return a non-degenerate QR basis."""
    if cols.shape[1] == 0:
        return cols.to(out_dtype)
    v = vector.to(dtype=cols.dtype, device=cols.device)
    v_norm = torch.linalg.vector_norm(v)
    if float(v_norm) > torch.finfo(cols.dtype).eps:
        v_hat = v / v_norm
        cols = cols - torch.outer(v_hat, v_hat @ cols)
    col_norms = torch.linalg.vector_norm(cols, dim=0)
    max_norm = float(col_norms.max().item()) if col_norms.numel() else 0.0
    tol = max_norm * max(cols.shape) * torch.finfo(cols.dtype).eps
    keep = col_norms > tol
    if not keep.any():
        return cols.new_empty((cols.shape[0], 0), dtype=out_dtype)
    q, r = torch.linalg.qr(cols[:, keep], mode="reduced")
    diag = torch.diagonal(r).abs()
    r_tol = (
        float(diag.max().item()) * max(cols.shape) * torch.finfo(cols.dtype).eps
        if diag.numel()
        else 0.0
    )
    valid = diag > r_tol
    return q[:, valid].to(out_dtype).contiguous()


def _apply_ridge_damping(
    left: Tensor,
    right: Tensor | None,
    singular_values: Tensor,
    regularization: float,
) -> tuple[Tensor, Tensor | None]:
    """Damp weaker singular directions via ``d_i = s_i^2 (1 + lam) / (s_i^2 + lam)``."""
    k = left.shape[1]
    if regularization <= 0.0 or k <= 1:
        return left, right
    sv = singular_values[:k].to(dtype=torch.float64, device=left.device)
    lead = float(sv[0].item())
    if not math.isfinite(lead) or lead <= 0.0:
        return left, right
    sv_norm_sq = (sv / lead).square()
    damp = ((sv_norm_sq * (1.0 + regularization)) / (sv_norm_sq + regularization)).to(
        left.dtype
    )
    effective_right = left if right is None else right
    return left * damp.unsqueeze(0), effective_right


def _compute_layer_separability(good: Tensor, bad: Tensor) -> list[float]:
    """Scale-invariant 1D Fisher / Cohen's d separability per layer, normalized to [0, 1]."""
    scores: list[float] = []
    eps = 1e-12
    for layer in range(bad.shape[0]):
        g = good[layer].double()
        b = bad[layer].double()
        mu_g = g.mean(dim=0)
        mu_b = b.mean(dim=0)
        diff = mu_b - mu_g
        diff_norm = float(torch.linalg.vector_norm(diff).item())
        if not math.isfinite(diff_norm) or diff_norm <= eps:
            scores.append(0.0)
            continue
        u = diff / diff_norm
        pg = g @ u
        pb = b @ u
        var_g = float(pg.var(correction=0).item()) if pg.numel() > 1 else 0.0
        var_b = float(pb.var(correction=0).item()) if pb.numel() > 1 else 0.0
        pooled_std = math.sqrt(0.5 * (var_g + var_b) + eps)
        scores.append(abs(float((pb.mean() - pg.mean()).item())) / pooled_std)
    peak = max(scores, default=0.0)
    if peak <= 0.0:
        return [0.0] * len(scores)
    return [score / peak for score in scores]


def _bell_layer_weight(layer_index: int, dist: WeightDistribution) -> float:
    distance = abs(layer_index - dist.max_weight_position)
    if distance > dist.min_weight_distance:
        return 0.0
    return dist.max_weight + (distance / dist.min_weight_distance) * (
        dist.min_weight - dist.max_weight
    )


def _layer_basis(
    good_mean: Tensor,
    bad: Tensor,
    k: int | _AutoRank,
    layer: int,
    *,
    orthogonalize_direction: bool = False,
) -> Tensor:
    diff = bad - good_mean
    if orthogonalize_direction:
        diff = _project_rows_orthogonal_to(diff, good_mean)
    # A view would retain the entire right singular matrix for every layer.
    rows = _top_directions(diff, k, layer)
    return rows.T.clone(memory_format=torch.contiguous_format)


def _scale_axes(rows: Tensor, axes: Tensor, scales: Tensor) -> Tensor:
    """Scale along orthonormal rows of axes; leave their complement unchanged."""
    return torch.addmm(rows, (rows @ axes.T) * (scales - 1), axes)


def _compute_background_metric(good: Tensor, layer: int) -> _BackgroundMetric:
    if not torch.isfinite(good).all():
        raise ValueError(f"Non-finite good residuals at layer {layer}")
    mean = good.mean(dim=0, dtype=torch.float64)
    if torch.equal(good, good[0].expand_as(good)):
        # Constant background: there is no preferred axis or variance scale.
        return _BackgroundMetric(
            mean=good[0].clone(),
            variances=None,
            axes=None,
            nbytes=_tensor_nbytes(good[0]),
        )
    # Only the good prompts determine the metric. The thin SVD avoids forming
    # a hidden-by-hidden covariance when there are fewer prompts than features.
    _, s, axes = torch.linalg.svd(good - mean, full_matrices=False)
    # Relative eigenvalues of the sample covariance. The common factor
    # s[0]**2 / (n_good - 1) cancels in the ratio to the ridge.
    variances = (s / s[0]).square()
    axes = axes.clone()
    return _BackgroundMetric(
        mean=mean,
        variances=variances,
        axes=axes,
        nbytes=_tensor_nbytes(mean) + _tensor_nbytes(variances) + _tensor_nbytes(axes),
    )


def _whitened_layer_basis(
    good: Tensor,
    bad: Tensor,
    k: int | _AutoRank,
    layer: int,
    regularization: float,
    *,
    orthogonalize_direction: bool = False,
) -> Tensor:
    """Whiten residual differences and map activation vectors back before QR."""
    metric = _compute_background_metric(good, layer)
    if metric.axes is None or metric.variances is None:
        return _layer_basis(
            metric.mean,
            bad,
            k,
            layer,
            orthogonalize_direction=orthogonalize_direction,
        )

    ridge = (metric.variances.sum() / good.shape[1] * regularization).clamp_min(
        torch.finfo(metric.variances.dtype).eps
    )
    scales = (1 + metric.variances / ridge).sqrt()
    whitened = _scale_axes(bad - metric.mean, metric.axes, scales.reciprocal())
    rows = _top_directions(whitened, k, layer)
    if not rows.shape[0]:
        return bad.new_empty((bad.shape[1], 0))
    # Undo whitening on activation vectors, not on projection weights. The
    # inverse stretch preserves the span but not orthogonality in model space.
    restored = _scale_axes(rows, metric.axes, scales)
    if orthogonalize_direction:
        return _orthonormalize_columns_orthogonal_to(
            restored.T, metric.mean, out_dtype=bad.dtype
        )
    return torch.linalg.qr(restored.T, mode="reduced").Q.to(bad.dtype)


def _oblique_whitened_layer_factors(
    good: Tensor,
    bad: Tensor,
    k: int | _AutoRank,
    layer: int,
    regularization: float,
    *,
    orthogonalize_direction: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return exact oblique LEACE factors ``(L, R) = (M^{1/2} V_k, M^{-1/2} V_k)``.

    Satisfies ``R.T @ L == I_k``, minimizing harmless covariance distortion in the
    regularized metric ``M``. When ``orthogonalize_direction`` is True, ``V_k``
    is extracted orthogonal to ``M^{-1/2} mu_good`` so ``R.T @ mu_good == 0``.
    """
    metric = _compute_background_metric(good, layer)
    if metric.axes is None or metric.variances is None:
        q = _layer_basis(
            metric.mean,
            bad,
            k,
            layer,
            orthogonalize_direction=orthogonalize_direction,
        )
        return q, q

    ridge = (metric.variances.sum() / good.shape[1] * regularization).clamp_min(
        torch.finfo(metric.variances.dtype).eps
    )
    scales = (1 + metric.variances / ridge).sqrt()
    whitened = _scale_axes(bad - metric.mean, metric.axes, scales.reciprocal())
    if orthogonalize_direction:
        g_white = _scale_axes(
            metric.mean.unsqueeze(0), metric.axes, scales.reciprocal()
        ).squeeze(0)
        whitened = _project_rows_orthogonal_to(whitened, g_white)
    rows = _top_directions(whitened, k, layer)
    if not rows.shape[0]:
        empty = bad.new_empty((bad.shape[1], 0))
        return empty, empty
    left = _scale_axes(rows, metric.axes, scales).T.to(bad.dtype).contiguous()
    right = (
        _scale_axes(rows, metric.axes, scales.reciprocal()).T.to(bad.dtype).contiguous()
    )
    return left, right


def _is_range(value: Any) -> bool:
    return isinstance(value, tuple) and value[0] < value[1]


def _upper_bound(value: int | tuple[int, int]) -> int:
    return value[1] if isinstance(value, tuple) else value


def _suggest_int_or_fixed(trial: Trial, name: str, spec: int | tuple[int, int]) -> int:
    if isinstance(spec, tuple):
        return spec[0] if spec[0] == spec[1] else trial.suggest_int(name, *spec)
    return spec


def _suggest_float_or_fixed(
    trial: Trial,
    name: str,
    spec: float | tuple[float, float],
    *,
    log: bool = False,
) -> float:
    if isinstance(spec, tuple):
        if spec[0] == spec[1]:
            return float(spec[0])
        return trial.suggest_float(name, spec[0], spec[1], log=log)
    return float(spec)


class SVDAbliteration(Modifier[Parameters]):
    """Project each layer's outputs away from its selected residual subspace."""

    settings: Settings
    supported_runtimes = ("torch", "mlx")

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        parts: list[str] = []
        if self.settings.whitening:
            if self.settings.resolved_projection_mode() == ProjectionMode.OBLIQUE:
                parts.append("Oblique Whitened")
            else:
                parts.append("Whitened")
        if self.settings.orthogonalize_direction:
            parts.append("Projected")
        parts.append("SVD Abliteration")
        return " ".join(parts)

    @staticmethod
    def _modifiable_components(model: Any) -> list[str]:
        if hasattr(model, "get_modifiable_components"):
            return list(model.get_modifiable_components())
        return list(model.get_layer_modules(0).keys())

    @staticmethod
    def _detect_sole_components(model: Any, n_layers: int) -> set[str]:
        """Return components that are the only modifiable component on some layer.

        On hybrid models (e.g. GatedDeltaNet + attention), linear-attention
        layers only expose ``mlp.down_proj``; clamping that component to zero
        would disable most of the decoder stack.
        """
        sole: set[str] = set()
        for layer in range(n_layers):
            layer_comps = [
                comp for comp, mods in model.get_layer_modules(layer).items() if mods
            ]
            if len(layer_comps) == 1:
                sole.add(layer_comps[0])
        return sole

    def _effective_specs(
        self, *, max_possible_k: int, max_possible_full_rank: int
    ) -> None:
        s = self.settings
        self._max_possible_full_rank = max_possible_full_rank
        self._layer_weighting = s.resolved_layer_weighting()
        self._projection_mode = s.resolved_projection_mode()

        if s.k == "auto":
            self._auto_k = True
            self._k_spec: int | tuple[int, int] | None = None
            self._energy_spec: float | tuple[float, float] | None = (
                s.energy_threshold
                if s.energy_threshold is not None
                else (
                    _DEFAULT_SEARCH_ENERGY_THRESHOLD
                    if s.search
                    else _DEFAULT_FIXED_ENERGY_THRESHOLD
                )
            )
            if s.k_max is not None:
                self._k_max_spec: int | tuple[int, int] | None = s.k_max
            elif s.search:
                self._k_max_spec = (
                    1,
                    min(_DEFAULT_SEARCH_K_MAX[1], max_possible_k),
                )
            else:
                self._k_max_spec = _DEFAULT_FIXED_K_MAX
        else:
            self._auto_k = False
            self._energy_spec = None
            self._k_max_spec = None
            if s.k is not None:
                self._k_spec = s.k
            elif s.search:
                self._k_spec = (1, min(_DEFAULT_SEARCH_K[1], max_possible_k))
            else:
                self._k_spec = _DEFAULT_FIXED_K

        if self._auto_k:
            assert self._k_max_spec is not None
            self._max_rank_needed = _upper_bound(self._k_max_spec)
        else:
            assert self._k_spec is not None
            self._max_rank_needed = _upper_bound(self._k_spec)

        # Layer weighting specs
        self._search_component_weights = False
        if self._layer_weighting == LayerWeighting.BELL:
            self._weight_spec: float | tuple[float, float] | None = None
            self._sep_power_spec: float | tuple[float, float] | None = None
            self._sep_threshold_spec: float | tuple[float, float] | None = None
        elif self._layer_weighting == LayerWeighting.SEPARABILITY:
            if s.search and s.weight is None:
                self._search_component_weights = True
                self._weight_spec = None
            else:
                self._weight_spec = (
                    s.weight if s.weight is not None else _DEFAULT_FIXED_WEIGHT
                )
            self._sep_power_spec = (
                s.separability_power
                if s.separability_power is not None
                else (
                    _DEFAULT_SEARCH_SEP_POWER if s.search else _DEFAULT_FIXED_SEP_POWER
                )
            )
            self._sep_threshold_spec = (
                s.separability_threshold
                if s.separability_threshold is not None
                else _DEFAULT_FIXED_SEP_THRESHOLD
            )
        else:
            self._weight_spec = (
                s.weight
                if s.weight is not None
                else (_DEFAULT_SEARCH_WEIGHT if s.search else _DEFAULT_FIXED_WEIGHT)
            )
            self._sep_power_spec = None
            self._sep_threshold_spec = None

        if s.whitening:
            self._whitening_reg_spec: float | tuple[float, float] | None = (
                s.whitening_regularization
                if s.whitening_regularization is not None
                else (
                    _DEFAULT_SEARCH_WHITENING_REG
                    if s.search
                    else _DEFAULT_FIXED_WHITENING_REG
                )
            )
        else:
            self._whitening_reg_spec = None

        if s.direction_regularization is not None:
            self._dir_reg_spec: float | tuple[float, float] = s.direction_regularization
        else:
            self._dir_reg_spec = _DEFAULT_FIXED_DIRECTION_REG

        if s.row_normalization == RowNormalization.FULL:
            if s.full_normalization_lora_rank is not None:
                self._full_rank_spec: int | tuple[int, int] | None = (
                    s.full_normalization_lora_rank
                )
                self._extra_rank_spec: int | tuple[int, int] | None = None
            elif s.full_normalization_extra_rank is not None:
                self._full_rank_spec = None
                self._extra_rank_spec = s.full_normalization_extra_rank
            else:
                self._full_rank_spec = None
                self._extra_rank_spec = _DEFAULT_FIXED_EXTRA_RANK
        else:
            self._full_rank_spec = None
            self._extra_rank_spec = None

        if s.layer_range is not None:
            self._layer_range_spec: Literal["all", "search"] | LayerBounds = (
                s.layer_range
            )
        elif self._layer_weighting == LayerWeighting.UNIFORM and s.search:
            self._layer_range_spec = "search"
        else:
            self._layer_range_spec = "all"

        self._is_search = (
            self._layer_weighting == LayerWeighting.BELL
            or self._search_component_weights
            or self._layer_range_spec == "search"
            or _is_range(self._weight_spec)
            or _is_range(self._k_spec)
            or _is_range(self._energy_spec)
            or _is_range(self._k_max_spec)
            or _is_range(self._whitening_reg_spec)
            or _is_range(self._dir_reg_spec)
            or _is_range(self._full_rank_spec)
            or _is_range(self._extra_rank_spec)
            or _is_range(self._sep_power_spec)
            or _is_range(self._sep_threshold_spec)
        )

    def _get_background_metric(self, layer: int) -> _BackgroundMetric:
        assert self._good_residuals is not None
        key = ("background", self._data_fingerprint, layer)
        cached = self._cache.get(key)
        if cached is not None:
            return cast(_BackgroundMetric, cached)
        metric = _compute_background_metric(self._good_residuals[layer], layer)
        self._cache.put(key, metric, metric.nbytes)
        return metric

    def _get_spectrum(
        self,
        layer: int,
        regularization: float | None,
        min_rows: int,
    ) -> _CachedSpectrum:
        key = ("spectrum", self._data_fingerprint, layer, regularization)
        cached = cast(_CachedSpectrum | None, self._cache.get(key))
        if cached is not None and cached.vectors.shape[0] >= min(cached.rank, min_rows):
            return cached

        keep_rows = max(min_rows, self._max_rank_needed)
        bad = self._bad_residuals[layer]
        ortho = self.settings.orthogonalize_direction
        oblique = self._projection_mode == ProjectionMode.OBLIQUE

        if regularization is None:
            assert self._good_mean is not None
            diff = bad - self._good_mean[layer]
            if ortho:
                diff = _project_rows_orthogonal_to(diff, self._good_mean[layer])
            values, vh, rank, tolerance = _compute_svd_spectrum(diff, layer)
            vectors = vh[: min(rank, keep_rows)].clone()
            spec = _CachedSpectrum(
                values=values,
                rank=rank,
                tolerance=tolerance,
                vectors=vectors,
                right_vectors=None,
                whitened=False,
                oblique=False,
                nbytes=_tensor_nbytes(values) + _tensor_nbytes(vectors),
            )
        else:
            metric = self._get_background_metric(layer)
            if metric.axes is None or metric.variances is None:
                diff = bad - metric.mean
                if ortho:
                    diff = _project_rows_orthogonal_to(diff, metric.mean)
                values, vh, rank, tolerance = _compute_svd_spectrum(diff, layer)
                vectors = vh[: min(rank, keep_rows)].clone()
                spec = _CachedSpectrum(
                    values=values,
                    rank=rank,
                    tolerance=tolerance,
                    vectors=vectors,
                    right_vectors=None,
                    whitened=False,
                    oblique=False,
                    nbytes=_tensor_nbytes(values) + _tensor_nbytes(vectors),
                )
            else:
                ridge = (
                    metric.variances.sum() / self._hidden_size * regularization
                ).clamp_min(torch.finfo(metric.variances.dtype).eps)
                scales = (1 + metric.variances / ridge).sqrt()
                whitened = _scale_axes(
                    bad - metric.mean, metric.axes, scales.reciprocal()
                )
                if oblique and ortho:
                    g_white = _scale_axes(
                        metric.mean.unsqueeze(0), metric.axes, scales.reciprocal()
                    ).squeeze(0)
                    whitened = _project_rows_orthogonal_to(whitened, g_white)
                values, vh, rank, tolerance = _compute_svd_spectrum(whitened, layer)
                kept = min(rank, keep_rows)
                # Undo whitening on activation vectors, not on projection weights.
                restored = (
                    _scale_axes(vh[:kept], metric.axes, scales)
                    if kept > 0
                    else whitened.new_empty((0, self._hidden_size))
                )
                right_vectors: Tensor | None = None
                if oblique:
                    right_vectors = (
                        _scale_axes(vh[:kept], metric.axes, scales.reciprocal())
                        if kept > 0
                        else whitened.new_empty((0, self._hidden_size))
                    )
                spec = _CachedSpectrum(
                    values=values,
                    rank=rank,
                    tolerance=tolerance,
                    vectors=restored,
                    right_vectors=right_vectors,
                    whitened=True,
                    oblique=oblique,
                    nbytes=(
                        _tensor_nbytes(values)
                        + _tensor_nbytes(restored)
                        + _tensor_nbytes(right_vectors)
                    ),
                )

        self._cache.put(key, spec, spec.nbytes)
        return spec

    def _resolve_projections(
        self,
        *,
        start_layer: int,
        end_layer: int,
        k: int | Literal["auto"],
        energy_threshold: float | None,
        k_max: int | None,
        regularization: float | None,
        direction_regularization: float = 0.0,
        active_layers: set[int] | None = None,
    ) -> tuple[list[_LayerProjection], list[LayerDecision] | None]:
        selector: int | _AutoRank
        if k == "auto":
            assert energy_threshold is not None and k_max is not None
            selector = _AutoRank(energy_threshold, k_max)
            min_rows = k_max
        else:
            selector = k
            min_rows = k

        projections: list[_LayerProjection] = []
        ortho = self.settings.orthogonalize_direction
        for layer in range(start_layer, end_layer):
            if active_layers is not None and layer not in active_layers:
                if isinstance(selector, _AutoRank):
                    selector.layers.append(
                        LayerDecision(
                            k=0,
                            numerical_rank=0,
                            energy_fraction=0.0,
                            reason="inactive",
                        )
                    )
                projections.append(
                    _LayerProjection(
                        left=self._bad_residuals.new_empty((self._hidden_size, 0)),
                        right=None,
                    )
                )
                continue

            spec = self._get_spectrum(layer, regularization, min_rows)
            if isinstance(selector, _AutoRank):
                chosen_k = selector.select(spec.values, spec.rank, spec.tolerance)
            else:
                if selector > spec.rank:
                    raise ValueError(
                        f"k={selector} exceeds numerical rank {spec.rank} at layer {layer}"
                    )
                chosen_k = selector

            if chosen_k == 0:
                projections.append(
                    _LayerProjection(
                        left=self._bad_residuals.new_empty((self._hidden_size, 0)),
                        right=None,
                    )
                )
            elif spec.oblique:
                assert spec.right_vectors is not None
                left = (
                    spec.vectors[:chosen_k].T.to(self._bad_residuals.dtype).contiguous()
                )
                right = (
                    spec.right_vectors[:chosen_k]
                    .T.to(self._bad_residuals.dtype)
                    .contiguous()
                )
                left, right_opt = _apply_ridge_damping(
                    left, right, spec.values, direction_regularization
                )
                projections.append(_LayerProjection(left=left, right=right_opt))
            elif spec.whitened:
                if ortho:
                    metric = self._get_background_metric(layer)
                    left = _orthonormalize_columns_orthogonal_to(
                        spec.vectors[:chosen_k].T,
                        metric.mean,
                        out_dtype=self._bad_residuals.dtype,
                    )
                    if isinstance(selector, _AutoRank) and left.shape[1] != chosen_k:
                        selector.layers[-1]["k"] = int(left.shape[1])
                else:
                    left = torch.linalg.qr(
                        spec.vectors[:chosen_k].T, mode="reduced"
                    ).Q.to(self._bad_residuals.dtype)
                left, right_opt = _apply_ridge_damping(
                    left, None, spec.values, direction_regularization
                )
                projections.append(_LayerProjection(left=left, right=right_opt))
            else:
                left = spec.vectors[:chosen_k].T.clone(
                    memory_format=torch.contiguous_format
                )
                left, right_opt = _apply_ridge_damping(
                    left, None, spec.values, direction_regularization
                )
                projections.append(_LayerProjection(left=left, right=right_opt))

        return projections, selector.layers if isinstance(selector, _AutoRank) else None

    def _resolve_bases(
        self,
        *,
        start_layer: int,
        end_layer: int,
        k: int | Literal["auto"],
        energy_threshold: float | None,
        k_max: int | None,
        regularization: float | None,
        direction_regularization: float = 0.0,
    ) -> tuple[list[Tensor], list[LayerDecision] | None]:
        projections, layers = self._resolve_projections(
            start_layer=start_layer,
            end_layer=end_layer,
            k=k,
            energy_threshold=energy_threshold,
            k_max=k_max,
            regularization=regularization,
            direction_regularization=direction_regularization,
        )
        return [proj.left for proj in projections], layers

    def _layer_component_weight(
        self,
        layer: int,
        component: str,
        parameters: Parameters,
    ) -> float:
        if parameters.weight_distributions is not None:
            dist = parameters.weight_distributions.get(component)
            return 0.0 if dist is None else _bell_layer_weight(layer, dist)

        if (
            parameters.separability_power is not None
            or parameters.separability_threshold is not None
        ):
            assert self._separability_scores is not None
            score = self._separability_scores[layer]
            threshold = parameters.separability_threshold or 0.0
            if score < threshold or score <= 0.0:
                return 0.0
            power = (
                parameters.separability_power
                if parameters.separability_power is not None
                else 1.0
            )
            base_weight = (
                parameters.component_weights.get(component, 0.0)
                if parameters.component_weights is not None
                else (parameters.weight or 0.0)
            )
            if base_weight <= 0.0:
                return 0.0
            return base_weight * (score**power)

        return parameters.weight or 0.0

    def _active_layers(
        self,
        *,
        start: int,
        end: int,
        components: list[str],
        weight: float | None,
        weight_distributions: dict[str, WeightDistribution] | None,
        component_weights: dict[str, float] | None,
        separability_power: float | None,
        separability_threshold: float | None,
    ) -> set[int]:
        probe = Parameters(
            k=1,
            weight=weight,
            row_normalization=self.settings.row_normalization.value,
            lora_rank=1,
            start_layer_index=start,
            end_layer_index=end,
            weight_distributions=weight_distributions,
            component_weights=component_weights,
            separability_power=separability_power,
            separability_threshold=separability_threshold,
        )
        return {
            layer
            for layer in range(start, end)
            if any(
                self._layer_component_weight(layer, comp, probe) > 0.0
                for comp in components
            )
        }

    def _apply_lora_for_rank(self, model: Any, lora_rank: int) -> None:
        if self.settings.project_bias:
            model.apply_lora(lora_rank, optimize_bias=True)
        else:
            model.apply_lora(lora_rank)

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        settings = self.settings
        good = ctx.load_prompts(settings.good_prompts)
        bad = ctx.load_prompts(settings.bad_prompts)
        if not good or not bad:
            raise ValueError("good_prompts and bad_prompts must both be nonempty")
        if settings.whitening and len(good) < 2:
            raise ValueError("Whitening requires at least two good prompts")

        if isinstance(settings.k, int) and settings.k > len(bad):
            raise ValueError(f"k={settings.k} exceeds the {len(bad)} bad prompts")
        if isinstance(settings.k, tuple) and settings.k[1] > len(bad):
            raise ValueError(
                f"k upper bound {settings.k[1]} exceeds the {len(bad)} bad prompts"
            )

        self._n_layers = len(model.get_layers())
        self._components = self._modifiable_components(model)
        self._sole_components = self._detect_sole_components(model, self._n_layers)
        if isinstance(settings.layer_range, tuple):
            start, end = settings.layer_range
            if end > self._n_layers:
                raise ValueError(
                    f"layer_range [{start}, {end}) exceeds model layer count {self._n_layers}"
                )

        min_proj_dim = _model_min_projection_dim(model)
        if (
            min_proj_dim is not None
            and settings.full_normalization_lora_rank is not None
            and _upper_bound(settings.full_normalization_lora_rank) > min_proj_dim
        ):
            raise ValueError(
                f"full_normalization_lora_rank {_upper_bound(settings.full_normalization_lora_rank)} "
                f"exceeds smallest projection dimension {min_proj_dim}"
            )

        k_label = (
            settings.k
            if settings.k is not None
            else ("search" if settings.search else _DEFAULT_FIXED_K)
        )
        print(f"Extracting residuals for {self.modifier_name} (k={k_label}) on CPU...")

        q_win = settings.winsorization_quantile
        need_good_samples = (
            settings.whitening
            or settings.resolved_layer_weighting() == LayerWeighting.SEPARABILITY
        )

        # Layer first, dropping index 0 (embeddings) immediately.
        good_samples_tmp: Tensor | None = None
        if need_good_samples:
            good_samples_tmp = (
                ctx.get_residuals(good, winsorization_quantile=q_win)
                .cpu()
                .transpose(0, 1)[1:]
                .contiguous()
            )
            hidden_size = int(good_samples_tmp.shape[-1])
            if settings.whitening:
                self._good_residuals: Tensor | None = good_samples_tmp
                self._good_mean: Tensor | None = None
            else:
                self._good_residuals = None
                self._good_mean = (
                    good_samples_tmp.mean(dim=1, dtype=torch.float64)
                    .to(good_samples_tmp.dtype)
                    .contiguous()
                )
        else:
            self._good_residuals = None
            if q_win < 1.0:
                good_mean_all = model.get_residuals_mean(
                    good, winsorization_quantile=q_win
                )
            else:
                good_mean_all = model.get_residuals_mean(good)
            self._good_mean = good_mean_all.cpu()[1:].contiguous()
            hidden_size = int(self._good_mean.shape[-1])

        self._bad_residuals = (
            ctx.get_residuals(bad, winsorization_quantile=q_win)
            .cpu()
            .transpose(0, 1)[1:]
            .contiguous()
        )
        self._hidden_size = hidden_size

        if settings.resolved_layer_weighting() == LayerWeighting.SEPARABILITY:
            assert good_samples_tmp is not None
            self._separability_scores: list[float] | None = _compute_layer_separability(
                good_samples_tmp, self._bad_residuals
            )
        else:
            self._separability_scores = None
        del good_samples_tmp

        if isinstance(settings.k, int) and settings.k > hidden_size:
            raise ValueError(f"k={settings.k} exceeds hidden size {hidden_size}")
        if isinstance(settings.k, tuple) and settings.k[1] > hidden_size:
            raise ValueError(
                f"k upper bound {settings.k[1]} exceeds hidden size {hidden_size}"
            )

        max_possible_k = min(len(bad), hidden_size)
        max_possible_full_rank = (
            min_proj_dim if min_proj_dim is not None else hidden_size
        )
        self._effective_specs(
            max_possible_k=max_possible_k,
            max_possible_full_rank=max_possible_full_rank,
        )

        # Fingerprint binds cached decompositions strictly to this study's source data.
        source_tensors = (
            (self._good_residuals, self._bad_residuals)
            if self._good_residuals is not None
            else (cast(Tensor, self._good_mean), self._bad_residuals)
        )
        self._data_fingerprint = _tensor_fingerprint(
            *source_tensors,
            whitening=settings.whitening,
            orthogonalize_direction=settings.orthogonalize_direction,
            projection_mode=self._projection_mode.value,
        )
        self._cache = _LRUCache(DEFAULT_SVD_CACHE_MAX_BYTES)
        self.bases: list[Tensor] = []
        self.right_bases: list[Tensor | None] = []
        self.parameters: Parameters | None = None

        if not self._is_search:
            start, end = (
                self._layer_range_spec
                if isinstance(self._layer_range_spec, tuple)
                else (0, self._n_layers)
            )
            k_value: int | Literal["auto"] = (
                "auto"
                if self._auto_k
                else (
                    self._k_spec[0]
                    if isinstance(self._k_spec, tuple)
                    else cast(int, self._k_spec)
                )
            )
            energy_val = (
                float(
                    self._energy_spec[0]
                    if isinstance(self._energy_spec, tuple)
                    else self._energy_spec
                )
                if self._energy_spec is not None
                else None
            )
            k_max_val = (
                int(
                    self._k_max_spec[0]
                    if isinstance(self._k_max_spec, tuple)
                    else self._k_max_spec
                )
                if self._k_max_spec is not None
                else None
            )
            reg_val = (
                float(
                    self._whitening_reg_spec[0]
                    if isinstance(self._whitening_reg_spec, tuple)
                    else self._whitening_reg_spec
                )
                if self._whitening_reg_spec is not None
                else None
            )
            dir_reg_val = float(
                self._dir_reg_spec[0]
                if isinstance(self._dir_reg_spec, tuple)
                else self._dir_reg_spec
            )
            weight_val = (
                float(
                    self._weight_spec[0]
                    if isinstance(self._weight_spec, tuple)
                    else self._weight_spec
                )
                if self._weight_spec is not None
                else None
            )
            sep_power_val = (
                float(
                    self._sep_power_spec[0]
                    if isinstance(self._sep_power_spec, tuple)
                    else self._sep_power_spec
                )
                if self._sep_power_spec is not None
                else None
            )
            sep_threshold_val = (
                float(
                    self._sep_threshold_spec[0]
                    if isinstance(self._sep_threshold_spec, tuple)
                    else self._sep_threshold_spec
                )
                if self._sep_threshold_spec is not None
                else None
            )
            full_rank_val = (
                int(
                    self._full_rank_spec[0]
                    if isinstance(self._full_rank_spec, tuple)
                    else self._full_rank_spec
                )
                if self._full_rank_spec is not None
                else None
            )
            extra_rank_val = (
                int(
                    self._extra_rank_spec[0]
                    if isinstance(self._extra_rank_spec, tuple)
                    else self._extra_rank_spec
                )
                if self._extra_rank_spec is not None
                else None
            )

            active_layers = self._active_layers(
                start=start,
                end=end,
                components=self._components,
                weight=weight_val,
                weight_distributions=None,
                component_weights=None,
                separability_power=sep_power_val,
                separability_threshold=sep_threshold_val,
            )
            projections, layers = self._resolve_projections(
                start_layer=start,
                end_layer=end,
                k=k_value,
                energy_threshold=energy_val,
                k_max=k_max_val,
                regularization=reg_val,
                direction_regularization=dir_reg_val,
                active_layers=active_layers
                if active_layers != set(range(start, end))
                else None,
            )
            max_k = max((proj.left.shape[1] for proj in projections), default=0)
            if max_k == 0:
                raise ValueError(
                    "No layer has a usable direction: zero signal or k_max splits "
                    "the leading tied singular values in every layer"
                )
            self.bases = [proj.left for proj in projections]
            self.right_bases = [proj.right for proj in projections]
            if settings.row_normalization == RowNormalization.FULL:
                if full_rank_val is not None:
                    lora_rank = full_rank_val
                else:
                    assert extra_rank_val is not None
                    lora_rank = min(
                        max_k + extra_rank_val, self._max_possible_full_rank
                    )
            else:
                lora_rank = max_k
            self.parameters = Parameters(
                k=k_value,
                weight=weight_val,
                row_normalization=settings.row_normalization.value,
                lora_rank=lora_rank,
                start_layer_index=start,
                end_layer_index=end,
                whitening_regularization=reg_val,
                energy_threshold=energy_val,
                k_max=k_max_val,
                layers=layers,
                separability_power=sep_power_val,
                separability_threshold=sep_threshold_val,
                direction_regularization=dir_reg_val if dir_reg_val > 0.0 else None,
                extra_rank=extra_rank_val,
            )
            self._apply_lora_for_rank(model, self.parameters.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        if not self._is_search:
            assert self.parameters is not None
            return self.parameters

        if self._layer_range_spec == "search":
            start = trial.suggest_int("start_layer_index", 0, self._n_layers // 2)
            end = trial.suggest_int(
                "end_layer_index", self._n_layers // 2 + 1, self._n_layers
            )
        elif isinstance(self._layer_range_spec, tuple):
            start, end = self._layer_range_spec
        else:
            start, end = 0, self._n_layers

        weight: float | None = None
        weight_distributions: dict[str, WeightDistribution] | None = None
        component_weights: dict[str, float] | None = None
        separability_power: float | None = None
        separability_threshold: float | None = None

        sole_components = getattr(self, "_sole_components", set())
        if self._layer_weighting == LayerWeighting.BELL:
            last_layer_index = max(self._n_layers - 1, 1)
            weight_distributions = {}
            for component in self._components:
                allow_zero_clamp = (
                    component == "mlp.down_proj" and component not in sole_components
                )
                max_weight_lower_bound = -0.25 if allow_zero_clamp else 0.7
                max_weight = max(
                    0.0,
                    trial.suggest_float(
                        f"{component}.max_weight",
                        max_weight_lower_bound,
                        2.0,
                    ),
                )
                max_weight_position = trial.suggest_float(
                    f"{component}.max_weight_position",
                    0.5 * last_layer_index,
                    1.0 * last_layer_index,
                )
                min_weight_ratio = trial.suggest_float(
                    f"{component}.min_weight",
                    0.0,
                    1.0,
                )
                min_weight_distance = trial.suggest_float(
                    f"{component}.min_weight_distance",
                    1.0,
                    max(0.6 * last_layer_index, 1.0),
                )
                weight_distributions[component] = WeightDistribution(
                    max_weight=max_weight,
                    max_weight_position=max_weight_position,
                    min_weight=min_weight_ratio * max_weight,
                    min_weight_distance=min_weight_distance,
                )
        elif self._layer_weighting == LayerWeighting.SEPARABILITY:
            assert self._sep_power_spec is not None
            assert self._sep_threshold_spec is not None
            separability_power = _suggest_float_or_fixed(
                trial, "separability_power", self._sep_power_spec
            )
            separability_threshold = _suggest_float_or_fixed(
                trial, "separability_threshold", self._sep_threshold_spec
            )
            if self._search_component_weights:
                component_weights = {}
                for component in self._components:
                    allow_zero_clamp = (
                        component == "mlp.down_proj"
                        and component not in sole_components
                    )
                    lower = -0.25 if allow_zero_clamp else 0.6
                    component_weights[component] = max(
                        0.0,
                        trial.suggest_float(f"{component}.weight", lower, 2.5),
                    )
            else:
                assert self._weight_spec is not None
                weight = _suggest_float_or_fixed(trial, "weight", self._weight_spec)
        else:
            assert self._weight_spec is not None
            weight = _suggest_float_or_fixed(trial, "weight", self._weight_spec)

        k_value: int | Literal["auto"]
        energy_threshold: float | None = None
        k_max: int | None = None
        if self._auto_k:
            assert self._energy_spec is not None and self._k_max_spec is not None
            k_value = "auto"
            energy_threshold = _suggest_float_or_fixed(
                trial, "energy_threshold", self._energy_spec
            )
            k_max = _suggest_int_or_fixed(trial, "k_max", self._k_max_spec)
        else:
            assert self._k_spec is not None
            k_value = _suggest_int_or_fixed(trial, "k", self._k_spec)

        regularization = (
            _suggest_float_or_fixed(
                trial,
                "whitening_regularization",
                self._whitening_reg_spec,
                log=True,
            )
            if self._whitening_reg_spec is not None
            else None
        )

        direction_regularization = _suggest_float_or_fixed(
            trial, "direction_regularization", self._dir_reg_spec
        )

        full_rank = (
            _suggest_int_or_fixed(
                trial, "full_normalization_lora_rank", self._full_rank_spec
            )
            if self._full_rank_spec is not None
            else None
        )
        extra_rank = (
            _suggest_int_or_fixed(
                trial, "full_normalization_extra_rank", self._extra_rank_spec
            )
            if self._extra_rank_spec is not None
            else None
        )

        active_layers = self._active_layers(
            start=start,
            end=end,
            components=self._components,
            weight=weight,
            weight_distributions=weight_distributions,
            component_weights=component_weights,
            separability_power=separability_power,
            separability_threshold=separability_threshold,
        )
        if not active_layers:
            raise TrialPruned("No active layer has positive weight")

        try:
            projections, layers = self._resolve_projections(
                start_layer=start,
                end_layer=end,
                k=k_value,
                energy_threshold=energy_threshold,
                k_max=k_max,
                regularization=regularization,
                direction_regularization=direction_regularization,
                active_layers=active_layers
                if active_layers != set(range(start, end))
                else None,
            )
        except ValueError as error:
            raise TrialPruned(str(error)) from error

        max_k = max((proj.left.shape[1] for proj in projections), default=0)
        if max_k == 0:
            raise TrialPruned("No active layer has a usable direction")

        if self.settings.row_normalization == RowNormalization.FULL:
            if full_rank is not None:
                lora_rank = full_rank
            else:
                assert extra_rank is not None
                lora_rank = min(max_k + extra_rank, self._max_possible_full_rank)
        else:
            lora_rank = max_k

        return Parameters(
            k=k_value,
            weight=weight,
            row_normalization=self.settings.row_normalization.value,
            lora_rank=lora_rank,
            start_layer_index=start,
            end_layer_index=end,
            whitening_regularization=regularization,
            energy_threshold=energy_threshold,
            k_max=k_max,
            layers=layers,
            weight_distributions=weight_distributions,
            component_weights=component_weights,
            separability_power=separability_power,
            separability_threshold=separability_threshold,
            direction_regularization=(
                direction_regularization if direction_regularization > 0.0 else None
            ),
            extra_rank=extra_rank,
        )

    def modify_model(
        self, ctx: Context, parameters: Parameters
    ) -> dict[str, Any] | None:
        start = parameters.start_layer_index
        end = (
            self._n_layers
            if parameters.end_layer_index is None
            else parameters.end_layer_index
        )
        if not (0 <= start < end <= self._n_layers):
            raise ValueError(
                f"Layer range [{start}, {end}) out of bounds for {self._n_layers} layers"
            )

        active_layers = self._active_layers(
            start=start,
            end=end,
            components=self._components,
            weight=parameters.weight,
            weight_distributions=parameters.weight_distributions,
            component_weights=parameters.component_weights,
            separability_power=parameters.separability_power,
            separability_threshold=parameters.separability_threshold,
        )
        dir_reg = parameters.direction_regularization or 0.0
        projections, _ = self._resolve_projections(
            start_layer=start,
            end_layer=end,
            k=parameters.k,
            energy_threshold=parameters.energy_threshold,
            k_max=parameters.k_max,
            regularization=parameters.whitening_regularization,
            direction_regularization=dir_reg,
            active_layers=active_layers
            if active_layers != set(range(start, end))
            else None,
        )
        if parameters.layers is not None and [
            item["k"] for item in parameters.layers
        ] != [proj.left.shape[1] for proj in projections]:
            raise ValueError("Saved layer ranks do not match the recomputed SVD bases")

        model = ctx.get_model()
        # Ensures the adapter exists at parameters.lora_rank (fast zero if unchanged,
        # clean in-place re-wrap if rank changed across trials or after a merge).
        self._apply_lora_for_rank(model, parameters.lora_rank)

        errors = {}
        for offset, proj in enumerate(projections):
            if proj.left.shape[1] == 0:
                continue
            layer = start + offset
            for component, modules in model.get_layer_modules(layer).items():
                layer_weight = self._layer_component_weight(
                    layer, component, parameters
                )
                if layer_weight <= 0.0:
                    continue
                for index in range(len(modules)):
                    kwargs: dict[str, Any] = {
                        "layer_index": layer,
                        "component": component,
                        "module_index": index,
                        "direction": proj.left,
                        "weight": layer_weight,
                        "row_normalization": parameters.row_normalization,
                        "seed": cast(int, self.heretic_settings.seed),
                    }
                    if proj.right is not None:
                        kwargs["right_direction"] = proj.right
                    if self.settings.project_bias:
                        kwargs["project_bias"] = True
                    if self.settings.fold_post_norms:
                        kwargs["fold_post_norms"] = True
                    error = model.abliterate_projection(**kwargs)
                    if error is not None:
                        errors[f"{layer}.{component}.{index}"] = error
        return {"relative_frobenius_error": errors} if errors else None

    def reset_model(self, ctx: Context) -> None:
        ctx.get_model().reset_model()
