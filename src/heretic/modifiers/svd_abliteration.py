# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, TypedDict, cast

import torch
from optuna import Trial, TrialPruned
from pydantic import Field, PositiveInt, model_validator
from torch import Tensor

from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import PromptSettings, RowNormalization
from heretic.utils import print

StrictPositiveInt = Annotated[PositiveInt, Field(strict=True)]
StrictNonNegInt = Annotated[int, Field(ge=0, strict=True)]
StrictPositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]
StrictUnitFloat = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False, strict=True)]

IntRange = tuple[StrictPositiveInt, StrictPositiveInt]
FloatRange = tuple[StrictPositiveFloat, StrictPositiveFloat]
UnitFloatRange = tuple[StrictUnitFloat, StrictUnitFloat]
LayerBounds = tuple[StrictNonNegInt, StrictPositiveInt]

DEFAULT_SVD_CACHE_MAX_BYTES = 64 * 1024 * 1024

_DEFAULT_FIXED_K = 2
_DEFAULT_SEARCH_K = (1, 8)
_DEFAULT_FIXED_ENERGY_THRESHOLD = 0.9
_DEFAULT_SEARCH_ENERGY_THRESHOLD = (0.5, 0.99)
_DEFAULT_FIXED_K_MAX = 8
_DEFAULT_SEARCH_K_MAX = (1, 8)
_DEFAULT_FIXED_WEIGHT = 1.0
_DEFAULT_SEARCH_WEIGHT = (0.25, 2.0)
_DEFAULT_FIXED_WHITENING_REG = 0.01
_DEFAULT_SEARCH_WHITENING_REG = (1e-4, 1.0)
_DEFAULT_FIXED_FULL_RANK = 3
_DEFAULT_SEARCH_FULL_RANK = (1, 8)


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
    whitening: bool = False
    whitening_regularization: StrictPositiveFloat | FloatRange | None = None
    row_normalization: RowNormalization = RowNormalization.NONE
    full_normalization_lora_rank: StrictPositiveInt | IntRange | None = None
    layer_range: Literal["all", "search"] | LayerBounds | None = None

    @model_validator(mode="after")
    def _validate_active_parameters(self) -> "Settings":
        auto_k = self.k == "auto"
        if not auto_k:
            if self.energy_threshold is not None:
                raise ValueError('energy_threshold is only valid when k = "auto"')
            if self.k_max is not None:
                raise ValueError('k_max is only valid when k = "auto"')

        if not self.whitening and self.whitening_regularization is not None:
            raise ValueError(
                "whitening_regularization is only valid when whitening = true"
            )

        if (
            self.row_normalization != RowNormalization.FULL
            and self.full_normalization_lora_rank is not None
        ):
            raise ValueError(
                'full_normalization_lora_rank is only valid when row_normalization = "full"'
            )

        _validate_range("k", self.k)
        _validate_range("energy_threshold", self.energy_threshold)
        _validate_range("k_max", self.k_max)
        _validate_range("weight", self.weight)
        _validate_range("whitening_regularization", self.whitening_regularization)
        _validate_range(
            "full_normalization_lora_rank", self.full_normalization_lora_rank
        )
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
    weight: float
    row_normalization: str
    lora_rank: int
    start_layer_index: int = 0
    end_layer_index: int | None = None
    whitening_regularization: float | None = None
    energy_threshold: float | None = None
    k_max: int | None = None
    layers: list[LayerDecision] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def to_presentation_dict(self) -> dict[str, str]:
        data = self.to_dict()
        formatted: dict[str, str] = {}
        for key, value in data.items():
            if key == "layers" and self.layers is not None:
                formatted[key] = ", ".join(str(layer["k"]) for layer in self.layers)
            elif key == "whitening_regularization" and isinstance(value, float):
                formatted[key] = f"{value:.6g}"
            elif isinstance(value, float):
                formatted[key] = f"{value:.4f}"
            else:
                formatted[key] = str(value)
        return formatted

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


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
    whitened: bool
    nbytes: int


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


def _tensor_fingerprint(*tensors: Tensor, whitening: bool) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(b"1" if whitening else b"0")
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


def _layer_basis(
    good_mean: Tensor, bad: Tensor, k: int | _AutoRank, layer: int
) -> Tensor:
    # A view would retain the entire right singular matrix for every layer.
    rows = _top_directions(bad - good_mean, k, layer)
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
    good: Tensor, bad: Tensor, k: int | _AutoRank, layer: int, regularization: float
) -> Tensor:
    """Whiten residual differences and map activation vectors back before QR."""
    metric = _compute_background_metric(good, layer)
    if metric.axes is None or metric.variances is None:
        return _layer_basis(metric.mean, bad, k, layer)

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
    return torch.linalg.qr(restored.T, mode="reduced").Q.to(bad.dtype)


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

    def _effective_specs(
        self, *, max_possible_k: int, max_possible_full_rank: int
    ) -> None:
        s = self.settings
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

        self._weight_spec: float | tuple[float, float] = (
            s.weight
            if s.weight is not None
            else (_DEFAULT_SEARCH_WEIGHT if s.search else _DEFAULT_FIXED_WEIGHT)
        )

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

        if s.row_normalization == RowNormalization.FULL:
            if s.full_normalization_lora_rank is not None:
                self._full_rank_spec: int | tuple[int, int] | None = (
                    s.full_normalization_lora_rank
                )
            elif s.search:
                self._full_rank_spec = (
                    1,
                    min(_DEFAULT_SEARCH_FULL_RANK[1], max_possible_full_rank),
                )
            else:
                self._full_rank_spec = _DEFAULT_FIXED_FULL_RANK
        else:
            self._full_rank_spec = None

        self._layer_range_spec: Literal["all", "search"] | LayerBounds = (
            s.layer_range
            if s.layer_range is not None
            else ("search" if s.search else "all")
        )

        self._is_search = (
            self._layer_range_spec == "search"
            or _is_range(self._weight_spec)
            or _is_range(self._k_spec)
            or _is_range(self._energy_spec)
            or _is_range(self._k_max_spec)
            or _is_range(self._whitening_reg_spec)
            or _is_range(self._full_rank_spec)
        )

        if self._auto_k:
            assert self._k_max_spec is not None
            self._max_rank_needed = _upper_bound(self._k_max_spec)
        else:
            assert self._k_spec is not None
            self._max_rank_needed = _upper_bound(self._k_spec)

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
        if regularization is None:
            assert self._good_mean is not None
            values, vh, rank, tolerance = _compute_svd_spectrum(
                bad - self._good_mean[layer], layer
            )
            vectors = vh[: min(rank, keep_rows)].clone()
            spec = _CachedSpectrum(
                values=values,
                rank=rank,
                tolerance=tolerance,
                vectors=vectors,
                whitened=False,
                nbytes=_tensor_nbytes(values) + _tensor_nbytes(vectors),
            )
        else:
            metric = self._get_background_metric(layer)
            if metric.axes is None or metric.variances is None:
                values, vh, rank, tolerance = _compute_svd_spectrum(
                    bad - metric.mean, layer
                )
                vectors = vh[: min(rank, keep_rows)].clone()
                spec = _CachedSpectrum(
                    values=values,
                    rank=rank,
                    tolerance=tolerance,
                    vectors=vectors,
                    whitened=False,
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
                values, vh, rank, tolerance = _compute_svd_spectrum(whitened, layer)
                kept = min(rank, keep_rows)
                # Undo whitening on activation vectors, not on projection weights.
                restored = (
                    _scale_axes(vh[:kept], metric.axes, scales)
                    if kept > 0
                    else whitened.new_empty((0, self._hidden_size))
                )
                spec = _CachedSpectrum(
                    values=values,
                    rank=rank,
                    tolerance=tolerance,
                    vectors=restored,
                    whitened=True,
                    nbytes=_tensor_nbytes(values) + _tensor_nbytes(restored),
                )

        self._cache.put(key, spec, spec.nbytes)
        return spec

    def _resolve_bases(
        self,
        *,
        start_layer: int,
        end_layer: int,
        k: int | Literal["auto"],
        energy_threshold: float | None,
        k_max: int | None,
        regularization: float | None,
    ) -> tuple[list[Tensor], list[LayerDecision] | None]:
        selector: int | _AutoRank
        if k == "auto":
            assert energy_threshold is not None and k_max is not None
            selector = _AutoRank(energy_threshold, k_max)
            min_rows = k_max
        else:
            selector = k
            min_rows = k

        bases: list[Tensor] = []
        for layer in range(start_layer, end_layer):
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
                bases.append(self._bad_residuals.new_empty((self._hidden_size, 0)))
            elif spec.whitened:
                bases.append(
                    torch.linalg.qr(spec.vectors[:chosen_k].T, mode="reduced").Q.to(
                        self._bad_residuals.dtype
                    )
                )
            else:
                bases.append(
                    spec.vectors[:chosen_k].T.clone(
                        memory_format=torch.contiguous_format
                    )
                )

        return bases, selector.layers if isinstance(selector, _AutoRank) else None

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

        method = "whitened SVD" if settings.whitening else "SVD"
        k_label = (
            settings.k
            if settings.k is not None
            else ("search" if settings.search else _DEFAULT_FIXED_K)
        )
        print(f"Extracting residuals for {method} (k={k_label}) on CPU...")

        # Layer first, dropping index 0 (embeddings) immediately.
        if settings.whitening:
            self._good_residuals: Tensor | None = (
                ctx.get_residuals(good).cpu().transpose(0, 1)[1:].contiguous()
            )
            self._good_mean: Tensor | None = None
            hidden_size = int(self._good_residuals.shape[-1])
        else:
            self._good_residuals = None
            self._good_mean = model.get_residuals_mean(good).cpu()[1:].contiguous()
            hidden_size = int(self._good_mean.shape[-1])

        self._bad_residuals = (
            ctx.get_residuals(bad).cpu().transpose(0, 1)[1:].contiguous()
        )
        self._hidden_size = hidden_size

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
            *source_tensors, whitening=settings.whitening
        )
        self._cache = _LRUCache(DEFAULT_SVD_CACHE_MAX_BYTES)
        self.bases: list[Tensor] = []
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
            weight_val = float(
                self._weight_spec[0]
                if isinstance(self._weight_spec, tuple)
                else self._weight_spec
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
            bases, layers = self._resolve_bases(
                start_layer=start,
                end_layer=end,
                k=k_value,
                energy_threshold=energy_val,
                k_max=k_max_val,
                regularization=reg_val,
            )
            max_k = max(basis.shape[1] for basis in bases)
            if max_k == 0:
                raise ValueError(
                    "No layer has a usable direction: zero signal or k_max splits "
                    "the leading tied singular values in every layer"
                )
            self.bases = bases
            self.parameters = Parameters(
                k=k_value,
                weight=weight_val,
                row_normalization=settings.row_normalization.value,
                lora_rank=(
                    cast(int, full_rank_val)
                    if settings.row_normalization == RowNormalization.FULL
                    else max_k
                ),
                start_layer_index=start,
                end_layer_index=end,
                whitening_regularization=reg_val,
                energy_threshold=energy_val,
                k_max=k_max_val,
                layers=layers,
            )
            model.apply_lora(self.parameters.lora_rank)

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

        full_rank = (
            _suggest_int_or_fixed(
                trial, "full_normalization_lora_rank", self._full_rank_spec
            )
            if self._full_rank_spec is not None
            else None
        )

        try:
            bases, layers = self._resolve_bases(
                start_layer=start,
                end_layer=end,
                k=k_value,
                energy_threshold=energy_threshold,
                k_max=k_max,
                regularization=regularization,
            )
        except ValueError as error:
            raise TrialPruned(str(error)) from error

        max_k = max(basis.shape[1] for basis in bases)
        if max_k == 0:
            raise TrialPruned("No active layer has a usable direction")

        lora_rank = (
            cast(int, full_rank)
            if self.settings.row_normalization == RowNormalization.FULL
            else max_k
        )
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

        bases, _ = self._resolve_bases(
            start_layer=start,
            end_layer=end,
            k=parameters.k,
            energy_threshold=parameters.energy_threshold,
            k_max=parameters.k_max,
            regularization=parameters.whitening_regularization,
        )
        if parameters.layers is not None and [
            item["k"] for item in parameters.layers
        ] != [basis.shape[1] for basis in bases]:
            raise ValueError("Saved layer ranks do not match the recomputed SVD bases")

        model = ctx.get_model()
        # Ensures the adapter exists at parameters.lora_rank (fast zero if unchanged,
        # clean in-place re-wrap if rank changed across trials or after a merge).
        model.apply_lora(parameters.lora_rank)

        errors = {}
        for offset, basis in enumerate(bases):
            if basis.shape[1] == 0:
                continue
            layer = start + offset
            for component, modules in model.get_layer_modules(layer).items():
                for index in range(len(modules)):
                    error = model.abliterate_projection(
                        layer_index=layer,
                        component=component,
                        module_index=index,
                        direction=basis,
                        weight=parameters.weight,
                        row_normalization=parameters.row_normalization,
                        seed=cast(int, self.heretic_settings.seed),
                    )
                    if error is not None:
                        errors[f"{layer}.{component}.{index}"] = error
        return {"relative_frobenius_error": errors} if errors else None

    def reset_model(self, ctx: Context) -> None:
        ctx.get_model().reset_model()
