# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Literal, TypedDict, cast

import torch
from optuna import Trial
from pydantic import Field, PositiveInt
from torch import Tensor

from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import PromptSettings, RowNormalization
from heretic.utils import print


class Settings(PromptSettings):
    k: Annotated[PositiveInt, Field(strict=True)] | Literal["auto"] = 2
    energy_threshold: float = Field(default=0.9, gt=0, le=1, strict=True)
    k_max: PositiveInt = Field(default=8, strict=True)
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    whitening: bool = False
    whitening_regularization: float = Field(default=0.01, gt=0, allow_inf_nan=False)
    row_normalization: RowNormalization = RowNormalization.NONE
    full_normalization_lora_rank: PositiveInt = Field(default=3, strict=True)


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
    whitening_regularization: float | None = None
    energy_threshold: float | None = None
    k_max: int | None = None
    layers: list[LayerDecision] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def to_presentation_dict(self) -> dict[str, str]:
        data = self.to_dict()
        if self.layers is not None:
            data["layers"] = ", ".join(str(layer["k"]) for layer in self.layers)
        return {key: str(value) for key, value in data.items()}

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


def _top_directions(differences: Tensor, k: int | _AutoRank, layer: int) -> Tensor:
    """Return the leading right singular vectors as rows, without recentering."""
    if not torch.isfinite(differences).all():
        raise ValueError(f"Non-finite residual differences at layer {layer}")

    _, values, vh = torch.linalg.svd(differences, full_matrices=False)
    # Use the torch.linalg.matrix_rank default tolerance without a second SVD.
    tolerance = values[0] * (max(differences.shape) * torch.finfo(values.dtype).eps)
    rank = int((values > tolerance).sum())
    if isinstance(k, _AutoRank):
        k = k.select(values, rank, float(tolerance))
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


def _whitened_layer_basis(
    good: Tensor, bad: Tensor, k: int | _AutoRank, layer: int, regularization: float
) -> Tensor:
    """Whiten residual differences and map activation vectors back before QR."""
    if not torch.isfinite(good).all():
        raise ValueError(f"Non-finite good residuals at layer {layer}")
    mean = good.mean(dim=0, dtype=torch.float64)
    if torch.equal(good, good[0].expand_as(good)):
        # Constant background: there is no preferred axis or variance scale.
        return _layer_basis(good[0], bad, k, layer)

    # Only the good prompts determine the metric. The thin SVD avoids forming
    # a hidden-by-hidden covariance when there are fewer prompts than features.
    _, s, axes = torch.linalg.svd(good - mean, full_matrices=False)

    # Relative eigenvalues of the sample covariance. The common factor
    # s[0]**2 / (n_good - 1) cancels in the ratio to the ridge.
    variances = (s / s[0]).square()
    ridge = (variances.sum() / good.shape[1] * regularization).clamp_min(
        torch.finfo(variances.dtype).eps
    )
    scales = (1 + variances / ridge).sqrt()
    whitened = _scale_axes(bad - mean, axes, scales.reciprocal())
    rows = _top_directions(whitened, k, layer)
    if not rows.shape[0]:
        return bad.new_empty((bad.shape[1], 0))
    # Undo whitening on activation vectors, not on projection weights. The
    # inverse stretch preserves the span but not orthogonality in model space.
    restored = _scale_axes(rows, axes, scales)
    return torch.linalg.qr(restored.T, mode="reduced").Q.to(bad.dtype)


class SVDAbliteration(Modifier[Parameters]):
    """Project each layer's outputs away from its selected residual subspace."""

    settings: Settings
    supported_runtimes = ("torch", "mlx")

    @property
    def reproducible(self) -> bool:
        return True

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        settings = self.settings
        good = ctx.load_prompts(settings.good_prompts)
        bad = ctx.load_prompts(settings.bad_prompts)
        if not good or not bad:
            raise ValueError("good_prompts and bad_prompts must both be nonempty")
        k = (
            _AutoRank(settings.energy_threshold, settings.k_max)
            if settings.k == "auto"
            else settings.k
        )
        if isinstance(k, int) and k > len(bad):
            raise ValueError(f"k={k} exceeds the {len(bad)} bad prompts")
        if settings.whitening and len(good) < 2:
            raise ValueError("Whitening requires at least two good prompts")

        regularization = (
            settings.whitening_regularization if settings.whitening else None
        )
        method = "whitened SVD" if settings.whitening else "SVD"
        print(f"Computing rank-{settings.k} residual bases with {method} on CPU...")
        # Layer first: retain individual good observations only for whitening.
        background = (
            ctx.get_residuals(good).cpu().transpose(0, 1)
            if settings.whitening
            else model.get_residuals_mean(good)
        )
        if isinstance(k, int) and k > background.shape[-1]:
            raise ValueError(f"k={k} exceeds hidden size {background.shape[-1]}")
        residuals = ctx.get_residuals(bad).cpu()
        # Index 0 holds the embeddings, not the first decoder layer's output.
        self.bases = [
            _layer_basis(background[i + 1], residuals[:, i + 1], k, i)
            if regularization is None
            else _whitened_layer_basis(
                background[i + 1], residuals[:, i + 1], k, i, regularization
            )
            for i in range(len(model.get_layers()))
        ]
        del background, residuals

        max_k = max(basis.shape[1] for basis in self.bases)
        if max_k == 0:
            raise ValueError(
                "No layer has a usable direction: zero signal or k_max splits "
                "the leading tied singular values in every layer"
            )
        self.parameters = Parameters(
            k=settings.k,
            energy_threshold=k.energy_threshold if isinstance(k, _AutoRank) else None,
            k_max=k.k_max if isinstance(k, _AutoRank) else None,
            layers=k.layers if isinstance(k, _AutoRank) else None,
            weight=settings.weight,
            row_normalization=settings.row_normalization.value,
            whitening_regularization=regularization,
            lora_rank=(
                settings.full_normalization_lora_rank
                if settings.row_normalization == RowNormalization.FULL
                else max_k
            ),
        )
        model.apply_lora(self.parameters.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        return self.parameters

    def modify_model(
        self, ctx: Context, parameters: Parameters
    ) -> dict[str, Any] | None:
        if parameters.layers is not None and [
            item["k"] for item in parameters.layers
        ] != [basis.shape[1] for basis in self.bases]:
            raise ValueError("Saved layer ranks do not match the recomputed SVD bases")
        model = ctx.get_model()
        errors = {}
        for layer, basis in enumerate(self.bases):
            if basis.shape[1] == 0:
                continue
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
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(self.parameters.lora_rank)
