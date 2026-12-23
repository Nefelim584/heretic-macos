# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from optuna import Trial
from pydantic import Field, PositiveInt
from torch import Tensor

from heretic.modifier import Context, Modifier, Serializable
from heretic.modifiers.abliteration import PromptSettings, RowNormalization
from heretic.utils import print


class Settings(PromptSettings):
    k: PositiveInt = Field(default=2, strict=True)
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    row_normalization: RowNormalization = RowNormalization.NONE
    full_normalization_lora_rank: PositiveInt = Field(default=3, strict=True)


@dataclass(frozen=True)
class Parameters(Serializable):
    k: int
    weight: float
    row_normalization: str
    lora_rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in self.to_dict().items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


def _layer_basis(good_mean: Tensor, bad: Tensor, k: int, layer: int) -> Tensor:
    # The prompts are unpaired. Centering again would remove the mean shift.
    differences = bad - good_mean
    if not torch.isfinite(differences).all():
        raise ValueError(f"Non-finite residual differences at layer {layer}")

    _, values, vh = torch.linalg.svd(differences, full_matrices=False)
    # Use the torch.linalg.matrix_rank default tolerance without a second SVD.
    tolerance = values[0] * (max(differences.shape) * torch.finfo(values.dtype).eps)
    rank = int((values > tolerance).sum())
    if k > rank:
        raise ValueError(f"k={k} exceeds numerical rank {rank} at layer {layer}")

    # A view would retain the entire right singular matrix for every layer.
    return vh[:k].T.clone(memory_format=torch.contiguous_format)


class SVDAbliteration(Modifier[Parameters]):
    """Project each layer's outputs away from a fixed residual subspace."""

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
        if settings.k > len(bad):
            raise ValueError(f"k={settings.k} exceeds the {len(bad)} bad prompts")

        print(f"Computing rank-{settings.k} residual bases on CPU...")
        means = model.get_residuals_mean(good)
        if settings.k > means.shape[-1]:
            raise ValueError(f"k={settings.k} exceeds hidden size {means.shape[-1]}")
        residuals = ctx.get_residuals(bad).cpu()
        # Index 0 holds the embeddings, not the output of the first decoder layer.
        self.bases = [
            _layer_basis(means[i + 1], residuals[:, i + 1], settings.k, i)
            for i in range(len(model.get_layers()))
        ]
        del residuals

        self.parameters = Parameters(
            k=settings.k,
            weight=settings.weight,
            row_normalization=settings.row_normalization.value,
            lora_rank=(
                settings.full_normalization_lora_rank
                if settings.row_normalization == RowNormalization.FULL
                else settings.k
            ),
        )
        model.apply_lora(self.parameters.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        return self.parameters

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        for layer, basis in enumerate(self.bases):
            for component, modules in model.get_layer_modules(layer).items():
                for index in range(len(modules)):
                    model.abliterate_projection(
                        layer_index=layer,
                        component=component,
                        module_index=index,
                        direction=basis,
                        weight=parameters.weight,
                        row_normalization=parameters.row_normalization,
                        seed=cast(int, self.heretic_settings.seed),
                    )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(self.parameters.lora_rank)
