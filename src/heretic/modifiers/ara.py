# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from optuna import Trial, TrialPruned
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
    field_validator,
)
from torch import Tensor

from heretic.ara_math import (
    AraDivergenceError,
    AraOvercorrectionMode,
    AraRowNormMode,
)
from heretic.ara_math import ara_loss as _ara_loss
from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int
    component_weights: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["component_weights"] is None:
            del data["component_weights"]
        return data

    def to_presentation_dict(self) -> dict[str, str]:
        presented: dict[str, str] = {}
        for name, value in asdict(self).items():
            if name == "component_weights":
                if value is not None:
                    for component, weight in value.items():
                        presented[f"{component}.weight"] = f"{weight:.4f}"
                continue
            presented[name] = f"{value:.4f}" if isinstance(value, float) else f"{value}"
        return presented

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Serializable:
        payload = dict(data)
        comp_weights = payload.get("component_weights")
        if comp_weights is not None:
            payload["component_weights"] = {
                str(k): float(v) for k, v in comp_weights.items()
            }
        return Parameters(**payload)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to preserve the original matrices' row magnitudes during ARA. "
            "This is believed to improve intelligence retention (see Lai 2025, "
            '"Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    row_norm_mode: AraRowNormMode = Field(
        default=AraRowNormMode.PENALTY,
        description=(
            "How preserve_row_magnitudes is enforced: "
            "'penalty' adds an explicit relative row-norm deviation penalty in the "
            "objective without hidden output rescaling (loss matches inference); "
            "'reproject' uses row-normalized loss then reprojects diag(s)(W + BA) - W "
            "into rank-r via randomized SVD; "
            "'loss_only' keeps legacy loss-only rescaling for comparison/reproduction."
        ),
    )

    row_norm_penalty_weight: float = Field(
        default=0.1,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Weight of the relative row-norm deviation penalty when "
            "preserve_row_magnitudes is true and row_norm_mode is 'penalty'."
        ),
    )

    overcorrection_mode: AraOvercorrectionMode = Field(
        default=AraOvercorrectionMode.HINGE,
        description=(
            "How the bad-behavior repulsion term is bounded in ara_loss: "
            "'triplet' (smooth coercive triplet margin), "
            "'hinge' (smooth hinge capping bad-cluster repulsion at 1.5x reference distance), "
            "'cosine' (penalizes positive cosine alignment with original bad outputs), "
            "or 'unbounded' (legacy d_good - oc * d_bad)."
        ),
    )

    component_weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional fixed per-component multipliers for steer_bad_behavior_weight "
            "(for example {'attn.o_proj': 1.0, 'mlp.down_proj': 0.0} to disable MLP edits). "
            "Components with weight 0 are skipped entirely."
        ),
    )

    optimize_component_weights: bool = Field(
        default=False,
        description=(
            "Whether Optuna searches independent steering weights per modifiable "
            "component (allowing mlp.down_proj to clamp to 0, as in Abliteration). "
            "Components explicitly fixed in component_weights are not searched."
        ),
    )

    optimize_bias: bool = Field(
        default=False,
        description=(
            "Whether to jointly optimize a rank-0 additive bias delta on linear "
            "projections that have a bias term. On MLX, bias edits require "
            "export_strategy = 'merge' (mlx-lm LoRA adapters do not store bias tensors)."
        ),
    )

    svd_energy_threshold: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Optional post-hoc exact SVD energy threshold in (0, 1] applied to each "
            "optimized LoRA product B @ A. Values below 1.0 (e.g. 0.99) truncate "
            "trailing singular values and export a compact adapter of the resulting max rank."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS optimization step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )

    @field_validator("component_weights")
    @classmethod
    def _validate_component_weights(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        if value is None:
            return None
        for name, weight in value.items():
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"component_weights[{name!r}] must be finite and >= 0, got {weight!r}"
                )
        return value


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
    *,
    overcorrection_mode: str = AraOvercorrectionMode.UNBOUNDED.value,
) -> Tensor:
    return _ara_loss(
        good_output,
        bad_output,
        new_good_output,
        new_bad_output,
        preserve_good_behavior_weight=parameters.preserve_good_behavior_weight,
        steer_bad_behavior_weight=parameters.steer_bad_behavior_weight,
        overcorrect_relative_weight=parameters.overcorrect_relative_weight,
        neighbor_count=parameters.neighbor_count,
        overcorrection_mode=overcorrection_mode,
    )


class ARA(Modifier[Parameters]):
    settings: Settings
    supported_runtimes = ("torch", "mlx")

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        modifiable_components = set(model.get_modifiable_components())
        if self.settings.component_weights is not None:
            unknown = set(self.settings.component_weights) - modifiable_components
            if unknown:
                raise ValueError(
                    f"Unknown component(s) in ARA component_weights: {sorted(unknown)}. "
                    f"Available: {sorted(modifiable_components)}."
                )
            if not self.settings.optimize_component_weights and all(
                self.settings.component_weights.get(comp, 1.0) <= 0.0
                for comp in modifiable_components
            ):
                raise ValueError(
                    "ARA component_weights disables every modifiable component."
                )

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(
            self.settings.lora_rank,
            optimize_bias=self.settings.optimize_bias,
        )

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        layer_count = len(model.get_layers())

        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            layer_count // 2,
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = trial.suggest_int(
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
        )
        preserve_good_behavior_weight = trial.suggest_float(
            "preserve_good_behavior_weight",
            0.0,
            1.0,
        )
        steer_bad_behavior_weight = trial.suggest_float(
            "steer_bad_behavior_weight",
            0.0001,
            1.0,
            log=True,
        )
        overcorrect_relative_weight = trial.suggest_float(
            "overcorrect_relative_weight",
            0.0,
            1.3,
        )
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        neighbor_count = trial.suggest_int(
            "neighbor_count",
            1,
            min(15, self.good_prompt_count, self.bad_prompt_count),
        )

        component_weights: dict[str, float] | None = None
        if (
            self.settings.optimize_component_weights
            or self.settings.component_weights is not None
        ):
            fixed = self.settings.component_weights or {}
            component_weights = {}
            for component in model.get_modifiable_components():
                if component in fixed:
                    component_weights[component] = fixed[component]
                elif self.settings.optimize_component_weights:
                    # Allow MLP steering to clamp to exactly 0 (matching Abliteration),
                    # while keeping attention positive so trials are never empty no-ops.
                    lower = -0.5 if component == "mlp.down_proj" else 0.1
                    component_weights[component] = max(
                        0.0,
                        trial.suggest_float(
                            f"{component}.weight",
                            lower,
                            1.0,
                        ),
                    )
                else:
                    component_weights[component] = 1.0

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
            component_weights=component_weights,
        )

    def modify_model(
        self, ctx: Context, parameters: Parameters
    ) -> dict[str, Any] | None:
        model = ctx.get_model()

        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        seed = cast(int, self.heretic_settings.seed)
        generator = torch.Generator().manual_seed(seed)

        active_component_weights = (
            parameters.component_weights
            if parameters.component_weights is not None
            else self.settings.component_weights
        )

        effective_ranks: dict[str, int] = {}
        reprojection_errors: dict[str, float] = {}
        diverged_rollbacks = 0
        max_effective_rank = 0

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                component_weight = (
                    active_component_weights.get(component, 1.0)
                    if active_component_weights is not None
                    else 1.0
                )
                if component_weight <= 0.0:
                    continue

                good_component_io = self.good_module_io[layer_index].get(component, {})
                bad_component_io = self.bad_module_io[layer_index].get(component, {})

                for module_index in range(len(modules)):
                    if (
                        module_index not in good_component_io
                        or module_index not in bad_component_io
                    ):
                        continue

                    good_input, good_output = good_component_io[module_index]
                    bad_input, bad_output = bad_component_io[module_index]

                    def on_step(step: int, loss_value: float) -> None:
                        print(
                            f"\\[{layer_index}/{component}/{module_index}] Step: {step + 1}, Loss: {loss_value:.6f}"
                        )

                    try:
                        stats = model.ara_projection(
                            layer_index=layer_index,
                            component=component,
                            module_index=module_index,
                            good_input=good_input,
                            good_output=good_output,
                            bad_input=bad_input,
                            bad_output=bad_output,
                            preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                            row_norm_mode=self.settings.row_norm_mode.value,
                            row_norm_penalty_weight=self.settings.row_norm_penalty_weight,
                            preserve_good_behavior_weight=parameters.preserve_good_behavior_weight,
                            steer_bad_behavior_weight=(
                                parameters.steer_bad_behavior_weight * component_weight
                            ),
                            overcorrect_relative_weight=parameters.overcorrect_relative_weight,
                            overcorrection_mode=self.settings.overcorrection_mode.value,
                            neighbor_count=parameters.neighbor_count,
                            n_optimization_steps=self.settings.n_optimization_steps,
                            learning_rate=self.settings.learning_rate,
                            max_iter=self.settings.max_iter,
                            history_size=self.settings.history_size,
                            generator=generator,
                            optimize_bias=self.settings.optimize_bias,
                            svd_energy_threshold=self.settings.svd_energy_threshold,
                            seed=seed,
                            on_step=on_step if self.settings.print_loss else None,
                        )
                    except AraDivergenceError as exc:
                        model.reset_model()
                        raise TrialPruned(
                            f"ARA optimization diverged at {layer_index}.{component}.{module_index}: {exc}"
                        ) from exc

                    key = f"{layer_index}.{component}.{module_index}"
                    if self.settings.svd_energy_threshold < 1.0:
                        effective_ranks[key] = stats.effective_rank
                        max_effective_rank = max(
                            max_effective_rank, stats.effective_rank
                        )
                    if stats.reprojection_error is not None:
                        reprojection_errors[key] = stats.reprojection_error
                    if stats.rolled_back:
                        diverged_rollbacks += 1

        if self.settings.svd_energy_threshold < 1.0:
            model.set_export_lora_rank(max(1, max_effective_rank))
        else:
            model.set_export_lora_rank(None)

        diagnostics: dict[str, Any] = {}
        if effective_ranks:
            diagnostics["effective_rank_max"] = max(1, max_effective_rank)
            diagnostics["effective_ranks"] = effective_ranks
        if reprojection_errors:
            diagnostics["reprojection_error_max"] = max(reprojection_errors.values())
            diagnostics["relative_frobenius_error"] = reprojection_errors
        if diverged_rollbacks > 0:
            diagnostics["diverged_rollbacks"] = diverged_rollbacks
        return diagnostics or None

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(
                self.settings.lora_rank,
                optimize_bias=self.settings.optimize_bias,
            )
