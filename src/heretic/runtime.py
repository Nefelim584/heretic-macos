# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Runtime boundary for loaded models.

``ModelRuntime`` is the application-facing surface used by the CLI, the
evaluator, and plugins: responses, raw first-token logits, residuals, reset
between trials, chat streaming, and export. ``ModifierRuntime`` adds the
narrow operations the built-in modifiers need: activation reads, projection
traversal, and LoRA application.

``model.Model`` (Torch/Transformers/PEFT) implements both. A second
implementation for MLX will live under ``src/heretic/runtimes/mlx/``.

The contract deliberately excludes framework internals: no ``BatchEncoding``,
no framework module objects, no PEFT objects. Tensors cross the boundary only
as compact results. Concrete projection objects returned by
``get_layers``/``get_layer_modules`` are runtime-defined (``Any``); the Torch
runtime returns ``nn.Module``/PEFT layers, and an MLX runtime returns its own
equivalents.

Torch-only features (lm-eval benchmarks, reproducibility manifests, the
MPS-specific residency warning) may access the concrete ``Model`` attributes
``model``, ``tokenizer``, ``processor``, and ``backend`` directly. An MLX
runtime rejects those features explicitly instead of emulating them.
"""

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from torch import Generator, Tensor

from .ara_math import AraProjectionStats
from .utils import Prompt

# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


@runtime_checkable
class ModelRuntime(Protocol):
    """Application-facing model operations shared by every runtime."""

    supports_system_role: bool

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        """Generate one response per prompt."""
        ...

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        """Generate one response per prompt using the configured batch size."""
        ...

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        """Raw first-token logits of shape ``[prompt, vocab]``.

        Raw logits are required because generation scores may contain ``-inf``
        for suppressed tokens, which would make KL divergence evaluate to NaN.
        """
        ...

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        """Residual-stream vectors per prompt and layer, shape ``[prompt, layer, hidden]``."""
        ...

    def reset_model(self) -> bool:
        """Reset to the unmodified base model.

        Returns ``True`` if a fast reset path was used, ``False`` if the model
        was reloaded from scratch.
        """
        ...

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        """Generate a chat response, streaming it to the console."""
        ...

    def apply_chat_template(self, chat: list[dict[str, str]]) -> str:
        """Render chat messages with the model's chat template."""
        ...

    def count_tokens(self, text: str) -> int:
        """Number of tokens ``text`` occupies for this model's tokenizer."""
        ...

    def save_adapter(self, directory: str, max_shard_size: int | str) -> None:
        """Save the LoRA adapter to ``directory``."""
        ...

    def save_merged(self, directory: str, max_shard_size: int | str) -> None:
        """Merge the LoRA adapter into the base model and save the full model."""
        ...

    def push_adapter(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str,
        token: str,
    ) -> None:
        """Upload the LoRA adapter to the Hugging Face Hub."""
        ...

    def push_merged(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str,
        token: str,
    ) -> None:
        """Merge the LoRA adapter and upload the full model."""
        ...


@runtime_checkable
class ModifierRuntime(Protocol):
    """Narrow operations used by the built-in modifiers."""

    def apply_lora(self, lora_rank: int, *, optimize_bias: bool = False) -> None:
        """Wrap the modifiable projections with zero-initialized LoRA adapters."""
        ...

    def set_export_lora_rank(self, rank: int | None) -> None:
        """Optional compact rank to slice zero-padded adapters down to on export."""
        ...

    def get_layers(self) -> Sequence[Any]:
        """Decoder layer containers in model order (runtime-defined objects)."""
        ...

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Any]]:
        """Component name -> modules that can be modified in layer ``layer_index``."""
        ...

    def get_modifiable_components(self) -> list[str]:
        """Component names present in the model (e.g. ``attn.o_proj``)."""
        ...

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        """Mean residual-stream vector per layer across prompts."""
        ...

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        """Module inputs and outputs at the last prompt token, per layer/component."""
        ...

    def abliterate_projection(
        self,
        *,
        layer_index: int,
        component: str,
        module_index: int,
        direction: Tensor,
        weight: float,
        row_normalization: str,
        seed: int,
        right_direction: Tensor | None = None,
        project_bias: bool = False,
        fold_post_norms: bool = False,
    ) -> float | None:
        """Write the abliteration update and return its optional relative compression error.

        ``direction`` is a residual vector or a column basis of shape
        ``[hidden, k]``; ``right_direction`` optionally supplies the right
        factor for oblique/LEACE projections. ``weight`` is the ablation
        strength, ``row_normalization`` one of ``"none"``/``"pre"``/``"full"``.
        """
        ...

    def ara_projection(
        self,
        *,
        layer_index: int,
        component: str,
        module_index: int,
        good_input: Tensor,
        good_output: Tensor,
        bad_input: Tensor,
        bad_output: Tensor,
        preserve_row_magnitudes: bool,
        preserve_good_behavior_weight: float,
        steer_bad_behavior_weight: float,
        overcorrect_relative_weight: float,
        neighbor_count: int,
        n_optimization_steps: int,
        learning_rate: float,
        max_iter: int,
        history_size: int,
        generator: Generator,
        row_norm_mode: str = "penalty",
        row_norm_penalty_weight: float = 0.1,
        overcorrection_mode: str = "hinge",
        optimize_bias: bool = False,
        svd_energy_threshold: float = 1.0,
        seed: int = 0,
        on_step: Callable[[int, float], None] | None = None,
    ) -> AraProjectionStats:
        """Optimize the ARA update for one projection and write it into its adapter."""
        ...
