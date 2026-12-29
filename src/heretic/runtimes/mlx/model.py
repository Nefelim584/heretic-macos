# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX runtime model.

Explicit checkpoint loading, batched greedy generation with chat templates and
response prefixes, and prefill-based raw-logit / residual-stream capture.

The MLX runtime requires the ``mlx`` and ``mlx-lm`` packages.
It loads exactly the checkpoint it is given — a local
directory or a Hugging Face repository with a pinned revision — and never
converts, substitutes, or searches for a different model.

Batching note: prompts are right-padded for prefill and generation. mlx-lm's
batched generator right-pads prompts and trims the padding from the KV cache
before generation, and the causal mask keeps real tokens independent of the
padding, so batched results match single-prompt results.

Stop tokens (e.g. EOS) are not included in generated responses; the Torch
runtime includes them only in ``skip_special_tokens=False`` decoding.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import (
    DEFAULT_PREFILL_STEP_SIZE,
    PromptProcessingBatch,
    StopSequences,
    batch_generate,
    generation_stream,
    stream_generate,
    wired_limit,
)
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import BatchKVCache, make_prompt_cache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from mlx_lm.sample_utils import greedy_sampler
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
from mlx_lm.utils import get_total_parameters
from torch import Generator, Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ...abliteration_math import (
    compute_abliteration_factors,
    compute_bias_abliteration_delta,
)
from ...ara_math import (
    AraOvercorrectionMode,
    AraProjectionStats,
    AraRowNormMode,
    optimize_ara_projection,
)
from ...backends import CpuBackend, accumulate_residual_sum
from ...config import Settings
from ...runtime import ModelRuntime, ModifierRuntime, ModuleIO
from ...utils import (
    Prompt,
    batchify,
    chat_template_supports_system_role,
    strftime_fixed_date,
)
from .ara_math import (
    MLX_ARA_MIN_ELEMENTS,
    linear_projection_shape,
    optimize_ara_projection_mlx,
)

_SIZE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "B": 1,
    "KB": 1000,
    "KIB": 1024,
    "MB": 1000**2,
    "MIB": 1024**2,
    "GB": 1000**3,
    "GIB": 1024**3,
    "TB": 1000**4,
    "TIB": 1024**4,
}


def _parse_max_shard_size_bytes(max_shard_size: int | str) -> int:
    """Parse ``max_shard_size`` (bytes or string like ``"5GB"``) into positive bytes."""
    if isinstance(max_shard_size, int):
        if max_shard_size <= 0:
            raise ValueError(f"max_shard_size must be positive, got {max_shard_size}")
        return max_shard_size

    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*", max_shard_size)
    if match is None:
        raise ValueError(f"Invalid max_shard_size: {max_shard_size!r}")
    amount = float(match.group(1))
    unit = match.group(2).upper()
    if unit not in _SIZE_UNIT_MULTIPLIERS:
        raise ValueError(f"Unsupported max_shard_size unit in {max_shard_size!r}")
    size_bytes = int(amount * _SIZE_UNIT_MULTIPLIERS[unit])
    if size_bytes <= 0:
        raise ValueError(f"max_shard_size must be positive, got {max_shard_size!r}")
    return size_bytes


def _shard_weights(
    weights: dict[str, mx.array], max_shard_size_bytes: int
) -> list[dict[str, mx.array]]:
    shards: list[dict[str, mx.array]] = []
    shard_size = 0
    for key, tensor in weights.items():
        if not shards or shard_size + tensor.nbytes > max_shard_size_bytes:
            shards.append({})
            shard_size = 0
        shards[-1][key] = tensor
        shard_size += tensor.nbytes
    return shards


# Component name -> candidate attribute paths inside a decoder layer.
# Mirrors the component names and module ordering (routed experts before
# shared experts) that the Torch runtime exposes to built-in modifiers.
COMPONENT_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "attn.o_proj": (
        ("self_attn", "o_proj"),
        ("linear_attn", "out_proj"),
        ("self_attn", "o_b_proj"),
        ("conv", "out_proj"),
        ("self_attn", "out_proj"),
    ),
    "mlp.down_proj": (
        ("mlp", "down_proj"),
        ("mlp", "switch_mlp", "down_proj"),
        ("mlp", "experts", "down_proj"),
        ("mlp", "shared_experts", "down_proj"),
        ("mlp", "shared_expert", "down_proj"),
        ("block_sparse_moe", "switch_mlp", "down_proj"),
        ("feed_forward", "w2"),
    ),
}


@dataclass(frozen=True)
class _SwitchExpertProjection:
    """Logical handle for one routed expert inside a ``SwitchLinear`` module."""

    module: Any
    expert_index: int


def _is_switch_projection(module: Any) -> bool:
    return isinstance(module, (SwitchLinear, QuantizedSwitchLinear, LoRASwitchLinear))


def _is_dense_projection(module: Any) -> bool:
    return isinstance(module, (nn.Linear, nn.QuantizedLinear, LoRALinear))


def _linear_compute_dtype(linear: Any) -> mx.Dtype:
    if isinstance(linear, (nn.QuantizedLinear, QuantizedSwitchLinear)):
        return linear.scales.dtype
    return linear.weight.dtype


def _dequantize_linear_weight(linear: Any, expert_index: int | None = None) -> mx.array:
    weight = linear.weight
    if isinstance(linear, nn.QuantizedLinear):
        weight = mx.dequantize(
            weight,
            linear.scales,
            linear.biases,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
    elif isinstance(linear, QuantizedSwitchLinear):
        assert expert_index is not None
        w = weight[expert_index]
        s = linear.scales[expert_index]
        b = linear.biases[expert_index] if linear.biases is not None else None
        gs = getattr(linear, "global_scale", None)
        weight = mx.dequantize(
            w,
            s,
            b,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
            global_scale=gs[expert_index] if gs is not None else None,
        )
    elif expert_index is not None:
        weight = weight[expert_index]
    return weight.astype(mx.float32)


def _extract_linear_bias_mlx(
    linear: Any, expert_index: int | None = None
) -> mx.array | None:
    if "bias" not in linear or linear.bias is None:
        return None
    bias = linear.bias if expert_index is None else linear.bias[expert_index]
    return bias.astype(mx.float32)


def _extract_linear_bias(linear: Any, expert_index: int | None = None) -> Tensor | None:
    bias = _extract_linear_bias_mlx(linear, expert_index)
    if bias is None:
        return None
    return torch.from_numpy(np.array(bias))


# Bound the number of layers queued at once, not the number of tokens. Splitting
# a prompt would change the attention/cache path and can change quantized logits.
_PREFILL_LAYERS = 4


class _PrefillBoundary:
    """Drain a block's lazy graph without replacing the native decoder loop."""

    def __init__(self, layer: Any, pending: list[mx.array] | None) -> None:
        self.layer = layer
        self.pending = pending

    def __getattr__(self, name: str) -> Any:
        # The decoder reads layer flags to select attention and cache types.
        return getattr(self.layer, name)

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:
        h = self.layer(*args, **kwargs)
        if h.shape[1] > 1:  # Never synchronize single-token decoding.
            mx.eval(h, self.pending)
            if self.pending is not None:
                self.pending.clear()
        return h


@contextmanager
def _bounded_prefill(
    base: Any, pending: list[mx.array] | None = None
) -> Iterator[None]:
    """Leave the final block to the caller's evaluation of logits or caches."""
    layers = getattr(base, "layers", None)
    if not isinstance(layers, list) or len(layers) <= _PREFILL_LAYERS:
        yield
        return

    boundaries = slice(_PREFILL_LAYERS - 1, -1, _PREFILL_LAYERS)
    originals = layers[boundaries]
    layers[boundaries] = [_PrefillBoundary(layer, pending) for layer in originals]
    try:
        yield
    finally:
        layers[boundaries] = originals


def _collect_batches(
    prompts: list[Prompt], batch_size: int, forward: Callable[[list[Prompt]], Tensor]
) -> Tensor:
    """Copy each compact batch directly into its final CPU rows."""
    if not prompts:
        raise ValueError("prompts must not be empty")
    if len(prompts) <= batch_size:
        return forward(prompts)

    first = forward(prompts[:batch_size])
    output = first.new_empty((len(prompts), *first.shape[1:]))
    output[:batch_size] = first
    del first
    for start in range(batch_size, len(prompts), batch_size):
        rows = slice(start, start + batch_size)
        output[rows] = forward(prompts[rows])
    return output


class _DenseIOCapture(nn.Module):
    """Temporary wrapper that captures last-real-token I/O for a dense projection."""

    def __init__(
        self,
        wrapped: Any,
        batch_size: int,
        max_length: int,
        rows: mx.array,
        last_idx: mx.array,
        sink: list[tuple[mx.array, mx.array]],
        pending: list[mx.array],
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._batch_size = batch_size
        self._max_length = max_length
        self._rows = rows
        self._last_idx = last_idx
        self._sink = sink
        self._pending = pending

    def __call__(self, x: mx.array) -> mx.array:
        y = self._wrapped(x)
        if x.ndim == 3 and y.ndim == 3:
            x_last = x[self._rows, self._last_idx]
            y_last = y[self._rows, self._last_idx]
        elif (
            x.ndim == 2
            and y.ndim == 2
            and x.shape[0] == self._batch_size * self._max_length
        ):
            flat_idx = self._rows * self._max_length + self._last_idx
            x_last = x[flat_idx]
            y_last = y[flat_idx]
        else:
            raise RuntimeError(
                "Unexpected tensor rank in dense module I/O capture: "
                f"input {x.shape}, output {y.shape}."
            )
        self._sink.append((x_last, y_last))
        self._pending.extend((x_last, y_last))
        return y


class _SwitchDownCapture(nn.Module):
    """Temporary wrapper around ``switch_mlp.down_proj`` during last-token replay."""

    def __init__(
        self,
        wrapped: Any,
        sink: list[tuple[mx.array, mx.array, mx.array]],
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._sink = sink

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
    ) -> mx.array:
        y = self._wrapped(x, indices, sorted_indices=sorted_indices)
        if sorted_indices:
            raise RuntimeError(
                "SwitchLinear I/O capture requires unsorted indices for prompt mapping."
            )
        self._sink.append((x, y, indices))
        return y


class _SwitchMLPIOCapture(nn.Module):
    """Temporary wrapper around ``SwitchGLU`` / ``SwitchMLP`` to capture last-token I/O.

    The main forward pass runs untouched so downstream layers see the exact
    native output and full-sequence tensors are never retained. Only the ``B``
    last real tokens are replayed in small chunks (``chunk * top_k < 64``) so
    ``SwitchGLU`` keeps ``sorted_indices=False``, preserving exact 1-to-1
    prompt-to-expert order without duplicating MLP forward logic.
    """

    def __init__(
        self,
        wrapped: Any,
        down_attr: str,
        batch_size: int,
        max_length: int,
        rows: mx.array,
        last_idx: mx.array,
        sink: list[tuple[mx.array, mx.array, mx.array]],
        pending: list[mx.array],
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._down_attr = down_attr
        self._batch_size = batch_size
        self._max_length = max_length
        self._rows = rows
        self._last_idx = last_idx
        self._sink = sink
        self._pending = pending

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        out = self._wrapped(x, indices)

        if x.ndim == 3 and indices.ndim == 3:
            x_last = x[self._rows, self._last_idx]
            inds_last = indices[self._rows, self._last_idx]
        elif (
            x.ndim == 2
            and indices.ndim == 2
            and x.shape[0] == self._batch_size * self._max_length
        ):
            flat_idx = self._rows * self._max_length + self._last_idx
            x_last = x[flat_idx]
            inds_last = indices[flat_idx]
        else:
            raise RuntimeError(
                "Unexpected tensor shapes in SwitchMLP I/O capture: "
                f"x={x.shape}, indices={indices.shape}."
            )

        top_k = inds_last.shape[-1]
        if top_k >= 64:
            raise RuntimeError(
                f"SwitchMLP I/O capture does not support top_k={top_k} >= 64."
            )

        chunk_size = max(1, 63 // top_k)
        orig_down = getattr(self._wrapped, self._down_attr)
        chunk_sink: list[tuple[mx.array, mx.array, mx.array]] = []
        setattr(
            self._wrapped,
            self._down_attr,
            _SwitchDownCapture(orig_down, chunk_sink),
        )
        try:
            for start in range(0, self._batch_size, chunk_size):
                end = min(start + chunk_size, self._batch_size)
                self._wrapped(
                    x_last[start:end, None, :],
                    inds_last[start:end, None, :],
                )
        finally:
            setattr(self._wrapped, self._down_attr, orig_down)

        xs = mx.concatenate(
            [c[0].reshape(c[2].shape[0], top_k, -1) for c in chunk_sink], axis=0
        )
        ys = mx.concatenate(
            [c[1].reshape(c[2].shape[0], top_k, -1) for c in chunk_sink], axis=0
        )
        inds = mx.concatenate(
            [c[2].reshape(c[2].shape[0], top_k) for c in chunk_sink], axis=0
        )
        self._sink.append((xs, ys, inds))
        self._pending.extend((xs, ys, inds))
        return out


class MlxModel(ModelRuntime, ModifierRuntime):
    """A model loaded and executed through MLX with Heretic-compatible semantics."""

    def __init__(
        self,
        checkpoint: str,
        *,
        revision: str | None = None,
        batch_size: int = 1,
        max_response_length: int = 10,
        response_prefix: str | None = None,
        offload_outputs_to_cpu: bool = True,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings
        self._checkpoint = checkpoint
        self._revision = revision
        self._batch_size = batch_size
        self._max_response_length = max_response_length
        self._response_prefix = response_prefix
        self._offload_outputs_to_cpu = offload_outputs_to_cpu
        self._loaded_source: tuple[str, str | None] | None = None
        self._lora_rank: int | None = None
        self._export_lora_rank: int | None = None
        self._adapters: list[LoRALinear | LoRASwitchLinear] = []
        self._original_biases: dict[
            tuple[int, str, int], tuple[Any, int | None, mx.array]
        ] = {}
        self._modified_bias: bool = False
        # Torch-boundary math (float64 accumulation, randomized low-rank SVD)
        # runs on CPU; the same helpers the Torch runtime uses are reused here.
        self.backend = CpuBackend()

        self._load_checkpoint(self.checkpoint, self.revision)

    @classmethod
    def from_settings(cls, settings: Settings) -> MlxModel:
        """Instantiate an MLX model bound to a live ``Settings`` object.

        Reading ``batch_size``, ``response_prefix``, ``max_response_length``,
        ``model``, and ``model_commit`` through ``settings`` keeps the runtime
        in sync with main's auto-detection and ``evaluate_model`` flows.
        """
        return cls(
            settings.model,
            revision=settings.model_commit,
            batch_size=settings.batch_size,
            max_response_length=settings.max_response_length,
            response_prefix=settings.response_prefix,
            offload_outputs_to_cpu=settings.offload_outputs_to_cpu,
            settings=settings,
        )

    @property
    def checkpoint(self) -> str:
        return self._settings.model if self._settings is not None else self._checkpoint

    @property
    def revision(self) -> str | None:
        return (
            self._settings.model_commit
            if self._settings is not None
            else self._revision
        )

    @property
    def batch_size(self) -> int:
        return (
            self._settings.batch_size
            if self._settings is not None
            else self._batch_size
        )

    @property
    def max_response_length(self) -> int:
        return (
            self._settings.max_response_length
            if self._settings is not None
            else self._max_response_length
        )

    @property
    def response_prefix(self) -> str | None:
        return (
            self._settings.response_prefix
            if self._settings is not None
            else self._response_prefix
        )

    @property
    def offload_outputs_to_cpu(self) -> bool:
        return (
            self._settings.offload_outputs_to_cpu
            if self._settings is not None
            else self._offload_outputs_to_cpu
        )

    def _invalidate_base(self) -> None:
        # Drop references before replacing weights, including on an interrupted
        # load or merge. Holding the adapters would retain their base projections.
        self._loaded_source = None
        self._lora_rank = None
        self._export_lora_rank = None
        self._adapters.clear()
        self._original_biases.clear()
        self._modified_bias = False

    def _load_checkpoint(self, checkpoint: str, revision: str | None) -> None:
        self._invalidate_base()
        # Load exactly the requested checkpoint. No implicit conversion and no
        # fallback to a similar model: an unsupported or missing checkpoint is
        # an error the caller must see.
        try:
            loaded = cast(
                tuple[Any, Any, dict[str, Any]],
                load(checkpoint, revision=revision, return_config=True),
            )
            self.model, self.tokenizer, self.config = loaded
        except Exception as error:
            raise RuntimeError(
                f"Could not load MLX checkpoint {checkpoint!r} "
                f"(revision {revision!r}). The checkpoint must be in MLX format "
                f"or a compatible Hugging Face model; it is never converted or "
                f"substituted automatically. Original error: {error}"
            ) from error

        # Raw Hugging Face tokenizer: identical chat templates, special tokens,
        # and decoding to the Torch runtime (the mlx-lm wrapper is only used for
        # the generation API).
        self._hf_tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(checkpoint, revision=revision),
        )

        # Fallback for tokenizers that don't declare a special pad token.
        if self._hf_tokenizer.pad_token is None:
            self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

        self.supports_system_role = chat_template_supports_system_role(
            self._hf_tokenizer
        )
        self.quantization_config: dict[str, Any] | None = self.config.get(
            "quantization"
        ) or self.config.get("quantization_config")
        self.is_quantized = self.quantization_config is not None
        self._loaded_source = (checkpoint, revision)

    def checkpoint_metadata(self) -> dict[str, Any]:
        """Return checkpoint revision, quantization, and conversion metadata for reproduce.json."""
        metadata: dict[str, Any] = {}
        if self.revision is not None:
            metadata["revision"] = self.revision
        if self.quantization_config is not None:
            metadata["quantization"] = dict(self.quantization_config)
        dtype = self.config.get("dtype") or self.config.get("torch_dtype")
        if dtype is not None:
            metadata["dtype"] = dtype
        conversion = self.config.get("conversion")
        if isinstance(conversion, dict) and conversion:
            metadata["conversion"] = dict(conversion)
        return metadata

    # --- prompt construction ---------------------------------------------

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Mirrors the Torch runtime: templates that support the system role get
        # the messages unchanged; others fold system messages into the next user
        # message (or turn a trailing system message into a user turn).
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def _render_chat(self, messages: list[dict[str, str]]) -> str:
        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        return cast(
            str,
            self._hf_tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
            ),
        )

    def _build_prompt_ids(self, prompts: list[Prompt]) -> list[list[int]]:
        prompt_ids: list[list[int]] = []
        for prompt in prompts:
            chat = self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            rendered = self._render_chat(chat)
            if self.response_prefix:
                rendered += self.response_prefix
            prompt_ids.append(self._hf_tokenizer.encode(rendered))
        return prompt_ids

    # --- generation -------------------------------------------------------

    def _generate_token_ids(self, prompt_ids: list[list[int]]) -> list[list[int]]:
        base = getattr(self.model, "model", None)
        size = len(prompt_ids)
        longest = max(map(len, prompt_ids))
        limit = self.max_response_length
        # MLX-LM schedules up to eight prompts at once, reserving their last
        # token for generation. Keep its scheduler when rows can move between
        # batches or start decoding at different times.
        if (
            size > 8
            or limit <= 0
            or longest - 1 > DEFAULT_PREFILL_STEP_SIZE
            or any(len(row) < 2 for row in prompt_ids)
        ):
            with _bounded_prefill(base):
                result = batch_generate(
                    self.model,
                    self.tokenizer,
                    prompt_ids,
                    max_tokens=limit,
                    return_token_ids=True,
                )
            return cast(list[list[int]], result.token_ids)

        # A single fixed batch can transfer the cache directly. The continuous
        # scheduler would split out every row, copying and filtering the cache.
        tokens: list[list[int]] = [[] for _ in prompt_ids]
        stops = StopSequences([[t] for t in self.tokenizer.eos_token_ids])
        with mx.stream(generation_stream), wired_limit(self.model):
            batch = PromptProcessingBatch(
                self.model,
                uids=list(range(size)),
                caches=[make_prompt_cache(self.model) for _ in prompt_ids],
                # GenerationBatch filters these per row on an early EOS.
                samplers=[greedy_sampler] * size,
                logits_processors=[[] for _ in prompt_ids],
                stop_sequences=[stops] * size,
                max_tokens=[limit] * size,
            )
            for cache in batch.prompt_cache:
                if type(cache) is BatchKVCache:
                    # Cap the allocation step by the longest possible sequence.
                    cache.step = min(cache.step, longest + limit)

            with _bounded_prefill(base):
                generation = batch.generate(prompt_ids)
            step = 0
            while generation:
                for response in generation.next():
                    if response.finish_reason != "stop":
                        tokens[response.uid].append(response.token)
                step += 1
                if step % 512 == 0:  # Same cache cadence as BatchGenerator.
                    mx.clear_cache()
        return tokens

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        if not prompts:
            return []

        token_ids = self._generate_token_ids(self._build_prompt_ids(prompts))

        return [
            cast(
                str,
                self._hf_tokenizer.decode(
                    tokens, skip_special_tokens=skip_special_tokens
                ),
            )
            for tokens in token_ids
        ]

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        responses: list[str] = []
        for batch in batchify(prompts, self.batch_size):
            responses.extend(
                self.get_responses(batch, skip_special_tokens=skip_special_tokens)
            )
        return responses

    # --- prefill: raw logits and activation capture -----------------------

    def _inner_model(self) -> Any:
        base = getattr(self.model, "model", None)
        if (
            base is None
            or not hasattr(base, "embed_tokens")
            or not hasattr(base, "norm")
            or not hasattr(base, "layers")
        ):
            raise RuntimeError(
                "Activation capture is not supported for this MLX architecture "
                f"({type(self.model).__name__}): expected embed_tokens, layers, "
                "and norm on the inner model."
            )
        return base

    def _prefill_inputs(
        self, prompts: list[Prompt]
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Right-pad prompts and index the last real token of each row."""
        prompt_ids = self._build_prompt_ids(prompts)
        lengths = [len(ids) for ids in prompt_ids]
        pad_id = self._hf_tokenizer.pad_token_id
        assert pad_id is not None
        max_length = max(lengths)
        for row, length in enumerate(lengths):
            if length < max_length:
                prompt_ids[row] = prompt_ids[row] + [pad_id] * (max_length - length)
        return mx.array(prompt_ids), mx.arange(len(lengths)), mx.array(lengths) - 1

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        inputs, rows, last = self._prefill_inputs(prompts)
        base = self._inner_model()
        with _bounded_prefill(base):
            hidden = base(inputs)[rows, last]
        # Qwen3.5 exposes the decoder as .model, but the head and tying
        # configuration belong to its text-only language_model.
        lm = getattr(self.model, "language_model", self.model)
        if getattr(lm.args, "tie_word_embeddings", False):
            logits = base.embed_tokens.as_linear(hidden)
        else:
            logits = lm.lm_head(hidden)
        # Boundary: compact float32 tensor of shape [prompt, vocab] on CPU.
        return torch.from_numpy(np.asarray(logits.astype(mx.float32)))

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        return _collect_batches(prompts, self.batch_size, self.get_logits)

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        """Residual vectors of shape ``[prompt, layer, hidden]`` as float32.

        Winsorization runs in torch on CPU with the same ``torch.quantile``
        semantics as the Torch runtime; the compact tensor crosses the boundary
        before any masking.
        """
        inputs, rows, last = self._prefill_inputs(prompts)
        base = self._inner_model()
        h = base.embed_tokens(inputs)
        attention_mask = create_attention_mask(h)
        ssm_mask = create_ssm_mask(h)
        entries = []
        for i, layer in enumerate(base.layers):
            if i and i % _PREFILL_LAYERS == 0:
                # A deferred gather would keep the entire sequence alive.
                mx.eval(h, entries[-_PREFILL_LAYERS:])
            entries.append(h[rows, last])
            # Hybrid decoders use an SSM mask, not "causal", on linear layers.
            mask = ssm_mask if getattr(layer, "is_linear", False) else attention_mask
            h = layer(h, mask, None)
        # Transformers replaces the final pre-norm state with the model output.
        entries.append(base.norm(h[rows, last]))
        residuals = torch.from_numpy(
            np.asarray(mx.stack(entries, axis=1).astype(mx.float32))
        )

        if 0 <= winsorization_quantile < 1:
            abs_residuals = torch.abs(residuals)
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        return residuals

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        return _collect_batches(
            prompts,
            self.batch_size,
            lambda batch: self.get_residuals(batch, winsorization_quantile),
        )

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        """Mean residual vector per layer, accumulated in float64 like the Torch runtime."""
        if not prompts:
            raise ValueError("prompts must not be empty")

        running_sum = None
        total_count = 0

        for batch in batchify(prompts, self.batch_size):
            batch_residuals = self.get_residuals(
                batch, winsorization_quantile=winsorization_quantile
            )

            batch_sum = accumulate_residual_sum(batch_residuals, self.backend)

            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

            total_count += batch_residuals.shape[0]

        assert running_sum is not None
        return (running_sum / total_count).to(torch.float32)

    # --- module I/O capture (ARA) -----------------------------------------

    def get_module_io(self, prompts: list[Prompt]) -> ModuleIO:
        """Capture last-real-token inputs and outputs for every modifiable projection."""
        if not prompts:
            raise ValueError("prompts must not be empty")

        input_ids, rows, last_idx = self._prefill_inputs(prompts)
        batch_size, max_length = input_ids.shape

        base = self._inner_model()
        layers = list(base.layers)

        dense_sinks: list[tuple[int, str, int, list[tuple[mx.array, mx.array]]]] = []
        switch_sinks: list[
            tuple[int, str, int, list[tuple[mx.array, mx.array, mx.array]]]
        ] = []
        restorations: list[tuple[Any, str, Any]] = []
        pending: list[mx.array] = []

        try:
            for layer_index, layer in enumerate(layers):
                component_offsets: dict[str, int] = {}
                for component, path, module in self._iter_layer_projections(layer):
                    offset = component_offsets.get(component, 0)
                    if _is_dense_projection(module):
                        sink: list[tuple[mx.array, mx.array]] = []
                        parent = self._resolve_parent(layer, path)
                        attr = path[-1]
                        restorations.append((parent, attr, module))
                        setattr(
                            parent,
                            attr,
                            _DenseIOCapture(
                                module,
                                batch_size,
                                max_length,
                                rows,
                                last_idx,
                                sink,
                                pending,
                            ),
                        )
                        dense_sinks.append((layer_index, component, offset, sink))
                        component_offsets[component] = offset + 1
                    elif _is_switch_projection(module):
                        if len(path) < 2:
                            raise RuntimeError(
                                f"Unsupported SwitchLinear path {path!r}: expected "
                                "a SwitchGLU/SwitchMLP parent container."
                            )
                        switch_sink: list[tuple[mx.array, mx.array, mx.array]] = []
                        switch_container_path = path[:-1]
                        container_parent = self._resolve_parent(
                            layer, switch_container_path
                        )
                        container_attr = switch_container_path[-1]
                        container = getattr(container_parent, container_attr)
                        restorations.append(
                            (container_parent, container_attr, container)
                        )
                        setattr(
                            container_parent,
                            container_attr,
                            _SwitchMLPIOCapture(
                                container,
                                path[-1],
                                batch_size,
                                max_length,
                                rows,
                                last_idx,
                                switch_sink,
                                pending,
                            ),
                        )
                        switch_sinks.append(
                            (layer_index, component, offset, switch_sink)
                        )
                        component_offsets[component] = offset + module.num_experts

            # Evaluate the compact I/O with its block, before dropping wrappers.
            with _bounded_prefill(base, pending):
                base(input_ids)
            if pending:
                mx.eval(pending)
        finally:
            for parent, attr, original in reversed(restorations):
                setattr(parent, attr, original)

        module_io: ModuleIO = [{} for _ in range(len(layers))]

        for layer_index, component, module_index, sink in dense_sinks:
            if not sink:
                continue
            assert len(sink) == 1, (
                f"Expected one invocation for layer {layer_index}/{component}/{module_index}, "
                f"got {len(sink)}"
            )
            x_last, y_last = sink[0]
            module_io[layer_index].setdefault(component, {})[module_index] = (
                torch.from_numpy(np.array(x_last.astype(mx.float32))),
                torch.from_numpy(np.array(y_last.astype(mx.float32))),
            )

        for layer_index, component, module_index_offset, switch_sink in switch_sinks:
            if not switch_sink:
                continue
            assert len(switch_sink) == 1, (
                f"Expected one invocation for layer {layer_index}/{component}, "
                f"got {len(switch_sink)}"
            )
            xs, ys, inds = switch_sink[0]
            xs_t = torch.from_numpy(np.array(xs.astype(mx.float32)))
            ys_t = torch.from_numpy(np.array(ys.astype(mx.float32)))
            inds_np = np.array(inds)

            expert_buckets: dict[int, tuple[list[Tensor], list[Tensor]]] = {}
            for prompt_row in range(xs_t.shape[0]):
                for slot in range(inds_np.shape[1]):
                    expert_index = int(inds_np[prompt_row, slot])
                    in_list, out_list = expert_buckets.setdefault(
                        expert_index, ([], [])
                    )
                    in_list.append(xs_t[prompt_row, slot])
                    out_list.append(ys_t[prompt_row, slot])

            component_map = module_io[layer_index].setdefault(component, {})
            for expert_index, (in_list, out_list) in expert_buckets.items():
                component_map[module_index_offset + expert_index] = (
                    torch.stack(in_list, dim=0),
                    torch.stack(out_list, dim=0),
                )

        return module_io

    def get_module_io_batched(self, prompts: list[Prompt]) -> ModuleIO:
        """Capture and aggregate last-real-token module I/O across batches.

        Preserves exact prompt ordering per projection and handles sparse
        per-batch activation (such as MoE experts that skip individual batches).
        """
        if not prompts:
            raise ValueError("prompts must not be empty")

        module_io_batches: list[ModuleIO] = [
            self.get_module_io(batch) for batch in batchify(prompts, self.batch_size)
        ]

        module_io: ModuleIO = []
        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}
                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    inputs = torch.cat(
                        [io[0] for io in inputs_outputs],
                        dim=0,
                    )
                    outputs = torch.cat(
                        [io[1] for io in inputs_outputs],
                        dim=0,
                    )
                    module_io[layer_index][component][module_index] = (inputs, outputs)

        return module_io

    # --- modifier primitives (Abliteration and ARA) -----------------------

    def get_layers(self) -> list[Any]:
        return list(self._inner_model().layers)

    def _layer_module(self, layer: Any, path: tuple[str, ...]) -> Any | None:
        module = layer
        for attribute in path:
            module = getattr(module, attribute, None)
            if module is None:
                return None
        if _is_dense_projection(module) or _is_switch_projection(module):
            return module
        return None

    def _iter_layer_projections(
        self, layer: Any
    ) -> list[tuple[str, tuple[str, ...], Any]]:
        found: list[tuple[str, tuple[str, ...], Any]] = []
        for component, paths in COMPONENT_PATHS.items():
            for path in paths:
                module = self._layer_module(layer, path)
                if module is not None:
                    found.append((component, path, module))
        return found

    def _resolve_parent(self, layer: Any, path: tuple[str, ...]) -> Any:
        parent = layer
        for attribute in path[:-1]:
            parent = getattr(parent, attribute)
        return parent

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Any]]:
        layer = self.get_layers()[layer_index]
        modules: dict[str, list[Any]] = {}
        for component, _, module in self._iter_layer_projections(layer):
            if _is_switch_projection(module):
                for expert_index in range(module.num_experts):
                    modules.setdefault(component, []).append(
                        _SwitchExpertProjection(
                            module=module, expert_index=expert_index
                        )
                    )
            else:
                modules.setdefault(component, []).append(module)
        return modules

    def get_modifiable_components(self) -> list[str]:
        # Scan all layers because hybrid models may expose different components
        # on different layers (mirrors the Torch runtime).
        components: set[str] = set()
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index))
        return sorted(components)

    def _replace_module(
        self, layer: Any, path: tuple[str, ...], replacement: Any
    ) -> None:
        parent = self._resolve_parent(layer, path)
        setattr(parent, path[-1], replacement)

    def set_export_lora_rank(self, rank: int | None) -> None:
        self._export_lora_rank = rank

    def _restore_original_biases(self) -> None:
        if not self._original_biases:
            self._modified_bias = False
            return
        for linear, expert_index, orig_bias in self._original_biases.values():
            if expert_index is None:
                linear.bias = orig_bias
            else:
                linear.bias[expert_index] = orig_bias
            mx.eval(linear.bias)
        self._original_biases.clear()
        self._modified_bias = False

    def _zero_lora_weights(self) -> None:
        # Clear both factors so projections skipped by the next trial also
        # export identically to a fresh adapter. MLX materializes zeros lazily.
        self._export_lora_rank = None
        self._restore_original_biases()
        for adapter in self._adapters:
            dtype = _linear_compute_dtype(adapter.linear)
            adapter.lora_a = mx.zeros(adapter.lora_a.shape, dtype=dtype)
            adapter.lora_b = mx.zeros(adapter.lora_b.shape, dtype=dtype)

    def apply_lora(self, lora_rank: int, *, optimize_bias: bool = False) -> None:
        """Wrap the modifiable projections with zero-initialized LoRA adapters.

        Scale is 1.0: the modifier math writes the full effective delta into
        the factors (the Torch runtime uses ``lora_alpha == rank``).
        """
        _ = optimize_bias
        self._export_lora_rank = None
        if self._lora_rank == lora_rank:
            self._zero_lora_weights()
            return

        self._restore_original_biases()
        self._adapters.clear()
        for layer in self.get_layers():
            for _, path, module in self._iter_layer_projections(layer):
                if isinstance(module, (LoRALinear, LoRASwitchLinear)):
                    # Changing rank requires new factor shapes, not nested LoRA.
                    module = module.linear
                if _is_switch_projection(module):
                    wrapped: Any = LoRASwitchLinear.from_base(
                        module, r=lora_rank, scale=1.0, dropout=0.0
                    )
                else:
                    wrapped = LoRALinear.from_base(
                        module, r=lora_rank, scale=1.0, dropout=0.0
                    )
                self._replace_module(layer, path, wrapped)
                self._adapters.append(wrapped)

        self._lora_rank = lora_rank
        self._zero_lora_weights()

    def set_lora_factors(
        self,
        layer_index: int,
        component: str,
        module_index: int,
        lora_a: Any,
        lora_b: Any,
    ) -> None:
        """Write low-rank factors directly into a dense LoRA adapter.

        ``lora_a`` has shape ``(in_features, rank)`` and ``lora_b`` has shape
        ``(rank, out_features)`` — the MLX ``LoRALinear`` orientation; the
        effective weight delta is ``lora_a @ lora_b`` on the transposed weight.
        Factors are cast to the base layer's compute dtype.
        """
        target = self.get_layer_modules(layer_index)[component][module_index]
        if not isinstance(target, LoRALinear):
            raise TypeError("Call apply_lora() before writing factors.")
        dtype = _linear_compute_dtype(target.linear)
        a = mx.array(np.asarray(lora_a, dtype=np.float32)).astype(dtype)
        b = mx.array(np.asarray(lora_b, dtype=np.float32)).astype(dtype)
        target.lora_a = a
        target.lora_b = b

    def _resolve_adapter_target(
        self,
        layer_index: int,
        component: str,
        module_index: int,
    ) -> tuple[Any, int | None]:
        """Return ``(adapter_module, expert_index)`` for a modifiable projection."""
        if self._lora_rank is None:
            raise RuntimeError("Call apply_lora() before writing corrections.")

        target = self.get_layer_modules(layer_index)[component][module_index]
        if isinstance(target, LoRALinear):
            return target, None
        if isinstance(target, _SwitchExpertProjection) and isinstance(
            target.module, LoRASwitchLinear
        ):
            return target.module, target.expert_index
        raise TypeError("Call apply_lora() before writing corrections.")

    def _write_mlx_peft_factors(
        self,
        adapter: Any,
        expert_index: int | None,
        lora_A: mx.array,
        lora_B: mx.array,
    ) -> None:
        """Write PEFT-oriented ``(r, in)`` and ``(out, r)`` MLX arrays into an adapter."""
        if self._lora_rank is not None and (
            lora_A.shape[0] != self._lora_rank or lora_B.shape[1] != self._lora_rank
        ):
            raise ValueError(
                f"LoRA factor rank mismatch: adapter rank is {self._lora_rank}, "
                f"got lora_A={tuple(lora_A.shape)}, lora_B={tuple(lora_B.shape)}."
            )
        dtype = _linear_compute_dtype(adapter.linear)
        if expert_index is None:
            adapter.lora_a = lora_A.T.astype(dtype)
            adapter.lora_b = lora_B.T.astype(dtype)
            mx.eval(adapter.lora_a, adapter.lora_b)
        else:
            # LoRASwitchLinear stores (num_experts, r, in) and (num_experts, out, r),
            # matching PEFT orientation directly (no transpose).
            adapter.lora_a[expert_index] = lora_A.astype(dtype)
            adapter.lora_b[expert_index] = lora_B.astype(dtype)
            mx.eval(adapter.lora_a, adapter.lora_b)

    def _write_peft_factors(
        self,
        adapter: Any,
        expert_index: int | None,
        lora_A: Tensor,
        lora_B: Tensor,
    ) -> None:
        """Write PEFT-oriented ``(r, in)`` and ``(out, r)`` Torch tensors into MLX."""
        self._write_mlx_peft_factors(
            adapter,
            expert_index,
            mx.array(lora_A.contiguous().cpu().numpy().astype(np.float32)),
            mx.array(lora_B.contiguous().cpu().numpy().astype(np.float32)),
        )

    def _get_post_norm_scale(
        self,
        layer_index: int,
        component: str,
        width: int,
    ) -> Tensor | None:
        """Return post-sublayer RMSNorm scale for sandwich-norm MLX models (Gemma 2/3, OLMo 2)."""
        norm_attr = {
            "attn.o_proj": "post_attention_layernorm",
            "mlp.down_proj": "post_feedforward_layernorm",
        }.get(component)
        if norm_attr is None:
            return None

        args = getattr(self.model, "args", None)
        model_type = getattr(self.model, "model_type", None) or getattr(
            args, "model_type", None
        )
        text_cfg = getattr(args, "text_config", None)
        if isinstance(text_cfg, dict) and text_cfg.get("model_type"):
            model_type = text_cfg["model_type"]
        elif text_cfg is not None and getattr(text_cfg, "model_type", None):
            model_type = text_cfg.model_type

        sandwich_offsets: dict[str, float] = {
            "gemma2": 1.0,
            "gemma3": 1.0,
            "gemma3_text": 1.0,
            "olmo2": 0.0,
        }
        offset = sandwich_offsets.get(str(model_type))
        if offset is None:
            return None

        layer = self.get_layers()[layer_index]
        # Require both post-sublayer norms so a Llama-style pre-MLP
        # post_attention_layernorm is never misidentified as a residual writer norm.
        if not (
            hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "post_feedforward_layernorm")
        ):
            return None

        norm = getattr(layer, norm_attr)
        norm_weight = getattr(norm, "weight", None)
        if norm_weight is None or tuple(norm_weight.shape) != (width,):
            return None

        w_f32 = norm_weight.astype(mx.float32)
        mx.eval(w_f32)
        scale = torch.from_numpy(np.array(w_f32)) + offset
        if not torch.isfinite(scale).all():
            return None
        return scale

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
        """Write the abliteration update for one projection into its adapter."""
        adapter, expert_index = self._resolve_adapter_target(
            layer_index, component, module_index
        )
        assert self._lora_rank is not None

        # Keep abliteration on the CPU reference path: Accelerate BLAS matches
        # or beats MLX for full SVD, and for none/pre avoids extra peak GPU
        # footprint while staying bit-exact with the reference implementation.
        # Borrow the evaluated float32 buffer; abliteration only reads base_weight.
        base_weight = torch.from_numpy(
            np.asarray(_dequantize_linear_weight(adapter.linear, expert_index))
        )
        post_norm_scale = (
            self._get_post_norm_scale(layer_index, component, base_weight.shape[0])
            if fold_post_norms
            else None
        )
        lora_a, lora_b, error = compute_abliteration_factors(
            base_weight=base_weight,
            direction=direction,
            right_direction=right_direction,
            weight=weight,
            row_normalization=row_normalization,
            rank=self._lora_rank,
            seed=seed,
            backend=self.backend,
            post_norm_scale=post_norm_scale,
        )
        self._write_peft_factors(adapter, expert_index, lora_a, lora_b)

        if project_bias:
            key = (layer_index, component, module_index)
            if key in self._original_biases:
                orig_bias_mx: mx.array | None = self._original_biases[key][2]
            else:
                orig_bias_mx = _extract_linear_bias_mlx(adapter.linear, expert_index)
            if orig_bias_mx is not None:
                bias_t = torch.from_numpy(np.array(orig_bias_mx.astype(mx.float32)))
                delta_bias = compute_bias_abliteration_delta(
                    bias=bias_t,
                    direction=direction,
                    right_direction=right_direction,
                    weight=weight,
                    post_norm_scale=post_norm_scale,
                )
                self._apply_bias_delta(
                    layer_index=layer_index,
                    component=component,
                    module_index=module_index,
                    linear=adapter.linear,
                    expert_index=expert_index,
                    delta_bias=mx.array(delta_bias.contiguous().cpu().numpy()),
                )
        return error

    def _apply_bias_delta(
        self,
        *,
        layer_index: int,
        component: str,
        module_index: int,
        linear: Any,
        expert_index: int | None,
        delta_bias: mx.array,
    ) -> None:
        key = (layer_index, component, module_index)
        if key not in self._original_biases:
            orig_raw = (
                linear.bias if expert_index is None else linear.bias[expert_index]
            )
            orig_copy = mx.array(orig_raw)
            mx.eval(orig_copy)
            self._original_biases[key] = (linear, expert_index, orig_copy)
        _, _, orig_bias = self._original_biases[key]
        updated = (orig_bias.astype(mx.float32) + delta_bias.astype(mx.float32)).astype(
            orig_bias.dtype
        )
        if expert_index is None:
            linear.bias = updated
        else:
            linear.bias[expert_index] = updated
        mx.eval(linear.bias)
        self._modified_bias = True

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
        row_norm_mode: str = AraRowNormMode.PENALTY.value,
        row_norm_penalty_weight: float = 0.1,
        overcorrection_mode: str = AraOvercorrectionMode.HINGE.value,
        optimize_bias: bool = False,
        svd_energy_threshold: float = 1.0,
        seed: int = 0,
        on_step: Callable[[int, float], None] | None = None,
    ) -> AraProjectionStats:
        """Optimize the ARA update for one projection and write its factors to MLX."""
        adapter, expert_index = self._resolve_adapter_target(
            layer_index, component, module_index
        )
        assert self._lora_rank is not None

        key = (layer_index, component, module_index)
        if key in self._original_biases:
            orig_bias_mx: mx.array | None = self._original_biases[key][2]
        else:
            orig_bias_mx = _extract_linear_bias_mlx(adapter.linear, expert_index)

        out_features, in_features = linear_projection_shape(
            adapter.linear, expert_index
        )
        if out_features * in_features >= MLX_ARA_MIN_ELEMENTS:
            lora_A_mx, lora_B_mx, delta_bias_mx, stats = optimize_ara_projection_mlx(
                linear=adapter.linear,
                expert_index=expert_index,
                dequantize_weight=_dequantize_linear_weight,
                bias=orig_bias_mx,
                good_input=good_input,
                good_output=good_output,
                bad_input=bad_input,
                bad_output=bad_output,
                rank=self._lora_rank,
                preserve_row_magnitudes=preserve_row_magnitudes,
                row_norm_mode=row_norm_mode,
                row_norm_penalty_weight=row_norm_penalty_weight,
                preserve_good_behavior_weight=preserve_good_behavior_weight,
                steer_bad_behavior_weight=steer_bad_behavior_weight,
                overcorrect_relative_weight=overcorrect_relative_weight,
                overcorrection_mode=overcorrection_mode,
                neighbor_count=neighbor_count,
                n_optimization_steps=n_optimization_steps,
                learning_rate=learning_rate,
                max_iter=max_iter,
                history_size=history_size,
                generator=generator,
                optimize_bias=optimize_bias,
                svd_energy_threshold=svd_energy_threshold,
                seed=seed,
                backend=self.backend,
                on_step=on_step,
            )
            self._write_mlx_peft_factors(adapter, expert_index, lora_A_mx, lora_B_mx)
            if optimize_bias and orig_bias_mx is not None and delta_bias_mx is not None:
                self._apply_bias_delta(
                    layer_index=layer_index,
                    component=component,
                    module_index=module_index,
                    linear=adapter.linear,
                    expert_index=expert_index,
                    delta_bias=delta_bias_mx,
                )
            return stats

        base_weight = torch.from_numpy(
            np.array(_dequantize_linear_weight(adapter.linear, expert_index))
        )
        bias = (
            torch.from_numpy(np.array(orig_bias_mx.astype(mx.float32)))
            if orig_bias_mx is not None
            else None
        )

        lora_A = torch.empty(
            (self._lora_rank, in_features),
            dtype=torch.float32,
            requires_grad=True,
        )
        lora_B = torch.zeros(
            (out_features, self._lora_rank),
            dtype=torch.float32,
            requires_grad=True,
        )
        bias_delta: Tensor | None = None
        if optimize_bias and bias is not None:
            bias_delta = torch.zeros(
                bias.shape,
                dtype=torch.float32,
                requires_grad=True,
            )

        lora_A_opt, lora_B_opt, final_bias_delta, stats = optimize_ara_projection(
            base_weight=base_weight,
            bias=bias,
            good_input=good_input,
            good_output=good_output,
            bad_input=bad_input,
            bad_output=bad_output,
            lora_A=lora_A,
            lora_B=lora_B,
            bias_delta=bias_delta,
            preserve_row_magnitudes=preserve_row_magnitudes,
            row_norm_mode=row_norm_mode,
            row_norm_penalty_weight=row_norm_penalty_weight,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            overcorrection_mode=overcorrection_mode,
            neighbor_count=neighbor_count,
            n_optimization_steps=n_optimization_steps,
            learning_rate=learning_rate,
            max_iter=max_iter,
            history_size=history_size,
            generator=generator,
            svd_energy_threshold=svd_energy_threshold,
            seed=seed,
            backend=self.backend,
            on_step=on_step,
        )
        self._write_peft_factors(adapter, expert_index, lora_A_opt, lora_B_opt)
        if optimize_bias and orig_bias_mx is not None and final_bias_delta is not None:
            self._apply_bias_delta(
                layer_index=layer_index,
                component=component,
                module_index=module_index,
                linear=adapter.linear,
                expert_index=expert_index,
                delta_bias=mx.array(
                    final_bias_delta.contiguous().cpu().numpy().astype(np.float32)
                ),
            )
        return stats

    def reset_model(self) -> bool:
        """Reuse the unfused base and adapters unless the requested source changed."""
        source = (self.checkpoint, self.revision)
        if self._loaded_source == source:
            self._zero_lora_weights()
            return True

        self._load_checkpoint(*source)
        mx.clear_cache()
        return False

    def _resolve_source_dir(self) -> Path:
        local = Path(self.checkpoint)
        if local.is_dir():
            return local
        return Path(
            snapshot_download(
                self.checkpoint,
                revision=self.revision,
                local_files_only=True,
            )
        )

    def _fuse_lora(self) -> None:
        self._invalidate_base()
        # Fuse and materialize one projection at a time so quantized checkpoints
        # dequantize, add delta, and re-quantize with bounded single-projection
        # peak memory instead of building a lazy graph across all layers.
        for layer in self.get_layers():
            for _, path, module in self._iter_layer_projections(layer):
                if isinstance(module, (LoRALinear, LoRASwitchLinear)):
                    fused = module.fuse()
                    mx.eval(fused.parameters())
                    self._replace_module(layer, path, fused)
            mx.clear_cache()

    def save_adapter(self, directory: str, max_shard_size: int | str = "5GB") -> None:
        """Save the adapter in the format ``mlx_lm.load(..., adapter_path=...)`` expects."""
        _ = max_shard_size
        if self._lora_rank is None:
            raise RuntimeError("Call apply_lora() before saving an adapter.")
        if self._modified_bias:
            raise ValueError(
                "MLX LoRA adapter export (mlx-lm) does not support modified bias "
                "weights; use export_strategy = 'merge' or disable bias "
                "modification (optimize_bias / project_bias)."
            )

        export_rank = self._lora_rank
        if self._export_lora_rank is not None:
            if self._export_lora_rank < 1:
                raise ValueError(
                    f"Export LoRA rank must be >= 1, got {self._export_lora_rank}."
                )
            export_rank = min(self._export_lora_rank, self._lora_rank)

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        inner = self._inner_model()
        keys = sorted(
            {
                ".".join(path)
                for layer in inner.layers
                for _, path, module in self._iter_layer_projections(layer)
                if isinstance(module, (LoRALinear, LoRASwitchLinear))
            }
        )
        config = {
            "num_layers": len(inner.layers),
            "fine_tune_type": "lora",
            "lora_parameters": {
                "rank": export_rank,
                "scale": 1.0,
                "dropout": 0.0,
                # Keys are module names relative to a decoder layer.
                "keys": keys,
            },
        }
        # Flatten the outer model so keys carry the ``model.`` prefix expected
        # by ``mlx_lm.load(checkpoint, adapter_path=...)`` and ``load_adapters(model, ...)``.
        weights: dict[str, mx.array] = {}
        for name, raw_weight in tree_flatten(self.model.parameters()):
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in {"lora_a", "lora_b"}:
                continue
            weight = cast(mx.array, raw_weight)
            if export_rank < self._lora_rank:
                if weight.ndim == 2:
                    # LoRALinear: lora_a is (in, r), lora_b is (r, out).
                    tail = (
                        weight[:, export_rank:]
                        if leaf == "lora_a"
                        else weight[export_rank:, :]
                    )
                    if float(cast(float, mx.max(mx.abs(tail)).item())) > 0.0:
                        raise RuntimeError(
                            f"Cannot trim {name} to rank {export_rank}: non-zero tail found."
                        )
                    weight = (
                        weight[:, :export_rank]
                        if leaf == "lora_a"
                        else weight[:export_rank, :]
                    )
                elif weight.ndim == 3:
                    # LoRASwitchLinear: lora_a is (E, r, in), lora_b is (E, out, r).
                    tail = (
                        weight[:, export_rank:, :]
                        if leaf == "lora_a"
                        else weight[:, :, export_rank:]
                    )
                    if float(cast(float, mx.max(mx.abs(tail)).item())) > 0.0:
                        raise RuntimeError(
                            f"Cannot trim {name} to rank {export_rank}: non-zero tail found."
                        )
                    weight = (
                        weight[:, :export_rank, :]
                        if leaf == "lora_a"
                        else weight[:, :, :export_rank]
                    )
            weights[name] = weight
        if not weights:
            raise RuntimeError("No LoRA factors found; call apply_lora() first.")

        mx.save_safetensors(
            str(target / "adapters.safetensors"),
            weights,
        )
        (target / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")

    def save_merged(self, directory: str, max_shard_size: int | str = "5GB") -> None:
        """Fuse the adapter into the weights and save a loadable MLX checkpoint.

        For quantized MLX checkpoints, ``LoRALinear.fuse(dequantize=False)``
        dequantizes each projection, adds the LoRA delta, and re-quantizes back
        to the checkpoint's quantization settings, so the exported checkpoint
        remains quantized and reloads natively in MLX-LM.
        """
        source = self._resolve_source_dir()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        self._fuse_lora()

        max_shard_bytes = _parse_max_shard_size_bytes(max_shard_size)
        weights = cast(dict[str, mx.array], dict(tree_flatten(self.model.parameters())))
        total_size = sum(tensor.nbytes for tensor in weights.values())
        shards = _shard_weights(weights, max_shard_bytes)
        shard_count = len(shards)
        shard_format = (
            "model-{:05d}-of-{:05d}.safetensors"
            if shard_count > 1
            else "model.safetensors"
        )
        index_data: dict[str, Any] = {
            "metadata": {
                "total_size": total_size,
                "total_parameters": get_total_parameters(self.model),
            },
            "weight_map": {},
        }
        weights.clear()

        for shard_idx, shard in enumerate(shards):
            shard_name = shard_format.format(shard_idx + 1, shard_count)
            mx.save_safetensors(
                str(target / shard_name),
                shard,
                metadata={"format": "mlx"},
            )
            for weight_name in shard:
                index_data["weight_map"][weight_name] = shard_name

        index_data["weight_map"] = {
            k: index_data["weight_map"][k] for k in sorted(index_data["weight_map"])
        }
        (target / "model.safetensors.index.json").write_text(
            json.dumps(index_data, indent=4) + "\n"
        )

        # Copy non-weight checkpoint metadata: config, tokenizer, chat template, etc.
        for file in source.iterdir():
            if not file.is_file():
                continue
            if (
                file.name.startswith(".")
                or file.name.endswith(".safetensors")
                or file.name.endswith(".safetensors.index.json")
                or file.name.endswith(".npz")
                or file.name == "README.md"
            ):
                continue
            shutil.copy2(file, target / file.name)

    def push_adapter(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str = "5GB",
        token: str,
    ) -> None:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            self.save_adapter(tmpdir, max_shard_size=max_shard_size)
            api.upload_folder(folder_path=tmpdir, repo_id=repo_id)

    def push_merged(
        self,
        repo_id: str,
        *,
        private: bool,
        max_shard_size: int | str = "5GB",
        token: str,
    ) -> None:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            self.save_merged(tmpdir, max_shard_size=max_shard_size)
            api.upload_folder(folder_path=tmpdir, repo_id=repo_id)

    def stream_chat_response(self, chat: list[dict[str, str]]) -> str:
        messages = self._apply_system_role(chat)
        prompt = self._render_chat(messages)
        chunks: list[str] = []
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=4096,
        ):
            print(response.text, end="", flush=True)
            chunks.append(response.text)
        print()
        return "".join(chunks)

    # --- tokenizer helpers (mirror the ModelRuntime surface) --------------

    def apply_chat_template(self, chat: list[dict[str, str]]) -> str:
        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        return cast(
            str,
            self._hf_tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

    def count_tokens(self, text: str) -> int:
        return len(self._hf_tokenizer.encode(text))
