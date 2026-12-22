# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX runtime model.

Explicit checkpoint loading, batched greedy generation with chat templates and
response prefixes, and prefill-based raw-logit / residual-stream capture.

The MLX runtime is opt-in and requires the ``mlx`` and ``mlx-lm`` packages
(the ``[mlx]`` extra). It loads exactly the checkpoint it is given — a local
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
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import torch
from mlx import nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear
from torch import Generator, Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ...abliteration_math import compute_abliteration_factors
from ...ara_math import optimize_ara_factors
from ...backends import CpuBackend, accumulate_residual_sum
from ...runtime import ModuleIO
from ...utils import (
    Prompt,
    batchify,
    chat_template_supports_system_role,
    strftime_fixed_date,
)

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


def _extract_linear_bias(linear: Any, expert_index: int | None = None) -> Tensor | None:
    if "bias" not in linear or linear.bias is None:
        return None
    bias = linear.bias if expert_index is None else linear.bias[expert_index]
    return torch.from_numpy(np.array(bias.astype(mx.float32)))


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
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._batch_size = batch_size
        self._max_length = max_length
        self._rows = rows
        self._last_idx = last_idx
        self._sink = sink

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
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._down_attr = down_attr
        self._batch_size = batch_size
        self._max_length = max_length
        self._rows = rows
        self._last_idx = last_idx
        self._sink = sink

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
        return out


class MlxModel:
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
    ) -> None:
        # Load exactly the requested checkpoint. No implicit conversion and no
        # fallback to a similar model: an unsupported or missing checkpoint is
        # an error the caller must see.
        try:
            loaded = load(checkpoint, revision=revision)
            self.model, self.tokenizer = loaded[0], loaded[1]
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

        self.checkpoint = checkpoint
        self.revision = revision
        self._lora_rank: int | None = None
        # Torch-boundary math (float64 accumulation, randomized low-rank SVD)
        # runs on CPU; the same helpers the Torch runtime uses are reused here.
        self.backend = CpuBackend()

        self.batch_size = batch_size
        self.max_response_length = max_response_length
        self.response_prefix = response_prefix
        self.offload_outputs_to_cpu = offload_outputs_to_cpu

        # Fallback for tokenizers that don't declare a special pad token.
        if self._hf_tokenizer.pad_token is None:
            self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

        self.supports_system_role = chat_template_supports_system_role(
            self._hf_tokenizer
        )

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

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        if not prompts:
            return []

        prompt_ids = self._build_prompt_ids(prompts)
        result = batch_generate(
            self.model,
            self.tokenizer,
            prompt_ids,
            max_tokens=self.max_response_length,
            return_token_ids=True,
        )
        token_ids = cast(list[list[int]], result.token_ids)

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

    def _lm_head(self, hidden: mx.array) -> mx.array:
        if getattr(self.model.args, "tie_word_embeddings", False):
            return self._inner_model().embed_tokens.as_linear(hidden)
        return self.model.lm_head(hidden)

    def _prefill(self, prompts: list[Prompt]) -> tuple[mx.array, list[mx.array]]:
        """Run one forward pass; return last-token logits and residual entries.

        Entries mirror transformers 5.x ``output_hidden_states``: the embedding
        output, the pre-norm outputs of all but the last layer, and the
        final-normed output of the last layer, each gathered at the last real
        prompt token. Prompts are right-padded, so real tokens come first and
        causal attention never sees the padding.
        """
        prompt_ids = self._build_prompt_ids(prompts)
        lengths = [len(ids) for ids in prompt_ids]
        pad_id = self._hf_tokenizer.pad_token_id
        assert pad_id is not None
        max_length = max(lengths)
        padded = [ids + [pad_id] * (max_length - len(ids)) for ids in prompt_ids]
        input_ids = mx.array(padded)

        base = self._inner_model()
        embedding = base.embed_tokens(input_ids)
        h = embedding
        mask = create_attention_mask(h, None)

        layer_outputs: list[mx.array] = []
        for layer in base.layers:
            h = layer(h, mask, None)
            layer_outputs.append(h)
        final = base.norm(h)

        idx = mx.array([length - 1 for length in lengths])
        rows = mx.arange(len(lengths))

        def gather(tensor: mx.array) -> mx.array:
            return tensor[rows, idx]

        entries = [gather(embedding)]
        entries.extend(gather(t) for t in layer_outputs[:-1])
        # transformers 5.x replaces the last pre-norm output with the model output.
        entries.append(gather(final))

        logits = self._lm_head(gather(final))
        mx.eval(logits)
        mx.eval(entries)
        return logits, entries

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        logits, _ = self._prefill(prompts)
        # Boundary: compact float32 tensor of shape [prompt, vocab] on CPU.
        return torch.from_numpy(np.array(logits.astype(mx.float32)))

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        return torch.cat(
            [self.get_logits(batch) for batch in batchify(prompts, self.batch_size)],
            dim=0,
        )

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
        _, entries = self._prefill(prompts)
        residuals = torch.from_numpy(
            np.array(mx.stack(entries, axis=1).astype(mx.float32))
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
        return torch.cat(
            [
                self.get_residuals(batch, winsorization_quantile=winsorization_quantile)
                for batch in batchify(prompts, self.batch_size)
            ],
            dim=0,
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

        prompt_ids = self._build_prompt_ids(prompts)
        lengths = [len(ids) for ids in prompt_ids]
        pad_id = self._hf_tokenizer.pad_token_id
        assert pad_id is not None
        max_length = max(lengths)
        padded = [ids + [pad_id] * (max_length - len(ids)) for ids in prompt_ids]
        input_ids = mx.array(padded)

        batch_size = len(lengths)
        rows = mx.arange(batch_size)
        last_idx = mx.array([length - 1 for length in lengths])

        base = self._inner_model()
        layers = list(base.layers)

        dense_sinks: list[tuple[int, str, int, list[tuple[mx.array, mx.array]]]] = []
        switch_sinks: list[
            tuple[int, str, int, list[tuple[mx.array, mx.array, mx.array]]]
        ] = []
        restorations: list[tuple[Any, str, Any]] = []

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
                            ),
                        )
                        switch_sinks.append(
                            (layer_index, component, offset, switch_sink)
                        )
                        component_offsets[component] = offset + module.num_experts

            h = base.embed_tokens(input_ids)
            mask = create_attention_mask(h, None)
            for layer in layers:
                h = layer(h, mask, None)

            # Materialize only the compact last-token slices before detaching wrappers.
            to_eval: list[mx.array] = []
            for _, _, _, sink in dense_sinks:
                for x_last, y_last in sink:
                    to_eval.append(x_last)
                    to_eval.append(y_last)
            for _, _, _, switch_sink in switch_sinks:
                for xs, ys, inds in switch_sink:
                    to_eval.append(xs)
                    to_eval.append(ys)
                    to_eval.append(inds)
            if to_eval:
                mx.eval(to_eval)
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

    def apply_lora(self, lora_rank: int) -> None:
        """Wrap the modifiable projections with zero-initialized LoRA adapters.

        Scale is 1.0: the modifier math writes the full effective delta into
        the factors (the Torch runtime uses ``lora_alpha == rank``).
        """
        self._lora_rank = lora_rank
        for layer in self.get_layers():
            for _, path, module in self._iter_layer_projections(layer):
                if isinstance(module, (LoRALinear, LoRASwitchLinear)):
                    dtype = _linear_compute_dtype(module.linear)
                    module.lora_a = mx.zeros(module.lora_a.shape, dtype=dtype)
                    module.lora_b = mx.zeros(module.lora_b.shape, dtype=dtype)
                    continue

                dtype = _linear_compute_dtype(module)
                if _is_switch_projection(module):
                    wrapped: Any = LoRASwitchLinear.from_base(
                        module, r=lora_rank, scale=1.0, dropout=0.0
                    )
                else:
                    wrapped = LoRALinear.from_base(
                        module, r=lora_rank, scale=1.0, dropout=0.0
                    )
                wrapped.lora_a = mx.zeros(wrapped.lora_a.shape, dtype=dtype)
                wrapped.lora_b = mx.zeros(wrapped.lora_b.shape, dtype=dtype)
                self._replace_module(layer, path, wrapped)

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

    def _write_peft_factors(
        self,
        adapter: Any,
        expert_index: int | None,
        lora_A: Tensor,
        lora_B: Tensor,
    ) -> None:
        """Write PEFT-oriented ``(r, in)`` and ``(out, r)`` factors into MLX."""
        dtype = _linear_compute_dtype(adapter.linear)
        if expert_index is None:
            adapter.lora_a = mx.array(
                lora_A.T.contiguous().cpu().numpy().astype(np.float32)
            ).astype(dtype)
            adapter.lora_b = mx.array(
                lora_B.T.contiguous().cpu().numpy().astype(np.float32)
            ).astype(dtype)
            mx.eval(adapter.lora_a, adapter.lora_b)
        else:
            # LoRASwitchLinear stores (num_experts, r, in) and (num_experts, out, r),
            # matching PEFT orientation directly (no transpose).
            a = mx.array(lora_A.contiguous().cpu().numpy().astype(np.float32)).astype(
                dtype
            )
            b = mx.array(lora_B.contiguous().cpu().numpy().astype(np.float32)).astype(
                dtype
            )
            adapter.lora_a[expert_index] = a
            adapter.lora_b[expert_index] = b
            mx.eval(adapter.lora_a, adapter.lora_b)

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
    ) -> None:
        """Write the abliteration update for one projection into its adapter."""
        adapter, expert_index = self._resolve_adapter_target(
            layer_index, component, module_index
        )
        assert self._lora_rank is not None

        base_weight = torch.from_numpy(
            np.array(_dequantize_linear_weight(adapter.linear, expert_index))
        )
        lora_a, lora_b = compute_abliteration_factors(
            base_weight=base_weight,
            direction=direction,
            weight=weight,
            row_normalization=row_normalization,
            rank=self._lora_rank,
            seed=seed,
            backend=self.backend,
        )
        self._write_peft_factors(adapter, expert_index, lora_a, lora_b)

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
        on_step: Callable[[int, float], None] | None = None,
    ) -> None:
        """Optimize the ARA update for one projection on CPU and write only its factors to MLX."""
        adapter, expert_index = self._resolve_adapter_target(
            layer_index, component, module_index
        )
        assert self._lora_rank is not None

        base_weight = torch.from_numpy(
            np.array(_dequantize_linear_weight(adapter.linear, expert_index))
        )
        bias = _extract_linear_bias(adapter.linear, expert_index)

        out_features, in_features = base_weight.shape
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

        lora_A_opt, lora_B_opt = optimize_ara_factors(
            base_weight=base_weight,
            bias=bias,
            good_input=good_input,
            good_output=good_output,
            bad_input=bad_input,
            bad_output=bad_output,
            lora_A=lora_A,
            lora_B=lora_B,
            preserve_row_magnitudes=preserve_row_magnitudes,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
            n_optimization_steps=n_optimization_steps,
            learning_rate=learning_rate,
            max_iter=max_iter,
            history_size=history_size,
            generator=generator,
            on_step=on_step,
        )
        self._write_peft_factors(adapter, expert_index, lora_A_opt, lora_B_opt)

    def reset_model(self) -> bool:
        """Reload the checkpoint, discarding all adapter state."""
        loaded = load(self.checkpoint, revision=self.revision)
        self.model, self.tokenizer = loaded[0], loaded[1]
        self._lora_rank = None
        return False

    def _fuse_lora(self) -> None:
        for layer in self.get_layers():
            for _, path, module in self._iter_layer_projections(layer):
                if isinstance(module, (LoRALinear, LoRASwitchLinear)):
                    self._replace_module(layer, path, module.fuse())

    def save_adapter(self, directory: str) -> None:
        """Save the adapter in the format ``mlx_lm.tuner.utils.load_adapters`` expects."""
        if self._lora_rank is None:
            raise RuntimeError("Call apply_lora() before saving an adapter.")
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
                "rank": self._lora_rank,
                "scale": 1.0,
                "dropout": 0.0,
                # Keys are module names relative to a decoder layer.
                "keys": keys,
            },
        }
        weights = {
            name: weight
            for name, weight in tree_flatten(inner.parameters())
            if name.rsplit(".", 1)[-1] in {"lora_a", "lora_b"}
        }
        if not weights:
            raise RuntimeError("No LoRA factors found; call apply_lora() first.")

        mx.save_safetensors(
            str(target / "adapters.safetensors"),
            cast(dict[str, mx.array], dict(weights)),
        )
        (target / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")

    def save_merged(self, directory: str) -> None:
        """Fuse the adapter into the weights and save a loadable MLX checkpoint.

        Currently requires a local checkpoint directory (Hub export is handled
        by the later export phase).
        """
        source = Path(self.checkpoint)
        if not source.is_dir():
            raise RuntimeError(
                "save_merged currently requires a local checkpoint directory, "
                f"got {self.checkpoint!r}."
            )
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        self._fuse_lora()
        self.model.save_weights(str(target / "model.safetensors"))

        # Copy everything except the weight shards: config, tokenizer, chat
        # template, etc.
        for file in source.iterdir():
            if not file.is_file():
                continue
            if file.name.startswith("model.safetensors") or file.name == "README.md":
                continue
            shutil.copy2(file, target / file.name)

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
