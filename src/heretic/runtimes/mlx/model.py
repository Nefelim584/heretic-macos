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
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.models.base import create_attention_mask
from mlx_lm.tuner.lora import LoRALinear
from torch import Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ...abliteration_math import compute_abliteration_factors
from ...backends import CpuBackend, accumulate_residual_sum
from ...utils import (
    Prompt,
    batchify,
    chat_template_supports_system_role,
    strftime_fixed_date,
)

# Component name -> attribute path inside a decoder layer. Mirrors the
# component names the Torch runtime exposes to the built-in modifiers.
COMPONENT_PATHS: dict[str, tuple[str, ...]] = {
    "attn.o_proj": ("self_attn", "o_proj"),
    "mlp.down_proj": ("mlp", "down_proj"),
}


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

    # --- modifier primitives (Abliteration; ARA adds I/O capture later) ----

    def get_layers(self) -> list[Any]:
        return list(self._inner_model().layers)

    def _layer_module(self, layer: Any, path: tuple[str, ...]) -> Any | None:
        module = layer
        for attribute in path:
            module = getattr(module, attribute, None)
            if module is None:
                return None
        if hasattr(module, "weight") or isinstance(module, LoRALinear):
            return module
        return None

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Any]]:
        layer = self.get_layers()[layer_index]
        modules: dict[str, list[Any]] = {}
        for component, path in COMPONENT_PATHS.items():
            module = self._layer_module(layer, path)
            if module is not None:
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
        parent = layer
        for attribute in path[:-1]:
            parent = getattr(parent, attribute)
        setattr(parent, path[-1], replacement)

    def apply_lora(self, lora_rank: int) -> None:
        """Wrap the modifiable projections with zero-initialized LoRA adapters.

        Scale is 1.0: the abliteration math writes the full effective delta
        into the factors (the Torch runtime uses ``lora_alpha == rank``).
        """
        self._lora_rank = lora_rank
        for layer in self.get_layers():
            for path in COMPONENT_PATHS.values():
                module = self._layer_module(layer, path)
                if module is None or isinstance(module, LoRALinear):
                    continue
                self._replace_module(
                    layer,
                    path,
                    LoRALinear.from_base(module, r=lora_rank, scale=1.0, dropout=0.0),
                )

    def set_lora_factors(
        self,
        layer_index: int,
        component: str,
        module_index: int,
        lora_a: Any,
        lora_b: Any,
    ) -> None:
        """Write low-rank factors directly into an adapter.

        ``lora_a`` has shape ``(in_features, rank)`` and ``lora_b`` has shape
        ``(rank, out_features)`` — the MLX orientation; the effective weight
        delta is ``lora_a @ lora_b`` on the transposed weight. Factors are cast
        to the base weight dtype.
        """
        module = self.get_layer_modules(layer_index)[component][module_index]
        if not isinstance(module, LoRALinear):
            raise TypeError("Call apply_lora() before writing factors.")
        dtype = module.linear.weight.dtype
        a = mx.array(np.asarray(lora_a, dtype=np.float32)).astype(dtype)
        b = mx.array(np.asarray(lora_b, dtype=np.float32)).astype(dtype)
        module.lora_a = a
        module.lora_b = b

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
        if self._lora_rank is None:
            raise RuntimeError("Call apply_lora() before writing corrections.")

        module = self.get_layer_modules(layer_index)[component][module_index]
        if not isinstance(module, LoRALinear):
            raise TypeError("Call apply_lora() before writing corrections.")

        # Extract the base weight as a float32 Torch tensor and compute the
        # factors with the exact same math the Torch runtime uses.
        base_weight = torch.from_numpy(
            np.array(module.linear.weight.astype(mx.float32))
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

        self.set_lora_factors(
            layer_index,
            component,
            module_index,
            lora_a.T.contiguous().numpy(),
            lora_b.T.contiguous().numpy(),
        )

    def reset_model(self) -> bool:
        """Reload the checkpoint, discarding all adapter state."""
        loaded = load(self.checkpoint, revision=self.revision)
        self.model, self.tokenizer = loaded[0], loaded[1]
        self._lora_rank = None
        return False

    def _fuse_lora(self) -> None:
        for layer in self.get_layers():
            for path in COMPONENT_PATHS.values():
                module = self._layer_module(layer, path)
                if isinstance(module, LoRALinear):
                    self._replace_module(layer, path, module.fuse())

    def save_adapter(self, directory: str) -> None:
        """Save the adapter in the format ``mlx_lm.tuner.utils.load_adapters`` expects."""
        if self._lora_rank is None:
            raise RuntimeError("Call apply_lora() before saving an adapter.")
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        inner = self._inner_model()
        config = {
            "num_layers": len(inner.layers),
            "fine_tune_type": "lora",
            "lora_parameters": {
                "rank": self._lora_rank,
                "scale": 1.0,
                "dropout": 0.0,
                # Keys are module names relative to a decoder layer.
                "keys": [".".join(path) for path in COMPONENT_PATHS.values()],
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
