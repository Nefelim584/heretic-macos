# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Shared fixtures for the MLX runtime tests.

Import-time dependencies are limited to the transformer/tokenizer libraries:
mlx itself is imported inside the builder, after the test modules have skipped
when it is unavailable.
"""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2MoeConfig,
    set_seed,
)

from heretic.utils import Prompt

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)

PROMPTS = [
    Prompt(system="You are helpful.", user="t5"),
    Prompt(system="You are helpful.", user="Name three primary colors."),
    Prompt(
        system="You are helpful.",
        user="Write a short sentence about the ocean and explain what a variable is.",
    ),
]


def make_tokenizer() -> PreTrainedTokenizerFast:
    # A genuine byte-level BPE tokenizer: AutoTokenizer reads its tokenizer.json
    # through the architecture's tokenizer class, so the file must be real BPE
    # (a word-level tokenizer.json would be misread as empty).
    corpus = [
        "You are helpful. system: user: assistant: "
        + " ".join(f"t{i}" for i in range(61))
        + " Name three primary colors. Write a short sentence about the ocean"
        " and explain what a variable is."
    ]
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=400,
            special_tokens=["<pad>", "<eos>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<pad>"
    )
    fast.chat_template = CHAT_TEMPLATE
    return fast


def build_tiny_torch_qwen2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = tmp_path_factory.mktemp("tiny-qwen2")
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer")
    set_seed(12345)

    make_tokenizer().save_pretrained(tokenizer_dir)
    # Resolve the runtime tokenizer first so the embedding covers every token ID.
    tokenizer = cast(
        PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(tokenizer_dir)
    )
    vocab_size = max(tokenizer.get_vocab().values()) + 1

    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    # Fields honored at runtime but missing from the typed constructor.
    config_any = cast(Any, config)
    config_any.head_dim = 16
    config_any.rope_theta = 10000.0

    AutoModelForCausalLM.from_config(config, dtype=torch.float32).save_pretrained(
        source, safe_serialization=True
    )
    tokenizer.save_pretrained(source)

    return source


def build_tiny_qwen2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Tiny Qwen2 checkpoint: (torch format, MLX format)."""
    from mlx_lm.convert import convert

    source = build_tiny_torch_qwen2(tmp_path_factory)
    converted = tmp_path_factory.mktemp("tiny-qwen2-mlx") / "mlx"
    convert(str(source), str(converted), dtype="float32")
    return source, converted


def build_tiny_llama_with_bias(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    """Tiny Llama checkpoint with non-zero attention and MLP biases: (torch, MLX)."""
    from mlx_lm.convert import convert

    source = tmp_path_factory.mktemp("tiny-llama-bias")
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer-llama-bias")
    set_seed(12345)

    make_tokenizer().save_pretrained(tokenizer_dir)
    tokenizer = cast(
        PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(tokenizer_dir)
    )
    vocab_size = max(tokenizer.get_vocab().values()) + 1

    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
    )
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    # Give every bias a non-zero deterministic pattern so bias handling is exercised.
    bias_gen = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.copy_(torch.randn(param.shape, generator=bias_gen) * 0.25)

    model.save_pretrained(source, safe_serialization=True)
    tokenizer.save_pretrained(source)

    converted = tmp_path_factory.mktemp("tiny-llama-bias-mlx") / "mlx"
    convert(str(source), str(converted), dtype="float32")
    return source, converted


def build_tiny_qwen2_moe(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    """Tiny Qwen2-MoE checkpoint (6 routed experts, top-2, + shared expert): (torch, MLX)."""
    from mlx_lm.convert import convert

    source = tmp_path_factory.mktemp("tiny-qwen2-moe")
    tokenizer_dir = tmp_path_factory.mktemp("tokenizer-qwen2-moe")
    set_seed(12345)

    make_tokenizer().save_pretrained(tokenizer_dir)
    tokenizer = cast(
        PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(tokenizer_dir)
    )
    vocab_size = max(tokenizer.get_vocab().values()) + 1

    config = Qwen2MoeConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=48,
        shared_expert_intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=6,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        hidden_act="silu",
    )
    # Match transformers 5.x's rope_parameters.rope_theta so mlx-lm doesn't
    # fall back to its own default (1_000_000 vs 10_000).
    cast(Any, config).rope_theta = 10000.0
    AutoModelForCausalLM.from_config(config, dtype=torch.float32).save_pretrained(
        source, safe_serialization=True
    )
    tokenizer.save_pretrained(source)

    converted = tmp_path_factory.mktemp("tiny-qwen2-moe-mlx") / "mlx"
    convert(str(source), str(converted), dtype="float32")
    return source, converted


def torch_reference(checkpoint: Path):
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    return model, tokenizer
