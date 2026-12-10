# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX runtime tests: explicit loading, batched generation, prefill parity.

Skipped automatically when mlx/mlx-lm are not installed (e.g. non-Apple CI).
The reference values come from the Torch stack loaded from the same tiny
checkpoint, so the tests verify framework parity rather than absolute outputs.
"""

from pathlib import Path
from typing import Any, cast

import pytest
import torch

pytest.importorskip("mlx")
pytest.importorskip("mlx_lm")

from mlx_lm.convert import convert
from mlx_lm.generate import batch_generate
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Qwen2Config,
    set_seed,
)

from heretic.runtimes.mlx import MlxModel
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


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Tiny Qwen2 checkpoint: (torch format, MLX format)."""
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

    converted = tmp_path_factory.mktemp("tiny-qwen2-mlx") / "mlx"
    convert(str(source), str(converted), dtype="float32")
    return source, converted


@pytest.fixture(scope="module")
def mlx_model(fixture: tuple[Path, Path]) -> MlxModel:
    return MlxModel(
        str(fixture[1]),
        batch_size=1,
        max_response_length=5,
        response_prefix="OK ",
    )


def torch_reference(checkpoint: Path):
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    return model, tokenizer


def test_loads_explicit_checkpoint_and_reports_errors() -> None:
    with pytest.raises(RuntimeError, match="no-such-checkpoint"):
        MlxModel("/nonexistent/no-such-checkpoint")


def test_batched_generation_matches_single(mlx_model: MlxModel) -> None:
    batched = mlx_model.get_responses(PROMPTS)
    single = [mlx_model.get_responses([prompt])[0] for prompt in PROMPTS]

    assert len(batched) == len(PROMPTS)
    assert batched == single
    assert any(response.strip() for response in batched)


def test_generation_respects_stop_tokens(mlx_model: MlxModel) -> None:
    prompt_ids = mlx_model._build_prompt_ids([PROMPTS[0]])
    result = batch_generate(
        mlx_model.model,
        mlx_model.tokenizer,
        prompt_ids,
        max_tokens=1,
        return_token_ids=True,
    )
    first = cast(list[list[int]], result.token_ids)[0][0]

    original = set(mlx_model.tokenizer.eos_token_ids)
    mlx_model.tokenizer._eos_token_ids = {first}
    try:
        responses = mlx_model.get_responses([PROMPTS[0]])
    finally:
        mlx_model.tokenizer._eos_token_ids = original

    # The stop token itself is not part of the response.
    assert responses == [""]


def test_response_prefix_is_part_of_the_prompt(
    fixture: tuple[Path, Path], mlx_model: MlxModel
) -> None:
    with_prefix = mlx_model._build_prompt_ids([PROMPTS[0]])[0]

    without = MlxModel(str(fixture[1]), batch_size=1, response_prefix=None)
    without_prefix = without._build_prompt_ids([PROMPTS[0]])[0]

    assert cast(str, mlx_model._hf_tokenizer.decode(with_prefix)).endswith("OK ")
    assert not cast(str, without._hf_tokenizer.decode(without_prefix)).endswith("OK ")
    assert len(with_prefix) >= len(without_prefix)


def test_logits_match_torch_reference(
    fixture: tuple[Path, Path], mlx_model: MlxModel
) -> None:
    model, _ = torch_reference(fixture[0])
    prompt_ids = mlx_model._build_prompt_ids(PROMPTS)

    ours = mlx_model.get_logits(PROMPTS)
    assert ours.dtype == torch.float32
    assert ours.shape == (len(PROMPTS), model.config.vocab_size)

    with torch.no_grad():
        for row, ids in enumerate(prompt_ids):
            logits = model(input_ids=torch.tensor([ids])).logits[:, -1]
            diff = (ours[row : row + 1] - logits).abs().max().item()
            assert diff < 5e-3, f"row {row}: max|d| {diff}"
            assert int(ours[row].argmax()) == int(logits[0].argmax())


def test_residuals_match_torch_reference(
    fixture: tuple[Path, Path], mlx_model: MlxModel
) -> None:
    model, _ = torch_reference(fixture[0])
    prompt_ids = mlx_model._build_prompt_ids(PROMPTS)

    ours = mlx_model.get_residuals(PROMPTS)
    n_layers = len(model.model.layers)
    assert ours.dtype == torch.float32
    assert ours.shape == (len(PROMPTS), n_layers + 1, model.config.hidden_size)

    with torch.no_grad():
        captured: list[torch.Tensor] = []
        handles = [
            layer.register_forward_hook(
                lambda _mod, _inp, out: captured.append(
                    (out[0] if isinstance(out, tuple) else out).detach()
                )
            )
            for layer in model.model.layers
        ]
        try:
            for row, ids in enumerate(prompt_ids):
                captured.clear()
                ids_t = torch.tensor([ids])
                embed = model.model.embed_tokens(ids_t).detach()
                model(input_ids=ids_t)
                # transformers 5.x semantics: last entry is the final-normed output.
                reference = (
                    [embed[:, -1, :]]
                    + [h[:, -1, :] for h in captured[:-1]]
                    + [model.model.norm(captured[-1])[:, -1, :]]
                )
                reference = torch.stack(reference, dim=0).squeeze(1)
                diff = (ours[row] - reference).abs().max().item()
                assert diff < 2e-3, f"row {row}: max|d| {diff}"
        finally:
            for handle in handles:
                handle.remove()


def test_residuals_are_padding_independent(mlx_model: MlxModel) -> None:
    batched = mlx_model.get_residuals(PROMPTS)
    single = torch.cat([mlx_model.get_residuals([prompt]) for prompt in PROMPTS], dim=0)

    diff = (batched - single).abs().max().item()
    assert diff < 1e-3, f"max|d| {diff}"

    # Winsorization path must be finite and shape-preserving.
    winsorized = mlx_model.get_residuals(PROMPTS, winsorization_quantile=0.9)
    assert winsorized.shape == batched.shape
    assert torch.isfinite(winsorized).all()
