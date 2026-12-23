# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX runtime tests: explicit loading, batched generation, prefill parity.

Skipped automatically when mlx/mlx-lm are not installed (e.g. non-Apple CI).
The reference values come from the Torch stack loaded from the same tiny
checkpoint, so the tests verify framework parity rather than absolute outputs.
"""

import json
from pathlib import Path
from typing import cast

import pytest
import torch

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)

from mlx_fixtures import PROMPTS, build_tiny_qwen2, make_tokenizer, torch_reference
from mlx_lm.generate import batch_generate
from mlx_lm.models import qwen3_5
from mlx_lm.utils import save_model

from heretic.runtimes.mlx import MlxModel


@pytest.fixture(scope="module")
def fixture(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Tiny Qwen2 checkpoint: (torch format, MLX format)."""
    return build_tiny_qwen2(tmp_path_factory)


@pytest.fixture(scope="module")
def mlx_model(fixture: tuple[Path, Path]) -> MlxModel:
    return MlxModel(
        str(fixture[1]),
        batch_size=1,
        max_response_length=5,
        response_prefix="OK ",
    )


def test_loads_explicit_checkpoint_and_reports_errors() -> None:
    with pytest.raises(RuntimeError, match="no-such-checkpoint"):
        MlxModel("/nonexistent/no-such-checkpoint")


def test_batched_generation_matches_single(mlx_model: MlxModel) -> None:
    batched = mlx_model.get_responses(PROMPTS)
    single = [mlx_model.get_responses([prompt])[0] for prompt in PROMPTS]

    assert len(batched) == len(PROMPTS)
    assert batched == single
    assert any(response.strip() for response in batched)


@pytest.mark.parametrize("size", [1, 3, 8, 9])
def test_generation_tokens_match_scheduler(mlx_model: MlxModel, size: int) -> None:
    prompts = (PROMPTS * 3)[:size]
    ids = mlx_model._build_prompt_ids(prompts)
    expected = batch_generate(
        mlx_model.model,
        mlx_model.tokenizer,
        ids,
        max_tokens=mlx_model.max_response_length,
        return_token_ids=True,
    )
    assert mlx_model._generate_token_ids(ids) == expected.token_ids


@pytest.mark.parametrize("length", [1, 2049, 2050])
def test_generation_prefill_boundaries(mlx_model: MlxModel, length: int) -> None:
    ids = [[2] * length, [3, 4, 5]]
    expected = batch_generate(
        mlx_model.model,
        mlx_model.tokenizer,
        ids,
        max_tokens=mlx_model.max_response_length,
        return_token_ids=True,
    )
    assert mlx_model._generate_token_ids(ids) == expected.token_ids


def test_generation_preserves_order_after_early_stop(mlx_model: MlxModel) -> None:
    # Vary the final token so only some rows stop on the first step.
    ids = [row + [i] for i, row in enumerate(mlx_model._build_prompt_ids(PROMPTS), 2)]
    original = mlx_model.tokenizer.eos_token_ids
    try:
        mlx_model.tokenizer._eos_token_ids = set()
        first = mlx_model._generate_token_ids(ids)
        mlx_model.tokenizer._eos_token_ids = {first[1][0]}
        expected = batch_generate(
            mlx_model.model,
            mlx_model.tokenizer,
            ids,
            max_tokens=mlx_model.max_response_length,
            return_token_ids=True,
        )
        actual = mlx_model._generate_token_ids(ids)
    finally:
        mlx_model.tokenizer._eos_token_ids = original
    assert actual[1] == [] and any(actual)
    assert actual == expected.token_ids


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


@pytest.mark.parametrize("tied", [True, False])
def test_hybrid_text_prefill_matches_native_decoder(tmp_path: Path, tied: bool) -> None:
    # Cross a prefill boundary with alternating GatedDeltaNet/full attention.
    # The outer Qwen3.5 wrapper owns neither the tying flag nor the head.
    config = {
        "model_type": "qwen3_5",
        "text_config": {
            "vocab_size": 512,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 6,
            "full_attention_interval": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "tie_word_embeddings": tied,
        },
    }
    mx.random.seed(12345)
    save_model(tmp_path, qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config)))
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    make_tokenizer().save_pretrained(tmp_path)

    model = MlxModel(str(tmp_path), batch_size=2, max_response_length=3)
    # Native reference with the same padding, including a partial final batch.
    base = model.model.model
    head = base.embed_tokens.as_linear if tied else model.model.language_model.lm_head
    reference = []
    for batch in (PROMPTS[:2], PROMPTS[2:]):
        ids, rows, last = model._prefill_inputs(batch)
        hidden = base(ids)[rows, last]
        reference.append(torch.tensor(head(hidden).tolist()))

    native = batch_generate(
        model.model,
        model.tokenizer,
        model._build_prompt_ids(PROMPTS),
        max_tokens=3,
        return_token_ids=True,
    )
    assert native.token_ids is not None
    assert model.get_responses(PROMPTS) == [
        model._hf_tokenizer.decode(ids) for ids in native.token_ids
    ]
    assert torch.equal(model.get_logits_batched(PROMPTS), torch.cat(reference))
    logits = model.get_logits(PROMPTS)
    residuals = model.get_residuals(PROMPTS)
    io = model.get_module_io(PROMPTS)
    assert torch.equal(
        model.get_residuals_batched(PROMPTS),
        torch.cat([model.get_residuals(PROMPTS[:2]), model.get_residuals(PROMPTS[2:])]),
    )
    for row, tokens in enumerate(model._build_prompt_ids(PROMPTS)):
        inputs = mx.array([tokens])
        expected = model.model(inputs)[0, -1]
        torch.testing.assert_close(
            logits[row], torch.tensor(expected.tolist()), atol=1e-4, rtol=1e-4
        )
        final = model.model.model(inputs)[0, -1]
        torch.testing.assert_close(
            residuals[row, -1], torch.tensor(final.tolist()), atol=1e-4, rtol=1e-4
        )
        embedding = model.model.model.embed_tokens(inputs)[0, -1]
        # Both captured projections contribute to the first residual update.
        update = io[0]["attn.o_proj"][0][1][row] + io[0]["mlp.down_proj"][0][1][row]
        torch.testing.assert_close(
            residuals[row, 1],
            torch.tensor(embedding.tolist()) + update,
            atol=1e-4,
            rtol=1e-4,
        )
