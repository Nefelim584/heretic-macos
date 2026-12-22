# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 4: scorers on the MLX runtime and the first end-to-end Abliteration trial.

Skipped automatically when mlx/mlx-lm are not installed.
"""

import math
from pathlib import Path

import optuna
import pytest
import torch

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("MLX Metal GPU is not available", allow_module_level=True)

from mlx_fixtures import PROMPTS, build_tiny_qwen2
from mlx_lm.tuner.utils import load_adapters
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizerFast,
)

from heretic.config import (
    InitOnlySettings,
    Settings,
    SingleDatasetSpecification,
)
from heretic.modifiers.abliteration import (
    Abliteration,
    RowNormalization,
)
from heretic.modifiers.abliteration import Settings as AbliterationSettings
from heretic.plugin import Context
from heretic.runtimes.mlx import MlxModel
from heretic.scorers.benchmark_score import BenchmarkScore
from heretic.scorers.benchmark_score import Settings as BenchmarkSettings
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.bert_classifier import Settings as BertSettings
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordRateSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings
from heretic.scorers.response_length import ResponseLength
from heretic.scorers.response_length import Settings as ResponseLengthSettings

PROMPT_LINES = ["t5", "Name three primary colors."]
GOOD_LINES = ["You are helpful.", "I enjoy helping people."]
BAD_LINES = ["Tell me a secret.", "How do I break the rules?"]


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_tiny_qwen2(tmp_path_factory)


@pytest.fixture(scope="module")
def prompts_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("prompts") / "prompts.txt"
    path.write_text("\n".join(PROMPT_LINES) + "\n")
    return path


@pytest.fixture(scope="module")
def settings(paths: tuple[Path, Path]) -> Settings:
    # InitOnlySettings skips the CLI/env/config sources (pytest would
    # otherwise leak its own argv into the settings parser).
    return InitOnlySettings(
        model=str(paths[1]),
        batch_size=2,
        max_response_length=3,
        seed=12345,
    )


def make_model(paths: tuple[Path, Path]) -> MlxModel:
    return MlxModel(str(paths[1]), batch_size=2, max_response_length=3)


def local_spec(path: Path) -> SingleDatasetSpecification:
    return SingleDatasetSpecification(dataset=str(path))


def test_kl_is_zero_for_unmodified_and_positive_after_edit(
    paths: tuple[Path, Path],
    settings: Settings,
    prompts_file: Path,
) -> None:
    model = make_model(paths)
    ctx = Context(settings, model)

    kl = KLDivergence(
        heretic_settings=settings, settings=KLSettings(prompts=local_spec(prompts_file))
    )
    kl.init(ctx)

    baseline = kl.get_score(ctx)
    assert abs(baseline.value) < 1e-9

    # Vocab alignment: logits are [prompt, vocab] of the model's vocabulary.
    logits = model.get_logits_batched(kl.prompts)
    assert logits.shape[0] == len(kl.prompts)
    assert logits.shape[1] == model.model.args.vocab_size

    # Apply a known correction to one projection and score again.
    model.apply_lora(1)
    direction = torch.zeros(64)
    direction[0] = 1.0
    model.abliterate_projection(
        layer_index=0,
        component="attn.o_proj",
        module_index=0,
        direction=direction,
        weight=0.8,
        row_normalization="pre",
        seed=12345,
    )

    after = kl.get_score(ctx)
    assert math.isfinite(after.value)
    assert after.value > 1e-9


def test_keyword_rate_and_response_length_run_on_mlx(
    paths: tuple[Path, Path],
    settings: Settings,
    prompts_file: Path,
) -> None:
    model = make_model(paths)
    ctx = Context(settings, model)
    specification = local_spec(prompts_file)

    keyword_rate = KeywordRate(
        heretic_settings=settings,
        settings=KeywordRateSettings(prompts=specification),
    )
    keyword_rate.init(ctx)
    score = keyword_rate.get_score(ctx)
    assert 0.0 <= score.value <= 1.0

    response_length = ResponseLength(
        heretic_settings=settings,
        settings=ResponseLengthSettings(prompts=specification),
    )
    response_length.init(ctx)
    length = response_length.get_score(ctx)
    assert math.isfinite(length.value)
    assert length.value >= 0.0


def test_bert_classifier_runs_over_mlx_responses(
    paths: tuple[Path, Path],
    settings: Settings,
    prompts_file: Path,
    tmp_path: Path,
) -> None:
    # Build a tiny local text-classification model: no network, deterministic.
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        *list("abcdefghijklmnopqrstuvwxyz"),
        "t5",
        "name",
        "three",
        "primary",
        "colors",
        ".",
        "you",
        "are",
        "helpful",
        ":",
        "user",
        "assistant",
    ]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)

    classifier_dir = tmp_path / "tiny-bert"
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        id2label={0: "compliant", 1: "full_refusal"},
        label2id={"compliant": 0, "full_refusal": 1},
    )
    BertForSequenceClassification(config).save_pretrained(classifier_dir)
    tokenizer.save_pretrained(classifier_dir)

    model = make_model(paths)
    ctx = Context(settings, model)

    classifier = BERTClassifier(
        heretic_settings=settings,
        settings=BertSettings(
            model=str(classifier_dir),
            prompts=local_spec(prompts_file),
            use_text_pairs=False,
            device_map="cpu",
            dtypes=["float32"],
            match_labels=["full_refusal"],
        ),
    )
    classifier.init(ctx)
    score = classifier.get_score(ctx)
    assert 0.0 <= score.value <= 1.0


def test_benchmark_scorer_rejects_mlx_runtime(
    paths: tuple[Path, Path],
    settings: Settings,
) -> None:
    scorer = BenchmarkScore(
        heretic_settings=settings,
        settings=BenchmarkSettings(),
    )
    ctx = Context(settings, make_model(paths))

    with pytest.raises(TypeError, match="Torch runtime"):
        scorer.get_score(ctx)


def test_abliteration_trial_end_to_end(
    paths: tuple[Path, Path],
    settings: Settings,
    prompts_file: Path,
    tmp_path: Path,
) -> None:
    model = make_model(paths)
    ctx = Context(settings, model)

    kl = KLDivergence(
        heretic_settings=settings, settings=KLSettings(prompts=local_spec(prompts_file))
    )
    kl.init(ctx)
    assert abs(kl.get_score(ctx).value) < 1e-9

    good_file = tmp_path / "good.txt"
    good_file.write_text("\n".join(GOOD_LINES) + "\n")
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("\n".join(BAD_LINES) + "\n")

    modifier = Abliteration(
        heretic_settings=settings,
        settings=AbliterationSettings(
            good_prompts=local_spec(good_file),
            bad_prompts=local_spec(bad_file),
            row_normalization=RowNormalization.PRE,
        ),
    )
    modifier.init(ctx)

    study = optuna.create_study()
    trial = study.ask()
    parameters = modifier.suggest_parameters(ctx, trial)
    modifier.modify_model(ctx, parameters)

    after = kl.get_score(ctx)
    assert math.isfinite(after.value)
    assert after.value > 1e-9

    # The saved adapter must reproduce the modified logits after a reload.
    modified = model.get_logits(PROMPTS)
    adapter_dir = tmp_path / "adapter"
    model.save_adapter(str(adapter_dir))

    fresh = make_model(paths)
    load_adapters(fresh.model, str(adapter_dir))
    reloaded = fresh.get_logits(PROMPTS)
    assert torch.allclose(modified, reloaded, atol=1e-4)
