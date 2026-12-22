# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 6: runtime config, MLX preflight/plugin checks, and reproduce manifest compatibility.

These tests do not require mlx or Metal GPU and run on every CI platform.
"""

import importlib
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import optuna
import pytest
import torch
from pydantic import ValidationError

from heretic.config import (
    InitOnlySettings,
    ModifierConfig,
    QuantizationMethod,
    RuntimeKind,
    ScorerConfig,
    Settings,
)
from heretic.reproduce import (
    MismatchSeverity,
    check_environment,
    format_version_information,
    get_package_mismatch_severity,
)
from heretic.runtimes import validate_mlx_plugins, validate_mlx_preflight
from heretic.scorer import Context, Score, Scorer
from heretic.system import (
    get_heretic_version_info,
    get_requirements_dict,
)
from heretic.utils import generate_reproduce_json, generate_reproduce_readme


class _UnsupportedCustomScorer(Scorer):
    @property
    def score_name(self) -> str:
        return "Custom"

    def get_score(self, ctx: Context) -> Score:
        return Score(value=0.0, rich_display="0", md_display="0")


class _OptInMlxCustomScorer(Scorer):
    supported_runtimes = ("torch", "mlx")

    @property
    def score_name(self) -> str:
        return "CustomMLX"

    def get_score(self, ctx: Context) -> Score:
        return Score(value=0.0, rich_display="0", md_display="0")


def _make_trial() -> optuna.trial.FrozenTrial:
    return optuna.trial.create_trial(
        values=[0.0],
        user_attrs={
            "index": 1,
            "parameters": {"start_layer_index": 0, "end_layer_index": 1},
            "scores": [
                {
                    "name": "KL divergence",
                    "score": {
                        "value": 0.01,
                        "rich_display": "0.0100",
                        "md_display": "0.0100",
                    },
                    "baseline": {
                        "value": 0.0,
                        "rich_display": "0.0000",
                        "md_display": "0.0000",
                    },
                }
            ],
        },
    )


@pytest.mark.parametrize(
    ("args", "model", "runtime"),
    [
        (["--runtime", "torch"], "configured", RuntimeKind.TORCH),
        (["local", "--runtime", "torch"], "local", RuntimeKind.TORCH),
        (["--runtime", "mlx", "local"], "local", RuntimeKind.MLX),
        (["--model", "named", "--runtime", "mlx"], "named", RuntimeKind.MLX),
    ],
)
def test_cli_runtime_override_keeps_the_requested_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    model: str,
    runtime: RuntimeKind,
) -> None:
    config = tmp_path / "config.toml"
    config.write_text('model = "configured"\nruntime = "torch"\n')
    monkeypatch.setenv("HERETIC_CONFIG_FILE", str(config))
    monkeypatch.delenv("HERETIC_MODEL", raising=False)
    monkeypatch.setenv("HERETIC_RUNTIME", "mlx")
    monkeypatch.setattr(sys, "argv", ["heretic", *args])
    settings = Settings()
    assert settings.model == model
    assert settings.runtime == runtime


def test_runtime_rejects_auto() -> None:
    with pytest.raises(ValidationError):
        InitOnlySettings(model="dummy", runtime="auto")  # type: ignore[arg-type]


def test_mlx_preflight_rejects_non_apple_silicon() -> None:
    settings = InitOnlySettings(model="dummy", runtime=RuntimeKind.MLX)

    with (
        patch("heretic.runtimes.sys.platform", "linux"),
        patch("heretic.runtimes.platform.machine", return_value="x86_64"),
        pytest.raises(RuntimeError, match="Apple Silicon"),
    ):
        validate_mlx_preflight(settings)

    with (
        patch("heretic.runtimes.sys.platform", "darwin"),
        patch("heretic.runtimes.platform.machine", return_value="x86_64"),
        pytest.raises(RuntimeError, match="Apple Silicon"),
    ):
        validate_mlx_preflight(settings)


def test_mlx_preflight_rejects_bnb_quantization_and_benchmark_action() -> None:
    with (
        patch("heretic.runtimes.sys.platform", "darwin"),
        patch("heretic.runtimes.platform.machine", return_value="arm64"),
    ):
        bnb_settings = InitOnlySettings(
            model="dummy",
            runtime=RuntimeKind.MLX,
            quantization=QuantizationMethod.BNB_4BIT,
        )
        with pytest.raises(ValueError, match="bnb_4bit"):
            validate_mlx_preflight(bnb_settings)

        bench_settings = InitOnlySettings(
            model="dummy",
            runtime=RuntimeKind.MLX,
            model_action="benchmark",
        )
        with pytest.raises(TypeError, match="benchmark"):
            validate_mlx_preflight(bench_settings)


def test_mlx_preflight_plugin_compatibility_checks() -> None:
    # All built-in MLX scorers and modifiers pass.
    valid_settings = InitOnlySettings(
        model="dummy",
        runtime=RuntimeKind.MLX,
        scorers=[
            ScorerConfig(
                plugin="heretic.scorers.kl_divergence.KLDivergence",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.response_length.ResponseLength",
                optimization="none",
            ),
            ScorerConfig(
                plugin="heretic.scorers.bert_classifier.BERTClassifier",
                optimization="none",
            ),
        ],
        modifiers=[ModifierConfig(plugin="heretic.modifiers.ara.ARA")],
    )
    validate_mlx_plugins(valid_settings)

    ablit_settings = InitOnlySettings(
        model="dummy",
        runtime=RuntimeKind.MLX,
        modifiers=[
            ModifierConfig(plugin="heretic.modifiers.abliteration.Abliteration")
        ],
    )
    validate_mlx_plugins(ablit_settings)

    # BenchmarkScore is explicitly rejected by name before loading weights.
    bench_scorer = InitOnlySettings(
        model="dummy",
        runtime=RuntimeKind.MLX,
        scorers=[
            ScorerConfig(
                plugin="heretic.scorers.benchmark_score.BenchmarkScore",
                optimization="maximize",
            )
        ],
    )
    with pytest.raises(TypeError, match="BenchmarkScore"):
        validate_mlx_plugins(bench_scorer)

    # Third-party plugin without MLX opt-in is rejected by name.
    custom_unsupported = InitOnlySettings(
        model="dummy",
        runtime=RuntimeKind.MLX,
        scorers=[
            ScorerConfig(
                plugin=f"{__name__}._UnsupportedCustomScorer",
                optimization="minimize",
            )
        ],
    )
    with pytest.raises(TypeError, match="_UnsupportedCustomScorer"):
        validate_mlx_plugins(custom_unsupported)

    # Third-party plugin that explicitly opts in passes.
    custom_supported = InitOnlySettings(
        model="dummy",
        runtime=RuntimeKind.MLX,
        scorers=[
            ScorerConfig(
                plugin=f"{__name__}._OptInMlxCustomScorer",
                optimization="minimize",
            )
        ],
    )
    validate_mlx_plugins(custom_supported)


def test_mlx_preflight_checks_missing_deps_and_metal_availability() -> None:
    settings = InitOnlySettings(model="dummy", runtime=RuntimeKind.MLX)
    real_import = importlib.import_module

    def missing_mlx(name: str, package: str | None = None) -> Any:
        if name in {"mlx.core", "mlx_lm"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, package)

    with (
        patch("heretic.runtimes.sys.platform", "darwin"),
        patch("heretic.runtimes.platform.machine", return_value="arm64"),
        patch("heretic.runtimes.importlib.import_module", side_effect=missing_mlx),
        pytest.raises(RuntimeError, match="mlx, mlx-lm"),
    ):
        validate_mlx_preflight(settings)

    fake_mx = types.SimpleNamespace(
        metal=types.SimpleNamespace(is_available=lambda: False),
        device_info=dict,
    )
    fake_mlx_lm = types.SimpleNamespace()

    def import_no_metal(name: str, package: str | None = None) -> Any:
        if name == "mlx.core":
            return fake_mx
        if name == "mlx_lm":
            return fake_mlx_lm
        return real_import(name, package)

    with (
        patch("heretic.runtimes.sys.platform", "darwin"),
        patch("heretic.runtimes.platform.machine", return_value="arm64"),
        patch("heretic.runtimes.importlib.import_module", side_effect=import_no_metal),
        pytest.raises(RuntimeError, match="Metal GPU"),
    ):
        validate_mlx_preflight(settings)


def test_reproduce_manifest_records_mlx_metadata_and_keeps_old_torch_compatible() -> (
    None
):
    trial = _make_trial()

    # 1. MLX manifest records runtime, versions, revision, quantization, conversion.
    mlx_settings = InitOnlySettings(
        model="mlx-community/example-4bit",
        model_commit="abc1234deadbeef",
        runtime=RuntimeKind.MLX,
    )
    checkpoint_meta = {
        "revision": "abc1234deadbeef",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "dtype": "bfloat16",
        "conversion": {"tool": "mlx_lm.convert"},
    }
    with patch(
        "heretic.runtimes.get_mlx_package_versions",
        return_value={"mlx": "0.32.5", "mlx-lm": "0.32.2", "mlx-metal": "0.32.5"},
    ):
        raw = generate_reproduce_json(
            mlx_settings,
            trial,
            timestamp="2026-12-22T12:00:00",
            uploaded_model_hashes={"model.safetensors": "00" * 32},
            include_system_information=False,
            checkpoint_metadata=checkpoint_meta,
        )
        readme = generate_reproduce_readme(
            mlx_settings,
            dataset_specifications=[],
            checkpoint_filename="study.jsonl",
            trial=trial,
            include_system_information=False,
            checkpoint_metadata=checkpoint_meta,
        )

    manifest = json.loads(raw)
    assert manifest["version"] == "4"
    assert manifest["environment"]["runtime"] == "mlx"
    assert manifest["environment"]["mlx_version"] == "0.32.5"
    assert manifest["environment"]["mlx_lm_version"] == "0.32.2"
    assert manifest["settings"]["runtime"] == "mlx"
    assert manifest["checkpoint"] == checkpoint_meta
    assert "**Runtime:** `mlx`" in readme
    assert "**MLX:** 0.32.5" in readme
    assert "**Quantization:**" in readme

    # 2. Torch manifest excludes MLX keys even when mlx is installed locally.
    torch_settings = InitOnlySettings(
        model="Qwen/Qwen3-4B",
        model_commit="feedface",
        runtime=RuntimeKind.TORCH,
    )
    torch_manifest = json.loads(
        generate_reproduce_json(
            torch_settings,
            trial,
            timestamp="2026-12-22T12:00:00",
            uploaded_model_hashes={},
            include_system_information=False,
        )
    )
    assert torch_manifest["environment"]["runtime"] == "torch"
    assert "mlx_version" not in torch_manifest["environment"]
    assert {"mlx", "mlx-metal", "mlx-lm"}.isdisjoint(
        torch_manifest["environment"]["requirements"]
    )
    restored_mlx = Settings.model_validate_init_only(
        manifest["settings"], torch_settings
    )
    assert restored_mlx.runtime == RuntimeKind.MLX

    # 3. Legacy Torch v4 manifest (no `runtime`, no `checkpoint`) stays 100% compatible.
    legacy_torch_manifest = {
        "version": "4",
        "timestamp": "2026-01-01T00:00:00",
        "environment": {
            "heretic": asdict(get_heretic_version_info()),
            "pytorch_version": torch.__version__,
            "requirements": get_requirements_dict(include_mlx=False),
        },
        "settings": {
            "model": "Qwen/Qwen3-4B",
            "n_trials": 5,
        },
        "parameters": trial.user_attrs["parameters"],
        "scores": trial.user_attrs["scores"],
        "hashes": {},
    }
    # Use a deterministic version string so local-dev random suffix doesn't trigger a mismatch.
    fixed_ver = format_version_information(
        {"version": "2.2.0", "metadata": {"type": "pypi"}}
    )
    with patch("heretic.reproduce.format_version_information", return_value=fixed_ver):
        current = InitOnlySettings(model="dummy", ignore_mismatches=False)
        assert check_environment(current, legacy_torch_manifest) is True

    with patch.object(sys, "argv", ["heretic"]):
        restored = Settings.model_validate_init_only(
            legacy_torch_manifest["settings"],
            mlx_settings,
        )
    assert restored.runtime == RuntimeKind.TORCH

    # 4. MLX package version mismatch severity and detection.
    assert get_package_mismatch_severity("mlx") == MismatchSeverity.HIGH
    assert get_package_mismatch_severity("mlx-lm") == MismatchSeverity.HIGH
    assert get_package_mismatch_severity("mlx-metal") == MismatchSeverity.MEDIUM

    mlx_repro_manifest = {
        "version": "4",
        "timestamp": "2026-12-22T12:00:00",
        "environment": {
            "runtime": "mlx",
            "heretic": asdict(get_heretic_version_info()),
            "pytorch_version": torch.__version__,
            "mlx_version": "0.99.0",
            "mlx_lm_version": "0.99.0",
            "requirements": get_requirements_dict(include_mlx=False),
        },
        "settings": {"model": "mlx-community/example-4bit", "runtime": "mlx"},
        "parameters": trial.user_attrs["parameters"],
        "scores": trial.user_attrs["scores"],
        "hashes": {},
    }
    with (
        patch("heretic.reproduce.format_version_information", return_value=fixed_ver),
        patch(
            "heretic.runtimes.get_mlx_package_versions",
            return_value={"mlx": "0.32.5", "mlx-lm": "0.32.2"},
        ),
    ):
        # ignore_mismatches=False causes check_environment to return False on mismatch.
        strict = InitOnlySettings(model="dummy", ignore_mismatches=False)
        assert check_environment(strict, mlx_repro_manifest) is False
