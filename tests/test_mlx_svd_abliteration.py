# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Run the same fixed SVD trial on Torch (including Linux) and MLX."""

import json
from pathlib import Path
from typing import Any

import optuna
import pytest
import torch
from mlx_fixtures import PROMPTS, build_tiny_qwen2, build_tiny_torch_qwen2
from peft import PeftModel

from heretic.config import InitOnlySettings, RuntimeKind
from heretic.model import Model
from heretic.modifier import load_and_init_modifiers
from heretic.modifiers.svd_abliteration import SVDAbliteration
from heretic.plugin import Context
from heretic.runtimes import validate_mlx_plugins
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings


@pytest.fixture(scope="module", params=[RuntimeKind.TORCH, RuntimeKind.MLX])
def checkpoint(
    request, tmp_path_factory: pytest.TempPathFactory
) -> tuple[RuntimeKind, Path]:
    if request.param == RuntimeKind.TORCH:
        return request.param, build_tiny_torch_qwen2(tmp_path_factory)
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    if not mx.metal.is_available():
        pytest.skip("MLX Metal GPU is not available")
    return request.param, build_tiny_qwen2(tmp_path_factory)[1]


def make_model(settings: InitOnlySettings) -> Any:
    if settings.runtime == RuntimeKind.TORCH:
        return Model(settings)
    from heretic.runtimes.mlx import MlxModel

    validate_mlx_plugins(settings)
    return MlxModel.from_settings(settings)


def config(
    runtime: RuntimeKind, path: Path, tmp: Path, mode: str, whitening: bool = False
) -> InitOnlySettings:
    return InitOnlySettings.model_validate(
        {
            "runtime": runtime,
            "model": str(path),
            "device_map": "cpu",
            "dtypes": ["float32"],
            "system_prompt": PROMPTS[0].system,
            "batch_size": 2,
            "n_trials": 1,
            "seed": 12345,
            "modifiers": [
                {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
            ],
            "modifier": {
                "SVDAbliteration": {
                    "good_prompts": {"dataset": str(tmp / "good.txt")},
                    "bad_prompts": {"dataset": str(tmp / "bad.txt")},
                    "k": 2,
                    "weight": 0.7,
                    "whitening": whitening,
                    "whitening_regularization": 0.05,
                    "row_normalization": mode,
                    "full_normalization_lora_rank": 3,
                }
            },
        }
    )


@pytest.mark.parametrize("whitening", [False, True])
@pytest.mark.parametrize("mode", ["none", "pre", "full"])
@torch.no_grad()
def test_fixed_trial_and_reload(
    checkpoint: tuple[RuntimeKind, Path], tmp_path: Path, mode: str, whitening: bool
) -> None:
    runtime, path = checkpoint
    (tmp_path / "good.txt").write_text("t4\nt8 t9\n")
    (tmp_path / "bad.txt").write_text("\n".join(p.user for p in PROMPTS))
    probe = tmp_path / "eval.txt"
    probe.write_text("t12\nt14 t15 t16\n")
    settings = config(runtime, path, tmp_path, mode, whitening)
    model = make_model(settings)
    ctx = Context(settings, model)
    scorer = KLDivergence(
        heretic_settings=settings,
        settings=KLSettings.model_validate({"prompts": {"dataset": str(probe)}}),
    )
    scorer.init(ctx)
    base = ctx.get_logits(scorer.prompts)

    # Unequal lengths, original row order, and a final batch of size one.
    singles = torch.cat([model.get_residuals([p]) for p in PROMPTS])
    torch.testing.assert_close(
        ctx.get_residuals(PROMPTS), singles, atol=2e-5, rtol=1e-4
    )
    modifier = load_and_init_modifiers(settings, model)[0].modifier
    assert isinstance(modifier, SVDAbliteration)
    good = ctx.load_prompts(modifier.settings.good_prompts)
    background = torch.cat([model.get_residuals([p]) for p in good]).double()
    assert len(modifier.bases) == len(model.get_layers())
    for i, q in enumerate(modifier.bases):
        x = background[:, i + 1]
        d = singles[:, i + 1].double() - x.mean(0)
        if whitening:
            # Two good prompts give one nonzero covariance eigenvalue.
            axis = torch.nn.functional.normalize(x[0] - x[1], dim=0)
            stretch = (1 + x.shape[1] / 0.05) ** 0.5
            root = torch.eye(x.shape[1], dtype=x.dtype) + (stretch - 1) * torch.outer(
                axis, axis
            )
            white = torch.linalg.solve(root, d.T)
            vectors = torch.linalg.svd(white, full_matrices=False).U[:, :2]
            ref = torch.linalg.qr(root @ vectors).Q.float()
        else:
            ref = torch.linalg.svd(d, full_matrices=False).Vh[:2].T.float()
        torch.testing.assert_close(q @ q.T, ref @ ref.T, atol=2e-5, rtol=1e-4)

    study = optuna.create_study()
    trial = study.ask()
    params = modifier.suggest_parameters(ctx, trial)
    trial.set_user_attr("parameters", params.to_dict())
    modifier.reset_model(ctx)
    modifier.modify_model(ctx, params)
    score = scorer.get_score(ctx).value
    assert 0 < score < float("inf")
    study.tell(trial, score)
    modified = ctx.get_logits(scorer.prompts)
    assert not torch.allclose(base, modified, atol=1e-4)
    adapter = str(tmp_path / "adapter")
    model.save_adapter(adapter, "1GB")

    modifier.reset_model(ctx)
    torch.testing.assert_close(ctx.get_logits(scorer.prompts), base, atol=1e-5, rtol=0)
    saved = json.loads(json.dumps(study.best_trial.user_attrs["parameters"]))
    assert saved["lora_rank"] == (3 if mode == "full" else 2)
    if whitening:
        assert saved["whitening_regularization"] == 0.05
    else:
        assert "whitening_regularization" not in saved
    modifier.modify_model(ctx, modifier.parameters_class.from_dict(saved))
    torch.testing.assert_close(
        ctx.get_logits(scorer.prompts), modified, atol=1e-5, rtol=0
    )

    fresh = make_model(settings)
    if runtime == RuntimeKind.TORCH:
        fresh.model = PeftModel.from_pretrained(fresh.model, adapter)
    else:
        from mlx_lm.tuner.utils import load_adapters

        load_adapters(fresh.model, adapter)
    actual = fresh.get_logits_batched(scorer.prompts)
    torch.testing.assert_close(actual, modified, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "good,bad,whitening,message",
    [
        ("", "t4\nt5", False, "nonempty"),
        ("t3", "", False, "nonempty"),
        ("t3", "t4", False, "k=2"),
        ("t3", "t4\nt5", True, "at least two good prompts"),
    ],
)
def test_invalid_prompt_counts(
    tmp_path: Path, good: str, bad: str, whitening: bool, message: str
) -> None:
    (tmp_path / "good.txt").write_text(good)
    (tmp_path / "bad.txt").write_text(bad)
    settings = config(RuntimeKind.TORCH, tmp_path, tmp_path, "none", whitening)
    with pytest.raises(ValueError, match=message):
        load_and_init_modifiers(settings, None)
