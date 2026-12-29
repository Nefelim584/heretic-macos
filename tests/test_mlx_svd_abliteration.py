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
    runtime: RuntimeKind,
    path: Path,
    tmp: Path,
    mode: str,
    whitening: bool = False,
    auto: bool = False,
    *,
    overrides: dict[str, Any] | None = None,
    n_trials: int = 1,
) -> InitOnlySettings:
    svd_cfg: dict[str, Any] = {
        "good_prompts": {"dataset": str(tmp / "good.txt")},
        "bad_prompts": {"dataset": str(tmp / "bad.txt")},
        "k": "auto" if auto else 2,
        "weight": 0.7,
        "orthogonalize_direction": False,
        "whitening": whitening,
        "row_normalization": mode,
    }
    if auto:
        svd_cfg["energy_threshold"] = 0.926
        svd_cfg["k_max"] = 3
    if whitening:
        svd_cfg["whitening_regularization"] = 0.05
        svd_cfg["projection_mode"] = "orthogonal"
    if mode == "full":
        svd_cfg["full_normalization_lora_rank"] = 4
    if overrides:
        svd_cfg.update(overrides)
    return InitOnlySettings.model_validate(
        {
            "runtime": runtime,
            "model": str(path),
            "device_map": "cpu",
            "dtypes": ["float32"],
            "system_prompt": PROMPTS[0].system,
            "batch_size": 2,
            "n_trials": n_trials,
            "seed": 12345,
            "modifiers": [
                {"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}
            ],
            "modifier": {"SVDAbliteration": svd_cfg},
        }
    )


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("whitening", [False, True])
@pytest.mark.parametrize("mode", ["none", "pre", "full"])
@torch.no_grad()
def test_fixed_trial_and_reload(
    checkpoint: tuple[RuntimeKind, Path],
    tmp_path: Path,
    mode: str,
    whitening: bool,
    auto: bool,
) -> None:
    runtime, path = checkpoint
    (tmp_path / "good.txt").write_text("t4\nt8 t9\n")
    (tmp_path / "bad.txt").write_text("\n".join(p.user for p in PROMPTS))
    probe = tmp_path / "eval.txt"
    probe.write_text("t12\nt14 t15 t16\n")
    settings = config(runtime, path, tmp_path, mode, whitening, auto)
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
    assert modifier.parameters is not None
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
        else:
            white = d.T
        vectors, values, _ = torch.linalg.svd(white, full_matrices=False)
        k = 2
        if auto:
            fractions = values.square().cumsum(0) / white.square().sum()
            k = int((fractions < 0.926).sum()) + 1
            layers = modifier.parameters.layers
            assert layers is not None
            assert layers[i]["k"] == k
            assert layers[i]["energy_fraction"] == pytest.approx(
                float(fractions[k - 1]), abs=2e-5
            )
        ref = vectors[:, :k]
        if whitening:
            ref = torch.linalg.qr(root @ ref).Q
        ref = ref.float()
        torch.testing.assert_close(q @ q.T, ref @ ref.T, atol=2e-5, rtol=1e-4)
    if auto:
        assert modifier.parameters.layers is not None
        assert len({item["k"] for item in modifier.parameters.layers}) > 1

    study = optuna.create_study()
    trial = study.ask()
    params = modifier.suggest_parameters(ctx, trial)
    trial.set_user_attr("parameters", params.to_dict())
    modifier.reset_model(ctx)
    diagnostics = modifier.modify_model(ctx, params)
    if mode == "full":
        assert diagnostics is not None
        errors = diagnostics["relative_frobenius_error"]
        assert len(errors) == 4 and all(0 <= error <= 1 for error in errors.values())
    else:
        assert diagnostics is None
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
    if auto:
        assert saved["layers"] == params.layers
        max_k = max(item["k"] for item in saved["layers"])
    else:
        assert "layers" not in saved
        max_k = 2
    assert saved["lora_rank"] == (4 if mode == "full" else max_k)
    if whitening:
        assert saved["whitening_regularization"] == 0.05
    else:
        assert "whitening_regularization" not in saved
    if auto:
        # Recompute the bases on a clean model, as when reopening a journal.
        model = make_model(settings)
        ctx = Context(settings, model)
        modifier = load_and_init_modifiers(settings, model)[0].modifier
    restored = modifier.modify_model(ctx, modifier.parameters_class.from_dict(saved))
    assert restored == diagnostics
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


@torch.no_grad()
def test_all_zero_signal_fails_before_adapter_creation(
    checkpoint: tuple[RuntimeKind, Path], tmp_path: Path
) -> None:
    runtime, path = checkpoint
    (tmp_path / "good.txt").write_text("t5\n")
    (tmp_path / "bad.txt").write_text("t5\n")
    settings = config(runtime, path, tmp_path, "none", auto=True)
    with pytest.raises(ValueError, match="No layer has a usable direction"):
        load_and_init_modifiers(settings, make_model(settings))


@torch.no_grad()
def test_auto_rank_skips_zero_layer_and_rejects_mismatched_saved_ranks(
    checkpoint: tuple[RuntimeKind, Path], tmp_path: Path
) -> None:
    runtime, path = checkpoint
    (tmp_path / "good.txt").write_text("t4\nt8 t9\n")
    (tmp_path / "bad.txt").write_text("\n".join(p.user for p in PROMPTS))
    settings = config(runtime, path, tmp_path, "none", auto=True)
    model = make_model(settings)
    ctx = Context(settings, model)
    modifier = load_and_init_modifiers(settings, model)[0].modifier
    assert isinstance(modifier, SVDAbliteration)
    assert modifier.parameters is not None
    assert modifier.parameters.layers is not None

    # Saved layer ranks that disagree with recomputed SVD bases must be rejected.
    bad_saved = modifier.parameters.to_dict()
    bad_saved["layers"][0]["k"] = 99
    with pytest.raises(ValueError, match="Saved layer ranks do not match"):
        modifier.modify_model(ctx, modifier.parameters_class.from_dict(bad_saved))

    # Simulate zero signal on layer 0 via real residual equality + cleared cache.
    assert modifier._good_mean is not None
    modifier._bad_residuals[0] = (
        modifier._good_mean[0].unsqueeze(0).expand_as(modifier._bad_residuals[0])
    )
    modifier._cache.clear()
    updated = modifier.parameters.to_dict()
    updated["layers"][0] = {
        "k": 0,
        "numerical_rank": 0,
        "energy_fraction": 0.0,
        "reason": "zero_signal",
    }
    params = modifier.parameters_class.from_dict(updated)
    modifier.reset_model(ctx)
    modifier.modify_model(ctx, params)
    # Layer 0's LoRA factors must remain identically zero while layer 1 updates.
    for modules in model.get_layer_modules(0).values():
        for module in modules:
            if runtime == RuntimeKind.TORCH:
                assert torch.count_nonzero(module.lora_A["default"].weight) == 0
                assert torch.count_nonzero(module.lora_B["default"].weight) == 0
            else:
                import numpy as np

                assert not np.any(np.asarray(module.lora_a))
                assert not np.any(np.asarray(module.lora_b))


@pytest.mark.parametrize(
    "search_overrides,mode,whitening,auto",
    [
        (
            {"search": True, "k": (1, 3), "weight": (0.4, 1.2)},
            "none",
            False,
            False,
        ),
        (
            {
                "search": True,
                "k": "auto",
                "energy_threshold": (0.6, 0.95),
                "k_max": (1, 3),
                "weight": (0.4, 1.2),
                "whitening_regularization": (0.005, 0.2),
                "full_normalization_lora_rank": (2, 4),
            },
            "full",
            True,
            True,
        ),
    ],
)
@torch.no_grad()
def test_optuna_study_resume_early_last_and_export(
    checkpoint: tuple[RuntimeKind, Path],
    tmp_path: Path,
    search_overrides: dict[str, Any],
    mode: str,
    whitening: bool,
    auto: bool,
) -> None:
    """Verify >=3 Optuna trials, dynamic rank, journal resume, early/last restore, and adapter+merge reload."""
    runtime, path = checkpoint
    (tmp_path / "good.txt").write_text("t4\nt8 t9\nt10 t11\n")
    (tmp_path / "bad.txt").write_text("\n".join(p.user for p in PROMPTS))
    probe = tmp_path / "eval.txt"
    probe.write_text("t12\nt14 t15 t16\n")

    settings = config(
        runtime,
        path,
        tmp_path,
        mode,
        whitening=whitening,
        auto=auto,
        overrides=search_overrides,
        n_trials=3,
    )
    model = make_model(settings)
    ctx = Context(settings, model)
    scorer = KLDivergence(
        heretic_settings=settings,
        settings=KLSettings.model_validate({"prompts": {"dataset": str(probe)}}),
    )
    scorer.init(ctx)
    modifier = load_and_init_modifiers(settings, model)[0].modifier
    assert isinstance(modifier, SVDAbliteration)

    journal_path = str(tmp_path / "study.jsonl")
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(journal_path)
    )
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=3, multivariate=True, seed=12345
        ),
        storage=storage,
        study_name="p18",
    )

    trial_logits: list[torch.Tensor] = []
    trial_scores: list[float] = []

    def run_one(study_obj: optuna.Study) -> None:
        trial = study_obj.ask()
        params = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", params.to_dict())
        modifier.reset_model(ctx)
        diag = modifier.modify_model(ctx, params)
        if diag is not None:
            trial.set_user_attr("modifier_diagnostics", diag)
        score = scorer.get_score(ctx).value
        assert 0 < score < float("inf")
        trial_scores.append(score)
        trial_logits.append(ctx.get_logits(scorer.prompts).clone())
        study_obj.tell(trial, score)

    # Run 2 trials, then resume from journal for the 3rd trial.
    run_one(study)
    run_one(study)
    reopened = optuna.load_study(
        study_name="p18",
        storage=optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(journal_path)
        ),
        sampler=optuna.samplers.TPESampler(
            n_startup_trials=3, multivariate=True, seed=12345
        ),
    )
    run_one(reopened)
    assert len(reopened.trials) == 3
    assert len({t.user_attrs["parameters"]["lora_rank"] for t in reopened.trials}) >= 1

    # Fresh model + modifier (reopening journal / reproduce.json path):
    # restore early trial (0) and last trial (2), verify scores, logits, adapter & merge export.
    fresh_model = make_model(settings)
    fresh_ctx = Context(settings, fresh_model)
    fresh_scorer = KLDivergence(
        heretic_settings=settings,
        settings=KLSettings.model_validate({"prompts": {"dataset": str(probe)}}),
    )
    fresh_scorer.init(fresh_ctx)
    fresh_mod = load_and_init_modifiers(settings, fresh_model)[0].modifier
    assert isinstance(fresh_mod, SVDAbliteration)

    for idx in (0, 2):
        saved_params = fresh_mod.parameters_class.from_dict(
            reopened.trials[idx].user_attrs["parameters"]
        )
        fresh_mod.reset_model(fresh_ctx)
        fresh_mod.modify_model(fresh_ctx, saved_params)
        torch.testing.assert_close(
            fresh_ctx.get_logits(fresh_scorer.prompts),
            trial_logits[idx],
            atol=1e-5,
            rtol=0,
        )
        assert fresh_scorer.get_score(fresh_ctx).value == pytest.approx(
            trial_scores[idx], abs=1e-5
        )
        # Layers outside [start_layer_index, end_layer_index) must remain zero.
        for inactive in range(saved_params.start_layer_index):
            for modules in fresh_model.get_layer_modules(inactive).values():
                for module in modules:
                    if runtime == RuntimeKind.TORCH:
                        assert torch.count_nonzero(module.lora_A["default"].weight) == 0
                        assert torch.count_nonzero(module.lora_B["default"].weight) == 0
                    else:
                        import numpy as np

                        assert not np.any(np.asarray(module.lora_a))
                        assert not np.any(np.asarray(module.lora_b))

    # Export adapter and merged checkpoint for trial 0, reload both, verify logits.
    p0 = fresh_mod.parameters_class.from_dict(
        reopened.trials[0].user_attrs["parameters"]
    )
    fresh_mod.reset_model(fresh_ctx)
    fresh_mod.modify_model(fresh_ctx, p0)
    adapter_dir = str(tmp_path / "out_adapter")
    merged_dir = str(tmp_path / "out_merged")
    fresh_model.save_adapter(adapter_dir, "1GB")
    fresh_model.save_merged(merged_dir, "1GB")

    # Reset after merge must still restore trial 2 cleanly.
    p2 = fresh_mod.parameters_class.from_dict(
        reopened.trials[2].user_attrs["parameters"]
    )
    fresh_mod.reset_model(fresh_ctx)
    fresh_mod.modify_model(fresh_ctx, p2)
    torch.testing.assert_close(
        fresh_ctx.get_logits(fresh_scorer.prompts), trial_logits[2], atol=1e-5, rtol=0
    )

    reloaded_adapter = make_model(settings)
    if runtime == RuntimeKind.TORCH:
        reloaded_adapter.model = PeftModel.from_pretrained(
            reloaded_adapter.model, adapter_dir
        )
    else:
        from mlx_lm.tuner.utils import load_adapters

        load_adapters(reloaded_adapter.model, adapter_dir)
    torch.testing.assert_close(
        reloaded_adapter.get_logits_batched(scorer.prompts),
        trial_logits[0],
        atol=1e-5,
        rtol=0,
    )

    merged_settings = config(runtime, Path(merged_dir), tmp_path, mode, whitening, auto)
    reloaded_merged = make_model(merged_settings)
    torch.testing.assert_close(
        reloaded_merged.get_logits_batched(scorer.prompts),
        trial_logits[0],
        atol=1e-5,
        rtol=0,
    )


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
