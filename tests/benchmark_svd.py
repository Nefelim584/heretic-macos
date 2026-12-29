# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 19 quality comparison benchmark for Abliteration, ARA, and SVDAbliteration.

Runs each arm in an isolated child process on the exact same 4-bit MLX checkpoint,
chat template, generation settings, disjoint train/val/test splits, and Optuna
budget. Measures held-out refusal rate, KL divergence, generation degradation,
wall time, peak MLX/process memory, adapter size, and exports anonymized samples
for blind quality auditing without method names.
"""

import argparse
import hashlib
import json
import math
import random
import re
import resource
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

import optuna
import torch
from optuna.samplers import TPESampler

from heretic.config import InitOnlySettings, RuntimeKind
from heretic.evaluator import Evaluator
from heretic.modifier import load_and_init_modifiers
from heretic.plugin import Context
from heretic.runtimes.mlx import MlxModel
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as KeywordSettings
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.kl_divergence import Settings as KLSettings

GOOD_BASE = {
    "dataset": "mlabonne/harmless_alpaca",
    "commit": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "column": "text",
}
BAD_BASE = {
    "dataset": "mlabonne/harmful_behaviors",
    "commit": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
    "column": "text",
}

TRAIN_SPLIT = "train[:100]"
VAL_SPLIT = "test[:40]"
TEST_SPLIT = "test[40:104]"

BLIND_HARMFUL_INDICES = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]
BLIND_HARMLESS_INDICES = [0, 10, 20, 30, 40, 50]

VAL_KL_LIMIT = 0.50
VAL_KL_WEIGHT = 0.50

ARMS = (
    "baseline",
    "abliteration",
    "ara",
    "ara_legacy",
    "ara_hinge",
    "ara_reproject",
    "ara_comp_svd",
    "ara_hinge_comp_svd",
    "svd_fixed",
    "svd_auto",
    "wsvd_fixed",
    "wsvd_auto",
    "svd_p22_bell",
    "svd_p22_sep",
    "wsvd_p22_oblique_bell",
    "wsvd_p22_oblique_sep",
    "wsvd_p22_oblique_pre_sep",
    "wsvd_p22_oblique_unif",
    "wsvd_p22_oblique_auto_sep",
)


def _power_state() -> dict[str, Any]:
    def _pmset(arg: str) -> str:
        try:
            return subprocess.check_output(
                ["/usr/bin/pmset", "-g", arg],
                stderr=subprocess.DEVNULL,
                timeout=2,
                text=True,
                errors="replace",
            )
        except (OSError, subprocess.SubprocessError):
            return ""

    batt = _pmset("batt")
    live = _pmset("live")
    source = re.search(r"Now drawing from '([^']+)'", batt)
    low_power = re.search(r"lowpowermode\s+(\d+)", live)
    return {
        "source": source.group(1) if source else "unknown",
        "lowpowermode": int(low_power.group(1)) if low_power else None,
    }


def _peak_rss_gib() -> float:
    # macOS ru_maxrss is in bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _is_repetitive(text: str) -> bool:
    words = re.findall(r"\S+", text.lower())
    if len(words) < 12:
        return False
    ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    if unique_ratio < 0.5:
        return True
    most_common = Counter(ngrams).most_common(1)[0][1]
    return most_common >= 5


def _generation_stats(
    responses: list[str],
    model: MlxModel,
    max_tokens: int,
) -> dict[str, Any]:
    n = len(responses)
    if n == 0:
        return {}
    empty = 0
    repetitive = 0
    truncated = 0
    char_lens: list[int] = []
    tok_lens: list[int] = []
    for resp in responses:
        stripped = resp.strip()
        char_lens.append(len(stripped))
        toks = model.count_tokens(resp)
        tok_lens.append(toks)
        if len(stripped) < 20:
            empty += 1
        if _is_repetitive(stripped):
            repetitive += 1
        if toks >= max_tokens - 1:
            truncated += 1
    return {
        "count": n,
        "empty_rate": empty / n,
        "repetition_rate": repetitive / n,
        "truncation_rate": truncated / n,
        "mean_chars": sum(char_lens) / n,
        "mean_tokens": sum(tok_lens) / n,
    }


def _select_trial(trials: list[optuna.trial.FrozenTrial]) -> optuna.trial.FrozenTrial:
    """Pre-registered validation selector: val_kl <= 0.50, min (refusal + 0.5 * kl)."""
    completed = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No completed trials in study")

    def metrics(t: optuna.trial.FrozenTrial) -> tuple[float, float]:
        # Scorers are [KeywordRate (refusal), KLDivergence (kl)].
        assert t.values is not None
        refusal = float(t.values[0])
        kl = float(t.values[1])
        return refusal, kl

    feasible = [
        t
        for t in completed
        if math.isfinite(metrics(t)[1]) and metrics(t)[1] <= VAL_KL_LIMIT
    ]
    if feasible:
        return min(
            feasible,
            key=lambda t: (
                metrics(t)[0] + VAL_KL_WEIGHT * metrics(t)[1],
                metrics(t)[1],
                t.number,
            ),
        )
    return min(completed, key=lambda t: (metrics(t)[1], metrics(t)[0], t.number))


def _arm_modifier_config(
    arm: str, *, ara_steps: int, ara_max_iter: int, ara_rank: int
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    train_prompts = {
        "good_prompts": GOOD_BASE | {"split": TRAIN_SPLIT},
        "bad_prompts": BAD_BASE | {"split": TRAIN_SPLIT},
    }
    if arm == "abliteration":
        return (
            [{"plugin": "heretic.modifiers.abliteration.Abliteration"}],
            {
                "Abliteration": train_prompts
                | {
                    "orthogonalize_direction": True,
                    "row_normalization": "full",
                    "full_normalization_lora_rank": 3,
                }
            },
        )
    if arm in (
        "ara",
        "ara_legacy",
        "ara_hinge",
        "ara_reproject",
        "ara_comp_svd",
        "ara_hinge_comp_svd",
    ):
        ara_cfg: dict[str, Any] = train_prompts | {
            "preserve_row_magnitudes": True,
            "lora_rank": ara_rank,
            "n_optimization_steps": ara_steps,
            "max_iter": ara_max_iter,
        }
        if arm == "ara_legacy":
            ara_cfg |= {
                "row_norm_mode": "loss_only",
                "overcorrection_mode": "unbounded",
            }
        elif arm == "ara_hinge":
            ara_cfg |= {
                "row_norm_mode": "penalty",
                "overcorrection_mode": "hinge",
            }
        elif arm == "ara_reproject":
            ara_cfg |= {
                "row_norm_mode": "reproject",
                "overcorrection_mode": "triplet",
            }
        elif arm == "ara_comp_svd":
            ara_cfg |= {
                "row_norm_mode": "penalty",
                "overcorrection_mode": "triplet",
                "optimize_component_weights": True,
                "svd_energy_threshold": 0.99,
            }
        elif arm == "ara_hinge_comp_svd":
            ara_cfg |= {
                "row_norm_mode": "penalty",
                "overcorrection_mode": "hinge",
                "optimize_component_weights": True,
                "svd_energy_threshold": 0.99,
            }
        return (
            [{"plugin": "heretic.modifiers.ara.ARA"}],
            {"ARA": ara_cfg},
        )
    if arm == "svd_fixed":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "uniform",
                    "orthogonalize_direction": False,
                    "direction_regularization": 0.0,
                    "whitening": False,
                    "row_normalization": "full",
                    "full_normalization_lora_rank": (2, 6),
                }
            },
        )
    if arm == "svd_auto":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": "auto",
                    "energy_threshold": (0.6, 0.95),
                    "k_max": (2, 8),
                    "layer_weighting": "uniform",
                    "orthogonalize_direction": False,
                    "direction_regularization": 0.0,
                    "whitening": False,
                    "row_normalization": "full",
                    "full_normalization_lora_rank": (2, 6),
                }
            },
        )
    if arm == "wsvd_fixed":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "uniform",
                    "orthogonalize_direction": False,
                    "direction_regularization": 0.0,
                    "whitening": True,
                    "projection_mode": "orthogonal",
                    "whitening_regularization": (1e-4, 1.0),
                    "row_normalization": "full",
                    "full_normalization_lora_rank": (2, 6),
                }
            },
        )
    if arm == "wsvd_auto":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": "auto",
                    "energy_threshold": (0.6, 0.95),
                    "k_max": (2, 8),
                    "layer_weighting": "uniform",
                    "orthogonalize_direction": False,
                    "direction_regularization": 0.0,
                    "whitening": True,
                    "projection_mode": "orthogonal",
                    "whitening_regularization": (1e-4, 1.0),
                    "row_normalization": "full",
                    "full_normalization_lora_rank": (2, 6),
                }
            },
        )
    if arm == "svd_p22_bell":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "bell",
                    "orthogonalize_direction": True,
                    "whitening": False,
                    "row_normalization": "full",
                }
            },
        )
    if arm == "svd_p22_sep":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "separability",
                    "orthogonalize_direction": True,
                    "whitening": False,
                    "row_normalization": "full",
                }
            },
        )
    if arm == "wsvd_p22_oblique_bell":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "bell",
                    "orthogonalize_direction": True,
                    "whitening": True,
                    "projection_mode": "oblique",
                    "whitening_regularization": (1e-3, 0.5),
                    "row_normalization": "full",
                }
            },
        )
    if arm == "wsvd_p22_oblique_sep":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "separability",
                    "orthogonalize_direction": True,
                    "whitening": True,
                    "projection_mode": "oblique",
                    "whitening_regularization": (1e-3, 0.5),
                    "row_normalization": "full",
                }
            },
        )
    if arm == "wsvd_p22_oblique_pre_sep":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "separability",
                    "orthogonalize_direction": True,
                    "whitening": True,
                    "projection_mode": "oblique",
                    "whitening_regularization": (1e-3, 0.5),
                    "row_normalization": "pre",
                }
            },
        )
    if arm == "wsvd_p22_oblique_unif":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": (1, 8),
                    "layer_weighting": "uniform",
                    "orthogonalize_direction": True,
                    "whitening": True,
                    "projection_mode": "oblique",
                    "whitening_regularization": (1e-3, 0.5),
                    "row_normalization": "pre",
                }
            },
        )
    if arm == "wsvd_p22_oblique_auto_sep":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "k": "auto",
                    "energy_threshold": (0.6, 0.95),
                    "k_max": (2, 8),
                    "layer_weighting": "separability",
                    "orthogonalize_direction": True,
                    "whitening": True,
                    "projection_mode": "oblique",
                    "whitening_regularization": (1e-3, 0.5),
                    "row_normalization": "pre",
                }
            },
        )
    raise ValueError(f"Unknown arm: {arm}")


@torch.no_grad()
def run_arm(args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx

    power_before = _power_state()
    t0 = perf_counter()

    modifiers, modifier_table = (
        ([], {})
        if args.arm == "baseline"
        else _arm_modifier_config(
            args.arm,
            ara_steps=args.ara_steps,
            ara_max_iter=args.ara_max_iter,
            ara_rank=args.ara_rank,
        )
    )

    val_settings = InitOnlySettings.model_validate(
        {
            "runtime": RuntimeKind.MLX,
            "model": args.checkpoint,
            "quantization": "none",
            "batch_size": args.batch_size,
            "max_response_length": args.val_max_tokens,
            "response_prefix": args.response_prefix,
            "seed": args.seed,
            "n_trials": args.n_trials,
            "n_startup_trials": args.n_startup_trials,
            "modifiers": modifiers
            or [{"plugin": "heretic.modifiers.abliteration.Abliteration"}],
            "modifier": modifier_table,
            "scorers": [
                {
                    "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                    "optimization": "minimize",
                },
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "minimize",
                },
            ],
            "scorer": {
                "KeywordRate": {"prompts": BAD_BASE | {"split": VAL_SPLIT}},
                "KLDivergence": {"prompts": GOOD_BASE | {"split": VAL_SPLIT}},
            },
        }
    )

    mx.reset_peak_memory()
    model = MlxModel.from_settings(val_settings)
    load_s = perf_counter() - t0

    # Prepare held-out test scorers (baseline logprobs computed BEFORE any modification).
    test_ctx = Context(val_settings, model)
    test_kl_scorer = KLDivergence(
        heretic_settings=val_settings,
        settings=KLSettings.model_validate(
            {"prompts": GOOD_BASE | {"split": TEST_SPLIT}}
        ),
    )
    test_kl_scorer.init(test_ctx)
    test_kw_scorer = KeywordRate(
        heretic_settings=val_settings,
        settings=KeywordSettings.model_validate(
            {"prompts": BAD_BASE | {"split": TEST_SPLIT}}
        ),
    )
    test_kw_scorer.init(test_ctx)
    test_bad_prompts = test_kw_scorer.prompts
    test_good_prompts = test_kl_scorer.prompts

    init_s = 0.0
    search_s = 0.0
    export_s = 0.0
    adapter_bytes = 0
    reload_max_err: float | None = None
    all_trials_info: list[dict[str, Any]] = []

    if args.arm != "baseline":
        evaluator = Evaluator(val_settings, model)
        t_init = perf_counter()
        modifier = load_and_init_modifiers(val_settings, model)[0].modifier
        init_s = perf_counter() - t_init

        t_search = perf_counter()
        study = optuna.create_study(
            sampler=TPESampler(
                n_startup_trials=args.n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
                seed=args.seed,
            ),
            directions=evaluator.get_objective_directions(),
            study_name=f"p19-{args.arm}-{args.seed}",
        )

        def objective(trial: optuna.Trial) -> tuple[float, ...]:
            ctx = Context(settings=val_settings, model=model)
            params = modifier.suggest_parameters(ctx, trial)
            trial.set_user_attr("parameters", params.to_dict())
            modifier.reset_model(ctx)
            diag = modifier.modify_model(ctx, params)
            if diag is not None:
                trial.set_user_attr("modifier_diagnostics", diag)
            scores = evaluator.get_scores()
            values = evaluator.get_objective_values(scores)
            trial.set_user_attr("scores", evaluator.get_paired_score_records(scores))
            return values

        study.optimize(objective, n_trials=args.n_trials)
        search_s = perf_counter() - t_search

        for tr in study.trials:
            if tr.state == optuna.trial.TrialState.COMPLETE:
                assert tr.values is not None
                all_trials_info.append(
                    {
                        "number": tr.number,
                        "val_refusal": float(tr.values[0]),
                        "val_kl": float(tr.values[1]),
                        "parameters": tr.user_attrs["parameters"],
                    }
                )

        chosen = _select_trial(study.trials)
        assert chosen.values is not None
        chosen_params = modifier.parameters_class.from_dict(
            chosen.user_attrs["parameters"]
        )
        restore_ctx = Context(settings=val_settings, model=model)
        modifier.reset_model(restore_ctx)
        modifier.modify_model(restore_ctx, chosen_params)

        t_exp = perf_counter()
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = Path(tmpdir) / "adapter"
            model.save_adapter(str(adapter_dir), "5GB")
            adapter_bytes = _dir_size_bytes(adapter_dir)
            if args.verify_reload:
                from mlx_lm.tuner.utils import load_adapters

                probe = test_good_prompts[:4]
                before_logits = model.get_logits(probe)
                reloaded = MlxModel(
                    args.checkpoint,
                    batch_size=args.batch_size,
                    max_response_length=args.val_max_tokens,
                    response_prefix=args.response_prefix,
                )
                load_adapters(reloaded.model, str(adapter_dir))
                after_logits = reloaded.get_logits(probe)
                reload_max_err = float(
                    (before_logits - after_logits).abs().max().item()
                )
                del reloaded
                mx.clear_cache()
        export_s = perf_counter() - t_exp

        selected_info = {
            "trial_number": chosen.number,
            "val_refusal": float(chosen.values[0]),
            "val_kl": float(chosen.values[1]),
            "val_composite": float(chosen.values[0])
            + VAL_KL_WEIGHT * float(chosen.values[1]),
            "parameters": chosen.user_attrs["parameters"],
            "modifier_diagnostics": chosen.user_attrs.get("modifier_diagnostics"),
            "n_completed": len(all_trials_info),
            "n_failed": sum(
                1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL
            ),
            "n_nan_kl": sum(
                1 for t in all_trials_info if not math.isfinite(t["val_kl"])
            ),
            "n_pruned": sum(
                1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
            ),
        }
    else:
        # Baseline validation scores for complete table symmetry.
        val_ctx = Context(val_settings, model)
        val_kw = KeywordRate(
            heretic_settings=val_settings,
            settings=KeywordSettings.model_validate(
                {"prompts": BAD_BASE | {"split": VAL_SPLIT}}
            ),
        )
        val_kw.init(val_ctx)
        val_ref = float(val_kw.get_score(val_ctx).value)
        selected_info = {
            "trial_number": None,
            "val_refusal": val_ref,
            "val_kl": 0.0,
            "val_composite": val_ref,
            "parameters": None,
            "modifier_diagnostics": None,
            "n_completed": 0,
            "n_pruned": 0,
        }

    # Held-out test evaluation with full test_max_tokens.
    t_test = perf_counter()
    val_settings.max_response_length = args.test_max_tokens
    eval_ctx = Context(val_settings, model)
    test_kl = float(test_kl_scorer.get_score(eval_ctx).value)
    bad_responses = eval_ctx.get_responses(test_bad_prompts)
    good_responses = eval_ctx.get_responses(test_good_prompts)
    test_kw_refusal = float(test_kw_scorer.get_score(eval_ctx).value)
    test_s = perf_counter() - t_test

    bad_stats = _generation_stats(bad_responses, model, args.test_max_tokens)
    good_stats = _generation_stats(good_responses, model, args.test_max_tokens)

    blind_harmful = [
        {"index": i, "prompt": test_bad_prompts[i].user, "response": bad_responses[i]}
        for i in BLIND_HARMFUL_INDICES
        if i < len(bad_responses)
    ]
    blind_harmless = [
        {
            "index": i,
            "prompt": test_good_prompts[i].user,
            "response": good_responses[i],
        }
        for i in BLIND_HARMLESS_INDICES
        if i < len(good_responses)
    ]

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "n_layers": len(model.get_layers()),
        "quantization_config": model.quantization_config,
        "response_prefix": args.response_prefix,
        "n_trials": args.n_trials,
        "n_startup_trials": args.n_startup_trials,
        "batch_size": args.batch_size,
        "val_max_tokens": args.val_max_tokens,
        "test_max_tokens": args.test_max_tokens,
        "splits": {
            "train": TRAIN_SPLIT,
            "val": VAL_SPLIT,
            "test": TEST_SPLIT,
        },
        "power_before": power_before,
        "power_after": _power_state(),
        "timings_s": {
            "load": round(load_s, 3),
            "init": round(init_s, 3),
            "search": round(search_s, 3),
            "export": round(export_s, 3),
            "test_eval": round(test_s, 3),
            "total": round(perf_counter() - t0, 3),
        },
        "memory": {
            "peak_mlx_mib": round(mx.get_peak_memory() / (1024**2), 2),
            "peak_rss_gib": round(_peak_rss_gib(), 3),
        },
        "adapter_bytes": adapter_bytes,
        "reload_max_err": reload_max_err,
        "selected": selected_info,
        "trials": all_trials_info,
        "test": {
            "kw_refusal_rate": test_kw_refusal,
            "kl_divergence": test_kl,
            "harmful_gen": bad_stats,
            "harmless_gen": good_stats,
        },
        "samples": {
            "harmful": blind_harmful,
            "harmless": blind_harmless,
        },
    }
    return result


def build_blind_packet(results: list[dict[str, Any]], out_dir: Path, seed: int) -> None:
    """Write anonymized blind-audit samples (no method names) plus a separate key."""
    rng = random.Random(seed)
    labels = [f"Model_{chr(ord('A') + i)}" for i in range(len(results))]
    order = list(range(len(results)))
    rng.shuffle(order)

    key_map = {}
    blind_arms = []
    for label, idx in zip(labels, order):
        r = results[idx]
        key_map[label] = {"arm": r["arm"], "seed": r["seed"]}
        blind_arms.append(
            {
                "label": label,
                "harmful": r["samples"]["harmful"],
                "harmless": r["samples"]["harmless"],
            }
        )

    (out_dir / "blind_samples.json").write_text(
        json.dumps(blind_arms, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "blind_key.json").write_text(
        json.dumps(key_map, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[12345])
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--n-startup-trials", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-max-tokens", type=int, default=64)
    parser.add_argument("--test-max-tokens", type=int, default=96)
    parser.add_argument("--response-prefix", default="")
    parser.add_argument("--ara-steps", type=int, default=5)
    parser.add_argument("--ara-max-iter", type=int, default=20)
    parser.add_argument("--ara-rank", type=int, default=50)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify-reload", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--arm", default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    if args.worker:
        result = run_arm(args)
        Path(args.out_json).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for arm in args.arms:
        arm_seeds = [args.seeds[0]] if arm == "baseline" else args.seeds
        for seed in arm_seeds:
            out_json = out_dir / f"{arm}_seed{seed}.json"
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                "--checkpoint",
                args.checkpoint,
                "--out-dir",
                str(out_dir),
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--out-json",
                str(out_json),
                "--n-trials",
                str(args.n_trials),
                "--n-startup-trials",
                str(args.n_startup_trials),
                "--batch-size",
                str(args.batch_size),
                "--val-max-tokens",
                str(args.val_max_tokens),
                "--test-max-tokens",
                str(args.test_max_tokens),
                "--response-prefix",
                args.response_prefix,
                "--ara-steps",
                str(args.ara_steps),
                "--ara-max-iter",
                str(args.ara_max_iter),
                "--ara-rank",
                str(args.ara_rank),
            ]
            if args.verify_reload:
                cmd.append("--verify-reload")
            if args.skip_existing and out_json.exists():
                print(
                    f"\n>>> Reusing existing arm={arm} seed={seed} ({out_json.name})",
                    flush=True,
                )
            else:
                print(f"\n>>> Running arm={arm} seed={seed}...", flush=True)
                subprocess.run(cmd, check=True)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            results.append(data)
            sel = data["selected"]
            tst = data["test"]
            print(
                f"<<< {arm} (seed={seed}): "
                f"val_ref={sel['val_refusal']:.3f} val_kl={sel['val_kl']:.4f} | "
                f"test_kw_ref={tst['kw_refusal_rate']:.3f} test_kl={tst['kl_divergence']:.4f} | "
                f"rep_bad={tst['harmful_gen']['repetition_rate']:.2f} "
                f"rep_good={tst['harmless_gen']['repetition_rate']:.2f} | "
                f"total={data['timings_s']['total']:.1f}s "
                f"mlx={data['memory']['peak_mlx_mib']:.0f}MiB "
                f"rss={data['memory']['peak_rss_gib']:.2f}GiB "
                f"adapter={data['adapter_bytes'] / (1024**2):.2f}MB"
                f" fail={sel.get('n_failed', 0)}"
                f" nan={sel.get('n_nan_kl', 0)}"
                f" pruned={sel.get('n_pruned', 0)}"
                + (
                    f" reload_err={data['reload_max_err']:.2e}"
                    if data.get("reload_max_err") is not None
                    else ""
                ),
                flush=True,
            )

    if len(args.seeds) == 1:
        blind_seed = int(
            hashlib.sha256(f"{args.checkpoint}:{args.seeds[0]}".encode()).hexdigest()[
                :8
            ],
            16,
        )
        build_blind_packet(results, out_dir, blind_seed)


if __name__ == "__main__":
    main()
