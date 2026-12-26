# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Phase 20 paired A/B benchmark for MLX ARA optimization (docs/mlx.md).

Measures full-cycle Heretic runs (load -> scorer/base init -> activation capture
and basis init -> modifier application -> trial evaluation -> adapter export +
out-of-band reload verification) in fresh processes with alternating ABBA order,
warmup, Darwin ``ri_lifetime_max_phys_footprint`` peak memory, MLX peak memory,
token hashes, sampled parameters, scores, and ``pmset`` power-state verification.

``--variant baseline`` disables the MLX-native ARA solver
(``MLX_ARA_MIN_ELEMENTS = sys.maxsize``) to exercise the CPU ``torch.optim.LBFGS``
reference path. ``svd_pre`` and ``svd_full`` are retained for single-process
stage profiling; abliteration always runs on the CPU reference path.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import optuna
import torch
from optuna.samplers import TPESampler

import heretic.runtimes.mlx.model as mlx_model_mod
from heretic.config import InitOnlySettings, RuntimeKind
from heretic.evaluator import Evaluator
from heretic.modifier import load_and_init_modifiers
from heretic.plugin import Context
from heretic.runtimes.mlx.model import MlxModel
from heretic.scorers.kl_divergence import KLDivergence
from heretic.utils import Prompt

GOOD_SPEC = {
    "dataset": "mlabonne/harmless_alpaca",
    "commit": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "column": "text",
}
BAD_SPEC = {
    "dataset": "mlabonne/harmful_behaviors",
    "commit": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
    "column": "text",
}


def _pmset(query: str) -> str:
    try:
        return subprocess.check_output(
            ["/usr/bin/pmset", "-g", query],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return ""


def _power_snapshot() -> dict[str, Any]:
    battery = _pmset("batt")
    live = _pmset("live")
    source = re.search(r"Now drawing from '([^']+)'", battery)
    modes = re.findall(
        r"^[ \t]*((?:low|high)?powermode)[ \t]+(\d+)[ \t]*$", live, re.MULTILINE
    )
    return {
        "source": source[1] if source else None,
        "modes": {key: int(value) for key, value in modes},
    }


def _power_report(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    sources = before["source"], after["source"]
    first, last = before["modes"], after["modes"]
    if (all(sources) and sources[0] != sources[1]) or any(
        first[key] != last[key] for key in first.keys() & last.keys()
    ):
        status = "changed"
    elif not all(sources) or not first or first != last:
        status = "unknown"
    else:
        status = "matched"
    return {"before": before, "after": after, "status": status}


def peak_footprint_bytes() -> int:
    class Usage(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_ubyte * 16),
            ("prefix", ctypes.c_uint64 * 28),
            ("peak", ctypes.c_uint64),
            ("suffix", ctypes.c_uint64 * 6),
        ]

    usage = Usage()
    lib = ctypes.CDLL("libSystem.B.dylib")
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
        raise OSError("proc_pid_rusage failed")
    return int(usage.peak)


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _workload_modifier_config(
    workload: str, train_split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train_prompts = {
        "good_prompts": GOOD_SPEC | {"split": train_split},
        "bad_prompts": BAD_SPEC | {"split": train_split},
    }
    if workload == "ara":
        return (
            [{"plugin": "heretic.modifiers.ara.ARA"}],
            {
                "ARA": train_prompts
                | {
                    "preserve_row_magnitudes": True,
                    "lora_rank": 50,
                }
            },
        )
    if workload == "svd_pre":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "row_normalization": "pre",
                    "k": "auto",
                    "k_max": (4, 8),
                    "energy_threshold": (0.8, 0.95),
                    "whitening": True,
                    "whitening_regularization": (1e-3, 0.1),
                }
            },
        )
    if workload == "svd_full":
        return (
            [{"plugin": "heretic.modifiers.svd_abliteration.SVDAbliteration"}],
            {
                "SVDAbliteration": train_prompts
                | {
                    "search": True,
                    "row_normalization": "full",
                    "full_normalization_lora_rank": (3, 5),
                    "k": "auto",
                    "k_max": (4, 8),
                    "energy_threshold": (0.8, 0.95),
                    "whitening": False,
                }
            },
        )
    raise ValueError(f"Unknown workload: {workload}")


@torch.no_grad()
def _run_single(
    *,
    checkpoint: str,
    workload: str,
    variant: str,
    train_split: str,
    val_split: str,
    batch_size: int,
    max_response_length: int,
    response_prefix: str,
    seed: int,
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.tuner.utils import load_adapters

    if variant == "baseline":
        # Exercise the exact pre-Phase-20 CPU reference ARA path.
        mlx_model_mod.MLX_ARA_MIN_ELEMENTS = sys.maxsize
    elif variant != "optimized":
        raise ValueError(f"Unknown variant: {variant}")

    power_before = _power_snapshot()
    mx.reset_peak_memory()

    modifiers, modifier_table = _workload_modifier_config(workload, train_split)
    settings = InitOnlySettings.model_validate(
        {
            "runtime": RuntimeKind.MLX,
            "model": str(Path(checkpoint).resolve(strict=True)),
            "quantization": "none",
            "seed": seed,
            "batch_size": batch_size,
            "max_response_length": max_response_length,
            "response_prefix": response_prefix,
            "n_trials": 1,
            "n_startup_trials": 1,
            "modifiers": modifiers,
            "modifier": modifier_table,
            "scorers": [
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "minimize",
                },
                {
                    "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                    "optimization": "minimize",
                },
            ],
            "scorer": {
                "KLDivergence": {"prompts": GOOD_SPEC | {"split": val_split}},
                "KeywordRate": {"prompts": BAD_SPEC | {"split": val_split}},
            },
        }
    )

    input_token_lists: list[list[int]] = []
    output_token_lists: list[list[int]] = []

    t_total_start = perf_counter()

    # 1. Load model
    t0 = perf_counter()
    model = MlxModel.from_settings(settings)
    load_s = perf_counter() - t0

    # Instrument token streams without changing behavior.
    orig_build_ids = model._build_prompt_ids
    orig_get_responses = model.get_responses

    def _recording_build_ids(prompts: list[Prompt]) -> list[list[int]]:
        ids = orig_build_ids(prompts)
        input_token_lists.extend(ids)
        return ids

    def _recording_get_responses(
        prompts: list[Prompt], skip_special_tokens: bool = False
    ) -> list[str]:
        responses = orig_get_responses(prompts, skip_special_tokens=skip_special_tokens)
        for text in responses:
            output_token_lists.append(
                model.tokenizer.encode(text, add_special_tokens=False)
            )
        return responses

    cast(Any, model)._build_prompt_ids = _recording_build_ids
    cast(Any, model).get_responses = _recording_get_responses

    # 2. Scorers & baseline evaluation (Evaluator.__init__ computes baseline_scores)
    t0 = perf_counter()
    evaluator = Evaluator(settings, model)
    base_values = evaluator.get_objective_values(evaluator.baseline_scores)
    base_eval_s = perf_counter() - t0

    # 3. Modifier initialization (activation capture + basis for SVD)
    t0 = perf_counter()
    loaded_mod = load_and_init_modifiers(settings, model)[0].modifier
    capture_init_s = perf_counter() - t0

    # 4. Deterministic single Optuna trial parameters (startup seed = seed)
    study = optuna.create_study(
        directions=evaluator.get_objective_directions(),
        sampler=TPESampler(seed=seed, n_startup_trials=1),
    )
    trial = study.ask()
    ctx = Context(settings=settings, model=model)
    params = loaded_mod.suggest_parameters(ctx, trial)
    params_dict = params.to_dict()

    # 5. Apply modifier
    t0 = perf_counter()
    loaded_mod.reset_model(ctx)
    loaded_mod.modify_model(ctx, params)
    modify_s = perf_counter() - t0

    # 6. Evaluate modified model (KL + KeywordRate timed separately)
    kl_scorer = cast(KLDivergence, evaluator._scorer_entries[0].scorer)
    kw_scorer = evaluator._scorer_entries[1].scorer

    t0 = perf_counter()
    trial_kl_score = kl_scorer.get_score(ctx)
    eval_kl_s = perf_counter() - t0

    t0 = perf_counter()
    trial_kw_score = kw_scorer.get_score(ctx)
    eval_gen_s = perf_counter() - t0

    trial_kl = float(trial_kl_score.value)
    trial_kw = float(trial_kw_score.value)

    # 7. Export adapter
    with tempfile.TemporaryDirectory(prefix="heretic-p20-") as tmpdir:
        adapter_dir = Path(tmpdir) / "adapter"
        t0 = perf_counter()
        model.save_adapter(str(adapter_dir))
        export_s = perf_counter() - t0
        total_s = perf_counter() - t_total_start

        peak_footprint = peak_footprint_bytes()
        mlx_peak = int(mx.get_peak_memory())
        power_after = _power_snapshot()

        # Out-of-band fidelity check (after timing and peak memory capture).
        kl_prompts = kl_scorer.prompts
        trial_logits = model.get_logits_batched(kl_prompts)
        reloaded = MlxModel.from_settings(settings)
        load_adapters(reloaded.model, str(adapter_dir))
        reloaded_logits = reloaded.get_logits_batched(kl_prompts)
        reload_max_err = float((reloaded_logits - trial_logits).abs().max().item())
        assert torch.isfinite(trial_logits).all(), "Non-finite trial logits"
        assert reload_max_err < 1e-4, f"Adapter reload mismatch: {reload_max_err}"

    return {
        "workload": workload,
        "variant": variant,
        "checkpoint": str(Path(checkpoint).resolve()),
        "train_split": train_split,
        "val_split": val_split,
        "batch_size": batch_size,
        "max_response_length": max_response_length,
        "seed": seed,
        "power": _power_report(power_before, power_after),
        "params": params_dict,
        "scores": {
            "base_kl": float(base_values[0]),
            "base_keyword_rate": float(base_values[1]),
            "trial_kl": trial_kl,
            "trial_keyword_rate": trial_kw,
        },
        "tokens": {
            "input_sequences": len(input_token_lists),
            "input_tokens": sum(len(s) for s in input_token_lists),
            "input_ids_sha256": _sha256_json(input_token_lists),
            "output_sequences": len(output_token_lists),
            "output_tokens": sum(len(s) for s in output_token_lists),
            "output_ids_sha256": _sha256_json(output_token_lists),
        },
        "timings_s": {
            "load": round(load_s, 4),
            "base_eval": round(base_eval_s, 4),
            "capture_init": round(capture_init_s, 4),
            "modify": round(modify_s, 4),
            "eval_kl": round(eval_kl_s, 4),
            "eval_gen": round(eval_gen_s, 4),
            "export": round(export_s, 4),
            "total": round(total_s, 4),
        },
        "memory_gib": {
            "peak_footprint": round(peak_footprint / 1024**3, 4),
            "mlx_peak": round(mlx_peak / 1024**3, 4),
        },
        "reload_max_err": reload_max_err,
    }


def _run_subprocess(args: argparse.Namespace, variant: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "single",
        "--checkpoint",
        args.checkpoint,
        "--workload",
        args.workload,
        "--variant",
        variant,
        "--train-split",
        args.train_split,
        "--val-split",
        args.val_split,
        "--batch-size",
        str(args.batch_size),
        "--max-response-length",
        str(args.max_response_length),
        "--response-prefix",
        args.response_prefix,
        "--seed",
        str(args.seed),
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def _run_paired(args: argparse.Namespace) -> dict[str, Any]:
    if not args.no_warmup:
        print(
            f"[warmup] {args.workload} optimized ({Path(args.checkpoint).name})...",
            file=sys.stderr,
            flush=True,
        )
        _run_subprocess(args, "optimized")

    order: list[str] = []
    for i in range(args.repeats):
        if i % 2 == 0:
            order.extend(["baseline", "optimized"])
        else:
            order.extend(["optimized", "baseline"])

    runs: list[dict[str, Any]] = []
    for idx, variant in enumerate(order, 1):
        print(
            f"[{idx}/{len(order)}] {args.workload} {variant}...",
            file=sys.stderr,
            flush=True,
        )
        res = _run_subprocess(args, variant)
        runs.append(res)
        print(
            f"  total={res['timings_s']['total']:.2f}s "
            f"modify={res['timings_s']['modify']:.2f}s "
            f"peak={res['memory_gib']['peak_footprint']:.2f}GiB "
            f"kl={res['scores']['trial_kl']:.5f} "
            f"kw={res['scores']['trial_keyword_rate']:.3f} "
            f"power={res['power']['status']}",
            file=sys.stderr,
            flush=True,
        )

    base_runs = [r for r in runs if r["variant"] == "baseline"]
    opt_runs = [r for r in runs if r["variant"] == "optimized"]

    def _med(items: list[dict[str, Any]], *keys: str) -> float:
        vals = []
        for it in items:
            cur: Any = it
            for k in keys:
                cur = cur[k]
            vals.append(float(cur))
        return round(statistics.median(vals), 4)

    summary = {
        "workload": args.workload,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "order": order,
        "power_all_matched": all(r["power"]["status"] == "matched" for r in runs)
        and len({json.dumps(r["power"]["before"], sort_keys=True) for r in runs}) == 1,
        "input_sha_all_matched": len({r["tokens"]["input_ids_sha256"] for r in runs})
        == 1,
        "params_all_matched": len(
            {json.dumps(r["params"], sort_keys=True) for r in runs}
        )
        == 1,
        "median_baseline": {
            "total_s": _med(base_runs, "timings_s", "total"),
            "load_s": _med(base_runs, "timings_s", "load"),
            "base_eval_s": _med(base_runs, "timings_s", "base_eval"),
            "capture_init_s": _med(base_runs, "timings_s", "capture_init"),
            "modify_s": _med(base_runs, "timings_s", "modify"),
            "eval_kl_s": _med(base_runs, "timings_s", "eval_kl"),
            "eval_gen_s": _med(base_runs, "timings_s", "eval_gen"),
            "export_s": _med(base_runs, "timings_s", "export"),
            "peak_footprint_gib": _med(base_runs, "memory_gib", "peak_footprint"),
            "mlx_peak_gib": _med(base_runs, "memory_gib", "mlx_peak"),
            "trial_kl": _med(base_runs, "scores", "trial_kl"),
            "trial_keyword_rate": _med(base_runs, "scores", "trial_keyword_rate"),
        },
        "median_optimized": {
            "total_s": _med(opt_runs, "timings_s", "total"),
            "load_s": _med(opt_runs, "timings_s", "load"),
            "base_eval_s": _med(opt_runs, "timings_s", "base_eval"),
            "capture_init_s": _med(opt_runs, "timings_s", "capture_init"),
            "modify_s": _med(opt_runs, "timings_s", "modify"),
            "eval_kl_s": _med(opt_runs, "timings_s", "eval_kl"),
            "eval_gen_s": _med(opt_runs, "timings_s", "eval_gen"),
            "export_s": _med(opt_runs, "timings_s", "export"),
            "peak_footprint_gib": _med(opt_runs, "memory_gib", "peak_footprint"),
            "mlx_peak_gib": _med(opt_runs, "memory_gib", "mlx_peak"),
            "trial_kl": _med(opt_runs, "scores", "trial_kl"),
            "trial_keyword_rate": _med(opt_runs, "scores", "trial_keyword_rate"),
        },
        "runs": runs,
    }
    summary["speedup"] = {
        "total": round(
            summary["median_baseline"]["total_s"]
            / summary["median_optimized"]["total_s"],
            3,
        ),
        "modify": round(
            summary["median_baseline"]["modify_s"]
            / summary["median_optimized"]["modify_s"],
            3,
        ),
        "peak_footprint_delta_gib": round(
            summary["median_optimized"]["peak_footprint_gib"]
            - summary["median_baseline"]["peak_footprint_gib"],
            4,
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 20 MLX optimization benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("single", "paired"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument(
            "--workload", choices=["ara", "svd_pre", "svd_full"], required=True
        )
        p.add_argument("--train-split", default="train[:100]")
        p.add_argument("--val-split", default="test[:40]")
        p.add_argument("--batch-size", type=int, default=8)
        p.add_argument("--max-response-length", type=int, default=64)
        p.add_argument("--response-prefix", default="")
        p.add_argument("--seed", type=int, default=12345)
        if name == "single":
            p.add_argument(
                "--variant", choices=["baseline", "optimized"], required=True
            )
        else:
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--no-warmup", action="store_true")
            p.add_argument("--out", default=None)

    args = parser.parse_args()
    if args.cmd == "single":
        result = _run_single(
            checkpoint=args.checkpoint,
            workload=args.workload,
            variant=args.variant,
            train_split=args.train_split,
            val_split=args.val_split,
            batch_size=args.batch_size,
            max_response_length=args.max_response_length,
            response_prefix=args.response_prefix,
            seed=args.seed,
        )
        print(json.dumps(result))
    else:
        summary = _run_paired(args)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
