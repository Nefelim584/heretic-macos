# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Local 4-bit MLX vs MPS benchmark. Run each case in a fresh process (docs/mlx.md)."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import tomli_w
import torch
from peft import PeftModel

from heretic import abliteration_math
from heretic.config import Settings, SingleDatasetSpecification
from heretic.evaluator import Evaluator
from heretic.model import Model
from heretic.modifiers.abliteration import Abliteration
from heretic.runtimes import validate_mlx_preflight
from heretic.utils import load_prompts

GOOD = {
    "dataset": "mlabonne/harmless_alpaca",
    "commit": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "column": "text",
}
BAD = {
    "dataset": "mlabonne/harmful_behaviors",
    "commit": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
    "column": "text",
}


def configuration(
    runtime: str, checkpoint: Path, work: Path, trials: int
) -> dict[str, Any]:
    return {
        "runtime": runtime,
        "model": str(checkpoint.resolve(strict=True)),
        "quantization": "none" if runtime == "mlx" else "bnb_4bit",
        "dtypes": ["bfloat16"],
        "offload_outputs_to_cpu": True,
        "seed": 12345,
        "batch_size": 2,
        "max_response_length": 10,
        "response_prefix": "\n</think>\n\n",
        # Keep the sampled parameters independent of runtime-specific scores.
        "n_trials": trials,
        "n_startup_trials": trials,
        "trial_index": 0,
        "model_action": "save",
        "export_strategy": "adapter",
        "study_checkpoint_dir": str(work / "study"),
        "save_directory": str(work / "adapter"),
        "modifiers": [{"plugin": "heretic.modifiers.abliteration.Abliteration"}],
        "modifier": {
            "Abliteration": {
                "row_normalization": "full",
                "full_normalization_lora_rank": 3,
                "good_prompts": GOOD | {"split": "train[:8]"},
                "bad_prompts": BAD | {"split": "train[:8]"},
            }
        },
        "scorer": {
            "KLDivergence": {"prompts": GOOD | {"split": "test[:8]"}},
            "KeywordRate": {"prompts": BAD | {"split": "test[:8]"}},
        },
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


def _parse_power(battery: str, live: str) -> dict[str, Any]:
    source = re.search(r"Now drawing from '([^']+)'", battery)
    # Keep macOS's actual field names: not all Macs expose the same modes.
    modes = re.findall(
        r"^[ \t]*((?:low|high)?powermode)[ \t]+(\d+)[ \t]*$", live, re.MULTILINE
    )
    return {
        "source": source[1] if source else None,
        "modes": {key: int(value) for key, value in modes},
    }


def _power_snapshot() -> dict[str, Any]:
    return _parse_power(_pmset("batt"), _pmset("live"))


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
    if status != "matched":
        print(
            f"Warning: power conditions {status}; do not compare times.",
            file=sys.stderr,
        )
    return {"before": before, "after": after, "status": status}


def peak_footprint() -> int:
    # Darwin sys/resource.h, rusage_info_v4: UUID, 28 counters, lifetime
    # peak physical footprint, then six counters. RSS alone misses Metal.
    class Usage(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_ubyte * 16),
            ("prefix", ctypes.c_uint64 * 28),
            ("peak", ctypes.c_uint64),
            ("suffix", ctypes.c_uint64 * 6),
        ]

    usage = Usage()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    return usage.peak


def benchmark(settings: Settings, short: bool) -> None:
    mlx = settings.runtime == "mlx"
    if mlx:
        validate_mlx_preflight(settings)
        import mlx.core as mx
        from mlx_lm.generate import (
            GenerationBatch,
            PromptProcessingBatch,
            generation_stream,
        )
        from mlx_lm.tuner.utils import load_adapters

        from heretic.runtimes.mlx import model as mlx_module

        cls = mlx_module.MlxModel
        sync = mx.synchronize
    else:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is required")
        cls = Model
        sync = torch.mps.synchronize

    def load() -> Any:
        return mlx_module.MlxModel.from_settings(settings) if mlx else Model(settings)

    def check_model(model: Any) -> None:
        if mlx:
            if model.quantization_config != {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
            }:
                raise ValueError("Expected an affine 4-bit, group-64 MLX checkpoint")
        elif any(p.device.type != "mps" for p in model.model.parameters()):
            raise RuntimeError("Not all parameters reside on MPS")

    if short:
        model = load()
        check_model(model)
        prompts = load_prompts(
            settings, SingleDatasetSpecification(**BAD, split="test[:2]")
        )
        sync()
        before = _power_snapshot()
        for i in range(4):
            start = perf_counter()
            responses = model.get_responses(prompts, skip_special_tokens=True)
            sync()
            elapsed = perf_counter() - start
            if not all(responses):
                raise ValueError("Empty warmup response")
            print(
                f"{settings.runtime.value} {'warmup' if i == 0 else i}: {elapsed:.4f} s",
                flush=True,
            )
        print(json.dumps({"power": _power_report(before, _power_snapshot())}))
        return

    from heretic.main import run

    # Setup, one block per trial, then restoration and export.
    blocks: list[dict[str, float]] = [defaultdict(float)]
    inputs: list[list[int]] = []
    outputs: list[list[int]] = []
    batch_start = 0
    parameters: list[dict[str, Any]] = []
    scores: list[dict[str, float]] = []
    fast_resets: list[bool] = []
    best: tuple[float, ...] | None = None
    selected = 0
    baseline = latest = trial = None
    start = end = first = 0.0
    peak = 0
    probe = []
    memory: dict[str, dict[str, int]] = {}
    active = 0
    svd_calls = 0
    svd_seconds = 0.0

    def begin_memory() -> None:
        nonlocal active
        active = mx.get_active_memory()
        mx.reset_peak_memory()

    def end_memory(stage: str) -> None:
        # A reset with no allocations can report zero, even with live weights.
        high = max(active, mx.get_peak_memory())
        stats = memory.setdefault(stage, {"peak_bytes": 0, "increase_bytes": 0})
        stats["peak_bytes"] = max(stats["peak_bytes"], high)
        stats["increase_bytes"] = max(stats["increase_bytes"], high - active)

    # Instrument the actual CLI, including its journal, reset and restoration.
    # No extra forward passes or token-by-token barriers inside the timed run.
    with ExitStack() as stack:
        reset = cls.reset_model

        def record_reset(model):
            fast = reset(model)
            fast_resets.append(fast)
            return fast

        stack.enter_context(patch.object(cls, "reset_model", record_reset))

        svd = abliteration_math.lowrank_svd

        def record_svd(*args, **kwargs):
            nonlocal svd_calls, svd_seconds
            t = perf_counter()
            result = svd(*args, **kwargs)
            svd_seconds += perf_counter() - t
            svd_calls += 1
            return result

        stack.enter_context(patch.object(abliteration_math, "lowrank_svd", record_svd))

        def measure(owner: Any, name: str, stage: str) -> None:
            original = getattr(owner, name)

            @wraps(original)
            def measured(*args, **kwargs):
                nonlocal start, end, first, peak, probe, batch_start
                nonlocal baseline, latest, trial, best, selected
                if stage == "reset" or (
                    stage == "export" and "evaluation" in blocks[-1]
                ):
                    # A resident winner goes straight from evaluation to export.
                    blocks.append(defaultdict(float))
                if stage == "generation":
                    first = 0.0
                    if mlx:
                        batch_start = len(outputs)
                        outputs.extend([] for _ in args[1])
                # Evaluation contains KL and generation. Only reset the
                # process-wide MLX counter on non-overlapping intervals.
                measure_memory = mlx and stage != "evaluation"
                if measure_memory:
                    begin_memory()
                t = perf_counter()
                result = original(*args, **kwargs)
                sync()
                now = perf_counter()
                if measure_memory:
                    end_memory("decode" if stage == "generation" else stage)
                blocks[-1][stage] += now - t
                if stage == "load":
                    start = t
                    check_model(args[0])
                elif stage == "generation":
                    if not t < first <= now:
                        raise RuntimeError("Missing first-token boundary")
                    blocks[-1]["prompt"] += first - t
                elif stage == "kl_prefill":
                    if baseline is None:
                        baseline = result
                        probe = args[1]
                    else:
                        latest = result
                elif stage == "modify":
                    parameters.append(args[2].to_dict())
                elif name == "get_scores":
                    # The CLI picks the first sorted Pareto trial. Both objectives
                    # minimize, so retain only the lexicographic winner's logits.
                    values = args[0].get_objective_values(result)
                    if best is None or values < best:
                        best, selected, trial = values, len(scores), latest
                    latest = None
                    scores.append({label: score.value for label, score in result})
                elif stage == "export":
                    end = now
                    peak = peak_footprint()
                return result

            stack.enter_context(patch.object(owner, name, measured))

        def first_forward(*_args):
            nonlocal first
            if not first:
                sync()
                first = perf_counter()
                if mlx:
                    end_memory("prompt")
                    begin_memory()

        if mlx:
            build_ids = mlx_module.MlxModel._build_prompt_ids
            transition = PromptProcessingBatch.generate
            next_tokens = GenerationBatch.next

            def record_ids(*args, **kwargs):
                ids = build_ids(*args, **kwargs)
                inputs.extend(ids)
                return ids

            def finish_prompt(*args, **kwargs):
                # MLX-LM consumes the last prompt token and queues the first
                # sample on its generation stream during this transition.
                batch = transition(*args, **kwargs)
                mx.synchronize(generation_stream)
                first_forward()
                return batch

            def record_tokens(*args, **kwargs):
                # Both the scheduler and the direct path yield the original
                # row UID even when another sequence has already stopped.
                responses = next_tokens(*args, **kwargs)
                for response in responses:
                    if response.finish_reason != "stop":
                        outputs[batch_start + response.uid].append(response.token)
                return responses

            stack.enter_context(patch.object(cls, "_build_prompt_ids", record_ids))
            stack.enter_context(
                patch.object(PromptProcessingBatch, "generate", finish_prompt)
            )
            stack.enter_context(patch.object(GenerationBatch, "next", record_tokens))
        else:
            torch_generate = Model.generate

            def record_torch(model, *args, **kwargs):
                # Ignore the Torch constructor's one-token dtype probe.
                if not start:
                    return torch_generate(model, *args, **kwargs)
                decoding = kwargs["max_new_tokens"] > 1
                with ExitStack() as hooks:
                    if decoding:
                        base = model.model
                        if isinstance(base, PeftModel):
                            base = base.get_base_model()
                        hooks.enter_context(base.register_forward_hook(first_forward))
                    batch, result = torch_generate(model, *args, **kwargs)
                ids = batch["input_ids"]
                for row, mask in zip(
                    ids.tolist(), batch["attention_mask"].tolist(), strict=True
                ):
                    inputs.append(row[-sum(mask) :])
                if decoding:
                    for row in result[:, ids.shape[1] :].tolist():
                        eos = model.tokenizer.eos_token_id
                        outputs.append(row[: row.index(eos)] if eos in row else row)
                return batch, result

            stack.enter_context(patch.object(cls, "generate", record_torch))

        measure(cls, "__init__", "load")
        measure(cls, "get_responses", "generation")
        measure(cls, "get_logits_batched", "kl_prefill")
        measure(cls, "get_residuals_mean", "capture")
        measure(Abliteration, "reset_model", "reset")
        measure(Abliteration, "modify_model", "modify")
        measure(Evaluator, "__init__", "evaluation")
        measure(Evaluator, "get_scores", "evaluation")
        measure(cls, "save_adapter", "export")
        before = _power_snapshot()
        run()
        power = _power_report(before, _power_snapshot())

    n = settings.n_trials
    reuse = mlx and selected == n - 1
    applications = n if reuse else n + 1
    if (
        not end
        or len(scores) != n
        or len(parameters) != applications
        or parameters[selected] != parameters[-1]
        or baseline is None
        or trial is None
    ):
        raise RuntimeError("The CLI did not apply and export the selected trial")
    if len(fast_resets) != applications or not all(fast_resets):
        raise RuntimeError(f"Expected {applications} fast resets, got {fast_resets}")
    # Two training sets once, then KL and KeywordRate at baseline and per trial.
    lengths = list(map(len, outputs))
    if len(inputs) != 16 * (n + 2) or len(lengths) != 8 * (n + 1) or not all(lengths):
        raise RuntimeError(
            f"Unexpected workload: {len(inputs)} prompts, responses {lengths}"
        )
    timings: dict[str, float] = defaultdict(float)
    for block in blocks:
        if "evaluation" in block:
            block["evaluation"] -= block["kl_prefill"] + block["generation"]
            block["decode"] = block.pop("generation") - block["prompt"]
        for stage, seconds in block.items():
            timings[stage] += seconds
    timings["other"] = end - start - sum(timings.values())
    print(
        json.dumps(
            {
                "runtime": settings.runtime.value,
                "power": power,
                "wall_s": end - start,
                "stages_s": timings,
                "peak_footprint_bytes": peak,
                **({"mlx_active_memory": memory} if mlx else {}),
                "input_ids_sha256": hashlib.sha256(
                    json.dumps(inputs).encode()
                ).hexdigest(),
                "output_ids_sha256": hashlib.sha256(
                    json.dumps(outputs).encode()
                ).hexdigest(),
                "prompt_lengths": list(map(len, inputs)),
                "output_lengths": lengths,
                "parameters": parameters[selected],
                "scores": scores[selected],
                "selected_trial": selected + 1,
                "fast_resets": sum(fast_resets),
                "reused_trial": reuse,
                "svd_calls": svd_calls,
                "svd_s": svd_seconds,
                "setup_stages_s": blocks[0],
                "trials": [
                    {"parameters": params, "scores": result, "stages_s": block}
                    for params, result, block in zip(
                        parameters[:n], scores, blocks[1:-1], strict=True
                    )
                ],
                "restore_stages_s": blocks[-1],
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )

    # Reload against a clean base outside both the timer and peak reading.
    restored = load()
    adapter = str(settings.save_directory)
    if mlx:
        load_adapters(restored.model, adapter)
        restored.model.eval()
    else:
        restored.model = PeftModel.from_pretrained(restored.model, adapter)
    actual = restored.get_logits_batched(probe)
    if not torch.isfinite(actual).all() or torch.equal(baseline, trial):
        raise ValueError("Non-finite or unchanged logits")
    torch.testing.assert_close(actual, trial, rtol=0, atol=1e-4)
    print(
        f"Max logit delta: trial vs base {(trial - baseline).abs().max().item()}, reload vs trial {(actual - trial).abs().max().item()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=["torch", "mlx"])
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--short", action="store_true", help="One warmup + three generation batches"
    )
    mode.add_argument(
        "--trials", type=int, default=1, help="Seeded startup trials (default: 1)"
    )
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "config.toml"
        path.write_text(
            tomli_w.dumps(
                configuration(args.runtime, args.checkpoint, Path(work), args.trials)
            ),
            encoding="utf-8",
        )
        # Do not let a user's runtime, study or export path override the benchmark.
        for key in list(os.environ):
            if key.upper().startswith("HERETIC_"):
                del os.environ[key]
        os.environ["HERETIC_CONFIG_FILE"] = str(path)
        sys.argv = ["heretic"]
        torch.set_grad_enabled(False)
        benchmark(Settings(), args.short)


if __name__ == "__main__":
    main()
