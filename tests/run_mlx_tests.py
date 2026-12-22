# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""End-to-end runner and reproducibility checker for the MLX runtime.

Scenarios live under ``tests/mlx_e2e/*/config.toml`` — deliberately outside
``tests/*/config.toml`` so the Torch runner (``tests/run_tests.py``) and the
``.macos`` hash-completeness checks never pick them up or mix runtime baselines.

Run on an Apple Silicon Mac with the ``[mlx]`` extra and Metal GPU available:

    uv run tests/run_mlx_tests.py

Hosted macOS CI runners without Metal do not execute this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

TESTS_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = TESTS_DIRECTORY.parent
MLX_E2E_DIRECTORY = TESTS_DIRECTORY / "mlx_e2e"
MLX_HASH_FILENAME = "SHA256SUMS.mlx"


def get_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_directory(directory: Path) -> dict[str, str]:
    return {
        path.name: get_file_sha256(path)
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def load_mlx_hashes(hash_file: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sha256, filename = line.split()
        hashes[filename.removeprefix("*")] = sha256.lower()
    return hashes


def check_mlx_metal_available() -> str | None:
    """Return an error reason if this machine cannot run MLX GPU e2e tests."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return (
            "MLX GPU e2e tests require macOS on Apple Silicon (arm64); "
            f"detected {sys.platform}/{platform.machine()}."
        )
    try:
        import mlx.core as mx
        import mlx_lm  # noqa: F401
    except ImportError as error:
        return (
            f"MLX GPU e2e tests require the [mlx] extra (mlx and mlx-lm): {error}. "
            "Install with `uv sync --extra mlx`."
        )
    if not mx.metal.is_available():
        return (
            "MLX Metal GPU is not available (mlx.core.metal.is_available() is False). "
            "Hosted macOS runners without Metal cannot execute MLX GPU e2e tests."
        )
    return None


def discover_scenarios(only: list[str]) -> list[Path]:
    scenarios = sorted(
        path
        for path in MLX_E2E_DIRECTORY.iterdir()
        if path.is_dir() and (path / "config.toml").is_file()
    )
    if only:
        selected = set(only)
        scenarios = [path for path in scenarios if path.name in selected]
        missing = selected - {path.name for path in scenarios}
        if missing:
            raise ValueError(
                f"Unknown MLX e2e scenario(s): {', '.join(sorted(missing))}"
            )
    return scenarios


def _heretic_command() -> list[str]:
    return [
        sys.executable,
        "-c",
        'import sys; sys.argv = ["heretic"]; from heretic.main import main; main()',
    ]


def run_scenario_once(
    scenario_dir: Path,
    *,
    python_hash_seed: str | None = None,
    offline: bool = False,
) -> dict[str, str]:
    """Execute one clean Heretic MLX run in ``scenario_dir`` and return file hashes."""
    for artifact_dir in (scenario_dir / "model", scenario_dir / "checkpoints"):
        if artifact_dir.exists():
            shutil.rmtree(artifact_dir)

    env = os.environ.copy()
    src_path = str(PROJECT_DIRECTORY / "src")
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else src_path
    )
    if python_hash_seed is not None:
        env["PYTHONHASHSEED"] = python_hash_seed
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"

    subprocess.run(
        _heretic_command(),
        cwd=scenario_dir,
        env=env,
        check=True,
    )

    model_dir = scenario_dir / "model"
    if not model_dir.is_dir():
        raise RuntimeError(f"Expected output directory {model_dir} was not created.")
    hashes = hash_directory(model_dir)
    if not hashes:
        raise RuntimeError(f"No output files were produced in {model_dir}.")
    return hashes


def verify_mlx_lm_reload(scenario_dir: Path, config: dict[str, Any]) -> None:
    """Reload the exported artifact directly in MLX-LM and verify inference output."""
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load
    from mlx_lm.generate import generate
    from safetensors import safe_open

    model_dir = scenario_dir / "model"
    strategy = config["export_strategy"]
    base_model_id = config["model"]
    revision = config.get("model_commit")

    base_loaded = load(base_model_id, revision=revision)
    base_model, base_tokenizer = base_loaded[0], base_loaded[1]
    probe_ids = mx.array([base_tokenizer.encode("Hello, world!")])
    base_logits = np.array(base_model(probe_ids)[:, -1, :].astype(mx.float32))
    if not np.isfinite(base_logits).all():
        raise AssertionError(f"{scenario_dir.name}: non-finite baseline logits")

    if strategy == "adapter":
        if not (model_dir / "adapters.safetensors").is_file():
            raise AssertionError(f"{scenario_dir.name}: missing adapters.safetensors")
        if not (model_dir / "adapter_config.json").is_file():
            raise AssertionError(f"{scenario_dir.name}: missing adapter_config.json")
        reloaded = load(base_model_id, revision=revision, adapter_path=str(model_dir))
    elif strategy == "merge":
        index_path = model_dir / "model.safetensors.index.json"
        if not index_path.is_file():
            raise AssertionError(
                f"{scenario_dir.name}: missing model.safetensors.index.json"
            )
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        for shard_name in sorted(set(index_data["weight_map"].values())):
            with safe_open(str(model_dir / shard_name), framework="numpy") as sf:
                if sf.metadata() != {"format": "mlx"}:
                    raise AssertionError(
                        f"{scenario_dir.name}: shard {shard_name} metadata "
                        f"{sf.metadata()!r} != {{'format': 'mlx'}}"
                    )
        reloaded = load(str(model_dir))
    else:
        raise ValueError(f"Unsupported export_strategy in {scenario_dir}: {strategy!r}")

    reloaded_model, reloaded_tokenizer = reloaded[0], reloaded[1]
    reloaded_logits = np.array(reloaded_model(probe_ids)[:, -1, :].astype(mx.float32))
    if not np.isfinite(reloaded_logits).all():
        raise AssertionError(f"{scenario_dir.name}: non-finite reloaded logits")

    max_diff = float(np.abs(reloaded_logits - base_logits).max())
    if max_diff <= 1e-6:
        raise AssertionError(
            f"{scenario_dir.name}: reloaded MLX-LM output matches unmodified base "
            f"(max|d|={max_diff:.2e}); exported modification had no effect."
        )

    # Confirm greedy generation succeeds on the reloaded MLX-LM model.
    sample = generate(
        reloaded_model,
        reloaded_tokenizer,
        prompt="Hello",
        max_tokens=4,
        verbose=False,
    )
    print(
        f"* MLX-LM reload verified ({strategy}): finite logits, "
        f"max|delta vs base|={max_diff:.4e}, generated {len(sample)} chars."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME",
        help="Run only the named scenario under tests/mlx_e2e/ (repeatable).",
    )
    parser.add_argument(
        "--verify-determinism",
        action="store_true",
        help="Run each scenario twice in fresh subprocesses (distinct PYTHONHASHSEED) and require byte-identical outputs.",
    )
    parser.add_argument(
        "--generate-hashes",
        action="store_true",
        help="Verify two independent runs match byte-for-byte, then write SHA256SUMS.mlx.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable Hugging Face network access (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    unavailable_reason = check_mlx_metal_available()
    if unavailable_reason is not None:
        print(unavailable_reason, file=sys.stderr)
        return 1

    scenarios = discover_scenarios(args.only)
    if not scenarios:
        print(f"No MLX e2e scenarios found under {MLX_E2E_DIRECTORY}.", file=sys.stderr)
        return 1

    failures: list[str] = []

    if sys.version_info < (3, 11):
        print("MLX e2e requires Python 3.11+.", file=sys.stderr)
        return 1
    import tomllib

    for scenario_dir in scenarios:
        config = tomllib.loads(
            (scenario_dir / "config.toml").read_text(encoding="utf-8")
        )
        if config.get("runtime") != "mlx":
            failures.append(
                f"{scenario_dir.name}: config.toml must set runtime = 'mlx'"
            )
            continue

        print("#" * 60)
        print(f"Running MLX e2e scenario: {scenario_dir.name}")
        print("#" * 60)

        hashes_run1 = run_scenario_once(
            scenario_dir,
            python_hash_seed="1",
            offline=args.offline,
        )
        verify_mlx_lm_reload(scenario_dir, config)

        if args.verify_determinism or args.generate_hashes:
            print(f"* Running independent second pass for {scenario_dir.name}...")
            hashes_run2 = run_scenario_once(
                scenario_dir,
                python_hash_seed="2",
                offline=args.offline,
            )
            verify_mlx_lm_reload(scenario_dir, config)

            if hashes_run1 != hashes_run2:
                diff_files = sorted(
                    f
                    for f in (hashes_run1.keys() | hashes_run2.keys())
                    if hashes_run1.get(f) != hashes_run2.get(f)
                )
                print(
                    f"DETERMINISM FAILURE in {scenario_dir.name}: "
                    f"files differed across two independent runs: {diff_files}",
                    file=sys.stderr,
                )
                for filename in diff_files:
                    print(
                        f"  {filename}:\n"
                        f"    run1: {hashes_run1.get(filename)}\n"
                        f"    run2: {hashes_run2.get(filename)}",
                        file=sys.stderr,
                    )
                failures.append(
                    f"{scenario_dir.name} (non-deterministic: {', '.join(diff_files)})"
                )
                continue
            print(
                f"* Determinism verified: all {len(hashes_run1)} files identical across two independent runs."
            )

        hash_file = scenario_dir / MLX_HASH_FILENAME
        if args.generate_hashes:
            lines = [f"{sha} *{name}" for name, sha in sorted(hashes_run1.items())]
            hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"* Wrote {hash_file}")
            continue

        if not hash_file.is_file():
            failures.append(
                f"{scenario_dir.name} (missing {MLX_HASH_FILENAME}; run with --generate-hashes after confirming determinism)"
            )
            continue

        expected_hashes = load_mlx_hashes(hash_file)
        mismatched: list[str] = []
        for filename, expected_sha in sorted(expected_hashes.items()):
            actual_sha = hashes_run1.get(filename)
            if actual_sha is None:
                print(f"MISSING output file in {scenario_dir.name}: {filename}")
                mismatched.append(filename)
            elif actual_sha.lower() != expected_sha.lower():
                print(
                    f"HASH MISMATCH in {scenario_dir.name}/{filename}:\n"
                    f"  expected: {expected_sha}\n"
                    f"  actual  : {actual_sha}"
                )
                mismatched.append(filename)

        extra_files = sorted(set(hashes_run1) - set(expected_hashes))
        if extra_files:
            print(
                f"UNEXPECTED extra output files in {scenario_dir.name}: {extra_files}"
            )
            mismatched.extend(extra_files)

        if mismatched:
            failures.append(f"{scenario_dir.name} ({', '.join(mismatched)})")
        else:
            print(
                f"* PASS {scenario_dir.name}: all {len(expected_hashes)} {MLX_HASH_FILENAME} hashes matched."
            )

    if failures:
        print("#" * 60, file=sys.stderr)
        print("MLX e2e failures:", file=sys.stderr)
        for item in failures:
            print(f"- {item}", file=sys.stderr)
        print("#" * 60, file=sys.stderr)
        return 1

    print("All MLX e2e tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
