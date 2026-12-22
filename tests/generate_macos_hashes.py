# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Generate SHA256SUMS.macos for the end-to-end test models.

Run this on an Apple Silicon Mac with MPS available:

    uv run python tests/generate_macos_hashes.py

The script runs each ``tests/*/config.toml`` scenario with the normal Heretic
CLI, then writes ``SHA256SUMS.macos`` from the resulting ``model/`` directory.
It never modifies ``SHA256SUMS.linux``, ``SHA256SUMS.windows``, or CI hashes.

Model downloads are disabled by default (Hugging Face offline mode). After
explicitly approving downloads, pass ``--allow-downloads``. Use ``--only NAME``
to run a subset of test directories.

MPS output is not expected to be byte-identical to CUDA/CPU output, so these
files must be generated on the same macOS/MPS environment that will be used for
future macOS end-to-end checks.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

TESTS_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = TESTS_DIRECTORY.parent


def get_file_sha256(file_path: Path) -> str:
    hash = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            hash.update(block)
    return hash.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-downloads",
        action="store_true",
        help="Allow Hugging Face model/dataset downloads (disabled by default).",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="NAME",
        help="Run only the named test directory (can be repeated).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if sys.platform != "darwin" or not torch.backends.mps.is_available():
        print(
            "SHA256SUMS.macos must be generated on an Apple Silicon Mac with MPS available.",
            file=sys.stderr,
        )
        return 1

    test_directories = sorted(
        path
        for path in TESTS_DIRECTORY.iterdir()
        if path.is_dir() and (path / "config.toml").is_file()
    )

    if args.only:
        selected = set(args.only)
        test_directories = [path for path in test_directories if path.name in selected]
        missing = selected - {path.name for path in test_directories}
        if missing:
            print(
                f"Unknown test directories: {', '.join(sorted(missing))}",
                file=sys.stderr,
            )
            return 1

    if not test_directories:
        print("No end-to-end test directories found.", file=sys.stderr)
        return 1

    env = os.environ.copy()
    if not args.allow_downloads:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        print(
            "Downloads are disabled. Re-run with --allow-downloads only after "
            "approving model/dataset downloads."
        )

    for test_directory in test_directories:
        print("=" * 60)
        print(f"Running {test_directory.name}")
        print("=" * 60)

        model_directory = test_directory / "model"
        if model_directory.exists():
            shutil.rmtree(model_directory)

        subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(PROJECT_DIRECTORY),
                "--directory",
                str(test_directory),
                "heretic",
                "--runtime",
                "torch",
            ],
            check=True,
            env=env,
        )

        if not model_directory.is_dir():
            print(
                f"Expected output directory {model_directory} was not created.",
                file=sys.stderr,
            )
            return 1

        lines = [
            f"{get_file_sha256(path)} *{path.name}"
            for path in sorted(model_directory.iterdir())
            if path.is_file()
        ]
        if not lines:
            print(f"No output files in {model_directory}.", file=sys.stderr)
            return 1

        output_file = test_directory / "SHA256SUMS.macos"
        output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {output_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
