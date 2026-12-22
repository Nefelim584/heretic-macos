# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
import types
from pathlib import Path
from unittest.mock import patch

from hash_files import (
    KNOWN_HASH_LABELS,
    discover_hash_files,
    hash_file_label,
    load_valid_hashes,
)
from run_mlx_tests import (
    MLX_E2E_DIRECTORY,
    MLX_HASH_FILENAME,
    check_mlx_metal_available,
    load_mlx_hashes,
)

TESTS_DIRECTORY = Path(__file__).resolve().parent


def test_discover_hash_files_is_sorted(tmp_path: Path) -> None:
    (tmp_path / "SHA256SUMS.windows").write_text("")
    (tmp_path / "SHA256SUMS.linux").write_text("")

    assert discover_hash_files(tmp_path) == [
        tmp_path / "SHA256SUMS.linux",
        tmp_path / "SHA256SUMS.windows",
    ]


def test_load_valid_hashes_merges_alternatives(tmp_path: Path) -> None:
    windows = tmp_path / "SHA256SUMS.windows"
    windows.write_text("aaa *model.safetensors\nbbb *config.json\n")
    linux = tmp_path / "SHA256SUMS.linux"
    linux.write_text("ccc *model.safetensors\n")

    valid = load_valid_hashes([windows, linux])

    assert valid == {
        "model.safetensors": {"aaa", "ccc"},
        "config.json": {"bbb"},
    }


def test_a_single_platform_hash_file_is_enough(tmp_path: Path) -> None:
    # No platform-specific file is required; any matching alternative passes.
    windows = tmp_path / "SHA256SUMS.windows"
    windows.write_text("aaa *model.safetensors\n")

    assert load_valid_hashes([windows]) == {
        "model.safetensors": {"aaa"},
    }


def test_known_labels_cover_existing_hash_files() -> None:
    for test_directory in TESTS_DIRECTORY.iterdir():
        if not (test_directory / "config.toml").is_file():
            continue

        hash_files = discover_hash_files(test_directory)
        assert hash_files, f"{test_directory.name} has no hash files"

        for hash_file in hash_files:
            assert hash_file_label(hash_file) in KNOWN_HASH_LABELS


def test_macos_hash_files_are_all_or_none() -> None:
    test_directories = [
        path
        for path in TESTS_DIRECTORY.iterdir()
        if path.is_dir() and (path / "config.toml").is_file()
    ]
    macos_files = [
        path for path in test_directories if (path / "SHA256SUMS.macos").is_file()
    ]

    # After the first macOS hash file is committed, every e2e directory must
    # have one. This prevents a partial MPS set from being mistaken for a
    # complete platform baseline.
    assert not macos_files or len(macos_files) == len(test_directories)


def test_mlx_e2e_is_isolated_from_torch_runner_and_macos_set() -> None:
    # MLX e2e scenarios must live outside tests/*/config.toml so the Torch
    # runner (tests/run_tests.py) and .macos completeness checks never see them.
    assert MLX_E2E_DIRECTORY.is_dir()
    assert not (MLX_E2E_DIRECTORY / "config.toml").exists()
    assert "mlx" not in KNOWN_HASH_LABELS

    scenarios = sorted(
        path
        for path in MLX_E2E_DIRECTORY.iterdir()
        if path.is_dir() and (path / "config.toml").is_file()
    )
    assert scenarios, "Expected at least one MLX e2e scenario under tests/mlx_e2e/"

    for scenario in scenarios:
        config_text = (scenario / "config.toml").read_text(encoding="utf-8")
        assert 'runtime = "mlx"' in config_text
        assert "model_commit =" in config_text
        assert not (scenario / "SHA256SUMS.macos").exists()
        assert not (scenario / "SHA256SUMS.ci").exists()

        hash_file = scenario / MLX_HASH_FILENAME
        assert hash_file.is_file(), f"Missing {MLX_HASH_FILENAME} in {scenario.name}"
        hashes = load_mlx_hashes(hash_file)
        assert hashes, f"Empty {MLX_HASH_FILENAME} in {scenario.name}"


def test_mlx_e2e_runner_gates_on_apple_silicon_and_metal() -> None:
    with (
        patch("run_mlx_tests.sys.platform", "linux"),
        patch("run_mlx_tests.platform.machine", return_value="x86_64"),
    ):
        reason = check_mlx_metal_available()
        assert reason is not None and "Apple Silicon" in reason

    fake_mx = types.SimpleNamespace(
        metal=types.SimpleNamespace(is_available=lambda: False)
    )
    fake_mlx_pkg = types.SimpleNamespace(core=fake_mx)
    with (
        patch("run_mlx_tests.sys.platform", "darwin"),
        patch("run_mlx_tests.platform.machine", return_value="arm64"),
        patch.dict(
            sys.modules,
            {
                "mlx": fake_mlx_pkg,
                "mlx.core": fake_mx,
                "mlx_lm": types.SimpleNamespace(),
            },
        ),
    ):
        reason = check_mlx_metal_available()
        assert reason is not None and "Metal" in reason
