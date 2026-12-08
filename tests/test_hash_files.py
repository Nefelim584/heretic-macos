# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from pathlib import Path

from hash_files import (
    KNOWN_HASH_LABELS,
    discover_hash_files,
    hash_file_label,
    load_valid_hashes,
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
