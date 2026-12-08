# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Discovery and parsing of reproducibility hash files.

Every ``SHA256SUMS.*`` file in a test directory is an alternative source of
valid hashes. No platform-specific file is required: a run passes if its output
matches any hash from any file.
"""

from collections.abc import Iterable
from pathlib import Path

HASH_FILE_PATTERN = "SHA256SUMS.*"
KNOWN_HASH_LABELS = frozenset({"ci", "ci2", "ci3", "ci4", "linux", "windows", "macos"})


def discover_hash_files(test_directory: Path) -> list[Path]:
    """Return all hash files in a test directory in a stable order."""

    return sorted(test_directory.glob(HASH_FILE_PATTERN))


def hash_file_label(hash_file: Path) -> str:
    """Return the platform label of a ``SHA256SUMS.<label>`` file."""

    return hash_file.name.removeprefix("SHA256SUMS.")


def load_valid_hashes(hash_files: Iterable[Path]) -> dict[str, set[str]]:
    """Merge all hash files into ``{filename: {sha256, ...}}``.

    Duplicate filenames across files are merged, so a run can match any
    platform's recorded output. No individual hash file is mandatory.
    """

    valid_hashes: dict[str, set[str]] = {}

    for hash_file in hash_files:
        with open(hash_file, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    sha256, filename = line.split()
                    filename = filename.removeprefix("*")

                    if filename not in valid_hashes:
                        valid_hashes[filename] = set()

                    valid_hashes[filename].add(sha256.lower())

    return valid_hashes
