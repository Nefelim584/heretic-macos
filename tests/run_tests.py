# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import subprocess
import sys
from pathlib import Path

from hash_files import discover_hash_files, load_valid_hashes


# TODO: Replace this with hashlib.file_digest when we drop support for Python 3.10.
def get_file_sha256(file_path: str | Path) -> str:
    hash = hashlib.sha256()

    with open(file_path, "rb") as file:
        # Read the file in 64 kB blocks.
        for block in iter(lambda: file.read(65536), b""):
            hash.update(block)

    return hash.hexdigest()


script_directory = Path(__file__).resolve().parent

project_directory = script_directory.parent

# For tracking failures as (test_name, [failed_files]) and successful runs.
failed_tests: list[tuple[str, list[str]]] = []
passed_tests: list[str] = []

for test_directory in script_directory.iterdir():
    if test_directory.is_dir():
        config_file = test_directory / "config.toml"
        hash_files = discover_hash_files(test_directory)

        if config_file.is_file() and hash_files:
            print("#" * 50)
            print(f"Running test {test_directory.name}")
            print("#" * 50)
            print()

            subprocess.run(
                [
                    "uv",
                    "run",
                    "--project",
                    project_directory,
                    "--directory",
                    test_directory,
                    "heretic",
                    "--runtime",
                    "torch",
                ],
                check=True,
            )

            print()

            valid_hashes = load_valid_hashes(hash_files)

            # Track which specific files failed within this test directory.
            failed_files: list[str] = []
            for filename, hashes in valid_hashes.items():
                sha256 = get_file_sha256(test_directory / "model" / filename)

                if sha256.lower() not in hashes:
                    print(
                        f"Test {test_directory.name} has FAILED!\n"
                        f"Output file {filename} doesn't match any valid hash.\n\n"
                        f"Valid hashes:\n"
                        f"{chr(10).join(hashes)}\n\n"
                        f"Actual hash:\n"
                        f"{sha256}\n"
                    )
                    failed_files.append(filename)

            if failed_files:
                failed_tests.append((test_directory.name, failed_files))
            else:
                passed_tests.append(test_directory.name)

if failed_tests:
    print("#" * 50)
    print("Summary of test failures:")
    for test_name, files in failed_tests:
        files_str = ", ".join(files)
        print(f"- {test_name} (failed files: {files_str})")
    print("#" * 50)
    sys.exit("Tests failed.")
else:
    print("All tests passed.")
