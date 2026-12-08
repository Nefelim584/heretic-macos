# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "heretic"

FORBIDDEN_PATTERNS = (
    "torch.cuda",
    "torch.mps",
    "torch.xpu",
    "torch.mlu",
    "torch.sdaa",
    "torch.musa",
    "torch.npu",
    "is_xpu_available",
    "is_mlu_available",
    "is_sdaa_available",
    "is_musa_available",
    "is_npu_available",
)


def test_device_specific_code_stays_in_backends() -> None:
    violations: list[str] = []

    for path in SRC_ROOT.rglob("*.py"):
        if "backends" in path.parts:
            continue

        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            for pattern in FORBIDDEN_PATTERNS:
                if pattern in line:
                    relative = path.relative_to(SRC_ROOT.parent.parent)
                    violations.append(f"{relative}:{line_number}: {pattern}")

    assert not violations, (
        "Device-specific code must live in src/heretic/backends/:\n"
        + "\n".join(violations)
    )
