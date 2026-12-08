# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Accelerate ``max_memory`` resolution."""

from .base import Backend


def resolve_max_memory(
    user_value: dict[str, str] | None,
    backend: Backend,
) -> dict[str | int, int | str] | None:
    """Resolve the effective Accelerate ``max_memory`` map.

    User-supplied values win. Digit-only keys are converted to integers, as
    Accelerate expects device indices for GPU keys. When the user did not set
    ``max_memory``, the backend may provide a platform-specific default (for
    example, 90% of Metal's recommended working set on MPS).
    """

    if user_value:
        resolved: dict[str | int, int | str] = {}
        for key, value in user_value.items():
            resolved[int(key) if key.isdigit() else key] = value
        return resolved

    return backend.default_max_memory(None)
