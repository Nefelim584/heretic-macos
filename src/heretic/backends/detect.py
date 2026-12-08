# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Backend detection and process-wide registry."""

import torch
from accelerate.utils import (
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_sdaa_available,
    is_xpu_available,
)

from .base import Backend
from .cpu import CpuBackend
from .cuda import CudaBackend
from .generic import GenericTorchBackend
from .mps import MpsBackend

_backend: Backend | None = None


def detect_backend() -> Backend:
    """Detect the active backend using the historical Heretic precedence."""

    if torch.cuda.is_available():
        return CudaBackend()

    if is_xpu_available():
        return GenericTorchBackend("xpu", "Intel XPU", "xpu")

    if is_mlu_available():
        return GenericTorchBackend("mlu", "Cambricon MLU", "mlu")

    if is_sdaa_available():
        return GenericTorchBackend("sdaa", "SDAA", "sdaa")

    if is_musa_available():
        return GenericTorchBackend("musa", "Moore Threads MUSA", "musa")

    if is_npu_available():
        return GenericTorchBackend(
            "npu",
            "Huawei NPU",
            "npu",
            api_name="CANN Version",
        )

    if torch.backends.mps.is_available():
        return MpsBackend()

    return CpuBackend()


def get_backend() -> Backend:
    """Return the cached backend, detecting it on first use."""

    global _backend

    if _backend is None:
        _backend = detect_backend()

    return _backend


def reset_backend_for_tests() -> None:
    """Clear the cached backend.

    This is intended for tests and for callers that explicitly want to re-run
    hardware detection after changing the environment.
    """

    global _backend

    _backend = None
