# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Device backends for CUDA, ROCm, MPS, CPU, and other PyTorch accelerators.

The package is dependency-light on purpose: it imports PyTorch and Accelerate,
but no other ``heretic`` internals. This keeps it usable from model loading,
modifiers, diagnostics, and tests without circular imports.
"""

from .base import (
    DEFAULT_DTYPE_ORDER,
    AcceleratorInfo,
    Backend,
    BackendBase,
    ComputePolicy,
    DeviceClass,
    DeviceInfo,
    DTypePolicy,
    MemoryInfo,
    QuantizationPolicy,
    ResidencyReport,
    bitsandbytes_available,
    format_bytes,
    resolve_compute_dtype,
)
from .cpu import CpuBackend
from .cuda import CudaBackend
from .detect import detect_backend, get_backend, reset_backend_for_tests
from .generic import GenericTorchBackend
from .memory import resolve_max_memory
from .mps import MpsBackend
from .ops import accumulate_residual_sum, lowrank_svd

__all__ = [
    "DEFAULT_DTYPE_ORDER",
    "AcceleratorInfo",
    "Backend",
    "BackendBase",
    "ComputePolicy",
    "CpuBackend",
    "CudaBackend",
    "DTypePolicy",
    "DeviceClass",
    "DeviceInfo",
    "GenericTorchBackend",
    "MemoryInfo",
    "MpsBackend",
    "QuantizationPolicy",
    "ResidencyReport",
    "accumulate_residual_sum",
    "bitsandbytes_available",
    "detect_backend",
    "format_bytes",
    "get_backend",
    "lowrank_svd",
    "reset_backend_for_tests",
    "resolve_compute_dtype",
    "resolve_max_memory",
]
