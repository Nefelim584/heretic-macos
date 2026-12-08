# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""CPU backend."""

import torch

from .base import (
    AcceleratorInfo,
    BackendBase,
    ComputePolicy,
    DTypePolicy,
    MemoryInfo,
)


class CpuBackend(BackendBase):
    """Backend used when no accelerator is available."""

    name = "CPU"
    kind = "cpu"
    device_type = "cpu"

    def memory_info(self) -> MemoryInfo:
        # CPU has no allocator counters; RSS is reported separately.
        return MemoryInfo()

    def dtype_policy(self) -> DTypePolicy:
        return DTypePolicy(supports_bfloat16=True)

    def compute_policy(self) -> ComputePolicy:
        return ComputePolicy(
            accumulation_device="cpu",
            lowrank_svd_device="cpu",
            winsorization_device="cpu",
        )

    def describe(self) -> AcceleratorInfo:
        # Heretic has historically reported no accelerator on CPU-only systems.
        return AcceleratorInfo(type=None)

    def eval_device(self, model: torch.nn.Module) -> str:
        return "cpu"

    def default_device_map(self) -> str:
        return "cpu"
