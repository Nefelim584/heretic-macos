# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Generic backend for PyTorch accelerators exposed as ``torch.<name>``."""

from typing import Any

import torch

from .base import (
    AcceleratorInfo,
    BackendBase,
    ComputePolicy,
    DeviceInfo,
    DTypePolicy,
    MemoryInfo,
)
from .drivers import get_npu_driver_version, get_xpu_driver_version


class GenericTorchBackend(BackendBase):
    """Backend for XPU, MLU, SDAA, MUSA, and NPU devices.

    These accelerators are detected through Accelerate and expose their APIs as
    ``torch.xpu``, ``torch.mlu``, and so on. Their diagnostics differ, so the
    backend accepts a display name and an optional API label.
    """

    def __init__(
        self,
        kind: str,
        name: str,
        module_name: str,
        api_name: str | None = None,
    ):
        self.kind = kind
        self.name = name
        self.module_name = module_name
        self.device_type = module_name
        self.api_name = api_name

    @property
    def module(self) -> Any:
        return getattr(torch, self.module_name, None)

    def _empty_cache(self) -> None:
        empty_cache = getattr(self.module, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()

    def memory_labels(self) -> tuple[str, str] | None:
        if self.kind == "xpu":
            return ("Allocated XPU memory", "Reserved XPU memory")
        return None

    def memory_info(self) -> MemoryInfo:
        module = self.module
        if module is None:
            return MemoryInfo()

        try:
            count = module.device_count()
            allocated = sum(module.memory_allocated(i) for i in range(count))
            reserved = sum(module.memory_reserved(i) for i in range(count))
        except Exception:
            return MemoryInfo()

        total = 0
        for i in range(count):
            try:
                device_total = module.get_device_properties(i).total_memory
            except Exception:
                device_total = 0
            total += device_total

        return MemoryInfo(
            allocated=allocated,
            reserved=reserved,
            total=total or None,
        )

    def dtype_policy(self) -> DTypePolicy:
        return DTypePolicy()

    def compute_policy(self) -> ComputePolicy:
        return ComputePolicy(
            accumulation_device=self.device_type,
            lowrank_svd_device=self.device_type,
            winsorization_device=self.device_type,
        )

    def describe(self) -> AcceleratorInfo:
        module = self.module
        devices: list[DeviceInfo] = []

        # Multi-NPU is less common and the current diagnostics report no devices.
        if module is not None and self.kind != "npu":
            try:
                count = module.device_count()
            except Exception:
                count = 0

            for i in range(count):
                try:
                    name = module.get_device_name(i)
                except Exception:
                    name = f"{self.kind.upper()} {i}"

                devices.append(DeviceInfo(name=name))

        api_version = (
            getattr(torch.version, "cann", None) if self.kind == "npu" else None
        )

        if self.kind == "xpu":
            driver_version = get_xpu_driver_version()
        elif self.kind == "npu":
            driver_version = get_npu_driver_version()
        else:
            driver_version = None

        return AcceleratorInfo(
            type=self.kind.upper(),
            api_name=self.api_name,
            api_version=api_version,
            driver_version=driver_version,
            devices=devices,
        )
