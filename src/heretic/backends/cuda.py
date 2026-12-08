# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""CUDA and ROCm backend."""

import torch

from .base import (
    AcceleratorInfo,
    BackendBase,
    ComputePolicy,
    DeviceInfo,
    DTypePolicy,
    MemoryInfo,
)
from .drivers import get_amdgpu_driver_version, get_nvidia_driver_version


class CudaBackend(BackendBase):
    """Backend for NVIDIA CUDA and AMD ROCm devices.

    Both APIs are exposed through ``torch.cuda``. They are distinguished by the
    presence of ``torch.version.hip``.
    """

    device_type = "cuda"

    def __init__(self):
        self.is_rocm = getattr(torch.version, "hip", None) is not None
        self.kind = "rocm" if self.is_rocm else "cuda"
        self.name = "AMD ROCm" if self.is_rocm else "NVIDIA CUDA"

    def _empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def memory_labels(self) -> tuple[str, str]:
        return ("Allocated GPU VRAM", "Reserved GPU VRAM")

    def memory_info(self) -> MemoryInfo:
        count = torch.cuda.device_count()
        if count == 0:
            return MemoryInfo()

        allocated = sum(torch.cuda.memory_allocated(i) for i in range(count))
        reserved = sum(torch.cuda.memory_reserved(i) for i in range(count))

        total = 0
        for i in range(count):
            try:
                device_total = torch.cuda.mem_get_info(i)[1]
            except Exception:
                device_total = 0
            total += device_total

        return MemoryInfo(
            allocated=allocated,
            reserved=reserved,
            recommended=total or None,
            total=total or None,
        )

    def dtype_policy(self) -> DTypePolicy:
        try:
            supports_bfloat16 = torch.cuda.is_bf16_supported()
        except Exception:
            supports_bfloat16 = True

        return DTypePolicy(supports_bfloat16=supports_bfloat16)

    def compute_policy(self) -> ComputePolicy:
        return ComputePolicy(
            accumulation_device="cuda",
            lowrank_svd_device="cuda",
            winsorization_device="cuda",
        )

    def seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def eval_device(self, model: torch.nn.Module) -> str:
        return str(model.device)

    def describe(self) -> AcceleratorInfo:
        devices: list[DeviceInfo] = []

        for i in range(torch.cuda.device_count()):
            vram_gb = None
            try:
                vram_gb = round(torch.cuda.mem_get_info(i)[1] / (1024**3), 2)
            except Exception:
                vram_gb = None

            devices.append(
                DeviceInfo(
                    name=torch.cuda.get_device_name(i),
                    vram_gb=vram_gb,
                )
            )

        if self.is_rocm:
            api_name = "HIP Version"
            api_version = getattr(torch.version, "hip", None)
            accelerator_type = "ROCm"
        else:
            api_name = "CUDA Version"
            api_version = torch.version.cuda
            accelerator_type = "CUDA"

        driver_version = (
            get_amdgpu_driver_version() if self.is_rocm else get_nvidia_driver_version()
        )

        return AcceleratorInfo(
            type=accelerator_type,
            api_name=api_name,
            api_version=api_version,
            driver_version=driver_version,
            devices=devices,
        )
