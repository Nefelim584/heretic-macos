# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Apple Silicon MPS (Metal) backend."""

import torch

from .base import (
    AcceleratorInfo,
    BackendBase,
    ComputePolicy,
    DeviceInfo,
    DTypePolicy,
    MemoryInfo,
)
from .drivers import get_mps_device_name, get_mps_driver_version


class MpsBackend(BackendBase):
    """Backend for PyTorch's Metal Performance Shaders implementation."""

    name = "Apple Silicon (MPS)"
    kind = "mps"
    device_type = "mps"

    def _empty_cache(self) -> None:
        torch.mps.empty_cache()

    def memory_labels(self) -> tuple[str, str]:
        return ("Allocated MPS memory", "Driver (reserved) MPS memory")

    def memory_info(self) -> MemoryInfo:
        try:
            allocated = torch.mps.current_allocated_memory()
            reserved = torch.mps.driver_allocated_memory()
            recommended = torch.mps.recommended_max_memory()
        except Exception:
            return MemoryInfo()

        return MemoryInfo(
            allocated=allocated,
            reserved=reserved,
            recommended=recommended,
        )

    def default_max_memory(
        self,
        user_value: dict[str, str] | None,
    ) -> dict[str | int, int | str] | None:
        if user_value:
            return None

        try:
            recommended = torch.mps.recommended_max_memory()
        except Exception:
            return None

        resolved: dict[str | int, int | str] = {"mps": int(recommended * 0.9)}
        return resolved

    def _supports_bfloat16(self) -> bool:
        is_macos_or_newer = getattr(
            torch.backends.mps,
            "is_macos_or_newer",
            None,
        )
        if not callable(is_macos_or_newer):
            # Non-macOS builds have no MPS backend; keep the policy permissive.
            return True

        try:
            return bool(is_macos_or_newer(14, 0))
        except Exception:
            return True

    def dtype_policy(self) -> DTypePolicy:
        supports_bfloat16 = self._supports_bfloat16()
        supported = (
            ("auto", "float16", "bfloat16", "float32")
            if supports_bfloat16
            else ("auto", "float16", "float32")
        )

        return DTypePolicy(
            supported=supported,
            auto_dtype=(torch.bfloat16 if supports_bfloat16 else torch.float16),
            fallback_order=supported,
            supports_bfloat16=supports_bfloat16,
            bnb_compute_dtype=(torch.bfloat16 if supports_bfloat16 else torch.float16),
        )

    def supports_dtype(self, dtype: str) -> bool:
        return dtype == "auto" or dtype in self.dtype_policy().supported

    def compute_policy(self) -> ComputePolicy:
        # MPS has no float64 support, and torch.svd_lowrank falls back to CPU
        # very inefficiently when the matrix is too large for Metal.
        return ComputePolicy(
            accumulation_device="cpu",
            lowrank_svd_device="cpu",
            winsorization_device="mps",
        )

    def describe(self) -> AcceleratorInfo:
        vram_gb = None
        try:
            vram_gb = round(torch.mps.recommended_max_memory() / (1024**3), 2)
        except Exception:
            vram_gb = None

        return AcceleratorInfo(
            type="MPS",
            driver_version=get_mps_driver_version(),
            devices=[
                DeviceInfo(
                    name=get_mps_device_name(),
                    vram_gb=vram_gb,
                )
            ],
        )

    def eval_device(self, model: torch.nn.Module) -> str:
        # Use the exact device string (e.g. "mps:0"): lm-eval derives its
        # device from an already-loaded model, which includes the index.
        return str(model.device)
