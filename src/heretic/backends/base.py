# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Backend-independent device, memory, dtype, and compute policies.

This module deliberately does not import any other ``heretic`` module. Backends
must stay usable from low-level code (model loading, modifiers, diagnostics)
without creating circular imports.
"""

import gc
from dataclasses import dataclass, field
from enum import Enum
from importlib.util import find_spec
from typing import Any, Protocol, runtime_checkable

import torch

DEFAULT_DTYPE_ORDER: tuple[str, ...] = (
    "auto",
    "float16",
    "bfloat16",
    "float32",
)


@dataclass(frozen=True)
class DeviceInfo:
    """A single accelerator device."""

    name: str
    vram_gb: float | None = None


@dataclass
class AcceleratorInfo:
    """Accelerator information in the shape used by the reproduce metadata."""

    type: str | None
    api_name: str | None = None
    api_version: str | None = None
    driver_version: str | None = None
    devices: list[DeviceInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return the legacy ``get_accelerator_info_dict`` representation."""

        devices: list[dict[str, Any]] = []
        for device in self.devices:
            entry: dict[str, Any] = {"name": device.name}
            if device.vram_gb is not None:
                entry["vram_gb"] = device.vram_gb
            devices.append(entry)

        return {
            "type": self.type,
            "api_name": self.api_name,
            "api_version": self.api_version,
            "driver_version": self.driver_version,
            "devices": devices,
        }


@dataclass(frozen=True)
class MemoryInfo:
    """Memory counters reported by a backend.

    Values are in bytes. Fields that do not apply to a backend are ``None``.
    """

    allocated: int | None = None
    reserved: int | None = None
    recommended: int | None = None
    total: int | None = None


def format_bytes(size_in_bytes: int | None) -> str:
    """Format a byte count for diagnostics."""

    if size_in_bytes is None:
        return "n/a"
    return f"{size_in_bytes / (1024**3):.2f} GB"


class DeviceClass(str, Enum):
    """Classification of a tensor device or an offload target."""

    ACCELERATOR = "accelerator"
    CPU = "cpu"
    DISK = "disk"
    META = "meta"
    UNKNOWN = "unknown"


@dataclass
class ResidencyReport:
    """Where a model's parameters and modules actually live."""

    cpu_parameters: list[str] = field(default_factory=list)
    accelerator_parameters: list[str] = field(default_factory=list)
    meta_parameters: list[str] = field(default_factory=list)
    unknown_parameters: list[str] = field(default_factory=list)
    cpu_modules: list[str] = field(default_factory=list)
    disk_modules: list[str] = field(default_factory=list)
    device_map: dict[str, Any] | None = None

    @property
    def all_cpu(self) -> bool:
        """Whether every parameter is resident on CPU."""

        return bool(self.cpu_parameters) and not (
            self.accelerator_parameters
            or self.meta_parameters
            or self.unknown_parameters
            or self.disk_modules
        )

    @property
    def partially_offloaded(self) -> bool:
        """Whether parameters are split between CPU and an accelerator."""

        return bool(self.cpu_parameters) and bool(self.accelerator_parameters)


@dataclass(frozen=True)
class DTypePolicy:
    """Dtypes a backend can load and the bnb compute dtype it should use."""

    supported: tuple[str, ...] = DEFAULT_DTYPE_ORDER
    auto_dtype: torch.dtype | None = None
    fallback_order: tuple[str, ...] = DEFAULT_DTYPE_ORDER
    supports_bfloat16: bool = True
    bnb_compute_dtype: torch.dtype | None = torch.bfloat16


@dataclass(frozen=True)
class QuantizationPolicy:
    """Quantization availability and compute dtype for a requested dtype."""

    available: bool
    compute_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class ComputePolicy:
    """Devices on which backend-sensitive numerical operations run."""

    accumulation_device: torch.device | str = "cpu"
    lowrank_svd_device: torch.device | str = "cpu"
    winsorization_device: torch.device | str = "cpu"


def resolve_compute_dtype(
    dtype: str,
    default: torch.dtype = torch.bfloat16,
) -> torch.dtype:
    """Resolve a bnb compute dtype from a config dtype string.

    ``auto`` keeps the historical Heretic behavior (bfloat16). Unknown strings
    fall back to ``default`` instead of raising while a model is being loaded.
    """

    if dtype == "auto":
        return default

    candidate = getattr(torch, dtype, None)
    if isinstance(candidate, torch.dtype):
        return candidate
    return default


def bitsandbytes_available() -> bool:
    """Return whether bitsandbytes is importable without importing it eagerly."""

    return find_spec("bitsandbytes") is not None


@runtime_checkable
class Backend(Protocol):
    """Contract implemented by every device backend."""

    name: str
    kind: str
    device_type: str

    def empty_cache(self) -> None:
        """Release backend allocator cache blocks."""

    def memory_info(self) -> MemoryInfo:
        """Return current memory counters for diagnostics."""

    def memory_labels(self) -> tuple[str, str] | None:
        """Return ``(allocated, reserved)`` labels for ``print_memory_usage``.

        Backends that have no meaningful allocator counters return ``None``.
        """

    def default_max_memory(
        self,
        user_value: dict[str, str] | None,
    ) -> dict[str | int, int | str] | None:
        """Return the effective Accelerate ``max_memory`` map.

        ``user_value`` is the raw TOML setting. Backends may parse it, add
        backend-specific defaults, or return ``None`` to defer to Accelerate.
        """

    def dtype_policy(self) -> DTypePolicy:
        """Return the backend's dtype capabilities and defaults."""

    def normalize_dtype(self, dtype: str) -> str | torch.dtype:
        """Resolve ``auto`` to a concrete dtype when the backend requires it."""

    def supports_dtype(self, dtype: str) -> bool:
        """Return whether the backend can attempt to load ``dtype``."""

    def quantization_policy(self, dtype: str) -> QuantizationPolicy:
        """Return quantization availability and compute dtype for ``dtype``."""

    def accumulation_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        """Device used for high-precision residual accumulation.

        When ``device`` is given, backends whose policy targets the same device
        type return that exact device (preserving indexes such as ``cuda:1``).
        """

    def lowrank_svd_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        """Device used for randomized low-rank SVD."""

    def winsorization_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        """Device used for quantile/winsorization operations."""

    def seed(self, seed: int) -> None:
        """Seed all random number generators relevant to this backend."""

    def describe(self) -> AcceleratorInfo:
        """Return structured accelerator information."""

    def reproducibility_warning(self) -> str:
        """Return a Markdown warning for non-reproducible device layouts."""

    def classify_device(self, device: torch.device | str) -> DeviceClass:
        """Classify a tensor device or offload target."""

    def eval_device(self, model: torch.nn.Module) -> str | None:
        """Return a device string suitable for evaluation harnesses."""

    def default_device_map(self) -> str:
        """Return the default Transformers/Accelerate device map."""


class BackendBase:
    """Default implementations shared by concrete backends.

    Subclasses set ``name``, ``kind``, and ``device_type`` and override only the
    policies that differ. This keeps the backend contract small while avoiding
    duplicated no-op implementations.
    """

    name: str = ""
    kind: str = ""
    device_type: str = ""

    def empty_cache(self) -> None:
        """Collect garbage around the backend-specific cache flush."""

        # Collecting garbage is not an idempotent operation, and to avoid OOM
        # errors, gc.collect() has to be called both before and after emptying
        # the backend cache. See https://github.com/p-e-w/heretic/pull/17.
        gc.collect()
        self._empty_cache()
        gc.collect()

    def _empty_cache(self) -> None:
        """Backend-specific cache flush hook; override in subclasses."""

    def memory_info(self) -> MemoryInfo:
        return MemoryInfo()

    def memory_labels(self) -> tuple[str, str] | None:
        return None

    def default_max_memory(
        self,
        user_value: dict[str, str] | None,
    ) -> dict[str | int, int | str] | None:
        return None

    def dtype_policy(self) -> DTypePolicy:
        return DTypePolicy()

    def normalize_dtype(self, dtype: str) -> str | torch.dtype:
        if dtype == "auto":
            auto_dtype = self.dtype_policy().auto_dtype
            if auto_dtype is not None:
                return auto_dtype
        return dtype

    def supports_dtype(self, dtype: str) -> bool:
        if dtype == "auto":
            return True
        return isinstance(getattr(torch, dtype, None), torch.dtype)

    def quantization_policy(self, dtype: str) -> QuantizationPolicy:
        policy = self.dtype_policy()
        default = policy.bnb_compute_dtype or torch.bfloat16
        compute_dtype = (
            default
            if dtype == "auto"
            else resolve_compute_dtype(dtype, default=default)
        )
        return QuantizationPolicy(
            available=bitsandbytes_available(),
            compute_dtype=compute_dtype,
        )

    def compute_policy(self) -> ComputePolicy:
        return ComputePolicy()

    def _resolve_compute_device(
        self,
        target: torch.device | str,
        device: torch.device | None,
    ) -> torch.device | str:
        if device is None:
            return target

        target_device = torch.device(target)
        if target_device.type == device.type:
            return device
        return target_device

    def accumulation_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        return self._resolve_compute_device(
            self.compute_policy().accumulation_device,
            device,
        )

    def lowrank_svd_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        return self._resolve_compute_device(
            self.compute_policy().lowrank_svd_device,
            device,
        )

    def winsorization_device(
        self,
        device: torch.device | None = None,
    ) -> torch.device | str:
        return self._resolve_compute_device(
            self.compute_policy().winsorization_device,
            device,
        )

    def seed(self, seed: int) -> None:
        # torch.manual_seed covers CPU and all CUDA/MPS/XPU devices exposed by
        # the installed PyTorch build. Backends override this only when they
        # have an additional device-local generator.
        torch.manual_seed(seed)

    def describe(self) -> AcceleratorInfo:
        return AcceleratorInfo(type=None)

    def reproducibility_warning(self) -> str:
        devices = self.describe().devices
        names = {device.name for device in devices}

        if len(devices) > 1 and len(names) > 1:
            return """
> [!WARNING]
> **Heterogeneous GPUs**
>
> This model was generated using multiple non-identical GPUs. When operations are distributed across different GPUs
> (e.g. via `device_map='auto'`), non-deterministic behavior can occur.
>
> Reproducibility *cannot* be guaranteed in this environment.
"""

        return ""

    def classify_device(self, device: torch.device | str) -> DeviceClass:
        device_type = (
            device.type
            if isinstance(device, torch.device)
            else str(device).split(":")[0]
        )

        if device_type == "cpu":
            return DeviceClass.CPU
        if device_type == "meta":
            return DeviceClass.META
        if device_type == "disk":
            return DeviceClass.DISK
        if device_type == self.device_type:
            return DeviceClass.ACCELERATOR
        return DeviceClass.UNKNOWN

    def eval_device(self, model: torch.nn.Module) -> str | None:
        return str(model.device)

    def default_device_map(self) -> str:
        return "auto"
