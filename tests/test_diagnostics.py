# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from types import SimpleNamespace

import pytest
import torch

from heretic import system
from heretic.backends import (
    AcceleratorInfo,
    BackendBase,
    CpuBackend,
    CudaBackend,
    DeviceInfo,
    GenericTorchBackend,
    MpsBackend,
)


class StubBackend(BackendBase):
    name = "Stub"
    kind = "stub"
    device_type = "stub"

    def __init__(self, info: AcceleratorInfo):
        self.info = info

    def describe(self) -> AcceleratorInfo:
        return self.info


def test_cuda_describe_includes_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        "heretic.backends.cuda.get_nvidia_driver_version",
        lambda: "555.42",
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda index: (1, 8 * (1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Fake GPU")

    info = CudaBackend().describe()

    assert info.type == "CUDA"
    assert info.api_name == "CUDA Version"
    assert info.driver_version == "555.42"
    assert info.devices == [DeviceInfo(name="Fake GPU", vram_gb=8.0)]


def test_rocm_describe_includes_amdgpu_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    monkeypatch.setattr(
        "heretic.backends.cuda.get_amdgpu_driver_version",
        lambda: "ROCm 6.2",
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda index: (1, 16 * (1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Fake AMD")

    info = CudaBackend().describe()

    assert info.type == "ROCm"
    assert info.api_name == "HIP Version"
    assert info.api_version == "6.2.0"
    assert info.driver_version == "ROCm 6.2"
    assert info.devices == [DeviceInfo(name="Fake AMD", vram_gb=16.0)]


def test_mps_describe_includes_chip_and_recommended_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "heretic.backends.mps.get_mps_device_name",
        lambda: "Apple M1 Pro",
    )
    monkeypatch.setattr(
        "heretic.backends.mps.get_mps_driver_version",
        lambda: "26.7.3",
    )
    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(recommended_max_memory=lambda: 8 * (1024**3)),
        raising=False,
    )

    info = MpsBackend().describe()

    assert info.type == "MPS"
    assert info.driver_version == "26.7.3"
    assert info.devices == [DeviceInfo(name="Apple M1 Pro", vram_gb=8.0)]


def test_xpu_describe_includes_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "heretic.backends.generic.get_xpu_driver_version",
        lambda: "1.2.3",
    )

    info = GenericTorchBackend("xpu", "Intel XPU", "xpu").describe()

    assert info.type == "XPU"
    assert info.driver_version == "1.2.3"


def test_npu_describe_includes_cann_and_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "heretic.backends.generic.get_npu_driver_version",
        lambda: "24.1.RC1",
    )
    monkeypatch.setattr(torch.version, "cann", "8.0.0", raising=False)

    info = GenericTorchBackend(
        "npu",
        "Huawei NPU",
        "npu",
        api_name="CANN Version",
    ).describe()

    assert info.type == "NPU"
    assert info.api_name == "CANN Version"
    assert info.api_version == "8.0.0"
    assert info.driver_version == "24.1.RC1"


def test_system_cpu_accelerator_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "get_backend", lambda: CpuBackend())

    assert system.get_accelerator_info_dict() == {"type": None}


def test_system_delegates_accelerator_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = AcceleratorInfo(
        type="TEST",
        api_name="Test API",
        api_version="1.0",
        driver_version="2.0",
        devices=[DeviceInfo(name="Test Device", vram_gb=8.0)],
    )
    monkeypatch.setattr(system, "get_backend", lambda: StubBackend(info))

    assert system.get_accelerator_info_dict() == info.to_dict()
    report = system.get_accelerator_info()
    assert "TEST" in report
    assert "Test Device" in report
    assert "8.00 GB" in report


def test_reproducibility_warning_for_heterogeneous_devices() -> None:
    backend = StubBackend(
        AcceleratorInfo(
            type="TEST",
            devices=[DeviceInfo(name="A"), DeviceInfo(name="B")],
        )
    )

    warning = backend.reproducibility_warning()

    assert "Heterogeneous GPUs" in warning
    assert "non-deterministic" in warning


def test_reproducibility_warning_absent_for_identical_devices() -> None:
    backend = StubBackend(
        AcceleratorInfo(
            type="TEST",
            devices=[DeviceInfo(name="A"), DeviceInfo(name="A")],
        )
    )

    assert backend.reproducibility_warning() == ""
