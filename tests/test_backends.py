# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from collections.abc import Callable, Iterator

import pytest
import torch

import heretic.backends.detect as detect_module
from heretic.backends import (
    DEFAULT_DTYPE_ORDER,
    AcceleratorInfo,
    Backend,
    CpuBackend,
    CudaBackend,
    DeviceClass,
    DeviceInfo,
    GenericTorchBackend,
    MpsBackend,
    reset_backend_for_tests,
)


@pytest.fixture(autouse=True)
def _reset_backend() -> Iterator[None]:
    reset_backend_for_tests()
    yield
    reset_backend_for_tests()


@pytest.fixture
def availability(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    def apply(**flags: bool) -> None:
        values = {
            "cuda": False,
            "xpu": False,
            "mlu": False,
            "sdaa": False,
            "musa": False,
            "npu": False,
            "mps": False,
        }
        values.update(flags)

        monkeypatch.setattr(
            detect_module.torch.cuda,
            "is_available",
            lambda: values["cuda"],
        )
        monkeypatch.setattr(
            detect_module,
            "is_xpu_available",
            lambda: values["xpu"],
        )
        monkeypatch.setattr(
            detect_module,
            "is_mlu_available",
            lambda: values["mlu"],
        )
        monkeypatch.setattr(
            detect_module,
            "is_sdaa_available",
            lambda: values["sdaa"],
        )
        monkeypatch.setattr(
            detect_module,
            "is_musa_available",
            lambda: values["musa"],
        )
        monkeypatch.setattr(
            detect_module,
            "is_npu_available",
            lambda: values["npu"],
        )
        monkeypatch.setattr(
            detect_module.torch.backends.mps,
            "is_available",
            lambda: values["mps"],
        )

    return apply


def test_detects_cpu_when_nothing_is_available(
    availability: Callable[..., None],
) -> None:
    availability()

    backend = detect_module.detect_backend()

    assert isinstance(backend, CpuBackend)
    assert backend.kind == "cpu"


def test_detects_mps(availability: Callable[..., None]) -> None:
    availability(mps=True)

    backend = detect_module.detect_backend()

    assert isinstance(backend, MpsBackend)
    assert backend.kind == "mps"


def test_detects_cuda_before_other_accelerators(
    availability: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    availability(cuda=True, xpu=True, mps=True)

    backend = detect_module.detect_backend()

    assert isinstance(backend, CudaBackend)
    assert backend.kind == "cuda"


def test_detects_xpu_before_mps(availability: Callable[..., None]) -> None:
    availability(xpu=True, mps=True)

    backend = detect_module.detect_backend()

    assert isinstance(backend, GenericTorchBackend)
    assert backend.kind == "xpu"


def test_detects_npu(availability: Callable[..., None]) -> None:
    availability(npu=True, mps=True)

    backend = detect_module.detect_backend()

    assert isinstance(backend, GenericTorchBackend)
    assert backend.kind == "npu"


def test_get_backend_caches_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = CpuBackend()
    calls: list[int] = []

    def fake_detect() -> CpuBackend:
        calls.append(1)
        return sentinel

    monkeypatch.setattr(detect_module, "detect_backend", fake_detect)

    assert detect_module.get_backend() is sentinel
    assert detect_module.get_backend() is sentinel
    assert calls == [1]


def test_reset_backend_for_tests_clears_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detected = iter([CpuBackend(), MpsBackend()])
    monkeypatch.setattr(detect_module, "detect_backend", lambda: next(detected))

    assert isinstance(detect_module.get_backend(), CpuBackend)

    reset_backend_for_tests()

    assert isinstance(detect_module.get_backend(), MpsBackend)


@pytest.mark.parametrize(
    "backend",
    [
        CpuBackend(),
        CudaBackend(),
        MpsBackend(),
        GenericTorchBackend("xpu", "Intel XPU", "xpu"),
    ],
    ids=["cpu", "cuda", "mps", "generic"],
)
def test_all_backends_satisfy_protocol(backend: Backend) -> None:
    assert isinstance(backend, Backend)


def test_identity() -> None:
    cpu = CpuBackend()
    assert (cpu.name, cpu.kind, cpu.device_type) == ("CPU", "cpu", "cpu")

    cuda = CudaBackend()
    expected_kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    assert cuda.kind == expected_kind
    assert cuda.device_type == "cuda"

    mps = MpsBackend()
    assert (mps.kind, mps.device_type) == ("mps", "mps")


def test_dtype_policies() -> None:
    assert CpuBackend().dtype_policy().supported == DEFAULT_DTYPE_ORDER

    mps = MpsBackend()
    assert mps.quantization_policy("auto").compute_dtype == torch.bfloat16
    assert mps.quantization_policy("float16").compute_dtype == torch.float16


def test_compute_policies() -> None:
    mps = MpsBackend()
    assert mps.accumulation_device() == "cpu"
    assert mps.lowrank_svd_device() == "cpu"
    assert mps.winsorization_device() == "mps"

    cuda = CudaBackend()
    assert cuda.accumulation_device() == "cuda"
    assert cuda.lowrank_svd_device() == "cuda"


def test_cpu_default_max_memory_is_none() -> None:
    assert CpuBackend().default_max_memory(None) is None


@pytest.mark.parametrize(
    ("backend", "device", "expected"),
    [
        (CpuBackend(), "cpu", DeviceClass.CPU),
        (CpuBackend(), "meta", DeviceClass.META),
        (CpuBackend(), "disk", DeviceClass.DISK),
        (MpsBackend(), "mps:0", DeviceClass.ACCELERATOR),
        (CudaBackend(), torch.device("cuda:0"), DeviceClass.ACCELERATOR),
        (MpsBackend(), torch.device("cuda:0"), DeviceClass.UNKNOWN),
    ],
)
def test_classify_device(
    backend: Backend,
    device: torch.device | str,
    expected: DeviceClass,
) -> None:
    assert backend.classify_device(device) is expected


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (CpuBackend(), "cpu"),
        (CudaBackend(), "auto"),
        (MpsBackend(), "auto"),
    ],
)
def test_default_device_maps(backend: Backend, expected: str) -> None:
    assert backend.default_device_map() == expected


def test_cpu_describe_preserves_no_accelerator_shape() -> None:
    info = CpuBackend().describe()

    assert info.type is None
    assert info.to_dict() == {
        "type": None,
        "api_name": None,
        "api_version": None,
        "driver_version": None,
        "devices": [],
    }


def test_accelerator_info_to_dict_omits_unknown_vram() -> None:
    info = AcceleratorInfo(
        type="TEST",
        devices=[
            DeviceInfo(name="cpu-like"),
            DeviceInfo(name="gpu-like", vram_gb=8.0),
        ],
    )

    assert info.to_dict()["devices"] == [
        {"name": "cpu-like"},
        {"name": "gpu-like", "vram_gb": 8.0},
    ]


def test_cuda_describe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda index: (1, 8 * (1024**3)),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Fake GPU")

    info = CudaBackend().describe()

    expected_type = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
    assert info.type == expected_type
    assert len(info.devices) == 1
    assert info.devices[0].name == "Fake GPU"
    assert info.devices[0].vram_gb == 8.0


def test_generic_describe() -> None:
    info = GenericTorchBackend("xpu", "Intel XPU", "xpu").describe()

    assert info.type == "XPU"


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
def test_mps_describe() -> None:
    info = MpsBackend().describe()

    assert info.type == "MPS"
    assert info.driver_version
    assert len(info.devices) == 1
    assert (info.devices[0].vram_gb or 0) > 0


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
def test_mps_memory_info() -> None:
    info = MpsBackend().memory_info()

    assert info.allocated is not None
    assert info.reserved is not None
    assert info.recommended is not None
