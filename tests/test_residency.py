# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import nn
from torch.nn import Module

import heretic.model as model_module
from heretic.backends import (
    CpuBackend,
    CudaBackend,
    MpsBackend,
    ResidencyReport,
)
from heretic.config import Settings
from heretic.model import check_model_resident, get_residency_report


def _settings(device_map: str) -> Settings:
    return cast(Settings, SimpleNamespace(device_map=device_map))


class _DeviceMapLinear(nn.Linear):
    hf_device_map: dict[str, str]


def test_residency_report_all_cpu() -> None:
    report = ResidencyReport(cpu_parameters=["a", "b"])

    assert report.all_cpu
    assert not report.partially_offloaded


def test_residency_report_partial_and_disk_are_not_all_cpu() -> None:
    assert not ResidencyReport(
        cpu_parameters=["a"],
        accelerator_parameters=["b"],
    ).all_cpu
    assert not ResidencyReport(
        cpu_parameters=["a"],
        disk_modules=["layer"],
    ).all_cpu
    assert ResidencyReport(
        cpu_parameters=["a"],
        accelerator_parameters=["b"],
    ).partially_offloaded


def test_get_residency_report_classifies_cpu_parameters() -> None:
    model = nn.Linear(4, 4)

    report = get_residency_report(model, CpuBackend())

    assert len(report.cpu_parameters) == 2
    assert report.all_cpu
    assert not report.meta_parameters
    assert not report.disk_modules


def test_get_residency_report_detects_meta_parameters() -> None:
    model = nn.Linear(4, 4, device="meta")

    report = get_residency_report(model, CpuBackend())

    assert len(report.meta_parameters) == 2
    assert not report.all_cpu


def test_get_residency_report_reads_hf_device_map() -> None:
    model = _DeviceMapLinear(4, 4)
    model.hf_device_map = {"": "cpu", "layer": "disk"}

    report = get_residency_report(model, CpuBackend())

    assert report.cpu_modules == [""]
    assert report.disk_modules == ["layer"]
    assert report.device_map == {"": "cpu", "layer": "disk"}


def test_get_residency_report_finds_wrapped_device_map() -> None:
    inner = _DeviceMapLinear(4, 4)
    inner.hf_device_map = {"": "cpu"}
    wrapper = SimpleNamespace(
        named_parameters=inner.named_parameters,
        base_model=SimpleNamespace(model=inner),
    )

    report = get_residency_report(cast(Module, wrapper), CpuBackend())

    assert report.cpu_modules == [""]


def test_all_cpu_placement_is_allowed() -> None:
    model = nn.Linear(4, 4)

    report = check_model_resident(
        model,
        _settings("auto"),
        MpsBackend(),
    )

    assert report.all_cpu


def test_meta_placement_raises_with_mps_remedies() -> None:
    model = nn.Linear(4, 4, device="meta")

    with pytest.raises(Exception) as exc_info:
        check_model_resident(
            model,
            _settings("auto"),
            MpsBackend(),
        )

    message = str(exc_info.value)
    assert "does not fit" in message
    assert "max_memory" in message
    assert "bnb_4bit" in message
    assert "unified memory" in message


def test_meta_placement_raises_with_cuda_remedies() -> None:
    model = nn.Linear(4, 4, device="meta")

    with pytest.raises(Exception) as exc_info:
        check_model_resident(
            model,
            _settings("auto"),
            CudaBackend(),
        )

    message = str(exc_info.value)
    assert "Free up memory" in message
    assert "device_map/max_memory" in message


def test_disk_placement_raises() -> None:
    model = _DeviceMapLinear(4, 4)
    model.hf_device_map = {"": "disk"}

    with pytest.raises(Exception, match="offloaded to disk"):
        check_model_resident(
            model,
            _settings("auto"),
            CpuBackend(),
        )


def test_partial_offload_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = ResidencyReport(
        cpu_parameters=["a"],
        accelerator_parameters=["b"],
    )
    monkeypatch.setattr(
        model_module,
        "get_residency_report",
        lambda model, backend: report,
    )

    with pytest.raises(Exception, match="partially offloaded"):
        check_model_resident(
            nn.Linear(1, 1),
            _settings("auto"),
            CpuBackend(),
        )


def test_partial_offload_is_allowed_for_explicit_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = ResidencyReport(
        cpu_parameters=["a"],
        accelerator_parameters=["b"],
    )
    monkeypatch.setattr(
        model_module,
        "get_residency_report",
        lambda model, backend: report,
    )

    result = check_model_resident(
        nn.Linear(1, 1),
        _settings("cpu"),
        CpuBackend(),
    )

    assert result is report


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
def test_real_mps_cpu_split_is_detected() -> None:
    model = nn.Sequential(
        nn.Linear(4, 4).to("mps"),
        nn.Linear(4, 4),
    )

    report = get_residency_report(model, MpsBackend())

    assert report.cpu_parameters
    assert report.accelerator_parameters
    assert report.partially_offloaded

    with pytest.raises(Exception, match="partially offloaded"):
        check_model_resident(
            model,
            _settings("auto"),
            MpsBackend(),
        )
