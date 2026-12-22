# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from heretic import system
from heretic.backends import AcceleratorInfo, BackendBase, DeviceInfo

REPO_ROOT = Path(__file__).resolve().parents[1]

if sys.version_info >= (3, 11):
    tomllib = import_module("tomllib")
else:
    tomllib = import_module("tomli")


class StubBackend(BackendBase):
    name = "Stub"
    kind = "stub"
    device_type = "stub"

    def __init__(self, info: AcceleratorInfo):
        self.info = info

    def describe(self) -> AcceleratorInfo:
        return self.info


def test_macos_config_parses_and_has_mps_defaults() -> None:
    with (REPO_ROOT / "config.macos.toml").open("rb") as file:
        config = tomllib.load(file)

    assert config["runtime"] == "torch"
    assert config["quantization"] == "bnb_4bit"
    assert config["device_map"] == "auto"
    assert config["offload_outputs_to_cpu"] is True
    assert "max_memory" not in config


def test_mps_accelerator_report_includes_capacity_and_16gb_tip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = AcceleratorInfo(
        type="MPS",
        driver_version="26.7.3",
        devices=[DeviceInfo(name="Apple M1 Pro", vram_gb=11.84)],
    )
    monkeypatch.setattr(system, "get_backend", lambda: StubBackend(info))
    monkeypatch.setattr(
        system,
        "virtual_memory",
        lambda: SimpleNamespace(total=16 * 1024**3),
    )

    report = system.get_accelerator_info()

    assert "Metal recommended working set" in report
    assert "11.84 GB" in report
    assert "bnb_4bit" in report
    assert "Apple M1 Pro" in report


def test_mps_accelerator_report_skips_tip_on_large_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = AcceleratorInfo(
        type="MPS",
        devices=[DeviceInfo(name="Apple M3 Max", vram_gb=48.0)],
    )
    monkeypatch.setattr(system, "get_backend", lambda: StubBackend(info))
    monkeypatch.setattr(
        system,
        "virtual_memory",
        lambda: SimpleNamespace(total=64 * 1024**3),
    )

    report = system.get_accelerator_info()

    assert "Metal recommended working set" in report
    assert "Tip:" not in report
