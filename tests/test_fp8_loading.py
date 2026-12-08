# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from types import SimpleNamespace
from typing import Any, cast

import pytest
from transformers import PretrainedConfig

from heretic.backends import CpuBackend, MpsBackend
from heretic.config import QuantizationMethod
from heretic.model import Model


def make_model(
    backend,
    *,
    quantization: QuantizationMethod = QuantizationMethod.NONE,
    device_map: str | dict[str, int | str] = "auto",
    max_memory: dict[str | int, int | str] | None = None,
    cpu_dequantization: bool = False,
) -> Model:
    # Exercise the real methods without the heavyweight ``Model.__init__``:
    # these tests only read the fields populated below.
    model = object.__new__(Model)
    model.backend = backend
    cast(Any, model).settings = SimpleNamespace(
        model="test/fp8-checkpoint",
        quantization=quantization,
        device_map=device_map,
    )
    model.revision_kwargs = {}
    model.max_memory = max_memory
    model.cpu_dequantization = cpu_dequantization
    return model


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"quantization_config": {"quant_method": "fp8"}}, True),
        ({"quantization_config": {"quant_method": "gptq"}}, False),
        ({}, False),
    ],
)
def test_detects_fp8_config_on_mps(
    monkeypatch: pytest.MonkeyPatch,
    config: dict,
    expected: bool,
) -> None:
    monkeypatch.setattr(
        PretrainedConfig,
        "get_config_dict",
        lambda *args, **kwargs: (config, {}),
    )

    assert make_model(MpsBackend())._requires_cpu_dequantization() is expected


def test_fp8_detection_is_mps_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        PretrainedConfig,
        "get_config_dict",
        lambda *args, **kwargs: (
            {"quantization_config": {"quant_method": "fp8"}},
            {},
        ),
    )

    assert not make_model(CpuBackend())._requires_cpu_dequantization()


def test_fp8_detection_is_disabled_for_bnb_quantization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        PretrainedConfig,
        "get_config_dict",
        lambda *args, **kwargs: (
            {"quantization_config": {"quant_method": "fp8"}},
            {},
        ),
    )

    model = make_model(
        MpsBackend(),
        quantization=QuantizationMethod.BNB_4BIT,
    )
    assert not model._requires_cpu_dequantization()


def test_fp8_load_placement_forces_cpu() -> None:
    model = make_model(
        MpsBackend(),
        max_memory={"mps": 10 * 1024**3},
        cpu_dequantization=True,
    )

    assert model._get_load_placement() == ("cpu", None)


def test_load_placement_preserves_config_without_fp8() -> None:
    model = make_model(
        MpsBackend(),
        device_map="auto",
        max_memory={"mps": 10 * 1024**3},
        cpu_dequantization=False,
    )

    assert model._get_load_placement() == ("auto", {"mps": 10 * 1024**3})
