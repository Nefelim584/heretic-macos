# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os

import pytest
import torch

from heretic.backends import CpuBackend, MpsBackend
from heretic.model import _configure_mps_loading


def test_mps_disables_async_weight_loading_before_torch_215(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "__version__", "2.14.1")
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising=False)

    _configure_mps_loading(MpsBackend())

    assert os.environ["HF_DEACTIVATE_ASYNC_LOAD"] == "1"


def test_mps_keeps_async_loading_on_torch_215(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising=False)

    _configure_mps_loading(MpsBackend())

    assert "HF_DEACTIVATE_ASYNC_LOAD" not in os.environ


def test_cpu_does_not_set_async_loading_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "__version__", "2.14.1")
    monkeypatch.delenv("HF_DEACTIVATE_ASYNC_LOAD", raising=False)

    _configure_mps_loading(CpuBackend())

    assert "HF_DEACTIVATE_ASYNC_LOAD" not in os.environ
