# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from types import SimpleNamespace

import pytest
import torch

from heretic import system, utils
from heretic.backends import (
    BackendBase,
    CudaBackend,
    GenericTorchBackend,
    MemoryInfo,
    MpsBackend,
    format_bytes,
    resolve_max_memory,
)


class FakeBackend(BackendBase):
    name = "Fake"
    kind = "fake"
    device_type = "fake"

    def __init__(
        self,
        *,
        max_memory: dict[str | int, int | str] | None = None,
        memory: MemoryInfo | None = None,
        labels: tuple[str, str] | None = None,
    ):
        self._max_memory = max_memory
        self._memory = memory or MemoryInfo()
        self._labels = labels
        self.cache_clears = 0

    def _empty_cache(self) -> None:
        self.cache_clears += 1

    def default_max_memory(
        self,
        user_value: dict[str, str] | None,
    ) -> dict[str | int, int | str] | None:
        return self._max_memory

    def memory_info(self) -> MemoryInfo:
        return self._memory

    def memory_labels(self) -> tuple[str, str] | None:
        return self._labels


def test_format_bytes() -> None:
    assert format_bytes(None) == "n/a"
    assert format_bytes(1024**3) == "1.00 GB"
    assert format_bytes(3 * 1024**3 // 2) == "1.50 GB"


def test_resolve_max_memory_keeps_user_values() -> None:
    backend = FakeBackend(max_memory={"fake": 1})

    resolved = resolve_max_memory(
        {"0": "20GB", "cpu": "64GB"},
        backend,
    )

    assert resolved == {0: "20GB", "cpu": "64GB"}


@pytest.mark.parametrize("user_value", [None, {}])
def test_resolve_max_memory_uses_backend_default(
    user_value: dict[str, str] | None,
) -> None:
    backend = FakeBackend(max_memory={"fake": 1})

    assert resolve_max_memory(user_value, backend) == {"fake": 1}


def test_mps_default_max_memory_uses_ninety_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(recommended_max_memory=lambda: 100 * 1024**3),
        raising=False,
    )

    assert MpsBackend().default_max_memory(None) == {"mps": 90 * 1024**3}


def test_mps_default_max_memory_respects_user_override() -> None:
    assert MpsBackend().default_max_memory({"0": "10GB"}) is None


def test_empty_cache_collects_garbage_around_backend_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class RecordingBackend(FakeBackend):
        def _empty_cache(self) -> None:
            events.append("cache")

    monkeypatch.setattr(
        "heretic.backends.base.gc.collect",
        lambda: events.append("gc"),
    )

    RecordingBackend().empty_cache()

    assert events == ["gc", "cache", "gc"]


def test_system_empty_cache_delegates_to_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeBackend()
    monkeypatch.setattr(system, "get_backend", lambda: backend)
    monkeypatch.setattr("heretic.backends.base.gc.collect", lambda: None)

    system.empty_cache()

    assert backend.cache_clears == 1


def test_memory_labels_preserve_existing_output() -> None:
    assert CudaBackend().memory_labels() == (
        "Allocated GPU VRAM",
        "Reserved GPU VRAM",
    )
    assert MpsBackend().memory_labels() == (
        "Allocated MPS memory",
        "Driver (reserved) MPS memory",
    )
    assert GenericTorchBackend("xpu", "Intel XPU", "xpu").memory_labels() == (
        "Allocated XPU memory",
        "Reserved XPU memory",
    )
    assert GenericTorchBackend("mlu", "Cambricon MLU", "mlu").memory_labels() is None


def test_print_memory_usage_uses_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeBackend(
        memory=MemoryInfo(
            allocated=1024**3,
            reserved=2 * 1024**3,
        ),
        labels=("Allocated Test", "Reserved Test"),
    )
    messages: list[str] = []

    monkeypatch.setattr(utils, "get_backend", lambda: backend)
    monkeypatch.setattr(utils, "print", lambda message: messages.append(message))
    monkeypatch.setattr(
        utils,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=3 * 1024**3)),
    )

    utils.print_memory_usage()

    assert messages == [
        "[grey50]Resident system RAM: [bold]3.00 GB[/][/]",
        "[grey50]Allocated Test: [bold]1.00 GB[/][/]",
        "[grey50]Reserved Test: [bold]2.00 GB[/][/]",
    ]


def test_print_memory_usage_skips_unknown_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeBackend(
        memory=MemoryInfo(),
        labels=("Allocated Test", "Reserved Test"),
    )
    messages: list[str] = []

    monkeypatch.setattr(utils, "get_backend", lambda: backend)
    monkeypatch.setattr(utils, "print", lambda message: messages.append(message))
    monkeypatch.setattr(
        utils,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024**3)),
    )

    utils.print_memory_usage()

    assert messages == ["[grey50]Resident system RAM: [bold]1.00 GB[/][/]"]
