# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import torch
from accelerate.utils.memory import should_reduce_batch_size

from heretic.backends import CpuBackend, CudaBackend, MpsBackend
from heretic.scorers.bert_classifier import resolve_pipeline_device_map


class FakeModel(torch.nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self._device = torch.device(device)

    @property
    def device(self) -> torch.device:
        return self._device


def test_eval_device_uses_exact_model_device() -> None:
    assert CpuBackend().eval_device(FakeModel("cpu")) == "cpu"
    assert CudaBackend().eval_device(FakeModel("cuda:1")) == "cuda:1"
    assert MpsBackend().eval_device(FakeModel("mps:0")) == "mps:0"
    assert MpsBackend().eval_device(FakeModel("cpu")) == "cpu"


def test_resolve_pipeline_device_map() -> None:
    assert resolve_pipeline_device_map("auto", CpuBackend()) == "cpu"
    assert resolve_pipeline_device_map("auto", CudaBackend()) == "auto"
    assert resolve_pipeline_device_map("auto", MpsBackend()) == "auto"

    explicit: dict[str, int | str] = {"": "cpu"}
    assert resolve_pipeline_device_map(explicit, MpsBackend()) is explicit
    assert resolve_pipeline_device_map("cuda:0", CpuBackend()) == "cuda:0"


def test_accelerate_recognizes_mps_oom() -> None:
    assert should_reduce_batch_size(
        RuntimeError(
            "MPS backend out of memory (MPS allocated: 10.00 GB, other allocations: 1.00 GB)."
        )
    )
    assert not should_reduce_batch_size(RuntimeError("unrelated failure"))
