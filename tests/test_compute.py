# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
import torch

from heretic.backends import (
    CpuBackend,
    CudaBackend,
    GenericTorchBackend,
    MpsBackend,
    accumulate_residual_sum,
    lowrank_svd,
)


def test_same_device_policies_preserve_input_index() -> None:
    cuda_device = torch.device("cuda:1")
    assert CudaBackend().accumulation_device(cuda_device) == cuda_device
    assert CudaBackend().lowrank_svd_device(cuda_device) == cuda_device

    cpu_device = torch.device("cpu")
    assert CpuBackend().accumulation_device(cpu_device) == cpu_device
    assert CpuBackend().lowrank_svd_device(cpu_device) == cpu_device

    xpu_device = torch.device("xpu:0")
    generic = GenericTorchBackend("xpu", "Intel XPU", "xpu")
    assert generic.accumulation_device(xpu_device) == xpu_device
    assert generic.lowrank_svd_device(xpu_device) == xpu_device


def test_mps_moves_accumulation_and_svd_to_cpu() -> None:
    mps = MpsBackend()
    mps_device = torch.device("mps:0")

    assert mps.accumulation_device(mps_device) == torch.device("cpu")
    assert mps.lowrank_svd_device(mps_device) == torch.device("cpu")
    assert mps.winsorization_device(mps_device) == mps_device


def test_accumulate_residual_sum_on_cpu() -> None:
    tensor = torch.randn(4, 3, 5)

    result = accumulate_residual_sum(tensor, CpuBackend())

    expected = tensor.sum(dim=0, dtype=torch.float64)
    assert result.device.type == "cpu"
    assert result.dtype == torch.float64
    assert torch.equal(result, expected)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
def test_accumulate_residual_sum_on_mps_moves_to_cpu() -> None:
    tensor = torch.randn(4, 3, 5, device="mps")

    result = accumulate_residual_sum(tensor, MpsBackend())

    expected = tensor.cpu().sum(dim=0, dtype=torch.float64)
    assert result.device.type == "cpu"
    assert result.dtype == torch.float64
    assert torch.equal(result, expected)


def test_lowrank_svd_on_cpu_matches_direct_call() -> None:
    tensor = torch.randn(64, 32)

    torch.manual_seed(123)
    expected = torch.svd_lowrank(tensor, q=8, niter=4)

    U, S, V = lowrank_svd(
        tensor,
        q=8,
        niter=4,
        seed=123,
        backend=CpuBackend(),
    )

    assert torch.allclose(U, expected[0])
    assert torch.allclose(S, expected[1])
    assert torch.allclose(V, expected[2])
    assert U.device.type == "cpu"
    assert V.device.type == "cpu"


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available",
)
def test_lowrank_svd_on_mps_returns_results_to_mps() -> None:
    tensor = torch.randn(64, 32, device="mps")

    torch.manual_seed(123)
    expected = torch.svd_lowrank(tensor.cpu(), q=8, niter=4)

    U, S, V = lowrank_svd(
        tensor,
        q=8,
        niter=4,
        seed=123,
        backend=MpsBackend(),
    )

    assert U.device.type == "mps"
    assert S.device.type == "mps"
    assert V.device.type == "mps"

    assert torch.allclose(U.cpu(), expected[0])
    assert torch.allclose(S.cpu(), expected[1])
    assert torch.allclose(V.cpu(), expected[2])
