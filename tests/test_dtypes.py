# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
import torch

from heretic.backends import (
    DEFAULT_DTYPE_ORDER,
    Backend,
    CpuBackend,
    CudaBackend,
    GenericTorchBackend,
    MpsBackend,
)


@pytest.mark.parametrize(
    "backend",
    [
        CpuBackend(),
        CudaBackend(),
        GenericTorchBackend("xpu", "Intel XPU", "xpu"),
    ],
    ids=["cpu", "cuda", "generic"],
)
def test_standard_backends_preserve_dtype_order(backend: Backend) -> None:
    policy = backend.dtype_policy()

    assert policy.supported == DEFAULT_DTYPE_ORDER
    assert policy.fallback_order == DEFAULT_DTYPE_ORDER
    assert policy.auto_dtype is None
    assert policy.bnb_compute_dtype == torch.bfloat16


@pytest.mark.parametrize(
    "backend",
    [
        CpuBackend(),
        CudaBackend(),
        GenericTorchBackend("xpu", "Intel XPU", "xpu"),
    ],
    ids=["cpu", "cuda", "generic"],
)
def test_standard_backends_defer_auto_dtype(backend: Backend) -> None:
    assert backend.normalize_dtype("auto") == "auto"
    assert backend.normalize_dtype("float16") == "float16"


def test_standard_backends_accept_valid_torch_dtypes() -> None:
    assert CpuBackend().supports_dtype("float64")
    assert CudaBackend().supports_dtype("float64")
    assert not CpuBackend().supports_dtype("not_a_dtype")


def test_mps_policy_resolves_auto_and_restricts_dtypes() -> None:
    backend = MpsBackend()
    policy = backend.dtype_policy()

    expected_auto = torch.bfloat16 if policy.supports_bfloat16 else torch.float16

    assert policy.auto_dtype == expected_auto
    assert policy.bnb_compute_dtype == expected_auto
    assert policy.fallback_order == policy.supported
    assert "float16" in policy.supported
    assert "float32" in policy.supported
    assert ("bfloat16" in policy.supported) == policy.supports_bfloat16

    assert backend.normalize_dtype("auto") == expected_auto
    assert backend.normalize_dtype("float32") == "float32"

    assert backend.supports_dtype("auto")
    assert backend.supports_dtype("float16")
    assert backend.supports_dtype("bfloat16") == policy.supports_bfloat16
    assert not backend.supports_dtype("float64")
    assert not backend.supports_dtype("not_a_dtype")


def test_mps_quantization_policy_matches_auto_dtype() -> None:
    backend = MpsBackend()
    policy = backend.dtype_policy()

    assert backend.quantization_policy("auto").compute_dtype == policy.bnb_compute_dtype
    assert backend.quantization_policy("float16").compute_dtype == torch.float16


def test_quantization_policy_uses_requested_compute_dtype() -> None:
    cuda = CudaBackend()

    assert cuda.quantization_policy("auto").compute_dtype == torch.bfloat16
    assert cuda.quantization_policy("float32").compute_dtype == torch.float32
