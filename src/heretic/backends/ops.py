# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Backend-aware numerical operations used by model math."""

import torch
from torch import Tensor

from .base import Backend


def accumulate_residual_sum(tensor: Tensor, backend: Backend) -> Tensor:
    """Sum residuals over the prompt dimension in float64 on CPU.

    On CUDA/CPU this stays on the input device, matching the historical
    behavior. On MPS the input is moved to CPU first because MPS does not
    implement float64.
    """

    target = torch.device(backend.accumulation_device(tensor.device))
    if target != tensor.device:
        tensor = tensor.to(target)

    return tensor.sum(dim=0, dtype=torch.float64).cpu()


def lowrank_svd(
    tensor: Tensor,
    q: int,
    niter: int,
    seed: int,
    backend: Backend,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run randomized low-rank SVD on the backend-preferred device.

    The input is moved only when needed; results are moved back to the input
    device so callers can continue using the tensor locally.
    """

    input_device = tensor.device
    target = torch.device(backend.lowrank_svd_device(input_device))

    work = tensor if target == input_device else tensor.to(target)

    backend.seed(seed)
    U, S, V = torch.svd_lowrank(work, q=q, niter=niter)

    if target != input_device:
        U = U.to(input_device)
        S = S.to(input_device)
        V = V.to(input_device)

    return U, S, V
