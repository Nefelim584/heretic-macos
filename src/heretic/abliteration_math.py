# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Shared abliteration math (Torch).

Given a base projection weight and a residual direction, compute the LoRA
factors of the abliteration update in the Torch/PEFT orientation:
``lora_A`` is ``(rank, in_features)`` and ``lora_B`` is ``(out_features, rank)``,
so the effective delta is ``lora_B @ lora_A`` and the forward pass computes
``x @ W.T + x @ (lora_B @ lora_A).T``.

Both runtimes run this exact Torch code: the Torch runtime calls it with the
projection's weight and writes the factors into the PEFT adapter, the MLX
runtime extracts its weight as a float32 Torch tensor and writes the factors
back as ``lora_a = lora_A.T`` / ``lora_b = lora_B.T``.

The randomized low-rank SVD (full row normalization) uses
``torch.svd_lowrank`` on the backend-preferred device with a reseed, so a
repeated trial is independent of RNG history.
"""

import torch
import torch.linalg as LA
import torch.nn.functional as F
from torch import Tensor

from .backends import Backend, lowrank_svd


def compute_abliteration_factors(
    *,
    base_weight: Tensor,
    direction: Tensor,
    weight: float,
    row_normalization: str,
    rank: int,
    seed: int,
    backend: Backend,
) -> tuple[Tensor, Tensor, float | None]:
    """Return the two factors and, for full subspace updates, compression error.

    ``base_weight`` must be a 2-D float32 tensor of shape
    ``(out_features, in_features)``; ``direction`` is a unit vector
    ``(out_features,)`` or an orthonormal basis ``(out_features, k)``.
    ``row_normalization`` is one of ``"none"``, ``"pre"``, or ``"full"``.
    """
    W = base_weight

    if row_normalization == "full":
        if rank > min(W.shape):
            raise ValueError(
                f"LoRA rank {rank} exceeds the smaller projection dimension "
                f"for weight shape {tuple(W.shape)}"
            )
        # Keep a reference to the original weight matrix so we can subtract it later.
        W_org = W

    if row_normalization != "none":
        # Get the row norms.
        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
        # Normalize the weight matrix along the rows.
        W = F.normalize(W, p=2, dim=1)

    if direction.ndim == 1:
        # Keep the original vector product for single-direction abliteration.
        lora_A = (direction @ W).view(1, -1)
        lora_B = (-weight * direction).view(-1, 1)
    else:
        # Factor -weight * Q (Q.T W) without materializing the projector.
        lora_A = direction.T @ W
        lora_B = -weight * direction

    if row_normalization == "pre":
        # Make the LoRA adapter apply to the original weight matrix.
        lora_B = W_row_norms * lora_B
    elif row_normalization == "full":
        # Approximates https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
        # W is a fresh normalized copy. Accumulate the update without a dense delta.
        if lora_A.shape[0] == 1:
            W.addr_(lora_B[:, 0], lora_A[0])
        else:
            W.addmm_(lora_B, lora_A)
        # Normalize the adjusted weight matrix along the rows.
        F.normalize(W, p=2, dim=1, out=W)
        # Restore the original row norms of the weight matrix.
        W.mul_(W_row_norms)
        # Subtract the original matrix to turn W into a delta.
        W.sub_(W_org)
        # Use a low-rank SVD to get an approximation of the matrix.
        U, S, Vh = lowrank_svd(
            W,
            q=2 * rank + 4,
            niter=6,
            seed=seed,
            backend=backend,
        )

        # Truncate it to the part we want to store in the LoRA adapter.
        # Note: svd_lowrank actually returns V, so transpose it to get Vh.
        U = U[:, :rank]
        S = S[:rank]
        Vh = Vh[:, :rank].T
        # Transfer it into the LoRA adapter components. Split the singular values
        # evenly between the two components to keep their norms balanced and avoid
        # potential issues with numerical stability.
        sqrt_S = torch.sqrt(S)
        lora_B = U @ torch.diag(sqrt_S)
        lora_A = torch.diag(sqrt_S) @ Vh

        if direction.ndim == 2:
            # Measure the actual randomized approximation, not the theoretical
            # tail of an exact SVD. Reuse the private delta buffer for the residual.
            norm = LA.vector_norm(W)
            W.addmm_(lora_B, lora_A, alpha=-1)
            error = float(LA.vector_norm(W) / norm) if norm > 0 else 0.0
            return lora_A, lora_B, error
    if row_normalization != "full" and rank != lora_A.shape[0]:
        padding = rank - lora_A.shape[0]
        if padding < 0:
            raise ValueError(
                f"Adapter rank {rank} cannot hold {lora_A.shape[0]} directions"
            )
        lora_A = F.pad(lora_A, (0, 0, 0, padding))
        lora_B = F.pad(lora_B, (0, padding))

    return lora_A, lora_B, None
