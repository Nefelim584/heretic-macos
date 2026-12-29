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

_POST_NORM_FLOOR = 1e-4


def _safe_post_norm_scale(
    post_norm_scale: Tensor,
    *,
    width: int,
    device: torch.device,
) -> Tensor:
    scale = post_norm_scale.detach().to(device=device, dtype=torch.float32)
    if scale.ndim != 1 or scale.shape[0] != width:
        raise ValueError(
            f"post_norm_scale shape {tuple(scale.shape)} does not match width {width}"
        )
    return torch.where(
        scale.abs() < _POST_NORM_FLOOR,
        torch.full_like(scale, _POST_NORM_FLOOR),
        scale,
    )


def compute_abliteration_factors(
    *,
    base_weight: Tensor,
    direction: Tensor,
    weight: float,
    row_normalization: str,
    rank: int,
    seed: int,
    backend: Backend,
    right_direction: Tensor | None = None,
    post_norm_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor, float | None]:
    """Return the two factors and, for full subspace updates, compression error.

    ``base_weight`` must be a 2-D float32 tensor of shape
    ``(out_features, in_features)``; ``direction`` is a left vector
    ``(out_features,)`` or column basis ``(out_features, k)``. When
    ``right_direction`` is provided (same shape as ``direction``), the update
    uses the oblique/weighted projector ``-weight * direction @ right_direction.T``
    instead of the symmetric orthogonal projector ``-weight * direction @ direction.T``.
    When ``post_norm_scale`` (shape ``(out_features,)``) is provided for
    sandwich-RMSNorm layers (Gemma 2/3, OLMo 2), the projection is computed in
    post-norm residual coordinates ``diag(s) W`` and unfolded back by ``diag(s)^{-1}``.
    ``row_normalization`` is one of ``"none"``, ``"pre"``, or ``"full"``.
    """
    if right_direction is not None and right_direction.shape != direction.shape:
        raise ValueError(
            f"right_direction shape {tuple(right_direction.shape)} does not match "
            f"direction shape {tuple(direction.shape)}"
        )

    right = direction if right_direction is None else right_direction
    W = base_weight

    scale: Tensor | None = None
    if post_norm_scale is not None:
        scale = _safe_post_norm_scale(
            post_norm_scale, width=W.shape[0], device=W.device
        )

    if row_normalization == "full":
        if rank > min(W.shape):
            raise ValueError(
                f"LoRA rank {rank} exceeds the smaller projection dimension "
                f"for weight shape {tuple(W.shape)}"
            )
        # Keep a reference to the original unfolded weight matrix to form the delta.
        W_org = W

    if scale is not None:
        # Fold post-sublayer RMSNorm scale into residual coordinates.
        W = W * scale.unsqueeze(1)

    if row_normalization != "none":
        # Get the row norms.
        W_row_norms = LA.vector_norm(W, dim=1, keepdim=True)
        # Normalize the weight matrix along the rows.
        W = F.normalize(W, p=2, dim=1)

    if direction.ndim == 1:
        # Keep the original vector product for single-direction abliteration.
        lora_A = (right @ W).view(1, -1)
        lora_B = (-weight * direction).view(-1, 1)
    else:
        # Factor -weight * L (R.T W) without materializing the d x d projector.
        lora_A = right.T @ W
        lora_B = -weight * direction

    if row_normalization == "none":
        if scale is not None:
            lora_B = lora_B / scale.unsqueeze(1)
    elif row_normalization == "pre":
        # Make the LoRA adapter apply to the original weight matrix.
        if scale is not None:
            lora_B = (W_row_norms / scale.unsqueeze(1)) * lora_B
        else:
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
        # Restore the original row norms of the (folded) weight matrix.
        W.mul_(W_row_norms)
        # Unfold post-sublayer RMSNorm scale before taking the weight-space delta.
        if scale is not None:
            W.div_(scale.unsqueeze(1))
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


def compute_bias_abliteration_delta(
    *,
    bias: Tensor,
    direction: Tensor,
    weight: float,
    right_direction: Tensor | None = None,
    post_norm_scale: Tensor | None = None,
) -> Tensor:
    """Return the float32 bias delta ``-weight * L (R.T b)`` (in folded coordinates if given)."""
    if right_direction is not None and right_direction.shape != direction.shape:
        raise ValueError(
            f"right_direction shape {tuple(right_direction.shape)} does not match "
            f"direction shape {tuple(direction.shape)}"
        )

    b = bias.detach().to(device=direction.device, dtype=torch.float32)
    right = direction if right_direction is None else right_direction

    scale: Tensor | None = None
    if post_norm_scale is not None:
        scale = _safe_post_norm_scale(
            post_norm_scale, width=b.shape[0], device=b.device
        )
        b = b * scale

    if direction.ndim == 1:
        delta = (-weight * torch.dot(right, b)) * direction
    else:
        delta = -weight * (direction @ (right.T @ b))

    if scale is not None:
        delta = delta / scale
    return delta
