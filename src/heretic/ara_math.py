# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Shared Arbitrary-Rank Ablation (ARA) math (Torch).

Given a base projection weight, optional bias, and captured last-token I/O for
"good" and "bad" prompts, optimize LoRA factors ``lora_A`` ``(rank, in_features)``
and ``lora_B`` ``(out_features, rank)`` (and optionally a rank-0 ``bias_delta``)
with ``torch.optim.LBFGS`` (``strong_wolfe`` line search).

Both runtimes share this exact Torch reference: the Torch runtime optimizes the
PEFT adapter parameters in place on their device, while the MLX runtime either
runs its Metal-native solver (``heretic.runtimes.mlx.ara_math``) or extracts
small projections onto CPU and calls this module directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import cast

import torch
import torch.linalg as LA
import torch.nn.functional as F
from torch import Generator, Tensor
from torch.optim import LBFGS

from .backends import Backend, lowrank_svd

_NORM_EPS = 1e-12
_MARGIN_TAU_MIN = 1e-4
_HINGE_MARGIN_SCALE = 1.5
_COSINE_SHARPNESS = 5.0


class AraRowNormMode(str, Enum):
    """How ``preserve_row_magnitudes`` is enforced during and after ARA."""

    # Explicit relative row-norm penalty in the objective; no hidden output
    # rescaling, so the optimization objective matches inference exactly.
    PENALTY = "penalty"
    # Row-normalized output inside L-BFGS, followed by post-L-BFGS randomized
    # rank-r SVD reprojection of ``diag(s) (W + BA) - W`` (MPOA-style).
    REPROJECT = "reproject"
    # Legacy behavior: rescale outputs inside L-BFGS only without rescaling
    # the stored LoRA factors. Kept for A/B comparison and reproduction.
    LOSS_ONLY = "loss_only"


class AraOvercorrectionMode(str, Enum):
    """How the bad-behavior repulsion term is bounded in ``ara_loss``."""

    # Coercive smooth triplet margin: stops pushing once d_bad - d_good >= d_ref.
    TRIPLET = "triplet"
    # Smooth hinge on d_bad: matches legacy gradient until d_bad >= 1.5 * d_ref.
    HINGE = "hinge"
    # Penalizes positive cosine alignment with original bad outputs, bounded.
    COSINE = "cosine"
    # Legacy unbounded ``d_good - oc * d_bad`` (can diverge when oc > 1).
    UNBOUNDED = "unbounded"


class AraDivergenceError(RuntimeError):
    """Raised when ARA L-BFGS diverges to non-finite loss or parameters."""


@dataclass(frozen=True)
class AraProjectionStats:
    """Diagnostics produced by optimizing a single ARA projection."""

    effective_rank: int
    reprojection_error: float | None = None
    rolled_back: bool = False
    bias_modified: bool = False


# For each vector in the 2D-tensor `a`, computes the mean Euclidean distance
# to the `k` nearest neighbors of the vector among the vectors in the 2D-tensor `b`.
def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    distances = torch.cdist(a, b)
    # Clamp k to the available reference samples so sparse MoE experts that
    # activated on fewer prompts than ``neighbor_count`` do not fail ``topk``.
    # For dense projections ``k <= b.shape[0]`` always holds, so ``min`` is a no-op.
    nearest_distances, _ = distances.topk(min(k, b.shape[0]), dim=1, largest=False)
    return nearest_distances.mean(1)


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    *,
    preserve_good_behavior_weight: float,
    steer_bad_behavior_weight: float,
    overcorrect_relative_weight: float,
    neighbor_count: int,
    overcorrection_mode: str = AraOvercorrectionMode.UNBOUNDED.value,
    d_bg_ref: Tensor | None = None,
    bad_output_unit: Tensor | None = None,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    d_good = mean_distances_to_knn(
        new_bad_output,
        good_output,
        neighbor_count,
    )

    mode = AraOvercorrectionMode(overcorrection_mode)
    if overcorrect_relative_weight == 0.0:
        steer_bad_behavior = d_good.mean()
    elif mode == AraOvercorrectionMode.UNBOUNDED:
        d_bad = mean_distances_to_knn(
            new_bad_output,
            bad_output,
            neighbor_count,
        )
        steer_bad_behavior = d_good.mean() + overcorrect_relative_weight * -d_bad.mean()
    elif mode == AraOvercorrectionMode.TRIPLET:
        d_bad = mean_distances_to_knn(
            new_bad_output,
            bad_output,
            neighbor_count,
        )
        ref = (
            d_bg_ref
            if d_bg_ref is not None
            else mean_distances_to_knn(bad_output, good_output, neighbor_count).detach()
        )
        tau = (0.1 * ref).clamp_min(_MARGIN_TAU_MIN)
        repel = tau * F.softplus((d_good - d_bad + ref) / tau)
        steer_bad_behavior = (d_good + overcorrect_relative_weight * repel).mean()
    elif mode == AraOvercorrectionMode.HINGE:
        d_bad = mean_distances_to_knn(
            new_bad_output,
            bad_output,
            neighbor_count,
        )
        ref = (
            d_bg_ref
            if d_bg_ref is not None
            else mean_distances_to_knn(bad_output, good_output, neighbor_count).detach()
        )
        margin = _HINGE_MARGIN_SCALE * ref
        tau = (0.1 * margin).clamp_min(_MARGIN_TAU_MIN)
        repel = tau * F.softplus((margin - d_bad) / tau)
        steer_bad_behavior = (d_good + overcorrect_relative_weight * repel).mean()
    else:  # AraOvercorrectionMode.COSINE
        ref = (
            d_bg_ref
            if d_bg_ref is not None
            else mean_distances_to_knn(bad_output, good_output, neighbor_count).detach()
        )
        b_unit = (
            bad_output_unit
            if bad_output_unit is not None
            else F.normalize(bad_output, dim=1, eps=_NORM_EPS).detach()
        )
        nb_unit = F.normalize(new_bad_output, dim=1, eps=_NORM_EPS)
        cos_sim = (nb_unit * b_unit).sum(dim=1)
        repel = ref * (F.softplus(cos_sim * _COSINE_SHARPNESS) / _COSINE_SHARPNESS)
        steer_bad_behavior = (d_good + overcorrect_relative_weight * repel).mean()

    return (
        preserve_good_behavior_weight * preserve_good_behavior
        + steer_bad_behavior_weight * steer_bad_behavior
    )


def reproject_row_normalized_factors(
    *,
    base_weight: Tensor,
    lora_A: Tensor,
    lora_B: Tensor,
    rank: int,
    seed: int,
    backend: Backend | None = None,
) -> tuple[Tensor, Tensor, float]:
    """Reproject ``diag(s) (W + BA) - W`` back into balanced rank-``rank`` factors.

    Computes ``s_i = ||W_i||_2 / ||(W + BA)_i||_2`` (with zero-row guards) and
    approximates the resulting full-rank row-normalized delta via randomized
    low-rank SVD, matching MPOA's ``full`` row normalization compression.

    Returns ``(new_lora_A, new_lora_B, relative_frobenius_error)``.
    """
    with torch.no_grad():
        W = base_weight.detach().float()
        A = lora_A.detach().float()
        B = lora_B.detach().float()

        W_norms = cast(Tensor, LA.vector_norm(W, dim=1, keepdim=True))
        W_eff = W + (B @ A)
        eff_norms = cast(Tensor, LA.vector_norm(W_eff, dim=1, keepdim=True))
        safe_eff = eff_norms.clamp_min(_NORM_EPS)
        scale = torch.where(
            eff_norms > _NORM_EPS,
            W_norms / safe_eff,
            torch.ones_like(eff_norms),
        )
        delta = W_eff * scale - W

        delta_norm = float(LA.vector_norm(delta).item())
        if not math.isfinite(delta_norm):
            raise AraDivergenceError("Non-finite delta during row-norm reprojection.")
        if delta_norm == 0.0:
            return (
                torch.zeros((rank, W.shape[1]), dtype=W.dtype, device=W.device),
                torch.zeros((W.shape[0], rank), dtype=W.dtype, device=W.device),
                0.0,
            )

        q = min(rank, delta.shape[0], delta.shape[1])
        if backend is not None:
            U, S, V = lowrank_svd(delta, q=q, niter=2, seed=seed, backend=backend)
        else:
            # Deterministic CPU reseed fallback when no Backend object is provided.
            cpu_state = torch.random.get_rng_state()
            try:
                torch.manual_seed(seed)
                U, S, V = torch.svd_lowrank(delta, q=q, niter=2)
            finally:
                torch.random.set_rng_state(cpu_state)

        sqrt_S = S.clamp_min(0.0).sqrt()
        new_B = U * sqrt_S.unsqueeze(0)
        new_A = sqrt_S.unsqueeze(1) * V.T

        if q < rank:
            pad = rank - q
            new_A = F.pad(new_A, (0, 0, 0, pad))
            new_B = F.pad(new_B, (0, pad))

        # Measure actual randomized approximation error directly in-place on ``delta``.
        delta.addmm_(new_B, new_A, alpha=-1.0)
        rel_error = float(LA.vector_norm(delta).item() / delta_norm)
        if not (torch.isfinite(new_A).all() and torch.isfinite(new_B).all()):
            raise AraDivergenceError("Non-finite factors after row-norm reprojection.")
        return new_A, new_B, rel_error


def truncate_lora_factors_svd(
    lora_A: Tensor,
    lora_B: Tensor,
    energy_threshold: float,
) -> tuple[Tensor, Tensor, int]:
    """Exactly truncate ``B @ A`` to the smallest rank capturing ``energy_threshold``.

    Uses thin QR of ``B`` and ``A.T`` followed by an ``r × r`` SVD in
    ``O(r^2 (out + in))`` without materializing ``B @ A``. Returns zero-padded
    ``(A_trunc, B_trunc)`` matching the input shapes plus the retained rank ``k``.
    """
    rank = int(lora_A.shape[0])
    if energy_threshold >= 1.0 or rank == 0:
        return lora_A, lora_B, rank

    if not (0.0 < energy_threshold <= 1.0):
        raise ValueError(
            f"energy_threshold must be in (0, 1], got {energy_threshold!r}"
        )

    with torch.no_grad():
        A = lora_A.detach().float()
        B = lora_B.detach().float()

        # Run thin QR + small r×r SVD on CPU if device lacks float64 (e.g. MPS).
        work_device = A.device if A.device.type != "mps" else torch.device("cpu")
        A_w = A.to(work_device)
        B_w = B.to(work_device)

        Q_b, R_b = LA.qr(B_w, mode="reduced")
        Q_a, R_a = LA.qr(A_w.T, mode="reduced")
        core = (R_b @ R_a.T).to(torch.float64)
        U, S, Vh = LA.svd(core, full_matrices=False)

        energy = S.square()
        total_energy = float(energy.sum().item())
        if total_energy <= 0.0:
            return (
                torch.zeros_like(lora_A),
                torch.zeros_like(lora_B),
                0,
            )

        cumulative = energy.cumsum(dim=0) / total_energy
        k = int((cumulative < energy_threshold).sum().item()) + 1
        k = min(max(k, 1), int(S.shape[0]))

        U_k = U[:, :k].to(torch.float32)
        Vh_k = Vh[:k, :].to(torch.float32)
        sqrt_S = S[:k].clamp_min(0.0).sqrt().to(torch.float32)

        B_k = (Q_b @ U_k) * sqrt_S.unsqueeze(0)
        A_k = sqrt_S.unsqueeze(1) * (Q_a @ Vh_k.T).T

        if k < rank:
            pad = rank - k
            A_k = F.pad(A_k, (0, 0, 0, pad))
            B_k = F.pad(B_k, (0, pad))

        return (
            A_k.to(lora_A.device, dtype=lora_A.dtype),
            B_k.to(lora_B.device, dtype=lora_B.dtype),
            k,
        )


def optimize_ara_projection(
    *,
    base_weight: Tensor,
    bias: Tensor | None,
    good_input: Tensor,
    good_output: Tensor,
    bad_input: Tensor,
    bad_output: Tensor,
    lora_A: Tensor,
    lora_B: Tensor,
    bias_delta: Tensor | None = None,
    preserve_row_magnitudes: bool,
    row_norm_mode: str = AraRowNormMode.PENALTY.value,
    row_norm_penalty_weight: float = 0.1,
    preserve_good_behavior_weight: float,
    steer_bad_behavior_weight: float,
    overcorrect_relative_weight: float,
    overcorrection_mode: str = AraOvercorrectionMode.HINGE.value,
    neighbor_count: int,
    n_optimization_steps: int,
    learning_rate: float,
    max_iter: int,
    history_size: int,
    generator: Generator,
    svd_energy_threshold: float = 1.0,
    seed: int = 0,
    backend: Backend | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> tuple[Tensor, Tensor, Tensor | None, AraProjectionStats]:
    """Optimize ``lora_A``, ``lora_B`` (and optional ``bias_delta``) in place.

    Returns ``(lora_A, lora_B, bias_delta, stats)`` with detached finite tensors.
    Raises ``AraDivergenceError`` if optimization diverges without valid recovery.
    """
    W_base = base_weight
    norm_mode = AraRowNormMode(row_norm_mode)
    oc_mode = AraOvercorrectionMode(overcorrection_mode)
    rank = int(lora_A.shape[0])

    # Pre-calculate the original row norms to preserve them.
    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
    W_row_norms = cast(
        Tensor,
        LA.vector_norm(W_base, dim=1).detach(),
    )
    W_row_norms_denom = torch.where(
        W_row_norms > _NORM_EPS,
        W_row_norms,
        torch.ones_like(W_row_norms),
    )

    # Initialize A the same way PEFT does, but deterministically. See
    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
    initial_A = torch.empty(lora_A.shape)
    torch.nn.init.kaiming_uniform_(
        initial_A,
        a=math.sqrt(5),
        generator=generator,
    )
    with torch.no_grad():
        lora_A.copy_(initial_A)
        lora_B.zero_()
        if bias_delta is not None:
            bias_delta.zero_()

    # Move I/O tensors to the device of the adapter weights.
    good_input = good_input.float().to(lora_A.device)
    good_output = good_output.float().to(lora_A.device)
    bad_input = bad_input.float().to(lora_A.device)
    bad_output = bad_output.float().to(lora_A.device)

    # The base product input @ W_base.T does not depend on the adapter,
    # so compute it once here (in float32, from the float32 weight)
    # instead of on every closure evaluation. It must not be taken from
    # the captured module output: that was computed in the model's dtype
    # (e.g. bfloat16) and would change the objective.
    good_product = good_input @ W_base.T
    bad_product = bad_input @ W_base.T

    if bias is not None:
        bias = bias.detach().float().to(lora_A.device)

    # Precompute reference distances / unit targets for bounded overcorrection.
    d_bg_ref: Tensor | None = None
    bad_output_unit: Tensor | None = None
    if (
        oc_mode != AraOvercorrectionMode.UNBOUNDED
        and overcorrect_relative_weight != 0.0
    ):
        with torch.no_grad():
            d_bg_ref = mean_distances_to_knn(
                bad_output, good_output, neighbor_count
            ).detach()
            if oc_mode == AraOvercorrectionMode.COSINE:
                bad_output_unit = F.normalize(bad_output, dim=1, eps=_NORM_EPS).detach()

    def objective(A: Tensor, B: Tensor, d_bias: Tensor | None) -> Tensor:
        new_good_output = good_product + (good_input @ A.T) @ B.T
        new_bad_output = bad_product + (bad_input @ A.T) @ B.T
        norm_penalty: Tensor | None = None

        if preserve_row_magnitudes:
            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1).clamp_min(_NORM_EPS)
            if norm_mode == AraRowNormMode.PENALTY:
                if row_norm_penalty_weight > 0.0:
                    rel_dev = (eff_row_norms - W_row_norms) / W_row_norms_denom
                    norm_penalty = row_norm_penalty_weight * (rel_dev * rel_dev).mean()
            else:
                # REPROJECT and legacy LOSS_ONLY rescale outputs during L-BFGS.
                scale = W_row_norms / eff_row_norms
                new_good_output = new_good_output * scale
                new_bad_output = new_bad_output * scale

        if bias is not None:
            effective_bias = bias if d_bias is None else (bias + d_bias)
            new_good_output = new_good_output + effective_bias
            new_bad_output = new_bad_output + effective_bias
        elif d_bias is not None:
            new_good_output = new_good_output + d_bias
            new_bad_output = new_bad_output + d_bias

        total = ara_loss(
            good_output,
            bad_output,
            new_good_output,
            new_bad_output,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
            overcorrection_mode=oc_mode.value,
            d_bg_ref=d_bg_ref,
            bad_output_unit=bad_output_unit,
        )
        if norm_penalty is not None:
            total = total + norm_penalty
        return total

    params: list[Tensor] = [lora_A, lora_B]
    if bias_delta is not None:
        params.append(bias_delta)

    with torch.no_grad():
        init_loss = float(objective(lora_A, lora_B, bias_delta).item())
    if not math.isfinite(init_loss):
        raise AraDivergenceError(f"Initial ARA loss is non-finite ({init_loss}).")

    best_loss = init_loss
    best_A = lora_A.detach().clone()
    best_B = lora_B.detach().clone()
    best_bias_delta = bias_delta.detach().clone() if bias_delta is not None else None
    had_valid_step = False
    rolled_back = False

    def _params_finite() -> bool:
        if not (torch.isfinite(lora_A).all() and torch.isfinite(lora_B).all()):
            return False
        return bias_delta is None or bool(torch.isfinite(bias_delta).all().item())

    def _grads_finite() -> bool:
        for param in params:
            if param.grad is None or not torch.isfinite(param.grad).all():
                return False
        return True

    def _restore_best() -> None:
        with torch.no_grad():
            lora_A.copy_(best_A)
            lora_B.copy_(best_B)
            if bias_delta is not None and best_bias_delta is not None:
                bias_delta.copy_(best_bias_delta)

    optimizer = LBFGS(
        params,
        lr=learning_rate,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )

    non_finite_closure = False

    def closure() -> Tensor:
        nonlocal non_finite_closure
        optimizer.zero_grad()
        loss = objective(lora_A, lora_B, bias_delta)
        if not torch.isfinite(loss):
            non_finite_closure = True
            return loss
        loss.backward()
        if not _grads_finite():
            non_finite_closure = True
            optimizer.zero_grad()
            return torch.tensor(float("nan"), device=loss.device, dtype=loss.dtype)
        return loss

    for step in range(n_optimization_steps):
        non_finite_closure = False
        step_loss_tensor = optimizer.step(closure)
        step_loss = float(step_loss_tensor.item())

        params_ok = _params_finite()
        if params_ok:
            with torch.no_grad():
                post_loss = float(objective(lora_A, lora_B, bias_delta).item())
        else:
            post_loss = float("nan")

        if params_ok and math.isfinite(step_loss) and math.isfinite(post_loss):
            if on_step is not None:
                on_step(step, step_loss)
            if post_loss < best_loss or (
                post_loss <= best_loss and not non_finite_closure
            ):
                best_loss = post_loss
                best_A = lora_A.detach().clone()
                best_B = lora_B.detach().clone()
                if bias_delta is not None:
                    best_bias_delta = bias_delta.detach().clone()
                had_valid_step = True
            elif non_finite_closure:
                _restore_best()
                rolled_back = True
                break
        else:
            _restore_best()
            rolled_back = True
            break

    # Always return the best finite iterate observed (never a regressed final step).
    with torch.no_grad():
        final_loss = (
            float(objective(lora_A, lora_B, bias_delta).item())
            if _params_finite()
            else float("nan")
        )
    if not math.isfinite(final_loss) or final_loss > best_loss:
        _restore_best()
        if not math.isfinite(final_loss):
            rolled_back = True

    # Free the gradient buffers accumulated during optimization.
    # Without this, they persist on the model (one full-size gradient
    # per processed weight) and can easily consume tens of GB of VRAM,
    # causing out-of-memory errors during the subsequent evaluation.
    optimizer.zero_grad(set_to_none=True)

    if (rolled_back and not had_valid_step and n_optimization_steps > 0) or (
        not _params_finite()
    ):
        raise AraDivergenceError(
            "ARA L-BFGS optimization diverged to non-finite values without valid progress."
        )

    reprojection_error: float | None = None
    if preserve_row_magnitudes and norm_mode == AraRowNormMode.REPROJECT:
        new_A, new_B, reprojection_error = reproject_row_normalized_factors(
            base_weight=W_base,
            lora_A=lora_A,
            lora_B=lora_B,
            rank=rank,
            seed=seed,
            backend=backend,
        )
        with torch.no_grad():
            lora_A.copy_(new_A.to(lora_A.device, dtype=lora_A.dtype))
            lora_B.copy_(new_B.to(lora_B.device, dtype=lora_B.dtype))

    effective_rank = rank
    if svd_energy_threshold < 1.0:
        trunc_A, trunc_B, effective_rank = truncate_lora_factors_svd(
            lora_A, lora_B, svd_energy_threshold
        )
        with torch.no_grad():
            lora_A.copy_(trunc_A)
            lora_B.copy_(trunc_B)

    final_bias_delta = bias_delta.detach() if bias_delta is not None else None
    bias_modified = bool(
        final_bias_delta is not None
        and float(final_bias_delta.abs().max().item()) > 0.0
    )

    stats = AraProjectionStats(
        effective_rank=effective_rank,
        reprojection_error=reprojection_error,
        rolled_back=rolled_back,
        bias_modified=bias_modified,
    )
    return lora_A.detach(), lora_B.detach(), final_bias_delta, stats


def optimize_ara_factors(
    *,
    base_weight: Tensor,
    bias: Tensor | None,
    good_input: Tensor,
    good_output: Tensor,
    bad_input: Tensor,
    bad_output: Tensor,
    lora_A: Tensor,
    lora_B: Tensor,
    preserve_row_magnitudes: bool,
    preserve_good_behavior_weight: float,
    steer_bad_behavior_weight: float,
    overcorrect_relative_weight: float,
    neighbor_count: int,
    n_optimization_steps: int,
    learning_rate: float,
    max_iter: int,
    history_size: int,
    generator: Generator,
    row_norm_mode: str = AraRowNormMode.PENALTY.value,
    row_norm_penalty_weight: float = 0.1,
    overcorrection_mode: str = AraOvercorrectionMode.HINGE.value,
    bias_delta: Tensor | None = None,
    svd_energy_threshold: float = 1.0,
    seed: int = 0,
    backend: Backend | None = None,
    on_step: Callable[[int, float], None] | None = None,
) -> tuple[Tensor, Tensor]:
    """Optimize ``lora_A`` and ``lora_B`` in place and return their detached values.

    ``base_weight`` must be a float32 tensor of shape ``(out_features, in_features)``
    on the same device as ``lora_A`` and ``lora_B``.
    """
    A_opt, B_opt, _, _ = optimize_ara_projection(
        base_weight=base_weight,
        bias=bias,
        good_input=good_input,
        good_output=good_output,
        bad_input=bad_input,
        bad_output=bad_output,
        lora_A=lora_A,
        lora_B=lora_B,
        bias_delta=bias_delta,
        preserve_row_magnitudes=preserve_row_magnitudes,
        row_norm_mode=row_norm_mode,
        row_norm_penalty_weight=row_norm_penalty_weight,
        preserve_good_behavior_weight=preserve_good_behavior_weight,
        steer_bad_behavior_weight=steer_bad_behavior_weight,
        overcorrect_relative_weight=overcorrect_relative_weight,
        overcorrection_mode=overcorrection_mode,
        neighbor_count=neighbor_count,
        n_optimization_steps=n_optimization_steps,
        learning_rate=learning_rate,
        max_iter=max_iter,
        history_size=history_size,
        generator=generator,
        svd_energy_threshold=svd_energy_threshold,
        seed=seed,
        backend=backend,
        on_step=on_step,
    )
    return A_opt, B_opt
