# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""Shared Arbitrary-Rank Ablation (ARA) math (Torch).

Given a base projection weight, optional bias, and captured last-token I/O for
"good" and "bad" prompts, optimize LoRA factors ``lora_A`` ``(rank, in_features)``
and ``lora_B`` ``(out_features, rank)`` with ``torch.optim.LBFGS``
(``strong_wolfe`` line search).

Both runtimes execute this exact Torch solver: the Torch runtime optimizes the
PEFT adapter parameters in place on their device, while the MLX runtime
extracts one projection at a time onto CPU, runs L-BFGS here, and writes only
the resulting factors back to MLX.
"""

import math
from collections.abc import Callable
from typing import cast

import torch
import torch.linalg as LA
from torch import Generator, Tensor
from torch.optim import LBFGS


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
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    steer_bad_behavior = (
        # Pull the outputs for "bad" prompts towards
        # the original outputs for "good" prompts.
        mean_distances_to_knn(
            new_bad_output,
            good_output,
            neighbor_count,
        ).mean()
        # Push the outputs for "bad" prompts away from
        # the original outputs for "bad" prompts.
        # In combination with the above, this overcorrects
        # away from the original residuals, which results
        # in stronger steering that can overcome more complex
        # refusal mechanisms.
        + overcorrect_relative_weight
        * -mean_distances_to_knn(
            new_bad_output,
            bad_output,
            neighbor_count,
        ).mean()
    )

    return (
        preserve_good_behavior_weight * preserve_good_behavior
        + steer_bad_behavior_weight * steer_bad_behavior
    )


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
    on_step: Callable[[int, float], None] | None = None,
) -> tuple[Tensor, Tensor]:
    """Optimize ``lora_A`` and ``lora_B`` in place and return their detached values.

    ``base_weight`` must be a float32 tensor of shape ``(out_features, in_features)``
    on the same device as ``lora_A`` and ``lora_B``.
    """
    W_base = base_weight

    # Pre-calculate the original row norms to preserve them.
    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
    W_row_norms = cast(
        Tensor,
        LA.vector_norm(W_base, dim=1, keepdim=True).detach(),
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

    # ARA only modifies the weight. If the module has a bias, the
    # captured output includes it, so add it back to the modified output
    # (after row normalization, which must not rescale the bias).
    if bias is not None:
        bias = bias.detach().float().to(lora_A.device)

    def objective(A: Tensor, B: Tensor) -> Tensor:
        # input @ (W_base + B @ A).T
        #   = input @ W_base.T + (input @ A.T) @ B.T
        # The first term is the precomputed base product, so only the
        # low-rank second term is recomputed. This avoids materializing
        # the dense effective weight and the full input @ W_eff.T product
        # on every closure evaluation.
        new_good_output = good_product + (good_input @ A.T) @ B.T
        new_bad_output = bad_product + (bad_input @ A.T) @ B.T

        if preserve_row_magnitudes:
            # Row normalization rescales each output row by
            # (original row norm / effective row norm), which applies
            # directly to the outputs as a per-column factor.
            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
            scale = W_row_norms.squeeze(1) / eff_row_norms
            new_good_output = new_good_output * scale
            new_bad_output = new_bad_output * scale

        if bias is not None:
            new_good_output = new_good_output + bias
            new_bad_output = new_bad_output + bias

        return ara_loss(
            good_output,
            bad_output,
            new_good_output,
            new_bad_output,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    optimizer = LBFGS(
        [lora_A, lora_B],
        lr=learning_rate,
        max_iter=max_iter,
        history_size=history_size,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = objective(lora_A, lora_B)
        loss.backward()
        return loss

    for step in range(n_optimization_steps):
        loss = optimizer.step(closure)
        if on_step is not None:
            on_step(step, loss.item())

    # Free the gradient buffers accumulated during optimization.
    # Without this, they persist on the model (one full-size gradient
    # per processed weight) and can easily consume tens of GB of VRAM,
    # causing out-of-memory errors during the subsequent evaluation.
    optimizer.zero_grad(set_to_none=True)

    return lora_A.detach(), lora_B.detach()
