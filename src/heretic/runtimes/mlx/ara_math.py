# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""MLX-native Arbitrary-Rank Ablation (ARA) solver.

Replaces the CPU dense ``W_base + B @ A`` objective and PyTorch CPU L-BFGS
loop for projections above ``MLX_ARA_MIN_ELEMENTS``:

* Row-magnitude preservation uses the exact low-rank expansion
  ``||W + B A||_row^2 = ||W||_row^2 + 2 sum(B * (W A^T)) + sum((B (A A^T)) * B)``,
  never materializing a dense ``(out_features, in_features)`` effective weight.
* Quantized projections evaluate ``x @ W^T`` directly with
  ``mx.quantized_matmul`` and compute row norms in bounded row chunks, avoiding
  full float32 weight dequantization buffers.
* L-BFGS with strong-Wolfe line search runs directly on MLX arrays with a
  compiled ``value_and_grad`` closure and without per-operation host syncs.

Small projections stay on the CPU Torch reference (``heretic.ara_math``),
where dispatch overhead would outweigh the matrix work.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
import torch
from mlx import nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear
from torch import Generator, Tensor

# Measured crossover on Apple Silicon: MLX-native ARA is 1.4x-2.5x faster at
# (512, 1024) and 6.4x-7.6x faster on 4B-class projections, while smaller
# matrices (e.g. tiny test fixtures) are faster on CPU.
MLX_ARA_MIN_ELEMENTS: int = 524_288

# Bound temporary dequantization buffers when computing quantized row norms
# (512 * 9216 * 4 B ≈ 18 MiB instead of 94 MiB for a full 4B MLP weight).
_ROW_NORM_CHUNK_ROWS = 512

_LBFGS_TOLERANCE_GRAD = 1e-7
_LBFGS_TOLERANCE_CHANGE = 1e-9
_STRONG_WOLFE_C1 = 1e-4
_STRONG_WOLFE_C2 = 0.9


def linear_projection_shape(
    linear: Any, expert_index: int | None = None
) -> tuple[int, int]:
    """Return ``(out_features, in_features)`` without dequantizing weights."""
    if isinstance(linear, nn.QuantizedLinear):
        return int(linear.weight.shape[0]), int(
            linear.scales.shape[1] * linear.group_size
        )
    if isinstance(linear, QuantizedSwitchLinear):
        return int(linear.weight.shape[1]), int(
            linear.scales.shape[2] * linear.group_size
        )
    if expert_index is not None:
        return int(linear.weight.shape[1]), int(linear.weight.shape[2])
    return int(linear.weight.shape[0]), int(linear.weight.shape[1])


def _can_use_quantized_matmul(linear: Any) -> bool:
    if isinstance(linear, nn.QuantizedLinear):
        return True
    if isinstance(linear, QuantizedSwitchLinear):
        return getattr(linear, "global_scale", None) is None
    return False


def _quantized_row_norms(
    weight: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    group_size: int,
    bits: int,
    mode: str,
) -> mx.array:
    """Compute float32 L2 row norms of a quantized matrix in bounded chunks."""
    out_features = int(weight.shape[0])
    parts: list[mx.array] = []
    for start in range(0, out_features, _ROW_NORM_CHUNK_ROWS):
        end = min(start + _ROW_NORM_CHUNK_ROWS, out_features)
        bias_slice = biases[start:end] if biases is not None else None
        chunk = mx.dequantize(
            weight[start:end],
            scales[start:end],
            bias_slice,
            group_size=group_size,
            bits=bits,
            mode=mode,
        ).astype(mx.float32)
        norms = mx.sqrt(mx.sum(chunk * chunk, axis=1))
        mx.eval(norms)
        parts.append(norms)
    result = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    mx.eval(result)
    return result


def _mean_distances_to_knn_mlx(
    a: mx.array, b: mx.array, b_sq: mx.array, k: int
) -> mx.array:
    # Two-stage exact kNN distance:
    # 1. Select the k nearest neighbor indices via the O(m*n*d) GEMM gram matrix
    #    (no (m, n, d) allocation).
    # 2. Compute exact ||a_i - b_j||_2 only on the gathered (m, k, d) pairs to
    #    avoid catastrophic cancellation when a_i ≈ b_j, with double-where so
    #    grad(sqrt(0)) == 0 (matching torch.cdist).
    a_sq = mx.sum(a * a, axis=1, keepdims=True)
    d2 = mx.stop_gradient(a_sq + b_sq - 2.0 * (a @ b.T))
    k_eff = min(k, int(b.shape[0]))
    if k_eff == int(b.shape[0]):
        diff = a[:, None, :] - b[None, :, :]
    else:
        indices = mx.argpartition(d2, k_eff - 1, axis=1)[:, :k_eff]
        diff = a[:, None, :] - b[indices]
    sq = mx.sum(diff * diff, axis=-1)
    nonzero = sq > 0.0
    safe_sq = mx.where(nonzero, sq, 1.0)
    dists = mx.where(nonzero, mx.sqrt(safe_sq), 0.0)
    return mx.mean(dists)


def _cubic_interpolate(
    x1: float,
    f1: float,
    g1: float,
    x2: float,
    f2: float,
    g2: float,
    bounds: tuple[float, float] | None = None,
) -> float:
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    elif x1 <= x2:
        xmin_bound, xmax_bound = x1, x2
    else:
        xmin_bound, xmax_bound = x2, x1

    if x1 == x2:
        return 0.5 * (xmin_bound + xmax_bound)

    d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2)
    d2_sq = d1 * d1 - g1 * g2
    if d2_sq >= 0.0:
        d2 = math.sqrt(d2_sq)
        if x1 <= x2:
            denom = g2 - g1 + 2.0 * d2
            if denom == 0.0:
                return 0.5 * (xmin_bound + xmax_bound)
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / denom)
        else:
            denom = g1 - g2 + 2.0 * d2
            if denom == 0.0:
                return 0.5 * (xmin_bound + xmax_bound)
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / denom)
        return min(max(min_pos, xmin_bound), xmax_bound)
    return 0.5 * (xmin_bound + xmax_bound)


def _scalar(value: mx.array) -> float:
    return float(cast(float, value.item()))


def _two_loop_direction(
    flat_grad: mx.array,
    old_dirs: list[mx.array],
    old_stps: list[mx.array],
    ro: list[mx.array],
    H_diag: mx.array,
) -> mx.array:
    q = -flat_grad
    alphas: list[mx.array] = []
    for s_i, y_i, rho_i in zip(reversed(old_stps), reversed(old_dirs), reversed(ro)):
        alpha_i = mx.sum(s_i * q) * rho_i
        alphas.append(alpha_i)
        q = q - alpha_i * y_i
    alphas.reverse()

    r = q * H_diag
    for s_i, y_i, rho_i, alpha_i in zip(old_stps, old_dirs, ro, alphas):
        beta_i = mx.sum(y_i * r) * rho_i
        r = r + (alpha_i - beta_i) * s_i
    return r


def optimize_ara_factors_mlx(
    *,
    linear: Any,
    expert_index: int | None,
    dequantize_weight: Callable[[Any, int | None], mx.array],
    bias: mx.array | None,
    good_input: Tensor,
    good_output: Tensor,
    bad_input: Tensor,
    bad_output: Tensor,
    rank: int,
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
) -> tuple[mx.array, mx.array]:
    """Optimize ARA LoRA factors directly in MLX and return PEFT-oriented ``(A, B)``."""
    out_features, in_features = linear_projection_shape(linear, expert_index)

    # Match PEFT / CPU reference initialization and RNG consumption exactly.
    initial_A_torch = torch.empty((rank, in_features), dtype=torch.float32)
    torch.nn.init.kaiming_uniform_(
        initial_A_torch,
        a=math.sqrt(5),
        generator=generator,
    )
    init_A = mx.array(initial_A_torch.numpy())

    if n_optimization_steps <= 0:
        lora_B = mx.zeros((out_features, rank), dtype=mx.float32)
        mx.eval(init_A, lora_B)
        return init_A, lora_B

    good_in = mx.array(good_input.detach().float().contiguous().cpu().numpy())
    good_out = mx.array(good_output.detach().float().contiguous().cpu().numpy())
    bad_in = mx.array(bad_input.detach().float().contiguous().cpu().numpy())
    bad_out = mx.array(bad_output.detach().float().contiguous().cpu().numpy())
    bias_mx = bias.astype(mx.float32) if bias is not None else None

    W_row_norms: mx.array | None = None
    W_norms_sq: mx.array | None = None

    if _can_use_quantized_matmul(linear):
        if expert_index is None:
            q_weight = linear.weight
            q_scales = linear.scales
            q_biases = linear.biases
        else:
            q_weight = linear.weight[expert_index]
            q_scales = linear.scales[expert_index]
            q_biases = (
                linear.biases[expert_index] if linear.biases is not None else None
            )
        q_group_size = int(linear.group_size)
        q_bits = int(linear.bits)
        q_mode = str(linear.mode)

        def matmul_W_T(x: mx.array) -> mx.array:
            return mx.quantized_matmul(
                x,
                q_weight,
                scales=q_scales,
                biases=q_biases,
                transpose=True,
                group_size=q_group_size,
                bits=q_bits,
                mode=q_mode,
            ).astype(mx.float32)

        if preserve_row_magnitudes:
            W_row_norms = _quantized_row_norms(
                q_weight,
                q_scales,
                q_biases,
                group_size=q_group_size,
                bits=q_bits,
                mode=q_mode,
            )
            W_norms_sq = W_row_norms * W_row_norms
    else:
        W_base = dequantize_weight(linear, expert_index)

        def matmul_W_T(x: mx.array) -> mx.array:
            return x @ W_base.T

        if preserve_row_magnitudes:
            W_row_norms = mx.sqrt(mx.sum(W_base * W_base, axis=1))
            W_norms_sq = W_row_norms * W_row_norms

    good_product = matmul_W_T(good_in)
    bad_product = matmul_W_T(bad_in)
    good_out_sq = mx.sum(good_out * good_out, axis=1, keepdims=True).T
    bad_out_sq = mx.sum(bad_out * bad_out, axis=1, keepdims=True).T

    precomputed: list[mx.array] = [
        init_A,
        good_in,
        good_out,
        bad_in,
        bad_out,
        good_product,
        bad_product,
        good_out_sq,
        bad_out_sq,
    ]
    if W_row_norms is not None and W_norms_sq is not None:
        precomputed.extend([W_row_norms, W_norms_sq])
    if bias_mx is not None:
        precomputed.append(bias_mx)
    mx.eval(*precomputed)

    a_size = rank * in_features

    def loss_flat(x: mx.array) -> mx.array:
        A = x[:a_size].reshape(rank, in_features)
        B = x[a_size:].reshape(out_features, rank)

        new_good = good_product + (good_in @ A.T) @ B.T
        new_bad = bad_product + (bad_in @ A.T) @ B.T

        if preserve_row_magnitudes:
            assert W_row_norms is not None and W_norms_sq is not None
            WA_T = matmul_W_T(A).T
            G = A @ A.T
            eff_sq = (
                W_norms_sq
                + 2.0 * mx.sum(B * WA_T, axis=1)
                + mx.sum((B @ G) * B, axis=1)
            )
            eff_norms = mx.sqrt(mx.maximum(eff_sq, 1e-12))
            scale = W_row_norms / eff_norms
            new_good = new_good * scale
            new_bad = new_bad * scale

        if bias_mx is not None:
            new_good = new_good + bias_mx
            new_bad = new_bad + bias_mx

        preserve_good = mx.mean((new_good - good_out) ** 2)
        steer_bad = _mean_distances_to_knn_mlx(
            new_bad, good_out, good_out_sq, neighbor_count
        ) - overcorrect_relative_weight * _mean_distances_to_knn_mlx(
            new_bad, bad_out, bad_out_sq, neighbor_count
        )
        return (
            preserve_good_behavior_weight * preserve_good
            + steer_bad_behavior_weight * steer_bad
        )

    value_and_grad = mx.compile(mx.value_and_grad(loss_flat))

    def dir_eval(
        x_pt: mx.array, step_t: float, direction: mx.array
    ) -> tuple[float, mx.array, float]:
        val, grad = value_and_grad(x_pt + step_t * direction)
        gtd_new = mx.sum(grad * direction)
        mx.eval(val, grad, gtd_new)
        return _scalar(val), grad, _scalar(gtd_new)

    def strong_wolfe(
        x_pt: mx.array,
        t_init: float,
        direction: mx.array,
        f_init: float,
        g_init: mx.array,
        gtd_init: float,
        d_norm: float,
        max_ls: int,
    ) -> tuple[float, mx.array, float, int]:
        t = t_init
        f_new, g_new, gtd_new = dir_eval(x_pt, t, direction)
        ls_evals = 1
        t_prev, f_prev, g_prev, gtd_prev = 0.0, f_init, g_init, gtd_init
        done = False
        ls_iter = 0

        while ls_iter < max_ls:
            if f_new > f_init + _STRONG_WOLFE_C1 * t * gtd_init or (
                ls_iter > 1 and f_new >= f_prev
            ):
                bracket = [t_prev, t]
                bracket_f = [f_prev, f_new]
                bracket_g = [g_prev, g_new]
                bracket_gtd = [gtd_prev, gtd_new]
                break
            if abs(gtd_new) <= -_STRONG_WOLFE_C2 * gtd_init:
                bracket = [t]
                bracket_f = [f_new]
                bracket_g = [g_new]
                bracket_gtd = [gtd_new]
                done = True
                break
            if gtd_new >= 0.0:
                bracket = [t_prev, t]
                bracket_f = [f_prev, f_new]
                bracket_g = [g_prev, g_new]
                bracket_gtd = [gtd_prev, gtd_new]
                break

            min_step = t + 0.01 * (t - t_prev)
            max_step = t * 10.0
            tmp = t
            t = _cubic_interpolate(
                t_prev,
                f_prev,
                gtd_prev,
                t,
                f_new,
                gtd_new,
                bounds=(min_step, max_step),
            )
            t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
            f_new, g_new, gtd_new = dir_eval(x_pt, t, direction)
            ls_evals += 1
            ls_iter += 1
        else:
            bracket = [0.0, t]
            bracket_f = [f_init, f_new]
            bracket_g = [g_init, g_new]
            bracket_gtd = [gtd_init, gtd_new]

        insuf_progress = False
        low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
        while not done and ls_iter < max_ls:
            if abs(bracket[1] - bracket[0]) * d_norm < _LBFGS_TOLERANCE_CHANGE:
                break

            t = _cubic_interpolate(
                bracket[0],
                bracket_f[0],
                bracket_gtd[0],
                bracket[1],
                bracket_f[1],
                bracket_gtd[1],
            )
            b_max = max(bracket)
            b_min = min(bracket)
            eps = 0.1 * (b_max - b_min)
            if min(b_max - t, t - b_min) < eps:
                if insuf_progress or t >= b_max or t <= b_min:
                    t = b_max - eps if abs(t - b_max) < abs(t - b_min) else b_min + eps
                    insuf_progress = False
                else:
                    insuf_progress = True
            else:
                insuf_progress = False

            f_new, g_new, gtd_new = dir_eval(x_pt, t, direction)
            ls_evals += 1
            ls_iter += 1

            if (
                f_new > f_init + _STRONG_WOLFE_C1 * t * gtd_init
                or f_new >= bracket_f[low_pos]
            ):
                bracket[high_pos] = t
                bracket_f[high_pos] = f_new
                bracket_g[high_pos] = g_new
                bracket_gtd[high_pos] = gtd_new
                low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
            else:
                if abs(gtd_new) <= -_STRONG_WOLFE_C2 * gtd_init:
                    done = True
                elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0.0:
                    bracket[high_pos] = bracket[low_pos]
                    bracket_f[high_pos] = bracket_f[low_pos]
                    bracket_g[high_pos] = bracket_g[low_pos]
                    bracket_gtd[high_pos] = bracket_gtd[low_pos]
                bracket[low_pos] = t
                bracket_f[low_pos] = f_new
                bracket_g[low_pos] = g_new
                bracket_gtd[low_pos] = gtd_new

        return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_evals

    x = mx.concatenate(
        [init_A.reshape(-1), mx.zeros((out_features * rank,), dtype=mx.float32)]
    )
    mx.eval(x)

    max_eval = max_iter * 5 // 4
    old_dirs: list[mx.array] = []
    old_stps: list[mx.array] = []
    ro: list[mx.array] = []
    H_diag = mx.array(1.0, dtype=mx.float32)
    d: mx.array | None = None
    t_step = learning_rate
    prev_flat_grad: mx.array | None = None
    total_iter = 0

    for step in range(n_optimization_steps):
        orig_val, flat_grad = value_and_grad(x)
        abs_grad_max = mx.max(mx.abs(flat_grad))
        mx.eval(orig_val, flat_grad, abs_grad_max)
        orig_loss = _scalar(orig_val)
        loss = orig_loss
        current_evals = 1

        if _scalar(abs_grad_max) <= _LBFGS_TOLERANCE_GRAD:
            if on_step is not None:
                on_step(step, orig_loss)
            continue

        n_iter = 0
        while n_iter < max_iter:
            n_iter += 1
            total_iter += 1

            if total_iter == 1:
                d = -flat_grad
                old_dirs = []
                old_stps = []
                ro = []
                H_diag = mx.array(1.0, dtype=mx.float32)
                gtd_mx = mx.sum(flat_grad * d)
                d_norm_mx = mx.max(mx.abs(d))
                g_l1_mx = mx.sum(mx.abs(flat_grad))
                mx.eval(d, gtd_mx, d_norm_mx, g_l1_mx)
                gtd = _scalar(gtd_mx)
                d_norm = _scalar(d_norm_mx)
                g_l1 = _scalar(g_l1_mx)
                t_step = learning_rate * (min(1.0, 1.0 / g_l1) if g_l1 > 0.0 else 1.0)
            else:
                assert prev_flat_grad is not None and d is not None
                y = flat_grad - prev_flat_grad
                s = d * t_step
                ys = mx.sum(y * s)
                yy = mx.sum(y * y)
                mx.eval(y, s, ys, yy)
                ys_val = _scalar(ys)
                if ys_val > 1e-10:
                    if len(old_dirs) == history_size:
                        old_dirs.pop(0)
                        old_stps.pop(0)
                        ro.pop(0)
                    old_dirs.append(y)
                    old_stps.append(s)
                    ro.append(mx.array(1.0 / ys_val, dtype=mx.float32))
                    H_diag = ys / yy

                d = _two_loop_direction(flat_grad, old_dirs, old_stps, ro, H_diag)
                gtd_mx = mx.sum(flat_grad * d)
                d_norm_mx = mx.max(mx.abs(d))
                mx.eval(d, gtd_mx, d_norm_mx)
                gtd = _scalar(gtd_mx)
                d_norm = _scalar(d_norm_mx)
                t_step = learning_rate

            prev_flat_grad = flat_grad
            prev_loss = loss

            if gtd > -_LBFGS_TOLERANCE_CHANGE:
                break

            loss, flat_grad, t_step, ls_evals = strong_wolfe(
                x,
                t_step,
                d,
                loss,
                flat_grad,
                gtd,
                d_norm,
                max_ls=max(max_eval - current_evals, 0),
            )
            x = x + t_step * d
            abs_grad_max = mx.max(mx.abs(flat_grad))
            mx.eval(x, abs_grad_max)
            current_evals += ls_evals

            if n_iter == max_iter or current_evals >= max_eval:
                break
            if _scalar(abs_grad_max) <= _LBFGS_TOLERANCE_GRAD:
                break
            if d_norm * abs(t_step) <= _LBFGS_TOLERANCE_CHANGE:
                break
            if abs(loss - prev_loss) < _LBFGS_TOLERANCE_CHANGE:
                break

        if on_step is not None:
            on_step(step, orig_loss)

    lora_A = x[:a_size].reshape(rank, in_features)
    lora_B = x[a_size:].reshape(out_features, rank)
    mx.eval(lora_A, lora_B)
    return lora_A, lora_B
