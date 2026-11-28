from typing import Tuple

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous

# Cap on the fixed-point steps of the forward threshold search. Rows that have not settled by then
# take the bisection fallback in _sparsemax_forward_kernel, so the cap does not change the result
# (up to rounding).
_SPARSEMAX_MAX_FIXED_POINT_STEPS = 32


@triton.jit
def _add_pairs(a_sum, a_cnt, b_sum, b_cnt):
    return a_sum + b_sum, a_cnt + b_cnt


@triton.jit
def _support_sum_and_size(z, tau):
    # sum and size of {z > tau} in a single reduction
    in_support = z > tau
    return tl.reduce((tl.where(in_support, z, 0.0), in_support.to(tl.int32)), 0, _add_pairs)


@triton.jit
def _sparsemax_threshold_fixed_point(z, tau, s, k, k_prev, MAX_STEPS: tl.constexpr):
    # tau <- (sum_{z > tau} z - 1) / |{z > tau}| (Michelot). Started at or below the threshold, tau
    # never decreases and {z > tau} only shrinks, so the loop stops once the support size stops
    # shrinking. Equal sizes mean a fixed point, where tau is the sort-based formula over the same
    # support. A size that grows back can only come from rounding when an entry lies within
    # rounding of tau; tau is then already the threshold to rounding, and is kept.
    # The division is IEEE round-to-nearest (tl.math.div_rn; a plain fp32 "/" is approximate on CUDA,
    # and tl.fdiv ignores ieee_rounding before Triton 3.8). When an entry equals the exact threshold
    # (common with bf16/fp16 inputs) and the sum is exact, tau lands on that entry and the entry
    # leaves the support, instead of staying in it with an output of one ulp.
    step = tl.zeros((), tl.int32)
    while (k < k_prev) & (step < MAX_STEPS):
        tau = tl.math.div_rn(s - 1.0, k.to(tl.float32))
        k_prev = k
        s, k = _support_sum_and_size(z, tau)
        step += 1
    return tau, s, k, k_prev


@triton.jit
def _sparsemax_forward_kernel(
    x_ptr,
    x_stride_row,
    o_ptr,
    o_stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    MAX_FIXED_POINT_STEPS: tl.constexpr,
    num_warps: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    ptr_x_data_row = x_ptr + pid_row * x_stride_row
    ptr_output_row = o_ptr + pid_row * o_stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x_block = tl.load(
        ptr_x_data_row + offs,
        mask=mask,
        other=-float("inf"),
        cache_modifier=".cg",
    ).to(tl.float32)

    # sparsemax is shift-invariant: subtract the row max so that a large common offset does not
    # absorb the "- 1" in the threshold (rows whose max is not finite are left unshifted).
    # A NaN counts as the row max, as in the descending sort this kernel used to take.
    z_max = tl.max(tl.where(x_block == x_block, x_block, float("inf")), 0)
    row_is_finite = tl.abs(z_max) < float("inf")
    z_max = tl.where(row_is_finite, z_max, 0.0)
    z = x_block - z_max

    # The threshold solves sum(max(z - tau, 0)) = 1, so it lies in [max(z) - 1, max(z)) = [-1, 0).
    # Run the fixed point from the lower bound -1 instead of sorting the row. Rows whose max is not
    # finite keep tau = -1 (an empty support), as before.
    tau = tl.full((), -1.0, tl.float32)
    s, k = _support_sum_and_size(z, tau)
    k_prev = tl.where(row_is_finite, n_cols + 1, k)
    tau, s, k, k_prev = _sparsemax_threshold_fixed_point(z, tau, s, k, k_prev, MAX_FIXED_POINT_STEPS)

    if k < k_prev:
        # Not settled within MAX_FIXED_POINT_STEPS: bisect f(t) = sum(max(z - t, 0)) - 1, which
        # decreases with f(-1) >= 0 > f(0) = -1, until lo and hi are adjacent floats (every step
        # moves one end to a float strictly between them). {z > lo} is then the support, and the
        # fixed point started from lo returns its threshold.
        lo = tl.full((), -1.0, tl.float32)
        hi = tl.zeros((), tl.float32)
        mid = 0.5 * (lo + hi)
        while (mid > lo) & (mid < hi):
            f = tl.sum(tl.where(z > mid, z - mid, 0.0), 0) - 1.0
            lo = tl.where(f >= 0.0, mid, lo)
            hi = tl.where(f >= 0.0, hi, mid)
            mid = 0.5 * (lo + hi)
        s, k = _support_sum_and_size(z, lo)
        k_prev = k + 1
        tau, s, k, k_prev = _sparsemax_threshold_fixed_point(z, lo, s, k, k_prev, MAX_FIXED_POINT_STEPS)

    y = tl.maximum(z - tau, 0.0)

    tl.store(
        ptr_output_row + offs,
        y.to(ptr_output_row.dtype.element_ty),
        mask=mask,
        cache_modifier=".cs",
    )


@triton.jit
def _sparsemax_backward_kernel(
    o_ptr, go_ptr, gi_ptr, stride, n_cols, BLOCK_SIZE: tl.constexpr, num_warps: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    o_row = o_ptr + row * stride
    go_row = go_ptr + row * stride
    gi_row = gi_ptr + row * stride

    offs = tl.arange(0, BLOCK_SIZE)

    supp_cnt = tl.zeros((), tl.float32)
    go_sum = tl.zeros((), tl.float32)

    for i in tl.range(0, tl.cdiv(n_cols, BLOCK_SIZE)):
        offs_iter = i * BLOCK_SIZE + offs
        mask_iter = offs_iter < n_cols
        o_val = tl.load(o_row + offs_iter, mask=mask_iter, other=0.0, cache_modifier=".ca").to(tl.float32)
        go_val = tl.load(go_row + offs_iter, mask=mask_iter, other=0.0).to(tl.float32)
        supp = o_val > 0.0
        go_sum += tl.sum(tl.where(supp, go_val, 0.0))
        supp_cnt += tl.sum(supp.to(tl.float32))

    for i in tl.range(0, tl.cdiv(n_cols, BLOCK_SIZE)):
        offs_iter = i * BLOCK_SIZE + offs
        mask_iter = offs_iter < n_cols
        o_val = tl.load(o_row + offs_iter, mask=mask_iter, other=0.0, cache_modifier=".ca").to(tl.float32)
        go_val = tl.load(go_row + offs_iter, mask=mask_iter, other=0.0).to(tl.float32)
        supp = o_val > 0.0
        gi_val = tl.where(
            supp,
            go_val - go_sum / tl.maximum(supp_cnt, 1e-6),
            0.0,
        )
        tl.store(gi_row + offs_iter, gi_val.to(gi_row.dtype.element_ty), mask=mask_iter, cache_modifier=".wb")


def _sparsemax_forward(x: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if dim < 0:
        dim += x.dim()
    x_sw = x.transpose(dim, -1).contiguous()
    n_cols = x_sw.size(-1)
    n_rows = x_sw.numel() // n_cols
    x_flat = x_sw.view(n_rows, n_cols)

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    out_flat = torch.empty_like(x_flat)
    grid = (n_rows,)
    _sparsemax_forward_kernel[grid](
        x_flat,
        x_flat.stride(0),
        out_flat,
        out_flat.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        MAX_FIXED_POINT_STEPS=_SPARSEMAX_MAX_FIXED_POINT_STEPS,
        num_warps=num_warps,
    )

    y = out_flat.view_as(x_sw).transpose(dim, -1)
    return y, out_flat


def _sparsemax_backward(
    grad_out: torch.Tensor,
    out_flat: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    grad_sw = grad_out.transpose(dim, -1).contiguous()
    n_cols = grad_sw.size(-1)
    n_rows = grad_sw.numel() // n_cols
    go_flat = grad_sw.view(n_rows, n_cols)

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    dx_flat = torch.empty_like(go_flat)
    grid = (n_rows,)
    _sparsemax_backward_kernel[grid](
        out_flat,
        go_flat,
        dx_flat,
        out_flat.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )

    dx = dx_flat.view_as(grad_sw).transpose(dim, -1)
    return dx


class LigerSparsemaxFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, x: torch.Tensor, dim: int):
        y, out_flat = _sparsemax_forward(x, dim)
        ctx.save_for_backward(out_flat)
        ctx.dim = dim
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_out: torch.Tensor):
        (out_flat,) = ctx.saved_tensors
        dx = _sparsemax_backward(grad_out, out_flat, ctx.dim)
        return dx, None
