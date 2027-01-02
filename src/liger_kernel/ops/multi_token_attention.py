import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from torch.nn.modules.utils import _pair

from liger_kernel.ops.sparsemax import _sparsemax_backward
from liger_kernel.ops.sparsemax import _sparsemax_forward
from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous

_MASK_MAX_BLOCK = 64
_CAUSAL_SOFTMAX_ONE_PASS_MAX_L = 2048
_FUSED_CONV3X3_MIN_L = 128
_FUSED_CONV3X3_MAX_C = 32


@triton.jit
def _causal_softmax_fwd_1pass_kernel(
    scores_ptr,
    probs_ptr,
    stride_b,
    stride_m,
    stride_n,
    out_stride_b,
    out_stride_m,
    out_stride_n,
    top_pad,
    L,
    BLOCK_L: tl.constexpr,
):
    """Single-pass fused causal -inf mask + softmax forward with optional top zero-padding."""
    bh = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_L)
    mask = cols < L

    in_base = scores_ptr + bh * tl.cast(stride_b, tl.int64) + row * tl.cast(stride_m, tl.int64)
    out_row = row + tl.cast(top_pad, tl.int64)
    out_base = probs_ptr + bh * tl.cast(out_stride_b, tl.int64) + out_row * tl.cast(out_stride_m, tl.int64)
    sn = tl.cast(stride_n, tl.int64)
    osn = tl.cast(out_stride_n, tl.int64)

    cols64 = cols.to(tl.int64)
    s = tl.load(in_base + cols64 * sn, mask=mask, other=-float("inf")).to(tl.float32)
    s = tl.where(cols <= row, s, -float("inf"))
    row_max = tl.max(s, axis=0)
    exp_s = tl.exp(s - row_max)
    denom = tl.sum(exp_s, axis=0)
    p = exp_s / denom
    tl.store(out_base + cols64 * osn, p.to(probs_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _causal_softmax_fwd_tiled_kernel(
    scores_ptr,
    probs_ptr,
    stride_b,
    stride_m,
    stride_n,
    out_stride_b,
    out_stride_m,
    out_stride_n,
    top_pad,
    L,
    BLOCK_L: tl.constexpr,
):
    """Tiled online causal -inf mask + softmax forward for arbitrary L > BLOCK_L."""
    bh = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    cols_base = tl.arange(0, BLOCK_L)

    in_base = scores_ptr + bh * tl.cast(stride_b, tl.int64) + row * tl.cast(stride_m, tl.int64)
    out_row = row + tl.cast(top_pad, tl.int64)
    out_base = probs_ptr + bh * tl.cast(out_stride_b, tl.int64) + out_row * tl.cast(out_stride_m, tl.int64)
    sn = tl.cast(stride_n, tl.int64)
    osn = tl.cast(out_stride_n, tl.int64)

    row_max = -float("inf")
    sum_exp = 0.0
    for start in range(0, L, BLOCK_L):
        cols = start + cols_base
        mask = cols < L
        s = tl.load(in_base + cols.to(tl.int64) * sn, mask=mask, other=-float("inf")).to(tl.float32)
        s = tl.where(cols <= row, s, -float("inf"))
        bmax = tl.max(s, axis=0)
        new_max = tl.maximum(row_max, bmax)
        sum_exp = sum_exp * tl.exp(row_max - new_max) + tl.sum(tl.exp(s - new_max), axis=0)
        row_max = new_max

    inv_sum = 1.0 / sum_exp
    for start in range(0, L, BLOCK_L):
        cols = start + cols_base
        mask = cols < L
        cols64 = cols.to(tl.int64)
        s = tl.load(in_base + cols64 * sn, mask=mask, other=-float("inf")).to(tl.float32)
        p = tl.where(cols <= row, tl.exp(s - row_max) * inv_sum, 0.0)
        tl.store(out_base + cols64 * osn, p.to(probs_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _causal_softmax_bwd_1pass_kernel(
    grad_probs_ptr,
    probs_ptr,
    grad_scores_ptr,
    gp_stride_b,
    gp_stride_c,
    gp_stride_m,
    gp_stride_n,
    p_stride_b,
    p_stride_m,
    p_stride_n,
    gs_stride_b,
    gs_stride_m,
    gs_stride_n,
    C,
    gp_row_offset,
    p_row_offset,
    L,
    BLOCK_L: tl.constexpr,
):
    """Single-pass fused unpad + softmax backward + causal mask for L <= BLOCK_L."""
    bh = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_L)
    in_bounds = cols < L
    causal = in_bounds & (cols <= row)

    c64 = tl.cast(C, tl.int64)
    b_idx = bh // c64
    c_idx = bh % c64
    gp_base = (
        grad_probs_ptr
        + b_idx * tl.cast(gp_stride_b, tl.int64)
        + c_idx * tl.cast(gp_stride_c, tl.int64)
        + (row + tl.cast(gp_row_offset, tl.int64)) * tl.cast(gp_stride_m, tl.int64)
    )
    p_base = (
        probs_ptr
        + bh * tl.cast(p_stride_b, tl.int64)
        + (row + tl.cast(p_row_offset, tl.int64)) * tl.cast(p_stride_m, tl.int64)
    )
    gs_base = grad_scores_ptr + bh * tl.cast(gs_stride_b, tl.int64) + row * tl.cast(gs_stride_m, tl.int64)

    cols64 = cols.to(tl.int64)
    gp = tl.load(gp_base + cols64 * tl.cast(gp_stride_n, tl.int64), mask=causal, other=0.0).to(tl.float32)
    p = tl.load(p_base + cols64 * tl.cast(p_stride_n, tl.int64), mask=causal, other=0.0).to(tl.float32)

    dot = tl.sum(gp * p, axis=0)
    gs = tl.where(causal, p * (gp - dot), 0.0)
    tl.store(gs_base + cols64 * tl.cast(gs_stride_n, tl.int64), gs.to(grad_scores_ptr.dtype.element_ty), mask=in_bounds)


@triton.jit
def _causal_softmax_bwd_tiled_kernel(
    grad_probs_ptr,
    probs_ptr,
    grad_scores_ptr,
    gp_stride_b,
    gp_stride_c,
    gp_stride_m,
    gp_stride_n,
    p_stride_b,
    p_stride_m,
    p_stride_n,
    gs_stride_b,
    gs_stride_m,
    gs_stride_n,
    C,
    gp_row_offset,
    p_row_offset,
    L,
    BLOCK_L: tl.constexpr,
):
    """Tiled fused unpad + softmax backward + causal mask for arbitrary L > BLOCK_L."""
    bh = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    cols_base = tl.arange(0, BLOCK_L)

    c64 = tl.cast(C, tl.int64)
    b_idx = bh // c64
    c_idx = bh % c64
    gp_base = (
        grad_probs_ptr
        + b_idx * tl.cast(gp_stride_b, tl.int64)
        + c_idx * tl.cast(gp_stride_c, tl.int64)
        + (row + tl.cast(gp_row_offset, tl.int64)) * tl.cast(gp_stride_m, tl.int64)
    )
    p_base = (
        probs_ptr
        + bh * tl.cast(p_stride_b, tl.int64)
        + (row + tl.cast(p_row_offset, tl.int64)) * tl.cast(p_stride_m, tl.int64)
    )
    gs_base = grad_scores_ptr + bh * tl.cast(gs_stride_b, tl.int64) + row * tl.cast(gs_stride_m, tl.int64)

    gp_sn = tl.cast(gp_stride_n, tl.int64)
    p_sn = tl.cast(p_stride_n, tl.int64)
    gs_sn = tl.cast(gs_stride_n, tl.int64)

    dot = 0.0
    for start in range(0, L, BLOCK_L):
        cols = start + cols_base
        causal = (cols < L) & (cols <= row)
        cols64 = cols.to(tl.int64)
        gp = tl.load(gp_base + cols64 * gp_sn, mask=causal, other=0.0).to(tl.float32)
        p = tl.load(p_base + cols64 * p_sn, mask=causal, other=0.0).to(tl.float32)
        dot += tl.sum(gp * p, axis=0)

    for start in range(0, L, BLOCK_L):
        cols = start + cols_base
        in_bounds = cols < L
        causal = in_bounds & (cols <= row)
        cols64 = cols.to(tl.int64)
        gp = tl.load(gp_base + cols64 * gp_sn, mask=causal, other=0.0).to(tl.float32)
        p = tl.load(p_base + cols64 * p_sn, mask=causal, other=0.0).to(tl.float32)
        gs = tl.where(causal, p * (gp - dot), 0.0)
        tl.store(gs_base + cols64 * gs_sn, gs.to(grad_scores_ptr.dtype.element_ty), mask=in_bounds)


@triton.jit
def _conv3x3_mask_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    N,
    C_in,
    C_out,
    L,
    H_in,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused 2D-tiled 3x3 conv2d (stride=1, pad=(0,1), groups=1) + bias + causal zero mask."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_nc = tl.program_id(2).to(tl.int64)

    c_out = pid_nc % C_out
    n = pid_nc // C_out

    r0 = pid_m * BM
    c0 = pid_n * BN
    rows = r0 + tl.arange(0, BM)
    cols = c0 + tl.arange(0, BN)
    out_mask = (rows[:, None] < L) & (cols[None, :] < L)

    out_ptrs = out_ptr + ((n * C_out + c_out) * L + rows[:, None].to(tl.int64)) * L + cols[None, :].to(tl.int64)
    if c0 > r0 + BM - 1:
        zeros = tl.zeros([BM, BN], dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptrs, zeros, mask=out_mask, cache_modifier=".cs")
        return

    x_n_base = x_ptr + n * tl.cast(C_in * H_in * L, tl.int64)
    w_co_base = w_ptr + c_out * tl.cast(C_in * 9, tl.int64)
    acc = tl.zeros([BM, BN], dtype=tl.float32)

    for c_in in range(0, C_in):
        x_c_base = x_n_base + c_in * tl.cast(H_in * L, tl.int64)
        w_c_base = w_co_base + c_in * 9
        for kh in tl.static_range(3):
            r_in = rows + kh
            row_offs = r_in[:, None].to(tl.int64) * L
            for kw in tl.static_range(3):
                c_in_idx = cols + (kw - 1)
                m = (rows[:, None] < L) & (cols[None, :] < L) & (c_in_idx[None, :] >= 0) & (c_in_idx[None, :] < L)
                x_val = tl.load(x_c_base + row_offs + c_in_idx[None, :].to(tl.int64), mask=m, other=0.0).to(tl.float32)
                w_val = tl.load(w_c_base + kh * 3 + kw).to(tl.float32)
                acc += x_val * w_val

    if HAS_BIAS:
        acc += tl.load(bias_ptr + c_out).to(tl.float32)

    causal_mask = cols[None, :] <= rows[:, None]
    acc = tl.where(causal_mask, acc, 0.0)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask, cache_modifier=".cs")


@triton.jit
def _conv3x3_mask_dinput_kernel(
    go_ptr,
    w_ptr,
    dx_ptr,
    N,
    C_in,
    C_out,
    L,
    H_in,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused causal mask + 3x3 conv2d data gradient (eliminates grad_conv allocation)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    pid_nc = tl.program_id(2).to(tl.int64)

    c_in = pid_nc % C_in
    n = pid_nc // C_in

    r0 = pid_m * BM
    c0 = pid_n * BN
    rows = r0 + tl.arange(0, BM)
    cols = c0 + tl.arange(0, BN)
    out_mask = (rows[:, None] < H_in) & (cols[None, :] < L)
    dx_ptrs = dx_ptr + ((n * C_in + c_in) * H_in + rows[:, None].to(tl.int64)) * L + cols[None, :].to(tl.int64)

    if c0 > r0 + BM - 3:
        zeros = tl.zeros([BM, BN], dtype=dx_ptr.dtype.element_ty)
        tl.store(dx_ptrs, zeros, mask=out_mask, cache_modifier=".cs")
        return

    go_n_base = go_ptr + n * tl.cast(C_out * L * L, tl.int64)
    acc = tl.zeros([BM, BN], dtype=tl.float32)

    for c_out in range(0, C_out):
        go_co_base = go_n_base + c_out * tl.cast(L * L, tl.int64)
        w_co_base = w_ptr + c_out * tl.cast(C_in * 9, tl.int64) + c_in * 9
        for kh in tl.static_range(3):
            r_dy = rows - kh
            r_valid = (r_dy[:, None] >= 0) & (r_dy[:, None] < L)
            row_offs = r_dy[:, None].to(tl.int64) * L
            for kw in tl.static_range(3):
                c_dy = cols + (1 - kw)
                m = (
                    out_mask
                    & r_valid
                    & (c_dy[None, :] >= 0)
                    & (c_dy[None, :] < L)
                    & (c_dy[None, :] <= r_dy[:, None])
                    & (cols[None, :] <= rows[:, None] - 2)
                )
                go_val = tl.load(
                    go_co_base + row_offs + c_dy[None, :].to(tl.int64), mask=m, other=0.0, cache_modifier=".ca"
                ).to(tl.float32)
                w_val = tl.load(w_co_base + kh * 3 + kw).to(tl.float32)
                acc += go_val * w_val

    tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=out_mask, cache_modifier=".cs")


@triton.jit
def _conv3x3_mask_dw_partial_kernel(
    x_ptr,
    go_ptr,
    partial_ptr,
    N,
    C_in,
    C_out,
    L,
    H_in,
    CHUNKS_PER_PID: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused causal mask + 3x3 conv2d weight gradient without im2col or grad_conv buffers."""
    pid_chunk = tl.program_id(0).to(tl.int64)
    pid_ocic = tl.program_id(1).to(tl.int64)
    c_out = pid_ocic // C_in
    c_in = pid_ocic % C_in

    num_m = tl.cdiv(L, BM)
    num_n = tl.cdiv(L, BN)
    tiles_per_head = num_m * num_n
    total_tiles = N * tiles_per_head
    t_start = pid_chunk * CHUNKS_PER_PID
    t_end = tl.minimum(t_start + CHUNKS_PER_PID, total_tiles)

    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0
    acc4 = 0.0
    acc5 = 0.0
    acc6 = 0.0
    acc7 = 0.0
    acc8 = 0.0

    for tid in range(t_start, t_end):
        n = tid // tiles_per_head
        rem = tid % tiles_per_head
        tm = rem // num_n
        tn = rem % num_n
        r0 = tm * BM
        c0 = tn * BN
        if c0 <= r0 + BM - 1:
            rows = r0 + tl.arange(0, BM)
            cols = c0 + tl.arange(0, BN)
            dy_mask = (rows[:, None] < L) & (cols[None, :] < L) & (cols[None, :] <= rows[:, None])
            go_ptrs = go_ptr + ((n * C_out + c_out) * L + rows[:, None].to(tl.int64)) * L + cols[None, :].to(tl.int64)
            dy = tl.load(go_ptrs, mask=dy_mask, other=0.0).to(tl.float32)

            x_c_base = x_ptr + (n * C_in + c_in) * tl.cast(H_in * L, tl.int64)

            r0_offs = rows[:, None].to(tl.int64) * L
            cm0 = (
                (rows[:, None] < L)
                & (cols[None, :] < L)
                & ((cols - 1)[None, :] >= 0)
                & ((cols - 1)[None, :] < L)
                & (cols[None, :] <= rows[:, None])
            )
            acc0 += tl.sum(
                dy * tl.load(x_c_base + r0_offs + (cols - 1)[None, :].to(tl.int64), mask=cm0, other=0.0).to(tl.float32)
            )
            cm1 = dy_mask
            acc1 += tl.sum(
                dy * tl.load(x_c_base + r0_offs + cols[None, :].to(tl.int64), mask=cm1, other=0.0).to(tl.float32)
            )
            cm2 = (
                (rows[:, None] < L)
                & (cols[None, :] < L)
                & ((cols + 1)[None, :] >= 0)
                & ((cols + 1)[None, :] < L)
                & (cols[None, :] <= rows[:, None])
            )
            acc2 += tl.sum(
                dy * tl.load(x_c_base + r0_offs + (cols + 1)[None, :].to(tl.int64), mask=cm2, other=0.0).to(tl.float32)
            )

            r1_offs = (rows + 1)[:, None].to(tl.int64) * L
            acc3 += tl.sum(
                dy * tl.load(x_c_base + r1_offs + (cols - 1)[None, :].to(tl.int64), mask=cm0, other=0.0).to(tl.float32)
            )
            acc4 += tl.sum(
                dy * tl.load(x_c_base + r1_offs + cols[None, :].to(tl.int64), mask=cm1, other=0.0).to(tl.float32)
            )
            acc5 += tl.sum(
                dy * tl.load(x_c_base + r1_offs + (cols + 1)[None, :].to(tl.int64), mask=cm2, other=0.0).to(tl.float32)
            )

            r2_offs = (rows + 2)[:, None].to(tl.int64) * L
            acc6 += tl.sum(
                dy * tl.load(x_c_base + r2_offs + (cols - 1)[None, :].to(tl.int64), mask=cm0, other=0.0).to(tl.float32)
            )
            acc7 += tl.sum(
                dy * tl.load(x_c_base + r2_offs + cols[None, :].to(tl.int64), mask=cm1, other=0.0).to(tl.float32)
            )
            acc8 += tl.sum(
                dy * tl.load(x_c_base + r2_offs + (cols + 1)[None, :].to(tl.int64), mask=cm2, other=0.0).to(tl.float32)
            )

    p_base = partial_ptr + pid_chunk * tl.cast(C_out * C_in * 9, tl.int64) + (c_out * C_in + c_in) * 9
    tl.store(p_base + 0, acc0)
    tl.store(p_base + 1, acc1)
    tl.store(p_base + 2, acc2)
    tl.store(p_base + 3, acc3)
    tl.store(p_base + 4, acc4)
    tl.store(p_base + 5, acc5)
    tl.store(p_base + 6, acc6)
    tl.store(p_base + 7, acc7)
    tl.store(p_base + 8, acc8)


@triton.jit
def _causal_bias_grad_partial_kernel(
    go_ptr,
    partial_ptr,
    N,
    C_out,
    L,
    ROWS_PER_PID: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """Reduce causal lower-triangle of grad_out over (N, L, L) into per-channel partial bias gradients."""
    pid_chunk = tl.program_id(0).to(tl.int64)
    c_out = tl.program_id(1).to(tl.int64)

    total_rows = N * L
    r_start = pid_chunk * ROWS_PER_PID
    r_end = tl.minimum(r_start + ROWS_PER_PID, total_rows)
    cols_base = tl.arange(0, BLOCK_L)

    acc = 0.0
    for r_flat in range(r_start, r_end):
        n = r_flat // L
        row = r_flat % L
        row_base = go_ptr + ((n * C_out + c_out) * L + row) * tl.cast(L, tl.int64)
        for c0 in range(0, L, BLOCK_L):
            cols = c0 + cols_base
            m = (cols < L) & (cols <= row)
            v = tl.load(row_base + cols.to(tl.int64), mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(v, axis=0)

    tl.store(partial_ptr + pid_chunk * tl.cast(C_out, tl.int64) + c_out, acc)


@triton.jit
def _mask_fwd_kernel(
    scores_ptr,
    out_ptr,
    stride_b,
    stride_m,
    stride_n,
    L,
    mask_val: tl.constexpr,
    BLOCK: tl.constexpr,
    num_warps: tl.constexpr,
):
    row_block = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    batch_id = tl.program_id(2).to(tl.int64)

    r_start = row_block * BLOCK
    c_start = col_block * BLOCK
    row_idx = r_start + tl.arange(0, BLOCK)
    col_idx = c_start + tl.arange(0, BLOCK)
    in_bounds = (row_idx[:, None] < L) & (col_idx[None, :] < L)

    sb = tl.cast(stride_b, tl.int64)
    sm = tl.cast(stride_m, tl.int64)
    sn = tl.cast(stride_n, tl.int64)
    offs = row_idx[:, None].to(tl.int64) * sm + col_idx[None, :].to(tl.int64) * sn
    out_ptrs = out_ptr + batch_id * sb + offs

    if c_start > r_start + BLOCK - 1:
        val = tl.full([BLOCK, BLOCK], mask_val, dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptrs, val, mask=in_bounds, cache_modifier=".cs")
        return

    future = col_idx[None, :] > row_idx[:, None]
    mask_load = in_bounds & ~future
    out = tl.load(scores_ptr + batch_id * sb + offs, mask=mask_load, other=mask_val, cache_modifier=".ca")
    tl.store(out_ptrs, out, mask=in_bounds, cache_modifier=".cs")


@triton.jit
def _mask_bwd_kernel(
    grad_in_ptr,
    out_ptr,
    stride_b,
    stride_m,
    stride_n,
    L,
    BLOCK: tl.constexpr,
    num_warps: tl.constexpr,
):
    row_block = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    batch_id = tl.program_id(2).to(tl.int64)

    r_start = row_block * BLOCK
    c_start = col_block * BLOCK
    row_idx = r_start + tl.arange(0, BLOCK)
    col_idx = c_start + tl.arange(0, BLOCK)
    in_bounds = (row_idx[:, None] < L) & (col_idx[None, :] < L)

    sb = tl.cast(stride_b, tl.int64)
    sm = tl.cast(stride_m, tl.int64)
    sn = tl.cast(stride_n, tl.int64)
    offs = row_idx[:, None].to(tl.int64) * sm + col_idx[None, :].to(tl.int64) * sn
    out_ptrs = out_ptr + batch_id * sb + offs

    if c_start > r_start + BLOCK - 1:
        zeros = tl.zeros([BLOCK, BLOCK], dtype=out_ptr.dtype.element_ty)
        tl.store(out_ptrs, zeros, mask=in_bounds, cache_modifier=".cs")
        return

    grad_vals = tl.load(grad_in_ptr + batch_id * sb + offs, mask=in_bounds, other=0.0, cache_modifier=".ca")
    future = col_idx[None, :] > row_idx[:, None]
    out = tl.where(future, tl.zeros([BLOCK, BLOCK], dtype=grad_vals.dtype), grad_vals)
    tl.store(out_ptrs, out, mask=in_bounds, cache_modifier=".wb")


def _mask_tile_settings(L: int):
    """Tile size for the 2D causal-mask kernels."""
    return min(_MASK_MAX_BLOCK, max(1, triton.next_power_of_2(L))), 4


def _mask_inf_forward(scores: torch.Tensor) -> torch.Tensor:
    *batch, L, _ = scores.shape
    N = math.prod(batch) if batch else 1
    if N == 0 or L == 0:
        return torch.empty_like(scores)
    scores_f = scores.view(N, L, L)
    out = torch.empty_like(scores_f)

    sb, sm, sn = scores_f.stride(0), scores_f.stride(1), scores_f.stride(2)
    BLOCK_SIZE, num_warps = _mask_tile_settings(L)
    grid = (triton.cdiv(L, BLOCK_SIZE), triton.cdiv(L, BLOCK_SIZE), N)
    with device_context(scores.device):
        _mask_fwd_kernel[grid](scores_f, out, sb, sm, sn, L, mask_val=-1e9, BLOCK=BLOCK_SIZE, num_warps=num_warps)
    return out.view(*batch, L, L)


def _mask_inf_backward(grad: torch.Tensor) -> torch.Tensor:
    *batch, L, _ = grad.shape
    N = math.prod(batch) if batch else 1
    if N == 0 or L == 0:
        return torch.empty_like(grad)
    grad_f = grad.view(N, L, L)
    out = torch.empty_like(grad_f)

    sb, sm, sn = grad_f.stride(0), grad_f.stride(1), grad_f.stride(2)
    BLOCK_SIZE, num_warps = _mask_tile_settings(L)
    grid = (triton.cdiv(L, BLOCK_SIZE), triton.cdiv(L, BLOCK_SIZE), N)
    with device_context(grad.device):
        _mask_bwd_kernel[grid](grad_f, out, sb, sm, sn, L, BLOCK=BLOCK_SIZE, num_warps=num_warps)
    return out.view(*batch, L, L)


def _mask_zero_forward(scores: torch.Tensor) -> torch.Tensor:
    *batch, L, _ = scores.shape
    N = math.prod(batch) if batch else 1
    if N == 0 or L == 0:
        return torch.empty_like(scores)
    scores_f = scores.view(N, L, L)
    out = torch.empty_like(scores_f)

    sb, sm, sn = scores_f.stride(0), scores_f.stride(1), scores_f.stride(2)
    BLOCK_SIZE, num_warps = _mask_tile_settings(L)
    grid = (triton.cdiv(L, BLOCK_SIZE), triton.cdiv(L, BLOCK_SIZE), N)
    with device_context(scores.device):
        _mask_fwd_kernel[grid](scores_f, out, sb, sm, sn, L, mask_val=0.0, BLOCK=BLOCK_SIZE, num_warps=num_warps)
    return out.view(*batch, L, L)


def _mask_zero_backward(grad: torch.Tensor) -> torch.Tensor:
    *batch, L, _ = grad.shape
    N = math.prod(batch) if batch else 1
    if N == 0 or L == 0:
        return torch.empty_like(grad)
    grad_f = grad.view(N, L, L)
    out = torch.empty_like(grad_f)

    sb, sm, sn = grad_f.stride(0), grad_f.stride(1), grad_f.stride(2)
    BLOCK_SIZE, num_warps = _mask_tile_settings(L)
    grid = (triton.cdiv(L, BLOCK_SIZE), triton.cdiv(L, BLOCK_SIZE), N)
    with device_context(grad.device):
        _mask_bwd_kernel[grid](grad_f, out, sb, sm, sn, L, BLOCK=BLOCK_SIZE, num_warps=num_warps)
    return out.view(*batch, L, L)


def _causal_softmax_forward(scores: torch.Tensor, top_pad: int = 0) -> torch.Tensor:
    *batch, L, _ = scores.shape
    N = math.prod(batch) if batch else 1
    out_L = L + top_pad
    probs = torch.empty((*batch, out_L, L), device=scores.device, dtype=scores.dtype)
    if N == 0 or L == 0:
        probs.zero_()
        return probs
    if top_pad > 0:
        probs[..., :top_pad, :].zero_()

    scores_f = scores.view(N, L, L)
    probs_f = probs.view(N, out_L, L)
    sb, sm, sn = scores_f.stride(0), scores_f.stride(1), scores_f.stride(2)
    osb, osm, osn = probs_f.stride(0), probs_f.stride(1), probs_f.stride(2)

    with device_context(scores.device):
        if L <= _CAUSAL_SOFTMAX_ONE_PASS_MAX_L:
            block_l = max(16, triton.next_power_of_2(L))
            num_warps = 4 if block_l <= 512 else 8
            _causal_softmax_fwd_1pass_kernel[(N, L)](
                scores_f,
                probs_f,
                sb,
                sm,
                sn,
                osb,
                osm,
                osn,
                top_pad,
                L,
                BLOCK_L=block_l,
                num_warps=num_warps,
            )
        else:
            _causal_softmax_fwd_tiled_kernel[(N, L)](
                scores_f,
                probs_f,
                sb,
                sm,
                sn,
                osb,
                osm,
                osn,
                top_pad,
                L,
                BLOCK_L=_CAUSAL_SOFTMAX_ONE_PASS_MAX_L,
                num_warps=8,
            )
    return probs


def _causal_softmax_backward(
    grad_probs: torch.Tensor, probs: torch.Tensor, gp_row_offset: int = 0, p_row_offset: int = 0
) -> torch.Tensor:
    *batch, L_out, L = probs.shape
    if probs.ndim >= 4:
        B_dim, C_dim = probs.shape[-4], probs.shape[-3]
    else:
        B_dim, C_dim = 1, probs.shape[-3]
    N = math.prod(batch) if batch else 1
    grad_scores = torch.empty((*batch, L, L), device=probs.device, dtype=probs.dtype)
    if N == 0 or L == 0:
        return grad_scores
    probs_f = probs.view(N, L_out, L)
    grad_scores_f = grad_scores.view(N, L, L)

    gp_sb = grad_probs.stride(0) if B_dim > 1 else 0
    gp_sc = grad_probs.stride(-3)
    gp_sm = grad_probs.stride(-2)
    gp_sn = grad_probs.stride(-1)

    pb, pm, pn = probs_f.stride(0), probs_f.stride(1), probs_f.stride(2)
    gsb, gsm, gsn = grad_scores_f.stride(0), grad_scores_f.stride(1), grad_scores_f.stride(2)

    with device_context(probs.device):
        if L <= _CAUSAL_SOFTMAX_ONE_PASS_MAX_L:
            block_l = max(16, triton.next_power_of_2(L))
            num_warps = 4 if block_l <= 512 else 8
            _causal_softmax_bwd_1pass_kernel[(N, L)](
                grad_probs,
                probs_f,
                grad_scores_f,
                gp_sb,
                gp_sc,
                gp_sm,
                gp_sn,
                pb,
                pm,
                pn,
                gsb,
                gsm,
                gsn,
                C_dim,
                gp_row_offset,
                p_row_offset,
                L,
                BLOCK_L=block_l,
                num_warps=num_warps,
            )
        else:
            _causal_softmax_bwd_tiled_kernel[(N, L)](
                grad_probs,
                probs_f,
                grad_scores_f,
                gp_sb,
                gp_sc,
                gp_sm,
                gp_sn,
                pb,
                pm,
                pn,
                gsb,
                gsm,
                gsn,
                C_dim,
                gp_row_offset,
                p_row_offset,
                L,
                BLOCK_L=_CAUSAL_SOFTMAX_ONE_PASS_MAX_L,
                num_warps=8,
            )
    return grad_scores


def _conv3x3_mask_fwd(conv_input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    b, c_in, h_in, L = conv_input.shape
    c_out = weight.shape[0]
    out = torch.empty((b, c_out, L, L), device=conv_input.device, dtype=conv_input.dtype)
    if b == 0 or L == 0:
        return out
    BM, BN = (32, 64) if conv_input.dtype == torch.float32 and L <= 1024 else (16, 128)
    grid = (triton.cdiv(L, BM), triton.cdiv(L, BN), b * c_out)
    with device_context(conv_input.device):
        _conv3x3_mask_fwd_kernel[grid](
            conv_input,
            weight,
            bias if bias is not None else weight,
            out,
            b,
            c_in,
            c_out,
            L,
            h_in,
            HAS_BIAS=bias is not None,
            BM=BM,
            BN=BN,
            num_warps=4,
        )
    return out


def _conv3x3_mask_dinput(grad_out: torch.Tensor, weight: torch.Tensor, c_in: int, top_pad: int) -> torch.Tensor:
    b, c_out, L, _ = grad_out.shape
    h_in = L + top_pad
    grad_probs = torch.empty((b, c_in, h_in, L), device=grad_out.device, dtype=grad_out.dtype)
    if b == 0 or L == 0:
        return grad_probs
    BM, BN = 16, 128
    grid = (triton.cdiv(h_in, BM), triton.cdiv(L, BN), b * c_in)
    with device_context(grad_out.device):
        _conv3x3_mask_dinput_kernel[grid](
            grad_out,
            weight,
            grad_probs,
            b,
            c_in,
            c_out,
            L,
            h_in,
            BM=BM,
            BN=BN,
            num_warps=4,
        )
    return grad_probs


def _conv3x3_mask_dw(conv_input: torch.Tensor, weight_shape, grad_out: torch.Tensor) -> torch.Tensor:
    b, c_in, h_in, L = conv_input.shape
    c_out = weight_shape[0]
    if b == 0 or L == 0:
        return torch.zeros(weight_shape, device=conv_input.device, dtype=conv_input.dtype)
    BM, BN = 16, 128
    total_tiles = b * triton.cdiv(L, BM) * triton.cdiv(L, BN)
    num_chunks = min(128, max(1, total_tiles))
    cpt = triton.cdiv(total_tiles, num_chunks)
    partial = torch.empty((num_chunks, c_out, c_in, 9), device=conv_input.device, dtype=torch.float32)
    with device_context(conv_input.device):
        _conv3x3_mask_dw_partial_kernel[(num_chunks, c_out * c_in)](
            conv_input,
            grad_out,
            partial,
            b,
            c_in,
            c_out,
            L,
            h_in,
            CHUNKS_PER_PID=cpt,
            BM=BM,
            BN=BN,
            num_warps=4,
        )
    return partial.sum(dim=0).view(c_out, c_in, 3, 3).to(conv_input.dtype)


def _causal_bias_grad(grad_out: torch.Tensor) -> torch.Tensor:
    b, c_out, L, _ = grad_out.shape
    if b == 0 or L == 0:
        return torch.zeros((c_out,), device=grad_out.device, dtype=grad_out.dtype)
    total_rows = b * L
    num_chunks = min(256, max(1, total_rows))
    rows_per_pid = triton.cdiv(total_rows, num_chunks)
    block_l = min(1024, max(16, triton.next_power_of_2(L)))
    partial = torch.empty((num_chunks, c_out), device=grad_out.device, dtype=torch.float32)
    with device_context(grad_out.device):
        _causal_bias_grad_partial_kernel[(num_chunks, c_out)](
            grad_out,
            partial,
            b,
            c_out,
            L,
            ROWS_PER_PID=rows_per_pid,
            BLOCK_L=block_l,
            num_warps=4,
        )
    return partial.sum(dim=0).to(grad_out.dtype)


def _conv2d_input_fast(grad_conv: torch.Tensor, weight: torch.Tensor, conv_input_shape, padding, groups: int):
    """Compute conv2d data gradient via cuDNN forward conv2d with flipped weights when stride=1, dilation=1."""
    c_in = conv_input_shape[1]
    h_in, w_in = conv_input_shape[2], conv_input_shape[3]
    c_out_per_g = weight.shape[0] // groups
    c_in_per_g = weight.shape[1]
    kh, kw = weight.shape[2], weight.shape[3]
    pad_h, pad_w = padding

    if pad_h == 0 and 0 <= pad_w <= kw - 1:
        if groups == 1:
            w_flip = weight.transpose(0, 1).flip(-2, -1).contiguous()
        else:
            w_flip = (
                weight.view(groups, c_out_per_g, c_in_per_g, kh, kw)
                .transpose(1, 2)
                .flip(-2, -1)
                .reshape(c_in, c_out_per_g, kh, kw)
                .contiguous()
            )
        out = F.conv2d(grad_conv, w_flip, bias=None, stride=1, padding=(kh - 1, kw - 1 - pad_w), groups=groups)
        if out.shape[1] == c_in and out.shape[2] >= h_in and out.shape[3] >= w_in:
            if out.shape[2] == h_in and out.shape[3] == w_in:
                return out
            return out[:, :, :h_in, :w_in].contiguous()
    return torch.nn.grad.conv2d_input(
        conv_input_shape,
        weight,
        grad_conv,
        stride=1,
        padding=padding,
        dilation=1,
        groups=groups,
    )


def _use_fused_conv3x3(L: int, c_in: int, c_out: int, kh: int, kw: int, stride, padding, dilation, groups: int) -> bool:
    return (
        L >= _FUSED_CONV3X3_MIN_L
        and c_in <= _FUSED_CONV3X3_MAX_C
        and c_out <= _FUSED_CONV3X3_MAX_C
        and kh == 3
        and kw == 3
        and stride == (1, 1)
        and padding == (0, 1)
        and dilation == (1, 1)
        and groups == 1
    )


class LigerMultiTokenAttentionFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, scores, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, sparse=False):
        activation_output = None
        out_flat_sparse = None
        ctx.sparse = sparse

        padding = _pair(padding)
        stride_p = _pair(stride)
        dilation_p = _pair(dilation)
        query_pad = dilation_p[0] * (weight.shape[-2] - 1)
        query_padding = (query_pad, 2 * padding[0] - query_pad)
        conv_padding = (0, padding[1])

        b, c_in, L, _ = scores.shape
        c_out = weight.shape[0]
        kh, kw = weight.shape[2], weight.shape[3]
        use_fused_3x3 = (
            not sparse
            and query_padding[1] == 0
            and _use_fused_conv3x3(L, c_in, c_out, kh, kw, stride_p, conv_padding, dilation_p, groups)
        )
        ctx.use_fused_3x3 = use_fused_3x3

        if sparse:
            if scores.dtype != torch.float32:
                raise RuntimeError("Liger sparse multi-token attention currently only supports fp32 input scores")
            scores_inf = _mask_inf_forward(scores)
            probs_sparse, out_flat_sparse = _sparsemax_forward(scores_inf, dim=-1)
            activation_output = probs_sparse
            # scores_inf is never read in sparsemax backward (which only uses out_flat_sparse).
            del scores_inf
            ctx.save_for_backward(activation_output, out_flat_sparse, weight, bias)
            ctx.out_flat_sparse_saved = True
            conv_input = F.pad(activation_output, (0, 0, *query_padding)) if any(query_padding) else activation_output
            out_conv = F.conv2d(
                conv_input,
                weight,
                bias,
                stride=stride_p,
                padding=conv_padding,
                dilation=dilation_p,
                groups=groups,
            )
            out = _mask_zero_forward(out_conv)
        elif use_fused_3x3:
            # Write top-padded softmax directly into (B, C, L + query_pad, L) to eliminate F.pad copy,
            # then fuse 3x3 conv2d + bias + causal zero mask into one Triton kernel.
            activation_output = _causal_softmax_forward(scores, top_pad=query_pad)
            ctx.save_for_backward(activation_output, weight, bias)
            ctx.out_flat_sparse_saved = False
            out = _conv3x3_mask_fwd(activation_output, weight, bias)
        else:
            activation_output = _causal_softmax_forward(scores, top_pad=0)
            ctx.save_for_backward(activation_output, weight, bias)
            ctx.out_flat_sparse_saved = False
            conv_input = F.pad(activation_output, (0, 0, *query_padding)) if any(query_padding) else activation_output
            out_conv = F.conv2d(
                conv_input,
                weight,
                bias,
                stride=stride_p,
                padding=conv_padding,
                dilation=dilation_p,
                groups=groups,
            )
            out = _mask_zero_forward(out_conv)

        ctx.query_padding = query_padding
        ctx.stride = stride_p
        ctx.padding = conv_padding
        ctx.dilation = dilation_p
        ctx.groups = groups
        ctx.dim = -1

        return out

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_out):
        if ctx.out_flat_sparse_saved:
            activation_output, out_flat_sparse, weight, bias = ctx.saved_tensors
        else:
            activation_output, weight, bias = ctx.saved_tensors
            out_flat_sparse = None

        use_sparsemax = ctx.sparse
        dim = ctx.dim
        stride, padding, dilation, groups = (ctx.stride, ctx.padding, ctx.dilation, ctx.groups)

        if ctx.use_fused_3x3:
            c_in = activation_output.shape[1]
            top_pad = ctx.query_padding[0]
            grad_probs = _conv3x3_mask_dinput(grad_out, weight, c_in, top_pad)
            grad_weight = _conv3x3_mask_dw(activation_output, weight.shape, grad_out)
            grad_bias = _causal_bias_grad(grad_out) if (bias is not None and ctx.needs_input_grad[2]) else None
            grad_scores = _causal_softmax_backward(
                grad_probs, activation_output, gp_row_offset=top_pad, p_row_offset=top_pad
            )
            return (grad_scores, grad_weight, grad_bias, None, None, None, None, None)

        grad_conv = _mask_zero_backward(grad_out)

        conv_input = (
            F.pad(activation_output, (0, 0, *ctx.query_padding)) if any(ctx.query_padding) else activation_output
        )
        if stride == (1, 1) and dilation == (1, 1):
            grad_probs = _conv2d_input_fast(grad_conv, weight, conv_input.shape, padding, groups)
        else:
            grad_probs = torch.nn.grad.conv2d_input(
                conv_input.shape, weight, grad_conv, stride=stride, padding=padding, dilation=dilation, groups=groups
            )
        grad_weight = torch.nn.grad.conv2d_weight(
            input=conv_input,
            weight_size=weight.shape,
            grad_output=grad_conv,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

        grad_bias = None
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_conv.sum(dim=(0, 2, 3))

        if use_sparsemax:
            if any(ctx.query_padding):
                grad_probs_unpadded = F.pad(grad_probs, (0, 0, -ctx.query_padding[0], -ctx.query_padding[1]))
            else:
                grad_probs_unpadded = grad_probs
            if not ctx.out_flat_sparse_saved or out_flat_sparse is None:
                raise RuntimeError("Internal error: Sparse flag is set but sparse tensor was not saved.")
            grad_scores = _sparsemax_backward(grad_probs_unpadded, out_flat_sparse, dim=dim)
            grad_scores = _mask_inf_backward(grad_scores)
        else:
            grad_scores = _causal_softmax_backward(
                grad_probs, activation_output, gp_row_offset=ctx.query_padding[0], p_row_offset=0
            )

        return (grad_scores, grad_weight, grad_bias, None, None, None, None, None)
