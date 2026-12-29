import math
import operator

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import compare_version
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import get_npu_core_count
from liger_kernel.ops.utils import set_large_grf_mode
from liger_kernel.utils import is_npu_available

if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
    try:
        # typical import path with dispatch available
        from triton.language.extra.libdevice import rsqrt
    except ModuleNotFoundError:
        # for working with NGC containers
        from triton.language.extra.cuda.libdevice import rsqrt
else:
    from triton.language.math import rsqrt


@triton.jit
def _layer_norm_forward_kernel(
    Y_ptr,  # pointer to output, shape (n_rows, n_cols)
    Y_row_stride,  # stride of each row in output
    X_ptr,  # pointer to input, shape (n_rows, n_cols)
    X_row_stride,  # stride of each row in input
    W_ptr,  # pointer to weights, shape (n_cols,)
    W_row_stride,  # stride of each row in weights
    B_ptr,  # pointer to bias, shape (n_cols,)
    B_row_stride,  # stride of each row in bias
    Mean_ptr,  # pointer to mean, shape (n_rows,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows,)
    RSTD_row_stride,  # stride of each row in rstd
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    References:
    https://arxiv.org/abs/1607.06450
    https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
    """
    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # Pre-load weights and bias in fp32 to avoid repeated conversions
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    B_row = tl.load(B_ptr + col_offsets, mask=mask, other=0.0)
    W_f32 = W_row.to(tl.float32)
    B_f32 = B_row.to(tl.float32)

    # Calculate pointers for this row
    row_X_ptr = X_ptr + row_idx * X_row_stride
    row_Y_ptr = Y_ptr + row_idx * Y_row_stride
    row_Mean_ptr = Mean_ptr + row_idx * Mean_row_stride
    row_RSTD_ptr = RSTD_ptr + row_idx * RSTD_row_stride

    # Load input data and convert to fp32 for numerical stability
    X_row = tl.load(row_X_ptr + col_offsets, mask=mask, other=0.0)
    X_f32 = X_row.to(tl.float32)

    # Compute statistics in fp32 for numerical stability
    mean = tl.sum(X_f32, axis=0) / n_cols
    X_centered = X_f32 - mean
    # Apply mask to variance calculation to exclude contributions from masked elements
    X_centered_masked = tl.where(mask, X_centered, 0.0)
    var = tl.sum(X_centered_masked * X_centered_masked, axis=0) / n_cols
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    # Preserve the fp32 statistics used by forward for the backward pass.
    tl.store(row_Mean_ptr, mean)
    tl.store(row_RSTD_ptr, rstd)

    # Fused normalization and affine transformation
    # Y = (X - mean) * rstd * W + B = X_centered * rstd * W + B
    Y_f32 = X_centered * rstd * W_f32 + B_f32

    # Store output (single conversion back to original dtype)
    tl.store(row_Y_ptr + col_offsets, Y_f32.to(X_row.dtype), mask=mask)


@triton.jit
def _layer_norm_backward_kernel(
    X_ptr,  # pointer to input, shape (n_rows, n_cols)
    stride_x,  # stride of each row in input
    W_ptr,  # pointer to weights, shape (n_cols,)
    Mean_ptr,  # pointer to mean, shape (n_rows,)
    stride_mean,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows,)
    stride_rstd,  # stride of each row in rstd
    DX_ptr,  # pointer to input grad, shape (n_rows, n_cols)
    stride_dx,  # stride of each row in input grad
    DW_ptr,  # pointer to weights grad, shape (n_cols,)
    stride_dw,  # stride of each row in weights grad
    DB_ptr,  # pointer to bias grad, shape (n_cols,)
    stride_db,  # stride of each row in bias grad
    DY_ptr,  # pointer to output grad, shape (n_rows, n_cols)
    stride_dy,  # stride of each row in output grad
    n_rows,
    n_cols,
    rows_per_program: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_DW: tl.constexpr = True,
    COMPUTE_DB: tl.constexpr = True,
):
    """
    References:
    https://arxiv.org/abs/1607.06450
    https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
    """
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = min((row_block_id + 1) * rows_per_program, n_rows)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    if COMPUTE_DW:
        dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    if COMPUTE_DB:
        db_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Pre-load weights once (same optimization as forward pass)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    w_f32 = w.to(tl.float32)

    for row_idx in range(row_start, row_end):
        # Calculate pointers for this specific row
        row_X_ptr = X_ptr + row_idx * stride_x
        row_DX_ptr = DX_ptr + row_idx * stride_dx
        row_DY_ptr = DY_ptr + row_idx * stride_dy
        row_Mean_ptr = Mean_ptr + row_idx * stride_mean
        row_RSTD_ptr = RSTD_ptr + row_idx * stride_rstd

        # Load data for this row
        x = tl.load(row_X_ptr + cols, mask=mask, other=0.0)
        dy = tl.load(row_DY_ptr + cols, mask=mask, other=0.0)
        mean = tl.load(row_Mean_ptr)
        rstd = tl.load(row_RSTD_ptr)

        # Convert to fp32 for numerical stability
        x_f32 = x.to(tl.float32)
        dy_f32 = dy.to(tl.float32)
        mean_f32 = mean.to(tl.float32)
        rstd_f32 = rstd.to(tl.float32)

        # Compute backward pass for this row
        x_hat = (x_f32 - mean_f32) * rstd_f32
        wdy = w_f32 * dy_f32
        c1 = tl.sum(x_hat * wdy, axis=0) / n_cols
        c2 = tl.sum(wdy, axis=0) / n_cols
        dx = (wdy - (x_hat * c1 + c2)) * rstd_f32

        # Store input gradient
        tl.store(row_DX_ptr + cols, dx, mask=mask)

        # Accumulate weight and bias gradients for this thread block's assigned rows
        if COMPUTE_DW:
            dw = dy_f32 * x_hat
            dW_row += dw
        if COMPUTE_DB:
            db = dy_f32
            db_row += db

    if COMPUTE_DW:
        tl.store(DW_ptr + row_block_id * stride_dw + cols, dW_row, mask=mask)
    if COMPUTE_DB:
        tl.store(DB_ptr + row_block_id * stride_db + cols, db_row, mask=mask)


_WIDE_ROW_THRESHOLD = 16384


@triton.jit
def _layer_norm_forward_tiled_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    B_ptr,
    Mean_ptr,
    Mean_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    row_X_ptr = X_ptr + row_idx * X_row_stride
    row_Y_ptr = Y_ptr + row_idx * Y_row_stride
    offs_base = tl.arange(0, BLOCK_SIZE)

    # Shifted single-pass statistics avoid a third read of X while remaining stable on shifted inputs.
    shift = tl.load(row_X_ptr).to(tl.float32)
    s1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        mask = cols < n_cols
        x = tl.load(row_X_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        d = tl.where(mask, x - shift, 0.0)
        s1 += d
        s2 += d * d
    delta = tl.sum(s1, axis=0) / n_cols
    mean = shift + delta
    var = tl.maximum(tl.sum(s2, axis=0) / n_cols - delta * delta, 0.0)
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    tl.store(Mean_ptr + row_idx * Mean_row_stride, mean)
    tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        mask = cols < n_cols
        x = tl.load(row_X_ptr + cols, mask=mask, other=0.0)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x.to(tl.float32) - mean) * rstd * w + b
        tl.store(row_Y_ptr + cols, y.to(x.dtype), mask=mask)


@triton.jit
def _layer_norm_backward_dx_tiled_kernel(
    X_ptr,
    stride_x,
    W_ptr,
    Mean_ptr,
    stride_mean,
    RSTD_ptr,
    stride_rstd,
    DX_ptr,
    stride_dx,
    DY_ptr,
    stride_dy,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    row_X = X_ptr + row_idx * stride_x
    row_DY = DY_ptr + row_idx * stride_dy
    row_DX = DX_ptr + row_idx * stride_dx
    mean = tl.load(Mean_ptr + row_idx * stride_mean).to(tl.float32)
    rstd = tl.load(RSTD_ptr + row_idx * stride_rstd).to(tl.float32)
    offs_base = tl.arange(0, BLOCK_SIZE)

    c1_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    c2_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        mask = cols < n_cols
        x = tl.load(row_X + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(row_DY + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = (x - mean) * rstd
        wdy = w * dy
        c1_acc += tl.where(mask, x_hat * wdy, 0.0)
        c2_acc += tl.where(mask, wdy, 0.0)
    c1 = tl.sum(c1_acc, axis=0) / n_cols
    c2 = tl.sum(c2_acc, axis=0) / n_cols

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + offs_base
        mask = cols < n_cols
        x = tl.load(row_X + cols, mask=mask, other=0.0)
        dy = tl.load(row_DY + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = (x.to(tl.float32) - mean) * rstd
        wdy = w * dy
        dx = (wdy - (x_hat * c1 + c2)) * rstd
        tl.store(row_DX + cols, dx.to(x.dtype), mask=mask)


@triton.jit
def _layer_norm_backward_dwdb_tiled_kernel(
    X_ptr,
    stride_x,
    Mean_ptr,
    stride_mean,
    RSTD_ptr,
    stride_rstd,
    DY_ptr,
    stride_dy,
    DW_ptr,
    stride_dw,
    DB_ptr,
    stride_db,
    n_rows,
    n_cols,
    rows_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
):
    col_pid = tl.program_id(0).to(tl.int64)
    split_pid = tl.program_id(1).to(tl.int64)
    cols = col_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols

    row_start = split_pid * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, n_rows)

    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for r0 in range(row_start, row_end, BLOCK_M):
        rows = r0 + tl.arange(0, BLOCK_M)
        row_mask = rows < row_end
        mask = row_mask[:, None] & col_mask[None, :]
        dy = tl.load(
            DY_ptr + rows[:, None] * stride_dy + cols[None, :],
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if COMPUTE_DB:
            db_acc += tl.sum(dy, axis=0)
        if COMPUTE_DW:
            x = tl.load(
                X_ptr + rows[:, None] * stride_x + cols[None, :],
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            mean = tl.load(Mean_ptr + rows * stride_mean, mask=row_mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + rows * stride_rstd, mask=row_mask, other=0.0).to(tl.float32)
            x_hat = (x - mean[:, None]) * rstd[:, None]
            dw_acc += tl.sum(dy * x_hat, axis=0)

    if COMPUTE_DW:
        tl.store(DW_ptr + split_pid * stride_dw + cols, dw_acc, mask=col_mask)
    if COMPUTE_DB:
        tl.store(DB_ptr + split_pid * stride_db + cols, db_acc, mask=col_mask)


def layer_norm_forward(X, W, B, eps):
    """
    Args:
        X: Input tensor of shape (..., hidden_size)
        W: Weight tensor of shape (hidden_size,)
        B: Bias tensor of shape (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        Tuple of (output, input, mean, rstd, block_size, num_warps)
    """
    shape = X.shape
    dim = shape[-1]
    X = X.view(-1, dim)
    n_rows, n_cols = X.shape

    # Validate input dimensions
    if X.shape[1] != W.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: input feature size (X.shape[1]={X.shape[1]}) "
            f"must match weight size (W.shape[0]={W.shape[0]})"
        )

    # Allocate output tensors
    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    Mean = torch.empty(n_rows, dtype=torch.float32, device=X.device)
    RSTD = torch.empty(n_rows, dtype=torch.float32, device=X.device)

    if n_cols > _WIDE_ROW_THRESHOLD:
        BLOCK_SIZE = 4096 if n_rows >= 256 else 8192
        num_warps = 8
        if n_rows > 0:
            _layer_norm_forward_tiled_kernel[(n_rows,)](
                Y,
                Y.stride(0),
                X,
                X.stride(0),
                W,
                B,
                Mean,
                Mean.stride(0),
                RSTD,
                RSTD.stride(0),
                n_cols,
                eps,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=num_warps,
            )
        return Y.view(*shape), X, Mean, RSTD, BLOCK_SIZE, num_warps

    # Calculate optimal block size and warp configuration
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    # XPU-specific optimization
    kernel_args = {}
    if X.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    # Launch kernel with one thread block per row for optimal performance
    grid = (n_rows,)
    _layer_norm_forward_kernel[grid](
        Y,
        Y.stride(0),
        X,
        X.stride(0),
        W,
        W.stride(0),
        B,
        B.stride(0),
        Mean,
        Mean.stride(0),
        RSTD,
        RSTD.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        **kernel_args,
    )

    return Y.view(*shape), X, Mean, RSTD, BLOCK_SIZE, num_warps


def layer_norm_backward(dY, X, W, B, Mean, RSTD, needs_dw=None, needs_db=None):
    """
    Args:
        dY: Gradient of output
        X: Input tensor
        W: Weight tensor
        B: Bias tensor
        Mean: Pre-computed mean
        RSTD: Pre-computed reciprocal standard deviation
        needs_dw: Whether to compute gradient of weight
        needs_db: Whether to compute gradient of bias

    Returns:
        Tuple of (input_grad, weight_grad, bias_grad)
    """
    shape = dY.shape
    dim = shape[-1]
    dY = dY.view(-1, dim)
    n_rows, n_cols = dY.shape

    compute_dw = True if needs_dw is None else needs_dw
    compute_db = True if needs_db is None else needs_db

    if n_cols > _WIDE_ROW_THRESHOLD:
        DX = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
        if n_rows == 0:
            DW = torch.zeros((n_cols,), dtype=W.dtype, device=W.device) if compute_dw else None
            DB = torch.zeros((n_cols,), dtype=B.dtype, device=B.device) if compute_db else None
            return DX.view(*shape), DW, DB

        block_size = 4096 if n_rows >= 256 else 8192
        _layer_norm_backward_dx_tiled_kernel[(n_rows,)](
            X,
            X.stride(0),
            W,
            Mean,
            Mean.stride(0),
            RSTD,
            RSTD.stride(0),
            DX,
            DX.stride(0),
            dY,
            dY.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )

        DW = None
        DB = None
        if compute_dw or compute_db:
            block_n = 128
            block_m = 32
            col_tiles = triton.cdiv(n_cols, block_n)
            num_splits = 1 if n_rows <= 512 else min(8, triton.cdiv(n_rows, 256))
            rows_per_split = triton.cdiv(n_rows, num_splits)
            if num_splits == 1:
                DW_buf = torch.empty((n_cols,), dtype=W.dtype, device=W.device) if compute_dw else X
                DB_buf = torch.empty((n_cols,), dtype=B.dtype, device=B.device) if compute_db else X
                _layer_norm_backward_dwdb_tiled_kernel[(col_tiles, 1)](
                    X,
                    X.stride(0),
                    Mean,
                    Mean.stride(0),
                    RSTD,
                    RSTD.stride(0),
                    dY,
                    dY.stride(0),
                    DW_buf,
                    0,
                    DB_buf,
                    0,
                    n_rows,
                    n_cols,
                    rows_per_split,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    COMPUTE_DW=compute_dw,
                    COMPUTE_DB=compute_db,
                    num_warps=4,
                )
                DW = DW_buf if compute_dw else None
                DB = DB_buf if compute_db else None
            else:
                DW_part = torch.empty((num_splits, n_cols), dtype=torch.float32, device=W.device) if compute_dw else X
                DB_part = torch.empty((num_splits, n_cols), dtype=torch.float32, device=B.device) if compute_db else X
                _layer_norm_backward_dwdb_tiled_kernel[(col_tiles, num_splits)](
                    X,
                    X.stride(0),
                    Mean,
                    Mean.stride(0),
                    RSTD,
                    RSTD.stride(0),
                    dY,
                    dY.stride(0),
                    DW_part,
                    DW_part.stride(0) if compute_dw else 0,
                    DB_part,
                    DB_part.stride(0) if compute_db else 0,
                    n_rows,
                    n_cols,
                    rows_per_split,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    COMPUTE_DW=compute_dw,
                    COMPUTE_DB=compute_db,
                    num_warps=4,
                )
                DW = DW_part.sum(dim=0).to(W.dtype) if compute_dw else None
                DB = DB_part.sum(dim=0).to(B.dtype) if compute_db else None

        return DX.view(*shape), DW, DB

    sm_count = 1
    if X.device.type == "cuda":
        sm_count = torch.cuda.get_device_properties(X.device).multi_processor_count
    elif X.device.type == "xpu":
        sm_count = torch.xpu.get_device_properties(X.device).gpu_eu_count
    elif X.device.type == "npu":
        sm_count = get_npu_core_count()

    # fp32 for numerical stability especially.
    _DW = torch.empty((sm_count, n_cols), dtype=torch.float32, device=W.device) if compute_dw else None
    _DB = torch.empty((sm_count, n_cols), dtype=torch.float32, device=W.device) if compute_db else None

    # Calculate optimal block size and warp configuration
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    if n_cols > BLOCK_SIZE:
        raise RuntimeError(f"Feature dimension {n_cols} exceeds maximum supported size of {BLOCK_SIZE}.")
    rows_per_program = math.ceil(n_rows / sm_count)
    grid = (sm_count,)

    # Allocate gradient tensors
    DX = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)

    kernel_args = {"num_warps": num_warps}
    # XPU-specific optimization
    if X.device.type == "xpu":
        kernel_args.update({"num_warps": 32, "num_stages": 4})
        set_large_grf_mode(kernel_args)

    # Launch kernel with one thread block per row for optimal performance
    _layer_norm_backward_kernel[grid](
        X,
        X.stride(0),
        W,
        Mean,
        Mean.stride(0),
        RSTD,
        RSTD.stride(0),
        DX,
        DX.stride(0),
        _DW,
        _DW.stride(0) if compute_dw else 0,
        _DB,
        _DB.stride(0) if compute_db else 0,
        dY,
        dY.stride(0),
        n_rows,
        n_cols,
        rows_per_program=rows_per_program,
        BLOCK_SIZE=BLOCK_SIZE,
        COMPUTE_DW=compute_dw,
        COMPUTE_DB=compute_db,
        **kernel_args,
    )

    DX = DX.view(*shape)
    DW = _DW.sum(dim=0).to(W.dtype) if compute_dw else None
    DB = _DB.sum(dim=0).to(B.dtype) if compute_db else None

    return DX, DW, DB


class LigerLayerNormFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, X, W, B, eps):
        Y, X, Mean, RSTD, BLOCK_SIZE, num_warps = layer_norm_forward(X, W, B, eps)
        ctx.save_for_backward(X, W, B, Mean, RSTD)
        return Y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        X, W, B, Mean, RSTD = ctx.saved_tensors
        needs_dw = ctx.needs_input_grad[1]
        needs_db = ctx.needs_input_grad[2]
        DX, DW, DB = layer_norm_backward(dY, X, W, B, Mean, RSTD, needs_dw=needs_dw, needs_db=needs_db)
        return DX, DW, DB, None
