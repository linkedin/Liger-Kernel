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
from liger_kernel.ops.utils import torch_to_triton_dtype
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


_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)
_TILED_FWD_THRESHOLD = 32768
_TILED_BWD_THRESHOLD = 16384
_TILED_BLOCK_SIZE = 8192
_TILED_NUM_WARPS = 16


@triton.jit
def _fused_add_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,  # output residual
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,  # input residual
    R_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,  # constexpr so the `if` blocks can be optimized out
    BLOCK_SIZE: tl.constexpr,
):
    """
    This kernel computes the following:
    1. hidden_states = residual + hidden_states
    2. residual = hidden_states
    3. hidden_states = rmsnorm(hidden_states)

    This is a commonly used pattern in the decoder layers of LLMs.
    Some examples:
    1. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/qwen3/modeling_qwen3.py#L271
    2. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/llama4/modeling_llama4.py#L393

    This kernel is inspired by the rms_norm forward kernel, and is adapted to support the residual addition in the forward pass.
    The backward pass is also adapted to support the residual addition in the backward pass.
    """

    row_idx = tl.program_id(0).to(tl.int64)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    Y_ptr += row_idx * Y_row_stride
    S_ptr += row_idx * S_row_stride
    X_ptr += row_idx * X_row_stride
    R_ptr += row_idx * R_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    X_row = tl.load(X_ptr + col_offsets, mask=mask, other=0)
    R_row = tl.load(R_ptr + col_offsets, mask=mask, other=0)
    S_row = X_row + R_row
    tl.store(S_ptr + col_offsets, S_row, mask=mask)
    S_row_dtype = S_row.dtype
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0)

    # On Llama, only rstd is computed on fp32
    if casting_mode == _CASTING_MODE_LLAMA:
        S_row = S_row.to(tl.float32)

    # Gemma computes everything on fp32, and then casts back the output to the original dtype
    if casting_mode == _CASTING_MODE_GEMMA:
        W_row = W_row.to(tl.float32)
        S_row = S_row.to(tl.float32)

    if casting_mode == _CASTING_MODE_NONE:
        eps = tl.cast(eps, S_row_dtype)
        offset = tl.cast(offset, S_row_dtype)
    else:
        # Force fp32 scalars: Inductor may use fp64 under torch.compile and tank throughput.
        eps = tl.cast(eps, tl.float32)
        offset = tl.cast(offset, tl.float32)

    mean_square = tl.sum(S_row * S_row, axis=0) / n_cols
    rstd = rsqrt(mean_square + eps)

    # We can save time by caching rms with minimal memory overhead
    # because rms is much smaller compared to X_row, as rms is for each row.
    # However, on the computation side, it can save 4 operations (*, sum, /, sqrt).
    tl.store(RSTD_ptr, rstd)

    S_row = S_row * rstd

    # On Llama, the multiplication with the weight is done on the original dtype
    if casting_mode == _CASTING_MODE_LLAMA:
        S_row = S_row.to(S_row_dtype)

    Y_row = S_row * (offset + W_row)

    if casting_mode == _CASTING_MODE_GEMMA:
        Y_row = Y_row.to(S_row_dtype)

    tl.store(Y_ptr + col_offsets, Y_row, mask=mask)


@triton.jit
def _fused_add_rms_norm_backward_kernel(
    dY_ptr,
    dY_row_stride,
    dS_out_ptr,
    dS_out_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    rows_per_program: tl.constexpr,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    has_dS_out: tl.constexpr,
    COMPUTE_DW: tl.constexpr = True,
):
    """
    This kernel is adapted from the rms_norm backward kernel, and is adapted to support the residual
    addition in the backward pass. For the following code pattern:
    1. hidden_states = residual + hidden_states
    2. residual = hidden_states
    3. hidden_states = rmsnorm(hidden_states)

    The gradient of hidden_states and residual comes out be exactly same. The value of this gradient is
    the sum of the gradient of the hidden_states in step 3 and the gradient of the residual in step 2.

    The backward pass computation logic is same as the rms_norm backward kernel, except that the gradient
    of the hidden_states in step 3 and the gradient of the residual in step 2 are summed up.

    NOTE: The computation order below is intentionally structured to reduce register pressure.
    dW is accumulated before computing dX so the compiler can reuse dY_row's registers for m.
    The dX formula is factored as `rstd * m + c * X` (c is a scalar) to minimize live vectors.
    """

    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = min((row_block_id + 1) * rows_per_program, n_rows)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    if COMPUTE_DW:
        dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    W_row = W_row + tl.cast(offset, tl.float32)

    for row_idx in range(row_start, row_end):
        dy_base = dY_ptr + row_idx * dY_row_stride
        dx_base = dX_ptr + row_idx * dX_row_stride
        x_base = X_ptr + row_idx * X_row_stride
        rstd_base = RSTD_ptr + row_idx * RSTD_row_stride

        dY_row = tl.load(dy_base + col_offsets, mask=mask, other=0.0)
        X_row = tl.load(x_base + col_offsets, mask=mask, other=0.0)
        rstd_row = tl.load(rstd_base)

        X_row = X_row.to(tl.float32)

        # Calculate the gradient of W first to reduce peak register liveness
        if COMPUTE_DW:
            if casting_mode == _CASTING_MODE_LLAMA:
                dW_row += dY_row * (X_row * rstd_row).to(X_dtype)
            else:
                # here X_row is already in fp32 (see previous cast)
                dW_row += dY_row * (X_row * rstd_row)

        # Different backward graphs for different casting modes
        if casting_mode == _CASTING_MODE_LLAMA:
            m = (dY_row * W_row).to(tl.float32)
        elif casting_mode == _CASTING_MODE_GEMMA:
            dY_row = dY_row.to(tl.float32)
            m = dY_row * W_row
        else:
            m = dY_row * W_row

        # dX = rstd * m - (rstd^3 / n_cols) * dot(m, X) * X + dS_out
        dot = tl.sum(m * X_row, axis=0)
        c = -(1.0 / n_cols) * rstd_row * rstd_row * rstd_row * dot
        dX_row = rstd_row * m + c * X_row

        if has_dS_out:
            ds_base = dS_out_ptr + row_idx * dS_out_row_stride
            dS_out_row = tl.load(ds_base + col_offsets, mask=mask, other=0.0)
            dX_row += dS_out_row

        tl.store(dx_base + col_offsets, dX_row.to(X_dtype), mask=mask)

    if COMPUTE_DW:
        tl.store(dW_ptr + row_block_id * dW_row_stride + col_offsets, dW_row, mask=mask)



@triton.jit
def _fused_add_rms_norm_forward_tiled_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    Y_ptr += row_idx * Y_row_stride
    S_ptr += row_idx * S_row_stride
    X_ptr += row_idx * X_row_stride
    R_ptr += row_idx * R_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    offs = tl.arange(0, BLOCK_SIZE)
    s_dtype = X_ptr.dtype.element_ty
    acc_dtype = s_dtype if casting_mode == _CASTING_MODE_NONE else tl.float32

    sum_sq = tl.zeros((), dtype=acc_dtype)
    for col_off in range(0, n_cols, BLOCK_SIZE):
        cols = col_off + offs
        mask = cols < n_cols
        x_tile = tl.load(X_ptr + cols, mask=mask, other=0.0)
        r_tile = tl.load(R_ptr + cols, mask=mask, other=0.0)
        s_tile = x_tile + r_tile
        tl.store(S_ptr + cols, s_tile, mask=mask)
        if casting_mode != _CASTING_MODE_NONE:
            s_tile = s_tile.to(tl.float32)
        sum_sq += tl.sum(s_tile * s_tile, axis=0)

    if casting_mode == _CASTING_MODE_NONE:
        eps_c = tl.cast(eps, s_dtype)
        offset_c = tl.cast(offset, s_dtype)
    else:
        eps_c = tl.cast(eps, tl.float32)
        offset_c = tl.cast(offset, tl.float32)

    mean_square = sum_sq / n_cols
    rstd = rsqrt(mean_square + eps_c)
    tl.store(RSTD_ptr, rstd)

    for col_off in range(0, n_cols, BLOCK_SIZE):
        cols = col_off + offs
        mask = cols < n_cols
        s_tile = tl.load(S_ptr + cols, mask=mask, other=0.0)
        w_tile = tl.load(W_ptr + cols, mask=mask, other=0.0)
        if casting_mode == _CASTING_MODE_LLAMA:
            s_norm = (s_tile.to(tl.float32) * rstd).to(s_dtype)
            y_tile = s_norm * (offset_c + w_tile)
        elif casting_mode == _CASTING_MODE_GEMMA:
            y_tile = (s_tile.to(tl.float32) * rstd * (offset_c + w_tile.to(tl.float32))).to(s_dtype)
        else:
            y_tile = (s_tile * rstd) * (offset_c + w_tile)
        tl.store(Y_ptr + cols, y_tile, mask=mask)


@triton.jit
def _fused_add_rms_norm_backward_dx_tiled_kernel(
    dY_ptr,
    dY_row_stride,
    dS_out_ptr,
    dS_out_row_stride,
    dX_ptr,
    dX_row_stride,
    S_ptr,
    S_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    offset,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    has_dS_out: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    dy_base = dY_ptr + row_idx * dY_row_stride
    dx_base = dX_ptr + row_idx * dX_row_stride
    s_base = S_ptr + row_idx * S_row_stride
    rstd_row = tl.load(RSTD_ptr + row_idx * RSTD_row_stride).to(tl.float32)
    offset_f = tl.cast(offset, tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)

    dot = tl.zeros((), dtype=tl.float32)
    for col_off in range(0, n_cols, BLOCK_SIZE):
        cols = col_off + offs
        mask = cols < n_cols
        dy_tile = tl.load(dy_base + cols, mask=mask, other=0.0)
        s_tile = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
        w_tile = tl.load(W_ptr + cols, mask=mask, other=0.0) + offset_f
        if casting_mode == _CASTING_MODE_LLAMA:
            m = (dy_tile * w_tile).to(tl.float32)
        elif casting_mode == _CASTING_MODE_GEMMA:
            m = dy_tile.to(tl.float32) * w_tile
        else:
            m = (dy_tile * w_tile).to(tl.float32)
        dot += tl.sum(m * s_tile, axis=0)

    c = -(1.0 / n_cols) * rstd_row * rstd_row * rstd_row * dot
    if has_dS_out:
        ds_base = dS_out_ptr + row_idx * dS_out_row_stride

    for col_off in range(0, n_cols, BLOCK_SIZE):
        cols = col_off + offs
        mask = cols < n_cols
        dy_tile = tl.load(dy_base + cols, mask=mask, other=0.0)
        s_tile = tl.load(s_base + cols, mask=mask, other=0.0).to(tl.float32)
        w_tile = tl.load(W_ptr + cols, mask=mask, other=0.0) + offset_f
        if casting_mode == _CASTING_MODE_LLAMA:
            m = (dy_tile * w_tile).to(tl.float32)
        elif casting_mode == _CASTING_MODE_GEMMA:
            m = dy_tile.to(tl.float32) * w_tile
        else:
            m = (dy_tile * w_tile).to(tl.float32)
        dx_tile = rstd_row * m + c * s_tile
        if has_dS_out:
            ds_tile = tl.load(ds_base + cols, mask=mask, other=0.0)
            dx_tile += ds_tile
        tl.store(dx_base + cols, dx_tile.to(X_dtype), mask=mask)


@triton.jit
def _fused_add_rms_norm_backward_dw_tiled_kernel(
    dY_ptr,
    dY_row_stride,
    S_ptr,
    S_row_stride,
    X_dtype: tl.constexpr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    rows_per_split,
    casting_mode: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    col_pid = tl.program_id(0).to(tl.int64)
    split_pid = tl.program_id(1).to(tl.int64)

    cols = col_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < n_cols

    row_start = split_pid * rows_per_split
    row_end = tl.minimum(row_start + rows_per_split, n_rows)

    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_offs = tl.arange(0, BLOCK_M)
    for row_base in range(row_start, row_end, BLOCK_M):
        rows = row_base + row_offs
        row_mask = rows < row_end
        mask = row_mask[:, None] & col_mask[None, :]
        dy_tile = tl.load(dY_ptr + rows[:, None] * dY_row_stride + cols[None, :], mask=mask, other=0.0)
        s_tile = tl.load(S_ptr + rows[:, None] * S_row_stride + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + rows * RSTD_row_stride, mask=row_mask, other=0.0).to(tl.float32)
        if casting_mode == _CASTING_MODE_LLAMA:
            dw_acc += tl.sum((dy_tile * (s_tile * rstd[:, None]).to(X_dtype)).to(tl.float32), axis=0)
        else:
            dw_acc += tl.sum(dy_tile.to(tl.float32) * (s_tile * rstd[:, None]), axis=0)

    tl.store(dW_ptr + split_pid * dW_row_stride + cols, dw_acc.to(dW_ptr.dtype.element_ty), mask=col_mask)

_str_to_casting_mode = {
    "llama": _CASTING_MODE_LLAMA.value,
    "gemma": _CASTING_MODE_GEMMA.value,
    "none": _CASTING_MODE_NONE.value,
}


def fused_add_rms_norm_forward(X, R, W, eps, offset, casting_mode):
    if not isinstance(casting_mode, int):
        assert casting_mode in _str_to_casting_mode, f"Invalid casting mode: {casting_mode}"
        casting_mode = _str_to_casting_mode[casting_mode]
    else:
        assert casting_mode in _str_to_casting_mode.values(), f"Invalid casting mode: {casting_mode}"

    shape = X.shape
    dim = shape[-1]
    X = X.view(-1, dim)
    R = R.view(-1, dim)
    n_rows, n_cols = X.shape
    use_tiled_fwd = n_cols > _TILED_FWD_THRESHOLD
    if use_tiled_fwd:
        BLOCK_SIZE = _TILED_BLOCK_SIZE
        num_warps = _TILED_NUM_WARPS
    else:
        BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    num_stages = 2

    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    S = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    # RSTD is to cache rstd for each row
    # RSTD is always computed/stored in fp32 if we are using Llama or Gemma casting mode
    rstd_dtype = torch.float32 if casting_mode in (_CASTING_MODE_LLAMA.value, _CASTING_MODE_GEMMA.value) else X.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X.device)

    # Check constraints.
    assert X.shape[1] == W.shape[0], "Incompatible hidden size dimension between tensor1.shape[1] and tensor2.shape[0]"

    # XPU-specific optimization
    kernel_args = {}
    if X.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    if n_rows > 0:
        if use_tiled_fwd:
            _fused_add_rms_norm_forward_tiled_kernel[(n_rows,)](
                Y,
                Y.stride(0),
                S,
                S.stride(0),
                X,
                X.stride(0),
                R,
                R.stride(0),
                W,
                W.stride(0),
                RSTD,
                RSTD.stride(0),
                n_cols,
                eps,
                offset,
                casting_mode,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=num_warps,
                num_stages=num_stages,
                **kernel_args,
            )
        else:
            # TODO: add _block_fused_add_rms_norm_forward_kernel
            _fused_add_rms_norm_forward_kernel[(n_rows,)](
                Y,
                Y.stride(0),
                S,
                S.stride(0),
                X,
                X.stride(0),
                R,
                R.stride(0),
                W,
                W.stride(0),
                RSTD,
                RSTD.stride(0),
                n_cols,
                eps,
                offset,
                casting_mode,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=num_warps,
                num_stages=num_stages,
                **kernel_args,  # XPU-specific optimization
            )

    return Y.view(*shape), S.view(*shape), RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode


def fused_add_rms_norm_backward(
    dY, dS_out, S, W, RSTD, offset, casting_mode, BLOCK_SIZE, num_warps, num_stages, in_place, needs_dw=None
):
    shape = dY.shape
    dim = shape[-1]
    dY = dY.view(-1, dim)
    has_dS_out = dS_out is not None
    if has_dS_out:
        dS_out = dS_out.view(-1, dim)
    S = S.view(-1, dim)
    n_rows, n_cols = dY.shape

    compute_dw = True if needs_dw is None else needs_dw

    if in_place is True:
        dX = dY
    else:
        dX = torch.empty_like(dY)

    # XPU-specific optimization
    kernel_args = {}
    if S.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    if n_cols > _TILED_BWD_THRESHOLD:
        if n_rows == 0:
            dW = torch.zeros_like(W) if compute_dw else None
            return dX.view(*shape), dX.view(*shape), dW

        # Run dW reduction before dX so in_place=True (dX aliasing dY) stays safe.
        if compute_dw:
            num_splits = 1 if n_rows <= 512 else min(8, triton.cdiv(n_rows, 512))
            rows_per_split = triton.cdiv(n_rows, num_splits)
            dw_block_m = 32
            dw_block_n = 128
            dw_grid = (triton.cdiv(n_cols, dw_block_n), num_splits)
            if num_splits == 1:
                dW = torch.empty_like(W)
                _fused_add_rms_norm_backward_dw_tiled_kernel[dw_grid](
                    dY,
                    dY.stride(0),
                    S,
                    S.stride(0),
                    torch_to_triton_dtype[S.dtype],
                    RSTD,
                    RSTD.stride(0),
                    dW,
                    0,
                    n_rows,
                    n_cols,
                    rows_per_split,
                    casting_mode,
                    BLOCK_M=dw_block_m,
                    BLOCK_N=dw_block_n,
                    num_warps=4,
                    **kernel_args,
                )
            else:
                _dW = torch.empty((num_splits, n_cols), dtype=torch.float32, device=W.device)
                _fused_add_rms_norm_backward_dw_tiled_kernel[dw_grid](
                    dY,
                    dY.stride(0),
                    S,
                    S.stride(0),
                    torch_to_triton_dtype[S.dtype],
                    RSTD,
                    RSTD.stride(0),
                    _dW,
                    _dW.stride(0),
                    n_rows,
                    n_cols,
                    rows_per_split,
                    casting_mode,
                    BLOCK_M=dw_block_m,
                    BLOCK_N=dw_block_n,
                    num_warps=4,
                    **kernel_args,
                )
                dW = _dW.sum(dim=0).to(W.dtype)
        else:
            dW = None

        _fused_add_rms_norm_backward_dx_tiled_kernel[(n_rows,)](
            dY,
            dY.stride(0),
            dS_out if has_dS_out else dY,
            dS_out.stride(0) if has_dS_out else 0,
            dX,
            dX.stride(0),
            S,
            S.stride(0),
            torch_to_triton_dtype[S.dtype],
            W,
            RSTD,
            RSTD.stride(0),
            n_cols,
            offset,
            casting_mode,
            BLOCK_SIZE=_TILED_BLOCK_SIZE,
            has_dS_out=has_dS_out,
            num_warps=_TILED_NUM_WARPS,
            num_stages=num_stages,
            **kernel_args,
        )
        dX = dX.view(*shape)
        return dX, dX, dW

    sm_count = 1
    if S.device.type == "cuda":
        sm_count = torch.cuda.get_device_properties(S.device).multi_processor_count
    elif S.device.type == "xpu":
        sm_count = torch.xpu.get_device_properties(S.device).gpu_eu_count
    elif S.device.type == "npu":
        sm_count = get_npu_core_count()

    # fp32 for numerical stability especially.
    _dW = torch.empty((sm_count, n_cols), dtype=torch.float32, device=W.device) if compute_dw else None

    if n_cols > BLOCK_SIZE:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    rows_per_program = math.ceil(n_rows / sm_count)
    grid = (sm_count,)

    # TODO: add _block_fused_add_rms_norm_backward_kernel
    _fused_add_rms_norm_backward_kernel[grid](
        dY,
        dY.stride(0),
        dS_out,
        dS_out.stride(0),
        dX,
        dX.stride(0),
        S,
        S.stride(0),
        torch_to_triton_dtype[S.dtype],
        W,
        W.stride(0),
        RSTD,
        RSTD.stride(0),
        _dW,
        _dW.stride(0) if compute_dw else 0,
        n_rows,
        n_cols,
        offset,
        rows_per_program,
        casting_mode,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=num_stages,
        has_dS_out=has_dS_out,
        COMPUTE_DW=compute_dw,
        **kernel_args,  # XPU-specific optimization
    )

    dX = dX.view(*shape)
    dW = _dW.sum(dim=0).to(W.dtype) if compute_dw else None

    return dX, dX, dW  # dR is equal to dX


class LigerFusedAddRMSNormFunction(torch.autograd.Function):
    """
    Performs a fused operation that first adds a residual tensor to the hidden_states tensor (`X`), then applies RMSNorm (Root Mean Square Normalization) to the result using the weight tensor `W`, with optional offset and casting mode.

    This class implements the following sequence, commonly used in transformer decoder layers:
        1. hidden_states = residual + hidden_states
        2. residual = hidden_states (after addition)
        3. hidden_states = rmsnorm(hidden_states)

    Both the normalized hidden_states and the updated residual are returned as outputs.

    Some models use an 'offset' to shift the weight tensor `W` by a constant value. For example, Gemma
    uses an offset of 1.0, so the computation becomes `(X / RMS(X)) * (W + 1.0)` instead of the usual
    `(X / RMS(X)) * W`. You can pass the offset value as an argument to the forward function.

    In addition, different models cast their inputs at different places during RMSNorm computation. For
    example, Gemma casts everything to fp32 before starting the computation, while Llama casts only the
    inverse RMS to fp32. You can specify the casting mode using the `casting_mode` argument. We currently
    support the following casting modes (they match HuggingFace Transformers' implementations):
    - 'llama': matches the Llama implementation, where only the inverse RMS is computed on fp32.
    - 'gemma': matches the Gemma implementation, where everything is cast to fp32, then computed, then cast back to the original dtype.
    - 'none': no casting is done. The computation is done in the original dtype. This saves memory and is slightly faster, but has more error w.r.t. the original implementation.

    The `in_place` option determines whether to modify dY in-place to store dX. This defaults to `True` to save memory.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, X, R, W, eps, offset=0.0, casting_mode="llama", in_place=False):
        """
        X: (B, T, H) or (BxT, H)
        W: (H,)
        """
        # TODO: add row_mode
        Y, S, RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode = fused_add_rms_norm_forward(
            X, R, W, eps, offset, casting_mode
        )
        ctx.offset = offset
        ctx.casting_mode = casting_mode
        ctx.in_place = in_place
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.num_stages = num_stages
        ctx.save_for_backward(S, W, RSTD)
        return Y, S

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY, dS_out):
        """
        Y: (B, T, H) or (BxT, H)
        """
        S, W, RSTD = ctx.saved_tensors
        needs_dw = ctx.needs_input_grad[2]
        dX, dR, dW = fused_add_rms_norm_backward(
            dY,
            dS_out,
            S,
            W,
            RSTD,
            ctx.offset,
            ctx.casting_mode,
            ctx.BLOCK_SIZE,
            ctx.num_warps,
            ctx.num_stages,
            ctx.in_place,
            needs_dw=needs_dw,
        )

        return dX, dR, dW, None, None, None, None, None
