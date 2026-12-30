"""Feature-wise hyper-connection read, residual write and Group RMSNorm."""

import math

import torch
import triton
import triton.language as tl

from liger_kernel.ops.rms_norm import _alloc_partial_group_dw
from liger_kernel.ops.rms_norm import _group_rms_norm_backward_row
from liger_kernel.ops.rms_norm import _group_rms_norm_scale
from liger_kernel.ops.rms_norm import _reduce_partial_group_dw
from liger_kernel.ops.rms_norm import group_rms_norm_backward_add2
from liger_kernel.ops.rms_norm import group_rms_norm_backward_add3
from liger_kernel.ops.rms_norm import rms_norm_backward
from liger_kernel.ops.rms_norm import rms_norm_forward
from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import get_device_multiprocessor_count
from liger_kernel.ops.utils import torch_to_triton_dtype

# Keep small stream counts unrolled without growing the kernel for large configurations.
_MAX_UNROLLED_GROUPS = tl.constexpr(16)


@triton.jit
def _gated_residual_read_forward_kernel(
    output,
    output_row_stride,
    mix_logits,
    mix_logits_row_stride,
    normalized_input,
    normalized_input_row_stride,
    hidden_size,
    n_groups: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size
    mixed = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for group_idx in (tl.static_range if n_groups <= _MAX_UNROLLED_GROUPS else tl.range)(n_groups):
        group_offsets = group_idx * hidden_size + offsets
        logits = tl.load(mix_logits + row_idx * mix_logits_row_stride + group_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        values = tl.load(normalized_input + row_idx * normalized_input_row_stride + group_offsets, mask=mask, other=0.0)
        sigmoid = tl.sigmoid(logits).to(mix_logits.dtype.element_ty).to(tl.float32)
        mixed += (sigmoid * values).to(values.dtype).to(tl.float32)
    tl.store(output + row_idx * output_row_stride + offsets, mixed / n_groups, mask=mask)


@triton.jit
def _gated_residual_read_backward_kernel(
    grad_output,
    grad_output_row_stride,
    mix_logits,
    mix_logits_row_stride,
    normalized_input,
    normalized_input_row_stride,
    grad_mix_logits,
    grad_mix_logits_row_stride,
    grad_normalized_input,
    grad_normalized_input_row_stride,
    hidden_size,
    n_groups: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size
    dy = tl.load(grad_output + row_idx * grad_output_row_stride + offsets, mask=mask, other=0.0).to(tl.float32)
    dt: tl.constexpr = normalized_input.dtype.element_ty
    scaled_dy = (dy / n_groups).to(dt).to(tl.float32)
    for group_idx in (tl.static_range if n_groups <= _MAX_UNROLLED_GROUPS else tl.range)(n_groups):
        group_offsets = group_idx * hidden_size + offsets
        logits = tl.load(mix_logits + row_idx * mix_logits_row_stride + group_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        values = tl.load(
            normalized_input + row_idx * normalized_input_row_stride + group_offsets, mask=mask, other=0.0
        ).to(tl.float32)
        sigmoid = tl.sigmoid(logits).to(mix_logits.dtype.element_ty).to(tl.float32)
        grad_sigmoid = (scaled_dy * values).to(dt).to(tl.float32)
        # Preserve the original four-stream arithmetic. Other counts previously
        # used ATen sigmoid_backward, which rounds after subtraction and multiplication.
        if n_groups == 4:
            dlogits = grad_sigmoid * sigmoid * (1.0 - sigmoid)
        else:
            complement = (1.0 - sigmoid).to(dt).to(tl.float32)
            dlogits = (grad_sigmoid * complement).to(dt).to(tl.float32) * sigmoid
        tl.store(
            grad_mix_logits + row_idx * grad_mix_logits_row_stride + group_offsets,
            dlogits,
            mask=mask,
        )
        tl.store(
            grad_normalized_input + row_idx * grad_normalized_input_row_stride + group_offsets,
            scaled_dy * sigmoid,
            mask=mask,
        )


class LigerGatedResidualReadFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, mix_logits, normalized_input, n_groups):
        if mix_logits.shape != normalized_input.shape:
            raise ValueError("mix_logits and normalized_input must have identical shapes")
        if n_groups <= 0:
            raise ValueError(f"n_groups must be positive, got {n_groups}")
        if mix_logits.ndim == 0 or mix_logits.shape[-1] == 0 or mix_logits.shape[-1] % n_groups:
            raise ValueError("last dimension must be positive and divisible by n_groups")
        hidden_size = mix_logits.shape[-1] // n_groups
        ctx.mixed_dtype = mix_logits.dtype != normalized_input.dtype
        if ctx.mixed_dtype:
            # Keep native dtype promotion and sigmoid rounding. Dispatch in forward
            # rather than overriding apply, which Dynamo may bypass.
            mix = mix_logits.sigmoid().unflatten(-1, (n_groups, hidden_size))
            values = normalized_input.unflatten(-1, (n_groups, hidden_size))
            ctx.save_for_backward(mix, values)
            ctx.n_groups = n_groups
            return (mix * values).mean(-2)

        original_shape = mix_logits.shape
        rows = mix_logits.numel() // mix_logits.shape[-1]
        mix_logits_2d = mix_logits.view(rows, original_shape[-1])
        normalized_input_2d = normalized_input.view(rows, original_shape[-1])
        output = torch.empty((rows, hidden_size), device=mix_logits.device, dtype=normalized_input.dtype)
        block_size, num_warps = calculate_settings(hidden_size)
        with device_context(mix_logits.device):
            _gated_residual_read_forward_kernel[(rows,)](
                output,
                output.stride(0),
                mix_logits_2d,
                mix_logits_2d.stride(0),
                normalized_input_2d,
                normalized_input_2d.stride(0),
                hidden_size,
                n_groups=n_groups,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        ctx.save_for_backward(mix_logits_2d, normalized_input_2d)
        ctx.original_shape = original_shape
        ctx.hidden_size = hidden_size
        ctx.n_groups = n_groups
        return output.view(*original_shape[:-1], hidden_size)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output):
        mix_logits, normalized_input = ctx.saved_tensors
        if ctx.mixed_dtype:
            grad = grad_output.unsqueeze(-2) / ctx.n_groups
            grad_mix = (grad * normalized_input).to(mix_logits.dtype)
            grad_logits = torch.ops.aten.sigmoid_backward(grad_mix, mix_logits)
            grad_values = (grad * mix_logits).to(normalized_input.dtype)
            return grad_logits.flatten(-2), grad_values.flatten(-2), None
        grad_output = grad_output.view(-1, ctx.hidden_size)
        grad_mix_logits = torch.empty_like(mix_logits)
        grad_normalized_input = torch.empty_like(normalized_input)
        block_size, num_warps = calculate_settings(ctx.hidden_size)
        with device_context(mix_logits.device):
            _gated_residual_read_backward_kernel[(mix_logits.shape[0],)](
                grad_output,
                grad_output.stride(0),
                mix_logits,
                mix_logits.stride(0),
                normalized_input,
                normalized_input.stride(0),
                grad_mix_logits,
                grad_mix_logits.stride(0),
                grad_normalized_input,
                grad_normalized_input.stride(0),
                ctx.hidden_size,
                n_groups=ctx.n_groups,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        return grad_mix_logits.view(*ctx.original_shape), grad_normalized_input.view(*ctx.original_shape), None


class LigerGroupRMSNormFusedFunction(torch.autograd.Function):
    """Group RMSNorm with a fused backward that sums gradients from up to three consumers."""

    @staticmethod
    @ensure_contiguous
    def forward(ctx, hyper_input, weight, eps, offset, casting_mode, n_groups):
        Y, X, RSTD, BLOCK_SIZE, num_warps, casting_mode_ret = rms_norm_forward(
            hyper_input, weight, eps, offset, casting_mode, row_mode=None, n_groups=n_groups
        )
        ctx.save_for_backward(X, weight, RSTD)
        ctx.offset = offset
        ctx.casting_mode = casting_mode_ret
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.n_groups = n_groups
        # Track consumers separately without cloning Y or materializing unused gradients.
        ctx.set_materialize_grads(False)
        return Y, Y.view(Y.shape), Y.view(Y.shape)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad0, grad1, grad2):
        X, weight, RSTD = ctx.saved_tensors
        dx, dw = _group_rms_norm_backward(ctx, X, weight, RSTD, grad0, grad1, grad2)
        return dx, dw, None, None, None, None


def _group_rms_norm_backward(ctx, X, weight, RSTD, *grads):
    """Preserve consumer order without zero-filling unused outputs or overwriting shared gradients."""
    gradients = [grad for grad in grads if grad is not None]
    if not gradients:
        return None, None
    args = (X, weight, RSTD, ctx.offset, ctx.casting_mode, ctx.BLOCK_SIZE, ctx.num_warps)
    if len(gradients) == 1:
        return rms_norm_backward(
            gradients[0], *args, in_place=False, row_mode=None, n_groups=ctx.n_groups, needs_dw=ctx.needs_input_grad[1]
        )
    backward = group_rms_norm_backward_add2 if len(gradients) == 2 else group_rms_norm_backward_add3
    return backward(*gradients, *args, ctx.n_groups, needs_dw=ctx.needs_input_grad[1])


@triton.jit
def _group_rms_norm_write_projection_backward_kernel(
    dY0_ptr,
    dY2_ptr,
    dResidual_ptr,
    dY_row_stride,
    grad_write_ptr,
    grad_write_row_stride,
    write_weight_ptr,
    write_weight_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_groups: tl.constexpr,
    n_cols,
    offset,
    rows_per_program,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    """Fuse the write projection's input gradient into Group RMSNorm backward."""
    pid = tl.program_id(0).to(tl.int64)
    row_block_id = pid // n_groups
    group_id = pid % n_groups

    row_start = row_block_id * rows_per_program
    row_end = min(row_start + rows_per_program, n_rows)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    dW_row = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    W_row = tl.load(W_ptr + group_id * n_cols + col_offsets, mask=mask, other=0.0)
    W_row = _group_rms_norm_scale(W_row, offset, casting_mode, X_dtype)

    for row_idx in range(row_start, row_end):
        flat_row = row_idx * n_groups + group_id
        dy_offsets = flat_row * dY_row_stride + col_offsets
        dx_base = dX_ptr + flat_row * dX_row_stride
        x_base = X_ptr + flat_row * X_row_stride
        rstd_base = RSTD_ptr + flat_row * RSTD_row_stride

        dY0_row = tl.load(dY0_ptr + dy_offsets, mask=mask, other=0.0)
        dY_dtype = dY0_row.dtype
        dY2_row = tl.load(dY2_ptr + dy_offsets, mask=mask, other=0.0)

        # Match the vendor BF16 input-gradient GEMM: accumulate in FP32 and round its
        # materialized output before the left-associated low-precision add3.
        write_contribution = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        write_col_offsets = group_id * n_cols + col_offsets
        for write_group in (tl.static_range if n_groups <= _MAX_UNROLLED_GROUPS else tl.range)(n_groups):
            grad_write = tl.load(grad_write_ptr + row_idx * grad_write_row_stride + write_group)
            write_weight = tl.load(
                write_weight_ptr + write_group * write_weight_row_stride + write_col_offsets,
                mask=mask,
                other=0.0,
            )
            write_contribution += grad_write.to(tl.float32) * write_weight.to(tl.float32)
        write_contribution = write_contribution.to(dY_dtype)
        dY_row = (dY0_row + write_contribution + dY2_row).to(dY_dtype)

        X_row = tl.load(x_base + col_offsets, mask=mask, other=0.0)
        rstd_row = tl.load(rstd_base)
        dX_row, dW_update = _group_rms_norm_backward_row(dY_row, X_row, W_row, rstd_row, n_cols, casting_mode, X_dtype)
        if COMPUTE_DW:
            dW_row += dW_update
        if HAS_RESIDUAL:
            dResidual_row = tl.load(dResidual_ptr + flat_row * n_cols + col_offsets, mask=mask, other=0.0)
            # The row helper has already rounded dX_norm to the input dtype. Preserve that
            # rounding before the residual add; never add to the unrounded FP32 RMS result.
            dX_row = (dX_row.to(tl.float32) + dResidual_row.to(tl.float32)).to(X_dtype)
        tl.store(dx_base + col_offsets, dX_row, mask=mask)

    if COMPUTE_DW:
        tl.store(dW_ptr + pid * dW_row_stride + col_offsets, dW_row, mask=mask)


def _group_rms_norm_write_projection_backward(
    grad0,
    grad2,
    grad_write,
    write_weight,
    X,
    W,
    RSTD,
    offset,
    casting_mode,
    BLOCK_SIZE,
    num_warps,
    n_groups,
    grad_residual=None,
    needs_dw=None,
):
    """Run Group RMSNorm backward with the write projection's input-gradient contribution."""

    shape = grad0.shape
    dim = shape[-1]
    group_size = dim // n_groups
    grad0 = grad0.view(-1, group_size)
    grad2 = grad2.view(-1, group_size)
    grad_write = grad_write.view(-1, n_groups)
    write_weight = write_weight.view(n_groups, dim)
    n_rows, n_cols = grad0.shape
    n_token_rows = n_rows // n_groups
    sm_count = get_device_multiprocessor_count(X.device)

    if n_cols > BLOCK_SIZE:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    dX = torch.empty_like(X)
    partial_dW, dW_row_stride = _alloc_partial_group_dw(W, sm_count, n_groups, group_size, needs_dw)
    rows_per_program = math.ceil(n_token_rows / sm_count)

    with device_context(X.device):
        _group_rms_norm_write_projection_backward_kernel[(sm_count * n_groups,)](
            grad0,
            grad2,
            grad_residual,
            grad0.stride(0),
            grad_write,
            grad_write.stride(0),
            write_weight,
            write_weight.stride(0),
            dX,
            dX.stride(0),
            X,
            X.stride(0),
            torch_to_triton_dtype[X.dtype],
            W,
            RSTD,
            RSTD.stride(0),
            partial_dW,
            dW_row_stride,
            n_token_rows,
            n_groups,
            n_cols,
            offset,
            rows_per_program,
            casting_mode,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_RESIDUAL=grad_residual is not None,
            COMPUTE_DW=partial_dW is not None,
            num_warps=num_warps,
        )

    return dX.view(*shape), _reduce_partial_group_dw(partial_dW, W, n_groups)


class _GroupRMSNormWriteProjectionFunction(torch.autograd.Function):
    """Group RMSNorm with write projection and fused input-gradient computation."""

    @staticmethod
    def forward(ctx, hyper_input, rms_weight, write_weight, eps, offset, casting_mode, n_groups, return_residual=False):
        # Keep the external residual view on the original input, even when normalization needs
        # contiguous storage. Decorating this forward with ensure_contiguous would lose it.
        residual = hyper_input
        hyper_input = hyper_input.contiguous()
        rms_weight = rms_weight.contiguous()
        write_weight = write_weight.contiguous()
        if write_weight.shape != (n_groups, hyper_input.shape[-1]):
            raise ValueError("write_weight must have shape (n_groups, hidden_size * n_groups)")
        Y, X, RSTD, BLOCK_SIZE, num_warps, casting_mode_ret = rms_norm_forward(
            hyper_input, rms_weight, eps, offset, casting_mode, row_mode=None, n_groups=n_groups
        )
        Y_2d = Y.view(-1, Y.shape[-1])
        write_logits = torch.mm(Y_2d, write_weight.transpose(0, 1)) / n_groups
        ctx.save_for_backward(X, rms_weight, RSTD, Y_2d, write_weight)
        ctx.gemm_dtype = write_logits.dtype
        ctx.offset = offset
        ctx.casting_mode = casting_mode_ret
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.n_groups = n_groups
        ctx.hyper_input_shape = hyper_input.shape
        ctx.set_materialize_grads(False)
        write_logits_shape = (*hyper_input.shape[:-1], n_groups)
        outputs = (Y, Y.view(Y.shape), write_logits.view(*write_logits_shape))
        if return_residual:
            return (*outputs, residual.view_as(residual))
        return outputs

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad0, grad2, grad_write_logits, grad_residual=None):
        X, rms_weight, RSTD, normalized_input, write_weight = ctx.saved_tensors
        need_input, need_norm, need_write = ctx.needs_input_grad[:3]
        if grad0 is None and grad2 is None and grad_write_logits is None:
            return grad_residual, None, None, None, None, None, None, None

        grad_write = d_write_weight = None
        if grad_write_logits is not None:
            grad_write = grad_write_logits.view(-1, ctx.n_groups) / ctx.n_groups
            if need_write:
                with torch.autocast("cuda", enabled=False):
                    d_write_weight = torch.mm(grad_write.T, normalized_input.to(ctx.gemm_dtype)).to(write_weight.dtype)

        if not (need_input or need_norm):
            return None, None, d_write_weight, None, None, None, None, None

        effective_weight = None if grad_write is None else write_weight.to(ctx.gemm_dtype)
        if (
            grad0 is not None
            and grad2 is not None
            and grad_write is not None
            and normalized_input.dtype == ctx.gemm_dtype
            # For odd K above eight, BF16 GEMM can round partial sums differently.
            and (ctx.n_groups <= 8 or ctx.n_groups % 2 == 0)
        ):
            dX, d_rms_weight = _group_rms_norm_write_projection_backward(
                grad0,
                grad2,
                grad_write,
                effective_weight,
                X,
                rms_weight,
                RSTD,
                ctx.offset,
                ctx.casting_mode,
                ctx.BLOCK_SIZE,
                ctx.num_warps,
                ctx.n_groups,
                grad_residual,
                needs_dw=need_norm,
            )
            return dX, d_rms_weight, d_write_weight, None, None, None, None, None

        d_norm_write = None
        if grad_write is not None:
            with torch.autocast("cuda", enabled=False):
                d_norm_write = (
                    torch.mm(grad_write, effective_weight).to(normalized_input.dtype).view(ctx.hyper_input_shape)
                )
        dX, d_rms_weight = _group_rms_norm_backward(ctx, X, rms_weight, RSTD, grad0, d_norm_write, grad2)
        if grad_residual is not None:
            dX = dX + grad_residual
        return dX, d_rms_weight, d_write_weight, None, None, None, None, None


@triton.jit
def _gated_residual_write_forward_kernel(
    output,
    output_row_stride,
    block_output,
    block_output_row_stride,
    residual,
    residual_row_stride,
    write_logits,
    write_logits_row_stride,
    hidden_size,
    n_groups: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size
    block = tl.load(block_output + row_idx * block_output_row_stride + offsets, mask=mask, other=0.0)
    for group_idx in (tl.static_range if n_groups <= _MAX_UNROLLED_GROUPS else tl.range)(n_groups):
        group_offsets = group_idx * hidden_size + offsets
        residual_values = tl.load(residual + row_idx * residual_row_stride + group_offsets, mask=mask, other=0.0)
        write_logit = tl.load(write_logits + row_idx * write_logits_row_stride + group_idx).to(tl.float32)
        sigmoid = tl.sigmoid(write_logit).to(block.dtype)
        write_scale = (2.0 * sigmoid).to(block.dtype)
        # Round before the residual add, including under Inductor, which ignores enable_fp_fusion.
        injected = tl.fma(write_scale.to(tl.float32), block.to(tl.float32), tl.full((BLOCK_SIZE,), 0.0, tl.float32)).to(
            block.dtype
        )
        tl.store(output + row_idx * output_row_stride + group_offsets, residual_values + injected, mask=mask)


@triton.jit
def _gated_residual_write_backward_kernel(
    grad_output,
    grad_output_row_stride,
    block_output,
    block_output_row_stride,
    write_logits,
    write_logits_row_stride,
    grad_block_output,
    grad_block_output_row_stride,
    grad_write_logits,
    grad_write_logits_row_stride,
    hidden_size,
    n_groups: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_DBLOCK: tl.constexpr,
    COMPUTE_DLOGITS: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size
    if COMPUTE_DLOGITS:
        block = tl.load(block_output + row_idx * block_output_row_stride + offsets, mask=mask, other=0.0)
    if COMPUTE_DBLOCK:
        grad_block = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for group_idx in (tl.static_range if n_groups <= _MAX_UNROLLED_GROUPS else tl.range)(n_groups):
        group_offsets = group_idx * hidden_size + offsets
        grad = tl.load(grad_output + row_idx * grad_output_row_stride + group_offsets, mask=mask, other=0.0)
        write_logit = tl.load(write_logits + row_idx * write_logits_row_stride + group_idx).to(tl.float32)
        sigmoid = tl.sigmoid(write_logit).to(grad.dtype)

        # Cast each product to the input dtype before reducing, matching the
        # low-precision tensors materialized by the eager PyTorch graph.
        if COMPUTE_DBLOCK:
            write_scale = (2.0 * sigmoid).to(grad.dtype)
            grad_block += (grad * write_scale).to(grad.dtype).to(tl.float32)
        if COMPUTE_DLOGITS:
            grad_scale = tl.sum((grad * block).to(grad.dtype).to(tl.float32), axis=0).to(grad.dtype)
            grad_sigmoid = (2.0 * grad_scale).to(grad.dtype)
            grad_logit = grad_sigmoid.to(tl.float32) * sigmoid.to(tl.float32) * (1.0 - sigmoid.to(tl.float32))
            tl.store(grad_write_logits + row_idx * grad_write_logits_row_stride + group_idx, grad_logit)

    if COMPUTE_DBLOCK:
        tl.store(
            grad_block_output + row_idx * grad_block_output_row_stride + offsets,
            grad_block,
            mask=mask,
        )


class LigerGatedResidualWriteFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, block_output, residual, write_logits):
        if min(block_output.ndim, residual.ndim, write_logits.ndim) == 0:
            raise ValueError("residual, block_output, and write_logits must have a feature dimension")
        n_groups = write_logits.shape[-1]
        hidden_size = block_output.shape[-1]
        if n_groups <= 0 or hidden_size <= 0:
            raise ValueError(f"groups and hidden size must be positive, got groups={n_groups}, hidden={hidden_size}")
        if (
            write_logits.shape[:-1] != block_output.shape[:-1]
            or residual.shape[:-1] != block_output.shape[:-1]
            or residual.shape[-1] != n_groups * hidden_size
        ):
            raise ValueError("residual, block_output, and write_logits shapes are incompatible")
        ctx.mixed_dtype = not (block_output.dtype == residual.dtype == write_logits.dtype)
        if ctx.mixed_dtype:
            sigmoid = write_logits.sigmoid()
            injection = block_output.unsqueeze(-2) * (2 * sigmoid).unsqueeze(-1)
            ctx.save_for_backward(block_output, sigmoid)
            ctx.injection_dtype = injection.dtype
            ctx.residual_dtype = residual.dtype
            return residual + injection.flatten(-2)

        rows = block_output.numel() // hidden_size
        block_output_2d = block_output.view(rows, hidden_size)
        residual_2d = residual.view(rows, n_groups * hidden_size)
        write_logits_2d = write_logits.view(rows, n_groups)
        output = torch.empty_like(residual_2d)
        block_size, num_warps = calculate_settings(hidden_size)
        with device_context(block_output.device):
            _gated_residual_write_forward_kernel[(rows,)](
                output,
                output.stride(0),
                block_output_2d,
                block_output_2d.stride(0),
                residual_2d,
                residual_2d.stride(0),
                write_logits_2d,
                write_logits_2d.stride(0),
                hidden_size,
                n_groups=n_groups,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

        ctx.save_for_backward(block_output_2d, write_logits_2d)
        ctx.block_output_shape = block_output.shape
        ctx.write_logits_shape = write_logits.shape
        ctx.hidden_size = hidden_size
        ctx.n_groups = n_groups
        return output.view(*residual.shape)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output):
        block_output, write_logits = ctx.saved_tensors
        need_block, need_residual, need_logits = ctx.needs_input_grad
        grad_residual = grad_output if need_residual else None
        if ctx.mixed_dtype and need_residual:
            grad_residual = grad_output.to(ctx.residual_dtype)
        if not (need_block or need_logits):
            return None, grad_residual, None
        if ctx.mixed_dtype:
            sigmoid = write_logits
            grad = grad_output.unflatten(-1, (sigmoid.shape[-1], block_output.shape[-1])).to(ctx.injection_dtype)
            grad_block = grad_logits = None
            if need_block:
                grad_block = (grad * (2 * sigmoid).unsqueeze(-1)).sum(-2).to(block_output.dtype)
            if need_logits:
                grad_scale = (grad * block_output.unsqueeze(-2)).sum(-1).to(sigmoid.dtype)
                grad_logits = torch.ops.aten.sigmoid_backward(2 * grad_scale, sigmoid)
            return grad_block, grad_residual, grad_logits
        grad_output_2d = grad_output.view(-1, ctx.n_groups * ctx.hidden_size)
        grad_block_output = torch.empty_like(block_output) if need_block else None
        grad_write_logits = torch.empty_like(write_logits) if need_logits else None
        block_size, num_warps = calculate_settings(ctx.hidden_size)
        with device_context(block_output.device):
            _gated_residual_write_backward_kernel[(block_output.shape[0],)](
                grad_output_2d,
                grad_output_2d.stride(0),
                block_output,
                block_output.stride(0),
                write_logits,
                write_logits.stride(0),
                grad_block_output,
                grad_block_output.stride(0) if need_block else 0,
                grad_write_logits,
                grad_write_logits.stride(0) if need_logits else 0,
                ctx.hidden_size,
                n_groups=ctx.n_groups,
                BLOCK_SIZE=block_size,
                COMPUTE_DBLOCK=need_block,
                COMPUTE_DLOGITS=need_logits,
                num_warps=num_warps,
            )

        return (
            grad_block_output.view(*ctx.block_output_shape) if need_block else None,
            grad_residual,
            grad_write_logits.view(*ctx.write_logits_shape) if need_logits else None,
        )
