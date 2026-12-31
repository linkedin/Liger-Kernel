"""RMSNorm fused into the input tiles of a bias-free LatentMoE projection."""

import torch
import triton
import triton.language as tl

from liger_kernel.ops.rms_norm import _CASTING_MODE_GEMMA
from liger_kernel.ops.rms_norm import rms_norm_backward
from liger_kernel.ops.rms_norm import rsqrt
from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous


@triton.jit
def _inverse_rms_kernel(X, Rstd, stride_x, H, eps, BLOCK: tl.constexpr):
    # Compute this once per token, independently of the number of output tiles.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * stride_x + cols, mask=cols < H, other=0.0).to(tl.float32)
    tl.store(Rstd + row, rsqrt(tl.sum(x * x, axis=0) / H + tl.cast(eps, tl.float32)))


@triton.jit
def _load_normalized(X, Gamma, stride_x, rows, cols, row_mask, col_mask, rstd, offset):
    ptrs = X + rows[:, None] * stride_x + cols[None, :]
    x = tl.load(ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    z = x.to(tl.float32) * rstd[:, None]
    if Gamma is not None:
        gamma = tl.load(Gamma + cols, mask=col_mask, other=0.0).to(tl.float32)
        z *= gamma[None, :] + tl.cast(offset, tl.float32)
    # Match Liger's Gemma cast order. Only the MMA operands are rounded.
    return z.to(x.dtype)


@triton.jit
def _projection_kernel(
    X,
    Gamma,
    W,
    Rstd,
    Y,
    stride_x,
    stride_w,
    stride_y,
    M,
    H,
    N,
    offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    outs = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    rstd = tl.load(Rstd + rows, mask=rows < M, other=0.0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, H, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        z = _load_normalized(X, Gamma, stride_x, rows, cols, rows < M, cols < H, rstd, offset)
        w = tl.load(
            W + outs[:, None] * stride_w + cols[None, :],
            mask=(outs[:, None] < N) & (cols[None, :] < H),
            other=0.0,
        )
        acc = tl.dot(z, tl.trans(w), acc, input_precision="ieee")
    tl.store(Y + rows[:, None] * stride_y + outs[None, :], acc, mask=(rows[:, None] < M) & (outs[None, :] < N))


@triton.jit
def _weight_grad_kernel(
    X,
    Gamma,
    DY,
    Rstd,
    DW,
    stride_x,
    stride_dy,
    stride_dw,
    M,
    H,
    N,
    offset,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # dW = dY.T @ Z. Rebuild each tile of Z from X and the saved row statistics.
    outs = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    acc = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
    for start in range(0, M, BLOCK_M):
        rows = start.to(tl.int64) + tl.arange(0, BLOCK_M)
        rstd = tl.load(Rstd + rows, mask=rows < M, other=0.0)
        z = _load_normalized(X, Gamma, stride_x, rows, cols, rows < M, cols < H, rstd, offset)
        dy = tl.load(
            DY + rows[:, None] * stride_dy + outs[None, :],
            mask=(rows[:, None] < M) & (outs[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(tl.trans(dy), z, acc, input_precision="ieee")
    tl.store(DW + outs[:, None] * stride_dw + cols[None, :], acc, mask=(outs[:, None] < N) & (cols[None, :] < H))


class LigerLatentMoEFunction(torch.autograd.Function):
    """Project RMS-normalized tokens without saving a token-by-feature activation."""

    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, gamma, weight, eps=1e-6, offset=0.0):
        if x.ndim < 1 or weight.ndim != 2 or weight.shape[1] != x.shape[-1] or min(weight.shape) == 0:
            raise ValueError("Expected x[..., H] and weight[N, H] with positive feature dimensions")
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or weight.dtype != x.dtype:
            raise TypeError("x and weight must have the same float16, bfloat16 or float32 dtype")
        if gamma is not None:
            if gamma.shape != (x.shape[-1],):
                raise ValueError("gamma must have shape [H]")
            if gamma.dtype not in (x.dtype, torch.float32):
                raise TypeError("gamma must have the input dtype or float32")
        if weight.device != x.device or (gamma is not None and gamma.device != x.device):
            raise ValueError("x, gamma and weight must be on the same device")

        n, h = weight.shape
        flat = x.view(-1, h)
        m = flat.shape[0]
        y = x.new_empty((m, n))
        rstd = x.new_empty(m, dtype=torch.float32)
        block, warps = calculate_settings(h)
        if m:
            with device_context(x.device):
                _inverse_rms_kernel[(m,)](flat, rstd, flat.stride(0), h, eps, BLOCK=block, num_warps=warps)
                # Wide up-projections reuse the normalized tile across more
                # outputs. For narrow projections take a longer reduction step.
                if x.dtype == torch.float32:
                    bm, bn, bh = 64, 64, 32
                elif n > h:
                    bm, bn, bh = 64, 128, 32
                else:
                    bm, bn, bh = 64, 64, 64
                grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
                _projection_kernel[grid](
                    flat,
                    gamma,
                    weight,
                    rstd,
                    y,
                    flat.stride(0),
                    weight.stride(0),
                    y.stride(0),
                    m,
                    h,
                    n,
                    offset,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_H=bh,
                )

        ctx.save_for_backward(flat, gamma, weight, rstd)
        ctx.input_shape = x.shape
        ctx.offset = offset
        ctx.block, ctx.warps = block, warps
        return y.view(*x.shape[:-1], n)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output):
        x, gamma, weight, rstd = ctx.saved_tensors
        need_x, need_gamma, need_weight = ctx.needs_input_grad[:3]
        m, h = x.shape
        n = weight.shape[0]
        dy = grad_output.view(m, n)
        dx = dgamma = dw = None
        if not m:
            dx = x.new_empty(ctx.input_shape) if need_x else None
            dgamma = torch.zeros_like(gamma) if need_gamma else None
            dw = torch.zeros_like(weight) if need_weight else None
            return dx, dgamma, dw, None, None

        if need_weight:
            dw = torch.empty_like(weight)
            with device_context(x.device):
                grid = (triton.cdiv(n, 64), triton.cdiv(h, 64))
                _weight_grad_kernel[grid](
                    x,
                    gamma,
                    dy,
                    rstd,
                    dw,
                    x.stride(0),
                    dy.stride(0),
                    dw.stride(0),
                    m,
                    h,
                    n,
                    ctx.offset,
                    BLOCK_M=32,
                    BLOCK_N=64,
                    BLOCK_H=64,
                )

        if need_x or need_gamma:
            # Reuse the private dZ buffer for dX. Never overwrite the caller's dY.
            dz = torch.mm(dy, weight)
            dx, dgamma = rms_norm_backward(
                dz,
                x,
                gamma,
                rstd,
                ctx.offset,
                _CASTING_MODE_GEMMA.value,
                ctx.block,
                ctx.warps,
                in_place=True,
                row_mode=None,
                needs_dw=need_gamma,
            )
            dx = dx.view(ctx.input_shape) if need_x else None
        return dx, dgamma, dw, None, None
