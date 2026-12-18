"""
Native NVFP4 (W4A4) linear for datacenter Blackwell (sm_100 / sm_103).

The portable path in ``nvfp4_linear.py`` keeps activations in 16 bits and decodes the 4-bit
weight inside a Triton GEMM. On B200/B300 the decode is ALU-bound, while the tensor cores
multiply NVFP4 natively. This path quantizes the activations (and, in backward, the
output gradient) to NVFP4 on the fly with one Triton pass and runs cuBLAS block-scaled
FP4 GEMMs through ``torch._scaled_mm``:

    y  = Q(x)  @ W            (W in its checkpoint layout, scales swizzled once)
    dx = Q(dy) @ Q(W^T)       (W^T requantized along out_features once, then cached)

Quantization follows the ModelOpt NVFP4 recipe: a per-tensor fp32 global scale
amax / (6 * 448), float8_e4m3fn scales per 16 elements, E2M1 values, round to nearest.
"""

import torch
import triton
import triton.language as tl

from liger_kernel.ops.nvfp4_linear import _AUTOTUNE_DISABLED
from liger_kernel.ops.nvfp4_linear import _INV_E2M1_MAX
from liger_kernel.ops.nvfp4_linear import _INV_GLOBAL
from liger_kernel.ops.nvfp4_linear import NVFP4_BLOCK
from liger_kernel.ops.nvfp4_linear import _check_weights
from liger_kernel.ops.nvfp4_linear import nvfp4_dequantize
from liger_kernel.ops.utils import device_context

# cuBLAS block-scaled layout: 128 rows x 4 scale columns per 512-byte tile (SWIZZLE_32_4_4).
_SWIZZLE_ROWS = 128
_SWIZZLE_COLS = 4


def native_nvfp4_supported(device=None) -> bool:
    """True on GPUs with NVFP4 tensor cores that cuBLAS block-scaled GEMMs support (sm_100+)."""
    if not torch.cuda.is_available() or not hasattr(torch, "float4_e2m1fn_x2"):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 10


def native_nvfp4_shape_ok(N: int, K: int) -> bool:
    # Packed FP4 operands need 16-byte rows on both orientations.
    return N % 32 == 0 and K % 32 == 0


def swizzled_scale_numel(rows: int, cols: int) -> int:
    return triton.cdiv(rows, _SWIZZLE_ROWS) * _SWIZZLE_ROWS * triton.cdiv(cols, _SWIZZLE_COLS) * _SWIZZLE_COLS


def swizzle_scales(scale: torch.Tensor) -> torch.Tensor:
    """[rows, cols] block scales -> flat cuBLAS block-scaled layout (zero padded)."""
    rows, cols = scale.shape
    rb, cb = triton.cdiv(rows, _SWIZZLE_ROWS), triton.cdiv(cols, _SWIZZLE_COLS)
    padded = torch.zeros((rb * _SWIZZLE_ROWS, cb * _SWIZZLE_COLS), dtype=scale.dtype, device=scale.device)
    padded[:rows, :cols] = scale
    blocks = padded.view(rb, _SWIZZLE_ROWS, cb, _SWIZZLE_COLS).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).contiguous()


def _quantize_configs():
    # BLOCK_M divides 128 and BLOCK_K is a multiple of 64, so programs tile the scale swizzle exactly.
    if _AUTOTUNE_DISABLED:
        return [triton.Config({"BLOCK_M": 32, "BLOCK_K": 128}, num_warps=4)]
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_K": bk}, num_warps=nw)
        for bm in (16, 32, 64)
        for bk in (64, 128, 256)
        for nw in (4, 8)
        if bm * bk <= 8192
    ]


@triton.autotune(configs=_quantize_configs(), key=["M_BUCKET", "K"])
@triton.jit
def _quantize_nvfp4_kernel(
    x_ptr,  # (M, K) bf16 / fp16 / fp32
    amax_ptr,  # () fp32 tensor amax
    q_ptr,  # (M, K // 2) uint8
    s_ptr,  # flat swizzled float8_e4m3fn scales
    g_ptr,  # () fp32 out: this tensor's global scale
    other_g_ptr,  # () fp32 in: the other GEMM operand's global scale
    alpha_ptr,  # () fp32 out: g * other_g, the GEMM's output scale
    M,
    K,
    stride_xm,
    n_col_blocks,  # ceil(K / 16 / 4)
    M_BUCKET,
    INV_GLOBAL: tl.constexpr,
    INV_E2M1_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # The grid also covers the swizzle padding (rows up to a multiple of 128, scale columns
    # up to a multiple of 4): those lanes load zeros and write zero scales, so the scale
    # buffer needs no memset.
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(x_ptr + rows[:, None] * stride_xm + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    # IEEE divisions (div_rn): Triton's "/" on fp32 is approximate, and requantized weights put
    # many values exactly on E2M1 midpoints, where one ulp flips the rounding.
    # Same arithmetic as quantize_nvfp4: multiply by the fp32 reciprocals of the constants,
    # divide (IEEE) by the global scale.
    global_scale = tl.maximum(tl.load(amax_ptr), 1e-12) * INV_GLOBAL
    if (pid_m == 0) & (pid_k == 0):
        tl.store(g_ptr, global_scale)
        tl.store(alpha_ptr, global_scale * tl.load(other_g_ptr))
    G: tl.constexpr = BLOCK_K // 16
    blocks = tl.reshape(x, (BLOCK_M, G, 16))
    block_scale = tl.minimum(tl.math.div_rn(tl.max(tl.abs(blocks), axis=2) * INV_E2M1_MAX, global_scale), 448.0)
    scale_fp8 = block_scale.to(tl.float8e4nv)
    denom = (scale_fp8.to(tl.float32) * global_scale)[:, :, None]

    # Round |x| / denom to the nearest E2M1 value, ties to even, without dividing: the sign of
    # fma(-midpoint, denom, |x|) is exact (one rounding never flips a sign), so each midpoint
    # test matches quantize_nvfp4 bit for bit and costs one FMA.
    a = tl.abs(blocks)
    code = (
        (tl.fma(-0.25, denom, a) > 0).to(tl.uint8)
        + (tl.fma(-0.75, denom, a) >= 0).to(tl.uint8)
        + (tl.fma(-1.25, denom, a) > 0).to(tl.uint8)
        + (tl.fma(-1.75, denom, a) >= 0).to(tl.uint8)
        + (tl.fma(-2.5, denom, a) > 0).to(tl.uint8)
        + (tl.fma(-3.5, denom, a) >= 0).to(tl.uint8)
        + (tl.fma(-5.0, denom, a) > 0).to(tl.uint8)
    )
    code = tl.where(denom > 0, code, 0).to(tl.uint8)
    code = code | tl.where((blocks < 0) & (code > 0), 8, 0).to(tl.uint8)
    code = tl.reshape(code, (BLOCK_M, BLOCK_K))
    lo, hi = tl.split(tl.reshape(code, (BLOCK_M, BLOCK_K // 2, 2)))
    packed = lo | (hi << 4)
    pcols = pid_k * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    tl.store(
        q_ptr + rows[:, None] * (K // 2) + pcols[None, :],
        packed,
        mask=(rows[:, None] < M) & (pcols[None, :] < K // 2),
    )

    # Scale (row r, group c) -> tile (r // 128, c // 4), then (r % 32) * 16 + (r % 128 // 32) * 4 + c % 4.
    groups = pid_k * G + tl.arange(0, G)
    r_in = rows % 128
    offs = (
        ((rows // 128)[:, None] * n_col_blocks + (groups // 4)[None, :]) * 512
        + (r_in % 32)[:, None] * 16
        + (r_in // 32)[:, None] * 4
        + (groups % 4)[None, :]
    )
    tl.store(
        s_ptr + offs, scale_fp8, mask=(rows[:, None] < tl.cdiv(M, 128) * 128) & (groups[None, :] < n_col_blocks * 4)
    )


def quantize_nvfp4_swizzled(x2d: torch.Tensor, other_global_scale: torch.Tensor = None):
    """Quantize [M, K] to NVFP4 along K.

    Returns (packed uint8 [M, K // 2], flat swizzled e4m3 scales, fp32 global scale tensor,
    fp32 alpha = global scale * ``other_global_scale``). Three launches (amax, quantize, and
    nothing else), no host sync.
    """
    M, K = x2d.shape
    if K % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 needs the reduction dim to be a multiple of {NVFP4_BLOCK}, got {K}")
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    dev = x2d.device
    amax = torch.linalg.vector_norm(x2d, float("inf"), dtype=torch.float32)
    if other_global_scale is None:
        other_global_scale = torch.ones((), dtype=torch.float32, device=dev)
    q = torch.empty((M, K // 2), dtype=torch.uint8, device=dev)
    s = torch.empty(swizzled_scale_numel(M, K // NVFP4_BLOCK), dtype=torch.float8_e4m3fn, device=dev)
    g = torch.empty((), dtype=torch.float32, device=dev)
    alpha = torch.empty((), dtype=torch.float32, device=dev)
    n_col_blocks = triton.cdiv(K // NVFP4_BLOCK, _SWIZZLE_COLS)
    rows_padded = triton.cdiv(M, _SWIZZLE_ROWS) * _SWIZZLE_ROWS

    def grid(meta):
        return (rows_padded // meta["BLOCK_M"], triton.cdiv(n_col_blocks * 64, meta["BLOCK_K"]))

    with device_context(dev):
        _quantize_nvfp4_kernel[grid](
            x2d,
            amax,
            q,
            s,
            g,
            other_global_scale.reshape(()).float(),
            alpha,
            M,
            K,
            x2d.stride(0),
            n_col_blocks,
            triton.next_power_of_2(min(max(M, 1), 16384)),
            INV_GLOBAL=_INV_GLOBAL,
            INV_E2M1_MAX=_INV_E2M1_MAX,
        )
    return q, s, g, alpha


def prepare_native_weights(weight, weight_scale, weight_scale_2):
    """One-time prep of a frozen NVFP4 weight for the native path.

    Returns (w_scale_swizzled, wt_packed, wt_scale_swizzled, wt_global): the checkpoint's
    scales in the cuBLAS layout for the forward, and W^T requantized along out_features
    for the input gradient.
    """
    N, K = _check_weights(weight, weight_scale, weight_scale_2)
    w_scale_sw = swizzle_scales(weight_scale)
    wt = nvfp4_dequantize(weight, weight_scale, weight_scale_2, dtype=torch.float32).t().contiguous()  # (K, N)
    wt_q, wt_s, wt_g, _ = quantize_nvfp4_swizzled(wt)
    del wt
    return w_scale_sw, wt_q, wt_s, wt_g


def _fp4(t):
    return t.view(torch.float4_e2m1fn_x2)


_TWO_LEVEL_OK = None  # whether F.scaled_mm takes NVFP4 block + tensor-wise scales here; probed once


def native_nvfp4_mm(a_q, a_s, a_g, b_q, b_s, b_g, alpha, out_dtype):
    """(A @ B^T) * a_g * b_g for NVFP4 A [M, R/2] and B [O, R/2], packed along the reduction dim.

    The two-level NVFP4 recipe of ``F.scaled_mm`` hands the global scales to cuBLAS, which
    applies them in the GEMM epilogue. Older builds fall back to ``torch._scaled_mm`` with
    block scales only and a separate rescale by ``alpha`` (bf16 GEMM output, since the
    unscaled product can exceed fp16's range).
    """
    global _TWO_LEVEL_OK
    a, b = _fp4(a_q), _fp4(b_q).t()
    if _TWO_LEVEL_OK is not False:
        try:
            F = torch.nn.functional
            out = F.scaled_mm(
                a,
                b,
                [a_s, a_g.reshape(1)],
                [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                [b_s, b_g.reshape(1)],
                [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
                swizzle_a=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                swizzle_b=[F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
                output_dtype=out_dtype,
            )
            _TWO_LEVEL_OK = True
            return out
        except (AttributeError, RuntimeError, TypeError, ValueError, NotImplementedError):
            if _TWO_LEVEL_OK:
                raise
            _TWO_LEVEL_OK = False
    out = torch._scaled_mm(a, b, a_s, b_s, out_dtype=torch.bfloat16)
    if out_dtype == torch.bfloat16:
        return out.mul_(alpha)
    return torch.mul(out.float(), alpha).to(out_dtype)


def native_nvfp4_linear_forward(x2d, weight, w_scale_sw, weight_scale_2):
    w_g = weight_scale_2.reshape(()).float()
    x_q, x_s, x_g, alpha = quantize_nvfp4_swizzled(x2d, w_g)
    return native_nvfp4_mm(x_q, x_s, x_g, weight, w_scale_sw, w_g, alpha, x2d.dtype)


def native_nvfp4_linear_backward_dx(dy2d, wt_q, wt_s, wt_g):
    dy_q, dy_s, dy_g, alpha = quantize_nvfp4_swizzled(dy2d, wt_g)
    return native_nvfp4_mm(dy_q, dy_s, dy_g, wt_q, wt_s, wt_g, alpha, dy2d.dtype)


class LigerNVFP4NativeLinearFunction(torch.autograd.Function):
    """y = Q(x) @ W^T with NVFP4 tensor cores for a frozen NVFP4 weight; returns dx only."""

    @staticmethod
    def forward(ctx, x, weight, w_scale_sw, weight_scale_2, wt_q, wt_s, wt_g, bias=None):
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"LigerNVFP4NativeLinearFunction expects bf16 or fp16 activations, got {x.dtype}")
        x2d = x.reshape(-1, x.shape[-1])
        y = native_nvfp4_linear_forward(x2d, weight, w_scale_sw, weight_scale_2)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(wt_q, wt_s, wt_g)
        ctx.x_shape = x.shape
        ctx.bias_requires_grad = bias is not None and bias.requires_grad
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        wt_q, wt_s, wt_g = ctx.saved_tensors
        dy2d = dy.reshape(-1, dy.shape[-1])
        dx = None
        if ctx.needs_input_grad[0]:
            dx = native_nvfp4_linear_backward_dx(dy2d, wt_q, wt_s, wt_g).view(ctx.x_shape)
        dbias = dy2d.sum(0) if ctx.bias_requires_grad else None
        return dx, None, None, None, None, None, None, dbias
