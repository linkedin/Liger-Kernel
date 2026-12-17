"""
Frozen NVFP4 linear (weight-only W4A16) with an input gradient, for LoRA / adapter
training on top of an NVFP4-quantized base model.

Weights use the ModelOpt NVFP4 checkpoint layout:

    weight          uint8          [N, K // 2]   two E2M1 codes per byte, low nibble = even column
    weight_scale    float8_e4m3fn  [N, K // 16]  one block scale per 16 weights along K
    weight_scale_2  float32        scalar        global scale

    W[n, k] = e2m1(weight[n, k // 2] >> (4 * (k % 2))) * weight_scale[n, k // 16] * weight_scale_2

The kernels decode a W tile into registers, round it to the activation dtype, and run
a BF16/FP16 tensor-core GEMM with FP32 accumulation, so the dense weight is never
materialized in global memory:

    forward:   y  = x @ W.T     (M x K) @ (K x N)
    backward:  dx = dy @ W      (M x N) @ (N x K)

That fused path wins for short batches (decode, rollouts, small micro-batches), where
the GEMM is bound by reading W. For long batches the GEMM is compute-bound and the
in-loop decode costs more than it saves, so above ``LIGER_NVFP4_FUSED_MAX_M`` rows
the weight is instead dequantized by a Triton kernel into a transient BF16/FP16
buffer, used by one cuBLAS GEMM and freed. The persistent weight stays 4-bit either way.

The base weight is frozen, so there is no weight gradient.
"""

import functools
import os

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import device_context

# E2M1 magnitudes for codes 0..7; bit 3 is the sign.
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
E4M3_MAX = 448.0
NVFP4_BLOCK = 16

# Batches with more rows than this use dequantize + cuBLAS instead of the fused decode GEMM.
_DEFAULT_FUSED_MAX_M = 256


_SMALL_TILE_MAX_M = 16


_GEMV_ROW_LIMIT = 8  # the GEMV kernels hold a [rows, 64, 64] product in registers


def _gemv_max_m():
    # Batches up to this many rows use the CUDA-core GEMV kernels (no tensor-core layouts). 0 = off.
    return min(int(os.environ.get("LIGER_NVFP4_GEMV_MAX_M", 0)), _GEMV_ROW_LIMIT)


def _fused_max_m():
    return int(os.environ.get("LIGER_NVFP4_FUSED_MAX_M", _DEFAULT_FUSED_MAX_M))


# LIGER_NVFP4_SPLIT=0 turns off the split reduction used to fill the GPU on short batches.
_SPLIT_ENABLED = os.environ.get("LIGER_NVFP4_SPLIT", "1").lower() not in ("0", "false", "no")

# LIGER_NVFP4_AUTOTUNE=0 pins one config per batch-size bucket and skips the benchmark loop.
_AUTOTUNE_DISABLED = os.environ.get("LIGER_NVFP4_AUTOTUNE", "1").lower() in ("0", "false", "no")


@triton.jit
def _e2m1_to_f16_bits(sign_mag):
    """Place E2M1 codes (bit 3 = sign, bits 0-2 = exponent|mantissa) into fp16 bit patterns.

    Exponent and mantissa land in the low exponent bits and the top mantissa bit, so the
    fp16 value is the E2M1 value times 2**-14 (code 1 becomes the fp16 subnormal 2**-15).
    Callers fold the 2**14 back into the block scale. Shifts and masks only, no compares.
    """
    return ((sign_mag & 7) << 9) | ((sign_mag & 8) << 12)


@triton.jit
def _decode_tile(
    w_ptr,
    s_ptr,
    global_scale,
    rows,  # (R,) int64 indices into N
    col_start,  # first logical K column of the tile (multiple of 16)
    N,
    K,
    R: tl.constexpr,
    C: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Decode the [R, C] tile W[rows, col_start:col_start + C] to OUT_DTYPE."""
    packed_cols = col_start // 2 + tl.arange(0, C // 2)
    groups = col_start // 16 + tl.arange(0, C // 16)
    row_mask = rows[:, None] < N
    packed = tl.load(
        w_ptr + rows[:, None] * (K // 2) + packed_cols[None, :],
        mask=row_mask & (packed_cols[None, :] < K // 2),
        other=0,
    )
    scale = (
        tl.load(
            s_ptr + rows[:, None] * (K // 16) + groups[None, :],
            mask=row_mask & (groups[None, :] < K // 16),
            other=0.0,
        ).to(tl.float32)
        * (global_scale * 16384.0)  # undo the 2**-14 of the fp16 bit placement
    )
    # Low nibble is the even column, high nibble the following one.
    p = packed.to(tl.uint16)
    lo = _e2m1_to_f16_bits(p).to(tl.float16, bitcast=True)
    hi = _e2m1_to_f16_bits(p >> 4).to(tl.float16, bitcast=True)
    values = tl.interleave(lo, hi).to(tl.float32)
    values = tl.reshape(values, (R, C // 16, 16)) * scale[:, :, None]
    return tl.reshape(values, (R, C)).to(OUT_DTYPE)


def _get_autotune_configs():
    if _AUTOTUNE_DISABLED:
        return [
            triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        ]
    configs = []
    for bm in (16, 64, 128):
        for bn in (64, 128):
            for bk in (64, 128):
                for nw in (4, 8):
                    for ns in (2, 3, 4):
                        if bm == 16 and (nw == 8 or bn == 128):
                            continue
                        configs.append(
                            triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
                        )
    return configs


def _prune_configs(configs, named_args, **kwargs):
    # Single-tile batches (decode) want BLOCK_M=16. Past that, every extra M tile decodes the
    # weights again, so one wider tile beats two narrow ones even with idle MMA rows.
    m = named_args["M"]
    small = [c for c in configs if c.kwargs["BLOCK_M"] == 16]
    large = [c for c in configs if c.kwargs["BLOCK_M"] != 16]
    return small if m <= _SMALL_TILE_MAX_M else large


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M_BUCKET", "N", "K", "SPLIT_LEN"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _nvfp4_linear_fwd_kernel(
    x_ptr,  # (M, K)
    w_ptr,  # (N, K // 2) uint8
    s_ptr,  # (N, K // 16) float8_e4m3fn
    g_ptr,  # () float32
    y_ptr,  # (M, N)
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    stride_ys,  # between split-K partials (fp32 workspace); unused when SPLIT_LEN >= K
    M_BUCKET,
    SPLIT_LEN,  # K columns reduced per program along grid axis 2 (multiple of 128)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < M
    global_scale = tl.load(g_ptr)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_lo = pid_s * SPLIT_LEN
    k_hi = tl.minimum(k_lo + SPLIT_LEN, K)
    for k0 in range(k_lo, k_hi, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=m_mask[:, None] & (offs_k[None, :] < K),
            other=0.0,
        )
        w = _decode_tile(w_ptr, s_ptr, global_scale, offs_n, k0, N, K, BLOCK_N, BLOCK_K, x_ptr.dtype.element_ty)
        acc = tl.dot(x, tl.trans(w), acc=acc)

    tl.store(
        y_ptr + pid_s * stride_ys + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["M_BUCKET", "N", "K", "SPLIT_LEN"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _nvfp4_linear_bwd_dx_kernel(
    dy_ptr,  # (M, N)
    w_ptr,  # (N, K // 2) uint8
    s_ptr,  # (N, K // 16) float8_e4m3fn
    g_ptr,  # () float32
    dx_ptr,  # (M, K)
    M,
    N,
    K,
    stride_dym,
    stride_dxm,
    stride_dxs,  # between split-N partials (fp32 workspace); unused when SPLIT_LEN >= N
    M_BUCKET,
    SPLIT_LEN,  # N rows reduced per program along grid axis 2 (multiple of 128)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,  # output tile along K
    BLOCK_K: tl.constexpr,  # reduction tile along N
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    k_start = pid_k * BLOCK_N
    offs_k = k_start + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    global_scale = tl.load(g_ptr)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_lo = pid_s * SPLIT_LEN
    n_hi = tl.minimum(n_lo + SPLIT_LEN, N)
    for n0 in range(n_lo, n_hi, BLOCK_K):
        offs_n = (n0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        dy = tl.load(
            dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
            mask=m_mask[:, None] & (offs_n[None, :] < N),
            other=0.0,
        )
        w = _decode_tile(w_ptr, s_ptr, global_scale, offs_n, k_start, N, K, BLOCK_K, BLOCK_N, dy_ptr.dtype.element_ty)
        acc = tl.dot(dy, w, acc=acc)

    tl.store(
        dx_ptr + pid_s * stride_dxs + offs_m[:, None] * stride_dxm + offs_k[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_k[None, :] < K),
    )


@triton.jit
def _nvfp4_gemv_fwd_kernel(
    x_ptr,  # (M, K)
    w_ptr,  # (N, K // 2) uint8
    s_ptr,  # (N, K // 16) float8_e4m3fn
    g_ptr,  # () float32
    y_ptr,  # (M, N)
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    stride_ys,
    M_BUCKET,
    SPLIT_LEN,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """y = x @ W.T for a few rows, reduced with CUDA cores instead of tl.dot."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = offs_m < M
    global_scale = tl.load(g_ptr)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_lo = pid_s * SPLIT_LEN
    k_hi = tl.minimum(k_lo + SPLIT_LEN, K)
    for k0 in range(k_lo, k_hi, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=m_mask[:, None] & (offs_k[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        w = _decode_tile(w_ptr, s_ptr, global_scale, offs_n, k0, N, K, BLOCK_N, BLOCK_K, tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)

    tl.store(
        y_ptr + pid_s * stride_ys + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


@triton.jit
def _nvfp4_gemv_bwd_dx_kernel(
    dy_ptr,  # (M, N)
    w_ptr,  # (N, K // 2) uint8
    s_ptr,  # (N, K // 16) float8_e4m3fn
    g_ptr,  # () float32
    dx_ptr,  # (M, K)
    M,
    N,
    K,
    stride_dym,
    stride_dxm,
    stride_dxs,
    M_BUCKET,
    SPLIT_LEN,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,  # output tile along K
    BLOCK_K: tl.constexpr,  # reduction tile along N
):
    """dx = dy @ W for a few rows, reduced with CUDA cores instead of tl.dot."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    k_start = pid_k * BLOCK_N
    offs_k = k_start + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    global_scale = tl.load(g_ptr)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_lo = pid_s * SPLIT_LEN
    n_hi = tl.minimum(n_lo + SPLIT_LEN, N)
    for n0 in range(n_lo, n_hi, BLOCK_K):
        offs_n = (n0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        dy = tl.load(
            dy_ptr + offs_m[:, None] * stride_dym + offs_n[None, :],
            mask=m_mask[:, None] & (offs_n[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        w = _decode_tile(w_ptr, s_ptr, global_scale, offs_n, k_start, N, K, BLOCK_K, BLOCK_N, tl.float32)
        acc += tl.sum(dy[:, :, None] * w[None, :, :], axis=1)

    tl.store(
        dx_ptr + pid_s * stride_dxs + offs_m[:, None] * stride_dxm + offs_k[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_k[None, :] < K),
    )


@triton.jit
def _nvfp4_dequantize_kernel(
    w_ptr,  # (N, K // 2) uint8
    s_ptr,  # (N, K // 16) float8_e4m3fn
    g_ptr,  # () float32
    out_ptr,  # (N, K)
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    k_start = pid_k * BLOCK_K
    cols = k_start + tl.arange(0, BLOCK_K)
    w = _decode_tile(w_ptr, s_ptr, tl.load(g_ptr), rows, k_start, N, K, BLOCK_N, BLOCK_K, out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * K + cols[None, :], w, mask=(rows[:, None] < N) & (cols[None, :] < K))


def nvfp4_dequantize(weight, weight_scale, weight_scale_2, dtype=torch.bfloat16):
    """Dense [N, K] weight in ``dtype`` decoded on the GPU (Triton)."""
    N, K = _check_weights(weight, weight_scale, weight_scale_2)
    out = torch.empty((N, K), dtype=dtype, device=weight.device)
    g = weight_scale_2.reshape(()).to(device=weight.device, dtype=torch.float32)
    BLOCK_N, BLOCK_K = 32, 128
    with device_context(weight.device):
        _nvfp4_dequantize_kernel[(triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))](
            weight, weight_scale, g, out, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4
        )
    return out


def _check_weights(weight, weight_scale, weight_scale_2):
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError(f"NVFP4 weight must be a 2D uint8 tensor, got {weight.dtype} {tuple(weight.shape)}")
    N, K = weight.shape[0], weight.shape[1] * 2
    if K % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 in_features must be a multiple of {NVFP4_BLOCK}, got {K}")
    if weight_scale.dtype != torch.float8_e4m3fn or tuple(weight_scale.shape) != (N, K // NVFP4_BLOCK):
        raise ValueError(
            f"weight_scale must be float8_e4m3fn of shape {(N, K // NVFP4_BLOCK)}, "
            f"got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if weight_scale_2.numel() != 1:
        raise ValueError("weight_scale_2 must hold a single global scale")
    return N, K


_SPLIT_ALIGN = 128  # largest BLOCK_K, so each split starts on a tile (and NVFP4 group) boundary
_MIN_SPLIT_LEN = 512


@functools.lru_cache(maxsize=None)
def _sm_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _split_len(M, out_dim, red_dim, device):
    """Reduction length per program. Short batches give too few output tiles to fill the GPU,
    so the reduction is split across programs and the fp32 partials are summed afterwards."""
    tiles = triton.cdiv(M, 16 if M <= _SMALL_TILE_MAX_M else 64) * triton.cdiv(out_dim, 64)
    target = 2 * _sm_count(device)
    split = min(max(target // tiles, 1), max(red_dim // _MIN_SPLIT_LEN, 1))
    if split <= 1:
        return red_dim
    return triton.cdiv(triton.cdiv(red_dim, split), _SPLIT_ALIGN) * _SPLIT_ALIGN


def _launch_split(kernel, a, out, M, out_dim, red_dim, kernel_args, **consts):
    """Run ``kernel`` writing [M, out_dim], splitting the reduction when the grid is small."""
    split_len = _split_len(M, out_dim, red_dim, a.device) if _SPLIT_ENABLED else red_dim
    split = triton.cdiv(red_dim, split_len)
    target = out if split == 1 else torch.empty((split, M, out_dim), dtype=torch.float32, device=a.device)
    stride_s = 0 if split == 1 else target.stride(0)
    with device_context(a.device):
        kernel[lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(out_dim, meta["BLOCK_N"]), split)](
            *kernel_args(target), stride_s, _m_bucket(M), split_len, **consts
        )
    if split > 1:
        out.copy_(target.sum(dim=0))
    return out


def _gemv_consts(M):
    return dict(BLOCK_M=triton.next_power_of_2(M), BLOCK_N=64, BLOCK_K=64, num_warps=4)


def _m_bucket(M):
    return triton.next_power_of_2(min(max(M, 1), 8192))


def nvfp4_linear_forward(x2d, weight, weight_scale, weight_scale_2, fused=None):
    N, K = _check_weights(weight, weight_scale, weight_scale_2)
    M = x2d.shape[0]
    if fused is None:
        fused = M <= _fused_max_m()
    if not fused:
        w = nvfp4_dequantize(weight, weight_scale, weight_scale_2, dtype=x2d.dtype)
        return torch.matmul(x2d, w.t())
    y = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
    if M == 0:
        return y
    g = weight_scale_2.reshape(()).to(device=x2d.device, dtype=torch.float32)
    if M <= _gemv_max_m():
        return _launch_split(
            _nvfp4_gemv_fwd_kernel,
            x2d,
            y,
            M,
            N,
            K,
            lambda out: (x2d, weight, weight_scale, g, out, M, N, K, x2d.stride(0), out.stride(-2)),
            **_gemv_consts(M),
        )
    return _launch_split(
        _nvfp4_linear_fwd_kernel,
        x2d,
        y,
        M,
        N,
        K,
        lambda out: (x2d, weight, weight_scale, g, out, M, N, K, x2d.stride(0), out.stride(-2)),
    )


def nvfp4_linear_backward_dx(dy2d, weight, weight_scale, weight_scale_2, fused=None):
    N, K = _check_weights(weight, weight_scale, weight_scale_2)
    M = dy2d.shape[0]
    if fused is None:
        fused = M <= _fused_max_m()
    if not fused:
        w = nvfp4_dequantize(weight, weight_scale, weight_scale_2, dtype=dy2d.dtype)
        return torch.matmul(dy2d, w)
    dx = torch.empty((M, K), dtype=dy2d.dtype, device=dy2d.device)
    if M == 0:
        return dx
    g = weight_scale_2.reshape(()).to(device=dy2d.device, dtype=torch.float32)
    if M <= _gemv_max_m():
        return _launch_split(
            _nvfp4_gemv_bwd_dx_kernel,
            dy2d,
            dx,
            M,
            K,
            N,
            lambda out: (dy2d, weight, weight_scale, g, out, M, N, K, dy2d.stride(0), out.stride(-2)),
            **_gemv_consts(M),
        )
    return _launch_split(
        _nvfp4_linear_bwd_dx_kernel,
        dy2d,
        dx,
        M,
        K,
        N,
        lambda out: (dy2d, weight, weight_scale, g, out, M, N, K, dy2d.stride(0), out.stride(-2)),
    )


class LigerNVFP4LinearFunction(torch.autograd.Function):
    """y = x @ dequant(W).T for a frozen NVFP4 weight; returns dx only."""

    @staticmethod
    def forward(ctx, x, weight, weight_scale, weight_scale_2, bias=None):
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"LigerNVFP4LinearFunction expects bf16 or fp16 activations, got {x.dtype}")
        x2d = x.reshape(-1, x.shape[-1])
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        y = nvfp4_linear_forward(x2d, weight, weight_scale, weight_scale_2)
        if bias is not None:
            y = y + bias
        ctx.save_for_backward(weight, weight_scale, weight_scale_2)
        ctx.x_shape = x.shape
        ctx.has_bias = bias is not None
        ctx.bias_requires_grad = bias is not None and bias.requires_grad
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        weight, weight_scale, weight_scale_2 = ctx.saved_tensors
        dy2d = dy.reshape(-1, dy.shape[-1])
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = nvfp4_linear_backward_dx(dy2d, weight, weight_scale, weight_scale_2).view(ctx.x_shape)
        dbias = dy2d.sum(0) if ctx.bias_requires_grad else None
        return dx, None, None, None, dbias


# ---------------------------------------------------------------------------
# Reference (PyTorch) pack / unpack, used by tests and by LigerNVFP4Linear.from_linear
# ---------------------------------------------------------------------------


def dequantize_nvfp4(weight, weight_scale, weight_scale_2, dtype=torch.float32):
    """Dense [N, K] dequantization of a ModelOpt NVFP4 weight (reference path)."""
    N, K = _check_weights(weight, weight_scale, weight_scale_2)
    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), dtype=torch.float32, device=weight.device)
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(N, K).long()
    values = lut[codes].view(N, K // NVFP4_BLOCK, NVFP4_BLOCK)
    scales = weight_scale.float() * weight_scale_2.float().reshape(())
    return (values * scales[..., None]).reshape(N, K).to(dtype)


def _e2m1_round_index(a):
    """Index into E2M1_VALUES of |x| rounded to nearest, ties to even (as ModelOpt and the
    hardware cvt.rn E2M1 conversion): 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5->4."""
    return (
        (a > 0.25).long()
        + (a >= 0.75).long()
        + (a > 1.25).long()
        + (a >= 1.75).long()
        + (a > 2.5).long()
        + (a >= 3.5).long()
        + (a > 5.0).long()
    )


def quantize_nvfp4(w):
    """Quantize a dense [N, K] weight to the ModelOpt NVFP4 layout (round to nearest even).

    Returns (weight uint8 [N, K//2], weight_scale fp8 [N, K//16], weight_scale_2 fp32 scalar).
    """
    if w.ndim != 2 or w.shape[1] % NVFP4_BLOCK:
        raise ValueError(f"expected a 2D weight with in_features divisible by {NVFP4_BLOCK}")
    N, K = w.shape
    w = w.float()
    amax = w.abs().amax().clamp(min=1e-12)
    weight_scale_2 = (amax / (E2M1_MAX * E4M3_MAX)).reshape(())
    blocks = w.view(N, K // NVFP4_BLOCK, NVFP4_BLOCK)
    block_scale = (blocks.abs().amax(-1) / E2M1_MAX / weight_scale_2).clamp(max=E4M3_MAX)
    weight_scale = block_scale.to(torch.float8_e4m3fn)
    denom = (weight_scale.float() * weight_scale_2)[..., None]
    scaled = torch.where(denom > 0, blocks / denom, torch.zeros_like(blocks))
    idx = _e2m1_round_index(scaled.abs())
    codes = (idx | ((scaled < 0) & (idx > 0)).long() << 3).to(torch.uint8).view(N, K)
    weight = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return weight.contiguous(), weight_scale.contiguous(), weight_scale_2.to(torch.float32)
