"""
MXFP8 training kernels (OCP Microscaling FP8: E4M3 data, one E8M0 scale per 32 values).

MXFP8 is the native block-scaled FP8 format of Blackwell tensor cores (sm_100 B200/GB200,
sm_103 B300/GB300, sm_120 RTX 50xx). A linear layer needs each operand quantized along its
GEMM contraction dim, so a training step quantizes X, W and dY twice: row-wise (1x32 blocks)
and column-wise (32x1 blocks, stored transposed):

    fprop  Y  = X  @ W^T   X row-wise,       W row-wise
    dgrad  dX = dY @ W     dY row-wise,      W column-wise
    wgrad  dW = dY^T @ X   dY column-wise,   X column-wise

The kernels here read each element once and emit both orientations, with the E8M0 scales
already in the 128x4 swizzled layout cuBLAS expects (no separate swizzle pass). The producers
of a linear's input are fused into the same pass, which removes a full bf16 round trip:

* ``mxfp8_quantize``: plain cast.
* ``swiglu_mxfp8_forward``: ``silu(gate) * up`` computed in fp32 and quantized directly, so the
  down projection input is never written in bf16.
* ``swiglu_mxfp8_backward``: SwiGLU backward that emits ``[d_gate | d_up]`` already quantized
  for one fused gate/up dgrad GEMM and one fused wgrad GEMM.

Operands can be written into a slice of a larger quantized buffer (``_Dest``), so the gate and up
projections run as a single GEMM over stacked weights without ever concatenating them in bf16.

Scales follow the OCP / cuBLAS / Transformer Engine recipe: ``scale = 2^ceil(log2(amax / 448))``
(E8M0 round-up, ``ScalingAlgorithm.MXFP_E8M0_RU`` in PyTorch), so no value saturates.
"""

import os

import torch
import triton
import triton.language as tl

from liger_kernel.utils import infer_device_arch

MX_BLOCK = 32
E4M3_MAX = 448.0

# Cast tile: BLOCK_M rows (a multiple of MX_BLOCK, each 32-row slab is one column-wise block) by
# BLOCK_K columns (a power of two >= MX_BLOCK), and the warps per program. Picked per arch from a
# sweep at 8192x14336 (dual cast + fused SwiGLU forward/backward); override with
# LIGER_MXFP8_CAST_CONFIG="BLOCK_M,BLOCK_K,NUM_WARPS".
#   B300 (sm_103): 32x128 / 4 warps is best overall and 1.2-1.5x faster than 64x128 / 4 (dual cast
#   196 vs 206-266 us, SwiGLU backward 492 vs 745 us). RTX 5090 (sm_120): within 1% of the best.
_CAST_CONFIGS = {}
_DEFAULT_CAST_CONFIG = {"BLOCK_M": 32, "BLOCK_K": 128, "num_warps": 4}
_CAST_CONFIG = None  # resolved on first use


def _cast_config():
    global _CAST_CONFIG
    if _CAST_CONFIG is None:
        env = os.environ.get("LIGER_MXFP8_CAST_CONFIG")
        if env:
            bm, bk, nw = (int(v) for v in env.split(","))
            _CAST_CONFIG = {"BLOCK_M": bm, "BLOCK_K": bk, "num_warps": nw}
        else:
            _CAST_CONFIG = _CAST_CONFIGS.get(infer_device_arch(), _DEFAULT_CAST_CONFIG)
    return _CAST_CONFIG


_PROLOGUE_NONE = 0
_PROLOGUE_SWIGLU = 1


def _cdiv(a, b):
    return (a + b - 1) // b


def _round_up(a, b):
    return _cdiv(a, b) * b


def swizzled_scale_numel(rows: int, cols: int) -> int:
    """Number of E8M0 scales for a row-major ``(rows, cols)`` operand blocked 1x32 along ``cols``,
    in the cuBLAS 128x4 swizzled layout (rows padded to 128, scale columns padded to 4)."""
    return _round_up(rows, 128) * _round_up(_cdiv(cols, MX_BLOCK), 4)


# -----------------------------------------------------------------------------
# Triton helpers
# -----------------------------------------------------------------------------


@triton.jit
def _e8m0_round_up(amax):
    """E8M0 biased exponent ``ceil(log2(amax / 448)) + 127`` and the fp32 inverse scale.

    Works on the fp32 bit pattern: take the exponent field of ``amax / 448`` and round it up when
    the mantissa is non-zero. ``amax == 0`` gives exponent 0 (scale 2^-127), so the block quantizes
    to zeros. NaN/Inf blocks get exponent 255 (E8M0 NaN) and quantize to NaN.
    """
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e = tl.where(exp == 0xFF, 0xFF, exp + (mant != 0).to(tl.int32))
    e = tl.minimum(e, 0xFF)
    # 1 / 2^(e - 127) = 2^(127 - e): build it from the exponent field directly.
    inv = ((254 - tl.minimum(e, 253)) << 23).to(tl.float32, bitcast=True)
    inv = tl.where(e == 0xFF, float("nan"), inv)
    return e, inv


@triton.jit
def _nan_aware_amax(x, axis: tl.constexpr):
    # tl.max drops NaN (fmax semantics); a NaN anywhere must poison the whole block's scale.
    amax = tl.max(tl.abs(x), axis=axis)
    has_nan = tl.max((x != x).to(tl.int32), axis=axis)
    return tl.where(has_nan != 0, float("nan"), amax)


@triton.jit
def _swizzle_offset(row, kblk, n_col_groups):
    """Offset of scale (row, kblk) in the cuBLAS 128x4 block-swizzled scale layout.

    Each 128-row x 4-column scale tile is stored contiguously (512 bytes); inside it row ``r`` and
    column ``c`` land at ``(r % 32) * 16 + (r // 32) * 4 + c``.
    """
    r = row % 128
    return ((row // 128) * n_col_groups + kblk // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (kblk % 4)


@triton.jit
def _rowwise_quant(x, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """1x32-block MXFP8 of an fp32 tile: returns (values scaled into E4M3 range, E8M0 exponents)."""
    xr = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
    amax = _nan_aware_amax(xr, 2)
    e, inv = _e8m0_round_up(amax)
    q = xr * inv[:, :, None]
    q = tl.clamp(q, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    return tl.reshape(q, (BLOCK_M, BLOCK_K)), e


@triton.jit
def _colwise_quant(x, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """32x1-block MXFP8 of an fp32 tile: returns (transposed scaled values [BLOCK_K, BLOCK_M],
    E8M0 exponents [BLOCK_M // 32, BLOCK_K])."""
    xc = tl.reshape(x, (BLOCK_M // 32, 32, BLOCK_K))
    amax = _nan_aware_amax(xc, 1)
    e, inv = _e8m0_round_up(amax)
    q = xc * inv[:, None, :]
    q = tl.clamp(q, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    return tl.trans(tl.reshape(q, (BLOCK_M, BLOCK_K))), e


@triton.jit
def _store_row_scales(
    e, pid_m, pid_k, M, K, s_ptr, s_row0, s_kb0, s_groups, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    kblk = pid_k * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    s_off = _swizzle_offset(s_row0 + offs_m[:, None], s_kb0 + kblk[None, :], s_groups)
    s_mask = (offs_m[:, None] < M) & (kblk[None, :] < K // 32)
    tl.store(s_ptr + s_off, e.to(tl.uint8), mask=s_mask)


@triton.jit
def _store_col_scales(
    e, pid_m, pid_k, M_pad, K, st_ptr, st_row0, st_kb0, st_groups, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mblk = pid_m * (BLOCK_M // 32) + tl.arange(0, BLOCK_M // 32)
    s_off = _swizzle_offset(st_row0 + offs_k[None, :], st_kb0 + mblk[:, None], st_groups)
    s_mask = (offs_k[None, :] < K) & (mblk[:, None] < M_pad // 32)
    tl.store(st_ptr + s_off, e.to(tl.uint8), mask=s_mask)


@triton.jit
def _quantize_tile_store(
    x,
    pid_m,
    pid_k,
    M,
    M_pad,
    K,
    q_ptr,
    ld_q,
    s_ptr,
    s_row0,
    s_kb0,
    s_groups,
    qt_ptr,
    ld_qt,
    st_ptr,
    st_row0,
    st_kb0,
    st_groups,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Quantize an fp32 ``[BLOCK_M, BLOCK_K]`` tile of an ``[M, K]`` operand both ways and store it.

    Row-wise: ``q[m, k]`` at ``q_ptr + m * ld_q + k``; scale of (m, k // 32) at swizzled
    position (s_row0 + m, s_kb0 + k // 32) of a buffer with ``s_groups`` 4-wide scale columns.
    Column-wise: ``qt[k, m]`` at ``qt_ptr + k * ld_qt + m`` for m < M_pad; scale of (k, m // 32)
    at swizzled position (st_row0 + k, st_kb0 + m // 32). Rows past ``M`` must already be zero in
    ``x``; they pad the column-wise output up to ``M_pad``.
    """
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    if ROWWISE:
        q, e = _rowwise_quant(x, BLOCK_M, BLOCK_K)
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        tl.store(q_ptr + offs_m[:, None] * ld_q + offs_k[None, :], q.to(q_ptr.dtype.element_ty), mask=mask)
        _store_row_scales(e, pid_m, pid_k, M, K, s_ptr, s_row0, s_kb0, s_groups, BLOCK_M, BLOCK_K)
    if COLWISE:
        qt, e = _colwise_quant(x, BLOCK_M, BLOCK_K)
        mask = (offs_k[:, None] < K) & (offs_m[None, :] < M_pad)
        tl.store(qt_ptr + offs_k[:, None] * ld_qt + offs_m[None, :], qt.to(qt_ptr.dtype.element_ty), mask=mask)
        _store_col_scales(e, pid_m, pid_k, M_pad, K, st_ptr, st_row0, st_kb0, st_groups, BLOCK_M, BLOCK_K)


@triton.jit
def _mxfp8_quantize_kernel(
    x_ptr,
    u_ptr,
    ld_x,
    q_ptr,
    ld_q,
    s_ptr,
    s_row0,
    s_kb0,
    s_groups,
    qt_ptr,
    ld_qt,
    st_ptr,
    st_row0,
    st_kb0,
    st_groups,
    M,
    M_pad,
    K,
    PROLOGUE: tl.constexpr,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    offs = offs_m[:, None] * ld_x + offs_k[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if PROLOGUE == 1:
        # SwiGLU: x is the gate, u the up projection. Kept in fp32 until the FP8 cast.
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = x * tl.sigmoid(x) * u

    _quantize_tile_store(
        x,
        pid_m,
        pid_k,
        M,
        M_pad,
        K,
        q_ptr,
        ld_q,
        s_ptr,
        s_row0,
        s_kb0,
        s_groups,
        qt_ptr,
        ld_qt,
        st_ptr,
        st_row0,
        st_kb0,
        st_groups,
        ROWWISE,
        COLWISE,
        BLOCK_M,
        BLOCK_K,
    )


@triton.jit
def _swiglu_mxfp8_backward_kernel(
    dh_ptr,
    g_ptr,
    u_ptr,
    ld_in,
    q_ptr,
    ld_q,
    s_ptr,
    s_groups,
    qt_ptr,
    ld_qt,
    st_ptr,
    st_groups,
    M,
    M_pad,
    K,
    ROWWISE: tl.constexpr,
    COLWISE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Writes ``[d_gate | d_up]`` as one ``[M, 2K]`` MXFP8 operand (both orientations)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)

    dh = tl.load(dh_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
    offs = offs_m[:, None] * ld_in + offs_k[None, :]
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dg, du = _swiglu_bwd_math(dh, g, u)

    # d_gate fills columns [0, K) of the row-wise operand / rows [0, K) of the column-wise one.
    _quantize_tile_store(
        dg,
        pid_m,
        pid_k,
        M,
        M_pad,
        K,
        q_ptr,
        ld_q,
        s_ptr,
        0,
        0,
        s_groups,
        qt_ptr,
        ld_qt,
        st_ptr,
        0,
        0,
        st_groups,
        ROWWISE,
        COLWISE,
        BLOCK_M,
        BLOCK_K,
    )
    # d_up fills columns [K, 2K) / rows [K, 2K).
    _quantize_tile_store(
        du,
        pid_m,
        pid_k,
        M,
        M_pad,
        K,
        q_ptr + K,
        ld_q,
        s_ptr,
        0,
        K // 32,
        s_groups,
        qt_ptr + K * ld_qt,
        ld_qt,
        st_ptr,
        K,
        0,
        st_groups,
        ROWWISE,
        COLWISE,
        BLOCK_M,
        BLOCK_K,
    )


@triton.jit
def _swiglu_bwd_math(dh, g, u):
    sig = tl.sigmoid(g)
    silu = g * sig
    du = dh * silu
    dg = dh * u * (silu * (1.0 - sig) + sig)
    return dg, du


# -----------------------------------------------------------------------------
# Python wrappers
# -----------------------------------------------------------------------------


class MXFP8Operand:
    """A 2D ``[M, K]`` tensor quantized to MXFP8 in one or both GEMM orientations.

    ``data`` is ``[M, K]`` E4M3 row-major with swizzled scales ``scale`` (blocked along K).
    ``data_t`` is ``[K, M_pad]`` E4M3 row-major (the transpose, M zero-padded to a multiple of 32)
    with swizzled scales ``scale_t`` (blocked along M). Either pair may be ``None``.
    """

    __slots__ = ("data", "scale", "data_t", "scale_t", "shape")

    def __init__(self, data, scale, data_t, scale_t, shape):
        self.data = data
        self.scale = scale
        self.data_t = data_t
        self.scale_t = scale_t
        self.shape = shape


def _scale_buffer(rows, cols, device):
    # Padding entries are never written by the kernels; zero them only when the layout has any.
    n = swizzled_scale_numel(rows, cols)
    alloc = torch.empty if n == rows * (cols // MX_BLOCK) else torch.zeros
    return alloc(n, dtype=torch.uint8, device=device)


def _empty_operand(M, K, device, rowwise, colwise):
    M_pad = _round_up(M, MX_BLOCK)
    fp8 = torch.float8_e4m3fn
    q = s = qt = st = None
    if rowwise:
        q = torch.empty((M, K), dtype=fp8, device=device)
        s = _scale_buffer(M, K, device)
    if colwise:
        qt = torch.empty((K, M_pad), dtype=fp8, device=device)
        st = _scale_buffer(K, M_pad, device)
    return MXFP8Operand(q, s, qt, st, (M, K))


def _check_inner(K):
    if K % MX_BLOCK != 0:
        raise ValueError(f"MXFP8 needs the inner dim to be a multiple of {MX_BLOCK}, got {K}")


def _grid(M, K):
    return (triton.cdiv(M, _cast_config()["BLOCK_M"]), triton.cdiv(K, _cast_config()["BLOCK_K"]))


def _launch_quantize(x, u, ld_x, M, K, out, row0, rowwise, colwise, prologue):
    """Quantize ``[M, K]`` rows ``row0 .. row0 + M`` of the stacked operand ``out``."""
    full_M, full_K = out.shape
    M_pad = _round_up(M, MX_BLOCK)
    dummy = x
    if rowwise:
        q, ld_q, s = out.data[row0:], full_K, out.scale
        s_groups = _cdiv(full_K // MX_BLOCK, 4)
    else:
        q, ld_q, s, s_groups = dummy, 0, dummy, 0
    if colwise:
        ld_qt = out.data_t.shape[1]
        qt, st = out.data_t[:, row0:], out.scale_t
        st_groups = _cdiv(ld_qt // MX_BLOCK, 4)
    else:
        qt, ld_qt, st, st_groups = dummy, 0, dummy, 0
    _mxfp8_quantize_kernel[_grid(M, K)](
        x,
        u if u is not None else dummy,
        ld_x,
        q,
        ld_q,
        s,
        row0,
        0,
        s_groups,
        qt,
        ld_qt,
        st,
        0,
        row0 // MX_BLOCK,
        st_groups,
        M,
        M_pad,
        K,
        PROLOGUE=prologue,
        ROWWISE=rowwise,
        COLWISE=colwise,
        **_cast_config(),
    )


def mxfp8_quantize(x: torch.Tensor, rowwise: bool = True, colwise: bool = True) -> MXFP8Operand:
    """Quantize a 2D ``[M, K]`` tensor to MXFP8, row-wise and/or column-wise, in one pass."""
    if x.dim() != 2:
        raise ValueError(f"expected a 2D tensor, got shape {tuple(x.shape)}")
    if x.stride(1) != 1:
        x = x.contiguous()
    M, K = x.shape
    _check_inner(K)
    out = _empty_operand(M, K, x.device, rowwise, colwise)
    if M > 0:
        _launch_quantize(x, None, x.stride(0), M, K, out, 0, rowwise, colwise, _PROLOGUE_NONE)
    return out


def mxfp8_quantize_stacked(tensors, rowwise: bool = True, colwise: bool = True) -> MXFP8Operand:
    """MXFP8 operand of ``torch.cat(tensors, dim=0)`` without materializing the concatenation.

    Every tensor but the last needs a row count that is a multiple of 32 so that the column-wise
    blocks of different tensors never share a scale.
    """
    K = tensors[0].shape[1]
    _check_inner(K)
    rows = [t.shape[0] for t in tensors]
    if any(r % MX_BLOCK for r in rows[:-1]):
        raise ValueError(f"stacked operands need row counts that are multiples of {MX_BLOCK}, got {rows}")
    out = _empty_operand(sum(rows), K, tensors[0].device, rowwise, colwise)
    row0 = 0
    for t in tensors:
        t = t if t.stride(1) == 1 else t.contiguous()
        if t.shape[0] > 0:
            _launch_quantize(t, None, t.stride(0), t.shape[0], K, out, row0, rowwise, colwise, _PROLOGUE_NONE)
        row0 += t.shape[0]
    return out


def swiglu_mxfp8_forward(gate: torch.Tensor, up: torch.Tensor, rowwise: bool = True, colwise: bool = True):
    """``silu(gate) * up`` quantized to MXFP8 without materializing the bf16 product.

    ``gate`` and ``up`` may be column slices of one ``[M, 2I]`` buffer (unit inner stride).
    """
    if gate.shape != up.shape or gate.stride() != up.stride() or gate.stride(1) != 1:
        raise ValueError("gate and up must have the same shape and row stride with unit inner stride")
    M, K = gate.shape
    _check_inner(K)
    out = _empty_operand(M, K, gate.device, rowwise, colwise)
    if M > 0:
        _launch_quantize(gate, up, gate.stride(0), M, K, out, 0, rowwise, colwise, _PROLOGUE_SWIGLU)
    return out


def swiglu_mxfp8_backward(dh: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, rowwise=True, colwise=True):
    """SwiGLU backward that returns ``[d_gate | d_up]`` as one ``[M, 2I]`` MXFP8 operand."""
    if gate.shape != up.shape or gate.stride() != up.stride() or gate.stride(1) != 1:
        raise ValueError("gate and up must have the same shape and row stride with unit inner stride")
    dh = dh.contiguous()
    M, K = gate.shape
    _check_inner(K)
    out = _empty_operand(M, 2 * K, gate.device, rowwise, colwise)
    if M == 0:
        return out
    M_pad = _round_up(M, MX_BLOCK)
    d = dh
    _swiglu_mxfp8_backward_kernel[_grid(M, K)](
        dh,
        gate,
        up,
        gate.stride(0),
        out.data if rowwise else d,
        2 * K,
        out.scale if rowwise else d,
        _cdiv(2 * K // MX_BLOCK, 4),
        out.data_t if colwise else d,
        M_pad,
        out.scale_t if colwise else d,
        _cdiv(M_pad // MX_BLOCK, 4),
        M,
        M_pad,
        K,
        ROWWISE=rowwise,
        COLWISE=colwise,
        **_cast_config(),
    )
    return out


def mxfp8_mm(a_data, a_scale, b_data, b_scale, out_dtype=torch.bfloat16):
    """``a @ b^T`` for MXFP8 operands that are both row-major with the contraction dim last.

    ``a_data`` is ``[M, K]``, ``b_data`` is ``[N, K]``; scales are the swizzled E8M0 buffers.
    Runs on the cuBLAS block-scaled FP8 GEMM (sm_100+, including sm_120).
    """
    return torch._scaled_mm(
        a_data,
        b_data.t(),
        a_scale.view(torch.float8_e8m0fnu),
        b_scale.view(torch.float8_e8m0fnu),
        out_dtype=out_dtype,
    )


def mxfp8_supported(device=None) -> bool:
    """True when the device has block-scaled FP8 tensor cores usable through ``torch._scaled_mm``."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if not hasattr(torch, "float8_e8m0fnu"):
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


# -----------------------------------------------------------------------------
# Autograd functions
# -----------------------------------------------------------------------------


class LigerMXFP8LinearFunction(torch.autograd.Function):
    """``y = x @ W^T (+ b)`` with all three GEMMs in MXFP8.

    Saves only the column-wise FP8 copy of ``x`` (half the bytes of the bf16 activation). The
    weight is re-quantized column-wise in backward rather than kept as an extra FP8 copy, so the
    layer holds no more memory between forward and backward than a bf16 linear does.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        out_shape = (*x.shape[:-1], weight.shape[0])
        x2d = x.reshape(-1, x.shape[-1])
        need_dw = ctx.needs_input_grad[1]

        xq = mxfp8_quantize(x2d, rowwise=True, colwise=need_dw)
        wq = mxfp8_quantize(weight, rowwise=True, colwise=False)
        y = mxfp8_mm(xq.data, xq.scale, wq.data, wq.scale, out_dtype=x.dtype)
        if bias is not None:
            y = y + bias.to(y.dtype)

        ctx.save_for_backward(xq.data_t, xq.scale_t, weight)
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        return y.view(out_shape)

    @staticmethod
    def backward(ctx, dy):
        xqt, xst, weight = ctx.saved_tensors
        need_dx, need_dw, need_db = ctx.needs_input_grad
        dy2d = dy.reshape(-1, dy.shape[-1])
        dyq = mxfp8_quantize(dy2d, rowwise=need_dx, colwise=need_dw)

        dx = dw = db = None
        if need_dx:
            wq = mxfp8_quantize(weight, rowwise=False, colwise=True)
            dx = mxfp8_mm(dyq.data, dyq.scale, wq.data_t, wq.scale_t, out_dtype=ctx.x_dtype).view(ctx.x_shape)
        if need_dw:
            dw = mxfp8_mm(dyq.data_t, dyq.scale_t, xqt, xst, out_dtype=weight.dtype)
        if ctx.has_bias and need_db:
            db = dy2d.sum(0)
        return dx, dw, db


class LigerMXFP8SwiGLUMLPFunction(torch.autograd.Function):
    """LLaMA-style ``down(silu(gate(x)) * up(x))`` with every GEMM in MXFP8.

    On top of the plain MXFP8 linear:
      * gate and up run as one GEMM against the stacked ``[W_gate; W_up]`` operand, quantized
        straight into one buffer (no bf16 concatenation);
      * SwiGLU forward writes the down-projection input straight to MXFP8 (both orientations);
      * SwiGLU backward writes ``[d_gate | d_up]`` straight to MXFP8, so the gate/up dgrad is one
        GEMM (contraction over 2I) and the gate/up wgrad is one GEMM;
      * weights are re-quantized column-wise in backward instead of being held as FP8 copies.
    """

    @staticmethod
    def forward(ctx, x, w_gate, w_up, w_down):
        hidden = x.shape[-1]
        inter = w_gate.shape[0]
        x2d = x.reshape(-1, hidden)
        need_dw = any(ctx.needs_input_grad[1:])

        xq = mxfp8_quantize(x2d, rowwise=True, colwise=need_dw)
        wguq = mxfp8_quantize_stacked([w_gate, w_up], rowwise=True, colwise=False)
        gate_up = mxfp8_mm(xq.data, xq.scale, wguq.data, wguq.scale, out_dtype=x.dtype)  # [M, 2I]
        del wguq
        gate, up = gate_up[:, :inter], gate_up[:, inter:]
        hq = swiglu_mxfp8_forward(gate, up, rowwise=True, colwise=need_dw)
        wdq = mxfp8_quantize(w_down, rowwise=True, colwise=False)
        y = mxfp8_mm(hq.data, hq.scale, wdq.data, wdq.scale, out_dtype=x.dtype)

        ctx.save_for_backward(xq.data_t, xq.scale_t, gate_up, hq.data_t, hq.scale_t, w_gate, w_up, w_down)
        ctx.need_dx = ctx.needs_input_grad[0]
        ctx.dtype = x.dtype
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        (xqt, xst, gate_up, hqt, hst, w_gate, w_up, w_down) = ctx.saved_tensors
        dtype = ctx.dtype
        inter = w_gate.shape[0]
        dy2d = dy.reshape(-1, dy.shape[-1])
        _, need_dwg, need_dwu, need_dwd = ctx.needs_input_grad
        need_dwgu = need_dwg or need_dwu

        dyq = mxfp8_quantize(dy2d, rowwise=True, colwise=need_dwd)
        wdq = mxfp8_quantize(w_down, rowwise=False, colwise=True)
        dh = mxfp8_mm(dyq.data, dyq.scale, wdq.data_t, wdq.scale_t, out_dtype=dtype)
        del wdq
        dw_down = mxfp8_mm(dyq.data_t, dyq.scale_t, hqt, hst, out_dtype=w_down.dtype) if need_dwd else None
        del dyq

        gate, up = gate_up[:, :inter], gate_up[:, inter:]
        dgu = swiglu_mxfp8_backward(dh, gate, up, rowwise=ctx.need_dx, colwise=need_dwgu)
        del dh

        dx = dw_gate = dw_up = None
        if ctx.need_dx:
            wguq = mxfp8_quantize_stacked([w_gate, w_up], rowwise=False, colwise=True)
            dx = mxfp8_mm(dgu.data, dgu.scale, wguq.data_t, wguq.scale_t, out_dtype=dtype).view(dy.shape)
            del wguq
        if need_dwgu:
            dw_gu = mxfp8_mm(dgu.data_t, dgu.scale_t, xqt, xst, out_dtype=w_gate.dtype)
            dw_gate, dw_up = dw_gu[:inter], dw_gu[inter:]
        return dx, dw_gate, dw_up, dw_down


# -----------------------------------------------------------------------------
# Reference implementation (pure PyTorch), used by tests and as documentation of the format
# -----------------------------------------------------------------------------


def _swizzle_reference(scales_2d: torch.Tensor) -> torch.Tensor:
    """Row-major ``(rows, cols)`` scales -> flat cuBLAS 128x4 swizzled layout (zero padded)."""
    rows, cols = scales_2d.shape
    pr, pc = _round_up(rows, 128), _round_up(cols, 4)
    padded = torch.zeros((pr, pc), dtype=scales_2d.dtype, device=scales_2d.device)
    padded[:rows, :cols] = scales_2d
    blocks = padded.view(pr // 128, 128, pc // 4, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1).contiguous()


def _quantize_rows_reference(x: torch.Tensor):
    """Row-wise MXFP8 reference: returns (fp8 data [M, K], unswizzled uint8 exponents [M, K/32])."""
    M, K = x.shape
    xb = x.float().view(M, K // MX_BLOCK, MX_BLOCK)
    amax = xb.abs().amax(dim=-1)
    bits = (amax / E4M3_MAX).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    e = torch.where(exp == 0xFF, exp, exp + (mant != 0).to(torch.int32)).clamp(max=0xFF)
    inv = ((254 - e.clamp(max=253)) << 23).view(torch.float32)
    inv = torch.where(e == 0xFF, torch.full_like(inv, float("nan")), inv)
    q = (xb * inv[..., None]).clamp(-E4M3_MAX, E4M3_MAX).view(M, K).to(torch.float8_e4m3fn)
    return q, e.to(torch.uint8)


def mxfp8_quantize_reference(x: torch.Tensor, rowwise: bool = True, colwise: bool = True) -> MXFP8Operand:
    """PyTorch reference for :func:`mxfp8_quantize`, bit-exact with the Triton kernel."""
    M, K = x.shape
    M_pad = _round_up(M, MX_BLOCK)
    q = s = qt = st = None
    if rowwise:
        q, e = _quantize_rows_reference(x)
        s = _swizzle_reference(e)
    if colwise:
        xt = torch.zeros((K, M_pad), dtype=x.dtype, device=x.device)
        xt[:, :M] = x.t()
        qt, et = _quantize_rows_reference(xt)
        st = _swizzle_reference(et)
    return MXFP8Operand(q, s, qt, st, (M, K))


def mxfp8_dequantize_reference(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize a row-major MXFP8 tensor with swizzled scales back to fp32."""
    rows, cols = data.shape
    kb = cols // MX_BLOCK
    pr, pc = _round_up(rows, 128), _round_up(kb, 4)
    unswz = (
        scale.view(torch.uint8)
        .view(pr // 128, pc // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)  # (rb, ri//32, ri%32, cb, ci)
        .reshape(pr, pc)[:rows, :kb]
    )
    scale_f = torch.exp2(unswz.float() - 127.0)
    return (data.float().view(rows, kb, MX_BLOCK) * scale_f[..., None]).view(rows, cols)
