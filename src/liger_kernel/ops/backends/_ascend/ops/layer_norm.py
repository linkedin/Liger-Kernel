"""Ascend-optimized LayerNorm kernels and autograd function.

Key design points on Ascend NPU (A2 / A3 / A5):
  1. Bypass TaskQueue drain bubble in torch_npu.npu.current_stream() by using
     _npu_getCurrentRawStreamNoWait + cached CompiledKernel.run(data_ptr, ...).
  2. Eliminate tl.atomic_add, workspace zero_(), and host .to() in backward:
     each of the G=min(cores, n_rows) programs accumulates dW/dB in UB and
     writes once to a per-(device, stream, n_cols) fp32 partial buffer, followed
     by a lightweight 2D reduction kernel (_ln_reduce_dw_db / _ln_reduce_dw_db_loop).
  3. Single-read multi-chunk decomposition + 2D row tiling across hidden sizes.
"""

import torch
import triton
import triton.language as tl

from triton.language.math import rsqrt

from liger_kernel.ops.utils import get_npu_core_count

try:
    import torch_npu
except ImportError:
    torch_npu = None

_GET_RAW_STREAM = (
    (
        getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
        or getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    )
    if torch_npu is not None and hasattr(torch_npu, "_C")
    else None
)
_empty_like = torch.empty_like
_FUSED_1K_MAX_ELEMS = 4_194_304
_NPU_CORES = None


def _get_cores() -> int:
    global _NPU_CORES
    if _NPU_CORES is None:
        _NPU_CORES = get_npu_core_count()
    return _NPU_CORES


_IS_A5 = None


def _is_a5() -> bool:
    global _IS_A5
    if _IS_A5 is None:
        try:
            name = torch.npu.get_device_name(0).lower()
            _IS_A5 = ("950" in name) or ("910_95" in name)
        except Exception:
            _IS_A5 = _get_cores() > 48
    return _IS_A5


_DIRECT_LAUNCH_OK = True


def _disable_direct_launch():
    global _DIRECT_LAUNCH_OK
    _DIRECT_LAUNCH_OK = False
    _FWD_SHAPE_CACHE.clear()
    _FWD_CACHE.clear()
    _BWD_CACHE.clear()


def _get_launcher_and_pm(ck):
    runner = ck.run
    pm = ck.packed_metadata
    launch_fn = getattr(runner, "launch", None)
    if (
        launch_fn is not None
        and not getattr(runner, "compile_only", False)
        and not getattr(runner, "enable_msprof_register_tensor", False)
        and isinstance(pm, dict)
        and "kernel_name" in pm
    ):
        return launch_fn, {"kernel_name": pm["kernel_name"]}
    return runner, pm


def _raw_stream(device_idx: int) -> int:
    if _GET_RAW_STREAM is not None:
        return _GET_RAW_STREAM(device_idx)
    return torch.npu.current_stream(device_idx).npu_stream


def _can_direct(ck, tensors) -> bool:
    if not _DIRECT_LAUNCH_OK:
        return False
    if ck is None or not (hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata")):
        return False
    for t in tensors:
        if t.data_ptr() & 15:
            return False
    return True


def _split2_pow2(n_cols: int):
    """Decompose n_cols into (C0, C1) where both are powers of 2, or None."""
    if n_cols <= 0 or (n_cols & (n_cols - 1)) == 0:
        return None
    c0 = 1 << (n_cols.bit_length() - 1)
    c1 = n_cols - c0
    if c1 <= 0 or (c1 & (c1 - 1)) != 0:
        return None
    return c0, c1


def _split3_pow2(n_cols: int):
    """Decompose n_cols into (C0, C1, C2) where all are powers of 2, or None."""
    if n_cols <= 4096:
        return None
    c0 = 4096
    rem = n_cols - c0
    if rem <= 0:
        return None
    if (rem & (rem - 1)) == 0:
        # Exact power-of-2 remainder (e.g. 8192 -> 4096 + 2048 + 2048)
        if rem >= 2:
            return c0, rem // 2, rem // 2
        return None
    c1 = 1 << (rem.bit_length() - 1)
    c2 = rem - c1
    if c2 <= 0 or (c2 & (c2 - 1)) != 0:
        return None
    return c0, c1, c2


# ------------------------------------------------------------------ Forward
@triton.jit
def _layer_norm_forward_fused_2d(
    Y,
    X,
    W,
    B,
    Mean,
    RSTD,
    n_rows,
    n_cols,
    eps,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    rows = tl.arange(0, ROWS)
    inv = 1.0 / n_cols
    if MASKED:
        cm = cols < n_cols
        wv = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
        bv = tl.load(B + cols, mask=cm, other=0.0).to(tl.float32)
    else:
        wv = tl.load(W + cols).to(tl.float32)
        bv = tl.load(B + cols).to(tl.float32)
    step = nprog * ROWS
    for rb in tl.range(pid * ROWS, n_rows, step):
        ridx = rb + rows
        rm = ridx < n_rows
        ptrs = ridx[:, None] * n_cols + cols[None, :]
        km = (rm[:, None] & cm[None, :]) if MASKED else rm[:, None]
        xf = tl.load(X + ptrs, mask=km, other=0.0).to(tl.float32)
        m = tl.sum(xf, axis=1) * inv
        xc = xf - m[:, None]
        xc_m = tl.where(km, xc, 0.0) if MASKED else xc
        v = tl.sum(xc_m * xc_m, axis=1) * inv
        rs = rsqrt(v + eps)
        tl.store(Mean + ridx, m, mask=rm)
        tl.store(RSTD + ridx, rs, mask=rm)
        o = xc * rs[:, None] * wv[None, :] + bv[None, :]
        tl.store(Y + ptrs, o.to(Y.dtype.element_ty), mask=km)


@triton.jit
def _ln_fwd_2chunk_2d(
    Y,
    X,
    W,
    B,
    Mean,
    RSTD,
    n_rows,
    n_cols,
    eps,
    C0: tl.constexpr,
    C1: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    rows = tl.arange(0, ROWS)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0).to(tl.float32)
    b0 = tl.load(B + o0).to(tl.float32)
    w1 = tl.load(W + C0 + o1).to(tl.float32)
    b1 = tl.load(B + C0 + o1).to(tl.float32)
    step = nprog * ROWS
    for rb in tl.range(pid * ROWS, n_rows, step):
        ridx = rb + rows
        rm = ridx < n_rows
        b_off = ridx[:, None] * n_cols
        x0 = tl.load(X + b_off + o0[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(X + b_off + C0 + o1[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        m = (tl.sum(x0, axis=1) + tl.sum(x1, axis=1)) * inv
        x0c = x0 - m[:, None]
        x1c = x1 - m[:, None]
        v = (tl.sum(x0c * x0c, axis=1) + tl.sum(x1c * x1c, axis=1)) * inv
        rs = rsqrt(v + eps)
        tl.store(Mean + ridx, m, mask=rm)
        tl.store(RSTD + ridx, rs, mask=rm)
        tl.store(
            Y + b_off + o0[None, :],
            (x0c * rs[:, None] * w0[None, :] + b0[None, :]).to(Y.dtype.element_ty),
            mask=rm[:, None],
        )
        tl.store(
            Y + b_off + C0 + o1[None, :],
            (x1c * rs[:, None] * w1[None, :] + b1[None, :]).to(Y.dtype.element_ty),
            mask=rm[:, None],
        )


@triton.jit
def _ln_fwd_overlap_2c_2d(
    Y,
    X,
    W,
    B,
    Mean,
    RSTD,
    n_rows,
    n_cols,
    eps,
    C: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o = tl.arange(0, C)
    rows = tl.arange(0, ROWS)
    off1 = n_cols - C
    uniq = C - off1
    keep1 = (o >= uniq).to(tl.float32)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o).to(tl.float32)
    b0 = tl.load(B + o).to(tl.float32)
    w1 = tl.load(W + off1 + o).to(tl.float32)
    b1 = tl.load(B + off1 + o).to(tl.float32)
    step = nprog * ROWS
    for rb in tl.range(pid * ROWS, n_rows, step):
        ridx = rb + rows
        rm = ridx < n_rows
        b_off = ridx[:, None] * n_cols
        x0 = tl.load(X + b_off + o[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(X + b_off + off1 + o[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        m = (tl.sum(x0, axis=1) + tl.sum(x1 * keep1[None, :], axis=1)) * inv
        x0c = x0 - m[:, None]
        x1c = x1 - m[:, None]
        v = (tl.sum(x0c * x0c, axis=1) + tl.sum(x1c * x1c * keep1[None, :], axis=1)) * inv
        rs = rsqrt(v + eps)
        tl.store(Mean + ridx, m, mask=rm)
        tl.store(RSTD + ridx, rs, mask=rm)
        tl.store(
            Y + b_off + o[None, :],
            (x0c * rs[:, None] * w0[None, :] + b0[None, :]).to(Y.dtype.element_ty),
            mask=rm[:, None],
        )
        tl.store(
            Y + b_off + off1 + o[None, :],
            (x1c * rs[:, None] * w1[None, :] + b1[None, :]).to(Y.dtype.element_ty),
            mask=rm[:, None],
        )


@triton.jit
def _layer_norm_forward_row(
    Y,
    X,
    W,
    B,
    Mean,
    RSTD,
    n_rows,
    n_cols,
    eps,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    inv = 1.0 / n_cols
    if MASKED:
        cm = cols < n_cols
        wv = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
        bv = tl.load(B + cols, mask=cm, other=0.0).to(tl.float32)
    else:
        wv = tl.load(W + cols).to(tl.float32)
        bv = tl.load(B + cols).to(tl.float32)
    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        if MASKED:
            xf = tl.load(X + base + cols, mask=cm, other=0.0).to(tl.float32)
        else:
            xf = tl.load(X + base + cols).to(tl.float32)
        m = tl.sum(xf, axis=0) * inv
        xc = xf - m
        xc_m = tl.where(cm, xc, 0.0) if MASKED else xc
        rs = rsqrt(tl.sum(xc_m * xc_m, axis=0) * inv + eps)
        tl.store(Mean + r, m)
        tl.store(RSTD + r, rs)
        o = xc * rs * wv + bv
        if MASKED:
            tl.store(Y + base + cols, o.to(Y.dtype.element_ty), mask=cm)
        else:
            tl.store(Y + base + cols, o.to(Y.dtype.element_ty))


@triton.jit
def _layer_norm_forward_tiled(
    Y,
    X,
    W,
    B,
    Mean,
    RSTD,
    n_rows,
    n_cols,
    eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    inv = 1.0 / n_cols
    nchunk = tl.cdiv(n_cols, BLOCK)
    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        s1 = 0.0
        for c in tl.range(0, nchunk):
            off = c * BLOCK + cols
            mk = off < n_cols
            xf = tl.load(X + base + off, mask=mk, other=0.0).to(tl.float32)
            s1 += tl.sum(xf, axis=0)
        m = s1 * inv
        s2 = 0.0
        for c in tl.range(0, nchunk):
            off = c * BLOCK + cols
            mk = off < n_cols
            xf = tl.load(X + base + off, mask=mk, other=0.0).to(tl.float32)
            xc = tl.where(mk, xf - m, 0.0)
            s2 += tl.sum(xc * xc, axis=0)
        rs = rsqrt(s2 * inv + eps)
        tl.store(Mean + r, m)
        tl.store(RSTD + r, rs)
        for c in tl.range(0, nchunk):
            off = c * BLOCK + cols
            mk = off < n_cols
            xf = tl.load(X + base + off, mask=mk, other=0.0).to(tl.float32)
            wv = tl.load(W + off, mask=mk, other=0.0).to(tl.float32)
            bv = tl.load(B + off, mask=mk, other=0.0).to(tl.float32)
            o = (xf - m) * rs * wv + bv
            tl.store(Y + base + off, o.to(Y.dtype.element_ty), mask=mk)


# ------------------------------------------------------------------ Backward
@triton.jit
def _layer_norm_backward_rows(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    rows = tl.arange(0, ROWS)
    inv = 1.0 / n_cols
    if MASKED:
        cm = cols < n_cols
        w = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
    else:
        w = tl.load(W + cols).to(tl.float32)
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    db = tl.zeros((BLOCK,), dtype=tl.float32)
    step = nprog * ROWS
    for rb in tl.range(pid * ROWS, n_rows, step):
        ridx = rb + rows
        rm = ridx < n_rows
        ptrs = ridx[:, None] * n_cols + cols[None, :]
        km = (rm[:, None] & cm[None, :]) if MASKED else rm[:, None]
        x = tl.load(X + ptrs, mask=km, other=0.0).to(tl.float32)
        dy = tl.load(DY + ptrs, mask=km, other=0.0).to(tl.float32)
        m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
        rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
        xh = (x - m[:, None]) * rs[:, None]
        wdy = w[None, :] * dy
        if MASKED:
            c1 = tl.sum(tl.where(km, xh * wdy, 0.0), axis=1) * inv
            c2 = tl.sum(tl.where(km, wdy, 0.0), axis=1) * inv
        else:
            c1 = tl.sum(xh * wdy, axis=1) * inv
            c2 = tl.sum(wdy, axis=1) * inv
        dx = (wdy - (xh * c1[:, None] + c2[:, None])) * rs[:, None]
        tl.store(DX + ptrs, dx.to(DX.dtype.element_ty), mask=km)
        dw += tl.sum(dy * xh, axis=0)
        db += tl.sum(dy, axis=0)
    if MASKED:
        tl.store(DWp + pid * n_cols + cols, dw, mask=cm)
        tl.store(DBp + pid * n_cols + cols, db, mask=cm)
    else:
        tl.store(DWp + pid * n_cols + cols, dw)
        tl.store(DBp + pid * n_cols + cols, db)


@triton.jit
def _ln_bwd_2chunk_tm_2d(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    rows = tl.arange(0, ROWS)
    rem = n_cols - C0
    m1 = o1 < rem
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0).to(tl.float32)
    w1 = tl.load(W + C0 + o1, mask=m1, other=0.0).to(tl.float32)
    dw0 = tl.zeros((C0,), dtype=tl.float32)
    db0 = tl.zeros((C0,), dtype=tl.float32)
    dw1 = tl.zeros((C1,), dtype=tl.float32)
    db1 = tl.zeros((C1,), dtype=tl.float32)
    step = nprog * ROWS
    for rb in tl.range(pid * ROWS, n_rows, step):
        ridx = rb + rows
        rm = ridx < n_rows
        b_off = ridx[:, None] * n_cols
        m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
        rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
        x0 = tl.load(X + b_off + o0[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        dy0 = tl.load(DY + b_off + o0[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        xh0 = (x0 - m[:, None]) * rs[:, None]
        wdy0 = w0[None, :] * dy0
        dw0 += tl.sum(dy0 * xh0, axis=0)
        db0 += tl.sum(dy0, axis=0)

        km1 = rm[:, None] & m1[None, :]
        x1 = tl.load(X + b_off + C0 + o1[None, :], mask=km1, other=0.0).to(tl.float32)
        dy1 = tl.load(DY + b_off + C0 + o1[None, :], mask=km1, other=0.0).to(tl.float32)
        xh1 = (x1 - m[:, None]) * rs[:, None]
        wdy1 = w1[None, :] * dy1
        dw1 += tl.sum(dy1 * xh1, axis=0)
        db1 += tl.sum(dy1, axis=0)

        c1 = (tl.sum(xh0 * wdy0, axis=1) + tl.sum(tl.where(km1, xh1 * wdy1, 0.0), axis=1)) * inv
        c2 = (tl.sum(wdy0, axis=1) + tl.sum(tl.where(km1, wdy1, 0.0), axis=1)) * inv
        tl.store(
            DX + b_off + o0[None, :],
            ((wdy0 - (xh0 * c1[:, None] + c2[:, None])) * rs[:, None]).to(DX.dtype.element_ty),
            mask=rm[:, None],
        )
        tl.store(
            DX + b_off + C0 + o1[None, :],
            ((wdy1 - (xh1 * c1[:, None] + c2[:, None])) * rs[:, None]).to(DX.dtype.element_ty),
            mask=km1,
        )
    tl.store(DWp + pid * n_cols + o0, dw0)
    tl.store(DWp + pid * n_cols + C0 + o1, dw1, mask=m1)
    tl.store(DBp + pid * n_cols + o0, db0)
    tl.store(DBp + pid * n_cols + C0 + o1, db1, mask=m1)


@triton.jit
def _ln_bwd_2chunk_norecomp(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0).to(tl.float32)
    w1 = tl.load(W + C0 + o1).to(tl.float32)
    dw0 = tl.zeros((C0,), dtype=tl.float32)
    db0 = tl.zeros((C0,), dtype=tl.float32)
    dw1 = tl.zeros((C1,), dtype=tl.float32)
    db1 = tl.zeros((C1,), dtype=tl.float32)
    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        m = tl.load(Mean + r).to(tl.float32)
        rs = tl.load(RSTD + r).to(tl.float32)
        x0 = tl.load(X + base + o0).to(tl.float32)
        dy0 = tl.load(DY + base + o0).to(tl.float32)
        xh0 = (x0 - m) * rs
        wdy0 = w0 * dy0
        dw0 += dy0 * xh0
        db0 += dy0
        x1 = tl.load(X + base + C0 + o1).to(tl.float32)
        dy1 = tl.load(DY + base + C0 + o1).to(tl.float32)
        xh1 = (x1 - m) * rs
        wdy1 = w1 * dy1
        dw1 += dy1 * xh1
        db1 += dy1
        c1 = (tl.sum(xh0 * wdy0, axis=0) + tl.sum(xh1 * wdy1, axis=0)) * inv
        c2 = (tl.sum(wdy0, axis=0) + tl.sum(wdy1, axis=0)) * inv
        tl.store(DX + base + o0, ((wdy0 - (xh0 * c1 + c2)) * rs).to(DX.dtype.element_ty))
        tl.store(DX + base + C0 + o1, ((wdy1 - (xh1 * c1 + c2)) * rs).to(DX.dtype.element_ty))
    tl.store(DWp + pid * n_cols + o0, dw0)
    tl.store(DWp + pid * n_cols + C0 + o1, dw1)
    tl.store(DBp + pid * n_cols + o0, db0)
    tl.store(DBp + pid * n_cols + C0 + o1, db1)


@triton.jit
def _ln_bwd_3chunk_norecomp(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    o2 = tl.arange(0, C2)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0).to(tl.float32)
    w1 = tl.load(W + C0 + o1).to(tl.float32)
    w2 = tl.load(W + C0 + C1 + o2).to(tl.float32)
    dw0 = tl.zeros((C0,), dtype=tl.float32)
    db0 = tl.zeros((C0,), dtype=tl.float32)
    dw1 = tl.zeros((C1,), dtype=tl.float32)
    db1 = tl.zeros((C1,), dtype=tl.float32)
    dw2 = tl.zeros((C2,), dtype=tl.float32)
    db2 = tl.zeros((C2,), dtype=tl.float32)
    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        m = tl.load(Mean + r).to(tl.float32)
        rs = tl.load(RSTD + r).to(tl.float32)
        x0 = tl.load(X + base + o0).to(tl.float32)
        dy0 = tl.load(DY + base + o0).to(tl.float32)
        xh0 = (x0 - m) * rs
        wdy0 = w0 * dy0
        dw0 += dy0 * xh0
        db0 += dy0
        x1 = tl.load(X + base + C0 + o1).to(tl.float32)
        dy1 = tl.load(DY + base + C0 + o1).to(tl.float32)
        xh1 = (x1 - m) * rs
        wdy1 = w1 * dy1
        dw1 += dy1 * xh1
        db1 += dy1
        x2 = tl.load(X + base + C0 + C1 + o2).to(tl.float32)
        dy2 = tl.load(DY + base + C0 + C1 + o2).to(tl.float32)
        xh2 = (x2 - m) * rs
        wdy2 = w2 * dy2
        dw2 += dy2 * xh2
        db2 += dy2
        c1 = (tl.sum(xh0 * wdy0, axis=0) + tl.sum(xh1 * wdy1, axis=0) + tl.sum(xh2 * wdy2, axis=0)) * inv
        c2 = (tl.sum(wdy0, axis=0) + tl.sum(wdy1, axis=0) + tl.sum(wdy2, axis=0)) * inv
        tl.store(DX + base + o0, ((wdy0 - (xh0 * c1 + c2)) * rs).to(DX.dtype.element_ty))
        tl.store(DX + base + C0 + o1, ((wdy1 - (xh1 * c1 + c2)) * rs).to(DX.dtype.element_ty))
        tl.store(DX + base + C0 + C1 + o2, ((wdy2 - (xh2 * c1 + c2)) * rs).to(DX.dtype.element_ty))
    tl.store(DWp + pid * n_cols + o0, dw0)
    tl.store(DWp + pid * n_cols + C0 + o1, dw1)
    tl.store(DWp + pid * n_cols + C0 + C1 + o2, dw2)
    tl.store(DBp + pid * n_cols + o0, db0)
    tl.store(DBp + pid * n_cols + C0 + o1, db1)
    tl.store(DBp + pid * n_cols + C0 + C1 + o2, db2)


@triton.jit
def _ln_bwd_3chunk_recomp_2d(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    o2 = tl.arange(0, C2)
    rows = tl.arange(0, ROWS)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0)
    w1 = tl.load(W + C0 + o1)
    w2 = tl.load(W + C0 + C1 + o2)
    dw0 = tl.zeros((C0,), dtype=tl.float32)
    db0 = tl.zeros((C0,), dtype=tl.float32)
    dw1 = tl.zeros((C1,), dtype=tl.float32)
    db1 = tl.zeros((C1,), dtype=tl.float32)
    dw2 = tl.zeros((C2,), dtype=tl.float32)
    db2 = tl.zeros((C2,), dtype=tl.float32)
    r_per = tl.cdiv(n_rows, nprog)
    r_start = pid * r_per
    r_end = tl.minimum(r_start + r_per, n_rows)
    for rb in tl.range(r_start, r_end, ROWS):
        ridx = rb + rows
        rm = ridx < r_end
        b_off = ridx[:, None] * n_cols
        m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
        rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
        x0 = tl.load(X + b_off + o0[None, :], mask=rm[:, None], other=0.0)
        dy0 = tl.load(DY + b_off + o0[None, :], mask=rm[:, None], other=0.0)
        x1 = tl.load(X + b_off + C0 + o1[None, :], mask=rm[:, None], other=0.0)
        dy1 = tl.load(DY + b_off + C0 + o1[None, :], mask=rm[:, None], other=0.0)
        x2 = tl.load(X + b_off + C0 + C1 + o2[None, :], mask=rm[:, None], other=0.0)
        dy2 = tl.load(DY + b_off + C0 + C1 + o2[None, :], mask=rm[:, None], other=0.0)

        xh0 = (x0.to(tl.float32) - m[:, None]) * rs[:, None]
        dy0f = dy0.to(tl.float32)
        wdy0 = w0[None, :].to(tl.float32) * dy0f
        s1 = tl.sum(xh0 * wdy0, axis=1)
        s2 = tl.sum(wdy0, axis=1)
        dw0 += tl.sum(dy0f * xh0, axis=0)
        db0 += tl.sum(dy0f, axis=0)

        xh1 = (x1.to(tl.float32) - m[:, None]) * rs[:, None]
        dy1f = dy1.to(tl.float32)
        wdy1 = w1[None, :].to(tl.float32) * dy1f
        s1 += tl.sum(xh1 * wdy1, axis=1)
        s2 += tl.sum(wdy1, axis=1)
        dw1 += tl.sum(dy1f * xh1, axis=0)
        db1 += tl.sum(dy1f, axis=0)

        xh2 = (x2.to(tl.float32) - m[:, None]) * rs[:, None]
        dy2f = dy2.to(tl.float32)
        wdy2 = w2[None, :].to(tl.float32) * dy2f
        c1 = (s1 + tl.sum(xh2 * wdy2, axis=1)) * inv
        c2 = (s2 + tl.sum(wdy2, axis=1)) * inv
        dw2 += tl.sum(dy2f * xh2, axis=0)
        db2 += tl.sum(dy2f, axis=0)

        tl.store(
            DX + b_off + C0 + C1 + o2[None, :],
            ((wdy2 - (xh2 * c1[:, None] + c2[:, None])) * rs[:, None]).to(DX.dtype.element_ty),
            mask=rm[:, None],
        )
        xh1b = (x1.to(tl.float32) - m[:, None]) * rs[:, None]
        tl.store(
            DX + b_off + C0 + o1[None, :],
            ((w1[None, :].to(tl.float32) * dy1.to(tl.float32) - (xh1b * c1[:, None] + c2[:, None])) * rs[:, None]).to(
                DX.dtype.element_ty
            ),
            mask=rm[:, None],
        )
        xh0b = (x0.to(tl.float32) - m[:, None]) * rs[:, None]
        tl.store(
            DX + b_off + o0[None, :],
            ((w0[None, :].to(tl.float32) * dy0.to(tl.float32) - (xh0b * c1[:, None] + c2[:, None])) * rs[:, None]).to(
                DX.dtype.element_ty
            ),
            mask=rm[:, None],
        )
    tl.store(DWp + pid * n_cols + o0, dw0)
    tl.store(DWp + pid * n_cols + C0 + o1, dw1)
    tl.store(DWp + pid * n_cols + C0 + C1 + o2, dw2)
    tl.store(DBp + pid * n_cols + o0, db0)
    tl.store(DBp + pid * n_cols + C0 + o1, db1)
    tl.store(DBp + pid * n_cols + C0 + C1 + o2, db2)


@triton.jit
def _ln_bwd_3chunk_recomp(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = tl.arange(0, C0)
    o1 = tl.arange(0, C1)
    o2 = tl.arange(0, C2)
    inv = 1.0 / n_cols
    w0 = tl.load(W + o0)
    w1 = tl.load(W + C0 + o1)
    w2 = tl.load(W + C0 + C1 + o2)
    dw0 = tl.zeros((C0,), dtype=tl.float32)
    db0 = tl.zeros((C0,), dtype=tl.float32)
    dw1 = tl.zeros((C1,), dtype=tl.float32)
    db1 = tl.zeros((C1,), dtype=tl.float32)
    dw2 = tl.zeros((C2,), dtype=tl.float32)
    db2 = tl.zeros((C2,), dtype=tl.float32)
    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        m = tl.load(Mean + r).to(tl.float32)
        rs = tl.load(RSTD + r).to(tl.float32)
        x0 = tl.load(X + base + o0)
        dy0 = tl.load(DY + base + o0)
        x1 = tl.load(X + base + C0 + o1)
        dy1 = tl.load(DY + base + C0 + o1)
        x2 = tl.load(X + base + C0 + C1 + o2)
        dy2 = tl.load(DY + base + C0 + C1 + o2)
        xh0 = (x0.to(tl.float32) - m) * rs
        dy0f = dy0.to(tl.float32)
        wdy0 = w0.to(tl.float32) * dy0f
        s1 = tl.sum(xh0 * wdy0, axis=0)
        s2 = tl.sum(wdy0, axis=0)
        dw0 += dy0f * xh0
        db0 += dy0f
        xh1 = (x1.to(tl.float32) - m) * rs
        dy1f = dy1.to(tl.float32)
        wdy1 = w1.to(tl.float32) * dy1f
        s1 += tl.sum(xh1 * wdy1, axis=0)
        s2 += tl.sum(wdy1, axis=0)
        dw1 += dy1f * xh1
        db1 += dy1f
        xh2 = (x2.to(tl.float32) - m) * rs
        dy2f = dy2.to(tl.float32)
        wdy2 = w2.to(tl.float32) * dy2f
        c1 = (s1 + tl.sum(xh2 * wdy2, axis=0)) * inv
        c2 = (s2 + tl.sum(wdy2, axis=0)) * inv
        dw2 += dy2f * xh2
        db2 += dy2f
        dx2 = (wdy2 - (xh2 * c1 + c2)) * rs
        tl.store(DX + base + C0 + C1 + o2, dx2.to(DX.dtype.element_ty))
        xh1_b = (x1.to(tl.float32) - m) * rs
        dx1 = (w1.to(tl.float32) * dy1.to(tl.float32) - (xh1_b * c1 + c2)) * rs
        tl.store(DX + base + C0 + o1, dx1.to(DX.dtype.element_ty))
        xh0_b = (x0.to(tl.float32) - m) * rs
        dx0 = (w0.to(tl.float32) * dy0.to(tl.float32) - (xh0_b * c1 + c2)) * rs
        tl.store(DX + base + o0, dx0.to(DX.dtype.element_ty))
    tl.store(DWp + pid * n_cols + o0, dw0)
    tl.store(DWp + pid * n_cols + C0 + o1, dw1)
    tl.store(DWp + pid * n_cols + C0 + C1 + o2, dw2)
    tl.store(DBp + pid * n_cols + o0, db0)
    tl.store(DBp + pid * n_cols + C0 + o1, db1)
    tl.store(DBp + pid * n_cols + C0 + C1 + o2, db2)


@triton.jit
def _ln_bwd_fused_2d_1k(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DW,
    DB,
    DY,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    MASKED: tl.constexpr,
    N_DX: tl.constexpr,
    COL_BLK: tl.constexpr,
    R_BLK: tl.constexpr,
    CMASK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < N_DX:
        cols = tl.arange(0, BLOCK)
        rows = tl.arange(0, ROWS)
        inv = 1.0 / n_cols
        if MASKED:
            cm = cols < n_cols
            w = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
        else:
            w = tl.load(W + cols).to(tl.float32)
        step = N_DX * ROWS
        for rb in tl.range(pid * ROWS, n_rows, step):
            ridx = rb + rows
            rm = ridx < n_rows
            ptrs = ridx[:, None] * n_cols + cols[None, :]
            km = (rm[:, None] & cm[None, :]) if MASKED else rm[:, None]
            x = tl.load(X + ptrs, mask=km, other=0.0).to(tl.float32)
            dy = tl.load(DY + ptrs, mask=km, other=0.0).to(tl.float32)
            m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
            rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
            xh = (x - m[:, None]) * rs[:, None]
            wdy = w[None, :] * dy
            if MASKED:
                c1 = tl.sum(tl.where(km, xh * wdy, 0.0), axis=1) * inv
                c2 = tl.sum(tl.where(km, wdy, 0.0), axis=1) * inv
            else:
                c1 = tl.sum(xh * wdy, axis=1) * inv
                c2 = tl.sum(wdy, axis=1) * inv
            dx = (wdy - (xh * c1[:, None] + c2[:, None])) * rs[:, None]
            tl.store(DX + ptrs, dx.to(DX.dtype.element_ty), mask=km)
    else:
        cid = pid - N_DX
        n_cprog = tl.num_programs(0) - N_DX
        c_off = tl.arange(0, COL_BLK)
        r_off = tl.arange(0, R_BLK)
        n_cblk = tl.cdiv(n_cols, COL_BLK)
        for cb in tl.range(cid, n_cblk, n_cprog):
            cols = cb * COL_BLK + c_off
            if CMASK:
                cm = cols < n_cols
            dw = tl.zeros((COL_BLK,), dtype=tl.float32)
            db = tl.zeros((COL_BLK,), dtype=tl.float32)
            for rb in tl.range(0, n_rows, R_BLK):
                ridx = rb + r_off
                rm = ridx < n_rows
                km = (rm[:, None] & cm[None, :]) if CMASK else rm[:, None]
                ptrs = ridx[:, None] * n_cols + cols[None, :]
                x = tl.load(X + ptrs, mask=km, other=0.0).to(tl.float32)
                dy = tl.load(DY + ptrs, mask=km, other=0.0).to(tl.float32)
                m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
                rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
                xh = (x - m[:, None]) * rs[:, None]
                dw += tl.sum(dy * xh, axis=0)
                db += tl.sum(dy, axis=0)
            if CMASK:
                tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cm)
                tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cm)
            else:
                tl.store(DW + cols, dw.to(DW.dtype.element_ty))
                tl.store(DB + cols, db.to(DB.dtype.element_ty))


@triton.jit
def _ln_bwd_fused_2chunk_1k(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DW,
    DB,
    DY,
    n_rows,
    n_cols,
    C0: tl.constexpr,
    C1: tl.constexpr,
    N_DX: tl.constexpr,
    COL_BLK: tl.constexpr,
    R_BLK: tl.constexpr,
    CMASK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < N_DX:
        o0 = tl.arange(0, C0)
        o1 = tl.arange(0, C1)
        inv = 1.0 / n_cols
        w0 = tl.load(W + o0).to(tl.float32)
        w1 = tl.load(W + C0 + o1).to(tl.float32)
        for r in tl.range(pid, n_rows, N_DX):
            base = r * n_cols
            m = tl.load(Mean + r).to(tl.float32)
            rs = tl.load(RSTD + r).to(tl.float32)
            x0 = tl.load(X + base + o0).to(tl.float32)
            dy0 = tl.load(DY + base + o0).to(tl.float32)
            xh0 = (x0 - m) * rs
            wdy0 = w0 * dy0
            x1 = tl.load(X + base + C0 + o1).to(tl.float32)
            dy1 = tl.load(DY + base + C0 + o1).to(tl.float32)
            xh1 = (x1 - m) * rs
            wdy1 = w1 * dy1
            c1 = (tl.sum(xh0 * wdy0, axis=0) + tl.sum(xh1 * wdy1, axis=0)) * inv
            c2 = (tl.sum(wdy0, axis=0) + tl.sum(wdy1, axis=0)) * inv
            tl.store(DX + base + o0, ((wdy0 - (xh0 * c1 + c2)) * rs).to(DX.dtype.element_ty))
            tl.store(DX + base + C0 + o1, ((wdy1 - (xh1 * c1 + c2)) * rs).to(DX.dtype.element_ty))
    else:
        cid = pid - N_DX
        n_cprog = tl.num_programs(0) - N_DX
        c_off = tl.arange(0, COL_BLK)
        r_off = tl.arange(0, R_BLK)
        n_cblk = tl.cdiv(n_cols, COL_BLK)
        for cb in tl.range(cid, n_cblk, n_cprog):
            cols = cb * COL_BLK + c_off
            if CMASK:
                cm = cols < n_cols
            dw = tl.zeros((COL_BLK,), dtype=tl.float32)
            db = tl.zeros((COL_BLK,), dtype=tl.float32)
            for rb in tl.range(0, n_rows, R_BLK):
                ridx = rb + r_off
                rm = ridx < n_rows
                km = (rm[:, None] & cm[None, :]) if CMASK else rm[:, None]
                ptrs = ridx[:, None] * n_cols + cols[None, :]
                x = tl.load(X + ptrs, mask=km, other=0.0).to(tl.float32)
                dy = tl.load(DY + ptrs, mask=km, other=0.0).to(tl.float32)
                m = tl.load(Mean + ridx, mask=rm, other=0.0).to(tl.float32)
                rs = tl.load(RSTD + ridx, mask=rm, other=0.0).to(tl.float32)
                xh = (x - m[:, None]) * rs[:, None]
                dw += tl.sum(dy * xh, axis=0)
                db += tl.sum(dy, axis=0)
            if CMASK:
                tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cm)
                tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cm)
            else:
                tl.store(DW + cols, dw.to(DW.dtype.element_ty))
                tl.store(DB + cols, db.to(DB.dtype.element_ty))


@triton.jit
def _layer_norm_backward_tiled(
    X,
    W,
    Mean,
    RSTD,
    DX,
    DWp,
    DBp,
    DY,
    C1,
    C2,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    """Fallback no-atomic column-tiled backward for arbitrary hidden_size / fp32."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    inv = 1.0 / n_cols
    nchunk = tl.cdiv(n_cols, BLOCK)

    for r in tl.range(pid, n_rows, nprog):
        base = r * n_cols
        m = tl.load(Mean + r).to(tl.float32)
        rs = tl.load(RSTD + r).to(tl.float32)
        s1 = 0.0
        s2 = 0.0
        for c in tl.range(0, nchunk):
            off = c * BLOCK + cols
            mk = off < n_cols
            xf = tl.load(X + base + off, mask=mk, other=0.0).to(tl.float32)
            dyf = tl.load(DY + base + off, mask=mk, other=0.0).to(tl.float32)
            wv = tl.load(W + off, mask=mk, other=0.0).to(tl.float32)
            xh = (xf - m) * rs
            wdy = wv * dyf
            s1 += tl.sum(tl.where(mk, xh * wdy, 0.0), axis=0)
            s2 += tl.sum(tl.where(mk, wdy, 0.0), axis=0)
        tl.store(C1 + r, s1 * inv)
        tl.store(C2 + r, s2 * inv)

    for c in tl.range(0, nchunk):
        off = c * BLOCK + cols
        mk = off < n_cols
        wv = tl.load(W + off, mask=mk, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        db = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.range(pid, n_rows, nprog):
            base = r * n_cols
            m = tl.load(Mean + r).to(tl.float32)
            rs = tl.load(RSTD + r).to(tl.float32)
            c1 = tl.load(C1 + r).to(tl.float32)
            c2 = tl.load(C2 + r).to(tl.float32)
            xf = tl.load(X + base + off, mask=mk, other=0.0).to(tl.float32)
            dyf = tl.load(DY + base + off, mask=mk, other=0.0).to(tl.float32)
            xh = (xf - m) * rs
            wdy = wv * dyf
            dx = (wdy - (xh * c1 + c2)) * rs
            tl.store(DX + base + off, dx.to(DX.dtype.element_ty), mask=mk)
            dw += dyf * xh
            db += dyf
        tl.store(DWp + pid * n_cols + off, dw, mask=mk)
        tl.store(DBp + pid * n_cols + off, db, mask=mk)


@triton.jit
def _ln_reduce_dw_db(
    DWp,
    DBp,
    DW,
    DB,
    n_cols,
    GRID_ACTUAL: tl.constexpr,
    GRID_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_G: tl.constexpr,
    MASK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    rows = tl.arange(0, GRID_POW2)
    offs = rows[:, None] * n_cols + cols[None, :]
    if MASK_G and MASK_C:
        cm = cols < n_cols
        km = (rows < GRID_ACTUAL)[:, None] & cm[None, :]
        dw = tl.sum(tl.load(DWp + offs, mask=km, other=0.0), axis=0)
        db = tl.sum(tl.load(DBp + offs, mask=km, other=0.0), axis=0)
        tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cm)
        tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cm)
    elif MASK_G:
        km = (rows < GRID_ACTUAL)[:, None]
        dw = tl.sum(tl.load(DWp + offs, mask=km, other=0.0), axis=0)
        db = tl.sum(tl.load(DBp + offs, mask=km, other=0.0), axis=0)
        tl.store(DW + cols, dw.to(DW.dtype.element_ty))
        tl.store(DB + cols, db.to(DB.dtype.element_ty))
    elif MASK_C:
        cm = cols < n_cols
        km = cm[None, :]
        dw = tl.sum(tl.load(DWp + offs, mask=km, other=0.0), axis=0)
        db = tl.sum(tl.load(DBp + offs, mask=km, other=0.0), axis=0)
        tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cm)
        tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cm)
    else:
        dw = tl.sum(tl.load(DWp + offs), axis=0)
        db = tl.sum(tl.load(DBp + offs), axis=0)
        tl.store(DW + cols, dw.to(DW.dtype.element_ty))
        tl.store(DB + cols, db.to(DB.dtype.element_ty))


@triton.jit
def _ln_reduce_dw_db_loop(
    DWp,
    DBp,
    DW,
    DB,
    n_cols,
    GRID_ACTUAL: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    MASK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    if MASK_C:
        cm = cols < n_cols
    if STEP > 1:
        r_off = tl.arange(0, STEP)
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        db = tl.zeros((BLOCK,), dtype=tl.float32)
        for rb in tl.range(0, GRID_ACTUAL, STEP):
            offs = (rb + r_off)[:, None] * n_cols + cols[None, :]
            if MASK_C:
                dw += tl.sum(tl.load(DWp + offs, mask=cm[None, :], other=0.0), axis=0)
                db += tl.sum(tl.load(DBp + offs, mask=cm[None, :], other=0.0), axis=0)
            else:
                dw += tl.sum(tl.load(DWp + offs), axis=0)
                db += tl.sum(tl.load(DBp + offs), axis=0)
    else:
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        db = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.range(0, GRID_ACTUAL):
            off = r * n_cols + cols
            if MASK_C:
                dw += tl.load(DWp + off, mask=cm, other=0.0)
                db += tl.load(DBp + off, mask=cm, other=0.0)
            else:
                dw += tl.load(DWp + off)
                db += tl.load(DBp + off)
    if MASK_C:
        tl.store(DW + cols, dw.to(DW.dtype.element_ty), mask=cm)
        tl.store(DB + cols, db.to(DB.dtype.element_ty), mask=cm)
    else:
        tl.store(DW + cols, dw.to(DW.dtype.element_ty))
        tl.store(DB + cols, db.to(DB.dtype.element_ty))


def _launch_reduce_dw_db(dwp, dbp, DW, DB, n_cols: int, g: int):
    if _is_a5():
        rblk = 64 if n_cols <= 2048 else 128
        nblk = triton.cdiv(n_cols, rblk)
        step = 8 if (g % 8 == 0) else (4 if (g % 4 == 0) else 1)
        ck2 = _ln_reduce_dw_db_loop[(nblk,)](
            dwp,
            dbp,
            DW,
            DB,
            n_cols,
            GRID_ACTUAL=g,
            STEP=step,
            BLOCK=rblk,
            MASK_C=(n_cols % rblk != 0),
        )
        return nblk, ck2
    rblk = 64 if n_cols <= 2048 else 256
    nblk = triton.cdiv(n_cols, rblk)
    g_pow2 = max(2, triton.next_power_of_2(g))
    ck2 = _ln_reduce_dw_db[(nblk,)](
        dwp,
        dbp,
        DW,
        DB,
        n_cols,
        GRID_ACTUAL=g,
        GRID_POW2=g_pow2,
        BLOCK=rblk,
        MASK_G=(g != g_pow2),
        MASK_C=(n_cols % rblk != 0),
    )
    return nblk, ck2


# ------------------------------------------------------------------ Caches
# L1: (dev_idx, dtype, shape) -> (G, run, fn, pm, n_rows, n_cols, mr_stride, bkey_prefix)
_FWD_SHAPE_CACHE: dict = {}
# L2: (dev_idx, dtype, n_cols, G) -> (G, run, fn, pm)
_FWD_CACHE: dict = {}
# (bkey_prefix, stream_int) -> tuple
_BWD_CACHE: dict = {}
# (dev_idx, stream_int, n_cols) -> (dwp, dbp, G)
_BWD_WS: dict = {}
# (dev_idx, stream_int) -> (c1, c2)
_C12_WS: dict = {}


def _get_bwd_ws(device, dev_idx: int, stream_int: int, n_cols: int, grid_size: int, cores: int):
    key = (dev_idx, stream_int, n_cols)
    entry = _BWD_WS.get(key)
    alloc_g = max(grid_size, cores)
    if entry is None or entry[0].shape[0] < grid_size:
        dwp = torch.empty((alloc_g, n_cols), dtype=torch.float32, device=device)
        dbp = torch.empty((alloc_g, n_cols), dtype=torch.float32, device=device)
        entry = (dwp, dbp, alloc_g)
        _BWD_WS[key] = entry
    return entry[0], entry[1]


def _get_c12_ws(device, dev_idx: int, stream_int: int, n_rows: int):
    key = (dev_idx, stream_int)
    entry = _C12_WS.get(key)
    if entry is None or entry[0].numel() < n_rows:
        c1 = torch.empty(n_rows, dtype=torch.float32, device=device)
        c2 = torch.empty(n_rows, dtype=torch.float32, device=device)
        entry = (c1, c2)
        _C12_WS[key] = entry
    return entry


def _fwd_cache_key(dev_idx: int, dtype, n_rows: int, n_cols: int, elem_bytes: int, cores: int):
    if elem_bytes <= 2 and 2048 < n_cols < 4096 and (n_cols & 15) == 0:
        g = max(1, min(cores, triton.cdiv(n_rows, 4)))
    elif n_cols <= 4096:
        block = max(64, triton.next_power_of_2(n_cols))
        if elem_bytes <= 2:
            rows = 4 if (_is_a5() or block <= 2048) else 2
        else:
            rows = 4 if block <= 1024 else 2
        g = max(1, min(cores, triton.cdiv(n_rows, rows)))
    elif elem_bytes <= 2 and n_cols <= 6144 and _split2_pow2(n_cols) is not None:
        g = max(1, min(cores, triton.cdiv(n_rows, 2)))
    else:
        g = max(1, min(cores, n_rows))
    return (dev_idx, dtype, n_cols, g, n_rows == 1)


def _bwd_plan_mode_grid(n_rows: int, n_cols: int, elem_bytes: int, cores: int):
    if (
        elem_bytes <= 2
        and not _is_a5()
        and cores >= 16
        and n_rows >= 256
        and n_rows * n_cols <= _FUSED_1K_MAX_ELEMS
        and (n_cols <= 2048 or n_cols == 4096 or (2048 < n_cols < 4096 and _split2_pow2(n_cols) is not None))
    ):
        return 1, cores

    if n_cols <= 2048:
        block = max(16, triton.next_power_of_2(n_cols))
        masked = block != n_cols
        if elem_bytes <= 2:
            rows = 2 if (masked and block >= 2048) else min(4, max(2, 8192 // block))
        else:
            rows = min(4, max(2, 4096 // block))
        return 2, max(1, min(cores, triton.cdiv(n_rows, rows)))

    if elem_bytes <= 2 and n_cols < 4096:
        if _split2_pow2(n_cols) is not None:
            return 2, max(1, min(cores, n_rows))
        if _split2_pow2(n_cols - 2048) is not None:
            if _is_a5():
                return 2, max(1, min(cores, n_rows))
            return 2, max(1, min(cores, triton.cdiv(n_rows, 2)))
        if _is_a5():
            return 3, max(1, min(cores, n_rows))
        return 2, max(1, min(cores, triton.cdiv(n_rows, 2)))

    if elem_bytes <= 2 and n_cols <= 6144 and (n_cols == 4096 or _split2_pow2(n_cols) is not None):
        return 2, max(1, min(cores, n_rows))

    if elem_bytes <= 2 and n_cols <= 8192 and _split3_pow2(n_cols) is not None:
        return 2, max(1, min(cores, n_rows))

    return 3, max(1, min(cores, n_rows))


def _bwd_key_prefix(dev_idx: int, dtype, n_rows: int, n_cols: int, elem_bytes: int, cores: int):
    mode, g = _bwd_plan_mode_grid(n_rows, n_cols, elem_bytes, cores)
    if mode == 3:
        return (3, dev_idx, dtype, n_rows, n_cols, g)
    return (mode, dev_idx, dtype, n_cols, g, n_rows == 1)


def _select_fwd_launch(Y, X2, W, B, Mean, RSTD, n_rows: int, n_cols: int, eps: float):
    cores = _get_cores()
    elem_bytes = X2.element_size()

    if elem_bytes <= 2 and 2048 < n_cols < 4096 and (n_cols & 15) == 0:
        rows = 4
        g = max(1, min(cores, triton.cdiv(n_rows, rows)))
        if _is_a5():
            ck = _ln_fwd_overlap_2c_2d[(g,)](
                Y,
                X2,
                W,
                B,
                Mean,
                RSTD,
                n_rows,
                n_cols,
                eps,
                C=2048,
                ROWS=rows,
                multibuffer=False,
            )
        else:
            ck = _ln_fwd_overlap_2c_2d[(g,)](
                Y,
                X2,
                W,
                B,
                Mean,
                RSTD,
                n_rows,
                n_cols,
                eps,
                C=2048,
                ROWS=rows,
            )
        return g, ck

    if n_cols <= 4096:
        block = max(64, triton.next_power_of_2(n_cols))
        masked = block != n_cols
        is_a5 = _is_a5()
        if elem_bytes <= 2:
            rows = 4 if (is_a5 or block <= 2048) else 2
        else:
            rows = 4 if block <= 1024 else 2
        g = max(1, min(cores, triton.cdiv(n_rows, rows)))
        if is_a5 and elem_bytes <= 2 and block == 4096:
            ck = _layer_norm_forward_fused_2d[(g,)](
                Y,
                X2,
                W,
                B,
                Mean,
                RSTD,
                n_rows,
                n_cols,
                eps,
                BLOCK=block,
                ROWS=rows,
                MASKED=masked,
                multibuffer=False,
            )
        else:
            ck = _layer_norm_forward_fused_2d[(g,)](
                Y,
                X2,
                W,
                B,
                Mean,
                RSTD,
                n_rows,
                n_cols,
                eps,
                BLOCK=block,
                ROWS=rows,
                MASKED=masked,
            )
        return g, ck

    if elem_bytes <= 2 and n_cols <= 6144:
        sp2 = _split2_pow2(n_cols)
        if sp2 is not None:
            c0, c1 = sp2
            rows = 2
            g = max(1, min(cores, triton.cdiv(n_rows, rows)))
            ck = _ln_fwd_2chunk_2d[(g,)](
                Y,
                X2,
                W,
                B,
                Mean,
                RSTD,
                n_rows,
                n_cols,
                eps,
                C0=c0,
                C1=c1,
                ROWS=rows,
            )
            return g, ck

    if _is_a5() and elem_bytes <= 2 and 6144 < n_cols < 8192 and (n_cols & 15) == 0:
        g = max(1, min(cores, n_rows))
        ck = _ln_fwd_overlap_2c_2d[(g,)](
            Y,
            X2,
            W,
            B,
            Mean,
            RSTD,
            n_rows,
            n_cols,
            eps,
            C=4096,
            ROWS=1,
        )
        return g, ck

    if _is_a5() and elem_bytes <= 2 and n_cols == 8192:
        g = max(1, min(cores, n_rows))
        ck = _ln_fwd_2chunk_2d[(g,)](
            Y,
            X2,
            W,
            B,
            Mean,
            RSTD,
            n_rows,
            n_cols,
            eps,
            C0=4096,
            C1=4096,
            ROWS=1,
        )
        return g, ck

    if elem_bytes <= 2 and n_cols <= 8192:
        block = 8192
        masked = block != n_cols
        g = max(1, min(cores, n_rows))
        ck = _layer_norm_forward_row[(g,)](
            Y,
            X2,
            W,
            B,
            Mean,
            RSTD,
            n_rows,
            n_cols,
            eps,
            BLOCK=block,
            MASKED=masked,
        )
        return g, ck

    g = max(1, min(cores, n_rows))
    ck = _layer_norm_forward_tiled[(g,)](
        Y,
        X2,
        W,
        B,
        Mean,
        RSTD,
        n_rows,
        n_cols,
        eps,
        BLOCK=2048,
    )
    return g, ck


def _select_bwd_launch(
    X2,
    W,
    Mean,
    RSTD,
    DX,
    DW,
    DB,
    dY2,
    n_rows: int,
    n_cols: int,
    dev_idx: int,
    stream_int: int,
):
    cores = _get_cores()
    elem_bytes = X2.element_size()

    if elem_bytes <= 2 and not _is_a5() and cores >= 16 and n_rows >= 256 and n_rows * n_cols <= _FUSED_1K_MAX_ELEMS:
        n_dx = max(1, (cores * 2) // 3)
        if n_cols <= 2048:
            block = max(16, triton.next_power_of_2(n_cols))
            masked = block != n_cols
            rows = 2 if (masked and block >= 2048) else min(4, max(2, 8192 // block))
            col_blk = 128 if n_cols >= 512 else 64
            r_blk = 64 if col_blk <= 128 else 32
            ck1 = _ln_bwd_fused_2d_1k[(cores,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                DW,
                DB,
                dY2,
                n_rows,
                n_cols,
                BLOCK=block,
                ROWS=rows,
                MASKED=masked,
                N_DX=n_dx,
                COL_BLK=col_blk,
                R_BLK=r_blk,
                CMASK=(n_cols % col_blk != 0),
            )
            return True, cores, ck1, None, None, None, None
        if n_cols == 4096:
            ck1 = _ln_bwd_fused_2d_1k[(cores,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                DW,
                DB,
                dY2,
                n_rows,
                n_cols,
                BLOCK=4096,
                ROWS=2,
                MASKED=False,
                N_DX=n_dx,
                COL_BLK=256,
                R_BLK=32,
                CMASK=False,
            )
            return True, cores, ck1, None, None, None, None
        sp2 = _split2_pow2(n_cols) if n_cols < 4096 else None
        if sp2 is not None:
            c0, c1 = sp2
            col_blk = 256
            r_blk = 32
            ck1 = _ln_bwd_fused_2chunk_1k[(cores,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                DW,
                DB,
                dY2,
                n_rows,
                n_cols,
                C0=c0,
                C1=c1,
                N_DX=n_dx,
                COL_BLK=col_blk,
                R_BLK=r_blk,
                CMASK=(n_cols % col_blk != 0),
            )
            return True, cores, ck1, None, None, None, None

    g = max(1, min(cores, n_rows))
    dwp, dbp = _get_bwd_ws(X2.device, dev_idx, stream_int, n_cols, g, cores)

    if n_cols <= 2048:
        block = max(16, triton.next_power_of_2(n_cols))
        masked = block != n_cols
        if elem_bytes <= 2:
            rows = 2 if (masked and block >= 2048) else min(4, max(2, 8192 // block))
        else:
            rows = min(4, max(2, 4096 // block))
        g = max(1, min(cores, triton.cdiv(n_rows, rows)))
        if _is_a5() and elem_bytes <= 2 and block == 2048:
            ck1 = _layer_norm_backward_rows[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                BLOCK=block,
                ROWS=rows,
                MASKED=masked,
                multibuffer=False,
            )
        else:
            ck1 = _layer_norm_backward_rows[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                BLOCK=block,
                ROWS=rows,
                MASKED=masked,
            )
        return False, g, ck1, dwp, dbp, None, None

    if elem_bytes <= 2 and n_cols < 4096:
        sp2 = _split2_pow2(n_cols)
        if sp2 is not None:
            c0, c1 = sp2
            ck1 = _ln_bwd_2chunk_norecomp[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                C0=c0,
                C1=c1,
            )
            return False, g, ck1, dwp, dbp, None, None
        sp2_tail = _split2_pow2(n_cols - 2048)
        if sp2_tail is not None:
            c1, c2 = sp2_tail
            if _is_a5():
                ck1 = _ln_bwd_3chunk_recomp[(g,)](
                    X2,
                    W,
                    Mean,
                    RSTD,
                    DX,
                    dwp,
                    dbp,
                    dY2,
                    n_rows,
                    n_cols,
                    C0=2048,
                    C1=c1,
                    C2=c2,
                )
                return False, g, ck1, dwp, dbp, None, None
            rows = 2
            g = max(1, min(cores, triton.cdiv(n_rows, rows)))
            ck1 = _ln_bwd_3chunk_recomp_2d[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                C0=2048,
                C1=c1,
                C2=c2,
                ROWS=rows,
            )
            return False, g, ck1, dwp, dbp, None, None
        if not _is_a5():
            c0 = 2048
            c1 = max(16, triton.next_power_of_2(n_cols - c0))
            rows = 2
            g = max(1, min(cores, triton.cdiv(n_rows, rows)))
            ck1 = _ln_bwd_2chunk_tm_2d[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                C0=c0,
                C1=c1,
                ROWS=rows,
            )
            return False, g, ck1, dwp, dbp, None, None

    if elem_bytes <= 2 and n_cols <= 6144:
        sp2 = (2048, 2048) if n_cols == 4096 else _split2_pow2(n_cols)
        if sp2 is not None:
            c0, c1 = sp2
            ck1 = _ln_bwd_2chunk_norecomp[(g,)](
                X2,
                W,
                Mean,
                RSTD,
                DX,
                dwp,
                dbp,
                dY2,
                n_rows,
                n_cols,
                C0=c0,
                C1=c1,
            )
            return False, g, ck1, dwp, dbp, None, None

    if elem_bytes <= 2 and n_cols <= 8192:
        sp3 = _split3_pow2(n_cols)
        if sp3 is not None:
            c0, c1, c2 = sp3
            if _is_a5() and n_cols > 7168:
                ck1 = _ln_bwd_3chunk_recomp[(g,)](
                    X2,
                    W,
                    Mean,
                    RSTD,
                    DX,
                    dwp,
                    dbp,
                    dY2,
                    n_rows,
                    n_cols,
                    C0=c0,
                    C1=c1,
                    C2=c2,
                    multibuffer=False,
                )
            else:
                ck1 = _ln_bwd_3chunk_recomp[(g,)](
                    X2,
                    W,
                    Mean,
                    RSTD,
                    DX,
                    dwp,
                    dbp,
                    dY2,
                    n_rows,
                    n_cols,
                    C0=c0,
                    C1=c1,
                    C2=c2,
                )
            return False, g, ck1, dwp, dbp, None, None

    c1_ws, c2_ws = _get_c12_ws(X2.device, dev_idx, stream_int, n_rows)
    ck1 = _layer_norm_backward_tiled[(g,)](
        X2,
        W,
        Mean,
        RSTD,
        DX,
        dwp,
        dbp,
        dY2,
        c1_ws,
        c2_ws,
        n_rows,
        n_cols,
        BLOCK=2048,
    )
    return False, g, ck1, dwp, dbp, c1_ws, c2_ws


# ------------------------------------------------------------------ Public API
def layer_norm_forward(X, W, B, eps):
    if not X.is_contiguous():
        X = X.contiguous()
    if not W.is_contiguous():
        W = W.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()

    shape = X.shape
    n_cols = shape[-1]
    if n_cols != W.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: input feature size (X.shape[1]={n_cols}) "
            f"must match weight size (W.shape[0]={W.shape[0]})"
        )
    n_rows = X.numel() // n_cols
    X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
    Y = X.new_empty(shape)
    Mean = torch.empty(n_rows, dtype=torch.float32, device=X.device)
    RSTD = torch.empty(n_rows, dtype=torch.float32, device=X.device)

    _select_fwd_launch(Y, X2, W, B, Mean, RSTD, n_rows, n_cols, eps)
    return Y, X2, Mean, RSTD


def layer_norm_backward(dY, X, W, B, Mean, RSTD):
    if not dY.is_contiguous():
        dY = dY.contiguous()
    if not X.is_contiguous():
        X = X.contiguous()
    if not W.is_contiguous():
        W = W.contiguous()

    shape = dY.shape
    n_cols = shape[-1]
    n_rows = dY.numel() // n_cols
    dY2 = dY if dY.dim() == 2 else dY.reshape(n_rows, n_cols)
    X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
    DX = X.new_empty(shape)
    DW = W.new_empty((n_cols,))
    DB = W.new_empty((n_cols,))

    dev_idx = X.device.index or 0
    stream_int = _raw_stream(dev_idx)
    is_fused_1k, g, _, dwp, dbp, _, _ = _select_bwd_launch(
        X2, W, Mean, RSTD, DX, DW, DB, dY2, n_rows, n_cols, dev_idx, stream_int
    )
    if not is_fused_1k:
        _launch_reduce_dw_db(dwp, dbp, DW, DB, n_cols, g)
    return DX, DW, DB


class LigerLayerNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, B, eps):
        if not X.is_contiguous():
            X = X.contiguous()
        if not W.is_contiguous():
            W = W.contiguous()
        if not B.is_contiguous():
            B = B.contiguous()

        shape = X.shape
        n_cols = shape[-1]
        if n_cols != W.shape[0]:
            raise ValueError(
                f"Incompatible dimensions: input feature size (X.shape[1]={n_cols}) "
                f"must match weight size (W.shape[0]={W.shape[0]})"
            )
        dev_idx = X.device.index or 0
        dtype = X.dtype
        stream_int = (
            _GET_RAW_STREAM(dev_idx) if _GET_RAW_STREAM is not None else torch.npu.current_stream(dev_idx).npu_stream
        )

        l1 = _FWD_SHAPE_CACHE.get((dev_idx, dtype, shape)) if _DIRECT_LAUNCH_OK else None
        if l1 is not None:
            g, run, fn, pm, n_rows, n_cols, mr_stride, bkey_prefix = l1
            Y = _empty_like(X)
            mr = torch.empty(mr_stride * 2, dtype=torch.float32, device=X.device)
            mp = mr.data_ptr()
            rp = mp + (mr_stride << 2)
            yp, xp, wp, bp = Y.data_ptr(), X.data_ptr(), W.data_ptr(), B.data_ptr()
            if ((yp | xp | wp | bp) & 15) == 0:
                try:
                    run(
                        g,
                        1,
                        1,
                        stream_int,
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        yp,
                        xp,
                        wp,
                        bp,
                        mp,
                        rp,
                        n_rows,
                        n_cols,
                        eps,
                    )
                    bkey = (bkey_prefix, stream_int)
                    ctx.save_for_backward(X, W)
                    ctx._state = (mr, mp, rp, dev_idx, n_rows, n_cols, mr_stride, bkey)
                    ctx._bwd = _BWD_CACHE.get(bkey)
                    return Y
                except TypeError:
                    _disable_direct_launch()

        n_rows = X.numel() // n_cols
        elem_bytes = X.element_size()
        cores = _get_cores()
        mr_stride = (n_rows + 3) & ~3
        Y = _empty_like(X)
        mr = torch.empty(mr_stride * 2, dtype=torch.float32, device=X.device)
        mp = mr.data_ptr()
        rp = mp + (mr_stride << 2)

        fkey = _fwd_cache_key(dev_idx, dtype, n_rows, n_cols, elem_bytes, cores)
        bkey_prefix = _bwd_key_prefix(dev_idx, dtype, n_rows, n_cols, elem_bytes, cores)
        bkey = (bkey_prefix, stream_int)

        entry = _FWD_CACHE.get(fkey) if _DIRECT_LAUNCH_OK else None
        if entry is not None:
            yp, xp, wp, bp = Y.data_ptr(), X.data_ptr(), W.data_ptr(), B.data_ptr()
            if ((yp | xp | wp | bp) & 15) == 0:
                g, run, fn, pm = entry
                try:
                    run(
                        g,
                        1,
                        1,
                        stream_int,
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        yp,
                        xp,
                        wp,
                        bp,
                        mp,
                        rp,
                        n_rows,
                        n_cols,
                        eps,
                    )
                    _FWD_SHAPE_CACHE[(dev_idx, dtype, shape)] = (g, run, fn, pm, n_rows, n_cols, mr_stride, bkey_prefix)
                except TypeError:
                    _disable_direct_launch()
                    X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
                    _select_fwd_launch(
                        Y, X2, W, B, mr[:n_rows], mr[mr_stride : mr_stride + n_rows], n_rows, n_cols, eps
                    )
            else:
                X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
                _select_fwd_launch(Y, X2, W, B, mr[:n_rows], mr[mr_stride : mr_stride + n_rows], n_rows, n_cols, eps)
        else:
            X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
            Mean = mr[:n_rows]
            RSTD = mr[mr_stride : mr_stride + n_rows]
            g, ck = _select_fwd_launch(Y, X2, W, B, Mean, RSTD, n_rows, n_cols, eps)
            if _can_direct(ck, (Y, X, W, B, Mean, RSTD)):
                run_fn, pm = _get_launcher_and_pm(ck)
                _FWD_CACHE[fkey] = (g, run_fn, ck.function, pm)
                _FWD_SHAPE_CACHE[(dev_idx, dtype, shape)] = (
                    g,
                    run_fn,
                    ck.function,
                    pm,
                    n_rows,
                    n_cols,
                    mr_stride,
                    bkey_prefix,
                )

        ctx.save_for_backward(X, W)
        ctx._state = (mr, mp, rp, dev_idx, n_rows, n_cols, mr_stride, bkey)
        ctx._bwd = _BWD_CACHE.get(bkey) if _DIRECT_LAUNCH_OK else None
        return Y

    @staticmethod
    def backward(ctx, dY):
        entry = ctx._bwd if _DIRECT_LAUNCH_OK else None
        X, W = ctx.saved_tensors
        mr, mp, rp, dev_idx, n_rows, n_cols, mr_stride, bkey = ctx._state
        if entry is not None and dY.is_contiguous():
            st0 = entry[2]
            get_raw = _GET_RAW_STREAM
            cur_stream = get_raw(dev_idx) if get_raw is not None else torch.npu.current_stream(dev_idx).npu_stream
            if cur_stream == st0:
                DX = _empty_like(X)
                DW = _empty_like(W)
                DB = _empty_like(W)
                xp, wp, dxp, dyp, dwo, dbo = (
                    X.data_ptr(),
                    W.data_ptr(),
                    DX.data_ptr(),
                    dY.data_ptr(),
                    DW.data_ptr(),
                    DB.data_ptr(),
                )
                if ((xp | wp | dxp | dyp | dwo | dbo) & 15) == 0:
                    mode = entry[0]
                    try:
                        if mode == 1:
                            _, _, _, g, r1, fn1, pm1 = entry
                            r1(
                                g,
                                1,
                                1,
                                st0,
                                fn1,
                                pm1,
                                None,
                                None,
                                None,
                                xp,
                                wp,
                                mp,
                                rp,
                                dxp,
                                dwo,
                                dbo,
                                dyp,
                                n_rows,
                                n_cols,
                            )
                        elif mode == 2:
                            _, _, _, g, nblk, r1, fn1, pm1, r2, fn2, pm2, dwp_p, dbp_p = entry
                            r1(
                                g,
                                1,
                                1,
                                st0,
                                fn1,
                                pm1,
                                None,
                                None,
                                None,
                                xp,
                                wp,
                                mp,
                                rp,
                                dxp,
                                dwp_p,
                                dbp_p,
                                dyp,
                                n_rows,
                                n_cols,
                            )
                            r2(
                                nblk,
                                1,
                                1,
                                st0,
                                fn2,
                                pm2,
                                None,
                                None,
                                None,
                                dwp_p,
                                dbp_p,
                                dwo,
                                dbo,
                                n_cols,
                            )
                        else:
                            _, _, _, g, nblk, r1, fn1, pm1, r2, fn2, pm2, dwp_p, dbp_p, c1_p, c2_p = entry
                            r1(
                                g,
                                1,
                                1,
                                st0,
                                fn1,
                                pm1,
                                None,
                                None,
                                None,
                                xp,
                                wp,
                                mp,
                                rp,
                                dxp,
                                dwp_p,
                                dbp_p,
                                dyp,
                                c1_p,
                                c2_p,
                                n_rows,
                                n_cols,
                            )
                            r2(
                                nblk,
                                1,
                                1,
                                st0,
                                fn2,
                                pm2,
                                None,
                                None,
                                None,
                                dwp_p,
                                dbp_p,
                                dwo,
                                dbo,
                                n_cols,
                            )
                        return DX, DW, DB, None
                    except TypeError:
                        _disable_direct_launch()

        if not dY.is_contiguous():
            dY = dY.contiguous()
        if not W.is_contiguous():
            W = W.contiguous()
        stream_int = _raw_stream(dev_idx)
        Mean = mr[:n_rows]
        RSTD = mr[mr_stride : mr_stride + n_rows]
        dY2 = dY if dY.dim() == 2 else dY.reshape(n_rows, n_cols)
        X2 = X if X.dim() == 2 else X.reshape(n_rows, n_cols)
        DX = _empty_like(X)
        DW = _empty_like(W)
        DB = _empty_like(W)

        is_fused_1k, g, ck1, dwp, dbp, c1_ws, c2_ws = _select_bwd_launch(
            X2, W, Mean, RSTD, DX, DW, DB, dY2, n_rows, n_cols, dev_idx, stream_int
        )
        if is_fused_1k:
            if _can_direct(ck1, (X, W, Mean, RSTD, DX, DW, DB, dY)):
                r1, pm1 = _get_launcher_and_pm(ck1)
                entry = (1, dev_idx, stream_int, g, r1, ck1.function, pm1)
                _BWD_CACHE[bkey] = entry
                ctx._bwd = entry
        else:
            nblk, ck2 = _launch_reduce_dw_db(dwp, dbp, DW, DB, n_cols, g)
            if _can_direct(ck1, (X, W, Mean, RSTD, DX, dY)) and _can_direct(ck2, (DW, DB)):
                r1, pm1 = _get_launcher_and_pm(ck1)
                r2, pm2 = _get_launcher_and_pm(ck2)
                if c1_ws is None:
                    entry = (
                        2,
                        dev_idx,
                        stream_int,
                        g,
                        nblk,
                        r1,
                        ck1.function,
                        pm1,
                        r2,
                        ck2.function,
                        pm2,
                        dwp.data_ptr(),
                        dbp.data_ptr(),
                    )
                else:
                    entry = (
                        3,
                        dev_idx,
                        stream_int,
                        g,
                        nblk,
                        r1,
                        ck1.function,
                        pm1,
                        r2,
                        ck2.function,
                        pm2,
                        dwp.data_ptr(),
                        dbp.data_ptr(),
                        c1_ws.data_ptr(),
                        c2_ws.data_ptr(),
                    )
                _BWD_CACHE[bkey] = entry
                ctx._bwd = entry
        return DX, DW, DB, None
