import math

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import device_context


def _validate_na_params(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, kernel_size: int, dilation: int):
    if query.ndim != 4:
        raise ValueError(f"Expected 4D query tensor [B, H, L, D], got {query.ndim}D")
    if key.shape != query.shape or value.shape != query.shape:
        raise ValueError(
            f"query, key, and value must have identical shapes, got {query.shape}, {key.shape}, {value.shape}"
        )
    if kernel_size <= 0:
        raise ValueError(f"kernel_size ({kernel_size}) must be positive")
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size ({kernel_size}) must be odd")
    if dilation < 1:
        raise ValueError(f"dilation ({dilation}) must be positive")


def _select_na_block_sizes(head_dim: int, radius: int):
    """Select (BLOCK_M, BLOCK_N, BLOCK_D, num_warps) fitting SMEM while maximizing occupancy.

    When ``2 * radius <= 32`` (which covers kernel sizes up to 33 at dilation=1,
    17 at dilation=2, and 9 at dilation=4), ``BLOCK_M=32, BLOCK_N=64`` fits every
    query block's entire neighborhood in a single key tile with high SM occupancy.
    """
    block_d = max(16, min(128, triton.next_power_of_2(head_dim)))
    if 2 * radius <= 32:
        block_m, block_n = 32, 64
        num_warps = 4
    elif 2 * radius <= 96:
        block_m, block_n = 32, 128
        num_warps = 4 if block_d <= 64 else 8
    else:
        block_m, block_n = 32, 64
        num_warps = 4
    return block_m, block_n, block_d, num_warps


# =============================================================================
# Forward Kernels
# =============================================================================


@triton.jit
def _fused_na_fwd_single_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    LSE_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    o_b_stride,
    o_h_stride,
    o_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Single-tile fused neighborhood attention forward (D <= BLOCK_D, BLOCK_M + 2*radius <= BLOCK_N).

    Because ``BLOCK_N >= BLOCK_M + 2 * radius``, centering a single ``BLOCK_N``-wide
    key tile around the ``BLOCK_M`` query tile is guaranteed to contain every valid
    neighbor for every query in the tile. This executes QK^T, analytical neighborhood
    masking, softmax, LSE, and PV in registers with zero loops and zero O(L^2) memory.
    """
    tile_m = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    m_start = tile_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < L
    d_mask = offs_d < D

    half_pad = (BLOCK_N - BLOCK_M) // 2
    max_k_start = tl.maximum(0, L - BLOCK_N)
    k_start = tl.minimum(tl.maximum(0, m_start - half_pad), max_k_start)
    offs_n = k_start + offs_n_base
    n_mask = offs_n < L

    m64 = offs_m.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    d64 = offs_d.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    o_base = Out_ptr + b * tl.cast(o_b_stride, tl.int64) + h * tl.cast(o_h_stride, tl.int64)

    q = tl.load(
        q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    k = tl.load(
        k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    v = tl.load(
        v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    scale_f32 = tl.cast(scale, tl.float32)
    if IS_FP32:
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_f32
    else:
        qk = tl.dot(q, tl.trans(k)) * scale_f32

    abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
    if DILATION_IS_ONE:
        valid = (abs_rel <= radius) & n_mask[None, :]
    else:
        valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & n_mask[None, :]

    qk = tl.where(valid, qk, -float("inf"))
    m_i = tl.max(qk, axis=1)
    safe_m = tl.where(m_mask, m_i, 0.0)
    p = tl.exp(qk - safe_m[:, None])
    l_i = tl.sum(p, axis=1)
    safe_l = tl.where(m_mask, l_i, 1.0)
    p = p / safe_l[:, None]
    lse = safe_m + tl.log(safe_l)

    p_cast = p.to(v.dtype)
    if IS_FP32:
        acc = tl.dot(p_cast, v, input_precision="ieee")
    else:
        acc = tl.dot(p_cast, v)

    tl.store(
        o_base + m64[:, None] * tl.cast(o_s_stride, tl.int64) + d64[None, :],
        acc.to(Out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & d_mask[None, :],
    )
    tl.store(LSE_ptr + bh.to(tl.int64) * l_val + m64, lse, mask=m_mask)


@triton.jit
def _fused_na_fwd_multi_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    LSE_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    o_b_stride,
    o_h_stride,
    o_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """General online-softmax tiled neighborhood attention forward for arbitrary window spans and head_dim."""
    tile_m = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    m_start = tile_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)
    m_mask = offs_m < L
    m64 = offs_m.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    o_base = Out_ptr + b * tl.cast(o_b_stride, tl.int64) + h * tl.cast(o_h_stride, tl.int64)

    scale_f32 = tl.cast(scale, tl.float32)
    k_lo = tl.maximum(0, m_start - radius)
    k_hi = tl.minimum(L, m_start + BLOCK_M + radius)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    # Pass 1: online log-sum-exp over the local neighborhood [k_lo, k_hi)
    for k_start in range(k_lo, k_hi, BLOCK_N):
        offs_n = k_start + offs_n_base
        n_mask = offs_n < L
        abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
        if DILATION_IS_ONE:
            valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
        else:
            valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + offs_d_base
            d_mask = offs_d < D
            d64 = offs_d.to(tl.int64)
            q = tl.load(
                q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            k = tl.load(
                k_base + offs_n.to(tl.int64)[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                qk += tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                qk += tl.dot(q, tl.trans(k))

        qk = tl.where(valid, qk * scale_f32, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        safe_m_ij = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_ij))
        p = tl.where(valid, tl.exp(qk - safe_m_ij[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    safe_m = tl.where(m_mask, m_i, 0.0)
    safe_l = tl.where(m_mask, l_i, 1.0)
    lse = safe_m + tl.log(safe_l)
    tl.store(LSE_ptr + bh.to(tl.int64) * l_val + m64, lse, mask=m_mask)

    # Pass 2: accumulate O = P @ V over [k_lo, k_hi) and head_dim tiles
    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + offs_d_base
        d_mask = offs_d < D
        d64 = offs_d.to(tl.int64)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + offs_n_base
            n_mask = offs_n < L
            abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
            if DILATION_IS_ONE:
                valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
            else:
                valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

            qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for kd_start in range(0, D, BLOCK_D):
                kd_offs = kd_start + offs_d_base
                kd_mask = kd_offs < D
                kd64 = kd_offs.to(tl.int64)
                q = tl.load(
                    q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + kd64[None, :],
                    mask=m_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                k = tl.load(
                    k_base + offs_n.to(tl.int64)[:, None] * tl.cast(k_s_stride, tl.int64) + kd64[None, :],
                    mask=n_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    qk += tl.dot(q, tl.trans(k), input_precision="ieee")
                else:
                    qk += tl.dot(q, tl.trans(k))

            p = tl.where(valid, tl.exp(qk * scale_f32 - safe_m[:, None]), 0.0)
            v = tl.load(
                v_base + offs_n.to(tl.int64)[:, None] * tl.cast(v_s_stride, tl.int64) + d64[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            p_cast = p.to(v.dtype)
            if IS_FP32:
                acc += tl.dot(p_cast, v, input_precision="ieee")
            else:
                acc += tl.dot(p_cast, v)

        acc = acc / safe_l[:, None]
        tl.store(
            o_base + m64[:, None] * tl.cast(o_s_stride, tl.int64) + d64[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & d_mask[None, :],
        )


# =============================================================================
# Backward Kernels
# =============================================================================


@triton.jit
def _fused_na_bwd_dq_single_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    dO_ptr,
    LSE_ptr,
    Delta_ptr,
    dQ_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    o_b_stride,
    o_h_stride,
    o_s_stride,
    do_b_stride,
    do_h_stride,
    do_s_stride,
    dq_b_stride,
    dq_h_stride,
    dq_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Single-tile deterministic backward computing Delta = rowsum(O * dO) and dQ in one launch."""
    tile_m = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    m_start = tile_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < L
    d_mask = offs_d < D
    m64 = offs_m.to(tl.int64)
    d64 = offs_d.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    o_base = O_ptr + b * tl.cast(o_b_stride, tl.int64) + h * tl.cast(o_h_stride, tl.int64)
    do_base = dO_ptr + b * tl.cast(do_b_stride, tl.int64) + h * tl.cast(do_h_stride, tl.int64)
    dq_base = dQ_ptr + b * tl.cast(dq_b_stride, tl.int64) + h * tl.cast(dq_h_stride, tl.int64)

    q = tl.load(
        q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    o = tl.load(
        o_base + m64[:, None] * tl.cast(o_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    do = tl.load(
        do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    lse = tl.load(LSE_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)

    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
    tl.store(Delta_ptr + bh.to(tl.int64) * l_val + m64, delta, mask=m_mask)

    half_pad = (BLOCK_N - BLOCK_M) // 2
    max_k_start = tl.maximum(0, L - BLOCK_N)
    k_start = tl.minimum(tl.maximum(0, m_start - half_pad), max_k_start)
    offs_n = k_start + offs_n_base
    n_mask = offs_n < L
    n64 = offs_n.to(tl.int64)

    k = tl.load(
        k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    v = tl.load(
        v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    scale_f32 = tl.cast(scale, tl.float32)
    if IS_FP32:
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_f32
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    else:
        qk = tl.dot(q, tl.trans(k)) * scale_f32
        dp = tl.dot(do, tl.trans(v))

    abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
    if DILATION_IS_ONE:
        valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
    else:
        valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
    ds = p * (dp - delta[:, None]) * scale_f32
    ds_cast = ds.to(k.dtype)
    if IS_FP32:
        dq = tl.dot(ds_cast, k, input_precision="ieee")
    else:
        dq = tl.dot(ds_cast, k)

    tl.store(
        dq_base + m64[:, None] * tl.cast(dq_s_stride, tl.int64) + d64[None, :],
        dq.to(dQ_ptr.dtype.element_ty),
        mask=m_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _fused_na_bwd_dkv_single_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    LSE_ptr,
    Delta_ptr,
    dK_ptr,
    dV_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    do_b_stride,
    do_h_stride,
    do_s_stride,
    dk_b_stride,
    dk_h_stride,
    dk_s_stride,
    dv_b_stride,
    dv_h_stride,
    dv_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Single-tile deterministic backward computing dK and dV with zero atomics."""
    tile_n = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    n_start = tile_n * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < L
    d_mask = offs_d < D
    n64 = offs_n.to(tl.int64)
    d64 = offs_d.to(tl.int64)

    half_pad = (BLOCK_M - BLOCK_N) // 2
    max_q_start = tl.maximum(0, L - BLOCK_M)
    q_start = tl.minimum(tl.maximum(0, n_start - half_pad), max_q_start)
    offs_m = q_start + offs_m_base
    m_mask = offs_m < L
    m64 = offs_m.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    do_base = dO_ptr + b * tl.cast(do_b_stride, tl.int64) + h * tl.cast(do_h_stride, tl.int64)
    dk_base = dK_ptr + b * tl.cast(dk_b_stride, tl.int64) + h * tl.cast(dk_h_stride, tl.int64)
    dv_base = dV_ptr + b * tl.cast(dv_b_stride, tl.int64) + h * tl.cast(dv_h_stride, tl.int64)

    q = tl.load(
        q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    do = tl.load(
        do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + d64[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    lse = tl.load(LSE_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
    delta = tl.load(Delta_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
    k = tl.load(
        k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    v = tl.load(
        v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + d64[None, :],
        mask=n_mask[:, None] & d_mask[None, :],
        other=0.0,
    )

    scale_f32 = tl.cast(scale, tl.float32)
    if IS_FP32:
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_f32
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    else:
        qk = tl.dot(q, tl.trans(k)) * scale_f32
        dp = tl.dot(do, tl.trans(v))

    abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
    if DILATION_IS_ONE:
        valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
    else:
        valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
    ds = p * (dp - delta[:, None]) * scale_f32
    p_cast = p.to(do.dtype)
    ds_cast = ds.to(q.dtype)

    if IS_FP32:
        dv = tl.dot(tl.trans(p_cast), do, input_precision="ieee")
        dk = tl.dot(tl.trans(ds_cast), q, input_precision="ieee")
    else:
        dv = tl.dot(tl.trans(p_cast), do)
        dk = tl.dot(tl.trans(ds_cast), q)

    tl.store(
        dk_base + n64[:, None] * tl.cast(dk_s_stride, tl.int64) + d64[None, :],
        dk.to(dK_ptr.dtype.element_ty),
        mask=n_mask[:, None] & d_mask[None, :],
    )
    tl.store(
        dv_base + n64[:, None] * tl.cast(dv_s_stride, tl.int64) + d64[None, :],
        dv.to(dV_ptr.dtype.element_ty),
        mask=n_mask[:, None] & d_mask[None, :],
    )


@triton.jit
def _fused_na_bwd_dq_multi_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    LSE_ptr,
    Delta_ptr,
    dQ_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    do_b_stride,
    do_h_stride,
    do_s_stride,
    dq_b_stride,
    dq_h_stride,
    dq_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """General tiled deterministic backward computing dQ for arbitrary window spans and head_dim."""
    tile_m = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    m_start = tile_m * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_d_base = tl.arange(0, BLOCK_D)
    m_mask = offs_m < L
    m64 = offs_m.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    do_base = dO_ptr + b * tl.cast(do_b_stride, tl.int64) + h * tl.cast(do_h_stride, tl.int64)
    dq_base = dQ_ptr + b * tl.cast(dq_b_stride, tl.int64) + h * tl.cast(dq_h_stride, tl.int64)

    lse = tl.load(LSE_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
    delta = tl.load(Delta_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
    scale_f32 = tl.cast(scale, tl.float32)

    k_lo = tl.maximum(0, m_start - radius)
    k_hi = tl.minimum(L, m_start + BLOCK_M + radius)

    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + offs_d_base
        d_mask = offs_d < D
        d64 = offs_d.to(tl.int64)
        dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for k_start in range(k_lo, k_hi, BLOCK_N):
            offs_n = k_start + offs_n_base
            n_mask = offs_n < L
            n64 = offs_n.to(tl.int64)
            abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
            if DILATION_IS_ONE:
                valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
            else:
                valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

            qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for kd_start in range(0, D, BLOCK_D):
                kd_offs = kd_start + offs_d_base
                kd_mask = kd_offs < D
                kd64 = kd_offs.to(tl.int64)
                q_k = tl.load(
                    q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + kd64[None, :],
                    mask=m_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                do_k = tl.load(
                    do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + kd64[None, :],
                    mask=m_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                k_k = tl.load(
                    k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + kd64[None, :],
                    mask=n_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                v_k = tl.load(
                    v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + kd64[None, :],
                    mask=n_mask[:, None] & kd_mask[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    qk += tl.dot(q_k, tl.trans(k_k), input_precision="ieee")
                    dp += tl.dot(do_k, tl.trans(v_k), input_precision="ieee")
                else:
                    qk += tl.dot(q_k, tl.trans(k_k))
                    dp += tl.dot(do_k, tl.trans(v_k))

            p = tl.where(valid, tl.exp(qk * scale_f32 - lse[:, None]), 0.0)
            ds = p * (dp - delta[:, None]) * scale_f32
            ds_cast = ds.to(K_ptr.dtype.element_ty)
            k = tl.load(
                k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
                mask=n_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if IS_FP32:
                dq += tl.dot(ds_cast, k, input_precision="ieee")
            else:
                dq += tl.dot(ds_cast, k)

        tl.store(
            dq_base + m64[:, None] * tl.cast(dq_s_stride, tl.int64) + d64[None, :],
            dq.to(dQ_ptr.dtype.element_ty),
            mask=m_mask[:, None] & d_mask[None, :],
        )


@triton.jit
def _fused_na_bwd_dkv_multi_tile_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    dO_ptr,
    LSE_ptr,
    Delta_ptr,
    dK_ptr,
    dV_ptr,
    q_b_stride,
    q_h_stride,
    q_s_stride,
    k_b_stride,
    k_h_stride,
    k_s_stride,
    v_b_stride,
    v_h_stride,
    v_s_stride,
    do_b_stride,
    do_h_stride,
    do_s_stride,
    dk_b_stride,
    dk_h_stride,
    dk_s_stride,
    dv_b_stride,
    dv_h_stride,
    dv_s_stride,
    H,
    L,
    D,
    scale,
    radius,
    dilation,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SINGLE_D_TILE: tl.constexpr,
    DILATION_IS_ONE: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """General tiled deterministic backward computing dK and dV for arbitrary window spans and head_dim."""
    tile_n = tl.program_id(0)
    bh = tl.program_id(1)
    h_val = tl.cast(H, tl.int64)
    l_val = tl.cast(L, tl.int64)
    b = bh.to(tl.int64) // h_val
    h = bh.to(tl.int64) % h_val

    n_start = tile_n * BLOCK_N
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_m_base = tl.arange(0, BLOCK_M)
    offs_d_base = tl.arange(0, BLOCK_D)
    n_mask = offs_n < L
    n64 = offs_n.to(tl.int64)

    q_base = Q_ptr + b * tl.cast(q_b_stride, tl.int64) + h * tl.cast(q_h_stride, tl.int64)
    k_base = K_ptr + b * tl.cast(k_b_stride, tl.int64) + h * tl.cast(k_h_stride, tl.int64)
    v_base = V_ptr + b * tl.cast(v_b_stride, tl.int64) + h * tl.cast(v_h_stride, tl.int64)
    do_base = dO_ptr + b * tl.cast(do_b_stride, tl.int64) + h * tl.cast(do_h_stride, tl.int64)
    dk_base = dK_ptr + b * tl.cast(dk_b_stride, tl.int64) + h * tl.cast(dk_h_stride, tl.int64)
    dv_base = dV_ptr + b * tl.cast(dv_b_stride, tl.int64) + h * tl.cast(dv_h_stride, tl.int64)

    scale_f32 = tl.cast(scale, tl.float32)
    q_lo = tl.maximum(0, n_start - radius)
    q_hi = tl.minimum(L, n_start + BLOCK_N + radius)

    if SINGLE_D_TILE:
        d_mask = offs_d_base < D
        d64 = offs_d_base.to(tl.int64)
        k = tl.load(
            k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + d64[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + d64[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

        for q_start in range(q_lo, q_hi, BLOCK_M):
            offs_m = q_start + offs_m_base
            m_mask = offs_m < L
            m64 = offs_m.to(tl.int64)
            abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
            if DILATION_IS_ONE:
                valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
            else:
                valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

            lse = tl.load(LSE_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
            delta = tl.load(Delta_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
            q = tl.load(
                q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            do = tl.load(
                do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + d64[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            )

            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale_f32
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                qk = tl.dot(q, tl.trans(k)) * scale_f32
                dp = tl.dot(do, tl.trans(v))

            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            ds = p * (dp - delta[:, None]) * scale_f32
            p_cast = p.to(do.dtype)
            ds_cast = ds.to(q.dtype)
            if IS_FP32:
                dv += tl.dot(tl.trans(p_cast), do, input_precision="ieee")
                dk += tl.dot(tl.trans(ds_cast), q, input_precision="ieee")
            else:
                dv += tl.dot(tl.trans(p_cast), do)
                dk += tl.dot(tl.trans(ds_cast), q)

        tl.store(
            dk_base + n64[:, None] * tl.cast(dk_s_stride, tl.int64) + d64[None, :],
            dk.to(dK_ptr.dtype.element_ty),
            mask=n_mask[:, None] & d_mask[None, :],
        )
        tl.store(
            dv_base + n64[:, None] * tl.cast(dv_s_stride, tl.int64) + d64[None, :],
            dv.to(dV_ptr.dtype.element_ty),
            mask=n_mask[:, None] & d_mask[None, :],
        )
    else:
        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + offs_d_base
            d_mask = offs_d < D
            d64 = offs_d.to(tl.int64)
            dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
            dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

            for q_start in range(q_lo, q_hi, BLOCK_M):
                offs_m = q_start + offs_m_base
                m_mask = offs_m < L
                m64 = offs_m.to(tl.int64)
                abs_rel = tl.abs(offs_n[None, :] - offs_m[:, None])
                if DILATION_IS_ONE:
                    valid = (abs_rel <= radius) & m_mask[:, None] & n_mask[None, :]
                else:
                    valid = (abs_rel <= radius) & ((abs_rel % dilation) == 0) & m_mask[:, None] & n_mask[None, :]

                lse = tl.load(LSE_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)
                delta = tl.load(Delta_ptr + bh.to(tl.int64) * l_val + m64, mask=m_mask, other=0.0)

                qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                dp = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
                for kd_start in range(0, D, BLOCK_D):
                    kd_offs = kd_start + offs_d_base
                    kd_mask = kd_offs < D
                    kd64 = kd_offs.to(tl.int64)
                    q_k = tl.load(
                        q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + kd64[None, :],
                        mask=m_mask[:, None] & kd_mask[None, :],
                        other=0.0,
                    )
                    do_k = tl.load(
                        do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + kd64[None, :],
                        mask=m_mask[:, None] & kd_mask[None, :],
                        other=0.0,
                    )
                    k_k = tl.load(
                        k_base + n64[:, None] * tl.cast(k_s_stride, tl.int64) + kd64[None, :],
                        mask=n_mask[:, None] & kd_mask[None, :],
                        other=0.0,
                    )
                    v_k = tl.load(
                        v_base + n64[:, None] * tl.cast(v_s_stride, tl.int64) + kd64[None, :],
                        mask=n_mask[:, None] & kd_mask[None, :],
                        other=0.0,
                    )
                    if IS_FP32:
                        qk += tl.dot(q_k, tl.trans(k_k), input_precision="ieee")
                        dp += tl.dot(do_k, tl.trans(v_k), input_precision="ieee")
                    else:
                        qk += tl.dot(q_k, tl.trans(k_k))
                        dp += tl.dot(do_k, tl.trans(v_k))

                p = tl.where(valid, tl.exp(qk * scale_f32 - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None]) * scale_f32
                p_cast = p.to(dO_ptr.dtype.element_ty)
                ds_cast = ds.to(Q_ptr.dtype.element_ty)
                do = tl.load(
                    do_base + m64[:, None] * tl.cast(do_s_stride, tl.int64) + d64[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                q = tl.load(
                    q_base + m64[:, None] * tl.cast(q_s_stride, tl.int64) + d64[None, :],
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    dv += tl.dot(tl.trans(p_cast), do, input_precision="ieee")
                    dk += tl.dot(tl.trans(ds_cast), q, input_precision="ieee")
                else:
                    dv += tl.dot(tl.trans(p_cast), do)
                    dk += tl.dot(tl.trans(ds_cast), q)

            tl.store(
                dk_base + n64[:, None] * tl.cast(dk_s_stride, tl.int64) + d64[None, :],
                dk.to(dK_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )
            tl.store(
                dv_base + n64[:, None] * tl.cast(dv_s_stride, tl.int64) + d64[None, :],
                dv.to(dV_ptr.dtype.element_ty),
                mask=n_mask[:, None] & d_mask[None, :],
            )


# =============================================================================
# Python Entry Points & Autograd Function
# =============================================================================


def fused_neighborhood_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int = 7,
    dilation: int = 1,
    scale: float = None,
    return_lse: bool = False,
) -> tuple:
    """
    Flash-style fused neighborhood attention forward pass with O(B*H*L*D) memory
    and O(B*H*L*K*D) compute.

    Args:
        query: Query tensor of shape [batch_size, num_heads, seq_len, head_dim]
        key: Key tensor of shape [batch_size, num_heads, seq_len, head_dim]
        value: Value tensor of shape [batch_size, num_heads, seq_len, head_dim]
        kernel_size: Size of the neighborhood window (must be positive odd integer)
        dilation: Dilation factor for the neighborhood (must be >= 1)
        scale: Scaling factor for attention scores (default: 1 / sqrt(head_dim))
        return_lse: Whether to return log-sum-exp values of shape [B, H, L]

    Returns:
        Tuple of (output tensor, lse tensor or None)
    """
    _validate_na_params(query, key, value, kernel_size, dilation)
    batch_size, num_heads, seq_len, head_dim = query.shape

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if batch_size == 0 or num_heads == 0 or seq_len == 0 or head_dim == 0:
        output = torch.empty_like(query)
        lse_out = (
            torch.empty((batch_size, num_heads, seq_len), device=query.device, dtype=torch.float32)
            if return_lse
            else None
        )
        return output, lse_out

    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()

    output = torch.empty_like(query)
    lse = torch.empty((batch_size * num_heads, seq_len), device=query.device, dtype=torch.float32)

    radius = (kernel_size // 2) * dilation
    block_m, block_n, block_d, num_warps = _select_na_block_sizes(head_dim, radius)
    single_tile = (head_dim <= block_d) and ((block_m + 2 * radius) <= block_n)
    dilation_is_one = dilation == 1
    is_fp32 = query.dtype == torch.float32

    grid = (triton.cdiv(seq_len, block_m), batch_size * num_heads)
    with device_context(query.device):
        if single_tile:
            _fused_na_fwd_single_tile_kernel[grid](
                query,
                key,
                value,
                output,
                lse,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=1,
            )
        else:
            _fused_na_fwd_multi_tile_kernel[grid](
                query,
                key,
                value,
                output,
                lse,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=2,
            )

    lse_out = lse.view(batch_size, num_heads, seq_len) if return_lse else None
    return output, lse_out


def fused_neighborhood_attention_backward(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    kernel_size: int = 7,
    dilation: int = 1,
    scale: float = None,
) -> tuple:
    """
    Flash-style fused neighborhood attention backward pass with O(B*H*L*D) memory
    and zero atomic operations (bitwise deterministic).
    """
    batch_size, num_heads, seq_len, head_dim = query.shape
    if batch_size == 0 or num_heads == 0 or seq_len == 0 or head_dim == 0:
        return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    if grad_output.stride(-1) != 1:
        grad_output = grad_output.contiguous()
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    if output.stride(-1) != 1:
        output = output.contiguous()

    lse_2d = lse.reshape(batch_size * num_heads, seq_len).contiguous()
    delta = torch.empty((batch_size * num_heads, seq_len), device=query.device, dtype=torch.float32)

    grad_query = torch.empty_like(query)
    grad_key = torch.empty_like(key)
    grad_value = torch.empty_like(value)

    radius = (kernel_size // 2) * dilation
    block_m, block_n, block_d, num_warps = _select_na_block_sizes(head_dim, radius)
    single_tile = (head_dim <= block_d) and ((block_m + 2 * radius) <= block_n)
    dilation_is_one = dilation == 1
    is_fp32 = query.dtype == torch.float32

    with device_context(query.device):
        if single_tile:
            grid_dq = (triton.cdiv(seq_len, block_m), batch_size * num_heads)
            _fused_na_bwd_dq_single_tile_kernel[grid_dq](
                query,
                key,
                value,
                output,
                grad_output,
                lse_2d,
                delta,
                grad_query,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_query.stride(0),
                grad_query.stride(1),
                grad_query.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=1,
            )
            # Mirror forward's (block_m, block_n) into (BLOCK_N=block_m, BLOCK_M=block_n)
            # so BLOCK_M - BLOCK_N >= 2 * radius holds identically for centered single-tile dK/dV.
            block_n_kv = block_m
            block_m_kv = block_n
            grid_dkv = (triton.cdiv(seq_len, block_n_kv), batch_size * num_heads)
            _fused_na_bwd_dkv_single_tile_kernel[grid_dkv](
                query,
                key,
                value,
                grad_output,
                lse_2d,
                delta,
                grad_key,
                grad_value,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_key.stride(0),
                grad_key.stride(1),
                grad_key.stride(2),
                grad_value.stride(0),
                grad_value.stride(1),
                grad_value.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m_kv,
                BLOCK_N=block_n_kv,
                BLOCK_D=block_d,
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=1,
            )
        else:
            delta = (output.float() * grad_output.float()).sum(dim=-1).reshape(batch_size * num_heads, seq_len)
            grid_dq = (triton.cdiv(seq_len, block_m), batch_size * num_heads)
            _fused_na_bwd_dq_multi_tile_kernel[grid_dq](
                query,
                key,
                value,
                grad_output,
                lse_2d,
                delta,
                grad_query,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_query.stride(0),
                grad_query.stride(1),
                grad_query.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=2,
            )
            grid_dkv = (triton.cdiv(seq_len, block_n), batch_size * num_heads)
            _fused_na_bwd_dkv_multi_tile_kernel[grid_dkv](
                query,
                key,
                value,
                grad_output,
                lse_2d,
                delta,
                grad_key,
                grad_value,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_key.stride(0),
                grad_key.stride(1),
                grad_key.stride(2),
                grad_value.stride(0),
                grad_value.stride(1),
                grad_value.stride(2),
                num_heads,
                seq_len,
                head_dim,
                scale,
                radius,
                dilation,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                SINGLE_D_TILE=(head_dim <= block_d),
                DILATION_IS_ONE=dilation_is_one,
                IS_FP32=is_fp32,
                num_warps=num_warps,
                num_stages=2,
            )

    return grad_query, grad_key, grad_value


class LigerFusedNeighborhoodAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, kernel_size=7, dilation=1, scale=None):
        output, lse = fused_neighborhood_attention_forward(
            query, key, value, kernel_size, dilation, scale, return_lse=True
        )
        ctx.save_for_backward(query, key, value, output, lse)
        ctx.kernel_size = kernel_size
        ctx.dilation = dilation
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, output, lse = ctx.saved_tensors
        grad_query, grad_key, grad_value = fused_neighborhood_attention_backward(
            grad_output,
            query,
            key,
            value,
            output,
            lse,
            ctx.kernel_size,
            ctx.dilation,
            ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None
