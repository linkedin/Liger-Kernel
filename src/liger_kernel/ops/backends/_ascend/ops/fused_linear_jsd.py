import math

from typing import Optional

import torch
import triton
import triton.language as tl

from liger_kernel.ops.backends._ascend.ub_manager import compute_default_tiling_strategy
from liger_kernel.ops.utils import amp_custom_bwd
from liger_kernel.ops.utils import amp_custom_fwd
from liger_kernel.ops.utils import expm1
from liger_kernel.ops.utils import get_npu_core_count
from liger_kernel.ops.utils import log1p

MAX_FUSED_SIZE = 4096
_DEFAULT_CHUNK_BYTES = 512 * 1024 * 1024  # 512 MiB target per chunk on fallback path


def _get_dlogits_save_limit_bytes(device) -> int:
    """Cap saved d_logits tensor so the decoupled fast path stays memory-safe."""
    gib = 1024 * 1024 * 1024
    default_limit = 4 * gib
    try:
        device_index = device.index if device.index is not None else torch.npu.current_device()
        total_memory = torch.npu.get_device_properties(device_index).total_memory
    except Exception:
        return default_limit
    return max(gib, min(default_limit, total_memory // 8))


def _get_optimal_jsd_block_size(n_cols: int, exact_fp32: bool) -> int:
    """Choose UB-safe BLOCK_SIZE based on hardware UB capacity.

    The low-precision fast kernel uses a smaller live vector set (~10.5x FP32 tile),
    selecting 4096 on 248KB UB (Ascend 950) and 2048 on 192KB UB (Ascend A2/A3).
    The exact FP32 logit-gap kernel uses a wider live set (~16x FP32 tile) to fit
    safely across A2/A3/950 without UB overflow.
    """
    desired = triton.next_power_of_2(max(1, n_cols))
    mem_mult = 11.5 if exact_fp32 else 10.5
    try:
        tile_shapes = compute_default_tiling_strategy(
            safety_margin=0.90,
            dtype_size=4,
            memory_multiplier=mem_mult,
            shapes=((n_cols,),),
            tiling_dims=(0,),
        )
        if tile_shapes and len(tile_shapes) > 0 and tile_shapes[0][0] > 0:
            return min(desired, MAX_FUSED_SIZE, tile_shapes[0][0])
    except Exception:
        pass
    return min(desired, 2048)


@triton.jit
def _load_scaled_logits(
    s_row_ptr,
    t_row_ptr,
    start,
    n_cols,
    inv_temperature,
    INV_TEMP_IS_ONE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    zs = tl.load(s_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    zt = tl.load(t_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if not INV_TEMP_IS_ONE:
        zs = zs * inv_temperature
        zt = zt * inv_temperature
    zs = tl.where(mask, zs, float("-inf"))
    zt = tl.where(mask, zt, float("-inf"))
    return offsets, mask, zs, zt


@triton.jit
def _fast_fused_jsd_logits_kernel(
    s_ptr,  # student logits (n_rows, n_cols), overwritten in-place with d_logits when COMPUTE_GRAD=True
    t_ptr,  # teacher logits (n_rows, n_cols)
    s_stride,
    t_stride,
    loss_ptr,  # 1D per-row FP32 loss (n_rows,)
    label_ptr,
    n_rows,
    n_cols,
    inv_temperature,
    scale,  # 1.0 / n_non_ignore
    log_beta,
    log1m_beta,
    weight_p,  # beta
    weight_q,  # 1.0 - beta (or 1.0 for MODE == 1)
    ignore_index: tl.constexpr,
    MODE: tl.constexpr,  # 0: forward KL (beta==0), 1: reverse KL (beta==1), 2: generalized JSD
    HAS_LABEL: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    INV_TEMP_IS_ONE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """High-throughput fused logit-space JSD + gradient kernel for BF16/FP16 on Ascend NPU.

    Fuses temperature scaling, online softmax, numerically stable softplus(-|a-b|) log-mixture
    evaluation, per-row scalar loss reduction, and in-place d_logits cast/store.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    grad_scale = scale * inv_temperature

    for row_idx in range(pid, n_rows, num_progs):
        row_i64 = row_idx.to(tl.int64)
        s_row_ptr = s_ptr + row_i64 * s_stride
        t_row_ptr = t_ptr + row_i64 * t_stride

        should_skip = False
        if HAS_LABEL:
            should_skip = tl.load(label_ptr + row_idx) == ignore_index

        if should_skip:
            tl.store(loss_ptr + row_idx, 0.0)
            if COMPUTE_GRAD:
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets = start + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_cols
                    tl.store(
                        s_row_ptr + offsets,
                        tl.zeros([BLOCK_SIZE], dtype=s_ptr.dtype.element_ty),
                        mask=mask,
                    )
        else:
            # Pass 1: online softmax normalizers for student and teacher
            s_m = float("-inf")
            s_d = 0.0
            t_m = float("-inf")
            t_d = 0.0
            for start in range(0, n_cols, BLOCK_SIZE):
                offsets, mask, zs, zt = _load_scaled_logits(
                    s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                )
                s_bm = tl.max(zs, axis=0)
                s_nm = tl.maximum(s_m, s_bm)
                s_old_scale = tl.where(s_m == float("-inf"), 0.0, tl.exp(s_m - s_nm))
                s_block_exp = tl.where(s_nm == float("-inf"), 0.0, tl.exp(zs - s_nm))
                s_d = s_d * s_old_scale + tl.sum(s_block_exp, axis=0)
                s_m = s_nm

                t_bm = tl.max(zt, axis=0)
                t_nm = tl.maximum(t_m, t_bm)
                t_old_scale = tl.where(t_m == float("-inf"), 0.0, tl.exp(t_m - t_nm))
                t_block_exp = tl.where(t_nm == float("-inf"), 0.0, tl.exp(zt - t_nm))
                t_d = t_d * t_old_scale + tl.sum(t_block_exp, axis=0)
                t_m = t_nm

            s_lse = s_m + tl.log(s_d)
            t_lse = t_m + tl.log(t_d)

            # Pass 2: loss (+ direct d_logits store for MODE == 0, or mean_qh accumulation for MODE != 0)
            loss = 0.0
            mean_qh = 0.0
            for start in range(0, n_cols, BLOCK_SIZE):
                offsets = start + tl.arange(0, BLOCK_SIZE)
                mask = offsets < n_cols
                zs = tl.load(s_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                zt = tl.load(t_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                if not INV_TEMP_IS_ONE:
                    zs = zs * inv_temperature
                    zt = zt * inv_temperature
                lq = zs - s_lse
                lp = zt - t_lse

                if MODE == 0:
                    p = tl.exp(lp)
                    has_p = mask & (p > 0.0)
                    loss += tl.sum(tl.where(has_p, p * (lp - lq), 0.0), axis=0)
                    if COMPUTE_GRAD:
                        q = tl.exp(lq)
                        grad = (q - p) * grad_scale
                        tl.store(s_row_ptr + offsets, grad.to(s_ptr.dtype.element_ty), mask=mask)
                elif MODE == 1:
                    q = tl.exp(lq)
                    has_q = mask & (q > 0.0)
                    qh = tl.where(has_q, q * (lq - lp), 0.0)
                    acc = tl.sum(qh, axis=0)
                    loss += acc
                    mean_qh += acc
                else:
                    d = lp - lq
                    a = d + log_beta
                    diff = a - log1m_beta
                    sp = tl.log(1.0 + tl.exp(-tl.abs(diff)))
                    top = tl.maximum(a, log1m_beta)
                    log_m_minus_lq = top + sp
                    q = tl.exp(lq)
                    p = tl.exp(lp)
                    has_q = mask & (q > 0.0)
                    has_p = mask & (p > 0.0)
                    qh = tl.where(has_q, -weight_q * q * log_m_minus_lq, 0.0)
                    hp = tl.minimum(diff, 0.0) - log_beta - sp
                    loss += tl.sum(tl.where(has_p, weight_p * p * hp, 0.0) + qh, axis=0)
                    mean_qh += tl.sum(qh, axis=0)

            tl.store(loss_ptr + row_idx, loss * scale)

            # Pass 3 (MODE != 0 only): compute d_logits and overwrite student_logits in-place
            if COMPUTE_GRAD and MODE != 0:
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets = start + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_cols
                    zs = tl.load(s_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                    zt = tl.load(t_row_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
                    if not INV_TEMP_IS_ONE:
                        zs = zs * inv_temperature
                        zt = zt * inv_temperature
                    lq = zs - s_lse
                    lp = zt - t_lse
                    q = tl.exp(lq)
                    has_q = mask & (q > 0.0)
                    if MODE == 1:
                        grad = tl.where(has_q, q * ((lq - lp) - mean_qh) * grad_scale, 0.0)
                    else:
                        a = (lp - lq) + log_beta
                        top = tl.maximum(a, log1m_beta)
                        log_m_minus_lq = top + tl.log(1.0 + tl.exp(-tl.abs(a - log1m_beta)))
                        grad = tl.where(has_q, (-weight_q * q * log_m_minus_lq - q * mean_qh) * grad_scale, 0.0)
                    tl.store(s_row_ptr + offsets, grad.to(s_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _online_max_count_others(m, n, o, x, mask):
    bm = tl.max(x, axis=0)
    is_bm = mask & (x == bm) & (bm > float("-inf"))
    bn = tl.sum(tl.where(is_bm, 1.0, 0.0), axis=0)
    bo = tl.sum(tl.where(mask & (x < bm), tl.exp(x - bm), 0.0), axis=0)
    new_m = tl.maximum(m, bm)
    old_scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
    block_scale = tl.where(bm == float("-inf"), 0.0, tl.exp(bm - new_m))
    new_n = tl.where(m == new_m, n, 0.0) + tl.where(bm == new_m, bn, 0.0)
    new_o = tl.where(m == new_m, o, (n + o) * old_scale) + tl.where(bm == new_m, bo, (bn + bo) * block_scale)
    return new_m, new_n, new_o, bm, is_bm, bn


@triton.jit
def _logit_gap(zs, zt, s_max, t_max):
    delta = zs - zt
    delta_err = tl.where(tl.abs(zs) >= tl.abs(zt), (zs - delta) - zt, zs - (delta + zt))
    shift = s_max - t_max
    shift_err = tl.where(tl.abs(s_max) >= tl.abs(t_max), (s_max - shift) - t_max, s_max - (shift + t_max))
    gap = (delta - shift) + (delta_err - shift_err)
    is_inf = (zs == float("-inf")) | (zt == float("-inf"))
    return tl.where(is_inf, tl.where(zs == zt, 0.0, zs - zt), gap)


@triton.jit
def _log_mixture_ratio(log_ratio, log_w, log_w_other, w):
    near = -log1p(w * expm1(tl.minimum(tl.maximum(-log_ratio, -0.5), 0.5)))
    b = log_w - log_ratio
    top = tl.maximum(log_w_other, b)
    far = -top - tl.log(1.0 + tl.exp(-tl.abs(b - log_w_other)))
    return tl.where(tl.abs(log_ratio) <= 0.5, near, far)


@triton.jit
def _exact_fused_jsd_logits_kernel(
    s_ptr,
    t_ptr,
    s_stride,
    t_stride,
    loss_ptr,
    label_ptr,
    n_rows,
    n_cols,
    inv_temperature,
    scale,
    log_beta,
    log1m_beta,
    weight_p,
    weight_q,
    ignore_index: tl.constexpr,
    MODE: tl.constexpr,
    HAS_LABEL: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    INV_TEMP_IS_ONE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """High-precision logit-gap JSD kernel for FP32 inputs (preserves near-teacher & dominant-token accuracy)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    grad_scale = scale * inv_temperature

    for row_idx in range(pid, n_rows, num_progs):
        row_i64 = row_idx.to(tl.int64)
        s_row_ptr = s_ptr + row_i64 * s_stride
        t_row_ptr = t_ptr + row_i64 * t_stride

        should_skip = False
        if HAS_LABEL:
            should_skip = tl.load(label_ptr + row_idx) == ignore_index

        if should_skip:
            tl.store(loss_ptr + row_idx, 0.0)
            if COMPUTE_GRAD:
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets = start + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_cols
                    tl.store(
                        s_row_ptr + offsets,
                        tl.zeros([BLOCK_SIZE], dtype=s_ptr.dtype.element_ty),
                        mask=mask,
                    )
        else:
            s_m = float("-inf")
            s_n = 0.0
            s_o = 0.0
            t_m = float("-inf")
            t_n = 0.0
            t_o = 0.0
            t_at_s_max = 0.0
            for start in range(0, n_cols, BLOCK_SIZE):
                offsets, mask, zs, zt = _load_scaled_logits(
                    s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                )
                s_m_prev = s_m
                s_m, s_n, s_o, s_bm, is_s_bm, s_bn = _online_max_count_others(s_m, s_n, s_o, zs, mask)
                t_at_bm = tl.sum(tl.where(is_s_bm, zt, 0.0), axis=0) / tl.maximum(s_bn, 1.0)
                t_at_s_max = tl.where(s_bm > s_m_prev, t_at_bm, t_at_s_max)
                t_m, t_n, t_o, _, _, _ = _online_max_count_others(t_m, t_n, t_o, zt, mask)

            s_log_z = tl.where(s_n == 1.0, log1p(s_o), tl.log(s_n + s_o))
            t_log_z = tl.where(t_n == 1.0, log1p(t_o), tl.log(t_n + t_o))
            log_z_ratio = s_log_z - t_log_z

            anchor = _logit_gap(s_m, t_at_s_max, s_m, t_m) - log_z_ratio
            if MODE == 2:
                anchor = _log_mixture_ratio(anchor, log_beta, log1m_beta, weight_p)

            mean_gap = 0.0
            gap_max = float("-inf")
            gap_min = float("inf")
            loss = 0.0
            centered_mean = 0.0
            u_sum = 0.0
            for start in range(0, n_cols, BLOCK_SIZE):
                offsets, mask, zs, zt = _load_scaled_logits(
                    s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                )
                p = tl.exp((zt - t_m) - t_log_z)
                gap = _logit_gap(zs, zt, s_m, t_m)
                has_p = mask & (p > 0.0)
                mean_gap += tl.sum(tl.where(has_p, p * gap, 0.0), axis=0)
                gap_max = tl.maximum(gap_max, tl.max(tl.where(has_p, gap, float("-inf")), axis=0))
                gap_min = tl.minimum(gap_min, tl.min(tl.where(has_p, gap, float("inf")), axis=0))

                log_q_p = gap - log_z_ratio
                q = tl.exp((zs - s_m) - s_log_z)
                if MODE == 0:
                    if COMPUTE_GRAD:
                        u = tl.where(tl.abs(log_q_p) < 1.0, p * expm1(log_q_p), q - p)
                        u_sum += tl.sum(tl.where(mask, u, 0.0), axis=0)
                else:
                    has_q = mask & (q > 0.0)
                    if MODE == 1:
                        h = log_q_p
                        loss += tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
                    else:
                        h = _log_mixture_ratio(log_q_p, log_beta, log1m_beta, weight_p)
                        log_p_m = _log_mixture_ratio(-log_q_p, log1m_beta, log_beta, weight_q)
                        loss += weight_q * tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
                        loss += weight_p * tl.sum(tl.where(has_p, p * log_p_m, 0.0), axis=0)
                    centered_mean += tl.sum(tl.where(has_q, q * (h - anchor), 0.0), axis=0)

            if MODE == 0:
                loss = log_z_ratio - mean_gap

            if (gap_max - mean_gap <= 0.5) & (mean_gap - gap_min <= 0.5):
                excess = 0.0
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets, mask, zs, zt = _load_scaled_logits(
                        s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                    )
                    p = tl.exp((zt - t_m) - t_log_z)
                    d = tl.minimum(_logit_gap(zs, zt, s_m, t_m) - mean_gap, 0.5)
                    excess += tl.sum(tl.where(mask & (p > 0.0), p * expm1(d), 0.0), axis=0)
                fkl_loss = log1p(excess)
                log_z_ratio = mean_gap + fkl_loss

                anchor = _logit_gap(s_m, t_at_s_max, s_m, t_m) - log_z_ratio
                if MODE == 2:
                    anchor = _log_mixture_ratio(anchor, log_beta, log1m_beta, weight_p)

                if MODE == 0:
                    loss = fkl_loss
                    if COMPUTE_GRAD:
                        u_sum = 0.0
                        for start in range(0, n_cols, BLOCK_SIZE):
                            offsets, mask, zs, zt = _load_scaled_logits(
                                s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                            )
                            p = tl.exp((zt - t_m) - t_log_z)
                            q = tl.exp((zs - s_m) - s_log_z)
                            log_q_p = _logit_gap(zs, zt, s_m, t_m) - log_z_ratio
                            u = tl.where(tl.abs(log_q_p) < 1.0, p * expm1(log_q_p), q - p)
                            u_sum += tl.sum(tl.where(mask, u, 0.0), axis=0)
                else:
                    loss = 0.0
                    centered_mean = 0.0
                    for start in range(0, n_cols, BLOCK_SIZE):
                        offsets, mask, zs, zt = _load_scaled_logits(
                            s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                        )
                        q = tl.exp((zs - s_m) - s_log_z)
                        log_q_p = _logit_gap(zs, zt, s_m, t_m) - log_z_ratio
                        has_q = mask & (q > 0.0)
                        if MODE == 1:
                            h = log_q_p
                            loss += tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
                        else:
                            p = tl.exp((zt - t_m) - t_log_z)
                            h = _log_mixture_ratio(log_q_p, log_beta, log1m_beta, weight_p)
                            log_p_m = _log_mixture_ratio(-log_q_p, log1m_beta, log_beta, weight_q)
                            loss += weight_q * tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
                            loss += weight_p * tl.sum(tl.where(mask & (p > 0.0), p * log_p_m, 0.0), axis=0)
                        centered_mean += tl.sum(tl.where(has_q, q * (h - anchor), 0.0), axis=0)

            tl.store(loss_ptr + row_idx, loss * scale)

            if COMPUTE_GRAD:
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets, mask, zs, zt = _load_scaled_logits(
                        s_row_ptr, t_row_ptr, start, n_cols, inv_temperature, INV_TEMP_IS_ONE, BLOCK_SIZE
                    )
                    q = tl.exp((zs - s_m) - s_log_z)
                    log_q_p = _logit_gap(zs, zt, s_m, t_m) - log_z_ratio
                    if MODE == 0:
                        p = tl.exp((zt - t_m) - t_log_z)
                        u = tl.where(tl.abs(log_q_p) < 1.0, p * expm1(log_q_p), q - p)
                        grad = (u - (u + p) * u_sum) * grad_scale
                    else:
                        h = log_q_p if MODE == 1 else _log_mixture_ratio(log_q_p, log_beta, log1m_beta, weight_p)
                        grad = tl.where(mask & (q > 0.0), weight_q * q * ((h - anchor) - centered_mean), 0.0)
                        grad = grad * grad_scale
                    tl.store(s_row_ptr + offsets, grad.to(s_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _element_mul_kernel(
    X_ptr,
    X_row_stride,
    X_col_stride,
    grad_output_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    grad_output = tl.load(grad_output_ptr).to(tl.float32)

    for row_idx in range(pid, n_rows, num_progs):
        row_ptr = X_ptr + row_idx.to(tl.int64) * X_row_stride
        for col_start in range(0, n_cols, BLOCK_SIZE):
            offsets = col_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            ptrs = row_ptr + offsets.to(tl.int64) * X_col_stride
            values = tl.load(ptrs, mask=mask).to(tl.float32)
            tl.store(ptrs, (values * grad_output).to(X_ptr.dtype.element_ty), mask=mask)


def _jsd_mode_params(jsd_beta: float):
    if jsd_beta == 0.0:
        return 0, 0.0, 0.0, 0.0, 1.0
    if jsd_beta == 1.0:
        return 1, 0.0, 0.0, 0.0, 1.0
    return 2, math.log(jsd_beta), math.log1p(-jsd_beta), float(jsd_beta), float(1.0 - jsd_beta)


def _launch_fused_jsd_logits(
    student_logits,
    teacher_logits,
    loss_1d,
    shift_labels,
    n_non_ignore: int,
    jsd_beta: float,
    ignore_index: int,
    has_label: bool,
    temperature: float,
    compute_grad: bool,
    block_size: int,
    num_cores: int,
    use_exact_fp32: bool,
):
    n_rows, n_cols = student_logits.shape
    assert student_logits.is_contiguous(), "student_logits must be contiguous for in-place JSD kernel"
    if not teacher_logits.is_contiguous():
        teacher_logits = teacher_logits.contiguous()

    mode, log_beta, log1m_beta, weight_p, weight_q = _jsd_mode_params(jsd_beta)
    label_ptr = shift_labels if has_label else loss_1d
    grid = (min(num_cores, n_rows),)
    inv_temp = 1.0 / float(temperature)
    inv_temp_is_one = float(temperature) == 1.0

    kernel = _exact_fused_jsd_logits_kernel if use_exact_fp32 else _fast_fused_jsd_logits_kernel
    kernel[grid](
        s_ptr=student_logits,
        t_ptr=teacher_logits,
        s_stride=student_logits.stride(-2),
        t_stride=teacher_logits.stride(-2),
        loss_ptr=loss_1d,
        label_ptr=label_ptr,
        n_rows=n_rows,
        n_cols=n_cols,
        inv_temperature=inv_temp,
        scale=1.0 / float(n_non_ignore),
        log_beta=log_beta,
        log1m_beta=log1m_beta,
        weight_p=weight_p,
        weight_q=weight_q,
        ignore_index=ignore_index,
        MODE=mode,
        HAS_LABEL=has_label,
        COMPUTE_GRAD=compute_grad,
        INV_TEMP_IS_ONE=inv_temp_is_one,
        BLOCK_SIZE=block_size,
    )
    return student_logits


def _mm_compat(a: torch.Tensor, b: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is not None and out.is_contiguous() and a.dtype == b.dtype == out.dtype:
        return torch.mm(a, b, out=out)
    res = torch.mm(a, b) if a.dtype == b.dtype else (a @ b)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _fused_linear_jsd_forward_impl(
    student_input,
    student_weight,
    teacher_input,
    teacher_weight,
    shift_labels,
    jsd_beta,
    ignore_index,
    has_label,
    temperature,
    accum_dtype=None,
    needs_grad: Optional[bool] = None,
):
    device = student_input.device
    dtype = student_input.dtype
    BT, _ = student_input.shape
    V = student_weight.shape[0]

    if needs_grad is None:
        needs_grad = bool(student_input.requires_grad or student_weight.requires_grad)

    if has_label:
        n_non_ignore = int((shift_labels != ignore_index).sum().item())
    else:
        n_non_ignore = BT

    if n_non_ignore == 0:
        grad_input = torch.zeros_like(student_input) if needs_grad else None
        grad_weight = torch.zeros_like(student_weight) if (needs_grad and student_weight.requires_grad) else None
        return torch.tensor(0.0, device=device, dtype=dtype), grad_input, grad_weight, None

    num_cores = get_npu_core_count()
    elem_bytes = student_input.element_size()
    save_limit = _get_dlogits_save_limit_bytes(device)
    use_decoupled = BT * V * elem_bytes <= save_limit

    loss_1d = torch.empty(BT, dtype=torch.float32, device=device)

    if use_decoupled:
        student_logits = student_input @ student_weight.t()
        if not student_logits.is_contiguous():
            student_logits = student_logits.contiguous()

        use_exact_fp32 = student_logits.dtype == torch.float32
        block_size = _get_optimal_jsd_block_size(V, exact_fp32=use_exact_fp32)

        teacher_chunk_rows = max(1, min(BT, (1024 * 1024 * 1024) // max(1, V * student_logits.element_size())))
        if teacher_chunk_rows >= BT:
            teacher_logits = teacher_input @ teacher_weight.t()
            student_logits = _launch_fused_jsd_logits(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                loss_1d=loss_1d,
                shift_labels=shift_labels,
                n_non_ignore=n_non_ignore,
                jsd_beta=jsd_beta,
                ignore_index=ignore_index,
                has_label=has_label,
                temperature=temperature,
                compute_grad=needs_grad,
                block_size=block_size,
                num_cores=num_cores,
                use_exact_fp32=use_exact_fp32,
            )
            del teacher_logits
        else:
            for start_idx in range(0, BT, teacher_chunk_rows):
                end_idx = min(start_idx + teacher_chunk_rows, BT)
                teacher_logits_chunk = teacher_input[start_idx:end_idx] @ teacher_weight.t()
                _launch_fused_jsd_logits(
                    student_logits=student_logits[start_idx:end_idx],
                    teacher_logits=teacher_logits_chunk,
                    loss_1d=loss_1d[start_idx:end_idx],
                    shift_labels=shift_labels[start_idx:end_idx] if has_label else None,
                    n_non_ignore=n_non_ignore,
                    jsd_beta=jsd_beta,
                    ignore_index=ignore_index,
                    has_label=has_label,
                    temperature=temperature,
                    compute_grad=needs_grad,
                    block_size=block_size,
                    num_cores=num_cores,
                    use_exact_fp32=use_exact_fp32,
                )
                del teacher_logits_chunk

        loss = torch.sum(loss_1d)
        if needs_grad:
            return loss, None, None, student_logits
        return loss, None, None, None

    # Memory-safe chunked fallback when BT * V * elem_bytes > save_limit
    chunk_size = max(1, min(BT, _DEFAULT_CHUNK_BYTES // max(1, 2 * V * elem_bytes)))
    chunk_size = min(BT, triton.next_power_of_2(chunk_size))
    num_chunks = triton.cdiv(BT, chunk_size)

    grad_input = torch.empty_like(student_input) if needs_grad else None
    if needs_grad and student_weight.requires_grad:
        gw_dtype = accum_dtype if accum_dtype is not None else student_weight.dtype
        grad_weight = torch.empty_like(student_weight, dtype=gw_dtype, device=device)
    else:
        grad_weight = None

    block_size = None
    use_exact_fp32 = None

    for chunk_id in range(num_chunks):
        start_idx = chunk_id * chunk_size
        end_idx = min((chunk_id + 1) * chunk_size, BT)

        student_input_chunk = student_input[start_idx:end_idx]
        teacher_input_chunk = teacher_input[start_idx:end_idx]

        student_logits_chunk = student_input_chunk @ student_weight.t()
        if not student_logits_chunk.is_contiguous():
            student_logits_chunk = student_logits_chunk.contiguous()
        teacher_logits_chunk = teacher_input_chunk @ teacher_weight.t()

        if block_size is None:
            use_exact_fp32 = student_logits_chunk.dtype == torch.float32
            block_size = _get_optimal_jsd_block_size(V, exact_fp32=use_exact_fp32)

        d_logits_chunk = _launch_fused_jsd_logits(
            student_logits=student_logits_chunk,
            teacher_logits=teacher_logits_chunk,
            loss_1d=loss_1d[start_idx:end_idx],
            shift_labels=shift_labels[start_idx:end_idx] if has_label else None,
            n_non_ignore=n_non_ignore,
            jsd_beta=jsd_beta,
            ignore_index=ignore_index,
            has_label=has_label,
            temperature=temperature,
            compute_grad=needs_grad,
            block_size=block_size,
            num_cores=num_cores,
            use_exact_fp32=use_exact_fp32,
        )
        del teacher_logits_chunk

        if needs_grad:
            _mm_compat(d_logits_chunk, student_weight, out=grad_input[start_idx:end_idx])

            if grad_weight is not None:
                d_logits_t = d_logits_chunk.t()
                if grad_weight.is_contiguous() and d_logits_t.dtype == student_input_chunk.dtype == grad_weight.dtype:
                    if chunk_id == 0:
                        torch.mm(d_logits_t, student_input_chunk, out=grad_weight)
                    else:
                        grad_weight.addmm_(d_logits_t, student_input_chunk)
                else:
                    gw_chunk = d_logits_t @ student_input_chunk
                    if gw_chunk.dtype != grad_weight.dtype:
                        gw_chunk = gw_chunk.to(grad_weight.dtype)
                    if chunk_id == 0:
                        grad_weight.copy_(gw_chunk)
                    else:
                        grad_weight.add_(gw_chunk)

    loss = torch.sum(loss_1d)
    if grad_weight is not None and accum_dtype is not None and grad_weight.dtype != student_weight.dtype:
        grad_weight = grad_weight.to(student_weight.dtype)
    return loss, grad_input, grad_weight, None


def fused_linear_jsd_forward(
    student_input,
    student_weight,
    teacher_input,
    teacher_weight,
    shift_labels,
    jsd_beta,
    ignore_index,
    has_label,
    temperature,
    accum_dtype=None,
):
    loss, grad_input, grad_weight, d_logits = _fused_linear_jsd_forward_impl(
        student_input=student_input,
        student_weight=student_weight,
        teacher_input=teacher_input,
        teacher_weight=teacher_weight,
        shift_labels=shift_labels,
        jsd_beta=jsd_beta,
        ignore_index=ignore_index,
        has_label=has_label,
        temperature=temperature,
        accum_dtype=accum_dtype,
        needs_grad=True,
    )
    if d_logits is not None:
        grad_input = _mm_compat(d_logits, student_weight)
        if student_weight.requires_grad:
            grad_weight = _mm_compat(d_logits.t(), student_input)
            if accum_dtype is not None and grad_weight.dtype != accum_dtype:
                grad_weight = grad_weight.to(accum_dtype)
            if grad_weight.dtype != student_weight.dtype:
                grad_weight = grad_weight.to(student_weight.dtype)
    return loss, grad_input, grad_weight


def _scale_tensor_inplace(tensor: torch.Tensor, grad_output: torch.Tensor):
    n_rows, n_cols = tensor.shape
    block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(max(1, n_cols)))
    num_cores = get_npu_core_count()
    _element_mul_kernel[(min(num_cores, n_rows),)](
        tensor,
        tensor.stride(-2),
        tensor.stride(-1),
        grad_output,
        n_rows,
        n_cols,
        BLOCK_SIZE=block_size,
    )


def fused_linear_jsd_backward(grad_output, grad_input, grad_weight):
    if grad_input is not None:
        _scale_tensor_inplace(grad_input, grad_output)
    if grad_weight is not None:
        _scale_tensor_inplace(grad_weight, grad_output)
    return grad_input, grad_weight


class LigerFusedLinearJSDFunction(torch.autograd.Function):
    """
    Fusing the last linear layer with generalized JSD on Ascend NPU.

    On Ascend NPU, a single fused Triton kernel computes temperature scaling, online softmax,
    JSD loss, and d_logits in-place without materializing a (BT, V) FP32 loss tensor or
    intermediate log-softmax/softmax buffers. When d_logits fits within the memory budget,
    projection GEMMs (dX, dW) run cleanly in backward with scalar grad_output folded into
    the small (BT, H) activation operand; otherwise it falls back to memory-bounded chunks.
    """

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        student_input: torch.Tensor,
        student_weight: torch.Tensor,
        teacher_input: torch.Tensor,
        teacher_weight: torch.Tensor,
        shift_labels: Optional[torch.Tensor] = None,
        jsd_beta: float = 0.5,
        ignore_index: int = -100,
        temperature: float = 1.0,
        accum_dtype: Optional[torch.dtype] = None,
        jsd_impl=None,
        jsd_mode=None,
    ):
        _ = (jsd_impl, jsd_mode)
        has_label = False
        if shift_labels is not None:
            assert shift_labels.shape == (teacher_input.shape[0],), (
                f"the shape of shift_labels must be (BT,). Got: {shift_labels.shape}"
            )
            shift_labels = shift_labels.contiguous()
            has_label = True

        needs_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        loss, grad_input, grad_weight, d_logits = _fused_linear_jsd_forward_impl(
            student_input,
            student_weight,
            teacher_input,
            teacher_weight,
            shift_labels,
            jsd_beta,
            ignore_index,
            has_label,
            temperature,
            accum_dtype,
            needs_grad=needs_grad,
        )

        ctx.use_decoupled = d_logits is not None
        ctx.input_requires_grad = bool(ctx.needs_input_grad[0])
        ctx.weight_requires_grad = bool(ctx.needs_input_grad[1])
        ctx.accum_dtype = accum_dtype

        if d_logits is not None:
            ctx.save_for_backward(student_input.detach(), student_weight.detach(), d_logits.detach())
        else:
            ctx.save_for_backward(
                grad_input.detach() if grad_input is not None else None,
                grad_weight.detach() if grad_weight is not None else None,
            )
        return loss

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output):
        if ctx.use_decoupled:
            student_input, student_weight, d_logits = ctx.saved_tensors
            grad_input = None
            grad_weight = None
            if ctx.input_requires_grad:
                grad_input = _mm_compat(d_logits, student_weight)
                grad_input.mul_(grad_output)
            if ctx.weight_requires_grad:
                # Fold scalar grad_output into the compact (BT, H) student_input operand instead
                # of scanning the full (V, H) grad_weight tensor after GEMM.
                scaled_input = student_input * grad_output.to(student_input.dtype)
                grad_weight = _mm_compat(d_logits.t(), scaled_input)
                if ctx.accum_dtype is not None and grad_weight.dtype != ctx.accum_dtype:
                    grad_weight = grad_weight.to(ctx.accum_dtype)
                if grad_weight.dtype != student_weight.dtype:
                    grad_weight = grad_weight.to(student_weight.dtype)
        else:
            grad_input, grad_weight = ctx.saved_tensors
            grad_input, grad_weight = fused_linear_jsd_backward(grad_output, grad_input, grad_weight)

        return (grad_input, grad_weight, None, None, None, None, None, None, None, None, None)
