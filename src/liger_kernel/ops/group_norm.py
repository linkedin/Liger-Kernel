import functools
import operator

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import compare_version
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.utils import infer_device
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

if infer_device() == "npu":
    MAX_FUSED_SIZE = 16384  # 8192
    SINGLE_PASS_MAX_SIZE = 2048
    STREAM_BLOCK_SIZE = 1024
else:
    MAX_FUSED_SIZE = 65536
    SINGLE_PASS_MAX_SIZE = 4096
    STREAM_BLOCK_SIZE = 2048


@functools.lru_cache(maxsize=8)
def _get_num_sms(device_index: int) -> int:
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(device_index).multi_processor_count
    return 64


def _select_num_warps(block_size: int) -> int:
    if block_size <= 128:
        return 1
    if block_size <= 512:
        return 2
    if block_size <= 2048:
        return 4
    return 8


def _select_num_splits(base_programs: int, work_size: int, block_size: int, num_sms: int, max_splits: int = 32) -> int:
    if base_programs >= 2 * num_sms or work_size < 2 * block_size:
        return 1
    target_programs = 4 * num_sms
    needed = (target_programs + base_programs - 1) // base_programs
    splits = 1
    while splits < needed and splits < max_splits and (work_size // (splits * 2)) >= block_size:
        splits *= 2
    return splits


@triton.jit
def _group_norm_forward_single_pass_kernel(
    Y_ptr,
    Y_row_stride,
    Y_col_stride,
    X_ptr,
    X_row_stride,
    X_col_stride,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    RSTD_row_stride,
    RSTD_col_stride,
    W_ptr,
    B_ptr,
    hidden_size,
    spatial_size,
    channels_per_group,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SINGLE_CHANNEL: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)

    X_ptr += batch_idx * X_row_stride + group_idx * X_col_stride
    Y_ptr += batch_idx * Y_row_stride + group_idx * Y_col_stride

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size

    x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    m = tl.sum(x) / hidden_size
    diff = tl.where(mask, x - m, 0.0)
    var = tl.sum(diff * diff) / hidden_size
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    y = diff * rstd
    if HAS_WEIGHT or HAS_BIAS:
        if SINGLE_CHANNEL:
            if HAS_WEIGHT:
                w = tl.load(W_ptr + group_idx).to(tl.float32)
                y = y * w
            if HAS_BIAS:
                b = tl.load(B_ptr + group_idx).to(tl.float32)
                y = y + b
        else:
            local_c = offsets // spatial_size
            global_c = group_idx * channels_per_group + local_c
            if HAS_WEIGHT:
                w = tl.load(W_ptr + global_c, mask=mask, other=1.0).to(tl.float32)
                y = y * w
            if HAS_BIAS:
                b = tl.load(B_ptr + global_c, mask=mask, other=0.0).to(tl.float32)
                y = y + b

    tl.store(Y_ptr + offsets, y, mask=mask)
    tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
    tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)


@triton.jit
def _group_norm_forward_streaming_kernel(
    Y_ptr,
    Y_row_stride,
    Y_col_stride,
    X_ptr,
    X_row_stride,
    X_col_stride,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    RSTD_row_stride,
    RSTD_col_stride,
    W_ptr,
    B_ptr,
    hidden_size,
    spatial_size,
    channels_per_group,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CHANNEL_LOOP: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)

    X_ptr += batch_idx * X_row_stride + group_idx * X_col_stride
    Y_ptr += batch_idx * Y_row_stride + group_idx * Y_col_stride

    block_range = tl.arange(0, BLOCK_SIZE)

    # Pass 1: Vectorized Welford across full tiles (zero tl.sum inside loop, zero cancellation)
    acc_mean = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_m2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    n_full = hidden_size // BLOCK_SIZE
    for step in tl.range(0, n_full):
        offsets = step * BLOCK_SIZE + block_range
        x = tl.load(X_ptr + offsets).to(tl.float32)
        inv_n = 1.0 / (step + 1)
        delta = x - acc_mean
        acc_mean += delta * inv_n
        acc_m2 += delta * (x - acc_mean)

    rem = hidden_size - n_full * BLOCK_SIZE
    if rem > 0:
        offsets = n_full * BLOCK_SIZE + block_range
        mask = offsets < hidden_size
        x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        lane_count = tl.where(mask, n_full + 1, n_full).to(tl.float32)
        inv_c = tl.where(mask, 1.0 / lane_count, 0.0)
        delta = tl.where(mask, x - acc_mean, 0.0)
        acc_mean += delta * inv_c
        acc_m2 += delta * (x - acc_mean)
        m = tl.sum(lane_count * acc_mean) / hidden_size
        diff = acc_mean - m
        var = tl.sum(acc_m2 + lane_count * diff * diff) / hidden_size
    else:
        m = tl.sum(acc_mean) / BLOCK_SIZE
        diff = acc_mean - m
        var = tl.sum(acc_m2 + n_full * diff * diff) / hidden_size

    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    # Pass 2: Normalize & apply affine transform
    if CHANNEL_LOOP:
        sp_full = spatial_size // BLOCK_SIZE
        sp_rem = spatial_size - sp_full * BLOCK_SIZE
        for c in tl.range(0, channels_per_group):
            global_c = group_idx * channels_per_group + c
            scale = rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + global_c).to(tl.float32)
                scale = rstd * w
            b = tl.load(B_ptr + global_c).to(tl.float32) if HAS_BIAS else 0.0

            c_offset = c.to(tl.int64) * spatial_size
            for step in tl.range(0, sp_full):
                offsets = c_offset + step * BLOCK_SIZE + block_range
                x = tl.load(X_ptr + offsets).to(tl.float32)
                y = (x - m) * scale + b
                tl.store(Y_ptr + offsets, y)
            if sp_rem > 0:
                sp_offsets = sp_full * BLOCK_SIZE + block_range
                mask = sp_offsets < spatial_size
                offsets = c_offset + sp_offsets
                x = tl.load(X_ptr + offsets, mask=mask, other=m).to(tl.float32)
                y = (x - m) * scale + b
                tl.store(Y_ptr + offsets, y, mask=mask)
    else:
        for step in tl.range(0, n_full):
            offsets = step * BLOCK_SIZE + block_range
            x = tl.load(X_ptr + offsets).to(tl.float32)
            y = (x - m) * rstd
            if HAS_WEIGHT or HAS_BIAS:
                local_c = offsets // spatial_size
                global_c = group_idx * channels_per_group + local_c
                if HAS_WEIGHT:
                    w = tl.load(W_ptr + global_c).to(tl.float32)
                    y = y * w
                if HAS_BIAS:
                    b = tl.load(B_ptr + global_c).to(tl.float32)
                    y = y + b
            tl.store(Y_ptr + offsets, y)
        if rem > 0:
            offsets = n_full * BLOCK_SIZE + block_range
            mask = offsets < hidden_size
            x = tl.load(X_ptr + offsets, mask=mask, other=m).to(tl.float32)
            y = (x - m) * rstd
            if HAS_WEIGHT or HAS_BIAS:
                local_c = offsets // spatial_size
                global_c = group_idx * channels_per_group + local_c
                if HAS_WEIGHT:
                    w = tl.load(W_ptr + global_c, mask=mask, other=1.0).to(tl.float32)
                    y = y * w
                if HAS_BIAS:
                    b = tl.load(B_ptr + global_c, mask=mask, other=0.0).to(tl.float32)
                    y = y + b
            tl.store(Y_ptr + offsets, y, mask=mask)

    tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
    tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)


@triton.jit
def _group_norm_forward_split_stats_kernel(
    X_ptr,
    X_row_stride,
    X_col_stride,
    Partial_ptr,  # shape (batch_size, num_groups, 3, NUM_SPLITS), fp32 contiguous
    hidden_size,
    split_size,
    num_groups,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)
    split_idx = tl.program_id(2).to(tl.int64)

    start = split_idx * split_size
    end = tl.minimum(start + split_size, hidden_size)
    slice_len = tl.maximum(end - start, 0)

    p_base = (batch_idx * num_groups + group_idx) * (3 * NUM_SPLITS) + split_idx
    if slice_len == 0:
        tl.store(Partial_ptr + p_base, 0.0)
        tl.store(Partial_ptr + p_base + NUM_SPLITS, 0.0)
        tl.store(Partial_ptr + p_base + 2 * NUM_SPLITS, 0.0)
        return

    X_slice = X_ptr + batch_idx * X_row_stride + group_idx * X_col_stride + start
    block_range = tl.arange(0, BLOCK_SIZE)

    acc_mean = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_m2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    n_full = slice_len // BLOCK_SIZE
    for step in tl.range(0, n_full):
        offsets = step * BLOCK_SIZE + block_range
        x = tl.load(X_slice + offsets).to(tl.float32)
        inv_n = 1.0 / (step + 1)
        delta = x - acc_mean
        acc_mean += delta * inv_n
        acc_m2 += delta * (x - acc_mean)

    rem = slice_len - n_full * BLOCK_SIZE
    if rem > 0:
        offsets = n_full * BLOCK_SIZE + block_range
        mask = offsets < slice_len
        x = tl.load(X_slice + offsets, mask=mask, other=0.0).to(tl.float32)
        lane_count = tl.where(mask, n_full + 1, n_full).to(tl.float32)
        inv_c = tl.where(mask, 1.0 / lane_count, 0.0)
        delta = tl.where(mask, x - acc_mean, 0.0)
        acc_mean += delta * inv_c
        acc_m2 += delta * (x - acc_mean)
        slice_mean = tl.sum(lane_count * acc_mean) / slice_len
        diff = acc_mean - slice_mean
        slice_m2 = tl.sum(acc_m2 + lane_count * diff * diff)
    else:
        slice_mean = tl.sum(acc_mean) / BLOCK_SIZE
        diff = acc_mean - slice_mean
        slice_m2 = tl.sum(acc_m2 + n_full * diff * diff)

    tl.store(Partial_ptr + p_base, slice_len.to(tl.float32))
    tl.store(Partial_ptr + p_base + NUM_SPLITS, slice_mean)
    tl.store(Partial_ptr + p_base + 2 * NUM_SPLITS, slice_m2)


@triton.jit
def _group_norm_forward_split_norm_channel_kernel(
    Y_ptr,
    X_ptr,
    Partial_ptr,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    RSTD_row_stride,
    RSTD_col_stride,
    W_ptr,
    B_ptr,
    num_channels,
    num_groups,
    channels_per_group,
    spatial_size,
    sp_split_size,
    eps,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    channel_idx = tl.program_id(1).to(tl.int64)
    sp_split_idx = tl.program_id(2).to(tl.int64)

    group_idx = channel_idx // channels_per_group

    # Combine NUM_SPLITS partial Welford stats from L2 cache via Chan's formula
    s_offs = tl.arange(0, NUM_SPLITS)
    p_base = (batch_idx * num_groups + group_idx) * (3 * NUM_SPLITS)
    cnt = tl.load(Partial_ptr + p_base + s_offs)
    mu = tl.load(Partial_ptr + p_base + NUM_SPLITS + s_offs)
    m2 = tl.load(Partial_ptr + p_base + 2 * NUM_SPLITS + s_offs)

    total_n = tl.sum(cnt)
    m = tl.sum(cnt * mu) / total_n
    diff = mu - m
    var = tl.sum(m2 + cnt * diff * diff) / total_n
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    if (channel_idx % channels_per_group == 0) and (sp_split_idx == 0):
        tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
        tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)

    scale = rstd
    if HAS_WEIGHT:
        w = tl.load(W_ptr + channel_idx).to(tl.float32)
        scale = rstd * w
    b = tl.load(B_ptr + channel_idx).to(tl.float32) if HAS_BIAS else 0.0

    sp_start = sp_split_idx * sp_split_size
    sp_end = tl.minimum(sp_start + sp_split_size, spatial_size)
    sp_len = tl.maximum(sp_end - sp_start, 0)
    if sp_len == 0:
        return

    base_offset = (batch_idx * num_channels + channel_idx) * spatial_size + sp_start
    X_slice = X_ptr + base_offset
    Y_slice = Y_ptr + base_offset
    block_range = tl.arange(0, BLOCK_SIZE)

    n_full = sp_len // BLOCK_SIZE
    for step in tl.range(0, n_full):
        offsets = step * BLOCK_SIZE + block_range
        x = tl.load(X_slice + offsets).to(tl.float32)
        y = (x - m) * scale + b
        tl.store(Y_slice + offsets, y)

    rem = sp_len - n_full * BLOCK_SIZE
    if rem > 0:
        offsets = n_full * BLOCK_SIZE + block_range
        mask = offsets < sp_len
        x = tl.load(X_slice + offsets, mask=mask, other=m).to(tl.float32)
        y = (x - m) * scale + b
        tl.store(Y_slice + offsets, y, mask=mask)


@triton.jit
def _group_norm_forward_split_norm_flat_kernel(
    Y_ptr,
    Y_row_stride,
    Y_col_stride,
    X_ptr,
    X_row_stride,
    X_col_stride,
    Partial_ptr,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    RSTD_row_stride,
    RSTD_col_stride,
    W_ptr,
    B_ptr,
    hidden_size,
    spatial_size,
    num_groups,
    channels_per_group,
    split_size,
    eps,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)
    split_idx = tl.program_id(2).to(tl.int64)

    s_offs = tl.arange(0, NUM_SPLITS)
    p_base = (batch_idx * num_groups + group_idx) * (3 * NUM_SPLITS)
    cnt = tl.load(Partial_ptr + p_base + s_offs)
    mu = tl.load(Partial_ptr + p_base + NUM_SPLITS + s_offs)
    m2 = tl.load(Partial_ptr + p_base + 2 * NUM_SPLITS + s_offs)

    total_n = tl.sum(cnt)
    m = tl.sum(cnt * mu) / total_n
    diff = mu - m
    var = tl.sum(m2 + cnt * diff * diff) / total_n
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    if split_idx == 0:
        tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
        tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)

    start = split_idx * split_size
    end = tl.minimum(start + split_size, hidden_size)
    if start >= end:
        return

    X_base = X_ptr + batch_idx * X_row_stride + group_idx * X_col_stride
    Y_base = Y_ptr + batch_idx * Y_row_stride + group_idx * Y_col_stride
    block_range = tl.arange(0, BLOCK_SIZE)

    for i in tl.range(start, end, BLOCK_SIZE):
        offsets = i + block_range
        mask = offsets < end
        x = tl.load(X_base + offsets, mask=mask, other=m).to(tl.float32)
        y = (x - m) * rstd
        if HAS_WEIGHT or HAS_BIAS:
            local_c = offsets // spatial_size
            global_c = group_idx * channels_per_group + local_c
            if HAS_WEIGHT:
                w = tl.load(W_ptr + global_c, mask=mask, other=1.0).to(tl.float32)
                y = y * w
            if HAS_BIAS:
                b = tl.load(B_ptr + global_c, mask=mask, other=0.0).to(tl.float32)
                y = y + b
        tl.store(Y_base + offsets, y, mask=mask)


@triton.jit
def _group_norm_backward_small_kernel(
    X_ptr,
    X_row_stride,
    X_col_stride,
    W_ptr,
    Mean_ptr,
    Mean_ptr_row_stride,
    Mean_ptr_col_stride,
    RSTD_ptr,
    DX_ptr,
    DW_ptr,  # fp32 accumulator
    DB_ptr,  # fp32 accumulator
    UPSTREAM_ptr,
    hidden_size,  # per-channel spatial size
    channels_per_group,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    group_idx = tl.program_id(1).to(tl.int64)

    X_ptr += batch_idx * X_row_stride
    DX_ptr += batch_idx * X_row_stride
    UPSTREAM_ptr += batch_idx * X_row_stride

    mean = tl.load(Mean_ptr + batch_idx * Mean_ptr_row_stride + group_idx * Mean_ptr_col_stride).to(tl.float32)
    rstd = tl.load(RSTD_ptr + batch_idx * Mean_ptr_row_stride + group_idx * Mean_ptr_col_stride).to(tl.float32)

    block_range = tl.arange(0, BLOCK_SIZE)

    # Fast 1-pass path when channels_per_group == 1 and spatial fits in a single tile
    if SINGLE_TILE and channels_per_group == 1:
        channel_idx = group_idx
        mask = block_range < hidden_size
        x = tl.load(X_ptr + channel_idx * X_col_stride + block_range, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(UPSTREAM_ptr + channel_idx * X_col_stride + block_range, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + channel_idx).to(tl.float32) if HAS_WEIGHT else 1.0

        x_diff = tl.where(mask, x - mean, 0.0)
        dw = tl.sum(dy * x_diff) * rstd
        db = tl.sum(dy)
        if HAS_WEIGHT:
            tl.atomic_add(DW_ptr + channel_idx, dw)
        if HAS_BIAS:
            tl.atomic_add(DB_ptr + channel_idx, db)

        inv_n = 1.0 / hidden_size
        c1 = (w * dw) * inv_n
        c2 = (w * db) * inv_n
        dx = (w * dy - (x_diff * rstd * c1 + c2)) * rstd
        tl.store(DX_ptr + channel_idx * X_col_stride + block_range, dx, mask=mask)
        return

    c1 = 0.0
    c2 = 0.0
    c_start = group_idx * channels_per_group
    for c in tl.range(0, channels_per_group):
        channel_idx = c_start + c
        w = tl.load(W_ptr + channel_idx).to(tl.float32) if HAS_WEIGHT else 1.0
        ch_offset = channel_idx * X_col_stride

        acc_dw = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_db = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for i in tl.range(0, hidden_size, BLOCK_SIZE):
            offsets = i + block_range
            mask = offsets < hidden_size
            x = tl.load(X_ptr + ch_offset + offsets, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(UPSTREAM_ptr + ch_offset + offsets, mask=mask, other=0.0).to(tl.float32)
            acc_dw += dy * (x - mean)
            acc_db += dy

        dw = tl.sum(acc_dw) * rstd
        db = tl.sum(acc_db)
        if HAS_WEIGHT:
            tl.atomic_add(DW_ptr + channel_idx, dw)
        if HAS_BIAS:
            tl.atomic_add(DB_ptr + channel_idx, db)
        c1 += w * dw
        c2 += w * db

    inv_n = 1.0 / (hidden_size * channels_per_group)
    c1_scale = (c1 * inv_n) * rstd * rstd
    c2_scale = (c2 * inv_n) * rstd

    for c in tl.range(0, channels_per_group):
        channel_idx = c_start + c
        w = tl.load(W_ptr + channel_idx).to(tl.float32) if HAS_WEIGHT else 1.0
        w_rstd = w * rstd
        ch_offset = channel_idx * X_col_stride
        for i in tl.range(0, hidden_size, BLOCK_SIZE):
            offsets = i + block_range
            mask = offsets < hidden_size
            x = tl.load(X_ptr + ch_offset + offsets, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(UPSTREAM_ptr + ch_offset + offsets, mask=mask, other=0.0).to(tl.float32)
            dx = w_rstd * dy - (x - mean) * c1_scale - c2_scale
            tl.store(DX_ptr + ch_offset + offsets, dx, mask=mask)


@triton.jit
def _group_norm_backward_dw_db_kernel(
    X_ptr,
    UPSTREAM_ptr,
    W_ptr,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    DW_ptr,  # fp32 accumulator
    DB_ptr,  # fp32 accumulator
    C1_ptr,  # fp32 accumulator, shape (batch_size, num_groups)
    C2_ptr,  # fp32 accumulator, shape (batch_size, num_groups)
    num_channels,
    num_groups,
    channels_per_group,
    spatial_size,
    split_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    channel_idx = tl.program_id(1).to(tl.int64)
    split_idx = tl.program_id(2).to(tl.int64)

    sp_start = split_idx * split_size
    sp_end = tl.minimum(sp_start + split_size, spatial_size)
    sp_len = tl.maximum(sp_end - sp_start, 0)
    if sp_len == 0:
        return

    group_idx = channel_idx // channels_per_group
    mean = tl.load(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride).to(tl.float32)
    rstd = tl.load(RSTD_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride).to(tl.float32)
    w = tl.load(W_ptr + channel_idx).to(tl.float32) if HAS_WEIGHT else 1.0

    base_offset = (batch_idx * num_channels + channel_idx) * spatial_size + sp_start
    X_slice = X_ptr + base_offset
    DY_slice = UPSTREAM_ptr + base_offset
    block_range = tl.arange(0, BLOCK_SIZE)

    acc_dw = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    n_full = sp_len // BLOCK_SIZE
    for step in tl.range(0, n_full):
        offsets = step * BLOCK_SIZE + block_range
        x = tl.load(X_slice + offsets).to(tl.float32)
        dy = tl.load(DY_slice + offsets).to(tl.float32)
        acc_dw += dy * (x - mean)
        acc_db += dy

    rem = sp_len - n_full * BLOCK_SIZE
    if rem > 0:
        offsets = n_full * BLOCK_SIZE + block_range
        mask = offsets < sp_len
        x = tl.load(X_slice + offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_slice + offsets, mask=mask, other=0.0).to(tl.float32)
        acc_dw += dy * (x - mean)
        acc_db += dy

    dw = tl.sum(acc_dw) * rstd
    db = tl.sum(acc_db)

    if HAS_WEIGHT:
        tl.atomic_add(DW_ptr + channel_idx, dw)
    if HAS_BIAS:
        tl.atomic_add(DB_ptr + channel_idx, db)

    c_idx = batch_idx * num_groups + group_idx
    tl.atomic_add(C1_ptr + c_idx, w * dw)
    tl.atomic_add(C2_ptr + c_idx, w * db)


@triton.jit
def _group_norm_backward_dx_kernel(
    X_ptr,
    UPSTREAM_ptr,
    W_ptr,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    C1_ptr,
    C2_ptr,
    DX_ptr,
    num_channels,
    num_groups,
    channels_per_group,
    spatial_size,
    split_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    channel_idx = tl.program_id(1).to(tl.int64)
    split_idx = tl.program_id(2).to(tl.int64)

    sp_start = split_idx * split_size
    sp_end = tl.minimum(sp_start + split_size, spatial_size)
    sp_len = tl.maximum(sp_end - sp_start, 0)
    if sp_len == 0:
        return

    group_idx = channel_idx // channels_per_group
    mean = tl.load(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride).to(tl.float32)
    rstd = tl.load(RSTD_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride).to(tl.float32)
    c_idx = batch_idx * num_groups + group_idx
    c1 = tl.load(C1_ptr + c_idx).to(tl.float32)
    c2 = tl.load(C2_ptr + c_idx).to(tl.float32)
    w = tl.load(W_ptr + channel_idx).to(tl.float32) if HAS_WEIGHT else 1.0

    inv_n = 1.0 / (channels_per_group * spatial_size)
    c1_scale = (c1 * inv_n) * rstd * rstd
    c2_scale = (c2 * inv_n) * rstd
    w_rstd = w * rstd

    base_offset = (batch_idx * num_channels + channel_idx) * spatial_size + sp_start
    X_slice = X_ptr + base_offset
    DY_slice = UPSTREAM_ptr + base_offset
    DX_slice = DX_ptr + base_offset
    block_range = tl.arange(0, BLOCK_SIZE)

    n_full = sp_len // BLOCK_SIZE
    for step in tl.range(0, n_full):
        offsets = step * BLOCK_SIZE + block_range
        x = tl.load(X_slice + offsets).to(tl.float32)
        dy = tl.load(DY_slice + offsets).to(tl.float32)
        dx = w_rstd * dy - (x - mean) * c1_scale - c2_scale
        tl.store(DX_slice + offsets, dx)

    rem = sp_len - n_full * BLOCK_SIZE
    if rem > 0:
        offsets = n_full * BLOCK_SIZE + block_range
        mask = offsets < sp_len
        x = tl.load(X_slice + offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_slice + offsets, mask=mask, other=0.0).to(tl.float32)
        dx = w_rstd * dy - (x - mean) * c1_scale - c2_scale
        tl.store(DX_slice + offsets, dx, mask=mask)


def group_norm_forward(X, num_channels, num_groups, W, B, eps):
    shape = X.shape
    batch_size = shape[0]
    channels_per_group = num_channels // num_groups
    # Reshape X so that the mean and std are computed across the groups
    X = X.contiguous().view(batch_size, num_groups, -1)
    hidden_size = X.shape[-1]
    spatial_size = hidden_size // channels_per_group

    Y = torch.empty((batch_size, num_groups, hidden_size), dtype=X.dtype, device=X.device)
    Mean = torch.empty((batch_size, num_groups), dtype=torch.float32, device=X.device)
    RSTD = torch.empty((batch_size, num_groups), dtype=torch.float32, device=X.device)

    has_weight = W is not None
    has_bias = B is not None
    w_ptr = W if has_weight else X
    b_ptr = B if has_bias else X

    if hidden_size <= SINGLE_PASS_MAX_SIZE:
        BLOCK_SIZE = max(16, triton.next_power_of_2(hidden_size))
        num_warps = _select_num_warps(BLOCK_SIZE)
        _group_norm_forward_single_pass_kernel[(batch_size, num_groups)](
            Y,
            Y.stride(0),
            Y.stride(1),
            X,
            X.stride(0),
            X.stride(1),
            Mean,
            Mean.stride(0),
            Mean.stride(1),
            RSTD,
            RSTD.stride(0),
            RSTD.stride(1),
            w_ptr,
            b_ptr,
            hidden_size,
            spatial_size,
            channels_per_group,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=has_weight,
            HAS_BIAS=has_bias,
            SINGLE_CHANNEL=(channels_per_group == 1),
            num_warps=num_warps,
        )
    else:
        BLOCK_SIZE = STREAM_BLOCK_SIZE
        num_warps = _select_num_warps(BLOCK_SIZE)
        num_sms = _get_num_sms(X.device.index or 0) if X.is_cuda else 64
        num_splits = (
            _select_num_splits(batch_size * num_groups, hidden_size, BLOCK_SIZE, num_sms, max_splits=32)
            if hidden_size >= 32768
            else 1
        )

        if num_splits > 1:
            split_size = triton.cdiv(hidden_size, num_splits)
            partial = torch.empty((batch_size, num_groups, 3, num_splits), dtype=torch.float32, device=X.device)
            _group_norm_forward_split_stats_kernel[(batch_size, num_groups, num_splits)](
                X,
                X.stride(0),
                X.stride(1),
                partial,
                hidden_size,
                split_size,
                num_groups,
                NUM_SPLITS=num_splits,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=num_warps,
            )
            if spatial_size >= 256:
                sp_splits = _select_num_splits(
                    batch_size * num_channels, spatial_size, BLOCK_SIZE, num_sms, max_splits=16
                )
                sp_split_size = triton.cdiv(spatial_size, sp_splits)
                _group_norm_forward_split_norm_channel_kernel[(batch_size, num_channels, sp_splits)](
                    Y,
                    X,
                    partial,
                    Mean,
                    Mean.stride(0),
                    Mean.stride(1),
                    RSTD,
                    RSTD.stride(0),
                    RSTD.stride(1),
                    w_ptr,
                    b_ptr,
                    num_channels,
                    num_groups,
                    channels_per_group,
                    spatial_size,
                    sp_split_size,
                    eps,
                    NUM_SPLITS=num_splits,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HAS_WEIGHT=has_weight,
                    HAS_BIAS=has_bias,
                    num_warps=num_warps,
                )
            else:
                _group_norm_forward_split_norm_flat_kernel[(batch_size, num_groups, num_splits)](
                    Y,
                    Y.stride(0),
                    Y.stride(1),
                    X,
                    X.stride(0),
                    X.stride(1),
                    partial,
                    Mean,
                    Mean.stride(0),
                    Mean.stride(1),
                    RSTD,
                    RSTD.stride(0),
                    RSTD.stride(1),
                    w_ptr,
                    b_ptr,
                    hidden_size,
                    spatial_size,
                    num_groups,
                    channels_per_group,
                    split_size,
                    eps,
                    NUM_SPLITS=num_splits,
                    BLOCK_SIZE=BLOCK_SIZE,
                    HAS_WEIGHT=has_weight,
                    HAS_BIAS=has_bias,
                    num_warps=num_warps,
                )
        else:
            _group_norm_forward_streaming_kernel[(batch_size, num_groups)](
                Y,
                Y.stride(0),
                Y.stride(1),
                X,
                X.stride(0),
                X.stride(1),
                Mean,
                Mean.stride(0),
                Mean.stride(1),
                RSTD,
                RSTD.stride(0),
                RSTD.stride(1),
                w_ptr,
                b_ptr,
                hidden_size,
                spatial_size,
                channels_per_group,
                eps,
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                CHANNEL_LOOP=(spatial_size >= 256),
                num_warps=num_warps,
            )

    # Return tensors in the original shape
    return Y.view(*shape), X.view(*shape), Mean, RSTD, BLOCK_SIZE


def group_norm_backward(dY, X, W, B, Mean, RSTD, num_channels, num_groups):
    shape = dY.shape
    batch_size = shape[0]
    channels_per_group = num_channels // num_groups
    dY = dY.contiguous().view(batch_size, num_channels, -1)
    X_c = X.contiguous().view(batch_size, num_channels, -1)
    spatial_size = dY.shape[-1]
    group_size = spatial_size * channels_per_group

    DX = torch.empty((batch_size, num_channels, spatial_size), dtype=X.dtype, device=X.device)
    has_weight = W is not None
    has_bias = B is not None

    if has_weight and has_bias:
        DWB_fp32 = torch.zeros((2, num_channels), dtype=torch.float32, device=X.device)
        DW_fp32 = DWB_fp32[0]
        DB_fp32 = DWB_fp32[1]
    else:
        DWB_fp32 = None
        DW_fp32 = torch.zeros((num_channels,), dtype=torch.float32, device=X.device) if has_weight else X
        DB_fp32 = torch.zeros((num_channels,), dtype=torch.float32, device=X.device) if has_bias else X
    w_ptr = W if has_weight else X

    num_sms = _get_num_sms(X.device.index or 0) if X.is_cuda else 64
    use_channel_parallel = (spatial_size >= 256) and (
        group_size > SINGLE_PASS_MAX_SIZE or batch_size * num_groups < 2 * num_sms
    )

    if use_channel_parallel:
        BLOCK_SIZE = min(STREAM_BLOCK_SIZE, max(256, triton.next_power_of_2(spatial_size)))
        num_warps = _select_num_warps(BLOCK_SIZE)
        num_splits = _select_num_splits(batch_size * num_channels, spatial_size, BLOCK_SIZE, num_sms, max_splits=16)
        split_size = triton.cdiv(spatial_size, num_splits)

        C12 = torch.zeros((2, batch_size, num_groups), dtype=torch.float32, device=X.device)
        C1 = C12[0]
        C2 = C12[1]

        _group_norm_backward_dw_db_kernel[(batch_size, num_channels, num_splits)](
            X_c,
            dY,
            w_ptr,
            Mean,
            Mean.stride(0),
            Mean.stride(1),
            RSTD,
            DW_fp32,
            DB_fp32,
            C1,
            C2,
            num_channels,
            num_groups,
            channels_per_group,
            spatial_size,
            split_size,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=has_weight,
            HAS_BIAS=has_bias,
            num_warps=num_warps,
        )

        _group_norm_backward_dx_kernel[(batch_size, num_channels, num_splits)](
            X_c,
            dY,
            w_ptr,
            Mean,
            Mean.stride(0),
            Mean.stride(1),
            RSTD,
            C1,
            C2,
            DX,
            num_channels,
            num_groups,
            channels_per_group,
            spatial_size,
            split_size,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=has_weight,
            num_warps=num_warps,
        )
    else:
        BLOCK_SIZE = min(STREAM_BLOCK_SIZE, max(16, triton.next_power_of_2(spatial_size)))
        num_warps = _select_num_warps(BLOCK_SIZE)
        _group_norm_backward_small_kernel[(batch_size, num_groups)](
            X_c,
            X_c.stride(0),
            X_c.stride(1),
            w_ptr,
            Mean,
            Mean.stride(0),
            Mean.stride(1),
            RSTD,
            DX,
            DW_fp32,
            DB_fp32,
            dY,
            spatial_size,
            channels_per_group,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=has_weight,
            HAS_BIAS=has_bias,
            SINGLE_TILE=(spatial_size <= BLOCK_SIZE),
            num_warps=num_warps,
        )

    if DWB_fp32 is not None and W.dtype == B.dtype:
        if W.dtype != torch.float32:
            DWB_out = DWB_fp32.to(W.dtype)
            DW, DB = DWB_out[0], DWB_out[1]
        else:
            DW, DB = DW_fp32, DB_fp32
    else:
        DW = DW_fp32.to(W.dtype) if has_weight else None
        DB = DB_fp32.to(B.dtype) if has_bias else None

    # Return tensors in the original shape
    return DX.view(*shape), DW, DB


class LigerGroupNormFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        X,
        affine_scaling_weight,
        affine_shifting_bias,
        num_channels,
        num_groups,
        eps,
    ):
        Y, X, Mean, RSTD, BLOCK_SIZE = group_norm_forward(
            X,
            num_channels,
            num_groups,
            affine_scaling_weight,
            affine_shifting_bias,
            eps,
        )
        ctx.num_channels = num_channels
        ctx.num_groups = num_groups
        ctx.save_for_backward(X, affine_scaling_weight, affine_shifting_bias, Mean, RSTD)
        return Y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        X, W, B, Mean, RSTD = ctx.saved_tensors
        DX, DW, DB = group_norm_backward(dY, X, W, B, Mean, RSTD, ctx.num_channels, ctx.num_groups)
        return DX, DW, DB, None, None, None
