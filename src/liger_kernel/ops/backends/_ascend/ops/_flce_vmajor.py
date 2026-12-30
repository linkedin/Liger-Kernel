"""V-major 3-GEMM fused linear cross-entropy fast path for Ascend NPU.

Architecture overview:
  - Forward writes logits directly in V-major [Vp, M] row-major layout
    (``W[k0:k1] @ X.T``), avoiding non-contiguous ``transA`` in ``dW``.
  - Fixed-shift ``m = 0`` single-pass Triton kernel computes ``exp(z)`` in-place,
    accumulates partial ``sum(exp(z))``, and tracks per-column ``absmax(|z|)``
    in 1D registers (no target gather, no label-smoothing sum_z inside the
    tile loop — both run once on the vector stream overlapped under ``fwd[0]``).
  - A single vectorized merge kernel produces ``lse``, row loss, optional
    ``z_loss``, unified 1D ``coeff[M]`` (independent of V-part ``p``), and a
    per-block extreme-logit flag.
  - A stream-only ``s_vec`` read of ``bad_flag`` checks ``max(|z|) > 20`` or
    NaN/Inf on every call with zero cross-iteration caching; when triggered,
    the call transparently recomputes via an exact fp32-logits chunked path.
  - Respects ``x_req_grad`` and ``w_req_grad`` independently to skip unused
    ``dX`` / ``dW`` GEMMs.
  - Only stateless per-device runtime handles (worker stream + event pool) are
    reused across calls.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_DEFAULT_ABSMAX_LIMIT = float(os.environ.get("LIGER_ASCEND_FLCE_ABSMAX_LIMIT", "20.0"))
_DEFAULT_TARGET_LOGITS_BYTES = 2_500_000_000
_MIN_DEFAULT_BT = 2048
_MIN_DEFAULT_V = 8192

# Stateless per-device runtime handles only (no tensor/result/guard caches).
_HANDLE_CACHE: dict[tuple[int, int], tuple] = {}


def _get_stream_events(device: torch.device, P: int):
    dev_idx = device.index if device.index is not None else torch.npu.current_device()
    key = (dev_idx, P)
    entry = _HANDLE_CACHE.get(key)
    if entry is None:
        s_vec = torch.npu.Stream(device=device)
        ev_init = torch.npu.Event()
        ev_fwd = [torch.npu.Event() for _ in range(P)]
        ev_vec = [torch.npu.Event() for _ in range(P)]
        ev_coeff = torch.npu.Event()
        ev_gx = torch.npu.Event()
        ev_dw = [torch.npu.Event() for _ in range(P)]
        ev_final = torch.npu.Event()
        entry = (s_vec, ev_init, ev_fwd, ev_vec, ev_coeff, ev_gx, ev_dw, ev_final)
        _HANDLE_CACHE[key] = entry
    return entry


def _detect_ub_bytes() -> int:
    env_bits = os.getenv("ASCEND_UB_CAPACITY_BITS")
    if env_bits:
        try:
            bits = int(env_bits)
            if bits > 0:
                return bits // 8
        except ValueError:
            pass
    try:
        from liger_kernel.ops.backends._ascend.ub_manager import get_ub_manager

        return int(get_ub_manager().ub_capacity_bits) // 8
    except Exception:
        # Conservative fallback: 192 KiB only if explicitly known; default safe 128 KiB.
        return 128 * 1024


def _select_tile_cfg(ub_bytes: int) -> tuple[int, int, int]:
    """Return (vm_segs, block_m, block_r) safely fitting the device UB."""
    if ub_bytes >= 192 * 1024:
        return 4, 256, 32
    return 4, 128, 16


def _select_chunk_and_split_k(N: int, V: int) -> tuple[int, int]:
    """Pick chunk_size dynamically so transient logits stay ~<= 2.5 GB."""
    raw_chunk = _DEFAULT_TARGET_LOGITS_BYTES // max(1, 2 * V)
    aligned = (raw_chunk // 256) * 256
    chunk = min(8192, max(1024, aligned))
    if N < chunk:
        chunk = N
    # P=3 gives the best sustained speed + lowest N=16384 workspace on 910B2.
    # For smaller V, reduce P to avoid tiny GEMM tiles.
    if V >= 65536:
        split_k = 3
    elif V >= 16384:
        split_k = 2
    else:
        split_k = 1
    return max(1, chunk), split_k


def _part_bounds(V: int, P: int) -> list[tuple[int, int]]:
    if P <= 1 or V < 4 * P:
        return [(0, V)]
    base = V // P
    return [(i * base, V if i == P - 1 else (i + 1) * base) for i in range(P)]


def can_use_vmajor_fast_path(
    _input: torch.Tensor,
    weight: torch.Tensor,
    bias,
    ce_weight,
    reduction: str,
    softcap,
    accum_dtype,
    use_token_scaling: bool,
    return_token_accuracy: bool,
    return_predicted_tokens: bool,
) -> bool:
    mode = os.environ.get("LIGER_ASCEND_FLCE_VMAJOR", "auto").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return False
    if (
        _input.dim() != 2
        or weight.dim() != 2
        or _input.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or bias is not None
        or ce_weight is not None
        or softcap is not None
        or reduction not in ("mean", "sum")
        or accum_dtype is not None
        or use_token_scaling
        or return_token_accuracy
        or return_predicted_tokens
    ):
        return False
    if mode in ("1", "true", "on", "yes"):
        return True
    BT = int(_input.shape[0])
    V = int(weight.shape[0])
    return V >= _MIN_DEFAULT_V and BT >= _MIN_DEFAULT_BT


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _col_sum_bf16_part_kernel(
    mat_ptr,
    out_ptr,
    R,
    H,
    rows_per_chunk,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    ci = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    r_start = ci * rows_per_chunk
    r_end = tl.minimum(r_start + rows_per_chunk, R)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for r0 in range(r_start, r_end, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        rmask = offs_r < r_end
        mask = rmask[:, None] & hmask[None, :]
        off = offs_r[:, None].to(tl.int64) * H + offs_h[None, :]
        v = tl.load(mat_ptr + off, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(v, axis=0)
    tl.store(out_ptr + ci.to(tl.int64) * H + offs_h, acc, mask=hmask)


@triton.jit
def _weighted_col_sum_bf16_part_kernel(
    mat_ptr,
    weight_ptr,
    out_ptr,
    R,
    H,
    rows_per_chunk,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    ci = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    r_start = ci * rows_per_chunk
    r_end = tl.minimum(r_start + rows_per_chunk, R)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for r0 in range(r_start, r_end, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        rmask = offs_r < r_end
        wt = tl.load(weight_ptr + offs_r, mask=rmask, other=0.0)
        mask = rmask[:, None] & hmask[None, :]
        off = offs_r[:, None].to(tl.int64) * H + offs_h[None, :]
        v = tl.load(mat_ptr + off, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(v * wt[:, None], axis=0)
    tl.store(out_ptr + ci.to(tl.int64) * H + offs_h, acc, mask=hmask)


@triton.jit
def _target_sumz_kernel(
    x_ptr,
    w_ptr,
    sumw_ptr,
    targets_ptr,
    tgt_out_ptr,
    sumz_out_ptr,
    M,
    H,
    V,
    ignore_index,
    HAS_LS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    tgt = tl.load(targets_ptr + row)
    valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < V)
    safe_tgt = tl.where(valid, tgt, 0).to(tl.int64)
    x_row = row.to(tl.int64) * H
    w_row = safe_tgt * H
    acc_t = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_s = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        xv = tl.load(x_ptr + x_row + offs, mask=mask, other=0.0).to(tl.float32)
        if valid:
            wv = tl.load(w_ptr + w_row + offs, mask=mask, other=0.0).to(tl.float32)
            acc_t += xv * wv
        if HAS_LS:
            sw = tl.load(sumw_ptr + offs, mask=mask, other=0.0)
            acc_s += xv * sw
    tl.store(tgt_out_ptr + row, tl.where(valid, tl.sum(acc_t, axis=0), 0.0))
    if HAS_LS:
        tl.store(sumz_out_ptr + row, tl.sum(acc_s, axis=0))


@triton.jit
def _exp_absmax_vm_kernel(
    logitsT_ptr,
    s_scrap_ptr,
    am_scrap_ptr,
    Vp,
    M,
    seg_len,
    row_stride,
    MASKED: tl.constexpr,
    I32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    mb = tl.program_id(0)
    si = tl.program_id(1)
    cols = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    if MASKED:
        cmask = cols < M
    v_start = si * seg_len
    v_end = tl.minimum(v_start + seg_len, Vp)
    s2 = tl.zeros((BLOCK_R, BLOCK_M), dtype=tl.float32)
    am = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for v0 in range(v_start, v_end, BLOCK_R):
        offs_v = v0 + tl.arange(0, BLOCK_R)
        if MASKED:
            mask = (offs_v < v_end)[:, None] & cmask[None, :]
            if I32:
                off = offs_v[:, None] * M + cols[None, :]
            else:
                off = offs_v[:, None].to(tl.int64) * M + cols[None, :]
            z = tl.load(logitsT_ptr + off, mask=mask, other=0.0).to(tl.float32)
            am = tl.maximum(am, tl.max(tl.abs(z), axis=0))
            e = tl.where(mask, tl.exp(z), 0.0)
            tl.store(logitsT_ptr + off, e.to(tl.bfloat16), mask=mask)
            s2 += e
        else:
            if I32:
                off = offs_v[:, None] * M + cols[None, :]
            else:
                off = offs_v[:, None].to(tl.int64) * M + cols[None, :]
            z = tl.load(logitsT_ptr + off).to(tl.float32)
            am = tl.maximum(am, tl.max(tl.abs(z), axis=0))
            e = tl.exp(z)
            tl.store(logitsT_ptr + off, e.to(tl.bfloat16))
            s2 += e
    s = tl.sum(s2, axis=0)
    off_st = si * row_stride + cols
    if MASKED:
        tl.store(s_scrap_ptr + off_st, s, mask=cmask)
        tl.store(am_scrap_ptr + off_st, am, mask=cmask)
    else:
        tl.store(s_scrap_ptr + off_st, s)
        tl.store(am_scrap_ptr + off_st, am)


@triton.jit
def _merge_coeff_flag_kernel(
    s_scrap_ptr,
    am_scrap_ptr,
    tgt_ptr,
    sumz_ptr,
    grad_ptr,
    valid_ptr,
    rloss_ptr,
    zloss_ptr,
    coeff_ptr,
    bad_flag_ptr,
    row_stride,
    M,
    one_minus_ls,
    ls_over_v,
    zw_f,
    z_scale,
    absmax_limit,
    HAS_LS: tl.constexpr,
    RETURN_Z_LOSS: tl.constexpr,
    PS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bid = tl.program_id(0)
    cols = bid * BLOCK + tl.arange(0, BLOCK)
    cmask = cols < M
    s_tot = tl.zeros((BLOCK,), dtype=tl.float32)
    am_max = tl.zeros((BLOCK,), dtype=tl.float32)
    for q in range(PS):
        off = q * row_stride + cols
        s_tot += tl.load(s_scrap_ptr + off, mask=cmask, other=0.0)
        am_max = tl.maximum(am_max, tl.load(am_scrap_ptr + off, mask=cmask, other=0.0))
    s_safe = tl.maximum(s_tot, 1.0e-30)
    lse = tl.log(s_safe)
    bad = cmask & (
        (am_max > absmax_limit)
        | (am_max != am_max)
        | (s_tot <= 0.0)
        | (s_tot != s_tot)
        | (s_tot > 1.0e37)
        | (lse != lse)
    )
    tl.store(bad_flag_ptr + bid, tl.max(bad.to(tl.int32), axis=0))

    vf = tl.load(valid_ptr + cols, mask=cmask, other=0.0)
    g = tl.load(grad_ptr + cols, mask=cmask, other=0.0)
    tgt_v = tl.load(tgt_ptr + cols, mask=cmask, other=0.0)
    z_term = zw_f * lse * lse
    row_loss = lse - one_minus_ls * tgt_v + z_term
    if HAS_LS:
        row_loss = row_loss - ls_over_v * tl.load(sumz_ptr + cols, mask=cmask, other=0.0)
    tl.store(rloss_ptr + cols, tl.where(vf > 0.0, row_loss, 0.0), mask=cmask)
    if RETURN_Z_LOSS:
        tl.store(zloss_ptr + cols, tl.where(vf > 0.0, z_term, 0.0), mask=cmask)
    c = tl.where(vf > 0.0, g * (1.0 + z_scale * lse) / s_safe, 0.0)
    tl.store(coeff_ptr + cols, c, mask=cmask)


@triton.jit
def _dx_add_kernel(aux_ptr, dx_ptr, M, H, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        av = tl.load(aux_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        dv = tl.load(dx_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + row_off + offs, (dv + av).to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_x_kernel(x_ptr, coeff_ptr, aux_ptr, M, H, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    c = tl.load(coeff_ptr + row)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        xv = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        xs = tl.where(c != 0.0, c * xv, 0.0)
        tl.store(aux_ptr + row_off + offs, xs.to(tl.bfloat16), mask=mask)


@triton.jit
def _dx_final_and_scale_x_kernel(
    aux_ptr,
    dx_ptr,
    x_ptr,
    w_ptr,
    sumw_ptr,
    coeff_ptr,
    targets_ptr,
    grad_ptr,
    M,
    H,
    V,
    ignore_index,
    one_minus_ls,
    ls_over_v,
    ACCUM: tl.constexpr,
    HAS_LS: tl.constexpr,
    WRITE_AUX: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    c = tl.load(coeff_ptr + row)
    g = tl.load(grad_ptr + row)
    tgt = tl.load(targets_ptr + row)
    valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < V)
    safe_tgt = tl.where(valid, tgt, 0).to(tl.int64)
    w_row = safe_tgt * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        av = tl.load(aux_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        if ACCUM:
            dv = tl.load(dx_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            av = dv + av
        res = tl.where(c != 0.0, c * av, 0.0)
        if valid:
            wv = tl.load(w_ptr + w_row + offs, mask=mask, other=0.0).to(tl.float32)
            res = res - g * one_minus_ls * wv
            if HAS_LS:
                res = res - g * ls_over_v * tl.load(sumw_ptr + offs, mask=mask, other=0.0)
        tl.store(dx_ptr + row_off + offs, res.to(tl.bfloat16), mask=mask)
        if WRITE_AUX:
            xv = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            xs = tl.where(c != 0.0, c * xv, 0.0)
            tl.store(aux_ptr + row_off + offs, xs.to(tl.bfloat16), mask=mask)


@triton.jit
def _dw_ls_part_kernel(dw_ptr, gx_ptr, H, ls_over_v, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    row_off = row.to(tl.int64) * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        dv = tl.load(dw_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(gx_ptr + offs, mask=mask, other=0.0)
        tl.store(dw_ptr + row_off + offs, (dv - ls_over_v * gv).to(tl.bfloat16), mask=mask)


@triton.jit
def _neg_scale_x_and_safe_tgt_kernel(
    x_ptr,
    targets_ptr,
    grad_ptr,
    out_ptr,
    safe_tgt_ptr,
    H,
    V,
    ignore_index,
    one_minus_ls,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    tgt = tl.load(targets_ptr + row)
    valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < V)
    safe_tgt = tl.where(valid, tgt, 0).to(tl.int64)
    tl.store(safe_tgt_ptr + row, safe_tgt)
    g = tl.load(grad_ptr + row)
    scale = tl.where(valid, -g * one_minus_ls, 0.0)
    row_off = row.to(tl.int64) * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        xv = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row_off + offs, (xv * scale).to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# Helpers & exact FP32-logits fallback
# ---------------------------------------------------------------------------


def _valid_scale_mask(targets: torch.Tensor, ignore_index: int, V: int, reduction: str):
    valid_b = (targets != ignore_index) & (targets >= 0) & (targets < V)
    valid_f = valid_b.to(torch.float32)
    n_valid = valid_f.sum()
    if reduction == "mean":
        inv_scale = torch.where(
            n_valid > 0,
            1.0 / torch.clamp(n_valid, min=1.0),
            torch.zeros_like(n_valid),
        )
    else:
        inv_scale = torch.ones_like(n_valid)
    return valid_b, valid_f, inv_scale


def _col_sum_bf16(mat: torch.Tensor, out: torch.Tensor, rows_per_chunk: int = 4096):
    R, H = mat.shape
    n_chunks = max(1, (R + rows_per_chunk - 1) // rows_per_chunk)
    part = torch.empty((n_chunks, H), dtype=torch.float32, device=mat.device)
    bh = 256 if H >= 256 else 64
    _col_sum_bf16_part_kernel[(n_chunks, triton.cdiv(H, bh))](mat, part, R, H, rows_per_chunk, BLOCK_H=bh, BLOCK_R=16)
    torch.sum(part, dim=0, out=out)


def _weighted_col_sum_bf16(mat: torch.Tensor, wt: torch.Tensor, out: torch.Tensor, rows_per_chunk: int = 2048):
    R, H = mat.shape
    n_chunks = max(1, (R + rows_per_chunk - 1) // rows_per_chunk)
    part = torch.empty((n_chunks, H), dtype=torch.float32, device=mat.device)
    bh = 256 if H >= 256 else 64
    _weighted_col_sum_bf16_part_kernel[(n_chunks, triton.cdiv(H, bh))](
        mat, wt, part, R, H, rows_per_chunk, BLOCK_H=bh, BLOCK_R=16
    )
    torch.sum(part, dim=0, out=out)


def _fp32_logits_core(
    x: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    ls: float,
    zw: float,
    ignore_index: int,
    reduction: str,
    return_z_loss: bool,
    x_req_grad: bool,
    w_req_grad: bool,
):
    N, H = x.shape
    V = w.shape[0]
    device = x.device
    in_dtype = x.dtype
    if N == 0:
        loss = torch.zeros((), dtype=torch.float32, device=device)
        z_loss = torch.zeros((), dtype=torch.float32, device=device) if return_z_loss else None
        dX = torch.empty((0, H), dtype=in_dtype, device=device) if x_req_grad else None
        dW = torch.zeros((V, H), dtype=w.dtype, device=device) if w_req_grad else None
        return loss, z_loss, dX, dW

    valid_b, valid_f, inv_scale = _valid_scale_mask(targets, ignore_index, V, reduction)
    grad_row = valid_f * inv_scale
    safe_targets = torch.where(valid_b, targets, torch.zeros_like(targets))

    dX = torch.empty((N, H), dtype=in_dtype, device=device) if x_req_grad else None
    dW = torch.zeros((V, H), dtype=w.dtype, device=device) if w_req_grad else None
    loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    z_sum = torch.zeros((), dtype=torch.float32, device=device) if return_z_loss else None
    w_fp32_t = w.t().to(torch.float32)
    v_float = float(V)
    chunk = 2048

    for s0 in range(0, N, chunk):
        s1 = min(s0 + chunk, N)
        xc = x[s0:s1]
        vf = valid_f[s0:s1]
        g_row = grad_row[s0:s1]

        p = torch.matmul(xc.to(torch.float32), w_fp32_t)
        tgt = p.gather(1, safe_targets[s0:s1].unsqueeze(1)).squeeze(1)
        row_max = p.amax(dim=-1)
        sum_logits = p.sum(dim=-1) if ls != 0.0 else None
        p.sub_(row_max.unsqueeze(1))
        p.exp_()
        row_sum = p.sum(dim=-1)
        lse = row_max + torch.log(row_sum)

        row_loss = (1.0 - ls) * (lse - tgt)
        if ls != 0.0:
            row_loss = row_loss + ls * (lse - sum_logits / v_float)
        if zw != 0.0:
            z_row = zw * lse * lse
            row_loss = row_loss + z_row
            if return_z_loss:
                z_sum = z_sum + (z_row * vf).sum()
        loss_sum = loss_sum + (row_loss * vf).sum()

        if x_req_grad or w_req_grad:
            z_coeff = 1.0 + 2.0 * zw * lse
            row_factor = g_row * z_coeff / row_sum
            p.mul_(row_factor.unsqueeze(1))
            if ls != 0.0:
                p.add_((-(ls / v_float) * g_row).unsqueeze(1))
            p.scatter_add_(1, safe_targets[s0:s1].unsqueeze(1), (-(1.0 - ls) * g_row).unsqueeze(1))
            dlogits = p.to(in_dtype)
            del p
            if x_req_grad:
                torch.mm(dlogits, w, out=dX[s0:s1])
            if w_req_grad:
                dw_c = torch.mm(dlogits.t(), xc)
                dW.add_(dw_c)
                del dw_c
            del dlogits
        else:
            del p

    del w_fp32_t
    if reduction == "mean":
        loss = loss_sum * inv_scale
        z_loss = (z_sum * inv_scale) if return_z_loss else None
    else:
        loss = loss_sum
        z_loss = z_sum if return_z_loss else None
    return loss, z_loss, dX, dW


def _launch_exp_absmax(logits_T, s_slice, am_slice, Vp, M, seg_len, buf_rows, S, bm, br, use_i32):
    masked = not ((M % bm == 0) and (seg_len * S == Vp) and (seg_len % br == 0))
    _exp_absmax_vm_kernel[(triton.cdiv(M, bm), S)](
        logits_T,
        s_slice,
        am_slice,
        Vp,
        M,
        seg_len,
        buf_rows,
        MASKED=masked,
        I32=use_i32,
        BLOCK_M=bm,
        BLOCK_R=br,
    )


def vmajor_fused_linear_cross_entropy_forward(
    _input: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    return_z_loss: bool = False,
    x_req_grad: bool = True,
    w_req_grad: bool = True,
):
    x = _input if _input.is_contiguous() else _input.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    targets = target if target.dtype == torch.int64 else target.to(torch.int64)
    if not targets.is_contiguous():
        targets = targets.contiguous()

    N, H = x.shape
    V = w.shape[0]
    device = x.device
    in_dtype = x.dtype
    ls = float(label_smoothing)
    zw = float(lse_square_scale)
    has_ls = ls != 0.0
    need_grad = x_req_grad or w_req_grad
    ignore_index = int(ignore_index)

    if N == 0:
        return _fp32_logits_core(x, w, targets, ls, zw, ignore_index, reduction, return_z_loss, x_req_grad, w_req_grad)

    chunk, split_k = _select_chunk_and_split_k(N, V)
    bounds = _part_bounds(V, split_k)
    P = len(bounds)
    S, bm, br = _select_tile_cfg(_detect_ub_bytes())
    PS = P * S
    buf_rows = min(chunk, N)
    max_kw = max(k1 - k0 for (k0, k1) in bounds)
    bh = 1024 if H >= 1024 else (256 if H >= 256 else 64)
    merge_block = 256
    n_merge_blocks = triton.cdiv(buf_rows, merge_block)

    dX = torch.empty((N, H), dtype=in_dtype, device=device) if x_req_grad else None
    dW_store = torch.empty((V, H), dtype=w.dtype, device=device) if w_req_grad else None
    aux_flat = torch.empty((buf_rows * H,), dtype=in_dtype, device=device) if need_grad else None
    parts_T_flat = [torch.empty(((k1 - k0) * buf_rows,), dtype=in_dtype, device=device) for (k0, k1) in bounds]
    s_scrap = torch.empty((PS, buf_rows), dtype=torch.float32, device=device)
    am_scrap = torch.empty((PS, buf_rows), dtype=torch.float32, device=device)
    tgt_val = torch.empty((buf_rows,), dtype=torch.float32, device=device)
    sumz = torch.empty((buf_rows,), dtype=torch.float32, device=device) if has_ls else tgt_val
    coeff = torch.empty((buf_rows,), dtype=torch.float32, device=device)
    rloss_all = torch.empty((N,), dtype=torch.float32, device=device)
    zloss_all = torch.empty((N,), dtype=torch.float32, device=device) if return_z_loss else rloss_all
    bad_flag = torch.empty((n_merge_blocks,), dtype=torch.int32, device=device)
    sumw = torch.empty((H,), dtype=torch.float32, device=device) if has_ls else coeff
    gx = torch.empty((H,), dtype=torch.float32, device=device) if (has_ls and w_req_grad) else None
    safe_tc_buf = torch.empty((buf_rows,), dtype=torch.int64, device=device) if w_req_grad else None
    valid_f = None
    inv_scale = None
    grad_row = None
    dw_tmp = None

    v_float = float(V)
    ls_over_v = ls / v_float
    one_minus_ls = 1.0 - ls
    z_scale = 2.0 * zw
    num_chunks = (N + chunk - 1) // chunk

    s_cube = torch.npu.current_stream(device)
    s_vec, ev_init, ev_fwd, ev_vec, ev_coeff, ev_gx, ev_dw, ev_final = _get_stream_events(device, P)
    ev_init.record(s_cube)

    need_fallback = False
    first_vec = True
    for ci, s0 in enumerate(range(0, N, chunk)):
        s1 = min(s0 + chunk, N)
        M = s1 - s0
        xc = x[s0:s1]
        tc = targets[s0:s1]
        rloss_c = rloss_all[s0:s1]
        zloss_c = zloss_all[s0:s1] if return_z_loss else rloss_c
        aux = aux_flat[: M * H].view(M, H) if need_grad else None
        parts_T = [
            parts_T_flat[p][: (bounds[p][1] - bounds[p][0]) * M].view(bounds[p][1] - bounds[p][0], M) for p in range(P)
        ]
        chunk_first = ci == 0
        chunk_last = ci == num_chunks - 1
        n_mb = triton.cdiv(M, merge_block)

        # 1) Queue all fwd GEMMs on s_cube immediately.
        with torch.npu.stream(s_cube):
            for p in range(P):
                k0, k1 = bounds[p]
                torch.mm(w[k0:k1], xc.t(), out=parts_T[p])
                ev_fwd[p].record(s_cube)

        # 2) Queue overlapped vector work on s_vec (mask + sumw + target/sumz under fwd[0]).
        with torch.npu.stream(s_vec):
            if first_vec:
                s_vec.wait_event(ev_init)
                first_vec = False
                _, valid_f, inv_scale = _valid_scale_mask(targets, ignore_index, V, reduction)
                grad_row = (valid_f * inv_scale).contiguous()
                if has_ls:
                    _col_sum_bf16(w, sumw, rows_per_chunk=4096)
            valid_c = valid_f[s0:s1]
            grad_c = grad_row[s0:s1]
            _target_sumz_kernel[(M,)](xc, w, sumw, tc, tgt_val, sumz, M, H, V, ignore_index, HAS_LS=has_ls, BLOCK_H=bh)
            for p in range(P):
                k0, k1 = bounds[p]
                Vp = k1 - k0
                seg_len = (Vp + S - 1) // S
                use_i32 = (Vp * M) < (1 << 31)
                s_vec.wait_event(ev_fwd[p])
                try:
                    _launch_exp_absmax(
                        parts_T[p],
                        s_scrap[p * S : (p + 1) * S],
                        am_scrap[p * S : (p + 1) * S],
                        Vp,
                        M,
                        seg_len,
                        buf_rows,
                        S,
                        bm,
                        br,
                        use_i32,
                    )
                except Exception:
                    # Safe fallback to smaller tile if UB overflows on unusual device.
                    _launch_exp_absmax(
                        parts_T[p],
                        s_scrap[p * S : (p + 1) * S],
                        am_scrap[p * S : (p + 1) * S],
                        Vp,
                        M,
                        seg_len,
                        buf_rows,
                        S,
                        128,
                        16,
                        use_i32,
                    )
                ev_vec[p].record(s_vec)
            _merge_coeff_flag_kernel[(n_mb,)](
                s_scrap,
                am_scrap,
                tgt_val,
                sumz,
                grad_c,
                valid_c,
                rloss_c,
                zloss_c,
                coeff,
                bad_flag,
                buf_rows,
                M,
                one_minus_ls,
                ls_over_v,
                zw,
                z_scale,
                _DEFAULT_ABSMAX_LIMIT,
                HAS_LS=has_ls,
                RETURN_Z_LOSS=return_z_loss,
                PS=PS,
                BLOCK=merge_block,
            )
            ev_coeff.record(s_vec)
            if has_ls and w_req_grad and chunk_last:
                _weighted_col_sum_bf16(x, grad_row, gx, rows_per_chunk=2048)
                ev_gx.record(s_vec)

        # 3) Backward GEMMs on s_cube (only what requires_grad asks for).
        if need_grad:
            with torch.npu.stream(s_cube):
                if x_req_grad:
                    if P == 1:
                        k0, k1 = bounds[0]
                        s_cube.wait_event(ev_vec[0])
                        s_cube.wait_event(ev_coeff)
                        torch.mm(parts_T[0].t(), w[k0:k1], out=aux)
                        _dx_final_and_scale_x_kernel[(M,)](
                            aux,
                            dX[s0:s1],
                            xc,
                            w,
                            sumw,
                            coeff,
                            tc,
                            grad_c,
                            M,
                            H,
                            V,
                            ignore_index,
                            one_minus_ls,
                            ls_over_v,
                            ACCUM=False,
                            HAS_LS=has_ls,
                            WRITE_AUX=w_req_grad,
                            BLOCK_H=bh,
                        )
                    else:
                        k0, k1 = bounds[0]
                        s_cube.wait_event(ev_vec[0])
                        torch.mm(parts_T[0].t(), w[k0:k1], out=dX[s0:s1])
                        for p in range(1, P - 1):
                            k0, k1 = bounds[p]
                            s_cube.wait_event(ev_vec[p])
                            torch.mm(parts_T[p].t(), w[k0:k1], out=aux)
                            _dx_add_kernel[(M,)](aux, dX[s0:s1], M, H, BLOCK_H=bh)
                        k0, k1 = bounds[P - 1]
                        s_cube.wait_event(ev_vec[P - 1])
                        s_cube.wait_event(ev_coeff)
                        torch.mm(parts_T[P - 1].t(), w[k0:k1], out=aux)
                        _dx_final_and_scale_x_kernel[(M,)](
                            aux,
                            dX[s0:s1],
                            xc,
                            w,
                            sumw,
                            coeff,
                            tc,
                            grad_c,
                            M,
                            H,
                            V,
                            ignore_index,
                            one_minus_ls,
                            ls_over_v,
                            ACCUM=True,
                            HAS_LS=has_ls,
                            WRITE_AUX=w_req_grad,
                            BLOCK_H=bh,
                        )
                elif w_req_grad:
                    s_cube.wait_event(ev_coeff)
                    _scale_x_kernel[(M,)](xc, coeff, aux, M, H, BLOCK_H=bh)

                if w_req_grad:
                    for p in range(P):
                        k0, k1 = bounds[p]
                        kw = k1 - k0
                        if not x_req_grad:
                            s_cube.wait_event(ev_vec[p])
                        if chunk_first:
                            torch.mm(parts_T[p], aux, out=dW_store[k0:k1])
                        else:
                            if dw_tmp is None:
                                dw_tmp = torch.empty((max_kw, H), dtype=w.dtype, device=device)
                            tmp = dw_tmp[:kw]
                            torch.mm(parts_T[p], aux, out=tmp)
                            dW_store[k0:k1].add_(tmp)
                        if has_ls and chunk_last:
                            ev_dw[p].record(s_cube)

        # 4) Honest per-chunk extreme-logit check on s_vec ONLY (stream-only sync).
        with torch.npu.stream(s_vec):
            bad_val = int(bad_flag[:n_mb].max().item())
        if bad_val != 0:
            need_fallback = True
            break

        if has_ls and w_req_grad and chunk_last:
            with torch.npu.stream(s_vec):
                s_vec.wait_event(ev_gx)
                for p in range(P):
                    k0, k1 = bounds[p]
                    s_vec.wait_event(ev_dw[p])
                    _dw_ls_part_kernel[(k1 - k0,)](dW_store[k0:k1], gx, H, ls_over_v, BLOCK_H=bh)

    if need_fallback:
        torch.npu.synchronize()
        del parts_T_flat, aux_flat, s_scrap, am_scrap, tgt_val, sumz
        del coeff, rloss_all, zloss_all, bad_flag, sumw, gx, safe_tc_buf, dw_tmp, dX, dW_store
        return _fp32_logits_core(x, w, targets, ls, zw, ignore_index, reduction, return_z_loss, x_req_grad, w_req_grad)

    with torch.npu.stream(s_vec):
        ev_final.record(s_vec)
    s_cube.wait_event(ev_final)

    if w_req_grad:
        for r0 in range(0, N, buf_rows):
            r1 = min(r0 + buf_rows, N)
            m = r1 - r0
            neg_delta = aux_flat[: m * H].view(m, H)
            safe_tc = safe_tc_buf[:m]
            _neg_scale_x_and_safe_tgt_kernel[(m,)](
                x[r0:r1],
                targets[r0:r1],
                grad_row[r0:r1],
                neg_delta,
                safe_tc,
                H,
                V,
                ignore_index,
                one_minus_ls,
                BLOCK_H=bh,
            )
            dW_store.index_add_(0, safe_tc, neg_delta)

    loss_sum = rloss_all.sum()
    loss = loss_sum * inv_scale if reduction == "mean" else loss_sum
    if return_z_loss:
        z_sum = zloss_all.sum()
        z_loss = z_sum * inv_scale if reduction == "mean" else z_sum
    else:
        z_loss = None

    del parts_T_flat, aux_flat, s_scrap, am_scrap, tgt_val, sumz
    del coeff, rloss_all, zloss_all, bad_flag, sumw, gx, safe_tc_buf, dw_tmp
    return loss, z_loss, dX, dW_store


def vmajor_fused_linear_cross_entropy_backward(ctx, grad_output):
    dX, dW = ctx.saved_tensors
    x_req = ctx.x_req_grad
    w_req = ctx.w_req_grad
    if not x_req:
        dX = None
    if not w_req:
        dW = None

    if grad_output is not None and (dX is not None or dW is not None):
        if grad_output.numel() == 1:
            gval = (
                float(grad_output.item())
                if grad_output.dtype == torch.float32
                else float(grad_output.detach().to(torch.float32).reshape(-1)[0].item())
            )
            if gval != 1.0:
                if dX is not None:
                    dX = dX.mul(gval)
                if dW is not None:
                    dW = dW.mul(gval)
        else:
            g_cast = grad_output.to((dX if dX is not None else dW).dtype)
            if dX is not None:
                dX = dX.mul(g_cast)
            if dW is not None:
                dW = dW.mul(g_cast)

    return (
        dX,
        dW,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,  # ce_impl
        None,  # ce_mode
    )
