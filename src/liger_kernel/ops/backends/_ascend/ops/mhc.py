"""Ascend NPU implementation of Manifold-Constrained Hyper-Connections (mHC).

Decouples Cube matmul (torch.mm) from pure-Vector Triton kernels to avoid
mixed Cube+Vector compilation hangs in CANN bishengir-compile, eliminates
all tl.atomic_add and torch.zeros bottlenecks via per-core partial reductions
and row-owner C-loops, uses runtime dimensions with int64 offset widening
(#1600 / #1641), and writes outputs directly in target dtypes.
"""

import math

from typing import Any
from typing import Optional
from typing import Tuple
from typing import Union

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous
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

_NPU_CORES = None


def _get_cores() -> int:
    global _NPU_CORES
    if _NPU_CORES is None:
        _NPU_CORES = get_npu_core_count()
    return _NPU_CORES


_DIRECT_LAUNCH_OK = _GET_RAW_STREAM is not None
_IS_CAPTURING = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
_PRE_FWD_CACHE: dict = {}
_PRE_BWD_CACHE: dict = {}
_POST_RES_FWD_CACHE: dict = {}
_POST_RES_BWD_CACHE: dict = {}
_PRE_FWD_FAST: dict = {}
_PRE_BWD_FAST: dict = {}


def _disable_direct_launch() -> None:
    global _DIRECT_LAUNCH_OK
    _DIRECT_LAUNCH_OK = False


def _get_launcher_and_pm(ck: Any) -> Tuple[Any, Any, dict, Optional[Tuple[int, ...]]]:
    pm = ck.metadata._asdict() if hasattr(ck.metadata, "_asdict") else dict(ck.metadata)
    src = ck.run.src
    arg_names = list(src.fn.arg_names)
    sig_indices = tuple(arg_names.index(k) if isinstance(k, str) else k for k in src.signature.keys())
    if sig_indices == tuple(range(len(arg_names))):
        sig_indices = None
    return ck.run.launch, ck.function, pm, sig_indices


def _raw_stream(device_idx: int) -> int:
    return int(_GET_RAW_STREAM(device_idx))


def _can_direct() -> bool:
    return _DIRECT_LAUNCH_OK and (_IS_CAPTURING is None or not _IS_CAPTURING())


# ---------------------------------------------------------------------------
# Pure-Vector RMSNorm + Scale (Coefficients Forward) & Residual GradX (Backward)
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_rms_invr_scale_kernel_npu(
    x_ptr,
    z_ptr,
    mix_ptr,
    invr_ptr,
    N,
    K,
    M,
    stride_xn,
    stride_xk,
    stride_zn,
    stride_zm,
    stride_mn,
    stride_mm,
    eps,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Compute invr = rsqrt(mean(x^2) + eps) and scale mix = z * invr per token."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    k_inv = 1.0 / K
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    for n in tl.range(pid, N, num_progs):
        n_i64 = n.to(tl.int64)
        x_row = x_ptr + n_i64 * stride_xn
        sumsq = 0.0
        for k0 in tl.range(0, K, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            xv = tl.load(x_row + k_offs.to(tl.int64) * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
            sumsq += tl.sum(xv * xv, axis=0)
        invr_val = tl.rsqrt(sumsq * k_inv + eps)
        tl.store(invr_ptr + n_i64, invr_val)

        z_vals = tl.load(
            z_ptr + n_i64 * stride_zn + m_offs.to(tl.int64) * stride_zm,
            mask=m_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            mix_ptr + n_i64 * stride_mn + m_offs.to(tl.int64) * stride_mm,
            z_vals * invr_val,
            mask=m_mask,
        )


def mhc_mm_norm_fwd(
    x: torch.Tensor,
    phi: torch.Tensor,
    eps: float,
    *,
    out_mix: Optional[torch.Tensor] = None,
    out_invr: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous() and phi.is_contiguous()
    N, K = x.shape
    _, M = phi.shape

    if x.dtype == torch.bfloat16 and phi.dtype == torch.bfloat16:
        z = torch.mm(x, phi).to(torch.float32)
    else:
        z = torch.mm(x.float(), phi.float())

    if out_mix is None:
        out_mix = torch.empty((N, M), device=x.device, dtype=torch.float32)
    if out_invr is None:
        out_invr = torch.empty((N,), device=x.device, dtype=torch.float32)

    block_k = min(2048, max(64, triton.next_power_of_2(K)))
    block_m = max(16, triton.next_power_of_2(M))
    grid = (min(N, _get_cores()),)
    _mhc_rms_invr_scale_kernel_npu[grid](
        x,
        z,
        out_mix,
        out_invr,
        N,
        K,
        M,
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        out_mix.stride(0),
        out_mix.stride(1),
        float(eps),
        BLOCK_K=block_k,
        BLOCK_M=block_m,
    )
    return out_mix, out_invr


@triton.jit
def _mhc_add_rms_grad_x_kernel_npu(
    dx_mm_ptr,
    x_ptr,
    factor_ptr,
    grad_x_ptr,
    N,
    K,
    stride_dxn,
    stride_dxk,
    stride_xn,
    stride_xk,
    stride_gxn,
    stride_gxk,
    BLOCK_K: tl.constexpr,
):
    """Compute grad_x = (dx_mm + x * factor[:, None]).to(grad_x.dtype)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    k_tiles = tl.cdiv(K, BLOCK_K)
    total_tiles = N * k_tiles

    for tile_id in tl.range(pid, total_tiles, num_progs):
        n = tile_id // k_tiles
        kid = tile_id % k_tiles
        n_i64 = n.to(tl.int64)
        k_offs = kid * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        k_i64 = k_offs.to(tl.int64)

        fac = tl.load(factor_ptr + n_i64).to(tl.float32)
        dxv = tl.load(dx_mm_ptr + n_i64 * stride_dxn + k_i64 * stride_dxk, mask=k_mask, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + n_i64 * stride_xn + k_i64 * stride_xk, mask=k_mask, other=0.0).to(tl.float32)
        out = dxv + xv * fac
        tl.store(
            grad_x_ptr + n_i64 * stride_gxn + k_i64 * stride_gxk,
            out.to(grad_x_ptr.dtype.element_ty),
            mask=k_mask,
        )


def mhc_mm_norm_bwd(
    x: torch.Tensor,
    phi: torch.Tensor,
    mix: torch.Tensor,
    invr: torch.Tensor,
    grad_mix: torch.Tensor,
    *,
    grad_z: Optional[torch.Tensor] = None,
    factor: Optional[torch.Tensor] = None,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_phi: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert (
        x.is_contiguous()
        and phi.is_contiguous()
        and mix.is_contiguous()
        and invr.is_contiguous()
        and grad_mix.is_contiguous()
    )
    N, K = x.shape

    if grad_z is None:
        grad_z = grad_mix * invr.unsqueeze(-1)
    if factor is None:
        g_acc = (grad_mix * mix).sum(dim=-1)
        factor = -(g_acc * invr * invr) / K

    if x.dtype == torch.bfloat16 and phi.dtype == torch.bfloat16:
        gz_bf16 = grad_z.to(torch.bfloat16)
        grad_phi_calc = torch.mm(x.t(), gz_bf16)
        dx_mm = torch.mm(gz_bf16, phi.t())
    else:
        grad_phi_calc = torch.mm(x.float().t(), grad_z)
        if grad_phi_calc.dtype != phi.dtype:
            grad_phi_calc = grad_phi_calc.to(phi.dtype)
        dx_mm = torch.mm(grad_z, phi.float().t())

    if out_grad_phi is not None:
        out_grad_phi.copy_(grad_phi_calc)
        grad_phi = out_grad_phi
    else:
        grad_phi = grad_phi_calc

    if out_grad_x is None:
        out_grad_x = torch.empty((N, K), device=x.device, dtype=x.dtype)

    block_k = min(2048, max(64, triton.next_power_of_2(K)))
    total_tiles = N * triton.cdiv(K, block_k)
    grid = (min(total_tiles, _get_cores()),)
    _mhc_add_rms_grad_x_kernel_npu[grid](
        dx_mm,
        x,
        factor,
        out_grad_x,
        N,
        K,
        dx_mm.stride(0),
        dx_mm.stride(1),
        x.stride(0),
        x.stride(1),
        out_grad_x.stride(0),
        out_grad_x.stride(1),
        BLOCK_K=block_k,
    )
    return out_grad_x, grad_phi


# ---------------------------------------------------------------------------
# Vectorized Split + Sinkhorn Forward & Backward
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_split_sinkhorn_fwd_kernel_npu(
    mix_ptr,
    b_ptr,
    hpre_ptr,
    hpost_ptr,
    hres_ptr,
    hist_ptr,
    N,
    HC: tl.constexpr,
    stride_mn,
    stride_mm,
    stride_hp_n,
    stride_hp_h,
    stride_hq_n,
    stride_hq_h,
    stride_hr_n,
    stride_hr_i,
    stride_hr_j,
    stride_hn,
    stride_ht,
    stride_hi,
    stride_hj,
    alpha_pre_ptr,
    alpha_post_ptr,
    alpha_res_ptr,
    pre_eps,
    sinkhorn_eps,
    post_mult,
    TMAX,
    BLOCK_N: tl.constexpr,
    STORE_HIST: tl.constexpr,
):
    """Vectorized BLOCK_N tokens per step for split + Sinkhorn forward."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    alpha_pre = tl.load(alpha_pre_ptr).to(tl.float32)
    alpha_post = tl.load(alpha_post_ptr).to(tl.float32)
    alpha_res = tl.load(alpha_res_ptr).to(tl.float32)

    j = tl.arange(0, HC)
    b_pre = tl.load(b_ptr + j).to(tl.float32)
    b_post = tl.load(b_ptr + HC + j).to(tl.float32)

    rows = tl.arange(0, HC)[:, None]
    cols = tl.arange(0, HC)[None, :]
    flat = rows * HC + cols
    b_res = tl.load(b_ptr + 2 * HC + flat).to(tl.float32)

    n_local = tl.arange(0, BLOCK_N)
    step = num_progs * BLOCK_N

    for n0 in tl.range(pid * BLOCK_N, N, step):
        n_offs = n0 + n_local
        n_mask = n_offs < N
        n_i64 = n_offs.to(tl.int64)

        mix_pre = tl.load(
            mix_ptr + n_i64[:, None] * stride_mn + j[None, :] * stride_mm,
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        mix_post = tl.load(
            mix_ptr + n_i64[:, None] * stride_mn + (HC + j[None, :]) * stride_mm,
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        pre = tl.sigmoid(mix_pre * alpha_pre + b_pre[None, :]) + pre_eps
        post = tl.sigmoid(mix_post * alpha_post + b_post[None, :]) * post_mult

        tl.store(
            hpre_ptr + n_i64[:, None] * stride_hp_n + j[None, :] * stride_hp_h,
            pre,
            mask=n_mask[:, None],
        )
        tl.store(
            hpost_ptr + n_i64[:, None] * stride_hq_n + j[None, :] * stride_hq_h,
            post,
            mask=n_mask[:, None],
        )

        mix_res = tl.load(
            mix_ptr + n_i64[:, None, None] * stride_mn + (2 * HC + flat[None, :, :]) * stride_mm,
            mask=n_mask[:, None, None],
            other=0.0,
        ).to(tl.float32)
        logits = mix_res * alpha_res + b_res[None, :, :]

        row_max = tl.max(logits, axis=2)
        e = tl.exp(logits - row_max[:, :, None])
        row_sum = tl.sum(e, axis=2)
        mat = e / row_sum[:, :, None] + sinkhorn_eps

        col_sum = tl.sum(mat, axis=1)
        mat = mat / (col_sum[:, None, :] + sinkhorn_eps)

        if STORE_HIST:
            tl.store(
                hist_ptr
                + n_i64[:, None, None] * stride_hn
                + rows[None, :, :] * stride_hi
                + cols[None, :, :] * stride_hj,
                mat,
                mask=n_mask[:, None, None],
            )

        for t in tl.range(1, TMAX):
            row_sum = tl.sum(mat, axis=2)
            mat = mat / (row_sum[:, :, None] + sinkhorn_eps)
            col_sum = tl.sum(mat, axis=1)
            mat = mat / (col_sum[:, None, :] + sinkhorn_eps)
            if STORE_HIST:
                tl.store(
                    hist_ptr
                    + n_i64[:, None, None] * stride_hn
                    + t * stride_ht
                    + rows[None, :, :] * stride_hi
                    + cols[None, :, :] * stride_hj,
                    mat,
                    mask=n_mask[:, None, None],
                )

        tl.store(
            hres_ptr
            + n_i64[:, None, None] * stride_hr_n
            + rows[None, :, :] * stride_hr_i
            + cols[None, :, :] * stride_hr_j,
            mat,
            mask=n_mask[:, None, None],
        )


def mhc_split_sinkhorn_fwd(
    mix: torch.Tensor,
    b: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    *,
    tmax: int,
    pre_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    out_hpre: Optional[torch.Tensor] = None,
    out_hpost: Optional[torch.Tensor] = None,
    out_hres: Optional[torch.Tensor] = None,
    out_hist: Optional[torch.Tensor] = None,
    return_hist: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    assert mix.is_contiguous() and b.is_contiguous()
    N, M = mix.shape
    HC = int((math.isqrt(4 + 4 * M) - 2) // 2)
    assert HC * HC + 2 * HC == M

    if out_hpre is None:
        out_hpre = torch.empty((N, HC), device=mix.device, dtype=torch.float32)
    if out_hpost is None:
        out_hpost = torch.empty((N, HC), device=mix.device, dtype=torch.float32)
    if out_hres is None:
        out_hres = torch.empty((N, HC, HC), device=mix.device, dtype=torch.float32)
    if return_hist:
        if out_hist is None:
            out_hist = torch.empty((N, tmax, HC, HC), device=mix.device, dtype=torch.float32)
    else:
        if out_hist is None:
            out_hist = torch.empty((1,), device=mix.device, dtype=torch.float32)

    block_n = 32 if HC <= 4 else 8
    grid = (min(triton.cdiv(N, block_n), _get_cores()),)

    _mhc_split_sinkhorn_fwd_kernel_npu[grid](
        mix,
        b,
        out_hpre,
        out_hpost,
        out_hres,
        out_hist,
        N,
        HC=HC,
        stride_mn=mix.stride(0),
        stride_mm=mix.stride(1),
        stride_hp_n=out_hpre.stride(0),
        stride_hp_h=out_hpre.stride(1),
        stride_hq_n=out_hpost.stride(0),
        stride_hq_h=out_hpost.stride(1),
        stride_hr_n=out_hres.stride(0),
        stride_hr_i=out_hres.stride(1),
        stride_hr_j=out_hres.stride(2),
        stride_hn=out_hist.stride(0) if out_hist.ndim > 1 else 0,
        stride_ht=out_hist.stride(1) if out_hist.ndim > 1 else 0,
        stride_hi=out_hist.stride(2) if out_hist.ndim > 1 else 0,
        stride_hj=out_hist.stride(3) if out_hist.ndim > 1 else 0,
        alpha_pre_ptr=alpha_pre.contiguous(),
        alpha_post_ptr=alpha_post.contiguous(),
        alpha_res_ptr=alpha_res.contiguous(),
        pre_eps=float(pre_eps),
        sinkhorn_eps=float(sinkhorn_eps),
        post_mult=float(post_mult),
        TMAX=int(tmax),
        BLOCK_N=block_n,
        STORE_HIST=return_hist,
    )
    if return_hist:
        return out_hpre, out_hpost, out_hres, out_hist
    return out_hpre, out_hpost, out_hres


@triton.jit
def _mhc_sinkhorn_bwd_hist_kernel_npu(
    mix_ptr,
    b_ptr,
    hist_ptr,
    grad_out_ptr,
    grad_logits_ptr,
    N,
    HC: tl.constexpr,
    stride_mn,
    stride_mm,
    stride_hn,
    stride_ht,
    stride_hi,
    stride_hj,
    stride_go_n,
    stride_go_i,
    stride_go_j,
    stride_gl_n,
    stride_gl_i,
    stride_gl_j,
    alpha_res_ptr,
    sinkhorn_eps,
    TMAX,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    alpha_res = tl.load(alpha_res_ptr).to(tl.float32)

    rows = tl.arange(0, HC)[:, None]
    cols = tl.arange(0, HC)[None, :]
    flat = rows * HC + cols
    b_res = tl.load(b_ptr + 2 * HC + flat).to(tl.float32)

    n_local = tl.arange(0, BLOCK_N)
    step = num_progs * BLOCK_N

    for n0 in tl.range(pid * BLOCK_N, N, step):
        n_offs = n0 + n_local
        n_mask = n_offs < N
        n_i64 = n_offs.to(tl.int64)

        mix_res = tl.load(
            mix_ptr + n_i64[:, None, None] * stride_mn + (2 * HC + flat[None, :, :]) * stride_mm,
            mask=n_mask[:, None, None],
            other=0.0,
        ).to(tl.float32)
        logits = mix_res * alpha_res + b_res[None, :, :]

        row_max = tl.max(logits, axis=2)
        e = tl.exp(logits - row_max[:, :, None])
        row_sum0 = tl.sum(e, axis=2)
        p = e / row_sum0[:, :, None]
        p_eps = p + sinkhorn_eps

        col_sum0 = tl.sum(p_eps, axis=1)
        mat0 = p_eps / (col_sum0[:, None, :] + sinkhorn_eps)

        g = tl.load(
            grad_out_ptr
            + n_i64[:, None, None] * stride_go_n
            + rows[None, :, :] * stride_go_i
            + cols[None, :, :] * stride_go_j,
            mask=n_mask[:, None, None],
            other=0.0,
        ).to(tl.float32)

        for rev in tl.range(0, TMAX - 1):
            t = TMAX - 1 - rev
            mat_t = tl.load(
                hist_ptr
                + n_i64[:, None, None] * stride_hn
                + t * stride_ht
                + rows[None, :, :] * stride_hi
                + cols[None, :, :] * stride_hj,
                mask=n_mask[:, None, None],
                other=0.0,
            ).to(tl.float32)
            mat_prev = tl.load(
                hist_ptr
                + n_i64[:, None, None] * stride_hn
                + (t - 1) * stride_ht
                + rows[None, :, :] * stride_hi
                + cols[None, :, :] * stride_hj,
                mask=n_mask[:, None, None],
                other=0.0,
            ).to(tl.float32)

            row_sum = tl.sum(mat_prev, axis=2)
            mat_row = mat_prev / (row_sum[:, :, None] + sinkhorn_eps)
            col_sum = tl.sum(mat_row, axis=1)
            denom_col = col_sum + sinkhorn_eps

            dot_col = tl.sum(g * mat_t, axis=1)
            g_row = (g - dot_col[:, None, :]) / denom_col[:, None, :]

            m_row = mat_t * denom_col[:, None, :]
            denom_row = row_sum + sinkhorn_eps
            dot_row = tl.sum(g_row * m_row, axis=2)
            g = (g_row - dot_row[:, :, None]) / denom_row[:, :, None]

        denom_col0 = col_sum0 + sinkhorn_eps
        dot_col0 = tl.sum(g * mat0, axis=1)
        g_p = (g - dot_col0[:, None, :]) / denom_col0[:, None, :]

        dot_soft = tl.sum(g_p * p, axis=2)
        grad_logits = p * (g_p - dot_soft[:, :, None])

        tl.store(
            grad_logits_ptr
            + n_i64[:, None, None] * stride_gl_n
            + rows[None, :, :] * stride_gl_i
            + cols[None, :, :] * stride_gl_j,
            grad_logits,
            mask=n_mask[:, None, None],
        )


@triton.jit
def _mhc_sinkhorn_bwd_kernel_npu(
    mix_ptr,
    b_ptr,
    grad_out_ptr,
    grad_logits_ptr,
    N,
    HC: tl.constexpr,
    stride_mn,
    stride_mm,
    stride_go_n,
    stride_go_i,
    stride_go_j,
    stride_gl_n,
    stride_gl_i,
    stride_gl_j,
    alpha_res_ptr,
    sinkhorn_eps,
    TMAX,
    BLOCK_N: tl.constexpr,
):
    """Backward without history: recompute forward per step."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    alpha_res = tl.load(alpha_res_ptr).to(tl.float32)

    rows = tl.arange(0, HC)[:, None]
    cols = tl.arange(0, HC)[None, :]
    flat = rows * HC + cols
    b_res = tl.load(b_ptr + 2 * HC + flat).to(tl.float32)

    n_local = tl.arange(0, BLOCK_N)
    step = num_progs * BLOCK_N

    for n0 in tl.range(pid * BLOCK_N, N, step):
        n_offs = n0 + n_local
        n_mask = n_offs < N
        n_i64 = n_offs.to(tl.int64)

        mix_res = tl.load(
            mix_ptr + n_i64[:, None, None] * stride_mn + (2 * HC + flat[None, :, :]) * stride_mm,
            mask=n_mask[:, None, None],
            other=0.0,
        ).to(tl.float32)
        logits = mix_res * alpha_res + b_res[None, :, :]

        row_max = tl.max(logits, axis=2)
        e = tl.exp(logits - row_max[:, :, None])
        row_sum0 = tl.sum(e, axis=2)
        p = e / row_sum0[:, :, None]
        p_eps = p + sinkhorn_eps

        col_sum0 = tl.sum(p_eps, axis=1)
        mat0 = p_eps / (col_sum0[:, None, :] + sinkhorn_eps)

        g = tl.load(
            grad_out_ptr
            + n_i64[:, None, None] * stride_go_n
            + rows[None, :, :] * stride_go_i
            + cols[None, :, :] * stride_go_j,
            mask=n_mask[:, None, None],
            other=0.0,
        ).to(tl.float32)

        for rev in tl.range(0, TMAX - 1):
            t = TMAX - 1 - rev
            mat = mat0
            rs_t = row_sum0
            cs_t = col_sum0
            mat_t = mat0

            for s in tl.range(1, t + 1):
                rs = tl.sum(mat, axis=2)
                mat = mat / (rs[:, :, None] + sinkhorn_eps)
                cs = tl.sum(mat, axis=1)
                mat = mat / (cs[:, None, :] + sinkhorn_eps)
                if s == t:
                    mat_t = mat
                    rs_t = rs
                    cs_t = cs

            denom_col = cs_t + sinkhorn_eps
            dot_col = tl.sum(g * mat_t, axis=1)
            g_row = (g - dot_col[:, None, :]) / denom_col[:, None, :]

            m_row = mat_t * denom_col[:, None, :]
            denom_row = rs_t + sinkhorn_eps
            dot_row = tl.sum(g_row * m_row, axis=2)
            g = (g_row - dot_row[:, :, None]) / denom_row[:, :, None]

        denom_col0 = col_sum0 + sinkhorn_eps
        dot_col0 = tl.sum(g * mat0, axis=1)
        g_p = (g - dot_col0[:, None, :]) / denom_col0[:, None, :]

        dot_soft = tl.sum(g_p * p, axis=2)
        grad_logits = p * (g_p - dot_soft[:, :, None])

        tl.store(
            grad_logits_ptr
            + n_i64[:, None, None] * stride_gl_n
            + rows[None, :, :] * stride_gl_i
            + cols[None, :, :] * stride_gl_j,
            grad_logits,
            mask=n_mask[:, None, None],
        )


def mhc_sinkhorn_bwd(
    mix: torch.Tensor,
    b: torch.Tensor,
    alpha_res: torch.Tensor,
    grad_hres: torch.Tensor,
    *,
    tmax: int,
    sinkhorn_eps: float,
    hist: Optional[torch.Tensor] = None,
    out_grad_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert mix.is_contiguous() and b.is_contiguous() and grad_hres.is_contiguous()
    N, _ = mix.shape
    HC = grad_hres.shape[1]
    assert grad_hres.shape == (N, HC, HC)

    if out_grad_logits is None:
        out_grad_logits = torch.empty((N, HC, HC), device=mix.device, dtype=torch.float32)

    block_n = 32 if HC <= 4 else 8
    grid = (min(triton.cdiv(N, block_n), _get_cores()),)
    alpha_res_c = alpha_res.contiguous()

    if hist is not None:
        assert hist.is_contiguous() and hist.shape == (N, tmax, HC, HC)
        _mhc_sinkhorn_bwd_hist_kernel_npu[grid](
            mix,
            b,
            hist,
            grad_hres,
            out_grad_logits,
            N,
            HC=HC,
            stride_mn=mix.stride(0),
            stride_mm=mix.stride(1),
            stride_hn=hist.stride(0),
            stride_ht=hist.stride(1),
            stride_hi=hist.stride(2),
            stride_hj=hist.stride(3),
            stride_go_n=grad_hres.stride(0),
            stride_go_i=grad_hres.stride(1),
            stride_go_j=grad_hres.stride(2),
            stride_gl_n=out_grad_logits.stride(0),
            stride_gl_i=out_grad_logits.stride(1),
            stride_gl_j=out_grad_logits.stride(2),
            alpha_res_ptr=alpha_res_c,
            sinkhorn_eps=float(sinkhorn_eps),
            TMAX=int(tmax),
            BLOCK_N=block_n,
        )
    else:
        _mhc_sinkhorn_bwd_kernel_npu[grid](
            mix,
            b,
            grad_hres,
            out_grad_logits,
            N,
            HC=HC,
            stride_mn=mix.stride(0),
            stride_mm=mix.stride(1),
            stride_go_n=grad_hres.stride(0),
            stride_go_i=grad_hres.stride(1),
            stride_go_j=grad_hres.stride(2),
            stride_gl_n=out_grad_logits.stride(0),
            stride_gl_i=out_grad_logits.stride(1),
            stride_gl_j=out_grad_logits.stride(2),
            alpha_res_ptr=alpha_res_c,
            sinkhorn_eps=float(sinkhorn_eps),
            TMAX=int(tmax),
            BLOCK_N=block_n,
        )
    return out_grad_logits


# ---------------------------------------------------------------------------
# Pre-Aggregate Forward & Backward (0 atomics, direct output dtype)
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_pre_fwd_kernel_npu(
    x_ptr,
    hpre_ptr,
    out_ptr,
    N,
    HC: tl.constexpr,
    C,
    stride_xn,
    stride_xh,
    stride_xc,
    stride_hn,
    stride_hh,
    stride_on,
    stride_oc,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_tiles = tl.cdiv(C, BLOCK_C)
    total_tiles = tl.cdiv(N, BLOCK_N) * c_tiles

    for tile_id in tl.range(pid, total_tiles, num_progs):
        pid_n = tile_id // c_tiles
        pid_c = tile_id % c_tiles

        n_offs = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        c_offs = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        n_mask = n_offs < N
        c_mask = c_offs < C

        acc = tl.zeros((BLOCK_N, BLOCK_C), tl.float32)
        for s in tl.static_range(0, HC):
            h_s = tl.load(
                hpre_ptr + n_offs * stride_hn + s * stride_hh,
                mask=n_mask,
                other=0.0,
            ).to(tl.float32)
            xs = tl.load(
                x_ptr + n_offs[:, None] * stride_xn + s * stride_xh + c_offs[None, :] * stride_xc,
                mask=n_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += xs * h_s[:, None]

        tl.store(
            out_ptr + n_offs[:, None] * stride_on + c_offs[None, :] * stride_oc,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask[:, None] & c_mask[None, :],
        )


@triton.jit
def _mhc_pre_bwd_kernel_npu(
    x_ptr,
    hpre_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_h_ptr,
    N,
    HC: tl.constexpr,
    C,
    stride_xn,
    stride_xh,
    stride_xc,
    stride_hn,
    stride_hh,
    stride_gon,
    stride_goc,
    stride_gxn,
    stride_gxh,
    stride_gxc,
    stride_ghn,
    stride_ghh,
    BLOCK_HC: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Per-token C-loop backward: 0 atomics, 0 zeros, direct grad_x dtype."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_offs = tl.arange(0, BLOCK_HC)
    h_mask = h_offs < HC

    for n in tl.range(pid, N, num_progs):
        n_i64 = n.to(tl.int64)
        gh_acc = tl.zeros((BLOCK_HC,), tl.float32)

        for c0 in tl.range(0, C, BLOCK_C):
            c_offs = (c0 + tl.arange(0, BLOCK_C)).to(tl.int64)
            c_mask = c_offs < C

            go = tl.load(
                grad_out_ptr + n_i64 * stride_gon + c_offs * stride_goc,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)

            for s in tl.static_range(0, HC):
                h_s = tl.load(hpre_ptr + n_i64 * stride_hn + s * stride_hh).to(tl.float32)
                gx_s = (h_s * go).to(grad_x_ptr.dtype.element_ty)
                tl.store(
                    grad_x_ptr + n_i64 * stride_gxn + s * stride_gxh + c_offs * stride_gxc,
                    gx_s,
                    mask=c_mask,
                )

                xs = tl.load(
                    x_ptr + n_i64 * stride_xn + s * stride_xh + c_offs * stride_xc,
                    mask=c_mask,
                    other=0.0,
                ).to(tl.float32)
                dot_s = tl.sum(xs * go, axis=0)
                gh_acc = tl.where(h_offs == s, gh_acc + dot_s, gh_acc)

        tl.store(grad_h_ptr + n_i64 * stride_ghn + h_offs * stride_ghh, gh_acc, mask=h_mask)


def _mhc_pre_fwd_contig(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    out: torch.Tensor,
    N: int,
    HC: int,
    C: int,
) -> torch.Tensor:
    dev_idx = x.device.index
    can_dir = _DIRECT_LAUNCH_OK and (_IS_CAPTURING is None or not _IS_CAPTURING())
    if can_dir:
        fast_key = (dev_idx, x.dtype, h_pre.dtype, out.dtype, N, HC, C)
        fast = _PRE_FWD_FAST.get(fast_key)
        if fast is not None:
            grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_n, block_c = fast
            try:
                if sig_idx is None:
                    launcher(
                        grid_x,
                        1,
                        1,
                        int(_GET_RAW_STREAM(dev_idx)),
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        x,
                        h_pre,
                        out,
                        N,
                        HC,
                        C,
                        s_xn,
                        s_xh,
                        1,
                        s_hn,
                        1,
                        C,
                        1,
                        block_n,
                        block_c,
                    )
                else:
                    all_args = (x, h_pre, out, N, HC, C, s_xn, s_xh, 1, s_hn, 1, C, 1, block_n, block_c)
                    launcher(
                        grid_x,
                        1,
                        1,
                        int(_GET_RAW_STREAM(dev_idx)),
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        *(all_args[i] for i in sig_idx),
                    )
                return out
            except TypeError:
                _disable_direct_launch()
                can_dir = False

    cores = _get_cores()
    block_c = min(2048, max(64, triton.next_power_of_2(C)))
    c_tiles = triton.cdiv(C, block_c)
    block_n = 1
    for bn in (16, 8, 4, 2, 1):
        if bn * block_c <= 8192 and triton.cdiv(N, bn) * c_tiles >= cores:
            block_n = bn
            break
    total_tiles = triton.cdiv(N, block_n) * c_tiles
    grid_x = min(total_tiles, cores)
    grid = (grid_x,)

    s_xn = HC * C
    s_xh = C
    s_xc = 1
    s_hn = HC
    s_hh = 1
    s_on = C
    s_oc = 1

    if can_dir:
        ck_key = (dev_idx, x.dtype, h_pre.dtype, out.dtype, HC, block_n, block_c, N == 1, C == 1)
        entry = _PRE_FWD_CACHE.get(ck_key)
        if entry is not None:
            launcher, fn, pm, sig_idx = entry
            if len(_PRE_FWD_FAST) < 1024:
                _PRE_FWD_FAST[fast_key] = (grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_n, block_c)
            all_args = (x, h_pre, out, N, HC, C, s_xn, s_xh, s_xc, s_hn, s_hh, s_on, s_oc, block_n, block_c)
            args = all_args if sig_idx is None else tuple(all_args[i] for i in sig_idx)
            try:
                launcher(
                    grid_x,
                    1,
                    1,
                    int(_GET_RAW_STREAM(dev_idx)),
                    fn,
                    pm,
                    None,
                    None,
                    None,
                    *args,
                )
                return out
            except TypeError:
                _disable_direct_launch()

    ck = _mhc_pre_fwd_kernel_npu[grid](
        x,
        h_pre,
        out,
        N,
        HC,
        C,
        s_xn,
        s_xh,
        s_xc,
        s_hn,
        s_hh,
        s_on,
        s_oc,
        BLOCK_N=block_n,
        BLOCK_C=block_c,
    )
    if _can_direct():
        try:
            entry = _get_launcher_and_pm(ck)
            _PRE_FWD_CACHE[ck_key] = entry
            if len(_PRE_FWD_FAST) < 1024:
                launcher, fn, pm, sig_idx = entry
                _PRE_FWD_FAST[fast_key] = (grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_n, block_c)
        except Exception:
            _disable_direct_launch()
    return out


def mhc_pre_fwd(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert x.is_contiguous() and h_pre.is_contiguous()
    N, HC, C = x.shape
    assert h_pre.shape == (N, HC)

    if out is None:
        out = torch.empty((N, C), device=x.device, dtype=x.dtype)
    else:
        assert out.is_contiguous() and out.shape == (N, C)
    return _mhc_pre_fwd_contig(x, h_pre, out, N, HC, C)


def _mhc_pre_bwd_contig(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    grad_out: torch.Tensor,
    out_grad_x: torch.Tensor,
    out_grad_h: torch.Tensor,
    N: int,
    HC: int,
    C: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev_idx = x.device.index
    can_dir = _DIRECT_LAUNCH_OK and (_IS_CAPTURING is None or not _IS_CAPTURING())
    if can_dir:
        fast_key = (
            dev_idx,
            x.dtype,
            h_pre.dtype,
            grad_out.dtype,
            out_grad_x.dtype,
            out_grad_h.dtype,
            N,
            HC,
            C,
        )
        fast = _PRE_BWD_FAST.get(fast_key)
        if fast is not None:
            grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_hc, block_c = fast
            try:
                if sig_idx is None:
                    launcher(
                        grid_x,
                        1,
                        1,
                        int(_GET_RAW_STREAM(dev_idx)),
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        x,
                        h_pre,
                        grad_out,
                        out_grad_x,
                        out_grad_h,
                        N,
                        HC,
                        C,
                        s_xn,
                        s_xh,
                        1,
                        s_hn,
                        1,
                        C,
                        1,
                        s_xn,
                        s_xh,
                        1,
                        s_hn,
                        1,
                        block_hc,
                        block_c,
                    )
                else:
                    all_args = (
                        x,
                        h_pre,
                        grad_out,
                        out_grad_x,
                        out_grad_h,
                        N,
                        HC,
                        C,
                        s_xn,
                        s_xh,
                        1,
                        s_hn,
                        1,
                        C,
                        1,
                        s_xn,
                        s_xh,
                        1,
                        s_hn,
                        1,
                        block_hc,
                        block_c,
                    )
                    launcher(
                        grid_x,
                        1,
                        1,
                        int(_GET_RAW_STREAM(dev_idx)),
                        fn,
                        pm,
                        None,
                        None,
                        None,
                        *(all_args[i] for i in sig_idx),
                    )
                return out_grad_x, out_grad_h
            except TypeError:
                _disable_direct_launch()
                can_dir = False

    block_hc = max(2, triton.next_power_of_2(HC))
    block_c = min(4096, max(64, triton.next_power_of_2(C)))
    grid_x = min(N, _get_cores())
    grid = (grid_x,)

    s_xn = HC * C
    s_xh = C
    s_xc = 1
    s_hn = HC
    s_hh = 1
    s_gon = C
    s_goc = 1
    s_gxn = HC * C
    s_gxh = C
    s_gxc = 1
    s_ghn = HC
    s_ghh = 1

    if can_dir:
        ck_key = (
            dev_idx,
            x.dtype,
            h_pre.dtype,
            grad_out.dtype,
            out_grad_x.dtype,
            out_grad_h.dtype,
            HC,
            block_hc,
            block_c,
            N == 1,
            C == 1,
        )
        entry = _PRE_BWD_CACHE.get(ck_key)
        if entry is not None:
            launcher, fn, pm, sig_idx = entry
            if len(_PRE_BWD_FAST) < 1024:
                _PRE_BWD_FAST[fast_key] = (grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_hc, block_c)
            all_args = (
                x,
                h_pre,
                grad_out,
                out_grad_x,
                out_grad_h,
                N,
                HC,
                C,
                s_xn,
                s_xh,
                s_xc,
                s_hn,
                s_hh,
                s_gon,
                s_goc,
                s_gxn,
                s_gxh,
                s_gxc,
                s_ghn,
                s_ghh,
                block_hc,
                block_c,
            )
            args = all_args if sig_idx is None else tuple(all_args[i] for i in sig_idx)
            try:
                launcher(
                    grid_x,
                    1,
                    1,
                    int(_GET_RAW_STREAM(dev_idx)),
                    fn,
                    pm,
                    None,
                    None,
                    None,
                    *args,
                )
                return out_grad_x, out_grad_h
            except TypeError:
                _disable_direct_launch()

    ck = _mhc_pre_bwd_kernel_npu[grid](
        x,
        h_pre,
        grad_out,
        out_grad_x,
        out_grad_h,
        N,
        HC,
        C,
        s_xn,
        s_xh,
        s_xc,
        s_hn,
        s_hh,
        s_gon,
        s_goc,
        s_gxn,
        s_gxh,
        s_gxc,
        s_ghn,
        s_ghh,
        BLOCK_HC=block_hc,
        BLOCK_C=block_c,
    )
    if _can_direct():
        try:
            entry = _get_launcher_and_pm(ck)
            _PRE_BWD_CACHE[ck_key] = entry
            if len(_PRE_BWD_FAST) < 1024:
                launcher, fn, pm, sig_idx = entry
                _PRE_BWD_FAST[fast_key] = (grid_x, launcher, fn, pm, sig_idx, s_xn, s_xh, s_hn, block_hc, block_c)
        except Exception:
            _disable_direct_launch()
    return out_grad_x, out_grad_h


def mhc_pre_bwd(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_h: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous() and h_pre.is_contiguous() and grad_out.is_contiguous()
    N, HC, C = x.shape

    if out_grad_x is None:
        out_grad_x = torch.empty_like(x)
    else:
        assert out_grad_x.is_contiguous() and out_grad_x.shape == x.shape
    if out_grad_h is None:
        out_grad_h = torch.empty((N, HC), device=x.device, dtype=torch.float32)
    else:
        assert out_grad_h.is_contiguous() and out_grad_h.shape == (N, HC)

    return _mhc_pre_bwd_contig(x, h_pre, grad_out, out_grad_x, out_grad_h, N, HC, C)


# ---------------------------------------------------------------------------
# Post + Residual Forward & Backward (0 atomics, direct output dtype)
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_post_res_fwd_kernel_npu(
    x_ptr,
    f_ptr,
    hpost_ptr,
    hres_ptr,
    out_ptr,
    N,
    HC: tl.constexpr,
    C,
    stride_xn,
    stride_xh,
    stride_xc,
    stride_fn,
    stride_fc,
    stride_hpn,
    stride_hph,
    stride_hrn,
    stride_hri,
    stride_hrj,
    stride_on,
    stride_oh,
    stride_oc,
    BLOCK_HC: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """2D [BLOCK_HC, BLOCK_C] persistent tile loop for post+res forward."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    c_tiles = tl.cdiv(C, BLOCK_C)
    total_tiles = N * c_tiles

    h_offs = tl.arange(0, BLOCK_HC)
    h_mask = h_offs < HC

    for tile_id in tl.range(pid, total_tiles, num_progs):
        n = tile_id // c_tiles
        cid = tile_id % c_tiles
        n_i64 = n.to(tl.int64)
        c_offs = (cid * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        c_mask = c_offs < C

        fv = tl.load(f_ptr + n_i64 * stride_fn + c_offs * stride_fc, mask=c_mask, other=0.0).to(tl.float32)
        hpost = tl.load(hpost_ptr + n_i64 * stride_hpn + h_offs * stride_hph, mask=h_mask, other=0.0).to(tl.float32)
        acc = hpost[:, None] * fv[None, :]

        for i in tl.static_range(0, HC):
            xi = tl.load(
                x_ptr + n_i64 * stride_xn + i * stride_xh + c_offs * stride_xc,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            wi = tl.load(
                hres_ptr + n_i64 * stride_hrn + h_offs * stride_hri + i * stride_hrj,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            acc += wi[:, None] * xi[None, :]

        tl.store(
            out_ptr + n_i64 * stride_on + h_offs[:, None] * stride_oh + c_offs[None, :] * stride_oc,
            acc.to(out_ptr.dtype.element_ty),
            mask=h_mask[:, None] & c_mask[None, :],
        )


@triton.jit
def _mhc_post_res_bwd_kernel_npu(
    x_ptr,
    f_ptr,
    hpost_ptr,
    hres_ptr,
    grad_out_ptr,
    grad_x_ptr,
    grad_f_ptr,
    grad_hpost_ptr,
    grad_hres_ptr,
    N,
    HC: tl.constexpr,
    C,
    stride_xn,
    stride_xh,
    stride_xc,
    stride_fn,
    stride_fc,
    stride_hpn,
    stride_hph,
    stride_hrn,
    stride_hri,
    stride_hrj,
    stride_gon,
    stride_goh,
    stride_goc,
    stride_gxn,
    stride_gxh,
    stride_gxc,
    stride_gfn,
    stride_gfc,
    stride_ghpn,
    stride_ghph,
    stride_ghrn,
    stride_ghri,
    stride_ghrj,
    BLOCK_HC: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Per-token C-loop backward: 0 atomics, 0 zeros, direct output dtypes."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_offs = tl.arange(0, BLOCK_HC)
    h_mask = h_offs < HC

    for n in tl.range(pid, N, num_progs):
        n_i64 = n.to(tl.int64)
        hpost = tl.load(hpost_ptr + n_i64 * stride_hpn + h_offs * stride_hph, mask=h_mask, other=0.0).to(tl.float32)
        ghp_acc = tl.zeros((BLOCK_HC,), tl.float32)
        ghr_acc = tl.zeros((BLOCK_HC, BLOCK_HC), tl.float32)

        for c0 in tl.range(0, C, BLOCK_C):
            c_offs = (c0 + tl.arange(0, BLOCK_C)).to(tl.int64)
            c_mask = c_offs < C

            fv = tl.load(f_ptr + n_i64 * stride_fn + c_offs * stride_fc, mask=c_mask, other=0.0).to(tl.float32)
            go = tl.load(
                grad_out_ptr + n_i64 * stride_gon + h_offs[:, None] * stride_goh + c_offs[None, :] * stride_goc,
                mask=h_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            gf = tl.sum(go * hpost[:, None], axis=0)
            tl.store(
                grad_f_ptr + n_i64 * stride_gfn + c_offs * stride_gfc,
                gf.to(grad_f_ptr.dtype.element_ty),
                mask=c_mask,
            )
            ghp_acc += tl.sum(go * fv[None, :], axis=1)

            for i in tl.static_range(0, HC):
                wi = tl.load(
                    hres_ptr + n_i64 * stride_hrn + h_offs * stride_hri + i * stride_hrj,
                    mask=h_mask,
                    other=0.0,
                ).to(tl.float32)
                gx_i = tl.sum(go * wi[:, None], axis=0)
                tl.store(
                    grad_x_ptr + n_i64 * stride_gxn + i * stride_gxh + c_offs * stride_gxc,
                    gx_i.to(grad_x_ptr.dtype.element_ty),
                    mask=c_mask,
                )
                xi = tl.load(
                    x_ptr + n_i64 * stride_xn + i * stride_xh + c_offs * stride_xc,
                    mask=c_mask,
                    other=0.0,
                ).to(tl.float32)
                part_i = tl.sum(go * xi[None, :], axis=1)
                i_sel = (h_offs == i).to(tl.float32)
                ghr_acc += part_i[:, None] * i_sel[None, :]

        tl.store(grad_hpost_ptr + n_i64 * stride_ghpn + h_offs * stride_ghph, ghp_acc, mask=h_mask)
        tl.store(
            grad_hres_ptr + n_i64 * stride_ghrn + h_offs[:, None] * stride_ghri + h_offs[None, :] * stride_ghrj,
            ghr_acc,
            mask=h_mask[:, None] & h_mask[None, :],
        )


def mhc_post_res_fwd(
    x: torch.Tensor,
    f_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert x.is_contiguous() and f_out.is_contiguous() and h_post.is_contiguous() and h_res.is_contiguous()
    N, HC, C = x.shape

    if out is None:
        out = torch.empty((N, HC, C), device=x.device, dtype=x.dtype)
    else:
        assert out.is_contiguous() and out.shape == (N, HC, C)

    block_hc = max(2, triton.next_power_of_2(HC))
    block_c = min(2048 // max(1, block_hc // 2), max(64, triton.next_power_of_2(C)))
    total_tiles = N * triton.cdiv(C, block_c)
    grid = (min(total_tiles, _get_cores()),)

    s_xn, s_xh, s_xc = x.stride(0), x.stride(1), x.stride(2)
    s_fn, s_fc = f_out.stride(0), f_out.stride(1)
    s_hpn, s_hph = h_post.stride(0), h_post.stride(1)
    s_hrn, s_hrh1, s_hrh2 = h_res.stride(0), h_res.stride(1), h_res.stride(2)
    s_on, s_oh, s_oc = out.stride(0), out.stride(1), out.stride(2)

    if _can_direct():
        ck_key = (
            x.device.index,
            x.dtype,
            f_out.dtype,
            h_post.dtype,
            h_res.dtype,
            out.dtype,
            HC,
            block_hc,
            block_c,
            N == 1,
            C == 1,
        )
        entry = _POST_RES_FWD_CACHE.get(ck_key)
        if entry is not None:
            launcher, fn, pm, sig_idx = entry
            all_args = (
                x,
                f_out,
                h_post,
                h_res,
                out,
                N,
                HC,
                C,
                s_xn,
                s_xh,
                s_xc,
                s_fn,
                s_fc,
                s_hpn,
                s_hph,
                s_hrn,
                s_hrh1,
                s_hrh2,
                s_on,
                s_oh,
                s_oc,
                block_hc,
                block_c,
            )
            args = all_args if sig_idx is None else tuple(all_args[i] for i in sig_idx)
            try:
                launcher(
                    grid[0],
                    1,
                    1,
                    _raw_stream(x.device.index),
                    fn,
                    pm,
                    None,
                    None,
                    None,
                    *args,
                )
                return out
            except TypeError:
                _disable_direct_launch()

    ck = _mhc_post_res_fwd_kernel_npu[grid](
        x,
        f_out,
        h_post,
        h_res,
        out,
        N,
        HC,
        C,
        s_xn,
        s_xh,
        s_xc,
        s_fn,
        s_fc,
        s_hpn,
        s_hph,
        s_hrn,
        s_hrh1,
        s_hrh2,
        s_on,
        s_oh,
        s_oc,
        BLOCK_HC=block_hc,
        BLOCK_C=block_c,
    )
    if _can_direct():
        try:
            _POST_RES_FWD_CACHE[ck_key] = _get_launcher_and_pm(ck)
        except Exception:
            _disable_direct_launch()
    return out


def mhc_post_res_bwd(
    x: torch.Tensor,
    f_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_f: Optional[torch.Tensor] = None,
    out_grad_hpost: Optional[torch.Tensor] = None,
    out_grad_hres: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert (
        x.is_contiguous()
        and f_out.is_contiguous()
        and h_post.is_contiguous()
        and h_res.is_contiguous()
        and grad_out.is_contiguous()
    )
    N, HC, C = x.shape

    if out_grad_x is None:
        out_grad_x = torch.empty_like(x)
    else:
        assert out_grad_x.is_contiguous() and out_grad_x.shape == x.shape
    if out_grad_f is None:
        out_grad_f = torch.empty_like(f_out)
    else:
        assert out_grad_f.is_contiguous() and out_grad_f.shape == f_out.shape
    if out_grad_hpost is None:
        out_grad_hpost = torch.empty((N, HC), device=x.device, dtype=torch.float32)
    else:
        assert out_grad_hpost.is_contiguous() and out_grad_hpost.shape == (N, HC)
    if out_grad_hres is None:
        out_grad_hres = torch.empty((N, HC, HC), device=x.device, dtype=torch.float32)
    else:
        assert out_grad_hres.is_contiguous() and out_grad_hres.shape == (N, HC, HC)

    block_hc = max(2, triton.next_power_of_2(HC))
    block_c = min(1024 // max(1, block_hc // 4), max(64, triton.next_power_of_2(C)))
    grid = (min(N, _get_cores()),)

    s_xn, s_xh, s_xc = x.stride(0), x.stride(1), x.stride(2)
    s_fn, s_fc = f_out.stride(0), f_out.stride(1)
    s_hpn, s_hph = h_post.stride(0), h_post.stride(1)
    s_hrn, s_hrh1, s_hrh2 = h_res.stride(0), h_res.stride(1), h_res.stride(2)
    s_gon, s_goh, s_goc = grad_out.stride(0), grad_out.stride(1), grad_out.stride(2)
    s_gxn, s_gxh, s_gxc = out_grad_x.stride(0), out_grad_x.stride(1), out_grad_x.stride(2)
    s_gfn, s_gfc = out_grad_f.stride(0), out_grad_f.stride(1)
    s_ghpn, s_ghph = out_grad_hpost.stride(0), out_grad_hpost.stride(1)
    s_ghrn, s_ghrh1, s_ghrh2 = out_grad_hres.stride(0), out_grad_hres.stride(1), out_grad_hres.stride(2)

    if _can_direct():
        ck_key = (
            x.device.index,
            x.dtype,
            f_out.dtype,
            h_post.dtype,
            h_res.dtype,
            grad_out.dtype,
            out_grad_x.dtype,
            out_grad_f.dtype,
            out_grad_hpost.dtype,
            out_grad_hres.dtype,
            HC,
            block_hc,
            block_c,
            N == 1,
            C == 1,
        )
        entry = _POST_RES_BWD_CACHE.get(ck_key)
        if entry is not None:
            launcher, fn, pm, sig_idx = entry
            all_args = (
                x,
                f_out,
                h_post,
                h_res,
                grad_out,
                out_grad_x,
                out_grad_f,
                out_grad_hpost,
                out_grad_hres,
                N,
                HC,
                C,
                s_xn,
                s_xh,
                s_xc,
                s_fn,
                s_fc,
                s_hpn,
                s_hph,
                s_hrn,
                s_hrh1,
                s_hrh2,
                s_gon,
                s_goh,
                s_goc,
                s_gxn,
                s_gxh,
                s_gxc,
                s_gfn,
                s_gfc,
                s_ghpn,
                s_ghph,
                s_ghrn,
                s_ghrh1,
                s_ghrh2,
                block_hc,
                block_c,
            )
            args = all_args if sig_idx is None else tuple(all_args[i] for i in sig_idx)
            try:
                launcher(
                    grid[0],
                    1,
                    1,
                    _raw_stream(x.device.index),
                    fn,
                    pm,
                    None,
                    None,
                    None,
                    *args,
                )
                return out_grad_x, out_grad_f, out_grad_hpost, out_grad_hres
            except TypeError:
                _disable_direct_launch()

    ck = _mhc_post_res_bwd_kernel_npu[grid](
        x,
        f_out,
        h_post,
        h_res,
        grad_out,
        out_grad_x,
        out_grad_f,
        out_grad_hpost,
        out_grad_hres,
        N,
        HC,
        C,
        s_xn,
        s_xh,
        s_xc,
        s_fn,
        s_fc,
        s_hpn,
        s_hph,
        s_hrn,
        s_hrh1,
        s_hrh2,
        s_gon,
        s_goh,
        s_goc,
        s_gxn,
        s_gxh,
        s_gxc,
        s_gfn,
        s_gfc,
        s_ghpn,
        s_ghph,
        s_ghrn,
        s_ghrh1,
        s_ghrh2,
        BLOCK_HC=block_hc,
        BLOCK_C=block_c,
    )
    if _can_direct():
        try:
            _POST_RES_BWD_CACHE[ck_key] = _get_launcher_and_pm(ck)
        except Exception:
            _disable_direct_launch()
    return out_grad_x, out_grad_f, out_grad_hpost, out_grad_hres


# ---------------------------------------------------------------------------
# Fused Coeffs Backward Assemble (Vectorized BLOCK_N, 0 atomics, 0 zeros)
# ---------------------------------------------------------------------------


@triton.jit
def _mhc_coeffs_bwd_assemble_kernel_npu(
    mix_ptr,
    b_ptr,
    invr_ptr,
    gh_pre_ptr,
    gh_post_ptr,
    grad_res_logits_ptr,
    alpha_pre_ptr,
    alpha_post_ptr,
    alpha_res_ptr,
    grad_mix_ptr,
    grad_z_ptr,
    factor_ptr,
    part_gb_ptr,
    part_ga_ptr,
    N,
    K,
    M,
    HC: tl.constexpr,
    post_mult,
    stride_mn,
    stride_ghn,
    stride_grn,
    BLOCK_N: tl.constexpr,
    BLOCK_HC: tl.constexpr,
    BLOCK_RES: tl.constexpr,
):
    """Vectorized BLOCK_N backward assembly + per-program partial reductions (0 atomics)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    alpha_pre = tl.load(alpha_pre_ptr).to(tl.float32)
    alpha_post = tl.load(alpha_post_ptr).to(tl.float32)
    alpha_res = tl.load(alpha_res_ptr).to(tl.float32)

    j = tl.arange(0, BLOCK_HC)
    j_mask = j < HC
    b_pre = tl.load(b_ptr + j, mask=j_mask, other=0.0).to(tl.float32)
    b_post = tl.load(b_ptr + HC + j, mask=j_mask, other=0.0).to(tl.float32)

    HC_SQ = HC * HC
    r = tl.arange(0, BLOCK_RES)
    r_mask = r < HC_SQ

    acc_gb_pre = tl.zeros((BLOCK_HC,), tl.float32)
    acc_gb_post = tl.zeros((BLOCK_HC,), tl.float32)
    acc_gb_res = tl.zeros((BLOCK_RES,), tl.float32)
    acc_ga_pre = tl.zeros((BLOCK_HC,), tl.float32)
    acc_ga_post = tl.zeros((BLOCK_HC,), tl.float32)
    acc_ga_res = tl.zeros((BLOCK_RES,), tl.float32)

    n_local = tl.arange(0, BLOCK_N)
    step = num_progs * BLOCK_N
    inv_k = 1.0 / K

    for n0 in tl.range(pid * BLOCK_N, N, step):
        n_offs = n0 + n_local
        n_mask = n_offs < N
        n_i64 = n_offs.to(tl.int64)
        row_mix = n_i64[:, None] * stride_mn

        invr = tl.load(invr_ptr + n_i64, mask=n_mask, other=0.0).to(tl.float32)

        # Pre
        mix_pre = tl.load(mix_ptr + row_mix + j[None, :], mask=n_mask[:, None] & j_mask[None, :], other=0.0).to(
            tl.float32
        )
        gh_pre_v = tl.load(
            gh_pre_ptr + n_i64[:, None] * stride_ghn + j[None, :],
            mask=n_mask[:, None] & j_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        pre_sig = tl.sigmoid(mix_pre * alpha_pre + b_pre[None, :])
        grad_pre = gh_pre_v * (pre_sig * (1.0 - pre_sig))
        gm_pre = grad_pre * alpha_pre
        tl.store(grad_mix_ptr + row_mix + j[None, :], gm_pre, mask=n_mask[:, None] & j_mask[None, :])
        tl.store(grad_z_ptr + row_mix + j[None, :], gm_pre * invr[:, None], mask=n_mask[:, None] & j_mask[None, :])
        acc_gb_pre += tl.sum(grad_pre, axis=0)
        acc_ga_pre += tl.sum(grad_pre * mix_pre, axis=0)

        # Post
        mix_post = tl.load(
            mix_ptr + row_mix + HC + j[None, :],
            mask=n_mask[:, None] & j_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        gh_post_v = tl.load(
            gh_post_ptr + n_i64[:, None] * stride_ghn + j[None, :],
            mask=n_mask[:, None] & j_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        post_sig = tl.sigmoid(mix_post * alpha_post + b_post[None, :])
        grad_post = gh_post_v * (post_mult * post_sig * (1.0 - post_sig))
        gm_post = grad_post * alpha_post
        tl.store(grad_mix_ptr + row_mix + HC + j[None, :], gm_post, mask=n_mask[:, None] & j_mask[None, :])
        tl.store(
            grad_z_ptr + row_mix + HC + j[None, :],
            gm_post * invr[:, None],
            mask=n_mask[:, None] & j_mask[None, :],
        )
        acc_gb_post += tl.sum(grad_post, axis=0)
        acc_ga_post += tl.sum(grad_post * mix_post, axis=0)

        # Res
        mix_res = tl.load(
            mix_ptr + row_mix + 2 * HC + r[None, :],
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_res = tl.load(
            grad_res_logits_ptr + n_i64[:, None] * stride_grn + r[None, :],
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        gm_res = grad_res * alpha_res
        tl.store(grad_mix_ptr + row_mix + 2 * HC + r[None, :], gm_res, mask=n_mask[:, None] & r_mask[None, :])
        tl.store(
            grad_z_ptr + row_mix + 2 * HC + r[None, :],
            gm_res * invr[:, None],
            mask=n_mask[:, None] & r_mask[None, :],
        )
        acc_gb_res += tl.sum(grad_res, axis=0)
        acc_ga_res += tl.sum(grad_res * mix_res, axis=0)

        # RMS backward factor = -(sum(grad_mix * mix) * invr^2) / K
        g_acc = tl.sum(gm_pre * mix_pre, axis=1) + tl.sum(gm_post * mix_post, axis=1) + tl.sum(gm_res * mix_res, axis=1)
        fac = -(g_acc * invr * invr) * inv_k
        tl.store(factor_ptr + n_i64, fac, mask=n_mask)

    pid_i64 = pid.to(tl.int64)
    tl.store(part_gb_ptr + pid_i64 * M + j, acc_gb_pre, mask=j_mask)
    tl.store(part_gb_ptr + pid_i64 * M + HC + j, acc_gb_post, mask=j_mask)
    tl.store(part_gb_ptr + pid_i64 * M + 2 * HC + r, acc_gb_res, mask=r_mask)

    ga_base = part_ga_ptr + pid_i64 * 3
    tl.store(ga_base + 0, tl.sum(acc_ga_pre))
    tl.store(ga_base + 1, tl.sum(acc_ga_post))
    tl.store(ga_base + 2, tl.sum(acc_ga_res))


def mhc_coeffs_bwd_assemble(
    mix: torch.Tensor,
    b: torch.Tensor,
    gh_pre: torch.Tensor,
    gh_post: torch.Tensor,
    grad_res_logits: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    post_mult: float,
    *,
    invr: Optional[torch.Tensor] = None,
    K: int = 1,
) -> Tuple[Any, ...]:
    N, M = mix.shape
    HC = gh_pre.shape[1]

    grad_mix = torch.empty_like(mix, dtype=torch.float32)
    grad_z = torch.empty_like(mix, dtype=torch.float32)
    factor = torch.empty((N,), device=mix.device, dtype=torch.float32)
    grad_res_flat = grad_res_logits.reshape(N, HC * HC).contiguous()

    block_n = 32
    block_hc = max(2, triton.next_power_of_2(HC))
    block_res = max(4, triton.next_power_of_2(HC * HC))
    g = min(triton.cdiv(N, block_n), _get_cores())

    part_gb = torch.empty((g, M), device=mix.device, dtype=torch.float32)
    part_ga = torch.empty((g, 3), device=mix.device, dtype=torch.float32)
    invr_arg = invr if invr is not None else torch.ones((N,), device=mix.device, dtype=torch.float32)

    _mhc_coeffs_bwd_assemble_kernel_npu[(g,)](
        mix,
        b,
        invr_arg,
        gh_pre,
        gh_post,
        grad_res_flat,
        alpha_pre,
        alpha_post,
        alpha_res,
        grad_mix,
        grad_z,
        factor,
        part_gb,
        part_ga,
        N,
        K,
        M,
        HC=HC,
        post_mult=float(post_mult),
        stride_mn=mix.stride(0),
        stride_ghn=gh_pre.stride(0),
        stride_grn=grad_res_flat.stride(0),
        BLOCK_N=block_n,
        BLOCK_HC=block_hc,
        BLOCK_RES=block_res,
    )
    grad_b = part_gb.sum(dim=0)
    grad_ga = part_ga.sum(dim=0)
    if invr is not None:
        return grad_mix, grad_b, grad_ga[0], grad_ga[1], grad_ga[2], grad_z, factor
    return grad_mix, grad_b, grad_ga[0], grad_ga[1], grad_ga[2]


# ---------------------------------------------------------------------------
# Autograd Functions
# ---------------------------------------------------------------------------


def _flatten_tokens(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
    assert x.dim() >= 3
    return x.contiguous().view(-1, x.shape[-2], x.shape[-1]), x.shape


class LigerMHCCoeffsFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx: Any,
        x: torch.Tensor,
        phi: torch.Tensor,
        b: torch.Tensor,
        alpha_pre: torch.Tensor,
        alpha_post: torch.Tensor,
        alpha_res: torch.Tensor,
        allow_fp32: bool,
        tmax: int,
        rms_eps: float,
        pre_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if allow_fp32:
            assert x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        else:
            assert x.dtype in (torch.bfloat16, torch.float16)

        x_shape = x.shape
        x_flat, _ = _flatten_tokens(x)
        N, HC, C = x_flat.shape
        K = HC * C
        x_mat = x_flat.view(-1, K)

        assert phi.dim() == 2 and phi.shape[0] == K
        M = int(phi.shape[1])
        assert b.shape == (M,)

        mix, invr = mhc_mm_norm_fwd(x_mat, phi, eps=float(rms_eps))

        need_hist = any(ctx.needs_input_grad)
        if need_hist:
            h_pre, h_post, h_res, hist = mhc_split_sinkhorn_fwd(
                mix,
                b,
                alpha_pre,
                alpha_post,
                alpha_res,
                tmax=int(tmax),
                pre_eps=float(pre_eps),
                sinkhorn_eps=float(sinkhorn_eps),
                post_mult=float(post_mult),
                return_hist=True,
            )
        else:
            h_pre, h_post, h_res = mhc_split_sinkhorn_fwd(
                mix,
                b,
                alpha_pre,
                alpha_post,
                alpha_res,
                tmax=int(tmax),
                pre_eps=float(pre_eps),
                sinkhorn_eps=float(sinkhorn_eps),
                post_mult=float(post_mult),
            )
            hist = None

        if hist is not None:
            ctx.save_for_backward(x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res, hist)
        else:
            ctx.save_for_backward(x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res)
        ctx.meta = (x_shape, HC, C, int(tmax), float(sinkhorn_eps), float(post_mult), hist is not None)

        outer = x_shape[:-2]
        return (
            h_pre.view(*outer, HC),
            h_post.view(*outer, HC),
            h_res.view(*outer, HC, HC),
        )

    @staticmethod
    @ensure_contiguous
    def backward(ctx: Any, grad_h_pre, grad_h_post, grad_h_res):
        saved = ctx.saved_tensors
        x_shape, HC, C, tmax, sinkhorn_eps, post_mult, has_hist = ctx.meta
        if has_hist:
            x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res, hist = saved
        else:
            x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res = saved
            hist = None
        N, K = x_mat.shape

        gh_pre = (
            grad_h_pre.view(-1, HC).to(torch.float32)
            if grad_h_pre is not None
            else torch.zeros((N, HC), device=mix.device, dtype=torch.float32)
        )
        gh_post = (
            grad_h_post.view(-1, HC).to(torch.float32)
            if grad_h_post is not None
            else torch.zeros((N, HC), device=mix.device, dtype=torch.float32)
        )
        gh_res = (
            grad_h_res.view(-1, HC, HC).to(torch.float32)
            if grad_h_res is not None
            else torch.zeros((N, HC, HC), device=mix.device, dtype=torch.float32)
        )

        if grad_h_res is not None:
            grad_res_logits = mhc_sinkhorn_bwd(
                mix, b, alpha_res, gh_res, tmax=tmax, sinkhorn_eps=sinkhorn_eps, hist=hist
            )
        else:
            grad_res_logits = gh_res

        grad_mix, grad_b, grad_alpha_pre, grad_alpha_post, grad_alpha_res, grad_z, factor = mhc_coeffs_bwd_assemble(
            mix,
            b,
            gh_pre,
            gh_post,
            grad_res_logits,
            alpha_pre,
            alpha_post,
            alpha_res,
            post_mult=post_mult,
            invr=invr,
            K=K,
        )

        grad_x_mat, grad_phi = mhc_mm_norm_bwd(x_mat, phi, mix, invr, grad_mix, grad_z=grad_z, factor=factor)
        grad_x = grad_x_mat.view(x_shape)

        return (
            grad_x,
            grad_phi,
            grad_b,
            grad_alpha_pre,
            grad_alpha_post,
            grad_alpha_res,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _mhc_pre_fwd_fast(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not h_pre.is_contiguous():
        h_pre = h_pre.contiguous()
    if h_pre.dtype != torch.float32:
        h_pre = h_pre.to(torch.float32)
    ndim = x.ndim
    if ndim == 4:
        B, T, HC, C = x.shape
        N = B * T
        out = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
    elif ndim == 3:
        N, HC, C = x.shape
        out = torch.empty((N, C), device=x.device, dtype=x.dtype)
    else:
        outer = x.shape[:-2]
        HC, C = x.shape[-2], x.shape[-1]
        N = math.prod(outer)
        out = torch.empty((*outer, C), device=x.device, dtype=x.dtype)
    return _mhc_pre_fwd_contig(x, h_pre, out, N, HC, C)


class _LigerMHCPreAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        if not x.is_contiguous():
            x = x.contiguous()
        if not h_pre.is_contiguous():
            h_pre = h_pre.contiguous()
        if h_pre.dtype != torch.float32:
            h_pre = h_pre.to(torch.float32)
        ndim = x.ndim
        if ndim == 4:
            B, T, HC, C = x.shape
            N = B * T
            out = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        elif ndim == 3:
            N, HC, C = x.shape
            out = torch.empty((N, C), device=x.device, dtype=x.dtype)
        else:
            outer = x.shape[:-2]
            HC, C = x.shape[-2], x.shape[-1]
            N = math.prod(outer)
            out = torch.empty((*outer, C), device=x.device, dtype=x.dtype)
        _mhc_pre_fwd_contig(x, h_pre, out, N, HC, C)
        ctx.save_for_backward(x, h_pre)
        ctx.hc_c = (N, HC, C)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        x, h_pre = ctx.saved_tensors
        N, HC, C = ctx.hc_c
        grad_x = torch.empty_like(x)
        grad_h = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        _mhc_pre_bwd_contig(x, h_pre, grad_out, grad_x, grad_h, N, HC, C)
        return grad_x, grad_h


class LigerMHCPreFunction(_LigerMHCPreAutograd):
    @staticmethod
    def apply(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not (x.requires_grad or h_pre.requires_grad):
            return _mhc_pre_fwd_fast(x, h_pre)
        return _LigerMHCPreAutograd.apply(x, h_pre)


def _mhc_post_res_fwd_fast(
    x: torch.Tensor, f_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not f_out.is_contiguous():
        f_out = f_out.contiguous()
    if not h_post.is_contiguous():
        h_post = h_post.contiguous()
    if not h_res.is_contiguous():
        h_res = h_res.contiguous()
    x_shape = x.shape
    x_flat, _ = _flatten_tokens(x)
    _, HC, C = x_flat.shape
    f_flat = f_out.view(-1, C)
    h_post_flat = h_post.view(-1, HC)
    if h_post_flat.dtype != torch.float32:
        h_post_flat = h_post_flat.to(torch.float32)
    h_res_flat = h_res.view(-1, HC, HC)
    if h_res_flat.dtype != torch.float32:
        h_res_flat = h_res_flat.to(torch.float32)
    out = mhc_post_res_fwd(x_flat, f_flat, h_post_flat, h_res_flat)
    return out.view(*x_shape)


class _LigerMHCPostResAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, f_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        if not x.is_contiguous():
            x = x.contiguous()
        if not f_out.is_contiguous():
            f_out = f_out.contiguous()
        if not h_post.is_contiguous():
            h_post = h_post.contiguous()
        if not h_res.is_contiguous():
            h_res = h_res.contiguous()
        x_shape = x.shape
        x_flat, _ = _flatten_tokens(x)
        _, HC, C = x_flat.shape
        f_flat = f_out.view(-1, C)
        h_post_flat = h_post.view(-1, HC)
        if h_post_flat.dtype != torch.float32:
            h_post_flat = h_post_flat.to(torch.float32)
        h_res_flat = h_res.view(-1, HC, HC)
        if h_res_flat.dtype != torch.float32:
            h_res_flat = h_res_flat.to(torch.float32)
        out = mhc_post_res_fwd(x_flat, f_flat, h_post_flat, h_res_flat)
        ctx.save_for_backward(x_flat, f_flat, h_post_flat, h_res_flat)
        ctx.x_shape = x_shape
        return out.view(*x_shape)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        x_flat, f_flat, h_post_flat, h_res_flat = ctx.saved_tensors
        x_shape = ctx.x_shape
        _, HC, C = x_flat.shape
        go = grad_out.view(-1, HC, C)

        grad_x, grad_f, grad_hpost, grad_hres = mhc_post_res_bwd(x_flat, f_flat, h_post_flat, h_res_flat, go)

        outer = x_shape[:-2]
        return (
            grad_x.view(*x_shape),
            grad_f.view(*outer, C),
            grad_hpost.view(*outer, HC),
            grad_hres.view(*outer, HC, HC),
        )


class LigerMHCPostResFunction(_LigerMHCPostResAutograd):
    @staticmethod
    def apply(x: torch.Tensor, f_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not (
            x.requires_grad or f_out.requires_grad or h_post.requires_grad or h_res.requires_grad
        ):
            return _mhc_post_res_fwd_fast(x, f_out, h_post, h_res)
        return _LigerMHCPostResAutograd.apply(x, f_out, h_post, h_res)
