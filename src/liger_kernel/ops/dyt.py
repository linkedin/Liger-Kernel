import operator

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import compare_version
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import get_npu_core_count
from liger_kernel.ops.utils import infer_device
from liger_kernel.utils import is_npu_available

if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
    try:
        # typical import path with dispatch available
        from triton.language.extra.libdevice import tanh
    except ModuleNotFoundError:
        # for working with NGC containers
        from triton.language.extra.cuda.libdevice import tanh
else:
    from triton.language.math import tanh

_DYT_SHORT_MAX_N = 512
_DYT_SHORT_MIN_M = 128


@triton.jit
def _dyt_fwd_2d_kernel(
    X,
    Y,
    Alpha,
    Gamma,
    Beta,
    HAVE_BETA: tl.constexpr,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    row_ids = tl.cast(tl.program_id(0), tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_ids = tl.arange(0, TILE_N)
    col_mask = col_ids < N
    mask = (row_ids[:, None] < M) & col_mask[None, :]
    offsets = row_ids[:, None] * N + col_ids[None, :]

    alpha = tl.load(Alpha).to(tl.float32)
    gamma = tl.load(Gamma + col_ids, mask=col_mask, other=0.0).to(tl.float32)
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)

    y = tanh(alpha * x) * gamma[None, :]
    if HAVE_BETA:
        beta = tl.load(Beta + col_ids, mask=col_mask, other=0.0).to(tl.float32)
        y += beta[None, :]
    tl.store(Y + offsets, y, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn}, num_stages=ns, num_warps=nw)
        for bn in [1024, 2048, 4096]
        for ns in [1, 2]
        for nw in [4, 8, 16]
    ],
    key=["N"],
)
@triton.jit
def _dyt_fwd_kernel(X, Y, Alpha, Gamma, Beta, HAVE_BETA: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    col = tl.cast(tl.program_id(1), tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    row_id = tl.cast(tl.program_id(0), tl.int64)

    X += row_id * N
    Y += row_id * N
    alpha = tl.load(Alpha).to(tl.float32)

    gamma = tl.load(Gamma + col, mask=mask, other=0.0).to(tl.float32)

    x = tl.load(X + col, mask=mask, other=0.0).to(tl.float32)

    tanh_x = tanh(alpha * x)
    y = tanh_x * gamma
    if HAVE_BETA:
        beta = tl.load(Beta + col, mask=mask, other=0.0).to(tl.float32)
        y += beta
    tl.store(Y + col, y, mask=mask)


@triton.jit
def _dyt_bwd_2d_kernel(
    DY,
    DX,
    DA,
    DG,
    DB,
    X,
    Alpha,
    Gamma,
    HAVE_BETA: tl.constexpr,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid = tl.cast(tl.program_id(0), tl.int64)
    num_groups = tl.cast(tl.num_programs(0), tl.int64)
    num_row_tiles = tl.cdiv(M, BLOCK_M)

    col_ids = tl.arange(0, TILE_N)
    col_mask = col_ids < N

    alpha = tl.load(Alpha).to(tl.float32)
    gamma = tl.load(Gamma + col_ids, mask=col_mask, other=0.0).to(tl.float32)

    da_acc = tl.zeros((BLOCK_M, TILE_N), dtype=tl.float32)
    dg_acc = tl.zeros((BLOCK_M, TILE_N), dtype=tl.float32)
    if HAVE_BETA:
        db_acc = tl.zeros((BLOCK_M, TILE_N), dtype=tl.float32)

    for tile_id in range(pid, num_row_tiles, num_groups):
        row_ids = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = (row_ids[:, None] < M) & col_mask[None, :]
        offsets = row_ids[:, None] * N + col_ids[None, :]

        x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offsets, mask=mask, other=0.0).to(tl.float32)

        tanh_x = tanh(alpha * x)
        if HAVE_BETA:
            db_acc += dy
        dg_acc += dy * tanh_x
        tmp = (1.0 - tanh_x * tanh_x) * dy * gamma[None, :]
        da_acc += x * tmp
        dx = alpha * tmp
        tl.store(DX + offsets, dx, mask=mask)

    tl.store(DG + pid * N + col_ids, tl.sum(dg_acc, axis=0), mask=col_mask)
    if HAVE_BETA:
        tl.store(DB + pid * N + col_ids, tl.sum(db_acc, axis=0), mask=col_mask)
    tl.store(DA + pid, tl.sum(da_acc))


@triton.jit
def _dyt_bwd_reduce_kernel(
    DA_PART,
    DG_PART,
    DB_PART,
    DA_OUT,
    DG_OUT,
    DB_OUT,
    NUM_GROUPS,
    DA_LEN,
    N: tl.constexpr,
    HAVE_BETA: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        da_acc = tl.full((), 0.0, dtype=tl.float32)
        g_ids = tl.arange(0, BLOCK_G)
        for g0 in range(0, DA_LEN, BLOCK_G):
            offs = g0 + g_ids
            da_acc += tl.sum(tl.load(DA_PART + offs, mask=offs < DA_LEN, other=0.0), axis=0)
        tl.store(DA_OUT, da_acc.to(DA_OUT.dtype.element_ty))
    else:
        col_ids = (pid - 1) * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = col_ids < N
        g_ids = tl.arange(0, BLOCK_G)
        dg_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if HAVE_BETA:
            db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g0 in range(0, NUM_GROUPS, BLOCK_G):
            rows = g0 + g_ids
            rmask = rows < NUM_GROUPS
            offs = rows[:, None].to(tl.int64) * N + col_ids[None, :]
            mask = rmask[:, None] & col_mask[None, :]
            dg_acc += tl.sum(tl.load(DG_PART + offs, mask=mask, other=0.0), axis=0)
            if HAVE_BETA:
                db_acc += tl.sum(tl.load(DB_PART + offs, mask=mask, other=0.0), axis=0)
        tl.store(DG_OUT + col_ids, dg_acc.to(DG_OUT.dtype.element_ty), mask=col_mask)
        if HAVE_BETA:
            tl.store(DB_OUT + col_ids, db_acc.to(DB_OUT.dtype.element_ty), mask=col_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn}, num_stages=ns, num_warps=nw)
        for bn in [1024, 2048, 4096]
        for ns in [1, 2]
        for nw in [4, 8, 16]
    ],
    key=["N"],
    # DA is indexed by program_id(0), so different BLOCK_N configs write to
    # different slot counts per SM. Autotune trials don't zero outputs between
    # runs, so stale slots from a prior trial would leak into da.sum(). Reset
    # DA between trials to isolate each config's writes.
    reset_to_zero=["DA"],
)
@triton.jit
def _dyt_bwd_kernel(
    DY, DX, DA, DG, DB, X, Alpha, Gamma, HAVE_BETA: tl.constexpr, M, N: tl.constexpr, BLOCK_N: tl.constexpr
):
    col = tl.cast(tl.program_id(0), tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    start_row_id = tl.cast(tl.program_id(1), tl.int64)

    alpha = tl.load(Alpha).to(tl.float32)
    da_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    gamma = tl.load(Gamma + col, mask=mask, other=0.0).to(tl.float32)
    dg = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAVE_BETA:
        db = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for row_id in range(start_row_id, M, tl.num_programs(1)):
        x = tl.load(X + row_id * N + col, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row_id * N + col, mask=mask, other=0.0).to(tl.float32)
        tanh_x = tanh(alpha * x)
        if HAVE_BETA:
            db += dy
        dg += dy * tanh_x
        tmp = (1 - tanh_x * tanh_x) * dy * gamma
        da_acc += x * tmp
        dx = alpha * tmp
        tl.store(DX + row_id * N + col, dx, mask=mask)

    da = tl.sum(da_acc, 0)
    tl.store(DG + start_row_id * N + col, dg, mask=mask)
    if HAVE_BETA:
        tl.store(DB + start_row_id * N + col, db, mask=mask)
    tl.store(DA + start_row_id * tl.cdiv(N, 512) + tl.program_id(0), da)


def liger_dyt_fwd(x, alpha, gamma, beta):
    assert x.is_contiguous()
    HAVE_BETA = True if beta is not None else False
    input_shape = x.shape
    x = x.view(-1, input_shape[-1])
    M, N = x.shape

    y = torch.empty_like(x)

    if N <= _DYT_SHORT_MAX_N and M >= _DYT_SHORT_MIN_M:
        tile_n = max(16, triton.next_power_of_2(N))
        block_m = max(1, 2048 // tile_n)
        grid = (triton.cdiv(M, block_m),)
        _dyt_fwd_2d_kernel[grid](
            x,
            y,
            alpha,
            gamma,
            beta,
            HAVE_BETA,
            M,
            N,
            BLOCK_M=block_m,
            TILE_N=tile_n,
            num_warps=4,
        )
        return y.view(input_shape)

    # CUDA limits grid dimensions 1 and 2 to 65535 programs, so the row count has to go on dimension 0.
    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))
    _dyt_fwd_kernel[grid](
        x,
        y,
        alpha,
        gamma,
        beta,
        HAVE_BETA,
        N,
    )
    return y.view(input_shape)


def liger_dyt_bwd(dy, x, alpha, gamma, beta):
    assert dy.is_contiguous()
    input_shape = x.shape
    x = x.view(-1, input_shape[-1])
    M, N = x.shape
    HAVE_BETA = True if beta is not None else False

    device = infer_device()
    if device == "cuda":
        NUM_SMS = torch.cuda.get_device_properties(x.device).multi_processor_count
    elif device == "xpu":
        NUM_SMS = torch.xpu.get_device_properties(x.device).gpu_subslice_count
    elif device == "npu":
        NUM_SMS = get_npu_core_count()
    dx = torch.empty_like(dy)

    if N <= _DYT_SHORT_MAX_N and M >= _DYT_SHORT_MIN_M:
        tile_n = max(16, triton.next_power_of_2(N))
        block_m = max(1, 512 // tile_n)
        num_row_tiles = triton.cdiv(M, block_m)
        num_groups = min(num_row_tiles, NUM_SMS * 2)
        da_part = torch.empty((num_groups,), dtype=torch.float32, device=x.device)
        dg_part = torch.empty((num_groups, N), dtype=torch.float32, device=x.device)
        db_part = torch.empty((num_groups, N), dtype=torch.float32, device=x.device) if HAVE_BETA else None
        _dyt_bwd_2d_kernel[(num_groups,)](
            dy,
            dx,
            da_part,
            dg_part,
            db_part,
            x,
            alpha,
            gamma,
            HAVE_BETA,
            M,
            N,
            BLOCK_M=block_m,
            TILE_N=tile_n,
            num_warps=4,
        )
        da = torch.empty((1,), dtype=x.dtype, device=x.device)
        dg = torch.empty((N,), dtype=gamma.dtype, device=x.device)
        db = torch.empty((N,), dtype=x.dtype, device=x.device) if HAVE_BETA else None
        red_bn = min(64, tile_n)
        red_bg = 32
        _dyt_bwd_reduce_kernel[(1 + triton.cdiv(N, red_bn),)](
            da_part,
            dg_part,
            db_part,
            da,
            dg,
            db,
            num_groups,
            num_groups,
            N,
            HAVE_BETA,
            BLOCK_G=red_bg,
            BLOCK_N=red_bn,
            num_warps=4,
        )
        return dx.view(input_shape), da, dg, db

    num_groups = min(NUM_SMS, M)
    da_cols = triton.cdiv(N, 512)
    da_part = torch.zeros(num_groups, da_cols, dtype=torch.float32, device=x.device)
    dg_part = torch.empty(num_groups, N, dtype=torch.float32, device=x.device)
    db_part = torch.empty(num_groups, N, dtype=torch.float32, device=x.device) if HAVE_BETA else None

    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), num_groups)
    _dyt_bwd_kernel[grid](dy, dx, da_part, dg_part, db_part, x, alpha, gamma, HAVE_BETA, M, N)

    da = torch.empty((1,), dtype=x.dtype, device=x.device)
    dg = torch.empty((N,), dtype=gamma.dtype, device=x.device)
    db = torch.empty((N,), dtype=x.dtype, device=x.device) if HAVE_BETA else None
    red_bn = 64
    red_bg = 32
    _dyt_bwd_reduce_kernel[(1 + triton.cdiv(N, red_bn),)](
        da_part,
        dg_part,
        db_part,
        da,
        dg,
        db,
        num_groups,
        num_groups * da_cols,
        N,
        HAVE_BETA,
        BLOCK_G=red_bg,
        BLOCK_N=red_bn,
        num_warps=4,
    )
    return dx.view(input_shape), da, dg, db


class LigerDyTFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, alpha, gamma, beta):
        y = liger_dyt_fwd(x, alpha, gamma, beta)
        ctx.save_for_backward(x, alpha, gamma, beta)
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dy):
        x, alpha, gamma, beta = ctx.saved_tensors
        dx, dalpha, dgamma, dbeta = liger_dyt_bwd(dy, x, alpha, gamma, beta)
        return dx, dalpha, dgamma, dbeta
