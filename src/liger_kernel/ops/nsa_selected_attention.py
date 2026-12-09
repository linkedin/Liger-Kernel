"""
Native Sparse Attention (arXiv 2502.11089) — selected block-sparse branch, Triton.

This is *the* NSA kernel: exact causal attention restricted to the top-n selection
blocks chosen per query (paper Eq. 11-12). It follows the paper's hardware-aligned
design (Section 3.4):

* **Group-centric.** One program owns one query position and one KV head, and loads
  the queries of *every* query head in that GQA group as the rows of one tile
  (padded to 16 rows for ``tl.dot``). Each selected KV block is loaded once and
  reused by the whole group. K/V are never expanded to the query heads.
* **Index-driven.** The program walks its ``n`` selected block indices directly, so
  the forward and dQ work is ``O(S * n * l')`` (linear in sequence length) instead of
  scanning every key tile below the diagonal.
* **Deterministic dK/dV.** The selection is a fixed (non-differentiable) index set, so
  the backward inverts it into a per-block query list (CSR, built with a stable sort)
  and a KV-block-parallel kernel gathers exactly the queries that selected each
  block, accumulating all heads of the group into one tile. There are no atomics,
  so the backward is bit-for-bit reproducible, and its work is also ``O(S * n * l')``.

FlashAttention-2 (arXiv 2307.08691) online-softmax forward + recompute-from-LSE
backward. Kernel structure informed by the public NSA references
XunhaoLai/native-sparse-attention-triton (Apache-2.0) and
fla-org/native-sparse-attention (MIT); no code copied verbatim.
"""

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import is_hip

LOG2E: tl.constexpr = 1.4426950408889634


def _num_warps(block: int) -> int:
    # Portable warp count: cap on HIP (warp=64) so block-threads stay <= 1024.
    if block >= 128:
        return 8 if not is_hip() else 4
    return 4


def _pick_block_n(selection_block_size: int) -> int:
    """Largest key sub-tile in {64,32,16} that divides the selection block (``tl.dot`` needs >= 16)."""
    for cand in (64, 32, 16):
        if selection_block_size % cand == 0:
            return cand
    raise ValueError(
        f"selection_block_size ({selection_block_size}) must be a multiple of 16, 32, or 64 "
        "for the selected-attention kernel."
    )


@triton.jit
def _selected_fwd_kernel(
    Q,  # [B*Hq, S, D]
    K,  # [B*Hkv, S, D]
    V,
    IDX,  # [B*Hkv, S, NUM_SEL] int32, -1 = unused slot
    Out,  # [B*Hq, S, D]
    LSE,  # [B*Hq, S] fp32, log2 domain
    seq_len,
    qk_scale,  # scale * log2(e)
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    NUM_SEL: tl.constexpr,
    SEL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    pid_bkv = tl.program_id(1).to(tl.int64)

    offs_g = tl.arange(0, GROUP_PAD)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n0 = tl.arange(0, BLOCK_N)
    g_mask = offs_g < GROUP
    d_mask = offs_d < HEAD_DIM
    gd_mask = g_mask[:, None] & d_mask[None, :]

    q_rows = (pid_bkv * GROUP + offs_g).to(tl.int64) * seq_len + t  # row of (head, t) in [B*Hq*S]
    q = tl.load(Q + q_rows[:, None] * HEAD_DIM + offs_d[None, :], mask=gd_mask, other=0.0)
    kv_base = pid_bkv * seq_len * HEAD_DIM
    idx_base = (pid_bkv * seq_len + t) * NUM_SEL

    m_i = tl.full([GROUP_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([GROUP_PAD], tl.float32)
    acc = tl.zeros([GROUP_PAD, BLOCK_D], tl.float32)

    for i in range(NUM_SEL):
        blk = tl.load(IDX + idx_base + i)
        if blk >= 0:
            for sub in range(0, SEL_BLOCK, BLOCK_N):
                offs_n = blk * SEL_BLOCK + sub + offs_n0
                n_valid = (offs_n <= t) & (offs_n < seq_len)
                kv_mask = n_valid[:, None] & d_mask[None, :]
                k = tl.load(K + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
                s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
                s = tl.where(n_valid[None, :], s, float("-inf"))

                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                alpha = tl.exp2(m_i - m_safe)
                p = tl.exp2(s - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
                m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    lse = m_i + tl.log2(l_safe)
    tl.store(Out + q_rows[:, None] * HEAD_DIM + offs_d[None, :], acc.to(Out.dtype.element_ty), mask=gd_mask)
    tl.store(LSE + q_rows, lse, mask=g_mask)


@triton.jit
def _selected_bwd_preprocess(
    Out,
    DO,
    DELTA,
    n_rows,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask = (offs_m[:, None] < n_rows) & (offs_d[None, :] < HEAD_DIM)
    o = tl.load(Out + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    do = tl.load(DO + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.store(DELTA + offs_m, tl.sum(o * do, axis=1), mask=offs_m < n_rows)


@triton.jit
def _selected_bwd_dq_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    IDX,
    DQ,
    seq_len,
    scale,
    qk_scale,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    NUM_SEL: tl.constexpr,
    SEL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0)
    pid_bkv = tl.program_id(1).to(tl.int64)

    offs_g = tl.arange(0, GROUP_PAD)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n0 = tl.arange(0, BLOCK_N)
    g_mask = offs_g < GROUP
    d_mask = offs_d < HEAD_DIM
    gd_mask = g_mask[:, None] & d_mask[None, :]

    q_rows = (pid_bkv * GROUP + offs_g).to(tl.int64) * seq_len + t
    q = tl.load(Q + q_rows[:, None] * HEAD_DIM + offs_d[None, :], mask=gd_mask, other=0.0)
    do = tl.load(DO + q_rows[:, None] * HEAD_DIM + offs_d[None, :], mask=gd_mask, other=0.0)
    lse = tl.load(LSE + q_rows, mask=g_mask, other=0.0)
    delta = tl.load(DELTA + q_rows, mask=g_mask, other=0.0)
    kv_base = pid_bkv * seq_len * HEAD_DIM
    idx_base = (pid_bkv * seq_len + t) * NUM_SEL

    dq = tl.zeros([GROUP_PAD, BLOCK_D], tl.float32)
    for i in range(NUM_SEL):
        blk = tl.load(IDX + idx_base + i)
        if blk >= 0:
            for sub in range(0, SEL_BLOCK, BLOCK_N):
                offs_n = blk * SEL_BLOCK + sub + offs_n0
                n_valid = (offs_n <= t) & (offs_n < seq_len)
                kv_mask = n_valid[:, None] & d_mask[None, :]
                k = tl.load(K + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
                v = tl.load(V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=kv_mask, other=0.0)
                s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
                p = tl.where(n_valid[None, :] & g_mask[:, None], tl.exp2(s - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k, input_precision="ieee")

    dq = dq * scale
    tl.store(DQ + q_rows[:, None] * HEAD_DIM + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=gd_mask)


@triton.jit
def _selected_bwd_dkdv_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    DELTA,
    QLIST,  # [B*Hkv, S*NUM_SEL] int32: queries grouped by the block they selected (ascending)
    QOFF,  # [B*Hkv, num_blocks + 1] int32: CSR offsets into QLIST per selection block
    DK,
    DV,
    seq_len,
    num_blocks,
    scale,
    qk_scale,
    GROUP: tl.constexpr,
    NUM_SEL: tl.constexpr,
    SEL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program per (key sub-tile, batch * KV head). It visits only the queries that
    # selected this key tile's block, for every query head of the group, and owns its
    # dK/dV tile outright: one deterministic write, no atomics.
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1).to(tl.int64)

    n_start = pid_n * BLOCK_N
    j = n_start // SEL_BLOCK
    offs_n = n_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    offs_q0 = tl.arange(0, BLOCK_Q)
    d_mask = offs_d < HEAD_DIM
    n_mask = (offs_n[:, None] < seq_len) & d_mask[None, :]

    kv_base = pid_bkv * seq_len * HEAD_DIM
    k = tl.load(K + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask, other=0.0)
    v = tl.load(V + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], mask=n_mask, other=0.0)
    dk = tl.zeros([BLOCK_N, BLOCK_D], tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], tl.float32)

    off_base = pid_bkv * (num_blocks + 1)
    q_start = tl.load(QOFF + off_base + j)
    q_end = tl.load(QOFF + off_base + j + 1)
    qlist_base = pid_bkv * seq_len * NUM_SEL
    # One flat loop over (query chunk, head of the group). A nested chunk/head loop
    # makes Triton 3.4's TMEM hoisting pass fail on sm_100.
    num_iters = tl.cdiv(q_end - q_start, BLOCK_Q) * GROUP
    for it in range(num_iters):
        g = it % GROUP
        offs_c = q_start + (it // GROUP) * BLOCK_Q + offs_q0
        c_valid = offs_c < q_end
        tq = tl.load(QLIST + qlist_base + offs_c, mask=c_valid, other=0)
        validT = c_valid[None, :] & (offs_n[:, None] <= tq[None, :]) & (offs_n[:, None] < seq_len)
        q_rows = (pid_bkv * GROUP + g) * seq_len + tq.to(tl.int64)
        # Key-major formulation (as in the Triton fused-attention tutorial): no dot
        # operand is a tl.trans of a computed tile.
        qT = tl.load(
            Q + q_rows[None, :] * HEAD_DIM + offs_d[:, None], mask=d_mask[:, None] & c_valid[None, :], other=0.0
        )
        do = tl.load(
            DO + q_rows[:, None] * HEAD_DIM + offs_d[None, :], mask=c_valid[:, None] & d_mask[None, :], other=0.0
        )
        lse = tl.load(LSE + q_rows, mask=c_valid, other=0.0)
        delta = tl.load(DELTA + q_rows, mask=c_valid, other=0.0)

        sT = tl.dot(k, qT, input_precision="ieee") * qk_scale
        pT = tl.where(validT, tl.exp2(sT - lse[None, :]), 0.0)
        dv += tl.dot(pT.to(do.dtype), do, input_precision="ieee")
        dpT = tl.dot(v, tl.trans(do), input_precision="ieee")
        dsT = pT * (dpT - delta[None, :])
        dk += tl.dot(dsT.to(qT.dtype), tl.trans(qT), input_precision="ieee")

    dk = dk * scale
    tl.store(DK + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=n_mask)
    tl.store(DV + kv_base + offs_n[:, None] * HEAD_DIM + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=n_mask)


def _launch_cfg(group: int, head_dim: int, selection_block_size: int):
    return dict(
        GROUP=group,
        GROUP_PAD=max(16, triton.next_power_of_2(group)),
        SEL_BLOCK=selection_block_size,
        BLOCK_N=_pick_block_n(selection_block_size),
        HEAD_DIM=head_dim,
        BLOCK_D=max(16, triton.next_power_of_2(head_dim)),
    )


def _build_query_lists(idx: torch.Tensor, num_blocks: int):
    """Invert ``[BKV, S, n]`` block indices into per-block query lists (CSR).

    Returns ``(qlist, qoff)``: ``qlist[b]`` holds query positions grouped by the block
    they selected, ascending within each block (stable sort keeps it deterministic);
    ``qoff[b, j]:qoff[b, j + 1]`` is block ``j``'s slice. Unused (-1) slots sort last.
    """
    bkv, seq_len, n = idx.shape
    flat = idx.reshape(bkv, seq_len * n).long()
    flat = torch.where(flat < 0, num_blocks, flat)
    order = torch.sort(flat, dim=-1, stable=True).indices
    qlist = (order // n).to(torch.int32).contiguous()
    counts = torch.zeros((bkv, num_blocks + 1), device=idx.device, dtype=torch.int64)
    counts.scatter_add_(1, flat, torch.ones_like(flat))
    qoff = torch.zeros((bkv, num_blocks + 1), device=idx.device, dtype=torch.int32)
    qoff[:, 1:] = torch.cumsum(counts[:, :num_blocks], dim=-1).to(torch.int32)
    return qlist, qoff.contiguous()


def selected_attention_forward(q, k, v, idx, selection_block_size, scale):
    b, hq, seq_len, head_dim = q.shape
    hkv = k.shape[1]
    num_sel = idx.shape[-1]
    cfg = _launch_cfg(hq // hkv, head_dim, selection_block_size)
    o = torch.empty_like(q)
    lse = torch.empty((b, hq, seq_len), device=q.device, dtype=torch.float32)
    _selected_fwd_kernel[(seq_len, b * hkv)](
        q,
        k,
        v,
        idx,
        o,
        lse,
        seq_len,
        scale * 1.4426950408889634,
        NUM_SEL=num_sel,
        num_warps=_num_warps(cfg["BLOCK_D"]),
        num_stages=2,
        **cfg,
    )
    return o, lse


def selected_attention_backward(do, q, k, v, o, lse, idx, selection_block_size, scale):
    b, hq, seq_len, head_dim = q.shape
    hkv = k.shape[1]
    num_sel = idx.shape[-1]
    num_blocks = triton.cdiv(seq_len, selection_block_size)
    cfg = _launch_cfg(hq // hkv, head_dim, selection_block_size)
    qk_scale = scale * 1.4426950408889634

    n_rows = b * hq * seq_len
    delta = torch.empty((b, hq, seq_len), device=q.device, dtype=torch.float32)
    _selected_bwd_preprocess[(triton.cdiv(n_rows, 64),)](
        o, do, delta, n_rows, HEAD_DIM=head_dim, BLOCK_D=cfg["BLOCK_D"], BLOCK_M=64, num_warps=4
    )

    dq = torch.empty_like(q)
    _selected_bwd_dq_kernel[(seq_len, b * hkv)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        idx,
        dq,
        seq_len,
        scale,
        qk_scale,
        NUM_SEL=num_sel,
        num_warps=_num_warps(cfg["BLOCK_D"]),
        num_stages=2,
        **cfg,
    )

    qlist, qoff = _build_query_lists(idx.view(b * hkv, seq_len, num_sel), num_blocks)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _selected_bwd_dkdv_kernel[(triton.cdiv(seq_len, cfg["BLOCK_N"]), b * hkv)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        qlist,
        qoff,
        dk,
        dv,
        seq_len,
        num_blocks,
        scale,
        qk_scale,
        GROUP=cfg["GROUP"],
        NUM_SEL=num_sel,
        SEL_BLOCK=selection_block_size,
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_Q=32,
        HEAD_DIM=head_dim,
        BLOCK_D=cfg["BLOCK_D"],
        num_warps=_num_warps(cfg["BLOCK_D"]),
        num_stages=2,
    )
    return dq, dk, dv


class LigerNSASelectedAttentionFunction(torch.autograd.Function):
    """Selected block-sparse attention, index-driven and GQA-native.

    q: ``[B, Hq, S, D]``; k/v: ``[B, Hkv, S, D]``; idx: ``[B, Hkv, S, n]`` int32 block ids
    (``-1`` = unused), shared by the query heads of each KV group.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, q, k, v, idx, selection_block_size, scale):
        o, lse = selected_attention_forward(q, k, v, idx, selection_block_size, scale)
        ctx.save_for_backward(q, k, v, o, lse, idx)
        ctx.selection_block_size = selection_block_size
        ctx.scale = scale
        return o

    @staticmethod
    @ensure_contiguous
    def backward(ctx, do):
        q, k, v, o, lse, idx = ctx.saved_tensors
        dq, dk, dv = selected_attention_backward(do, q, k, v, o, lse, idx, ctx.selection_block_size, ctx.scale)
        return dq, dk, dv, None, None, None


def selection_mask_to_indices(selected: torch.Tensor) -> torch.Tensor:
    """``[..., num_blocks]`` bool mask -> ``[..., n_max]`` int32 block ids, ``-1`` padded."""
    n_max = max(1, int(selected.sum(-1).max().item())) if selected.numel() else 1
    vals, order = torch.sort(selected.to(torch.uint8), dim=-1, descending=True, stable=True)
    vals, order = vals[..., :n_max], order[..., :n_max]
    return torch.where(vals > 0, order, -1).to(torch.int32).contiguous()


def nsa_selected_attention(q, k, v, selected, selection_block_size, scale):
    """Selected block-sparse branch with native GQA support.

    q: ``[B, Hq, S, D]``; k, v: ``[B, Hkv, S, D]`` (Hkv divides Hq). ``selected`` is either
    a ``[B, Hkv, S, num_blocks]`` boolean block mask (from :func:`select_blocks`) or
    ``[B, Hkv, S, n]`` int32 block indices with ``-1`` padding (from the fused routing
    kernel). Selections must be causal (no block past the query's own). Returns
    ``[B, Hq, S, D]``.
    """
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError(f"num_query_heads ({q.shape[1]}) must be divisible by num_kv_heads ({k.shape[1]}).")
    if selected.dtype == torch.bool:
        idx = selection_mask_to_indices(selected)
    else:
        idx = selected.to(torch.int32).contiguous()
    return LigerNSASelectedAttentionFunction.apply(q, k, v, idx, selection_block_size, scale)
