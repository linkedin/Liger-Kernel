"""
Native Sparse Attention (arXiv 2502.11089) — fused block scoring + online top-n selection, Triton.

The routing step of NSA (paper Eq. 8-12) decides, for every query and every KV
group, which ``n`` selection blocks the selected-attention branch reads. The
reference computes it as

    p_cmp = softmax(q @ k_cmp^T)                # [B, Hq,  S, Nc]   (Eq. 8)
    p_slc = sum_{m,n} p_cmp[..., j*l'/d + m + n] # [B, Hq,  S, Nsel] (Eq. 9)
    p_slc = sum over the query heads of a group  # [B, Hkv, S, Nsel] (Eq. 10)
    topk(p_slc) with forced init/local blocks   #                    (Eq. 11-12)

which materializes the full fp32 compression-score matrix ``p_cmp``: ``S * S / d``
floats per query head, about 8 GB per layer at S = 32k with 32 query heads. This
module does the whole routing in two kernels without materializing it:

1. ``_cmp_lse_kernel``: per query head, the log-sum-exp of the compression scores
   (an online-softmax pass over compressed keys, the same quantity the compressed
   attention forward already produces).
2. ``_topk_select_kernel``: one program per (query tile, KV head). It walks the
   selection blocks in chunks of ``KP`` (= max(16, next power of two >= n)). For each chunk it
   loads the ``KP * l'/d`` compressed keys once and reuses them for every query head
   in the GQA group (group-centric), recomputes ``p = exp(s - lse)``, sums the group,
   maps compression scores to selection scores with one ``tl.dot`` against the
   fixed Eq. 9 overlap matrix, and merges the chunk into a running top-n kept in
   registers. Scores and block ids are packed into one int64 key so a single
   ``tl.sort`` performs the merge.

The output is a compact ``[B, Hkv, S, n]`` int32 index tensor (``-1`` pads rows
with fewer than ``n`` eligible blocks) instead of a dense score or mask matrix.
Routing is non-differentiable by design, so there is no backward.

Assumes ``l'/d`` is a power of two and ``l/d - 1 <= l'/d`` (true for the paper's
defaults l=32, d=16, l'=64). :func:`nsa_topk_supported` reports whether a config
qualifies; callers fall back to the PyTorch reference otherwise.
"""

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def nsa_topk_supported(
    compress_block_size: int,
    compress_stride: int,
    selection_block_size: int,
    num_selected_blocks: int,
) -> bool:
    """Whether the fused routing kernel handles this NSA configuration."""
    if compress_block_size % compress_stride or selection_block_size % compress_stride:
        return False
    lp = selection_block_size // compress_stride
    lc = compress_block_size // compress_stride
    return _is_pow2(lp) and lc - 1 <= lp and _chunk_width(num_selected_blocks) <= 128


def _chunk_width(num_selected_blocks: int) -> int:
    """Selection blocks per chunk == running top-k width: next power of two >= n, at least 16
    so the Eq. 9 ``tl.dot`` has N >= 16 on every backend. Only the first n are written out."""
    return max(16, triton.next_power_of_2(num_selected_blocks))


@triton.jit
def _overlap_weight(dd, LP: tl.constexpr, LC: tl.constexpr):
    """Eq. 9 weight: #{(m, n) : m < l'/d, n < l/d, m + n = dd}; 0 outside [0, LP + LC - 2]."""
    lo = tl.maximum(dd - (LC - 1), 0)
    hi = tl.minimum(dd, LP - 1)
    w = hi - lo + 1
    return tl.where((dd >= 0) & (w > 0), w, 0).to(tl.float32)


@triton.jit
def _cmp_lse_kernel(
    Q,  # [B*Hq, S, D]
    KC,  # [B*Hkv, Nc, D]
    LSE,  # [B*Hq, S] fp32, log2 domain; +inf for rows with no visible block
    seq_len,
    num_cmp,
    qk_scale,  # scale * log2(e)
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    CMP_BLOCK: tl.constexpr,
    CMP_STRIDE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1).to(tl.int64)
    pid_bkv = pid_bh // GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    m_valid = offs_m < seq_len

    q = tl.load(
        Q + pid_bh * seq_len * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=m_valid[:, None] & d_mask[None, :],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)

    # Compressed block c is visible to query t iff c*d + l - 1 <= t; stop at the last
    # block visible to the tile's last query.
    last_q = tl.minimum(pid_m * BLOCK_M + BLOCK_M, seq_len) - 1
    hi = tl.minimum((last_q - (CMP_BLOCK - 1)) // CMP_STRIDE + 1, num_cmp)
    hi = tl.where(last_q >= CMP_BLOCK - 1, hi, 0)
    kc_base = KC + pid_bkv * num_cmp * HEAD_DIM
    for c0 in range(0, hi, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        kc = tl.load(
            kc_base + offs_c[:, None] * HEAD_DIM + offs_d[None, :],
            mask=(offs_c[:, None] < num_cmp) & d_mask[None, :],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(kc), input_precision="ieee") * qk_scale
        vis = (offs_c[None, :] * CMP_STRIDE + CMP_BLOCK - 1 <= offs_m[:, None]) & (offs_c[None, :] < num_cmp)
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        l_i = l_i * tl.exp2(m_i - m_safe) + tl.sum(tl.exp2(s - m_safe[:, None]), 1)
        m_i = m_new

    lse = tl.where(l_i > 0.0, m_i + tl.log2(tl.where(l_i > 0.0, l_i, 1.0)), float("inf"))
    tl.store(LSE + pid_bh * seq_len + offs_m, lse, mask=m_valid)


@triton.jit
def _pack_keys(score, blk, valid):
    """Pack (score >= 0, block id) into a sortable int64; invalid entries become -1.

    Non-negative fp32 values order like their bit patterns, so the score occupies the
    high 32 bits and the (inverted) block id the low 32 bits: higher score wins, and
    among equal scores the lower block id wins.
    """
    bits = score.to(tl.int32, bitcast=True).to(tl.int64)
    key = (bits << 32) | (0x7FFFFFFF - blk).to(tl.int64)
    return tl.where(valid, key, -1)


@triton.jit
def _topk_select_kernel(
    Q,  # [B*Hq, S, D]
    KC,  # [B*Hkv, Nc, D]
    LSE,  # [B*Hq, S]
    IDX,  # [B*Hkv, S, NUM_SEL] int32 out
    seq_len,
    num_cmp,
    num_sel_blocks,
    qk_scale,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CMP_BLOCK: tl.constexpr,
    CMP_STRIDE: tl.constexpr,
    SEL_BLOCK: tl.constexpr,
    LP: tl.constexpr,  # l' / d
    LC: tl.constexpr,  # l / d
    KP: tl.constexpr,  # max(16, next_pow2(n)): selection blocks per chunk and running top-k width
    NUM_SEL: tl.constexpr,  # n
    INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    BLOCK_C: tl.constexpr = KP * LP
    pid_m = tl.program_id(0)
    pid_bkv = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_jj = tl.arange(0, KP)
    offs_cc = tl.arange(0, BLOCK_C)
    d_mask = offs_d < HEAD_DIM
    m_valid = offs_m < seq_len
    q_block = offs_m // SEL_BLOCK

    # Eq. 9 as a banded [BLOCK_C, KP] matrix (local cmp index -> local selection block),
    # plus the spill-over of this chunk's first LC-1 compressed blocks into the previous
    # chunk's last selection block (requires LC - 1 <= LP).
    w_main = _overlap_weight(offs_cc[:, None] - offs_jj[None, :] * LP, LP, LC)
    w_carry = _overlap_weight(offs_cc + LP, LP, LC)

    kc_base = KC + pid_bkv * num_cmp * HEAD_DIM
    q_base = Q + pid_bkv * GROUP * seq_len * HEAD_DIM
    lse_base = LSE + pid_bkv * GROUP * seq_len

    run_keys = tl.full([BLOCK_M, KP], -1, tl.int64)
    prev = tl.zeros([BLOCK_M, KP], tl.float32)  # partial selection scores of chunk t-1

    last_q = tl.minimum(pid_m * BLOCK_M + BLOCK_M, seq_len) - 1
    n_chunks = (last_q // SEL_BLOCK) // KP + 1
    for t in range(0, n_chunks + 1):
        j0 = t * KP
        cur = tl.zeros([BLOCK_M, KP], tl.float32)
        carry = tl.zeros([BLOCK_M], tl.float32)
        if t < n_chunks:
            offs_c = j0 * LP + offs_cc
            kc = tl.load(
                kc_base + offs_c[:, None] * HEAD_DIM + offs_d[None, :],
                mask=(offs_c[:, None] < num_cmp) & d_mask[None, :],
                other=0.0,
            )
            vis = (offs_c[None, :] * CMP_STRIDE + CMP_BLOCK - 1 <= offs_m[:, None]) & (offs_c[None, :] < num_cmp)
            p_sum = tl.zeros([BLOCK_M, BLOCK_C], tl.float32)
            for h in range(GROUP):
                q = tl.load(
                    q_base + h * seq_len * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
                    mask=m_valid[:, None] & d_mask[None, :],
                    other=0.0,
                )
                lse = tl.load(lse_base + h * seq_len + offs_m, mask=m_valid, other=float("inf"))
                s = tl.dot(q, tl.trans(kc), input_precision="ieee") * qk_scale
                p = tl.exp2(s - lse[:, None])
                p_sum += tl.where(vis, p, 0.0)
            cur = tl.dot(p_sum, w_main, input_precision="ieee")
            carry = tl.sum(p_sum * w_carry[None, :], 1)

        if t > 0:
            # Finalize chunk t-1: its last block also receives this chunk's spill-over.
            jp = (t - 1) * KP + offs_jj
            score = prev + tl.where(offs_jj[None, :] == KP - 1, carry[:, None], 0.0)
            causal = (jp[None, :] <= q_block[:, None]) & (jp[None, :] < num_sel_blocks)
            forced = (jp[None, :] < INIT_BLOCKS) | (jp[None, :] > q_block[:, None] - LOCAL_BLOCKS)
            score = tl.where(forced, float("inf"), score)
            keys = _pack_keys(score, jp[None, :], causal)
            # Merge: top-KP of (running, chunk) via one sort of the 2*KP packed keys.
            both = tl.reshape(tl.join(run_keys, keys), [BLOCK_M, 2 * KP])
            both = tl.sort(both, dim=1, descending=True)
            top, _ = tl.split(tl.permute(tl.reshape(both, [BLOCK_M, 2, KP]), [0, 2, 1]))
            run_keys = top
        prev = cur

    idx = tl.where(run_keys >= 0, 0x7FFFFFFF - (run_keys & 0xFFFFFFFF), -1).to(tl.int32)
    out = IDX + pid_bkv * seq_len * NUM_SEL + offs_m[:, None] * NUM_SEL + offs_jj[None, :]
    tl.store(out, idx, mask=m_valid[:, None] & (offs_jj[None, :] < NUM_SEL))


def nsa_topk_selection(
    q: torch.Tensor,
    k_cmp: torch.Tensor,
    scale: float,
    compress_block_size: int,
    compress_stride: int,
    selection_block_size: int,
    num_selected_blocks: int,
    init_blocks: int,
    local_blocks: int,
    lse: torch.Tensor = None,
) -> torch.Tensor:
    """Fused NSA routing (paper Eq. 8-12) without materializing compression scores.

    q: ``[batch, num_query_heads, seq_len, dim]``; k_cmp: ``[batch, num_kv_heads, num_cmp, dim]``.
    lse: optional precomputed log2-domain LSE of the compression scores
    ``[batch, num_query_heads, seq_len]`` (``+inf`` for rows with no visible block).

    Returns int32 block indices ``[batch, num_kv_heads, seq_len, num_selected_blocks]``,
    ordered by descending importance (forced blocks first), ``-1`` where a query has
    fewer than ``num_selected_blocks`` causal blocks. Matches
    ``select_blocks(selection_block_scores(compressed_scores(...)))`` up to ties.
    """
    if not nsa_topk_supported(compress_block_size, compress_stride, selection_block_size, num_selected_blocks):
        raise ValueError("nsa_topk_selection: unsupported block configuration, use the reference path.")
    batch, num_q_heads, seq_len, dim = q.shape
    num_kv_heads, num_cmp = k_cmp.shape[1], k_cmp.shape[2]
    group = num_q_heads // num_kv_heads
    num_sel_blocks = triton.cdiv(seq_len, selection_block_size)

    q = q.contiguous()
    k_cmp = k_cmp.contiguous()
    block_d = max(16, triton.next_power_of_2(dim))
    qk_scale = scale * LOG2E
    lp = selection_block_size // compress_stride
    lc = compress_block_size // compress_stride
    kp = _chunk_width(num_selected_blocks)
    block_m = 32 if block_d <= 64 else 16

    if lse is None:
        lse = torch.empty((batch, num_q_heads, seq_len), device=q.device, dtype=torch.float32)
        _cmp_lse_kernel[(triton.cdiv(seq_len, 64), batch * num_q_heads)](
            q,
            k_cmp,
            lse,
            seq_len,
            num_cmp,
            qk_scale,
            GROUP=group,
            HEAD_DIM=dim,
            BLOCK_D=block_d,
            BLOCK_M=64,
            BLOCK_C=64,
            CMP_BLOCK=compress_block_size,
            CMP_STRIDE=compress_stride,
            num_warps=4,
        )
    else:
        lse = lse.contiguous().float()

    idx = torch.empty((batch, num_kv_heads, seq_len, num_selected_blocks), device=q.device, dtype=torch.int32)
    _topk_select_kernel[(triton.cdiv(seq_len, block_m), batch * num_kv_heads)](
        q,
        k_cmp,
        lse,
        idx,
        seq_len,
        num_cmp,
        num_sel_blocks,
        qk_scale,
        GROUP=group,
        HEAD_DIM=dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        CMP_BLOCK=compress_block_size,
        CMP_STRIDE=compress_stride,
        SEL_BLOCK=selection_block_size,
        LP=lp,
        LC=lc,
        KP=kp,
        NUM_SEL=num_selected_blocks,
        INIT_BLOCKS=init_blocks,
        LOCAL_BLOCKS=local_blocks,
        num_warps=4,
    )
    return idx


def topk_indices_to_mask(idx: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """Expand ``[..., n]`` block indices (``-1`` = none) into a ``[..., num_blocks]`` bool mask."""
    mask = torch.zeros((*idx.shape[:-1], num_blocks + 1), device=idx.device, dtype=torch.bool)
    mask.scatter_(-1, torch.where(idx < 0, num_blocks, idx).long(), True)
    return mask[..., :num_blocks]
