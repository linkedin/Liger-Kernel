import torch
import triton
import triton.language as tl


def _cast_and_contiguous(q, k, freqs_complex):
    # Align dtype: fp32 only when q is fp32; otherwise keep q dtype for perf
    compute_dtype = torch.float32 if q.dtype == torch.float32 else q.dtype

    if k.dtype != q.dtype:
        k = k.to(q.dtype)

    q = q.to(compute_dtype).contiguous()
    k = k.to(compute_dtype).contiguous()
    freqs_complex = freqs_complex.contiguous()
    return q, k, freqs_complex


@triton.jit
def _llama4_rope_kernel(
    q_ptr,
    k_ptr,
    freqs_complex_ptr,
    q_row_stride,
    k_row_stride,
    q_head_stride,
    k_head_stride,
    freqs_row_stride,
    seq_len,
    batch_size,
    imag_sign,
    head_dim_half: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_k_heads: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Coalesced, head-packed complex RoPE kernel with disjoint Q/K blocks.
    Grid: (batch*seq, cdiv(n_q_heads, BLOCK_H) + cdiv(n_k_heads, BLOCK_H))
    """
    pid_bs = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1)
    q_h_blocks = tl.cdiv(n_q_heads, BLOCK_H)

    batch_idx = pid_bs // seq_len
    seq_idx = pid_bs % seq_len

    if batch_idx >= batch_size or seq_idx >= seq_len:
        return

    base_offset = batch_idx * seq_len + seq_idx
    freq_base = seq_idx * freqs_row_stride

    for d_start in tl.static_range(0, head_dim_half, BLOCK_SIZE):
        d_indices = d_start + tl.arange(0, BLOCK_SIZE)
        mask_d = d_indices < head_dim_half

        freq_offsets = d_indices[:, None] * 2 + tl.arange(0, 2)[None, :]
        freqs_complex = tl.load(freqs_complex_ptr + freq_base + freq_offsets, mask=mask_d[:, None], other=0.0)
        freqs_real, freqs_imag = tl.split(freqs_complex)
        freqs_imag = freqs_imag * imag_sign

        if pid_hb < q_h_blocks:
            h_offs = pid_hb * BLOCK_H + tl.arange(0, BLOCK_H)
            h_mask = h_offs < n_q_heads
            q_base = q_ptr + base_offset * q_row_stride
            offs_3d = (
                h_offs[:, None, None] * q_head_stride
                + d_indices[None, :, None] * 2
                + tl.arange(0, 2)[None, None, :]
            )
            mask_3d = h_mask[:, None, None] & mask_d[None, :, None]
            q_complex = tl.load(q_base + offs_3d, mask=mask_3d, other=0.0)
            q_real, q_imag = tl.split(q_complex)

            new_q_real = tl.math.fma(q_real, freqs_real[None, :], -(q_imag * freqs_imag[None, :]))
            new_q_imag = tl.math.fma(q_real, freqs_imag[None, :], q_imag * freqs_real[None, :])
            tl.store(q_base + offs_3d, tl.join(new_q_real, new_q_imag), mask=mask_3d)
        else:
            k_hb = pid_hb - q_h_blocks
            h_offs = k_hb * BLOCK_H + tl.arange(0, BLOCK_H)
            h_mask = h_offs < n_k_heads
            k_base = k_ptr + base_offset * k_row_stride
            offs_3d = (
                h_offs[:, None, None] * k_head_stride
                + d_indices[None, :, None] * 2
                + tl.arange(0, 2)[None, None, :]
            )
            mask_3d = h_mask[:, None, None] & mask_d[None, :, None]
            k_complex = tl.load(k_base + offs_3d, mask=mask_3d, other=0.0)
            k_real, k_imag = tl.split(k_complex)

            new_k_real = tl.math.fma(k_real, freqs_real[None, :], -(k_imag * freqs_imag[None, :]))
            new_k_imag = tl.math.fma(k_real, freqs_imag[None, :], k_imag * freqs_real[None, :])
            tl.store(k_base + offs_3d, tl.join(new_k_real, new_k_imag), mask=mask_3d)


def _select_kernel_meta(head_dim_half: int):
    # Heuristic tuning for block size, packed heads per CTA, and num_warps
    if head_dim_half >= 256:
        return 128, 4, 4
    if head_dim_half >= 96:
        return 128, 4, 4
    if head_dim_half >= 48:
        return 64, 8, 4
    if head_dim_half >= 24:
        return 32, 8, 4
    return 16, 8, 2


def llama4_rope_forward(q, k, freqs_cis, BLOCK_SIZE: int = None, imag_sign: float = 1.0):
    # Save original dtype for casting back
    original_dtype = q.dtype

    batch_size, seq_len, n_q_heads, head_dim = q.shape
    _, _, n_k_heads, _ = k.shape
    head_dim_half = head_dim // 2
    if freqs_cis.is_complex():
        freqs_cis = freqs_cis.reshape(-1, freqs_cis.shape[-1])
        if freqs_cis.shape[0] > seq_len:
            freqs_cis = freqs_cis[:seq_len]
        freqs_cis = torch.view_as_real(freqs_cis)

    # Cast to appropriate dtype and make contiguous only when needed
    q, k, freqs_cis = _cast_and_contiguous(q, k, freqs_cis)

    if batch_size == 0 or seq_len == 0:
        return q, k

    default_block_size, block_h, num_warps = _select_kernel_meta(head_dim_half)
    if BLOCK_SIZE is None:
        BLOCK_SIZE = default_block_size
    elif BLOCK_SIZE > 64:
        block_h = 4

    # 2D grid: (batch * seq, disjoint Q head blocks + K head blocks)
    grid = (batch_size * seq_len, triton.cdiv(n_q_heads, block_h) + triton.cdiv(n_k_heads, block_h))

    # Launch kernel
    _llama4_rope_kernel[grid](
        q,
        k,
        freqs_cis,
        q.stride(1),
        k.stride(1),
        q.stride(2),
        k.stride(2),
        freqs_cis.stride(0),
        seq_len,
        batch_size,
        imag_sign,
        head_dim_half,
        n_q_heads,
        n_k_heads,
        BLOCK_SIZE,
        block_h,
        num_warps=num_warps,
        num_stages=2,
    )

    # Cast back to original dtype only if it differs from compute dtype
    if q.dtype != original_dtype:
        q = q.to(original_dtype)
    if k.dtype != original_dtype:
        k = k.to(original_dtype)

    return q, k


class LigerLlama4RopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, freqs_cis, BLOCK_SIZE: int = None):
        q_out, k_out = llama4_rope_forward(q, k, freqs_cis, BLOCK_SIZE, imag_sign=1.0)
        ctx.save_for_backward(freqs_cis.detach() if isinstance(freqs_cis, torch.Tensor) else freqs_cis)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq, dk):
        (freqs_cis,) = ctx.saved_tensors
        BLOCK_SIZE = getattr(ctx, "BLOCK_SIZE", None)
        # Use imag_sign=-1.0 for conjugate without materializing a new tensor
        dq_out, dk_out = llama4_rope_forward(dq, dk, freqs_cis, BLOCK_SIZE, imag_sign=-1.0)
        return dq_out, dk_out, None
