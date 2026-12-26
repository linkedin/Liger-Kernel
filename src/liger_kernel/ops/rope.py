import torch
import triton
import triton.language as tl


@triton.jit
def _triton_rope(
    q_ptr,
    q_row_stride,
    k_ptr,
    k_row_stride,
    cos,
    cos_row_stride,
    sin,
    sin_row_stride,
    sl,
    bs: tl.constexpr,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_hd: tl.constexpr,
    pad_rd: tl.constexpr,
    rd: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BACKWARD_PASS: tl.constexpr = False,
):
    # q size: (bsz, seq_len, num_q_heads, head_dim)
    # q stride: (seq_len * num_q_heads * head_dim, num_q_heads * head_dim, head_dim, 1)
    # k size: (bsz, seq_len, num_kv_heads, head_dim)
    # k stride: (seq_len * num_kv_heads * head_dim, num_kv_heads * head_dim, head_dim, 1)

    # cos size: (1, seq_len, rotary_dim) or (bsz, seq_len, rotary_dim)
    # stride: (seq_len * rotary_dim, rotary_dim, 1)
    pid = tl.program_id(0).to(tl.int64)

    # locate start address
    q_ptr = q_ptr + pid * q_row_stride
    k_ptr = k_ptr + pid * k_row_stride

    # ####################################################################
    # get the cos(mθ_{i...d/2}) and sin(mθ_{i...d/2}) for token position
    # m of this program instance
    # ####################################################################

    # 1. program instances are laid out in a 1D vector of size bsz * seq_len, which
    # effectively represents a 2D grid of size [bsz, seq_len] with seq_len dimension
    # being the fastest changing dimension. Thus we can simply do pid // sl to get the batch index
    # and pid % sl to get the sequence index.
    # 2. We only need the left half of cos and sin matrix because the right half is just
    # a clone of the left half.
    batch_idx = pid // sl
    cos_row_idx = pid % sl
    cos = cos + tl.where(
        cos_bs == 1,
        cos_row_idx * cos_row_stride,
        batch_idx * (sl * cos_row_stride) + cos_row_idx * cos_row_stride,
    )
    sin = sin + tl.where(
        cos_bs == 1,
        cos_row_idx * sin_row_stride,
        batch_idx * (sl * sin_row_stride) + cos_row_idx * sin_row_stride,
    )

    cos_offsets = tl.arange(0, pad_rd // 2)
    cos_mask = cos_offsets < rd // 2
    cos_row = tl.load(cos + cos_offsets, mask=cos_mask, other=0)
    sin_row = tl.load(sin + cos_offsets, mask=cos_mask, other=0)

    # ####################################################################
    # Load the left and right half of the rotary portion of q and k for
    # the current program instance (i.e. for the current token) separately.
    # For partial RoPE (rd < hd), the non-rotary portion [rd:hd] remains
    # untouched in-place.
    # ####################################################################
    # left half of the rotary portion
    first_half_q_offsets = tl.arange(0, pad_n_qh)[:, None] * hd + tl.arange(0, pad_rd // 2)[None, :]
    first_half_k_offsets = tl.arange(0, pad_n_kh)[:, None] * hd + tl.arange(0, pad_rd // 2)[None, :]
    first_q_mask = (tl.arange(0, pad_n_qh)[:, None] < n_qh) & (tl.arange(0, pad_rd // 2)[None, :] < rd // 2)
    first_k_mask = (tl.arange(0, pad_n_kh)[:, None] < n_kh) & (tl.arange(0, pad_rd // 2)[None, :] < rd // 2)
    q_tile_1 = tl.load(q_ptr + first_half_q_offsets, mask=first_q_mask, other=0).to(sin_row.dtype)
    k_tile_1 = tl.load(k_ptr + first_half_k_offsets, mask=first_k_mask, other=0).to(sin_row.dtype)

    # right half of the rotary portion
    second_half_q_offsets = first_half_q_offsets + (rd // 2)
    second_half_k_offsets = first_half_k_offsets + (rd // 2)
    second_q_mask = first_q_mask
    second_k_mask = first_k_mask
    q_tile_2 = tl.load(q_ptr + second_half_q_offsets, mask=second_q_mask, other=0).to(sin_row.dtype)
    k_tile_2 = tl.load(k_ptr + second_half_k_offsets, mask=second_k_mask, other=0).to(sin_row.dtype)

    if not BACKWARD_PASS:
        # y = [x1, x2] * [cos, cos] + [-x2, x1] * [sin, sin]
        new_q_tile_1 = q_tile_1 * cos_row - q_tile_2 * sin_row
        tl.store(q_ptr + first_half_q_offsets, new_q_tile_1, mask=first_q_mask)
        new_q_tile_2 = q_tile_2 * cos_row + q_tile_1 * sin_row
        tl.store(q_ptr + second_half_q_offsets, new_q_tile_2, mask=second_q_mask)

        new_k_tile_1 = k_tile_1 * cos_row - k_tile_2 * sin_row
        tl.store(k_ptr + first_half_k_offsets, new_k_tile_1, mask=first_k_mask)
        new_k_tile_2 = k_tile_2 * cos_row + k_tile_1 * sin_row
        tl.store(k_ptr + second_half_k_offsets, new_k_tile_2, mask=second_k_mask)
    else:
        # with some math, we can get:
        # dy = [dx1, dx2] * [cos, cos] + [-dx2, dx1] * [-sin, -sin]
        new_q_tile_1 = q_tile_1 * cos_row + q_tile_2 * sin_row
        tl.store(q_ptr + first_half_q_offsets, new_q_tile_1, mask=first_q_mask)
        new_q_tile_2 = q_tile_2 * cos_row - q_tile_1 * sin_row
        tl.store(q_ptr + second_half_q_offsets, new_q_tile_2, mask=second_q_mask)

        new_k_tile_1 = k_tile_1 * cos_row + k_tile_2 * sin_row
        tl.store(k_ptr + first_half_k_offsets, new_k_tile_1, mask=first_k_mask)
        new_k_tile_2 = k_tile_2 * cos_row - k_tile_1 * sin_row
        tl.store(k_ptr + second_half_k_offsets, new_k_tile_2, mask=second_k_mask)


@triton.jit
def _triton_rope_bhsd(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    q_stride_b,
    q_stride_h,
    q_stride_s,
    k_stride_b,
    k_stride_h,
    k_stride_s,
    qo_stride_b,
    qo_stride_h,
    qo_stride_s,
    ko_stride_b,
    ko_stride_h,
    ko_stride_s,
    cos_stride_b,
    cos_stride_s,
    sin_stride_b,
    sin_stride_s,
    sl,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    rd: tl.constexpr,
    pad_rd_half: tl.constexpr,
    pad_tail: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BACKWARD_PASS: tl.constexpr = False,
):
    # Coalesced out-of-place RoPE for contiguous [B, H, S, D] tensors.
    # Each program owns one (batch, head) and a BLOCK_S tile of consecutive tokens,
    # avoiding the .transpose(1, 2).contiguous() copies of both Q and K.
    bh_id = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)

    total_h = n_qh + n_kh
    b = bh_id // total_h
    h_local = bh_id % total_h

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < sl
    c_offs = tl.arange(0, pad_rd_half)
    c_mask = c_offs < (rd // 2)
    mask = s_mask[:, None] & c_mask[None, :]

    cos_b_off = tl.where(cos_bs == 1, 0, b * cos_stride_b)
    sin_b_off = tl.where(cos_bs == 1, 0, b * sin_stride_b)
    cos_val = tl.load(
        cos_ptr + cos_b_off + s_offs[:, None] * cos_stride_s + c_offs[None, :],
        mask=mask,
        other=0,
    )
    sin_val = tl.load(
        sin_ptr + sin_b_off + s_offs[:, None] * sin_stride_s + c_offs[None, :],
        mask=mask,
        other=0,
    )

    if h_local < n_qh:
        h = h_local
        in_base = q_ptr + b * q_stride_b + h * q_stride_h
        out_base = q_out_ptr + b * qo_stride_b + h * qo_stride_h
        in_off_1 = s_offs[:, None] * q_stride_s + c_offs[None, :]
        out_off_1 = s_offs[:, None] * qo_stride_s + c_offs[None, :]
        x1 = tl.load(in_base + in_off_1, mask=mask, other=0).to(sin_val.dtype)
        x2 = tl.load(in_base + in_off_1 + (rd // 2), mask=mask, other=0).to(sin_val.dtype)
        if not BACKWARD_PASS:
            y1 = x1 * cos_val - x2 * sin_val
            y2 = x2 * cos_val + x1 * sin_val
        else:
            y1 = x1 * cos_val + x2 * sin_val
            y2 = x2 * cos_val - x1 * sin_val
        tl.store(out_base + out_off_1, y1, mask=mask)
        tl.store(out_base + out_off_1 + (rd // 2), y2, mask=mask)
        if rd < hd:
            t_offs = tl.arange(0, pad_tail)
            t_mask = s_mask[:, None] & (t_offs[None, :] < (hd - rd))
            tail = tl.load(in_base + s_offs[:, None] * q_stride_s + rd + t_offs[None, :], mask=t_mask, other=0)
            tl.store(out_base + s_offs[:, None] * qo_stride_s + rd + t_offs[None, :], tail, mask=t_mask)
    else:
        h = h_local - n_qh
        in_base = k_ptr + b * k_stride_b + h * k_stride_h
        out_base = k_out_ptr + b * ko_stride_b + h * ko_stride_h
        in_off_1 = s_offs[:, None] * k_stride_s + c_offs[None, :]
        out_off_1 = s_offs[:, None] * ko_stride_s + c_offs[None, :]
        x1 = tl.load(in_base + in_off_1, mask=mask, other=0).to(sin_val.dtype)
        x2 = tl.load(in_base + in_off_1 + (rd // 2), mask=mask, other=0).to(sin_val.dtype)
        if not BACKWARD_PASS:
            y1 = x1 * cos_val - x2 * sin_val
            y2 = x2 * cos_val + x1 * sin_val
        else:
            y1 = x1 * cos_val + x2 * sin_val
            y2 = x2 * cos_val - x1 * sin_val
        tl.store(out_base + out_off_1, y1, mask=mask)
        tl.store(out_base + out_off_1 + (rd // 2), y2, mask=mask)
        if rd < hd:
            t_offs = tl.arange(0, pad_tail)
            t_mask = s_mask[:, None] & (t_offs[None, :] < (hd - rd))
            tail = tl.load(in_base + s_offs[:, None] * k_stride_s + rd + t_offs[None, :], mask=t_mask, other=0)
            tl.store(out_base + s_offs[:, None] * ko_stride_s + rd + t_offs[None, :], tail, mask=t_mask)


def _rope_bhsd_fast(q, k, cos, sin, rotary_dim, backward):
    batch_size, n_q_head, seq_len, head_dim = q.shape
    n_kv_head = k.shape[1]
    cos = cos.contiguous()
    sin = sin.contiguous()
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    if batch_size == 0 or seq_len == 0:
        return q_out, k_out, cos, sin
    pad_rd_half = triton.next_power_of_2(rotary_dim // 2)
    pad_tail = triton.next_power_of_2(max(head_dim - rotary_dim, 1))
    block_s = 16 if pad_rd_half <= 64 else max(1, 1024 // pad_rd_half)
    grid = (batch_size * (n_q_head + n_kv_head), triton.cdiv(seq_len, block_s))
    _triton_rope_bhsd[grid](
        q,
        k,
        q_out,
        k_out,
        cos,
        sin,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        seq_len,
        cos.shape[0],
        n_q_head,
        n_kv_head,
        head_dim,
        rotary_dim,
        pad_rd_half,
        pad_tail,
        BLOCK_S=block_s,
        BACKWARD_PASS=backward,
        num_warps=4,
    )
    return q_out, k_out, cos, sin


def _resolve_rotary_dim(cos, head_dim, rotary_dim):
    # By default the rotary width is the width of cos/sin, which holds for the duplicated
    # `cat(freqs, freqs)` layout (Llama, partial RoPE). A caller whose cos/sin are not duplicated
    # (GPT-OSS: width == rotary_dim / 2) has to pass the rotary width explicitly.
    if rotary_dim is None:
        return min(cos.shape[-1], head_dim)
    if rotary_dim % 2 != 0 or not 0 < rotary_dim <= head_dim:
        raise ValueError(f"rotary_dim must be even and in (0, head_dim={head_dim}]; got {rotary_dim}")
    if cos.shape[-1] < rotary_dim // 2:
        raise ValueError(
            f"cos/sin need at least rotary_dim / 2 = {rotary_dim // 2} entries in the last dimension; "
            f"got {cos.shape[-1]}"
        )
    return rotary_dim


def _token_row(x):
    """Return [B, S, H, D] storage and the element stride between tokens.

    A size-1 sequence is still reported contiguous when that dimension keeps a
    shorter stride, so Tensor.contiguous() returns the same view and stride(1)
    stays head_dim. Contiguity does constrain stride(0) to H * D, which is the
    token pitch, so pass that. Any other layout is copied. Sequences longer
    than one keep the existing contiguous() path.
    """
    if x.size(1) == 1 and x.is_contiguous():
        return x, x.stride(0)
    x = x.contiguous()
    return x, x.stride(1)


def rope_forward(q, k, cos, sin, position_ids=None, unsqueeze_dim=1, rotary_dim=None):
    # Support 2D, 3D, and 4D cos/sin shapes
    if cos.ndim == 4:
        if cos.shape[unsqueeze_dim] == 1:
            cos = cos.squeeze(unsqueeze_dim)
            sin = sin.squeeze(unsqueeze_dim)
        elif cos.shape[1] == 1:
            cos = cos.squeeze(1)
            sin = sin.squeeze(1)
        else:
            cos = cos.squeeze()
            sin = sin.squeeze()
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    # Fast path for contiguous [B, H, S, D] inputs with seq_len > 1: avoids two
    # full-tensor .transpose(1, 2).contiguous() copies and returns contiguous [B, H, S, D].
    if q.is_contiguous() and k.is_contiguous() and q.shape[2] > 1:
        rotary_dim = _resolve_rotary_dim(cos, q.shape[-1], rotary_dim)
        return _rope_bhsd_fast(q, k, cos, sin, rotary_dim, backward=False)

    # Kernel indexes [B, S, H, D]. A size-1 sequence needs its token stride
    # rebuilt; contiguous() alone leaves stride(1) == head_dim.
    q, q_row_stride = _token_row(q.transpose(1, 2))
    k, k_row_stride = _token_row(k.transpose(1, 2))

    batch_size, seq_len, n_q_head, head_dim = q.shape
    n_kv_head = k.shape[2]
    rotary_dim = _resolve_rotary_dim(cos, head_dim, rotary_dim)

    pad_hd = triton.next_power_of_2(head_dim)
    pad_rd = triton.next_power_of_2(rotary_dim)
    pad_n_q_head = triton.next_power_of_2(n_q_head)
    pad_n_kv_head = triton.next_power_of_2(n_kv_head)
    BLOCK_SIZE = max(pad_n_q_head, pad_n_kv_head)

    n_row = batch_size * seq_len

    cos = cos.contiguous()
    sin = sin.contiguous()
    cos_batch_size = cos.shape[0]

    _triton_rope[(n_row,)](
        q,
        q_row_stride,
        k,
        k_row_stride,
        cos,
        cos.stride(-2),
        sin,
        sin.stride(-2),
        seq_len,
        batch_size,
        cos_batch_size,
        n_q_head,
        n_kv_head,
        head_dim,
        pad_n_q_head,
        pad_n_kv_head,
        pad_hd,
        pad_rd,
        rotary_dim,
        BLOCK_SIZE=BLOCK_SIZE,
        BACKWARD_PASS=False,
    )
    return q.transpose(1, 2), k.transpose(1, 2), cos, sin


def rope_backward(dq, dk, cos, sin, position_ids=None, unsqueeze_dim=1, rotary_dim=None):
    if cos.ndim == 4:
        if cos.shape[unsqueeze_dim] == 1:
            cos = cos.squeeze(unsqueeze_dim)
            sin = sin.squeeze(unsqueeze_dim)
        elif cos.shape[1] == 1:
            cos = cos.squeeze(1)
            sin = sin.squeeze(1)
        else:
            cos = cos.squeeze()
            sin = sin.squeeze()
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)

    if dq.is_contiguous() and dk.is_contiguous() and dq.shape[2] > 1:
        rotary_dim = _resolve_rotary_dim(cos, dq.shape[-1], rotary_dim)
        dq_out, dk_out, _, _ = _rope_bhsd_fast(dq, dk, cos, sin, rotary_dim, backward=True)
        return dq_out, dk_out

    dq, dq_row_stride = _token_row(dq.transpose(1, 2))
    dk, dk_row_stride = _token_row(dk.transpose(1, 2))

    batch_size, seq_len, n_q_head, head_dim = dq.shape
    cos_batch_size = cos.shape[0]
    n_kv_head = dk.shape[2]
    rotary_dim = _resolve_rotary_dim(cos, head_dim, rotary_dim)

    pad_hd = triton.next_power_of_2(head_dim)
    pad_rd = triton.next_power_of_2(rotary_dim)
    pad_n_q_head = triton.next_power_of_2(n_q_head)
    pad_n_kv_head = triton.next_power_of_2(n_kv_head)
    BLOCK_SIZE = max(pad_n_q_head, pad_n_kv_head)

    n_row = batch_size * seq_len

    cos = cos.contiguous()
    sin = sin.contiguous()

    # backward is similar to forward except swapping few ops
    _triton_rope[(n_row,)](
        dq,
        dq_row_stride,
        dk,
        dk_row_stride,
        cos,
        cos.stride(-2),
        sin,
        sin.stride(-2),
        seq_len,
        batch_size,
        cos_batch_size,
        n_q_head,
        n_kv_head,
        head_dim,
        pad_n_q_head,
        pad_n_kv_head,
        pad_hd,
        pad_rd,
        rotary_dim,
        BLOCK_SIZE=BLOCK_SIZE,
        BACKWARD_PASS=True,
    )
    return dq.transpose(1, 2), dk.transpose(1, 2)


class LigerRopeFunction(torch.autograd.Function):
    """
    Triton implementation of the Rotary Positional Embedding (RoPE) operation. Please note that
    this implements the HuggingFace Llama & Mistral version, whose rotation matrix is slightly different
    than the original RoPE paper. Supports both full RoPE and partial RoPE (rotary_dim <= head_dim).

    Please find the corresponding HuggingFace implementation here:
    https://github.com/huggingface/transformers/blob/v4.40.2/src/transformers/models/llama/modeling_llama.py#L184

    For more details about the rotation matrix used here, please refer to:
    https://discuss.huggingface.co/t/is-llama-rotary-embedding-implementation-correct/44509/2
    """

    @staticmethod
    def forward(ctx, q, k, cos, sin, position_ids=None, unsqueeze_dim=1, rotary_dim=None):
        """
        q size: (bsz, n_q_head, seq_len, head_dim)
        k size: (bsz, n_kv_head, seq_len, head_dim)
        cos size: (1, seq_len, rotary_dim), (bsz, seq_len, rotary_dim), or (seq_len, rotary_dim)
        sin size: (1, seq_len, rotary_dim), (bsz, seq_len, rotary_dim), or (seq_len, rotary_dim)
        rotary_dim: how many leading entries of each head are rotated. Defaults to the width of
            cos/sin. Pass it when cos/sin are not duplicated, i.e. have width rotary_dim / 2.
        """
        q, k, cos, sin = rope_forward(q, k, cos, sin, position_ids, unsqueeze_dim, rotary_dim)
        ctx.save_for_backward(cos, sin)
        ctx.rotary_dim = rotary_dim
        return q, k

    @staticmethod
    def backward(ctx, dq, dk):
        """
        dq size: (bsz, n_q_head, seq_len, head_dim)
        dk size: (bsz, n_kv_head, seq_len, head_dim)
        cos size: (1, seq_len, rotary_dim), (bsz, seq_len, rotary_dim), or (seq_len, rotary_dim)
        sin size: (1, seq_len, rotary_dim), (bsz, seq_len, rotary_dim), or (seq_len, rotary_dim)
        """

        cos, sin = ctx.saved_tensors
        dq, dk = rope_backward(dq, dk, cos, sin, rotary_dim=ctx.rotary_dim)
        return dq, dk, None, None, None, None, None


@triton.jit
def _rope_strided_one(
    x_ptr,
    out_ptr,
    x_off,
    x_stride_h,
    out_off,
    cos_row,
    sin_row,
    n_h: tl.constexpr,
    hd: tl.constexpr,
    rd: tl.constexpr,
    pad_h: tl.constexpr,
    pad_rd: tl.constexpr,
    pad_tail: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    h = tl.arange(0, pad_h)[:, None]
    c = tl.arange(0, pad_rd // 2)[None, :]
    mask = (h < n_h) & (c < rd // 2)
    src_1 = x_ptr + x_off + h * x_stride_h + c
    dst_1 = out_ptr + out_off + h * hd + c
    x1 = tl.load(src_1, mask=mask, other=0).to(tl.float32)
    x2 = tl.load(src_1 + rd // 2, mask=mask, other=0).to(tl.float32)
    if BACKWARD_PASS:
        y1 = x1 * cos_row + x2 * sin_row
        y2 = x2 * cos_row - x1 * sin_row
    else:
        y1 = x1 * cos_row - x2 * sin_row
        y2 = x2 * cos_row + x1 * sin_row
    out_ty = out_ptr.dtype.element_ty
    tl.store(dst_1, y1.to(out_ty), mask=mask)
    tl.store(dst_1 + rd // 2, y2.to(out_ty), mask=mask)
    if rd < hd:
        # Partial RoPE: the dims past rotary_dim pass through unchanged.
        t = tl.arange(0, pad_tail)[None, :]
        tmask = (h < n_h) & (t < hd - rd)
        tail = tl.load(x_ptr + x_off + h * x_stride_h + rd + t, mask=tmask, other=0)
        tl.store(out_ptr + out_off + h * hd + rd + t, tail.to(out_ty), mask=tmask)


@triton.jit
def _triton_rope_strided(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    cos_ptr,
    sin_ptr,
    cos_row_stride,
    q_stride_0,
    q_stride_1,
    q_stride_h,
    k_stride_0,
    k_stride_1,
    k_stride_h,
    dim1,
    SEQ_DIM: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    rd: tl.constexpr,
    pad_qh: tl.constexpr,
    pad_kh: tl.constexpr,
    pad_rd: tl.constexpr,
    pad_tail: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    # One program per token. Tokens are the first two dims of q/k ([S, B] or [B, S]),
    # read through arbitrary strides (e.g. Q/K views of a fused QKV projection) and
    # written to fresh contiguous outputs, so no input is copied or modified.
    pid = tl.program_id(0).to(tl.int64)
    i0 = pid // dim1
    i1 = pid % dim1
    if SEQ_DIM == 0:
        s = i0
    else:
        s = i1
    c = tl.arange(0, pad_rd // 2)
    cmask = c < rd // 2
    cos_row = tl.load(cos_ptr + s * cos_row_stride + c, mask=cmask, other=0).to(tl.float32)[None, :]
    sin_row = tl.load(sin_ptr + s * cos_row_stride + c, mask=cmask, other=0).to(tl.float32)[None, :]
    _rope_strided_one(
        q_ptr, q_out_ptr, i0 * q_stride_0 + i1 * q_stride_1, q_stride_h, pid * (n_qh * hd),
        cos_row, sin_row, n_qh, hd, rd, pad_qh, pad_rd, pad_tail, BACKWARD_PASS,
    )  # fmt: skip
    _rope_strided_one(
        k_ptr, k_out_ptr, i0 * k_stride_0 + i1 * k_stride_1, k_stride_h, pid * (n_kh * hd),
        cos_row, sin_row, n_kh, hd, rd, pad_kh, pad_rd, pad_tail, BACKWARD_PASS,
    )  # fmt: skip


def _strided_rows(x):
    """Last dim must be unit-stride; any other layout of the 4 dims is read in place."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _rope_strided(q, k, cos, sin, rotary_dim, seq_dim, backward):
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1):
        raise ValueError("q and k must be 4D with matching token dims and head_dim")
    if seq_dim not in (0, 1):
        raise ValueError(f"seq_dim must be 0 ([S, B, H, D]) or 1 ([B, S, H, D]); got {seq_dim}")
    q, k = _strided_rows(q), _strided_rows(k)
    head_dim = q.size(-1)
    seq_len = q.size(seq_dim)
    if cos.ndim != 2 or cos.shape != sin.shape or cos.size(0) != seq_len:
        raise ValueError(f"cos/sin must be [seq_len={seq_len}, R] tables; got {tuple(cos.shape)}")
    if rotary_dim is None:
        rotary_dim = min(2 * cos.size(-1), head_dim)
    if rotary_dim % 2 or not 0 < rotary_dim <= head_dim or cos.size(-1) < rotary_dim // 2:
        raise ValueError(f"invalid rotary_dim={rotary_dim} for head_dim={head_dim}, cos width {cos.size(-1)}")
    cos = cos if cos.stride(-1) == 1 else cos.contiguous()
    sin = sin if sin.stride(-1) == 1 and sin.stride(0) == cos.stride(0) else sin.contiguous()
    if sin.stride(0) != cos.stride(0):
        cos = cos.contiguous()
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    n_tokens = q.size(0) * q.size(1)
    if n_tokens == 0:
        return q_out, k_out
    n_qh, n_kh = q.size(2), k.size(2)
    tail = head_dim - rotary_dim
    _triton_rope_strided[(n_tokens,)](
        q, k, q_out, k_out, cos, sin, cos.stride(0),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        q.size(1),
        SEQ_DIM=seq_dim,
        n_qh=n_qh,
        n_kh=n_kh,
        hd=head_dim,
        rd=rotary_dim,
        pad_qh=triton.next_power_of_2(n_qh),
        pad_kh=triton.next_power_of_2(n_kh),
        pad_rd=triton.next_power_of_2(rotary_dim),
        pad_tail=triton.next_power_of_2(max(tail, 1)),
        BACKWARD_PASS=backward,
        num_warps=4 if n_qh * rotary_dim >= 4096 else 2,
    )  # fmt: skip
    return q_out, k_out


class LigerStridedRopeFunction(torch.autograd.Function):
    """
    Out-of-place split-half RoPE for token-major layouts ([S, B, H, D] or [B, S, H, D]).

    Unlike LigerRopeFunction, it never writes its inputs and reads q/k through their
    strides, so Q/K views of one fused QKV projection (Megatron-LM's SBHD layout) need
    no copy. Q and K are rotated in one launch, and the gradients are fresh tensors.

    cos/sin: [seq_len, R] tables holding the first rotary_dim / 2 angles; a duplicated
    `cat(freqs, freqs)` table of width rotary_dim also works (only its first half is read).
    Fold any attention scaling (e.g. YaRN mscale) into cos/sin. The rotation is computed
    in fp32; pass fp32 tables for the most accurate result.
    """

    @staticmethod
    def forward(ctx, q, k, cos, sin, rotary_dim=None, seq_dim=0):
        q_out, k_out = _rope_strided(q, k, cos, sin, rotary_dim, seq_dim, backward=False)
        ctx.save_for_backward(cos, sin)
        ctx.rotary_dim = rotary_dim
        ctx.seq_dim = seq_dim
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        dq, dk = _rope_strided(dq, dk, cos, sin, ctx.rotary_dim, ctx.seq_dim, backward=True)
        return dq, dk, None, None, None, None
