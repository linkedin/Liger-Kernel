"""Four-stream Engram training operations on contiguous [batch, token, 4H] tensors.

Keep eager reductions at the signed-root boundary. The grouped RMS row VJP
can be reused even when the forward statistics must be computed by ATen.
"""

import math

import torch
import triton
import triton.language as tl

from liger_kernel.ops.rms_norm import _CASTING_MODE_GEMMA
from liger_kernel.ops.rms_norm import _group_rms_norm_backward_row
from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import is_hip
from liger_kernel.utils import infer_device_arch


@triton.jit
def _ngram_hash_kernel(
    previous_context,
    previous_context_row_stride,
    input_ids,
    input_ids_row_stride,
    multipliers,
    vocab_sizes,
    head_offsets,
    output,
    output_token_stride,
    seq_len,
    context_len: tl.constexpr,
    eos_token_id: tl.constexpr,
    heads_per_ngram: tl.constexpr,
    ngram_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    token_offsets = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < seq_len
    base_token = tl.load(
        input_ids + batch_idx * input_ids_row_stride + token_offsets,
        mask=token_mask,
        other=eos_token_id,
    ).to(tl.int64)
    mix_prefix = base_token * tl.load(multipliers).to(tl.int64)
    blocked_by_eos = tl.zeros((BLOCK_T,), dtype=tl.int1)

    # Construct each shifted token directly from the cached context while
    # preserving Hugging Face's EOS-delimited segment semantics.
    for current_ngram_size in tl.static_range(2, ngram_size + 1):
        shift = current_ngram_size - 1
        history_offsets = context_len + token_offsets - shift
        from_context = history_offsets < context_len
        context_token = tl.load(
            previous_context + batch_idx * previous_context_row_stride + history_offsets,
            mask=token_mask & from_context,
            other=eos_token_id,
        ).to(tl.int64)
        input_token = tl.load(
            input_ids + batch_idx * input_ids_row_stride + history_offsets - context_len,
            mask=token_mask & ~from_context,
            other=eos_token_id,
        ).to(tl.int64)
        shifted_token = tl.where(from_context, context_token, input_token)

        # Accumulating the boundary flag from nearest to farthest exactly matches
        # HF: the current token is included, while any earlier EOS blocks all
        # tokens at or before that boundary.
        blocked_by_eos |= shifted_token == eos_token_id
        shifted_token = tl.where(blocked_by_eos, eos_token_id, shifted_token)
        mix_prefix ^= shifted_token * tl.load(multipliers + shift).to(tl.int64)

        head_start = (current_ngram_size - 2) * heads_per_ngram
        for head_offset in tl.static_range(0, heads_per_ngram):
            head_idx = head_start + head_offset
            vocab_size = tl.load(vocab_sizes + head_idx).to(tl.int64)
            # Triton's signed integer `%` can return a negative remainder after
            # Qwen4's intentional int64 overflow; torch.remainder is non-negative.
            remainder = mix_prefix % vocab_size
            hashed_id = tl.where(remainder < 0, remainder + vocab_size, remainder)
            hashed_id += tl.load(head_offsets + head_idx).to(tl.int64)
            tl.store(
                output + (batch_idx * seq_len + token_offsets) * output_token_stride + head_idx,
                hashed_id,
                mask=token_mask,
            )


def ngram_hash(previous_context, input_ids, multipliers, vocab_sizes, offsets, eos_token_id):
    """Build EOS-aware Qwen4Exp PLE n-gram embedding IDs on NVIDIA CUDA.

    ``previous_context`` contains the cached tokens immediately preceding
    ``input_ids``. The returned int64 tensor has shape
    ``[batch, sequence, ngram_heads]`` and already includes each head's embedding
    table offset.
    """
    if previous_context.ndim != 2 or input_ids.ndim != 2:
        raise ValueError(
            "previous_context and input_ids must both be [batch, sequence], "
            f"got {tuple(previous_context.shape)} and {tuple(input_ids.shape)}"
        )
    if previous_context.shape[0] != input_ids.shape[0]:
        raise ValueError("previous_context and input_ids must have the same batch size")
    if previous_context.device != input_ids.device:
        raise ValueError("previous_context and input_ids must be on the same device")
    if input_ids.device.type != "cuda" or is_hip():
        raise ValueError("Qwen4Exp n-gram hashing requires NVIDIA CUDA tensors; ROCm is not supported")
    if eos_token_id is None:
        raise ValueError("eos_token_id must be set when Qwen4Exp PLE is enabled")
    tensors = (previous_context, input_ids, multipliers, vocab_sizes, offsets)
    if any(tensor.ndim != 1 for tensor in (multipliers, vocab_sizes, offsets)):
        raise ValueError("Qwen4Exp n-gram metadata tensors must be one-dimensional")
    if any(tensor.dtype != torch.long for tensor in tensors):
        raise TypeError("Qwen4Exp n-gram token and metadata tensors must use torch.long")
    ngram_size = previous_context.shape[-1] + 1
    n_heads = vocab_sizes.numel()
    if ngram_size < 2:
        raise ValueError(f"ngram_size must be at least 2, got {ngram_size}")
    if n_heads % (ngram_size - 1) != 0:
        raise ValueError(f"n_heads={n_heads} must be divisible by ngram_size - 1={ngram_size - 1}")
    if offsets.numel() != n_heads:
        raise ValueError(f"offsets must contain {n_heads} entries, got {offsets.numel()}")
    if multipliers.numel() < ngram_size:
        raise ValueError(f"multipliers must contain at least {ngram_size} entries, got {multipliers.numel()}")

    if any(tensor.device != input_ids.device for tensor in (multipliers, vocab_sizes, offsets)):
        raise ValueError("hash metadata and token tensors must be on the same device")

    batch_size, seq_len = input_ids.shape
    output = torch.empty((batch_size, seq_len, n_heads), device=input_ids.device, dtype=torch.long)
    if batch_size == 0 or seq_len == 0:
        return output

    previous_context = previous_context.contiguous()
    input_ids = input_ids.contiguous()
    multipliers = multipliers.contiguous()
    vocab_sizes = vocab_sizes.contiguous()
    offsets = offsets.contiguous()
    heads_per_ngram = n_heads // (ngram_size - 1)
    block_t = 64
    device_index = input_ids.device.index
    architecture = infer_device_arch(0 if device_index is None else device_index)
    num_stages = 4 if architecture.startswith("blackwell") else 3 if architecture == "hopper" else 2
    with device_context(input_ids.device):
        _ngram_hash_kernel[(batch_size, triton.cdiv(seq_len, block_t))](
            previous_context,
            previous_context.stride(0),
            input_ids,
            input_ids.stride(0),
            multipliers,
            vocab_sizes,
            offsets,
            output,
            output.stride(-2),
            seq_len,
            context_len=previous_context.shape[1],
            eos_token_id=int(eos_token_id),
            heads_per_ngram=heads_per_ngram,
            ngram_size=ngram_size,
            BLOCK_T=block_t,
            num_warps=4,
            num_stages=num_stages,
        )
    return output


@triton.jit
def _square(X, V, G, Y, first_row, H: tl.constexpr, D: tl.constexpr):
    local_row = tl.program_id(0).to(tl.int64)
    row = first_row + local_row
    i = tl.arange(0, D)
    if V is None:
        x = tl.load(X + row * H + i, i < H, 0)
    else:
        v = tl.load(V + row // 4 * H + i, i < H, 0)
        x = (v * tl.load(G + row)).to(V.dtype.element_ty)
        tl.store(X + row * H + i, x, i < H)
    x = x.to(tl.float32)
    tl.store(Y + local_row * H + i, x * x, i < H)


def _reduce_streams(x, kernel, args, reduce, dtype, tile_bytes):
    # Balance whole tokens so ATen keeps the same reduction order even in the last tile.
    b, s, c = x.shape
    h = c // 4
    result = x.new_empty((b * s, 4), dtype=dtype)
    count = 1 if torch.compiler.is_compiling() else triton.cdiv(x.numel() * dtype.itemsize, tile_bytes)
    parts = result.tensor_split(count)
    buf = result.new_empty((parts[0].numel(), h))
    first_row = 0
    for out in parts:
        rows = out.numel()
        kernel[(rows,)](x, *args, buf, first_row, h, triton.next_power_of_2(h))
        reduce(buf[:rows], -1, out=out.view(-1))
        first_row += rows
    return result.view(b, s, 4, 1)


def _inverse_rms(x, eps, v=None, gate=None):
    means = _reduce_streams(x, _square, (v, gate), torch.mean, torch.float32, 8 << 20)
    return torch.rsqrt(means + eps)


@triton.jit
def _product(Q, K, WQ, WK, RQ, RK, Y, first_row, H: tl.constexpr, D: tl.constexpr):
    local_row = tl.program_id(0).to(tl.int64)
    row = local_row + first_row
    i = tl.arange(0, D)
    off = row * H + i
    j = (row % 4) * H + i
    q = tl.load(Q + off, i < H, 0).to(tl.float32)
    k = tl.load(K + off, i < H, 0).to(tl.float32)
    wq = 1.0 + tl.load(WQ + j, i < H, 0).to(tl.float32)
    wk = 1.0 + tl.load(WK + j, i < H, 0).to(tl.float32)
    qn = (q * tl.load(RQ + row) * wq).to(Q.dtype.element_ty)
    kn = (k * tl.load(RK + row) * wk).to(K.dtype.element_ty)
    tl.store(Y + local_row * H + i, qn * kn, i < H)


@triton.jit
def _dot_bwd(Q, K, WQ, WK, RQ, RK, DY, DQ, DK, PQ, PK, T, H: tl.constexpr, D: tl.constexpr):
    p = tl.program_id(0)
    group = tl.program_id(1)
    i = tl.arange(0, D)
    j = group * H + i
    DT: tl.constexpr = Q.dtype.element_ty
    wq = 1.0 + tl.load(WQ + j, i < H, 0).to(tl.float32)
    wk = 1.0 + tl.load(WK + j, i < H, 0).to(tl.float32)
    aq = tl.full((D,), 0.0, tl.float32)
    ak = tl.full((D,), 0.0, tl.float32)
    for t in range(p, T, tl.num_programs(0)):
        row = t.to(tl.int64) * 4 + group
        off = row * H + i
        q = tl.load(Q + off, i < H, 0).to(tl.float32)
        k = tl.load(K + off, i < H, 0).to(tl.float32)
        rq = tl.load(RQ + row)
        rk = tl.load(RK + row)
        dy = tl.load(DY + row)
        if DQ is not None or PQ is not None:
            dq, uq = _group_rms_norm_backward_row((k * rk * wk).to(DT) * dy, q, wq, rq, H, _CASTING_MODE_GEMMA, DT)
            if DQ is not None:
                tl.store(DQ + off, dq, i < H)
            if PQ is not None:
                aq += uq
        if DK is not None or PK is not None:
            dk, uk = _group_rms_norm_backward_row((q * rq * wq).to(DT) * dy, k, wk, rk, H, _CASTING_MODE_GEMMA, DT)
            if DK is not None:
                tl.store(DK + off, dk, i < H)
            if PK is not None:
                ak += uk
    if PQ is not None:
        tl.store(PQ + p * 4 * H + j, aq, i < H)
    if PK is not None:
        tl.store(PK + p * 4 * H + j, ak, i < H)


def _rms_dot_forward(
    q: torch.Tensor, k: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, eq: float, ek: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with device_context(q.device):
        rq = _inverse_rms(q, eq)
        rk = _inverse_rms(k, ek)
        scores = _reduce_streams(q, _product, (k, wq, wk, rq, rk), torch.sum, q.dtype, 12 << 20)
    return scores, rq, rk


# Keep ATen's reduction order at the signed-root boundary without a graph break.
# The enclosing autograd Function supplies the VJP for the opaque forward.
if hasattr(torch.library, "custom_op"):
    _compiled_rms_dot = torch.library.custom_op("liger::engram_rms_dot", _rms_dot_forward, mutates_args=())

    @_compiled_rms_dot.register_fake
    def _fake_rms_dot(q, k, wq, wk, eq, ek):
        shape = (*q.shape[:2], 4, 1)
        return q.new_empty(shape), q.new_empty(shape, dtype=torch.float32), k.new_empty(shape, dtype=torch.float32)
else:
    _compiled_rms_dot = _rms_dot_forward


class _GroupedRMSNormDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, wq, wk, eq, ek):
        forward = _compiled_rms_dot if torch.compiler.is_compiling() else _rms_dot_forward
        scores, rq, rk = forward(q, k, wq, wk, eq, ek)
        ctx.save_for_backward(q, k, wq, wk, rq, rk)
        return scores

    @staticmethod
    def backward(ctx, dy):
        q, k, wq, wk, rq, rk = ctx.saved_tensors
        h = q.shape[-1] // 4
        t = q.numel() // (4 * h)
        parts = min(64, t)
        nq, nk, nwq, nwk = ctx.needs_input_grad[:4]
        dq = torch.empty_like(q) if nq else None
        dk = torch.empty_like(k) if nk else None
        pq = torch.empty((parts, h * 4), device=q.device, dtype=torch.float32) if nwq else None
        pk = torch.empty((parts, h * 4), device=q.device, dtype=torch.float32) if nwk else None
        with device_context(q.device):
            _dot_bwd[(parts, 4)](q, k, wq, wk, rq, rk, dy.contiguous(), dq, dk, pq, pk, t, h, triton.next_power_of_2(h))
        return dq, dk, pq.sum(0).to(wq.dtype) if nwq else None, pk.sum(0).to(wk.dtype) if nwk else None, None, None


def _gate(q, k, wq, wk, eq, ek):
    score = _GroupedRMSNormDot.apply(q, k, wq, wk, eq, ek) / math.sqrt(q.shape[-1] // 4)
    return torch.sigmoid(score.abs().clamp_min(1e-6).sqrt() * score.sign())


@triton.jit
def _normalize(X, W, R, M, N, H: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, D)
    x = tl.load(X + row * H + i, i < H, 0).to(tl.float32)
    w = tl.load(W + (row % 4) * H + i, i < H, 0).to(tl.float32)
    n = (x * tl.load(R + row) * (1.0 + w)).to(X.dtype.element_ty)
    if M is not None:
        mask = tl.load(M + row // 4).to(tl.float32)
        tl.store(X + row * H + i, x * mask, i < H)
        n = n.to(tl.float32) * mask
    tl.store(N + row * H + i, n, i < H)


@triton.jit
def _prep_row(V, G, W, M, DX, DN, R, t, group, i, H: tl.constexpr):
    DT: tl.constexpr = V.dtype.element_ty
    row = t.to(tl.int64) * 4 + group
    off = row * H + i
    v = tl.load(V + t.to(tl.int64) * H + i, i < H, 0)
    g = tl.load(G + row)
    w = 1.0 + tl.load(W + group * H + i, i < H, 0).to(tl.float32)
    x = (v * g).to(tl.float32)
    r = tl.load(R + row)
    mask = tl.load(M + t).to(tl.float32) if M is not None else 1.0
    dn = (tl.load(DN + off, i < H, 0).to(tl.float32) * mask).to(DT)
    dx = (tl.load(DX + off, i < H, 0).to(tl.float32) * mask).to(DT)
    dnorm, dw = _group_rms_norm_backward_row(dn, x, w, r, H, _CASTING_MODE_GEMMA, DT)
    d = dnorm + dx
    return (d * v).to(DT), (d * g).to(DT), dw


@triton.jit
def _modulate_bwd(V, G, W, M, DX, DN, R, DG, DV, PW, T, H: tl.constexpr, D: tl.constexpr):
    p = tl.program_id(0)
    i = tl.arange(0, D)
    acc = ()
    for j in tl.static_range(4):
        acc += (tl.full((D,), 0.0, tl.float32),)
    for t in range(p, T, tl.num_programs(0)):
        dvsum = tl.full((D,), 0.0, tl.float32)
        newacc = ()
        for j in tl.static_range(4):
            group = j
            a, b, dw = _prep_row(V, G, W, M, DX, DN, R, t, group, i, H)
            if DG is not None:
                tl.store(DG + t.to(tl.int64) * 4 + group, tl.sum(a.to(tl.float32), 0))
            if DV is not None:
                dvsum += b.to(tl.float32)
            if PW is not None:
                newacc += (acc[j] + dw,)
            else:
                newacc += (acc[j],)
        acc = newacc
        if DV is not None:
            tl.store(DV + t.to(tl.int64) * H + i, dvsum, i < H)
    if PW is not None:
        for j in tl.static_range(4):
            tl.store(PW + (p * 4 + j) * H + i, acc[j], i < H)


def _prepare_single_branch_backward(v, g, w, mask, eps, grad, normalized, needs_grad):
    # This uncommon path must preserve native reduction order and unused-input
    # semantics. In particular, a normalized-only gate VJP can nearly cancel.
    inputs = tuple(x.detach().requires_grad_(need) for x, need in zip((v, g, w), needs_grad))
    v, g, w = inputs
    required = tuple(x for x in inputs if x.requires_grad)
    with torch.enable_grad():
        output = (g * v.unsqueeze(-2)).flatten(-2)
        if normalized:
            x = output.float().unflatten(-1, (4, -1))
            x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).flatten(-2)
            output = (x * (1.0 + w.float())).to(output.dtype)
        if mask is not None:
            output = (output * mask[..., None]).to(output.dtype)
        gradients = (
            torch.autograd.grad(output, required, grad, allow_unused=True)
            if output.requires_grad
            else (None,) * len(required)
        )
    gradients = iter(gradients)
    return tuple(next(gradients) if need else None for need in needs_grad)


class _EngramValueNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, g, w, m, eps):
        b, s, h = v.shape
        # Triton row sums flip BF16 rounding at long sequence lengths. Keep HF's
        # stream layout and reduction order, as in the selective gate.
        # Return an owned residual, not a flattened view: AOTAutograd can
        # otherwise replace its incoming gradient with zeros in the joint VJP.
        x = v.new_empty((b, s, 4 * h))
        n = torch.empty_like(x)
        with device_context(v.device):
            r = _inverse_rms(x, eps, v, g)
            _normalize[(b * s * 4,)](x, w, r, m, n, h, triton.next_power_of_2(h))
        ctx.save_for_backward(v, g, w, m, r)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return x, n

    @staticmethod
    def backward(ctx, dx, dn):
        v, g, w, m, r = ctx.saved_tensors
        if dx is None or dn is None:
            if dx is None and dn is None:
                return None, None, None, None, None
            gradients = _prepare_single_branch_backward(
                v, g, w, m, ctx.eps, dn if dx is None else dx, dx is None, ctx.needs_input_grad[:3]
            )
            return (*gradients, None, None)
        b, s, h = v.shape
        parts = min(64, b * s)

        nv, ng, nw = ctx.needs_input_grad[:3]
        pw = torch.empty((parts, h * 4), device=v.device, dtype=torch.float32) if nw else None
        dg = v.new_empty((b, s, 4, 1)) if ng else None
        dv = torch.empty_like(v) if nv else None
        with device_context(v.device):
            # FMA contraction in RMS backward can change the rounded BF16 value gradient.
            _modulate_bwd[(parts,)](
                v,
                g,
                w,
                m,
                dx.contiguous(),
                dn.contiguous(),
                r,
                dg,
                dv,
                pw,
                b * s,
                h,
                triton.next_power_of_2(h),
                enable_fp_fusion=False,
            )
        # Each program owns four streams and writes compact dV/dG directly.
        return (
            dv if nv else None,
            dg if ng else None,
            pw.sum(0).to(w.dtype) if nw else None,
            None,
            None,
        )


@triton.jit
def _conv_window(
    N, W, off, t, c, valid, C: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    a = tl.full((BT, BC), 0.0, tl.float32)
    values = ()
    for tap in tl.static_range(K):
        lag = (K - 1 - tap) * DIL
        v = tl.load(N + off - lag * C, valid & (t[:, None] >= lag), 0).to(tl.float32)
        values += (v,)
        w = tl.load(W + c * K + tap, c < C, 0).to(tl.float32)
        a += v * w[None, :]
    return a.to(N.dtype.element_ty).to(tl.float32), values


@triton.jit
def _conv_fwd(
    N, G, W, Y, T, S, C: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    off = row[:, None] * C + c[None, :]
    valid = (row[:, None] < T) & (c[None, :] < C)
    a, _ = _conv_window(N, W, off, row % S, c, valid, C, K, DIL, BT, BC)
    silu = (a * tl.sigmoid(a)).to(Y.dtype.element_ty)
    residual = tl.load(G + off, valid, 0)
    tl.store(Y + off, residual + silu, valid)


@triton.jit
def _conv_silu_backward_kernel(
    N, W, DA, DY, PW, T, S, C: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    p = tl.program_id(0)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    sums = ()
    for tap in tl.static_range(K):
        sums += (tl.full((BC,), 0.0, tl.float32),)
    for start in range(p * BT, T, tl.num_programs(0) * BT):
        row = start.to(tl.int64) + tl.arange(0, BT)
        t = row % S
        valid = (row[:, None] < T) & (c[None, :] < C)
        off = row[:, None] * C + c[None, :]

        # Reconstruct the rounded preactivation from the very same samples
        # needed for all K filter gradients. No full-size activation tape.
        a, values = _conv_window(N, W, off, t, c, valid, C, K, DIL, BT, BC)
        dy = tl.load(DY + off, valid, 0).to(tl.float32)
        sig = tl.sigmoid(a)
        da = (dy * (sig * (1.0 + a * (1.0 - sig)))).to(N.dtype.element_ty)
        if DA is not None:
            tl.store(DA + off, da, valid)
        if PW is not None:
            updates = ()
            for tap in tl.static_range(K):
                updates += (sums[tap] + tl.sum(values[tap] * da.to(tl.float32), 0),)
            sums = updates
    if PW is not None:
        for tap in tl.static_range(K):
            tl.store(PW + (p * K + tap) * C + c, sums[tap], c < C)


@triton.jit
def _conv_bwd_input(
    DA, W, DN, S, C: tl.constexpr, K: tl.constexpr, DIL: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    tile = tl.program_id(0).to(tl.int64)
    tiles_per_batch = tl.cdiv(S, BT)
    b = tile // tiles_per_batch
    t = (tile % tiles_per_batch) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    acc = tl.full((BT, BC), 0.0, tl.float32)
    for tap in tl.static_range(K):
        pos = t + (K - 1 - tap) * DIL
        da = tl.load(DA + (b * S + pos[:, None]) * C + c[None, :], (pos[:, None] < S) & (c[None, :] < C), 0).to(
            tl.float32
        )
        w = tl.load(W + c * K + tap, c < C, 0).to(tl.float32)
        acc += da * w[None, :]
    tl.store(DN + (b * S + t[:, None]) * C + c[None, :], acc, (t[:, None] < S) & (c[None, :] < C))


class _CausalDepthwiseConvSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, n, w, dilation):
        b, s, c = n.shape
        y = torch.empty_like(n)
        with device_context(n.device):
            _conv_fwd[(triton.cdiv(b * s, 16), triton.cdiv(c, 128))](
                n, residual, w, y, b * s, s, c, w.shape[2], dilation, 16, 128, enable_fp_fusion=False
            )
        if any(ctx.needs_input_grad[1:3]):
            ctx.save_for_backward(n, w)
        ctx.dilation = dilation
        return y

    @staticmethod
    def backward(ctx, dy):
        _, need_n, need_w, _ = ctx.needs_input_grad
        if not (need_n or need_w):
            return dy, None, None, None
        n, w = ctx.saved_tensors
        b, s, c = n.shape
        k = w.shape[2]
        parts = min(16, triton.cdiv(b * s, 32))
        da = torch.empty_like(n) if need_n else None
        pw = torch.empty((parts, k, c), device=w.device, dtype=torch.float32) if need_w else None
        dn = torch.empty_like(n) if need_n else None
        with device_context(n.device):
            _conv_silu_backward_kernel[(parts, triton.cdiv(c, 64))](
                n, w, da, dy.contiguous(), pw, b * s, s, c, k, ctx.dilation, 32, 64, enable_fp_fusion=False
            )
            if need_n:
                _conv_bwd_input[(b * triton.cdiv(s, 16), triton.cdiv(c, 128))](
                    da, w, dn, s, c, k, ctx.dilation, 16, 128, enable_fp_fusion=False
                )
        dw = pw.sum(0).to(w.dtype).T.contiguous().view_as(w) if need_w else None
        return dy, dn, dw, None


def _engram_core(q, k, v, wq, wk, wn, wc, eq, ek, en, dilation, mask):
    """Stateless core for validated, nonempty contiguous tensors on NVIDIA GPUs."""
    gate = _gate(q, k, wq, wk, eq, ek)
    raw, n = _EngramValueNorm.apply(v, gate, wn, mask, en)
    return _CausalDepthwiseConvSiLU.apply(raw, n, wc, dilation)
