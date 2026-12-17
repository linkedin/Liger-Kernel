"""Vocabulary-sharded linear CE with one exchange of row statistics per forward."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from liger_kernel.ops.fused_linear_scaled_cross_entropy import _accumulate_fp32_grad_weight
from liger_kernel.ops.fused_linear_scaled_cross_entropy import _validate_tp_inputs
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import log1p


@triton.jit
def _local_stats(Z, Target, Stats, stride, tokens, vocab_start, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    Z += row * stride
    y = tl.load(Target + row) - vocab_start
    pred = tl.load(Z + y, mask=(y >= 0) & (y < V), other=0.0).to(tl.float32)
    # Below every finite BF16/FP16 logit; avoids -inf - -inf on an overflowed first tile.
    m = -3.4e38
    others = 0.0
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        z = tl.load(Z + cols, mask=cols < V, other=-float("inf")).to(tl.float32)
        new_m = tl.maximum(m, tl.max(z, 0))
        # Keep the non-target mass separate even when p(target) rounds to one.
        others = others * tl.exp(m - new_m) + tl.sum(tl.where(cols == y, 0.0, tl.exp(z - new_m)), 0)
        m = new_m
    tl.store(Stats + row, m)
    tl.store(Stats + tokens + row, others)
    tl.store(Stats + 2 * tokens + row, pred)


@triton.jit
def _merge_stats(Stats, Target, Loss, Norm, tokens, ignore_index, TP: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < tokens
    m = tl.full((BLOCK,), -float("inf"), tl.float32)
    others = tl.full((BLOCK,), 0.0, tl.float32)
    pred = tl.full((BLOCK,), 0.0, tl.float32)
    for rank in tl.static_range(TP):
        offsets = rank * 3 * tokens + rows
        local_m = tl.load(Stats + offsets, mask, 0.0)
        local_sum = tl.load(Stats + offsets + tokens, mask, 0.0)
        pred += tl.load(Stats + offsets + 2 * tokens, mask, 0.0)
        new_m = tl.maximum(m, local_m)
        others = others * tl.exp(m - new_m) + local_sum * tl.exp(local_m - new_m)
        m = new_m
    gap = m - pred
    denom = others + tl.exp(-gap)
    loss = tl.where(gap == 0, log1p(others), gap + tl.log(denom))
    ignored = tl.load(Target + rows, mask, 0) == ignore_index
    tl.store(Loss + rows, tl.where(ignored, 0.0, loss), mask)
    tl.store(Norm + rows, m, mask)
    tl.store(Norm + tokens + rows, 1.0 / denom, mask)
    tl.store(Norm + 2 * tokens + rows, -others / denom, mask)


@triton.jit
def _grad_logits(
    Z, DZ, Target, Norm, Grad, stride, tokens, vocab_start, ignore_index, V: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(Target + row)
    scale = tl.load(Grad + row)
    m = tl.load(Norm + row)
    inv = tl.load(Norm + tokens + row)
    target_grad = tl.load(Norm + 2 * tokens + row)
    offsets = row * stride + cols
    z = tl.load(Z + offsets, cols < V, 0.0).to(tl.float32)
    dz = tl.where(cols == y - vocab_start, target_grad, tl.exp(z - m) * inv)
    tl.store(DZ + offsets, tl.where(y == ignore_index, 0.0, dz * scale), cols < V)


class LigerVocabParallelFusedLinearCrossEntropyFunction(torch.autograd.Function):
    """Compute unreduced FP32 losses from replicated tokens and a local vocabulary shard."""

    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, weight, target, tp_group, ignore_index, chunk_size):
        if x.ndim < 2 or x.shape[:-1] != target.shape:
            raise ValueError("target must match the leading dimensions of input")
        x = x.view(-1, x.shape[-1])
        labels = target.view(-1)
        _validate_tp_inputs(x, weight, labels)
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError("expected BF16 or FP16 input and weight")
        tokens, vocab = labels.numel(), weight.shape[0]
        if chunk_size is None:
            chunk_size = max(1, (1 << 30) // (vocab * x.element_size()))
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        tp = tp_group.size() if tp_group is not None else 1
        vocab_start = tp_group.rank() * vocab if tp > 1 else 0
        valid = ((labels >= 0) & (labels < tp * vocab)) | (labels == ignore_index)
        torch._assert_async(valid.all(), "target outside global vocabulary")
        stats = x.new_empty((3, tokens), dtype=torch.float32)
        norm = torch.empty_like(stats)
        loss = torch.empty_like(labels, dtype=torch.float32)
        block = min(triton.next_power_of_2(vocab), 4096)
        cached = None
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            for start in range(0, tokens, chunk_size):
                z = x[start : start + chunk_size] @ weight.t()
                _local_stats[(z.shape[0],)](
                    z, labels[start:], stats[:, start:], z.stride(0), tokens, vocab_start, vocab, block
                )
                if chunk_size >= tokens:
                    cached = z
                del z
            if tp > 1:
                gathered = stats.new_empty((3 * tp, tokens))
                dist.all_gather_into_tensor(gathered, stats, group=tp_group)
                stats = gathered
            _merge_stats[(triton.cdiv(tokens, 256),)](stats, labels, loss, norm, tokens, ignore_index, tp, 256)

        ctx.save_for_backward(x, weight, labels, norm, cached)
        ctx.group = tp_group if tp > 1 else None
        ctx.vocab_start = vocab_start
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        return loss.view_as(target)

    @staticmethod
    @torch.autograd.function.once_differentiable
    @ensure_contiguous
    def backward(ctx, grad):
        x, weight, labels, norm, cached = ctx.saved_tensors
        tokens, vocab = labels.numel(), weight.shape[0]
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1] and cached is None:
            dw = torch.zeros_like(weight, dtype=torch.float32)
        block = 8192 if vocab % 8192 == 0 else min(triton.next_power_of_2(vocab), 4096)
        with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
            for start in range(0, tokens, ctx.chunk_size):
                rows = slice(start, start + ctx.chunk_size)
                z = x[rows] @ weight.t() if cached is None else cached
                dz = z if cached is None else torch.empty_like(z)
                _grad_logits[(z.shape[0], triton.cdiv(vocab, block))](
                    z,
                    dz,
                    labels[rows],
                    norm[:, rows],
                    grad.view(-1)[rows],
                    z.stride(0),
                    tokens,
                    ctx.vocab_start,
                    ctx.ignore_index,
                    vocab,
                    block,
                    num_warps=8 if block == 8192 else 4,
                )
                work = None
                if dx is not None:
                    torch.mm(dz, weight, out=dx[rows])
                    if ctx.group is not None:
                        work = dist.all_reduce(dx[rows], group=ctx.group, async_op=True)
                if ctx.needs_input_grad[1]:
                    if cached is None:
                        _accumulate_fp32_grad_weight(dw, dz, x[rows])
                    else:
                        dw = dz.t() @ x[rows]
                if work is not None:
                    work.wait()
                del z, dz
        if dx is not None:
            dx = dx.view(*grad.shape, x.shape[-1])
        return dx, dw.to(weight.dtype) if dw is not None else None, None, None, None, None
