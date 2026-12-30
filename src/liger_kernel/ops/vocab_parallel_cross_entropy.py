"""Vocab-parallel cross-entropy Triton kernels for Megatron-style TP>=1.

Two-kernel design — required because the standard CE kernel cannot straddle the
Python-level AllReduce that vocab-parallel CE needs:

    Kernel 1 (forward stats): raw logits + global max -> per-token statistics
    Python:                   one packed AllReduce(SUM) (no-op at TP=1)
                              stable cross-entropy and optional label smoothing
    Kernel 2 (backward grad): recompute exp(shifted) from logits, write grad directly

At TP=1 the same kernels run with no AllReduces (single-rank group is skipped at the
Python wrapper level), so this is a single code path for any TP size.

The kernels do everything that depends only on per-token state — shift by global max,
target on/off-rank determination, ignore_index handling — internally, so the Python
wrapper does the minimum required for AllReduce orchestration. This is what makes the
small-V case competitive: at V=4K the kernel itself is ~50 µs, so each PyTorch op we
move into Triton saves ~10-30 µs of Python dispatch.

Label smoothing — both PyTorch's alpha/K and Megatron's NeMo (alpha*V/(V-1))
formulas share the structural form

    loss = (1 - alpha_eff) * H(q, p) + alpha_eff * H(u, p)

so the backward kernel takes ``alpha_eff`` and ``eps_eff = alpha_eff / K`` as inputs.
Choosing the formula and the averaging scope (V_local for "partition" mode,
V_global for "global" mode) happens at the Python wrapper.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from liger_kernel.ops.utils import is_hip
from liger_kernel.utils import infer_device

_FORMULAS = ("pytorch", "megatron")
_MODES = ("global", "partition")

# Same heuristic as the standard CE kernel — 32K BLOCK_SIZE keeps register
# spills low on Hopper / Ampere; XPU / NPU use smaller blocks.
if infer_device() == "xpu":
    MAX_FUSED_SIZE = 4096
elif infer_device() == "npu":
    MAX_FUSED_SIZE = 2048
else:
    MAX_FUSED_SIZE = 65536 // 2


@triton.jit
def liger_vocab_parallel_ce_forward_kernel(
    X_ptr,  # [BT, V_local] raw logits (any dtype) — READ-ONLY, never mutated
    X_stride,
    logits_max_ptr,  # [BT] fp32 per-token global max (post-AllReduce(MAX))
    Y_ptr,  # [BT] int64 GLOBAL target indices in [0, V_global)
    pred_ptr,  # [BT] OUT: predicted_logit_local (= X[masked_target] - max,
    # 0 if off-rank / ignored)
    sum_exp_ptr,  # [BT] OUT: sum_exp_local
    sum_exp_others_ptr,  # [BT] OUT: sum_exp_local without the target term
    sum_shifted_ptr,  # [BT] OUT: sum(logits - global max) for label smoothing, or None
    vocab_start,  # int — first global vocab index owned by this rank
    n_cols,  # V_local
    ignore_index,  # int — target value that means "skip this position"
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL_SMOOTHING: tl.constexpr = False,
):
    """Per-token forward stats. One program per row.

    All per-token bookkeeping (off-rank check, ignore-index check, shift by global
    max) happens here so the Python wrapper doesn't have to allocate a target_mask
    tensor or a shifted-logits buffer.
    """
    program_id = tl.program_id(0).to(tl.int64)
    X_ptr += program_id * X_stride

    y_global = tl.load(Y_ptr + program_id)
    if y_global == ignore_index:
        tl.store(pred_ptr + program_id, 0.0)
        tl.store(sum_exp_ptr + program_id, 1.0)
        tl.store(sum_exp_others_ptr + program_id, 0.0)
        if HAS_LABEL_SMOOTHING:
            tl.store(sum_shifted_ptr + program_id, 0.0)
        return

    m = tl.load(logits_max_ptr + program_id).cast(tl.float32)

    target_off_rank = (y_global < vocab_start) | (y_global >= vocab_start + n_cols)
    y_local = y_global - vocab_start  # matches no local column when off-rank

    # Predicted logit — shifted by the global max. Off-rank / ignored positions
    # store 0; the AllReduce(SUM) gathers the one nonzero contribution.
    if target_off_rank:
        pred_local = 0.0
    else:
        pred_local = tl.load(X_ptr + y_local).cast(tl.float32) - m

    # Accumulate shifted logits directly: log(exp(shifted)) can underflow to -inf.
    sum_shifted = 0.0
    # The sum without the target keeps the loss and the target grad exact once p_target rounds to 1.
    sum_exp = 0.0
    sum_exp_others = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        col_mask = X_offsets < n_cols
        X_block = tl.load(X_ptr + X_offsets, mask=col_mask, other=0.0).cast(tl.float32)
        shifted = X_block - m
        if HAS_LABEL_SMOOTHING:
            sum_shifted += tl.sum(tl.where(col_mask, shifted, 0.0))
        exp_block = tl.exp(shifted)
        exp_block = tl.where(col_mask, exp_block, 0.0)
        sum_exp += tl.sum(exp_block)
        sum_exp_others += tl.sum(tl.where(X_offsets == y_local, 0.0, exp_block))

    if HAS_LABEL_SMOOTHING:
        tl.store(sum_shifted_ptr + program_id, sum_shifted)
    tl.store(pred_ptr + program_id, pred_local)
    tl.store(sum_exp_ptr + program_id, sum_exp)
    tl.store(sum_exp_others_ptr + program_id, sum_exp_others)


@triton.jit
def liger_vocab_parallel_ce_backward_kernel(
    X_ptr,  # [BT, V_local] raw logits
    grad_ptr,  # [BT, V_local] contiguous gradient in the input dtype
    logits_max_ptr,  # [BT] fp32 per-token global max
    sum_exp_ptr,  # [BT] fp32 sum_exp_global (post-AllReduce on TP>1)
    sum_exp_others_ptr,  # [BT] fp32 sum_exp_global without the target term
    Y_ptr,  # [BT] int64 GLOBAL target indices
    grad_out_ptr,  # [BT] upstream gradient
    vocab_start,  # int — first global vocab index owned by this rank
    n_cols,  # V_local
    ignore_index,  # int
    alpha_eff,  # scalar (already rescaled for chosen formula)
    eps_eff,  # scalar = alpha_eff / K (K = V_local or V_global per mode)
    HAS_LABEL_SMOOTHING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per-token backward grad. One program per row.

    Recomputes off-rank / ignore-index from the raw global target — the wrapper
    doesn't pass intermediate mask tensors, so the kernel does it once here from
    the cheaply-loaded scalar.
    """
    program_id = tl.program_id(0).to(tl.int64)
    X_ptr += program_id * n_cols
    grad_ptr += program_id * n_cols

    y_global = tl.load(Y_ptr + program_id)
    if y_global == ignore_index:
        # Ignored: gradient w.r.t. logits is 0 regardless of upstream grad_output
        # (because loss was 0 in forward).
        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(grad_ptr + X_offsets, 0.0, mask=X_offsets < n_cols)
        return

    target_off_rank = (y_global < vocab_start) | (y_global >= vocab_start + n_cols)
    y_local = y_global - vocab_start
    m = tl.load(logits_max_ptr + program_id)
    sum_exp_global = tl.load(sum_exp_ptr + program_id)
    grad_out = tl.load(grad_out_ptr + program_id).cast(tl.float32)
    # softmax(x_y) - (1 - alpha), with softmax(x_y) - 1 taken from the other classes to avoid the cancellation
    grad_target = alpha_eff - tl.load(sum_exp_others_ptr + program_id) / sum_exp_global
    if HAS_LABEL_SMOOTHING:
        grad_target = grad_target - eps_eff

    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        col_mask = X_offsets < n_cols
        # Recompute in fp32 to avoid saving a full fp32 exponential buffer in forward.
        logits = tl.load(X_ptr + X_offsets, mask=col_mask, other=0.0).to(tl.float32)
        grad_block = tl.exp(logits - m) / sum_exp_global

        if HAS_LABEL_SMOOTHING:
            grad_block = grad_block - eps_eff

        # Target adjustment only on the rank that owns the target.
        if not target_off_rank:
            is_target = X_offsets == y_local
            grad_block = tl.where(is_target, grad_target, grad_block)

        grad_block = grad_block * grad_out
        tl.store(grad_ptr + X_offsets, grad_block, mask=col_mask)


def _get_num_warps(block_size: int) -> int:
    """Match the standard CE kernel's warp heuristic."""
    return 32 if not is_hip() else 16


def _select_block_size(n_cols: int) -> int:
    return min(MAX_FUSED_SIZE, triton.next_power_of_2(n_cols))


def _is_tp_distributed(tp_group) -> bool:
    """True iff ``tp_group`` is a real multi-rank ProcessGroup."""
    return tp_group is not None and hasattr(tp_group, "size") and tp_group.size() > 1


class LigerVocabParallelCEFunction(torch.autograd.Function):
    """Autograd op for vocab-parallel cross-entropy. Backs both
    :class:`liger_kernel.transformers.LigerVocabParallelCrossEntropy` and
    :class:`liger_kernel.megatron.LigerMegatronCrossEntropy`.

    Forward layout:
      1. Per-token global max (cheap reduction on input dtype, cast result to fp32)
      2. AllReduce(MAX) (no-op at TP=1)
      3. Kernel 1 computes local statistics in one pass over the vocabulary.
      4. AllReduce(SUM) over the packed global statistics.
      5. Compute loss and optional label smoothing from per-token statistics.

    Backward recomputes softmax from the input and saved per-token statistics,
    applies the target adjustment and upstream gradient, and writes the result
    in the input dtype. No AllReduce needed.

    All AllReduces are skipped when ``tp_group`` is None or has size 1, so the same
    code path serves TP=1 and TP>1.
    """

    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        tp_group,
        ignore_index: int,
        label_smoothing: float,
        label_smoothing_formula: str,
        label_smoothing_mode: str,
    ) -> torch.Tensor:
        # Module wrappers already check this, but the Function is reachable directly
        # via ``liger_kernel.ops`` so guard here too to avoid an unhelpful
        # "not enough values to unpack" error from the shape destructuring below.
        if vocab_parallel_logits.dim() != 3:
            raise ValueError(
                f"vocab_parallel_logits must be 3-D ([seq, batch, vocab]); "
                f"got shape {tuple(vocab_parallel_logits.shape)}."
            )
        s, b, v_local = vocab_parallel_logits.shape
        BT = s * b

        tp_distributed = _is_tp_distributed(tp_group)
        if tp_distributed:
            rank = dist.get_rank(tp_group)
            world = dist.get_world_size(tp_group)
        else:
            rank, world = 0, 1
        vocab_start = rank * v_local

        # --- 1. Per-token global max (cheap; small output) ---
        # amax on the input dtype, cast the [S, B] result to fp32 for the kernel.
        # No full-buffer fp32 conversion.
        x = vocab_parallel_logits.contiguous()
        logits_max = x.amax(dim=-1).float()
        if tp_distributed:
            dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=tp_group)

        # --- 2. Flatten target once ---
        flat_target = target.reshape(-1).contiguous().to(torch.int64)

        # Pack all additive statistics for a single SUM collective. Partition
        # smoothing keeps the final row local, but still uses the global denominator.
        smoothing = label_smoothing > 0
        stats = torch.empty((4 if smoothing else 3, BT), device=x.device, dtype=torch.float32)
        predicted, sum_exp, sum_exp_others = stats[:3]
        sum_shifted = stats[3] if smoothing else None

        block_size = _select_block_size(v_local)
        num_warps = _get_num_warps(block_size)

        x_2d = x.view(BT, v_local)
        liger_vocab_parallel_ce_forward_kernel[(BT,)](
            X_ptr=x_2d,
            X_stride=x_2d.stride(0),
            logits_max_ptr=logits_max,
            Y_ptr=flat_target,
            pred_ptr=predicted,
            sum_exp_ptr=sum_exp,
            sum_exp_others_ptr=sum_exp_others,
            sum_shifted_ptr=sum_shifted,
            vocab_start=vocab_start,
            n_cols=v_local,
            ignore_index=ignore_index,
            BLOCK_SIZE=block_size,
            HAS_LABEL_SMOOTHING=smoothing,
            num_warps=num_warps,
        )

        if tp_distributed:
            global_stats = stats[:3] if smoothing and label_smoothing_mode == "partition" else stats
            dist.all_reduce(global_stats, op=dist.ReduceOp.SUM, group=tp_group)

        # Preserve small losses when p_target rounds to 1. Ignored rows have
        # sum_exp_others == 0 and predicted == 0, hence softplus(-inf) == 0.
        loss = F.softplus(torch.log(sum_exp_others) - predicted)

        if smoothing:
            v_for_K = v_local * world if label_smoothing_mode == "global" else v_local
            if label_smoothing_formula == "megatron":
                alpha_eff = label_smoothing * v_for_K / (v_for_K - 1)
            else:  # "pytorch"
                alpha_eff = label_smoothing
            eps_eff = alpha_eff / v_for_K

            # -mean(log_softmax) = log(sum_exp_global) - mean(shifted_logits).
            uniform_loss = torch.log(sum_exp) - sum_shifted / v_for_K
            loss = (1.0 - alpha_eff) * loss + alpha_eff * uniform_loss
            loss.masked_fill_(flat_target == ignore_index, 0.0)
        else:
            alpha_eff = 0.0
            eps_eff = 0.0

        ctx.save_for_backward(x, logits_max, sum_exp, sum_exp_others, flat_target)
        ctx.alpha_eff = float(alpha_eff)
        ctx.eps_eff = float(eps_eff)
        ctx.has_smoothing = smoothing
        ctx.vocab_start = vocab_start
        ctx.v_local = v_local
        ctx.ignore_index = ignore_index
        ctx.block_size = block_size

        return loss.reshape(s, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, logits_max, sum_exp_global, sum_exp_others_global, flat_target = ctx.saved_tensors

        grad_out_flat = grad_output.contiguous().reshape(-1).to(torch.float32)
        grad_input = torch.empty_like(x)
        num_warps = _get_num_warps(ctx.block_size)

        liger_vocab_parallel_ce_backward_kernel[(logits_max.numel(),)](
            X_ptr=x,
            grad_ptr=grad_input,
            logits_max_ptr=logits_max,
            sum_exp_ptr=sum_exp_global,
            sum_exp_others_ptr=sum_exp_others_global,
            Y_ptr=flat_target,
            grad_out_ptr=grad_out_flat,
            vocab_start=ctx.vocab_start,
            n_cols=ctx.v_local,
            ignore_index=ctx.ignore_index,
            alpha_eff=ctx.alpha_eff,
            eps_eff=ctx.eps_eff,
            HAS_LABEL_SMOOTHING=ctx.has_smoothing,
            BLOCK_SIZE=ctx.block_size,
            num_warps=num_warps,
        )

        # 7 inputs to forward → 7 returns from backward (only the logits tensor has grad)
        return (grad_input, None, None, None, None, None, None)


def validate_formula_and_mode(label_smoothing_formula: str, label_smoothing_mode: str) -> None:
    """Shared validation used by the Module wrappers in transformers/ and megatron/."""
    if label_smoothing_formula not in _FORMULAS:
        raise ValueError(f"label_smoothing_formula must be one of {_FORMULAS}, got {label_smoothing_formula!r}.")
    if label_smoothing_mode not in _MODES:
        raise ValueError(f"label_smoothing_mode must be one of {_MODES}, got {label_smoothing_mode!r}.")
