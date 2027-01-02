"""Fused cross-entropy + total-variation-distance over a vocabulary axis.

Distillation objectives that mix a hard-label term with a distributional
distance term normally pay for two full ``(BT, V)`` float32 softmax temporaries
plus a third buffer for the saved gradient. This op computes both terms in a
single streaming pass over the vocabulary and keeps only ``O(BT)`` state for the
backward pass, recomputing the two distributions from the logits that the caller
already holds.

Both terms are returned *unreduced*, one value per token, so the caller keeps
ownership of masking, per-token weighting, and normalization. That matters when
the denominator is not simply the token count -- for example when it is summed
across a data-parallel group before the division happens.
"""

from typing import Optional
from typing import Tuple

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import expm1
from liger_kernel.ops.utils import target_nll

# Vocabularies are streamed in tiles, so this bounds the tile rather than the
# row. Matching ops/tvd.py keeps register pressure comparable.
MAX_FUSED_SIZE = 65536 // 4

# Cache (L2_cache_size, multi_processor_count) per CUDA device index.
_DEVICE_HW_INFO_CACHE: dict[int, tuple[int, int]] = {}


def _get_device_hw_info(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return 0, 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    info = _DEVICE_HW_INFO_CACHE.get(idx)
    if info is None:
        props = torch.cuda.get_device_properties(idx)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
        sm_count = int(getattr(props, "multi_processor_count", 0) or 0)
        info = (l2_bytes, sm_count)
        _DEVICE_HW_INFO_CACHE[idx] = info
    return info


def _get_forward_grid_size(
    device: torch.device, BT: int, V: int, student_elem_bytes: int, teacher_elem_bytes: int
) -> int:
    """Size the persistent forward grid so active rows fit inside the device L2 cache.

    The two-pass online softmax + TVD kernel reads each row's student and teacher
    logits twice. Launching ``BT`` blocks concurrently thrashes L2 on large
    vocabularies (e.g., 128K-256K), doubling HBM traffic when Pass 2 misses.
    Capping concurrent blocks to ``min(BT, sm_count, L2_cache_size // row_bytes)``
    keeps Pass 1 outputs resident in L2 (via ``evict_last``) for Pass 2
    (``evict_first``), turning Pass 2 into an L2 hit without regressing small
    vocabularies where all SMs already fit in L2.
    """
    row_bytes = V * (student_elem_bytes + teacher_elem_bytes)
    l2_bytes, sm_count = _get_device_hw_info(device)
    if l2_bytes > 0 and sm_count > 0 and row_bytes > 0:
        l2_rows = max(1, l2_bytes // row_bytes)
        return min(BT, sm_count, l2_rows)
    return BT


def get_num_warps(BLOCK_SIZE: int) -> int:
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8

    return num_warps


@triton.jit
def _fused_ce_tvd_forward_kernel(
    student_ptr,
    student_stride,
    teacher_ptr,
    teacher_stride,
    target_ptr,
    ce_ptr,
    tvd_ptr,
    student_lse_ptr,
    teacher_lse_ptr,
    sigma_ptr,
    n_rows,
    n_cols,
    ignore_index: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Persistent L2-pinned forward kernel for per-token CE + TVD.

    Each program processes rows strided by ``num_programs`` so the number of
    concurrently active rows matches the device L2 capacity. Pass 1 marks
    loads ``evict_last`` to retain them in L2 for Pass 2, and Pass 2 marks
    loads ``evict_first`` to release cache lines immediately after reduction.
    """
    start_pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)
    s_stride = tl.cast(student_stride, tl.int64)
    t_stride = tl.cast(teacher_stride, tl.int64)
    base_offsets = tl.arange(0, BLOCK_SIZE)

    for pid in range(start_pid, n_rows, num_programs):
        s_row = student_ptr + pid * s_stride
        t_row = teacher_ptr + pid * t_stride

        target = tl.load(target_ptr + pid)
        if target == ignore_index:
            tl.store(ce_ptr + pid, 0.0)
            tl.store(tvd_ptr + pid, 0.0)
            # Sentinel log-sum-exps are never consumed: backward returns early on
            # the same predicate.
            tl.store(student_lse_ptr + pid, 0.0)
            tl.store(teacher_lse_ptr + pid, 0.0)
            tl.store(sigma_ptr + pid, 0.0)
        else:
            # Pass 1: online max / sum-exp for both rows at once.
            student_max = -float("inf")
            student_sumexp = 0.0
            # Without the target term, so the CE survives once p_target rounds to 1.
            student_sumexp_others = 0.0
            teacher_max = -float("inf")
            teacher_sumexp = 0.0

            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + base_offsets
                mask = offsets < n_cols

                student = tl.load(s_row + offsets, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(
                    tl.float32
                )
                teacher = tl.load(t_row + offsets, mask=mask, other=-float("inf"), eviction_policy="evict_last").to(
                    tl.float32
                )

                student_block_max = tl.max(student, axis=0)
                new_student_max = tl.maximum(student_max, student_block_max)
                student_scale = tl.exp(student_max - new_student_max)
                student_exp = tl.exp(student - new_student_max)
                student_sumexp = student_sumexp * student_scale + tl.sum(student_exp, axis=0)
                student_sumexp_others = student_sumexp_others * student_scale + tl.sum(
                    tl.where(offsets != target, student_exp, 0.0), axis=0
                )
                student_max = new_student_max

                teacher_block_max = tl.max(teacher, axis=0)
                new_teacher_max = tl.maximum(teacher_max, teacher_block_max)
                teacher_sumexp = teacher_sumexp * tl.exp(teacher_max - new_teacher_max) + tl.sum(
                    tl.exp(teacher - new_teacher_max), axis=0
                )
                teacher_max = new_teacher_max

            student_lse = student_max + tl.log(student_sumexp)
            teacher_lse = teacher_max + tl.log(teacher_sumexp)

            # Pass 2: total variation and the Jacobian correction scalar.
            abs_diff_sum = 0.0
            sigma = 0.0
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + base_offsets
                mask = offsets < n_cols

                student = tl.load(s_row + offsets, mask=mask, other=-float("inf"), eviction_policy="evict_first").to(
                    tl.float32
                )
                teacher = tl.load(t_row + offsets, mask=mask, other=-float("inf"), eviction_policy="evict_first").to(
                    tl.float32
                )

                # Masked lanes carry -inf, so both probabilities vanish and contribute
                # nothing to either accumulator.
                p = tl.exp(student - student_lse)
                q = tl.exp(teacher - teacher_lse)

                diff = p - q
                # sign() with a zero subgradient at ties, matching torch.abs backward so
                # the eager reference and this kernel agree exactly.
                sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))

                abs_diff_sum += tl.sum(tl.abs(diff), axis=0)
                sigma += tl.sum(p * sign, axis=0)

            student_at_target = tl.load(s_row + tl.cast(target, tl.int64)).to(tl.float32)

            tl.store(ce_ptr + pid, target_nll(student_at_target, student_max, student_sumexp_others))
            tl.store(tvd_ptr + pid, 0.5 * abs_diff_sum)
            tl.store(student_lse_ptr + pid, student_lse)
            tl.store(teacher_lse_ptr + pid, teacher_lse)
            tl.store(sigma_ptr + pid, sigma)


@triton.jit
def _fused_ce_tvd_backward_kernel(
    student_ptr,
    student_stride,
    teacher_ptr,
    teacher_stride,
    target_ptr,
    ce_ptr,
    grad_ce_ptr,
    grad_tvd_ptr,
    student_lse_ptr,
    teacher_lse_ptr,
    sigma_ptr,
    grad_student_ptr,
    grad_student_stride,
    n_cols,
    ignore_index: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Rebuild both distributions and emit the student-logit gradient.

    With ``p = softmax(student)`` and ``s_v = sign(p_v - q_v)``::

        d(ce)/d(student_v)  = p_v - 1[v == target]
        d(tvd)/d(student_v) = 0.5 * p_v * (s_v - sum_u p_u * s_u)

    The second line is the softmax Jacobian applied to ``0.5 * s``; the summed
    term is the ``sigma`` scalar the forward pass already reduced.
    """
    pid = tl.program_id(0).to(tl.int64)
    student_ptr += pid * tl.cast(student_stride, tl.int64)
    teacher_ptr += pid * tl.cast(teacher_stride, tl.int64)
    grad_student_ptr += pid * tl.cast(grad_student_stride, tl.int64)

    base_offsets = tl.arange(0, BLOCK_SIZE)

    target = tl.load(target_ptr + pid)
    if target == ignore_index:
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + base_offsets
            tl.store(grad_student_ptr + offsets, 0.0, mask=offsets < n_cols)
        return

    grad_ce = tl.load(grad_ce_ptr + pid).to(tl.float32)
    grad_tvd = tl.load(grad_tvd_ptr + pid).to(tl.float32)
    student_lse = tl.load(student_lse_ptr + pid)
    teacher_lse = tl.load(teacher_lse_ptr + pid)
    sigma = tl.load(sigma_ptr + pid)
    # 1 - p_target from the CE, since p - 1 cancels to 0 once p_target rounds to 1
    one_minus_p_target = -expm1(-tl.load(ce_ptr + pid))

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols

        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)

        p = tl.exp(student - student_lse)
        q = tl.exp(teacher - teacher_lse)

        diff = p - q
        sign = tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))

        grad = tl.where(offsets == target, -one_minus_p_target, p) * grad_ce + grad_tvd * 0.5 * p * (sign - sigma)

        tl.store(grad_student_ptr + offsets, grad, mask=mask)


def fused_ce_tvd_forward(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
):
    BT, V = student_logits.shape

    ce = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    tvd = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    student_lse = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    teacher_lse = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    sigma = torch.empty(BT, device=student_logits.device, dtype=torch.float32)

    if BT == 0:
        return ce, tvd, student_lse, teacher_lse, sigma

    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)
    grid_size = _get_forward_grid_size(
        student_logits.device, BT, V, student_logits.element_size(), teacher_logits.element_size()
    )

    with device_context(student_logits.device):
        _fused_ce_tvd_forward_kernel[(grid_size,)](
            student_logits,
            student_logits.stride(0),
            teacher_logits,
            teacher_logits.stride(0),
            target,
            ce,
            tvd,
            student_lse,
            teacher_lse,
            sigma,
            BT,
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return ce, tvd, student_lse, teacher_lse, sigma


def fused_ce_tvd_backward(
    grad_ce: torch.Tensor,
    grad_tvd: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    ce: torch.Tensor,
    student_lse: torch.Tensor,
    teacher_lse: torch.Tensor,
    sigma: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    BT, V = student_logits.shape

    grad_student = torch.empty_like(student_logits)
    if BT == 0:
        return grad_student

    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)

    with device_context(student_logits.device):
        _fused_ce_tvd_backward_kernel[(BT,)](
            student_logits,
            student_logits.stride(0),
            teacher_logits,
            teacher_logits.stride(0),
            target,
            ce,
            grad_ce,
            grad_tvd,
            student_lse,
            teacher_lse,
            sigma,
            grad_student,
            grad_student.stride(0),
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return grad_student


class LigerFusedCETVDFunction(torch.autograd.Function):
    """Per-token cross-entropy and total variation distance in one pass."""

    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            student_logits: ``(BT, V)`` logits of the model being trained.
            teacher_logits: ``(BT, V)`` reference logits. Treated as a constant;
                no gradient flows back through this argument.
            target: ``(BT,)`` hard labels for the cross-entropy term.
            ignore_index: rows whose target equals this value produce zero for
                both terms and a zero gradient.

        Returns:
            ``(ce, tvd)``, both ``(BT,)`` float32 and both unreduced. ``tvd`` is
            ``0.5 * sum_v |p_v - q_v|``, matching :mod:`liger_kernel.ops.tvd`.
        """
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"student_logits and teacher_logits must have the same shape. "
                f"Got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}."
            )
        if student_logits.ndim != 2:
            raise ValueError(f"student_logits must be 2D (BT, V). Got {student_logits.ndim}D.")
        if target.shape != (student_logits.shape[0],):
            raise ValueError(f"target must have shape ({student_logits.shape[0]},). Got {tuple(target.shape)}.")

        ce, tvd, student_lse, teacher_lse, sigma = fused_ce_tvd_forward(
            student_logits, teacher_logits, target, ignore_index
        )

        # Only O(BT) state is retained; the distributions are rebuilt in the
        # backward pass from logits the caller already keeps alive.
        ctx.save_for_backward(student_logits, teacher_logits, target, ce, student_lse, teacher_lse, sigma)
        ctx.ignore_index = ignore_index

        return ce, tvd

    @staticmethod
    @ensure_contiguous
    def backward(
        ctx,
        grad_ce: torch.Tensor,
        grad_tvd: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], None, None, None]:
        student_logits, teacher_logits, target, ce, student_lse, teacher_lse, sigma = ctx.saved_tensors

        grad_student = fused_ce_tvd_backward(
            grad_ce,
            grad_tvd,
            student_logits,
            teacher_logits,
            target,
            ce,
            student_lse,
            teacher_lse,
            sigma,
            ctx.ignore_index,
        )

        return grad_student, None, None, None
