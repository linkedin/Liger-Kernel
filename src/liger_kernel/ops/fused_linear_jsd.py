import math

from typing import Optional

import torch
import triton
import triton.language as tl

from packaging.version import Version

from liger_kernel.ops.utils import amp_custom_bwd
from liger_kernel.ops.utils import amp_custom_fwd
from liger_kernel.ops.utils import element_mul_kernel
from liger_kernel.ops.utils import expm1
from liger_kernel.ops.utils import is_hip
from liger_kernel.ops.utils import log1p
from liger_kernel.utils import infer_device

# The hard limit of TRITON_MAX_TENSOR_NUMEL is 1048576 https://github.com/triton-lang/triton/blob/ba42a5c68fd0505f8c42f4202d53be0f8d9a5fe0/python/triton/language/core.py#L19
# However, setting limit as 65536 as in LayerNorm tutorial is faster because of less register spilling
# The optimal maximum block size depends on your hardware, your kernel, and your dtype
MAX_FUSED_SIZE = 4096 if infer_device() == "xpu" else 65536 // 2
_TORCH_VERSION = Version(torch.__version__.split("+")[0])
# torch 2.8 added ``out_dtype=`` to both ``torch.mm`` and ``torch.addmm``.
_MM_SUPPORTS_OUT_DTYPE = _TORCH_VERSION >= Version("2.8.0")


def _max_capability(device=None) -> int:
    # Runtime dispatch-plane key (e.g. 100 = sm_100/B200, 103 = sm_103/B300).
    # Called per wrapper invocation (never memoized) so mock-cc suites key
    # separately per call, same idiom as capability.is_satisfied.
    #
    # ``device`` selects WHICH GPU's capability is read. It must be threaded
    # from the tensor whose chunk budget we are sizing (``student_input``) so a
    # heterogeneous process does not size a cuda:1 input by cuda:0's plane.
    # ``None`` preserves the legacy current-device behavior; a non-CUDA device
    # (e.g. a CPU ``student_input`` while CUDA happens to be visible) falls back
    # to the tight pre-Blackwell budget via the exception guard below.
    if torch.cuda.is_available():
        try:
            maj, minor = torch.cuda.get_device_capability(device)
        except (IndexError, RuntimeError, AssertionError, ValueError):  # pragma: no cover
            return 0
        return 10 * maj + minor
    return 0


def _project_to_float32(inputs, weight):
    """Project ``inputs @ weight.t()`` into float32 logits without rounding them first.

    A ``bfloat16``/``float16`` product of same-dtype operands is exactly representable in float32
    (8+8 and 11+11 mantissa bits both fit in 24) and cuBLAS already accumulates in float32, so
    asking the GEMM for a float32 output is numerically equivalent to casting both operands up and
    running a float32 GEMM -- but it keeps the low-precision tensor cores. Casting *after* the
    matmul, as this used to do, is precision-inert: the logits are already rounded to the input
    dtype by then, and JSD is a difference of nearly-equal distributions where that rounding
    cancels catastrophically in ``dx``.

    Falls back to the historical cast-after-matmul on configurations without ``out_dtype`` support.
    The accurate alternative there needs a float32 copy of the head (V x H x 4 bytes, 2.1 GB at
    llama shapes), which is not worth an OOM on platforms that previously worked.

    Deliberately also falls back when the operands disagree, which is the autocast case: with a
    float32 head under ``autocast(bfloat16)`` it is autocast that harmonizes the operands, and
    ``aten::mm.dtype`` is not on its promotion list, so passing ``out_dtype`` there raises rather
    than helping. Recovering that case means either rounding the float32 head ourselves once per
    chunk -- duplicating autocast's weight cache -- or refusing the downcast and paying a float32
    GEMM, which overrides the low-precision matmul the user asked autocast for. Both are trade-offs
    rather than the free win this function makes, so they are left to a follow-up.
    """
    if (
        _MM_SUPPORTS_OUT_DTYPE
        and inputs.device.type == "cuda"
        and torch.cuda.get_device_capability(inputs.device)[0] >= 8
        and inputs.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == inputs.dtype
    ):
        return torch.mm(inputs, weight.t(), out_dtype=torch.float32)
    return (inputs @ weight.t()).to(torch.float32)


# Chunk-memory constants: the chunked forward below sizes its BT chunks so
# the transient per-chunk logits buffers live in a budget proportional to
# BT x H. The original budget constant was 1 (budget == BT x H), which is a
# memory floor, not a performance target: every chunk pays ~11 kernel
# launches + host passes (2 proj GEMMs, 2 log_softmax, softmax, 2
# contiguous, the dispatched inner JSD, the dx broadcast-reduction chain,
# the input GEMM and the grad-weight addmm), so over-chunking turns the
# whole forward into a launch-bound small-M loop. Measured on B200 (sm_100,
# bf16, inner JSD pinned to the auto-selected nvidia-cutedsl): at llama
# shapes (V = 128256, H = 4096) the constant-1 formula forces 32 chunks; a
# constant of 8 lands in the flat optimum (B200 knee measured at 8x) and is
# 1.37x faster end-to-end (4.6x at BT = 1024, where constant 1 degenerates
# to 32-row chunks). Re-measured on B300 (sm_103, identical llama-shape
# sweep): the smaller constants (2, 4) regress 12-156% exactly as on B200,
# but the knee sits one multiple further out -- constant 16 beats constant 8
# by -0.8% (BT=8192), -5.2% (BT=4096), -19.9% (BT=1024) at V=128256 and
# -2.0% at V=69120/H=5120, wash at V=32000/H=4096. The plane guard selects
# 16 on sm_103+ and keeps the B200-tuned 8 elsewhere (same plane-selected-
# constant pattern as FARN 305238c). Memory stays bounded by O(BT x H) --
# the constant only widens the hidden-budget proportionality (<= 16 x BT x H
# on B300).
_CHUNK_MEM_CONST_B200 = 8
_CHUNK_MEM_CONST_B300 = 16
_JSD_BLOCK_SIZE = 4096


@triton.jit
def _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE: tl.constexpr):
    offsets = start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    zs = tl.load(s_ptr + offsets, mask=mask, other=float("-inf"))
    zt = tl.load(t_ptr + offsets, mask=mask, other=float("-inf"))
    return offsets, mask, zs, zt


@triton.jit
def _online_max_count_others(m, n, o, x, mask):
    # Online softmax denominator split as n * e^m (the entries at the max) + e^m * o (all others), so the log of it
    # keeps the others' mass when it is far below 1 (arXiv 2610.31642, Eq. 5).
    bm = tl.max(x, axis=0)
    bn = tl.sum(tl.where(mask & (x == bm) & (bm > float("-inf")), 1.0, 0.0), axis=0)
    bo = tl.sum(tl.where(mask & (x < bm), tl.exp(x - bm), 0.0), axis=0)
    new_m = tl.maximum(m, bm)
    old_scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - new_m))
    block_scale = tl.where(bm == float("-inf"), 0.0, tl.exp(bm - new_m))
    new_n = tl.where(m == new_m, n, 0.0) + tl.where(bm == new_m, bn, 0.0)
    new_o = tl.where(m == new_m, o, (n + o) * old_scale) + tl.where(bm == new_m, bo, (bn + bo) * block_scale)
    return new_m, new_n, new_o


@triton.jit
def _logit_gap(zs, zt, s_max, t_max):
    # (zs - s_max) - (zt - t_max), carrying the exact rounding error of both subtractions so it keeps a small
    # student-teacher difference as well as independent shifts of either side
    delta = zs - zt
    delta_err = tl.where(tl.abs(zs) >= tl.abs(zt), (zs - delta) - zt, zs - (delta + zt))
    shift = s_max - t_max
    shift_err = tl.where(tl.abs(s_max) >= tl.abs(t_max), (s_max - shift) - t_max, s_max - (shift + t_max))
    gap = (delta - shift) + (delta_err - shift_err)
    is_inf = (zs == float("-inf")) | (zt == float("-inf"))
    return tl.where(is_inf, tl.where(zs == zt, 0.0, zs - zt), gap)


@triton.jit
def _log_mixture_ratio(log_ratio, log_w, log_w_other):
    # log(a / m) for m = w * b + (1 - w) * a, from log_ratio = log(a / b): -log1p(w * expm1(-log_ratio)) near 0,
    # else -logaddexp(log(1 - w), log(w) - log_ratio)
    near = -log1p(tl.exp(log_w) * expm1(tl.minimum(tl.maximum(-log_ratio, -0.5), 0.5)))
    b = log_w - log_ratio
    top = tl.maximum(log_w_other, b)
    far = -top - tl.log(tl.exp(log_w_other - top) + tl.exp(b - top))
    return tl.where(tl.abs(log_ratio) <= 0.5, near, far)


@triton.jit
def _jsd_kernel(
    s_ptr,  # student logits, overwritten with the gradient
    t_ptr,  # teacher logits
    s_stride,
    t_stride,
    loss_ptr,
    label_ptr,
    n_non_ignore,
    n_cols,
    log_beta,
    log1m_beta,
    ignore_index: tl.constexpr,
    MODE: tl.constexpr,  # 0: forward KL(p || q), 1: reverse KL(q || p), 2: generalized JSD
    HAS_LABEL: tl.constexpr,
    COMPUTE_GRADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # p = softmax(teacher), q = softmax(student). Everything is computed from the logit gap log(q / p) instead of
    # from rounded probabilities (arXiv 2610.31642, Eq. 9), so gradients stay accurate as the student approaches the
    # teacher and are exactly 0 when they match.
    row = tl.program_id(0).to(tl.int64)
    s_ptr += row * s_stride
    t_ptr += row * t_stride

    if HAS_LABEL:
        if tl.load(label_ptr + row) == ignore_index:
            if COMPUTE_GRADS:
                for start in range(0, n_cols, BLOCK_SIZE):
                    offsets = start + tl.arange(0, BLOCK_SIZE)
                    tl.store(s_ptr + offsets, 0.0, mask=offsets < n_cols)
            if loss_ptr is not None:
                tl.store(loss_ptr + row, 0.0)
            return

    s_m = float("-inf")
    s_n = 0.0
    s_o = 0.0
    t_m = float("-inf")
    t_n = 0.0
    t_o = 0.0
    t_at_s_max = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets, mask, zs, zt = _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE)
        block_argmax = tl.argmax(zs, axis=0)
        block_t = tl.sum(tl.where(tl.arange(0, BLOCK_SIZE) == block_argmax, zt, 0.0), axis=0)
        t_at_s_max = tl.where(tl.max(zs, axis=0) > s_m, block_t, t_at_s_max)
        s_m, s_n, s_o = _online_max_count_others(s_m, s_n, s_o, zs, mask)
        t_m, t_n, t_o = _online_max_count_others(t_m, t_n, t_o, zt, mask)
    s_log_z = tl.where(s_n == 1.0, log1p(s_o), tl.log(s_n + s_o))
    t_log_z = tl.where(t_n == 1.0, log1p(t_o), tl.log(t_n + t_o))

    mean_gap = 0.0
    gap_max = float("-inf")
    gap_min = float("inf")
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets, mask, zs, zt = _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE)
        p = tl.exp((zt - t_m) - t_log_z)
        gap = _logit_gap(zs, zt, s_m, t_m)
        has_p = mask & (p > 0.0)
        mean_gap += tl.sum(tl.where(has_p, p * gap, 0.0), axis=0)
        gap_max = tl.maximum(gap_max, tl.max(tl.where(has_p, gap, float("-inf")), axis=0))
        gap_min = tl.minimum(gap_min, tl.min(tl.where(has_p, gap, float("inf")), axis=0))

    # log(q / p) = gap - log_z_ratio. Near the teacher, log_z_ratio = mean_gap + log1p(sum p expm1(gap - mean_gap))
    # keeps its small part; elsewhere the two normalizers are far enough apart to subtract.
    if (gap_max - mean_gap <= 0.5) & (mean_gap - gap_min <= 0.5):
        excess = 0.0
        for start in range(0, n_cols, BLOCK_SIZE):
            offsets, mask, zs, zt = _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE)
            p = tl.exp((zt - t_m) - t_log_z)
            d = tl.minimum(_logit_gap(zs, zt, s_m, t_m) - mean_gap, 0.5)
            excess += tl.sum(tl.where(mask & (p > 0.0), p * expm1(d), 0.0), axis=0)
        loss = log1p(excess)
        log_z_ratio = mean_gap + loss
    else:
        log_z_ratio = s_log_z - t_log_z
        loss = log_z_ratio - mean_gap

    # Reverse KL and JSD: the gradient is w * q * (h - E_q[h]) for h = log(q / p) or log(q / m). Shifting h by its
    # value at the student's argmax keeps E_q[h] from cancelling at a dominant token (as in unslothai/unsloth-zoo#2079).
    anchor = _logit_gap(s_m, t_at_s_max, s_m, t_m) - log_z_ratio
    if MODE == 2:
        anchor = _log_mixture_ratio(anchor, log_beta, log1m_beta)
    centered_mean = 0.0
    if MODE != 0:
        loss = 0.0
        for start in range(0, n_cols, BLOCK_SIZE):
            offsets, mask, zs, zt = _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE)
            q = tl.exp((zs - s_m) - s_log_z)
            log_q_p = _logit_gap(zs, zt, s_m, t_m) - log_z_ratio
            has_q = mask & (q > 0.0)
            if MODE == 1:
                h = log_q_p
                loss += tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
            else:
                p = tl.exp((zt - t_m) - t_log_z)
                h = _log_mixture_ratio(log_q_p, log_beta, log1m_beta)
                log_p_m = _log_mixture_ratio(-log_q_p, log1m_beta, log_beta)
                loss += tl.exp(log1m_beta) * tl.sum(tl.where(has_q, q * h, 0.0), axis=0)
                loss += tl.exp(log_beta) * tl.sum(tl.where(mask & (p > 0.0), p * log_p_m, 0.0), axis=0)
            centered_mean += tl.sum(tl.where(has_q, q * (h - anchor), 0.0), axis=0)
    scale = 1.0 / n_non_ignore
    if loss_ptr is not None:
        tl.store(loss_ptr + row, loss * scale)
    if not COMPUTE_GRADS:
        return

    u_sum = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        offsets, mask, zs, zt = _load_logits(s_ptr, t_ptr, start, n_cols, BLOCK_SIZE)
        q = tl.exp((zs - s_m) - s_log_z)
        log_q_p = _logit_gap(zs, zt, s_m, t_m) - log_z_ratio
        if MODE == 0:
            # u = q - p as in the paper's soft_target_cross_entropy (Eq. 9): p * expm1(log(q / p)), and plain q - p
            # where |log(q / p)| >= 1 so p rounding to 0 can't give 0 * inf. Written in place, projected below.
            p = tl.exp((zt - t_m) - t_log_z)
            grad = tl.where(tl.abs(log_q_p) < 1.0, p * expm1(log_q_p), q - p)
            u_sum += tl.sum(tl.where(mask, grad, 0.0), axis=0)
        else:
            h = log_q_p if MODE == 1 else _log_mixture_ratio(log_q_p, log_beta, log1m_beta)
            weight = 1.0 if MODE == 1 else tl.exp(log1m_beta)
            grad = tl.where(mask & (q > 0.0), weight * q * ((h - anchor) - centered_mean), 0.0) * scale
        tl.store(s_ptr + offsets, grad, mask=mask)

    if MODE == 0:
        # g = u - q * sum(u), so the gradient sums to 0; q = u + p
        for start in range(0, n_cols, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_cols
            u = tl.load(s_ptr + offsets, mask=mask, other=0.0)
            zt = tl.load(t_ptr + offsets, mask=mask, other=float("-inf"))
            p = tl.exp((zt - t_m) - t_log_z)
            tl.store(s_ptr + offsets, (u - (u + p) * u_sum) * scale, mask=mask)


def _count_valid_tokens(num_tokens, labels, ignore_index):
    return (labels != ignore_index).sum().item() if labels is not None else num_tokens


def fused_linear_jsd_forward(
    student_input,
    student_weight,
    teacher_input,
    teacher_weight,
    shift_labels,
    jsd_beta,
    ignore_index,
    has_label,
    temperature,
    accum_dtype=None,
    *,
    compute_gradients=True,
    grad_output=None,
    weight_requires_grad=None,
    n_non_ignore=None,
):
    device = student_input.device
    dtype = student_input.dtype

    # inputs have shape: BT x H
    # materialized activations will have shape: BT x V
    # the transient memory increase over BT x H is num_chunks x BT x H (each
    # chunk materializes a chunk_size x V activation for one iteration).
    # Chunking on BT bounds that increase; the chunk count is sized below by
    # the constant-widened budget (see _CHUNK_MEM_CONST_B200/_B300).
    # for ex: BT = 4096*4, V = 32000, H = 4096 ==> inc_factor = ceil(32000/(8*4096)) = 1,
    #   chunk_size = BT (single pass; the constant-1 budget forces 8 chunks of 2048).
    BT, H = student_input.shape
    V = student_weight.shape[0]

    # num_chunks = ceil(V / (chunk_mem_const * H)): the loop above says memory
    # increases by (num_chunks x BT x H); sizing the chunk count by the
    # constant-widened budget keeps that increase <= chunk_mem_const x BT x H.
    # Only Blackwell widens the budget (measured there): sm_103+ uses the B300
    # constant, sm_100 the B200 constant; every pre-Blackwell device (Hopper,
    # Ampere, CPU/no-CUDA where _max_capability()==0) keeps the original tight
    # budget (constant 1 == ceil(V / H)), so non-Blackwell memory is unchanged.
    # Size the chunk budget by the plane of the GPU that actually holds the
    # fused-linear input, NOT the process-current device — otherwise a cuda:1
    # (B200) input could be sized by a cuda:0 (B300) plane and get ~2x the
    # intended transient-memory budget in a heterogeneous process.
    _cc = _max_capability(student_input.device)
    chunk_mem_const = _CHUNK_MEM_CONST_B300 if _cc > 100 else (_CHUNK_MEM_CONST_B200 if _cc == 100 else 1)
    inc_factor = triton.cdiv(V, chunk_mem_const * H)
    chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))  # ceil(BT / inc_factor)
    chunk_size = min(chunk_size, BT)
    num_chunks = triton.cdiv(BT, chunk_size)  # (BT + chunk_size - 1) // chunk_size

    if weight_requires_grad is None:
        weight_requires_grad = student_weight.requires_grad
    grad_weight = None
    if compute_gradients and weight_requires_grad:
        grad_weight = torch.zeros_like(student_weight, dtype=accum_dtype, device=device)
    grad_input = torch.zeros_like(student_input) if compute_gradients else None
    # Optimization #1: scalar loss accumulator instead of a full (BT, V) fp32
    # buffer. At BT=4096 V=128256 that buffer is 2.1 GB; allocate a
    # (chunk_size, V) fp32 buffer per iteration and fold each chunk's sum into
    # a scalar. Matches the memory pattern in TileGym's reference.
    total_loss = torch.zeros((), dtype=torch.float32, device=device) if grad_output is None else None

    if n_non_ignore is None:
        n_non_ignore = _count_valid_tokens(BT, shift_labels if has_label else None, ignore_index)

    mode = 0 if jsd_beta == 0.0 else 1 if jsd_beta == 1.0 else 2
    log_beta = math.log(jsd_beta) if mode == 2 else 0.0
    log1m_beta = math.log1p(-jsd_beta) if mode == 2 else 0.0

    for chunk_id in range(num_chunks):
        start_idx = chunk_id * chunk_size
        end_idx = min((chunk_id + 1) * chunk_size, BT)

        # chunk both inputs, shape: chunk_size x H
        student_input_chunk = student_input[start_idx:end_idx]
        teacher_input_chunk = teacher_input[start_idx:end_idx]

        # shape: chunk_size x V
        # Everything from the logits to the final JSD loss runs in FP32. The float32 output is
        # requested from the projection GEMM itself rather than cast afterwards -- a cast after a
        # low-precision matmul cannot recover bits the matmul already threw away.
        student_logits_chunk = _project_to_float32(student_input_chunk, student_weight)
        teacher_logits_chunk = _project_to_float32(teacher_input_chunk, teacher_weight)

        # apply temperature
        student_logits_chunk = student_logits_chunk / temperature
        teacher_logits_chunk = teacher_logits_chunk / temperature
        n_rows = end_idx - start_idx
        loss_chunk = torch.empty(n_rows, dtype=torch.float32, device=device) if total_loss is not None else None
        _jsd_kernel[(n_rows,)](
            student_logits_chunk,
            teacher_logits_chunk,
            student_logits_chunk.stride(0),
            teacher_logits_chunk.stride(0),
            loss_chunk,
            shift_labels[start_idx:end_idx] if has_label else None,
            n_non_ignore,
            V,
            log_beta,
            log1m_beta,
            ignore_index=ignore_index,
            MODE=mode,
            HAS_LABEL=has_label,
            COMPUTE_GRADS=compute_gradients,
            BLOCK_SIZE=min(_JSD_BLOCK_SIZE, triton.next_power_of_2(V)),
            num_warps=16 if not is_hip() else 8,
        )
        if loss_chunk is not None:
            total_loss = total_loss + loss_chunk.sum()
        if not compute_gradients:
            continue

        student_logits_chunk = student_logits_chunk / temperature
        if grad_output is not None:
            student_logits_chunk.mul_(grad_output)
        # now we traverse back to grad w.r.t. input to `lm_head` and grad
        # w.r.t. `lm_head` which should be computed in original dtype
        student_logits_chunk = student_logits_chunk.to(dtype)
        grad_input[start_idx:end_idx] = student_logits_chunk @ student_weight

        if grad_weight is not None:
            if accum_dtype is None:
                # Optimization #2: addmm_ fuses the matmul + accumulate into a
                # single cuBLAS call (vs separate ``matmul`` + ``add_``). Only
                # safe when dtypes match — fall back to the two-op path otherwise.
                if grad_weight.dtype == student_logits_chunk.dtype == student_input_chunk.dtype:
                    grad_weight.addmm_(student_logits_chunk.t(), student_input_chunk)
                else:
                    grad_weight.add_(student_logits_chunk.t() @ student_input_chunk)
            else:
                grad_logits_t = student_logits_chunk.t()
                if (
                    _MM_SUPPORTS_OUT_DTYPE
                    and grad_weight.device.type == "cuda"
                    and torch.cuda.get_device_capability(grad_weight.device)[0] >= 8
                    and grad_weight.dtype == torch.float32
                    and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                ):
                    input_chunk = student_input_chunk
                    if input_chunk.dtype != grad_logits_t.dtype:
                        input_chunk = input_chunk.to(grad_logits_t.dtype)
                    torch.addmm(
                        grad_weight,
                        grad_logits_t,
                        input_chunk,
                        out_dtype=torch.float32,
                        out=grad_weight,
                    )
                else:
                    grad_weight.add_(torch.mm(grad_logits_t, student_input_chunk).float())

    grad_weight = (
        grad_weight.to(student_weight.dtype) if grad_weight is not None and accum_dtype is not None else grad_weight
    )
    return total_loss, grad_input, grad_weight


def fused_linear_jsd_backward(grad_output, grad_input, grad_weight):
    # Skip the elementwise scale when JSD is the final loss and its upstream
    # gradient is exactly 1.0.
    if torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
        return grad_input, grad_weight

    BT, H = grad_input.shape
    n_rows = BT
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(H))

    element_mul_kernel[(n_rows,)](
        grad_input,
        grad_input.stride(-2),
        grad_output,
        H,
        BLOCK_SIZE=BLOCK_SIZE,
        X_col_stride=grad_input.stride(-1),
        num_warps=32 if not is_hip() else 16,
    )

    if grad_weight is not None:
        V, H = grad_weight.shape
        n_rows = V
        element_mul_kernel[(n_rows,)](
            grad_weight,
            grad_weight.stride(-2),
            grad_output,
            H,
            BLOCK_SIZE=BLOCK_SIZE,
            X_col_stride=grad_weight.stride(-1),
            num_warps=32 if not is_hip() else 16,
        )

    return grad_input, grad_weight


class LigerFusedLinearJSDFunction(torch.autograd.Function):
    """
    Fusing the last linear layer with generalized JSD

    Handle the forward and backward pass of the final linear layer via JSD by avoiding
    the materialization of the large logits tensor. Gradients are usually computed in forward.
    FP16 paths recompute logits in backward to apply the upstream scale before rounding gradients.
    """

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        student_input: torch.Tensor,
        student_weight: torch.Tensor,
        teacher_input: torch.Tensor,
        teacher_weight: torch.Tensor,
        shift_labels: Optional[torch.Tensor] = None,
        jsd_beta: float = 0.5,
        ignore_index: int = -100,
        temperature: float = 1.0,
        accum_dtype: Optional[torch.dtype] = None,
        jsd_impl=None,
        jsd_mode=None,
    ):
        """
        Args:

            student_input (torch.tensor): input of the last projection layer in student model, with shape (B*T, H), where B is batch size, T is sequence length, H is hidden dimension.
            student_weight (torch.tensor): the last projection layer in student model, with shape (V, H), where V is vocab size
            teacher_input (torch.tensor): input of the last projection layer in teacher model, with shape (B*T, H), where B is batch size, T is sequence length, H is hidden dimension.
            teacher_weight (torch.tensor): the last projection layer in teacher model, with shape (V, H), where V is vocab size
            shift_labels (Optional[torch.LongTensor]): indicator of next predicted vocab with shape (BT) where each value is in [0, V-1].
            jsd_beta (float): coefficient beta of generalized JSD in the interval [0, 1]. It implements forward/reverse KL when beta equals 0 and 1 respectively. Default: `0.5`
            ignore_index (int): the index to ignore. Default: -100
            temperature (float): temperature in softmax function to control the output probability distribution. Default: `1.0`
            jsd_impl, jsd_mode: ignored, kept for backward compatibility.

        Returns:
            loss (torch.Tensor): generalized JSD
        """
        has_label = False
        if shift_labels is not None:
            assert shift_labels.shape == (teacher_input.shape[0],), (
                f"the shape of shift_labels must be (BT,). Got: {shift_labels.shape}"
            )
            shift_labels = shift_labels.contiguous()
            has_label = True

        ctx.defer_grads = False
        if student_input.is_cuda and not is_hip():
            autocast_dtype = None
            if torch.is_autocast_enabled():
                autocast_dtype = (
                    torch.get_autocast_dtype("cuda")
                    if _TORCH_VERSION >= Version("2.4.0")
                    else torch.get_autocast_gpu_dtype()
                )
            # FP16 logits gradients can underflow before GradScaler's scale reaches backward.
            ctx.defer_grads = (
                (autocast_dtype == torch.float16 and student_input.dtype != torch.float64)
                or student_input.dtype == torch.float16
                or (ctx.needs_input_grad[1] and student_weight.dtype == torch.float16)
            )
        n_non_ignore = _count_valid_tokens(student_input.shape[0], shift_labels, ignore_index)
        loss, grad_input, grad_weight = fused_linear_jsd_forward(
            student_input,
            student_weight,
            teacher_input,
            teacher_weight,
            shift_labels,
            jsd_beta,
            ignore_index,
            has_label,
            temperature,
            accum_dtype,
            compute_gradients=not ctx.defer_grads,
            n_non_ignore=n_non_ignore,
        )
        if ctx.defer_grads:
            if not torch.is_inference_mode_enabled():
                ctx.jsd_args = (jsd_beta, ignore_index, has_label, temperature, accum_dtype)
                ctx.n_non_ignore = n_non_ignore
                # Teacher outputs can come from inference_mode and cannot be saved as-is.
                ctx.save_for_backward(
                    *(
                        tensor.clone() if tensor is not None and tensor.is_inference() else tensor
                        for tensor in (student_input, student_weight, teacher_input, teacher_weight, shift_labels)
                    )
                )
        else:
            ctx.save_for_backward(grad_input.detach(), grad_weight.detach() if grad_weight is not None else None)
        return loss

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output):
        if ctx.defer_grads:
            with torch.no_grad():
                _, grad_input, grad_weight = fused_linear_jsd_forward(
                    *ctx.saved_tensors,
                    *ctx.jsd_args,
                    grad_output=grad_output,
                    weight_requires_grad=ctx.needs_input_grad[1],
                    n_non_ignore=ctx.n_non_ignore,
                )
        else:
            grad_input, grad_weight = fused_linear_jsd_backward(grad_output, *ctx.saved_tensors)
        return (grad_input, grad_weight, None, None, None, None, None, None, None, None, None)
