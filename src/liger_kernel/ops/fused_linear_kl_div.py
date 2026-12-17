import math

from typing import Literal
from typing import Optional

import torch
import triton
import triton.language as tl

from packaging.version import Version

from liger_kernel.backends import dispatch
from liger_kernel.ops.utils import amp_custom_bwd
from liger_kernel.ops.utils import amp_custom_fwd
from liger_kernel.ops.utils import element_mul_kernel
from liger_kernel.ops.utils import expm1
from liger_kernel.ops.utils import is_hip
from liger_kernel.ops.utils import log1p
from liger_kernel.utils import infer_device

MAX_FUSED_SIZE = 4096 if infer_device() == "xpu" else 65536 // 2
# Memory-budget constant for the token-chunk geometry below. The historical
# formula (inc_factor = cdiv(V, H), i.e. budget C=1) sizes chunks to a memory
# FLOOR of ~BT x H transient logits, which at LLM vocab shapes forces many tiny
# chunks and a launch-bound wall. Fused KL retains its independently tuned
# C=16 policy; fused linear cross entropy defaults to the C=1 floor.
_CHUNK_MEM_CONST = 16
_TORCH_VERSION = Version(torch.__version__.split("+")[0])
_ADDMM_SUPPORTS_OUT_DTYPE = _TORCH_VERSION >= Version("2.8.0")

REDUCTION_LITERAL = Literal["batchmean", "mean", "sum"]


def get_num_warps(BLOCK_SIZE):
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32 if not is_hip() else 16
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8

    return num_warps


@triton.jit
def _exp_excess(d):
    # e^-d - 1 + d without cancellation, for |d| <= 0.5
    return d * d * (0.5 + d * (-1 / 6 + d * (1 / 24 + d * (-1 / 120 + d * (1 / 720 + d * (-1 / 5040 + d / 40320))))))


@triton.jit
def _kl_div_kernel(
    X_ptr,  # [BT, V] student logits (x @ W^T), overwritten in place with dL/dlogits
    X_stride,
    Q_ptr,  # [BT, V] target probabilities
    Q_stride,
    loss_ptr,  # [BT], per-row loss (already scaled by reduction)
    loss_stride,
    label_ptr,
    ignore_index: tl.constexpr,
    n_cols,
    temperature,
    eps,
    scale,  # pre-computed reduction scale fused into the loss
    grad_scale,  # scale fused into the gradients: the reduction scale, times a power of two for fp16 gradients
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    X_ptr += pid * X_stride
    Q_ptr += pid * Q_stride
    loss_ptr += pid * loss_stride
    label_ptr += pid

    if HAS_LABEL:
        label = tl.load(label_ptr)
        if label == ignore_index:
            for i in range(0, n_cols, BLOCK_SIZE):
                offsets = i + tl.arange(0, BLOCK_SIZE)
                tl.store(X_ptr + offsets, 0.0, mask=offsets < n_cols)
            return

    # Everything below runs on fp32 values upcast from X on load (registers),
    # so HBM only ever sees the native-precision logits buffer. Y, the student
    # log-probabilities, is never materialized: Y = x / T - logsumexp(x / T).
    # Pass 1: row max of x / T (masked lanes forced to -inf, sign-of-T safe).
    m = float("-inf")
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x / temperature, float("-inf"))
        m = tl.maximum(m, tl.max(x, axis=0))

    # Pass 2: softmax denominator and target mass. The max entries (x == m, exp(x - m) == 1) are summed apart, so
    # log(s) keeps the others' mass when it is far below 1 (arXiv 2610.31642, Eq. 5) and for the argmax correction.
    a2 = 0.0
    a2_64 = tl.zeros((), dtype=tl.float64)
    n_max = 0.0
    a2_others = 0.0
    s_others = 0.0
    q_gap = 0.0
    off_support = 0.0
    clamped = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x / temperature, float("-inf"))
        q = tl.load(Q_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        is_max = x == m
        a2 += tl.sum(q, axis=0)
        n_max += tl.sum(is_max.to(tl.float32), axis=0)
        s_others += tl.sum(tl.where(is_max, 0.0, tl.exp(x - m)), axis=0)
        a2_others += tl.sum(tl.where(is_max, 0.0, q), axis=0)
        a2_64 += tl.sum(q.to(tl.float64), axis=0)
        q_gap += tl.sum(tl.where(q > 0.0, q * (tl.log(q) - (x - m)), 0.0), axis=0)
        off_support += tl.sum(tl.where(mask & (q == 0.0), tl.exp(x - m), 0.0), axis=0)
        clamped += tl.sum(tl.where((q > 0.0) & (q < eps), q * (tl.log(eps) - tl.log(q)), 0.0), axis=0)

    s = s_others + n_max
    log_s = tl.where(n_max == 1.0, log1p(s_others), tl.log(s))
    mean_gap = q_gap / a2

    # At a dominant argmax, q - softmax * a2 cancels to 0 once softmax rounds to 1 (arXiv 2610.31642). The gradient
    # sums to 0, so take it as minus the sum over the other entries, which don't cancel. Below softmax 1/2 (s >= 2,
    # which includes ties) nothing collapses and this would only pull the others' rounding error into the argmax.
    d_argmax = grad_scale * (a2_others - a2 * s_others / s) / temperature
    loss = 0.0
    gap_excess = 0.0
    centered = 0.0
    max_gap = 0.0

    # Pass 3: KL(Q || P) = sum(Q * (log(max(Q, eps)) - log P)) from the centered log P, so a common offset of the logits
    # never enters as two large terms that cancel; 0 * log 0 is 0 through the eps clamp. Gradient w.r.t. the logits,
    # stored in place over X. Backprop
    # through log-softmax with g = dL/dY = -Q * scale:
    #   dL/dlogits = (g - softmax(x/T) * sum(g)) / T = -scale * (Q - softmax * a2) / T
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        x = tl.where(mask, x / temperature, float("-inf"))
        q = tl.load(Q_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        loss += tl.sum(tl.where(mask, q * (tl.log(tl.maximum(q, eps)) - ((x - m) - log_s)), 0.0), axis=0)
        gap = tl.where(q > 0.0, (tl.log(q) - (x - m)) - mean_gap, 0.0)
        max_gap = tl.maximum(max_gap, tl.max(tl.abs(gap), axis=0))
        gap = tl.minimum(tl.maximum(gap, -0.5), 0.5)
        gap_excess += tl.sum(tl.where(q > 0.0, q * _exp_excess(gap), 0.0), axis=0)
        centered += tl.sum(tl.where(q > 0.0, q * expm1(-gap), 0.0), axis=0)
        softmax = tl.exp(x - m) / s
        d = -grad_scale * (q - softmax * a2) / temperature
        d = tl.where((x == m) & (s < 2.0), d_argmax, d)
        tl.store(X_ptr + offsets, d, mask=mask)

    # Near the target, the sum above is a small KL left over from O(1) terms. There, with gap = log Q - log P centered
    # under Q, KL = a2 log a2 + sum Q (e^-gap - 1 + gap) + a2 (log1p(B) - B) + a2 log1p(R) for B = sum Q expm1(-gap) / a2
    # and R the student mass off Q's support, all of which keep the small part (arXiv 2610.31642, Eq. 9). `clamped` adds
    # back the eps clamp of log Q.
    if max_gap <= 0.5:
        b = centered / a2
        log_a2 = log1p((a2_64 - 1.0).to(tl.float32))
        r = off_support * tl.exp(mean_gap) / (a2 * (1.0 + b))
        loss = a2 * log_a2 + gap_excess + a2 * (log1p(b) - b) + a2 * log1p(r) + clamped
    tl.store(loss_ptr, loss * scale)


def fused_linear_kl_div_forward(
    student_input,
    student_weight,
    target,
    shift_labels,
    reduction,
    ignore_index,
    has_label,
    temperature,
    eps,
    accum_dtype=None,
    fp16_grads=False,
):
    """Chunked loss and input/weight gradients.

    With ``fp16_grads`` (the logits gradient would be stored in fp16), the logits
    gradient is multiplied by a power of two ``grad_factor`` before it is stored, so
    that entries of order 1/(BT * V) do not flush to zero, and both gradients are
    produced in fp32 and returned still multiplied by ``grad_factor``, which is
    returned as a fourth value. The caller applies ``grad_output / grad_factor``
    (e.g. the GradScaler scale) in backward.
    """
    device = student_input.device

    # inputs have shape: BT x H
    # the only chunk-sized transient is the native-precision logits/grad buffer of
    # shape chunk_size x V (the FP32 math happens in-kernel on upcast values in
    # registers); partitioning the number of tokens BT into chunks keeps it within
    # the transient budget of _CHUNK_MEM_CONST x BT x H (see fused_linear_cross_entropy.py):
    # inc_factor = (V + _CHUNK_MEM_CONST*H - 1) // (_CHUNK_MEM_CONST*H), chunk_size = (BT + inc_factor - 1) // inc_factor
    BT, H = student_input.shape
    V = student_weight.shape[0]

    inc_factor = triton.cdiv(V, _CHUNK_MEM_CONST * H)
    chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
    chunk_size = min(chunk_size, BT)  # a single chunk covers BT when the budget allows; never exceed BT
    num_chunks = triton.cdiv(BT, chunk_size)  # (BT + chunk_size - 1) // chunk_size

    if fp16_grads:
        accum_dtype = torch.float32
    if accum_dtype is None:
        grad_weight = torch.zeros_like(student_weight, device=device) if student_weight.requires_grad else None
    else:
        grad_weight = (
            torch.zeros_like(student_weight, dtype=accum_dtype, device=device) if student_weight.requires_grad else None
        )
    grad_input = torch.zeros_like(student_input, dtype=torch.float32 if fp16_grads else None)
    # we use fp32 for the per-row loss accumulator
    loss_1d = torch.zeros((BT,), dtype=torch.float32, device=device)

    if has_label:
        n_non_ignore = (shift_labels != ignore_index).sum().item()
    else:
        n_non_ignore = BT

    # Pre-compute reduction scale (fused into the kernel; matches torch.nn.KLDivLoss semantics)
    if n_non_ignore == 0:
        scale = 0.0
    elif reduction == "batchmean":
        scale = 1.0 / n_non_ignore
    elif reduction == "mean":
        scale = 1.0 / (n_non_ignore * V)
    else:  # "sum"
        scale = 1.0

    # |dL/dlogits| <= 2 * scale / T for normalized targets, and a typical entry is about scale / (T * V). Storing it
    # in fp16 as is flushes it to zero (issue #1697). Scaled by a power of two to about 2**8 * scale / T, it stays
    # in fp16's normal range without overflowing; the power of two is divided out exactly in backward.
    grad_factor = 1.0
    if fp16_grads and scale > 0.0:
        grad_factor = 2.0 ** round(math.log2(2.0**8 * abs(temperature) / scale))
    # fp16 gradient GEMMs write fp32 outputs, so the scaled sums cannot overflow fp16.
    fp32_out_gemm = (
        fp16_grads
        and _ADDMM_SUPPORTS_OUT_DTYPE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
    )

    for chunk_id in range(num_chunks):
        start_idx = chunk_id * chunk_size
        end_idx = min((chunk_id + 1) * chunk_size, BT)

        # chunk the inputs, shape: chunk_size x H / chunk_size x V
        input_chunk = student_input[start_idx:end_idx]
        target_chunk = target[start_idx:end_idx]

        # shape: chunk_size x V. The GEMM output keeps its native precision in
        # HBM; the FP32 upcast, temperature scaling, log-softmax and the
        # log-softmax backward all happen inside the kl_loss_and_grad primitive
        # in registers, so this is the only chunk-sized transient and the
        # primitive overwrites it in place with the gradient w.r.t. the logits.
        logits_chunk = input_chunk @ student_weight.t()

        # Dispatch the per-chunk loss + dL/dlogits so new KL backends are picked
        # up automatically. The Triton primitive writes dx in place into
        # logits_chunk; other impls may return a fresh tensor, so rebind either
        # way.
        chunk_labels = shift_labels[start_idx:end_idx] if has_label else None
        loss_rows, logits_chunk = dispatch(
            "kl_loss_and_grad",
            logits_chunk,
            target_chunk,
            chunk_labels,
            ignore_index,
            temperature,
            eps,
            scale,
            grad_scale=scale * grad_factor,
        )
        loss_1d[start_idx:end_idx] = loss_rows

        # logits_chunk now holds dL/dlogits, shape: chunk_size x V
        if not fp16_grads:
            grad_input[start_idx:end_idx] = logits_chunk @ student_weight
        elif fp32_out_gemm:
            torch.addmm(
                grad_input[start_idx:end_idx],
                logits_chunk,
                student_weight.to(logits_chunk.dtype),
                out_dtype=torch.float32,
                out=grad_input[start_idx:end_idx],
            )
        else:
            grad_input[start_idx:end_idx] = logits_chunk.float() @ student_weight.float()

        if grad_weight is not None:
            grad_logits_t = logits_chunk.t()
            if (
                _ADDMM_SUPPORTS_OUT_DTYPE
                and grad_weight.device.type == "cuda"
                and torch.cuda.get_device_capability(grad_weight.device)[0] >= 8
                and grad_weight.dtype == torch.float32
                and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
            ):
                # FP32 accumulator (accum_dtype=torch.float32). Unlike torch.mm,
                # torch.addmm's out_dtype path does not participate in autocast operand
                # casting, so the accumulator can stay fp32 while grad_logits is the
                # autocast dtype. addmm requires mat1 and mat2 to share a dtype, so align
                # input_chunk before accumulating.
                chunk_input = input_chunk
                if chunk_input.dtype != grad_logits_t.dtype:
                    chunk_input = chunk_input.to(grad_logits_t.dtype)
                torch.addmm(
                    grad_weight,
                    grad_logits_t,
                    chunk_input,
                    out_dtype=torch.float32,
                    out=grad_weight,
                )
            elif (
                grad_weight.device.type == "cuda"
                and torch.cuda.get_device_capability(grad_weight.device)[0] >= 8
                and grad_logits_t.dtype in (torch.float16, torch.bfloat16)
                and grad_weight.dtype == grad_logits_t.dtype
            ):
                # Low-precision accumulator (accum_dtype=None with bf16/fp16 params) whose
                # dtype already matches grad_logits. Accumulate straight into grad_weight
                # with addmm(out=grad_weight), mirroring the fused_linear_cross_entropy
                # accumulation; avoids the legacy path's parameter-sized low-precision
                # temporary + cast per chunk.
                chunk_input = input_chunk
                if chunk_input.dtype != grad_logits_t.dtype:
                    chunk_input = chunk_input.to(grad_logits_t.dtype)
                torch.addmm(
                    grad_weight,
                    grad_logits_t,
                    chunk_input,
                    out=grad_weight,
                )
            else:
                # Legacy fallback: unsupported torch/device (no out_dtype), fp64
                # accumulators, or a dtype mismatch (e.g. fp32 grad_logits promoted under
                # AMP). Correct but allocates a parameter-sized fp32 temporary before
                # summing into grad_weight.
                if fp16_grads:
                    grad_weight.add_(torch.mm(grad_logits_t.float(), input_chunk.float()))
                else:
                    grad_weight.add_(torch.mm(grad_logits_t, input_chunk).float())

        del logits_chunk  # free the chunk transient before the next chunk's GEMM

    loss = loss_1d.sum()
    if fp16_grads:
        return loss, grad_input, grad_weight, grad_factor
    grad_weight = (
        grad_weight.to(student_weight.dtype) if grad_weight is not None and accum_dtype is not None else grad_weight
    )
    return loss, grad_input, grad_weight


def _forms_fp16_gradients(student_input, student_weight):
    """Whether the logits gradient would be stored in fp16."""
    if torch.float16 in (student_input.dtype, student_weight.dtype):
        return True
    if student_input.dtype == torch.float64:
        return False
    if _TORCH_VERSION >= Version("2.4.0"):
        device_type = student_input.device.type
        return torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.float16
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16


def fused_linear_kl_div_backward(grad_output, grad_input, grad_weight):
    # If KL is the last layer, grad_output is 1.0. Skip the mul to save time
    if torch.ne(grad_output, torch.tensor(1.0, device=grad_output.device)):
        # We use a Triton kernel instead of a PyTorch operation because modifying inputs in-place
        # for gradient storage and backward multiple times causes anomalies with PyTorch but not with Triton.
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

        # handle grad_weight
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


class LigerFusedLinearKLDivFunction(torch.autograd.Function):
    """
    Fusing the last linear layer with KL divergence against an explicit target distribution.

    Handle the forward and backward pass of the final linear layer via KL by avoiding
    the materialization of the large logits tensor. Since the KL loss is the last layer, we can
    compute the gradient at the forward pass. When the logits gradient would be stored in fp16, it is
    scaled by a power of two first and the gradients are kept in fp32 until backward has applied
    grad_output (e.g. the GradScaler scale), so that they do not underflow to zero.

    The Triton kernel consumes the native-precision GEMM output directly: the FP32
    upcast, temperature scaling, log-softmax, the KL loss and the log-softmax
    backward all happen inside the kernel on values in registers, and the logits
    buffer is overwritten in place with the gradient w.r.t. the logits.
    """

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        student_input: torch.Tensor,
        student_weight: torch.Tensor,
        target: torch.Tensor,
        shift_labels: Optional[torch.LongTensor] = None,
        reduction: REDUCTION_LITERAL = "batchmean",
        ignore_index: int = -100,
        temperature: float = 1.0,
        eps: float = 1e-10,
        accum_dtype: Optional[torch.dtype] = None,
    ):
        """
        Args:

            student_input (torch.tensor): input of the last projection layer in the student model, with shape (BT, H), where B is batch size, T is sequence length, H is hidden dimension.
            student_weight (torch.tensor): the last projection layer in the student model, with shape (V, H), where V is vocab size.
            target (torch.tensor): target distribution with shape (BT, V), expected to be probabilities. Computes KL(target || softmax(student_input @ student_weight^T / temperature)).
            shift_labels (Optional[torch.LongTensor]): indicator of next predicted vocab with shape (BT,). Rows whose label equals ignore_index are excluded from the loss and receive zero gradients. Default: `None`
            reduction (REDUCTION_LITERAL, optional): reduction to be applied over the per-row KL losses: `"batchmean"`, `"mean"` or `"sum"` (same semantics as torch.nn.KLDivLoss). `"none"` is not supported because the gradient-in-forward scheme requires a scalar loss; use :class:`liger_kernel.transformers.kl_div.LigerKLDIVLoss` for element-wise losses. Default: `"batchmean"`
            ignore_index (int, optional): the index to ignore. Default: `-100`
            temperature (float, optional): temperature applied to the student logits before softmax. Default: `1.0`
            eps (float, optional): small value clamping the target before log so entries with q = 0 contribute 0 (0 * log 0 = 0). Default: `1e-10`
            accum_dtype (torch.dtype, optional): dtype of the weight gradient accumulator. Accumulating in `torch.float32` avoids precision loss from the chunked bf16/fp16 GEMM accumulation, at the cost of an extra fp32 weight-sized buffer. Default: `None` (same dtype as `student_weight`)

        Returns:
            loss (torch.Tensor): KL divergence, scaled by the reduction
        """
        if reduction not in ("batchmean", "mean", "sum"):
            raise ValueError(
                f"reduction must be one of ('batchmean', 'mean', 'sum'), got {reduction!r}. "
                "reduction='none' is not supported by the fused kernel; "
                "use LigerKLDIVLoss for element-wise losses."
            )
        assert temperature != 0, "temperature cannot be 0."
        if not target.is_contiguous():
            target = target.contiguous()

        has_label = False
        if shift_labels is not None:
            assert shift_labels.shape == (student_input.shape[0],), (
                f"the shape of shift_labels must be (BT,). Got: {shift_labels.shape}"
            )
            shift_labels = shift_labels.contiguous()
            has_label = True

        fp16_grads = _forms_fp16_gradients(student_input, student_weight)
        loss, grad_input, grad_weight, *grad_factor = fused_linear_kl_div_forward(
            student_input,
            student_weight,
            target,
            shift_labels,
            reduction,
            ignore_index,
            has_label,
            temperature,
            eps,
            accum_dtype,
            fp16_grads=fp16_grads,
        )
        ctx.fp16_grads = fp16_grads
        ctx.grad_factor = grad_factor[0] if fp16_grads else 1.0
        ctx.input_dtype = student_input.dtype
        ctx.weight_dtype = student_weight.dtype
        # downcast to dtype and store for backward
        ctx.save_for_backward(
            grad_input.detach(),
            grad_weight.detach() if grad_weight is not None else None,
        )
        return loss

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output):
        (grad_input, grad_weight) = ctx.saved_tensors
        if ctx.fp16_grads:
            # The fp32 gradients still carry grad_factor; apply grad_output before rounding to the parameter dtype.
            grad_scale = grad_output.float() / ctx.grad_factor
            grad_input = (grad_input * grad_scale).to(ctx.input_dtype)
            grad_weight = (grad_weight * grad_scale).to(ctx.weight_dtype) if grad_weight is not None else None
        else:
            grad_input, grad_weight = fused_linear_kl_div_backward(grad_output, grad_input, grad_weight)
        return (grad_input, grad_weight, None, None, None, None, None, None, None)
