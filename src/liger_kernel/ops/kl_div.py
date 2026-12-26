from typing import Literal

import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import is_hip
from liger_kernel.utils import infer_device


def get_num_warps(BLOCK_SIZE):
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32 if not is_hip() else 16
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8

    return num_warps


if infer_device() == "xpu":
    MAX_FUSED_SIZE = 8192
elif infer_device() == "npu":
    MAX_FUSED_SIZE = 8192
else:
    MAX_FUSED_SIZE = 65536 // 4  # 65536 // 4 or 8 works the best

REDUCTION_LITERAL = Literal["none", "sum", "mean", "batchmean"]

_REDUCTION_MODE_NONE: tl.constexpr = tl.constexpr(0)
_REDUCTION_MODE_SUM: tl.constexpr = tl.constexpr(1)
_REDUCTION_MODE_MEAN: tl.constexpr = tl.constexpr(2)
_REDUCTION_MODE_BATCHMEAN: tl.constexpr = tl.constexpr(3)

_str_to_reduction_mode = {
    "none": _REDUCTION_MODE_NONE.value,
    "sum": _REDUCTION_MODE_SUM.value,
    "mean": _REDUCTION_MODE_MEAN.value,
    "batchmean": _REDUCTION_MODE_BATCHMEAN.value,
}


@triton.jit
def _kldiv_kernel_forward(
    y_ptr,  # [B, S], prediction ptr, the kernel expects the prediction in log-space
    y_stride,  # int, prediction stride
    gt_ptr,  # [B, S], ground truth ptr
    gt_stride,  # int, ground truth stride
    loss_ptr,  # [B] or [B, S] if reduction == _REDUCTION_MODE_NONE, output ptr
    loss_stride,  # int, output stride
    n_cols,  # int, number of columns in the input tensor
    eps,
    BLOCK_SIZE: tl.constexpr,
    # no default: torch.compile re-emits this kernel's source in a module without the
    # _REDUCTION_MODE_* globals, so a default naming one raises NameError. Always pass it.
    reduction: tl.constexpr,
    log_target: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    y_ptr += pid * y_stride
    gt_ptr += pid * gt_stride
    loss_ptr += pid * loss_stride

    base_offsets = tl.arange(0, BLOCK_SIZE)

    # Pin the scalar to fp32. Eager Triton specializes a non-constexpr Python float to
    # fp32, but Inductor specializes it to fp64; mixing an fp64 scalar into the loop body
    # promotes the whole expression -- including tl.log -- to float64, and re-assigns the
    # fp32 loop-carried `loss_sum` to fp64. This cast is a no-op on the eager path.
    eps = tl.cast(eps, tl.float32)

    loss_sum = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols
        y = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        y_true = tl.load(gt_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        # KL(y_true || y) = y_true * (log(y_true) - log(y))
        # We compute KL(y_true || y) with y in the log-space
        if not log_target:
            loss = y_true * (tl.log(tl.maximum(y_true, eps)) - y)
        else:
            loss = tl.exp(y_true) * (y_true - y)

        if reduction == _REDUCTION_MODE_NONE:
            tl.store(loss_ptr + offsets, loss, mask=mask)
        else:
            loss_sum += tl.sum(loss, axis=0)

    if reduction != _REDUCTION_MODE_NONE:
        tl.store(loss_ptr, loss_sum)


@triton.jit
def _kldiv_kernel_backward(
    target_ptr,
    target_stride,
    new_grads_ptr,
    new_grads_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)

    target_ptr += pid * target_stride
    new_grads_ptr += pid * new_grads_stride

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols

        target = tl.load(target_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        if not log_target:
            res = target * -1
        else:
            res = -tl.exp(target)

        tl.store(new_grads_ptr + offsets, res, mask=mask)


@triton.jit
def _kldiv_kernel_backward_scaled(
    target_ptr,
    target_stride,
    grad_output_ptr,
    dx_ptr,
    dx_stride,
    n_cols,
    scale,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    # One pass: dx = (-d/dy loss) * grad_output [* scale], stored in the input dtype.
    # Same fp32 op order as the unfused path (negate, * grad_output, * scale, cast),
    # so the result is bit-identical.
    pid = tl.program_id(0).to(tl.int64)
    target_ptr += pid * target_stride
    dx_ptr += pid * dx_stride
    g = tl.load(grad_output_ptr).to(tl.float32)

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        target = tl.load(target_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if not log_target:
            res = target * -1
        else:
            res = -tl.exp(target)
        res = res * g
        if APPLY_SCALE:
            res = res * scale
        tl.store(dx_ptr + offsets, res.to(dx_ptr.dtype.element_ty), mask=mask)


_KLDIV_FLAT_BLOCK_SIZE = 1024
_KLDIV_FLAT_NUM_WARPS = 4


@triton.jit
def _kldiv_forward_none_flat_kernel(
    y_ptr,
    gt_ptr,
    loss_ptr,
    n_elements,
    eps,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    eps = tl.cast(eps, tl.float32)

    y = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y_true = tl.load(gt_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    if not log_target:
        loss = y_true * (tl.log(tl.maximum(y_true, eps)) - y)
    else:
        loss = tl.exp(y_true) * (y_true - y)

    tl.store(loss_ptr + offsets, loss, mask=mask)


@triton.jit
def _kldiv_backward_scaled_flat_kernel(
    target_ptr,
    grad_output_ptr,
    dx_ptr,
    n_elements,
    scale,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    g = tl.load(grad_output_ptr).to(tl.float32)
    target = tl.load(target_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if not log_target:
        res = target * -1
    else:
        res = -tl.exp(target)
    res = res * g
    if APPLY_SCALE:
        res = res * scale
    tl.store(dx_ptr + offsets, res.to(dx_ptr.dtype.element_ty), mask=mask)


def kldiv_forward_triton(y_pred, y_true, log_target, reduction, eps):  # [BT, V]
    BT, V = y_pred.shape
    reduction = _str_to_reduction_mode[reduction]

    if reduction == _REDUCTION_MODE_NONE.value and y_pred.is_contiguous() and y_true.is_contiguous():
        output_tensor = torch.empty((BT, V), device=y_pred.device, dtype=torch.float32)
        n_elements = output_tensor.numel()
        if n_elements > 0:
            grid = (triton.cdiv(n_elements, _KLDIV_FLAT_BLOCK_SIZE),)
            _kldiv_forward_none_flat_kernel[grid](
                y_pred,
                y_true,
                output_tensor,
                n_elements,
                eps=eps,
                BLOCK_SIZE=_KLDIV_FLAT_BLOCK_SIZE,
                num_warps=_KLDIV_FLAT_NUM_WARPS,
                log_target=log_target,
            )
        return output_tensor

    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = 32 if infer_device() == "xpu" else get_num_warps(BLOCK_SIZE)

    grid = (BT,)

    out_size = (BT, V) if reduction == _REDUCTION_MODE_NONE.value else (BT,)
    output_tensor = torch.zeros(out_size, device=y_pred.device, dtype=torch.float32)

    _kldiv_kernel_forward[grid](
        y_pred,
        y_pred.stride(0),
        y_true,
        y_true.stride(0),
        output_tensor,
        output_tensor.stride(0),
        V,
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        log_target=log_target,
        reduction=reduction,
    )

    # calculated according to the reduction mode same as in Pytorch. In the later versions, `mean` will be changed to the same behavior as `batchmean`
    # https://pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html
    # https://github.com/pytorch/pytorch/blob/d7b57c4d63edb42e1deeeba9497fcb5f1f748ff2/torch/nn/functional.py#L3372
    if reduction == _REDUCTION_MODE_BATCHMEAN.value:
        return output_tensor.sum() / BT
    elif reduction == _REDUCTION_MODE_SUM.value:
        return output_tensor.sum(dim=0)
    elif reduction == _REDUCTION_MODE_MEAN.value:
        return output_tensor.sum() / (BT * V)
    else:
        return output_tensor


def kldiv_backward_triton(target, grad_output, new_grads, log_target):
    BT, V = target.shape
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = 32 if infer_device() == "xpu" else get_num_warps(BLOCK_SIZE)

    grid = (BT,)

    # We store the gradients in-place in the input tensor
    _kldiv_kernel_backward[grid](
        target,
        target.stride(0),
        new_grads,
        new_grads.stride(0),
        V,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        log_target=log_target,
    )

    # If cross entropy is the last layer, grad_output is 1.0. Skip the mul then.
    if torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
        return new_grads

    return new_grads * grad_output


class LigerKLDivLossFunction(torch.autograd.Function):
    """
    Class implementing the forward and backward pass for the KL Divergence Loss using Triton, as defined by the following formula:
    ```python
    if log_target:
        loss = target.exp() * (target - input)
    else:
        loss = target * (target.log() - input)
    ```,
    then the loss is reduced according to the `reduction` parameter.
    as defined in the PyTorch documentation: https://pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html
    """

    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        reduction: REDUCTION_LITERAL = "batchmean",
        log_target: bool = False,
        eps: float = 1e-10,
    ) -> torch.Tensor:
        """A forward pass for the KL Divergence Loss.

        Args:
            ctx: Torch autograd context
            y_pred (torch.Tensor): A tensor of shape (BT, V) containing the predicted values, expected to be log-probabilities.
            y_true (torch.Tensor): A tensor of shape (BT, V) containing the target values, expected to be either probabilities or log-probabilities, depending on the value of `log_target`.
            reduction (REDUCTION_LITERAL, optional): Reduction to be used. Defaults to "batchmean".
            log_target (bool, optional): If set to true, expects the ground truth to already be log-probabilities. Defaults to False.
            eps: (float, optional): A small value to avoid division by zero. Defaults to 1e-10.

        Returns:
            torch.Tensor: The computed KL Divergence Loss, with shape (BT, V) if `reduction` is "none", else a scalar.
        """
        ctx.save_for_backward(y_true)
        ctx.input_dtype = y_pred.dtype
        ctx.reduction = reduction
        ctx.log_target = log_target
        return kldiv_forward_triton(y_pred, y_true, log_target=log_target, reduction=reduction, eps=eps)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """A backward pass for the KL Divergence Loss.

        Args:
            ctx: Torch autograd context
            grad_output (torch.Tensor): The gradient of the loss with respect to the output.

        Returns:
            tuple[torch.Tensor, None, None, None, None]: The gradient of the loss with respect to the inputs and None for the other arguments of the forward method.
        """
        (y_true,) = ctx.saved_tensors

        if grad_output.numel() == 1 and ctx.reduction != "none" and infer_device() == "cuda":
            # Scalar upstream grad: fuse the grad_output multiply, the reduction scale and
            # the cast to the input dtype into the kernel (one pass over BT x V instead of
            # four, and no host sync from comparing grad_output to 1.0).
            BT, V = y_true.shape
            if ctx.reduction == "batchmean":
                denom = BT
            elif ctx.reduction == "mean":
                denom = BT * V
            else:
                denom = None
            # torch divides by a CPU scalar as a multiply by its fp32 reciprocal; match it.
            scale = (
                float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(denom), dtype=torch.float32))
                if denom
                else 1.0
            )
            dx = torch.empty_like(y_true, dtype=ctx.input_dtype)
            n_elements = dx.numel()
            if n_elements > 0:
                if y_true.is_contiguous():
                    grid = (triton.cdiv(n_elements, _KLDIV_FLAT_BLOCK_SIZE),)
                    _kldiv_backward_scaled_flat_kernel[grid](
                        y_true,
                        grad_output.reshape(1).to(torch.float32),
                        dx,
                        n_elements,
                        scale,
                        BLOCK_SIZE=_KLDIV_FLAT_BLOCK_SIZE,
                        num_warps=_KLDIV_FLAT_NUM_WARPS,
                        log_target=ctx.log_target,
                        APPLY_SCALE=denom is not None,
                    )
                else:
                    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
                    _kldiv_kernel_backward_scaled[(BT,)](
                        y_true,
                        y_true.stride(0),
                        grad_output.reshape(1).to(torch.float32),
                        dx,
                        dx.stride(0),
                        V,
                        scale,
                        BLOCK_SIZE=BLOCK_SIZE,
                        num_warps=get_num_warps(BLOCK_SIZE),
                        log_target=ctx.log_target,
                        APPLY_SCALE=denom is not None,
                    )
            return dx, None, None, None, None

        grad_dtype = torch.promote_types(torch.float32, torch.promote_types(ctx.input_dtype, y_true.dtype))
        new_grads = torch.empty_like(y_true, dtype=grad_dtype)

        derivative = kldiv_backward_triton(y_true, grad_output, new_grads, ctx.log_target)

        if ctx.reduction == "batchmean":
            derivative = derivative / y_true.shape[0]
        elif ctx.reduction == "sum" or ctx.reduction == "none":
            pass
        elif ctx.reduction == "mean":
            derivative = derivative / (y_true.shape[0] * y_true.shape[1])

        return (
            derivative.to(ctx.input_dtype),
            None,
            None,
            None,
            None,
        )
