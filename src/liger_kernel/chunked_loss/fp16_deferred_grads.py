"""Deferred gradients for the chunked fused-linear losses under fp16.

The chunked losses compute their gradients in ``forward`` and only multiply them by ``grad_output`` in
``backward``. Under fp16 (fp16 inputs/weights, or fp16 autocast) the per-chunk logits gradients are rounded to
fp16 before ``grad_output`` is applied. With ``torch.amp.GradScaler``, ``grad_output`` is the loss scale
(2**16 by default), and the unscaled per-entry gradients (~1 / (vocab_size * num_tokens)) are below fp16's
smallest subnormal, so they are flushed to zero and multiplying afterwards cannot bring them back
(https://github.com/linkedin/Liger-Kernel/issues/1697).

In that case the base classes compute only the loss in ``forward`` and recompute the chunked gradients in
``backward``, with each chunk loss multiplied by ``grad_output`` before differentiation, as eager autograd
does. bf16 and fp32 keep the existing compute-in-forward path.
"""

import contextlib

import torch


def _autocast_dtype(device_type):
    """The autocast dtype active for ``device_type``, or None when autocast is off."""
    try:
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return None
    except TypeError:  # torch < 2.4: no device_type argument
        if device_type == "cpu":
            return torch.get_autocast_cpu_dtype() if torch.is_autocast_cpu_enabled() else None
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None


def should_defer_grads(_input, weight, needs_grad):
    """Whether the chunk gradients would be rounded to fp16 before grad_output is applied."""
    if not needs_grad:
        return False
    return (
        _input.dtype == torch.float16
        or weight.dtype == torch.float16
        or _autocast_dtype(_input.device.type) == torch.float16
    )


def detach(tensor):
    return tensor.detach() if tensor is not None else None


class GradCollector:
    """Stands in for ``ctx`` when a base forward is re-run inside ``backward``."""

    saved_tensors = ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def save_for_deferred_backward(ctx, base_forward, forward_kwargs, _input):
    """Record what ``recompute_grads`` needs: the base forward, its arguments and the autocast state.

    ``forward_kwargs`` must name every argument the base forward was called with, except ``cls`` and ``ctx``.
    """
    device_type = _input.device.type
    ctx.deferred_grads = (base_forward, forward_kwargs, device_type, _autocast_dtype(device_type))


def recompute_grads(ctx, grad_output):
    """Re-run the base forward with every chunk loss scaled by ``grad_output``; return its saved gradients.

    The gradients come back already multiplied by ``grad_output``.
    """
    base_forward, forward_kwargs, device_type, autocast_dtype = ctx.deferred_grads
    collector = GradCollector()
    autocast = (
        torch.autocast(device_type, dtype=autocast_dtype) if autocast_dtype is not None else contextlib.nullcontext()
    )
    with autocast:
        base_forward(ctx=collector, grad_scale=grad_output.detach(), **forward_kwargs)
    return collector.saved_tensors


def scale_loss(compute_loss, grad_scale):
    """Wrap a chunk ``compute_loss`` returning ``(loss, aux)`` so that its loss is multiplied by ``grad_scale``."""
    if grad_scale is None:
        return compute_loss

    def scaled_compute_loss(*args, **kwargs):
        loss, aux = compute_loss(*args, **kwargs)
        return loss * grad_scale.to(loss.dtype), aux

    return scaled_compute_loss
