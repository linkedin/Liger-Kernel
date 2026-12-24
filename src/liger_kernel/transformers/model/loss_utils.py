import inspect

from typing import Optional
from typing import Tuple

import torch
import torch.nn as nn

import liger_kernel.transformers.functional as F

from liger_kernel.transformers.functional import CrossEntropyOutput


def unpack_cross_entropy_result(
    result,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(result, CrossEntropyOutput):
        return result.loss, result.z_loss, result.token_accuracy, result.predicted_tokens

    if isinstance(result, tuple):
        loss = result[0]
        z_loss = result[1] if len(result) > 1 else None
        token_accuracy = result[2] if len(result) > 2 else None
        predicted_tokens = result[3] if len(result) > 3 else None
        return loss, z_loss, token_accuracy, predicted_tokens

    return result, None, None, None


def fixed_fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: Optional[int] = None,
    ignore_index: int = -100,
    final_logit_softcapping: Optional[float] = None,
    accum_dtype: Optional[torch.dtype] = None,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    **kwargs,
):
    reduction = "sum" if num_items_in_batch is not None else "mean"
    result = F.liger_fused_linear_cross_entropy(
        hidden_states,
        lm_head_weight,
        target,
        reduction=reduction,
        ignore_index=ignore_index,
        softcap=final_logit_softcapping,
        accum_dtype=accum_dtype,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        **kwargs,
    )

    loss, z_loss, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)

    if reduction == "sum":
        loss = loss / num_items_in_batch
        if z_loss is not None:
            z_loss = z_loss / num_items_in_batch

    if z_loss is not None or return_token_accuracy or return_predicted_tokens:
        return CrossEntropyOutput(
            loss=loss,
            z_loss=z_loss,
            token_accuracy=token_accuracy,
            predicted_tokens=predicted_tokens,
        )

    return loss


# Parameters of F.liger_fused_linear_cross_entropy that fixed_fused_linear_cross_entropy
# already binds explicitly (positional or dedicated kwargs), so forwarding them from
# LigerForCausalLMLoss's **kwargs would raise TypeError for duplicate arguments.
_BOUND_FLCE_PARAMS = frozenset({"input", "weight", "target", "reduction", "softcap"})


def LigerForCausalLMLoss(
    hidden_states,
    lm_head_weight,
    labels,
    hidden_size: int,
    num_items_in_batch: Optional[int] = None,
    ignore_index: int = -100,
    shift_labels: Optional[torch.Tensor] = None,
    final_logit_softcapping: Optional[float] = None,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    **kwargs,
):
    # Filter out inapplicable kwargs and arguments already bound explicitly by
    # fixed_fused_linear_cross_entropy.
    applicable_params = inspect.signature(F.liger_fused_linear_cross_entropy).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in applicable_params and k not in _BOUND_FLCE_PARAMS}

    # Skip upcast since intermediate values for the loss are all fp32 in kernel
    if shift_labels is None:
        # Shift so that token < n predict n
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    # Flatten the tokens (use .contiguous() so non-contiguous slices such as
    # logits_to_keep > 0 or pre-sliced shift_labels do not fail .view()).
    hidden_states = hidden_states.contiguous().view(-1, hidden_size)
    shift_labels = shift_labels.contiguous().view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(hidden_states.device)
    result = fixed_fused_linear_cross_entropy(
        hidden_states,
        lm_head_weight,
        shift_labels,
        num_items_in_batch,
        ignore_index,
        final_logit_softcapping,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        **kwargs,
    )
    return result
