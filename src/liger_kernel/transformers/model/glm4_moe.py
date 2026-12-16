import inspect

from typing import Optional
from typing import Tuple
from typing import Union

import torch

from transformers.cache_utils import Cache
from transformers.utils import can_return_tuple

from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from liger_kernel.transformers.model.output_classes import base_model_output_kwargs


@can_return_tuple
def lce_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Cache] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> Union[Tuple, LigerMoeCausalLMOutputWithPast]:
    r"""
    labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
        config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
        (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
    logits_to_keep (`int` or `torch.Tensor`, *optional*):
        If an `int`, compute logits for the last `logits_to_keep` tokens. If `0`, calculate logits for all
        `input_ids` (special case). If a `torch.Tensor`, must be 1D corresponding to the indices to keep in the
        sequence length dimension.
    skip_logits (`bool`, *optional*):
        Whether to skip materializing the logits and use Liger's fused linear cross entropy instead. Defaults to
        `True` during training when labels are provided.
    """
    # Newer transformers renamed `past_key_values` to `cache`; accept both.
    cache = kwargs.pop("cache", past_key_values)
    cache_key = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"

    shift_labels = kwargs.pop("shift_labels", None)

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        **{cache_key: cache},
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    kept_hidden_states = hidden_states[:, slice_indices, :]
    if (labels is not None or shift_labels is not None) and not (
        isinstance(logits_to_keep, int) and logits_to_keep == 0
    ):
        # Shift before selection so nonconsecutive positions predict their original next tokens.
        if shift_labels is None:
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=kwargs.get("ignore_index", -100))[..., 1:]
        if shift_labels.shape == hidden_states.shape[:-1]:
            shift_labels = shift_labels[:, slice_indices]
        if shift_labels.shape != kept_hidden_states.shape[:-1]:
            raise ValueError("shift_labels must match the full sequence or the selected logits")
        shift_labels = shift_labels.contiguous()
        kept_hidden_states = kept_hidden_states.contiguous()

    logits = None
    loss = None
    token_accuracy = None
    predicted_tokens = None

    if skip_logits and labels is None and shift_labels is None:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")

    if skip_logits is None:
        # By default, if in training mode, don't materialize logits
        skip_logits = self.training and (labels is not None or shift_labels is not None)

    if skip_logits:
        result = LigerForCausalLMLoss(
            hidden_states=kept_hidden_states,
            lm_head_weight=self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=self.config.hidden_size,
            **kwargs,
        )
        loss, _, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)
    else:
        logits = self.lm_head(kept_hidden_states)
        if labels is not None or shift_labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

    # The cache field is `past_key_values` or `cache` depending on the transformers version.
    return LigerMoeCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        token_accuracy=token_accuracy,
        predicted_tokens=predicted_tokens,
        **base_model_output_kwargs(outputs, LigerMoeCausalLMOutputWithPast),
    )
