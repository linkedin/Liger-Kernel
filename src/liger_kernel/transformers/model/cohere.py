import inspect

from contextlib import nullcontext
from typing import Optional
from typing import Tuple
from typing import Union

import torch

from transformers.cache_utils import Cache
from transformers.utils import can_return_tuple

from liger_kernel.transformers.model.llama import lce_maybe_trainable_lm_head
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerCausalLMOutputWithPast
from liger_kernel.transformers.model.output_classes import base_model_output_kwargs

try:
    from transformers.modeling_utils import slice_logits_to_keep
except ImportError:
    # Earlier transformers 5.x accepts a suffix length or a shared vector of positions.
    def slice_logits_to_keep(hidden_states, logits_to_keep):
        positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return hidden_states[:, positions, :]


@can_return_tuple
def lce_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache: Optional[Cache] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> Union[Tuple, LigerCausalLMOutputWithPast]:
    r"""
    Liger fused-linear-cross-entropy forward shared by `CohereForCausalLM` and `Cohere2ForCausalLM`.

    HF computes `logits = lm_head(hidden_states) * logit_scale`. The projection is linear, so the fused loss scales the
    hidden states by `logit_scale` instead of materializing the logits.

    labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Labels for computing the masked language modeling loss. Tokens with index `-100` are ignored.
    logits_to_keep (`int` or `torch.Tensor`, *optional*):
        If an `int`, compute logits for the last `logits_to_keep` tokens. If `0`, compute logits for all tokens.
        If a `torch.Tensor`, it holds the indices to keep in the sequence length dimension.
    skip_logits (`bool`, *optional*):
        Skip materializing logits and use the fused loss. Defaults to `True` while training with labels.
    """
    shift_labels = kwargs.pop("shift_labels", None)
    past = kwargs.pop("past_key_values", None)
    cache_key = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"

    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        **{cache_key: cache if cache is not None else past},
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    kept_hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
    if (labels is not None or shift_labels is not None) and not (
        isinstance(logits_to_keep, int) and logits_to_keep == 0
    ):
        # Shift before selection so nonconsecutive positions predict their original next tokens.
        if shift_labels is None:
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=kwargs.get("ignore_index", -100))[..., 1:]
        if shift_labels.shape == hidden_states.shape[:-1]:
            shift_labels = slice_logits_to_keep(shift_labels.unsqueeze(-1), logits_to_keep).squeeze(-1)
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
        # FLCE stores dHidden in the input dtype before multiplying by the upstream loss scale.
        # Keep that buffer in fp32 so logit_scale applies before the gradient narrows to fp16.
        fp16 = kept_hidden_states.dtype == torch.float16
        hidden = kept_hidden_states.float() if fp16 else kept_hidden_states
        amp = torch.autocast(hidden.device.type, dtype=torch.float16) if fp16 else nullcontext()
        with amp:
            result = lce_maybe_trainable_lm_head(
                self,
                hidden_states=hidden * self.logit_scale,
                labels=labels,
                shift_labels=shift_labels,
                hidden_size=self.config.hidden_size,
                **kwargs,
            )
        loss, _, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)
    else:
        logits = self.lm_head(kept_hidden_states) * self.logit_scale
        if labels is not None or shift_labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )

    return LigerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        token_accuracy=token_accuracy,
        predicted_tokens=predicted_tokens,
        **base_model_output_kwargs(outputs, LigerCausalLMOutputWithPast),
    )
