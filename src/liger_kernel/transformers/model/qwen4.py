from typing import Optional
from typing import Union

import torch

from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerCausalLMOutputWithPast
from liger_kernel.transformers.model.output_classes import base_model_output_kwargs

try:
    from liger_kernel.transformers.model.output_classes import LigerMultimodalCausalLMOutputWithPast
except ImportError:
    LigerMultimodalCausalLMOutputWithPast = None


def _can_fuse_lm_head(lm_head, hidden_states):
    """Whether the fused loss can read `lm_head.weight` directly instead of calling `lm_head`."""
    # A wrapped head (e.g. LoRA) adds to the weight in its forward. A head that device_map placed on another
    # device, or offloaded (meta), gets its weight and input moved only when its forward runs.
    if not isinstance(lm_head, torch.nn.Linear) or lm_head.weight.device != hidden_states.device:
        return False
    # The fused loss computes the head's gradient only when its input needs one (head-only training).
    return not (torch.is_grad_enabled() and lm_head.weight.requires_grad and not hidden_states.requires_grad)


def _causal_lm_loss(self, hidden_states, labels, logits_to_keep, skip_logits, text_config, kwargs):
    """(loss, logits, token_accuracy, predicted_tokens) with the lm_head fused into the loss when training."""
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    kept_hidden_states = hidden_states[:, slice_indices, :]

    shift_labels = kwargs.pop("shift_labels", None)
    if skip_logits and labels is None and shift_labels is None:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = self.training and (labels is not None or shift_labels is not None)

    if skip_logits and _can_fuse_lm_head(self.lm_head, kept_hidden_states):
        result = LigerForCausalLMLoss(
            hidden_states=kept_hidden_states,
            lm_head_weight=self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=text_config.hidden_size,
            **kwargs,
        )
        loss, _, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)
        return loss, None, token_accuracy, predicted_tokens

    logits = self.lm_head(kept_hidden_states)
    loss = None
    if labels is not None or shift_labels is not None:
        loss = self.loss_function(
            logits=logits,
            labels=labels,
            shift_labels=shift_labels,
            vocab_size=text_config.vocab_size,
            **kwargs,
        )
    return loss, logits, None, None


def lce_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> LigerCausalLMOutputWithPast:
    r"""
    Qwen4ForCausalLM.forward with the lm_head projection fused into the loss when training.

    skip_logits (`bool`, *optional*):
        Whether to skip the logits and compute the loss with fused linear cross entropy. Defaults to
        `self.training and labels is not None`.
    """
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        **kwargs,
    )
    loss, logits, token_accuracy, predicted_tokens = _causal_lm_loss(
        self, outputs.last_hidden_state, labels, logits_to_keep, skip_logits, self.config, kwargs
    )
    return LigerCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        **base_model_output_kwargs(outputs, LigerCausalLMOutputWithPast),
        token_accuracy=token_accuracy,
        predicted_tokens=predicted_tokens,
    )


def lce_forward_for_multimodal(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> "LigerMultimodalCausalLMOutputWithPast":
    r"""
    Qwen4ForConditionalGeneration.forward with the lm_head projection fused into the loss when training.
    Newer arguments such as `mm_encoder_outputs` reach `self.model` through `**kwargs`.
    """
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        position_ids=position_ids,
        attention_mask=attention_mask,
        cache=cache,
        inputs_embeds=inputs_embeds,
        mm_token_type_ids=mm_token_type_ids,
        **kwargs,
    )
    loss, logits, token_accuracy, predicted_tokens = _causal_lm_loss(
        self, outputs.last_hidden_state, labels, logits_to_keep, skip_logits, self.config.text_config, kwargs
    )
    return LigerMultimodalCausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        **base_model_output_kwargs(outputs, LigerMultimodalCausalLMOutputWithPast),
        token_accuracy=token_accuracy,
        predicted_tokens=predicted_tokens,
    )
