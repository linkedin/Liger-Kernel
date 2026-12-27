from typing import Optional
from typing import Union

import torch

from transformers.models.qwen4_moe.modeling_qwen4_moe import load_balancing_loss_func

from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from liger_kernel.transformers.model.output_classes import LigerQwen4MoeCausalLMOutputWithPast
from liger_kernel.transformers.model.output_classes import base_model_output_kwargs
from liger_kernel.transformers.model.qwen4 import _causal_lm_loss


def _router_logits_kwargs(output_router_logits):
    """Forward `output_router_logits` only when it was given. transformers looks the flag up in the kwargs before
    the config, so an explicit None would turn off the router logits that `config.output_router_logits` asks for."""
    return {} if output_router_logits is None else {"output_router_logits": output_router_logits}


def _add_aux_loss(loss, router_logits, attention_mask, text_config):
    aux_loss = load_balancing_loss_func(
        router_logits, text_config.num_experts, text_config.num_experts_per_tok, attention_mask
    )
    if loss is not None:
        loss = loss + text_config.router_aux_loss_coef * aux_loss.to(loss.device)
    return loss, aux_loss


def lce_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache=None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_router_logits: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> LigerMoeCausalLMOutputWithPast:
    r"""
    Qwen4MoeForCausalLM.forward with the lm_head projection fused into the loss when training.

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
        **_router_logits_kwargs(output_router_logits),
        **kwargs,
    )
    loss, logits, token_accuracy, predicted_tokens = _causal_lm_loss(
        self, outputs.last_hidden_state, labels, logits_to_keep, skip_logits, self.config, kwargs
    )
    aux_loss = None
    if outputs.router_logits is not None:
        loss, aux_loss = _add_aux_loss(loss, outputs.router_logits, attention_mask, self.config)
    return LigerMoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=logits,
        **base_model_output_kwargs(outputs, LigerMoeCausalLMOutputWithPast),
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
    output_router_logits: Optional[bool] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0,
    skip_logits: Optional[bool] = None,
    **kwargs,
) -> LigerQwen4MoeCausalLMOutputWithPast:
    r"""
    Qwen4MoeForConditionalGeneration.forward with the lm_head projection fused into the loss when training.
    Newer arguments such as `mm_encoder_outputs` reach `self.model` through `**kwargs`.
    """
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        cache=cache,
        inputs_embeds=inputs_embeds,
        **_router_logits_kwargs(output_router_logits),
        **kwargs,
    )
    text_config = self.config.text_config
    loss, logits, token_accuracy, predicted_tokens = _causal_lm_loss(
        self, outputs.last_hidden_state, labels, logits_to_keep, skip_logits, text_config, kwargs
    )
    aux_loss = None
    if outputs.router_logits is not None:
        loss, aux_loss = _add_aux_loss(loss, outputs.router_logits, attention_mask, text_config)
    return LigerQwen4MoeCausalLMOutputWithPast(
        loss=loss,
        aux_loss=aux_loss,
        logits=logits,
        **base_model_output_kwargs(outputs, LigerQwen4MoeCausalLMOutputWithPast),
        token_accuracy=token_accuracy,
        predicted_tokens=predicted_tokens,
    )
