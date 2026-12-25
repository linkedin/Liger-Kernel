"""Qwen4Exp model forwards and guards for the Hugging Face text and vision stacks."""

import inspect
import logging
import sys

from dataclasses import dataclass
from functools import partial
from functools import wraps
from typing import Optional

import torch
import torch.nn.functional as F

from transformers import modeling_utils
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen4_exp import modeling_qwen4_exp
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpCausalLMOutputWithPast
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
from transformers.models.qwen4_exp.modeling_qwen4_exp import load_balancing_loss_func
from transformers.utils.generic import can_return_tuple

from liger_kernel.ops import LigerGatedResidualWriteFunction
from liger_kernel.ops.engram import ngram_hash
from liger_kernel.ops.utils import is_hip
from liger_kernel.transformers.engram import liger_engram
from liger_kernel.transformers.functional import liger_cross_entropy
from liger_kernel.transformers.gated_residual import _can_fuse_group_rms_norm
from liger_kernel.transformers.gated_residual import _can_read_linear_weight
from liger_kernel.transformers.gated_residual import _forward_qualname
from liger_kernel.transformers.gated_residual import _has_global_hooks
from liger_kernel.transformers.gated_residual import _has_module_hooks
from liger_kernel.transformers.gated_residual import liger_gated_residual
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
from liger_kernel.transformers.model.loss_utils import unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from liger_kernel.transformers.rope import liger_rotary_pos_emb_vision
from liger_kernel.transformers.swiglu import LigerExperts
from liger_kernel.transformers.swiglu import LigerQwen3MoeSwiGLUMLP

logger = logging.getLogger(__name__)

# HF 5.19 uses past_key_values (cache_params for linear attention) and PLE
# does not accept trainer kwargs. Newer releases use cache throughout.
_MODERN_CACHE = "cache" in inspect.signature(modeling_qwen4_exp.Qwen4ExpTextAttention.forward).parameters
_PLE_PARAMS = inspect.signature(modeling_qwen4_exp.Qwen4ExpTextPLELayer.forward).parameters
_PLE_TAKES_KWARGS = any(p.kind is p.VAR_KEYWORD for p in _PLE_PARAMS.values())
_PLE_TRAINER_KWARGS = {"output_router_logits", "num_items_in_batch", "accum_dtype"}
_PLE_IGNORED_KWARGS = () if _PLE_TAKES_KWARGS else tuple(_PLE_TRAINER_KWARGS - _PLE_PARAMS.keys())
# Older HF checkpoints __call__; newer HF wraps forward at class creation.
_CHECKPOINTS_FORWARD = "__init_subclass__" in vars(GradientCheckpointingLayer)

# Output fields computed here. Every other field is copied from the backbone output.
_LCE_OUTPUT_FIELDS = frozenset(("loss", "aux_loss", "logits", "token_accuracy", "predicted_tokens"))


@dataclass
class LigerQwen4ExpCausalLMOutputWithPast(Qwen4ExpCausalLMOutputWithPast):
    token_accuracy: Optional[torch.FloatTensor] = None
    predicted_tokens: Optional[torch.LongTensor] = None


def qwen4_exp_causal_lm_loss(
    logits, labels, vocab_size, num_items_in_batch=None, ignore_index=-100, shift_labels=None, **kwargs
):
    """Use Liger CE only for Qwen4Exp, retaining HF's causal shift and batch reduction."""
    if shift_labels is None:
        shift_labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    if shift_labels.numel() != logits.numel() // vocab_size:
        raise ValueError("The number of loss targets must match the selected logits")
    # CE writes gradients into its FP32 input. Keep the logits returned by HF intact.
    # Empty targets cannot go through the Triton target bounds check.
    use_liger = logits.numel() > 0 and logits.device.type != "cpu"
    ce = liger_cross_entropy if use_liger else torch.nn.functional.cross_entropy
    scores = logits.to(torch.float32, copy=use_liger and logits.requires_grad and logits.dtype == torch.float32)
    targets = shift_labels.reshape(-1).to(logits.device)
    loss = ce(
        scores.reshape(-1, vocab_size),
        targets,
        ignore_index=ignore_index,
        reduction="mean" if num_items_in_batch is None else "sum",
    )
    if num_items_in_batch is None:
        # HF mean reduction over zero valid tokens yields NaN with zero gradients.
        return loss.masked_fill((targets == ignore_index).all(), torch.nan)
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(loss.device)
    return loss / num_items_in_batch


def _can_use_fused_lce_lm_head(lm_head, hidden_states):
    if not hidden_states.numel() or not _can_read_linear_weight(lm_head):
        return False
    weight = lm_head.weight
    if weight.is_meta or weight.device != hidden_states.device:
        return False
    # FLCE skips dWeight when its input does not require gradients. Preserve head-only fine-tuning.
    return not (torch.is_grad_enabled() and weight.requires_grad and not hidden_states.requires_grad)


def _compute_lm_head(self, hidden_states, labels, shift_labels, skip_logits, **kwargs):
    text_config = self.config.get_text_config()
    targets = labels if shift_labels is None else shift_labels
    if not skip_logits or not _can_use_fused_lce_lm_head(self.lm_head, hidden_states):
        logits = self.lm_head(hidden_states)
        loss = None
        if targets is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                shift_labels=shift_labels,
                vocab_size=text_config.vocab_size,
                **kwargs,
            )
        return loss, logits, None, None

    if targets.numel() != hidden_states.numel() // hidden_states.shape[-1]:
        raise ValueError("The number of loss targets must match the selected logits")
    result = LigerForCausalLMLoss(
        hidden_states=hidden_states.contiguous(),
        lm_head_weight=self.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        hidden_size=text_config.hidden_size,
        **kwargs,
    )
    loss, _, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)
    if kwargs.get("num_items_in_batch") is None:
        # The causal shift discards the first label and pads the last with ignore_index.
        valid_targets = labels[..., 1:] if shift_labels is None else shift_labels
        loss = loss.masked_fill((valid_targets == kwargs.get("ignore_index", -100)).all().to(loss.device), torch.nan)
    return loss, None, token_accuracy, predicted_tokens


def _make_lce_forward(name, native_forward, output_cls):
    # HF renamed the cache argument and later removed a positional router flag.
    # Bind against the installed public API, including the composite vision arguments.
    signature = inspect.signature(native_forward)
    *parameters, var_keyword = signature.parameters.values()
    explicit_router = "output_router_logits" in signature.parameters
    # The cache, encoder outputs and rope deltas are named differently across HF releases.
    backbone_fields = [field for field in output_cls.__dataclass_fields__ if field not in _LCE_OUTPUT_FIELDS]

    @can_return_tuple
    def forward(self, *args, skip_logits=None, shift_labels=None, **kwargs):
        arguments = signature.bind(self, *args, **kwargs).arguments
        arguments.pop("self")
        kwargs = arguments.pop(var_keyword.name, {})
        labels = arguments.pop("labels", None)
        logits_to_keep = arguments.pop("logits_to_keep", 0)
        if shift_labels is not None:
            shift_labels = shift_labels.contiguous()
        has_targets = labels is not None or shift_labels is not None
        if skip_logits and not has_targets:
            raise ValueError("skip_logits is True, but labels and shift_labels are None")

        text_config = self.config.get_text_config()
        if explicit_router and arguments.get("output_router_logits") is None:
            arguments["output_router_logits"] = getattr(text_config, "output_router_logits", False)
        outputs = self.model(**arguments, **kwargs, return_dict=True)
        hidden_states = outputs.last_hidden_state
        if hasattr(modeling_utils, "slice_logits_to_keep"):
            kept_hidden_states = modeling_utils.slice_logits_to_keep(hidden_states, logits_to_keep)
        else:
            indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            kept_hidden_states = hidden_states[:, indices, :]

        if skip_logits is None:
            skip_logits = self.training and has_targets
        loss, logits, token_accuracy, predicted_tokens = _compute_lm_head(
            self, kept_hidden_states, labels, shift_labels, skip_logits, **kwargs
        )

        aux_loss = None
        use_router = arguments["output_router_logits"] if explicit_router else outputs.router_logits is not None
        if use_router:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                text_config.num_experts,
                text_config.num_experts_per_tok,
                arguments.get("attention_mask"),
            )
            if has_targets:
                source = self if isinstance(self, modeling_qwen4_exp.Qwen4ExpForCausalLM) else text_config
                loss += source.router_aux_loss_coef * aux_loss.to(loss.device)

        return output_cls(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            token_accuracy=token_accuracy,
            predicted_tokens=predicted_tokens,
            **{field: getattr(outputs, field, None) for field in backbone_fields},
        )

    forward.__name__ = forward.__qualname__ = name
    forward.__doc__ = native_forward.__doc__
    forward.__signature__ = signature.replace(
        parameters=[
            *parameters,
            inspect.Parameter("skip_logits", inspect.Parameter.KEYWORD_ONLY, default=None),
            var_keyword,
        ]
    )
    return forward


lce_forward = _make_lce_forward("lce_forward", Qwen4ExpForCausalLM.forward, LigerMoeCausalLMOutputWithPast)
lce_forward_conditional_generation = _make_lce_forward(
    "lce_forward_conditional_generation", Qwen4ExpForConditionalGeneration.forward, LigerQwen4ExpCausalLMOutputWithPast
)


def _has_liger_swiglu_activation(config):
    return config.hidden_act in ("silu", "swish")


def _can_use_liger_experts(config):
    return _has_liger_swiglu_activation(config) and getattr(config, "_experts_implementation", None) in (
        None,
        "eager",
    )


def liger_qwen4_exp_mlp_forward(self, hidden_states):
    """Use Liger SwiGLU only for activations supported by its SiLU-mul kernel."""
    if not _has_liger_swiglu_activation(self.config):
        return self._liger_qwen4_exp_native_forward(hidden_states)
    return LigerQwen3MoeSwiGLUMLP.forward(self, hidden_states)


def liger_qwen4_exp_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Use fused experts only when they preserve native dtype and backend semantics."""
    dtype = hidden_states.dtype
    device_type = hidden_states.device.type
    # Fused MoE requires matching GEMM operand dtypes and does not autocast its weights.
    if (
        not _can_use_liger_experts(self.config)
        or not dtype == self.gate_up_proj.dtype == self.down_proj.dtype
        or (torch.is_autocast_enabled(device_type) and dtype != torch.get_autocast_dtype(device_type))
    ):
        return self._liger_qwen4_exp_native_forward(hidden_states, top_k_index, top_k_weights)
    return LigerExperts.forward(self, hidden_states, top_k_index, top_k_weights)


def _rope_needs_native_grad(q, k, cos, sin):
    # The fused backward only supports paired Q/K gradients and fixed frequencies.
    return torch.is_grad_enabled() and (q.requires_grad != k.requires_grad or cos.requires_grad or sin.requires_grad)


def patch_qwen4_exp_rope(modeling):
    patch_qwen4_exp_vision_rope(modeling)

    native = modeling.apply_rotary_pos_emb
    if getattr(native, "_liger_qwen4_exp_rope", False):
        return

    @wraps(native)
    def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        # The shared op rotates paired attention activations in place.
        if (
            k is None
            or unsqueeze_dim != 1
            or not q.is_cuda
            or torch.compiler.is_compiling()
            or cos is None
            or sin is None
            or q.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or any(t.device != q.device or t.dtype != q.dtype for t in (k, cos, sin))
            or _rope_needs_native_grad(q, k, cos, sin)
            or q.ndim != 4
            or k.ndim != 4
            or q.shape[0] != k.shape[0]
            or q.shape[2:] != k.shape[2:]
            or not q.numel()
            or not k.numel()
            or cos.ndim != 3
            or cos.shape != sin.shape
            or cos.shape[0] not in (1, q.shape[0])
            or cos.shape[1] != q.shape[2]
            or not 0 < cos.shape[-1] <= q.shape[-1]
            or cos.shape[-1] % 2
            or q.shape[-1] % 2
        ):
            return native(q, k, cos, sin, unsqueeze_dim)
        # A contiguous singleton token axis can still carry a non-canonical stride.
        if cos.shape[1] == 1:
            cos, sin = (t.squeeze(1).unsqueeze(1) for t in (cos, sin))
        with torch.cuda.device(q.device):
            return liger_rotary_pos_emb(q, k, cos, sin)

    apply_rotary_pos_emb._liger_qwen4_exp_rope = True
    modeling.apply_rotary_pos_emb = apply_rotary_pos_emb


def patch_qwen4_exp_vision_rope(modeling):
    native_vision = modeling.apply_rotary_pos_emb_vision
    if getattr(native_vision, "_liger_qwen4_exp_vision_rope", False):
        return

    @wraps(native_vision)
    def apply_rotary_pos_emb_vision(q, k, cos, sin):
        if (
            not q.is_cuda
            or torch.compiler.is_compiling()
            or _rope_needs_native_grad(q, k, cos, sin)
            # Contiguous FP32 views survive both the vision cast and the kernel's contiguous() call.
            or any(t.dtype == torch.float32 and t.is_contiguous() for t in (q, k))
        ):
            return native_vision(q, k, cos, sin)
        with torch.cuda.device(q.device):
            return liger_rotary_pos_emb_vision(q, k, cos, sin)

    apply_rotary_pos_emb_vision._liger_qwen4_exp_vision_rope = True
    modeling.apply_rotary_pos_emb_vision = apply_rotary_pos_emb_vision


def _resolve_cache(past_key_values, kwargs):
    if "cache" in kwargs and past_key_values is not None:
        raise TypeError("Pass only one of cache and past_key_values")
    return kwargs.pop("cache", past_key_values)


def liger_qwen4_exp_ngram_embedding_forward(self, input_ids, past_key_values=None, **kwargs):
    """Use Liger hashing on CUDA tensors and native HF behavior on other devices."""
    past_key_values = _resolve_cache(past_key_values, kwargs)
    input_device = input_ids.device
    hash_metadata = (
        self.layer_multipliers,
        self.ngram_heads_vocab_sizes,
        self.ngram_heads_offsets,
    )
    # The hash kernel has no packed-sequence boundaries, so seq_idx stays native.
    if (
        not input_ids.is_cuda
        or is_hip()
        or any(buffer.device != input_device for buffer in hash_metadata)
        or kwargs.get("seq_idx") is not None
    ):
        return self._liger_qwen4_exp_native_forward(input_ids, past_key_values, **kwargs)

    input_ids = input_ids.long()
    has_context = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx, state_idx=2)
    if has_context:
        previous_context = past_key_values.layers[self.layer_idx].conv_states[2].clone()
    else:
        previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)

    if previous_context.device != input_device:
        return self._liger_qwen4_exp_native_forward(input_ids, past_key_values, **kwargs)

    if past_key_values is not None:
        input_ids_to_cache = input_ids
        if not has_context and input_ids.shape[1] < self.context_len:
            input_ids_to_cache = F.pad(
                input_ids_to_cache, (self.context_len - input_ids.shape[1], 0), value=self.eos_token_id
            )
        past_key_values.update_conv_state(
            input_ids_to_cache,
            self.layer_idx,
            state_idx=2,
            conv_kernel_size=self.context_len,
        )

    ngram_ids = ngram_hash(
        previous_context,
        input_ids,
        self.layer_multipliers,
        self.ngram_heads_vocab_sizes,
        self.ngram_heads_offsets,
        self.eos_token_id,
    )
    execution_device = self.ngram_embedding.weight.device if self.ngram_embedding.weight.device.type != "meta" else None
    return self.ngram_embedding(ngram_ids.to(execution_device)).to(input_device).flatten(-2)


_CONV_FORWARD = torch.nn.Conv1d.forward
_CONV_IMPL = torch.nn.Conv1d._conv_forward


def _is_native_method(method, name):
    # HF itself decorates these methods in newer versions. Unlike __module__,
    # the defining globals of a wrapper are not copied by functools.wraps.
    while hasattr(method, "__wrapped__"):
        if not getattr(method, "__globals__", {}).get("__name__", "").startswith(("transformers.", "kernels.")):
            return False
        method = method.__wrapped__
    return _forward_qualname(method) == name and getattr(method, "__module__", "") == modeling_qwen4_exp.__name__


def _has_engram_override(m):
    return _has_module_hooks(m, include_global=False) or hasattr(m, "_hf_hook") or hasattr(m, "parametrizations")


def _uses_native_conv_backend(layer):
    # Transformers 5.26 registers a per-module copy of the ordinary causal
    # convolution function. Registration alone does not mean a custom kernel
    # is active. Preserve replaced/overridden functions and hooks.
    functions = getattr(layer, "_kernel_funcs", {})
    if not functions:
        return True
    if functions.keys() != {"causal_conv1d_fn"}:
        return False
    native = getattr(modeling_qwen4_exp, "causal_conv1d_fn", None)
    for func in (functions["causal_conv1d_fn"], native):
        if (
            not isinstance(func, torch.nn.Module)
            or "forward" in vars(func)
            or _has_engram_override(func)
            or type(func) is not type(native)
            or type(func).__module__ != type(layer).__module__
            or hasattr(func.forward, "__wrapped__")
        ):
            return False
    return True


def _can_fuse_engram(layer, x, ids, mask):
    h = layer.hidden_size
    if (
        type(x) is not torch.Tensor
        or not x.is_cuda
        or is_hip()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.ndim != 3
        or not x.numel()
        or not x.is_contiguous()
        or layer.hc_count != 4
        or not 1 <= h <= 4096
        or x.shape[-1] != 4 * h
        or type(ids) is not torch.Tensor
        or ids.shape != x.shape[:2]
        or ids.device != x.device
        # CUDA autocast promotes the dot sum, gate and both residual branches to FP32.
        or torch.is_autocast_enabled()
    ):
        return False
    if mask is not None and (
        type(mask) is not torch.Tensor
        or mask.shape != ids.shape
        or mask.device != x.device
        or mask.requires_grad
        or mask.dtype not in (torch.bool, torch.int32, torch.int64, torch.float32, torch.bfloat16)
    ):
        return False
    if _has_global_hooks() or hasattr(layer, "_hf_hook") or hasattr(layer, "parametrizations"):
        return False
    emb = layer.ple_embedding
    if _has_engram_override(emb) or any(_has_engram_override(m) for m in emb.children()):
        return False
    if "_short_conv" in vars(layer) or not _is_native_method(
        type(layer)._short_conv, type(layer).__name__ + "._short_conv"
    ):
        return False
    if not _uses_native_conv_backend(layer):
        return False
    conv = layer.conv1d
    if (
        type(conv) is not torch.nn.Conv1d
        or _has_engram_override(conv)
        or conv.bias is not None
        or conv.groups != 4 * h
        or conv.in_channels != 4 * h
        or conv.out_channels != 4 * h
        or conv.weight.shape != (4 * h, 1, 4)
        or conv.stride != (1,)
        or conv.padding != (0,)
        or conv.padding_mode != "zeros"
        or conv.dilation != (3,)
        or layer.short_conv_state_len != (conv.kernel_size[0] - 1) * conv.dilation[0]
        or conv.kernel_size != (4,)
        or "forward" in vars(conv)
        or "_conv_forward" in vars(conv)
        or type(conv).forward is not _CONV_FORWARD
        or type(conv)._conv_forward is not _CONV_IMPL
    ):
        return False
    norms = (layer.norm_query, layer.norm_key, layer.norm_conv)
    for n in norms:
        if not isinstance(getattr(n, "eps", None), (int, float)):
            return False
        if _can_fuse_group_rms_norm(n, h, 4, include_global=False):
            continue
        name = type(n).__name__
        if (
            name != "Qwen4ExpTextRMSNorm"
            or _has_engram_override(n)
            or n.group_size != h
            or n.weight.shape != (4 * h,)
            or "forward" in vars(n)
            or "_norm" in vars(n)
            or not _is_native_method(type(n).forward, name + ".forward")
            or not _is_native_method(type(n)._norm, name + "._norm")
        ):
            return False
    # Dynamo rejects duplicate tensor inputs to the grouped dot autograd Function.
    if torch.compiler.is_compiling() and layer.norm_query.weight is layer.norm_key.weight:
        return False
    for proj, out in ((layer.key_proj, 4 * h), (layer.value_proj, h)):
        # Vanilla LoRA casts its result back to the base Linear dtype.
        if type(proj) is not torch.nn.Linear:
            if (
                type(proj) is not getattr(sys.modules.get("peft.tuners.lora.layer"), "Linear", None)
                or "forward" in vars(proj)
                or _forward_qualname(type(proj).forward) != "Linear.forward"
                or hasattr(type(proj).forward, "__wrapped__")
                or getattr(proj, "lora_variant", None)
                or any(_has_engram_override(m) for m in proj.modules() if m is not proj.base_layer)
            ):
                return False
            proj = proj.base_layer
        if not _can_read_linear_weight(proj, include_global=False) or proj.weight.shape[0] != out:
            return False
        if proj.weight.device != x.device or proj.weight.dtype != x.dtype:
            return False
    return all(
        type(p) is torch.nn.Parameter and p.device == x.device and p.dtype == x.dtype and p.is_contiguous()
        for p in (layer.norm_query.weight, layer.norm_key.weight, layer.norm_conv.weight, conv.weight)
    )


def liger_qwen4_exp_engram_forward(self, hidden_states, input_ids, past_key_values=None, conv_mask=None, **kwargs):
    if kwargs.get("cache_position") is None:
        kwargs.pop("cache_position", None)
    past_key_values = _resolve_cache(past_key_values, kwargs)
    if (
        past_key_values is not None
        or kwargs.keys() - _PLE_TRAINER_KWARGS
        or not _can_fuse_engram(self, hidden_states, input_ids, conv_mask)
    ):
        # Only strip trainer metadata unsupported by the installed PLE.
        for key in _PLE_IGNORED_KWARGS:
            kwargs.pop(key, None)
        return self._liger_qwen4_exp_native_forward(
            hidden_states, input_ids, past_key_values, conv_mask=conv_mask, **kwargs
        )
    return liger_engram(self, hidden_states, input_ids, conv_mask, **kwargs)


def _can_use_liger_hyper_connection(module, runtime_tensor):
    if not runtime_tensor.is_cuda or is_hip():
        return False
    runtime_device = runtime_tensor.device
    execution_device = getattr(getattr(module, "_hf_hook", None), "execution_device", None)
    if execution_device is not None and torch.device(execution_device) != runtime_device:
        return False
    return all(parameter.device == runtime_device for parameter in module.parameters()) and all(
        buffer.device == runtime_device for buffer in module.buffers()
    )


def _uses_liger_hyper_connection(module, runtime_tensor):
    current_forward = getattr(module.forward, "__func__", module.forward)
    # Hooks must observe native injection weights, not the decoder's internal raw logits.
    return (
        current_forward is liger_qwen4_exp_gated_residual_forward
        and not _has_module_hooks(module)
        and _can_use_liger_hyper_connection(module, runtime_tensor)
    )


def liger_qwen4_exp_gated_residual_forward(self, hyper_input, *, return_write_logits=False):
    """Run the Qwen4Exp feature-wise HyperConnection pre-mix.

    The Group RMSNorm fusion reuses normalized activations across the
    HyperConnection consumers. Its backward combines consumer gradients
    before running the RMSNorm gradient kernel.
    """
    if not _can_use_liger_hyper_connection(self, hyper_input):
        if return_write_logits:
            raise RuntimeError(
                "return_write_logits=True requires the Qwen4Exp Liger HyperConnection path on the input's "
                "NVIDIA CUDA device. The decoder must fall back before requesting raw write logits."
            )
        return self._liger_qwen4_exp_native_forward(hyper_input)

    return liger_gated_residual(self, hyper_input, return_write_logits=return_write_logits)


def _decoder_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    conv_mask=None,
    past_key_values=None,
    ple_input_ids=None,
    **kwargs,
):
    """HF-equivalent decoder forward with specialized Qwen4 hyper-connection post-injection kernels."""
    past_key_values = _resolve_cache(past_key_values, kwargs)
    cache_kwargs = {"cache" if _MODERN_CACHE else "past_key_values": past_key_values}
    if not (
        _uses_liger_hyper_connection(self.attn_hyper_connection, hidden_states)
        and _uses_liger_hyper_connection(self.mlp_hyper_connection, hidden_states)
    ):
        native = self._liger_qwen4_exp_native_forward
        # The replacement has already scheduled replay on modern HF.
        if _CHECKPOINTS_FORWARD and hasattr(native, "__wrapped__"):
            native = native.__wrapped__.__get__(self, type(self))
        return native(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            **cache_kwargs,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )

    if self.ple is not None:
        hidden_states = hidden_states + self.ple(
            hidden_states,
            ple_input_ids,
            past_key_values,
            conv_mask=conv_mask,
            **(kwargs if _PLE_TAKES_KWARGS else {}),
        )

    hidden_states, hyper_input, write_logits = self.attn_hyper_connection(
        hidden_states,
        return_write_logits=True,
    )
    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states,
            **({"cache": past_key_values} if _MODERN_CACHE else {"cache_params": past_key_values}),
            attention_mask=conv_mask,
            **kwargs,
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states,
            position_embeddings,
            attention_mask=attention_mask,
            **cache_kwargs,
            **kwargs,
        )
    hidden_states = LigerGatedResidualWriteFunction.apply(
        hidden_states,
        hyper_input,
        write_logits,
    )

    hidden_states, hyper_input, write_logits = self.mlp_hyper_connection(
        hidden_states,
        return_write_logits=True,
    )
    hidden_states = self.mlp(hidden_states)
    return LigerGatedResidualWriteFunction.apply(
        hidden_states,
        hyper_input,
        write_logits,
    )


@wraps(_decoder_forward)
def liger_qwen4_exp_decoder_layer_forward(self, *args, **kwargs):
    if not (self.training and getattr(self, "gradient_checkpointing", False)) or (
        _CHECKPOINTS_FORWARD and not torch.is_grad_enabled()
    ):
        return _decoder_forward(self, *args, **kwargs)

    # HF's __call__ only clears its own keyword, not positional caches or aliases.
    changed = []
    if kwargs.get("use_cache"):
        kwargs["use_cache"] = False
        changed.append("`use_cache=False`")
    if not self._can_checkpoint_with_cache:
        if len(args) > 4 and args[4] is not None:
            args = (*args[:4], None, *args[5:])
            changed.append("`cache=None`")
        for name in ("cache", "past_key_values"):
            if kwargs.get(name) is not None:
                kwargs[name] = None
                changed.append(f"`{name}=None`")
    if changed:
        logger.warning_once(
            f"Caching is incompatible with gradient checkpointing in {type(self).__name__}. "
            f"Setting {', '.join(changed)}."
        )
    # HF wraps subclasses (including FSDP2) again. Only the outermost forward
    # schedules replay; a direct instance patch shadows the class wrapper.
    if _CHECKPOINTS_FORWARD and (
        type(self).forward is liger_qwen4_exp_decoder_layer_forward
        or "_liger_qwen4_exp_native_forward" in self.__dict__
    ):
        return self._gradient_checkpointing_func(partial(_decoder_forward, self, **kwargs), *args)
    return _decoder_forward(self, *args, **kwargs)
