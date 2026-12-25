"""Compose grouped normalization, feature mixing and optional residual injection."""

import torch
import torch.nn.functional as F

from liger_kernel.ops import LigerGatedResidualReadFunction
from liger_kernel.ops.gated_residual import LigerGroupRMSNormFusedFunction
from liger_kernel.ops.gated_residual import _GroupRMSNormWriteProjectionFunction
from liger_kernel.transformers.rms_norm import LigerGroupRMSNorm

_TORCH_LINEAR_FORWARD = torch.nn.Linear.forward
_HOOK_TYPES = ("forward_pre", "forward", "backward_pre", "backward")


def _has_global_hooks():
    return any(getattr(torch.nn.modules.module, f"_global_{kind}_hooks", None) for kind in _HOOK_TYPES)


def _has_module_hooks(module, *, include_global=True):
    return (include_global and _has_global_hooks()) or any(
        getattr(module, f"_{kind}_hooks", None) for kind in _HOOK_TYPES
    )


# Older Dynamo versions cannot compare __qualname__ directly during tracing.
@torch.compiler.assume_constant_result
def _forward_qualname(fn):
    return getattr(fn, "__qualname__", None)


def _can_read_linear_weight(module, *, include_global=True):
    if type(module) is not torch.nn.Linear or module.bias is not None:
        return False
    forward = type(module).forward
    # Identity detects replacements after import; metadata also rejects ordinary
    # replacements and functools.wraps wrappers installed before import.
    if (
        "forward" in module.__dict__
        or forward is not _TORCH_LINEAR_FORWARD
        or getattr(forward, "__module__", None) != torch.nn.Linear.__module__
        or _forward_qualname(forward) != "Linear.forward"
        or hasattr(forward, "__wrapped__")
    ):
        return False
    if hasattr(module, "_hf_hook") or hasattr(module, "_old_forward"):
        return False
    if _has_module_hooks(module, include_global=include_global):
        return False
    return type(module.weight) is torch.nn.Parameter and module.weight.layout == torch.strided


def _can_fuse_group_rms_norm(module, hidden_size, n_groups, *, include_global=True):
    """Direct-read only an unwrapped Liger norm whose module call has no hooks."""
    if (
        not getattr(module, "_liger_rms_norm_supports_grouped", False)
        or getattr(module, "group_size", None) != hidden_size
        or getattr(module, "offset", None) != 1.0
        or getattr(module, "casting_mode", None) != "gemma"
        or getattr(module, "in_place", None) is not False
        or getattr(module, "row_mode", None) is not None
    ):
        return False
    # Dynamo can compare the class function directly, but not a bound method's
    # __func__. Instance patches override the class forward in __dict__.
    forward = vars(module).get("forward", type(module).forward)
    if getattr(forward, "__func__", forward) is not LigerGroupRMSNorm.forward:
        return False
    if hasattr(module, "_hf_hook") or hasattr(module, "_old_forward"):
        return False
    if hasattr(module, "parametrizations") and len(module.parametrizations) != 0:
        return False
    if _has_module_hooks(module, include_global=include_global):
        return False
    weight = getattr(module, "weight", None)
    return (
        type(weight) is torch.nn.Parameter
        and weight.layout == torch.strided
        and weight.shape == (n_groups * hidden_size,)
    )


def liger_gated_residual(self, hyper_input, *, return_write_logits=False):
    """Read streams and return either injection weights or internal write logits."""
    expected_features = self.hc_count * self.hidden_size
    if hyper_input.shape[-1] != expected_features:
        raise ValueError(f"Expected {expected_features} hyper-connection features, got {hyper_input.shape[-1]}.")
    n_groups = self.hc_count
    # In-place projection pre-hooks need one shared tensor, not views from a custom autograd function.
    pre_hooks = self.input_mix_weight_down._forward_pre_hooks or getattr(
        self.block_inject_weight, "_forward_pre_hooks", None
    )
    if pre_hooks or not _can_fuse_group_rms_norm(self.hc_norm, self.hidden_size, n_groups):
        normalized = self.hc_norm(hyper_input)
        if pre_hooks and getattr(self.hc_norm, "group_size", None) is None and normalized.requires_grad:
            normalized = normalized.clone()
        norm_for_down = norm_for_write = norm_for_pre = normalized
    else:
        weight = self.hc_norm.weight
        eps = getattr(self.hc_norm, "eps", None)
        if eps is None:
            eps = getattr(self.hc_norm, "variance_epsilon", 1e-6)
        offset = getattr(self.hc_norm, "offset", 1.0)
        casting_mode = getattr(self.hc_norm, "casting_mode", "gemma")
        if (
            return_write_logits
            and hyper_input.dtype == torch.bfloat16
            and _can_read_linear_weight(self.block_inject_weight)
            and (torch.is_autocast_enabled() or self.block_inject_weight.weight.dtype == hyper_input.dtype)
        ):
            norm_for_down, norm_for_pre, write_logits, hyper_input = _GroupRMSNormWriteProjectionFunction.apply(
                hyper_input,
                weight,
                self.block_inject_weight.weight,
                eps,
                offset,
                casting_mode,
                n_groups,
                True,
            )
            norm_for_write = None
        else:
            norm_for_down, norm_for_write, norm_for_pre = LigerGroupRMSNormFusedFunction.apply(
                hyper_input, weight, eps, offset, casting_mode, n_groups
            )

        # Autograd accumulated the former eager path as (read + write) + down.
        # Swap the shared views to preserve that BF16 order without copying.
        if n_groups != 4:
            norm_for_down, norm_for_pre = norm_for_pre, norm_for_down

    input_mix_hidden = F.silu(self.input_mix_weight_down(norm_for_down) / n_groups)
    input_mix_logits = self.input_mix_weight_up(input_mix_hidden)
    mixed_input = LigerGatedResidualReadFunction.apply(
        input_mix_logits,
        norm_for_pre,
        n_groups,
    )
    if self.block_inject_weight is None:
        if return_write_logits:
            raise RuntimeError(
                "return_write_logits=True requires block_inject_weight (Qwen4Exp GatedResidual must use combine mode)."
            )
        return mixed_input
    if norm_for_write is not None:
        write_logits = self.block_inject_weight(norm_for_write) / n_groups
    if return_write_logits:
        return mixed_input, hyper_input, write_logits
    injection_weights = 2 * torch.sigmoid(write_logits)
    return mixed_input, hyper_input, injection_weights
