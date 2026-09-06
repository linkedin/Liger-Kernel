import inspect
import logging

from transformers import AutoConfig
from transformers import AutoModelForCausalLM

from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN
from liger_kernel.transformers.monkey_patch import _apply_liger_kernel

logger = logging.getLogger(__name__)


def _get_model_config(model_dir, **model_init_kwargs):
    config = AutoConfig.from_pretrained(model_dir, **model_init_kwargs)
    return config


def _get_causal_lm_patch_model_type(config):
    # The released Qwen4Exp checkpoint has a composite config. HF's causal-LM
    # loader selects its text config; use the same type for patch dispatch only,
    # leaving checkpoint/config loading to HF.
    if config.model_type == "qwen4_exp":
        return config.get_text_config().model_type
    return config.model_type


def _filter_apply_liger_kernel_kwargs(model_type, kwargs):
    """Drop the kwargs that were consumed by the apply_liger_kernel_to_* function.

    Model types without a Liger patching function are skipped by
    ``_apply_liger_kernel``, so none of the kwargs were consumed and all of them
    belong to the underlying AutoModel call.
    """
    apply_fn = MODEL_TYPE_TO_APPLY_LIGER_FN.get(model_type)
    if apply_fn is None:
        return dict(kwargs)

    apply_fn_signature = inspect.signature(apply_fn)
    return {key: value for key, value in kwargs.items() if key not in apply_fn_signature.parameters}


class AutoLigerKernelForCausalLM(AutoModelForCausalLM):
    """
    This class is a drop-in replacement for AutoModelForCausalLM that applies the Liger Kernel to the model
    if applicable.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        model_config = _get_model_config(pretrained_model_name_or_path, **kwargs)

        # Determine the model type and apply the Liger Kernel if applicable
        # Note: _apply_liger_kernel will only pass relevant kwargs to the apply_liger_kernel_to_* function
        model_type = _get_causal_lm_patch_model_type(model_config)

        _apply_liger_kernel(model_type, **kwargs)

        # Filter out kwargs that were passed to the apply_liger_* function, which will cause
        # model initialization errors otherwise
        applicable_kwargs = _filter_apply_liger_kernel_kwargs(model_type, kwargs)

        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **applicable_kwargs)

    @classmethod
    def from_config(cls, config, **kwargs):
        model_type = getattr(config, "model_type", None)
        if not model_type:
            logger.info("Model type could not be determined from model config. No Liger kernels will be applied.")
            return super().from_config(config, **kwargs)
        model_type = _get_causal_lm_patch_model_type(config)

        _apply_liger_kernel(model_type, **kwargs)

        # Filter out kwargs that were passed to the apply_liger_* function, which will cause
        # model initialization errors otherwise
        applicable_kwargs = _filter_apply_liger_kernel_kwargs(model_type, kwargs)

        return super().from_config(config, **applicable_kwargs)
