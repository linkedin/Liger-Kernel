import torch
import torch.nn as nn
import torch.nn.functional as F

from liger_kernel.ops.mxfp8 import MX_BLOCK
from liger_kernel.ops.mxfp8 import LigerMXFP8LinearFunction
from liger_kernel.ops.mxfp8 import LigerMXFP8SwiGLUMLPFunction
from liger_kernel.ops.mxfp8 import mxfp8_supported


def _mx_shapes_ok(*dims):
    return all(d % MX_BLOCK == 0 for d in dims)


def _use_mxfp8(x, *dims):
    return (
        x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and _mx_shapes_ok(*dims) and mxfp8_supported(x.device)
    )


class LigerMXFP8Linear(nn.Linear):
    """Drop-in ``nn.Linear`` that trains with MXFP8 GEMMs on Blackwell (sm_100 / sm_103 / sm_120).

    Weights stay in their original precision (master weights); they and the activations are
    quantized to MXFP8 on the fly. Falls back to ``F.linear`` when MXFP8 is unavailable or a
    dimension is not a multiple of 32.
    """

    def forward(self, x):
        if not _use_mxfp8(x, self.in_features, self.out_features):
            return F.linear(x, self.weight, self.bias)
        return LigerMXFP8LinearFunction.apply(x, self.weight, self.bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "LigerMXFP8Linear":
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        new.in_features = linear.in_features
        new.out_features = linear.out_features
        new.weight = linear.weight
        new.bias = linear.bias
        return new


class LigerMXFP8SwiGLUMLP(nn.Module):
    """LLaMA-style SwiGLU MLP trained in MXFP8 with fused SwiGLU<->FP8 casts.

    Same parameters and state-dict keys as :class:`liger_kernel.transformers.LigerSwiGLUMLP`.
    """

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        if config.hidden_act not in ["silu", "swish"]:
            raise ValueError(f"Activation function {config.hidden_act} not supported.")

    def forward(self, x):
        if not _use_mxfp8(x, self.hidden_size, self.intermediate_size):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return LigerMXFP8SwiGLUMLPFunction.apply(x, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight)


def _is_silu(mlp) -> bool:
    act = getattr(mlp, "act_fn", None)
    if act is not None:
        return isinstance(act, nn.SiLU) or type(act).__name__ in ("SiLU", "SiLUActivation")
    config = getattr(mlp, "config", None)
    return getattr(config, "hidden_act", None) in ("silu", "swish")


def _is_swiglu_mlp(module) -> bool:
    projs = [getattr(module, name, None) for name in ("gate_proj", "up_proj", "down_proj")]
    return (
        all(isinstance(p, nn.Linear) and p.bias is None for p in projs)
        and projs[0].weight.shape == projs[1].weight.shape
        and _is_silu(module)
    )


def _mxfp8_mlp_from(mlp) -> LigerMXFP8SwiGLUMLP:
    new = LigerMXFP8SwiGLUMLP.__new__(LigerMXFP8SwiGLUMLP)
    nn.Module.__init__(new)
    new.config = getattr(mlp, "config", None)
    new.hidden_size = mlp.gate_proj.in_features
    new.intermediate_size = mlp.gate_proj.out_features
    new.gate_proj, new.up_proj, new.down_proj = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    return new


def apply_liger_mxfp8(
    model: nn.Module,
    mlp: bool = True,
    linear: bool = True,
    skip_modules=("lm_head", "router", "gate", "score", "classifier"),
) -> nn.Module:
    """Switch a model's transformer GEMMs to MXFP8 training, in place.

    On Blackwell (B200, B300/GB300, RTX 50xx) MXFP8 tensor cores run at twice the bf16 rate, so
    bf16 GEMMs leave half the chip idle. This keeps the parameters (master weights) and module
    names untouched and only changes how the matmuls run:

    * SwiGLU MLPs (``gate_proj`` / ``up_proj`` / ``down_proj`` with SiLU, no bias) become
      :class:`LigerMXFP8SwiGLUMLP`, with the SwiGLU fused into the FP8 casts.
    * Remaining ``nn.Linear`` layers (attention projections) become :class:`LigerMXFP8Linear`.

    Modules with a name component equal to one of ``skip_modules`` (and their children) stay in
    their original precision: the LM head (Liger's fused linear cross entropy handles it) and MoE
    routers, which are small and precision-sensitive. Layers with a dimension that is not a
    multiple of 32, and every layer on hardware without MXFP8, keep running in bf16.
    """

    skip = set(skip_modules)

    def skipped(name):
        return any(part in skip for part in name.split("."))

    if mlp:
        for name, module in list(model.named_modules()):
            if skipped(name) or isinstance(module, LigerMXFP8SwiGLUMLP) or not _is_swiglu_mlp(module):
                continue
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, _mxfp8_mlp_from(module))

    if linear:
        for name, module in list(model.named_modules()):
            if type(module) is not nn.Linear or skipped(name):
                continue
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            if isinstance(parent, LigerMXFP8SwiGLUMLP):
                continue
            setattr(parent, child, LigerMXFP8Linear.from_linear(module))
    return model
