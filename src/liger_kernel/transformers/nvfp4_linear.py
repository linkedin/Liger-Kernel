import torch
import torch.nn as nn

from liger_kernel.ops import LigerNVFP4LinearFunction
from liger_kernel.ops.nvfp4_linear import dequantize_nvfp4
from liger_kernel.ops.nvfp4_linear import quantize_nvfp4


class LigerNVFP4Linear(nn.Module):
    """
    Frozen NVFP4 linear layer (weight-only, W4A16) for adapter / LoRA training on an
    NVFP4-quantized base model.

    The weight stays packed in the ModelOpt NVFP4 layout (``weight`` uint8 [N, K/2],
    ``weight_scale`` float8_e4m3fn [N, K/16], ``weight_scale_2`` float32) and is
    decoded tile by tile inside the GEMM, so the dense weight is never materialized.
    The layer computes ``x @ W.T (+ bias)`` and backpropagates to ``x`` (and to
    ``bias`` if it requires grad); ``W`` is frozen and gets no gradient.

    Use :meth:`from_packed` with tensors from a ModelOpt NVFP4 checkpoint, or
    :meth:`from_linear` to quantize an existing ``nn.Linear``.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False, device=None, dtype=None):
        super().__init__()
        if in_features % 16:
            raise ValueError(f"in_features must be a multiple of 16 for NVFP4, got {in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.zeros(out_features, in_features // 2, dtype=torch.uint8, device=device))
        self.register_buffer(
            "weight_scale",
            torch.zeros(out_features, in_features // 16, dtype=torch.float8_e4m3fn, device=device),
        )
        self.register_buffer("weight_scale_2", torch.ones((), dtype=torch.float32, device=device))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_packed(cls, weight, weight_scale, weight_scale_2, bias=None):
        out_features, in_features = weight.shape[0], weight.shape[1] * 2
        layer = cls(in_features, out_features, bias=bias is not None, device=weight.device)
        layer.weight.copy_(weight)
        layer.weight_scale.copy_(weight_scale)
        layer.weight_scale_2.copy_(weight_scale_2.reshape(()))
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        return layer

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear):
        """Quantize a dense ``nn.Linear`` to NVFP4 (round to nearest, ModelOpt scaling)."""
        packed = quantize_nvfp4(linear.weight.detach())
        return cls.from_packed(*packed, bias=linear.bias)

    def dequantize(self, dtype=torch.float32):
        return dequantize_nvfp4(self.weight, self.weight_scale, self.weight_scale_2, dtype=dtype)

    def forward(self, x):
        return LigerNVFP4LinearFunction.apply(x, self.weight, self.weight_scale, self.weight_scale_2, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, nvfp4"
