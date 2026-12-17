import os

from typing import Optional

import torch
import torch.nn as nn

from liger_kernel.ops import LigerNVFP4LinearFunction
from liger_kernel.ops.nvfp4_linear import dequantize_nvfp4
from liger_kernel.ops.nvfp4_linear import quantize_nvfp4
from liger_kernel.ops.nvfp4_native import LigerNVFP4NativeLinearFunction
from liger_kernel.ops.nvfp4_native import native_nvfp4_shape_ok
from liger_kernel.ops.nvfp4_native import native_nvfp4_supported
from liger_kernel.ops.nvfp4_native import prepare_native_weights


class LigerNVFP4Linear(nn.Module):
    """
    Frozen NVFP4 linear layer for adapter / LoRA training on an
    NVFP4-quantized base model.

    The weight stays packed in the ModelOpt NVFP4 layout (``weight`` uint8 [N, K/2],
    ``weight_scale`` float8_e4m3fn [N, K/16], ``weight_scale_2`` float32) and is
    decoded tile by tile inside the GEMM, so the dense weight is never materialized.
    The layer computes ``x @ W.T (+ bias)`` and backpropagates to ``x`` (and to
    ``bias`` if it requires grad); ``W`` is frozen and gets no gradient.

    Use :meth:`from_packed` with tensors from a ModelOpt NVFP4 checkpoint, or
    :meth:`from_linear` to quantize an existing ``nn.Linear``.

    ``native_fp4`` selects the NVFP4 tensor-core path (W4A4) on datacenter Blackwell
    (sm_100 / sm_103): activations and output gradients are quantized to NVFP4 on the fly
    and multiplied with cuBLAS block-scaled FP4 GEMMs, and W^T is requantized once (cached,
    +0.56 bytes per weight) for the input gradient. ``None`` (default) turns it on where the
    hardware supports it, unless ``LIGER_NVFP4_NATIVE=0``. ``False`` keeps the 16-bit
    activation (W4A16) Triton path on every GPU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device=None,
        dtype=None,
        native_fp4: Optional[bool] = None,
    ):
        super().__init__()
        self.native_fp4 = native_fp4
        self._native_cache = None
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
    def from_packed(cls, weight, weight_scale, weight_scale_2, bias=None, native_fp4: Optional[bool] = None):
        out_features, in_features = weight.shape[0], weight.shape[1] * 2
        layer = cls(in_features, out_features, bias=bias is not None, device=weight.device, native_fp4=native_fp4)
        layer.weight.copy_(weight)
        layer.weight_scale.copy_(weight_scale)
        layer.weight_scale_2.copy_(weight_scale_2.reshape(()))
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        return layer

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, native_fp4: Optional[bool] = None):
        """Quantize a dense ``nn.Linear`` to NVFP4 (round to nearest, ModelOpt scaling)."""
        packed = quantize_nvfp4(linear.weight.detach())
        return cls.from_packed(*packed, bias=linear.bias, native_fp4=native_fp4)

    def dequantize(self, dtype=torch.float32):
        return dequantize_nvfp4(self.weight, self.weight_scale, self.weight_scale_2, dtype=dtype)

    def _use_native(self, x) -> bool:
        if self.native_fp4 is False or not x.is_cuda:
            return False
        if self.native_fp4 is None and os.environ.get("LIGER_NVFP4_NATIVE", "1").lower() in ("0", "false", "no"):
            return False
        ok = native_nvfp4_supported(x.device) and native_nvfp4_shape_ok(self.out_features, self.in_features)
        if self.native_fp4 and not ok:
            raise RuntimeError(
                "native_fp4=True needs an sm_100/sm_103 GPU, a torch with float4_e2m1fn_x2, and "
                f"in/out features divisible by 32 (got {self.in_features}x{self.out_features})"
            )
        return ok

    def _native_weights(self):
        key = (self.weight.data_ptr(), self.weight_scale.data_ptr(), self.weight._version)
        if self._native_cache is None or self._native_cache[0] != key:
            self._native_cache = (key, prepare_native_weights(self.weight, self.weight_scale, self.weight_scale_2))
        return self._native_cache[1]

    def forward(self, x):
        if self._use_native(x):
            w_scale_sw, wt_q, wt_s, wt_g = self._native_weights()
            return LigerNVFP4NativeLinearFunction.apply(
                x, self.weight, w_scale_sw, self.weight_scale_2, wt_q, wt_s, wt_g, self.bias
            )
        return LigerNVFP4LinearFunction.apply(x, self.weight, self.weight_scale, self.weight_scale_2, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, nvfp4, native_fp4={self.native_fp4}"
