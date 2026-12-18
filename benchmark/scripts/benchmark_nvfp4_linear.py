import os

import torch
import torch.nn as nn

from benchmark_model_configs import MODEL_REGISTRY
from benchmark_model_configs import build_model_config_sweep
from benchmark_model_configs import build_token_length_sweep
from benchmark_model_configs import get_benchmark_model_config
from utils import SingleBenchmarkRunInput
from utils import build_memory_bench_fn
from utils import build_speed_bench_fn
from utils import parse_benchmark_script_args
from utils import run_benchmarks

from liger_kernel.ops.nvfp4_linear import dequantize_nvfp4
from liger_kernel.ops.nvfp4_native import native_nvfp4_supported
from liger_kernel.transformers.nvfp4_linear import LigerNVFP4Linear
from liger_kernel.utils import infer_device

device = infer_device()


class _DequantizeLinear(nn.Module):
    """Baseline: dequantize the NVFP4 weight to bf16 on every call, then F.linear."""

    def __init__(self, base: LigerNVFP4Linear):
        super().__init__()
        self.base = base

    def forward(self, x):
        w = dequantize_nvfp4(self.base.weight, self.base.weight_scale, self.base.weight_scale_2, dtype=x.dtype)
        return nn.functional.linear(x, w)


def _to_fp8(t):
    scale = t.abs().amax().float().clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max
    return (t.float() / scale).to(torch.float8_e4m3fn), scale


class _FP8LinearFunction(torch.autograd.Function):
    """Baseline: per-tensor FP8 (e4m3, current scaling) GEMMs for forward and input grad."""

    @staticmethod
    def forward(ctx, x, w_fp8, w_scale, wt_fp8, wt_scale):
        x2d = x.reshape(-1, x.shape[-1])
        x_fp8, x_scale = _to_fp8(x2d)
        y = torch._scaled_mm(x_fp8, w_fp8.t(), x_scale, w_scale, out_dtype=x.dtype)
        ctx.save_for_backward(wt_fp8, wt_scale)
        ctx.x_shape = x.shape
        return y.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dy):
        wt_fp8, wt_scale = ctx.saved_tensors
        dy_fp8, dy_scale = _to_fp8(dy.reshape(-1, dy.shape[-1]))
        dx = torch._scaled_mm(dy_fp8, wt_fp8.t(), dy_scale, wt_scale, out_dtype=dy.dtype)
        return dx.view(ctx.x_shape), None, None, None, None


class _FP8Linear(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w_fp8, self.w_scale = _to_fp8(w)
        self.wt_fp8, self.wt_scale = _to_fp8(w.t().contiguous())

    def forward(self, x):
        return _FP8LinearFunction.apply(x, self.w_fp8, self.w_scale, self.wt_fp8, self.wt_scale)


def setup_nvfp4_linear(input: SingleBenchmarkRunInput):
    """Frozen up-projection (hidden -> intermediate), input grad only (adapter training)."""
    cfg = input.extra_benchmark_config
    if isinstance(input.x, str):
        model_cfg = MODEL_REGISTRY[input.x]
        seq_len = cfg["seq_len"]
        hidden_size = model_cfg.hidden_size
        intermediate_size = model_cfg.intermediate_size
    else:
        seq_len = input.x
        hidden_size = cfg["hidden_size"]
        intermediate_size = cfg["intermediate_size"]
    dtype = torch.bfloat16

    x = torch.randn(cfg["bsz"], seq_len, hidden_size, device=device, dtype=dtype, requires_grad=True)
    dense = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
    nvfp4 = LigerNVFP4Linear.from_linear(dense, native_fp4=input.kernel_provider == "liger_native")
    # "liger" is the W4A16 path with the default dispatch (fused decode GEMM for short
    # batches, Triton dequantize + cuBLAS for long ones); "liger_fused" forces the fused
    # kernels; "liger_native" is the NVFP4 tensor-core path (W4A4, sm_100 / sm_103).
    os.environ["LIGER_NVFP4_FUSED_MAX_M"] = str(1 << 30) if input.kernel_provider == "liger_fused" else "256"
    if input.kernel_provider in ("liger", "liger_fused", "liger_native"):
        layer = nvfp4
    elif input.kernel_provider == "torch_fp8":
        layer = _FP8Linear(nvfp4.dequantize(torch.float32))
    elif input.kernel_provider == "torch_dequant":
        layer = _DequantizeLinear(nvfp4)
    elif input.kernel_provider == "torch_bf16":
        dense.weight.data = nvfp4.dequantize(dtype)
        layer = dense
    else:
        raise ValueError(f"Invalid provider: {input.kernel_provider} for NVFP4 linear")
    layer.requires_grad_(False)
    return x, layer


if __name__ == "__main__":
    args = parse_benchmark_script_args()

    if args.sweep_mode == "model_config":
        common_configs = build_model_config_sweep(
            kernel_name="nvfp4_linear",
            setup_fn=setup_nvfp4_linear,
            model_keys=["hidden_size", "intermediate_size"],
            probe_provider="torch_bf16",
            extra_configs={"bsz": 1},
            probe_dim="T",
            bt=args.bt,
            overwrite=args.overwrite,
        )
    else:
        model = get_benchmark_model_config(args.model)
        common_configs = build_token_length_sweep(
            kernel_name="nvfp4_linear",
            probe_x=1024,
            model=model,
            setup_fn=setup_nvfp4_linear,
            model_keys=["hidden_size", "intermediate_size"],
            extra_configs={"bsz": 1},
            scale_dim="T",
            x_label="sequence length",
            probe_provider="torch_bf16",
            overwrite=args.overwrite,
        )

    common_configs["kernel_providers"] = ["liger", "liger_fused", "torch_dequant", "torch_bf16"]
    if native_nvfp4_supported():
        common_configs["kernel_providers"] += ["liger_native", "torch_fp8"]

    run_benchmarks(
        bench_test_fn=build_speed_bench_fn(setup_nvfp4_linear),
        kernel_operation_modes=["forward", "backward", "full"],
        metric_name="speed",
        metric_unit="ms",
        **common_configs,
    )
    run_benchmarks(
        bench_test_fn=build_memory_bench_fn(setup_nvfp4_linear),
        kernel_operation_modes=["full"],
        metric_name="memory",
        metric_unit="MB",
        **common_configs,
    )
