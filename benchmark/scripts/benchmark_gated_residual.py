"""Gated Residual and Group RMSNorm operator benchmarks."""

import gc
import os
import sys

from types import MethodType

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from benchmark_model_configs import MODEL_REGISTRY
from benchmark_model_configs import QWEN4_EXP
from benchmark_model_configs import build_model_config_sweep
from benchmark_model_configs import build_token_length_sweep
from benchmark_model_configs import get_benchmark_model_config
from test.transformers.test_gated_residual import gated_residual_read_ref
from test.transformers.test_gated_residual import gated_residual_write_ref
from test.transformers.test_gated_residual import group_rms_norm_ref
from test.transformers.test_gated_residual import sum_three_grads
from utils import QUANTILES
from utils import SingleBenchmarkRunInput
from utils import SingleBenchmarkRunOutput
from utils import parse_benchmark_script_args
from utils import run_benchmarks

from liger_kernel.ops.gated_residual import LigerGroupRMSNormFusedFunction
from liger_kernel.ops.gated_residual import _GroupRMSNormWriteProjectionFunction
from liger_kernel.transformers.functional import liger_gated_residual_read
from liger_kernel.transformers.functional import liger_gated_residual_write
from liger_kernel.transformers.monkey_patch import _patch_qwen4_exp_rms_norm_module
from liger_kernel.utils import infer_device

device = infer_device()

_MODEL_KEYS = ["name"]
_GROUP_RMS_NORM_CASES = ("group_rms_norm_fused_backward", "group_rms_norm_write_projection")
_ALL_CASES = ("gated_residual_write", "gated_residual_read", "qwen4_exp_gated_residual", *_GROUP_RMS_NORM_CASES)


def _resolve_model_and_seq_len(input: SingleBenchmarkRunInput):
    cfg = input.extra_benchmark_config
    if isinstance(input.x, str):
        return MODEL_REGISTRY[input.x], cfg["seq_len"]
    return MODEL_REGISTRY[cfg["name"]], int(input.x)


def _setup_operator(input: SingleBenchmarkRunInput):
    torch.manual_seed(42)
    model, seq_len = _resolve_model_and_seq_len(input)
    cfg = input.extra_benchmark_config
    # Shared sweep probing runs before the safe benchmark batch size is attached.
    batch_size = cfg.get("bsz", 1)
    provider = input.kernel_provider
    sub_kernel = cfg["sub_kernel"]
    if sub_kernel in _GROUP_RMS_NORM_CASES and provider not in ("liger_rms_norm", "liger"):
        raise ValueError(f"{sub_kernel} providers must be 'liger_rms_norm' or 'liger', got {provider!r}.")
    hidden_size = model.hidden_size
    hc_count = model.hc_count if model.hc_count is not None else QWEN4_EXP.hc_count
    dtype = model.dtype
    backward_fn = None

    if sub_kernel == "gated_residual_write":
        block_output = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype, requires_grad=True)
        residual = torch.randn(
            batch_size, seq_len, hc_count * hidden_size, device=device, dtype=dtype, requires_grad=True
        )
        write_logits = torch.randn(batch_size, seq_len, hc_count, device=device, dtype=dtype, requires_grad=True)
        fn = liger_gated_residual_write if provider == "liger" else gated_residual_write_ref
        fwd_fn = lambda: fn(block_output, residual, write_logits)
        grad_tensors = [block_output, residual, write_logits]
    elif sub_kernel == "gated_residual_read":
        shape = (batch_size, seq_len, hc_count * hidden_size)
        mix_logits = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        normalized_input = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        fn = liger_gated_residual_read if provider == "liger" else gated_residual_read_ref
        fwd_fn = lambda: fn(mix_logits, normalized_input, hc_count)
        grad_tensors = [mix_logits, normalized_input]
    elif sub_kernel == "qwen4_exp_gated_residual":
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextGatedResidual

        from liger_kernel.transformers.model.qwen4_exp import liger_qwen4_exp_gated_residual_forward

        shape = (batch_size, seq_len, hc_count * hidden_size)
        config = Qwen4ExpTextConfig(
            hidden_size=hidden_size,
            hc_count=hc_count,
            rms_norm_eps=model.rms_norm_eps,
        )
        module = Qwen4ExpTextGatedResidual(config, use_combine=True).to(device, dtype)
        hyper_input = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        # Precompute the block output to exclude attention and MLP time.
        block_output = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype, requires_grad=True)
        grad_mixed = torch.randn_like(block_output)
        grad_written = torch.randn_like(hyper_input)
        grad_tensors = [hyper_input, block_output, *module.parameters()]

        if provider == "liger":
            _patch_qwen4_exp_rms_norm_module(module.hc_norm)
            module.forward = MethodType(liger_qwen4_exp_gated_residual_forward, module)
            if dtype == torch.bfloat16:
                # Only the fused projection returns the residual and logits from the same autograd node.
                _, residual, write_logits = module(hyper_input, return_write_logits=True)
                if residual.grad_fn is None or residual.grad_fn is not write_logits.grad_fn:
                    raise RuntimeError("Expected Group RMSNorm with write projection dispatch")
                del _, residual, write_logits

            def fwd_fn():
                mixed_input, residual, write_logits = module(hyper_input, return_write_logits=True)
                return mixed_input, liger_gated_residual_write(block_output, residual, write_logits)

        else:

            def fwd_fn():
                mixed_input, residual, injection_weights = module(hyper_input)
                injection = block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
                return mixed_input, residual + injection.flatten(-2)

        def backward_fn(outputs, retain_graph):
            torch.autograd.backward(outputs, (grad_mixed, grad_written), retain_graph=retain_graph)
    elif sub_kernel == "group_rms_norm_fused_backward":
        shape = (batch_size * seq_len, hc_count * hidden_size)
        hyper_input = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        rms_weight = (torch.randn(shape[-1], device=device, dtype=dtype) * 0.02).requires_grad_(True)
        grads = [torch.randn_like(hyper_input) for _ in range(3)]
        grad_tensors = [hyper_input, rms_weight]
        if provider == "liger":
            fwd_fn = lambda: LigerGroupRMSNormFusedFunction.apply(
                hyper_input, rms_weight, model.rms_norm_eps, 1.0, "gemma", hc_count
            )

            def backward_fn(outputs, retain_graph):
                torch.autograd.backward(outputs, grads, retain_graph=retain_graph)

        else:
            fwd_fn = lambda: group_rms_norm_ref(hyper_input, rms_weight, model.rms_norm_eps, 1.0, "gemma", hc_count)

            def backward_fn(output, retain_graph):
                output.backward(sum_three_grads(*grads), retain_graph=retain_graph)

    elif sub_kernel == "group_rms_norm_write_projection":
        shape = (batch_size * seq_len, hc_count * hidden_size)
        hyper_input = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        rms_weight = (torch.randn(shape[-1], device=device, dtype=dtype) * 0.02).requires_grad_(True)
        write_weight = (torch.randn((hc_count, shape[-1]), device=device, dtype=dtype) * 0.02).requires_grad_(True)
        grads = [
            torch.randn_like(hyper_input),
            torch.randn_like(hyper_input),
            torch.randn((shape[0], hc_count), device=device, dtype=dtype),
        ]
        grad_tensors = [hyper_input, rms_weight, write_weight]
        if provider == "liger":
            fwd_fn = lambda: _GroupRMSNormWriteProjectionFunction.apply(
                hyper_input,
                rms_weight,
                write_weight,
                model.rms_norm_eps,
                1.0,
                "gemma",
                hc_count,
            )
        else:

            def fwd_fn():
                normalized = group_rms_norm_ref(hyper_input, rms_weight, model.rms_norm_eps, 1.0, "gemma", hc_count)
                write_logits = torch.mm(normalized, write_weight.transpose(0, 1)) / hc_count
                return normalized, normalized.view(normalized.shape), write_logits

        def backward_fn(outputs, retain_graph):
            torch.autograd.backward(outputs, grads, retain_graph=retain_graph)

    else:
        raise ValueError(f"Unknown gated residual or Group RMSNorm case: {sub_kernel}")

    return fwd_fn, grad_tensors, backward_fn


def _probe_from_setup(fwd_fn, _grad_tensors, _backward_fn):
    output = fwd_fn()
    if isinstance(output, tuple):
        output = output[0]
    return output


def _benchmark_operation(input):
    fwd_fn, grad_tensors, backward_fn = _setup_operator(input)
    mode = input.kernel_operation_mode
    if mode == "forward":
        return fwd_fn, grad_tensors
    if mode not in ("backward", "full"):
        raise ValueError(f"Unsupported mode: {mode}")

    # Keep upstream gradient generation outside both timing and memory samples.
    if backward_fn is None:
        grad = torch.randn_like(fwd_fn())

        def backward_fn(output, retain_graph):
            output.backward(grad, retain_graph=retain_graph)

    if mode == "backward":
        outputs = fwd_fn()
        return lambda: backward_fn(outputs, True), grad_tensors
    return lambda: backward_fn(fwd_fn(), False), grad_tensors


def bench_speed(input: SingleBenchmarkRunInput) -> SingleBenchmarkRunOutput:
    import triton

    operation, grad_tensors = _benchmark_operation(input)
    ms_50, ms_20, ms_80 = triton.testing.do_bench(
        operation,
        grad_to_none=grad_tensors,
        rep=100,
        quantiles=QUANTILES,
    )
    return SingleBenchmarkRunOutput(y_20=ms_20, y_50=ms_50, y_80=ms_80)


def bench_memory(input: SingleBenchmarkRunInput) -> SingleBenchmarkRunOutput:
    torch_device_module = getattr(torch, device)
    gc.collect()
    torch_device_module.empty_cache()
    operation, grad_tensors = _benchmark_operation(input)
    memory_kind = input.extra_benchmark_config.get("memory_kind", "peak")
    if memory_kind not in ("peak", "transient"):
        raise ValueError(f"Unsupported memory kind: {memory_kind}")
    samples = []
    for _ in range(10):
        for tensor in grad_tensors:
            tensor.grad = None
        torch_device_module.synchronize()
        baseline = torch_device_module.memory_allocated()
        torch_device_module.reset_peak_memory_stats()
        result = operation()
        torch_device_module.synchronize()
        peak = torch_device_module.max_memory_allocated()
        samples.append((peak if memory_kind == "peak" else peak - baseline) / 2**20)
        del result
    values = torch.tensor(samples, dtype=torch.float32)
    median, lower, upper = torch.quantile(values, torch.tensor(QUANTILES)).tolist()
    return SingleBenchmarkRunOutput(y_20=lower, y_50=median, y_80=upper)


def _build_common_config(args, sub_kernel, probe_provider):
    extra_configs = {"sub_kernel": sub_kernel}
    if args.sweep_mode == "model_config":
        return build_model_config_sweep(
            kernel_name=sub_kernel,
            all_model_configs=list(MODEL_REGISTRY.values()),
            setup_fn=_setup_operator,
            model_keys=_MODEL_KEYS,
            probe_provider=probe_provider,
            extra_configs=extra_configs,
            probe_dim="T",
            forward_fn=_probe_from_setup,
            bt=args.bt,
            overwrite=args.overwrite,
        )

    model = get_benchmark_model_config(args.model or QWEN4_EXP.name)
    return build_token_length_sweep(
        kernel_name=sub_kernel,
        probe_x=min(args.bt, model.max_position_embeddings),
        model=model,
        setup_fn=_setup_operator,
        model_keys=_MODEL_KEYS,
        extra_configs=extra_configs,
        scale_dim="T",
        forward_fn=_probe_from_setup,
        probe_provider=probe_provider,
        x_label="sequence length",
        overwrite=args.overwrite,
    )


def main():
    args = parse_benchmark_script_args()
    for sub_kernel in _ALL_CASES:
        baseline_provider = "liger_rms_norm" if sub_kernel in _GROUP_RMS_NORM_CASES else "torch"
        common_configs = _build_common_config(args, sub_kernel, baseline_provider)
        common_configs["kernel_providers"] = [baseline_provider, "liger"]
        operation_modes = ["forward", "backward", "full"]
        run_benchmarks(
            bench_test_fn=bench_speed,
            kernel_operation_modes=operation_modes,
            metric_name="speed",
            metric_unit="ms",
            **common_configs,
        )
        memory_kinds = ("peak", "transient") if sub_kernel in _GROUP_RMS_NORM_CASES else (None,)
        for memory_kind in memory_kinds:
            if memory_kind is None:
                memory_configs = common_configs
                metric_name = "memory"
            else:
                memory_configs = {
                    **common_configs,
                    "extra_benchmark_configs": [
                        {**config, "memory_kind": memory_kind} for config in common_configs["extra_benchmark_configs"]
                    ],
                }
                metric_name = f"{memory_kind}_memory"
            run_benchmarks(
                bench_test_fn=bench_memory,
                kernel_operation_modes=operation_modes,
                metric_name=metric_name,
                metric_unit="MB",
                **memory_configs,
            )


if __name__ == "__main__":
    main()
