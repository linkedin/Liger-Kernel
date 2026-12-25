"""Engram operator benchmarks and full training steps on a Qwen4Exp surrogate of Qwen4-35B-A3B.

Run each provider in a fresh process because HF class patches are global.
Run from the repository root with PYTHONPATH=src. For example,

    for provider in hf liger_no_engram liger; do
        python benchmark/scripts/benchmark_engram.py "$provider" --length 512
    done

Repeat with --checkpoint or --length 2048. Each run uses two warmup updates,
then reports CUDA timings for 10 steps on synthetic tokens at batch size one.
The scaled table is resident on GPU with dense gradients. This benchmark does
not simulate sharding, host prefetch or the production optimizer recipe.
For kernel-only measurements run this script without a provider.
"""

import argparse
import gc
import json

import torch

from liger_kernel.transformers import engram
from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen4_exp
from liger_kernel.utils import infer_device


def _kernel_operation(input, model):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextPLELayer

    from liger_kernel.transformers.model.qwen4_exp import _can_fuse_engram
    from liger_kernel.transformers.model.qwen4_exp import liger_qwen4_exp_engram_forward
    from liger_kernel.transformers.monkey_patch import patch_qwen4_exp_engram

    # Bound forwards can keep previous layers alive until cyclic GC runs.
    gc.collect()
    device = infer_device()
    torch.manual_seed(42)
    cfg = input.extra_benchmark_config
    batch_size, seq_len = cfg["bsz"], input.x
    hidden_size, dtype = model.hidden_size, model.dtype
    config = Qwen4ExpTextConfig(
        hidden_size=hidden_size,
        ple_embed_dim=hidden_size,
        hc_count=model.hc_count,
        ple_layer_ids=[2],
        ngram_size=model.ngram_size,
        heads_per_ngram=model.heads_per_ngram,
        ple_conv_kernel_size=4,
        vocab_size=model.vocab_size,
        eos_token_id=2,
        seed=model.ngram_seed,
        ngram_vocab_size_base=cfg["table_base"],
        make_ngram_vocab_size_divisible_by=512,
    )
    layer = Qwen4ExpTextPLELayer(config, 1, 0).to(device=device, dtype=dtype)
    ids = torch.randint(3, model.vocab_size, (batch_size, seq_len), device=device)
    ids[:, ::97] = 2
    x = torch.randn(batch_size, seq_len, model.hc_count * hidden_size, device=device, dtype=dtype, requires_grad=True)
    if input.kernel_provider == "liger":
        patch_qwen4_exp_engram(layer)
        if layer.forward.__func__ is not liger_qwen4_exp_engram_forward or not _can_fuse_engram(layer, x, ids, None):
            raise RuntimeError("Expected complete Engram dispatch")

    def forward():
        return layer(x, ids, None)

    tensors = [x, *layer.parameters()]
    mode = input.kernel_operation_mode
    if mode == "forward":
        return forward, tensors
    # Generate the upstream gradient outside the timed region.
    output = forward()
    grad = torch.randn_like(output)
    if mode == "backward":
        return lambda: output.backward(grad, retain_graph=True), tensors
    if mode == "full":
        return lambda: forward().backward(grad), tensors
    raise ValueError(f"Unsupported mode: {mode}")


def run_kernel_benchmarks(overwrite):
    import triton

    from benchmark_model_configs import QWEN4_EXP
    from utils import QUANTILES
    from utils import SingleBenchmarkRunOutput
    from utils import _test_memory
    from utils import run_benchmarks

    def bench_speed(input):
        operation, tensors = _kernel_operation(input, QWEN4_EXP)
        # Native PLE at 8192 tokens can take over 100 ms per iteration.
        median, low, high = triton.testing.do_bench(operation, grad_to_none=tensors, rep=1500, quantiles=QUANTILES)
        return SingleBenchmarkRunOutput(y_20=low, y_50=median, y_80=high)

    def bench_memory(input):
        operation, tensors = _kernel_operation(input, QWEN4_EXP)

        def sample():
            for tensor in tensors:
                tensor.grad = None
            operation()

        median, low, high = _test_memory(sample, quantiles=QUANTILES)
        return SingleBenchmarkRunOutput(y_20=low, y_50=median, y_80=high)

    for fn, metric, unit in ((bench_speed, "speed", "ms"), (bench_memory, "memory", "MB")):
        run_benchmarks(
            bench_test_fn=fn,
            kernel_name="qwen4_exp_engram",
            kernel_providers=["torch", "liger"],
            kernel_operation_modes=["forward", "backward", "full"],
            metric_name=metric,
            metric_unit=unit,
            x_name="T",
            x_label="sequence length",
            x_values=[2048, 8192],
            overwrite=overwrite,
            # The original table alone exceeds 38 GiB in BF16.
            extra_benchmark_configs=[dict(name=QWEN4_EXP.name, sub_kernel="engram", table_base=8192, bsz=1)],
        )


def scaled_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    # Qwen/Qwen4-35B-A3B @ c93e56b: keep depth, routing and head counts.
    # Width / 8. Choose the N-gram base after prime sizing and 512-row padding
    # to retain the complete PLE share of the text model (36.928%).
    return Qwen4ExpTextConfig(
        hidden_size=256,
        num_hidden_layers=40,
        full_attention_interval=4,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=30976,
        bos_token_id=2,
        eos_token_id=2,
        pad_token_id=0,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        ngram_vocab_size_base=1257280,
        make_ngram_vocab_size_divisible_by=512,
        max_position_embeddings=1048576,
        use_cache=False,
        tie_word_embeddings=False,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000000.0,
            partial_rotary_factor=0.25,
            mrope_interleaved=True,
            mrope_section=[2, 1, 1],
        ),
        attn_implementation="eager",
        experts_implementation="eager",
    )


def measure(args):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    torch.manual_seed(args.seed)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Qwen4ExpForCausalLM(scaled_config()).cuda().train()
    finally:
        torch.set_default_dtype(dtype)
    layers = model.model.layers
    if [i for i, layer in enumerate(layers) if layer.ple is not None] != [1]:
        raise RuntimeError("Expected one PLE at decoder layer 2")
    ple = layers[1].ple
    total = sum(p.numel() for p in model.parameters())
    share = sum(p.numel() for p in ple.parameters()) / total
    if abs(share - 0.369276) > 0.0001:
        raise RuntimeError(f"Unexpected PLE share {share}")
    if args.provider != "hf":
        apply_liger_kernel_to_qwen4_exp(model=model, engram=args.provider == "liger")
    if args.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    table = ple.ple_embedding.ngram_embedding.weight
    opt = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p is not table]}, {"params": [table], "weight_decay": 0.0}],
        lr=1e-4,
        fused=True,
    )
    expected_calls = (2 if args.checkpoint else 1) if args.provider == "liger" else 0
    calls = 0
    core = engram._engram_core

    def counted(*inputs):
        nonlocal calls
        calls += 1
        return core(*inputs)

    rows = []
    engram._engram_core = counted
    try:
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        for step in range(args.steps + 2):
            ids = torch.randint(3, model.config.vocab_size, (1, args.length), generator=rng, device="cuda")
            ids[:, ::97] = 2
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            torch.cuda.reset_peak_memory_stats()
            calls = 0
            events[0].record()
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            events[1].record()
            loss.backward()
            events[2].record()
            opt.step()
            events[3].record()
            events[3].synchronize()
            if calls != expected_calls:
                raise RuntimeError(f"Unexpected Engram dispatch count {calls}")
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            if step >= 2:
                rows.append(
                    dict(
                        ms=events[0].elapsed_time(events[3]),
                        forward=events[0].elapsed_time(events[1]),
                        backward=events[1].elapsed_time(events[2]),
                        optimizer=events[2].elapsed_time(events[3]),
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        calls=calls,
                        loss=loss.item(),
                    )
                )
    finally:
        engram._engram_core = core
    times = torch.tensor([r["ms"] for r in rows], dtype=torch.float32)
    p10, median, p90 = torch.quantile(times, torch.tensor([0.1, 0.5, 0.9])).tolist()
    return dict(
        parameters=total,
        ple_share=share,
        p10_ms=p10,
        median_ms=median,
        p90_ms=p90,
        tokens_per_second=args.length * 1000 / median,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite kernel benchmark results.")
    parser.add_argument("provider", nargs="?", choices=["hf", "liger_no_engram", "liger"])
    parser.add_argument("--length", type=int, choices=[512, 2048], default=512)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    if args.provider is None:
        run_kernel_benchmarks(args.overwrite)
        raise SystemExit
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        print(json.dumps({**vars(args), **measure(args)}))
    except RuntimeError as error:
        # Asynchronous allocation failures may surface at event synchronization.
        if isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower():
            print(json.dumps({**vars(args), "error": "OOM"}))
        raise
