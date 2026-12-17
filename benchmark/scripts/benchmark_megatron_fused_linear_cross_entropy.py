"""Opt-in TP benchmark for ``LigerMegatronFusedLinearCrossEntropy`` against Megatron projection + fused CE.

    CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --standalone --nproc_per_node=8 \\
        benchmark/scripts/benchmark_megatron_fused_linear_cross_entropy.py --tokens 4096 16384 \\
        --providers auto cache chunk native te liger fallback

Rank 0 prints one JSON line per (tokens, provider). native/te/liger need Megatron-LM on ``PYTHONPATH``; liger
uses ``LigerMegatronCrossEntropy`` directly. All providers receive valid global labels and the same loss mask.
Use a fresh torchrun job per capacity trial with --memory-gib, one provider and one token count.
An allocator OOM fails the job; do not resume collectives after a rank runs out of memory.
"""

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist

PROVIDERS = ("auto", "cache", "chunk", "native", "te", "liger", "fallback")
INT_ARGS = {"batch": 1, "hidden": 4096, "vocab": 131072, "chunk-size": 4096, "warmup": 5, "iters": 20}


def _liger_flce(provider, tokens, chunk_size, tp_group):
    if provider == "chunk" and chunk_size >= tokens:
        raise NotImplementedError(f"chunk_size={chunk_size} >= tokens={tokens} selects cache mode")
    from liger_kernel.megatron import LigerMegatronFusedLinearCrossEntropy

    size = {"auto": None, "cache": tokens, "chunk": chunk_size}[provider]
    loss = LigerMegatronFusedLinearCrossEntropy(ignore_index=-100, chunk_size=size)
    return (lambda x, w, t: loss(x, w, t, tp_group)), {"chunk_size": size}


def _megatron(provider, tp_group):
    from megatron.core.tensor_parallel.layers import linear_with_grad_accumulation_and_async_allreduce as linear

    if provider == "liger":
        from liger_kernel.megatron import LigerMegatronCrossEntropy

        module = LigerMegatronCrossEntropy(ignore_index=-100, reduction="none", label_smoothing=0.0)
        ce = lambda logits, t, group: module(logits, t, tp_group=group)
    else:
        from megatron.core.extensions import transformer_engine
        from megatron.core.ops.loss.backends import select_cross_entropy

        if provider == "te" and transformer_engine.te_parallel_cross_entropy is None:
            raise NotImplementedError("Transformer Engine parallel cross entropy is unavailable")
        ce = select_cross_entropy(True, provider)
    dgrad = tp_group.size() > 1
    fn = lambda x, w, t: ce(linear(x, w, None, False, dgrad, False, tp_group=tp_group), t, tp_group)
    return fn, {"allreduce_dgrad": dgrad, "gradient_accumulation_fusion": False}


def _fallback(tp_group, device):
    from liger_kernel.ops import fused_linear_scaled_cross_entropy as fslce

    try:
        native = fslce._supports_native_tp_architecture(device) and fslce._load_native_tp_function() is not None
    except ImportError:
        native = False
    if native:
        raise NotImplementedError("native TP extension installed; the public TP function would bypass the fallback")
    apply = fslce.LigerFusedLinearScaledCrossEntropyTPFunction.apply

    def fn(x, w, t):
        return apply(x.flatten(0, 1), w, t.flatten(), tp_group, accum_dtype=torch.float32).view_as(t)

    return fn, {"chunk_size": fslce._FALLBACK_CHUNK_SIZE, "dw_accum_dtype": "torch.float32"}


def _build(provider, tokens, args, tp_group, device):
    if provider in ("auto", "cache", "chunk"):
        return _liger_flce(provider, tokens, args.chunk_size, tp_group)
    return _fallback(tp_group, device) if provider == "fallback" else _megatron(provider, tp_group)


def _inputs(tokens, args, rank, world, device):
    seq, gen = tokens // args.batch, torch.Generator(device=device).manual_seed(1234)
    x = torch.randn(seq, args.batch, args.hidden, generator=gen, device=device, dtype=torch.bfloat16)
    target = torch.randint(0, args.vocab, (seq, args.batch), generator=gen, device=device)
    valid = torch.rand(seq, args.batch, generator=gen, device=device) > 0.1
    grad = torch.rand(seq, args.batch, generator=gen, device=device).mul_(valid).div_(tokens)
    wgen = torch.Generator(device=device).manual_seed(4321 + rank)
    w = torch.randn(args.vocab // world, args.hidden, generator=wgen, device=device, dtype=torch.bfloat16)
    return x.mul_(0.05).requires_grad_(), w.mul_(0.05).requires_grad_(), target, grad


def _bench(fn, x, w, target, grad, args, device):
    x.grad = w.grad = None
    loss = fn(x, w, target)
    if loss.dtype != torch.float32 or loss.shape != target.shape:
        raise NotImplementedError(f"got {loss.dtype}{list(loss.shape)}, need torch.float32{list(target.shape)}")
    loss.backward(grad)
    for _ in range(args.warmup):
        x.grad = w.grad = None
        fn(x, w, target).backward(grad)
    dw_dtype = str(w.grad.dtype)
    x.grad = w.grad = loss = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.iters)]
    for start, mid, end in events:
        x.grad = w.grad = None
        dist.barrier()
        start.record()
        loss = fn(x, w, target)
        mid.record()
        loss.backward(grad)
        end.record()
        del loss
    torch.cuda.synchronize()
    times = [[s.elapsed_time(m), m.elapsed_time(e), s.elapsed_time(e)] for s, m, e in events]
    peak = torch.tensor([torch.cuda.max_memory_allocated() - base, torch.cuda.max_memory_reserved()], device=device)
    times = torch.tensor(times, device=device)
    for value in (times, peak):
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    fwd, bwd, total = (statistics.median(col) for col in times.t().tolist())
    extra, reserved = (value / 2**20 for value in peak.tolist())
    return dict(
        latency_ms=total,
        fwd_ms=fwd,
        bwd_ms=bwd,
        peak_incremental_mib=extra,
        peak_reserved_mib=reserved,
        dw_dtype=dw_dtype,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=list(PROVIDERS))
    parser.add_argument("--memory-gib", type=float, help="Cap PyTorch allocations per rank for capacity experiments")
    for name, default in INT_ARGS.items():
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if args.memory_gib is not None and (len(args.tokens) != 1 or len(args.providers) != 1):
        parser.error("--memory-gib requires one provider and one token count per launch")
    if min(args.tokens + [args.batch, args.hidden, args.chunk_size, args.iters]) <= 0 or args.warmup < 0:
        raise ValueError("sizes and iters must be positive and warmup non-negative")

    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.memory_gib is not None:
        fraction = args.memory_gib * 2**30 / torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    dist.init_process_group("nccl", device_id=device)
    rank, world, tp_group = dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    if args.vocab % world or any(tokens % args.batch for tokens in args.tokens):
        raise ValueError("vocab must divide by TP size and every token count by batch")
    common = dict(tp=world, batch=args.batch, hidden=args.hidden, vocab=args.vocab, memory_gib=args.memory_gib)
    common["max_connections"] = os.environ["CUDA_DEVICE_MAX_CONNECTIONS"]
    try:
        for tokens in args.tokens:
            x, w, target, grad = _inputs(tokens, args, rank, world, device)
            for provider in args.providers:
                record = {"provider": provider, "tokens": tokens, **common, "status": "ok"}
                try:
                    fn, meta = _build(provider, tokens, args, tp_group, device)
                except (ImportError, NotImplementedError) as error:
                    fn, meta = None, {"status": "unsupported", "reason": f"{type(error).__name__}: {error}"}
                ready = torch.tensor(int(fn is not None), device=device)
                dist.all_reduce(ready, op=dist.ReduceOp.MIN)
                record |= meta if fn is None or ready.item() else {"status": "unsupported", "reason": "other rank"}
                if ready.item():
                    try:
                        record |= _bench(fn, x, w, target, grad, args, device)
                        record["tokens_per_s"] = tokens * 1e3 / record["latency_ms"]
                    except NotImplementedError as error:
                        record |= {"status": "unsupported", "reason": str(error)}
                if rank == 0:
                    print(json.dumps(record), flush=True)
            del x, w, target, grad
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
