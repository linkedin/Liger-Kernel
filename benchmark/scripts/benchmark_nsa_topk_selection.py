"""Benchmark: fused NSA routing kernel vs. the PyTorch scoring + top-n path.

Routing = compression scores (Eq. 8) -> selection-block scores (Eq. 9) -> GQA sum
(Eq. 10) -> top-n with forced init/local blocks (Eq. 11-12). The PyTorch path
materializes the fp32 ``[B, Hq, S, S/d]`` compression-score matrix; the fused kernel
keeps everything in registers and writes ``[B, Hkv, S, n]`` int32 indices.

Standalone (no harness deps):

    python benchmark/scripts/benchmark_nsa_topk_selection.py --seq-lens 4096 8192 16384 32768
"""

import argparse
import math

import torch
import triton

from liger_kernel.ops.nsa_topk_selection import nsa_topk_selection
from liger_kernel.ops.nsa_topk_selection import topk_indices_to_mask
from liger_kernel.transformers.native_sparse_attention import compressed_scores
from liger_kernel.transformers.native_sparse_attention import select_blocks
from liger_kernel.transformers.native_sparse_attention import selection_block_scores


def torch_routing(q, k_cmp, scale, cfg, num_kv_heads, num_sel):
    p_cmp = compressed_scores(q, k_cmp, scale, cfg["l"], cfg["d"])
    p_slc = selection_block_scores(p_cmp, num_kv_heads, cfg["l"], cfg["d"], cfg["lp"], num_sel)
    return select_blocks(p_slc, cfg["lp"], cfg["n"], cfg["init"], cfg["local"])


def fused_routing(q, k_cmp, scale, cfg, num_sel, as_mask):
    idx = nsa_topk_selection(q, k_cmp, scale, cfg["l"], cfg["d"], cfg["lp"], cfg["n"], cfg["init"], cfg["local"])
    return topk_indices_to_mask(idx, num_sel) if as_mask else idx


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    try:
        fn()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        ms = triton.testing.do_bench(fn, warmup=5, rep=50)
    except torch.OutOfMemoryError:
        return float("nan"), float("nan")
    return ms, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--num-q-heads", type=int, default=32)
    ap.add_argument("--num-kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--check", action="store_true", help="also compare selections at each length")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    cfg = dict(l=32, d=16, lp=64, n=16, init=1, local=2)  # paper defaults
    scale = 1.0 / math.sqrt(args.head_dim)
    print(
        f"GPU: {torch.cuda.get_device_name()}  B={args.batch} Hq={args.num_q_heads} Hkv={args.num_kv_heads} "
        f"D={args.head_dim} {args.dtype}  l={cfg['l']} d={cfg['d']} l'={cfg['lp']} n={cfg['n']}"
    )
    print(
        f"{'seq':>7} | {'torch ms':>9} {'torch MB':>9} | {'fused ms':>9} {'fused MB':>9} | "
        f"{'+mask ms':>9} {'+mask MB':>9} | {'speedup':>7} {'mem x':>7}"
    )
    for s in args.seq_lens:
        torch.manual_seed(0)
        q = torch.randn(args.batch, args.num_q_heads, s, args.head_dim, device="cuda", dtype=dtype)
        num_cmp = (s - cfg["l"]) // cfg["d"] + 1
        k_cmp = torch.randn(args.batch, args.num_kv_heads, num_cmp, args.head_dim, device="cuda", dtype=dtype)
        num_sel = math.ceil(s / cfg["lp"])

        t_ms, t_mb = measure(lambda: torch_routing(q, k_cmp, scale, cfg, args.num_kv_heads, num_sel))
        f_ms, f_mb = measure(lambda: fused_routing(q, k_cmp, scale, cfg, num_sel, as_mask=False))
        m_ms, m_mb = measure(lambda: fused_routing(q, k_cmp, scale, cfg, num_sel, as_mask=True))
        print(
            f"{s:>7} | {t_ms:>9.2f} {t_mb:>9.0f} | {f_ms:>9.2f} {f_mb:>9.0f} | {m_ms:>9.2f} {m_mb:>9.0f} | "
            f"{t_ms / f_ms:>6.1f}x {t_mb / max(f_mb, 1e-3):>6.0f}x"
        )
        if args.check and not math.isnan(t_ms):
            ref = torch_routing(q, k_cmp, scale, cfg, args.num_kv_heads, num_sel)
            got = fused_routing(q, k_cmp, scale, cfg, num_sel, as_mask=True)
            rows = (ref != got).any(-1).float().mean().item()
            print(f"          check: {100 * rows:.4f}% of rows differ (near-ties in bf16 are expected)")


if __name__ == "__main__":
    main()
