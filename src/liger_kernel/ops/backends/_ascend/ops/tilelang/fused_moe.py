"""Ascend TileLang MoE with expert-sorted GEMMs and a recomputing backward."""

import torch

from torch.autograd.function import once_differentiable

from liger_kernel.ops.backends._ascend.ops.tilelang import fused_moe_kernels as kernels
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_moe_kernels import BLOCK_M
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_moe_kernels import ROUTER_GRAD_COLS
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import DTYPE_MAP
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import UB_RESERVED_BYTES
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_cube_cores
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_ub_size
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_vector_cores
from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous

ROUTE_BLOCK = 1024


def _validate_inputs(x, gate_up_proj, down_proj, top_k_index, top_k_weights):
    if x.ndim != 2 or x.shape[1] <= 0 or x.device.type != "npu" or x.dtype not in DTYPE_MAP:
        raise ValueError("Ascend TileLang MoE requires a (tokens, hidden) FP16, BF16 or FP32 NPU input")
    if gate_up_proj.ndim != 3 or gate_up_proj.shape[0] <= 0 or gate_up_proj.shape[1] <= 0:
        raise ValueError("MoE gate/up weights must have shape (experts, 2 * intermediate, hidden)")
    experts, twice_intermediate, hidden = gate_up_proj.shape
    if twice_intermediate % 2 or hidden != x.shape[1]:
        raise ValueError("MoE gate/up weight dimensions do not match the input")
    if down_proj.shape != (experts, hidden, twice_intermediate // 2):
        raise ValueError("MoE down weights must have shape (experts, hidden, intermediate)")
    if top_k_index.ndim != 2 or top_k_index.shape[0] != x.shape[0] or top_k_index.shape[1] <= 0:
        raise ValueError("MoE routing indices must have shape (tokens, positive top_k)")
    if top_k_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("MoE routing indices must be int32 or int64")
    if top_k_weights.shape != top_k_index.shape or top_k_weights.dtype not in DTYPE_MAP:
        raise ValueError("MoE routing scores must be floating-point with the same shape as the routing indices")
    for weight in (gate_up_proj, down_proj):
        if weight.dtype != x.dtype:
            raise ValueError("MoE expert weights must have the same dtype as the input")
    if any(t.device != x.device for t in (gate_up_proj, down_proj, top_k_index, top_k_weights)):
        raise ValueError("All MoE tensors must be on the same NPU")


# Routing metadata


def compute_routing_metadata(topk_indices: torch.Tensor, E: int, block_m_token: int = BLOCK_M):
    """Return counts, prefixes, row permutations and expert tiles.

    Tile capacity is bounded from the input shape to avoid reading a device
    scalar on the host. Unused tiles carry the sentinel expert ``E``.
    """
    if topk_indices.ndim != 2 or topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("MoE routing indices must be a two-dimensional int32 or int64 tensor")
    tokens, top_k = topk_indices.shape
    if E <= 0 or top_k <= 0 or block_m_token <= 0:
        raise ValueError("MoE requires positive expert count, top-k and token tile size")
    routes = tokens * top_k
    if routes > torch.iinfo(torch.int32).max:
        raise ValueError("MoE routing metadata exceeds the int32 index range")
    device = topk_indices.device
    counts = torch.empty(E, dtype=torch.int32, device=device)
    starts = torch.empty(E + 1, dtype=torch.int32, device=device)
    tile_starts = torch.empty_like(starts)
    permutation = torch.empty(routes, dtype=torch.int32, device=device)
    reverse = torch.empty_like(permutation)
    gather = torch.empty_like(permutation)
    capacity = min(routes, (routes + block_m_token - 1) // block_m_token + E - 1)
    tile_rows = torch.empty(capacity, dtype=torch.int32, device=device)
    tile_experts = torch.empty_like(tile_rows)
    cores = get_npu_vector_cores(device.index)
    if E <= 256:
        flat = topk_indices.reshape(-1).to(torch.int32).contiguous()
        block = ROUTE_BLOCK
        blocks = (routes + block - 1) // block
        histogram = torch.empty((blocks, E), dtype=torch.int32, device=device)
        local_rank = torch.empty_like(permutation)
        if routes:
            kernels.bucket_histogram_kernel(E, cores=cores, block=block)(flat, histogram, local_rank)
        kernels.bucket_prefix_kernel(E, block_m_token, block=block)(local_rank, histogram, counts, starts, tile_starts)
        if routes:
            kernels.bucket_scatter_kernel(E, top_k, block_m_token, cores=cores, block=block)(
                flat, local_rank, histogram, starts, tile_starts, permutation, reverse, gather, tile_rows, tile_experts
            )
    else:
        flat = topk_indices.reshape(-1).long()
        counts.zero_()
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
        # Floating-point keys use the fast sort while expert IDs remain exact.
        keys = flat.float() if E <= 2**24 else flat
        sorted_indices = keys.argsort(stable=True)
        kernels.routing_prefix_kernel(E, block_m_token)(counts, starts, tile_starts)
        if routes:
            kernels.routing_finish_kernel(E, top_k, block_m_token, cores=cores)(
                sorted_indices, starts, tile_starts, permutation, reverse, gather, tile_rows, tile_experts
            )
    return counts, starts, gather, permutation, reverse, tile_rows, tile_experts


# Expert computation


def _expert_row_block(x, experts, intermediate, routes):
    block_m = BLOCK_M
    if x.dtype != torch.float32 and routes >= 128 * experts:
        block_m = 128
    if block_m == 128 and x.shape[1] % 256 == 0 and intermediate % 256 == 0 and routes >= 256 * experts:
        block_m = 256
    return block_m


def _grouped_matmul(
    x,
    weight,
    starts,
    tile_rows,
    tile_experts,
    *,
    transpose_weight=True,
    out_dtype=None,
    block_m=BLOCK_M,
):
    out_dim = weight.shape[1] if transpose_weight else weight.shape[2]
    out = torch.empty((x.shape[0], out_dim), dtype=out_dtype or x.dtype, device=x.device)
    if not x.shape[0]:
        return out
    low_precision = x.dtype != torch.float32
    use_l1 = low_precision and block_m >= 128 and x.shape[1] % 256 == 0 and out_dim % 64 == 0
    native_store = use_l1 and block_m == 256 and out_dim % 256 == 0
    block_n = min(256 if low_precision else 128, (out_dim + 63) // 64 * 64)
    if block_m == 256 and not native_store:
        block_n = min(128, block_n)
        block_k = 64
        use_l1 = False
    elif use_l1:
        block_k = 128 if native_store else 256
    else:
        block_k = 128 if low_precision and x.shape[1] >= 128 else 64
    cores = get_npu_cube_cores(x.device.index)
    # Complete K tiles can DMA directly into L1. Pad only irregular feature widths.
    padding = -x.shape[1] % block_k
    if padding:
        x = torch.nn.functional.pad(x, (0, padding))
        weight = torch.nn.functional.pad(weight, (0, padding) if transpose_weight else (0, 0, 0, padding))
    kernels.grouped_matmul_kernel(
        DTYPE_MAP[x.dtype],
        DTYPE_MAP[out.dtype],
        weight.shape[0],
        x.shape[1],
        out_dim,
        transpose_weight,
        cores=cores,
        block_n=block_n,
        block_k=block_k,
        block_m=block_m,
        use_l1=use_l1,
        native_store=native_store,
    )(x, weight, starts, tile_rows, tile_experts, out)
    return out


def _gate_up_forward(x, weight, starts, gather, tile_rows, tile_experts, block_m):
    sorted_x = x.index_select(0, gather)
    routes, hidden = sorted_x.shape
    intermediate = weight.shape[1] // 2
    post = torch.empty((routes, intermediate), dtype=x.dtype, device=x.device)
    # Keep fusion for a single column tile. Wider BF16 projections benefit from separate GEMMs.
    use_fused = x.dtype == torch.float16 or intermediate <= kernels.FUSED_GATE_UP_BLOCK_N
    if use_fused and block_m >= 128 and hidden % 128 == 0 and intermediate % 64 == 0:
        pre = torch.empty((routes, 2 * intermediate), dtype=x.dtype, device=x.device)
        kernels.fused_gate_up_kernel(
            DTYPE_MAP[x.dtype],
            weight.shape[0],
            hidden,
            intermediate,
            cores=get_npu_cube_cores(x.device.index),
            block_m=block_m,
        )(sorted_x, weight, starts, tile_rows, tile_experts, pre, post)
        return pre, post

    pre = _grouped_matmul(sorted_x, weight, starts, tile_rows, tile_experts, block_m=block_m)
    del sorted_x
    if routes:
        block = min(4096, (intermediate + 63) // 64 * 64)
        ub_budget = get_npu_ub_size() - UB_RESERVED_BYTES
        row_limit = ub_budget // (6 * block * x.dtype.itemsize)
        row_tile = min(16, 1 << (max(1, row_limit).bit_length() - 1))
        cores = get_npu_vector_cores(x.device.index)
        kernels.moe_swiglu_forward_kernel(
            DTYPE_MAP[x.dtype], intermediate, cores=cores, block=block, row_tile=row_tile
        )(pre, post)
    return pre, post


def _swiglu_backward(pre, dpost, sorted_scores, reverse, needs_scores, *, needs_dpre=True, needs_weighted_post=True):
    """Compute requested activation intermediates and restore router gradients to token order."""
    routes, twice_intermediate = pre.shape
    intermediate = twice_intermediate // 2
    dtype, device = pre.dtype, pre.device
    block = min(1024, (intermediate + 63) // 64 * 64)
    score_tile = block
    if needs_scores and dtype != torch.float32 and intermediate > ROUTER_GRAD_COLS:
        score_tile = ROUTER_GRAD_COLS
        block = min(1024 // score_tile, (intermediate + score_tile - 1) // score_tile) * score_tile
    score_groups = block // score_tile
    score_tiles = (intermediate + block - 1) // block
    # Each tile needs a 32-byte-aligned FP32 span for the partial-score DMA.
    score_stride = (score_groups + 7) // 8 * 8 if score_tiles > 1 else score_groups
    # Double-buffer five activation/gradient arrays and the FP32 upstream gradient.
    ub_budget = get_npu_ub_size() - UB_RESERVED_BYTES
    row_limit = ub_budget // (2 * (5 * dtype.itemsize + 4) * block)
    row_tile = min(8, 1 << (max(1, row_limit).bit_length() - 1))
    # One column tile loads the whole row before overwriting it. For 16-bit
    # inputs, DPost and DPre occupy the same bytes, so reuse the private buffer.
    if needs_dpre:
        dpre = dpost.view(dtype) if dtype != torch.float32 and block >= intermediate else torch.empty_like(pre)
    else:
        dpre = None
    weighted_post = torch.empty((routes, intermediate), dtype=dtype, device=device) if needs_weighted_post else None
    # Compile-time gradient flags let unused arguments share input buffers.
    parts = (
        torch.empty((routes, score_tiles * score_stride), dtype=torch.float32, device=device)
        if needs_scores
        else sorted_scores
    )
    cores = get_npu_vector_cores(device.index)
    kernels.moe_swiglu_backward_kernel(
        DTYPE_MAP[dtype],
        DTYPE_MAP[sorted_scores.dtype],
        intermediate,
        score_stride,
        cores=cores,
        block=block,
        row_tile=row_tile,
        score_tile=score_tile,
        needs_scores=needs_scores,
        needs_dpre=needs_dpre,
        needs_weighted_post=needs_weighted_post,
    )(
        pre,
        dpost if dpost is not None else sorted_scores,
        sorted_scores,
        dpre if needs_dpre else pre,
        weighted_post if needs_weighted_post else pre,
        parts,
    )
    dscores = None
    if needs_scores:
        dscores = torch.empty_like(sorted_scores)
        kernels.router_score_grad_kernel(
            DTYPE_MAP[dtype],
            DTYPE_MAP[sorted_scores.dtype],
            (intermediate + score_tile - 1) // score_tile,
            score_groups,
            score_stride,
            cores,
        )(parts, reverse, dscores)
    return dpre, weighted_post, dscores


def _grouped_weight_grad(a, b, starts, weight):
    # The kernel writes every tile, including zeros for empty experts.
    rows, out_dim = a.shape
    in_dim = b.shape[1]
    experts = weight.shape[0]
    if not rows:
        return torch.zeros_like(weight)

    if a.dtype == torch.float32:
        # FP32 requires smaller L0 tiles. Use smaller blocks on partial feature axes.
        block_m = 64 if out_dim % 128 else 128
        block_n = 64 if in_dim % 128 else 128
    else:
        block_m = 128
        # Narrower output tiles improve throughput when the reduction is short.
        block_n = 256 if in_dim % 256 == 0 and rows > 32 * experts else 128
        if out_dim % 256 == 0 and in_dim % 256 == 0 and rows >= 256 * experts:
            block_m = 256
    block_m = min(block_m, 1 << max(5, (out_dim - 1).bit_length()))
    block_n = min(block_n, 1 << max(5, (in_dim - 1).bit_length()))
    block_k = 128 if rows >= 128 * experts else 64

    grad = torch.empty_like(weight)
    kernels.grouped_weight_grad_kernel(
        DTYPE_MAP[a.dtype],
        experts,
        out_dim,
        in_dim,
        cores=get_npu_cube_cores(a.device.index),
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )(a, b, starts, grad)
    return grad


# Token aggregation


def _token_gather(src, weights, reverse, tokens, top_k, *, weighted):
    hidden = src.shape[1]
    out = torch.empty((tokens, hidden), dtype=src.dtype, device=src.device)
    if not tokens:
        return out
    lanes = kernels.TOKEN_GATHER_VECTOR_WIDTH
    block = min(2048, (hidden + lanes - 1) // lanes * lanes)
    cores = get_npu_vector_cores(src.device.index)
    dtype = DTYPE_MAP[src.dtype]
    score_dtype = DTYPE_MAP[weights.dtype]
    element_bytes = src.element_size()
    # Each pipeline stage holds the route rows, one output row and aligned scores.
    ub_budget = get_npu_ub_size() - UB_RESERVED_BYTES
    stage_budget = ub_budget // kernels.TOKEN_GATHER_PIPELINE_STAGES
    score_buffer = (top_k + lanes - 1) // lanes * lanes
    max_columns = (stage_budget - score_buffer * weights.element_size()) // ((top_k + 1) * element_bytes)
    pipeline_block = block
    if lanes <= max_columns < block:
        pipeline_block = 1 << (max_columns.bit_length() - 1)
    tiles = (hidden + block - 1) // block
    pipeline_tiles = (hidden + pipeline_block - 1) // pipeline_block
    # Too many small DMA transfers can cost more than the pipeline saves.
    if (
        max_columns >= lanes
        and pipeline_tiles <= 4 * tiles
        and tokens >= 8 * cores
        and tokens * top_k * hidden * element_bytes >= cores * 128 * 1024
    ):
        kernel = kernels.pipelined_token_gather_kernel(
            dtype, score_dtype, hidden, top_k, weighted, cores=cores, block=pipeline_block
        )
    else:
        kernel = kernels.token_gather_kernel(dtype, score_dtype, hidden, top_k, weighted, cores=cores, block=block)
    kernel(src, weights, reverse, out)
    return out


class LigerFusedMoEFunction(torch.autograd.Function):
    """Routed SwiGLU experts, matching the Ascend Triton five-input interface.

    Inputs are ``x[T,H]``, ``gate_up_proj[E,2I,H]``, ``down_proj[E,H,I]``,
    routing indices ``[T,K]`` and routing scores ``[T,K]``. Backward returns
    gradients for x, both expert weights and the routing scores. Router top-k
    selection itself is external to this operator. Higher derivatives are
    unsupported, as the backward consists of opaque device kernels.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, gate_up_proj, down_proj, top_k_index, top_k_weights):
        _validate_inputs(x, gate_up_proj, down_proj, top_k_index, top_k_weights)
        tokens, top_k = top_k_index.shape
        block_m = _expert_row_block(x, gate_up_proj.shape[0], down_proj.shape[2], tokens * top_k)
        with device_context(x.device):
            _, starts, gather, permutation, reverse, tile_rows, tile_experts = compute_routing_metadata(
                top_k_index, gate_up_proj.shape[0], block_m
            )
            pre, post = _gate_up_forward(x, gate_up_proj, starts, gather, tile_rows, tile_experts, block_m)
            expert_out = _grouped_matmul(post, down_proj, starts, tile_rows, tile_experts, block_m=block_m)
            del post
            weights = top_k_weights.reshape(-1)
            out = _token_gather(expert_out, weights, reverse, tokens, top_k, weighted=True)

        # Recompute post and dO @ W2 during backward instead of saving expert_out.
        ctx.save_for_backward(
            x,
            gate_up_proj,
            down_proj,
            pre,
            weights,
            starts,
            gather,
            permutation,
            reverse,
            tile_rows,
            tile_experts,
        )
        ctx.block_m = block_m
        ctx.top_k = top_k
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    @ensure_contiguous
    def backward(ctx, dO):
        if dO is None:
            return None, None, None, None, None
        (
            x,
            gate_up_proj,
            down_proj,
            pre,
            weights,
            starts,
            gather,
            permutation,
            reverse,
            tile_rows,
            tile_experts,
        ) = ctx.saved_tensors
        block_m = ctx.block_m
        needs_x, needs_gate, needs_down, _, needs_scores = ctx.needs_input_grad
        needs_dpre = needs_x or needs_gate
        if x.shape[0] == 0:
            return (
                torch.zeros_like(x) if needs_x else None,
                torch.zeros_like(gate_up_proj) if needs_gate else None,
                torch.zeros_like(down_proj) if needs_down else None,
                None,
                torch.zeros_like(weights).view(0, ctx.top_k) if needs_scores else None,
            )
        with device_context(x.device):
            sorted_grad = dO.index_select(0, gather)
            dpost = None
            if needs_dpre or needs_scores:
                dpost = _grouped_matmul(
                    sorted_grad,
                    down_proj,
                    starts,
                    tile_rows,
                    tile_experts,
                    transpose_weight=False,
                    out_dtype=torch.float32,
                    block_m=block_m,
                )
            sorted_scores = weights.index_select(0, permutation) if needs_dpre or needs_down else weights
            dpre, weighted_post, dscores = _swiglu_backward(
                pre,
                dpost,
                sorted_scores,
                reverse,
                needs_scores,
                needs_dpre=needs_dpre,
                needs_weighted_post=needs_down,
            )
            del dpost
            dx = dgate = ddown = None
            if dscores is not None:
                dscores = dscores.view(x.shape[0], ctx.top_k)
            if needs_down:
                ddown = _grouped_weight_grad(sorted_grad, weighted_post, starts, down_proj)
            del sorted_grad, weighted_post
            if needs_gate:
                sorted_x = x.index_select(0, gather)
                dgate = _grouped_weight_grad(dpre, sorted_x, starts, gate_up_proj)
                del sorted_x
            if needs_x:
                expanded_dx = _grouped_matmul(
                    dpre,
                    gate_up_proj,
                    starts,
                    tile_rows,
                    tile_experts,
                    transpose_weight=False,
                    block_m=block_m,
                )
                dx = _token_gather(expanded_dx, weights, reverse, x.shape[0], ctx.top_k, weighted=False)
                del expanded_dx
            del dpre
        return dx, dgate, ddown, None, dscores
