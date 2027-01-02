import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous


@triton.jit
def embedding_forward_kernel(
    embeddings_ptr,
    indices_ptr,
    output_ptr,
    n_elements,
    embedding_dim,
    stride_emb,
    stride_out,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    start_m = pid_m * BLOCK_SIZE_M
    start_n = pid_n * BLOCK_SIZE_N
    offsets_m = start_m + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offsets_m < n_elements
    indices = tl.load(indices_ptr + offsets_m, mask=mask_m, other=0).to(tl.int64)

    offsets_n = start_n + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offsets_n < embedding_dim

    embedding_offsets = indices[:, None] * tl.cast(stride_emb, tl.int64) + offsets_n[None, :]
    embeddings = tl.load(
        embeddings_ptr + embedding_offsets,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )

    output_offsets = offsets_m[:, None] * tl.cast(stride_out, tl.int64) + offsets_n[None, :]
    tl.store(
        output_ptr + output_offsets,
        embeddings,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def embedding_backward_kernel(
    grad_output_ptr,
    grad_weight_ptr,
    sorted_indices_ptr,
    perm_ptr,
    n_elements,
    embedding_dim,
    stride_go,
    stride_gw,
    BLOCK_SIZE_R: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    """Zero-atomic segmented run-length embedding backward kernel.

    ``sorted_indices`` holds ``indices.view(-1)`` sorted in ascending order, and
    ``perm`` holds the corresponding gather permutation into ``grad_output``.
    Each program along ``program_id(0)`` checks whether it begins a new token run
    (``pid == 0`` or ``sorted_indices[pid] != sorted_indices[pid - 1]``). Duplicate
    positions exit immediately; run starts scan forward to find the run end
    ``[pid, r_end)``, accumulate all matching ``grad_output`` rows in FP32 registers,
    and perform a single coalesced store to ``grad_weight[tok_id, :]``.

    This eliminates L2 atomic contention on repeated tokens (such as frequent or
    padding tokens), avoids any host-device synchronization, preserves FP32
    accumulation accuracy for FP16/BF16, and is bitwise deterministic.
    """
    pid_u = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    n64 = tl.cast(n_elements, tl.int64)

    tok_id = tl.load(sorted_indices_ptr + pid_u).to(tl.int64)
    if pid_u > 0:
        prev_id = tl.load(sorted_indices_ptr + pid_u - 1).to(tl.int64)
        if prev_id == tok_id:
            return

    offs_r = tl.arange(0, BLOCK_SIZE_R)
    r_end = pid_u + 1
    done = False
    while not done:
        probe = r_end + offs_r
        in_bounds = probe < n64
        vals = tl.load(sorted_indices_ptr + probe, mask=in_bounds, other=0).to(tl.int64)
        matches = in_bounds & (vals == tok_id)
        cnt = tl.sum(matches.to(tl.int32), axis=0)
        r_end += cnt
        if cnt < BLOCK_SIZE_R:
            done = True

    offs_d = pid_d * BLOCK_SIZE_D + tl.arange(0, BLOCK_SIZE_D)
    d_mask = offs_d < embedding_dim
    stride_go64 = tl.cast(stride_go, tl.int64)
    acc = tl.zeros([BLOCK_SIZE_D], dtype=tl.float32)

    pos = pid_u
    while pos < r_end:
        cur = pos + offs_r
        r_mask = cur < r_end
        orig_idx = tl.load(perm_ptr + cur, mask=r_mask, other=0).to(tl.int64)
        g_vals = tl.load(
            grad_output_ptr + orig_idx[:, None] * stride_go64 + offs_d[None, :],
            mask=r_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(g_vals, axis=0)
        pos += BLOCK_SIZE_R

    tl.store(
        grad_weight_ptr + tok_id * tl.cast(stride_gw, tl.int64) + offs_d,
        acc.to(grad_weight_ptr.dtype.element_ty),
        mask=d_mask,
    )


class LigerEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, embeddings: torch.Tensor, indices: torch.Tensor):
        ori_shape = indices.shape
        n_elements = indices.numel()
        embedding_dim = embeddings.shape[1]

        output = torch.empty(
            (n_elements, embedding_dim),
            device=indices.device,
            dtype=embeddings.dtype,
        )

        if n_elements > 0 and embedding_dim > 0:
            block_size_m = 32
            block_size_n = min(256, max(16, triton.next_power_of_2(embedding_dim)))
            grid = (
                triton.cdiv(n_elements, block_size_m),
                triton.cdiv(embedding_dim, block_size_n),
            )
            with device_context(embeddings.device):
                embedding_forward_kernel[grid](
                    embeddings,
                    indices,
                    output,
                    n_elements,
                    embedding_dim,
                    embeddings.stride(0),
                    output.stride(0),
                    BLOCK_SIZE_M=block_size_m,
                    BLOCK_SIZE_N=block_size_n,
                    num_warps=4,
                )

        ctx.save_for_backward(indices, embeddings)
        return output.view(*ori_shape, embedding_dim)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output: torch.Tensor):
        indices, embedding_table = ctx.saved_tensors
        num_embeddings, embedding_dim = embedding_table.shape
        grad_output_2d = grad_output.contiguous().view(-1, embedding_dim)

        grad_weight = torch.zeros(
            (num_embeddings, embedding_dim),
            dtype=embedding_table.dtype,
            device=embedding_table.device,
        )

        n_elements = indices.numel()
        if n_elements > 0 and embedding_dim > 0:
            sorted_indices, perm = torch.sort(indices.reshape(-1))
            block_size_d = min(256, max(16, triton.next_power_of_2(embedding_dim)))
            block_size_r = 32
            # Place n_elements on gridDim.x (limit 2^31 - 1) so batches > 65535 tokens never
            # exceed CUDA's gridDim.y limit of 65535.
            grid = (n_elements, triton.cdiv(embedding_dim, block_size_d))
            with device_context(embedding_table.device):
                embedding_backward_kernel[grid](
                    grad_output_2d,
                    grad_weight,
                    sorted_indices,
                    perm,
                    n_elements,
                    embedding_dim,
                    grad_output_2d.stride(0),
                    grad_weight.stride(0),
                    BLOCK_SIZE_R=block_size_r,
                    BLOCK_SIZE_D=block_size_d,
                    num_warps=4,
                )

        return grad_weight, None
