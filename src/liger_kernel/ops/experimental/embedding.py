import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous


@triton.jit
def embedding_forward_kernel(
    embeddings_ptr,
    indices_ptr,
    output_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    start_m = pid_m * BLOCK_SIZE_M
    start_n = pid_n * BLOCK_SIZE_N
    offsets_m = start_m + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offsets_m < n_elements
    indices = tl.load(indices_ptr + offsets_m, mask=mask_m, other=0)
    offsets_n = start_n + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offsets_n < embedding_dim

    embedding_offsets = indices[:, None] * embedding_dim + offsets_n[None, :]
    embeddings = tl.load(
        embeddings_ptr + embedding_offsets,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )

    output_offsets = offsets_m[:, None] * embedding_dim + offsets_n[None, :]
    tl.store(output_ptr + output_offsets, embeddings, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def embedding_backward_kernel(
    grad_output_ptr,
    grad_weight_ptr,
    indices_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    start_m = pid_m * BLOCK_SIZE_M
    start_n = pid_n * BLOCK_SIZE_N
    offsets_m = start_m + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offsets_m < n_elements
    indices = tl.load(indices_ptr + offsets_m, mask=mask_m, other=0)
    offsets_n = start_n + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offsets_n < embedding_dim

    grad_output = tl.load(
        grad_output_ptr + offsets_m[:, None] * embedding_dim + offsets_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )

    if grad_weight_ptr.dtype.element_ty == tl.float32 and grad_output_ptr.dtype.element_ty != tl.float32:
        # Reduce matches for the tile's first ID locally to limit contention on hot rows.
        first = tl.load(indices_ptr + start_m)
        matches = mask_m & (indices == first)
        grad_output = grad_output.to(tl.float32)
        partial = tl.sum(tl.where(matches[:, None], grad_output, 0.0), axis=0)
        tl.atomic_add(grad_weight_ptr + first.to(tl.int64) * embedding_dim + offsets_n, partial, mask=mask_n)
        mask_m = mask_m & ~matches

    grad_weight_offsets = indices[:, None] * embedding_dim + offsets_n[None, :]

    tl.atomic_add(
        grad_weight_ptr + grad_weight_offsets,
        grad_output,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _embedding_backward_grouped(
    grad_ptr,
    keys_ptr,
    order_ptr,
    weight_grad_ptr,
    num_indices,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    # Schedule neighboring column tiles of the same row together. Keep the
    # launch 2D so a long sequence need not fit in grid.y.
    pid = tl.program_id(1).to(tl.int64) * num_indices + tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(embedding_dim, BLOCK_SIZE_N)
    start = pid // tiles
    row = tl.load(keys_ptr + start)
    columns = (pid % tiles) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = columns < embedding_dim
    if order_ptr is None:
        # Small inputs fit in one tile. Find all matches directly, without sorting.
        offsets = tl.arange(0, BLOCK_SIZE_M)
        same = (offsets < num_indices) & (tl.load(keys_ptr + offsets, mask=offsets < num_indices, other=0) == row)
        # Elect the last match as the sole writer.
        if tl.max(tl.where(same, offsets, -1), axis=0) != start:
            return
        block = tl.load(
            grad_ptr + offsets[:, None] * embedding_dim + columns[None, :],
            mask=same[:, None] & mask[None, :],
            other=0.0,
        )
        acc = tl.sum(block.to(tl.float32), axis=0)
    else:
        # Only the first occurrence of a sorted ID writes its row.
        if start > 0:
            if tl.load(keys_ptr + start - 1) == row:
                return
        first = tl.load(order_ptr + start)
        acc = tl.load(grad_ptr + first * embedding_dim + columns, mask=mask, other=0.0).to(tl.float32)
        pos = start.to(tl.int64) + 1
        while (pos < num_indices) & (tl.load(keys_ptr + pos, mask=pos < num_indices, other=0) == row):
            offsets = pos + tl.arange(0, BLOCK_SIZE_M)
            same = (offsets < num_indices) & (tl.load(keys_ptr + offsets, mask=offsets < num_indices, other=0) == row)
            indices = tl.load(order_ptr + offsets, mask=same, other=0)
            block = tl.load(
                grad_ptr + indices[:, None] * embedding_dim + columns[None, :],
                mask=same[:, None] & mask[None, :],
                other=0.0,
            )
            acc += tl.sum(block.to(tl.float32), axis=0)
            pos += BLOCK_SIZE_M

    tl.store(
        weight_grad_ptr + row.to(tl.int64) * embedding_dim + columns,
        acc.to(weight_grad_ptr.dtype.element_ty),
        mask=mask,
    )


class LigerEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, embeddings: torch.Tensor, indices: torch.Tensor):
        ori_shape = indices.shape
        indices = indices.view(-1)
        output = torch.empty(
            indices.shape[0],
            embeddings.shape[1],
            device=indices.device,
            dtype=embeddings.dtype,
        )

        n_elements = indices.numel()
        embedding_dim = embeddings.shape[1]

        BLOCK_SIZE_M = triton.next_power_of_2(min(128, embedding_dim))
        BLOCK_SIZE_N = triton.next_power_of_2(min(128, embedding_dim))
        grid = (
            triton.cdiv(n_elements, BLOCK_SIZE_M),
            triton.cdiv(embedding_dim, BLOCK_SIZE_N),
        )

        embedding_forward_kernel[grid](
            embeddings,
            indices,
            output,
            n_elements,
            embedding_dim=embedding_dim,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )

        ctx.save_for_backward(indices, embeddings)

        return output.view(*ori_shape, -1)

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output: torch.Tensor):
        indices, embedding_table = ctx.saved_tensors
        grad_output = grad_output.contiguous().view(-1, embedding_table.shape[1])

        cuda_low_precision = (
            grad_output.device.type == "cuda"
            and torch.version.hip is None
            and embedding_table.dtype in (torch.float16, torch.bfloat16)
        )
        n_elements = indices.numel()
        embedding_dim = embedding_table.shape[1]
        # Avoid allocating a second, FP32 table for large vocabularies. Estimate 64 bytes
        # of sort workspace per ID against 4 bytes per FP32 table element.
        small = n_elements <= 64
        if cuda_low_precision and (small or n_elements * 16 < embedding_table.numel()):
            if n_elements == 0:
                return torch.zeros_like(embedding_table), None
            keys, order = indices, None
            if not small:
                # Narrow only the sort keys, never the permutation or the table offsets.
                # For short inputs the conversion costs more than it saves.
                if n_elements >= 4096 and embedding_table.shape[0] <= 2**31:
                    keys = keys.int()
                keys, order = torch.sort(keys, stable=True)
            grad_weight = torch.zeros_like(embedding_table)
            # One warp per sorted tile avoids cross-warp reductions on short runs.
            # Keep the wider tile when needed to fit the CUDA grid.y limit.
            narrow = not small and embedding_dim <= 64 * 65535
            tile = min(64 if narrow else 128, triton.next_power_of_2(embedding_dim))
            rows = triton.next_power_of_2(n_elements) if small else 128
            _embedding_backward_grouped[(n_elements, triton.cdiv(embedding_dim, tile))](
                grad_output,
                keys,
                order,
                grad_weight,
                n_elements,
                embedding_dim,
                tile,
                rows,
                num_warps=1 if narrow else 4,
            )
            return grad_weight, None

        acc_dtype = torch.float32 if cuda_low_precision else embedding_table.dtype
        grad_weight = torch.zeros_like(embedding_table, dtype=acc_dtype)

        BLOCK_SIZE_M = triton.next_power_of_2(min(128, embedding_dim))
        BLOCK_SIZE_N = triton.next_power_of_2(min(128, embedding_dim))
        grid = (
            triton.cdiv(n_elements, BLOCK_SIZE_M),
            triton.cdiv(embedding_dim, BLOCK_SIZE_N),
        )

        embedding_backward_kernel[grid](
            grad_output,
            grad_weight,
            indices,
            n_elements,
            embedding_dim=embedding_dim,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )

        return grad_weight.to(embedding_table.dtype), None
