import pytest
import torch

from torch.nn import Embedding

from liger_kernel.transformers.experimental.embedding import LigerEmbedding
from liger_kernel.utils import infer_device

device = infer_device()

SLEEP_SECONDS = 0.1


@pytest.mark.skipif(device != "cuda" or torch.version.hip is not None, reason="CUDA embedding backward")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "count, mixed",
    [(1, False), (64, True), (65, True), (4096, False), (4097, True), (65536, False), (65537, True)],
)
def test_embedding_repeated_indices_cuda(dtype, index_dtype, count, mixed):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 requires a supported GPU")

    # Exercise partial column tiles and keep even the largest FP16 sum finite.
    vocab_size, width = 512, 257
    ids = torch.ones(count, dtype=index_dtype)
    grad = torch.full((count, width), 0.25, dtype=dtype)
    if mixed:
        # Interleave the hot row with padding and other IDs, including a nonuniform gradient.
        ids[1::2] = torch.arange(count // 2, dtype=index_dtype) % vocab_size
        grad[1::2, ::2] = -0.5
        grad[0, 0] = 4096

    expected = torch.zeros(vocab_size, width, dtype=torch.float32)
    expected.index_add_(0, ids.long(), grad.float())
    expected[0].zero_()

    layer = LigerEmbedding(vocab_size, width, padding_idx=0).to(device=device, dtype=dtype)
    layer(ids.to(device)).backward(grad.to(device))
    torch.testing.assert_close(layer.weight.grad.cpu(), expected.to(dtype), rtol=0, atol=0)


@pytest.mark.skipif(device != "cuda" or torch.version.hip is not None, reason="CUDA embedding backward")
@pytest.mark.parametrize("count", [4095, 4096, 65537])
def test_embedding_sorted_cuda(count):
    # Cover both sides of the sort-key conversion and more IDs than fit in grid.y.
    # Use distinct columns and a partial last tile to catch misplaced writes.
    vocab_size, width = 65539, 67
    ids = torch.randint(vocab_size, (count,), dtype=torch.int64)
    ids[::4] = vocab_size - 1
    ids[1::8] = 0
    grad = torch.randint(-3, 4, (count, width)).to(torch.float16)
    expected = torch.zeros(vocab_size, width, dtype=torch.float32)
    expected.index_add_(0, ids, grad.float())

    layer = LigerEmbedding(vocab_size, width).to(device=device, dtype=torch.float16)
    layer(ids.to(device)).backward(grad.to(device))
    torch.testing.assert_close(layer.weight.grad.cpu(), expected.half(), rtol=0, atol=0)


@pytest.mark.skip(reason="LigerEmbedding is under experimentation")
@pytest.mark.parametrize(
    "num_embeddings, embedding_dim, padding_idx",
    [
        (100, 64, None),
        (100, 64, None),
        (1000, 128, None),
        (100, 60, None),
        (100, 60, None),
        (1000, 120, None),
        (1000, 500, None),
        (30522, 768, None),
        (100, 64, 0),
        (1000, 128, 50),
        (30522, 768, 1),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol, device",
    [
        (torch.float32, 1e-6, 1e-5, device),
    ],
)
def test_embedding_correctness(num_embeddings, embedding_dim, padding_idx, dtype, atol, rtol, device):
    print(f"\nTesting embedding with size: ({num_embeddings}, {embedding_dim}), padding_idx: {padding_idx}")
    torch.manual_seed(42)

    torch_embedding = Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx).to(dtype).to(device)
    liger_embedding = LigerEmbedding(num_embeddings, embedding_dim, padding_idx=padding_idx).to(dtype).to(device)
    liger_embedding.weight.data.copy_(torch_embedding.weight.data)

    if padding_idx is not None:
        input_ids = torch.randint(0, num_embeddings, (32 * 10,), device=device)
        input_ids[torch.randint(0, 32 * 10, (32 * 10 // 10,))] = padding_idx
    else:
        input_ids = torch.randint(0, num_embeddings, (32 * 10,), device=device)

    torch_output = torch_embedding(input_ids).view(32, 10, -1)
    liger_output = liger_embedding(input_ids).view(32, 10, -1)

    assert torch.allclose(torch_output, liger_output, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(torch_output)

    torch_output.backward(grad_output)
    liger_output.backward(grad_output)

    assert torch.allclose(torch_embedding.weight.grad, liger_embedding.weight.grad, atol=atol, rtol=rtol)
