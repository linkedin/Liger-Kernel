import pytest
import torch

from torch.nn import Embedding

from liger_kernel.transformers.experimental.embedding import LigerEmbedding
from liger_kernel.utils import infer_device

device = infer_device()

SLEEP_SECONDS = 0.1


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


@pytest.mark.parametrize(
    "num_embeddings, embedding_dim, indices_shape",
    [
        (16, 1, (8,)),
        (32, 7, (2, 9)),
        (100, 60, (4, 17)),
        (128, 64, (3, 5, 7)),
        (1000, 500, (2, 128)),
        (4096, 768, (4, 256)),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 2e-2, 2e-2),
        (torch.float16, 5e-3, 5e-3),
    ],
)
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
def test_embedding_segmented_backward_correctness(
    num_embeddings, embedding_dim, indices_shape, dtype, atol, rtol, index_dtype
):
    from liger_kernel.ops.experimental.embedding import LigerEmbeddingFunction

    torch.manual_seed(42)
    weight = torch.randn(num_embeddings, embedding_dim, device=device, dtype=dtype)
    indices = torch.randint(0, num_embeddings, indices_shape, device=device, dtype=index_dtype)
    grad_output = torch.randn(*indices_shape, embedding_dim, device=device, dtype=dtype)

    w_ref = weight.clone().requires_grad_(True)
    w_lig = weight.clone().requires_grad_(True)

    out_ref = torch.nn.functional.embedding(indices, w_ref)
    out_lig = LigerEmbeddingFunction.apply(w_lig, indices)
    torch.testing.assert_close(out_lig, out_ref, atol=atol, rtol=rtol)

    out_ref.backward(grad_output)
    out_lig.backward(grad_output)
    torch.testing.assert_close(w_lig.grad, w_ref.grad, atol=atol, rtol=rtol)


def test_embedding_segmented_backward_edge_cases_and_determinism():
    from liger_kernel.ops.experimental.embedding import LigerEmbeddingFunction

    torch.manual_seed(0)
    # Empty indices
    w = torch.randn(32, 64, device=device, dtype=torch.float32, requires_grad=True)
    empty_idx = torch.empty((0,), device=device, dtype=torch.int64)
    out_empty = LigerEmbeddingFunction.apply(w, empty_idx)
    assert out_empty.shape == (0, 64)
    out_empty.sum().backward()
    assert torch.equal(w.grad, torch.zeros_like(w))

    # Single token & all-identical heavy duplicate tokens
    for shape in [(1,), (1024,)]:
        w1 = torch.randn(64, 128, device=device, dtype=torch.float32, requires_grad=True)
        w2 = w1.detach().clone().requires_grad_(True)
        idx = torch.zeros(shape, device=device, dtype=torch.int64)
        dy = torch.randn(*shape, 128, device=device, dtype=torch.float32)
        LigerEmbeddingFunction.apply(w1, idx).backward(dy)
        torch.nn.functional.embedding(idx, w2).backward(dy)
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)

    # Large batch > 65535 tokens (exceeds CUDA gridDim.y limit)
    V, D, N = 1024, 256, 70000
    w1 = torch.randn(V, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    idx = torch.randint(0, V, (N,), device=device, dtype=torch.int64)
    dy = torch.randn(N, D, device=device, dtype=torch.bfloat16)
    LigerEmbeddingFunction.apply(w1, idx).backward(dy)
    torch.nn.functional.embedding(idx, w2).backward(dy)
    torch.testing.assert_close(w1.grad, w2.grad, atol=2e-2, rtol=2e-2)

    # Bitwise determinism across repeated backward passes with skewed token frequencies
    w_det = torch.randn(256, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    ranks = torch.arange(1, 257, device=device, dtype=torch.float32)
    probs = 1.0 / ranks
    probs /= probs.sum()
    idx_det = torch.multinomial(probs, 4096, replacement=True)
    dy_det = torch.randn(4096, 512, device=device, dtype=torch.bfloat16)
    grads = []
    for _ in range(5):
        wg = w_det.detach().clone().requires_grad_(True)
        LigerEmbeddingFunction.apply(wg, idx_det).backward(dy_det)
        grads.append(wg.grad)
    for g in grads[1:]:
        assert torch.equal(g, grads[0])
