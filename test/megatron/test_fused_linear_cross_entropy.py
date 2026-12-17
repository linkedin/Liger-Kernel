import math

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from liger_kernel.megatron import LigerMegatronFusedLinearCrossEntropy as FLCE

has_cuda = torch.version.hip is None and torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not has_cuda, reason="requires CUDA")
requires_bf16 = pytest.mark.skipif(
    not has_cuda or torch.cuda.get_device_capability()[0] < 8, reason="requires bfloat16"
)


def _check_parity(dtype, local_vocab, chunk_size, flat=False, group=None):
    rank, size = (0, 1) if group is None else (dist.get_rank(group), dist.get_world_size(group))
    vocab = size * local_vocab
    shard = slice(rank * local_vocab, (rank + 1) * local_vocab)
    rng = torch.Generator().manual_seed(42)

    def values(shape):
        # Dyadic inputs keep dot products exactly representable across GEMM shapes.
        return torch.randint(-2, 3, shape, generator=rng).to(device="cuda", dtype=dtype) / 4

    x_ref = values((15, 16) if flat else (5, 3, 16)).requires_grad_()
    w_ref = values((vocab, 16)).requires_grad_()
    x = x_ref.detach().clone().requires_grad_()
    w = w_ref[shard].detach().clone().requires_grad_()
    target = torch.arange(15, device="cuda") * (vocab // 2 + 1) % vocab
    target[1] = vocab // 2
    target[3::5] = 2
    target[-1] = vocab - 1
    if not flat:
        target = target.view(3, 5).t()

    ref_logits = F.linear(x_ref, w_ref).reshape(-1, vocab).float()
    ref = F.cross_entropy(ref_logits, target.reshape(-1), ignore_index=2, reduction="none").reshape_as(target)
    loss = FLCE(ignore_index=2, chunk_size=chunk_size)(x, w, target, tp_group=group)
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-5)
    assert loss[target == 2].count_nonzero() == 0

    upstream = (torch.arange(15, device="cuda").reshape_as(target).float() - 7) / 8
    grads = [upstream]
    if chunk_size is not None and chunk_size >= target.numel():
        grads.append(upstream.roll(1, 0))
    rtol, atol = (0.02, 0.003) if dtype == torch.bfloat16 else (0.003, 0.0004)
    for i, grad in enumerate(grads):
        keep = i + 1 < len(grads)
        dx_ref, dw_ref = torch.autograd.grad(ref, (x_ref, w_ref), grad, retain_graph=keep)
        dx, dw = torch.autograd.grad(loss, (x, w), grad, retain_graph=keep)
        torch.testing.assert_close(dx, dx_ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(dw, dw_ref[shard], rtol=rtol, atol=atol)
        assert dx[target == 2].count_nonzero() == 0


@pytest.mark.parametrize(
    "dtype, vocab, chunk_size, flat",
    [
        (torch.float16, 65, None, True),
        (torch.float16, 65537, 4, False),
        (torch.float16, 65, 16, False),
        pytest.param(torch.bfloat16, 65, 15, False, marks=requires_bf16),
    ],
)
def test_tp1_matches_full_vocab(dtype, vocab, chunk_size, flat):
    _check_parity(dtype, vocab, chunk_size, flat)


def _tp_worker(rank, init_method):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=2)
    try:
        _check_parity(torch.float16, 65, 4, group=dist.group.WORLD)
        _check_parity(torch.float16, 65, None, flat=True)  # None remains local with WORLD initialized.
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(), reason="requires two NCCL GPUs")
def test_tp2_matches_full_vocab(tmp_path):
    mp.spawn(_tp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_all_ignored_zero_loss_and_gradients():
    x = torch.ones(3, 16, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.ones_like(x, requires_grad=True)
    target = torch.full((3,), -100, device="cuda")
    loss = FLCE(chunk_size=2)(x, w, target)
    loss.sum().backward()
    for tensor in (loss, x.grad, w.grad):
        assert tensor.count_nonzero() == 0


@requires_bf16
def test_dominant_target_preserves_loss_and_weight_gradient():
    x = torch.ones(1, 1, device="cuda", dtype=torch.bfloat16)
    w = torch.tensor([[0], [20]], device="cuda", dtype=x.dtype, requires_grad=True)
    loss = FLCE()(x, w, torch.ones(1, device="cuda", dtype=torch.long))
    loss.backward()
    tail = math.exp(-20)
    assert loss.item() == pytest.approx(math.log1p(tail), rel=1e-4, abs=0)
    assert w.grad[1].item() == pytest.approx(-tail / (1 + tail), rel=0.01, abs=0)


def test_rejects_mismatched_target_shape():
    x = torch.ones(3, 2, 16, device="cuda", dtype=torch.float16)
    w = x.new_ones((7, 16))
    target = torch.zeros(2, 3, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError):
        FLCE()(x, w, target)


def test_negative_overflow_in_first_tile():
    x = torch.full((1, 1), 256.0, device="cuda", dtype=torch.float16, requires_grad=True)
    w = x.new_zeros((8192, 1))
    w[:4096] = -256
    loss = FLCE()(x, w, torch.tensor([4096], device="cuda"))
    loss.backward()
    assert loss.item() == pytest.approx(math.log(4096))
    assert x.grad.item() == 0


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5])
def test_rejects_invalid_chunk_size(chunk_size):
    x = torch.ones(3, 16, device="cuda", dtype=torch.float16)
    target = torch.zeros(3, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError):
        FLCE(chunk_size=chunk_size)(x, x, target)
