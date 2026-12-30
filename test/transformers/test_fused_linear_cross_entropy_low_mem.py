import pytest
import torch

from test.utils import assert_verbose_allclose
from test.utils import set_seed

from liger_kernel.transformers.functional import CrossEntropyOutput
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from liger_kernel.utils import infer_device

device = infer_device()
set_seed()


def _torch_reference(x, w, target, bias, ignore_index, lse_square_scale, label_smoothing, reduction, softcap):
    logits = x @ w.t()
    if bias is not None:
        logits = logits + bias
    logits = logits.float()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = torch.nn.functional.cross_entropy(
        logits, target, ignore_index=ignore_index, label_smoothing=label_smoothing, reduction="none"
    )
    valid = target != ignore_index
    lse = torch.logsumexp(logits, dim=-1)
    z_loss = torch.where(valid, lse_square_scale * lse * lse, 0.0)
    loss = loss + z_loss
    if reduction == "mean":
        n = valid.sum()
        return loss.sum() / n, z_loss.sum() / n
    if reduction == "sum":
        return loss.sum(), z_loss.sum()
    return loss, z_loss


@pytest.mark.parametrize(
    "BT, H, V",
    [
        (37, 64, 1000),  # several vocab tiles, ragged last tile, odd token count
        (256, 128, 4096),
        (64, 256, 503),  # vocab smaller than one tile
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-4),
        (torch.bfloat16, 5e-2, 5e-2),
    ],
)
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize(
    "bias, lse_square_scale, label_smoothing, softcap",
    [
        (False, 0.0, 0.0, None),
        (True, 1e-4, 0.1, None),
        (False, 0.0, 0.0, 30.0),
        (True, 1e-4, 0.1, 30.0),
    ],
)
@pytest.mark.parametrize("chunk_mem_const", [1, 4])
def test_correctness(
    BT, H, V, dtype, atol, rtol, reduction, bias, lse_square_scale, label_smoothing, softcap, chunk_mem_const
):
    ignore_index = -100
    x = torch.randn(BT, H, device=device, dtype=dtype)
    w = torch.randn(V, H, device=device, dtype=dtype) * (H**-0.5)
    b = torch.randn(V, device=device, dtype=dtype) if bias else None
    target = torch.randint(0, V, (BT,), device=device)
    target[::7] = ignore_index

    x1, w1 = x.clone().requires_grad_(), w.clone().requires_grad_()
    x2, w2 = x.clone().requires_grad_(), w.clone().requires_grad_()
    b1 = b.clone().requires_grad_() if bias else None
    b2 = b.clone().requires_grad_() if bias else None

    out = liger_fused_linear_cross_entropy(
        x1,
        w1,
        target,
        b1,
        ignore_index=ignore_index,
        lse_square_scale=lse_square_scale,
        label_smoothing=label_smoothing,
        reduction=reduction,
        softcap=softcap,
        return_z_loss=True,
        chunk_mem_const=chunk_mem_const,
        low_memory=True,
    )
    assert isinstance(out, CrossEntropyOutput)
    ref_loss, ref_z = _torch_reference(
        x2, w2, target, b2, ignore_index, lse_square_scale, label_smoothing, reduction, softcap
    )
    assert_verbose_allclose(out.loss, ref_loss.to(out.loss.dtype), atol=atol, rtol=rtol)
    assert_verbose_allclose(out.z_loss.float(), ref_z.float(), atol=atol, rtol=rtol)

    grad_out = torch.rand_like(ref_loss) if reduction == "none" else torch.tensor(0.7, device=device)
    (out.loss * grad_out).sum().backward()
    (ref_loss * grad_out).sum().backward()
    assert_verbose_allclose(x1.grad, x2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(w1.grad, w2.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(b1.grad, b2.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("reduction", ["mean", "none"])
def test_module_matches_functional(reduction):
    BT, H, V = 96, 64, 777
    x = torch.randn(BT, H, device=device)
    w = torch.randn(V, H, device=device) * 0.1
    target = torch.randint(0, V, (BT,), device=device)
    module = LigerFusedLinearCrossEntropyLoss(reduction=reduction, low_memory=True)
    a = module(w, x, target)
    b = liger_fused_linear_cross_entropy(x, w, target, reduction=reduction, low_memory=True)
    assert torch.equal(a, b)


def test_all_ignored_is_zero_with_zero_grads():
    BT, H, V = 16, 32, 300
    x = torch.randn(BT, H, device=device, requires_grad=True)
    w = torch.randn(V, H, device=device, requires_grad=True)
    target = torch.full((BT,), -100, device=device)
    loss = liger_fused_linear_cross_entropy(x, w, target, low_memory=True)
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(x.grad) == 0
    assert torch.count_nonzero(w.grad) == 0


@pytest.mark.parametrize("kwarg", ["use_token_scaling", "return_token_accuracy", "return_predicted_tokens"])
def test_unsupported_options_raise(kwarg):
    with pytest.raises(NotImplementedError):
        LigerFusedLinearCrossEntropyLoss(low_memory=True, **{kwarg: True})


def test_saves_no_vocab_sized_tensor():
    BT, H, V = 64, 32, 2048
    x = torch.randn(BT, H, device=device, requires_grad=True)
    w = torch.randn(V, H, device=device, requires_grad=True)
    target = torch.randint(0, V, (BT,), device=device)
    loss = liger_fused_linear_cross_entropy(x, w, target, low_memory=True)
    saved = [t for t in loss.grad_fn.saved_tensors if t is not None]
    own = [t for t in saved if t.data_ptr() not in (x.data_ptr(), w.data_ptr())]
    # Only per-token state (lse, target) and the scalar divisor: nothing of size V x H.
    assert all(t.numel() <= BT for t in own), [tuple(t.shape) for t in own]


@pytest.mark.skipif(device != "cuda", reason="bf16 GEMM accumulation semantics are what this checks")
def test_bf16_weight_grad_is_not_worse_than_fp32_accumulation():
    # #512: with bf16 parameters the default path rounds grad_weight to bf16 once per
    # token chunk. The low-memory path reduces over all tokens inside one GEMM per
    # vocab tile, so it should be at least as accurate as accum_dtype=torch.float32.
    BT, H, V = 8192, 512, 16384
    x = torch.randn(BT, H, device=device)
    w = torch.randn(V, H, device=device) * (H**-0.5)
    target = torch.randint(0, V, (BT,), device=device)
    xb, wb = x.bfloat16(), w.bfloat16()

    xr, wr = xb.float().requires_grad_(), wb.float().requires_grad_()
    torch.nn.functional.cross_entropy(xr @ wr.t(), target).backward()

    def rel_err(**kwargs):
        a, b = xb.clone().requires_grad_(), wb.clone().requires_grad_()
        liger_fused_linear_cross_entropy(a, b, target, **kwargs).backward()
        return ((b.grad.float() - wr.grad).norm() / wr.grad.norm()).item()

    low_mem = rel_err(low_memory=True)
    fp32_accum = rel_err(accum_dtype=torch.float32)
    bf16_accum = rel_err()
    assert low_mem <= fp32_accum * 1.05, (low_mem, fp32_accum)
    assert low_mem < bf16_accum, (low_mem, bf16_accum)
