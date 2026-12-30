"""CPU tests of FLCE orchestration, not validation of the Triton/CuTe kernels."""

import importlib
import math
import weakref

import pytest
import torch
import torch.nn.functional as F

from liger_kernel.ops import fused_linear_cross_entropy as ops
from liger_kernel.transformers import functional

module = importlib.import_module("liger_kernel.transformers.fused_linear_cross_entropy")


class TorchCE:
    """Emulate the in-place CE boundary and check chunk tensor lifetimes."""

    def __init__(self):
        self.previous = None

    def __getitem__(self, grid):
        return self.run

    def run(self, **kw):
        if self.previous is not None:
            assert self.previous() is None, "previous chunk gradient still retained"
        logits = kw["X_ptr"]
        target = kw["Y_ptr"]
        values = logits.float()
        if kw["HAS_SOFTCAPPING"]:
            values = kw["softcap"] * torch.tanh(values / kw["softcap"])
        losses = F.cross_entropy(values, target, ignore_index=kw["ignore_index"], reduction="none")
        valid = target != kw["ignore_index"]
        grads = values.softmax(-1)
        grads[valid, target[valid]] -= 1
        grads[~valid] = 0
        if kw["HAS_SOFTCAPPING"]:
            grads *= 1 - torch.tanh(logits.float() / kw["softcap"]).square()
        if kw["reduction"] == "mean" and kw["n_non_ignore"]:
            losses /= kw["n_non_ignore"]
            grads /= kw["n_non_ignore"]
        kw["loss_ptr"].copy_(losses)
        if kw["HAS_GRADIENTS"]:
            logits.copy_(grads)
        self.previous = weakref.ref(logits)


class TorchScale:
    def __getitem__(self, grid):
        return lambda x, stride, scale, *args, **kwargs: x.mul_(scale)


@pytest.fixture
def cpu_ce(monkeypatch):
    kernel = TorchCE()
    monkeypatch.setattr(ops, "liger_cross_entropy_kernel", kernel)
    monkeypatch.setattr(ops, "element_mul_kernel", TorchScale())
    return kernel


def inputs(dtype=torch.float32):
    # Multiple chunks, with confident, active, and ignored rows.
    x = torch.tensor(
        [[12.0, 0.0], [0.0, 12.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [12.0, 0.0], [0.0, 1.0], [0.0, 12.0]],
        dtype=dtype,
    )
    w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=dtype)
    b = torch.zeros(4, dtype=dtype)
    y = torch.tensor([0, 1, 1, 0, -100, 0, 0, 1])
    return x, w, b, y


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("eps", [0.0, 0.05])
@pytest.mark.parametrize("softcap", [None, 10.0])
@pytest.mark.parametrize("input_grad", [True, False])
def test_cpu_projection_reference(cpu_ce, reduction, eps, softcap, input_grad):
    x, w, b, y = inputs()
    x.requires_grad_(input_grad)
    w.requires_grad_()
    b.requires_grad_()
    loss = functional.liger_fused_linear_cross_entropy(
        x, w, y, b, reduction=reduction, softcap=softcap, skip_grad_norm_eps=eps
    )
    upstream = torch.linspace(-1, 2, len(y)) if reduction == "none" else torch.tensor(2.0)
    loss.backward(upstream)

    xr, wr, br = (t.detach().clone().requires_grad_() for t in (x, w, b))
    logits = xr @ wr.t() + br
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    per_token = F.cross_entropy(logits, y, reduction="none")
    active = ~(per_token.detach() < -math.log1p(-eps / 2)) if eps else torch.ones_like(y, dtype=torch.bool)
    expected = per_token if reduction == "none" else per_token.sum()
    masked = per_token * active
    if reduction == "mean":
        expected = expected / (y != -100).sum()
        masked = masked / (y != -100).sum()
    if reduction != "none":
        masked = masked.sum()
    masked.backward(upstream)
    torch.testing.assert_close(loss, expected)
    if input_grad:
        torch.testing.assert_close(x.grad, xr.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w.grad, wr.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(b.grad, br.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("eps", [0.0, 0.05])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cpu_accumulator_dtype(cpu_ce, eps, dtype):
    x, w, b, y = inputs(dtype)
    x.requires_grad_()
    w.requires_grad_()
    b.requires_grad_()
    loss = functional.liger_fused_linear_cross_entropy(x, w, y, b, accum_dtype=torch.float32, skip_grad_norm_eps=eps)
    loss.backward()
    assert all(t.grad.dtype == dtype and torch.isfinite(t.grad).all() for t in (x, w, b))


def test_nan_loss_is_not_skipped(cpu_ce):
    x, w, b, y = inputs()
    x, y = x[:1], y[:1]
    x[0, 0] = float("nan")
    x.requires_grad_()
    w.requires_grad_()
    loss = functional.liger_fused_linear_cross_entropy(x, w, y, b, skip_grad_norm_eps=0.05)
    loss.backward()
    assert torch.isnan(loss)
    assert torch.isnan(x.grad[0]).any()
    assert torch.isnan(w.grad).any()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_all_ignored(cpu_ce, reduction):
    x, w, b, y = inputs()
    x.requires_grad_()
    w.requires_grad_()
    b.requires_grad_()
    y.fill_(-100)
    loss = functional.liger_fused_linear_cross_entropy(x, w, y, b, reduction=reduction, skip_grad_norm_eps=0.05)
    loss.backward(torch.ones_like(loss))
    assert torch.count_nonzero(loss) == 0
    for t in (x, w, b):
        assert torch.count_nonzero(t.grad) == 0


@pytest.mark.parametrize(
    "option",
    [
        {"ce_weight": torch.ones(4)},
        {"label_smoothing": 0.1},
        {"lse_square_scale": 0.01},
        {"use_token_scaling": True},
    ],
)
def test_unsupported_objective_rejected(option):
    x, w, b, y = inputs()
    with pytest.raises(ValueError, match="standard cross-entropy"):
        functional.liger_fused_linear_cross_entropy(x, w, y, b, skip_grad_norm_eps=0.05, **option)


@pytest.mark.parametrize("wrapper", ["module", "functional"])
def test_legacy_backend_rejects_skip_but_keeps_default_signature(monkeypatch, wrapper):
    class Legacy:
        @staticmethod
        def apply(*args):
            assert len(args) == 15
            return torch.tensor(1.0), None, None, None

    owner = module if wrapper == "module" else functional
    monkeypatch.setattr(owner, "LigerFusedLinearCrossEntropyFunction", Legacy)
    x, w, b, y = inputs()

    def run(eps):
        if wrapper == "module":
            return module.LigerFusedLinearCrossEntropyLoss(skip_grad_norm_eps=eps)(w, x, y, b)
        return functional.liger_fused_linear_cross_entropy(x, w, y, b, skip_grad_norm_eps=eps)

    assert run(0.0) == 1.0
    with pytest.raises(NotImplementedError, match="selected FLCE backend"):
        run(0.05)


def test_inner_dispatch_and_deferred_backward(cpu_ce, monkeypatch):
    calls = []

    def dispatch(
        op,
        logits,
        target,
        ce_weight,
        ignore,
        z_scale,
        smoothing,
        reduction,
        softcap,
        n_non_ignore,
        weight_sum,
        total_weight,
        return_z,
        return_acc,
        return_pred,
        compute_gradients,
        *,
        impl,
        mode,
    ):
        calls.append((impl, mode, compute_gradients))
        losses = torch.empty(len(target), dtype=torch.float32)
        cpu_ce.run(
            X_ptr=logits,
            Y_ptr=target,
            ignore_index=ignore,
            reduction=reduction,
            n_non_ignore=n_non_ignore,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=compute_gradients,
            loss_ptr=losses,
        )
        return losses, None, None, None, logits

    monkeypatch.setattr(ops, "dispatch", dispatch)
    x, w, b, y = inputs()
    x.requires_grad_()
    w.requires_grad_()
    loss, _, _, _ = ops.LigerFusedLinearCrossEntropyFunction.apply(
        x,
        w,
        y,
        b,
        None,
        -100,
        0.0,
        0.0,
        "none",
        None,
        False,
        None,
        False,
        False,
        False,
        "test-inner",
        "default",
        1,
        0.05,
    )
    loss.backward(torch.arange(len(y), dtype=torch.float32))
    assert {call[:2] for call in calls} == {("test-inner", "default")}
    assert {call[2] for call in calls} == {False, True}
    assert torch.count_nonzero(x.grad[[0, 1, 5, 7]]) == 0


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_frozen_input_still_trains_parameters(cpu_ce, reduction):
    x, w, b, y = inputs()
    x, y = x[2:3], y[2:3]
    w.requires_grad_()
    b.requires_grad_()
    loss = functional.liger_fused_linear_cross_entropy(x, w, y, b, reduction=reduction, skip_grad_norm_eps=0.05)
    loss.backward()
    assert w.grad is not None and torch.count_nonzero(w.grad) > 0
    assert b.grad is not None and torch.count_nonzero(b.grad) > 0


def test_all_skipped_chunks_release_logits(cpu_ce):
    x, w, b, y = inputs()
    x[:] = torch.tensor([30.0, 0.0])
    y.fill_(0)
    x.requires_grad_()
    w.requires_grad_()
    loss = functional.liger_fused_linear_cross_entropy(x, w, y, b, skip_grad_norm_eps=0.05)
    loss.backward()
    assert torch.count_nonzero(x.grad) == 0
    assert torch.count_nonzero(w.grad) == 0
