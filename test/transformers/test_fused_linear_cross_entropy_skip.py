import math

import pytest
import torch
import torch.nn.functional as F

from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from liger_kernel.utils import infer_device

device = infer_device()


def test_certified_l1_gradient_norm_identity():
    """Verify exact mathematical identity ||p - e_y||_1 == 2 * (1 - exp(-loss))."""
    torch.manual_seed(0)
    logits = torch.randn(128, 256, dtype=torch.float64)
    targets = torch.randint(0, 256, (128,))
    probs = F.softmax(logits, dim=-1)
    one_hot = F.one_hot(targets, num_classes=256).to(torch.float64)
    l1_exact = (probs - one_hot).abs().sum(dim=-1)
    losses = F.cross_entropy(logits, targets, reduction="none")
    l1_bound = 2.0 * (1.0 - torch.exp(-losses))
    torch.testing.assert_close(l1_exact, l1_bound, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("bad_eps", [-0.01, 2.0, 2.5])
def test_skip_grad_norm_eps_validation(bad_eps):
    with pytest.raises(ValueError, match="skip_grad_norm_eps"):
        LigerFusedLinearCrossEntropyLoss(skip_grad_norm_eps=bad_eps)


@pytest.mark.skipif(device != "cuda", reason="Liger FLCE Triton kernel requires CUDA")
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_certified_skip_matches_active_token_reference(reduction):
    torch.manual_seed(42)
    BT, H, V = 64, 64, 512
    w = F.normalize(torch.randn(V, H, device=device, dtype=torch.float32), dim=-1)
    b = torch.randn(V, device=device, dtype=torch.float32) * 0.05
    target = torch.randint(0, V, (BT,), device=device)
    x = torch.randn(BT, H, device=device, dtype=torch.float32) * 0.5
    with torch.no_grad():
        x[:32] = w[target[:32]] * 25.0

    eps = 0.05
    tau = -math.log(1.0 - 0.5 * eps)

    x_s, w_s, b_s = x.clone().requires_grad_(), w.clone().requires_grad_(), b.clone().requires_grad_()
    loss_s = liger_fused_linear_cross_entropy(x_s, w_s, target, b_s, reduction=reduction, skip_grad_norm_eps=eps)
    loss_s.backward()

    x_r, w_r, b_r = x.clone().requires_grad_(), w.clone().requires_grad_(), b.clone().requires_grad_()
    per_tok = F.cross_entropy(x_r @ w_r.t() + b_r, target, reduction="none")
    active = per_tok.detach() >= tau
    assert active[:32].sum() == 0 and active[32:].sum() > 0
    loss_full = per_tok.mean() if reduction == "mean" else per_tok.sum()
    loss_act = (per_tok * active.float()).sum() / BT if reduction == "mean" else (per_tok * active.float()).sum()
    loss_act.backward()

    torch.testing.assert_close(loss_s, loss_full, atol=1e-4, rtol=1e-4)
    assert torch.count_nonzero(x_s.grad[~active]) == 0
    torch.testing.assert_close(x_s.grad[active], x_r.grad[active], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_s.grad, w_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(b_s.grad, b_r.grad, atol=1e-4, rtol=1e-4)
