import pytest
import torch

from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.functional import liger_fused_linear_jsd
from liger_kernel.transformers.functional import liger_fused_linear_kl_div
from liger_kernel.utils import infer_device


@pytest.mark.parametrize("loss_type", ["cross_entropy", "jsd", "kl_div"])
def test_fused_linear_repeated_backward(loss_type):
    """Each backward must use the original gradients and leave previous results untouched."""
    device = infer_device()
    x = torch.randn(8, 32, device=device, requires_grad=True)
    weight = torch.randn(64, 32, device=device, requires_grad=True)
    inputs = (x, weight)
    if loss_type == "cross_entropy":
        bias = torch.randn(64, device=device, requires_grad=True)
        inputs = (*inputs, bias)
        loss = liger_fused_linear_cross_entropy(x, weight, torch.randint(64, (8,), device=device), bias)
    elif loss_type == "jsd":
        loss = liger_fused_linear_jsd(x, weight, torch.randn_like(x), torch.randn_like(weight))
    else:
        target = torch.randn(8, 64, device=device).softmax(dim=-1)
        loss = liger_fused_linear_kl_div(x, weight, target)

    unit = torch.autograd.grad(loss, inputs, retain_graph=True)
    # Snapshot before any scaled backward can overwrite the reference.
    expected = tuple(g.clone() for g in unit)
    first = torch.autograd.grad(0.5 * loss, inputs, retain_graph=True)
    second = torch.autograd.grad(-2.0 * loss, inputs)

    torch.testing.assert_close(second, tuple(-2.0 * g for g in expected))
    torch.testing.assert_close(first, tuple(0.5 * g for g in expected))
    torch.testing.assert_close(unit, expected)
