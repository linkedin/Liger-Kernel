from unittest.mock import patch

import pytest
import torch

from liger_kernel.functional import layer_norm
from test.cutedsl.test_gap_ops import skip_no_cutedsl

pytestmark = skip_no_cutedsl


def _run_cutedsl(x, ref):
    from liger_kernel.ops.backends._cutedsl import layer_norm as backend

    with patch.object(backend, "_layer_norm_cutedsl_forward", wraps=backend._layer_norm_cutedsl_forward) as forward:
        out = layer_norm(x, ref.weight, ref.bias, ref.eps, impl="nvidia-cutedsl")
    forward.assert_called_once()
    return out


@pytest.mark.parametrize("layout", ["transposed", "strided"])
def test_layer_norm_noncontiguous(layout):
    if layout == "transposed":
        x = torch.randn(16, 4, 256, device="cuda").transpose(0, 1)
    else:
        x = torch.randn(4, 16, 512, device="cuda")[..., ::2]
    x.requires_grad_()
    ref = torch.nn.LayerNorm(256, device="cuda")
    ref.weight = torch.nn.Parameter(torch.randn(512, device="cuda")[::2])
    ref.bias = torch.nn.Parameter(torch.randn(512, device="cuda")[::2])
    grad_output = torch.randn(16, 4, 256, device="cuda").transpose(0, 1)

    actual = _run_cutedsl(x, ref)
    expected = ref(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    inputs = (x, ref.weight, ref.bias)
    actual_grads = torch.autograd.grad(actual, inputs, grad_output)
    expected_grads = torch.autograd.grad(expected, inputs, grad_output)
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_layer_norm_transposed_no_grad():
    x = torch.randn(4, 2, 16384, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    ref = torch.nn.LayerNorm(16384, device="cuda", dtype=x.dtype)
    torch.testing.assert_close(_run_cutedsl(x, ref), ref(x), atol=2e-2, rtol=2e-2)
