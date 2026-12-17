"""CuTe DSL impls under ``torch.compile``: custom ops instead of graph breaks.

Skipped (never failed) without CUDA sm_90+ or the ``nvidia-cutlass-dsl`` package.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="CuTe DSL impls need CUDA sm_90+",
)


@pytest.fixture(scope="module")
def ln_mod():
    pytest.importorskip("cutlass.cute")
    from liger_kernel.ops.backends._cutedsl import layer_norm as mod

    return mod


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_bias", [True, False])
def test_layer_norm_custom_op_opcheck(ln_mod, dtype, has_bias):
    x = torch.randn(64, 1024, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(1024, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(1024, device="cuda", dtype=dtype, requires_grad=True) if has_bias else None
    torch.library.opcheck(ln_mod._ln_fwd_op, (x, w, b, 1e-6))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 128, 2048), (8, 4096)])
def test_layer_norm_compiles_fullgraph(ln_mod, dtype, shape):
    from liger_kernel.functional import layer_norm

    torch.manual_seed(0)
    H = shape[-1]
    x = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(H, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(H, device="cuda", dtype=dtype, requires_grad=True)

    def f(x, w, b):
        return torch.nn.functional.gelu(layer_norm(x, w, b, 1e-6, impl="nvidia-cutedsl")).float().square().mean()

    ref = f(x, w, b)
    gref = torch.autograd.grad(ref, (x, w, b))
    torch._dynamo.reset()
    out = torch.compile(f, fullgraph=True)(x, w, b)
    g = torch.autograd.grad(out, (x, w, b))
    tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.bfloat16 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, ref, **tol)
    for a, e in zip(g, gref):
        torch.testing.assert_close(a.float(), e.float(), **tol)
