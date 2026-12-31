import math

import pytest
import torch
import torch.nn.functional as F

from test.utils import assert_verbose_allclose
from test.utils import supports_bfloat16

from liger_kernel.ops import LigerLatentMoEFunction
from liger_kernel.transformers import LigerNormalizedLatentMoE
from liger_kernel.transformers.functional import liger_normalized_latent_moe
from liger_kernel.transformers.functional import liger_rms_norm
from liger_kernel.utils import infer_device

device = infer_device()
pytestmark = pytest.mark.skipif(device != "cuda", reason="Requires a CUDA device")


def _reference(x, gamma, weight, eps=1e-6, offset=0.0):
    # Kimi K3 Eq. (11): x is the weighted aggregate of the routed experts
    # for the up-projection. The same operation also works with a down-projection.
    x_fp32 = x.float()
    z = x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + eps)
    if gamma is not None:
        z = z * (gamma.float() + offset)
    return F.linear(z.to(x.dtype), weight)


@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 2e-3, 2e-3),
        pytest.param(
            torch.bfloat16, 1.6e-2, 1.6e-2, marks=pytest.mark.skipif(not supports_bfloat16(), reason="Requires bf16")
        ),
    ],
)
@pytest.mark.parametrize(
    "shape,out_features,eps,offset",
    [
        ((7,), 3, 1e-6, 0.0),
        ((3, 5, 79), 37, 1e-3, 1.0),
        ((73, 771), 131, 1e-4, 0.0),
        ((17, 768), 128, 1e-5, 0.0),
        ((3, 85, 1536), 256, 1e-6, 1.0),
        ((2049, 4096), 384, 1e-5, 0.0),
        ((129, 384), 4096, 1e-6, 0.0),
    ],
)
def test_projection(shape, out_features, eps, offset, dtype, atol, rtol):
    layer = LigerNormalizedLatentMoE(shape[-1], out_features, eps, offset, device=device, dtype=dtype)
    x = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        layer.gamma.uniform_(-0.5, 1.5)
    inputs = (x, layer.gamma, layer.weight)
    actual = layer(x)
    expected = _reference(*inputs, eps, offset)
    assert actual.dtype == dtype
    assert_verbose_allclose(actual, expected, atol=atol, rtol=rtol)

    dy = torch.randn_like(expected)
    grads = torch.autograd.grad(actual, inputs, dy)
    refs = torch.autograd.grad(expected, inputs, dy)
    # Parameter gradients sum independent contributions across tokens.
    tokens = x.numel() // x.shape[-1]
    for name, grad, ref in zip(("x", "gamma", "weight"), grads, refs):
        assert grad.dtype == ref.dtype
        assert torch.isfinite(grad).all()
        tol = atol if name == "x" else atol * math.sqrt(tokens)
        assert_verbose_allclose(grad, ref, atol=tol, rtol=rtol, extra_info=name)


@pytest.mark.parametrize("affine", [False, True])
def test_strided_inputs_and_upstream_gradient(affine):
    x = torch.randn(5, 7, 83, device=device, dtype=torch.float16).transpose(0, 1).requires_grad_()
    weight = torch.randn(83, 41, device=device, dtype=x.dtype).t().requires_grad_()
    gamma = torch.randn(166, device=device)[::2].requires_grad_() if affine else None
    dy = torch.randn(7, 5, 82, device=device, dtype=x.dtype)[..., ::2]
    dy_before = dy.clone()
    inputs = (x, weight, gamma) if affine else (x, weight)
    actual = liger_normalized_latent_moe(x, gamma, weight, eps=1e-4, offset=1.0)
    expected = _reference(x, gamma, weight, eps=1e-4, offset=1.0)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.002)
    for grad, ref in zip(torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy)):
        torch.testing.assert_close(grad, ref, atol=0.02, rtol=0.002)
    torch.testing.assert_close(dy, dy_before, atol=0, rtol=0)


@pytest.mark.parametrize("grad_index", [0, 1, 2])
def test_frozen_parameters_and_zero_rows(grad_index):
    inputs = (
        torch.randn(3, 17, device=device),
        torch.randn(17, device=device),
        torch.randn(13, 17, device=device),
    )
    inputs[0][0].zero_()
    inputs[grad_index].requires_grad_()
    actual = LigerLatentMoEFunction.apply(*inputs)
    expected = _reference(*inputs)
    grad = torch.autograd.grad(actual.sum(), inputs[grad_index])[0]
    ref = torch.autograd.grad(expected.sum(), inputs[grad_index])[0]
    torch.testing.assert_close(grad, ref)


def test_routed_up_projection():
    # Eq. (11) normalizes the aggregate, after dispatch and before adding the
    # shared branch. Gradients must flow back through routing and W_down too.
    x, down, logits, gamma, up = (
        torch.randn(shape, device=device, requires_grad=True) for shape in ((11, 23), (7, 23), (11, 2), (7,), (23, 7))
    )
    inputs = (x, down, logits, gamma, up)

    def routed(projection):
        z = F.linear(x, down)
        experts = torch.stack((F.silu(z), z.tanh()), dim=1)
        aggregate = (logits.softmax(-1).unsqueeze(-1) * experts).sum(dim=1)
        return x.square() + projection(aggregate, gamma, up)

    actual = routed(liger_normalized_latent_moe)
    expected = routed(_reference)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(expected)
    for grad, ref in zip(torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy)):
        torch.testing.assert_close(grad, ref, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_extreme_row_scales(dtype):
    # Squaring the large row in FP16 would overflow. Epsilon dominates the tiny row.
    x = torch.randn(3, 129, device=device, dtype=dtype)
    x[0] *= 512
    x[1] *= 1e-5
    layer = LigerNormalizedLatentMoE(129, 67, offset=1.0, device=device, dtype=dtype)
    inputs = (x.requires_grad_(), layer.gamma, layer.weight)
    actual = layer(x)
    expected = _reference(*inputs, offset=1.0)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(actual)
    for grad, ref in zip(torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy)):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, ref, atol=1e-4, rtol=2e-3 if dtype == torch.float16 else 1e-5)


def test_empty_tokens():
    layer = LigerNormalizedLatentMoE(19, 11, device=device)
    x = torch.empty(2, 0, 19, device=device, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 0, 11)
    y.sum().backward()
    for t in (x, layer.gamma, layer.weight):
        torch.testing.assert_close(t.grad, torch.zeros_like(t))


@pytest.mark.filterwarnings("ignore:Input .* is not a double precision floating point")
def test_gradcheck():
    # Exercise the actual FP32 Triton kernels, with a step above FP32 roundoff.
    inputs = tuple(torch.randn(s, device=device, requires_grad=True) for s in ((2, 5), (5,), (3, 5)))
    assert torch.autograd.gradcheck(
        lambda x, g, w: liger_normalized_latent_moe(x, g, w, eps=1e-4, offset=0.5),
        inputs,
        eps=2e-3,
        atol=3e-4,
        rtol=2e-3,
    )


def test_forward_peak_memory():
    x = torch.randn(2048, 1536, device=device, dtype=torch.float16)
    gamma = torch.ones(x.shape[1], device=device, dtype=x.dtype)
    weight = torch.randn(256, x.shape[1], device=device, dtype=x.dtype)

    def peak(fn):
        fn()  # Exclude JIT compilation and lazy library initialization.
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline

    def unfused():
        return F.linear(liger_rms_norm(x, gamma, 1e-6, casting_mode="gemma"), weight)

    fused_peak = peak(lambda: liger_normalized_latent_moe(x, gamma, weight))
    # Even with an optimized standalone RMSNorm the unfused path needs an
    # additional [tokens, in_features] allocation. Allow allocator rounding.
    assert peak(unfused) - fused_peak >= x.nbytes // 2
