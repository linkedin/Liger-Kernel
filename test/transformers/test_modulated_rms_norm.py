import os

import pytest
import torch
import torch.nn as nn

from test.utils import assert_verbose_allclose
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.ops import LigerModulatedRMSNormFunction
from liger_kernel.transformers.functional import liger_modulated_rms_norm
from liger_kernel.transformers.modulated_rms_norm import LigerModulatedRMSNorm
from liger_kernel.utils import infer_device

device = infer_device()

set_seed(42)
torch.use_deterministic_algorithms(True)

#  Only setting torch.use_deterministic_algorithms(True) might throw the following error:
#  RuntimeError: Deterministic behavior was enabled with either `torch.use_deterministic_algorithms(True)` or `at::Context::setDeterministicAlgorithms(true)`,
#  but this operation is not deterministic because it uses CuBLAS and you have CUDA >= 10.2. To enable deterministic behavior in this case, you must set an
#  environment variable before running your PyTorch application: CUBLAS_WORKSPACE_CONFIG=:4096:8 or CUBLAS_WORKSPACE_CONFIG=:16:8. For more information,
#  go to https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility

if device == "cuda":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


class ModulatedRMSNormReference(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, offset=0.0, casting_mode="llama", elementwise_affine=True):
        super().__init__()
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)
        self.eps = eps
        self.offset = offset
        self.casting_mode = casting_mode

    @staticmethod
    def _broadcast_modulation(modulation, hidden_states):
        if modulation.dim() == 1:
            return modulation
        if modulation.dim() == hidden_states.dim() and all(
            m == 1 or m == h for m, h in zip(modulation.shape, hidden_states.shape)
        ):
            return modulation
        if hidden_states.dim() == 3 and modulation.dim() == 2 and modulation.shape[0] == hidden_states.shape[0]:
            return modulation[:, None, :]
        # Row grouping: each modulation row covers consecutive rows of the flattened hidden states.
        hidden_size = hidden_states.shape[-1]
        n_rows = hidden_states.numel() // hidden_size
        if modulation.numel() % hidden_size == 0 and n_rows % (modulation.numel() // hidden_size) == 0:
            rows = modulation.reshape(-1, hidden_size)
            return rows.repeat_interleave(n_rows // rows.shape[0], dim=0).reshape(hidden_states.shape)
        raise AssertionError("Unsupported modulation shape for reference implementation.")

    def _norm(self, hidden_states):
        input_dtype = hidden_states.dtype

        if self.casting_mode == "llama":
            normed = hidden_states.to(torch.float32)
            variance = normed.pow(2).mean(-1, keepdim=True)
            normed = normed * torch.rsqrt(variance + self.eps)
            normed = normed.to(input_dtype)
            if self.elementwise_affine:
                normed = normed * (self.offset + self.weight)
            return normed

        if self.casting_mode == "gemma":
            normed = hidden_states.to(torch.float32)
            variance = normed.pow(2).mean(-1, keepdim=True)
            normed = normed * torch.rsqrt(variance + self.eps)
            if self.elementwise_affine:
                normed = normed * (self.offset + self.weight.float())
            return normed.to(input_dtype)

        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        normed = hidden_states * torch.rsqrt(variance + self.eps)
        if self.elementwise_affine:
            normed = normed * (self.offset + self.weight)
        return normed

    def forward(self, hidden_states, scale, shift=None):
        normed = self._norm(hidden_states)
        scale = self._broadcast_modulation(scale, hidden_states)
        output = normed * (1 + scale)
        if shift is not None:
            shift = self._broadcast_modulation(shift, hidden_states)
            output = output + shift
        return output


def _make_modulation(shape, hd, scale_mode, dtype):
    if scale_mode == "global":
        mod_shape = (hd,)
    elif scale_mode == "batch":
        bs = shape[0]
        mod_shape = (bs, hd)
    elif scale_mode == "row":
        mod_shape = shape
    else:
        raise ValueError(f"Unsupported scale mode: {scale_mode}")
    scale = torch.randn(mod_shape, device=device, dtype=dtype) * 0.1
    shift = torch.randn(mod_shape, device=device, dtype=dtype) * 0.1
    return scale, shift


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.parametrize(
    "bs, sl, hd",
    [
        (2, 128, 512),
        (5, 123, 123),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-6),
        pytest.param(
            torch.bfloat16,
            1e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
@pytest.mark.parametrize(
    "offset, casting_mode",
    [
        (0.0, "llama"),
        (1.0, "gemma"),
        (0.0, "none"),
    ],
)
@pytest.mark.parametrize("scale_mode", ["global", "batch", "row"])
@pytest.mark.parametrize("has_shift", [True, False])
@pytest.mark.parametrize("elementwise_affine", [True, False])
@pytest.mark.skipif(device == "npu", reason="Ascend NPU does not support this test")
def test_correctness(bs, sl, hd, dtype, atol, rtol, offset, casting_mode, scale_mode, has_shift, elementwise_affine):
    if dtype == torch.bfloat16 and casting_mode == "none":
        atol = 2e-1

    shape = (bs, sl, hd)
    tensor = torch.randn(shape, device=device, dtype=dtype)
    scale, shift = _make_modulation(shape, hd, scale_mode, dtype)
    shift = shift if has_shift else None

    h1 = tensor.clone().requires_grad_(True)
    h2 = tensor.clone().requires_grad_(True)
    scale1 = scale.clone().requires_grad_(True)
    scale2 = scale.clone().requires_grad_(True)
    shift1 = shift.clone().requires_grad_(True) if shift is not None else None
    shift2 = shift.clone().requires_grad_(True) if shift is not None else None

    grad = torch.randn(shape, device=device, dtype=dtype)

    ref = (
        ModulatedRMSNormReference(
            hidden_size=hd,
            offset=offset,
            casting_mode=casting_mode,
            elementwise_affine=elementwise_affine,
        )
        .to(device)
        .to(dtype)
    )
    triton_mod = (
        LigerModulatedRMSNorm(
            hidden_size=hd,
            offset=offset,
            casting_mode=casting_mode,
            in_place=False,
            elementwise_affine=elementwise_affine,
        )
        .to(device)
        .to(dtype)
    )

    if elementwise_affine:
        with torch.no_grad():
            triton_mod.weight.copy_(ref.weight)

    ref_out = ref(h1, scale1, shift1)
    triton_out = triton_mod(h2, scale2, shift2)

    ref_out.backward(grad, retain_graph=True)
    triton_out.backward(grad, retain_graph=True)

    assert_verbose_allclose(ref_out, triton_out, atol=atol, rtol=rtol)
    assert_verbose_allclose(h1.grad, h2.grad, atol=atol, rtol=rtol, max_print=20)
    assert_verbose_allclose(scale1.grad, scale2.grad, atol=atol, rtol=rtol, max_print=20)
    if has_shift:
        assert_verbose_allclose(shift1.grad, shift2.grad, atol=atol, rtol=rtol, max_print=20)
    if elementwise_affine:
        assert_verbose_allclose(ref.weight.grad, triton_mod.weight.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
@pytest.mark.parametrize("scale_mode", ["global", "batch", "row"])
@pytest.mark.parametrize("has_shift", [True, False])
def test_mixed_dtype_modulation(scale_mode, has_shift):
    """
    X in bf16, scale/shift in fp32: a common DiT/AdaLN setup. Verifies the kernel
    handles mismatched modulation dtype (atomic_add path requires an implicit cast),
    preserves X.dtype on the output, and produces scale/shift gradients in their
    original (fp32) dtype.
    """
    bs, sl, hd = 2, 4, 64
    shape = (bs, sl, hd)
    x_dtype = torch.bfloat16
    mod_dtype = torch.float32

    tensor = torch.randn(shape, device=device, dtype=x_dtype)
    scale, shift = _make_modulation(shape, hd, scale_mode, mod_dtype)
    shift = shift if has_shift else None

    h_triton = tensor.clone().requires_grad_(True)
    scale_triton = scale.clone().requires_grad_(True)
    shift_triton = shift.clone().requires_grad_(True) if shift is not None else None

    grad = torch.randn(shape, device=device, dtype=x_dtype)

    triton_mod = LigerModulatedRMSNorm(hidden_size=hd, in_place=False).to(device).to(x_dtype)
    triton_out = triton_mod(h_triton, scale_triton, shift_triton)
    assert triton_out.dtype == x_dtype, "Liger must preserve X dtype on output"

    triton_out.backward(grad)
    assert scale_triton.grad.dtype == mod_dtype
    if has_shift:
        assert shift_triton.grad.dtype == mod_dtype

    # Reference: do the whole computation in fp32, then compare against bf16 triton out.
    h_ref = tensor.clone().float().requires_grad_(True)
    scale_ref = scale.clone().requires_grad_(True)
    shift_ref = shift.clone().requires_grad_(True) if shift is not None else None
    ref = ModulatedRMSNormReference(hidden_size=hd).to(device).to(torch.float32)
    with torch.no_grad():
        ref.weight.copy_(triton_mod.weight.float())
    ref_out_fp32 = ref(h_ref, scale_ref, shift_ref)
    ref_out_fp32.backward(grad.float())

    assert_verbose_allclose(ref_out_fp32.bfloat16(), triton_out, atol=1e-1, rtol=2e-2)
    assert_verbose_allclose(h_ref.grad.bfloat16(), h_triton.grad, atol=1e-1, rtol=2e-2)
    assert_verbose_allclose(scale_ref.grad, scale_triton.grad, atol=1e-1, rtol=2e-2)
    if has_shift:
        assert_verbose_allclose(shift_ref.grad, shift_triton.grad, atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-6),
        pytest.param(
            torch.bfloat16,
            1e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("has_shift", [True, False])
@pytest.mark.parametrize("elementwise_affine", [True, False])
def test_correctness_functional(dtype, atol, rtol, in_place, has_shift, elementwise_affine):
    bs, sl, hd = 2, 3, 8
    tensor = torch.randn(bs, sl, hd, device=device, dtype=dtype)
    scale = torch.randn(bs, hd, device=device, dtype=dtype) * 0.1
    shift = torch.randn(bs, hd, device=device, dtype=dtype) * 0.1 if has_shift else None
    weight = torch.randn(hd, device=device, dtype=dtype) if elementwise_affine else None

    h1 = tensor.clone().requires_grad_(True)
    h2 = tensor.clone().requires_grad_(True)
    scale1 = scale.clone().requires_grad_(True)
    scale2 = scale.clone().requires_grad_(True)
    shift1 = shift.clone().requires_grad_(True) if shift is not None else None
    shift2 = shift.clone().requires_grad_(True) if shift is not None else None
    w1 = weight.clone().requires_grad_(True) if weight is not None else None
    w2 = weight.clone().requires_grad_(True) if weight is not None else None

    y1 = liger_modulated_rms_norm(h1, w1, scale1, shift1, in_place=in_place)
    y2 = LigerModulatedRMSNormFunction.apply(h2, w2, scale2, shift2, 1e-6, 0.0, "llama", in_place)

    assert_verbose_allclose(y1, y2, atol=atol, rtol=rtol)

    grad = torch.randn_like(y2)
    y1.backward(grad.clone())
    y2.backward(grad.clone())

    assert_verbose_allclose(h1.grad, h2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(scale1.grad, scale2.grad, atol=atol, rtol=rtol)
    if has_shift:
        assert_verbose_allclose(shift1.grad, shift2.grad, atol=atol, rtol=rtol)
    if elementwise_affine:
        assert_verbose_allclose(w1.grad, w2.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_compile_matches_eager(dtype):
    """Compiled modulated RMSNorm must match eager for both low-precision dtypes."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    hidden = 1024
    model = LigerModulatedRMSNorm(hidden_size=hidden).to(device=device).to(dtype)
    x = torch.randn(64, hidden, device=device, dtype=dtype)
    scale = torch.randn(hidden, device=device, dtype=dtype) * 0.5 + 1.0
    with torch.no_grad():
        expected = model(x, scale)
        actual = torch.compile(model)(x, scale)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_compile_dynamic_batch_matches_eager(dtype):
    """Dynamic batch must not silently return uninitialized memory.

    The pre-fix code returned uninitialized output under ``torch.compile`` in
    both static and dynamic mode (see the fused-add test for the mechanism).
    """
    torch._dynamo.reset()
    torch.manual_seed(0)
    hidden = 1024
    model = LigerModulatedRMSNorm(hidden_size=hidden).to(device=device).to(dtype)
    compiled = torch.compile(model, dynamic=True)
    for rows in (1, 2, 4):
        x = torch.randn(rows, hidden, device=device, dtype=dtype)
        scale = torch.randn(hidden, device=device, dtype=dtype) * 0.5 + 1.0
        with torch.no_grad():
            expected = model(x, scale)
            actual = compiled(x, scale)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "x_shape, scale_shape, shift_shape",
    [
        # Same-rank PyTorch-broadcast shapes (expanded before the kernel).
        ((2, 4, 16), (1, 4, 16), (1, 4, 16)),
        ((2, 4, 16), (1, 4, 16), None),
        ((2, 4, 16), (2, 4, 1), (2, 4, 1)),
        # Only shift needs broadcasting; scale is a leading-group shape.
        ((2, 2, 16), (2, 1, 16), (1, 2, 16)),
        # Shift given as (H,) next to a broadcast scale.
        ((2, 4, 16), (1, 4, 16), (16,)),
        # Leading groups that need different numbers of rows per modulation.
        ((2, 4, 16), (2, 1, 16), (1, 1, 16)),
        ((2, 4, 16), (1, 1, 16), (2, 1, 16)),
        ((2, 4, 16), (2, 1, 16), (16,)),
        ((2, 4, 16), (2, 4, 16), (2, 1, 16)),
        # Shapes that keep the row-grouping kernel path.
        ((2, 4, 16), (2, 1, 16), (2, 1, 16)),
        ((8, 16), (2, 16), (2, 16)),
        ((2, 4, 16), (2, 2, 16), (2, 2, 16)),
        ((2, 4, 16), (1, 2, 16), None),
    ],
)
@pytest.mark.parametrize(
    "x_dtype, mod_dtype, atol, rtol",
    [
        (torch.float32, torch.float32, 1e-4, 1e-6),
        pytest.param(
            torch.float32,
            torch.bfloat16,
            1e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
        pytest.param(
            torch.bfloat16,
            torch.float32,
            1e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_modulation_shapes_match_reference(x_shape, scale_shape, shift_shape, x_dtype, mod_dtype, atol, rtol):
    hd = x_shape[-1]
    tensor = torch.randn(x_shape, device=device, dtype=x_dtype)
    weight = torch.randn(hd, device=device, dtype=x_dtype)
    scale = (torch.randn(scale_shape, device=device) * 0.1).to(mod_dtype)
    shift = (torch.randn(shift_shape, device=device) * 0.1).to(mod_dtype) if shift_shape else None

    h1, w1, scale1 = (t.clone().double().requires_grad_(True) for t in (tensor, weight, scale))
    shift1 = shift.clone().double().requires_grad_(True) if shift is not None else None
    h2, w2, scale2 = (t.clone().requires_grad_(True) for t in (tensor, weight, scale))
    shift2 = shift.clone().requires_grad_(True) if shift is not None else None

    ref = ModulatedRMSNormReference(hidden_size=hd).to(device).double()
    with torch.no_grad():
        ref.weight.copy_(w1)
    ref_out = ref(h1, scale1, shift1)
    out = liger_modulated_rms_norm(h2, w2, scale2, shift2, in_place=False)
    assert out.shape == ref_out.shape
    assert out.dtype == x_dtype

    grad = torch.randn(x_shape, device=device, dtype=x_dtype)
    ref_out.backward(grad.double())
    out.backward(grad)

    assert_verbose_allclose(ref_out.to(x_dtype), out, atol=atol, rtol=rtol)
    assert_verbose_allclose(h1.grad.to(x_dtype), h2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(ref.weight.grad.to(x_dtype), w2.grad, atol=atol, rtol=rtol)
    for ref_t, t in ((scale1, scale2), (shift1, shift2)):
        if ref_t is None:
            continue
        assert t.grad.shape == t.shape
        assert t.grad.dtype == mod_dtype
        assert_verbose_allclose(ref_t.grad.to(mod_dtype), t.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "scale_shape, shift_shape",
    [
        ((1, 4, 16), (1, 4, 16)),
        ((1, 4, 16), None),
        ((1, 4, 1), (1, 4, 1)),
        ((0, 4, 1), None),
        ((1, 4, 16), (16,)),
    ],
)
def test_empty_batch_with_same_rank_scale(scale_shape, shift_shape):
    x = torch.randn(0, 4, 16, device=device, requires_grad=True)
    weight = torch.randn(16, device=device, requires_grad=True)
    scale = torch.randn(*scale_shape, device=device, requires_grad=True)
    shift = torch.randn(*shift_shape, device=device, requires_grad=True) if shift_shape else None

    out = liger_modulated_rms_norm(x, weight, scale, shift, in_place=False)
    assert out.shape == x.shape
    out.backward(torch.zeros_like(out))

    assert x.grad.shape == x.shape
    assert weight.grad.shape == weight.shape
    assert scale.grad.shape == scale.shape
    if shift is not None:
        assert shift.grad.shape == shift.shape


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("batch", [2, 4])
def test_right_aligned_broadcast_partner(batch, swap, dtype):
    x = torch.randn(batch, 4, 16, device=device)
    scale = torch.randn(1, 4, 16, device=device, dtype=dtype)
    shift = torch.randn(4, 16, device=device, dtype=dtype)
    if swap:
        scale, shift = shift, scale
    scale.requires_grad_()
    shift.requires_grad_()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = normed * (1 + scale.float()) + shift.float()
    actual = liger_modulated_rms_norm(x, None, scale, shift, eps=1e-6, in_place=False)
    # The reference is fp32, so half-precision modulation dominates the error budget.
    tol = {torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    dense = liger_modulated_rms_norm(
        x,
        None,
        scale.detach().expand(x.shape).contiguous(),
        shift.detach().expand(x.shape).contiguous(),
        eps=1e-6,
        in_place=False,
    )
    torch.testing.assert_close(actual, dense, atol=1e-6, rtol=1e-6)
    grad = torch.randn_like(x)
    reference = torch.autograd.grad(expected, (scale, shift), grad)
    grads = torch.autograd.grad(actual, (scale, shift), grad)
    torch.testing.assert_close(grads, reference, atol=1e-4, rtol=1e-2)


@pytest.mark.parametrize(
    "scale_shape, shift_shape",
    [
        ((1, 4, 16), (64,)),
        ((64,), (1, 4, 16)),
        ((1, 2, 16), (1, 4, 16)),
        ((2, 2, 16), (1, 4, 1)),
        ((1, 4, 16), (8, 16)),
        ((1, 4, 1), (4,)),
    ],
)
def test_incompatible_scale_shift_pair_raises(scale_shape, shift_shape):
    x = torch.randn(2, 4, 16, device=device)
    scale = torch.randn(*scale_shape, device=device)
    shift = torch.randn(*shift_shape, device=device)
    with pytest.raises(ValueError, match="Cannot broadcast modulation"):
        liger_modulated_rms_norm(x, None, scale, shift)


def test_incompatible_scale_shift_pair_raises_for_empty_x():
    x = torch.randn(0, 4, 16, device=device)
    scale = torch.randn(1, 4, 1, device=device)
    shift = torch.randn(4, device=device)
    with pytest.raises(ValueError, match="Cannot broadcast modulation"):
        liger_modulated_rms_norm(x, None, scale, shift)


@pytest.mark.parametrize("leading_groups", [False, True])
def test_expanded_fp16_modulation_gradients_cancel_before_cast(leading_groups):
    x = torch.ones(2, 2, 16, device=device, dtype=torch.float32)
    if leading_groups:
        scale_shape, shift_shape = (2, 1, 16), (1, 1, 16)
        grad = torch.tensor([131072.0, -131008.0], device=device).view(1, 2, 1)
    else:
        scale_shape = shift_shape = (1, 2, 16)
        grad = torch.tensor([131072.0, -131008.0], device=device).view(2, 1, 1)
    scale = torch.zeros(scale_shape, device=device, dtype=torch.float16, requires_grad=True)
    shift = torch.zeros(shift_shape, device=device, dtype=torch.float16, requires_grad=True)
    # Each partial exceeds fp16 range, but the sum is representable. With eps=0, rms_norm(ones) == 1.
    y = liger_modulated_rms_norm(x, None, scale, shift, eps=0.0, in_place=False)
    grad = grad.expand_as(x).contiguous()
    y.backward(grad)
    for modulation in (scale, shift):
        expected = grad.sum_to_size(modulation.shape).to(modulation.dtype)
        torch.testing.assert_close(modulation.grad, expected, atol=0, rtol=0)
