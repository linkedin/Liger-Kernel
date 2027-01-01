import pytest
import torch

from test.utils import supports_bfloat16
from torch.nn import KLDivLoss

from liger_kernel.transformers.kl_div import LigerKLDIVLoss
from liger_kernel.utils import infer_device

device = infer_device()


@pytest.mark.parametrize("student_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("target_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean", "batchmean"])
@pytest.mark.parametrize("log_target", [False, True])
@pytest.mark.parametrize("upstream_scale", [1.0, 2.0])
def test_mixed_dtype_backward_preserves_small_gradients(
    student_dtype, target_dtype, reduction, log_target, upstream_scale
):
    if torch.bfloat16 in (student_dtype, target_dtype) and not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")
    shape = (2, 32768)
    x = torch.zeros(shape, dtype=student_dtype, device=device, requires_grad=True)
    ref_x = x.detach().double().requires_grad_()
    target = torch.full(shape, 1 / shape[1], dtype=target_dtype, device=device)
    if log_target:
        target = target.log()
    actual = LigerKLDIVLoss(reduction=reduction, log_target=log_target)(x, target)
    expected = KLDivLoss(reduction=reduction, log_target=log_target)(ref_x, target.double())
    upstream = torch.full_like(actual, upstream_scale)
    actual.backward(upstream)
    expected.backward(upstream.to(expected.dtype))
    assert x.grad.dtype == student_dtype
    # Avoid an absolute tolerance that would accept complete gradient loss.
    rtol = max(1e-5, 2 * torch.finfo(student_dtype).eps)
    torch.testing.assert_close(x.grad, ref_x.grad.to(student_dtype), rtol=rtol, atol=0)


_SHAPE_PARAMS = (
    "B, T, V",
    [
        (1, 4096, 32000),
        # weird shape
        (41, 401, 1271),
    ],
)

_DTYPE_PARAMS = (
    "dtype, atol, rtol",
    [
        pytest.param(
            torch.bfloat16,
            1e-8,
            5e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
        (torch.float32, 1e-8, 1e-6),
        (torch.float16, 1e-3, 1e-3),
    ],
)


def _test_correctness_once(
    target_kldiv,
    B,
    T,
    V,
    dtype,
    atol,
    rtol,
    reduction,
    log_target,
    is_last_layer=True,
    device=device,
):
    torch.manual_seed(0)
    torch_kldiv = KLDivLoss(reduction=reduction, log_target=log_target)

    input = torch.randn(B * T, V, device=device, dtype=dtype, requires_grad=True).log_softmax(dim=-1)

    x1 = input.detach().clone().requires_grad_(True)
    x2 = input.detach().clone().requires_grad_(True)

    with torch.no_grad():
        target = torch.randn(B * T, V, device=device).softmax(dim=-1)

    output = torch_kldiv(x1, target)
    output2 = target_kldiv(x2, target)
    assert torch.allclose(output, output2, atol=atol, rtol=rtol)

    if (
        not is_last_layer
    ):  # if the loss is the last layer, grad_output is 1.0 and mul op is skipped, testing for that reason
        output = output * 2.0
        output2 = output2 * 2.0

    if reduction == "none":
        return

    output.backward()
    output2.backward()
    assert torch.allclose(x1.grad, x2.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(*_SHAPE_PARAMS)
@pytest.mark.parametrize("log_target", [True, False])
@pytest.mark.parametrize("reduction", ["batchmean", "sum", "mean", "none"])
@pytest.mark.parametrize(*_DTYPE_PARAMS)
def test_correctness(B, T, V, log_target, reduction, dtype, atol, rtol):
    liger_kldiv = LigerKLDIVLoss(reduction=reduction, log_target=log_target)
    _test_correctness_once(liger_kldiv, B, T, V, dtype, atol, rtol, reduction, log_target)


@pytest.mark.parametrize(*_SHAPE_PARAMS)
@pytest.mark.parametrize("log_target", [True, False])
@pytest.mark.parametrize("reduction", ["batchmean", "sum", "mean", "none"])
@pytest.mark.parametrize(*_DTYPE_PARAMS)
def test_correctness_not_last(B, T, V, log_target, reduction, dtype, atol, rtol):
    liger_kldiv = LigerKLDIVLoss(reduction=reduction, log_target=log_target)
    _test_correctness_once(
        liger_kldiv,
        B,
        T,
        V,
        dtype,
        atol,
        rtol,
        reduction,
        log_target,
        is_last_layer=False,
    )


@pytest.mark.parametrize("log_target", [True, False])
@pytest.mark.parametrize("reduction", ["batchmean", "sum", "mean", "none"])
def test_torch_compile_matches_eager(log_target, reduction):
    # inductor re-emits the kernel source; a signature default that names a module global must
    # still resolve there, and eps must stay fp32 (inductor passes Python floats as fp64). The
    # unreduced loss matches eager bit for bit; a reduced loss may differ in the last bits
    # because inductor fuses the wrapper's sum/division
    torch._dynamo.reset()
    torch.manual_seed(0)
    liger_kldiv = LigerKLDIVLoss(reduction=reduction, log_target=log_target)
    compiled = torch.compile(liger_kldiv)
    input = torch.randn(64, 1271, device=device, dtype=torch.float32).log_softmax(dim=-1)
    with torch.no_grad():
        target = torch.randn(64, 1271, device=device).softmax(dim=-1)
        if log_target:
            target = target.log()
    x1 = input.detach().clone().requires_grad_(True)
    x2 = input.detach().clone().requires_grad_(True)
    out1 = liger_kldiv(x1, target)
    out2 = compiled(x2, target)
    if reduction == "none":
        assert torch.equal(out1, out2)
        return
    torch.testing.assert_close(out2, out1)
    out1.backward()
    out2.backward()
    torch.testing.assert_close(x2.grad, x1.grad)


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
@pytest.mark.parametrize("reduction", ["batchmean", "mean", "sum"])
def test_torch_compile_backward_scaled_matches_eager(reduction):
    torch._dynamo.reset()
    torch.manual_seed(0)
    liger_kldiv = LigerKLDIVLoss(reduction=reduction, log_target=False)
    compiled = torch.compile(liger_kldiv)
    x = torch.randn(64, 4096, device=device, dtype=torch.bfloat16).log_softmax(dim=-1)
    y = torch.randn(64, 4096, device=device, dtype=torch.bfloat16).softmax(dim=-1)
    grad_out = torch.tensor(2.5, device=device, dtype=torch.float32)

    x1 = x.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    out1 = liger_kldiv(x1, y)
    out2 = compiled(x2, y)
    out1.backward(grad_out)
    out2.backward(grad_out)
    torch.testing.assert_close(out2, out1)
    if infer_device() == "cuda":
        assert torch.equal(x2.grad, x1.grad)
    else:
        torch.testing.assert_close(x2.grad, x1.grad)


def test_kldiv_backward_scaled_no_fp64_in_ttir():
    import re

    import triton

    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from liger_kernel.ops.kl_div import _kldiv_kernel_backward_scaled

    sig = dict(
        target_ptr="*bf16",
        target_stride="i64",
        grad_output_ptr="*fp32",
        dx_ptr="*bf16",
        dx_stride="i64",
        n_cols="i32",
        scale="fp64",
    )
    src = ASTSource(
        _kldiv_kernel_backward_scaled,
        signature=sig,
        constexprs=dict(BLOCK_SIZE=1024, log_target=False, APPLY_SCALE=True),
    )
    target = triton.runtime.driver.active.get_current_target()
    ttir = str(triton_compile(src, target=target, options=dict(num_warps=4)).asm["ttir"])
    assert not re.search(r"(arith\.(mul|add|sub|div)f|math\.\w+).*f64", ttir)
