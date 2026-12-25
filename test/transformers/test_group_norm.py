import pytest
import torch

from test.utils import supports_bfloat16

from liger_kernel.transformers.group_norm import LigerGroupNorm
from liger_kernel.utils import infer_device

device = infer_device()


def _test_liger_group_norm(shape, num_channels, num_groups, dtype, atol, rtol):
    torch.manual_seed(0)

    _tensor = torch.randn(*shape, dtype=dtype, device=device)

    liger_x = _tensor.clone().detach().requires_grad_(True)
    torch_x = _tensor.clone().detach().requires_grad_(True)

    liger_ln = LigerGroupNorm(num_channels, num_groups, eps=1e-6).to(dtype).to(device)
    torch_ln = torch.nn.GroupNorm(num_channels=num_channels, num_groups=num_groups, eps=1e-6).to(dtype).to(device)

    with torch.no_grad():
        torch_ln.weight.copy_(liger_ln.weight)
        torch_ln.bias.copy_(liger_ln.bias)

    liger_output = liger_ln(
        liger_x,
    )
    torch_output = torch_ln(torch_x)

    assert torch.allclose(liger_output, torch_output, atol=atol, rtol=rtol)
    grad_output = torch.randn_like(torch_x)
    liger_output.backward(grad_output, retain_graph=True)
    torch_output.backward(grad_output, retain_graph=True)
    assert torch.allclose(liger_x.grad, torch_x.grad, atol=atol, rtol=rtol)
    assert torch.allclose(liger_ln.bias.grad, torch_ln.bias.grad, atol=atol, rtol=rtol), "Bias grads different"
    assert torch.allclose(liger_ln.weight.grad, torch_ln.weight.grad, atol=atol, rtol=rtol), "Weight grads different"


@pytest.mark.parametrize(
    "batch_size, num_channels, num_groups, hidden_size",
    [
        (1, 1, 1, 3),  # minimal
        (1, 32, 32, 4),  # group == channel
        (16, 32, 1, 4096),  # single group
        (2, 63, 21, 2163),  # non-aligned hidden
        (16, 48, 12, 8192),  # large hidden
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-4),
    ],
)
def test_liger_group_norm(batch_size, num_channels, num_groups, hidden_size, dtype, atol, rtol):
    _test_liger_group_norm((batch_size, num_channels, hidden_size), num_channels, num_groups, dtype, atol, rtol)


@pytest.mark.parametrize(
    "shape, num_channels, num_groups",
    [
        ((2, 6, 4, 8), 6, 3),  # convolutional features
        ((4, 32, 16, 16), 32, 8),  # larger spatial plane
        ((2, 8, 2, 4, 4), 8, 4),  # volumetric features
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-4),
    ],
)
def test_liger_group_norm_spatial_dims(shape, num_channels, num_groups, dtype, atol, rtol):
    _test_liger_group_norm(shape, num_channels, num_groups, dtype, atol, rtol)


@pytest.mark.parametrize(
    "shape, num_groups, offset, dtype, atol, rtol",
    [
        # fp16: sum(x * x) over a 65536-element group exceeds the fp16 max (65504)
        ((1, 512, 64, 64), 32, 0.0, torch.float16, 2e-3, 2e-3),
        ((1, 512, 64, 64), 32, 1.0, torch.float16, 2e-3, 2e-3),
        # bf16: E[x^2] - E[x]^2 cancels when the mean is large relative to the spread
        pytest.param(
            (1, 64, 8),
            8,
            16.0,
            torch.bfloat16,
            1e-2,
            1e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_liger_group_norm_low_precision_statistics(shape, num_groups, offset, dtype, atol, rtol):
    # the group mean and variance must be accumulated in fp32 even for fp16/bf16 inputs
    torch.manual_seed(0)
    x = (torch.randn(*shape, device=device) + offset).to(dtype)
    num_channels = shape[1]

    liger_gn = LigerGroupNorm(num_channels, num_groups, eps=1e-6).to(dtype).to(device)
    with torch.no_grad():
        liger_output = liger_gn(x)
        torch_output = torch.nn.functional.group_norm(
            x.float(), num_groups, liger_gn.weight.float(), liger_gn.bias.float(), eps=1e-6
        )

    assert torch.isfinite(liger_output).all()
    assert torch.allclose(liger_output.float(), torch_output, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "shape, num_groups, dy_val, dtype, dx_atol, dw_atol, db_atol, rtol",
    [
        # Regression for #1883: 65536 elements per channel with unit upstream grad
        # overflows fp16 max (65504) if reduced in fp16, making c2=inf and dx=-inf/NaN.
        ((1, 4, 256, 256), 2, 1.0, torch.float16, 2e-3, 5e-1, None, 2e-2),
        # Multi-batch fp16 where per-batch dB fits fp16 (32768) and multi-batch dW/dB accumulate in fp32
        ((2, 8, 64, 64), 4, 0.5, torch.float16, 2e-3, 2e-1, 1e-2, 1e-2),
        # bf16: large block reductions saturate bf16 mantissa unless accumulated in fp32
        pytest.param(
            (2, 8, 64, 64),
            4,
            0.5,
            torch.bfloat16,
            2e-2,
            1.0,
            1e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_liger_group_norm_low_precision_backward(shape, num_groups, dy_val, dtype, dx_atol, dw_atol, db_atol, rtol):
    torch.manual_seed(0)
    num_channels = shape[1]
    x_init = torch.randn(*shape, device=device, dtype=dtype)
    w_init = torch.linspace(0.5, 1.5, num_channels, device=device, dtype=dtype)
    b_init = torch.zeros(num_channels, device=device, dtype=dtype)

    liger_x = x_init.clone().detach().requires_grad_(True)
    liger_gn = LigerGroupNorm(num_channels, num_groups, eps=1e-5).to(device=device, dtype=dtype)
    with torch.no_grad():
        liger_gn.weight.copy_(w_init)
        liger_gn.bias.copy_(b_init)

    ref_x = x_init.float().detach().requires_grad_(True)
    ref_w = w_init.float().detach().requires_grad_(True)
    ref_b = b_init.float().detach().requires_grad_(True)

    dy = torch.full_like(liger_x, dy_val) + 0.05 * torch.randn(*shape, device=device, dtype=dtype)

    liger_out = liger_gn(liger_x)
    liger_out.backward(dy)

    ref_out = torch.nn.functional.group_norm(ref_x, num_groups, ref_w, ref_b, eps=1e-5)
    ref_out.backward(dy.float())

    assert torch.isfinite(liger_x.grad).all()
    assert torch.isfinite(liger_gn.weight.grad).all()
    assert torch.allclose(liger_x.grad.float(), ref_x.grad, atol=dx_atol, rtol=rtol)
    assert torch.allclose(liger_gn.weight.grad.float(), ref_w.grad, atol=dw_atol, rtol=rtol)
    if db_atol is not None:
        assert torch.isfinite(liger_gn.bias.grad).all()
        assert torch.allclose(liger_gn.bias.grad.float(), ref_b.grad, atol=db_atol, rtol=rtol)
