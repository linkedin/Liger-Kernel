import math

import pytest
import torch

from test.utils import COLLAPSE_DTYPES
from test.utils import FP64_SAFE_COLLAPSE_MARGINS
from test.utils import assert_grad_close_per_row
from test.utils import assert_verbose_allclose
from test.utils import dominant_target_logits
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.transformers.functional import liger_softmax
from liger_kernel.transformers.softmax import LigerSoftmax
from liger_kernel.utils import infer_device

device = infer_device()
set_seed()

_SOFTMAX_OVERFLOW_ROWS = 2**16 + 16
_SOFTMAX_OVERFLOW_COLS = 2**15
# x, y, grad_output and x.grad in bf16
_SOFTMAX_MIN_FREE_BYTES = 4 * _SOFTMAX_OVERFLOW_ROWS * _SOFTMAX_OVERFLOW_COLS * 2


@pytest.mark.parametrize(
    "shape",
    [
        (2, 8),
        (4, 16),
        (1, 1023),  # Large single row single-block dispatch
        (3, 7, 256),  # 3D input
        (1, 4096),
        (1, 2, 4096),
        (1, 100003),  # wider than one block: multi-block dispatch
        (2, 3, 70000),  # multi-block dispatch on 3D input
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        pytest.param(
            torch.bfloat16,
            5e-2,
            5e-2,
            marks=pytest.mark.skipif(
                not supports_bfloat16(),
                reason="bfloat16 not supported on this device",
            ),
        ),
    ],
)
def test_liger_softmax(shape, dtype, atol, rtol):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)

    torch_softmax = torch.nn.Softmax(dim=-1)
    ref_out = torch_softmax(x1)
    liger_softmax = LigerSoftmax().to(device).to(dtype)
    liger_out = liger_softmax(x2)

    assert_verbose_allclose(ref_out, liger_out, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(ref_out)
    ref_out.backward(grad_output, retain_graph=True)
    liger_out.backward(grad_output, retain_graph=True)

    assert_verbose_allclose(x1.grad, x2.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 8),
        (4, 16),
        (1, 1023),
        (3, 7, 256),
        (1, 4096),
        (1, 2, 4096),
        (1, 100003),
        (2, 3, 70000),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        pytest.param(
            torch.bfloat16,
            5e-2,
            5e-2,
            marks=pytest.mark.skipif(
                not supports_bfloat16(),
                reason="bfloat16 not supported on this device",
            ),
        ),
    ],
)
def test_liger_softmax_functional(shape, dtype, atol, rtol):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)

    ref_out = torch.nn.functional.softmax(x1, dim=-1)
    liger_out = liger_softmax(x2)

    assert_verbose_allclose(ref_out, liger_out, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(ref_out)
    ref_out.backward(grad_output, retain_graph=True)
    liger_out.backward(grad_output, retain_graph=True)

    assert_verbose_allclose(x1.grad, x2.grad, atol=atol, rtol=rtol)


def test_softmax_int32_row_offset_wraps():
    """The first overflowing row offset wraps in int32."""
    row_id = torch.tensor(2**16, dtype=torch.int32)
    row_stride = torch.tensor(_SOFTMAX_OVERFLOW_COLS, dtype=torch.int32)

    assert (row_id * row_stride).item() == -(2**31)
    assert row_id.to(torch.int64).mul(row_stride).item() == 2**31


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < _SOFTMAX_MIN_FREE_BYTES,
    reason="requires 17.2 GB of free CUDA memory for rows beyond the int32 offset range",
)
def test_softmax_large_row_offset():
    """Forward and backward must address rows whose offset exceeds 2^31 elements."""
    x = torch.zeros(_SOFTMAX_OVERFLOW_ROWS, _SOFTMAX_OVERFLOW_COLS, dtype=torch.bfloat16, device="cuda")
    x[-1] = torch.randn(_SOFTMAX_OVERFLOW_COLS, dtype=torch.bfloat16, device="cuda")
    x.requires_grad_(True)

    y = liger_softmax(x)

    grad_output = torch.zeros_like(y)
    grad_output[-1] = torch.randn(_SOFTMAX_OVERFLOW_COLS, dtype=torch.bfloat16, device="cuda")
    y.backward(grad_output)

    x_ref = x[-1].detach().float().requires_grad_(True)
    y_ref = torch.softmax(x_ref, dim=-1)
    y_ref.backward(grad_output[-1].float())

    assert_verbose_allclose(y[-1].float(), y_ref, atol=5e-2, rtol=5e-2)
    assert_verbose_allclose(x.grad[-1].float(), x_ref.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("V", [4096, 65536, 100003])  # 100003 is wider than one block: multi-block kernels
@pytest.mark.parametrize("dtype, rtol", COLLAPSE_DTYPES)
def test_dominant_entry_does_not_collapse(V, dtype, rtol):
    # Once softmax rounds the max entry to 1 its backward rounds that entry's gradient to 0 while the others stay
    # non-zero; it must still match fp64 (arXiv 2610.31642). Margins stay below fp64's own cliff (~36.7) so
    # autograd in fp64 is a valid reference.
    set_seed()
    x, _ = dominant_target_logits(FP64_SAFE_COLLAPSE_MARGINS, V=V, dtype=dtype, device=device)
    dy = torch.randn_like(x)
    _ref = x.double().requires_grad_(True)
    torch.softmax(_ref, -1).backward(dy.double())

    _input = x.clone().requires_grad_(True)
    liger_softmax(_input).backward(dy)

    assert_grad_close_per_row(_input.grad, _ref.grad, rtol)


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this device")
@pytest.mark.parametrize("V", [4096, 100003])
def test_softmax_backward_bf16_fp32_accumulation(V):
    """Constant upstream gradients must cancel to ~0 in bf16 without fp32 dot-product drift (#1885)."""
    torch.manual_seed(0)
    x = torch.randn(32, V, dtype=torch.bfloat16, device=device)
    x[:, :2] = math.log(0.1 * V)
    x.requires_grad_(True)

    y = liger_softmax(x)
    y.backward(torch.ones_like(y))

    assert x.grad.abs().max().item() < 5e-5


@pytest.mark.parametrize("V", [4096, 100003])
def test_softmax_backward_fp16_no_overflow(V):
    """Large fp16 upstream gradients must not overflow tl.sum(dy * y) or (dy_k - dy) to inf/NaN (#1885)."""
    torch.manual_seed(0)
    x = torch.randn(2, V, dtype=torch.float16, device=device) * 4.0
    x[:, -1] = -50.0
    valid = 3000 if V <= 65536 else 60000
    x[0].fill_(-1e4)
    x[0, :valid] = 0.0

    dy = torch.full_like(x, -35000.0)
    dy.scatter_(1, x.argmax(dim=-1, keepdim=True), 35000.0)
    dy[0].fill_(65504.0)

    x_ref = x.double().requires_grad_(True)
    torch.softmax(x_ref, dim=-1).backward(dy.double())

    x_liger = x.clone().requires_grad_(True)
    liger_softmax(x_liger).backward(dy)

    assert torch.isfinite(x_liger.grad).all()
    torch.testing.assert_close(x_liger.grad.double(), x_ref.grad, rtol=1e-2, atol=5e-3)
