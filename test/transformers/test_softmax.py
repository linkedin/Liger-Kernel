import pytest
import torch

from test.utils import COLLAPSE_DTYPES
from test.utils import FP64_SAFE_COLLAPSE_MARGINS
from test.utils import assert_grad_close_per_row
from test.utils import assert_verbose_allclose
from test.utils import dominant_target_logits
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.ops.softmax import _softmax_forward
from liger_kernel.ops.softmax import _softmax_multi_block_backward_kernel
from liger_kernel.ops.softmax import _softmax_multi_block_forward_kernel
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


@pytest.mark.parametrize(
    "shape",
    [
        (2, 65536),  # Single-block upper boundary
        (2, 65537),  # Multi-block lower boundary (non-power-of-two)
        (2, 128256),  # Llama-3 vocab size
        (2, 151936),  # Qwen vocab size
        (2, 256000),  # Gemma-2 vocab size
        (2, 262144),  # 256K vocab boundary
        (2, 2, 128256),  # 3D multi-block input
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 1e-2, 1e-2),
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
def test_liger_softmax_large_ncols(shape, dtype, atol, rtol):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=device)
    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)

    ref_out = torch.nn.functional.softmax(x1.float(), dim=-1).to(dtype)
    liger_out = liger_softmax(x2)

    assert_verbose_allclose(ref_out, liger_out, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(ref_out) + 1.0
    ref_out.backward(grad_output)
    liger_out.backward(grad_output)

    assert_verbose_allclose(x1.grad, x2.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(device == "npu", reason="Tests Triton CUDA/HIP/XPU multi-block kernels directly")
def test_liger_softmax_multi_block_dispatch_and_direct_kernels():
    x_single = torch.randn(2, 65536, device=device, dtype=torch.float32)
    _, _, _, multi_block_single = _softmax_forward(x_single)
    assert multi_block_single is False

    x_multi = torch.randn(2, 65537, device=device, dtype=torch.float32)
    _, _, _, multi_block_multi = _softmax_forward(x_multi)
    assert multi_block_multi is True

    torch.manual_seed(0)
    n_cols = 128256
    x = torch.randn(2, n_cols, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    _softmax_multi_block_forward_kernel[(2,)](y, y.stride(0), x, x.stride(0), n_cols, BLOCK_SIZE=4096, num_warps=8)

    x_ref = x.clone().requires_grad_(True)
    y_ref = torch.softmax(x_ref, dim=-1)
    assert_verbose_allclose(y_ref, y, atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(x)
    dx = torch.empty_like(x)
    _softmax_multi_block_backward_kernel[(2,)](
        dy, dy.stride(0), y, y.stride(0), dx, dx.stride(0), n_cols, BLOCK_SIZE=4096, num_warps=8
    )
    y_ref.backward(dy)
    assert_verbose_allclose(x_ref.grad, dx, atol=1e-5, rtol=1e-5)


def test_liger_softmax_large_ncols_edge_cases():
    torch.manual_seed(0)

    # Non-contiguous input with n_cols > 65536
    x_noncontig = torch.randn(128256, 2, device=device, dtype=torch.float32).T
    assert not x_noncontig.is_contiguous()
    x1 = x_noncontig.detach().clone().requires_grad_(True)
    x2 = x_noncontig.detach().clone().requires_grad_(True)
    y1 = torch.softmax(x1, dim=-1)
    y2 = liger_softmax(x2)
    assert_verbose_allclose(y1, y2, atol=1e-5, rtol=1e-5)
    dy = torch.randn_like(y1)
    y1.backward(dy)
    y2.backward(dy)
    assert_verbose_allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)

    # Leading all -inf blocks followed by finite logits must not produce NaN
    x_leading_neginf = torch.cat(
        [
            torch.full((2, 70000), float("-inf"), device=device, dtype=torch.float32),
            torch.randn(2, 58256, device=device, dtype=torch.float32),
        ],
        dim=-1,
    )
    x1 = x_leading_neginf.clone().requires_grad_(True)
    x2 = x_leading_neginf.clone().requires_grad_(True)
    y1 = torch.softmax(x1, dim=-1)
    y2 = liger_softmax(x2)
    assert torch.isfinite(y2).all()
    assert_verbose_allclose(y1, y2, atol=1e-5, rtol=1e-5)
    dy = torch.randn_like(y1)
    y1.backward(dy)
    y2.backward(dy)
    assert torch.isfinite(x2.grad).all()
    assert_verbose_allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)

    # All -inf row matches torch.softmax NaN behavior
    x_all_neginf = torch.full((1, 65537), float("-inf"), device=device, dtype=torch.float32)
    y_all_neginf = liger_softmax(x_all_neginf)
    assert torch.isnan(y_all_neginf).all()

    # Extreme finite logits without overflow or NaN
    x_extreme = torch.cat(
        [
            torch.full((2, 70000), -1e38, device=device, dtype=torch.float32),
            torch.full((2, 58256), 1e38, device=device, dtype=torch.float32),
        ],
        dim=-1,
    )
    y_ext_ref = torch.softmax(x_extreme, dim=-1)
    y_ext = liger_softmax(x_extreme)
    assert torch.isfinite(y_ext).all()
    assert_verbose_allclose(y_ext_ref, y_ext, atol=1e-5, rtol=1e-5)

    # Empty tensors
    for empty_shape in [(0, 128256), (2, 0)]:
        xe = torch.empty(empty_shape, device=device, dtype=torch.float32, requires_grad=True)
        ye = liger_softmax(xe)
        assert ye.shape == empty_shape
        ye.backward(torch.empty_like(ye))
        assert xe.grad.shape == empty_shape
