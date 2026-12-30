import pytest
import torch

from test.utils import assert_verbose_allclose
from test.utils import set_seed

from liger_kernel.ops.sparsemax import _SPARSEMAX_MAX_FIXED_POINT_STEPS
from liger_kernel.ops.sparsemax import _sparsemax_backward_kernel
from liger_kernel.ops.sparsemax import _sparsemax_forward_kernel
from liger_kernel.ops.utils import calculate_settings
from liger_kernel.transformers.functional import liger_sparsemax
from liger_kernel.transformers.sparsemax import LigerSparsemax
from liger_kernel.utils import infer_device

device = infer_device()

_SPARSEMAX_OVERFLOW_ROWS = 2**16 + 16
_SPARSEMAX_OVERFLOW_COLS = 2**15
# backward peak (the input is freed after the forward): bf16 output + bf16 grad_output + bf16 grad_input
_SPARSEMAX_MIN_FREE_BYTES = (2 + 2 + 2) * _SPARSEMAX_OVERFLOW_ROWS * _SPARSEMAX_OVERFLOW_COLS


def torch_sparsemax(input_tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    input_dims = input_tensor.dim()
    if dim < 0:
        dim = input_dims + dim
    input_sorted, _ = torch.sort(input_tensor, dim=dim, descending=True)
    cumsum_input = torch.cumsum(input_sorted, dim=dim)
    input_size = input_tensor.size(dim)
    range_tensor = torch.arange(1, input_size + 1, device=input_tensor.device, dtype=input_tensor.dtype)
    shape = [1] * input_dims
    shape[dim] = input_size
    range_tensor = range_tensor.view(shape)
    k_bound = 1 + range_tensor * input_sorted
    support = k_bound > cumsum_input
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    support_sum = (input_sorted * support).sum(dim=dim, keepdim=True)
    tau = (support_sum - 1) / k
    return torch.clamp(input_tensor - tau, min=0)


@pytest.mark.parametrize(
    "batch_size, seq_len, features",
    [
        (2, 128, 512),
        (5, 123, 123),
    ],
)
@pytest.mark.parametrize("dim", [-1, 1])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [(torch.float32, 1e-5, 1e-5)],
)
def test_liger_sparsemax_correctness(batch_size, seq_len, features, dim, dtype, atol, rtol):
    set_seed(0)
    shape = (batch_size, seq_len, features)
    if dim >= len(shape) or dim < -len(shape):
        pytest.skip("invalid dim")
    if shape[dim if dim >= 0 else len(shape) + dim] <= 1:
        pytest.skip("trivial dim")

    x = torch.randn(*shape, dtype=dtype, device=device)
    lx = x.clone().requires_grad_(True)
    tx = x.clone().requires_grad_(True)

    model = LigerSparsemax(dim=dim).to(device)
    out_l = model(lx)
    out_t = torch_sparsemax(tx, dim=dim)
    assert_verbose_allclose(out_l, out_t, atol=atol, rtol=rtol)

    sum_l = out_l.sum(dim=dim)
    sum_t = out_t.sum(dim=dim)
    assert_verbose_allclose(sum_l, torch.ones_like(sum_l), atol=atol * 10, rtol=rtol * 10)
    assert_verbose_allclose(sum_t, torch.ones_like(sum_t), atol=atol * 10, rtol=rtol * 10)

    g = torch.randn_like(x)
    out_l.backward(g)
    out_t.backward(g)
    assert_verbose_allclose(lx.grad, tx.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "batch_size, seq_len, features",
    [
        (2, 128, 512),
        (5, 123, 123),
    ],
)
@pytest.mark.parametrize("dim", [-1, 1])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
    ],
)
def test_liger_sparsemax_functional_correctness(batch_size, seq_len, features, dim, dtype, atol, rtol):
    set_seed(0)
    shape = (batch_size, seq_len, features)
    if dim >= len(shape) or dim < -len(shape):
        pytest.skip("invalid dim")
    if shape[dim if dim >= 0 else len(shape) + dim] <= 1:
        pytest.skip("trivial dim")

    x = torch.randn(*shape, dtype=dtype, device=device)
    lx = x.clone().requires_grad_(True)
    tx = x.clone().requires_grad_(True)

    out_l = liger_sparsemax(lx, dim=dim)
    out_t = torch_sparsemax(tx, dim=dim)
    assert_verbose_allclose(out_l, out_t, atol=atol, rtol=rtol)

    sum_l = out_l.sum(dim=dim)
    sum_t = out_t.sum(dim=dim)
    assert_verbose_allclose(sum_l, torch.ones_like(sum_l), atol=atol * 10, rtol=rtol * 10)
    assert_verbose_allclose(sum_t, torch.ones_like(sum_t), atol=atol * 10, rtol=rtol * 10)

    g = torch.randn_like(x)
    out_l.backward(g)
    out_t.backward(g)
    assert_verbose_allclose(lx.grad, tx.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [-1, 0])
def test_sparsemax_backward_preserves_small_gradient_differences(dtype, dim):
    """Subtract the support mean before rounding low-precision gradients."""
    x = torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]], device=device, dtype=dtype)
    grad = torch.tensor([[1.0, 1.0 + torch.finfo(dtype).eps, 3.0]] * 2, device=device, dtype=dtype)
    if dim == 0:
        x = x.t().contiguous()
        grad = grad.t().contiguous()
    x.requires_grad_(True)
    reference = x.detach().float().requires_grad_(True)

    LigerSparsemax(dim=dim)(x).backward(grad)
    torch_sparsemax(reference, dim=dim).backward(grad.float())

    torch.testing.assert_close(x.grad, reference.grad.to(dtype), atol=0, rtol=0)
    torch.testing.assert_close(x.grad.float().sum(dim=dim), torch.zeros(2, device=device), atol=0, rtol=0)


def test_sparsemax_int32_row_offset_wraps():
    """The first overflowing row offset wraps in int32."""
    row = torch.tensor(2**16, dtype=torch.int32)
    row_stride = torch.tensor(_SPARSEMAX_OVERFLOW_COLS, dtype=torch.int32)

    assert (row * row_stride).item() == -(2**31)
    assert row.to(torch.int64).mul(row_stride).item() == 2**31


def _float64_reference(x: torch.Tensor) -> torch.Tensor:
    # -inf never enters the support, but torch_sparsemax would turn -inf * 0 into NaN
    x = x.double()
    return torch_sparsemax(x.masked_fill(x == float("-inf"), -1e30), dim=-1)


# On NPU, LigerSparsemax dispatches to the Ascend backend, whose sort-based implementation is not changed here.
_skip_on_npu = pytest.mark.skipif(
    device == "npu", reason="Ascend backend has its own sort-based implementation, not changed here"
)


def _masked_rows(fill):
    def make(n_rows, n_cols):
        x = torch.randn(n_rows, n_cols, device=device)
        x = x.masked_fill(torch.rand(n_rows, n_cols, device=device) < 0.5, fill)
        x[:, 0] = torch.randn(n_rows, device=device)
        return x

    return make


@pytest.mark.parametrize(
    "make_rows, n_rows, n_cols",
    [
        pytest.param(_masked_rows(-1e9), 64, 1000, id="masked_-1e9"),
        pytest.param(_masked_rows(float("-inf")), 64, 1000, id="masked_-inf"),
        # two such entries already overflow an fp32 prefix sum
        pytest.param(_masked_rows(torch.finfo(torch.bfloat16).min), 64, 1000, id="masked_dtype_min"),
        pytest.param(lambda r, c: torch.randint(-3, 4, (r, c), device=device) / 2, 64, 1000, id="ties"),
        pytest.param(lambda r, c: torch.full((r, c), 0.7, device=device), 8, 300, id="constant"),
        pytest.param(lambda r, c: torch.randn(r, c, device=device) + 100, 64, 4096, id="offset_100"),
        pytest.param(lambda r, c: 0.1 * torch.randn(r, c, device=device), 16, 32768, id="narrow_spread"),
        pytest.param(lambda r, c: torch.randn(r, c, device=device), 4, 65536, id="max_width"),
    ],
)
@pytest.mark.parametrize("dtype", [pytest.param(torch.float32, id="fp32"), pytest.param(torch.bfloat16, id="bf16")])
@_skip_on_npu
def test_sparsemax_forward_special_rows(make_rows, n_rows, n_cols, dtype):
    """Rows with masks, ties, a common offset or many near-threshold values match a float64 reference."""
    set_seed(0)
    x = make_rows(n_rows, n_cols).to(dtype)
    out = LigerSparsemax(dim=-1)(x)
    ref = _float64_reference(x)

    if dtype == torch.float32:
        assert_verbose_allclose(out, ref.float(), atol=1e-5, rtol=1e-5)
        assert_verbose_allclose(out.sum(dim=-1), torch.ones(n_rows, device=device), atol=1e-4, rtol=1e-4)
    else:
        torch.testing.assert_close(out, ref.to(dtype))


@pytest.mark.parametrize(
    "x, expected",
    [
        pytest.param(torch.full((1, 16), 9.437e7, dtype=torch.bfloat16), 1 / 16, id="bf16_9.437e7"),
        pytest.param(torch.full((1, 256), -65504.0, dtype=torch.float16), 1 / 256, id="fp16_-65504"),
    ],
)
@_skip_on_npu
def test_sparsemax_forward_large_magnitude_rows(x, expected):
    """A large common value must not absorb the "- 1" of the threshold."""
    out = LigerSparsemax(dim=-1)(x.to(device))
    torch.testing.assert_close(out, torch.full_like(out, expected), atol=0, rtol=0)


def _threshold64(x: torch.Tensor) -> torch.Tensor:
    # exact sort-based threshold of the (already rounded) rows, in float64
    xs = torch.sort(x.double(), dim=-1, descending=True).values
    css = torch.cumsum(xs, dim=-1)
    r = torch.arange(1, x.size(-1) + 1, device=x.device, dtype=torch.float64)
    k = (1 + r * xs > css).sum(dim=-1, keepdim=True)
    return (css.gather(-1, k - 1) - 1) / k


@_skip_on_npu
def test_sparsemax_entries_at_the_threshold():
    """bf16 rows often hold an entry equal to the exact threshold. Its output must be exactly 0, so
    that the backward, which takes the support from out > 0, uses the exact support."""
    set_seed(0)
    x = _masked_rows(-1e9)(1024, 4096).to(torch.bfloat16)
    tau = _threshold64(x)
    support = x.double() > tau
    assert (x.double() == tau).any(), "the rows should hold entries equal to the exact threshold"

    x_l = x.clone().requires_grad_(True)
    out = LigerSparsemax(dim=-1)(x_l)
    assert torch.equal(out > 0, support)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    go = grad_out.double()
    k = support.sum(dim=-1, keepdim=True)
    grad_ref = torch.where(support, go - (go * support).sum(dim=-1, keepdim=True) / k, 0.0)
    assert_verbose_allclose(x_l.grad.float(), grad_ref.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("scale", [0.1, 1.0])
@_skip_on_npu
def test_sparsemax_forward_bisection_fallback(scale):
    """With the fixed point capped at one step, rows that have not settled take the bisection path."""
    set_seed(0)
    n_rows, n_cols = 64, 4096
    x = scale * torch.randn(n_rows, n_cols, device=device)
    x[:, 0] = float("-inf")
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    out = torch.empty_like(x)
    _sparsemax_forward_kernel[(n_rows,)](
        x,
        x.stride(0),
        out,
        out.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        MAX_FIXED_POINT_STEPS=1,
        num_warps=num_warps,
    )
    assert_verbose_allclose(out, _float64_reference(x).float(), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < _SPARSEMAX_MIN_FREE_BYTES,
    reason="requires 12.9 GB of free CUDA memory for rows beyond the int32 offset range",
)
def test_sparsemax_large_row_offset():
    """Forward and backward kernels must address rows whose offset exceeds 2^31 elements.

    The kernels are launched directly so that the input can be freed before the backward pass.
    """
    n_rows, n_cols = _SPARSEMAX_OVERFLOW_ROWS, _SPARSEMAX_OVERFLOW_COLS
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    last = torch.randn(n_cols, dtype=torch.bfloat16, device="cuda")
    x = torch.zeros(n_rows, n_cols, dtype=torch.bfloat16, device="cuda")
    x[-1] = last
    out = torch.empty_like(x)
    _sparsemax_forward_kernel[(n_rows,)](
        x,
        x.stride(0),
        out,
        out.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        MAX_FIXED_POINT_STEPS=_SPARSEMAX_MAX_FIXED_POINT_STEPS,
        num_warps=num_warps,
    )
    del x

    x_ref = last.float().requires_grad_(True)
    out_ref = torch_sparsemax(x_ref)
    assert_verbose_allclose(out[-1].float(), out_ref, atol=5e-2, rtol=5e-2)

    grad_out = torch.zeros_like(out)
    grad_out[-1] = torch.randn(n_cols, dtype=torch.bfloat16, device="cuda")
    grad_in = torch.empty_like(out)
    _sparsemax_backward_kernel[(n_rows,)](
        out,
        grad_out,
        grad_in,
        out.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )

    out_ref.backward(grad_out[-1].float())
    assert_verbose_allclose(grad_in[-1].float(), x_ref.grad, atol=5e-2, rtol=5e-2)
