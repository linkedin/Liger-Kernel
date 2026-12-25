import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn

# torch.distributed.tensor is a lazy submodule on torch 2.12+; bind it once so
# downstream ``torch.distributed.tensor.distribute_tensor`` / ``.Shard`` access
# doesn't AttributeError before any explicit import has happened.
try:
    import torch.distributed.tensor  # noqa: F401
except Exception:
    pass

from test.utils import assert_verbose_allclose
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.ops import LigerRMSNormFunction
from liger_kernel.transformers.functional import liger_rms_norm
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.utils import infer_comm_backend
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

SLEEP_SECONDS = 0.1

_BLOCK_RMS_NORM_OVERFLOW_ROWS = 2**23 + 16
_BLOCK_RMS_NORM_OVERFLOW_COLS = 256
_BLOCK_RMS_NORM_MIN_FREE_BYTES = (
    2
    * _BLOCK_RMS_NORM_OVERFLOW_ROWS
    * _BLOCK_RMS_NORM_OVERFLOW_COLS
    * torch.tensor([], dtype=torch.bfloat16).element_size()
    + _BLOCK_RMS_NORM_OVERFLOW_ROWS * torch.tensor([], dtype=torch.float32).element_size()
)


class BaseRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, elementwise_affine=True):
        super().__init__()
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.elementwise_affine:
            return self.weight * hidden_states.to(input_dtype)
        else:
            return hidden_states.to(input_dtype)


# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L112
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, elementwise_affine=True):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.elementwise_affine:
            return self.weight * hidden_states.to(input_dtype)
        else:
            return hidden_states.to(input_dtype)


# https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/gemma/modeling_gemma.py#L122
class GemmaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, elementwise_affine=True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(hidden_size))
        else:
            self.register_parameter("weight", None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        if self.elementwise_affine:
            output = output * (1.0 + self.weight.float())
        return output.type_as(x)


def test_block_rms_norm_int32_row_offset_wraps():
    """The blocked kernel's first overflowing row offset wraps in int32."""
    row_idx = torch.tensor(2**23, dtype=torch.int32)
    row_stride = torch.tensor(_BLOCK_RMS_NORM_OVERFLOW_COLS, dtype=torch.int32)

    assert (row_idx * row_stride).item() == -(2**31)
    assert row_idx.to(torch.int64).mul(row_stride).item() == 2**31


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < _BLOCK_RMS_NORM_MIN_FREE_BYTES,
    reason="requires 8.6 GB of free CUDA memory for the first overflowing blocked RMSNorm row",
)
def test_block_rms_norm_large_row_offset():
    """The blocked forward path must address the first row beyond the int32 range."""
    x = torch.zeros(
        _BLOCK_RMS_NORM_OVERFLOW_ROWS,
        _BLOCK_RMS_NORM_OVERFLOW_COLS,
        dtype=torch.bfloat16,
        device="cuda",
    )
    x[-1].fill_(1)
    w = torch.ones(_BLOCK_RMS_NORM_OVERFLOW_COLS, dtype=torch.bfloat16, device="cuda")

    y = LigerRMSNormFunction.apply(x, w, 1e-6, 0.0, "llama", True, False)

    assert torch.allclose(y[-1], torch.ones_like(y[-1]), atol=1e-2, rtol=1e-2)


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.parametrize(
    "bs, sl, hd",
    [
        (2, 128, 512),
        # weird shapes
        (5, 123, 123),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-6),
        pytest.param(
            torch.bfloat16,
            2e-1,
            2e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
@pytest.mark.parametrize(
    "reference, offset, casting_mode",
    [
        (LlamaRMSNorm, 0.0, "llama"),
        (GemmaRMSNorm, 1.0, "gemma"),
        pytest.param(
            BaseRMSNorm,
            0.0,
            "none",
            marks=pytest.mark.skipif(device == "npu", reason="Ascend NPU does not support this test"),
        ),
    ],
)
@pytest.mark.parametrize(
    "in_place",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "elementwise_affine",
    [
        True,
        False,
    ],
)
def test_correctness(bs, sl, hd, dtype, atol, rtol, reference, offset, casting_mode, in_place, elementwise_affine):
    _tensor = torch.randn(bs, sl, hd, device=device, dtype=dtype)

    h1 = _tensor.clone().requires_grad_(True)
    h2 = _tensor.clone().requires_grad_(True)

    # do
    do = torch.randn(bs, sl, hd, device=device, dtype=dtype)

    # reference (llama or gemma)
    ref_rms = reference(hidden_size=hd, elementwise_affine=elementwise_affine).to(device).to(dtype)
    ref_o = ref_rms(h1)
    ref_o.backward(do)

    # triton
    triton_rms = (
        LigerRMSNorm(
            hidden_size=hd,
            offset=offset,
            casting_mode=casting_mode,
            in_place=in_place,
            elementwise_affine=elementwise_affine,
        )
        .to(device)
        .to(dtype)
    )
    triton_o = triton_rms(h2)
    # clone since in_place=True lets backward overwrite the grad-output buffer
    triton_o.backward(do.clone())

    assert_verbose_allclose(ref_o, triton_o, atol=atol, rtol=rtol)
    if elementwise_affine:
        assert_verbose_allclose(ref_rms.weight.grad, triton_rms.weight.grad, atol=atol, rtol=rtol)
    print(f"{h1.grad=}")
    print(f"{h2.grad=}")
    assert_verbose_allclose(h1.grad, h2.grad, atol=atol, rtol=rtol, max_print=20)


@pytest.mark.parametrize(
    "bs, sl, hd",
    [
        (2, 2, 8),
        # weird shapes
        (9, 7, 41),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-6),
        (torch.bfloat16, 2e-1, 2e-2),
    ],
)
@pytest.mark.parametrize(
    "reference, offset, casting_mode",
    [
        (LlamaRMSNorm, 0.0, "llama"),
        (GemmaRMSNorm, 1.0, "gemma"),
    ],
)
@pytest.mark.parametrize(
    "elementwise_affine",
    [
        True,
        False,
    ],
)
def test_correctness_functional(bs, sl, hd, dtype, atol, rtol, reference, offset, casting_mode, elementwise_affine):
    # h
    _tensor = torch.randn(bs, sl, hd, device=device, dtype=dtype)

    h1 = _tensor.clone().requires_grad_(True)
    h2 = _tensor.clone().requires_grad_(True)

    if elementwise_affine:
        w = torch.randn(hd, device=device, dtype=dtype)
    else:
        w = None

    y1 = liger_rms_norm(X=h1, W=w, eps=1e-6, offset=offset, casting_mode=casting_mode)
    y2 = LigerRMSNormFunction.apply(h2, w, 1e-6, offset, casting_mode)

    assert torch.allclose(y1, y2, atol=atol, rtol=rtol)

    grad = torch.randn_like(y2)

    # Clone grad since in_place=True lets backward overwrite the grad-output buffer
    y1.backward(grad.clone())
    y2.backward(grad.clone())

    assert torch.allclose(h1.grad, h2.grad, atol=atol, rtol=rtol)


def _test_dtensor_rms_norm(rank, world_size, bs, sl, hd, dtype, atol, rtol, offset, casting_mode, file_name):
    torch.distributed.init_process_group(
        backend=infer_comm_backend(),
        init_method=f"file://{file_name}",
        rank=rank,
        world_size=world_size,
    )
    device = f"{infer_device()}:{rank}" if infer_device() != "cpu" else "cpu"
    device_mesh = torch.distributed.device_mesh.init_device_mesh(
        infer_device(), mesh_shape=(world_size,), mesh_dim_names=("tp",)
    )
    t = torch.randn(bs, sl, hd, device=device, dtype=dtype, requires_grad=True)
    dt = torch.distributed.tensor.distribute_tensor(
        t,
        device_mesh=device_mesh,
        placements=[torch.distributed.tensor.Shard(2)],
    )
    w = torch.randn(hd, device=device, dtype=dtype, requires_grad=True)
    w1 = w.detach().clone()
    w2 = w.detach().clone()

    y1 = liger_rms_norm(X=dt, W=w1, eps=1e-6, offset=offset, casting_mode=casting_mode)
    y2 = liger_rms_norm(X=t, W=w2, eps=1e-6, offset=offset, casting_mode=casting_mode)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol)

    grad = torch.randn_like(y2)
    dgrad = torch.distributed.tensor.distribute_tensor(
        grad,
        device_mesh=device_mesh,
        placements=[torch.distributed.tensor.Shard(2)],
    )

    y1.backward(dgrad)
    y2.backward(grad)
    torch.testing.assert_close(w1.grad, w2.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(dt.grad, t.grad, atol=atol, rtol=rtol)


@pytest.mark.xfail(
    torch.cuda.device_count() < 8,
    reason="Pending multi-GPU host support. This test is expected to pass when run with multi-GPU host.",
)
@pytest.mark.parametrize(
    "world_size, bs, sl, hd",
    [
        (4, 2, 2, 8),
        (8, 9, 7, 64),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-6),
        (torch.bfloat16, 2e-1, 2e-2),
    ],
)
@pytest.mark.parametrize(
    "offset, casting_mode",
    [
        (0.0, "llama"),
        (1.0, "gemma"),
    ],
)
def test_dtensor_rms_norm(world_size, bs, sl, hd, dtype, atol, rtol, offset, casting_mode):
    with tempfile.NamedTemporaryFile() as f:
        mp.spawn(
            _test_dtensor_rms_norm,
            args=(world_size, bs, sl, hd, dtype, atol, rtol, offset, casting_mode, f.name),
            nprocs=world_size,
            join=True,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_compile_matches_eager(dtype):
    """Compiled RMSNorm must match eager for both low-precision dtypes.

    Companion coverage to the kl_div/tvd compile tests: the scalar ``eps`` is
    passed to the Triton kernel and must survive Inductor's specialization.
    """
    torch._dynamo.reset()
    torch.manual_seed(0)
    hidden = 1024
    model = LigerRMSNorm(hidden).to(device=device, dtype=dtype)
    x = torch.randn(64, hidden, device=device, dtype=dtype)
    with torch.no_grad():
        expected = model(x)
        actual = torch.compile(model)(x)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_torch_compile_backward_matches_eager(dtype):
    """The backward kernel must also survive torch.compile.

    Its scalar parameters are passed separately from the forward ones, so a
    forward-only fix leaves the backward kernel compiling with `.to()` on a
    plain float and falling back.
    """
    torch._dynamo.reset()
    torch.manual_seed(0)
    hidden = 1024
    model = LigerRMSNorm(hidden).to(device=device).to(dtype)
    compiled = torch.compile(model)
    x1 = torch.randn(8, hidden, device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    model(x1).sum().backward()
    compiled(x2).sum().backward()
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("sd", [8.0, 16.0])
@pytest.mark.parametrize("row_mode", [True, False])
def test_fp16_large_scale_casting_modes(sd, row_mode):
    """Verify fp32-reduction modes ('llama', 'gemma') avoid fp16 sum-of-squares overflow while 'none' matches fp16 sum reduction."""
    n_rows, n_cols, eps = 16, 4096, 1e-6
    rng = torch.Generator(device=device).manual_seed(930601)
    x = (torch.randn(n_rows, n_cols, device=device, generator=rng) * sd).to(torch.float16)
    dy = torch.randn(n_rows, n_cols, device=device, generator=rng).to(torch.float16)
    w = torch.linspace(0.75, 1.25, n_cols, device=device, dtype=torch.float16)

    # Gold FP64 reference
    x_ref = x.double().detach().requires_grad_(True)
    w_ref = w.double().detach().requires_grad_(True)
    y_ref = torch.nn.functional.rms_norm(x_ref, (n_cols,), w_ref, eps)
    dx_ref, dw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), dy.double())

    # Both 'llama' and 'gemma' (offset=0.0) compute the sum-of-squares reduction in fp32 and remain accurate
    for mode in ("llama", "gemma"):
        x_m = x.detach().requires_grad_(True)
        w_m = w.detach().requires_grad_(True)
        y_m = LigerRMSNormFunction.apply(x_m, w_m, eps, 0.0, mode, False, row_mode)
        dx_m, dw_m = torch.autograd.grad(y_m, (x_m, w_m), dy)
        for actual, gold in ((y_m, y_ref), (dx_m, dx_ref), (dw_m, dw_ref)):
            assert actual.isfinite().all()
            rel_l2 = (actual.double() - gold).norm() / gold.norm()
            assert rel_l2 < 1e-3, f"mode={mode} sd={sd} row_mode={row_mode} rel_l2={rel_l2.item()}"

    # At small scale (sd=1.0, E[sum(x^2)] = 4096 <= 65504), 'none' stays accurate in fp16
    x_small = (x.float() / sd).to(torch.float16).detach().requires_grad_(True)
    w_small = w.detach().requires_grad_(True)
    y_small = LigerRMSNormFunction.apply(x_small, w_small, eps, 0.0, "none", False, row_mode)
    dx_small, dw_small = torch.autograd.grad(y_small, (x_small, w_small), dy)
    x_small_ref = x_small.double().detach().requires_grad_(True)
    w_small_ref = w.double().detach().requires_grad_(True)
    y_small_ref = torch.nn.functional.rms_norm(x_small_ref, (n_cols,), w_small_ref, eps)
    dx_small_ref, dw_small_ref = torch.autograd.grad(y_small_ref, (x_small_ref, w_small_ref), dy.double())
    for actual, gold in ((y_small, y_small_ref), (dx_small, dx_small_ref), (dw_small, dw_small_ref)):
        assert actual.isfinite().all()
        assert (actual.double() - gold).norm() / gold.norm() < 1e-3

    # At large scale (sum(x^2) > 65504), 'none' keeps the unscaled sum(x^2) in fp16 -> +inf -> rstd=0 -> finite zeros
    x_none = x.detach().requires_grad_(True)
    w_none = w.detach().requires_grad_(True)
    y_none = LigerRMSNormFunction.apply(x_none, w_none, eps, 0.0, "none", False, row_mode)
    dx_none, dw_none = torch.autograd.grad(y_none, (x_none, w_none), dy)
    for t in (y_none, dx_none, dw_none):
        assert t.isfinite().all()
        assert torch.count_nonzero(t) == 0
