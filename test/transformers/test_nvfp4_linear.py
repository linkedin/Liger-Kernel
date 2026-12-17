import pytest
import torch

from test.utils import supports_bfloat16

from liger_kernel.ops.nvfp4_linear import E2M1_VALUES
from liger_kernel.ops.nvfp4_linear import LigerNVFP4LinearFunction
from liger_kernel.ops.nvfp4_linear import dequantize_nvfp4
from liger_kernel.ops.nvfp4_linear import nvfp4_dequantize
from liger_kernel.ops.nvfp4_linear import quantize_nvfp4
from liger_kernel.transformers.functional import liger_nvfp4_linear
from liger_kernel.transformers.nvfp4_linear import LigerNVFP4Linear
from liger_kernel.utils import infer_device

device = infer_device()

requires_cuda = pytest.mark.skipif(device != "cuda", reason="NVFP4 linear kernels are implemented for NVIDIA GPUs")


def _random_packed(N, K, seed=0, device=device):
    """Random ModelOpt-layout NVFP4 tensors (every nibble value, varied block scales)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.uint8)
    weight_scale = (torch.rand(N, K // 16, generator=g) * 4 + 0.25).to(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor(0.01, dtype=torch.float32)
    return weight.to(device), weight_scale.to(device), weight_scale_2.to(device)


def _reference(x, w_dense, bias=None):
    # Same rounding as the kernel: W rounded to the activation dtype, fp32 accumulation.
    y = x.float() @ w_dense.to(x.dtype).float().T
    if bias is not None:
        y = y + bias.float()
    return y


def test_dequantize_nibble_order_and_scales():
    # Bytes 0x10, 0x32, ...: low nibble is the even column.
    weight = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    w = dequantize_nvfp4(weight, torch.tensor([[3.0]]).to(torch.float8_e4m3fn), torch.tensor(0.5))
    expected = torch.tensor([v * 1.5 for v in E2M1_VALUES] + [-v * 1.5 for v in E2M1_VALUES]).view(1, 16)
    torch.testing.assert_close(w, expected)


def test_quantize_error_is_bounded():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * torch.logspace(-3, 0, 64)[:, None]
    w2 = dequantize_nvfp4(*quantize_nvfp4(w))
    block_amax = w.view(64, 8, 16).abs().amax(-1, keepdim=True).expand(-1, -1, 16).reshape(64, 128)
    # Largest E2M1 step is 2 (4 -> 6), i.e. half-step 1/6 of the block max, plus E4M3 scale rounding.
    assert ((w2 - w).abs() <= block_amax * 0.25 + 1e-8).all()
    # Signs and zeros are preserved.
    assert ((w2 == 0) | (torch.sign(w2) == torch.sign(w))).all()


def _select_path(path, monkeypatch):
    # gemv covers rows <= 8; bigger batches in that case fall through to the fused kernels.
    monkeypatch.setenv("LIGER_NVFP4_FUSED_MAX_M", "0" if path == "dequant_gemm" else str(1 << 30))
    monkeypatch.setenv("LIGER_NVFP4_GEMV_MAX_M", "8" if path == "gemv" else "0")


@requires_cuda
@pytest.mark.parametrize(
    "M, N, K",
    [
        (1, 16, 16),  # single token
        (7, 79, 112),  # odd N, K not a multiple of the tile
        (16, 2048, 512),  # small-batch (decode) tile path
        (17, 512, 2048),  # first large-tile M
        (5, 1040, 1552),  # split reduction with a ragged last split (fwd over K, bwd over N)
        (1000, 1536, 1024),
        (4096, 768, 2048),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        pytest.param(
            torch.bfloat16,
            2e-2,
            1.6e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
        (torch.float16, 2e-3, 2e-3),
    ],
)
@pytest.mark.parametrize("path", ["gemv", "fused", "dequant_gemm"])
def test_correctness(M, N, K, dtype, atol, rtol, path, monkeypatch):
    _select_path(path, monkeypatch)
    weight, weight_scale, weight_scale_2 = _random_packed(N, K)
    w_dense = dequantize_nvfp4(weight, weight_scale, weight_scale_2)

    torch.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=dtype)
    dy = torch.randn(M, N, device=device, dtype=dtype)

    x1 = x.clone().requires_grad_(True)
    y = LigerNVFP4LinearFunction.apply(x1, weight, weight_scale, weight_scale_2)
    y.backward(dy)

    torch.testing.assert_close(y.float(), _reference(x, w_dense), atol=atol * max(1, K**0.5 / 8), rtol=rtol)
    dx_ref = dy.float() @ w_dense.to(dtype).float()
    torch.testing.assert_close(x1.grad.float(), dx_ref, atol=atol * max(1, N**0.5 / 8), rtol=rtol)


@requires_cuda
def test_gpu_dequantize_matches_reference():
    weight, weight_scale, weight_scale_2 = _random_packed(79, 112, seed=5)
    for dtype in (torch.bfloat16, torch.float16):
        ref = dequantize_nvfp4(weight, weight_scale, weight_scale_2, dtype=dtype)
        assert torch.equal(nvfp4_dequantize(weight, weight_scale, weight_scale_2, dtype=dtype), ref)


@requires_cuda
@pytest.mark.parametrize("path", ["gemv", "fused", "dequant_gemm"])
def test_identity_basis_is_exact(path, monkeypatch):
    """x = I picks out W.T / W exactly: decode and nibble order are bit-exact."""
    _select_path(path, monkeypatch)
    N, K = 64, 128
    weight, weight_scale, weight_scale_2 = _random_packed(N, K)
    w = dequantize_nvfp4(weight, weight_scale, weight_scale_2, dtype=torch.bfloat16)

    eye_k = torch.eye(K, device=device, dtype=torch.bfloat16)
    y = LigerNVFP4LinearFunction.apply(eye_k, weight, weight_scale, weight_scale_2)
    assert torch.equal(y, w.T)

    eye_n = torch.eye(N, device=device, dtype=torch.bfloat16).requires_grad_(False)
    x = torch.zeros(N, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    out = LigerNVFP4LinearFunction.apply(x, weight, weight_scale, weight_scale_2)
    out.backward(eye_n)
    assert torch.equal(x.grad, w)


@requires_cuda
def test_batched_input_noncontiguous_and_bias():
    N, K = 96, 64
    weight, weight_scale, weight_scale_2 = _random_packed(N, K, seed=3)
    w_dense = dequantize_nvfp4(weight, weight_scale, weight_scale_2)
    bias = torch.randn(N, device=device, dtype=torch.bfloat16, requires_grad=True)

    torch.manual_seed(1)
    base = torch.randn(2, K, 5, device=device, dtype=torch.bfloat16)
    x = base.transpose(1, 2).requires_grad_(True)  # (2, 5, K), last dim not contiguous
    y = liger_nvfp4_linear(x, weight, weight_scale, weight_scale_2, bias)
    assert y.shape == (2, 5, N)
    torch.testing.assert_close(y.float(), _reference(x.detach(), w_dense, bias.detach()), atol=2e-2, rtol=1.6e-2)

    dy = torch.randn_like(y)
    y.backward(dy)
    torch.testing.assert_close(
        x.grad.float(), (dy.float() @ w_dense.to(torch.bfloat16).float()), atol=2e-2, rtol=1.6e-2
    )
    torch.testing.assert_close(bias.grad.float(), dy.float().sum((0, 1)), atol=2e-2, rtol=1e-2)


@requires_cuda
def test_module_from_linear_lora_training_step():
    """A LoRA adapter on a frozen NVFP4 base trains like one on the dequantized dense base."""
    torch.manual_seed(0)
    in_f, out_f, rank = 256, 384, 8
    dense = torch.nn.Linear(in_f, out_f, bias=False, device=device, dtype=torch.bfloat16)
    base = LigerNVFP4Linear.from_linear(dense)
    assert not any(p.requires_grad for p in base.parameters())
    ref_base = torch.nn.Linear(in_f, out_f, bias=False, device=device, dtype=torch.bfloat16)
    ref_base.weight.data = base.dequantize(torch.bfloat16)
    ref_base.requires_grad_(False)

    A = (torch.randn(rank, in_f, device=device) * 0.01).to(torch.bfloat16)
    B = (torch.randn(out_f, rank, device=device) * 0.01).to(torch.bfloat16)
    A1, B1 = A.clone().requires_grad_(True), B.clone().requires_grad_(True)
    A2, B2 = A.clone().requires_grad_(True), B.clone().requires_grad_(True)

    x = torch.randn(4, 33, in_f, device=device, dtype=torch.bfloat16)
    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y1 = base(x1) + (x1 @ A1.T) @ B1.T
    y2 = ref_base(x2) + (x2 @ A2.T) @ B2.T
    torch.testing.assert_close(y1, y2, atol=2e-2, rtol=1.6e-2)

    (y1.float() ** 2).mean().backward()
    (y2.float() ** 2).mean().backward()
    for a, b in ((A1.grad, A2.grad), (B1.grad, B2.grad), (x1.grad, x2.grad)):
        torch.testing.assert_close(a, b, atol=2e-3, rtol=3e-2)


@requires_cuda
def test_rejects_bad_layouts():
    weight, weight_scale, weight_scale_2 = _random_packed(16, 32)
    x = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        LigerNVFP4LinearFunction.apply(x, weight, weight_scale.float(), weight_scale_2)
    with pytest.raises(ValueError):
        LigerNVFP4LinearFunction.apply(x, weight, weight_scale[:, :1], weight_scale_2)
    with pytest.raises(ValueError):
        LigerNVFP4LinearFunction.apply(x.float(), weight, weight_scale, weight_scale_2)
