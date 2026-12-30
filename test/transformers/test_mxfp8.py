import pytest
import torch
import torch.nn.functional as F

from transformers.models.llama.configuration_llama import LlamaConfig

from liger_kernel.ops.mxfp8 import LigerMXFP8LinearFunction
from liger_kernel.ops.mxfp8 import mxfp8_dequantize_reference
from liger_kernel.ops.mxfp8 import mxfp8_quantize
from liger_kernel.ops.mxfp8 import mxfp8_quantize_reference
from liger_kernel.ops.mxfp8 import mxfp8_quantize_stacked
from liger_kernel.ops.mxfp8 import mxfp8_supported
from liger_kernel.ops.mxfp8 import swiglu_mxfp8_backward
from liger_kernel.ops.mxfp8 import swiglu_mxfp8_forward
from liger_kernel.transformers.mxfp8 import LigerMXFP8Linear
from liger_kernel.transformers.mxfp8 import LigerMXFP8SwiGLUMLP
from liger_kernel.utils import infer_device

device = infer_device()


def _has_fp8_cast():
    # Triton's hardware E4M3 conversion needs sm_89+.
    return device == "cuda" and torch.version.hip is None and torch.cuda.get_device_capability() >= (8, 9)


requires_fp8 = pytest.mark.skipif(not _has_fp8_cast(), reason="needs an NVIDIA GPU with FP8 (sm_89+)")
requires_mx_gemm = pytest.mark.skipif(
    not (device == "cuda" and mxfp8_supported()), reason="needs block-scaled FP8 GEMM (sm_100+)"
)


SHAPES = [(64, 128), (128, 4096), (1000, 512), (7, 96), (4096, 1024)]


def _bits(t):
    return t.view(torch.uint8)


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _assert_operand_equal(out, ref, max_mismatch=0.0):
    for name in ("data", "scale", "data_t", "scale_t"):
        a, b = getattr(out, name), getattr(ref, name)
        assert (a is None) == (b is None), name
        if a is None:
            continue
        a, b = _bits(a), _bits(b)
        assert a.shape == b.shape, name
        frac = (a != b).float().mean().item()
        assert frac <= max_mismatch, f"{name}: {frac:.2e} of bytes differ"


@requires_fp8
@pytest.mark.parametrize("M, K", SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rowwise, colwise", [(True, True), (True, False), (False, True)])
def test_quantize_matches_reference(M, K, dtype, rowwise, colwise):
    torch.manual_seed(0)
    # Spread magnitudes over many binades so blocks use very different scales.
    x = torch.randn(M, K, device=device) * torch.logspace(-4, 4, K, device=device)[None, :]
    x = x.to(dtype)
    x[0, :32] = 0  # an all-zero block
    out = mxfp8_quantize(x, rowwise=rowwise, colwise=colwise)
    ref = mxfp8_quantize_reference(x, rowwise=rowwise, colwise=colwise)
    _assert_operand_equal(out, ref)


@requires_fp8
def test_quantize_roundtrip_error():
    torch.manual_seed(0)
    x = torch.randn(512, 1024, device=device, dtype=torch.bfloat16)
    q = mxfp8_quantize(x)
    # E4M3 keeps 3 mantissa bits: ~2.5% RMS relative error on Gaussian data.
    assert _rel(mxfp8_dequantize_reference(q.data, q.scale), x) < 0.04
    assert _rel(mxfp8_dequantize_reference(q.data_t, q.scale_t)[:, :512].t(), x) < 0.04


@requires_fp8
def test_quantize_special_values():
    x = torch.zeros(32, 64, device=device, dtype=torch.bfloat16)
    x[0, 0] = float("nan")
    x[1, 40] = float("inf")
    x[5, 33] = 3e38  # near the bf16 max, must not overflow the scale
    q = mxfp8_quantize(x, rowwise=True, colwise=False)
    ref = mxfp8_quantize_reference(x, rowwise=True, colwise=False)
    _assert_operand_equal(q, ref)
    deq = mxfp8_dequantize_reference(q.data, q.scale)
    assert torch.isnan(deq[0, :32]).all()
    assert torch.isnan(deq[1, 32:]).all()
    assert torch.isfinite(deq[5]).all() and abs(deq[5, 33].item() / 3e38 - 1) < 0.07
    assert (deq[2:5] == 0).all()


@requires_fp8
@pytest.mark.skipif(not hasattr(F, "quantize_tensor"), reason="torch.nn.functional.quantize_tensor not available")
@pytest.mark.parametrize("M, K", [(128, 4096), (4096, 1024)])
def test_quantize_matches_torch(M, K):
    torch.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    kwargs = dict(
        scaling_type=F.ScalingType.BlockWise1x32,
        qdata_dtype=torch.float8_e4m3fn,
        scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
        swizzle_type=F.SwizzleType.SWIZZLE_32_4_4,
    )
    try:
        q_ref, s_ref = F.quantize_tensor(x, dim=(0, 1), **kwargs)
    except (RuntimeError, NotImplementedError, ImportError) as e:
        pytest.skip(f"torch quantize_tensor unavailable here: {e}")
    q = mxfp8_quantize(x, rowwise=True, colwise=False)
    assert torch.equal(_bits(q.data), _bits(q_ref.contiguous()))
    assert torch.equal(_bits(q.scale), _bits(s_ref.reshape(-1)))


@requires_fp8
@pytest.mark.parametrize("M, K", [(256, 1024), (1000, 2048), (40, 352)])
def test_swiglu_forward_quant(M, K):
    torch.manual_seed(0)
    g = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 3
    u = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    out = swiglu_mxfp8_forward(g, u)
    h = F.silu(g.float()) * u.float()
    ref = mxfp8_quantize_reference(h)
    # Triton and PyTorch sigmoid may differ by an ulp, which can flip an FP8 rounding.
    _assert_operand_equal(out, ref, max_mismatch=1e-3)


@requires_fp8
@pytest.mark.parametrize("M, K", [(256, 1024), (1000, 2048)])
def test_swiglu_backward_quant(M, K):
    torch.manual_seed(0)
    g = torch.randn(M, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(M, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    dh = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    gf, uf = g.detach().float().requires_grad_(), u.detach().float().requires_grad_()
    (F.silu(gf) * uf).backward(dh.float())
    dgu = swiglu_mxfp8_backward(dh, g.detach(), u.detach())
    ref = mxfp8_quantize_reference(torch.cat([gf.grad, uf.grad], dim=1))
    _assert_operand_equal(dgu, ref, max_mismatch=1e-3)


@requires_fp8
def test_swiglu_forward_quant_on_fused_buffer():
    torch.manual_seed(0)
    gu = torch.randn(300, 2 * 512, device=device, dtype=torch.bfloat16)
    g, u = gu[:, :512], gu[:, 512:]
    out = swiglu_mxfp8_forward(g, u)
    ref = mxfp8_quantize_reference(F.silu(g.float()) * u.float())
    _assert_operand_equal(out, ref, max_mismatch=1e-3)
    dh = torch.randn(300, 512, device=device, dtype=torch.bfloat16)
    _assert_operand_equal(swiglu_mxfp8_backward(dh, g, u), swiglu_mxfp8_backward(dh, g.contiguous(), u.contiguous()))


@requires_fp8
@pytest.mark.parametrize("rows", [(256, 256), (96, 1000), (32, 64, 7)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quantize_stacked_matches_cat(rows, dtype):
    torch.manual_seed(0)
    ts = [torch.randn(r, 384, device=device, dtype=dtype) * (i + 1) for i, r in enumerate(rows)]
    out = mxfp8_quantize_stacked(ts)
    _assert_operand_equal(out, mxfp8_quantize_reference(torch.cat(ts, dim=0)))


def _emulated_linear(x, w, dy):
    """fp32 emulation of the three MXFP8 GEMMs using the reference quantizer."""
    M = x.shape[0]
    xq, wq, dyq = mxfp8_quantize_reference(x), mxfp8_quantize_reference(w), mxfp8_quantize_reference(dy)
    deq = mxfp8_dequantize_reference
    y = deq(xq.data, xq.scale) @ deq(wq.data, wq.scale).t()
    dx = deq(dyq.data, dyq.scale) @ deq(wq.data_t, wq.scale_t).t()
    dw = deq(dyq.data_t, dyq.scale_t)[:, :M] @ deq(xq.data_t, xq.scale_t)[:, :M].t()
    return y, dx, dw


@requires_mx_gemm
@pytest.mark.parametrize("M, K, N", [(256, 1024, 512), (1000, 4096, 1024), (8, 256, 4096), (4096, 2048, 8192)])
def test_linear_matches_emulation(M, K, N):
    torch.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(N, K, device=device, dtype=torch.bfloat16) / K**0.5).requires_grad_()
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    y = LigerMXFP8LinearFunction.apply(x, w, None)
    y.backward(dy)
    y_ref, dx_ref, dw_ref = _emulated_linear(x.detach(), w.detach(), dy)
    # Only the bf16 output rounding separates the hardware GEMM from the fp32 emulation.
    assert _rel(y, y_ref) < 4e-3
    assert _rel(x.grad, dx_ref) < 4e-3
    assert _rel(w.grad, dw_ref) < 4e-3


@requires_mx_gemm
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_linear_module_close_to_bf16(bias, param_dtype):
    torch.manual_seed(0)
    ref = torch.nn.Linear(2048, 1024, bias=bias, device=device, dtype=param_dtype)
    mx = LigerMXFP8Linear.from_linear(torch.nn.Linear(2048, 1024, bias=bias, device=device, dtype=param_dtype))
    mx.load_state_dict(ref.state_dict())
    x1 = torch.randn(4, 512, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=param_dtype == torch.float32):
        y1 = ref(x1)
    y2 = mx(x2)
    dy = torch.randn_like(y1)
    y1.backward(dy)
    y2.backward(dy.to(y2.dtype))
    assert _rel(y2, y1) < 0.06
    assert _rel(x2.grad, x1.grad) < 0.06
    assert _rel(mx.weight.grad, ref.weight.grad) < 0.06
    assert mx.weight.grad.dtype == param_dtype
    if bias:
        assert _rel(mx.bias.grad, ref.bias.grad) < 1e-2


@requires_mx_gemm
@pytest.mark.parametrize("hidden, inter, tokens", [(1024, 2816, 2048), (4096, 11008, 1024), (512, 1408, 1000)])
def test_swiglu_mlp_close_to_bf16(hidden, inter, tokens):
    torch.manual_seed(0)
    config = LlamaConfig(hidden_size=hidden, intermediate_size=inter, hidden_act="silu")
    mlp = LigerMXFP8SwiGLUMLP(config).to(device=device, dtype=torch.bfloat16)
    for p in mlp.parameters():
        torch.nn.init.normal_(p, std=hidden**-0.5)
    x1 = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_()
    params = [
        p.detach().clone().requires_grad_() for p in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    ]

    y1 = F.linear(F.silu(F.linear(x1, params[0])) * F.linear(x1, params[1]), params[2])
    y2 = mlp(x2)
    dy = torch.randn_like(y1)
    y1.backward(dy)
    y2.backward(dy)

    assert _rel(y2, y1) < 0.08
    assert _rel(x2.grad, x1.grad) < 0.08
    for p_ref, p in zip(params, (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)):
        assert _rel(p.grad, p_ref.grad) < 0.08


@requires_mx_gemm
def test_fallback_on_unaligned_shapes():
    lin = LigerMXFP8Linear(100, 64, device=device, dtype=torch.bfloat16)
    x = torch.randn(3, 100, device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(lin(x), F.linear(x, lin.weight, lin.bias))


def test_apply_liger_mxfp8_patches_llama():
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    from liger_kernel.transformers.experimental import apply_liger_mxfp8

    config = LlamaConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4, vocab_size=512
    )
    model = LlamaForCausalLM(config)
    names_before = {n for n, _ in model.named_parameters()}
    apply_liger_mxfp8(model)
    assert {n for n, _ in model.named_parameters()} == names_before
    for layer in model.model.layers:
        assert isinstance(layer.mlp, LigerMXFP8SwiGLUMLP)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert isinstance(getattr(layer.self_attn, proj), LigerMXFP8Linear)
    assert type(model.lm_head) is torch.nn.Linear
    # Off-Blackwell (or on CPU) the patched model must still run, in its original precision.
    model(torch.randint(0, 512, (2, 16))).logits.sum().backward()


@requires_mx_gemm
def test_apply_liger_mxfp8_llama_training_step():
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    from liger_kernel.transformers.experimental import apply_liger_mxfp8

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=512, intermediate_size=1408, num_hidden_layers=2, num_attention_heads=8, vocab_size=1024
    )
    ref = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    mx = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    mx.load_state_dict(ref.state_dict())
    apply_liger_mxfp8(mx)
    ids = torch.randint(0, 1024, (4, 256), device=device)
    loss_ref = ref(ids, labels=ids).loss
    loss_mx = mx(ids, labels=ids).loss
    loss_ref.backward()
    loss_mx.backward()
    assert abs(loss_mx.item() - loss_ref.item()) < 0.02 * loss_ref.item()
    g_ref = torch.cat([p.grad.flatten().float() for p in ref.parameters()])
    g_mx = torch.cat([p.grad.flatten().float() for p in mx.parameters()])
    assert torch.nn.functional.cosine_similarity(g_ref, g_mx, dim=0) > 0.98
