"""Regression tests for device-aware CuTe DSL shared-memory fallback.

Workstation/consumer Blackwell GPUs (sm_120/sm_121) expose 99 KB (101,376 B) of
opt-in shared memory per CTA instead of the 227 KB (232,448 B) available on
Hopper/B200/B300 (sm_90/sm_100/sm_103). These tests verify:
  1. Pure-CPU byte-exact parity between ``_smem`` estimators and real CUTLASS
     MLIR ``dynamicSmemBytes`` emitted by ``cute.compile`` across all 4 kernels.
  2. Pure-CPU device-limit fallback chain, exact cap boundary, mixed-dtype
     Gemma routing (``rms_norm`` vs ``fused_add_rms_norm``), and launcher enforcement.
  3. Runtime GPU Triton fallback parity under a monkeypatched 99 KB SMEM cap.
"""

import re

from types import SimpleNamespace

import pytest
import torch

import liger_kernel.functional  # noqa: F401

from liger_kernel.backends import available_impls
from liger_kernel.backends import dispatch
from liger_kernel.ops.backends._cutedsl import _smem
from test.cutedsl.test_gap_ops import _cutedsl_available
from test.cutedsl.test_gap_ops import _dispatch_cutedsl_detecting_fallback

_SM120_OPTIN_SMEM = 101376
_SM100_OPTIN_SMEM = 232448


def _requires_cutedsl(op_name: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CuTe DSL SMEM fallback tests require CUDA")
    if not _cutedsl_available():
        pytest.skip("CuTe DSL SMEM fallback tests require cutlass.cute and sm_90+")
    assert "nvidia-cutedsl" in available_impls(op_name), f"CuTe DSL {op_name} failed registration on a capable host"


def _patch_99kb_smem(monkeypatch) -> None:
    monkeypatch.setattr(_smem, "get_device_max_smem_bytes", lambda _idx: _SM120_OPTIN_SMEM)


def _assert_gradient_pairs(*pairs) -> None:
    for actual, expected in pairs:
        for tensor in (actual, expected):
            assert tensor.grad is not None, "missing gradient"
            assert tensor.grad.shape == tensor.shape and tensor.grad.dtype == tensor.dtype
            assert torch.isfinite(tensor.grad).all()
            assert torch.count_nonzero(tensor.grad) > 0, "all-zero gradient"
        torch.testing.assert_close(actual.grad, expected.grad)


def _extract_compiled_smem_bytes(compiled) -> int:
    """Extract exact dynamicSmemBytes from CUTLASS MLIR cudaLaunchConfig_t store."""
    lines = [line for line in str(compiled.ir_module).splitlines() if "kernels_binary" not in line]
    i64_consts = {}
    smem_ptrs = set()
    for line in lines:
        m_const = re.match(r"\s*(%\d+)\s*=\s*llvm\.mlir\.constant\((\d+)\s*:\s*i64\)\s*:\s*i64", line)
        if m_const:
            i64_consts[m_const.group(1)] = int(m_const.group(2))
            continue
        # cudaLaunchConfig_t layout: {gridDim[3], blockDim[3], dynamicSmemBytes (field 2), stream, attrs, numAttrs}
        m_gep = re.match(
            r"\s*(%\d+)\s*=\s*llvm\.getelementptr\s+%\d+\[0,\s*2\]"
            r".*!llvm\.struct<\(array<3 x i32>, array<3 x i32>, i64, ptr, ptr, i32\)>",
            line,
        )
        if m_gep:
            smem_ptrs.add(m_gep.group(1))
            continue
        m_store = re.match(r"\s*llvm\.store\s+(%\d+),\s*(%\d+)\s*:\s*i64,\s*!llvm\.ptr", line)
        if m_store and m_store.group(2) in smem_ptrs and m_store.group(1) in i64_consts:
            return i64_consts[m_store.group(1)]
        m_launch = re.search(r"llvm\.call @_cudaLaunchKernel\(([^)]+)\)", line)
        if m_launch:
            args = [a.strip() for a in m_launch.group(1).split(",")]
            if len(args) >= 9 and args[8] in i64_consts:
                return i64_consts[args[8]]
    raise AssertionError("Could not extract dynamicSmemBytes from compiled MLIR module")


def test_smem_estimators_match_real_compiled_kernels():
    """Compile all 4 CuTe DSL kernels on CPU and verify estimated == actual compiler SMEM."""
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    cute_rt = pytest.importorskip("cutlass.cute.runtime")
    # Deferred until after importorskip("cutlass") because these modules import cutlass at top level.
    from liger_kernel.ops.backends._cutedsl._cute_lib.compile_utils import make_fake_tensor as fake_tensor
    from liger_kernel.ops.backends._cutedsl.kl_div import _LigerKLDivCuTeDSLForward
    from liger_kernel.ops.backends._cutedsl.layer_norm import _LigerLayerNormCuTeDSLBackward
    from liger_kernel.ops.backends._cutedsl.rms_norm import _LigerRMSNormCuTeDSLBackward
    from liger_kernel.ops.backends._cutedsl.softmax import _LigerSoftmaxCuTeDSLBackward

    stream = cute_rt.make_fake_stream(use_tvm_ffi_env_stream=True)
    opts = "--enable-tvm-ffi --gpu-arch=sm_100"
    bf16, fp32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32

    for x_dt, w_dt, N, x_es, w_es in [
        (fp32, fp32, 4096, 4, 4),
        (fp32, fp32, 8192, 4, 4),
        (fp32, fp32, 16384, 4, 4),
        (bf16, bf16, 8192, 2, 2),
        (bf16, fp32, 8192, 2, 4),
    ]:
        sym_m = cute.sym_int()
        compiled = cute.compile(
            _LigerRMSNormCuTeDSLBackward(x_dt, N, has_weight=True),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(w_dt, (N,), 16 // w_es),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(fp32, (sym_m,), 1),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(fp32, (cute.sym_int(), N), 4),
            i32(0),
            stream,
            None,
            options=opts,
        )
        assert _smem.norm_bwd_smem_bytes(N, x_es, max(x_es, w_es)) == _extract_compiled_smem_bytes(compiled)

    for x_dt, w_dt, N, x_es, w_es in [
        (fp32, fp32, 8192, 4, 4),
        (bf16, bf16, 8192, 2, 2),
        (bf16, fp32, 8192, 2, 4),
    ]:
        sym_m = cute.sym_int()
        compiled = cute.compile(
            _LigerLayerNormCuTeDSLBackward(x_dt, N, has_bias=True),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(w_dt, (N,), 16 // w_es),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(fp32, (sym_m,), 1),
            fake_tensor(fp32, (sym_m,), 1),
            fake_tensor(x_dt, (sym_m, N), 16 // x_es),
            fake_tensor(fp32, (cute.sym_int(), N), 4),
            fake_tensor(fp32, (cute.sym_int(), N), 4),
            i32(0),
            stream,
            options=opts,
        )
        assert _smem.norm_bwd_smem_bytes(N, x_es, max(x_es, w_es)) == _extract_compiled_smem_bytes(compiled)

    for y_dt, t_dt, V, y_es, t_es in [
        (bf16, bf16, 32768, 2, 2),
        (fp32, fp32, 16384, 4, 4),
        (fp32, fp32, 24576, 4, 4),
        (bf16, fp32, 16384, 2, 4),
    ]:
        sym_m = cute.sym_int()
        compiled = cute.compile(
            _LigerKLDivCuTeDSLForward(y_dt, V, log_target=True),
            fake_tensor(y_dt, (sym_m, V), 16 // y_es),
            fake_tensor(t_dt, (sym_m, V), 16 // t_es),
            fake_tensor(fp32, (sym_m,), 1),
            fp32(1e-10),
            stream,
            options=opts,
        )
        assert _smem.kl_div_fwd_smem_bytes(V, y_es, t_es) == _extract_compiled_smem_bytes(compiled)

    for dt, N, es in [
        (fp32, 16384, 4),
        (fp32, 32768, 4),
        (bf16, 32768, 2),
    ]:
        sym_m = cute.sym_int()
        compiled = cute.compile(
            _LigerSoftmaxCuTeDSLBackward(dt, N),
            fake_tensor(dt, (sym_m, N), 16 // es),
            fake_tensor(dt, (sym_m, N), 16 // es),
            fake_tensor(dt, (sym_m, N), 16 // es),
            stream,
            options=opts,
        )
        assert _smem.softmax_bwd_smem_bytes(N, es) == _extract_compiled_smem_bytes(compiled)


def test_smem_estimators_preserve_227kb_and_bf16_native_paths():
    # Ensure 227 KB Hopper/B200 hosts and 99 KB bf16 paths do not falsely fall back.
    assert _smem.norm_bwd_smem_bytes(8192, 2, 2) <= _SM120_OPTIN_SMEM
    assert _smem.softmax_bwd_smem_bytes(32768, 2) <= _SM120_OPTIN_SMEM
    assert _smem.norm_bwd_smem_bytes(8192, 4, 4) <= _SM100_OPTIN_SMEM
    assert _smem.kl_div_fwd_smem_bytes(28672, 4, 4) <= _SM100_OPTIN_SMEM
    assert _smem.softmax_bwd_smem_bytes(32768, 4) <= _SM100_OPTIN_SMEM


def test_get_device_max_smem_bytes_fallback_chain(monkeypatch):
    _smem.get_device_max_smem_bytes.cache_clear()
    try:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx: SimpleNamespace(shared_memory_per_block_optin=101376, shared_memory_per_block=49152),
        )
        assert _smem.get_device_max_smem_bytes(0) == 101376

        _smem.get_device_max_smem_bytes.cache_clear()
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx: SimpleNamespace(shared_memory_per_block=65536),
        )
        assert _smem.get_device_max_smem_bytes(0) == 65536

        _smem.get_device_max_smem_bytes.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace())
        assert _smem.get_device_max_smem_bytes(0) == 48 * 1024
    finally:
        _smem.get_device_max_smem_bytes.cache_clear()


def test_check_smem_budget_boundary(monkeypatch):
    _patch_99kb_smem(monkeypatch)
    dev = torch.device("cuda", 0)
    assert _smem.check_smem_budget(_SM120_OPTIN_SMEM, dev, "op") is None
    reason = _smem.check_smem_budget(_SM120_OPTIN_SMEM + 1, dev, "op")
    assert reason is not None
    assert f"exceeding device limit {_SM120_OPTIN_SMEM} B" in reason


def test_check_cutedsl_smem_mixed_dtype_gemma_and_enforce(monkeypatch):
    """Verify rms_norm vs fused_add_rms_norm Gemma dtype behavior and launcher enforcement."""
    # Use meta tensors (0 GPU memory) with a mocked CUDA device query.
    monkeypatch.setattr(_smem, "device_max_smem_bytes", lambda _dev: _SM120_OPTIN_SMEM)

    x_bf16 = torch.empty(2, 8192, dtype=torch.bfloat16, device="meta", requires_grad=True)
    r_bf16 = torch.empty(2, 8192, dtype=torch.bfloat16, device="meta", requires_grad=True)
    w_fp32 = torch.empty(8192, dtype=torch.float32, device="meta", requires_grad=True)

    # rms_norm keeps promoted fp32 x_flat for backward (131136 B > 101376 B) -> must fall back.
    rms_reason = _smem.check_rms_norm_bwd_smem(x_bf16, w_fp32, "gemma")
    assert rms_reason is not None
    assert "131136 B" in rms_reason

    # fused_add_rms_norm casts saved S back to X.dtype (bf16 -> 65600 B <= 101376 B) -> stays native.
    assert _smem.check_fused_add_rms_norm_bwd_smem(x_bf16, r_bf16, w_fp32, "gemma") is None

    # enforce_norm_bwd_smem uses finalized runtime dtypes and raises RuntimeError on overflow.
    x_fp32 = torch.empty(2, 8192, dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError, match="131136 B"):
        _smem.enforce_norm_bwd_smem("rms_norm", x_fp32, w_fp32)
    _smem.enforce_norm_bwd_smem("rms_norm", x_bf16, w_fp32)


@pytest.mark.parametrize("width", [8192, 16384])
def test_rms_norm_smem_fallback_matches_triton(monkeypatch, width):
    _requires_cutedsl("rms_norm")
    _patch_99kb_smem(monkeypatch)

    x = torch.randn(2, width, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(width, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    actual, fell_back = _dispatch_cutedsl_detecting_fallback(
        "rms_norm", x, w, 1e-6, fallback_reason="exceeding device limit"
    )
    assert fell_back
    expected = dispatch("rms_norm", x_ref, w_ref, 1e-6, impl="nvidia-triton")
    torch.testing.assert_close(actual, expected)

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out.clone())
    expected.backward(grad_out.clone())
    _assert_gradient_pairs((x, x_ref), (w, w_ref))


def test_rms_norm_no_grad_keeps_native_cutedsl_under_99kb(monkeypatch):
    _requires_cutedsl("rms_norm")
    _patch_99kb_smem(monkeypatch)

    with torch.no_grad():
        x = torch.randn(2, 8192, device="cuda", dtype=torch.float32)
        w = torch.randn(8192, device="cuda", dtype=torch.float32)
        actual, fell_back = _dispatch_cutedsl_detecting_fallback("rms_norm", x, w, 1e-6)
        assert not fell_back
        expected = dispatch("rms_norm", x, w, 1e-6, impl="nvidia-triton")
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_layer_norm_smem_fallback_matches_triton(monkeypatch):
    _requires_cutedsl("layer_norm")
    _patch_99kb_smem(monkeypatch)

    width = 8192
    x = torch.randn(2, width, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(width, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(width, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)

    actual, fell_back = _dispatch_cutedsl_detecting_fallback(
        "layer_norm", x, w, b, 1e-6, fallback_reason="exceeding device limit"
    )
    assert fell_back
    expected = dispatch("layer_norm", x_ref, w_ref, b_ref, 1e-6, impl="nvidia-triton")
    torch.testing.assert_close(actual, expected)

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out.clone())
    expected.backward(grad_out.clone())
    _assert_gradient_pairs((x, x_ref), (w, w_ref), (b, b_ref))


def test_fused_add_rms_norm_smem_fallback_matches_triton(monkeypatch):
    _requires_cutedsl("fused_add_rms_norm")
    _patch_99kb_smem(monkeypatch)

    width = 8192
    x = torch.randn(2, width, device="cuda", dtype=torch.float32, requires_grad=True)
    r = torch.randn(2, width, device="cuda", dtype=torch.float32, requires_grad=True)
    w = torch.randn(width, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    r_ref = r.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    (y, s), fell_back = _dispatch_cutedsl_detecting_fallback(
        "fused_add_rms_norm", x, r, w, 1e-6, fallback_reason="exceeding device limit"
    )
    assert fell_back
    y_ref, s_ref = dispatch("fused_add_rms_norm", x_ref, r_ref, w_ref, 1e-6, impl="nvidia-triton")
    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(s, s_ref)

    gy = torch.randn_like(y)
    gs = torch.randn_like(s)
    torch.autograd.backward((y, s), (gy.clone(), gs.clone()))
    torch.autograd.backward((y_ref, s_ref), (gy.clone(), gs.clone()))
    _assert_gradient_pairs((x, x_ref), (r, r_ref), (w, w_ref))


@pytest.mark.parametrize(
    ("dtype", "vocab"),
    [
        (torch.bfloat16, 32768),
        (torch.float32, 16384),
    ],
)
def test_kl_div_smem_fallback_matches_triton(monkeypatch, dtype, vocab):
    _requires_cutedsl("kl_div")
    _patch_99kb_smem(monkeypatch)

    y_pred = torch.log_softmax(torch.randn(2, vocab, device="cuda", dtype=dtype), dim=-1).requires_grad_(True)
    y_true = torch.log_softmax(torch.randn(2, vocab, device="cuda", dtype=dtype), dim=-1)
    y_pred_ref = y_pred.detach().clone().requires_grad_(True)

    actual, fell_back = _dispatch_cutedsl_detecting_fallback(
        "kl_div", y_pred, y_true, log_target=True, fallback_reason="exceeding device limit"
    )
    assert fell_back
    expected = dispatch("kl_div", y_pred_ref, y_true, log_target=True, impl="nvidia-triton")
    torch.testing.assert_close(actual, expected)

    actual.backward()
    expected.backward()
    _assert_gradient_pairs((y_pred, y_pred_ref))


@pytest.mark.parametrize("width", [16384, 32768])
def test_softmax_smem_fallback_matches_triton(monkeypatch, width):
    _requires_cutedsl("softmax")
    _patch_99kb_smem(monkeypatch)

    x = torch.randn(2, width, device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    actual, fell_back = _dispatch_cutedsl_detecting_fallback("softmax", x, fallback_reason="exceeding device limit")
    assert fell_back
    expected = dispatch("softmax", x_ref, impl="nvidia-triton")
    torch.testing.assert_close(actual, expected)

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out.clone())
    expected.backward(grad_out.clone())
    _assert_gradient_pairs((x, x_ref))
