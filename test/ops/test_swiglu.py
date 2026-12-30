"""Cross-backend correctness tests for ``swiglu``.

Each backend registered for ``swiglu`` is exercised with the same shapes and
dtypes and compared (forward + backward) against a PyTorch reference. Tolerances
come from each ``OpImpl``'s registered ``tolerances`` table.

Mirrors ``test/ops/test_softmax.py`` in structure: collects cleanly on a
CPU-only box (the conftest ``autouse`` fixture skips when CUDA is unavailable).
"""

from __future__ import annotations

import pytest
import torch

import liger_kernel

# Importing functional registers the discovery map so available_backends works.
import liger_kernel.functional  # noqa: F401
import liger_kernel.ops.swiglu as swiglu_ops

from liger_kernel.backends.dispatch import available_backends
from liger_kernel.backends.dispatch import dispatch
from liger_kernel.backends.registry import get_registered
from liger_kernel.ops import swiglu_backward
from liger_kernel.ops import swiglu_forward

from .conftest import get_available_backends_for_op

SWIGLU_TEST_SHAPES = [
    (32, 256),
    (128, 1024),
    (4096, 4096),
    (8192, 768),
    (256, 14336),
    (1024, 8192),
]
SWIGLU_TEST_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

_REGISTERED_BACKENDS = get_available_backends_for_op("swiglu")

_DEFAULT_TOLS = {
    torch.float16: {"atol_fwd": 1e-2, "rtol_fwd": 1e-2, "atol_bwd": 5e-2, "rtol_bwd": 5e-2},
    torch.bfloat16: {"atol_fwd": 2e-2, "rtol_fwd": 2e-2, "atol_bwd": 1e-1, "rtol_bwd": 5e-2},
    torch.float32: {"atol_fwd": 1e-5, "rtol_fwd": 1e-5, "atol_bwd": 1e-4, "rtol_bwd": 1e-4},
}


def _tolerances_for(backend: str, dtype: torch.dtype) -> dict:
    impl = get_registered("swiglu", backend)
    tols = dict((impl.tolerances if impl is not None else {}).get(dtype, {}))
    for k, v in _DEFAULT_TOLS.get(dtype, {}).items():
        tols.setdefault(k, v)
    return tols


def _swiglu_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PyTorch reference: silu(a) * b."""
    return (torch.nn.functional.silu(a.float()) * b.float()).to(a.dtype)


@pytest.mark.parametrize("backend", _REGISTERED_BACKENDS or ["__none__"])
@pytest.mark.parametrize("shape", SWIGLU_TEST_SHAPES)
@pytest.mark.parametrize("dtype", SWIGLU_TEST_DTYPES)
def test_swiglu_correctness(backend, shape, dtype):
    """Forward + backward parity against the PyTorch SwiGLU reference."""
    if backend == "__none__":
        pytest.skip("No swiglu backends registered in this environment")

    M, N = shape
    device = "cuda"
    g = torch.Generator(device="cpu").manual_seed(0)
    a_cpu = torch.randn(M, N, dtype=torch.float32, generator=g)
    b_cpu = torch.randn(M, N, dtype=torch.float32, generator=g)
    a = a_cpu.to(device=device, dtype=dtype).detach().requires_grad_(True)
    b = b_cpu.to(device=device, dtype=dtype).detach().requires_grad_(True)
    a_ref = a_cpu.to(device=device, dtype=dtype).detach().requires_grad_(True)
    b_ref = b_cpu.to(device=device, dtype=dtype).detach().requires_grad_(True)

    tols = _tolerances_for(backend, dtype)

    # Forward.
    y = dispatch("swiglu", a, b, backend=backend)
    y_ref = _swiglu_ref(a_ref, b_ref)

    torch.testing.assert_close(
        y.to(torch.float32),
        y_ref.to(torch.float32),
        atol=tols["atol_fwd"],
        rtol=tols["rtol_fwd"],
        msg=lambda m: f"[swiglu/{backend} shape={shape} dtype={dtype}] forward: {m}",
    )

    # Backward — deterministic upstream gradient.
    g2 = torch.Generator(device="cpu").manual_seed(1)
    dy = torch.randn(M, N, dtype=torch.float32, generator=g2).to(device=device, dtype=dtype)
    y.backward(dy)
    y_ref.backward(dy.clone())

    torch.testing.assert_close(
        a.grad.to(torch.float32),
        a_ref.grad.to(torch.float32),
        atol=tols["atol_bwd"],
        rtol=tols["rtol_bwd"],
        msg=lambda m: f"[swiglu/{backend} shape={shape} dtype={dtype}] da: {m}",
    )
    torch.testing.assert_close(
        b.grad.to(torch.float32),
        b_ref.grad.to(torch.float32),
        atol=tols["atol_bwd"],
        rtol=tols["rtol_bwd"],
        msg=lambda m: f"[swiglu/{backend} shape={shape} dtype={dtype}] db: {m}",
    )


@pytest.mark.parametrize("backend", _REGISTERED_BACKENDS or ["__none__"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_swiglu_gate_and_down_multipliers(backend, dtype):
    if backend == "__none__":
        pytest.skip("No swiglu backends registered in this environment")

    gate_multiplier = 1.75
    down_multiplier = 0.625
    a = torch.randn(32, 256, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    tols = _tolerances_for(backend, dtype)

    actual = dispatch(
        "swiglu",
        a,
        b,
        gate_multiplier,
        down_multiplier,
        backend=backend,
    )
    expected = (torch.nn.functional.silu(a_ref.float() * gate_multiplier) * b_ref.float() * down_multiplier).to(dtype)
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=tols["atol_fwd"],
        rtol=tols["rtol_fwd"],
    )

    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(
        a.grad.float(),
        a_ref.grad.float(),
        atol=tols["atol_bwd"],
        rtol=tols["rtol_bwd"],
    )
    torch.testing.assert_close(
        b.grad.float(),
        b_ref.grad.float(),
        atol=tols["atol_bwd"],
        rtol=tols["rtol_bwd"],
    )


def test_swiglu_available_backends_includes_triton():
    """Sanity: the Triton implementation should always be available."""
    impls = available_backends("swiglu")
    assert any(b in ("triton", "nvidia-triton") for b in impls), f"expected 'triton' / 'nvidia-triton' in {impls}"


@pytest.mark.parametrize("backend", _REGISTERED_BACKENDS or ["__none__"])
def test_swiglu_global_set_backend(backend):
    """``liger_kernel.set_backend(name)`` pins dispatch to ``name``."""
    if backend == "__none__":
        pytest.skip("No swiglu backends registered")

    M, N = 32, 256
    a = torch.randn(M, N, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(M, N, device="cuda", dtype=torch.float32, requires_grad=True)

    try:
        liger_kernel.set_backend(backend)
        y_pinned = dispatch("swiglu", a, b)
    finally:
        liger_kernel.set_backend(None)

    y_explicit = dispatch("swiglu", a, b, backend=backend)
    torch.testing.assert_close(y_pinned, y_explicit, atol=0, rtol=0)


@pytest.fixture(params=[False, True], ids=["flat", "tiled"])
def swiglu_triton_path(request, monkeypatch):
    monkeypatch.setattr(swiglu_ops, "_should_tile", lambda _: request.param)


@pytest.mark.parametrize("copy_up", [False, True], ids=["chunked", "mixed_strides"])
def test_swiglu_triton_forward_with_row_strides(swiglu_triton_path, copy_up):
    # A partial second column tile also exercises the tiled SwiGLU mask.
    gate_up = torch.randn(4, 2 * 1031, device="cuda")
    a, b = gate_up.chunk(2, dim=-1)
    if copy_up:
        b = b.contiguous()

    saved_a, saved_b, output = swiglu_forward(a, b)

    torch.testing.assert_close(output, _swiglu_ref(a, b))
    assert saved_a.data_ptr() == a.data_ptr()
    assert saved_b.data_ptr() == b.data_ptr()


@pytest.mark.parametrize("grad_padding", [0, 7], ids=["dense_grad", "padded_grad_3d"])
def test_swiglu_triton_backward_with_row_strides(swiglu_triton_path, grad_padding):
    n_rows, n_cols = 4, 1031
    a_storage = torch.randn(n_rows, 2 * n_cols, device="cuda")
    b_storage = torch.randn(n_rows, 3 * n_cols, device="cuda")
    a, a_padding = a_storage.split(n_cols, dim=-1)
    b_padding, b = b_storage.split([2 * n_cols, n_cols], dim=-1)
    dc = torch.randn(n_rows, n_cols + grad_padding, device="cuda")[:, :n_cols]
    if grad_padding:
        a = a.view(2, 2, n_cols)
        b = b.view_as(a)
        dc = dc.view_as(a)
    a_padding_before = a_padding.clone()
    b_padding_before = b_padding.clone()
    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    da_ref, db_ref = torch.autograd.grad(_swiglu_ref(a_ref, b_ref), (a_ref, b_ref), dc)

    da, db = swiglu_backward(a, b, dc)

    torch.testing.assert_close(a_padding, a_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(b_padding, b_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(da, da_ref)
    torch.testing.assert_close(db, db_ref)
    assert da.data_ptr() == a.data_ptr()
    assert db.data_ptr() == b.data_ptr()


def test_swiglu_triton_rejects_noncontiguous_columns(swiglu_triton_path):
    dense = torch.randn(4, 8, device="cuda")
    strided = torch.randn(4, 16, device="cuda")[:, ::2]

    with pytest.raises(ValueError, match="requires contiguous columns"):
        swiglu_forward(strided, dense)
    with pytest.raises(ValueError, match="requires contiguous columns"):
        swiglu_backward(dense, torch.empty_like(dense), strided)


def test_swiglu_triton_backward_rejects_overlapping_rows(swiglu_triton_path):
    dense = torch.randn(4, 8, device="cuda")
    expanded = dense[:1].expand_as(dense)

    with pytest.raises(ValueError, match="requires non-overlapping rows"):
        swiglu_backward(expanded, torch.empty_like(dense), dense)
