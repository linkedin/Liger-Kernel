"""Cross-backend correctness tests for ``geglu``.

Each backend registered for ``geglu`` is exercised with the same shapes and
dtypes and compared (forward + backward) against a PyTorch reference. Tolerances
come from each ``OpImpl``'s registered ``tolerances`` table.

Mirrors ``test/ops/test_swiglu.py`` in structure: collects cleanly on a
CPU-only box (the conftest ``autouse`` fixture skips when CUDA is unavailable).
"""

from __future__ import annotations

import pytest
import torch

import liger_kernel

# Importing functional registers the discovery map so available_backends works.
import liger_kernel.functional  # noqa: F401

from liger_kernel.backends.dispatch import available_backends
from liger_kernel.backends.dispatch import dispatch
from liger_kernel.backends.registry import get_registered
from liger_kernel.ops import geglu_backward
from liger_kernel.ops import geglu_forward

from .conftest import get_available_backends_for_op

GEGLU_TEST_SHAPES = [
    (32, 256),
    (128, 1024),
    (4096, 4096),
    (8192, 768),
    (256, 14336),
    (1024, 8192),
]
GEGLU_TEST_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

_REGISTERED_BACKENDS = get_available_backends_for_op("geglu")

_DEFAULT_TOLS = {
    torch.float16: {"atol_fwd": 1e-2, "rtol_fwd": 1e-2, "atol_bwd": 5e-2, "rtol_bwd": 5e-2},
    torch.bfloat16: {"atol_fwd": 2e-2, "rtol_fwd": 2e-2, "atol_bwd": 1e-1, "rtol_bwd": 5e-2},
    torch.float32: {"atol_fwd": 1e-5, "rtol_fwd": 1e-5, "atol_bwd": 1e-4, "rtol_bwd": 1e-4},
}


def _tolerances_for(backend: str, dtype: torch.dtype) -> dict:
    impl = get_registered("geglu", backend)
    tols = dict((impl.tolerances if impl is not None else {}).get(dtype, {}))
    for k, v in _DEFAULT_TOLS.get(dtype, {}).items():
        tols.setdefault(k, v)
    return tols


def _geglu_ref(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PyTorch reference: gelu_tanh(a) * b."""
    return (torch.nn.functional.gelu(a.float(), approximate="tanh") * b.float()).to(a.dtype)


@pytest.mark.parametrize("backend", _REGISTERED_BACKENDS or ["__none__"])
@pytest.mark.parametrize("shape", GEGLU_TEST_SHAPES)
@pytest.mark.parametrize("dtype", GEGLU_TEST_DTYPES)
def test_geglu_correctness(backend, shape, dtype):
    """Forward + backward parity against the PyTorch GeGLU reference."""
    if backend == "__none__":
        pytest.skip("No geglu backends registered in this environment")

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
    y = dispatch("geglu", a, b, backend=backend)
    y_ref = _geglu_ref(a_ref, b_ref)

    torch.testing.assert_close(
        y.to(torch.float32),
        y_ref.to(torch.float32),
        atol=tols["atol_fwd"],
        rtol=tols["rtol_fwd"],
        msg=lambda m: f"[geglu/{backend} shape={shape} dtype={dtype}] forward: {m}",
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
        msg=lambda m: f"[geglu/{backend} shape={shape} dtype={dtype}] da: {m}",
    )
    torch.testing.assert_close(
        b.grad.to(torch.float32),
        b_ref.grad.to(torch.float32),
        atol=tols["atol_bwd"],
        rtol=tols["rtol_bwd"],
        msg=lambda m: f"[geglu/{backend} shape={shape} dtype={dtype}] db: {m}",
    )


def test_geglu_available_backends_includes_triton():
    """Sanity: the Triton implementation should always be available."""
    impls = available_backends("geglu")
    assert any(b in ("triton", "nvidia-triton") for b in impls), f"expected 'triton' / 'nvidia-triton' in {impls}"


@pytest.mark.parametrize("copy_up", [False, True], ids=["chunked", "mixed_strides"])
def test_geglu_triton_forward_with_row_strides(copy_up):
    gate_up = torch.randn(4, 2 * 1031, device="cuda")
    a, b = gate_up.chunk(2, dim=-1)
    if copy_up:
        b = b.contiguous()

    saved_a, saved_b, output = geglu_forward(a, b)

    torch.testing.assert_close(output, _geglu_ref(a, b))
    assert saved_a.data_ptr() == a.data_ptr()
    assert saved_b.data_ptr() == b.data_ptr()


@pytest.mark.parametrize("grad_padding", [0, 7], ids=["dense_grad", "padded_grad_3d"])
def test_geglu_triton_backward_with_row_strides(grad_padding):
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
    da_ref, db_ref = torch.autograd.grad(_geglu_ref(a_ref, b_ref), (a_ref, b_ref), dc)

    da, db = geglu_backward(a, b, dc)

    torch.testing.assert_close(a_padding, a_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(b_padding, b_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(da, da_ref)
    torch.testing.assert_close(db, db_ref)
    assert da.data_ptr() == a.data_ptr()
    assert db.data_ptr() == b.data_ptr()


def test_geglu_triton_rejects_noncontiguous_columns():
    dense = torch.randn(4, 8, device="cuda")
    strided = torch.randn(4, 16, device="cuda")[:, ::2]

    with pytest.raises(ValueError, match="requires contiguous columns"):
        geglu_forward(strided, dense)
    with pytest.raises(ValueError, match="requires contiguous columns"):
        geglu_backward(dense, torch.empty_like(dense), strided)


def test_geglu_triton_backward_rejects_overlapping_rows():
    dense = torch.randn(4, 8, device="cuda")
    expanded = dense[:1].expand_as(dense)

    with pytest.raises(ValueError, match="requires non-overlapping rows"):
        geglu_backward(expanded, torch.empty_like(dense), dense)
