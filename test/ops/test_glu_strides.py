import pytest
import torch
import torch.nn.functional as F

import liger_kernel.ops.swiglu as swiglu_ops

from liger_kernel.ops import geglu_backward
from liger_kernel.ops import geglu_forward
from liger_kernel.ops import swiglu_backward
from liger_kernel.ops import swiglu_forward


@pytest.fixture(params=["swiglu", "swiglu_tiled", "geglu"])
def glu(request, monkeypatch):
    if request.param == "geglu":
        return geglu_forward, geglu_backward, lambda a: F.gelu(a, approximate="tanh")

    monkeypatch.setattr(swiglu_ops, "_should_tile", lambda _: request.param == "swiglu_tiled")
    return swiglu_forward, swiglu_backward, F.silu


@pytest.mark.parametrize("copy_up", [False, True], ids=["chunked", "mixed_strides"])
def test_glu_forward_with_row_strides(glu, copy_up):
    forward, _, activate = glu
    # A partial second column tile also exercises the tiled SwiGLU mask.
    gate_up = torch.randn(4, 2 * 1031, device="cuda")
    a, b = gate_up.chunk(2, dim=-1)
    if copy_up:
        b = b.contiguous()

    saved_a, saved_b, output = forward(a, b)

    torch.testing.assert_close(output, activate(a) * b)
    assert saved_a.data_ptr() == a.data_ptr()
    assert saved_b.data_ptr() == b.data_ptr()


@pytest.mark.parametrize("grad_padding", [0, 7], ids=["dense_grad", "padded_grad_3d"])
def test_glu_backward_with_row_strides(glu, grad_padding):
    _, backward, activate = glu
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
    da_ref, db_ref = torch.autograd.grad(activate(a_ref) * b_ref, (a_ref, b_ref), dc)

    da, db = backward(a, b, dc)

    torch.testing.assert_close(a_padding, a_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(b_padding, b_padding_before, rtol=0, atol=0)
    torch.testing.assert_close(da, da_ref)
    torch.testing.assert_close(db, db_ref)
    assert da.data_ptr() == a.data_ptr()
    assert db.data_ptr() == b.data_ptr()


def test_glu_rejects_noncontiguous_columns(glu):
    forward, backward, _ = glu
    dense = torch.randn(4, 8, device="cuda")
    strided = torch.randn(4, 16, device="cuda")[:, ::2]

    with pytest.raises(ValueError, match="requires contiguous columns"):
        forward(strided, dense)
    with pytest.raises(ValueError, match="requires contiguous columns"):
        backward(dense, torch.empty_like(dense), strided)


def test_glu_backward_rejects_overlapping_rows(glu):
    _, backward, _ = glu
    dense = torch.randn(4, 8, device="cuda")
    expanded = dense[:1].expand_as(dense)

    with pytest.raises(ValueError, match="requires non-overlapping rows"):
        backward(expanded, torch.empty_like(dense), dense)
