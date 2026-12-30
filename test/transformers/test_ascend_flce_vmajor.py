"""Verification tests for the Ascend V-major 3-GEMM FLCE fast path."""

import math

import pytest
import torch
import torch.nn.functional as F

from liger_kernel.ops.backends._ascend.ops import _flce_vmajor
from liger_kernel.ops.backends._ascend.ops import fused_linear_cross_entropy as ascend_flce
from liger_kernel.utils import infer_device

device = infer_device()


def _ref_fp32(x, w, targets, ls=0.0, zw=0.0, ignore_index=-100, reduction="mean", return_z_loss=False):
    xf = x.float().detach().requires_grad_(True)
    wf = w.float().detach().requires_grad_(True)
    logits = xf @ wf.t()
    lse = torch.logsumexp(logits, dim=-1)
    valid = targets != ignore_index
    vf = valid.float()
    safe_y = torch.where(valid, targets, torch.zeros_like(targets))
    tgt = logits.gather(1, safe_y.unsqueeze(1)).squeeze(1) * vf
    row = lse - (1.0 - ls) * tgt
    if ls != 0.0:
        row = row - ls * logits.mean(dim=-1)
    z_row = zw * lse * lse
    if zw != 0.0:
        row = row + z_row
    denom = vf.sum().clamp_min(1.0) if reduction == "mean" else 1.0
    loss = (row * vf).sum() / denom
    z_loss = ((z_row * vf).sum() / denom) if return_z_loss else None
    loss.backward()
    return loss.detach(), z_loss.detach() if z_loss is not None else None, xf.grad.detach(), wf.grad.detach()


def _rel_cos(a, b):
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    nb = float(bf.norm().item())
    if nb == 0.0 and float(af.norm().item()) == 0.0:
        return 0.0, 1.0
    rel = float((af - bf).norm().item()) / max(nb, 1e-30)
    cos = float(F.cosine_similarity(af, bf, dim=0).item())
    return rel, cos


@pytest.mark.skipif(device != "npu", reason="Ascend NPU only")
@pytest.mark.parametrize(
    "shape,ls,zw,ign,reduction,return_z,scale,all_ignore,seed",
    [
        ((257, 1024, 32003), 0.0, 0.0, -100, "mean", False, 1.0, False, 1),
        ((257, 1024, 32003), 0.1, 1e-4, -100, "mean", True, 1.0, False, 2),
        ((513, 512, 8192), 0.1, 1e-4, -100, "sum", True, 1.0, False, 3),
        ((257, 512, 16384), 0.0, 1e-4, 42, "mean", True, 1.0, False, 4),
        ((129, 512, 16384), 0.1, 1e-4, -100, "mean", True, 1.0, True, 5),
        ((257, 1024, 32003), 0.0, 0.0, -100, "mean", False, 200.0, False, 6),
        ((257, 1024, 32003), 0.1, 1e-4, -100, "mean", True, 200.0, False, 7),
        ((257, 1024, 32003), 0.0, 0.0, -100, "mean", False, 1e-3, False, 8),
    ],
)
def test_vmajor_parity_and_boundaries(monkeypatch, shape, ls, zw, ign, reduction, return_z, scale, all_ignore, seed):
    monkeypatch.setenv("LIGER_ASCEND_FLCE_VMAJOR", "1")
    BT, H, V = shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(BT, H, generator=g) * scale).to(torch.bfloat16).to(device)
    w = (torch.randn(V, H, generator=g) / math.sqrt(H)).to(torch.bfloat16).to(device)
    t = torch.randint(0, V, (BT,), generator=g, dtype=torch.int64)
    if all_ignore:
        t.fill_(ign)
    else:
        t[torch.rand(BT, generator=g) < 0.15] = ign
    t = t.to(device)

    l_ref, z_ref, dx_ref, dw_ref = _ref_fp32(
        x, w, t, ls=ls, zw=zw, ignore_index=ign, reduction=reduction, return_z_loss=return_z
    )
    xr = x.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    loss, z_loss, _, _ = ascend_flce.LigerFusedLinearCrossEntropyFunction.apply(
        xr, wr, t, None, None, ign, zw, ls, reduction, None, return_z, None, False, False, False
    )
    loss.backward()

    assert math.isfinite(float(loss.item()))
    assert torch.isfinite(xr.grad).all() and torch.isfinite(wr.grad).all()
    if all_ignore:
        assert float(loss.item()) == 0.0
        assert float(xr.grad.abs().max()) == 0.0
        assert float(wr.grad.abs().max()) == 0.0
        if return_z:
            assert float(z_loss.item()) == 0.0
        return

    l_rel = abs(float(loss.item()) - float(l_ref.item())) / max(abs(float(l_ref.item())), 1e-12)
    assert l_rel <= 1e-3, f"loss_rel={l_rel}"
    if return_z:
        z_rel = abs(float(z_loss.item()) - float(z_ref.item())) / max(abs(float(z_ref.item())), 1e-12)
        assert z_rel <= 1e-3, f"z_rel={z_rel}"
    dx_r, dx_c = _rel_cos(xr.grad, dx_ref)
    dw_r, dw_c = _rel_cos(wr.grad, dw_ref)
    assert dx_r <= 2e-2 and dx_c >= 0.9998, f"dx rel={dx_r} cos={dx_c}"
    assert dw_r <= 2e-2 and dw_c >= 0.9998, f"dw rel={dw_r} cos={dw_c}"


@pytest.mark.skipif(device != "npu", reason="Ascend NPU only")
@pytest.mark.parametrize("x_req,w_req", [(True, True), (True, False), (False, True), (False, False)])
def test_vmajor_requires_grad_modes(monkeypatch, x_req, w_req):
    monkeypatch.setenv("LIGER_ASCEND_FLCE_VMAJOR", "1")
    BT, H, V = 257, 512, 16384
    g = torch.Generator(device="cpu").manual_seed(9)
    x = torch.randn(BT, H, generator=g).to(torch.bfloat16).to(device)
    w = (torch.randn(V, H, generator=g) / math.sqrt(H)).to(torch.bfloat16).to(device)
    t = torch.randint(0, V, (BT,), generator=g, dtype=torch.int64).to(device)
    l_ref, _, dx_ref, dw_ref = _ref_fp32(x, w, t, ls=0.1, zw=1e-4)

    xr = x.detach().clone().requires_grad_(x_req)
    wr = w.detach().clone().requires_grad_(w_req)
    loss, _, _, _ = ascend_flce.LigerFusedLinearCrossEntropyFunction.apply(
        xr, wr, t, None, None, -100, 1e-4, 0.1, "mean", None, False, None, False, False, False
    )
    assert abs(float(loss.item()) - float(l_ref.item())) / float(l_ref.item()) <= 1e-3
    if x_req or w_req:
        loss.backward()
    if x_req:
        dx_r, dx_c = _rel_cos(xr.grad, dx_ref)
        assert dx_r <= 2e-2 and dx_c >= 0.9998
    else:
        assert xr.grad is None
    if w_req:
        dw_r, dw_c = _rel_cos(wr.grad, dw_ref)
        assert dw_r <= 2e-2 and dw_c >= 0.9998
    else:
        assert wr.grad is None


@pytest.mark.skipif(device != "npu", reason="Ascend NPU only")
def test_vmajor_non_unit_grad_output(monkeypatch):
    monkeypatch.setenv("LIGER_ASCEND_FLCE_VMAJOR", "1")
    BT, H, V = 256, 512, 16384
    g = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn(BT, H, generator=g).to(torch.bfloat16).to(device)
    w = (torch.randn(V, H, generator=g) / math.sqrt(H)).to(torch.bfloat16).to(device)
    t = torch.randint(0, V, (BT,), generator=g, dtype=torch.int64).to(device)
    _, _, dx_ref, dw_ref = _ref_fp32(x, w, t)

    xr = x.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    loss, _, _, _ = ascend_flce.LigerFusedLinearCrossEntropyFunction.apply(
        xr, wr, t, None, None, -100, 0.0, 0.0, "mean", None, False, None, False, False, False
    )
    scale = 2.5
    loss.backward(torch.tensor(scale, dtype=loss.dtype, device=device))
    dx_r, dx_c = _rel_cos(xr.grad, dx_ref * scale)
    dw_r, dw_c = _rel_cos(wr.grad, dw_ref * scale)
    assert dx_r <= 2e-2 and dx_c >= 0.9998
    assert dw_r <= 2e-2 and dw_c >= 0.9998


def test_dynamic_chunk_size_selection():
    c_qwen, p_qwen = _flce_vmajor._select_chunk_and_split_k(16384, 152064)
    assert c_qwen == 8192 and p_qwen == 3
    c_gemma, p_gemma = _flce_vmajor._select_chunk_and_split_k(16384, 256000)
    assert c_gemma < 8192 and (c_gemma * 256000 * 2) <= 2_600_000_000 and p_gemma == 3
