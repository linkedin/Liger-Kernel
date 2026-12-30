"""Regression test for Ascend FLCE multi-chunk backward with accum_dtype.

On Ascend, ``fused_linear_cross_entropy_backward`` previously indented its
``return`` statement inside ``if grad_accum_dtype is None:``, causing backward
to return ``None`` (raising TypeError in autograd) whenever ``num_chunks > 1``
and ``accum_dtype`` was explicitly set (e.g., ``torch.float32``).
"""

import pytest
import torch
import torch.nn.functional as F

from liger_kernel.ops.backends._ascend.ops import fused_linear_cross_entropy as ascend_flce
from liger_kernel.utils import infer_device

device = infer_device()


@pytest.mark.skipif(device != "npu", reason="Ascend NPU only")
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("accum_dtype", [torch.float32])
def test_ascend_flce_multichunk_accum_dtype(monkeypatch, bias, accum_dtype):
    # Force has_saved_logits=False so backward chunks at 4096 rows (BT=4100 -> 2 chunks).
    monkeypatch.setattr(ascend_flce, "_get_logits_save_limit_bytes", lambda _device: 0)

    BT, H, V = 4100, 64, 128
    g = torch.Generator(device="cpu").manual_seed(0)
    x_cpu = torch.randn(BT, H, generator=g, dtype=torch.float32).to(torch.bfloat16)
    w_cpu = (torch.randn(V, H, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    b_cpu = (torch.randn(V, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16) if bias else None
    t_cpu = torch.randint(0, V, (BT,), generator=g, dtype=torch.int64)
    t_cpu[::10] = -100

    x_ref = x_cpu.to(device).float().requires_grad_(True)
    w_ref = w_cpu.to(device).float().requires_grad_(True)
    b_ref = b_cpu.to(device).float().requires_grad_(True) if bias else None
    t_dev = t_cpu.to(device)
    logits_ref = x_ref @ w_ref.t() + (b_ref if bias else 0.0)
    loss_ref = F.cross_entropy(logits_ref, t_dev, ignore_index=-100, reduction="mean")
    loss_ref.backward()

    x = x_cpu.to(device).requires_grad_(True)
    w = w_cpu.to(device).requires_grad_(True)
    b = b_cpu.to(device).requires_grad_(True) if bias else None
    loss, _, _, _ = ascend_flce.LigerFusedLinearCrossEntropyFunction.apply(
        x, w, t_dev, b, None, -100, 0.0, 0.0, "mean", None, False, accum_dtype, False, False, False
    )
    loss.backward()

    assert x.grad is not None and x.grad.dtype == x.dtype
    assert w.grad is not None and w.grad.dtype == w.dtype
    torch.testing.assert_close(loss.float(), loss_ref.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w.grad.float(), w_ref.grad.float(), atol=2e-2, rtol=2e-2)
    if bias:
        assert b.grad is not None and b.grad.dtype == b.dtype
        torch.testing.assert_close(b.grad.float(), b_ref.grad.float(), atol=2e-2, rtol=2e-2)
