"""fp16 gradients of the chunked fused-linear losses under a GradScaler-sized loss scale (issue #1697).

The chunked losses used to compute their gradients in ``forward`` and multiply by ``grad_output`` only in
``backward``. Under fp16 the unscaled per-chunk gradients underflow before the loss scale is applied. Each
case runs a loss in fp16 (fp16 tensors, and fp32 tensors under fp16 autocast) with the loss multiplied by
the scale, unscales the gradients, and compares them with the same loss run in float64.
"""

import pytest
import torch

from liger_kernel.chunked_loss import LigerFusedLinearCosineSimilarityLoss
from liger_kernel.chunked_loss import LigerFusedLinearDPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss
from liger_kernel.chunked_loss import LigerFusedLinearKTOLoss
from liger_kernel.utils import infer_device
from test.utils import set_seed

device = infer_device()

BT, H, V = 2048, 32, 16384  # flattened tokens, hidden size, vocabulary size
B, T = 8, BT // 16  # preference / GRPO batch and sequence length


def _distillation_inputs():
    return dict(
        x=torch.randn(BT, H),
        w=torch.randn(V, H) * 0.02,
        args=(torch.randn(BT, H), torch.randn(V, H) * 0.02, torch.randint(0, V, (BT,))),
    )


def _call_distillation(loss_cls):
    def call(x, w, teacher_input, teacher_weight, target):
        return loss_cls(compiled=False)(x, w, teacher_input, teacher_weight, target)

    return call


def _dpo_inputs():
    return dict(x=torch.randn(2 * B, T, H), w=torch.randn(V, H) * 0.02, args=(torch.randint(0, V, (2 * B, T)),))


def _call_dpo(x, w, target):
    return LigerFusedLinearDPOLoss(use_ref_model=False, average_log_prob=True, compiled=False)(w, x, target)[0]


def _kto_inputs():
    return dict(
        x=torch.randn(2 * B, T, H),
        w=torch.randn(V, H) * 0.02,
        args=(torch.randint(0, V, (2 * B, T)), torch.tensor([True] * B + [False] * B)),
    )


def _call_kto(x, w, target, labels):
    loss_fn = LigerFusedLinearKTOLoss(use_ref_model=False, average_log_prob=True, compiled=False)
    return loss_fn(x, w, target, preference_labels=labels)[0]


def _grpo_inputs():
    return dict(
        x=torch.randn(B, T, H),
        w=torch.randn(V, H) * 0.02,
        args=(torch.randint(0, V, (B, T)), torch.ones(B, T, dtype=torch.long), torch.randn(B)),
    )


def _call_grpo(x, w, selected_token_ids, attention_mask, advantages):
    return LigerFusedLinearGRPOLoss(use_ref_model=False, compiled=False)(
        x, w, selected_token_ids, attention_mask, advantages
    )[0]


CASES = {
    # Eager fp16 cosine similarity already overflows to NaN at 2**16 here, so GradScaler would have backed off.
    "cosine": (_distillation_inputs, _call_distillation(LigerFusedLinearCosineSimilarityLoss), 2.0**12),
    "jsd": (_distillation_inputs, _call_distillation(LigerFusedLinearJSDLoss), 2.0**16),
    "dpo": (_dpo_inputs, _call_dpo, 2.0**16),
    "kto": (_kto_inputs, _call_kto, 2.0**16),
    "grpo": (_grpo_inputs, _call_grpo, 2.0**16),
}


def _grads(call, inputs, dtype, scale, autocast):
    x = inputs["x"].to(device=device, dtype=dtype).requires_grad_()
    w = inputs["w"].to(device=device, dtype=dtype).requires_grad_()
    args = [a.to(device=device, dtype=dtype) if a.is_floating_point() else a.to(device) for a in inputs["args"]]
    with torch.autocast(device, dtype=torch.float16, enabled=autocast):
        loss = call(x, w, *args)
    (loss * scale).backward()
    return x.grad.double() / scale, w.grad.double() / scale


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("autocast", [False, True], ids=["fp16", "fp16_autocast"])
def test_fp16_grads_survive_loss_scaling(name, autocast):
    set_seed(42)
    make_inputs, call, scale = CASES[name]
    inputs = make_inputs()

    ref_x, ref_w = _grads(call, inputs, torch.float64, scale, autocast=False)
    # fp16 tensors, or fp32 tensors (master weights) under fp16 autocast
    x_grad, w_grad = _grads(call, inputs, torch.float32 if autocast else torch.float16, scale, autocast=autocast)

    for grad, ref in ((x_grad, ref_x), (w_grad, ref_w)):
        assert torch.isfinite(grad).all()
        # Before the fix, up to 88% of the entries were flushed to zero and the relative error reached 0.2.
        assert (grad == 0).double().mean().item() < 1e-3
        assert ((grad - ref).norm() / ref.norm()).item() < 2e-3
