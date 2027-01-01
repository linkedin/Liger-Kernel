import inspect

import pytest
import torch

from liger_kernel.chunked_loss import LigerFusedLinearCosineSimilarityLoss
from liger_kernel.chunked_loss import LigerFusedLinearCPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearDPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearJSDLoss
from liger_kernel.chunked_loss import LigerFusedLinearKTOLoss
from liger_kernel.chunked_loss import LigerFusedLinearORPOLoss
from liger_kernel.chunked_loss import LigerFusedLinearSimPOLoss
from liger_kernel.chunked_loss.cosine_similarity_loss import LigerFusedLinearCosineSimilarityFunction
from liger_kernel.chunked_loss.cpo_loss import LigerFusedLinearCPOFunction
from liger_kernel.chunked_loss.dpo_loss import LigerFusedLinearDPOFunction
from liger_kernel.chunked_loss.grpo_loss import LigerFusedLinearGRPOFunction
from liger_kernel.chunked_loss.jsd_loss import LigerFusedLinearJSDFunction
from liger_kernel.chunked_loss.kto_loss import LigerFusedLinearKTOFunction
from liger_kernel.chunked_loss.orpo_loss import LigerFusedLinearORPOFunction
from liger_kernel.chunked_loss.simpo_loss import LigerFusedLinearSimPOFunction
from liger_kernel.utils import infer_device

device = infer_device()

_CHUNKED_AUTOGRAD_FNS = [
    LigerFusedLinearDPOFunction,
    LigerFusedLinearCPOFunction,
    LigerFusedLinearSimPOFunction,
    LigerFusedLinearORPOFunction,
    LigerFusedLinearKTOFunction,
    LigerFusedLinearGRPOFunction,
    LigerFusedLinearCosineSimilarityFunction,
    LigerFusedLinearJSDFunction,
]


@pytest.mark.parametrize("fn_cls", _CHUNKED_AUTOGRAD_FNS)
def test_chunked_loss_forward_is_staticmethod(fn_cls):
    """PyTorch autograd.Function.forward must be a @staticmethod for torch.compile compatibility."""
    raw = inspect.getattr_static(fn_cls, "forward")
    assert isinstance(raw, staticmethod), f"{fn_cls.__name__}.forward must be @staticmethod, got {type(raw).__name__}"


@pytest.mark.parametrize(
    "loss_name",
    ["dpo", "cpo", "simpo", "orpo", "kto", "grpo", "cosine", "jsd"],
)
@pytest.mark.parametrize("inner_compiled", [False, True])
def test_chunked_loss_outer_torch_compile_matches_eager(loss_name, inner_compiled):
    torch.manual_seed(0)
    B, T, H, V = 4, 8, 16, 32
    w0 = torch.randn(V, H, device=device) * 0.02
    x0 = torch.randn(B, T, H, device=device) * 0.1
    tgt0 = torch.randint(0, V, (B, T), device=device)
    ref_x0 = torch.randn(B, T, H, device=device) * 0.1
    ref_w0 = torch.randn(V, H, device=device) * 0.02
    pref0 = torch.tensor([True, False, True, False], device=device)
    mask0 = torch.ones(B, T, dtype=torch.bool, device=device)
    adv0 = torch.randn(B, device=device)

    def make_fn(tgt, ref_x, ref_w, pref, mask, adv):
        if loss_name == "dpo":
            mod = LigerFusedLinearDPOLoss(compiled=inner_compiled)
            return lambda a, b: mod(b, a, tgt, ref_input=ref_x, ref_weight=ref_w)[0]
        if loss_name == "cpo":
            mod = LigerFusedLinearCPOLoss(compiled=inner_compiled)
            return lambda a, b: mod(b, a, tgt)[0]
        if loss_name == "simpo":
            mod = LigerFusedLinearSimPOLoss(compiled=inner_compiled)
            return lambda a, b: mod(b, a, tgt)[0]
        if loss_name == "orpo":
            mod = LigerFusedLinearORPOLoss(compiled=inner_compiled)
            return lambda a, b: mod(b, a, tgt)[0]
        if loss_name == "kto":
            mod = LigerFusedLinearKTOLoss(compiled=inner_compiled)
            return lambda a, b: mod(a, b, tgt, preference_labels=pref, ref_input=ref_x, ref_weight=ref_w)[0]
        if loss_name == "grpo":
            mod = LigerFusedLinearGRPOLoss(compiled=inner_compiled, use_ref_model=False)
            return lambda a, b: mod(a, b, tgt, mask, adv)[0]
        if loss_name == "cosine":
            mod = LigerFusedLinearCosineSimilarityLoss(compiled=inner_compiled)
            return lambda a, b: mod(a.reshape(-1, H), b, ref_x.reshape(-1, H), ref_w, tgt.reshape(-1))
        if loss_name == "jsd":
            mod = LigerFusedLinearJSDLoss(compiled=inner_compiled)
            return lambda a, b: mod(a.reshape(-1, H), b, ref_x.reshape(-1, H), ref_w, tgt.reshape(-1))
        raise ValueError(loss_name)

    fn_eager = make_fn(tgt0.clone(), ref_x0.clone(), ref_w0.clone(), pref0.clone(), mask0.clone(), adv0.clone())
    fn_compiled = make_fn(tgt0.clone(), ref_x0.clone(), ref_w0.clone(), pref0.clone(), mask0.clone(), adv0.clone())

    xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    loss_e = fn_eager(xe, we)
    loss_e.backward()

    torch._dynamo.reset()
    xc, wc = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    loss_c = torch.compile(fn_compiled)(xc, wc)
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e, atol=1e-8, rtol=1e-4)
    torch.testing.assert_close(xc.grad, xe.grad, atol=1e-8, rtol=1e-4)
    torch.testing.assert_close(wc.grad, we.grad, atol=1e-8, rtol=1e-4)
