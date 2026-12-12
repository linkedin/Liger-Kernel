import importlib.util

import pytest
import torch

from test.utils import COLLAPSE_DTYPES
from test.utils import assert_grpo_dominant_target
from test.utils import assert_grpo_k3_near_reference


def _has_cuda_tile():
    try:
        return importlib.util.find_spec("cuda.tile") is not None
    except ModuleNotFoundError:
        return False


_CUDA_TILE_AVAILABLE = _has_cuda_tile()
if _CUDA_TILE_AVAILABLE:
    from liger_kernel.ops.cutile.ops.grpo_loss import GrpoLossFunction
else:
    GrpoLossFunction = None

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile GRPO loss requires CUDA"),
    pytest.mark.skipif(not _CUDA_TILE_AVAILABLE, reason="cuda-tile is not installed"),
]


def _cutile_grpo_loss(
    logits,
    old_logp,
    ref_logp,
    completion_ids,
    advantages,
    temperature,
    beta,
    eps_low,
    eps_high,
    inplace,
    loss_type,
    importance_sampling_level,
    reduce,
):
    return GrpoLossFunction.apply(
        logits,
        old_logp,
        ref_logp,
        completion_ids,
        advantages,
        None,
        temperature,
        beta,
        eps_low,
        eps_high,
        inplace,
        loss_type,
        None,
        reduce,
        importance_sampling_level,
    )


@pytest.mark.parametrize("importance_sampling_level", ["token", "sequence"])
@pytest.mark.parametrize("dtype, rtol", COLLAPSE_DTYPES)
def test_dominant_target_does_not_collapse(importance_sampling_level, dtype, rtol):
    assert_grpo_dominant_target(_cutile_grpo_loss, importance_sampling_level, dtype, rtol, "cuda")


@pytest.mark.parametrize("importance_sampling_level", ["token", "sequence"])
def test_k3_kl_near_reference(importance_sampling_level):
    assert_grpo_k3_near_reference(_cutile_grpo_loss, importance_sampling_level, "cuda")


@pytest.mark.parametrize("use_old_logp", [True, False])
def test_sequence_bias_correction_kl_matches_trl(use_old_logp):
    from test.transformers.test_grpo_loss import trl_reference_grpo_loss

    torch.manual_seed(0)
    # Strong-KL regime: the per-token and the old sequence-mean KL weights differ clearly.
    B, T, V, temperature, beta = 2, 16, 64, 1.1, 1.0
    logits = torch.randn(B, T + 1, V, device="cuda", dtype=torch.float32)
    completion_ids = torch.randint(0, V, (B, T), device="cuda")
    advantages = torch.randn(B, device="cuda")
    with torch.no_grad():
        logp = torch.log_softmax(logits[:, :-1] / temperature, dim=-1).gather(-1, completion_ids.unsqueeze(-1))
        logp = logp.squeeze(-1)
        old_logp = logp + torch.randn_like(logp) if use_old_logp else None
        ref_logp = logp + torch.randn_like(logp)

    logits_ct = logits.clone().requires_grad_(True)
    loss = GrpoLossFunction.apply(
        logits_ct,
        old_logp,
        ref_logp,
        completion_ids,
        advantages,
        None,
        temperature,
        beta,
        0.2,
        0.4,
        False,
        "grpo",
        T,
        True,
        "sequence",
        1.0,
        1.05,
        None,
        None,
        True,
    )[0]
    loss.backward()

    logits_ref = logits.clone().requires_grad_(True)
    ref_loss = trl_reference_grpo_loss(
        logits_ref,
        old_logp,
        ref_logp,
        completion_ids,
        advantages,
        torch.ones(B, T, device="cuda"),
        temperature,
        beta,
        0.2,
        0.4,
        loss_type="grpo",
        importance_sampling_level="sequence",
        use_bias_correction_kl=True,
    )
    ref_loss.backward()

    logits_old = logits.clone().requires_grad_(True)
    old_formula_loss = trl_reference_grpo_loss(
        logits_old,
        old_logp,
        ref_logp,
        completion_ids,
        advantages,
        torch.ones(B, T, device="cuda"),
        temperature,
        beta,
        0.2,
        0.4,
        loss_type="grpo",
        importance_sampling_level="sequence",
        use_bias_correction_kl=True,
        legacy_sequence_kl_weight=True,
    )
    old_formula_loss.backward()

    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits_ct.grad, logits_ref.grad, rtol=1e-3, atol=1e-4)

    # The old-formula reference must be far outside the tolerance, otherwise this test cannot fail on the old code.
    # With old_logp=None the ratio is 1 in value, so only the gradient differs.
    if use_old_logp:
        assert (old_formula_loss - ref_loss).abs() > 20 * (1e-5 + 1e-4 * ref_loss.abs())
    assert (logits_old.grad - logits_ref.grad).abs().max() > 20 * (1e-4 + 1e-3 * logits_ref.grad.abs().max())
