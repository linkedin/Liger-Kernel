import pytest
import torch

from liger_kernel.chunked_loss.fused_linear_preference import LigerFusedLinearPreferenceBase
from liger_kernel.chunked_loss.fused_linear_unpaired_preference import LigerFusedLinearUnpairedPreferenceBase
from test.utils import set_seed

# chunk_forward is plain PyTorch, so these tests do not need an accelerator.
B, T, H, V = 4, 6, 8, 16
IGNORE_INDEX = -100


def _make_inputs():
    set_seed(0)
    x = torch.randn(B, T, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    target = torch.randint(0, V, (B, T))
    # Row 1 is fully masked (e.g. an empty completion after truncation).
    target[1] = IGNORE_INDEX
    return x, weight, target


def _reference_logps(x, weight, target, average):
    logps = torch.log_softmax(x @ weight.t(), dim=-1)
    mask = target != IGNORE_INDEX
    per_token = logps.gather(-1, torch.where(mask, target, 0).unsqueeze(-1)).squeeze(-1) * mask
    total = per_token.sum(-1)
    return total / mask.sum(-1).clamp(min=1) if average else total


@pytest.mark.parametrize("average_log_prob", [True, False])
def test_preference_chunk_forward_fully_masked_row(average_log_prob):
    x, weight, target = _make_inputs()
    chosen, rejected, *_ = LigerFusedLinearPreferenceBase.chunk_forward(
        x,
        weight,
        target,
        ignore_index=IGNORE_INDEX,
        compute_nll_loss=False,
        average_log_prob=average_log_prob,
    )
    logps = torch.cat([chosen, rejected])
    assert torch.isfinite(logps).all()
    assert logps[1].item() == 0.0
    torch.testing.assert_close(logps, _reference_logps(x, weight, target, average_log_prob))

    logps.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()


@pytest.mark.parametrize("average_log_prob", [True, False])
def test_unpaired_preference_chunk_forward_fully_masked_row(average_log_prob):
    x, weight, target = _make_inputs()
    preference_labels = torch.tensor([True, False, True, False])
    log_probs, chosen_sum, rejected_sum, *_ = LigerFusedLinearUnpairedPreferenceBase.chunk_forward(
        x,
        weight,
        target,
        preference_labels,
        ignore_index=IGNORE_INDEX,
        average_log_prob=average_log_prob,
    )
    assert torch.isfinite(log_probs).all()
    assert log_probs[1].item() == 0.0
    torch.testing.assert_close(log_probs, _reference_logps(x, weight, target, average_log_prob))
    assert torch.isfinite(chosen_sum) and torch.isfinite(rejected_sum)

    (chosen_sum + rejected_sum).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(weight.grad).all()
