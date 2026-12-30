from typing import Tuple

import pytest
import torch
import torch.nn.functional as F

from liger_kernel.chunked_loss import LigerFusedLinearORPOLoss
from liger_kernel.chunked_loss.functional import liger_fused_linear_orpo
from liger_kernel.chunked_loss.orpo_loss import LigerFusedLinearORPOFunction
from liger_kernel.utils import infer_device
from test.utils import HFAlignmentLoss
from test.utils import assert_verbose_allclose
from test.utils import set_seed

device = infer_device()

# set random seed globally
set_seed()


class HFORPOLoss(HFAlignmentLoss):
    """
    Implementation of the Odds Ratio Preference Optimization (ORPO) loss,
    adapted from Hugging Face's implementation.
    Reference: https://github.com/huggingface/trl/blob/main/trl/trainer/orpo_trainer.py
    """

    def __init__(self, ignore_index: int = -100, beta: float = 0.1):
        super().__init__(beta=beta, ignore_index=ignore_index)

    def alignment_loss(
        self,
        policy_chosen_logps: torch.FloatTensor,
        policy_rejected_logps: torch.FloatTensor,
    ) -> Tuple[
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
    ]:
        """Compute ORPO's odds ratio (OR) loss for a batch of policy and reference model log probabilities.

        Args:
            policy_chosen_logps: Log probabilities of the policy model for the chosen responses. Shape: (batch_size,)
            policy_rejected_logps: Log probabilities of the policy model for the rejected responses. Shape: (batch_size,)

        Returns:
            A tuple of three tensors: (losses, chosen_rewards, rejected_rewards).
            The losses tensor contains the ORPO loss for each example in the batch.
            The chosen_rewards and rejected_rewards tensors contain the rewards for the chosen and rejected responses, respectively.
            The log odds ratio of the chosen responses over the rejected responses ratio for logging purposes.
            The `log(sigmoid(log_odds_chosen))` for logging purposes.
        """

        # Derived from Eqs. (4) and (7) from https://huggingface.co/papers/2403.07691 by using log identities and exp(log(P(y|x)) = P(y|x)
        log_odds = (policy_chosen_logps - policy_rejected_logps) - (
            torch.log1p(-torch.exp(policy_chosen_logps)) - torch.log1p(-torch.exp(policy_rejected_logps))
        )
        ratio = F.logsigmoid(log_odds)
        losses = -self.beta * ratio

        chosen_rewards = self.beta * policy_chosen_logps
        rejected_rewards = self.beta * policy_rejected_logps

        return (
            losses,
            chosen_rewards,
            rejected_rewards,
            torch.mean(ratio),
            torch.mean(log_odds),
        )


class TorchLMHeadORPO(torch.nn.Module):
    def __init__(
        self,
        H: int,
        V: int,
        dtype: torch.dtype,
        bias: bool = False,
        ignore_index: int = -100,
        beta: float = 0.1,
    ):
        super().__init__()
        self.lin = torch.nn.Linear(in_features=H, out_features=V, bias=bias, dtype=dtype)
        self.orpo_loss = HFORPOLoss(ignore_index=ignore_index, beta=beta).get_batch_loss_metrics

    def forward(self, x, y, nll_target=None):
        return self.orpo_loss(self.lin.weight, x, y, self.lin.bias, nll_target=nll_target)


class LigerLMHeadORPO(torch.nn.Module):
    def __init__(
        self,
        H: int,
        V: int,
        dtype: torch.dtype,
        bias: bool = False,
        ignore_index: int = -100,
        beta: float = 0.1,
    ):
        super().__init__()
        self.lin = torch.nn.Linear(in_features=H, out_features=V, bias=bias, dtype=dtype)
        self.orpo_loss = LigerFusedLinearORPOLoss(ignore_index=ignore_index, beta=beta)

    def forward(self, x, y, nll_target=None):
        return self.orpo_loss(self.lin.weight, x, y, self.lin.bias, nll_target=nll_target)


@pytest.mark.parametrize(
    "B, T, H, V",
    [
        (8, 128, 1024, 4096),
        (3, 47, 31, 123),  # random shape
    ],
)
@pytest.mark.parametrize(
    "scalar, dtype, atol, rtol",
    [
        (1.0, torch.bfloat16, 5e-2, 5e-1),
        (1.0, torch.float32, 1e-5, 5e-4),
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("ignore_index, beta", [(-100, 0.1), (42, 0.2)])
def test_correctness(B, T, H, V, scalar, dtype, atol, rtol, bias, ignore_index, beta):
    # reset torch compiler cache
    torch.compiler.reset()

    B = 2 * B  # orpo loss requires B to be even
    torch_lm_head_orpo = TorchLMHeadORPO(
        H=H,
        V=V,
        dtype=dtype,
        bias=bias,
        ignore_index=ignore_index,
        beta=beta,
    )
    liger_lm_head_orpo = LigerLMHeadORPO(
        H=H,
        V=V,
        dtype=dtype,
        bias=bias,
        ignore_index=ignore_index,
        beta=beta,
    )

    torch_lm_head_orpo.lin.weight.data = liger_lm_head_orpo.lin.weight.data = torch.randn(
        V, H, device=device, dtype=dtype
    )

    if bias:
        torch_lm_head_orpo.lin.bias.data = liger_lm_head_orpo.lin.bias.data = torch.randn(V, device=device, dtype=dtype)

    _input = torch.randn(B, T, H, device=device, dtype=dtype) * scalar
    input1 = _input.detach().clone().requires_grad_(True)
    input2 = _input.detach().clone().requires_grad_(True)

    target = torch.randint(
        0,
        V,
        (
            B,
            T,
        ),
        device=device,
        dtype=torch.long,
    )
    nll_target = torch.randint(0, V, (B, T), device=device, dtype=torch.long)

    # Assign some random number of elements as ignore_index
    num_elements_to_assign = torch.randint(1, B * T // 2, (1,)).item()
    indices_to_assign = torch.randperm(B * T)[:num_elements_to_assign]
    target.view(-1)[indices_to_assign] = ignore_index

    loss1, aggregated_aux_outputs1 = torch_lm_head_orpo(input1, target, nll_target)
    loss2, aggregated_aux_outputs2 = liger_lm_head_orpo(input2, target, nll_target)

    assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

    assert len(aggregated_aux_outputs1) == len(aggregated_aux_outputs2)

    for i in range(len(aggregated_aux_outputs1)):
        assert_verbose_allclose(
            aggregated_aux_outputs1[i],
            aggregated_aux_outputs2[i],
            atol=atol,
            rtol=rtol,
        )

    loss1.backward()
    loss2.backward()

    assert_verbose_allclose(input1.grad, input2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(
        torch_lm_head_orpo.lin.weight.grad,
        liger_lm_head_orpo.lin.weight.grad,
        atol=atol,
        rtol=rtol,
    )
    if bias:
        assert_verbose_allclose(
            torch_lm_head_orpo.lin.bias.grad,
            liger_lm_head_orpo.lin.bias.grad,
            atol=atol,
            rtol=rtol,
        )


@pytest.mark.parametrize(
    "B, T, H, V",
    [
        (2, 2, 8, 8),
        (3, 47, 31, 123),  # random shape
    ],
)
@pytest.mark.parametrize(
    "scalar, dtype, atol, rtol",
    [
        (1.0, torch.bfloat16, 5e-2, 5e-1),
        (1.0, torch.float32, 1e-5, 5e-4),
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_correctness_functional(B, T, H, V, scalar, dtype, atol, rtol, bias):
    # reset torch compiler cache
    torch.compiler.reset()

    B = 2 * B

    _input = torch.randn(B, T, H, device=device, dtype=dtype) * scalar
    input1 = _input.detach().clone().requires_grad_(True)
    input2 = _input.detach().clone().requires_grad_(True)

    target = torch.randint(
        0,
        V,
        (
            B,
            T,
        ),
        device=device,
        dtype=torch.long,
    )

    _weight = torch.randn(V, H, device=device, dtype=dtype)
    weight1 = _weight.detach().clone().requires_grad_(True)
    weight2 = _weight.detach().clone().requires_grad_(True)

    _bias = torch.randn(V, device=device, dtype=dtype) if bias else None
    bias1 = _bias.detach().clone().requires_grad_(True) if bias else None
    bias2 = _bias.detach().clone().requires_grad_(True) if bias else None

    loss1, _ = LigerFusedLinearORPOFunction.apply(input1, weight1, target, bias1)
    loss2, _ = liger_fused_linear_orpo(input2, weight2, target, bias2)

    assert_verbose_allclose(loss1, loss2, atol=atol, rtol=rtol)

    loss1.backward()
    loss2.backward()

    assert_verbose_allclose(input1.grad, input2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(weight1.grad, weight2.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(bias1.grad, bias2.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("compiled", [False, True])
def test_orpo_frozen_weight(compiled):
    B, T, H, V = 4, 16, 32, 64
    torch.manual_seed(42)
    _input = torch.randn(2 * B, T, H, device=device, dtype=torch.float32)
    _target = torch.randint(0, V, (2 * B, T), device=device, dtype=torch.long)
    _weight = torch.randn(V, H, device=device, dtype=torch.float32)

    input_full = _input.clone().detach().requires_grad_(True)
    weight_full = _weight.clone().detach().requires_grad_(True)

    loss_fn_full = LigerFusedLinearORPOLoss(beta=0.1, chunk_size=2, compiled=compiled)
    loss_full, *aux_full = loss_fn_full(weight_full, input_full, _target)
    loss_full.backward()
    assert weight_full.grad is not None

    input_lora = _input.clone().detach().requires_grad_(True)
    weight_lora = _weight.clone().detach().requires_grad_(False)

    loss_fn_lora = LigerFusedLinearORPOLoss(beta=0.1, chunk_size=2, compiled=compiled)
    loss_lora, *aux_lora = loss_fn_lora(weight_lora, input_lora, _target)
    loss_lora.backward()

    assert weight_lora.grad is None
    assert_verbose_allclose(loss_full, loss_lora, atol=1e-5, rtol=1e-5)
    assert_verbose_allclose(input_full.grad, input_lora.grad, atol=1e-5, rtol=1e-5)


def test_compiled_recompile_for_new_batch_size_with_nll_target():
    # nll_target chunks are views of a tensor that is also passed whole into the compiled step;
    # the recompile for a second batch size used to raise InternalTorchDynamoError.
    torch._dynamo.reset()
    H, V, T = 64, 128, 16
    lin = torch.nn.Linear(H, V, bias=False, device=device)
    loss_fn = LigerFusedLinearORPOLoss(compiled=True)
    with torch._inductor.config.patch(fx_graph_cache=False), torch._functorch.config.patch(enable_autograd_cache=False):
        for B in (2, 4):
            x = torch.randn(B, T, H, device=device, requires_grad=True)
            y = torch.randint(0, V, (B, T), device=device)
            nll_target = torch.randint(0, V, (B, T), device=device)
            loss = loss_fn(lin.weight, x, y, nll_target=nll_target)[0]
            loss.backward()
            assert torch.isfinite(loss)
            assert x.grad is not None and torch.isfinite(x.grad).all()


def test_orpo_preference_loss_near_zero_logps_accuracy_and_grads():
    """Verify ORPO avoids log1p(-exp(x)) cancellation and premature NaN/Inf near logp == 0."""
    # Covers:
    # - chosen near 0 where 1 - exp(x) loses precision (-1e-7, -3e-8) or rounds to 0 (-1e-8, -1e-20)
    # - rejected near 0 where 1 - exp(x) rounds to 0 (-2.0, -1e-8) -> previously inf loss & grad
    # - both near 0 (-1e-8, -2e-8) -> previously (-inf) - (-inf) = NaN loss & grad
    # - subnormal chosen (-1e-39, -2.0) where 1 / -expm1(x) overflows fp32 -> previously 0 * inf = NaN
    chosen_vals = [-1e-7, -3e-8, -1e-8, -1e-20, -2.0, -1e-8, -1e-39]
    rejected_vals = [-2.0, -2.0, -2.0, -2.0, -1e-8, -2e-8, -2.0]
    beta = 0.1
    n_pairs = len(chosen_vals)
    full_target = torch.zeros((2 * n_pairs, 1), device=device, dtype=torch.long)

    chosen = torch.tensor(chosen_vals, device=device, dtype=torch.float32, requires_grad=True)
    rejected = torch.tensor(rejected_vals, device=device, dtype=torch.float32, requires_grad=True)
    loss, _, _, log_odds_ratio, log_odds_chosen = LigerFusedLinearORPOFunction.preference_loss_fn(
        chosen, rejected, full_target, beta=beta
    )
    gw, gl = torch.autograd.grad(loss, (chosen, rejected))

    # Float64 exact reference using log(-expm1(x))
    chosen64 = torch.tensor(chosen_vals, device=device, dtype=torch.float64, requires_grad=True)
    rejected64 = torch.tensor(rejected_vals, device=device, dtype=torch.float64, requires_grad=True)
    log_odds64 = (chosen64 - rejected64) - (torch.log(-torch.expm1(chosen64)) - torch.log(-torch.expm1(rejected64)))
    ratio64 = F.logsigmoid(log_odds64)
    loss64 = -beta * ratio64.sum() / n_pairs
    gw64, gl64 = torch.autograd.grad(loss64, (chosen64, rejected64))

    assert torch.isfinite(loss)
    assert torch.isfinite(log_odds_ratio)
    assert torch.isfinite(log_odds_chosen)
    assert torch.isfinite(gw).all()
    assert torch.isfinite(gl).all()
    torch.testing.assert_close(loss, loss64.float(), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(log_odds_chosen, log_odds64.mean().float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw, gw64.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gl, gl64.float(), rtol=1e-5, atol=1e-6)


def test_orpo_preference_loss_zero_chosen_logp_exact_grad():
    """When chosen_logps rounds to 0.0 (confident sequence), backward must match the analytical limit, not NaN."""
    beta = 0.1
    chosen = torch.tensor([0.0, 0.0, -2.0], device=device, dtype=torch.float32, requires_grad=True)
    rejected = torch.tensor([-2.0, -1e-6, -5.0], device=device, dtype=torch.float32, requires_grad=True)
    full_target = torch.zeros((6, 1), device=device, dtype=torch.long)

    loss, _, _, log_odds_ratio, _ = LigerFusedLinearORPOFunction.preference_loss_fn(
        chosen, rejected, full_target, beta=beta
    )
    gw, gl = torch.autograd.grad(loss, (chosen, rejected))

    assert torch.isfinite(loss)
    assert torch.isfinite(log_odds_ratio)
    assert torch.isfinite(gw).all()
    assert torch.isfinite(gl).all()

    # Exact limit as chosen_logps -> 0^-: dL/d(chosen) = -(beta / n_pairs) * exp(r) / (1 - exp(r)), dL/d(rejected) = 0
    for idx in (0, 1):
        r_val = rejected[idx].detach().double()
        expected_gw = -(beta / 3.0) * torch.exp(r_val) / (-torch.expm1(r_val))
        torch.testing.assert_close(gw[idx], expected_gw.float(), rtol=1e-5, atol=1e-7)
        assert gl[idx].item() == 0.0


def test_orpo_preference_loss_rejected_zero_grad_sign():
    """At rejected_logps == 0.0 with chosen_logps < 0, loss diverges to +inf and dL/d(rejected) is +inf (not -inf)."""
    chosen = torch.tensor([-2.0], device=device, dtype=torch.float32, requires_grad=True)
    rejected = torch.tensor([0.0], device=device, dtype=torch.float32, requires_grad=True)
    full_target = torch.zeros((2, 1), device=device, dtype=torch.long)

    loss, *_ = LigerFusedLinearORPOFunction.preference_loss_fn(chosen, rejected, full_target, beta=0.1)
    gw, gl = torch.autograd.grad(loss, (chosen, rejected))

    assert torch.isposinf(loss)
    assert torch.isfinite(gw).all()
    assert torch.isposinf(gl).all()


@pytest.mark.parametrize("compiled", [False, True])
def test_orpo_confident_chosen_sequence_no_nan_grads(compiled):
    """End-to-end ORPO with one confident chosen sequence (log_softmax -> 0.0) must not poison batch gradients."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    B, T, H, V = 4, 8, 16, 32
    x = torch.randn(B, T, H, device=device, dtype=torch.float32)
    w = torch.randn(V, H, device=device, dtype=torch.float32)
    b = torch.zeros(V, device=device, dtype=torch.float32)

    # Pair 0 chosen strongly prefers token 0 (logit margin = 25 -> fp32 log_softmax == 0.0)
    x[0] = 0.0
    x[0, :, 0] = 25.0
    w[:, 0] = 0.0
    w[0, 0] = 1.0
    y = torch.randint(1, V, (B, T), device=device, dtype=torch.long)
    y[0, :] = 0

    x = x.detach().requires_grad_(True)
    w = w.detach().requires_grad_(True)
    b = b.detach().requires_grad_(True)

    loss_fn = LigerFusedLinearORPOLoss(beta=0.1, chunk_size=2, compiled=compiled)
    loss, _ = loss_fn(w, x, y, bias=b)
    loss.backward()

    assert torch.isfinite(loss)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()
