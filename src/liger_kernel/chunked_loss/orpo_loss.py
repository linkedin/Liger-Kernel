import math

import torch
import torch.nn.functional as F

from liger_kernel.chunked_loss.fused_linear_preference import LigerFusedLinearPreferenceBase

_LOG2 = math.log(2.0)


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Compute log(1 - exp(x)) stably for x <= 0 (Machler 2012, Eq. 7).

    Guards both inactive branches before ``torch.where`` so autograd never
    evaluates ``0 * inf = NaN`` through the unselected branch.
    """
    use_expm1 = x > -_LOG2
    safe_hi = torch.where(use_expm1, x, torch.full_like(x, -_LOG2))
    safe_lo = torch.where(use_expm1, torch.full_like(x, -_LOG2), x)
    # 0.0 - expm1(x) preserves +0.0 at x == 0 so the backward sign at rejected_logps == 0 stays +inf.
    return torch.where(use_expm1, torch.log(0.0 - torch.expm1(safe_hi)), torch.log1p(-torch.exp(safe_lo)))


class LigerFusedLinearORPOFunction(LigerFusedLinearPreferenceBase):
    @staticmethod
    def preference_loss_fn(chosen_logps, rejected_logps, full_target, beta=0.1):
        """
        Paper: https://arxiv.org/pdf/2403.07691

        Formula:
        Compute odds-ratio loss: L_OR = -log(σ(log(odds_θ(y_w|x) / odds_θ(y_l|x))))
        where odds_θ(y|x) = P_θ(y|x) / (1 - P_θ(y|x))

        Where:
        - P_θ(y|x): Policy (model) probability
        - y_w: Chosen sequence
        - y_l: Rejected sequence
        - σ: Sigmoid function
        - β: Weight for the odds ratio loss
        - odds_θ: Odds function for the policy

        Args:
            chosen_logps (torch.Tensor): Avg log probabilities of chosen tokens. Shape: (batch_size,).
            rejected_logps (torch.Tensor): Avg log probabilities of rejected tokens. Shape: (batch_size,).
            full_target (torch.Tensor): Non chunked full target tensor
            beta (float): Weight for the odds ratio loss.
        """
        # When chosen_logps is near 0 (including 0.0 when fp32 log_softmax rounds a confident
        # sequence to 0, or subnormals where 1 / -expm1 overflows) and rejected_logps is safely
        # negative, evaluate ratio = log(sigmoid(log_odds)) directly without dividing by
        # (1 - exp(chosen_logps)):
        #   ratio = -log1p(exp(rejected - chosen - log1mexp(rejected)) * (-expm1(chosen)))
        # This matches the exact analytical limit at chosen_logps == 0 (ratio = 0,
        # d(ratio)/d(chosen) = exp(rejected) / (1 - exp(rejected)), d(ratio)/d(rejected) = 0)
        # instead of producing 0 * inf = NaN in backward.
        r_safe_bound = -(torch.finfo(chosen_logps.dtype).tiny ** 0.75)
        use_direct = (chosen_logps >= -1e-4) & (rejected_logps <= r_safe_bound)

        safe_chosen_std = torch.where(use_direct, torch.full_like(chosen_logps, -1.0), chosen_logps)
        safe_rejected_std = torch.where(use_direct, torch.full_like(rejected_logps, -1.0), rejected_logps)
        log_odds_std = (safe_chosen_std - safe_rejected_std) - (
            _log1mexp(safe_chosen_std) - _log1mexp(safe_rejected_std)
        )
        ratio_std = F.logsigmoid(log_odds_std)

        safe_chosen_dir = torch.where(use_direct, chosen_logps, torch.zeros_like(chosen_logps))
        safe_rejected_dir = torch.where(use_direct, rejected_logps, torch.full_like(rejected_logps, -1.0))
        odds_rejected_scaled = torch.exp(safe_rejected_dir - safe_chosen_dir - _log1mexp(safe_rejected_dir))
        ratio_dir = -torch.log1p(odds_rejected_scaled * (0.0 - torch.expm1(safe_chosen_dir)))

        ratio = torch.where(use_direct, ratio_dir, ratio_std)
        loss = -beta * ratio.sum() / (full_target.shape[0] // 2)

        chosen_rewards = beta * chosen_logps
        rejected_rewards = beta * rejected_logps

        # Detached metric so logging log_odds does not reintroduce 0 * inf gradients at chosen_logps == 0.
        log_odds = (chosen_logps.detach() - rejected_logps.detach()) - (
            _log1mexp(chosen_logps.detach()) - _log1mexp(rejected_logps.detach())
        )
        log_odds_ratio = torch.sum(ratio) / (full_target.shape[0] // 2)
        log_odds_chosen = torch.sum(log_odds) / (full_target.shape[0] // 2)

        return loss, chosen_rewards, rejected_rewards, log_odds_ratio, log_odds_chosen

    @classmethod
    def forward(
        cls,
        ctx,
        _input,
        weight,
        target,
        bias=None,
        ignore_index=-100,
        beta=0.1,
        compute_nll_loss=True,
        nll_target=None,
        compiled=True,
        chunk_size=1,
    ):
        """
        Fused linear layer with ORPO loss.
        Args:
            _input (torch.Tensor): Input tensor. Shape: (batch_size, seq_len, hidden_size)
            weight (torch.Tensor): Weight tensor. Shape: (vocab_size, hidden_size)
            target (torch.LongTensor): Target tensor. Shape: (batch_size, seq_len)
            bias (torch.Tensor, optional): Bias tensor. Shape: (vocab_size,)
            ignore_index (int): Index to ignore in loss computation
            beta (float): Weight for the odds ratio loss
            compute_nll_loss (bool): Whether to compute the NLL loss
            nll_target (torch.LongTensor, optional): Target tensor for NLL loss. Shape: (batch_size * seq_len,)
            compiled (bool): Whether to use torch compile
            chunk_size (int): Size of chunks for processing
        Returns:
            torch.Tensor: Computed loss
        """
        return super().forward(
            cls=cls,
            ctx=ctx,
            _input=_input,
            weight=weight,
            target=target,
            bias=bias,
            ignore_index=ignore_index,
            beta=beta,
            compute_nll_loss=compute_nll_loss,
            nll_target=nll_target,
            compiled=compiled,
            chunk_size=chunk_size,
        )

    @staticmethod
    def backward(ctx, *grad_output):
        grads = LigerFusedLinearPreferenceBase.backward(ctx, grad_output)[:4]
        return *grads, None, None, None, None, None, None


class LigerFusedLinearORPOLoss(torch.nn.Module):
    """
    Fused linear layer with ORPO (Odds-Ratio Preference Optimization) loss.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        beta: float = 0.1,
        compute_nll_loss: bool = True,
        compiled: bool = True,
        chunk_size: int = 1,
    ):
        """
        Args:
            ignore_index (int): Index to ignore in the loss.
            beta (float): Weight for the odds ratio loss.
            compute_nll_loss (bool): Whether to compute the NLL loss.
            compiled (bool): Whether to use the torch compiled kernel.
            chunk_size (int): Size of chunks for processing.
        """
        super().__init__()
        self.ignore_index = ignore_index
        self.beta = beta
        self.compute_nll_loss = compute_nll_loss
        self.compiled = compiled
        self.chunk_size = chunk_size

    def forward(
        self,
        lin_weight,
        _input,
        target,
        bias=None,
        nll_target=None,
    ):
        return LigerFusedLinearORPOFunction.apply(
            _input,
            lin_weight,
            target,
            bias,
            self.ignore_index,
            self.beta,
            self.compute_nll_loss,
            nll_target,
            self.compiled,
            self.chunk_size,
        )
