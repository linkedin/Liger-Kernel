from typing import Optional

import torch

from liger_kernel.ops import LigerJSDFunction


class LigerJSD(torch.nn.Module):
    r"""The generalized Jensen-Shannon Divergence.
    .. math::
    JSD(\beta)(P || Q)
        = \beta * KLDiv(P || (\beta * P + (1 - \beta) * Q)) + (1 - \beta) * KLDiv(Q || (\beta * P + (1 - \beta) * Q))
    .. note::
    As all the other losses in PyTorch, this function expects the first argument,
    :attr:`log_q`, to be the predictions, the output of the student model in log-space,
    and the second, :attr:`log_p`, to be the observations, the output of the teacher model in log-space.
    This differs from the standard mathematical notation :math:`JSD(P || Q)` where
    :math:`P` denotes the teacher model and :math:`Q` denotes the student model.

    Args:
        beta (float): coefficient beta of generalized JSD in the interval [0, 1]. It implements forward/reverse KL when beta equals 0 and 1 respectively. Default: `0.5`
        ignore_index (int): The index to ignore in the target. Default: `-100`

    Shape:
        - Input: :math:`(BT, V)`, where B is batch size, T is sequence length, V is vocab size.
        - Target: :math:`(BT, V)`, same shape as the input.
        - shift_labels (Optional): :math:`(BT,)`
        - Output: a scalar.

    Examples:
    ```python
    >>> (B, T, V) = (2, 2, 5)
    >>> jsd = LigerJSD(beta=0.1)
    >>> # input should be a distribution in the log space
    >>> input = torch.randn(B * T, V, device="cuda", requires_grad=True).log_softmax(dim=-1)
    >>> target = torch.randn(B * T, V, device="cuda").log_softmax(dim=-1)
    >>> output = jsd(input, target)
    >>> output.backward()
    >>>
    >>> # Example with labels for supervised fine-tuning (SFT) context
    >>> # Assume logits of shape (B, T, V) and labels of shape (B, T) are given
    >>> student_logits = torch.randn(B, T, V, device="cuda", requires_grad=True)
    >>> teacher_logits = torch.randn(B, T, V, device="cuda")
    >>> labels = torch.randint(0, V, (B, T), device="cuda")
    >>> # Shift so that tokens < n predict n, then flatten tokens
    >>> shift_student_logprobs = student_logits[:, :-1, :].log_softmax(dim=-1).reshape(-1, V)
    >>> shift_teacher_logprobs = teacher_logits[:, :-1, :].log_softmax(dim=-1).reshape(-1, V)
    >>> shift_labels = labels[:, 1:].reshape(-1)
    >>> loss = jsd(shift_student_logprobs, shift_teacher_logprobs, shift_labels)
    >>> loss.backward()

    ```
    """

    def __init__(self, beta: float = 0.5, ignore_index: int = -100):
        super().__init__()
        self.beta = beta
        self.ignore_index = ignore_index

    def forward(
        self,
        log_q: torch.Tensor,
        log_p: torch.Tensor,
        shift_labels: Optional[torch.LongTensor] = None,
    ):
        return LigerJSDFunction.apply(
            log_q,
            log_p,
            shift_labels,
            self.beta,
            self.ignore_index,
            None,
            None,
        )
