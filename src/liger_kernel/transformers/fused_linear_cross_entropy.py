from typing import Optional

import torch

from liger_kernel.ops import LigerFusedLinearCrossEntropyFunction
from liger_kernel.ops import LigerFusedLinearCrossEntropyLowMemFunction
from liger_kernel.ops.fused_linear_cross_entropy_low_mem import _check_supported
from liger_kernel.transformers.functional import CrossEntropyOutput


class LigerFusedLinearCrossEntropyLoss(torch.nn.Module):
    def __init__(
        self,
        ce_weight: Optional[torch.FloatTensor] = None,
        ignore_index: int = -100,
        lse_square_scale: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        softcap: Optional[float] = None,
        return_z_loss: bool = False,
        accum_dtype: Optional[torch.dtype] = None,
        use_token_scaling: bool = False,
        return_token_accuracy: bool = False,
        return_predicted_tokens: bool = False,
        low_memory: bool = False,
    ):
        """
        low_memory (bool): save only the per-token log-sum-exp in forward and recompute
            logits per vocab tile in backward. Nothing of size V x H is kept between
            forward and backward, and the weight gradient is accumulated in fp32 inside
            one GEMM per vocab tile and rounded to the parameter dtype once, so bf16/fp16
            weights get an exact-accumulation gradient without an fp32 V x H buffer
            (``accum_dtype`` is not needed and is ignored). Costs one extra logits GEMM.
            Does not support ``ce_weight``, ``use_token_scaling``,
            ``return_token_accuracy`` or ``return_predicted_tokens``. Default: False.
        """
        super().__init__()
        assert (label_smoothing >= 0) and (label_smoothing <= 1), (
            f"label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}"
        )
        assert reduction in {
            "mean",
            "sum",
            "none",
        }, f"reduction must be 'mean' or 'sum' or 'none'. Got: {reduction}"
        assert softcap is None or softcap > 0, f"softcap must greater than 0.0 or None. Got: {softcap}"
        self.ce_weight = ce_weight
        self.ignore_index = ignore_index
        self.lse_square_scale = lse_square_scale
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.softcap = softcap
        self.return_z_loss = return_z_loss
        self.accum_dtype = accum_dtype
        self.use_token_scaling = use_token_scaling
        self.return_token_accuracy = return_token_accuracy
        self.return_predicted_tokens = return_predicted_tokens
        self.low_memory = low_memory
        if low_memory:
            _check_supported(ce_weight, use_token_scaling, return_token_accuracy, return_predicted_tokens)

    def forward(self, lin_weight, _input, target, bias=None):
        if self.low_memory:
            loss, z_loss = LigerFusedLinearCrossEntropyLowMemFunction.apply(
                _input,
                lin_weight,
                target,
                bias,
                self.ignore_index,
                self.lse_square_scale,
                self.label_smoothing,
                self.reduction,
                self.softcap,
                self.return_z_loss,
            )
            if not self.return_z_loss:
                return loss
            return CrossEntropyOutput(loss=loss, z_loss=z_loss)
        loss, z_loss, token_accuracy, predicted_tokens = LigerFusedLinearCrossEntropyFunction.apply(
            _input,
            lin_weight,
            target,
            bias,
            self.ce_weight,
            self.ignore_index,
            self.lse_square_scale,
            self.label_smoothing,
            self.reduction,
            self.softcap,
            self.return_z_loss,
            self.accum_dtype,
            self.use_token_scaling,
            self.return_token_accuracy,
            self.return_predicted_tokens,
            None,
            None,
        )
        if not self.return_z_loss and not self.return_token_accuracy and not self.return_predicted_tokens:
            return loss

        return CrossEntropyOutput(
            loss=loss, z_loss=z_loss, token_accuracy=token_accuracy, predicted_tokens=predicted_tokens
        )
