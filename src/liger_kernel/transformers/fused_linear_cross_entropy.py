from typing import Optional

import torch

from liger_kernel.ops import LigerFusedLinearCrossEntropyFunction
from liger_kernel.transformers.functional import CrossEntropyOutput


class LigerFusedLinearCrossEntropyLoss(torch.nn.Module):
    """Chunked linear cross entropy with optional approximate gradient skipping.

    `skip_grad_norm_eps` defaults to zero (exact backward). Positive values
    drop confident rows before the backward projections, without changing the
    forward loss. The criterion concerns the *unscaled logit* gradient, not
    parameter gradients or arbitrary upstream loss weights. Floating-point
    evaluation is not a rigorous certificate. See the autograd Function for
    objective restrictions. Unsupported backends reject the option explicitly.
    """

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
        skip_grad_norm_eps: float = 0.0,
    ):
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
        if not (0.0 <= skip_grad_norm_eps < 2.0):
            raise ValueError(f"skip_grad_norm_eps must be in [0.0, 2.0). Got: {skip_grad_norm_eps}")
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
        self.skip_grad_norm_eps = skip_grad_norm_eps

    def forward(self, lin_weight, _input, target, bias=None):
        apply_args = (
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
        )
        if getattr(LigerFusedLinearCrossEntropyFunction, "supports_inner_impl_dispatch", False):
            apply_args += (None, None, 1, self.skip_grad_norm_eps)
        elif self.skip_grad_norm_eps != 0.0:
            raise NotImplementedError("skip_grad_norm_eps is not supported by the selected FLCE backend")
        loss, z_loss, token_accuracy, predicted_tokens = LigerFusedLinearCrossEntropyFunction.apply(*apply_args)
        if not self.return_z_loss and not self.return_token_accuracy and not self.return_predicted_tokens:
            return loss

        return CrossEntropyOutput(
            loss=loss, z_loss=z_loss, token_accuracy=token_accuracy, predicted_tokens=predicted_tokens
        )
