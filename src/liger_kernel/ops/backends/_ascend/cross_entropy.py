"""Ascend backend registrations for ``cross_entropy``.

``LigerCrossEntropyLoss`` and ``functional.cross_entropy`` dispatch through
:func:`liger_kernel.backends.dispatch`. Without this adapter, auto-select only
sees ``nvidia-triton`` (gradient-in-forward, ``BLOCK_SIZE=2048``) which is
~3–4× slower than CANN ``npu_cross_entropy_loss`` on 910B.
"""

from __future__ import annotations

from typing import Optional

import torch

from liger_kernel.backends import register_op
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TILELANG_CAPABILITY
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TILELANG_RANK
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TRITON_CAPABILITY
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TRITON_RANK
from liger_kernel.ops.backends._ascend.dispatch_common import DEFAULT_TOLERANCES
from liger_kernel.ops.backends._ascend.ops.cross_entropy import LigerCrossEntropyFunction


@register_op(
    "cross_entropy",
    impl_name="ascend-triton",
    capability=ASCEND_TRITON_CAPABILITY,
    modes=("default",),
    default_mode="default",
    preference_rank=ASCEND_TRITON_RANK,
    tolerances=DEFAULT_TOLERANCES,
    notes="NPU-tuned CE (48-core persistent tiles, split fwd/bwd). Preferred on Ascend.",
)
def cross_entropy_ascend(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    return_z_loss: bool = False,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    loss_dtype: Optional[torch.dtype] = None,
    in_place: bool = False,
    *,
    mode: Optional[str] = None,
):
    if mode not in (None, "default"):
        raise ValueError(f"Ascend cross_entropy has only mode='default'; got mode={mode!r}.")
    return LigerCrossEntropyFunction.apply(
        input,
        target,
        weight,
        ignore_index,
        lse_square_scale,
        label_smoothing,
        reduction,
        softcap,
        return_z_loss,
        return_token_accuracy,
        return_predicted_tokens,
        loss_dtype,
        in_place,
    )


@register_op(
    "cross_entropy",
    impl_name="ascend-tilelang",
    capability=ASCEND_TILELANG_CAPABILITY,
    modes=("default",),
    default_mode="default",
    preference_rank=ASCEND_TILELANG_RANK,
    tolerances={
        torch.float16: {"atol_fwd": 1e-8, "rtol_fwd": 5e-3, "atol_bwd": 1e-8, "rtol_bwd": 5e-3},
        torch.bfloat16: {"atol_fwd": 1e-8, "rtol_fwd": 5e-2, "atol_bwd": 1e-8, "rtol_bwd": 5e-2},
        torch.float32: {"atol_fwd": 1e-8, "rtol_fwd": 1e-6, "atol_bwd": 1e-8, "rtol_bwd": 1e-6},
    },
    notes="Ascend950 TileLang AscendC CrossEntropy for FP16/BF16/FP32 with first-order gradients.",
)
def cross_entropy_ascend_tilelang(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: Optional[float] = None,
    return_z_loss: bool = False,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    loss_dtype: Optional[torch.dtype] = None,
    in_place: bool = False,
    *,
    mode: Optional[str] = None,
):
    if mode not in (None, "default"):
        raise ValueError(f"ascend-tilelang CrossEntropy only supports mode='default', got {mode!r}")
    from liger_kernel.ops.backends._ascend.ops.tilelang.cross_entropy import cross_entropy

    return cross_entropy(
        input,
        target,
        weight,
        ignore_index,
        lse_square_scale,
        label_smoothing,
        reduction,
        softcap,
        return_z_loss,
        return_token_accuracy,
        return_predicted_tokens,
        loss_dtype,
        in_place,
    )
