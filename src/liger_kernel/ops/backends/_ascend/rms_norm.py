"""Ascend backend registrations for ``rms_norm``."""

from __future__ import annotations

from typing import Optional

import torch

from liger_kernel.backends import register_op
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TILELANG_CAPABILITY
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TILELANG_RANK
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TRITON_CAPABILITY
from liger_kernel.ops.backends._ascend.dispatch_common import ASCEND_TRITON_RANK
from liger_kernel.ops.backends._ascend.dispatch_common import DEFAULT_TOLERANCES
from liger_kernel.ops.backends._ascend.ops.rms_norm import LigerRMSNormFunction


@register_op(
    "rms_norm",
    impl_name="ascend-triton",
    capability=ASCEND_TRITON_CAPABILITY,
    modes=("default",),
    default_mode="default",
    preference_rank=ASCEND_TRITON_RANK,
    tolerances=DEFAULT_TOLERANCES,
    notes="NPU-tuned RMSNorm. Preferred over nvidia-triton on Ascend.",
)
def rms_norm_ascend(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    offset: float = 0.0,
    casting_mode: str = "llama",
    in_place: bool = False,
    row_mode: Optional[bool] = None,
    *,
    mode: Optional[str] = None,
) -> torch.Tensor:
    if mode not in (None, "default"):
        raise ValueError(f"Ascend rms_norm has only mode='default'; got mode={mode!r}.")
    return LigerRMSNormFunction.apply(x, weight, eps, offset, casting_mode, in_place, row_mode)


@register_op(
    "rms_norm",
    impl_name="ascend-tilelang",
    capability=ASCEND_TILELANG_CAPABILITY,
    modes=("default",),
    default_mode="default",
    preference_rank=ASCEND_TILELANG_RANK,
    tolerances=DEFAULT_TOLERANCES,
    notes="TileLang full-width and column-tiled RMSNorm forward/backward for Ascend 950.",
)
def rms_norm_ascend_tilelang(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    offset: float = 0.0,
    casting_mode: str = "llama",
    in_place: bool = False,
    row_mode: Optional[bool] = None,
    *,
    mode: Optional[str] = None,
) -> torch.Tensor:
    if mode not in (None, "default"):
        raise ValueError(f"ascend-tilelang RMSNorm only supports mode='default', got {mode!r}")
    from liger_kernel.ops.backends._ascend.ops import tilelang

    return tilelang.LigerRMSNormFunction.apply(x, weight, eps, offset, casting_mode, in_place, row_mode)
