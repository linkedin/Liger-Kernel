"""Ascend TileLang operator implementations."""

from liger_kernel.ops.backends._ascend.dispatch_common import is_ascend_950_available

if not is_ascend_950_available():
    raise RuntimeError("Ascend TileLang requires an available NPU")

from liger_kernel.ops.backends._ascend.ops.tilelang.cross_entropy import LigerCrossEntropyFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.cross_entropy import cross_entropy_backward
from liger_kernel.ops.backends._ascend.ops.tilelang.cross_entropy import cross_entropy_forward
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_linear_cross_entropy import (
    LigerFusedLinearCrossEntropyFunction,
)
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_linear_cross_entropy import (
    fused_linear_cross_entropy_backward,
)
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_linear_cross_entropy import fused_linear_cross_entropy_forward
from liger_kernel.ops.backends._ascend.ops.tilelang.fused_moe import LigerFusedMoEFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.rms_norm import rms_norm_backward
from liger_kernel.ops.backends._ascend.ops.tilelang.rms_norm import rms_norm_forward
from liger_kernel.ops.backends._ascend.ops.tilelang.rope import LigerRopeFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.rope import rope_backward
from liger_kernel.ops.backends._ascend.ops.tilelang.rope import rope_forward
from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import LigerSiLUMulFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import swiglu_backward
from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import swiglu_forward

__all__ = [
    "LigerCrossEntropyFunction",
    "LigerFusedLinearCrossEntropyFunction",
    "LigerFusedMoEFunction",
    "LigerRMSNormFunction",
    "LigerRopeFunction",
    "LigerSiLUMulFunction",
    "cross_entropy_backward",
    "cross_entropy_forward",
    "fused_linear_cross_entropy_backward",
    "fused_linear_cross_entropy_forward",
    "rms_norm_backward",
    "rms_norm_forward",
    "rope_backward",
    "rope_forward",
    "swiglu_backward",
    "swiglu_forward",
]
