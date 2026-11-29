"""Ascend TileLang operator implementations."""

from liger_kernel.ops.backends._ascend.dispatch_common import is_ascend_950_available

if not is_ascend_950_available():
    raise RuntimeError("Ascend TileLang requires an available NPU")

from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import LigerSiLUMulFunction
from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import swiglu_backward
from liger_kernel.ops.backends._ascend.ops.tilelang.swiglu import swiglu_forward

__all__ = [
    "LigerSiLUMulFunction",
    "swiglu_backward",
    "swiglu_forward",
]
