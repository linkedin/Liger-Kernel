"""Ascend TileLang operator implementations."""

from liger_kernel.ops.backends._ascend.dispatch_common import is_ascend_950_available

if not is_ascend_950_available():
    raise RuntimeError("Ascend TileLang requires an available NPU")

__all__ = []
