import torch

from packaging.version import Version

# Eager mm supports out_dtype from 2.8, but its meta kernel and Inductor lowering require 2.10.
_COMPILED_MM_SUPPORTS_OUT_DTYPE = Version(torch.__version__.split("+")[0]) >= Version("2.10.0")


def compiled_mm_fp32(left, right):
    """Multiply aligned low-precision operands without rounding the product before accumulation."""
    if _COMPILED_MM_SUPPORTS_OUT_DTYPE and left.is_cuda:
        return torch.mm(left, right, out_dtype=torch.float32)
    # Autocast would otherwise downcast the explicitly promoted operands again.
    with torch.autocast(device_type=left.device.type, enabled=False):
        return torch.mm(left.float(), right.float())
