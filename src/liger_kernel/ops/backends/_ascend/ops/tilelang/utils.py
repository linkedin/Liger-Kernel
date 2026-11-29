"""Device queries for TileLang Ascend kernels."""

from functools import cache

import torch

from liger_kernel.ops.backends._ascend.ub_manager import get_ub_manager


@cache
def get_npu_vector_cores(device_index: int) -> int:
    """Return the Vector core count, cached per device."""
    return max(1, torch.npu.get_device_properties(device_index).vector_core_num)


def get_npu_ub_size() -> int:
    """Return UB capacity in bytes before kernel-specific reservations."""
    return get_ub_manager().ub_capacity_bytes
