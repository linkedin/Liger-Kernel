"""Shared dtype mappings, SIMD helpers and device queries for TileLang Ascend kernels."""

from functools import cache

import tilelang.ascend.language as T
import torch

from liger_kernel.ops.backends._ascend.ub_manager import get_ub_manager

DTYPE_MAP = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}
# Space for the VF stack and compiler scratch in RMSNorm and FusedMoE.
UB_RESERVED_BYTES = 16 * 1024


@T.macro
def load_float(buf, offset, dtype):
    if dtype == "float32":
        value = T.simd.vld(buf[offset])
    else:
        packed = T.simd.vld(buf[offset], dist="UNPK_B16")
        value = T.simd.vcvt(packed, "float32")
    return value


@T.macro
def store_float(buf, offset, value, dtype):
    if dtype == "float32":
        T.simd.vsts(buf[offset], value)
    else:
        narrow = T.simd.vcvt(value, dtype, sat=False)
        T.simd.vsts(buf[offset], narrow, dist="PK_B32")


@T.macro
def round_to_dtype(value, dtype):
    if dtype != "float32":
        value = T.simd.vcvt(T.simd.vcvt(value, dtype, sat=False), "float32")
    return value


@T.macro
def sigmoid(value, one, zero):
    denominator = T.simd.vadds(T.simd.vexpdif(zero, value), 1.0)
    return T.simd.vdiv(one, denominator, precision="ftz_true")


@cache
def get_npu_vector_cores(device_index: int) -> int:
    """Return the Vector core count, cached per device."""
    return max(1, torch.npu.get_device_properties(device_index).vector_core_num)


@cache
def get_npu_cube_cores(device_index: int) -> int:
    """Return the Cube core count, cached per device."""
    return torch.npu.get_device_properties(device_index).cube_core_num


def get_npu_ub_size() -> int:
    """Return UB capacity in bytes before kernel-specific reservations."""
    return get_ub_manager().ub_capacity_bytes
