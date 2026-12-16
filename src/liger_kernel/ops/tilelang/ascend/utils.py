"""Shared dtype mappings, SIMD helpers and device queries for TileLang Ascend kernels."""

import configparser
import os
import platform

from functools import cache
from pathlib import Path
from typing import Optional

import tilelang.ascend.language as T
import torch

from liger_kernel.utils import is_npu_available

DTYPE_MAP = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}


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


@cache
def get_npu_vector_cores(device_index: int) -> int:
    """Return the Vector core count, cached per device."""
    return max(1, torch.npu.get_device_properties(device_index).vector_core_num)


def _ascend950_ub_size_from_config(soc_info: str) -> Optional[int]:
    """Read the active CANN's exact SoC entry without loading TBE's TVM."""
    if not soc_info.startswith("Ascend950"):
        return None
    for env_name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        root = os.getenv(env_name)
        if not root:
            continue
        for directory in (Path(root), Path(root) / f"{platform.machine()}-linux"):
            path = directory / "data" / "platform_config" / f"{soc_info}.ini"
            config = configparser.ConfigParser(interpolation=None, strict=False)
            try:
                if not config.read(path) or config.get("version", "SoC_version", fallback=None) != soc_info:
                    continue
                size = config.getint("AICoreSpec", "ub_size", fallback=0)
                if size > 0:
                    return size
            except (OSError, ValueError, configparser.Error):
                continue
    return None


def get_npu_ub_size(device_index: Optional[int] = None) -> int:
    """Return UB capacity in bytes, with hardware detection cached per device.

    ASCEND_UB_CAPACITY_BITS overrides automatic detection.
    Query only when choosing a launch configuration, not at module import.
    """
    override = os.getenv("ASCEND_UB_CAPACITY_BITS")
    if override is not None:
        try:
            capacity_bits = int(override)
            if capacity_bits > 0:
                return capacity_bits // 8
        except ValueError:
            pass
    if device_index is None:
        if not is_npu_available():
            raise RuntimeError("NPU is not available. Please set ASCEND_UB_CAPACITY_BITS to specify UB capacity.")
        device_index = torch.npu.current_device()
    return _get_npu_ub_size(device_index)


@cache
def _get_npu_ub_size(device_index: int) -> int:
    if not is_npu_available():
        raise RuntimeError("NPU is not available. Please set ASCEND_UB_CAPACITY_BITS to specify UB capacity.")
    try:
        soc_info = torch.npu.get_device_name(device_index)
        capacity = _ascend950_ub_size_from_config(soc_info)
        if capacity is not None:
            return capacity

        # Fall back when CANN has no matching platform config.
        from tbe.common.platform import get_soc_spec
        from tbe.common.platform import set_current_compile_soc_info

        set_current_compile_soc_info(soc_info)
        capacity = get_soc_spec("UB_SIZE")
        if capacity is None or capacity <= 0:
            raise ValueError(f"Invalid UB_SIZE from get_soc_spec: {capacity}")
        return capacity
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import tbe.common.platform.get_soc_spec. Ensure CANN environment variables are sourced, "
            "or set ASCEND_UB_CAPACITY_BITS."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Failed to detect UB capacity: {exc}. Please set ASCEND_UB_CAPACITY_BITS as fallback."
        ) from exc
