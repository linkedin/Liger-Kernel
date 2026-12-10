"""Verify real TileLang exports and dispatch with LIGER_KERNEL_IMPL=ascend-tilelang."""

import importlib
import os

import pytest

TILELANG_PREFIX = "liger_kernel.ops.tilelang.ascend."
TRANSFORMER_MODULES = {
    "LigerCrossEntropyFunction": "liger_kernel.transformers.cross_entropy",
    "LigerFusedLinearCrossEntropyFunction": "liger_kernel.transformers.fused_linear_cross_entropy",
    "LigerRMSNormFunction": "liger_kernel.transformers.rms_norm",
    "LigerSiLUMulFunction": "liger_kernel.transformers.swiglu",
}

pytestmark = pytest.mark.skipif(
    os.environ.get("LIGER_KERNEL_IMPL", "").strip().lower() != "ascend-tilelang",
    reason="TileLang backend selection tests require LIGER_KERNEL_IMPL=ascend-tilelang",
)


@pytest.fixture(autouse=True)
def _require_ascend950():
    import torch

    from liger_kernel.utils import is_npu_available

    if not is_npu_available() or not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("TileLang NPU kernels require Ascend 950")


def test_liger_kernel_impl_ascend_tilelang_routes():
    import liger_kernel.ops as ops
    import liger_kernel.ops.tilelang.ascend.ops as tilelang_ops

    for name in tilelang_ops.__all__:
        expected = getattr(tilelang_ops, name)
        assert getattr(ops, name) is expected, name
        assert expected.__module__.startswith(TILELANG_PREFIX + "ops."), name

    for name, module_path in TRANSFORMER_MODULES.items():
        assert getattr(importlib.import_module(module_path), name) is getattr(tilelang_ops, name)


def test_tilelang_functional_registration():
    import liger_kernel.functional  # noqa: F401

    from liger_kernel.backends.dispatch import resolve_impl

    for op in ("swiglu", "rms_norm", "rope", "cross_entropy", "fused_linear_cross_entropy"):
        impl = resolve_impl(op, requested="ascend-tilelang")
        assert impl.impl_name == "ascend-tilelang"
        assert impl.forward.__module__ == TILELANG_PREFIX + op
