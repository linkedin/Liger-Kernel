"""Verify real TileLang exports and dispatch with LIGER_KERNEL_IMPL=ascend-tilelang."""

import importlib
import os
import sys

from unittest import mock

import pytest

ASCEND_PREFIX = "liger_kernel.ops.backends._ascend."
TRANSFORMER_MODULES = {
    "LigerCrossEntropyFunction": "liger_kernel.transformers.cross_entropy",
    "LigerFusedLinearCrossEntropyFunction": "liger_kernel.transformers.fused_linear_cross_entropy",
    "LigerFusedMoEFunction": "liger_kernel.transformers.swiglu",
    "LigerRMSNormFunction": "liger_kernel.transformers.rms_norm",
    "LigerRopeFunction": "liger_kernel.transformers.functional",
    "LigerSiLUMulFunction": "liger_kernel.transformers.swiglu",
}


def test_tilelang_device_selection(monkeypatch):
    from liger_kernel.ops.backends import select_impl
    from liger_kernel.ops.backends._ascend import dispatch_common

    assert select_impl("npu").name == "ascend"
    assert select_impl("npu", explicit="ascend-tilelang").module_path == ASCEND_PREFIX + "ops.tilelang"

    capability = dispatch_common.ASCEND_TILELANG_CAPABILITY
    monkeypatch.setattr(dispatch_common, "is_npu_available", lambda: True)
    monkeypatch.setitem(sys.modules, "tilelang.ascend", None)
    with mock.patch.object(dispatch_common, "torch") as torch:
        assert "tilelang.ascend" in capability.reason_if_unsatisfied()
        torch.npu.get_device_name.assert_not_called()

        monkeypatch.setitem(sys.modules, "tilelang.ascend", mock.Mock())
        torch.npu.get_device_name.return_value = "Ascend910B3"
        assert "requires Ascend950" in capability.reason_if_unsatisfied()

        torch.npu.get_device_name.return_value = "Ascend950DT_9582"
        assert capability.is_satisfied()


@pytest.fixture
def _require_ascend950():
    if os.environ.get("LIGER_KERNEL_IMPL", "").strip().lower() != "ascend-tilelang":
        pytest.skip("TileLang backend selection tests require LIGER_KERNEL_IMPL=ascend-tilelang")

    import torch

    from liger_kernel.utils import is_npu_available

    if not is_npu_available() or not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("TileLang NPU kernels require Ascend 950")


def test_liger_kernel_impl_ascend_tilelang_routes(_require_ascend950):
    import liger_kernel.ops as ops
    import liger_kernel.ops.backends._ascend.ops.tilelang as tilelang_ops

    from liger_kernel.ops.backends._ascend import ops as triton_ops

    for name in tilelang_ops.__all__:
        expected = getattr(tilelang_ops, name)
        assert getattr(ops, name) is expected, name
        assert expected.__module__.startswith(ASCEND_PREFIX + "ops.tilelang."), name

    for name in set(triton_ops.__all__) - set(tilelang_ops.__all__):
        assert getattr(ops, name) is getattr(triton_ops, name), name

    for name, module_path in TRANSFORMER_MODULES.items():
        assert getattr(importlib.import_module(module_path), name) is getattr(tilelang_ops, name)


def test_tilelang_functional_registration(_require_ascend950):
    import liger_kernel.functional  # noqa: F401

    from liger_kernel.backends.dispatch import resolve_impl

    for op in ("swiglu", "rms_norm", "rope", "cross_entropy", "fused_linear_cross_entropy"):
        impl = resolve_impl(op, requested="ascend-tilelang")
        assert impl.impl_name == "ascend-tilelang"
        adapter = importlib.import_module(ASCEND_PREFIX + op)
        assert impl.forward is getattr(adapter, f"{op}_ascend_tilelang")
