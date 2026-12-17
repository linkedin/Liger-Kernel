"""``dispatch`` under ``torch.compile``: resolution must not break the graph.

CPU-only: toy ops registered with ``compile_traceable=True`` stand in for
traceable impls, and without it for opaque ones.
"""

from __future__ import annotations

import os
import sys

from typing import Iterator

import pytest
import torch

from liger_kernel.backends.capability import Capability
from liger_kernel.backends.dispatch import clear_available_cache
from liger_kernel.backends.dispatch import dispatch
from liger_kernel.backends.dispatch import set_impl
from liger_kernel.backends.registry import _REGISTRY
from liger_kernel.backends.registry import register_impl

dispatch_mod = sys.modules["liger_kernel.backends.dispatch"]


@pytest.fixture
def toy_op(request) -> Iterator[str]:
    op = f"toy_compile_{request.node.name}".replace("[", "_").replace("]", "_").replace("-", "_")
    saved_global = dispatch_mod._GLOBAL_IMPL
    env_key = f"LIGER_KERNEL_IMPL_{op.upper()}"
    torch._dynamo.reset()
    try:
        yield op
    finally:
        for key in [k for k in _REGISTRY if k[0] == op]:
            del _REGISTRY[key]
        clear_available_cache()
        os.environ.pop(env_key, None)
        set_impl(saved_global)
        torch._dynamo.reset()


class _Double(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, g):
        return g * 2


def _register(op, impl_name, scale, rank, **kw):
    kw.setdefault("compile_traceable", True)

    def fwd(x, *, mode=None):
        return _Double.apply(x) * (scale / 2)

    register_impl(op, impl_name=impl_name, capability=Capability(), preference_rank=rank, **kw)(fwd)


def _model(op):
    def f(x):
        return torch.sin(dispatch(op, x)).sum()

    return f


def test_traceable_impl_compiles_without_graph_break(toy_op):
    _register(toy_op, "nvidia-triton", 2.0, 50)
    x = torch.randn(4, 8, requires_grad=True)
    ref = _model(toy_op)(x)
    (gref,) = torch.autograd.grad(ref, x)

    out = torch.compile(_model(toy_op), fullgraph=True, backend="eager")(x)
    (g,) = torch.autograd.grad(out, x)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(g, gref)


def test_opaque_impl_keeps_graph_break(toy_op):
    _register(toy_op, "nvidia-cutedsl", 3.0, 10, compile_traceable=False)
    x = torch.randn(4, 8)
    with pytest.raises(Exception):
        torch.compile(_model(toy_op), fullgraph=True, backend="eager")(x)
    torch._dynamo.reset()
    out = torch.compile(_model(toy_op), backend="eager")(x)
    torch.testing.assert_close(out, torch.sin(x * 3).sum())


def _dynamo_guards_environ() -> bool:
    key = "LIGER_KERNEL_TEST_ENVIRON_GUARD"
    os.environ.pop(key, None)

    def f(x):
        return x * (2 if os.environ.get(key) else 3)

    cf = torch.compile(f, backend="eager")
    x = torch.ones(1)
    cf(x)
    os.environ[key] = "1"
    try:
        return bool(cf(x).item() == 2)
    finally:
        os.environ.pop(key, None)
        torch._dynamo.reset()


@pytest.mark.skipif(not _dynamo_guards_environ(), reason="this torch's Dynamo does not guard on os.environ reads")
def test_env_override_after_compile_is_honored(toy_op):
    _register(toy_op, "nvidia-triton", 2.0, 50)
    _register(toy_op, "other-triton", 5.0, 90)
    x = torch.randn(4, 8)
    f = torch.compile(_model(toy_op), backend="eager")
    torch.testing.assert_close(f(x), torch.sin(x * 2).sum())
    os.environ[f"LIGER_KERNEL_IMPL_{toy_op.upper()}"] = "other-triton"
    torch.testing.assert_close(f(x), torch.sin(x * 5).sum())


def test_set_impl_after_compile_is_honored(toy_op):
    _register(toy_op, "nvidia-triton", 2.0, 50)
    _register(toy_op, "other-triton", 5.0, 90)
    x = torch.randn(4, 8)
    f = torch.compile(_model(toy_op), backend="eager")
    torch.testing.assert_close(f(x), torch.sin(x * 2).sum())
    set_impl("other-triton")
    torch.testing.assert_close(f(x), torch.sin(x * 5).sum())
