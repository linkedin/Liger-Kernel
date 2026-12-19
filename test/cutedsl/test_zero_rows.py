"""Zero-row (M == 0) inputs on the nvidia-cutedsl backend (issue #1892)."""

import importlib
import itertools

import pytest
import torch

import liger_kernel.functional  # noqa: F401

from liger_kernel.backends import available_impls
from liger_kernel.backends import dispatch
from test.cutedsl.test_gap_ops import cuda_required
from test.cutedsl.test_gap_ops import skip_no_cutedsl

pytestmark = [cuda_required, skip_no_cutedsl]

N = 768
CUTEDSL = "nvidia-cutedsl"
TRITON = "nvidia-triton"
SHAPES = [(0, N), (0, 4, N), (2, 0, N)]
DTYPES = [torch.bfloat16, torch.float16, torch.float32]
CORE = [
    pytest.param(shape, dtype, (CUTEDSL, None)[i % 2], id=f"{shape}-{str(dtype)[6:]}-{(CUTEDSL, 'auto')[i % 2]}")
    for i, (shape, dtype) in enumerate(itertools.product(SHAPES, DTYPES))
]
# Pairwise cover of casting_mode x offset x in_place.
RMS_CONFIGS = [
    ("llama", 0.0, False),
    ("gemma", 1.0, False),
    ("none", 0.0, True),
    ("gemma", 0.0, True),
    ("llama", 1.0, True),
    ("none", 1.0, False),
]
# Pairwise cover of casting_mode x offset x in_place x backprop target.
FARN_CONFIGS = [
    ("llama", 0.0, False, "Y"),
    ("llama", 1.0, True, "S"),
    ("llama", 0.0, True, "both"),
    ("gemma", 1.0, True, "Y"),
    ("gemma", 0.0, False, "S"),
    ("gemma", 1.0, False, "both"),
    ("none", 0.0, True, "Y"),
    ("none", 1.0, False, "S"),
    ("none", 1.0, True, "both"),
]
ALL_OPS = ["rms_norm", "layer_norm", "fused_add_rms_norm", "swiglu", "geglu", "softmax", "kl_div"]

_cutedsl = "liger_kernel.ops.backends._cutedsl"


def _cutedsl_mod(name):
    return importlib.import_module(f"{_cutedsl}.{name}")


@pytest.fixture(autouse=True)
def _require_native_dispatch(monkeypatch):
    # Strict mode turns fallback into an error.
    monkeypatch.setenv("LIGER_KERNEL_STRICT", "1")


def _check_impl(op, impl, monkeypatch):
    if impl is None:
        for key in ("LIGER_KERNEL_IMPL", "LIGER_KERNEL_BACKEND"):
            monkeypatch.delenv(key, raising=False)
            monkeypatch.delenv(f"{key}_{op.upper()}", raising=False)
        assert available_impls(op)[0] == CUTEDSL, f"{op}: auto-select does not pick {CUTEDSL} here"


def _assert_same(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def _leaf(shape, dtype, requires_grad=True):
    return torch.randn(shape, device="cuda", dtype=dtype).requires_grad_(requires_grad)


def _strided_leaf(shape, dtype):
    # Non-contiguous view of an empty tensor: still reports is_contiguous().
    base = torch.empty(*shape[:-1], 2 * shape[-1], device="cuda", dtype=dtype)
    return base[..., ::2].detach().requires_grad_(True)


def _backward(outs):
    outs = [o for o in outs if o.requires_grad]
    torch.autograd.backward(outs, [torch.ones_like(o) for o in outs])


def _grads(tensors):
    return [t.grad for t in tensors]


def _run(op, impl, make_inputs, extra_args=(), select=lambda out: out):
    """Run ``op`` on fresh inputs, backprop through ``select(out)``, return (outs, grads)."""
    inputs = make_inputs()
    out = dispatch(op, *inputs, *extra_args, impl=impl)
    outs = out if isinstance(out, tuple) else (out,)
    picked = select(outs)
    if any(o.requires_grad for o in picked):
        _backward(picked)
    return outs, _grads(inputs)


def _assert_parity(op, impl, make_inputs, extra_args=(), select=lambda out: out):
    torch.manual_seed(0)
    outs_c, grads_c = _run(op, impl, make_inputs, extra_args, select)
    torch.manual_seed(0)
    outs_t, grads_t = _run(op, TRITON, make_inputs, extra_args, select)
    assert len(outs_c) == len(outs_t)
    for a, e in zip(outs_c, outs_t):
        _assert_same(a, e)
    for a, e in zip(grads_c, grads_t):
        _assert_same(a, e)
    return outs_c, grads_c


def _assert_zero_param_grad(param, n=N):
    assert param.grad is not None
    assert param.grad.shape == (n,) and param.grad.dtype == param.dtype
    assert torch.count_nonzero(param.grad) == 0


@pytest.mark.parametrize("casting_mode, offset, in_place", RMS_CONFIGS)
@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_rms_norm_zero_rows(shape, dtype, impl, casting_mode, offset, in_place, monkeypatch):
    _check_impl("rms_norm", impl, monkeypatch)

    def make():
        return _leaf(shape, dtype), _leaf((N,), dtype)

    (y,), (_, dw) = _assert_parity("rms_norm", impl, make, (1e-6, offset, casting_mode, in_place))
    assert y.shape == shape and y.dtype == dtype
    assert dw.shape == (N,) and dw.dtype == dtype and torch.count_nonzero(dw) == 0


@pytest.mark.parametrize("variant", ["no_weight", "frozen_weight", "gemma_fp32_weight"])
@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_rms_norm_zero_rows_variants(shape, dtype, impl, variant, monkeypatch):
    _check_impl("rms_norm", impl, monkeypatch)
    casting_mode = "gemma" if variant == "gemma_fp32_weight" else "llama"

    def make():
        x = _leaf(shape, dtype)
        if variant == "no_weight":
            return x, None
        if variant == "frozen_weight":
            return x, _leaf((N,), dtype, requires_grad=False)
        return x, _leaf((N,), torch.float32)

    def run(run_impl):
        torch.manual_seed(0)
        x, w = make()
        y = dispatch("rms_norm", x, w, 1e-6, 0.0, casting_mode, False, impl=run_impl)
        y.backward(torch.ones_like(y))
        return y, x.grad, w

    y_c, dx_c, w_c = run(impl)
    y_t, dx_t, w_t = run(TRITON)
    _assert_same(y_c, y_t)
    _assert_same(dx_c, dx_t)
    if variant == "no_weight":
        assert w_c is None
    elif variant == "frozen_weight":
        assert w_c.grad is None and w_t.grad is None
    else:
        _assert_same(w_c.grad, w_t.grad)
        _assert_zero_param_grad(w_c)


@pytest.mark.parametrize("params", ["trainable", "frozen", "no_grad"])
@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_layer_norm_zero_rows(shape, dtype, impl, params, monkeypatch):
    _check_impl("layer_norm", impl, monkeypatch)
    train_params = params == "trainable"

    def make():
        return _leaf(shape, dtype), _leaf((N,), dtype, train_params), _leaf((N,), dtype, train_params)

    if params == "no_grad":
        with torch.no_grad():
            (y,), _ = _assert_parity("layer_norm", impl, make, (1e-6,))
    else:
        (y,), (dx, dw, db) = _assert_parity("layer_norm", impl, make, (1e-6,))
        assert dx.shape == shape and dx.dtype == dtype
        if train_params:
            assert torch.count_nonzero(dw) == 0 and torch.count_nonzero(db) == 0
            assert dw.dtype == dtype and db.dtype == dtype
        else:
            assert dw is None and db is None
    assert y.shape == shape and y.dtype == dtype


@pytest.mark.parametrize("casting_mode, offset, in_place, target", FARN_CONFIGS)
@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_fused_add_rms_norm_zero_rows(shape, dtype, impl, casting_mode, offset, in_place, target, monkeypatch):
    _check_impl("fused_add_rms_norm", impl, monkeypatch)

    def make():
        return _leaf(shape, dtype), _leaf(shape, dtype), _leaf((N,), dtype)

    pick = {"Y": lambda o: o[:1], "S": lambda o: o[1:], "both": lambda o: o}[target]
    (y, s), (dx, dr, dw) = _assert_parity(
        "fused_add_rms_norm", impl, make, (1e-6, offset, casting_mode, in_place), select=pick
    )
    for t in (y, s, dx, dr):
        assert t.shape == shape and t.dtype == dtype
    assert dw.shape == (N,) and dw.dtype == dtype and torch.count_nonzero(dw) == 0


@pytest.mark.parametrize("gate, down", [(1.0, 1.0), (2.0, 0.5)])
@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_swiglu_zero_rows(shape, dtype, impl, gate, down, monkeypatch):
    _check_impl("swiglu", impl, monkeypatch)

    def make():
        return _leaf(shape, dtype), _leaf(shape, dtype)

    (c,), (da, db) = _assert_parity("swiglu", impl, make, (gate, down))
    for t in (c, da, db):
        assert t.shape == shape and t.dtype == dtype


@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_geglu_zero_rows(shape, dtype, impl, monkeypatch):
    _check_impl("geglu", impl, monkeypatch)

    def make():
        return _leaf(shape, dtype), _leaf(shape, dtype)

    (c,), (da, db) = _assert_parity("geglu", impl, make)
    for t in (c, da, db):
        assert t.shape == shape and t.dtype == dtype


@pytest.mark.parametrize("shape, dtype, impl", CORE)
def test_softmax_zero_rows(shape, dtype, impl, monkeypatch):
    _check_impl("softmax", impl, monkeypatch)

    def make():
        return (_leaf(shape, dtype),)

    (y,), (dx,) = _assert_parity("softmax", impl, make)
    assert y.shape == shape and dx.shape == shape and y.dtype == dtype and dx.dtype == dtype


# Pairwise cover of reduction x log_target x eps x target dtype.
KL_CONFIGS = [
    ("none", False, 1e-10, "same"),
    ("none", True, 1e-5, "fp32"),
    ("sum", False, 1e-5, "same"),
    ("sum", True, 1e-10, "fp32"),
    ("mean", False, 1e-10, "fp32"),
    ("mean", True, 1e-5, "same"),
    ("batchmean", False, 1e-5, "fp32"),
    ("batchmean", True, 1e-10, "same"),
]


@pytest.mark.parametrize("reduction, log_target, eps, target_dtype", KL_CONFIGS)
@pytest.mark.parametrize("impl", [CUTEDSL, None])
@pytest.mark.parametrize("dtype", DTYPES)
def test_kl_div_zero_rows(dtype, impl, reduction, log_target, eps, target_dtype, monkeypatch):
    _check_impl("kl_div", impl, monkeypatch)
    if reduction == "none":
        # CuTe DSL delegates reduction="none" to Triton.
        monkeypatch.setenv("LIGER_KERNEL_STRICT", "0")
    t_dtype = dtype if target_dtype == "same" else torch.float32

    def run(run_impl):
        torch.manual_seed(0)
        y_pred = _leaf((0, N), dtype)
        y_true = _leaf((0, N), t_dtype, requires_grad=False)
        loss = dispatch("kl_div", y_pred, y_true, reduction, log_target, eps, impl=run_impl)
        loss.backward(2 * torch.ones_like(loss))
        return loss, y_pred.grad

    loss_c, dx_c = run(impl)
    loss_t, dx_t = run(TRITON)
    _assert_same(loss_c, loss_t)
    _assert_same(dx_c, dx_t)
    assert loss_c.dtype == torch.float32
    if reduction == "none":
        assert loss_c.shape == (0, N)
    else:
        assert loss_c.shape == ()
        if reduction == "sum":
            assert loss_c.item() == 0.0
        else:
            assert torch.isnan(loss_c)
    assert dx_c.shape == (0, N) and dx_c.dtype == dtype


def _op_case(op, shape, dtype, leaf):
    """(make_inputs, extra_args) for a default call of ``op``."""
    if op == "kl_div":
        shape = (0, N)
        return (lambda: (leaf(shape, dtype), leaf(shape, dtype).detach())), ("batchmean", False, 1e-10)
    if op == "rms_norm":
        return (lambda: (leaf(shape, dtype), _leaf((N,), dtype))), (1e-6,)
    if op == "layer_norm":
        return (lambda: (leaf(shape, dtype), _leaf((N,), dtype), _leaf((N,), dtype))), (1e-6,)
    if op == "fused_add_rms_norm":
        return (lambda: (leaf(shape, dtype), leaf(shape, dtype), _leaf((N,), dtype))), (1e-6,)
    if op in ("swiglu", "geglu"):
        return (lambda: (leaf(shape, dtype), leaf(shape, dtype))), ()
    return (lambda: (leaf(shape, dtype),)), ()


_STRIDED_CASES = [(op, shape) for op in ALL_OPS for shape in ([(0, N)] if op == "kl_div" else SHAPES)]


@pytest.mark.parametrize("op, shape", _STRIDED_CASES)
def test_zero_rows_strided_view(op, shape):
    make, extra = _op_case(op, shape, torch.bfloat16, _strided_leaf)
    assert make()[0].stride()[-1] == 2
    _assert_parity(op, CUTEDSL, make, extra)


_COMPILE_GETTERS = [
    ("_cute_lib.rmsnorm_fwd", "_compile_fwd"),
    ("rms_norm", "_get_bwd_kernel"),
    ("layer_norm", "_get_bwd_kernel"),
] + [(m, g) for m in ("swiglu", "geglu", "softmax", "kl_div") for g in ("_get_fwd_kernel", "_get_bwd_kernel")]


def _refuse(*args, **kwargs):
    raise AssertionError("zero-row input reached a CuTe DSL compile/launch")


@pytest.mark.parametrize("op", ALL_OPS)
def test_zero_rows_never_compile_or_launch(op, monkeypatch):
    for mod, getter in _COMPILE_GETTERS:
        monkeypatch.setattr(_cutedsl_mod(mod), getter, _refuse)
    make, extra = _op_case(op, (0, N), torch.bfloat16, _leaf)
    _run(op, CUTEDSL, make, extra)


@pytest.mark.parametrize("op", ALL_OPS)
def test_zero_rows_strict_mode_native(op):
    make, extra = _op_case(op, (0, N), torch.bfloat16, _leaf)
    _run(op, CUTEDSL, make, extra)


def _empty(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, device="cuda", dtype=dtype)


def _assert_fp32_zeros(t):
    assert t.shape == (N,) and t.dtype == torch.float32 and torch.count_nonzero(t) == 0


@pytest.mark.parametrize(
    "has_weight, in_place, with_ds",
    [(True, False, False), (False, False, False), (True, True, False), (True, False, True)],
)
def test_rms_norm_backward_zero_rows_direct(has_weight, in_place, with_ds, monkeypatch):
    # A one-block launch would also return zeros.
    rms_norm = _cutedsl_mod("rms_norm")
    monkeypatch.setattr(rms_norm, "_get_bwd_kernel", _refuse)
    # Empty views have a null data_ptr() even when their storage is allocated.
    dy = _empty(1, 4, N)[:0]
    w = _empty(N) if has_weight else None
    ds = _empty(1, N)[:0] if with_ds else None
    ds_version = ds._version if with_ds else None
    dx, dw = rms_norm._rms_norm_cutedsl_backward(
        dy, _empty(0, N), w, _empty(0, dtype=torch.float32), in_place, 0, ds=ds
    )
    assert dx.shape == dy.shape and dx.dtype == dy.dtype
    dx_ptr = dx.untyped_storage().data_ptr()
    if in_place:
        assert dx_ptr == dy.untyped_storage().data_ptr()
    else:
        assert dx_ptr != dy.untyped_storage().data_ptr()
    if with_ds:
        assert dx_ptr != ds.untyped_storage().data_ptr()
        assert ds._version == ds_version
        assert not ds.requires_grad and ds.grad is None
    if has_weight:
        _assert_fp32_zeros(dw)
    else:
        assert dw is None


@pytest.mark.parametrize("has_bias", [True, False])
def test_layer_norm_backward_zero_rows_direct(has_bias, monkeypatch):
    layer_norm = _cutedsl_mod("layer_norm")
    monkeypatch.setattr(layer_norm, "_get_bwd_kernel", _refuse)
    dy = _empty(0, 4, N)
    rstat = _empty(0, dtype=torch.float32)
    bias = _empty(N) if has_bias else None
    dx, dw, db = layer_norm._layer_norm_cutedsl_backward(dy, _empty(0, N), _empty(N), bias, rstat, rstat)
    assert dx.shape == dy.shape and dx.dtype == dy.dtype
    _assert_fp32_zeros(dw)
    if has_bias:
        _assert_fp32_zeros(db)
    else:
        assert db is None


@pytest.mark.parametrize("op", ["swiglu", "geglu"])
def test_glu_backward_zero_rows_direct(op):
    mod = _cutedsl_mod(op)
    dc, a, b = _empty(0, 4, N), _empty(0, 4, N), _empty(0, 4, N)
    if op == "swiglu":
        da, db = mod._swiglu_cutedsl_backward(dc, a, b, 2.0, 0.5)
    else:
        da, db = mod._geglu_cutedsl_backward(dc, a, b)
    for t in (da, db):
        assert t.shape == dc.shape and t.dtype == dc.dtype


def test_softmax_backward_zero_rows_direct():
    dy = _empty(0, 4, N)
    dx = _cutedsl_mod("softmax")._softmax_cutedsl_backward(dy, _empty(0, 4, N))
    assert dx.shape == dy.shape and dx.dtype == dy.dtype


@pytest.mark.parametrize("reduction", ["sum", "mean", "batchmean"])
def test_kl_div_backward_zero_rows_direct(reduction):
    y_true = _empty(0, N, dtype=torch.float32)
    grad_output = torch.tensor(2.0, device="cuda")
    dx = _cutedsl_mod("kl_div")._kl_div_cutedsl_backward(y_true, grad_output, False, reduction)
    assert dx.shape == (0, N) and dx.dtype == torch.float32


@pytest.mark.parametrize("op", ["layer_norm", "fused_add_rms_norm"])
def test_wide_hidden_no_grad_band_zero_rows(op):
    n = 16384
    x = _empty(0, n)
    if op == "layer_norm":
        args = (x, _leaf((n,), torch.bfloat16, False), _leaf((n,), torch.bfloat16, False), 1e-6)
    else:
        args = (x, _empty(0, n), _leaf((n,), torch.bfloat16, False), 1e-6)
    with torch.no_grad():
        out = dispatch(op, *args, impl=CUTEDSL)
        ref = dispatch(op, *args, impl=TRITON)
    outs = out if isinstance(out, tuple) else (out,)
    refs = ref if isinstance(ref, tuple) else (ref,)
    assert len(outs) == len(refs)
    for a, e in zip(outs, refs):
        _assert_same(a, e)
        assert a.shape == (0, n) and a.dtype == torch.bfloat16
