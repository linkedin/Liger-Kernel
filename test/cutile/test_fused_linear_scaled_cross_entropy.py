"""cuTile-specific tests for the fused linear scaled cross-entropy op.

These were split out of ``test/transformers/test_fused_linear_scaled_cross_entropy.py``
(which keeps the backend-agnostic frontend/dispatcher tests). Every test here is gated
on ``LIGER_KERNEL_IMPL=cutile`` and CUDA, so the suite is a no-op unless the cuTile
backend is actively selected. Run it via::

    LIGER_KERNEL_IMPL=cutile pytest test/cutile/test_fused_linear_scaled_cross_entropy.py -v

The cuTile results are compared against the pure-torch ``_FusedLinearPPOFallbackFunction``
loaded directly from the frontend module (via ``_FRONTEND``), so the reference does not
depend on which backend is active.
"""

import importlib.util
import os

from pathlib import Path

import pytest
import torch

_FRONTEND_PATH = (
    Path(__file__).resolve().parents[2] / "src" / "liger_kernel" / "ops" / "fused_linear_scaled_cross_entropy.py"
)
_SPEC = importlib.util.spec_from_file_location("_fused_linear_scaled_cross_entropy_frontend", _FRONTEND_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_FRONTEND = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FRONTEND)

_CUTILE_ENABLED = os.environ.get("LIGER_KERNEL_IMPL", "").strip().lower() == "cutile"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
@pytest.mark.parametrize(
    ("shape", "dtype", "atol", "rtol"),
    [
        ((17, 31, 257), torch.float32, 6e-5, 6e-5),
        ((1025, 64, 131072), torch.bfloat16, 8e-2, 5e-2),
    ],
    ids=["fp32-ragged", "bf16-multichunk"],
)
@pytest.mark.parametrize("accum_dtype", [None, torch.float32])
def test_cutile_matches_verl_fallback_forward_and_combined_backward(shape, dtype, atol, rtol, accum_dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is not supported")

    from liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyFunction

    torch.manual_seed(42)
    token_count, hidden_size, vocab_size = shape
    temperature = 0.8
    target = torch.randint(vocab_size, (token_count,), device="cuda", dtype=torch.int64)
    target[::11] = -100
    grad_nll = torch.randn(token_count, device="cuda", dtype=torch.float32)
    grad_entropy = torch.randn(token_count, device="cuda", dtype=torch.float32)

    actual_input = (torch.randn(token_count, hidden_size, device="cuda", dtype=dtype) * 0.25).requires_grad_(True)
    actual_weight = (
        torch.randn(vocab_size, hidden_size, device="cuda", dtype=dtype) / hidden_size**0.5
    ).requires_grad_(True)
    actual_nll, actual_entropy = LigerFusedLinearScaledCrossEntropyFunction.apply(
        actual_input,
        actual_weight,
        target,
        temperature,
        -100,
        3,
        True,
        None,
        accum_dtype,
    )
    torch.autograd.backward((actual_nll, actual_entropy), (grad_nll, grad_entropy))

    expected_input = actual_input.detach().clone().requires_grad_(True)
    expected_weight = actual_weight.detach().clone().requires_grad_(True)
    expected_nll, expected_entropy = _FRONTEND._FusedLinearPPOFallbackFunction.apply(
        expected_input,
        expected_weight,
        target,
        temperature,
        -100,
        True,
        None,
        accum_dtype,
    )
    torch.autograd.backward((expected_nll, expected_entropy), (grad_nll, grad_entropy))

    torch.testing.assert_close(actual_nll, expected_nll, atol=atol, rtol=rtol)
    assert actual_entropy.dtype == torch.float32
    torch.testing.assert_close(actual_entropy, expected_entropy, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual_weight.grad, expected_weight.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
@pytest.mark.parametrize("output", ["nll", "entropy"])
def test_cutile_supports_single_output_backward(output):
    from liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyFunction

    torch.manual_seed(43)
    token_count, hidden_size, vocab_size = 19, 33, 259
    target = torch.randint(vocab_size, (token_count,), device="cuda", dtype=torch.int64)
    target[::5] = -100
    grad_output = torch.randn(token_count, device="cuda")

    actual_input = (torch.randn(token_count, hidden_size, device="cuda") * 0.25).requires_grad_(True)
    actual_weight = (torch.randn(vocab_size, hidden_size, device="cuda") / hidden_size**0.5).requires_grad_(True)
    actual_nll, actual_entropy = LigerFusedLinearScaledCrossEntropyFunction.apply(
        actual_input,
        actual_weight,
        target,
        1.2,
        -100,
        2,
        True,
    )
    (actual_nll if output == "nll" else actual_entropy).backward(grad_output)

    expected_input = actual_input.detach().clone().requires_grad_(True)
    expected_weight = actual_weight.detach().clone().requires_grad_(True)
    expected_nll, expected_entropy = _FRONTEND._FusedLinearPPOFallbackFunction.apply(
        expected_input,
        expected_weight,
        target,
        1.2,
        -100,
        True,
    )
    (expected_nll if output == "nll" else expected_entropy).backward(grad_output)

    torch.testing.assert_close(actual_input.grad, expected_input.grad, atol=6e-5, rtol=6e-5)
    torch.testing.assert_close(actual_weight.grad, expected_weight.grad, atol=6e-5, rtol=6e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
@pytest.mark.parametrize(
    ("token_count", "vocab_size", "element_size", "expected"),
    [
        (4096, 131072, 2, 1024),
        (1025, 131072, 2, 513),
        (2500, 100000, 2, 1250),
        (5000, 131072, 2, 1024),
    ],
)
def test_cutile_token_chunk_size_balances_small_tails(token_count, vocab_size, element_size, expected):
    from liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy import _calculate_token_chunk_size

    assert _calculate_token_chunk_size(token_count, vocab_size, element_size) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
@pytest.mark.parametrize(
    ("architecture", "token_count", "vocab_size", "element_size", "expected_mb"),
    [
        ("hopper", 4096, 131072, 2, 256),
        ("blackwell", 4096, 131072, 2, 512),
        ("blackwell_ultra", 4096, 131072, 2, 512),
        ("blackwell", 2048, 131072, 2, 256),
        ("blackwell", 4096, 65536, 2, 256),
        ("blackwell", 4096, 131072, 4, 256),
    ],
)
def test_cutile_selects_workspace_by_architecture(
    monkeypatch,
    architecture,
    token_count,
    vocab_size,
    element_size,
    expected_mb,
):
    import liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy as scaled_ce

    monkeypatch.delenv(scaled_ce._WORKSPACE_MB_ENV, raising=False)
    monkeypatch.setattr(scaled_ce, "infer_device_arch", lambda _: architecture)

    actual = scaled_ce._select_logits_workspace_bytes(0, token_count, vocab_size, element_size)
    assert actual == expected_mb * scaled_ce._MIB


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
def test_cutile_workspace_override(monkeypatch):
    import liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy as scaled_ce

    monkeypatch.setenv(scaled_ce._WORKSPACE_MB_ENV, "1024")
    workspace_bytes = scaled_ce._select_logits_workspace_bytes(0, 4096, 131072, 2)

    assert workspace_bytes == 1024 * scaled_ce._MIB
    assert scaled_ce._calculate_token_chunk_size(4096, 131072, 2, workspace_bytes) == 4096


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
@pytest.mark.parametrize("value", ["invalid", "0", "-1"])
def test_cutile_rejects_invalid_workspace_override(monkeypatch, value):
    import liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy as scaled_ce

    monkeypatch.setenv(scaled_ce._WORKSPACE_MB_ENV, value)
    with pytest.raises(ValueError, match=scaled_ce._WORKSPACE_MB_ENV):
        scaled_ce._select_logits_workspace_bytes(0, 4096, 131072, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuTile requires CUDA")
@pytest.mark.skipif(not _CUTILE_ENABLED, reason="requires LIGER_KERNEL_IMPL=cutile")
def test_cutile_rejects_out_of_range_target():
    from liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyFunction

    _input = torch.randn(2, 8, device="cuda")
    weight = torch.randn(16, 8, device="cuda")
    target = torch.tensor([0, 16], device="cuda", dtype=torch.int64)

    with pytest.raises(ValueError, match=r"outside \[0, 16\)"):
        LigerFusedLinearScaledCrossEntropyFunction.apply(_input, weight, target)


@pytest.mark.skipif(not torch.cuda.is_available() or not _CUTILE_ENABLED, reason="requires cuTile on CUDA")
@pytest.mark.parametrize("rowwise", [False, True], ids=["shared", "per-token"])
@pytest.mark.parametrize("combined", [False, True], ids=["selected-only", "combined"])
def test_selected_queries_match_torch(monkeypatch, request, rowwise, combined):
    from liger_kernel.ops.cutile.ops import fused_linear_scaled_cross_entropy as op

    # Exercise two full chunks and a tail, with the same ID repeated within each row.
    monkeypatch.setattr(op, "_calculate_token_chunk_size", lambda *args: 3)
    previous_precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(previous_precision))
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(51)
    m, d, v = 7, 16, 37
    x = torch.randn(m, d, device="cuda", requires_grad=True)
    w = torch.randn(v, d, device="cuda", requires_grad=True)
    target = torch.arange(m, device="cuda")
    target[3] = -100
    ids = torch.tensor([0, 5, 5, v - 1], device="cuda")
    if rowwise:
        ids = (ids[:, None] + torch.arange(m, device="cuda")).remainder(v).T
    outputs = op.LigerFusedLinearScaledCrossEntropyFunction.apply(
        x, w, target, temperature=1.3, return_entropy=combined, selected_token_ids=ids
    )
    lp = ((x @ w.T) / 1.3).log_softmax(-1)
    ignored = target == -100
    selected = lp.gather(1, ids.expand(m, -1)).masked_fill(ignored[:, None], 0)
    nll = -lp.gather(1, target.clamp_min(0)[:, None]).flatten().masked_fill(ignored, 0)
    entropy = -(lp.exp() * lp).sum(-1).masked_fill(ignored, 0)
    expected = (nll, entropy, selected) if combined else (nll, selected)
    for actual, reference in zip(outputs, expected):
        torch.testing.assert_close(actual, reference, atol=6e-5, rtol=6e-5)
    used = outputs if combined else outputs[-1:]
    upstream = tuple(torch.randn_like(o) for o in used)
    actual_grads = torch.autograd.grad(used, (x, w), upstream)
    expected_grads = torch.autograd.grad(expected if combined else expected[-1:], (x, w), upstream)
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, atol=6e-5, rtol=6e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not _CUTILE_ENABLED, reason="requires cuTile on CUDA")
def test_bf16_per_token_queries_across_vocab_blocks(monkeypatch):
    from liger_kernel.ops.cutile.ops import fused_linear_scaled_cross_entropy as op
    from liger_kernel.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyFunction

    if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("cuTile scaled CE frontend dispatch requires a supported compute capability")
    monkeypatch.setenv("LIGER_ENABLE_CUTILE_SCALED_CE", "1")
    torch.manual_seed(52)
    vocab = 4099
    boundary = op._select_cross_entropy_block_size(vocab)
    assert 0 < boundary < vocab - 1
    ids = torch.tensor(
        [[0, boundary - 1, boundary, boundary], [vocab - 1, boundary - 1, boundary - 1, 0]], device="cuda"
    )
    x = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = (torch.randn(vocab, 32, device="cuda", dtype=torch.bfloat16) * 0.125).requires_grad_()
    _, selected = LigerFusedLinearScaledCrossEntropyFunction.apply(
        x, w, ids[:, 0], temperature=1.3, selected_token_ids=ids
    )
    assert isinstance(selected.grad_fn, op._LigerFusedLinearScaledCrossEntropyCuTileFunction._backward_cls)
    reference = ((x.float() @ w.float().T) / 1.3).log_softmax(-1).gather(1, ids)
    torch.testing.assert_close(selected, reference, atol=0.02, rtol=0.001)
    upstream = torch.tensor([[1.0, -0.5, 0.75, 0.5], [-0.5, 1.0, 0.5, -0.75]], device="cuda")
    actual_grads = torch.autograd.grad(selected, (x, w), upstream)
    expected_grads = torch.autograd.grad(reference, (x, w), upstream)
    for actual, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available() or not _CUTILE_ENABLED, reason="requires cuTile on CUDA")
@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ([[0], [1], [2]], "one row per token"),
        ([[[0]], [[1]]], "one row per token"),
        ([[0, 1], [-1, 2]], r"must be in \[0, 16\)"),
        ([[0, 1], [2, 16]], r"must be in \[0, 16\)"),
    ],
    ids=["extra-row", "three-dimensional", "negative-id", "id-equal-to-vocab"],
)
def test_rejects_invalid_per_token_queries(ids, message):
    from liger_kernel.ops.cutile.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyFunction

    x = torch.randn(2, 8, device="cuda")
    w = torch.randn(16, 8, device="cuda")
    target = torch.tensor([0, 1], device="cuda")
    with pytest.raises(ValueError, match=message):
        LigerFusedLinearScaledCrossEntropyFunction.apply(
            x, w, target, selected_token_ids=torch.tensor(ids, device="cuda")
        )
