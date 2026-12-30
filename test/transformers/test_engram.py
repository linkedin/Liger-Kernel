import copy
import importlib.util
import math

from unittest.mock import patch

import pytest
import torch

from test.utils import get_qwen4_exp_mini_config
from test.utils import infer_device
from test.utils import set_seed

from liger_kernel.ops import engram as engram_ops
from liger_kernel.ops.engram import _EngramValueNorm
from liger_kernel.ops.engram import _gate
from liger_kernel.transformers.functional import liger_ngram_hash

device = infer_device()

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="Requires NVIDIA CUDA"
)


def norm(x, weight):
    groups = x.float().unflatten(-1, (4, -1))
    unit = groups * torch.rsqrt(groups.square().mean(-1, True) + 1e-6)
    return (unit.flatten(-2) * (1 + weight.float())).to(x.dtype)


@pytest.mark.parametrize("branch", [0, 1])
@pytest.mark.parametrize("width,length", [(256, 17), (2048, 8192)])
def test_prepare_single_output(branch, width, length):
    torch.manual_seed(772)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    v = rand(1, length, width)
    gate = rand(1, length, 4, 1)
    weight = rand(4 * width)
    mask = torch.randint(2, (1, length), device="cuda").bool()
    args = (v, gate, weight)
    actual = _EngramValueNorm.apply(*args, mask, 1e-6)[branch]
    raw = (gate * v.unsqueeze(-2)).flatten(-2)
    expected = (norm(raw, weight) if branch else raw) * mask[..., None]
    grad = torch.randn_like(actual)

    def backward(y):
        return torch.autograd.grad(y, args, grad, allow_unused=True)

    torch.testing.assert_close(backward(actual), backward(expected), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("b,s,h", [(1, 769, 2048), (1, 769, 2049), (2, 513, 2560)])
def test_tiled_reductions(dtype, b, s, h):
    # Cover a short final tile, odd stream width and tiles spanning batches.
    torch.manual_seed(17)
    v = torch.randn(b, s, h, device="cuda", dtype=dtype)
    g = torch.randn(b, s, 4, 1, device="cuda", dtype=dtype)
    raw = g * v.unsqueeze(-2)
    x = torch.empty_like(raw.flatten(-2))
    rstd = torch.rsqrt(raw.float().square().mean(-1, True) + 1e-6)
    assert torch.equal(engram_ops._inverse_rms(x, 1e-6, v, g), rstd)
    assert torch.equal(x, raw.flatten(-2))
    assert torch.equal(engram_ops._inverse_rms(x, 1e-6), rstd)

    k, w = torch.randn_like(x), torch.randn(4 * h, device="cuda", dtype=dtype)
    expected = (norm(x, w) * norm(k, w)).unflatten(-1, (4, h)).sum(-1, True)
    assert torch.equal(engram_ops._GroupedRMSNormDot.apply(x, k, w, w, 1e-6, 1e-6), expected)


@pytest.mark.parametrize("width", [2048, 2560])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_cancellation(width, dtype):
    torch.manual_seed(772)
    half = torch.randn(1, 128, 4, width // 2, device="cuda")
    key = torch.randn_like(half)
    q = torch.cat((half, half), -1)
    k = torch.cat((key, -key), -1)
    k[..., 0] += torch.logspace(-7, -3, 128, device="cuda")[None, :, None]
    q, k = [x.flatten(-2).to(dtype).requires_grad_() for x in (q, k)]
    w = torch.zeros(4 * width, device="cuda", dtype=dtype)
    score = (norm(q, w) * norm(k, w)).unflatten(-1, (4, width)).sum(-1, True) / math.sqrt(width)
    expected = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
    actual = _gate(q, k, w, w, 1e-6, 1e-6)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    flat = (score.abs() < 1e-6).expand(-1, -1, -1, width).flatten(-2)
    assert flat.any() and (~flat).any()
    for dx, ref in zip(torch.autograd.grad(actual.sum(), (q, k)), torch.autograd.grad(expected.sum(), (q, k))):
        assert not dx[flat].count_nonzero()
        assert torch.equal(dx == 0, ref == 0)


def test_prepare_inductor_preserves_residual_gradient():
    # The raw output must contribute its upstream gradient to the joint VJP.
    # A flattened view inside the custom Function used to lose this branch.
    from liger_kernel.ops.engram import _CausalDepthwiseConvSiLU

    def tail(value, gate, norm_weight, conv_weight):
        raw, normalized = _EngramValueNorm.apply(value, gate, norm_weight, None, 1e-6)
        return _CausalDepthwiseConvSiLU.apply(raw, normalized, conv_weight, 3)

    torch.manual_seed(477)
    opts = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    args = (
        torch.randn(1, 128, 2048, **opts),
        torch.rand(1, 128, 4, 1, **opts),
        torch.randn(8192, **opts),
        torch.zeros(8192, 1, 4, **opts),
    )
    dy = torch.randn(1, 128, 8192, device="cuda", dtype=torch.bfloat16)

    def run(fn):
        out = fn(*args)
        return out, torch.autograd.grad(out, args, dy)

    expected = run(tail)
    assert expected[1][0].count_nonzero()
    torch.testing.assert_close(run(torch.compile(tail, fullgraph=True)), expected)


def test_gate_exact_signed_clamp(monkeypatch):
    from liger_kernel.ops.engram import _GroupedRMSNormDot

    # Width one keeps the scale exactly one at the clamp boundary.
    limit = torch.tensor(1e-6)
    below = torch.nextafter(limit, torch.zeros_like(limit))
    above = torch.nextafter(limit, torch.ones_like(limit))
    score = torch.stack((-above, -limit, -below, limit * 0, below, limit, above)).requires_grad_()
    monkeypatch.setattr(_GroupedRMSNormDot, "apply", lambda *_: score)
    gate = _gate(torch.empty(4), None, None, None, None, None)
    slope = torch.autograd.grad(gate.sum(), score)[0]
    assert gate[3] == 0.5
    # The subgradient at equality depends on the installed PyTorch version.
    expected = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
    torch.testing.assert_close(gate, expected, rtol=0, atol=0)
    torch.testing.assert_close(slope, torch.autograd.grad(expected.sum(), score)[0], rtol=0, atol=0)
    assert torch.all(slope[score.abs() > limit] > 0)
    assert torch.all(slope[score.abs() < limit] == 0)


def ngram_hash_ref(shifted_ids, multipliers, vocab_sizes, offsets):
    ngram_size = shifted_ids.shape[-1]
    n_heads = vocab_sizes.numel()
    heads_per_ngram = n_heads // (ngram_size - 1)
    blocks = []
    for current_ngram_size in range(2, ngram_size + 1):
        mixed_ids = shifted_ids[..., 0] * multipliers[0]
        for position in range(1, current_ngram_size):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted_ids[..., position] * multipliers[position])
        start = (current_ngram_size - 2) * heads_per_ngram
        end = start + heads_per_ngram
        blocks.append(mixed_ids.unsqueeze(-1).remainder(vocab_sizes[start:end]) + offsets[start:end])
    return torch.cat(blocks, dim=-1)


def qwen4_exp_eos_aware_ngram_hash_ref(previous_context, input_ids, multipliers, vocab_sizes, offsets, eos_token_id):
    token_history = torch.cat([previous_context, input_ids], dim=-1)
    positions = torch.arange(token_history.shape[1], device=token_history.device, dtype=torch.long)
    eos_positions = torch.where(token_history == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [eos_positions.new_full((token_history.shape[0], 1), -1), previous_eos_inclusive[:, :-1]], dim=1
    )
    position_in_segment = positions.unsqueeze(0) - (previous_eos + 1)
    shifted_tokens = []
    for shift in range(previous_context.shape[1] + 1):
        source_positions = positions - shift
        gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(token_history.shape[0], -1)
        shifted = token_history.gather(dim=1, index=gather_positions)
        valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
        shifted_tokens.append(torch.where(valid, shifted, eos_token_id))
    shifted_tokens = torch.stack(shifted_tokens, dim=-1)[:, -input_ids.shape[1] :]
    return ngram_hash_ref(shifted_tokens, multipliers, vocab_sizes, offsets)


@pytest.mark.parametrize(
    "shape, ngram_size, heads_per_ngram",
    [((2, 17), 2, 4), ((3, 11), 4, 3), ((2, 65), 4, 3)],
)
def test_ngram_hash(shape, ngram_size, heads_per_ngram):
    set_seed(42)
    n_heads = (ngram_size - 1) * heads_per_ngram
    input_ids = torch.randint(0, 248320, shape, device=device, dtype=torch.long)
    previous_context = torch.randint(0, 248320, (shape[0], ngram_size - 1), device=device, dtype=torch.long)
    eos_token_id = 2
    input_ids[:, ::5] = eos_token_id
    previous_context[:, 0] = eos_token_id
    multipliers = torch.tensor(
        [922337203685477 // (index + 1) | 1 for index in range(ngram_size)], device=device, dtype=torch.long
    )
    vocab_sizes = torch.arange(1009, 1009 + n_heads, device=device, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, device=device, dtype=torch.long), vocab_sizes.cumsum(0)[:-1]])

    output = liger_ngram_hash(
        previous_context,
        input_ids,
        multipliers,
        vocab_sizes,
        offsets,
        eos_token_id,
    )
    reference = qwen4_exp_eos_aware_ngram_hash_ref(
        previous_context,
        input_ids,
        multipliers,
        vocab_sizes,
        offsets,
        eos_token_id,
    )
    assert output.dtype == torch.long
    assert torch.equal(output, reference)
    if ngram_size == 2:
        for tokens in (input_ids, input_ids[:, :0]):
            metadata = (multipliers, vocab_sizes, offsets)
            for i, tensor in enumerate(metadata):
                with pytest.raises(ValueError, match="one-dimensional"):
                    liger_ngram_hash(
                        previous_context, tokens, *metadata[:i], tensor[:, None], *metadata[i + 1 :], eos_token_id
                    )


def test_ngram_hash_rejects_rocm_explicitly(monkeypatch):
    monkeypatch.setattr(engram_ops, "is_hip", lambda: True)
    token_ids = torch.tensor([[1, 2]], device=device, dtype=torch.long)
    metadata = torch.tensor([3, 5], device=device, dtype=torch.long)
    with pytest.raises(ValueError, match="ROCm is not supported"):
        engram_ops.ngram_hash(
            token_ids[:, :1],
            token_ids,
            metadata,
            metadata,
            metadata,
            eos_token_id=2,
        )


def test_ngram_hash_default_fullgraph_and_cuda_graph():
    set_seed(42)
    shape = (2, 17)
    ngram_size = 4
    n_heads = 9
    input_ids = torch.randint(0, 248320, shape, device=device, dtype=torch.long)
    previous_context = torch.randint(0, 248320, (shape[0], ngram_size - 1), device=device, dtype=torch.long)
    input_ids[:, ::5] = 2
    previous_context[:, 0] = 2
    multipliers = torch.tensor(
        [922337203685477 // (index + 1) | 1 for index in range(ngram_size)], device=device, dtype=torch.long
    )
    vocab_sizes = torch.arange(1009, 1009 + n_heads, device=device, dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, device=device, dtype=torch.long), vocab_sizes.cumsum(0)[:-1]])
    args = (previous_context, input_ids, multipliers, vocab_sizes, offsets, 2)
    expected = qwen4_exp_eos_aware_ngram_hash_ref(*args)

    torch.compiler.reset()
    compiled = torch.compile(liger_ngram_hash, fullgraph=True)
    assert torch.equal(compiled(*args), expected)
    torch.compiler.reset()

    static_args = tuple(value.clone() if isinstance(value, torch.Tensor) else value for value in args)
    liger_ngram_hash(*static_args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = liger_ngram_hash(*static_args)

    replay_previous = torch.randint_like(previous_context, low=0, high=248320)
    replay_input = torch.randint_like(input_ids, low=0, high=248320)
    replay_previous[:, 1] = 2
    replay_input[:, ::4] = 2
    replay_expected = qwen4_exp_eos_aware_ngram_hash_ref(
        replay_previous,
        replay_input,
        multipliers,
        vocab_sizes,
        offsets,
        2,
    )
    static_args[0].copy_(replay_previous)
    static_args[1].copy_(replay_input)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, replay_expected)


@pytest.mark.skipif(importlib.util.find_spec("transformers.models.qwen4_exp") is None, reason="Qwen4Exp unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("freeze_embedding", [False, True])
def test_engram_layer(dtype, freeze_embedding, qwen4_exp_globals):
    from liger_kernel.transformers import engram
    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen4_exp

    config = get_qwen4_exp_mini_config(
        vocab_size=128,
        num_hidden_layers=2,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        ngram_vocab_size_base=127,
        make_ngram_vocab_size_divisible_by=512,
    )
    model = qwen4_exp_globals.Qwen4ExpForCausalLM(config)
    layer = model.model.layers[1].ple.cuda().to(dtype)
    if freeze_embedding:
        layer.ple_embedding.ngram_embedding.weight.requires_grad_(False)
    reference = copy.deepcopy(layer)
    apply_liger_kernel_to_qwen4_exp(model=model)
    ids = torch.tensor([[3, 5, 3, 5, 2, 3, 5, 3, 5]], device="cuda")
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, -2:] = False
    x = torch.randn(
        1, ids.size(1), config.hc_count * config.hidden_size, device="cuda", dtype=dtype, requires_grad=True
    )
    expected = reference(x, ids, None, conv_mask=mask)
    with patch.object(engram, "_engram_core", wraps=engram._engram_core) as core:
        actual = layer(x, ids, None, conv_mask=mask, accum_dtype=torch.float32)
    core.assert_called_once()
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, ids, None, conv_mask=mask), expected)
    if dtype == torch.bfloat16:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)

    def gradients(output, module):
        trainable = (p for p in module.parameters() if p.requires_grad)
        return torch.autograd.grad(output, (x, *trainable), grad)

    left = gradients(actual, layer)
    right = gradients(expected, reference)
    assert all(not g.is_sparse for g in left)
    torch.testing.assert_close(left, right)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference(x, ids, None, conv_mask=mask)
        with patch.object(engram, "_engram_core", wraps=engram._engram_core) as core:
            actual = layer(x, ids, None, conv_mask=mask, accum_dtype=torch.float32)
        core.assert_not_called()
        torch.testing.assert_close(compiled(x, ids, None, conv_mask=mask), expected)
        torch.testing.assert_close(actual, expected)
