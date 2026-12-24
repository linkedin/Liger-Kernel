import copy
import os
import shutil
import tempfile

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from test.utils import set_seed
from test.utils import supports_bfloat16
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM
from transformers.models.llama.configuration_llama import LlamaConfig

from liger_kernel.ops.tiled_mlp import apply_tiled_mlp
from liger_kernel.transformers import monkey_patch
from liger_kernel.transformers.geglu import LigerGEGLUMLP
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from liger_kernel.transformers.tiled_mlp import LigerTiledGEGLUMLP
from liger_kernel.transformers.tiled_mlp import LigerTiledGLUMLP
from liger_kernel.transformers.tiled_mlp import LigerTiledSwiGLUMLP
from liger_kernel.utils import infer_comm_backend
from liger_kernel.utils import infer_device

device = infer_device()


@pytest.mark.parametrize(
    "bsz, seq_len, hidden_size, intermediate_size",
    [
        (1, 1024, 128, 256),  # num_shards=8 if auto
        (2, 1024, 64, 256),  # num_shards=16 if auto
        # weird shapes
        (4, 127, 128, 256),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-0, 2e-6),
        pytest.param(
            torch.bfloat16,
            1e-0,
            1e-0,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
@pytest.mark.parametrize("num_shards", [None, 2, 4])
@pytest.mark.parametrize("check_2d", [True, False])
def test_tiled_geglu_correctness(bsz, seq_len, hidden_size, intermediate_size, dtype, atol, rtol, num_shards, check_2d):
    """Test that TiledGEGLUMLP produces similar results as regular GEGLUMLP."""

    # BF16 accumulation is sensitive to the number of reduction steps. Narrow hidden layers
    # (hidden_size < 128) combined with sharding result in high-density summation boundaries
    # where rounding errors exceed standard tolerances. We skip these edge cases to maintain
    # strict parity checks for production-scale shapes.
    if dtype == torch.bfloat16 and hidden_size < 128:
        pytest.skip(f"Skipping unstable BF16 configuration: hidden_size={hidden_size}")

    config = LlamaConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="gelu_pytorch_tanh",
    )

    # scale input so that the numerical errors are accumulated less
    _input = torch.randn(bsz, seq_len, hidden_size, device=device, dtype=dtype) * 0.1
    x1 = _input.detach().clone().requires_grad_(True)
    x2 = _input.detach().clone().requires_grad_(True)

    # Convert to 2D input for MoE experts testing
    if check_2d:
        x1 = x1.view(-1, hidden_size)
        x2 = x2.view(-1, hidden_size)

    # Initialize weights
    G = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
    U = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
    D = torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype)

    # Regular GEGLU MLP
    regular_mlp = LigerGEGLUMLP(config=config).to(device).to(dtype)
    regular_mlp.gate_proj.weight.data = G
    regular_mlp.up_proj.weight.data = U
    regular_mlp.down_proj.weight.data = D

    # Tiled GEGLU MLP
    tiled_mlp = LigerTiledGEGLUMLP(config=config, num_shards=num_shards).to(device).to(dtype)
    tiled_mlp.gate_proj.weight.data = G
    tiled_mlp.up_proj.weight.data = U
    tiled_mlp.down_proj.weight.data = D

    # Forward pass
    y1 = regular_mlp(x1)
    y2 = tiled_mlp(x2)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol, msg="Forward outputs don't match")

    # Backward pass
    dy = torch.randn_like(y1)
    y1.backward(dy.clone(), retain_graph=True)
    y2.backward(dy.clone(), retain_graph=True)

    # Dynamic parameter discovery ensures PEFT/LoRA adapters are also validated
    regular_params = [p for p in regular_mlp.parameters() if p.requires_grad]
    tiled_params = [p for p in tiled_mlp.parameters() if p.requires_grad]
    assert len(regular_params) == len(tiled_params), "Number of trainable parameters mismatch"

    for p1, p2 in zip(regular_params, tiled_params):
        torch.testing.assert_close(
            p1.grad,
            p2.grad,
            atol=atol,
            rtol=rtol,
            msg="Gradients for trainable parameters do not match",
        )

    torch.testing.assert_close(x1.grad, x2.grad, atol=atol, rtol=rtol, msg="Input gradients don't match")


@pytest.mark.parametrize(
    "bsz, seq_len, hidden_size, intermediate_size",
    [
        (2, 512, 512, 1024),
        (1, 1024, 256, 512),
        # weird shapes
        (4, 127, 128, 256),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-0, 2e-6),
        pytest.param(
            torch.bfloat16,
            1e-0,
            1e-0,
            marks=pytest.mark.skip(reason="bfloat16 tests disabled due to numerical instability"),
        ),
    ],
)
@pytest.mark.parametrize("num_shards", [None, 2, 4])
@pytest.mark.parametrize("check_2d", [True, False])
def test_tiled_swiglu_correctness(
    bsz, seq_len, hidden_size, intermediate_size, dtype, atol, rtol, num_shards, check_2d
):
    """Test that TiledSwiGLUMLP produces similar results as regular SwiGLUMLP."""

    # See rationale in test_tiled_geglu_correctness
    if dtype == torch.bfloat16 and hidden_size < 128:
        pytest.skip(f"Skipping unstable BF16 configuration: hidden_size={hidden_size}")

    config = LlamaConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="silu",
    )

    # scale input so that the numerical errors are accumulated less
    _input = torch.randn(bsz, seq_len, hidden_size, device=device, dtype=dtype) * 0.1
    x1 = _input.detach().clone().requires_grad_(True)
    x2 = _input.detach().clone().requires_grad_(True)

    if check_2d:
        x1 = x1.view(-1, hidden_size)
        x2 = x2.view(-1, hidden_size)

    # Initialize weights
    G = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
    U = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
    D = torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype)

    # Regular SwiGLU MLP
    regular_mlp = LigerSwiGLUMLP(config=config).to(device).to(dtype)
    regular_mlp.gate_proj.weight.data = G
    regular_mlp.up_proj.weight.data = U
    regular_mlp.down_proj.weight.data = D

    # Tiled SwiGLU MLP
    tiled_mlp = LigerTiledSwiGLUMLP(config=config, num_shards=num_shards).to(device).to(dtype)
    tiled_mlp.gate_proj.weight.data = G
    tiled_mlp.up_proj.weight.data = U
    tiled_mlp.down_proj.weight.data = D

    # Forward pass
    y1 = regular_mlp(x1)
    y2 = tiled_mlp(x2)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol, msg="Forward outputs don't match")

    # Backward pass
    dy = torch.randn_like(y1)
    y1.backward(dy.clone(), retain_graph=True)
    y2.backward(dy.clone(), retain_graph=True)

    # Check gradients
    regular_params = [p for p in regular_mlp.parameters() if p.requires_grad]
    tiled_params = [p for p in tiled_mlp.parameters() if p.requires_grad]
    assert len(regular_params) == len(tiled_params), "Number of trainable parameters mismatch"

    for p1, p2 in zip(regular_params, tiled_params):
        torch.testing.assert_close(
            p1.grad,
            p2.grad,
            atol=atol,
            rtol=rtol,
            msg="Gradients for trainable parameters do not match",
        )

    torch.testing.assert_close(x1.grad, x2.grad, atol=atol, rtol=rtol, msg="Input gradients don't match")


def test_apply_liger_tiled_mlp_patch_matches_regular_swiglu():
    """The tiled MLP monkey patch must produce the same logits and gradients as the regular Liger SwiGLU
    patch, end to end through a real model."""
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=512,
        max_position_embeddings=512,
        hidden_act="silu",
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_config(config).to(device).to(torch.float32)

    tiled_model = copy.deepcopy(base)
    regular_model = copy.deepcopy(base)

    monkey_patch.apply_liger_tiled_mlp(model=tiled_model, num_shards=4)
    for layer in regular_model.model.layers:
        monkey_patch._patch_swiglu_module(layer.mlp, LigerSwiGLUMLP)

    input_ids = torch.randint(0, config.vocab_size, (2, 256), device=device)
    labels = input_ids.clone()

    tiled_out = tiled_model(input_ids=input_ids, labels=labels)
    regular_out = regular_model(input_ids=input_ids, labels=labels)

    torch.testing.assert_close(tiled_out.logits, regular_out.logits, atol=1e-3, rtol=1e-3)

    tiled_out.loss.backward()
    regular_out.loss.backward()

    for (name, p_tiled), (_, p_regular) in zip(tiled_model.named_parameters(), regular_model.named_parameters()):
        if p_tiled.grad is None:
            continue
        torch.testing.assert_close(p_tiled.grad, p_regular.grad, atol=1e-2, rtol=1e-2, msg=name)


def _run_with_fake_collective(monkeypatch, mlp, global_max_shards, global_min_seq_len=512):
    """Drive one forward/backward with dist stubbed out, reporting the shard count and whether the
    num_shards harmonizing all_reduce was issued."""
    import torch.distributed as dist

    all_reduce_calls = []
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def fake_all_reduce(tensor, op=None):
        all_reduce_calls.append(op)
        tensor[0] = min(int(tensor[0].item()), global_min_seq_len)
        tensor[1] = min(int(tensor[1].item()), -global_max_shards)
        return tensor

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    shard_calls = []
    original_mlp_forward = mlp._mlp_forward

    def recording_mlp_forward(module, shard):
        shard_calls.append(shard)
        return original_mlp_forward(module, shard)

    mlp._mlp_forward = recording_mlp_forward
    mlp(torch.randn(2, 512, 128, device=device).requires_grad_(True)).pow(2).sum().backward()
    return len(shard_calls), len(all_reduce_calls)


def test_tiled_mlp_synchronizes_num_shards_across_ranks(monkeypatch):
    """Under a sharded-parameter backend num_shards must be raised to the per-rank maximum (capped by
    the shortest sequence across ranks), so every rank runs the same number of weight-gathering
    collectives and cannot deadlock."""
    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act="silu")
    mlp = LigerTiledSwiGLUMLP(config=config, num_shards=2).to(device).to(torch.float32)
    for param in mlp.parameters():
        param.ds_id = 0

    global_max_shards = 4
    shard_calls, all_reduce_calls = _run_with_fake_collective(monkeypatch, mlp, global_max_shards)

    # this rank locally wanted 2 shards but must run the global max of 4, in both forward and backward
    assert shard_calls == 2 * global_max_shards
    assert all_reduce_calls == 1


def test_tiled_mlp_caps_num_shards_by_min_seq_len(monkeypatch):
    """Under unequal context-parallel lengths, num_shards must be capped by the global minimum sequence
    length so no rank attempts to create empty tiles."""
    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act="silu")
    mlp = LigerTiledSwiGLUMLP(config=config, num_shards=8).to(device).to(torch.float32)
    for param in mlp.parameters():
        param.ds_id = 0

    shard_calls, all_reduce_calls = _run_with_fake_collective(
        monkeypatch, mlp, global_max_shards=8, global_min_seq_len=3
    )

    assert all_reduce_calls == 1
    assert shard_calls == 2 * 3


def test_tiled_mlp_skips_num_shards_collective_when_replicated(monkeypatch):
    """DDP replicates the weights, so nothing is gathered inside the recompute and the harmonizing
    all_reduce would cost one collective per MLP per step for no benefit."""
    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act="silu")
    mlp = LigerTiledSwiGLUMLP(config=config, num_shards=2).to(device).to(torch.float32)

    shard_calls, all_reduce_calls = _run_with_fake_collective(monkeypatch, mlp, global_max_shards=4)

    assert all_reduce_calls == 0
    # the locally chosen shard count stands, in both forward and backward
    assert shard_calls == 2 * 2


class _PlainMLP(nn.Module):
    """A SwiGLU MLP built from stock modules, so the tiling logic below can be exercised on CPU
    without pulling in a Triton kernel."""

    def __init__(self, in_features=64, hidden_features=128, out_features=64):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return _plain_mlp_forward(self, x)


def _plain_mlp_forward(module, x):
    # spelled out instead of calling module(x), which would recurse once forward is replaced by the
    # tiled version
    return module.down_proj(module.act_fn(module.gate_proj(x)) * module.up_proj(x))


def _tiled(mlp, x, num_shards):
    return apply_tiled_mlp(
        fn=_plain_mlp_forward,
        mlp_module=mlp,
        x=x,
        num_shards=num_shards,
        compute_params=[p for p in mlp.parameters() if p.requires_grad],
    )


def _count_grad_accumulations(mlp, num_shards, seq_len=256):
    """Run a tiled backward and report how many times each weight reached its AccumulateGrad node."""
    counts = {name: 0 for name, _ in mlp.named_parameters()}
    for name, param in mlp.named_parameters():
        param.register_post_accumulate_grad_hook(lambda _param, name=name: counts.__setitem__(name, counts[name] + 1))

    x = torch.randn(2, seq_len, mlp.gate_proj.in_features, device=device, requires_grad=True)
    _tiled(mlp, x, num_shards).sum().backward()
    return counts


@pytest.mark.parametrize("num_shards", [2, 4, 8])
def test_tiled_mlp_accumulates_each_weight_once(num_shards):
    """DDP marks a parameter ready on every AccumulateGrad firing and rejects a repeat, so accumulating
    once per shard breaks it (huggingface/kernels-community#1081)."""
    counts = _count_grad_accumulations(_PlainMLP().to(device), num_shards)

    assert counts == dict.fromkeys(counts, 1)


@pytest.mark.parametrize("out_features", [32, 64, 96])
def test_tiled_mlp_supports_differing_in_out_features(out_features):
    """fn may change the feature dim, so the incoming gradient has to be flattened with its own last
    dim rather than the input's."""
    # tiling reassociates the fp32 reduction, which lands within ~1e-5 of the reference; a mis-flattened
    # gradient is off by order 1, so these tolerances still separate the two
    atol = rtol = 1e-4
    num_shards = 4
    set_seed()
    reference = _PlainMLP(out_features=out_features).to(device)
    tiled = copy.deepcopy(reference)

    x = torch.randn(2, 256, reference.gate_proj.in_features, device=device)
    x_reference = x.detach().clone().requires_grad_(True)
    x_tiled = x.detach().clone().requires_grad_(True)

    y_reference = reference(x_reference)
    y_tiled = _tiled(tiled, x_tiled, num_shards)
    torch.testing.assert_close(y_reference, y_tiled, atol=atol, rtol=rtol, msg="Forward outputs don't match")

    dy = torch.randn_like(y_reference)
    y_reference.backward(dy.clone())
    y_tiled.backward(dy.clone())

    for p_reference, p_tiled in zip(reference.parameters(), tiled.parameters()):
        torch.testing.assert_close(
            p_reference.grad, p_tiled.grad, atol=atol, rtol=rtol, msg="Weight gradients don't match"
        )
    torch.testing.assert_close(x_reference.grad, x_tiled.grad, atol=atol, rtol=rtol, msg="Input gradients don't match")


def _ddp_worker(rank, world_size, num_shards, init_file):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    try:
        set_seed()
        # float64 so the comparison measures the tiling rather than DDP's all-reduce rounding
        tiled = _PlainMLP().double()
        reference = copy.deepcopy(tiled)
        tiled.forward = lambda x, _mlp=tiled: _tiled(_mlp, x, num_shards)

        x = torch.randn(2, 256, tiled.gate_proj.in_features, dtype=torch.float64)
        DistributedDataParallel(tiled)(x).sum().backward()
        reference(x).sum().backward()

        for p_tiled, p_reference in zip(tiled.parameters(), reference.parameters()):
            torch.testing.assert_close(p_tiled.grad, p_reference.grad, msg="Weight gradients don't match")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("num_shards", [2, 4])
def test_tiled_mlp_under_ddp(num_shards):
    """End-to-end guard for huggingface/kernels-community#1081: a tiled backward under DDP has to
    complete and match an untiled reference. Runs on gloo/CPU, so it needs no GPU."""
    world_size = 2
    rdzv = tempfile.mkdtemp(prefix="liger_tiled_mlp_ddp_")
    try:
        mp.spawn(
            _ddp_worker,
            args=(world_size, num_shards, os.path.join(rdzv, "store")),
            nprocs=world_size,
            join=True,
        )
    finally:
        shutil.rmtree(rdzv, ignore_errors=True)


@pytest.mark.parametrize(
    "hidden_act, fused",
    [
        ("silu", "LigerSiLUMulFunction"),
        ("gelu_pytorch_tanh", "LigerGELUMulFunction"),
        ("gelu_new", "LigerGELUMulFunction"),
        # erf gelu has no fused kernel: LigerGELUMulFunction is the tanh approximation
        ("gelu", None),
        ("relu", None),
    ],
)
def test_tiled_glu_selects_fused_kernel_only_when_it_matches(hidden_act, fused):
    from liger_kernel.transformers.tiled_mlp import _fused_mul_for

    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act=hidden_act)
    mlp = LigerTiledGLUMLP(config=config).to(device).to(torch.float32)

    selected = _fused_mul_for(mlp)
    assert (selected.__name__ if selected is not None else None) == fused


@pytest.mark.parametrize("hidden_act", ["silu", "gelu_pytorch_tanh"])
def test_tiled_glu_matches_the_activation_specific_module(hidden_act):
    """Where a fused kernel exists the generic module must be numerically identical to the dedicated one."""
    specific_cls = LigerTiledSwiGLUMLP if hidden_act == "silu" else LigerTiledGEGLUMLP
    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act=hidden_act)

    generic = LigerTiledGLUMLP(config=config, num_shards=4).to(device).to(torch.float32)
    specific = specific_cls(config=config, num_shards=4).to(device).to(torch.float32)
    specific.load_state_dict(generic.state_dict(), strict=False)

    x = torch.randn(2, 512, 128, device=device)
    x_generic = x.detach().clone().requires_grad_(True)
    x_specific = x.detach().clone().requires_grad_(True)

    y_generic = generic(x_generic)
    y_specific = specific(x_specific)
    torch.testing.assert_close(y_generic, y_specific, msg="Forward outputs don't match")

    dy = torch.randn_like(y_generic)
    y_generic.backward(dy.clone())
    y_specific.backward(dy.clone())

    for p_generic, p_specific in zip(generic.parameters(), specific.parameters()):
        torch.testing.assert_close(p_generic.grad, p_specific.grad, msg="Weight gradients don't match")
    torch.testing.assert_close(x_generic.grad, x_specific.grad, msg="Input gradients don't match")


@pytest.mark.parametrize("hidden_act", ["gelu", "relu"])
def test_tiled_glu_stays_tiled_without_a_fused_kernel(hidden_act):
    """An activation with no fused kernel keeps the tiling -- that is where the memory saving is -- and
    must still match an untiled reference."""
    num_shards = 4
    config = LlamaConfig(hidden_size=64, intermediate_size=128, hidden_act=hidden_act)
    mlp = LigerTiledGLUMLP(config=config, num_shards=num_shards).to(device).to(torch.float64)

    shard_calls = []
    original_mlp_forward = mlp._mlp_forward

    def recording_mlp_forward(module, shard):
        shard_calls.append(shard)
        return original_mlp_forward(module, shard)

    mlp._mlp_forward = recording_mlp_forward

    x = torch.randn(2, 256, 64, device=device, dtype=torch.float64)
    x_tiled = x.detach().clone().requires_grad_(True)
    x_reference = x.detach().clone().requires_grad_(True)

    y_tiled = mlp(x_tiled)
    y_reference = mlp.down_proj(mlp.act_fn(mlp.gate_proj(x_reference)) * mlp.up_proj(x_reference))
    torch.testing.assert_close(y_tiled, y_reference, msg="Forward outputs don't match")

    # tiling still happens, in both forward and backward
    y_tiled.sum().backward()
    assert len(shard_calls) == 2 * num_shards

    y_reference.sum().backward()
    torch.testing.assert_close(x_tiled.grad, x_reference.grad, msg="Input gradients don't match")


def test_tiled_geglu_rejects_exact_gelu():
    """LigerGELUMulFunction is the tanh approximation, so the GEGLU modules must not accept exact (erf)
    gelu and quietly approximate it. LigerTiledGLUMLP computes it exactly instead."""
    config = LlamaConfig(hidden_size=128, intermediate_size=256, hidden_act="gelu")

    with pytest.raises(ValueError, match="tanh-approximation GELU"):
        LigerTiledGEGLUMLP(config=config)

    # the generic module takes it, applying erf gelu eagerly while still tiling
    generic = LigerTiledGLUMLP(config=config, num_shards=4).to(device).to(torch.float64)
    from liger_kernel.transformers.tiled_mlp import _fused_mul_for

    assert _fused_mul_for(generic) is None

    x = torch.randn(2, 256, 128, device=device, dtype=torch.float64, requires_grad=True)
    reference = generic.down_proj(generic.act_fn(generic.gate_proj(x)) * generic.up_proj(x))
    torch.testing.assert_close(generic(x), reference, msg="erf gelu must be computed exactly")


def test_tiled_mlp_guard_rejects_exact_gelu_on_instance_path():
    """Instance patching never runs __init__, so the guard has to catch exact gelu itself. Matching the
    activation by name cannot: GELUActivation and GELUTanh both contain 'gelu'."""
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        hidden_act="gelu",
    )
    model = AutoModelForCausalLM.from_config(config)

    with pytest.raises(ValueError, match="does not implement"):
        monkey_patch.apply_liger_tiled_mlp(model=model, num_shards=4, mapping={"LlamaMLP": LigerTiledGEGLUMLP})


class _TiledMLPBlock(nn.Module):
    """Toy residual block: a projection feeding an MLP, then a head.

    With ``freeze_proj`` the MLP input does not require grad, which is the
    case where the MLP weights used to get no gradients before #1520.
    """

    def __init__(self, mlp: nn.Module, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp = mlp
        self.head = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        h = self.proj(x)
        return self.head(h + self.mlp(h))


def _make_tiled_mlp_blocks(mlp_type, hidden_size, intermediate_size, num_shards, freeze_proj):
    if mlp_type == "swiglu":
        config = LlamaConfig(hidden_size=hidden_size, intermediate_size=intermediate_size, hidden_act="silu")
        ref_cls, tiled_cls = LigerSwiGLUMLP, LigerTiledSwiGLUMLP
    else:
        config = LlamaConfig(
            hidden_size=hidden_size, intermediate_size=intermediate_size, hidden_act="gelu_pytorch_tanh"
        )
        ref_cls, tiled_cls = LigerGEGLUMLP, LigerTiledGEGLUMLP

    torch.manual_seed(0)
    ref = _TiledMLPBlock(ref_cls(config=config), hidden_size)
    tiled = _TiledMLPBlock(tiled_cls(config=config, num_shards=num_shards), hidden_size)
    tiled.load_state_dict(ref.state_dict())
    if freeze_proj:
        ref.proj.weight.requires_grad_(False)
        tiled.proj.weight.requires_grad_(False)
    return ref, tiled, tiled_cls


def _full_params(model, strategy):
    """Return {name: full unsharded tensor} for a wrapped model."""
    if strategy == "ddp":
        return {n: p.detach().clone() for n, p in model.module.named_parameters()}
    if strategy == "fsdp1":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with FSDP.summon_full_params(model):
            return {n.replace("_fsdp_wrapped_module.", ""): p.detach().clone() for n, p in model.named_parameters()}
    # fsdp2: parameters are DTensors sharded on dim 0
    return {n: p.detach().full_tensor().clone() for n, p in model.named_parameters()}


def _test_tiled_mlp_distributed(
    rank, world_size, strategy, mlp_type, freeze_proj, bsz, seq_len, hidden_size, intermediate_size, file_name
):
    torch.distributed.init_process_group(
        backend=infer_comm_backend(),
        init_method=f"file://{file_name}",
        rank=rank,
        world_size=world_size,
    )
    try:
        device = f"{infer_device()}:{rank}"
        getattr(torch, infer_device()).set_device(rank)

        ref, tiled, tiled_cls = _make_tiled_mlp_blocks(mlp_type, hidden_size, intermediate_size, 4, freeze_proj)
        ref = ref.to(device)
        tiled = tiled.to(device)

        if strategy == "ddp":
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(tiled, device_ids=[rank])
        elif strategy == "fsdp1":
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            from torch.distributed.fsdp.wrap import ModuleWrapPolicy

            # Wrap the tiled MLP in its own FSDP unit so its parameters are resharded
            # after forward and must be gathered again for the per-shard recompute.
            model = FSDP(tiled, auto_wrap_policy=ModuleWrapPolicy({tiled_cls}), device_id=rank, use_orig_params=True)
        else:
            try:
                from torch.distributed.fsdp import fully_shard
            except ImportError:
                from torch.distributed._composable.fsdp import fully_shard

            fully_shard(tiled.mlp)
            fully_shard(tiled)
            model = tiled

        ref_opt = torch.optim.SGD([p for p in ref.parameters() if p.requires_grad], lr=0.5)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)

        for step in range(3):
            # Every rank builds the same global batch and trains on its own slice;
            # the reference trains on the whole batch in a single process.
            gen = torch.Generator(device="cpu").manual_seed(1234 + step)
            x = torch.randn(world_size * bsz, seq_len, hidden_size, generator=gen).to(device)
            x_local = x[rank * bsz : (rank + 1) * bsz]

            ref_before = {n: p.detach().clone() for n, p in ref.named_parameters()}
            before = _full_params(model, strategy)

            ref_loss = ref(x).pow(2).mean()
            ref_loss.backward()
            ref_opt.step()
            ref_opt.zero_grad(set_to_none=True)

            loss = model(x_local).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

            global_loss = loss.detach().clone()
            torch.distributed.all_reduce(global_loss)
            torch.testing.assert_close(global_loss / world_size, ref_loss.detach(), atol=1e-5, rtol=1e-4)

            # With plain SGD the update is -lr * grad, so comparing updates checks the
            # all-reduced gradients at a scale-free tolerance, whatever the sharding.
            after = _full_params(model, strategy)
            for name, ref_param in ref.named_parameters():
                ref_update = ref_param.detach() - ref_before[name]
                update = after[name] - before[name]
                if not ref_param.requires_grad:
                    # A frozen parameter must stay untouched on every rank.
                    assert torch.equal(update, torch.zeros_like(update)), f"[{strategy}] frozen {name} was updated"
                    continue
                assert ref_update.abs().max() > 0, f"reference {name} got no update"
                torch.testing.assert_close(
                    update,
                    ref_update,
                    atol=1e-3 * ref_update.abs().max().item(),
                    rtol=1e-3,
                    msg=lambda m, n=name: (
                        f"[{strategy}, step {step}] {n} update differs from the single-process reference: {m}"
                    ),
                )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("strategy", ["ddp", "fsdp1", "fsdp2"])
@pytest.mark.parametrize("mlp_type", ["swiglu", "geglu"])
@pytest.mark.parametrize("freeze_proj", [False, True])
def test_tiled_mlp_distributed(strategy, mlp_type, freeze_proj):
    """TiledMLP under DDP / FSDP must train exactly like a non-tiled MLP on one device."""
    world_size = 2
    device_type = infer_device()
    device_module = getattr(torch, device_type, None)
    device_count = device_module.device_count() if hasattr(device_module, "device_count") else 0
    if device_count < world_size:
        pytest.skip(f"Requires {world_size} {device_type.upper()} devices, but only {device_count} are available.")

    with tempfile.NamedTemporaryFile() as f:
        mp.spawn(
            _test_tiled_mlp_distributed,
            args=(world_size, strategy, mlp_type, freeze_proj, 2, 256, 128, 256, f.name),
            nprocs=world_size,
            join=True,
        )
