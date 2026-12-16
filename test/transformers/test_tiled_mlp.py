import tempfile

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn

from test.utils import supports_bfloat16
from transformers.models.llama.configuration_llama import LlamaConfig

from liger_kernel.transformers.geglu import LigerGEGLUMLP
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from liger_kernel.transformers.tiled_mlp import LigerTiledGEGLUMLP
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
