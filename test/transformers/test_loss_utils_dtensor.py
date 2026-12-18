"""LigerForCausalLMLoss with FSDP2-style DTensor lm_head weights.

The fused Triton kernel needs an accelerator, so these tests replace it with a plain
matmul + cross entropy stand-in and check what LigerForCausalLMLoss hands to it:
the weight must be unsharded (a plain tensor) and cast back to the compute dtype,
and gradients must still reach the sharded parameter.
"""

import tempfile

import pytest
import torch
import torch.multiprocessing as mp

# torch.distributed.tensor is a lazy submodule on torch 2.12+; bind it once so downstream
# ``DTensor`` / ``Shard`` access doesn't AttributeError before any explicit import has happened.
try:
    import torch.distributed.tensor  # noqa: F401
except Exception:
    pass

import liger_kernel.transformers.functional as F

from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
from liger_kernel.utils import infer_comm_backend
from liger_kernel.utils import infer_device

HIDDEN_SIZE = 8
VOCAB_SIZE = 16
TOKENS = 6


def _plain_cross_entropy(hidden_states, lm_head_weight, target, **kwargs):
    """Stand-in for liger_fused_linear_cross_entropy (same result, no fused kernel)."""
    assert not isinstance(lm_head_weight, torch.distributed.tensor.DTensor)
    assert lm_head_weight.dtype == hidden_states.dtype
    # Like the fused kernel, one target per row except the shifted-out last token.
    logits = torch.nn.functional.linear(hidden_states[: target.shape[0]], lm_head_weight)
    return torch.nn.functional.cross_entropy(
        logits.float(), target, reduction=kwargs.get("reduction", "mean"), ignore_index=kwargs.get("ignore_index", -100)
    )


def _check_dtensor_weight(rank, world_size, file_name):
    torch.distributed.init_process_group(
        backend=infer_comm_backend(), init_method=f"file://{file_name}", rank=rank, world_size=world_size
    )
    try:
        device = infer_device()
        device_mesh = torch.distributed.device_mesh.init_device_mesh(
            device, mesh_shape=(world_size,), mesh_dim_names=("dp",)
        )
        generator = torch.Generator(device=device).manual_seed(0)
        hidden_states = torch.randn(TOKENS, HIDDEN_SIZE, device=device, dtype=torch.bfloat16, generator=generator)
        labels = torch.randint(0, VOCAB_SIZE, (TOKENS,), device=device, generator=generator)

        # FSDP2 main weight: fp32, sharded along the first dim
        full_weight = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, device=device, dtype=torch.float32, generator=generator)
        assert VOCAB_SIZE % world_size == 0
        local_weight = full_weight.chunk(world_size, dim=0)[rank].clone().detach().requires_grad_(True)
        weight = torch.distributed.tensor.DTensor.from_local(
            local_weight, device_mesh=device_mesh, placements=[torch.distributed.tensor.Shard(0)]
        )

        original = F.liger_fused_linear_cross_entropy
        F.liger_fused_linear_cross_entropy = _plain_cross_entropy
        try:
            loss = LigerForCausalLMLoss(hidden_states, weight, labels, HIDDEN_SIZE)
            loss.backward()

            # Reference: the same call with an unsharded bf16 weight
            reference_weight = full_weight.detach().to(torch.bfloat16).requires_grad_(True)
            reference_loss = LigerForCausalLMLoss(hidden_states, reference_weight, labels, HIDDEN_SIZE)
            reference_loss.backward()
        finally:
            F.liger_fused_linear_cross_entropy = original

        torch.testing.assert_close(loss, reference_loss, atol=1e-5, rtol=1e-5)

        # The gradient must reach the sharded parameter, i.e. the local shard that holds requires_grad
        assert local_weight.grad is not None
        reference_grad_shard = reference_weight.grad.chunk(world_size, dim=0)[rank]
        torch.testing.assert_close(local_weight.grad.to(torch.bfloat16), reference_grad_shard, atol=2e-2, rtol=2e-2)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2])
def test_liger_for_causal_lm_loss_with_dtensor_weight(world_size):
    with tempfile.NamedTemporaryFile() as f:
        mp.spawn(_check_dtensor_weight, args=(world_size, f.name), nprocs=world_size, join=True)
