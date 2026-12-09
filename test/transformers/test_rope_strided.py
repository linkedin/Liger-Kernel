import pytest
import torch

from test.utils import supports_bfloat16

from liger_kernel.ops import LigerStridedRopeFunction
from liger_kernel.utils import infer_device

device = infer_device()


def _rotate(x, angles, rotary_dim):
    """Split-half (Llama/Megatron) RoPE in fp32; dims past rotary_dim pass through."""
    half = rotary_dim // 2
    x1, x2 = x[..., :half].float(), x[..., half:rotary_dim].float()
    cos, sin = angles.cos(), angles.sin()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., rotary_dim:].float()], -1).to(x.dtype)


@pytest.mark.parametrize(
    "seq_len, bsz, n_q, n_kv, head_dim, rotary_dim",
    [
        (128, 2, 32, 8, 64, 64),
        (64, 3, 12, 4, 128, 64),  # partial RoPE
        (37, 1, 73, 13, 96, 96),  # non power-of-two heads and head_dim
        (1, 4, 8, 8, 64, 32),  # single token
        (2048, 1, 16, 2, 128, 128),
    ],
)
@pytest.mark.parametrize("seq_dim", [0, 1])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        pytest.param(
            torch.bfloat16,
            1e-2,
            1e-2,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_qkv_views_out_of_place(seq_len, bsz, n_q, n_kv, head_dim, rotary_dim, seq_dim, dtype, atol, rtol):
    torch.manual_seed(0)
    tokens = (seq_len, bsz) if seq_dim == 0 else (bsz, seq_len)
    # Q and K are views into one fused QKV projection, as in Megatron-LM.
    qkv = torch.randn(*tokens, n_q + 2 * n_kv, head_dim, device=device, dtype=dtype, requires_grad=True)
    q, k, _ = qkv.split([n_q, n_kv, n_kv], dim=2)
    angles = torch.randn(seq_len, rotary_dim // 2, device=device)
    bcast = angles[:, None, None, :] if seq_dim == 0 else angles[None, :, None, :]
    original = qkv.detach().clone()

    q_out, k_out = LigerStridedRopeFunction.apply(q, k, angles.cos(), angles.sin(), rotary_dim, seq_dim)
    torch.testing.assert_close(q_out, _rotate(q, bcast, rotary_dim), atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out, _rotate(k, bcast, rotary_dim), atol=atol, rtol=rtol)
    assert torch.equal(qkv.detach(), original), "inputs must not be modified"

    dq, dk = torch.randn_like(q_out), torch.randn_like(k_out)
    dq_saved, dk_saved = dq.clone(), dk.clone()
    grad = torch.autograd.grad((q_out, k_out), qkv, (dq, dk))[0]
    ref_qkv = original.clone().requires_grad_()
    rq, rk, _ = ref_qkv.split([n_q, n_kv, n_kv], dim=2)
    ref_out = (_rotate(rq, bcast, rotary_dim), _rotate(rk, bcast, rotary_dim))
    ref_grad = torch.autograd.grad(ref_out, ref_qkv, (dq, dk))[0]
    torch.testing.assert_close(grad, ref_grad, atol=atol, rtol=rtol)
    assert torch.equal(dq, dq_saved) and torch.equal(dk, dk_saved), "incoming gradients must not be modified"


def test_duplicated_table_matches_half_table():
    q = torch.randn(16, 2, 4, 64, device=device)
    k = torch.randn(16, 2, 2, 64, device=device)
    angles = torch.randn(16, 32, device=device)
    half = LigerStridedRopeFunction.apply(q, k, angles.cos(), angles.sin())
    full = LigerStridedRopeFunction.apply(q, k, angles.cos().repeat(1, 2), angles.sin().repeat(1, 2), 64)
    for a, b in zip(half, full):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(rotary_dim=3), "rotary_dim"),
        (dict(rotary_dim=128), "rotary_dim"),
        (dict(seq_dim=2), "seq_dim"),
    ],
)
def test_invalid_arguments(kwargs, match):
    q = torch.randn(8, 1, 2, 64, device=device)
    angles = torch.randn(8, 32, device=device)
    with pytest.raises(ValueError, match=match):
        LigerStridedRopeFunction.apply(
            q, q, angles.cos(), angles.sin(), kwargs.get("rotary_dim"), kwargs.get("seq_dim", 0)
        )
