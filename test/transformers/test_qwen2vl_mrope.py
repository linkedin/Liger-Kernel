import os

import pytest
import torch

from test.utils import supports_bfloat16

try:
    from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLTextConfig
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLRotaryEmbedding
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

    IS_QWEN_AVAILABLE = True
except Exception:
    IS_QWEN_AVAILABLE = False

from liger_kernel.ops import LigerQwen2VLMRopeFunction
from liger_kernel.transformers.functional import liger_qwen2vl_mrope
from liger_kernel.transformers.qwen2vl_mrope import liger_multimodal_rotary_pos_emb
from liger_kernel.utils import infer_device

device = infer_device()


@pytest.mark.skipif(not IS_QWEN_AVAILABLE, reason="Qwen is not available in transformers.")
@pytest.mark.parametrize("bsz", [1, 2])
@pytest.mark.parametrize("seq_len", [128, 131])
@pytest.mark.parametrize("num_q_heads, num_kv_heads", [(64, 8), (28, 4), (12, 2)])
@pytest.mark.parametrize(
    "head_dim, mrope_section",
    [
        (128, [16, 24, 24]),
        (96, [16, 16, 16]),
        (64, [8, 12, 12]),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        pytest.param(
            torch.bfloat16,
            1e-1,
            1e-5,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_correctness(bsz, seq_len, num_q_heads, num_kv_heads, head_dim, mrope_section, dtype, atol, rtol):
    rotary_emb = Qwen2VLRotaryEmbedding(config=Qwen2VLTextConfig(head_dim=head_dim), device=device)

    _tensor_q = torch.randn((bsz, seq_len, num_q_heads, head_dim), device=device).transpose(1, 2).to(dtype)

    _tensor_k = torch.randn((bsz, seq_len, num_kv_heads, head_dim), device=device).transpose(1, 2).to(dtype)

    q1 = _tensor_q.clone().requires_grad_(True)
    k1 = _tensor_k.clone().requires_grad_(True)

    q2 = _tensor_q.clone().requires_grad_(True)
    k2 = _tensor_k.clone().requires_grad_(True)

    # NOTE: this position ids distribution is different from the real one, just to test op correctness
    pos_ids = torch.arange(seq_len * 3 * bsz, device=device, dtype=torch.long).view(3, bsz, seq_len)
    cos, sin = rotary_emb(k1, pos_ids)

    # validate forward pass
    hf_q, hf_k = apply_multimodal_rotary_pos_emb(q1, k1, cos, sin, mrope_section)
    tt_q, tt_k = liger_multimodal_rotary_pos_emb(q2, k2, cos, sin, mrope_section)
    torch.testing.assert_close(hf_q, tt_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(hf_k, tt_k, atol=atol, rtol=rtol)

    # validate backward pass
    dq, dk = (
        torch.randn_like(hf_q, device=device),
        torch.randn_like(hf_k, device=device).to(dtype),
    )

    q1_grad, k1_grad = torch.autograd.grad((hf_q, hf_k), (q1, k1), (dq, dk), allow_unused=True)
    q2_grad, k2_grad = torch.autograd.grad((tt_q, tt_k), (q2, k2), (dq.clone(), dk.clone()), allow_unused=True)

    torch.testing.assert_close(q1_grad, q2_grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k1_grad, k2_grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(not IS_QWEN_AVAILABLE, reason="Qwen is not available in transformers.")
@pytest.mark.parametrize(
    "bsz, seq_len, num_q_heads, num_kv_heads, head_dim, mrope_section",
    [
        (1, 2, 2, 2, 8, [2, 1, 1]),
        (1, 2, 1, 2, 8, [2, 1, 1]),
    ],
)
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 1e-1, 1e-5),
    ],
)
def test_functional_correctness(bsz, seq_len, num_q_heads, num_kv_heads, head_dim, mrope_section, dtype, atol, rtol):
    _q = torch.randn((bsz, num_q_heads, seq_len, head_dim), device=device, dtype=dtype)
    _k = torch.randn((bsz, num_kv_heads, seq_len, head_dim), device=device, dtype=dtype)

    q1 = _q.clone().requires_grad_(True)
    q2 = _q.clone().requires_grad_(True)

    k1 = _k.clone().requires_grad_(True)
    k2 = _k.clone().requires_grad_(True)

    rotary_emb = Qwen2VLRotaryEmbedding(config=Qwen2VLTextConfig(head_dim=head_dim), device=device)

    pos_ids = torch.arange(seq_len * 3 * bsz, device=device, dtype=torch.long).view(3, bsz, seq_len)
    cos, sin = rotary_emb(k1, pos_ids)

    functional_q, functional_k = liger_qwen2vl_mrope(q1, k1, cos, sin, mrope_section)
    class_q, class_k = LigerQwen2VLMRopeFunction.apply(q2, k2, cos, sin, mrope_section)

    torch.testing.assert_close(functional_q, class_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(functional_k, class_k, atol=atol, rtol=rtol)

    dq, dk = torch.randn_like(functional_q), torch.randn_like(functional_k)

    dq1, dk1 = dq.clone(), dk.clone()
    dq2, dk2 = dq.clone(), dk.clone()

    q1_grad, k1_grad = torch.autograd.grad(
        (functional_q, functional_k),
        (q1, k1),
        (dq1, dk1),
        allow_unused=True,
    )

    q2_grad, k2_grad = torch.autograd.grad(
        (class_q, class_k),
        (q2, k2),
        (dq2, dk2),
        allow_unused=True,
    )

    torch.testing.assert_close(q1_grad, q2_grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k1_grad, k2_grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(device == "npu", reason="The Ascend backend does not include the cos/sin broadcast fix.")
@pytest.mark.skipif(
    os.environ.get("LIGER_KERNEL_IMPL") == "cutile", reason="The cuTile op does not include the cos/sin broadcast fix."
)
@pytest.mark.skipif(not IS_QWEN_AVAILABLE, reason="Qwen is not available in transformers.")
@pytest.mark.parametrize("bsz", [2, 3])
@pytest.mark.parametrize("seq_len", [128, 131])
@pytest.mark.parametrize("num_q_heads, num_kv_heads", [(28, 4), (12, 2)])
@pytest.mark.parametrize("head_dim, mrope_section", [(128, [16, 24, 24]), (64, [8, 12, 12])])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-5, 1e-5),
        pytest.param(
            torch.bfloat16,
            1e-1,
            1e-5,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_correctness_broadcast_cos_sin(
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim, mrope_section, dtype, atol, rtol
):
    rotary_emb = Qwen2VLRotaryEmbedding(config=Qwen2VLTextConfig(head_dim=head_dim), device=device)

    _tensor_q = torch.randn((bsz, seq_len, num_q_heads, head_dim), device=device).transpose(1, 2).to(dtype)
    _tensor_k = torch.randn((bsz, seq_len, num_kv_heads, head_dim), device=device).transpose(1, 2).to(dtype)

    q1 = _tensor_q.clone().requires_grad_(True)
    k1 = _tensor_k.clone().requires_grad_(True)
    q2 = _tensor_q.clone().requires_grad_(True)
    k2 = _tensor_k.clone().requires_grad_(True)

    # position_ids of batch 1 give cos/sin of shape (3, 1, seq_len, head_dim) that HF broadcasts over the batch;
    # the t/h/w sections get different positions so a misread section changes the result
    pos_ids = (torch.arange(seq_len, device=device)[None] + torch.arange(3, device=device)[:, None])[:, None]
    cos, sin = rotary_emb(k1, pos_ids)
    assert cos.shape[:2] == (3, 1) and sin.shape[:2] == (3, 1)

    hf_q, hf_k = apply_multimodal_rotary_pos_emb(q1, k1, cos, sin, mrope_section)
    tt_q, tt_k = liger_multimodal_rotary_pos_emb(q2, k2, cos, sin, mrope_section)
    torch.testing.assert_close(hf_q, tt_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(hf_k, tt_k, atol=atol, rtol=rtol)

    dq, dk = torch.randn_like(hf_q), torch.randn_like(hf_k)
    q1_grad, k1_grad = torch.autograd.grad((hf_q, hf_k), (q1, k1), (dq, dk))
    q2_grad, k2_grad = torch.autograd.grad((tt_q, tt_k), (q2, k2), (dq.clone(), dk.clone()))
    torch.testing.assert_close(q1_grad, q2_grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(k1_grad, k2_grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(device == "npu", reason="The Ascend backend does not include the cos/sin broadcast fix.")
@pytest.mark.skipif(
    os.environ.get("LIGER_KERNEL_IMPL") == "cutile", reason="The cuTile op does not include the cos/sin broadcast fix."
)
@pytest.mark.parametrize(
    "shape, message",
    [
        ((3, 2, 8, 16), "cos/sin batch dim"),
        ((2, 1, 8, 16), "cos/sin must have shape"),
        ((3, 7, 16), "cos/sin must have shape"),
        ((3, 1, 8, 8), "cos/sin must have shape"),
        ((8, 16), "cos/sin must have shape"),
    ],
)
@pytest.mark.parametrize("bad_table", ["cos", "sin"])
def test_cos_sin_shape_mismatch_raises(shape, message, bad_table):
    q = torch.randn((4, 2, 8, 16), device=device)
    k = torch.randn((4, 2, 8, 16), device=device)
    cos = torch.randn((3, 1, 8, 16), device=device)
    sin = torch.randn(shape, device=device)
    if bad_table == "cos":
        cos, sin = sin, cos
    with pytest.raises(ValueError, match=message):
        LigerQwen2VLMRopeFunction.apply(q, k, cos, sin, [2, 3, 3])


def _reference_mrope(q, k, cos, sin, mrope_section):
    # pure-PyTorch M-RoPE; cos/sin are (3, 1 or bsz, sl, hd) and q/k are (bsz, heads, sl, hd)
    sections = list(mrope_section) * 2

    def merge(t):
        return torch.cat([m[i % 3] for i, m in enumerate(t.split(sections, dim=-1))], dim=-1).unsqueeze(1)

    def rotate_half(x):
        h = x.shape[-1] // 2
        return torch.cat((-x[..., h:], x[..., :h]), dim=-1)

    c, s = merge(cos), merge(sin)
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


@pytest.mark.skipif(device == "npu", reason="The Ascend backend does not include the cos/sin broadcast fix.")
@pytest.mark.skipif(
    os.environ.get("LIGER_KERNEL_IMPL") == "cutile", reason="The cuTile op does not include the cos/sin broadcast fix."
)
@pytest.mark.parametrize("bsz", [1, 2, 3])
@pytest.mark.parametrize("cos_form, sin_form", [("4d", "4d"), ("3d", "3d"), ("4d", "3d"), ("3d", "4d")])
@pytest.mark.parametrize(
    "dtype, tol",
    [
        (torch.float32, 1e-5),
        pytest.param(torch.bfloat16, 0.05, marks=pytest.mark.skipif(not supports_bfloat16(), reason="Requires bf16")),
    ],
)
def test_batch_1_cos_sin_matches_reference(bsz, cos_form, sin_form, dtype, tol):
    seq_len, head_dim, section = 8, 16, [2, 3, 3]
    q = torch.randn((bsz, 4, seq_len, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.randn((bsz, 2, seq_len, head_dim), device=device, dtype=dtype, requires_grad=True)
    # the kernel reads only the left half of head_dim, so build tables whose halves are equal like real RoPE
    cos4 = torch.randn((3, 1, seq_len, head_dim // 2), device=device, dtype=dtype).repeat(1, 1, 1, 2)
    sin4 = torch.randn((3, 1, seq_len, head_dim // 2), device=device, dtype=dtype).repeat(1, 1, 1, 2)
    cos = cos4 if cos_form == "4d" else cos4[:, 0]
    sin = sin4 if sin_form == "4d" else sin4[:, 0]

    ref_q, ref_k = _reference_mrope(q, k, cos4, sin4, section)
    out_q, out_k = LigerQwen2VLMRopeFunction.apply(q, k, cos, sin, section)
    torch.testing.assert_close(out_q, ref_q, atol=tol, rtol=tol)
    torch.testing.assert_close(out_k, ref_k, atol=tol, rtol=tol)

    dq, dk = torch.randn_like(ref_q), torch.randn_like(ref_k)
    ref_grads = torch.autograd.grad((ref_q, ref_k), (q, k), (dq, dk))
    out_grads = torch.autograd.grad((out_q, out_k), (q, k), (dq.clone(), dk.clone()))
    for ref_g, out_g in zip(ref_grads, out_grads):
        torch.testing.assert_close(out_g, ref_g, atol=tol, rtol=tol)
