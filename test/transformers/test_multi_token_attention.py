import pytest
import torch
import torch.nn.functional as F

from test.utils import assert_verbose_allclose
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.transformers.functional import liger_multi_token_attention
from liger_kernel.transformers.multi_token_attention import LigerMultiTokenAttention
from liger_kernel.utils import infer_device

device = infer_device()
set_seed()


def _make_mask(L, device):
    tril = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))
    return tril.view(1, 1, L, L)


@pytest.mark.skipif(device == "xpu", reason="Skip for xpu")
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("kernel_size", [1, 3])
def test_multi_token_attention_causality(sparse, kernel_size):
    attn = LigerMultiTokenAttention(1, 1, kernel_size, padding=kernel_size // 2, bias=False, sparse=sparse).to(device)
    with torch.no_grad():
        attn.weight.zero_()
        attn.weight[0, 0, -1, kernel_size // 2] = 1

    q = torch.zeros(1, 1, 4, 1, device=device, requires_grad=True)
    k = torch.arange(4, dtype=q.dtype, device=device).view(1, 1, 4, 1)
    v = k + 1
    out = attn(q @ k.transpose(-1, -2)) @ v
    grad_q = torch.autograd.grad(out[:, :, :2].sum(), q)[0]

    changed_q = q.detach().clone()
    changed_q[:, :, 2] = 2
    changed_out = attn(changed_q @ k.transpose(-1, -2)) @ v

    torch.testing.assert_close(out[:, :, :2], changed_out[:, :, :2], rtol=0, atol=0)
    assert torch.count_nonzero(grad_q[:, :, 2:]) == 0
    assert out[0, 0, 1, 0].item() == 1.5


class TorchMultiTokenAttention(torch.nn.Module):
    def __init__(self, C_in, C_out, K, groups, bias, dtype, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(C_out, C_in // groups, K, K, dtype=dtype, device=device))
        self.bias = torch.nn.Parameter(torch.empty(C_out, dtype=dtype, device=device)) if bias else None
        self.K = K
        self.groups = groups

    def forward(self, scores):
        B, C_in, L, _ = scores.shape
        mask = _make_mask(L, scores.device)
        inf = torch.tensor(-1e9, device=scores.device, dtype=scores.dtype)
        zero = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
        s_inf = scores.masked_fill(~mask, inf)
        probs = F.softmax(s_inf, dim=-1)
        probs = F.pad(probs, (self.K // 2, self.K // 2, self.K - 1, 0))
        with torch.backends.cudnn.flags(allow_tf32=False):
            out_c = F.conv2d(probs, self.weight, self.bias, groups=self.groups)
        return out_c.masked_fill(~mask, zero)


@pytest.mark.skipif(device == "xpu", reason="Skip for xpu")
@pytest.mark.parametrize(
    "B,C_in,C_out,L,K,groups",
    [
        (2, 4, 4, 8, 3, 1),
        (1, 2, 2, 5, 1, 1),
        (3, 6, 6, 6, 3, 1),
        (1, 2, 2, 1100, 3, 1),  # L > 1024: the mask tile must stay under Triton's numel limit
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-4),
        pytest.param(
            torch.bfloat16,
            2e-2,
            2e-2,
            marks=pytest.mark.skipif(
                not supports_bfloat16(),
                reason="bfloat16 not supported on this device",
            ),
        ),
    ],
)
def test_multi_token_attention_correctness(B, C_in, C_out, L, K, groups, bias, dtype, atol, rtol):
    set_seed(42)
    scores = torch.randn(B, C_in, L, L, device=device, dtype=dtype)  # input

    ref_attn = TorchMultiTokenAttention(
        C_in=C_in, C_out=C_out, K=K, groups=groups, bias=bias, dtype=dtype, device=device
    )

    liger_attn = (
        LigerMultiTokenAttention(
            in_channels=C_in,
            out_channels=C_out,
            kernel_size=K,
            stride=1,
            padding=K // 2,
            groups=groups,
            bias=bias,
        )
        .to(device)
        .to(dtype)
    )

    with torch.no_grad():
        ref_attn.weight.copy_(liger_attn.weight)
        if bias:
            ref_attn.bias.copy_(liger_attn.bias)

    scores1 = scores.detach().clone().requires_grad_(True)
    scores2 = scores.detach().clone().requires_grad_(True)

    out1 = liger_attn(scores1)
    out2 = ref_attn(scores2)

    assert_verbose_allclose(out1, out2, atol=atol, rtol=rtol)

    loss1 = out1.sum()
    loss2 = out2.sum()
    loss1.backward()
    with torch.backends.cudnn.flags(allow_tf32=False):
        loss2.backward()

    assert_verbose_allclose(scores1.grad, scores2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(liger_attn.weight.grad, ref_attn.weight.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(liger_attn.bias.grad, ref_attn.bias.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "B,C_in,C_out,L,K,groups",
    [
        (2, 4, 4, 8, 3, 1),
        (1, 2, 2, 5, 1, 1),
        (3, 6, 6, 6, 3, 1),
        (1, 2, 2, 1100, 3, 1),  # L > 1024: the mask tile must stay under Triton's numel limit
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-4),
        pytest.param(
            torch.bfloat16,
            2e-2,
            2e-2,
            marks=pytest.mark.skipif(
                not supports_bfloat16(),
                reason="bfloat16 not supported on this device",
            ),
        ),
    ],
)
def test_multi_token_attention_functional(B, C_in, C_out, L, K, groups, bias, dtype, atol, rtol):
    scores = torch.randn(B, C_in, L, L, device=device, dtype=dtype)

    ref_attn = TorchMultiTokenAttention(
        C_in=C_in, C_out=C_out, K=K, groups=groups, bias=bias, dtype=dtype, device=device
    )

    weight = torch.empty(C_out, C_in // groups, K, K, device=device, dtype=dtype)
    torch.nn.init.kaiming_uniform_(weight, a=5**0.5)
    if bias:
        bias_tensor = torch.empty(C_out, device=device, dtype=dtype)
        torch.nn.init.zeros_(bias_tensor)
    else:
        bias_tensor = None

    with torch.no_grad():
        ref_attn.weight.copy_(weight)
        if bias:
            ref_attn.bias.copy_(bias_tensor)

    scores1 = scores.detach().clone().requires_grad_(True)
    scores2 = scores.detach().clone().requires_grad_(True)
    weight1 = weight.detach().clone().requires_grad_(True)
    if bias:
        bias1 = bias_tensor.detach().clone().requires_grad_(True)
    else:
        bias1 = None

    out1 = liger_multi_token_attention(scores1, weight1, bias1, stride=1, padding=K // 2, groups=groups)
    out2 = ref_attn(scores2)

    assert_verbose_allclose(out1, out2, atol=atol, rtol=rtol)

    loss1 = out1.sum()
    loss2 = out2.sum()
    loss1.backward()
    with torch.backends.cudnn.flags(allow_tf32=False):
        loss2.backward()

    assert_verbose_allclose(scores1.grad, scores2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(weight1.grad, ref_attn.weight.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(bias1.grad, ref_attn.bias.grad, atol=atol, rtol=rtol)


class TorchSparseMultiTokenAttention(TorchMultiTokenAttention):
    def forward(self, scores):
        B, C_in, L, _ = scores.shape
        mask = _make_mask(L, scores.device)
        inf = torch.tensor(-1e9, device=scores.device, dtype=scores.dtype)
        zero = torch.tensor(0.0, device=scores.device, dtype=scores.dtype)
        s_inf = scores.masked_fill(~mask, inf)
        dim = -1
        z = s_inf
        z_sorted, _ = torch.sort(z, dim=dim, descending=True)
        cum_sum = torch.cumsum(z_sorted, dim=dim)
        k_indices = torch.arange(1, L + 1, device=z.device, dtype=z.dtype).view(1, 1, 1, L)
        is_positive = z_sorted > -1e8
        condition = (1 + k_indices * z_sorted > cum_sum) & is_positive
        k_sparsemax = torch.sum(condition, dim=dim, keepdim=True)
        k_sparsemax_safe = torch.max(k_sparsemax, torch.ones_like(k_sparsemax))
        cum_sum_k = torch.gather(cum_sum, dim=dim, index=k_sparsemax_safe.long() - 1)
        tau = (cum_sum_k - 1) / k_sparsemax_safe.to(z.dtype)
        tau = torch.where(k_sparsemax == 0, torch.full_like(tau, float("inf")), tau)
        probs = torch.clamp(z - tau, min=0)
        probs = F.pad(probs, (self.K // 2, self.K // 2, self.K - 1, 0))
        with torch.backends.cudnn.flags(allow_tf32=False):
            out_c = F.conv2d(probs, self.weight, self.bias, groups=self.groups)
        return out_c.masked_fill(~mask, zero)


# NOTE(tcc): Unknown failure on xpu. Issue #761
@pytest.mark.skipif(device == "xpu", reason="Skip for xpu")
@pytest.mark.parametrize(
    "B,C_in,C_out,L,K,groups",
    [
        (2, 4, 4, 8, 3, 1),
        (1, 2, 2, 5, 1, 1),
        (3, 6, 6, 6, 3, 1),
        (1, 2, 2, 1100, 3, 1),  # L > 1024: the mask tile must stay under Triton's numel limit
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 5e-4, 5e-4),
    ],
)
def test_sparse_multi_token_attention_correctness(B, C_in, C_out, L, K, groups, bias, dtype, atol, rtol):
    set_seed()
    scores = torch.randn(B, C_in, L, L, device=device, dtype=dtype)

    ref_attn = TorchSparseMultiTokenAttention(
        C_in=C_in, C_out=C_out, K=K, groups=groups, bias=bias, dtype=dtype, device=device
    )

    liger_attn = (
        LigerMultiTokenAttention(
            in_channels=C_in,
            out_channels=C_out,
            kernel_size=K,
            stride=1,
            padding=K // 2,
            groups=groups,
            bias=bias,
            sparse=True,
        )
        .to(device)
        .to(dtype)
    )

    torch.nn.init.kaiming_uniform_(liger_attn.weight, a=5**0.5)
    if bias:
        torch.nn.init.zeros_(liger_attn.bias)

    with torch.no_grad():
        ref_attn.weight.copy_(liger_attn.weight)
        if bias:
            ref_attn.bias.copy_(liger_attn.bias)

    scores1 = scores.detach().clone().requires_grad_(True)
    scores2 = scores.detach().clone().requires_grad_(True)

    out1 = liger_attn(scores1)
    out2 = ref_attn(scores2)

    assert_verbose_allclose(out1, out2, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(out1)
    out1.backward(gradient=grad_output)
    out2.backward(gradient=grad_output.clone())

    assert_verbose_allclose(scores1.grad, scores2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(liger_attn.weight.grad, ref_attn.weight.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(liger_attn.bias.grad, ref_attn.bias.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "B,C_in,C_out,L,K,groups",
    [
        (2, 4, 4, 8, 3, 1),
        (1, 2, 2, 5, 1, 1),
        (3, 6, 6, 6, 3, 1),
        (1, 2, 2, 1100, 3, 1),  # L > 1024: the mask tile must stay under Triton's numel limit
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 5e-4, 5e-4),
    ],
)
def test_sparse_multi_token_attention_functional(B, C_in, C_out, L, K, groups, bias, dtype, atol, rtol):
    set_seed()
    scores = torch.randn(B, C_in, L, L, device=device, dtype=dtype)

    ref_attn = TorchSparseMultiTokenAttention(
        C_in=C_in, C_out=C_out, K=K, groups=groups, bias=bias, dtype=dtype, device=device
    )

    weight = torch.empty(C_out, C_in // groups, K, K, device=device, dtype=dtype)
    torch.nn.init.kaiming_uniform_(weight, a=5**0.5)
    if bias:
        bias_tensor = torch.empty(C_out, device=device, dtype=dtype)
        torch.nn.init.zeros_(bias_tensor)
    else:
        bias_tensor = None

    with torch.no_grad():
        ref_attn.weight.copy_(weight)
        if bias:
            ref_attn.bias.copy_(bias_tensor)

    scores1 = scores.detach().clone().requires_grad_(True)
    scores2 = scores.detach().clone().requires_grad_(True)
    weight1 = weight.detach().clone().requires_grad_(True)
    if bias:
        bias1 = bias_tensor.detach().clone().requires_grad_(True)
    else:
        bias1 = None

    out1 = liger_multi_token_attention(scores1, weight1, bias1, stride=1, padding=K // 2, groups=groups, sparse=True)
    out2 = ref_attn(scores2)

    assert_verbose_allclose(out1, out2, atol=atol, rtol=rtol)

    grad_output = torch.randn_like(out1)
    out1.backward(gradient=grad_output)
    out2.backward(gradient=grad_output.clone())

    assert_verbose_allclose(scores1.grad, scores2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(weight1.grad, ref_attn.weight.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(bias1.grad, ref_attn.bias.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(device == "xpu", reason="Skip for xpu")
@pytest.mark.parametrize(
    "B,C_in,C_out,L,K,stride,padding,dilation,groups",
    [
        (2, 4, 6, 128, 3, 1, 1, 1, 1),  # fused 3x3 path, C_in != C_out
        (2, 8, 8, 256, 3, 1, 1, 1, 1),  # fused 3x3 path, BF16/FP32 benchmark shape
        (1, 2, 4, 130, 3, 1, 1, 1, 1),  # non-aligned L on fused 3x3 path
        (1, 2, 2, 2100, 3, 1, 1, 1, 1),  # tiled causal softmax (L > 2048) + fused 3x3
        (2, 4, 6, 128, 5, 1, 2, 1, 1),  # K=5 general path + flipped-weight dInput
        (2, 4, 4, 128, 3, 1, 1, 1, 2),  # groups=2 general path
        (1, 2, 2, 1, 3, 1, 1, 1, 1),  # L=1 boundary
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float32, 1e-4, 1e-4),
        pytest.param(
            torch.bfloat16,
            2e-2,
            2e-2,
            marks=pytest.mark.skipif(
                not supports_bfloat16(),
                reason="bfloat16 not supported on this device",
            ),
        ),
    ],
)
def test_multi_token_attention_fused_and_edge_shapes(
    B, C_in, C_out, L, K, stride, padding, dilation, groups, bias, dtype, atol, rtol
):
    set_seed(123)
    scores = torch.randn(B, C_in, L, L, device=device, dtype=dtype)
    weight = torch.randn(C_out, C_in // groups, K, K, device=device, dtype=dtype) * 0.2
    bias_t = torch.randn(C_out, device=device, dtype=dtype) * 0.1 if bias else None

    scores1 = scores.detach().clone().requires_grad_(True)
    weight1 = weight.detach().clone().requires_grad_(True)
    bias1 = bias_t.detach().clone().requires_grad_(True) if bias else None

    scores2 = scores.detach().clone().requires_grad_(True)
    weight2 = weight.detach().clone().requires_grad_(True)
    bias2 = bias_t.detach().clone().requires_grad_(True) if bias else None

    out1 = liger_multi_token_attention(
        scores1,
        weight1,
        bias1,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )

    mask = _make_mask(L, device)
    s_inf = scores2.masked_fill(~mask, -1e9)
    probs = F.softmax(s_inf, dim=-1)
    pad_top = dilation * (K - 1)
    pad_bot = 2 * padding - pad_top
    probs = F.pad(probs, (0, 0, pad_top, pad_bot))
    with torch.backends.cudnn.flags(allow_tf32=False):
        out2 = F.conv2d(
            probs,
            weight2,
            bias2,
            stride=stride,
            padding=(0, padding),
            dilation=dilation,
            groups=groups,
        ).masked_fill(~mask, 0.0)

    assert_verbose_allclose(out1, out2, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(out1)
    with torch.backends.cudnn.flags(allow_tf32=False):
        out1.backward(grad_out)
        out2.backward(grad_out.clone())

    assert_verbose_allclose(scores1.grad, scores2.grad, atol=atol, rtol=rtol)
    assert_verbose_allclose(weight1.grad, weight2.grad, atol=atol, rtol=rtol)
    if bias:
        assert_verbose_allclose(bias1.grad, bias2.grad, atol=atol, rtol=rtol)


@pytest.mark.skipif(device == "xpu", reason="Skip for xpu")
def test_multi_token_attention_determinism():
    set_seed(7)
    B, C, L, K = 2, 4, 192, 3
    scores = torch.randn(B, C, L, L, device=device, dtype=torch.float32)
    weight = torch.randn(C, C, K, K, device=device, dtype=torch.float32) * 0.2
    bias = torch.randn(C, device=device, dtype=torch.float32) * 0.1
    grad_out = torch.randn(B, C, L, L, device=device, dtype=torch.float32)

    s1, w1, b1 = (
        scores.clone().requires_grad_(True),
        weight.clone().requires_grad_(True),
        bias.clone().requires_grad_(True),
    )
    s2, w2, b2 = (
        scores.clone().requires_grad_(True),
        weight.clone().requires_grad_(True),
        bias.clone().requires_grad_(True),
    )

    out1 = liger_multi_token_attention(s1, w1, b1, stride=1, padding=1)
    out1.backward(grad_out)
    out2 = liger_multi_token_attention(s2, w2, b2, stride=1, padding=1)
    out2.backward(grad_out)

    assert torch.equal(out1, out2)
    assert torch.equal(s1.grad, s2.grad)
    assert torch.equal(w1.grad, w2.grad)
    assert torch.equal(b1.grad, b2.grad)
