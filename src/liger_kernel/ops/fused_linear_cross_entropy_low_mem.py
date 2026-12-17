"""Low-memory, exact-accumulation fused linear cross entropy.

The default ``LigerFusedLinearCrossEntropyFunction`` computes every gradient in
the forward pass and keeps ``grad_weight`` (V x H) and ``grad_input`` (BT x H)
alive until backward. It also accumulates ``grad_weight`` over token chunks, so
with bf16/fp16 parameters and ``accum_dtype=None`` the weight gradient is
rounded to bf16 once per chunk (#512), while ``accum_dtype=torch.float32`` fixes
that at the cost of a V x H fp32 buffer (#533).

This variant instead:

* tiles the **vocabulary**, not the tokens. Forward runs an online
  log-sum-exp over vocab tiles and saves only ``lse`` (BT floats) plus the
  inputs autograd already holds;
* recomputes each logits tile ``X @ W[v0:v1].T`` in backward and turns it into
  the logits gradient in place;
* writes ``grad_weight[v0:v1] = grad_tile.T @ X`` with one GEMM whose
  reduction runs over **all** tokens, so every weight-gradient element is
  accumulated in fp32 by the GEMM and rounded to the parameter dtype exactly
  once, with no V x H fp32 buffer;
* accumulates ``grad_input`` across vocab tiles in an fp32 BT x H buffer that
  exists only inside backward.

Nothing of size V x H is held between forward and backward, and the transient
logits tile is bounded by ``chunk_mem_const * BT * H`` elements, the same
budget as the default path. The cost is one extra ``BT x H x V`` GEMM
(the logits recompute), i.e. four GEMMs instead of three.
"""

import operator

import torch
import triton
import triton.language as tl

from packaging.version import Version

from liger_kernel.ops.utils import amp_custom_bwd
from liger_kernel.ops.utils import amp_custom_fwd
from liger_kernel.ops.utils import compare_version
from liger_kernel.ops.utils import is_hip
from liger_kernel.utils import is_npu_available

if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
    try:
        from triton.language.extra.libdevice import tanh
    except ModuleNotFoundError:
        from triton.language.extra.cuda.libdevice import tanh
else:
    from triton.language.math import tanh

_TORCH_VERSION = Version(torch.__version__.split("+")[0])
_ADDMM_SUPPORTS_OUT_DTYPE = _TORCH_VERSION >= Version("2.8.0")
_LOW_PRECISION = (torch.float16, torch.bfloat16)


@triton.jit
def _lse_tile_fwd_kernel(
    L_ptr,
    L_stride,
    Y_ptr,
    M_ptr,
    S_ptr,
    ZY_ptr,
    SUMZ_ptr,
    v_start,
    n_cols,
    softcap,
    HAS_SOFTCAPPING: tl.constexpr,
    HAS_LABEL_SMOOTHING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fold one logits tile (rows x n_cols, columns v_start..v_start+n_cols) into
    the running max / sum-exp of each row, and pick up the target logit."""
    row = tl.program_id(0).to(tl.int64)
    L_ptr += row * L_stride
    y = tl.load(Y_ptr + row).to(tl.int64)

    m = tl.load(M_ptr + row)
    s = tl.load(S_ptr + row)
    sum_z = 0.0
    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        z = tl.load(L_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAPPING:
            z = softcap * tanh(z / softcap)
        m_new = tl.maximum(m, tl.max(z, 0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), 0)
        m = m_new
        if HAS_LABEL_SMOOTHING:
            sum_z += tl.sum(tl.where(mask, z, 0.0), 0)
    tl.store(M_ptr + row, m)
    tl.store(S_ptr + row, s)
    if HAS_LABEL_SMOOTHING:
        tl.store(SUMZ_ptr + row, tl.load(SUMZ_ptr + row) + sum_z)

    local_y = y - v_start
    if (local_y >= 0) & (local_y < n_cols):
        zy = tl.load(L_ptr + local_y).to(tl.float32)
        if HAS_SOFTCAPPING:
            zy = softcap * tanh(zy / softcap)
        tl.store(ZY_ptr + row, zy)


@triton.jit
def _grad_tile_bwd_kernel(
    L_ptr,
    L_stride,
    Y_ptr,
    LSE_ptr,
    SCALE_ptr,
    v_start,
    n_cols,
    smooth_eps,
    one_minus_smoothing,
    z_coef,
    softcap,
    HAS_SOFTCAPPING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Overwrite a logits tile with d(loss)/d(logits), in fp32 math.

    dz = scale * (p * (1 + z_coef * lse) - eps - (1 - ls) * onehot(y)),
    where z_coef = 2 * lse_square_scale and eps = label_smoothing / V, then the
    softcap chain rule. ``scale`` already holds grad_output, the mean divisor,
    and 0 for ignored rows.
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    L_ptr += row * L_stride

    scale = tl.load(SCALE_ptr + row)
    lse = tl.load(LSE_ptr + row)
    y = tl.load(Y_ptr + row).to(tl.int64)
    x = tl.load(L_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SOFTCAPPING:
        t = tanh(x / softcap)
        z = softcap * t
    else:
        z = x
    p = tl.exp(z - lse)
    g = p * (1.0 + z_coef * lse) - smooth_eps
    g = tl.where(cols == (y - v_start), g - one_minus_smoothing, g)
    if HAS_SOFTCAPPING:
        g = g * (1.0 - t * t)
    g = g * scale
    tl.store(L_ptr + cols, g.to(L_ptr.dtype.element_ty), mask=mask)


def _vocab_tile_size(BT, H, V, chunk_mem_const):
    # Same transient budget as the default path: about chunk_mem_const * BT * H
    # logits elements, i.e. a vocab tile of chunk_mem_const * H columns.
    # Keep tiles a multiple of 128 so GEMM N stays tensor-core friendly.
    tile = max(128, (chunk_mem_const * H) // 128 * 128)
    return min(tile, V)


def _mm_dtype(_input, weight):
    # torch.mm(out=...) bypasses autocast, so pick the dtype autocast would use.
    if _TORCH_VERSION >= Version("2.4.0"):
        if torch.is_autocast_enabled(_input.device.type):
            return torch.get_autocast_dtype(_input.device.type)
    elif _input.device.type == "cuda" and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    return torch.result_type(_input, weight)


def _logits_tile(_input, weight, bias, v0, v1, storage):
    n = v1 - v0
    out = storage[: _input.shape[0] * n].view(_input.shape[0], n)
    torch.mm(_input, weight[v0:v1].t(), out=out)
    if bias is not None:
        out.add_(bias[v0:v1])
    return out


def _check_supported(ce_weight, use_token_scaling, return_token_accuracy, return_predicted_tokens):
    unsupported = []
    if ce_weight is not None:
        unsupported.append("ce_weight")
    if use_token_scaling:
        unsupported.append("use_token_scaling")
    if return_token_accuracy:
        unsupported.append("return_token_accuracy")
    if return_predicted_tokens:
        unsupported.append("return_predicted_tokens")
    if unsupported:
        raise NotImplementedError(
            f"low_memory fused linear cross entropy does not support {', '.join(unsupported)} yet; "
            "use low_memory=False for these options."
        )


def fused_linear_cross_entropy_low_mem_forward(
    _input,
    weight,
    target,
    bias=None,
    ignore_index=-100,
    lse_square_scale=0.0,
    label_smoothing=0.0,
    reduction="mean",
    softcap=None,
    chunk_mem_const=1,
):
    BT, H = _input.shape
    V = weight.shape[0]
    device = _input.device
    tile = _vocab_tile_size(BT, H, V, chunk_mem_const)

    # Logits keep the matmul dtype, exactly like an eager ``lm_head`` followed by
    # ``.float()`` in the loss: the GEMM accumulates in fp32 and rounds once.
    logits_dtype = _mm_dtype(_input, weight)
    x_mm = _input if _input.dtype == logits_dtype else _input.to(logits_dtype)
    w_mm = weight if weight.dtype == logits_dtype else weight.to(logits_dtype)
    storage = torch.empty(BT * tile, dtype=logits_dtype, device=device)

    m = torch.full((BT,), float("-inf"), dtype=torch.float32, device=device)
    s = torch.zeros(BT, dtype=torch.float32, device=device)
    z_y = torch.zeros(BT, dtype=torch.float32, device=device)
    sum_z = torch.zeros(BT, dtype=torch.float32, device=device) if label_smoothing > 0 else None

    for v0 in range(0, V, tile):
        v1 = min(v0 + tile, V)
        logits = _logits_tile(x_mm, w_mm, bias, v0, v1, storage)
        _lse_tile_fwd_kernel[(BT,)](
            logits,
            logits.stride(0),
            target,
            m,
            s,
            z_y,
            sum_z,
            v0,
            v1 - v0,
            softcap if softcap is not None else 1.0,
            HAS_SOFTCAPPING=softcap is not None,
            HAS_LABEL_SMOOTHING=label_smoothing > 0,
            BLOCK_SIZE=min(4096, triton.next_power_of_2(v1 - v0)),
            num_warps=8 if not is_hip() else 4,
        )
    del storage, x_mm, w_mm

    lse = m + torch.log(s)
    valid = target != ignore_index
    loss_1d = (1.0 - label_smoothing) * (lse - z_y)
    if label_smoothing > 0:
        loss_1d = loss_1d + label_smoothing * (lse - sum_z / V)
    z_loss_1d = lse_square_scale * lse * lse
    if lse_square_scale != 0.0:
        loss_1d = loss_1d + z_loss_1d
    loss_1d = torch.where(valid, loss_1d, 0.0)
    z_loss_1d = torch.where(valid, z_loss_1d, 0.0)
    # The divisor stays on device: no host sync in forward.
    n_non_ignore = valid.sum()

    if reduction == "none":
        loss, z_loss = loss_1d, z_loss_1d
    elif reduction == "sum":
        loss, z_loss = loss_1d.sum(), z_loss_1d.sum()
    else:
        denom = n_non_ignore.clamp_min(1).to(torch.float32)
        loss, z_loss = loss_1d.sum() / denom, z_loss_1d.sum() / denom
    return loss, z_loss.to(_input.dtype), lse, n_non_ignore


def fused_linear_cross_entropy_low_mem_backward(
    grad_output,
    _input,
    weight,
    target,
    bias,
    lse,
    n_non_ignore,
    ignore_index=-100,
    lse_square_scale=0.0,
    label_smoothing=0.0,
    reduction="mean",
    softcap=None,
    chunk_mem_const=1,
    input_needs_grad=True,
    weight_needs_grad=True,
    bias_needs_grad=True,
):
    BT, H = _input.shape
    V = weight.shape[0]
    device = _input.device
    tile = _vocab_tile_size(BT, H, V, chunk_mem_const)

    valid = target != ignore_index
    grad_output = grad_output.to(torch.float32)
    if reduction == "none":
        scale = grad_output.reshape(-1).expand(BT)
    elif reduction == "sum":
        scale = grad_output.reshape(()).expand(BT)
    else:
        scale = (grad_output.reshape(()) / n_non_ignore.clamp_min(1).to(torch.float32)).expand(BT)
    scale = torch.where(valid, scale, 0.0).contiguous()

    logits_dtype = _mm_dtype(_input, weight)
    storage = torch.empty(BT * tile, dtype=logits_dtype, device=device)

    grad_input = None
    fp32_addmm = False
    if input_needs_grad:
        grad_input = torch.zeros(BT, H, dtype=torch.float32, device=device)
        fp32_addmm = (
            _ADDMM_SUPPORTS_OUT_DTYPE
            and device.type == "cuda"
            and not is_hip()
            and logits_dtype in _LOW_PRECISION
            and weight.dtype == logits_dtype
        )
    grad_weight = torch.empty_like(weight) if weight_needs_grad else None
    grad_bias = torch.empty(V, dtype=torch.float32, device=device) if (bias is not None and bias_needs_grad) else None

    x_mm = _input if _input.dtype == logits_dtype else _input.to(logits_dtype)
    w_mm = weight if weight.dtype == logits_dtype else weight.to(logits_dtype)

    BLOCK_SIZE = 2048
    for v0 in range(0, V, tile):
        v1 = min(v0 + tile, V)
        n = v1 - v0
        g = _logits_tile(x_mm, w_mm, bias, v0, v1, storage)
        _grad_tile_bwd_kernel[(BT, triton.cdiv(n, BLOCK_SIZE))](
            g,
            g.stride(0),
            target,
            lse,
            scale,
            v0,
            n,
            label_smoothing / V,
            1.0 - label_smoothing,
            2.0 * lse_square_scale,
            softcap if softcap is not None else 1.0,
            HAS_SOFTCAPPING=softcap is not None,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=8 if not is_hip() else 4,
        )
        if grad_input is not None:
            if fp32_addmm:
                torch.addmm(grad_input, g, w_mm[v0:v1], out_dtype=torch.float32, out=grad_input)
            elif g.dtype == torch.float32:
                grad_input.addmm_(g, w_mm[v0:v1])
            else:
                grad_input += torch.mm(g, w_mm[v0:v1]).float()
        if grad_weight is not None:
            # One GEMM over all BT tokens: fp32 accumulation inside the GEMM, a
            # single rounding to the parameter dtype on store.
            if g.dtype == grad_weight.dtype:
                torch.mm(g.t(), x_mm, out=grad_weight[v0:v1])
            else:
                grad_weight[v0:v1] = torch.mm(g.t(), x_mm)
        if grad_bias is not None:
            grad_bias[v0:v1] = g.sum(dim=0, dtype=torch.float32)
    del storage

    if grad_input is not None:
        grad_input = grad_input.to(_input.dtype)
    if grad_bias is not None:
        grad_bias = grad_bias.to(bias.dtype)
    return grad_input, grad_weight, grad_bias


class LigerFusedLinearCrossEntropyLowMemFunction(torch.autograd.Function):
    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        _input,
        weight,
        target,
        bias=None,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="mean",
        softcap=None,
        return_z_loss: bool = False,
        chunk_mem_const: int = 1,
    ):
        """Fused linear + cross entropy that stores only the per-token LSE.

        _input: (BT, H), weight: (V, H), target: (BT,), bias: (V,) or None.
        Returns (loss, z_loss); z_loss is None unless return_z_loss.
        """
        if isinstance(chunk_mem_const, bool) or not isinstance(chunk_mem_const, int) or chunk_mem_const < 1:
            raise ValueError(f"chunk_mem_const must be a positive integer. Got: {chunk_mem_const!r}")
        if not _input.is_contiguous():
            _input = _input.contiguous()
        target = target.contiguous()
        loss, z_loss, lse, n_non_ignore = fused_linear_cross_entropy_low_mem_forward(
            _input,
            weight,
            target,
            bias=bias,
            ignore_index=ignore_index,
            lse_square_scale=lse_square_scale,
            label_smoothing=label_smoothing,
            reduction=reduction,
            softcap=softcap,
            chunk_mem_const=chunk_mem_const,
        )
        ctx.save_for_backward(
            _input.detach(),
            weight.detach(),
            target,
            bias.detach() if bias is not None else None,
            lse,
            n_non_ignore,
        )
        ctx.kwargs = dict(
            ignore_index=ignore_index,
            lse_square_scale=lse_square_scale,
            label_smoothing=label_smoothing,
            reduction=reduction,
            softcap=softcap,
            chunk_mem_const=chunk_mem_const,
        )
        ctx.mark_non_differentiable(z_loss)
        return loss, (z_loss if return_z_loss else None)

    @staticmethod
    @amp_custom_bwd
    def backward(ctx, grad_output, grad_z_loss):
        _input, weight, target, bias, lse, n_non_ignore = ctx.saved_tensors
        grad_input, grad_weight, grad_bias = fused_linear_cross_entropy_low_mem_backward(
            grad_output,
            _input,
            weight,
            target,
            bias,
            lse,
            n_non_ignore,
            input_needs_grad=ctx.needs_input_grad[0],
            weight_needs_grad=ctx.needs_input_grad[1],
            bias_needs_grad=len(ctx.needs_input_grad) > 3 and ctx.needs_input_grad[3],
            **ctx.kwargs,
        )
        return (grad_input, grad_weight, None, grad_bias, None, None, None, None, None, None, None)
