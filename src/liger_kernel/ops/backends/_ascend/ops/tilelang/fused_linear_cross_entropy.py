"""AscendC fused linear CE using native projections and shared TileLang CE.

Small projections reuse their private logits buffer. Large projections stream
through token chunks, accumulating parameter gradients without saving full
logits. Repeated backward recomputes projections to preserve first-order reuse.
"""

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu

from tilelang.ascend.language import simd as S
from torch.autograd.function import once_differentiable

from liger_kernel.ops.backends._ascend.ops.tilelang import cross_entropy as ce
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import DTYPE_MAP
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_vector_cores
from liger_kernel.ops.utils import amp_custom_bwd
from liger_kernel.ops.utils import amp_custom_fwd
from liger_kernel.ops.utils import device_context


@tilelang.jit(target="ascend", out_idx=[])
def _scale_gradient_kernel(dtype, cores):
    """Consume a private gradient in place; skip unit scaling on the device."""
    elements = T.dynamic("elements", "int64")
    block = 8192

    @T.prim_func
    def main(gradient: T.Tensor((elements,), dtype), upstream: T.Tensor((1,), "float32")):
        with T.Kernel(cores) as core:
            grad = T.alloc_shared((16,), "float32")
            values = T.alloc_shared((2, block), dtype)
            T.annotate_manual_multi_buffer(values)
            T.copy(upstream[:1], grad[:1])
            if grad[0] != 1.0:
                for wave in T.Pipelined(tilelang.cdiv(elements, cores * block), num_stages=2):
                    begin = (wave * cores + T.cast(core, "int64")) * block
                    length = T.min(block, elements - begin)
                    slot = wave % 2
                    if begin < elements:
                        T.copy(gradient[begin : begin + length], values[slot, :length])
                        with T.SimdVF():
                            mask = S.pset(32)
                            scale = S.vld(grad[0], dist="BRC_B32")
                            for vec in T.serial(tilelang.cdiv(length, 64)):
                                raw = S.vld(values[slot, vec * 64], dist="NORM" if dtype == "float32" else "UNPK_B16")
                                value = raw if dtype == "float32" else S.vcvt(raw, T.float32)
                                result = S.vmul(value, scale, mask)
                                if dtype == "float32":
                                    S.vsts(values[slot, vec * 64], result, mask)
                                else:
                                    narrow = S.vcvt(result, dtype, sat=False)
                                    S.vsts(values[slot, vec * 64], narrow, mask, "PK_B32")
                        T.copy(values[slot, :length], gradient[begin : begin + length])

    return main


@tilelang.jit(target="ascend", out_idx=[])
def _add_weight_update_kernel(dtype, update_dtype, cores):
    """Add a mixed-dtype update in place without a converted GM tensor."""
    elements = T.dynamic("elements", "int64")
    block = 8192

    @T.prim_func
    def main(dw: T.Tensor((elements,), dtype), update: T.Tensor((elements,), update_dtype)):
        with T.Kernel(cores) as core:
            a = T.alloc_shared((2, block), dtype)
            b = T.alloc_shared((2, block), update_dtype)
            T.annotate_manual_multi_buffer(a, b)
            for wave in T.Pipelined(tilelang.cdiv(elements, cores * block), num_stages=2):
                begin = (wave * cores + T.cast(core, "int64")) * block
                length = T.min(block, elements - begin)
                slot = wave % 2
                if begin < elements:
                    T.copy(dw[begin : begin + length], a[slot, :length])
                    T.copy(update[begin : begin + length], b[slot, :length])
                    with T.SimdVF():
                        mask = S.pset(32)
                        for vec in T.serial(tilelang.cdiv(length, 64)):
                            left = S.vcvt(S.vld(a[slot, vec * 64], dist="UNPK_B16"), T.float32, part=0)
                            raw = S.vld(b[slot, vec * 64], dist="NORM" if update_dtype == "float32" else "UNPK_B16")
                            right = raw if update_dtype == "float32" else S.vcvt(raw, T.float32, part=0)
                            value = S.vcvt(S.vadd(left, right, mask), dtype, sat=False)
                            S.vsts(a[slot, vec * 64], value, mask, "PK_B32")
                    T.copy(a[slot, :length], dw[begin : begin + length])

    return main


def _validate_projection(input, weight, bias, accum_dtype, use_token_scaling):
    if input.ndim != 2 or weight.ndim != 2 or min(weight.shape) <= 0 or input.shape[1] != weight.shape[1]:
        raise ValueError("input and weight must have shapes [N,H] and [V,H]")
    if input.dtype not in DTYPE_MAP or weight.dtype not in DTYPE_MAP:
        raise TypeError("input and weight must use FP16, BF16 or FP32")
    if input.device.type != "npu" or weight.device != input.device:
        raise ValueError("input and weight must be on the same NPU")
    if bias is not None and (
        bias.shape != (weight.shape[0],) or bias.device != input.device or bias.dtype not in DTYPE_MAP
    ):
        raise ValueError("bias must be a FP16/BF16/FP32 vector [V] on the input NPU")
    if accum_dtype is not None and accum_dtype not in DTYPE_MAP:
        raise ValueError("accum_dtype must be None, FP16, BF16 or FP32")
    if not isinstance(use_token_scaling, bool):
        raise TypeError("use_token_scaling must be bool")


def _target_probabilities(logits, target, ignore_index, softcap):
    # Scaling probabilities are detached and retain the projection dtype, as in
    # the existing FLCE interface. Ignored indices never reach the gather.
    values = logits.detach()
    if softcap is not None:
        values = softcap * torch.tanh(values / softcap)
    valid = target != ignore_index
    indices = torch.where(valid, target, 0).long()
    return values.softmax(dim=-1).gather(1, indices[:, None]).squeeze(1) * valid


def _projection_chunk_rows(input, weight, bias, accum_dtype, use_token_scaling):
    """Keep small logits whole; bound chunk workspace and account for dW peaks."""
    n = input.shape[0]
    dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else input.dtype
    logits_dtype = torch.promote_types(dtype, bias.dtype) if bias is not None else dtype
    row_bytes = weight.shape[0] * logits_dtype.itemsize
    if n * row_bytes <= 4 * 1024**3:
        return n

    # CE overwrites logits. Only dtype conversion and token scaling need
    # additional full-size buffers; FP16 has no separate FP32 dlogits buffer.
    backward_row_bytes = row_bytes
    if logits_dtype != dtype:
        backward_row_bytes += weight.shape[0] * dtype.itemsize
    workspace_row_bytes = max(backward_row_bytes, 3 * row_bytes if use_token_scaling else row_bytes)
    whole_dw = work_dw = final_dw = 0
    if weight.requires_grad:
        accum_dtype = accum_dtype or weight.dtype
        elements = weight.numel()
        whole_dw = elements * (dtype.itemsize + (weight.dtype.itemsize if dtype != weight.dtype else 0))
        work_dw = elements * accum_dtype.itemsize
        final_dw = work_dw + (elements * weight.dtype.itemsize if accum_dtype != weight.dtype else 0)
        if accum_dtype == dtype and dtype != torch.float32:
            # The fused matmul returns a new accumulated tensor.
            work_dw *= 2
        elif accum_dtype != dtype and accum_dtype != torch.float32:
            # The mixed-dtype update is added directly into the accumulator.
            work_dw += elements * dtype.itemsize

    if torch.is_autocast_enabled("npu") and dtype != weight.dtype:
        # Chunked projections share one converted weight for logits and dX.
        work_dw += weight.numel() * dtype.itemsize

    # Common inputs and dX are excluded from both estimates. The final dW
    # conversion runs after the last logits tile has been released.
    whole_peak = max(n * workspace_row_bytes, n * backward_row_bytes + whole_dw)
    if final_dw >= whole_peak:
        return n
    # Follow the native GEMM efficiency knee rather than a uniform byte budget.
    # Small-K FP32 addmm needs a full dW-sized temporary; input-only gradients
    # have no such accumulator. Low-precision GEMMs need larger row tiles.
    if dtype == torch.float32:
        minimum_rows = 512 if weight.requires_grad else 128
        workspace = minimum_rows * workspace_row_bytes
    else:
        minimum_rows = 2048 if weight.requires_grad else 512
        workspace = max(512 * 1024**2, min(2 * 1024**3, minimum_rows * workspace_row_bytes))
    # Larger tiles are free when the final dW conversion already sets the peak.
    budget = min(max(workspace, final_dw - work_dw), whole_peak - work_dw - 1)
    if budget < workspace_row_bytes:
        return n
    return min(8192, 1 << ((budget // workspace_row_bytes).bit_length() - 1))


def _accumulate_weight(dw, z, x, dtype, group=None):
    """Use fused accumulation without the BF16 addmm product-and-add temporary."""
    if dtype == torch.float32 and z.dtype != dtype:
        if dw is None:
            return torch.ops.aten.mm.dtype(z.T, x, dtype)
        torch_npu.npu_grouped_matmul_add_(dw.unsqueeze(0), z, x, group)
        return dw
    if dw is None:
        return (z.T @ x).to(dtype)
    if dtype == z.dtype:
        # A single-row fused matmul materializes both a product and a new
        # accumulator. In-place addmm avoids that extra parameter-sized output.
        if dtype != torch.float32 and z.shape[0] != 1:
            return torch_npu.npu_fused_matmul(z.T, x, x3=dw, fused_op_type="add")
        dw.addmm_(z.T, x)
    else:
        update = z.T @ x
        cores = min(tilelang.cdiv(dw.numel(), 8192), get_npu_vector_cores(dw.device.index))
        _add_weight_update_kernel(DTYPE_MAP[dtype], DTYPE_MAP[update.dtype], cores)(dw.view(-1), update.view(-1))
    return dw


def _chunk_ce(logits, labels, weights, normalizers, opts, need_grad, outputs, stats, upstream=None):
    n, vocab = logits.shape
    saved_stats = stats if stats is not None else torch.empty((0, 8), device=logits.device, dtype=torch.float32)
    loss, zloss, accuracy, predictions = outputs
    cores = min(n, get_npu_vector_cores(logits.device.index))
    kernel = ce.cross_entropy_kernel(
        vocab,
        DTYPE_MAP[logits.dtype],
        cores,
        need_grad,
        save_stats=stats is not None,
        return_z_loss=opts.get("return_z_loss", False),
        has_weight=opts.get("ce_weight") is not None,
        smoothing=float(opts.get("label_smoothing", 0.0)),
        softcap=float(opts.get("softcap") or 0),
        z_scale=float(opts.get("lse_square_scale", 0.0)),
        return_token_accuracy=opts.get("return_token_accuracy", False),
        return_predicted_tokens=opts.get("return_predicted_tokens", False),
        in_place=need_grad,
        grad_dtype=DTYPE_MAP[upstream.dtype] if upstream is not None else None,
        vector_grad=upstream is not None and upstream.ndim > 0,
    )
    buffers = (logits, labels, weights, loss, zloss)
    if not need_grad:
        buffers += (logits,)
    grad = upstream.contiguous().reshape(-1) if upstream is not None else loss[:0]
    kernel(*buffers, *normalizers, saved_stats, accuracy, predictions, grad, n)
    return logits


def _project_chunks(
    x, w, bias, labels, weights, normalizers, opts, rows, flags, stats, upstream=None, factors=None, outputs=None
):
    n, _ = x.shape
    dx = dw = dbias = None
    groups = {}
    compute_grads = upstream is not None
    unit = (
        outputs is not None
        and upstream is not None
        and upstream.ndim == 0
        and torch.equal(upstream, torch.ones_like(upstream))
    )
    dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else x.dtype
    # Autocast would otherwise recast w.T on every chunk. Reuse the converted
    # operands for the projection, dX and dW within this invocation.
    projected_weight = w.to(dtype) if torch.is_autocast_enabled("npu") else w
    dw_dtype = opts.get("accum_dtype") or w.dtype
    fp32_addmm = dtype == torch.float32 and flags[1] and dw_dtype == torch.float32
    chunks = (n + rows - 1) // rows
    alignment = 128 if rows >= 128 else 1
    begin = 0
    for index in range(chunks):
        # Avoid a tiny last reduction dimension that changes FP32 addmm's
        # workspace. Aligned balanced boundaries never exceed the row budget.
        if fp32_addmm:
            end = min(n, ((index + 1) * n + chunks * alignment - 1) // (chunks * alignment) * alignment)
        else:
            end = min(n, begin + rows)
        xc = x[begin:end].to(dtype)
        logits = xc @ projected_weight.T
        projection_dtype = logits.dtype
        if bias is not None:
            logits = logits + bias
        factor = None
        if factors is not None:
            if outputs is not None:
                factor = _target_probabilities(logits, labels[begin:end], -1, opts.get("softcap"))
                factors[begin:end] = factor
            else:
                factor = factors[begin:end]
        buffers = tuple((t[begin:end] for t in outputs)) if outputs is not None else None
        g = None
        if compute_grads:
            g = upstream[begin:end] if upstream.ndim else upstream
            if factor is not None:
                g = g * factor.to(g.dtype)
        row_stats = stats[begin:end] if stats is not None else None
        if outputs is None:
            gradient = ce._backward(
                (logits, row_stats, weights),
                g,
                normalizers,
                opts.get("lse_square_scale", 0.0),
                opts.get("label_smoothing", 0.0),
                opts.get("softcap"),
                in_place=True,
            )
        else:
            apply_g = None if unit and factor is None else g
            gradient = _chunk_ce(
                logits, labels[begin:end], weights, normalizers, opts, compute_grads, buffers, row_stats, apply_g
            )
        del logits
        if outputs is not None and factor is not None:
            outputs[0][begin:end].mul_(factor)
            if opts.get("return_z_loss"):
                outputs[1][begin:end].mul_(factor)
        if compute_grads:
            if bias is not None and flags[3]:
                update = gradient.sum(0, dtype=torch.float32).to(opts.get("accum_dtype") or bias.dtype)
                dbias = update if dbias is None else dbias.add_(update)
            gradient = gradient.to(projection_dtype)
            if flags[0]:
                if dx is None:
                    dx = torch.empty(x.shape, dtype=projection_dtype, device=x.device)
                torch.mm(gradient, projected_weight, out=dx[begin:end])
            if flags[1]:
                group = None
                if dw_dtype == torch.float32 and projection_dtype != dw_dtype and (dw is not None):
                    if end - begin not in groups:
                        groups[end - begin] = torch.tensor([end - begin], device=x.device, dtype=torch.int64)
                    group = groups[end - begin]
                dw = _accumulate_weight(dw, gradient, xc, dw_dtype, group)
        del gradient
        begin = end
    return (
        dx.to(x.dtype) if dx is not None else None,
        dw.to(w.dtype) if dw is not None else None,
        dbias.to(bias.dtype) if dbias is not None else None,
    )


def _chunked_forward(ctx, x, w, target, bias, opts, rows):
    ignore = opts.get("ignore_index", -100)
    reduction = opts.get("reduction", "mean")
    ce_weight = opts.get("ce_weight")
    labels, count = ce._prepare_targets(target, w.shape[0], ignore)
    if ce_weight is None:
        weights = torch.empty(0, device=x.device, dtype=torch.float32)
        denominator, weight_sum = (float(count), float(w.shape[0]))
    else:
        weights = ce_weight.float().contiguous()
        selected = torch.where(labels != -1, weights[labels.clamp(min=0).long()], 0.0)
        weight_sum, denominator = torch.stack((weights.sum(), selected.sum())).cpu().tolist()
        denominator = max(1e-12, denominator)
    if reduction != "mean" or count == 0:
        denominator = 1.0
    normalizers = (denominator, float(max(1, count)) if reduction == "mean" else 1.0, weight_sum)
    n = x.shape[0]
    loss = torch.empty(n, device=x.device, dtype=torch.float32)
    zloss = torch.empty_like(loss) if opts.get("return_z_loss") else loss
    accuracy = torch.empty_like(loss) if opts.get("return_token_accuracy") else loss
    predictions = torch.empty_like(labels) if opts.get("return_predicted_tokens") else labels
    factor_dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else x.dtype
    if bias is not None:
        factor_dtype = torch.promote_types(factor_dtype, bias.dtype)
    factors = torch.empty(n, device=x.device, dtype=factor_dtype) if opts.get("use_token_scaling") else None
    dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else x.dtype
    # Per-token upstreams cannot rescale an already aggregated dW. Any FP16
    # computation, accumulation or saved gradient needs the real upstream
    # before a lossy cast, including FP16 parameters under BF16 autocast.
    fp16_grads = any(
        needed and tensor is not None and tensor.dtype == torch.float16
        for tensor, needed in zip((x, w, None, bias), ctx.needs_input_grad)
    )
    precompute = (
        reduction != "none"
        and dtype != torch.float16
        and opts.get("accum_dtype") != torch.float16
        and not fp16_grads
        and any(ctx.needs_input_grad[:4])
    )
    stats = torch.empty((n, 8), device=x.device, dtype=torch.float32) if any(ctx.needs_input_grad[:4]) else None
    upstream = torch.ones((), device=x.device, dtype=torch.float32) if precompute else None
    grads = _project_chunks(
        x,
        w,
        bias,
        labels,
        weights,
        normalizers,
        opts,
        rows,
        ctx.needs_input_grad,
        stats,
        upstream,
        factors,
        (loss, zloss, accuracy, predictions),
    )
    ctx.save_for_backward(x, w, bias, labels, weights, factors, stats)
    # Returned gradients can be modified by callers; only inputs need version checks.
    ctx.precomputed_grads = grads
    ctx.options, ctx.rows = (opts, rows)
    ctx.normalizers, ctx.precompute, ctx.consumed = (normalizers, precompute, False)
    if reduction != "none":
        loss = loss.sum()
        if opts.get("return_z_loss"):
            zloss = zloss.sum()
        if opts.get("return_token_accuracy"):
            accuracy = accuracy.sum() / max(1, count)
    return (
        loss,
        zloss.to(x.dtype) if opts.get("return_z_loss") else None,
        accuracy if opts.get("return_token_accuracy") else None,
        predictions.long() if opts.get("return_predicted_tokens") else None,
    )


def _chunked_backward(ctx, upstream):
    x, w, bias, labels, weights, factors, stats = ctx.saved_tensors
    if ctx.precompute and (not ctx.consumed):
        dx, dw, dbias = ctx.precomputed_grads
        upstream = upstream.contiguous().reshape(1)
        for gradient in (dx, dw, dbias):
            if gradient is not None:
                cores = min(tilelang.cdiv(gradient.numel(), 8192), get_npu_vector_cores(x.device.index))
                _scale_gradient_kernel(DTYPE_MAP[gradient.dtype], cores)(gradient.view(-1), upstream)
    else:
        # A previous backward may have returned these cached gradients to a
        # caller that accumulated into them; regenerate from immutable inputs.
        dx, dw, dbias = _project_chunks(
            x,
            w,
            bias,
            labels,
            weights,
            ctx.normalizers,
            ctx.options,
            ctx.rows,
            ctx.needs_input_grad,
            stats,
            upstream,
            factors,
        )
    ctx.precomputed_grads = None
    ctx.consumed = True
    return (dx, dw, dbias)


@torch.no_grad()
def fused_linear_cross_entropy_forward(
    _input,
    weight,
    target,
    ce_weight=None,
    bias=None,
    ignore_index=-100,
    lse_square_scale=0.0,
    label_smoothing=0.0,
    reduction="mean",
    softcap=None,
    return_z_loss=False,
    use_token_scaling=False,
    return_token_accuracy=False,
    return_predicted_tokens=False,
):
    """Manual forward with the Triton-Ascend ten-result contract.

    Return the four public outputs, per-token losses, CE normalization state,
    optional token scales, the plain-CE flag, optional saved logits and LSE.
    This compatibility interface materializes logits, as Triton-Ascend does.
    The Function retains its bounded-memory streaming path for training.
    """
    _validate_projection(_input, weight, bias, None, use_token_scaling)
    with device_context(_input.device):
        logits = _input @ weight.T
        if bias is not None:
            logits = logits + bias
        plain = (
            ce_weight is None
            and softcap is None
            and label_smoothing == 0.0
            and lse_square_scale == 0.0
            and not return_z_loss
            and not return_token_accuracy
            and not return_predicted_tokens
            and not use_token_scaling
        )
        needs_grad = _input.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        loss, z_loss, accuracy, predictions, logits, lse, ce_stats, loss_rows = ce.cross_entropy_forward(
            logits,
            target,
            ce_weight,
            ignore_index,
            lse_square_scale,
            label_smoothing,
            reduction,
            softcap,
            return_z_loss,
            return_lse=(needs_grad and not plain) or (use_token_scaling and return_z_loss),
            return_token_accuracy=return_token_accuracy,
            return_predicted_tokens=return_predicted_tokens,
            loss_dtype=torch.float32,
        )
        factors = _target_probabilities(logits, target, ignore_index, softcap) if use_token_scaling else None
        if factors is not None:
            loss_rows = loss_rows * factors
            loss = loss_rows if reduction == "none" else loss_rows.sum()
            if z_loss is not None:
                z_rows = torch.where(target != ignore_index, lse.square() * lse_square_scale * ce_stats[0], 0.0)
                z_rows = z_rows * factors
                z_loss = z_rows if reduction == "none" else z_rows.sum()
        if z_loss is not None:
            z_loss = z_loss.to(_input.dtype)
        # Retain only small projections. A manual backward owns this private buffer.
        saved_logits = logits if needs_grad and logits.numel() * logits.element_size() <= 4 * 1024**3 else None
    return loss, z_loss, accuracy, predictions, loss_rows, ce_stats, factors, plain, saved_logits, lse


@torch.no_grad()
def fused_linear_cross_entropy_backward(ctx, grad_output):
    """Consume the saved tensors and attributes of a Triton-Ascend-style context.

    ``saved_tensors`` contains input, weight, target, row losses, CE state and
    optional saved logits (an empty tensor also means absent). Attributes are
    bias, ce_weight, scaling_factors_full, lse, ignore_index, lse_square_scale,
    label_smoothing, reduction, softcap, accum_dtype and plain_fast_path.
    Return the 17 gradient slots of Ascend's Function signature. Saved logits
    are disposable; callers manage their lifetime and any repeated backward.
    """
    x, weight, target, loss_rows, ce_stats, logits = ctx.saved_tensors
    bias, ce_weight = ctx.bias, ctx.ce_weight
    options = dict(
        ce_weight=ce_weight,
        ignore_index=ctx.ignore_index,
        lse_square_scale=ctx.lse_square_scale,
        label_smoothing=ctx.label_smoothing,
        reduction=ctx.reduction,
        softcap=ctx.softcap,
        accum_dtype=ctx.accum_dtype,
    )
    upstream = grad_output.reshape(()) if ctx.reduction != "none" and grad_output.numel() == 1 else grad_output
    if ctx.scaling_factors_full is not None:
        upstream = upstream * ctx.scaling_factors_full.to(upstream.dtype)
    with device_context(x.device):
        if logits is not None and logits.numel():
            gradient = ce.cross_entropy_backward(
                logits,
                target,
                ce_weight,
                loss_rows if ctx.plain_fast_path else ctx.lse,
                upstream,
                ctx.ignore_index,
                ctx.lse_square_scale,
                ctx.label_smoothing,
                ctx.reduction,
                ctx.softcap,
                ce_stats,
                derive_lse_from_loss=ctx.plain_fast_path,
                out=logits,
            )
            dbias = gradient.sum(0).to(bias.dtype) if bias is not None else None
            dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else x.dtype
            gradient = gradient.to(dtype)
            dx = torch.empty(x.shape, device=x.device, dtype=dtype)
            torch.mm(gradient, weight.to(dtype), out=dx)
            dx = dx.to(x.dtype)
            dw = _accumulate_weight(None, gradient, x.to(dtype), weight.dtype)
        else:
            labels, _ = ce._prepare_targets(target, weight.shape[0], ctx.ignore_index)
            weights = (
                ce_weight.float().contiguous()
                if ce_weight is not None
                else torch.empty(0, device=x.device, dtype=torch.float32)
            )
            normalizers = ce._normalizers_from_stats(ce_stats, ce_weight, weight.shape[0])
            # Context inputs are detached, while this low-level interface requests
            # every projection gradient. Resolve the budget with dW enabled.
            rows = _projection_chunk_rows(x, weight.detach().requires_grad_(True), bias, ctx.accum_dtype, False)
            loss = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
            dx, dw, dbias = _project_chunks(
                x,
                weight,
                bias,
                labels,
                weights,
                normalizers,
                options,
                rows,
                (True, True, False, bias is not None),
                None,
                upstream,
                outputs=(loss, loss, loss, labels),
            )
    return (dx, dw, None, dbias) + (None,) * 13


class LigerFusedLinearCrossEntropyFunction(torch.autograd.Function):
    """Linear projection and CE with input, projection-weight and bias gradients.

    Large projections use token chunks and ``accum_dtype`` for gradient sums.
    With ``accum_dtype=None``, weight and bias sums use their parameter dtypes.
    An explicit dtype overrides both accumulation buffers; returned gradients
    always match their parameter dtypes.
    Scalar losses precompute gradients when computation, accumulation and saved
    gradients avoid FP16. Other cases recompute chunks in backward with the
    actual upstream gradient.
    """

    supports_inner_impl_dispatch = False

    @staticmethod
    @amp_custom_fwd
    def forward(
        ctx,
        input,
        weight,
        target,
        bias=None,
        ce_weight=None,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="mean",
        softcap=None,
        return_z_loss=False,
        accum_dtype=None,
        use_token_scaling=False,
        return_token_accuracy=False,
        return_predicted_tokens=False,
        ce_impl=None,
        ce_mode=None,
    ):
        # ce_impl/ce_mode are legacy signature slots, as in Triton-Ascend.
        _validate_projection(input, weight, bias, accum_dtype, use_token_scaling)
        with device_context(input.device):
            needs_gradient = input.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
            ce._validate(
                input,
                target,
                ce_weight,
                ignore_index,
                lse_square_scale,
                label_smoothing,
                reduction,
                softcap,
                return_z_loss,
                return_token_accuracy,
                return_predicted_tokens,
                torch.float32,
                False,
                vocab_size=weight.shape[0],
            )
            rows = _projection_chunk_rows(input, weight, bias, accum_dtype, use_token_scaling)
            ctx.chunked = rows < input.shape[0]
            if ctx.chunked:
                options = dict(
                    ce_weight=ce_weight,
                    ignore_index=ignore_index,
                    lse_square_scale=lse_square_scale,
                    label_smoothing=label_smoothing,
                    reduction=reduction,
                    softcap=softcap,
                    return_z_loss=return_z_loss,
                    accum_dtype=accum_dtype,
                    use_token_scaling=use_token_scaling,
                    return_token_accuracy=return_token_accuracy,
                    return_predicted_tokens=return_predicted_tokens,
                )
                return _chunked_forward(ctx, input, weight, target, bias, options, rows)
            # Complete the small D2H transfer while the independent projection runs.
            labels, metadata = ce._target_metadata(target, weight.shape[0], ignore_index)
            host_metadata = torch.empty_like(metadata, device="cpu", pin_memory=True)
            host_metadata.copy_(metadata, non_blocking=True)
            ready = torch.npu.Event()
            ready.record()
            logits = input @ weight.t()
            ctx.projection_dtype = logits.dtype
            if bias is not None:
                logits = logits + bias
            logits.requires_grad_(needs_gradient)
            ready.synchronize()
            totals = host_metadata.tolist()
            if totals[1]:
                raise ValueError("target is out of bounds")
            # CE saves row statistics; backward reuses this private projection.
            factors = _target_probabilities(logits, target, ignore_index, softcap) if use_token_scaling else None
            outputs, saved, normalizers = ce._forward(
                logits,
                target,
                ce_weight,
                ignore_index,
                lse_square_scale,
                label_smoothing,
                reduction,
                softcap,
                needs_gradient,
                return_z_loss=return_z_loss,
                return_token_accuracy=return_token_accuracy,
                return_predicted_tokens=return_predicted_tokens,
                loss_dtype=torch.float32,
                return_row_losses=use_token_scaling,
                prepared_targets=(labels, int(totals[0])),
            )
            loss, z_loss, accuracy, predictions = outputs
            if use_token_scaling:
                loss = loss * factors
                if z_loss is not None:
                    z_loss = z_loss * factors
                if reduction != "none":
                    loss = loss.sum()
                    if z_loss is not None:
                        z_loss = z_loss.sum()
                    if accuracy is not None:
                        accuracy = accuracy.sum() / (target != ignore_index).sum().clamp(min=1)
            if z_loss is not None:
                z_loss = z_loss.to(input.dtype)
            if needs_gradient:
                ctx.save_for_backward(input, weight, bias, *saved)
            ctx.ce_options = (lse_square_scale, label_smoothing, softcap)
            ctx.consumed = False
            ctx.normalizers = normalizers
            ctx.factors = factors
            ctx.bias_dtype = bias.dtype if bias is not None else None
            return loss, z_loss, accuracy, predictions

    @staticmethod
    @amp_custom_bwd
    @once_differentiable
    def backward(ctx, grad_output, _grad_z, _grad_accuracy, _grad_tokens):
        if ctx.chunked:
            input = ctx.saved_tensors[0]
            with device_context(input.device):
                dx, dw, dbias = _chunked_backward(ctx, grad_output)
            gradients = (dx, dw, None, dbias)
            count = len(ctx.needs_input_grad)
            return gradients[:count] + (None,) * max(0, count - len(gradients))
        input, weight, bias, *saved = ctx.saved_tensors
        with device_context(input.device):
            if ctx.consumed:
                # retain_graph preserves tensors, but cannot restore an in-place
                # kernel's writes. Only repeated backward pays for recomputation.
                logits = input @ weight.t()
                if bias is not None:
                    logits = logits + bias
                saved = (logits, saved[1], saved[2])
            upstream = grad_output
            if ctx.factors is not None:
                upstream = upstream * ctx.factors.to(upstream.dtype)
            gradient = ce._backward(saved, upstream, ctx.normalizers, *ctx.ce_options, in_place=True)
            ctx.consumed = True
            dbias = (
                gradient.sum(dim=0).to(ctx.bias_dtype)
                if ctx.bias_dtype is not None and ctx.needs_input_grad[3]
                else None
            )
            gradient = gradient.to(ctx.projection_dtype)
            dx = dw = None
            if ctx.needs_input_grad[0]:
                dx = torch.empty(input.shape, dtype=gradient.dtype, device=input.device)
                torch.mm(gradient, weight.to(gradient.dtype), out=dx)
                dx = dx.to(input.dtype)
            if ctx.needs_input_grad[1]:
                dw = torch.empty(weight.shape, dtype=gradient.dtype, device=weight.device)
                torch.mm(gradient.t(), input.to(gradient.dtype), out=dw)
                dw = dw.to(weight.dtype)
        gradients = (dx, dw, None, dbias)
        count = len(ctx.needs_input_grad)
        return gradients[:count] + (None,) * max(0, count - len(gradients))
