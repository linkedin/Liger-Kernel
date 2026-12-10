"""TileLang RMSNorm forward and backward for Ascend 950.

SIMD row tiles handle rows that fit in UB. Column tiles cover wider rows.
Both paths accumulate the row's squared values in FP32.
Backward accumulates FP32 partial weight gradients and reduces them without
atomics. Row counts remain dynamic.
"""

import tilelang
import tilelang.ascend.language as T
import torch

from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

from liger_kernel.ops.tilelang.ascend.utils import DTYPE_MAP
from liger_kernel.ops.tilelang.ascend.utils import get_npu_ub_size
from liger_kernel.ops.tilelang.ascend.utils import get_npu_vector_cores
from liger_kernel.ops.tilelang.ascend.utils import load_float
from liger_kernel.ops.tilelang.ascend.utils import store_float

_CASTING_MODES = {"llama": 0, "gemma": 1, "none": -1}
# Reserve space for the VF stack and compiler scratch.
_UB_RESERVED_BYTES = 16 * 1024


@T.macro
def _round_vector(value, dtype):
    if dtype != "float32":
        value = T.simd.vcvt(T.simd.vcvt(value, dtype, sat=False), "float32")
    return value


@T.macro
def _store_rstd(buf, row, inv, dtype):
    if dtype == "float32":
        T.simd.vsts(buf[0, row], inv, dist="ONEPT_B32")
    else:
        T.simd.vsts(buf[0, row], T.simd.vcvt(inv, dtype, sat=False), dist="ONEPT_B16")


@T.macro
def _load_rstd(buf, row, dtype):
    if dtype == "float32":
        inv = T.simd.vld(buf[0, row], dist="BRC_B32")
    else:
        inv = T.simd.vcvt(T.simd.vld(buf[0, row], dist="BRC_B16"), "float32")
    return inv


@T.macro
def _inverse_rms(total, hidden, eps, one, eps_dtype="float32"):
    mean = T.simd.vmuls(total, 1.0 / hidden)
    if eps_dtype == "float32":
        variance = T.simd.vadds(mean, eps)
    else:
        rounded_eps = _round_vector(T.simd.vdup(eps, "float32"), eps_dtype)
        variance = T.simd.vadd(mean, rounded_eps)
    return T.simd.vdiv(one, T.simd.vsqrt(variance, precision="ftz_true"), precision="ftz_true")


@T.macro
def _load_masked_float(buf, offset, col, valid, dtype, mask_tail):
    value = load_float(buf, offset, dtype)
    if mask_tail:
        # Full vector loads are safe in UB. Clear padding before arithmetic.
        mask = T.simd.update_mask(T.min(64, valid - col))
        value = T.simd.vsel(value, T.simd.vdup(0.0, "float32"), mask)
    return value


# Full-row kernels


@T.macro
def _load_row_float(buf, row, col, hidden, dtype):
    width = (hidden + 63) // 64 * 64
    return _load_masked_float(buf, row * width + col, col, hidden, dtype, hidden % 64 != 0)


@T.macro
def _row_rstd(x, r, hidden, casting_mode, eps, one):
    """Compute one row's inverse RMS with the requested rounding."""
    dtype = x.dtype
    native_squares = casting_mode == -1 and dtype != "float32"
    width = (hidden + 63) // 64 * 64
    acc = T.simd.alloc_var("float32")
    if hidden % 256 == 0 and not native_squares:
        accs = T.simd.alloc_local((4,), "float32")
        for j in T.unroll(4, explicit=True):
            accs[j] = T.simd.vdup(0.0, "float32")
        for group in T.serial(hidden // 256):
            for j in T.unroll(4, explicit=True):
                xv = _load_row_float(x, r, group * 256 + j * 64, hidden, dtype)
                T.simd.vmula(accs[j], xv, xv)
        acc = T.simd.vadd(T.simd.vadd(accs[0], accs[1]), T.simd.vadd(accs[2], accs[3]))
    else:
        acc = T.simd.vdup(0.0, "float32")
        for i in T.unroll(width // 64, unroll_factor=4):
            xv = _load_row_float(x, r, i * 64, hidden, dtype)
            if native_squares:
                # Preserve the input dtype for each square in "none" mode.
                squares = _round_vector(T.simd.vmul(xv, xv), dtype)
                acc = T.simd.vadd(acc, squares)
            else:
                T.simd.vmula(acc, xv, xv)
    total = T.simd.vdupv(T.simd.vcadd(acc))
    return _inverse_rms(total, hidden, eps, one, dtype if casting_mode == -1 else "float32")


@T.macro
def _forward_scale(value, offset, dtype, weight_dtype, casting_mode):
    """Preserve native weight-plus-offset arithmetic in \"none\" mode."""
    if casting_mode == -1 and dtype != "float32":
        rounded_offset = _round_vector(T.simd.vdup(offset, "float32"), dtype)
        if weight_dtype == "float32":
            scale = T.simd.vadd(value, rounded_offset)
        else:
            scale_dtype = "float16" if dtype == "float16" or weight_dtype == "float16" else "bfloat16"
            native = T.simd.vcvt(value, scale_dtype, sat=False)
            native_offset = T.simd.vcvt(rounded_offset, scale_dtype, sat=False)
            scale = T.simd.vadd(native, native_offset)
            scale = T.simd.vcvt(scale, "float32")
    else:
        scale = T.simd.vadds(value, offset)
    return scale


@T.macro
def _normalize_row(x, w, y, r, hidden, casting_mode, affine, offset, inv):
    """Normalize one row and apply its optional affine weight."""
    dtype = x.dtype
    weight_dtype = w.dtype
    width = (hidden + 63) // 64 * 64
    vectors = width // 64
    unroll_factor = vectors if 4 < vectors <= 8 else 4
    for i in T.unroll(vectors, unroll_factor=unroll_factor):
        xv = _load_row_float(x, r, i * 64, hidden, dtype)
        normalized = T.simd.vmul(xv, inv)
        if affine:
            if casting_mode == 0:
                normalized = _round_vector(normalized, dtype)
            wv = _load_row_float(w, 0, i * 64, hidden, weight_dtype)
            scale = _forward_scale(wv, offset, dtype, weight_dtype, casting_mode)
            result = T.simd.vmul(normalized, scale)
        else:
            result = normalized
        store_float(y, r * width + i * 64, result, dtype)


@T.macro
def _backward_scale(w, col, hidden, offset):
    weight_dtype = w.dtype
    scale = _load_row_float(w, 0, col, hidden, weight_dtype)
    # FP32 weights already include offset, prepared once before the pipeline.
    if weight_dtype != "float32":
        scale = T.simd.vadds(scale, offset)
    return scale


@T.macro
def _row_correction(x, w, dy, inv, r, hidden, affine, offset):
    """Reduce the weighted gradient dot product and scale it once per row."""
    dtype = x.dtype
    width = (hidden + 63) // 64 * 64
    count = 4 if hidden % 256 == 0 else 1
    zero = T.simd.vdup(0.0, "float32")
    accs = T.simd.alloc_local((count,), "float32")
    for j in T.unroll(count, explicit=True):
        accs[j] = zero
    for group in T.serial(width // (64 * count)):
        for j in T.unroll(count, explicit=True):
            i = group * count + j
            xv = _load_row_float(x, r, i * 64, hidden, dtype)
            gv = _load_row_float(dy, r, i * 64, hidden, dtype)
            if affine:
                scale = _backward_scale(w, i * 64, hidden, offset)
                grad = T.simd.vmul(gv, scale)
            else:
                grad = gv
            T.simd.vmula(accs[j], grad, xv)
    if count == 4:
        total = T.simd.vadd(T.simd.vadd(accs[0], accs[1]), T.simd.vadd(accs[2], accs[3]))
    else:
        total = accs[0]
    total = T.simd.vdupv(T.simd.vcadd(total))
    return T.simd.vmuls(T.simd.vmul(T.simd.vmul(total, inv), inv), -1.0 / hidden)


@T.macro
def _backward_row(x, w, dy, dx, dw, r, inv, corr, hidden, casting_mode, affine, needs_dw, offset):
    """Use the row statistics in registers to compute dX and accumulate dW."""
    dtype = x.dtype
    weight_dtype = w.dtype
    width = (hidden + 63) // 64 * 64
    for i in T.unroll(width // 64, unroll_factor=2 if hidden % 128 == 0 else 1):
        if affine:
            scale = _backward_scale(w, i * 64, hidden, offset)
        if needs_dw:
            acc_dw = T.simd.alloc_var("float32")
            acc_dw = T.simd.vld(dw[i * 64])
        xv = _load_row_float(x, r, i * 64, hidden, dtype)
        gv = _load_row_float(dy, r, i * 64, hidden, dtype)
        if affine:
            grad = T.simd.vmul(gv, scale)
        else:
            grad = gv
        result = T.simd.alloc_var("float32")
        result = grad
        T.simd.vmula(result, xv, corr)
        result = T.simd.vmul(inv, result)
        store_float(dx, r * width + i * 64, result, dtype)
        if needs_dw:
            normalized = T.simd.vmul(xv, inv)
            if casting_mode == 0:
                normalized = _round_vector(normalized, dtype)
            if weight_dtype == "float32" and (casting_mode != 0 or dtype == "float32"):
                T.simd.vmula(acc_dw, gv, normalized)
            else:
                contribution = T.simd.vmul(gv, normalized)
                if casting_mode == 0:
                    contribution = _round_vector(contribution, dtype)
                acc_dw = T.simd.vadd(acc_dw, contribution)
            T.simd.vsts(dw[i * 64], acc_dw)


@tilelang.jit(target="ascend", out_idx=[])
def rms_norm_forward_kernel(dtype, weight_dtype, hidden, cores, casting_mode, affine, row_tile, stages, x_stride=None):
    rows = T.dynamic("rows", "int64")
    width = (hidden + 63) // 64 * 64

    # Only the saved statistic is narrowed; normalization uses the FP32 inverse.
    rstd_dtype = dtype if casting_mode == -1 else "float32"

    @T.prim_func
    def main(
        X: T.StridedTensor((rows, hidden), (x_stride or hidden, 1), dtype),
        W: T.Tensor((hidden,), weight_dtype),
        Y: T.Tensor((rows, hidden), dtype),
        RSTD: T.Tensor((rows,), rstd_dtype),
        eps: T.float32,
        offset: T.float32,
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((row_tile * width,), dtype)
            w = T.alloc_shared((width,), weight_dtype)
            y = T.alloc_shared((row_tile * width,), dtype)
            rstd = T.alloc_shared((1, 8 if rstd_dtype == "float32" else 16), rstd_dtype)
            T.annotate_buffer_versions({x: stages, w: 1, y: stages, rstd: stages})
            if affine:
                T.copy(W, w[:hidden])
            x_rows = T.Tensor((row_tile, width), dtype, x.data)
            y_rows = T.Tensor((row_tile, width), dtype, y.data)
            for step in T.Pipelined(T.ceildiv(T.ceildiv(rows, row_tile) - core, cores), num_stages=stages):
                start = (step * cores + core) * row_tile
                valid = T.cast(T.min(row_tile, rows - start), "int32")
                T.copy(X[start : start + valid, :], x_rows[:valid, :hidden])
                with T.SimdVF():
                    one = T.simd.vdup(1.0, "float32")
                    for r in T.serial(valid):
                        inv = _row_rstd(x, r, hidden, casting_mode, eps, one)
                        _store_rstd(rstd, r, inv, rstd_dtype)
                        _normalize_row(x, w, y, r, hidden, casting_mode, affine, offset, inv)
                T.copy(y_rows[:valid, :hidden], Y[start : start + valid, :], l2_cache_ctrl=0)
                T.copy(rstd[0, :valid], RSTD[start : start + valid], l2_cache_ctrl=0)

    return main


@tilelang.jit(target="ascend", out_idx=[])
def rms_norm_backward_kernel(
    dtype,
    weight_dtype,
    hidden,
    cores,
    casting_mode,
    affine,
    needs_dw,
    row_tile,
    stages,
    x_stride=None,
    dy_stride=None,
):
    rows = T.dynamic("rows", "int64")
    width = (hidden + 63) // 64 * 64

    rstd_dtype = dtype if casting_mode == -1 else "float32"
    rstd_stride = max(row_tile, 8 if rstd_dtype == "float32" else 16)

    @T.prim_func
    def main(
        X: T.StridedTensor((rows, hidden), (x_stride or hidden, 1), dtype),
        W: T.Tensor((hidden,), weight_dtype),
        DY: T.StridedTensor((rows, hidden), (dy_stride or hidden, 1), dtype),
        RSTD: T.Tensor((rows,), rstd_dtype),
        DX: T.Tensor((rows, hidden), dtype),
        DW: T.Tensor((cores, hidden) if needs_dw else (rows,), "float32" if needs_dw else rstd_dtype),
        DW_FINAL: T.Tensor((hidden,), weight_dtype),
        offset: T.float32,
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((row_tile * width,), dtype)
            w = T.alloc_shared((width,), weight_dtype)
            dy = T.alloc_shared((row_tile * width,), dtype)
            dx = T.alloc_shared((row_tile * width,), dtype)
            dw = T.alloc_shared((width,), "float32")
            rstd = T.alloc_shared((1, rstd_stride), rstd_dtype)
            T.annotate_buffer_versions({x: stages, w: 1, dy: stages, dx: stages, dw: 1, rstd: stages})
            if affine:
                T.copy(W, w[:hidden])
            if needs_dw or (affine and weight_dtype == "float32"):
                with T.SimdVF():
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.unroll(width // 64, unroll_factor=2 if hidden % 128 == 0 else 1):
                        if needs_dw:
                            T.simd.vsts(dw[i * 64], zero)
                        if affine and weight_dtype == "float32":
                            scale = T.simd.vadds(T.simd.vld(w[i * 64]), offset)
                            T.simd.vsts(w[i * 64], scale)
            x_rows = T.Tensor((row_tile, width), dtype, x.data)
            dy_rows = T.Tensor((row_tile, width), dtype, dy.data)
            dx_rows = T.Tensor((row_tile, width), dtype, dx.data)
            for step in T.Pipelined(T.ceildiv(T.ceildiv(rows, row_tile) - core, cores), num_stages=stages):
                start = (step * cores + core) * row_tile
                valid = T.cast(T.min(row_tile, rows - start), "int32")
                T.copy(X[start : start + valid, :], x_rows[:valid, :hidden])
                T.copy(DY[start : start + valid, :], dy_rows[:valid, :hidden])
                T.copy(RSTD[start : start + valid], rstd[0, :valid])
                with T.SimdVF():
                    for r in T.serial(valid):
                        inv = _load_rstd(rstd, r, rstd_dtype)
                        corr = _row_correction(x, w, dy, inv, r, hidden, affine, offset)
                        if needs_dw and row_tile > 1:
                            if r > 0:
                                # The next row reads the previous row's partial dW from UB.
                                T.simd.mem_bar("VST_VLD")
                        _backward_row(x, w, dy, dx, dw, r, inv, corr, hidden, casting_mode, affine, needs_dw, offset)
                T.copy(dx_rows[:valid, :hidden], DX[start : start + valid, :], l2_cache_ctrl=0)
            if needs_dw:
                T.copy(dw[:hidden], DW[core, :], l2_cache_ctrl=0)

        if needs_dw:
            with T.Kernel(T.ceildiv(hidden, 64)) as tile:
                partial = T.alloc_shared((cores, 64), "float32")
                result = T.alloc_shared((64,), weight_dtype)
                cols = T.min(64, hidden - tile * 64)
                T.copy(DW[:, tile * 64 : tile * 64 + cols], partial[:, :cols])
                with T.SimdVF():
                    total = T.simd.alloc_var("float32")
                    total = T.simd.vdup(0.0, "float32")
                    for core in T.serial(cores):
                        total = T.simd.vadd(total, T.simd.vld(partial[core, 0]))
                    store_float(result, 0, total, weight_dtype)
                T.copy(result[:cols], DW_FINAL[tile * 64 : tile * 64 + cols], l2_cache_ctrl=0)

    return main


# Column-tiled kernels


@T.macro
def _load_column_float(buf, col, valid, hidden, dtype):
    return _load_masked_float(buf, col, col, valid, dtype, hidden % 64 != 0)


@tilelang.jit(target="ascend", out_idx=[])
def rms_norm_forward_tiled(dtype, weight_dtype, hidden, block, cores, casting_mode, affine, *, reduction_block=None):
    reduction_block = block if reduction_block is None else reduction_block
    rows = T.dynamic("rows", "int64")
    native_squares = casting_mode == -1 and dtype != "float32"
    rstd_dtype = dtype if casting_mode == -1 else "float32"

    @T.prim_func
    def main(
        X: T.Tensor((rows, hidden), dtype),
        W: T.Tensor((hidden,), weight_dtype),
        Y: T.Tensor((rows, hidden), dtype),
        RSTD: T.Tensor((rows,), rstd_dtype),
        eps: T.float32,
        offset: T.float32,
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((reduction_block,), dtype)
            w = T.alloc_shared((block,), weight_dtype)
            y = T.alloc_shared((block,), dtype)
            stat = T.alloc_shared((64,), "float32")
            saved_rstd = T.alloc_shared((1, 1), rstd_dtype)
            T.annotate_buffer_versions({x: 2, w: 2 if affine else 1, y: 2, stat: 1, saved_rstd: 1})
            for row in T.serial(T.cast(core, "int64"), rows, step=cores):
                for tile in T.Pipelined(T.ceildiv(hidden, reduction_block), num_stages=2):
                    start = tile * reduction_block
                    valid = T.min(reduction_block, hidden - start)
                    T.copy(X[row, start : start + valid], x[:valid])
                    with T.SimdVF():
                        acc = T.simd.alloc_var("float32")
                        if tile == 0:
                            acc = T.simd.vdup(0.0, "float32")
                        else:
                            acc = T.simd.vld(stat[0])
                        for i in T.serial(T.ceildiv(valid, 64)):
                            value = _load_column_float(x, i * 64, valid, hidden, dtype)
                            if native_squares:
                                square = _round_vector(T.simd.vmul(value, value), dtype)
                                acc = T.simd.vadd(acc, square)
                            else:
                                T.simd.vmula(acc, value, value)
                        T.simd.vsts(stat[0], acc)
                with T.SimdVF():
                    total = T.simd.vdupv(T.simd.vcadd(T.simd.vld(stat[0])))
                    inv = _inverse_rms(
                        total, hidden, eps, T.simd.vdup(1.0, "float32"), dtype if casting_mode == -1 else "float32"
                    )
                    T.simd.vsts(stat[0], inv, dist="ONEPT_B32")
                    if rstd_dtype != "float32":
                        _store_rstd(saved_rstd, 0, inv, rstd_dtype)
                if rstd_dtype == "float32":
                    T.copy(stat[:1], RSTD[row : row + 1], l2_cache_ctrl=0)
                else:
                    T.copy(saved_rstd[0, :], RSTD[row : row + 1], l2_cache_ctrl=0)
                for tile in T.Pipelined(T.ceildiv(hidden, block), num_stages=2):
                    start = tile * block
                    valid = T.min(block, hidden - start)
                    T.copy(X[row, start : start + valid], x[:valid])
                    if affine:
                        T.copy(W[start : start + valid], w[:valid])
                    with T.SimdVF():
                        inv = T.simd.vld(stat[0], dist="BRC_B32")
                        for i in T.serial(T.ceildiv(valid, 64)):
                            value = _load_column_float(x, i * 64, valid, hidden, dtype)
                            normalized = T.simd.vmul(value, inv)
                            if affine:
                                if casting_mode == 0:
                                    normalized = _round_vector(normalized, dtype)
                                wv = _load_column_float(w, i * 64, valid, hidden, weight_dtype)
                                scale = _forward_scale(wv, offset, dtype, weight_dtype, casting_mode)
                                result = T.simd.vmul(normalized, scale)
                            else:
                                result = normalized
                            store_float(y, i * 64, result, dtype)
                    T.copy(y[:valid], Y[row, start : start + valid], l2_cache_ctrl=0)

    return main


@tilelang.jit(target="ascend", out_idx=[])
def rms_norm_backward_tiled(dtype, weight_dtype, hidden, block, cores, casting_mode, affine, needs_dw, ub_budget):
    rows = T.dynamic("rows", "int64")
    width = (hidden + 63) // 64 * 64
    input_bytes = 4 if dtype == "float32" else 2
    weight_bytes = (4 if weight_dtype == "float32" else 2) if affine else 0
    cache_dw = needs_dw and width * 4 + 2 * (3 * input_bytes + weight_bytes) * block <= ub_budget
    # Fit the partial gradients and output in UB, using wider tiles for fewer rows.
    reduce_limit = ub_budget // (cores * 4 + weight_bytes)
    reduce_block = min(2048, 1 << (reduce_limit.bit_length() - 1))

    rstd_dtype = dtype if casting_mode == -1 else "float32"

    @T.macro
    def compute_tile(x, w, dy, dx, dw, rstd, stat, start, valid, offset, initialize_dw):
        """Specialize initialization outside the SIMD vector loop."""
        with T.SimdVF():
            inv = _load_rstd(rstd, 0, rstd_dtype)
            correction = T.simd.vld(stat[0], dist="BRC_B32")
            for i in T.serial(T.ceildiv(valid, 64)):
                value = _load_column_float(x, i * 64, valid, hidden, dtype)
                grad_y = _load_column_float(dy, i * 64, valid, hidden, dtype)
                grad = grad_y
                if affine:
                    scale = T.simd.vadds(_load_column_float(w, i * 64, valid, hidden, weight_dtype), offset)
                    grad = T.simd.vmul(grad, scale)
                result = T.simd.vmul(inv, T.simd.vsub(grad, T.simd.vmul(value, correction)))
                store_float(dx, i * 64, result, dtype)
                if needs_dw:
                    normalized = T.simd.vmul(value, inv)
                    if casting_mode == 0:
                        normalized = _round_vector(normalized, dtype)
                    contribution = T.simd.vmul(grad_y, normalized)
                    if casting_mode == 0:
                        contribution = _round_vector(contribution, dtype)
                    acc_dw = T.simd.alloc_var("float32")
                    if cache_dw:
                        acc_dw = T.simd.vadd(T.simd.vld(dw[start + i * 64]), contribution)
                    elif initialize_dw:
                        acc_dw = contribution
                    else:
                        acc_dw = T.simd.vadd(T.simd.vld(dw[i * 64]), contribution)
                    T.simd.vsts(dw[(start if cache_dw else 0) + i * 64], acc_dw)

    @T.prim_func
    def main(
        X: T.Tensor((rows, hidden), dtype),
        W: T.Tensor((hidden,), weight_dtype),
        DY: T.Tensor((rows, hidden), dtype),
        RSTD: T.Tensor((rows,), rstd_dtype),
        DX: T.Tensor((rows, hidden), dtype),
        DW: T.Tensor((cores, hidden) if needs_dw else (rows,), "float32" if needs_dw else rstd_dtype),
        DW_FINAL: T.Tensor((hidden,), weight_dtype),
        offset: T.float32,
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((block,), dtype)
            w = T.alloc_shared((block,), weight_dtype)
            dy = T.alloc_shared((block,), dtype)
            dx = T.alloc_shared((block,), dtype)
            dw = T.alloc_shared((width if cache_dw else block,), "float32")
            rstd = T.alloc_shared((1, 1), rstd_dtype)
            stat = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x: 2, w: 2 if affine else 1, dy: 2, dx: 2, dw: 1, rstd: 1, stat: 1})
            if cache_dw:
                with T.SimdVF():
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.serial(width // 64):
                        T.simd.vsts(dw[i * 64], zero)
            for row in T.serial(T.cast(core, "int64"), rows, step=cores):
                T.copy(RSTD[row : row + 1], rstd[0, :])
                for tile in T.Pipelined(T.ceildiv(hidden, block), num_stages=2):
                    start = tile * block
                    valid = T.min(block, hidden - start)
                    T.copy(X[row, start : start + valid], x[:valid])
                    T.copy(DY[row, start : start + valid], dy[:valid])
                    if affine:
                        T.copy(W[start : start + valid], w[:valid])
                    with T.SimdVF():
                        acc = T.simd.alloc_var("float32")
                        if tile == 0:
                            acc = T.simd.vdup(0.0, "float32")
                        else:
                            acc = T.simd.vld(stat[0])
                        for i in T.serial(T.ceildiv(valid, 64)):
                            value = _load_column_float(x, i * 64, valid, hidden, dtype)
                            grad = _load_column_float(dy, i * 64, valid, hidden, dtype)
                            if affine:
                                scale = T.simd.vadds(_load_column_float(w, i * 64, valid, hidden, weight_dtype), offset)
                                grad = T.simd.vmul(grad, scale)
                            T.simd.vmula(acc, grad, value)
                        T.simd.vsts(stat[0], acc)
                with T.SimdVF():
                    total = T.simd.vdupv(T.simd.vcadd(T.simd.vld(stat[0])))
                    inv = _load_rstd(rstd, 0, rstd_dtype)
                    correction = T.simd.vmuls(T.simd.vmul(T.simd.vmul(total, inv), inv), 1.0 / hidden)
                    T.simd.vsts(stat[0], correction, dist="ONEPT_B32")
                for tile in T.Pipelined(T.ceildiv(hidden, block), num_stages=2):
                    start = tile * block
                    valid = T.min(block, hidden - start)
                    T.copy(X[row, start : start + valid], x[:valid])
                    T.copy(DY[row, start : start + valid], dy[:valid])
                    if affine:
                        T.copy(W[start : start + valid], w[:valid])
                    if needs_dw and not cache_dw:
                        if row != core:
                            T.copy(DW[core, start : start + valid], dw[:valid])
                        if row == core:
                            compute_tile(x, w, dy, dx, dw, rstd, stat, start, valid, offset, True)
                        else:
                            compute_tile(x, w, dy, dx, dw, rstd, stat, start, valid, offset, False)
                    else:
                        compute_tile(x, w, dy, dx, dw, rstd, stat, start, valid, offset, False)
                    T.copy(dx[:valid], DX[row, start : start + valid], l2_cache_ctrl=0)
                    if needs_dw and not cache_dw:
                        T.copy(dw[:valid], DW[core, start : start + valid], l2_cache_ctrl=0)
            if cache_dw:
                T.copy(dw[:hidden], DW[core, :], l2_cache_ctrl=0)

        if needs_dw:
            with T.Kernel(T.ceildiv(hidden, reduce_block)) as weight_tile:
                partial = T.alloc_shared((cores, reduce_block), "float32")
                result = T.alloc_shared((reduce_block,), weight_dtype)
                cols = T.min(reduce_block, hidden - weight_tile * reduce_block)
                T.copy(DW[:, weight_tile * reduce_block : weight_tile * reduce_block + cols], partial[:, :cols])
                with T.SimdVF():
                    for i in T.serial(T.ceildiv(cols, 64)):
                        acc = T.simd.alloc_var("float32")
                        acc = T.simd.vdup(0.0, "float32")
                        for r in T.serial(cores):
                            acc = T.simd.vadd(acc, T.simd.vld(partial[r, i * 64]))
                        store_float(result, i * 64, acc, weight_dtype)
                T.copy(
                    result[:cols],
                    DW_FINAL[weight_tile * reduce_block : weight_tile * reduce_block + cols],
                    l2_cache_ctrl=0,
                )

    return main


# Input preparation and launch configuration


def _casting_mode(mode):
    if isinstance(mode, int):
        assert mode in _CASTING_MODES.values(), f"Invalid casting mode: {mode}"
        return mode
    assert mode in _CASTING_MODES, f"Invalid casting mode: {mode}"
    return _CASTING_MODES[mode]


def _validate_input(x, weight):
    if x.device.type != "npu" or x.dtype not in DTYPE_MAP:
        raise ValueError("Ascend TileLang RMSNorm requires an NPU FP16, BF16 or FP32 input")
    if x.ndim == 0 or x.shape[-1] <= 0:
        raise ValueError("Ascend TileLang RMSNorm requires a positive hidden dimension")
    if weight is not None:
        if weight.shape != (x.shape[-1],):
            raise ValueError("RMSNorm weight must be a vector matching the input hidden dimension")
        if weight.device != x.device or weight.dtype not in DTYPE_MAP:
            raise ValueError("RMSNorm weight must be FP16, BF16 or FP32 on the same NPU as the input")


def _flatten_rows(tensor, allow_strided):
    """Flatten a tensor while preserving rows with a DMA-compatible pitch."""
    hidden = tensor.shape[-1]
    if tensor.is_contiguous():
        return tensor if tensor.ndim == 2 else tensor.view(-1, hidden)
    itemsize = tensor.element_size()
    if (
        allow_strided
        and tensor.ndim >= 2
        and tensor.stride(-1) == 1
        and hidden * itemsize % 32 == 0
        and tensor.storage_offset() * itemsize % 32 == 0
    ):
        leading_dims = tuple(zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1])))
        pitch = next((stride for dim, stride in leading_dims if dim > 1), hidden)
        if hidden <= pitch <= 4 * hidden and pitch * itemsize % 32 == 0:
            span = pitch
            for dim, stride in leading_dims:
                if dim != 1 and stride != span:
                    break
                span *= dim
            else:
                return tensor.view(-1, hidden)
    return tensor.contiguous().view(-1, hidden)


def _launch_config(x, weight, backward=False, needs_dw=True):
    """Choose the full-row configuration, or return None if a row cannot fit."""
    ub_budget = get_npu_ub_size(x.device.index) - _UB_RESERVED_BYTES
    # Include the last partial vector in both the row stride and UB budget.
    width = (x.shape[-1] + 63) // 64 * 64
    row_bytes = width * x.dtype.itemsize
    fixed_bytes = width * ((weight.dtype.itemsize if weight is not None else 0) + (4 if backward and needs_dw else 0))
    bytes_per_row = (3 if backward else 2) * row_bytes
    row_slots = (ub_budget - fixed_bytes) // bytes_per_row
    if row_slots < 1:
        return None
    stages = min(2 if backward else 3, row_slots)
    row_limit = row_slots // stages
    vector_cores = get_npu_vector_cores(x.device.index)
    row_cap = 8
    if backward:
        # A larger DMA payload amortizes tile overhead. Use a smaller target
        # for dW, where rows accumulate into the same UB buffer.
        rows_per_core = x.shape[0] // vector_cores
        target_bytes = 8 * 1024
        if not needs_dw:
            # Longer per-core workloads can use larger transfers and still
            # have enough tiles to overlap DMA with computation.
            target_bytes = min(32 * 1024, max(16 * 1024, rows_per_core * row_bytes // 32))
        row_cap = max(4, min(64, target_bytes // row_bytes, rows_per_core // 8))
    row_tile = 1 << (min(row_cap, row_limit).bit_length() - 1)
    cores = min((x.shape[0] + row_tile - 1) // row_tile, vector_cores)
    return cores, row_tile, stages


def _tiled_launch_config(x, weight, backward=False, needs_dw=True):
    """Choose the column tile and core count within the UB budget."""
    ub_budget = get_npu_ub_size(x.device.index) - _UB_RESERVED_BYTES
    hidden = x.shape[-1]
    weight_bytes = weight.dtype.itemsize if weight is not None else 0
    bytes_per_element = 2 * ((3 if backward else 2) * x.dtype.itemsize + weight_bytes)
    dw_bytes = ((hidden + 63) // 64 * 64) * 4 if backward and weight is not None and needs_dw else 0
    # Cache the full dW only when at least a 1K column tile still fits.
    if dw_bytes and ub_budget - dw_bytes >= bytes_per_element * 1024:
        limit = (ub_budget - dw_bytes) // bytes_per_element
    else:
        limit = ub_budget // (bytes_per_element + (4 if dw_bytes else 0))
    block = min(max(128, 1 << (hidden - 1).bit_length()), 1 << (limit.bit_length() - 1))
    cores = min(x.shape[0], get_npu_vector_cores(x.device.index))
    return block, cores


def _tiled_forward_config(x, weight):
    block, cores = _tiled_launch_config(x, weight)
    reduction_block = block
    if weight is not None and x.shape[0] >= 4 * cores:
        # Reserve both versions of the weight and output tiles before
        # assigning the remaining UB space to the input reduction tile.
        input_bytes = x.element_size()
        output_phase_bytes = 2 * block * (weight.element_size() + input_bytes)
        ub_budget = get_npu_ub_size(x.device.index) - _UB_RESERVED_BYTES
        limit = (ub_budget - output_phase_bytes) // (2 * input_bytes) // 64 * 64
        reduction_block = max(block, min(2 * block, limit))
    return block, cores, reduction_block


def rms_norm_forward(X, W, eps, offset, casting_mode, *, allow_strided=False):
    """Return output, flattened input, inverse RMS and casting mode."""
    x, weight = X, W
    _validate_input(x, weight)
    casting_mode = _casting_mode(casting_mode)
    shape = x.shape
    x = _flatten_rows(x, allow_strided)
    weight = weight.contiguous() if weight is not None else None
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    rstd = torch.empty(x.shape[0], device=x.device, dtype=x.dtype if casting_mode == -1 else torch.float32)
    if x.numel():
        with torch.npu.device(x.device):
            hidden = x.shape[1]
            affine = weight is not None
            w_arg = weight if affine else x[0]
            dtype, weight_dtype = DTYPE_MAP[x.dtype], DTYPE_MAP[w_arg.dtype]
            config = _launch_config(x, weight)
            if config is not None:
                cores, row_tile, stages = config
                kernel = rms_norm_forward_kernel(
                    dtype,
                    weight_dtype,
                    hidden,
                    cores,
                    casting_mode,
                    affine,
                    row_tile,
                    stages,
                    x.stride(0) if not x.is_contiguous() else None,
                )
            else:
                x = x.contiguous()
                block, cores, reduction_block = _tiled_forward_config(x, weight)
                kernel = rms_norm_forward_tiled(
                    dtype,
                    weight_dtype,
                    hidden,
                    block,
                    cores,
                    casting_mode,
                    affine,
                    reduction_block=reduction_block,
                )
            kernel(x, w_arg, y, rstd, float(eps), float(offset))
    return (y if len(shape) == 2 else y.view(shape)), x, rstd, casting_mode


def _rms_norm_backward(dy, x, weight, rstd, offset, casting_mode, in_place, needs_dw):
    """Launch backward with a resolved casting mode and contiguous weight."""
    shape = dy.shape
    dy = _flatten_rows(dy, allow_strided=not in_place)
    affine = weight is not None
    dx = dy if in_place else torch.empty(dy.shape, device=dy.device, dtype=dy.dtype)
    needs_dw = affine and needs_dw
    dw = torch.empty_like(weight) if needs_dw else None
    if not x.numel():
        if dw is not None:
            dw.zero_()
        return (dx if not in_place and len(shape) == 2 else dx.view(shape)), dw
    with torch.npu.device(x.device):
        hidden = x.shape[1]
        w_arg = weight if affine else x[0]
        dtype, weight_dtype = DTYPE_MAP[x.dtype], DTYPE_MAP[w_arg.dtype]
        config = _launch_config(x, weight, backward=True, needs_dw=needs_dw)
        if config is not None:
            cores, row_tile, stages = config
            kernel = rms_norm_backward_kernel(
                dtype,
                weight_dtype,
                hidden,
                cores,
                casting_mode,
                affine,
                needs_dw,
                row_tile,
                stages,
                x.stride(0) if not x.is_contiguous() else None,
                dy.stride(0) if not dy.is_contiguous() else None,
            )
        else:
            x, dy = x.contiguous(), dy.contiguous()
            block, cores = _tiled_launch_config(x, weight, backward=True, needs_dw=needs_dw)
            kernel = rms_norm_backward_tiled(
                dtype,
                weight_dtype,
                hidden,
                block,
                cores,
                casting_mode,
                affine,
                needs_dw,
                get_npu_ub_size(x.device.index) - _UB_RESERVED_BYTES,
            )
        # The kernel ignores both dW arguments when the weight is frozen.
        partial = torch.empty((cores, hidden), device=x.device, dtype=torch.float32) if needs_dw else rstd
        kernel(x, w_arg, dy, rstd, dx, partial, dw if needs_dw else w_arg, float(offset))
    # A distinct view lets autograd reuse an in-place gradient without copying it.
    return (dx if not in_place and len(shape) == 2 else dx.view(shape)), dw


def rms_norm_backward(dY, X, W, RSTD, offset, casting_mode, in_place):
    casting_mode = _casting_mode(casting_mode)
    weight = W.contiguous() if W is not None else None
    return _rms_norm_backward(dY, X, weight, RSTD, offset, casting_mode, in_place, needs_dw=True)


class LigerRMSNormFunction(torch.autograd.Function):
    """First-order RMSNorm autograd with optional upstream-gradient reuse."""

    @staticmethod
    def forward(ctx, X, W, eps, offset=0.0, casting_mode="llama", in_place=True, row_mode=None):
        x = X.full_tensor() if isinstance(X, DTensor) else X
        # Save the contiguous weight for backward to reuse.
        weight = W.contiguous() if W is not None else None
        y, x, rstd, casting_mode = rms_norm_forward(x, weight, eps, offset, casting_mode, allow_strided=True)
        ctx.save_for_backward(x, weight, rstd)
        ctx.offset, ctx.casting_mode, ctx.in_place = float(offset), casting_mode, in_place
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dY):
        if isinstance(dY, DTensor):
            dY = dY.full_tensor()
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _rms_norm_backward(
            dY, x, weight, rstd, ctx.offset, ctx.casting_mode, ctx.in_place, ctx.needs_input_grad[1]
        )
        return (dx, dw, None, None, None, None, None)[: len(ctx.needs_input_grad)]
