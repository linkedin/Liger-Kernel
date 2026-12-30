"""RoPE for Ascend 950 with full and partial rotation.

The BSND kernel rotates Q/K together, reusing phases across head groups.
Partial rotation and half-width phases need no temporary GM tensors.
Head-major tiles share one grouped kernel for single tensors and Q/K pairs.
Unaligned half rows use SIMT, and narrow BF16 rows use register permutations.
Inputs and upstream gradients remain unchanged.
"""

import tilelang
import tilelang.ascend.language as T
import torch

from torch.autograd.function import once_differentiable

from liger_kernel.ops.backends._ascend.ops.tilelang.utils import DTYPE_MAP
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_ub_size
from liger_kernel.ops.backends._ascend.ops.tilelang.utils import get_npu_vector_cores
from liger_kernel.ops.utils import device_context


@T.macro
def _rotate_half(a, b, cos, sin, mask, backward):
    ac = T.simd.vmul(a, cos, mask)
    bc = T.simd.vmul(b, cos, mask)
    bs = T.simd.vmul(b, sin, mask)
    ass = T.simd.vmul(a, sin, mask)
    if backward:
        return T.simd.vadd(ac, bs, mask), T.simd.vsub(bc, ass, mask)
    return T.simd.vsub(ac, bs, mask), T.simd.vadd(bc, ass, mask)


@tilelang.jit(target="ascend")
def _bsnd_kernel(B, Hq, Hk, S, D, R, P, Cb, dtype, phase_dtype, backward, num_cores, group, rows, stages=2):
    """Process contiguous BSND storage while accepting logical BNSD tensors."""
    half = R // 2
    pitch = D
    phase_pitch = P
    gq, gk = tilelang.cdiv(Hq, group), tilelang.cdiv(Hk, group)
    k_heads = Hk if Hk else Hq
    tiles = tilelang.cdiv(S, rows)
    tasks = B * (gq + gk) * tiles
    cores = min(num_cores, tasks)

    @T.macro
    def process(X, Y, Cos, Sin, x, y, c, s, b, hstart, start, heads, valid):
        cb = b if Cb != 1 else 0
        T.copy(X[b, start : start + valid, hstart : hstart + heads, :], x[:valid, :heads, :D], l2_cache_ctrl=4)
        T.copy(Cos[cb, start : start + valid, :], c[:valid, :P], l2_cache_ctrl=1)
        T.copy(Sin[cb, start : start + valid, :], s[:valid, :P], l2_cache_ctrl=1)
        with T.SimdVF():
            cm = T.simd.pset(16)
            for row in T.serial(valid):
                for chunk in T.serial(tilelang.cdiv(half, 64)):
                    lane = chunk * 64
                    mask = T.simd.update_mask(T.min(64, half - lane), 32)
                    if phase_dtype == "float32":
                        cv = T.simd.vld(c[row, lane])
                        sv = T.simd.vld(s[row, lane])
                    else:
                        cv = T.simd.vcvt(T.simd.vld(c[row, lane], dist="UNPK_B16"), "float32", cm, part=0)
                        sv = T.simd.vcvt(T.simd.vld(s[row, lane], dist="UNPK_B16"), "float32", cm, part=0)
                    for h in T.serial(heads):
                        if dtype == "float32":
                            a = T.simd.vld(x[row, h, lane])
                            bv = T.simd.vld(x[row, h, lane + half])
                        else:
                            a = T.simd.vcvt(T.simd.vld(x[row, h, lane], dist="UNPK_B16"), "float32", cm, part=0)
                            bv = T.simd.vcvt(T.simd.vld(x[row, h, lane + half], dist="UNPK_B16"), "float32", cm, part=0)
                        first, second = _rotate_half(a, bv, cv, sv, mask, backward)
                        if dtype == "float32":
                            T.simd.vsts(y[row, h, lane], first, mask)
                            T.simd.vsts(y[row, h, lane + half], second, mask)
                        else:
                            T.simd.vsts(
                                y[row, h, lane], T.simd.vcvt(first, dtype, mask, sat=False), mask, dist="PK_B32"
                            )
                            T.simd.vsts(
                                y[row, h, lane + half], T.simd.vcvt(second, dtype, mask, sat=False), mask, dist="PK_B32"
                            )
        T.copy(y[:valid, :heads, :D], Y[b, start : start + valid, hstart : hstart + heads, :])

    @T.prim_func
    def main(
        Q: T.StridedTensor((B, Hq, S, D), (S * Hq * D, D, Hq * D, 1), dtype),
        K: T.StridedTensor((B, k_heads, S, D), (S * k_heads * D, D, k_heads * D, 1), dtype),
        Cos: T.Tensor((Cb, S, P), phase_dtype),
        Sin: T.Tensor((Cb, S, P), phase_dtype),
        Qout: T.StridedTensor((B, Hq, S, D), (S * Hq * D, D, Hq * D, 1), dtype),
        Kout: T.StridedTensor((B, k_heads, S, D), (S * k_heads * D, D, k_heads * D, 1), dtype),
    ):
        Q_bsnd = T.Tensor((B, S, Hq, D), dtype, Q.data)
        K_bsnd = T.Tensor((B, S, Hk, D), dtype, K.data)
        Qo_bsnd = T.Tensor((B, S, Hq, D), dtype, Qout.data)
        Ko_bsnd = T.Tensor((B, S, Hk, D), dtype, Kout.data)
        with T.Kernel(cores) as core:
            # vld is unpredicated. Extra UB space keeps the last masked load in bounds.
            x = T.alloc_shared((rows + 1, group, pitch), dtype)
            y = T.alloc_shared((rows + 1, group, pitch), dtype)
            c = T.alloc_shared((rows + tilelang.cdiv(64, P), phase_pitch), phase_dtype)
            s = T.alloc_shared((rows + tilelang.cdiv(64, P), phase_pitch), phase_dtype)
            T.annotate_buffer_versions({x: stages, c: stages, s: stages})
            if R == D:
                T.annotate_buffer_versions({y: stages})
            for wave in T.Pipelined(T.ceildiv(tasks - core, cores), num_stages=stages):
                task = wave * cores + core
                b = task // ((gq + gk) * tiles)
                g = task // tiles % (gq + gk)
                start = task % tiles * rows
                valid = T.min(rows, S - start)
                if g < gq:
                    hstart = g * group
                    heads = T.min(group, Hq - hstart)
                    process(Q_bsnd, Qo_bsnd, Cos, Sin, x, (x if R < D else y), c, s, b, hstart, start, heads, valid)
                else:
                    hstart = (g - gq) * group
                    heads = T.min(group, Hk - hstart)
                    process(K_bsnd, Ko_bsnd, Cos, Sin, x, (x if R < D else y), c, s, b, hstart, start, heads, valid)

    return main


def _simd_group(half, dtype, phase_dtype, backward, *, unroll=False):
    chunks = tilelang.cdiv(half, 64)

    @T.macro
    def compute_group(x, c, s, y, valid, heads):
        with T.SimdVF():
            convert_mask = T.simd.pset(16)
            for row in T.serial(valid):
                for chunk in T.serial(chunks):
                    lane = chunk * 64
                    mask = T.simd.update_mask(T.min(64, half - lane), 32)
                    if phase_dtype == "float32":
                        ca = T.simd.vld(c[row, lane])
                        sa = T.simd.vld(s[row, lane])
                    else:
                        car = T.simd.vld(c[row, lane], dist="UNPK_B16")
                        sar = T.simd.vld(s[row, lane], dist="UNPK_B16")
                        ca = T.simd.vcvt(car, "float32", convert_mask, part=0)
                        sa = T.simd.vcvt(sar, "float32", convert_mask, part=0)
                    for hi in T.unroll(heads, explicit=True) if unroll else T.serial(heads):
                        if dtype == "float32":
                            a = T.simd.vld(x[hi, row, lane])
                            bval = T.simd.vld(x[hi, row, lane + half])
                        else:
                            ar = T.simd.vld(x[hi, row, lane], dist="UNPK_B16")
                            br = T.simd.vld(x[hi, row, lane + half], dist="UNPK_B16")
                            a = T.simd.vcvt(ar, "float32", convert_mask, part=0)
                            bval = T.simd.vcvt(br, "float32", convert_mask, part=0)
                        first, second = _rotate_half(a, bval, ca, sa, mask, backward)
                        if dtype == "float32":
                            T.simd.vsts(y[hi, row, lane], first, mask)
                            T.simd.vsts(y[hi, row, lane + half], second, mask)
                        else:
                            # NOSAT preserves the reference's infinity on overflow.
                            first_out = T.simd.vcvt(first, dtype, mask, sat=False)
                            second_out = T.simd.vcvt(second, dtype, mask, sat=False)
                            T.simd.vsts(y[hi, row, lane], first_out, mask, dist="PK_B32")
                            T.simd.vsts(y[hi, row, lane + half], second_out, mask, dist="PK_B32")

    return compute_group


@tilelang.jit(target="ascend")
def _grouped_kernel(
    B,
    Hq,
    Hk,
    S,
    D,
    Cb,
    dtype,
    phase_dtype,
    backward,
    num_cores,
    group=4,
    rows=32,
    stages=2,
    sequence=False,
    strides_q=None,
    strides_k=None,
):
    """Head-major tiles, with optional phase reuse across a whole sequence tile.

    Hk=0 processes only Q; its input/output are also passed as the unused K
    arguments. Scalar Q/K selection stays outside the vector execution scope.
    """
    pitch = _simd_row_pitch(D)
    groups_q, groups_k = tilelang.cdiv(Hq, group), tilelang.cdiv(Hk, group)
    groups = groups_q + groups_k
    tiles = tilelang.cdiv(S, rows)
    tasks = B * tiles * (1 if sequence else groups)
    cores = min(num_cores, tasks)
    compute = _simd_group(D // 2, dtype, phase_dtype, backward, unroll=sequence)
    k_heads = Hk if Hk else Hq
    input_cache = 4 if stages > 1 else None
    phase_cache = "NORMAL_PERS" if stages > 1 else None

    @T.macro
    def process_heads(Input, Output, x, y, c, s, b, hstart, begin, valid, heads):
        for hi in T.unroll(group, explicit=True):
            if hi < heads:
                T.copy(Input[b, hstart + hi, begin : begin + valid, :], x[hi, :valid, :D], l2_cache_ctrl=input_cache)
        compute(x, c, s, y, valid, heads)
        for hi in T.unroll(group, explicit=True):
            if hi < heads:
                T.copy(y[hi, :valid, :D], Output[b, hstart + hi, begin : begin + valid, :])

    @T.macro
    def process_tile(Q, K, Cos, Sin, Qout, Kout, x, y, c, s, task):
        b = task // (tiles * (1 if sequence else groups))
        begin = task % tiles * rows
        valid = rows if S % rows == 0 else T.min(rows, S - begin)
        cb = b if Cb != 1 else 0
        T.copy(Cos[cb, begin : begin + valid, :], c[:valid, :D], l2_cache_ctrl=phase_cache)
        T.copy(Sin[cb, begin : begin + valid, :], s[:valid, :D], l2_cache_ctrl=phase_cache)
        if sequence:
            for h in T.serial(groups_q):
                process_heads(Q, Qout, x, y, c, s, b, h * group, begin, valid, group)
            for h in T.serial(groups_k):
                process_heads(K, Kout, x, y, c, s, b, h * group, begin, valid, group)
        else:
            head_group = task // tiles % groups
            if head_group < groups_q:
                hstart = head_group * group
                heads = group if Hq % group == 0 else T.min(group, Hq - hstart)
                process_heads(Q, Qout, x, y, c, s, b, hstart, begin, valid, heads)
            else:
                hstart = (head_group - groups_q) * group
                heads = group if Hk % group == 0 else T.min(group, Hk - hstart)
                process_heads(K, Kout, x, y, c, s, b, hstart, begin, valid, heads)

    @T.prim_func
    def main(
        Q: T.Tensor((B, Hq, S, D), dtype) if strides_q is None else T.StridedTensor((B, Hq, S, D), strides_q, dtype),
        K: T.Tensor((B, k_heads, S, D), dtype)
        if strides_k is None
        else T.StridedTensor((B, k_heads, S, D), strides_k, dtype),
        Cos: T.Tensor((Cb, S, D), phase_dtype),
        Sin: T.Tensor((Cb, S, D), phase_dtype),
        Qout: T.Tensor((B, Hq, S, D), dtype),
        Kout: T.Tensor((B, k_heads, S, D), dtype),
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((group, rows, pitch), dtype)
            y = T.alloc_shared((group, rows, pitch), dtype)
            c = T.alloc_shared((rows, pitch), phase_dtype)
            s = T.alloc_shared((rows, pitch), phase_dtype)
            T.annotate_buffer_versions({x: stages, y: stages, c: stages, s: stages})
            if sequence:
                for wave in T.Pipelined(tasks // cores, num_stages=stages):
                    process_tile(Q, K, Cos, Sin, Qout, Kout, x, y, c, s, wave * cores + core)
                if tasks % cores:
                    task = tasks // cores * cores + core
                    if task < tasks:
                        process_tile(Q, K, Cos, Sin, Qout, Kout, x, y, c, s, task)
            else:
                for wave in T.Pipelined(T.ceildiv(tasks - core, cores), num_stages=stages):
                    process_tile(Q, K, Cos, Sin, Qout, Kout, x, y, c, s, wave * cores + core)

    return main


def _simd_rows(half, dtype, phase_dtype, backward):
    chunks = tilelang.cdiv(half, 64)

    @T.macro
    def compute(x, c, s, y, valid):
        with T.SimdVF():
            convert_mask = T.simd.pset(16)
            for row in T.serial(valid):
                for chunk in T.serial(chunks):
                    lane = chunk * 64
                    mask = T.simd.update_mask(T.min(64, half - lane), 32)
                    if dtype == "float32":
                        a = T.simd.vld(x[row, lane])
                        bval = T.simd.vld(x[row, lane + half])
                    else:
                        ar = T.simd.vld(x[row, lane], dist="UNPK_B16")
                        br = T.simd.vld(x[row, lane + half], dist="UNPK_B16")
                        a = T.simd.vcvt(ar, "float32", convert_mask, part=0)
                        bval = T.simd.vcvt(br, "float32", convert_mask, part=0)
                    if phase_dtype == "float32":
                        ca = T.simd.vld(c[row, lane])
                        sa = T.simd.vld(s[row, lane])
                    else:
                        car = T.simd.vld(c[row, lane], dist="UNPK_B16")
                        sar = T.simd.vld(s[row, lane], dist="UNPK_B16")
                        ca = T.simd.vcvt(car, "float32", convert_mask, part=0)
                        sa = T.simd.vcvt(sar, "float32", convert_mask, part=0)
                    first, second = _rotate_half(a, bval, ca, sa, mask, backward)
                    if dtype == "float32":
                        T.simd.vsts(y[row, lane], first, mask)
                        T.simd.vsts(y[row, lane + half], second, mask)
                    else:
                        # NOSAT preserves the reference's infinity on overflow.
                        first_out = T.simd.vcvt(first, dtype, mask, sat=False)
                        second_out = T.simd.vcvt(second, dtype, mask, sat=False)
                        T.simd.vsts(y[row, lane], first_out, mask, dist="PK_B32")
                        T.simd.vsts(y[row, lane + half], second_out, mask, dist="PK_B32")

    return compute


@tilelang.jit(target="ascend")
def _row_kernel(B, H, S, D, Cb, dtype, phase_dtype, backward, num_cores, ub_size):
    """Build a non-mutating BNSD rotation (or its transpose Jacobian).

    Call with contiguous X, Cos, Sin, Y tensors. Y has X's shape/dtype.
    Cos/Sin have shape (Cb, S, D), where Cb is 1 or B. All shape arguments
    are compile-time constants; the tensor values remain runtime inputs.
    """
    half = D // 2
    # vld is unpredicated: the last second-half load must remain in its UB row.
    # A 64-element pitch multiple also satisfies every supported dtype's DMA alignment.
    pitch = _simd_row_pitch(D)
    item_bytes = 4 if dtype == "float32" else 2
    phase_bytes = 4 if phase_dtype == "float32" else 2
    # Normal vlds/vsts require 32-byte UB addresses (errcode 340 on unaligned
    # FP16 D80). Keep only these unsupported half-offsets on the generic route.
    use_simd = _simd_aligned(D, dtype, phase_dtype)
    if not use_simd:
        pitch = D
    ub_limit = ub_size - (0 if use_simd else 32 * 1024)
    rows = min(32, (ub_limit // (pitch * (2 * item_bytes + 2 * phase_bytes))) // 8 * 8)
    tiles = tilelang.cdiv(S, rows)
    tasks = B * H * tiles
    cores = min(num_cores, tasks)

    compute = _simd_rows(half, dtype, phase_dtype, backward)

    @T.prim_func
    def main(
        X: T.Tensor((B, H, S, D), dtype),
        Cos: T.Tensor((Cb, S, D), phase_dtype),
        Sin: T.Tensor((Cb, S, D), phase_dtype),
        Y: T.Tensor((B, H, S, D), dtype),
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((rows, pitch), dtype)
            c = T.alloc_shared((rows, pitch), phase_dtype)
            s = T.alloc_shared((rows, pitch), phase_dtype)
            y = T.alloc_shared((rows, pitch), dtype)
            for step in T.serial(tilelang.cdiv(tasks, cores)):
                task = step * cores + core
                if task < tasks:
                    b = task // (H * tiles)
                    h = (task // tiles) % H
                    begin = (task % tiles) * rows
                    valid = T.min(rows, S - begin)
                    cb = b if Cb != 1 else 0
                    T.copy(X[b, h, begin : begin + valid, :], x[:valid, :D])
                    T.copy(Cos[cb, begin : begin + valid, :], c[:valid, :D])
                    T.copy(Sin[cb, begin : begin + valid, :], s[:valid, :D])
                    if use_simd:
                        compute(x, c, s, y, valid)
                    else:
                        with T.SimtVF(threads=128):
                            for row, lane in T.Parallel(rows, half):
                                if row < valid:
                                    a = T.cast(x[row, lane], "float32")
                                    bval = T.cast(x[row, lane + half], "float32")
                                    ca = T.cast(c[row, lane], "float32")
                                    sa = T.cast(s[row, lane], "float32")
                                    if backward:
                                        y[row, lane] = T.cast(a * ca + bval * sa, dtype)
                                        y[row, lane + half] = T.cast(bval * ca - a * sa, dtype)
                                    else:
                                        y[row, lane] = T.cast(a * ca - bval * sa, dtype)
                                        y[row, lane + half] = T.cast(bval * ca + a * sa, dtype)
                    T.copy(y[:valid, :D], Y[b, h, begin : begin + valid, :])

    return main


@tilelang.jit(target="ascend")
def _narrow_register_kernel(B, H, S, D, Cb, backward, num_cores, stages, strides_x=None):
    """Rotate BF16 windows, reading contiguous or BSND input storage directly."""
    strides_x = strides_x or (H * S * D, S * D, D, 1)
    rows = 128 if D == 16 else 64
    pitch = 16 if D == 16 else 64
    half = D // 2
    window_rows = 128 // pitch
    tiles = S // rows
    tasks = B * H * tiles
    cores = min(num_cores, max(tasks, B * H))
    full_waves = tasks // cores

    @T.macro
    def compute(x, c, s, y, valid):
        with T.SimdVF():
            m16 = T.simd.pset(16)
            m32 = T.simd.pset(32)
            index = T.simd.vci(0, "int16")
            coord = T.simd.vand(index, T.simd.vdup(pitch - 1, "int16"), m16)
            first = T.simd.vcmps(coord, half, m16, op="lt")
            swap = T.simd.vsel(T.simd.vadds(index, half, m16), T.simd.vadds(index, -half, m16), first)
            active = T.simd.vcmps(coord, D, m16, op="lt")
            # Padding indices must stay within the allocated 128-lane window.
            swap_index = T.simd.vsel(swap, index, active)
            # Both rotation halves use the first half of the phase table.
            phase_index = T.simd.vsel(index, T.simd.vadds(index, -half, m16), first)
            phase_index = T.simd.vsel(phase_index, index, active)
            zero = T.simd.vdup(0, "bfloat16", m16)
            sign_bit = T.simd.vdup(0x8000, "uint16", m16)
            zero_bits = T.simd.vdup(0, "uint16", m16)
            if backward:
                cross_sign = T.simd.vsel(zero_bits, sign_bit, first)
            else:
                cross_sign = T.simd.vsel(sign_bit, zero_bits, first)
            for window in T.serial(tilelang.cdiv(valid, window_rows)):
                row = window * window_rows
                # Normal unpredicated loads stay inside the full allocated UB.
                # Explicit register masking initializes every padding lane.
                xr = T.simd.vsel(T.simd.vld(x[row, 0], dist="NORM"), zero, active)
                cr = T.simd.vsel(T.simd.vld(c[row, 0], dist="NORM"), zero, active)
                sr = T.simd.vsel(T.simd.vld(s[row, 0], dist="NORM"), zero, active)
                rotated = T.simd.vselr(xr, swap_index)
                cr = T.simd.vselr(cr, phase_index)
                phase = T.simd.vselr(sr, phase_index)
                # Fold rotation signs into BF16 sine bits without arithmetic rounding.
                phase = T.reinterpret(T.simd.vxor(T.reinterpret(phase, "uint16x128"), cross_sign, m16), "bfloat16x128")
                xe = T.simd.vcvt(xr, "float32", m16, part=0)
                xo = T.simd.vcvt(xr, "float32", m16, part=1)
                ce = T.simd.vcvt(cr, "float32", m16, part=0)
                co = T.simd.vcvt(cr, "float32", m16, part=1)
                re = T.simd.vcvt(rotated, "float32", m16, part=0)
                ro = T.simd.vcvt(rotated, "float32", m16, part=1)
                se = T.simd.vcvt(phase, "float32", m16, part=0)
                so = T.simd.vcvt(phase, "float32", m16, part=1)
                base_even = T.simd.vmul(xe, ce, m32)
                base_odd = T.simd.vmul(xo, co, m32)
                cross_even = T.simd.vmul(re, se, m32)
                cross_odd = T.simd.vmul(ro, so, m32)
                ye = T.simd.vadd(base_even, cross_even, m32)
                yo = T.simd.vadd(base_odd, cross_odd, m32)
                # EVEN/ODD conversions zero the complementary BF16 positions.
                out_even = T.simd.vcvt(ye, "bfloat16", m32, sat=False, part=0)
                out_odd = T.simd.vcvt(yo, "bfloat16", m32, sat=False, part=1)
                bits = T.simd.vor(T.reinterpret(out_even, "uint16x128"), T.reinterpret(out_odd, "uint16x128"), m16)
                T.simd.vsts(y[row, 0], T.reinterpret(bits, "bfloat16x128"), m16, dist="NORM_B16")

    @T.macro
    def process(X, Cos, Sin, Y, x, c, s, y, task, valid, sequence_tail):
        b = task // H if sequence_tail else task // (H * max(1, tiles))
        h = task % H if sequence_tail else task // max(1, tiles) % H
        begin = tiles * rows if sequence_tail else task % max(1, tiles) * rows
        cb = b if Cb != 1 else 0
        T.copy(X[b, h, begin : begin + valid, :], x[:valid, :D], l2_cache_ctrl="NOTALLOC_KEEP")
        T.copy(Cos[cb, begin : begin + valid, :], c[:valid, :D], l2_cache_ctrl="NORMAL_PERS")
        T.copy(Sin[cb, begin : begin + valid, :], s[:valid, :D], l2_cache_ctrl="NORMAL_PERS")
        compute(x, c, s, y, valid)
        T.copy(y[:valid, :D], Y[b, h, begin : begin + valid, :])

    @T.prim_func
    def main(
        X: T.StridedTensor((B, H, S, D), strides_x, "bfloat16"),
        Cos: T.Tensor((Cb, S, D), "bfloat16"),
        Sin: T.Tensor((Cb, S, D), "bfloat16"),
        Y: T.Tensor((B, H, S, D), "bfloat16"),
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((rows, pitch), "bfloat16")
            c = T.alloc_shared((rows, pitch), "bfloat16")
            s = T.alloc_shared((rows, pitch), "bfloat16")
            y = T.alloc_shared((rows, pitch), "bfloat16")
            T.annotate_buffer_versions({x: stages, c: stages, s: stages, y: stages})
            for wave in T.Pipelined(full_waves, num_stages=stages):
                process(X, Cos, Sin, Y, x, c, s, y, wave * cores + core, rows, False)
            if tasks % cores != 0 or S % rows != 0:
                xt = T.alloc_shared((rows, pitch), "bfloat16")
                ct = T.alloc_shared((rows, pitch), "bfloat16")
                st = T.alloc_shared((rows, pitch), "bfloat16")
                yt = T.alloc_shared((rows, pitch), "bfloat16")
                T.annotate_buffer_versions({xt: 1, ct: 1, st: 1, yt: 1})
                if tasks % cores != 0:
                    task = full_waves * cores + core
                    if task < tasks:
                        process(X, Cos, Sin, Y, xt, ct, st, yt, task, rows, False)
                if S % rows != 0:
                    for wave in T.serial(tilelang.cdiv(B * H, cores)):
                        task = wave * cores + core
                        if task < B * H:
                            process(X, Cos, Sin, Y, xt, ct, st, yt, task, S % rows, True)

    return main


def _validate(q, k, cos, sin):
    tensors = (q, k, cos, sin)
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("q, k, cos and sin must be tensors")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have BNSD rank 4")
    if q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("q and k must share batch, sequence and head dimension")
    if any(t.dtype not in DTYPE_MAP for t in tensors):
        raise TypeError("q, k, cos and sin must use FP16, BF16 or FP32")
    if any(t.device != q.device for t in tensors) or q.device.type != "npu":
        raise ValueError("all inputs must be on the same NPU device")


def _prepare_phases(cos, sin, head_dim, rotary_dim, batch, seq_len):
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if cos.ndim != 3 or sin.shape != cos.shape:
        raise ValueError("cos and sin must share shape [S, D] or [1 or B, S, D]")
    width = min(cos.shape[-1], head_dim) if rotary_dim is None else int(rotary_dim)
    if width > 512:
        raise ValueError("tilelang RoPE supports rotary_dim <= 512")
    if cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len:
        raise ValueError("cos and sin must have shape [1 or B, S, rotary_dim]")
    if width % 2 or not 0 < width <= head_dim:
        raise ValueError(f"rotary_dim must be even and in (0, head_dim={head_dim}]; got {width}")
    if cos.shape[-1] < width // 2:
        raise ValueError(f"cos and sin must provide at least {width // 2} entries per row")
    if cos.dtype != sin.dtype:
        cos, sin = cos.float(), sin.float()
    if cos.shape[-1] > width:
        cos, sin = cos[..., :width], sin[..., :width]
    return cos.contiguous(), sin.contiguous(), width


def _simd_row_pitch(head_dim):
    # Unpredicated second-half loads must stay within their padded UB row.
    half = head_dim // 2
    return tilelang.cdiv(max(head_dim, half + tilelang.cdiv(half, 64) * 64), 64) * 64


def _simd_aligned(head_dim, dtype, phase_dtype):
    half = head_dim // 2
    return all(half * (4 if kind == "float32" else 2) % 32 == 0 for kind in (dtype, phase_dtype))


def _bnsd_launch_config(B, H, S, D, dtype, phase_dtype, cores, bsnd, ub_size):
    if H < 4 or not _simd_aligned(D, dtype, phase_dtype):
        return None
    if D <= 128:
        group, rows = 4, 16 if dtype == "float32" else 32
        if S < rows:
            return None
    elif bsnd and dtype != "float32":
        group, rows = (8 if H >= 8 else 4), 8
        tasks = B * tilelang.cdiv(H, group) * tilelang.cdiv(S, rows)
        if tasks < cores:
            return None
    else:
        return None
    item_bytes = 4 if dtype == "float32" else 2
    phase_bytes = 4 if phase_dtype == "float32" else 2
    allocation = 2 * rows * _simd_row_pitch(D) * (2 * group * item_bytes + 2 * phase_bytes)
    return (group, rows) if allocation <= ub_size else None


def _launch_single(x, cos, sin, backward, cores):
    if x is None:
        return None
    if not x.numel():
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    original = x
    B, H, S, D = x.shape
    dtype, phase_dtype = DTYPE_MAP[x.dtype], DTYPE_MAP[cos.dtype]
    contiguous = x.is_contiguous()
    bsnd = not contiguous and x.transpose(1, 2).is_contiguous()
    if not contiguous and not bsnd:
        x = x.contiguous()
    args = (B, H, S, D, cos.shape[0], dtype, phase_dtype, backward, cores)
    ub_size = get_npu_ub_size()
    config = _bnsd_launch_config(B, H, S, D, dtype, phase_dtype, cores, bsnd, ub_size)
    narrow = dtype == phase_dtype == "bfloat16" and D in (16, 56)
    if config is None and not narrow:
        x = x.contiguous()
    # A private layout copy can hold the output without changing the caller's input.
    out = x if config is None and x is not original else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if config is not None:
        group, rows = config
        strides = tuple(x.stride()) if bsnd else None
        kernel = _grouped_kernel(
            B,
            H,
            0,
            S,
            D,
            cos.shape[0],
            dtype,
            phase_dtype,
            backward,
            cores,
            group,
            rows,
            strides_q=strides,
            strides_k=strides,
        )
        kernel(x, x, cos, sin, out, out)
    else:
        if narrow:
            kernel = _narrow_register_kernel(
                B,
                H,
                S,
                D,
                cos.shape[0],
                backward,
                cores,
                2,
                None if x.is_contiguous() else tuple(x.stride()),
            )
        else:
            kernel = _row_kernel(*args, ub_size)
        kernel(x, cos, sin, out)
    return out


def _launch_pair(q, k, cos, sin, backward, cores):
    if q is None or k is None or q.dtype != k.dtype or not q.numel() or not k.numel():
        return _launch_single(q, cos, sin, backward, cores), _launch_single(k, cos, sin, backward, cores)
    B, Hq, S, D = q.shape
    Hk = k.shape[1]
    dtype, phase_dtype = DTYPE_MAP[q.dtype], DTYPE_MAP[cos.dtype]
    config = None
    if D <= 128 and _simd_aligned(D, dtype, phase_dtype):
        if S <= 256:
            q, k = q.contiguous(), k.contiguous()
            config = (1, 32, 1, False)
        elif (
            S >= 2048
            and S % 32 == Hq % 4 == Hk % 4 == 0
            and all(x.is_contiguous() or x.transpose(1, 2).is_contiguous() for x in (q, k))
        ):
            item_bytes = q.element_size()
            phase_bytes = cos.element_size()
            per_stage = 32 * _simd_row_pitch(D) * (8 * item_bytes + 2 * phase_bytes)
            ub_size = get_npu_ub_size()
            sequence = S >= 8192 and B * (S // 32) >= cores and 3 * per_stage <= ub_size
            stages = 3 if sequence else 2
            if stages * per_stage <= ub_size:
                config = (4, 32, stages, sequence)
    if config is None:
        return _launch_single(q, cos, sin, backward, cores), _launch_single(k, cos, sin, backward, cores)
    group, rows, stages, sequence = config
    qo = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    ko = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    kernel = _grouped_kernel(
        B,
        Hq,
        Hk,
        S,
        D,
        cos.shape[0],
        dtype,
        phase_dtype,
        backward,
        cores,
        group,
        rows,
        stages,
        sequence,
        None if q.is_contiguous() else tuple(q.stride()),
        None if k.is_contiguous() else tuple(k.stride()),
    )
    kernel(q, k, cos, sin, qo, ko)
    return qo, ko


def _is_bsnd(x):
    _, H, S, D = x.shape
    return x.stride() == (S * H * D, D, H * D, 1)


def _bsnd_launch_config(q, k, cos, width):
    if q is None or k is None or q.dtype != k.dtype or not q.numel() or not k.numel():
        return None
    if not _is_bsnd(q) or not _is_bsnd(k):
        return None
    dtype, phase_dtype = DTYPE_MAP[q.dtype], DTYPE_MAP[cos.dtype]
    if not _simd_aligned(width, dtype, phase_dtype):
        return None
    D, P = q.shape[-1], cos.shape[-1]
    item_bytes, phase_bytes = q.element_size(), cos.element_size()
    if D * item_bytes % 32 or P * phase_bytes % 32:
        return None
    group = min(4, max(q.shape[1], k.shape[1]))
    if q.dtype == torch.float32 and q.shape[1] % 8 == k.shape[1] % 8 == 0:
        group = 8
    # Two stages, including both data buffers and the unpredicated-load padding.
    row_bytes = 2 * group * D * item_bytes + 2 * P * phase_bytes
    padding = 2 * group * D * item_bytes + 2 * 64 * phase_bytes
    ub_size = get_npu_ub_size()
    max_rows = (ub_size // 2 - padding) // row_bytes
    if max_rows < 1:
        return None
    return group, min(32, 1 << (max_rows.bit_length() - 1))


def _rotate(q, k, cos, sin, width, backward):
    ref = q if q is not None else k
    if ref is None:
        return None, None
    with device_context(ref.device):
        cores = get_npu_vector_cores(ref.device.index)
        single = q is None or k is None
        qx, kx = (ref, ref) if single else (q, k)
        config = _bsnd_launch_config(qx, kx, cos, width)
        if config is not None:
            B, Hq, S, D = qx.shape
            group, rows = config
            qo = torch.empty_like(qx)
            ko = qo if single else torch.empty_like(kx)
            kernel = _bsnd_kernel(
                B,
                Hq,
                0 if single else kx.shape[1],
                S,
                D,
                width,
                cos.shape[-1],
                cos.shape[0],
                DTYPE_MAP[qx.dtype],
                DTYPE_MAP[cos.dtype],
                backward,
                cores,
                group,
                rows,
            )
            kernel(qx, kx, cos, sin, qo, ko)
            return qo if q is not None else None, ko if k is not None else None
        # The native BNSD and unaligned kernels still consume full-width phases.
        if cos.shape[-1] < width:
            half = width // 2
            if cos.shape[-1] != half:
                cos, sin = cos[..., :half], sin[..., :half]
            cos, sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
        partial = width < ref.shape[-1]
        q_prefix = q[..., :width] if partial and q is not None else q
        k_prefix = k[..., :width] if partial and k is not None else k
        q_out, k_out = _launch_pair(q_prefix, k_prefix, cos, sin, backward, cores)
        if partial:
            if q is not None:
                q_out = torch.cat((q_out, q[..., width:]), dim=-1)
            if k is not None:
                k_out = torch.cat((k_out, k[..., width:]), dim=-1)
        return q_out, k_out


def rope_forward(q, k, cos, sin, rotary_dim=None):
    _validate(q, k, cos, sin)
    cos, sin, width = _prepare_phases(cos, sin, q.shape[-1], rotary_dim, q.shape[0], q.shape[2])
    q_out, k_out = _rotate(q, k, cos, sin, width, False)
    return q_out, k_out, cos, sin


def rope_backward(dq, dk, cos, sin, rotary_dim=None):
    if dq is None and dk is None:
        return None, None
    ref = dq if dq is not None else dk
    cos, sin, width = _prepare_phases(cos, sin, ref.shape[-1], rotary_dim, ref.shape[0], ref.shape[2])
    return _rotate(dq, dk, cos, sin, width, True)


class LigerRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, position_ids=None, unsqueeze_dim=1, rotary_dim=None):
        ctx.set_materialize_grads(False)
        ctx.rotary_dim = min(cos.shape[-1], q.shape[-1]) if rotary_dim is None else int(rotary_dim)
        q_out, k_out, cos, sin = rope_forward(q, k, cos, sin, rotary_dim)
        ctx.save_for_backward(cos, sin)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        dq_out, dk_out = _rotate(dq, dk, cos, sin, ctx.rotary_dim, True)
        return (dq_out, dk_out, None, None, None, None, None)[: len(ctx.needs_input_grad)]
