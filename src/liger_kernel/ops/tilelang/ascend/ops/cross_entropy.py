"""Ascend950 TileLang AscendC cross-entropy kernels and first-order autograd."""

import math

import tilelang
import tilelang.ascend.language as T
import torch

from tilelang.ascend.language import simd as S
from torch.autograd.function import once_differentiable

from liger_kernel.ops.tilelang.ascend.utils import DTYPE_MAP
from liger_kernel.ops.tilelang.ascend.utils import get_npu_vector_cores

_ROW_VOCAB_LIMIT = 32000
_TARGET_TILE = 1024
_STREAM_TILES = {"float16": 31680, "bfloat16": 31680, "float32": 15808}


def _ce_math(V, has_weight, smoothing, softcap, z_scale):
    """Inline the same softcap and derivative math in forward and backward."""

    # Stable for large logits; sech² avoids cancellation in the derivative.
    def tanh(value, mask, return_derivative=False):
        decay = S.vexp(S.vmuls(S.vabs(value, mask), -2.0 / softcap, mask), mask)
        one = S.vdup(1.0, T.float32, mask)
        divisor = S.vadd(one, decay, mask)
        magnitude = S.vdiv(S.vsub(one, decay, mask), divisor, mask, precision="exact")
        signed = S.vsel(S.vmuls(magnitude, -1.0, mask), magnitude, S.vcmps(value, 0.0, mask, "lt"))
        if return_derivative:
            derivative = S.vdiv(S.vmuls(decay, 4.0, mask), S.vmul(divisor, divisor, mask), mask, precision="exact")
            return signed, derivative
        return signed

    def cap(value, mask):
        return S.vmuls(tanh(value, mask), softcap, mask) if softcap > 0 else value

    def gradient(
        value,
        maximum,
        inverse,
        columns,
        label,
        inv_den,
        z_denominator,
        weight_sum,
        mask,
        target_weight=None,
        class_weight=None,
        lse=None,
    ):
        zero = S.vdup(0.0, T.float32, mask)
        one = S.vdup(1.0, T.float32, mask)
        if softcap > 0:
            cap_tanh, cap_derivative = tanh(value, mask, return_derivative=True)
            value = S.vmuls(cap_tanh, softcap, mask)
        probability = S.vmul(S.vexp(S.vsub(value, maximum, mask), mask), inverse, mask)
        selected = S.vcmp(columns, label, mask, "eq")
        if has_weight or smoothing > 0 or z_scale != 0 or softcap > 0:
            target_weight = target_weight if has_weight else one
            coefficient = S.vadds(S.vmuls(target_weight, 1.0 - smoothing, mask), smoothing / V * weight_sum, mask)
            result = S.vmul(probability, coefficient, mask)
            if smoothing > 0:
                wi = class_weight if has_weight else one
                result = S.vsub(result, S.vmuls(wi, smoothing / V, mask), mask)
            result = S.vsub(result, S.vsel(S.vmuls(target_weight, 1.0 - smoothing, mask), zero, selected), mask)
            result = S.vmul(result, inv_den, mask)
            if z_scale != 0:
                z_derivative = S.vdiv(
                    S.vmuls(lse, 2.0 * z_scale, mask), S.vdup(z_denominator, T.float32, mask), mask, precision="exact"
                )
                result = S.vadd(result, S.vmul(z_derivative, probability, mask), mask)
            if softcap > 0:
                result = S.vmul(result, cap_derivative, mask)
        else:
            result = S.vmul(S.vsub(probability, S.vsel(one, zero, selected), mask), inv_den, mask)
        return result

    return cap, gradient


@tilelang.jit(target="ascend", out_idx=[])
def cross_entropy_kernel(
    V,
    dtype,
    cores,
    need_grad,
    save_stats=False,
    return_z_loss=True,
    has_weight=False,
    smoothing=0.0,
    softcap=0.0,
    z_scale=0.0,
    return_token_accuracy=False,
    return_predicted_tokens=False,
    in_place=False,
    grad_dtype=None,
    vector_grad=False,
):
    """Compute CE using one row per core and compile-time optional features.

    Small rows stay in UB; larger rows stream through tiles while accumulating
    the row maximum and shifted exponential sum. Optionally save these
    statistics for backward instead of materializing the input gradient.
    Supplied upstream gradients are applied in FP32 before the output cast.
    """
    narrow = dtype != "float32"
    apply_grad = grad_dtype is not None
    grad_dtype = grad_dtype or "float32"
    narrow_grad = grad_dtype != "float32"
    need_argmax = return_token_accuracy or return_predicted_tokens
    resident_limit = 8192 if has_weight else _ROW_VOCAB_LIMIT
    resident = V <= resident_limit
    # Class weights reserve an FP32 tile alongside both input and gradient slots.
    tile = tilelang.cdiv(V, 64) * 64 if resident else (8192 if has_weight else _STREAM_TILES[dtype])
    full_blocks, tail = divmod(V, tile)
    shape = (1 if resident else 2, tile)
    store_dist = "PK_B32" if narrow else "NORM_B32"

    def load(buf, offset, slot):
        raw = S.vld(buf[slot, offset], dist="UNPK_B16" if narrow else "NORM")
        return S.vcvt(raw, T.float32, part=0) if narrow else raw

    def store(buf, offset, value, slot, mask):
        converted = S.vcvt(value, dtype, sat=False) if narrow else value
        return S.vsts(buf[slot, offset], converted, mask, store_dist)

    cap, gradient = _ce_math(V, has_weight, smoothing, softcap, z_scale)

    # state[0:3]: row max, exponential sum, target logit.
    # state[3:5]: reciprocals of the exponential sum and CE denominator.
    # state[5:8]: target weight, shifted weighted-logit sum, weight sum.
    # state[8:13]: saved max, inverse sum, label bits, target weight and LSE.
    @T.macro
    def accumulate_stats(x, w, state, target, argmax, start, length, slot):
        with T.SimdVF():
            mask = S.pset(32)
            S.mem_bar("VST_VLD")
            zero = S.vdup(0.0, T.float32, mask)
            negative = S.vdup(-T.infinity("float32"), T.float32, mask)
            run_max = S.vld(state[0], dist="BRC_B32")
            run_sum = S.vld(state[1], dist="BRC_B32")
            run_target = S.vld(state[2], dist="BRC_B32")
            label = S.vld(target[0], dist="BRC_B32")
            lane_max = S.alloc_var(T.float32)
            lane_max = run_max
            # The target occurs once per row; no sum over non-target vectors is needed.
            lane_target = S.alloc_var(T.float32)
            lane_target = zero
            if has_weight:
                lane_target_weight = S.alloc_var(T.float32)
                lane_target_weight = zero
            for vec in T.serial(tilelang.cdiv(length, 64)):
                lane = S.vci(T.int32(0), T.int32)
                live = mask if length % 64 == 0 else S.vcmps(lane, length - vec * 64, mask, "lt")
                value = cap(load(x, vec * 64, slot), mask)
                if length % 64 != 0:
                    value = S.vsel(value, negative, live)
                lane_max = S.vmax(lane_max, value, mask)
                columns = S.vadds(lane, start + vec * 64, mask)
                chosen = S.vcmp(columns, label, live, "eq")
                lane_target = S.vsel(value, lane_target, chosen)
                if has_weight:
                    lane_target_weight = S.vsel(S.vld(w[slot, vec * 64], dist="NORM"), lane_target_weight, chosen)
            new_max = S.vdupv(S.vcmax(lane_max, mask), mask)
            lane_sum = S.alloc_var(T.float32)
            lane_sum = zero
            if need_argmax:
                no_index = S.vdup(2147483647, T.int32, mask)
                lane_argmax = S.alloc_var(T.int32)
                lane_argmax = no_index
            if smoothing > 0:
                lane_smooth = S.alloc_var(T.float32)
                lane_smooth = zero
                if has_weight:
                    lane_weights = S.alloc_var(T.float32)
                    lane_weights = zero
            for vec in T.serial(tilelang.cdiv(length, 64)):
                lane2 = S.vci(T.int32(0), T.int32)
                live2 = mask if length % 64 == 0 else S.vcmps(lane2, length - vec * 64, mask, "lt")
                value2 = cap(load(x, vec * 64, slot), mask)
                if length % 64 != 0:
                    value2 = S.vsel(value2, negative, live2)
                lane_sum = S.vadd(lane_sum, S.vexp(S.vsub(value2, new_max, mask), mask), mask)
                if need_argmax:
                    is_max = S.vcmp(value2, new_max, live2, "eq")
                    indices = S.vadds(lane2, start + vec * 64, mask)
                    lane_argmax = S.vmin(lane_argmax, S.vsel(indices, no_index, is_max), mask)
                if smoothing > 0:
                    shifted = S.vsel(S.vsub(value2, new_max, mask), zero, live2)
                    if has_weight:
                        wi = S.vsel(S.vld(w[slot, vec * 64], dist="NORM"), zero, live2)
                        shifted = S.vmul(shifted, wi, mask)
                        lane_weights = S.vadd(lane_weights, wi, mask)
                    lane_smooth = S.vadd(lane_smooth, shifted, mask)
            block_sum = S.vdupv(S.vcadd(lane_sum, mask), mask)
            merged = S.vadd(S.vmul(S.vexp(S.vsub(run_max, new_max, mask), mask), run_sum, mask), block_sum, mask)
            # Only one target lane can contribute across the row.
            target_lane = S.vand(label, S.vdup(63, T.int32, mask), mask)
            merged_target = S.vadd(run_target, S.vselr(lane_target, target_lane), mask)
            S.vsts(state[0], new_max, mask, "ONEPT_B32")
            S.vsts(state[1], merged, mask, "ONEPT_B32")
            S.vsts(state[2], merged_target, mask, "ONEPT_B32")
            if need_argmax:
                block_argmax = S.vdupv(S.vcmin(lane_argmax, mask), mask)
                previous_argmax = S.vld(argmax[0], dist="BRC_B32")
                tied = S.vcmp(new_max, run_max, mask, "eq")
                merged_argmax = S.vsel(S.vmin(previous_argmax, block_argmax, mask), block_argmax, tied)
                S.vsts(argmax[0], merged_argmax, mask, "ONEPT_B32")
            if has_weight:
                target_weight = S.vadd(S.vld(state[5], dist="BRC_B32"), S.vselr(lane_target_weight, target_lane), mask)
                S.vsts(state[5], target_weight, mask, "ONEPT_B32")
            if smoothing > 0:
                # Correct the shifted smoothing sum if this tile raises the maximum.
                previous_weights = S.vld(state[7], dist="BRC_B32")
                previous_smooth = S.vld(state[6], dist="BRC_B32")
                shift = S.vsel(
                    zero, S.vsub(run_max, new_max, mask), S.vcmps(run_max, -T.infinity("float32"), mask, "eq")
                )
                previous_smooth = S.vadd(previous_smooth, S.vmul(previous_weights, shift, mask), mask)
                block_smooth = S.vdupv(S.vcadd(lane_smooth, mask), mask)
                block_weights = (
                    S.vdupv(S.vcadd(lane_weights, mask), mask)
                    if has_weight
                    else S.vdup(T.cast(length, "float32"), T.float32, mask)
                )
                S.vsts(state[6], S.vadd(previous_smooth, block_smooth, mask), mask, "ONEPT_B32")
                S.vsts(state[7], S.vadd(previous_weights, block_weights, mask), mask, "ONEPT_B32")

    @T.macro
    def write_gradients(x, dx, w, state, target, grad, start, length, slot, denominator, z_denominator, weight_sum):
        with T.SimdVF():
            mask = S.pset(32)
            S.mem_bar("VST_VLD")
            maximum = S.vld(state[0], dist="BRC_B32")
            label = S.vld(target[0], dist="BRC_B32")
            zero = S.vdup(0.0, T.float32, mask)
            one = S.vdup(1.0, T.float32, mask)
            if resident:
                inverse = S.vdiv(one, S.vld(state[1], dist="BRC_B32"), mask, precision="exact")
                inv_den = S.vdiv(one, S.vdup(denominator, T.float32, mask), mask, precision="exact")
            else:
                inverse = S.vld(state[3], dist="BRC_B32")
                inv_den = S.vld(state[4], dist="BRC_B32")
            ignored = S.vcmps(label, -1, mask, "eq")
            target_weight = S.vld(state[5], dist="BRC_B32") if has_weight else None
            lse = S.vadd(maximum, S.vln(S.vld(state[1], dist="BRC_B32"), mask), mask) if z_scale != 0 else None
            if apply_grad:
                raw = S.vld(grad[0], dist="BRC_B16" if narrow_grad else "BRC_B32")
                upstream = S.vcvt(raw, T.float32) if narrow_grad else raw
            for vec in T.serial(tilelang.cdiv(length, 64)):
                lane = S.vci(T.int32(0), T.int32)
                live = S.vcmps(lane, length - vec * 64, mask, "lt")
                columns = S.vadds(lane, start + vec * 64, mask)
                wi = S.vld(w[slot, vec * 64], dist="NORM") if has_weight and smoothing > 0 else None
                result = gradient(
                    load(x, vec * 64, slot),
                    maximum,
                    inverse,
                    columns,
                    label,
                    inv_den,
                    z_denominator,
                    weight_sum,
                    mask,
                    target_weight,
                    wi,
                    lse,
                )
                if apply_grad:
                    result = S.vmul(result, upstream, mask)
                store(dx, vec * 64, S.vsel(zero, result, ignored), slot, live)

    @T.macro
    def execute(
        X, Target, W, Loss, ZLoss, DX, denominator, z_denominator, weight_sum, Stats, Accuracy, Predictions, Grad, N
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared(shape, dtype)
            w = T.alloc_shared(shape if has_weight else (0,), "float32")
            if not resident:
                dx = T.alloc_shared(shape, dtype)
            grad = T.alloc_shared((16 if apply_grad else 0,), grad_dtype)
            target = T.alloc_shared((8,), "int32")
            state = T.alloc_shared((16,), "float32")
            argmax = T.alloc_shared((8 if need_argmax else 0,), "int32")
            # DMA reads start at 32-byte-aligned UB addresses.
            loss = T.alloc_shared((16 if return_token_accuracy else 8,), "float32")
            zloss = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({target: 1, state: 1, argmax: 1, loss: 1, zloss: 1})
            if not resident:
                T.annotate_manual_multi_buffer(x, dx)
                if has_weight:
                    T.annotate_manual_multi_buffer(w)
            for row in T.serial(T.cast(core, "int64"), N, step=cores):
                T.copy(Target[row : row + 1], target[:1])
                if apply_grad:
                    T.copy(Grad[row : row + 1] if vector_grad else Grad[:1], grad[:1])
                with T.SimdVF():
                    mask = S.pset(32)
                    S.vsts(state[0], S.vdup(-T.infinity("float32"), T.float32, mask), mask, "ONEPT_B32")
                    S.vsts(state[1], S.vdup(0.0, T.float32, mask), mask, "ONEPT_B32")
                    S.vsts(state[2], S.vdup(0.0, T.float32, mask), mask, "ONEPT_B32")
                    if need_argmax:
                        S.vsts(argmax[0], S.vdup(2147483647, T.int32, mask), mask, "ONEPT_B32")
                    if has_weight:
                        S.vsts(state[5], S.vdup(0.0, T.float32, mask), mask, "ONEPT_B32")
                    if smoothing > 0:
                        S.vsts(state[6], S.vdup(0.0, T.float32, mask), mask, "ONEPT_B32")
                        S.vsts(state[7], S.vdup(0.0, T.float32, mask), mask, "ONEPT_B32")
                if resident:
                    T.copy(X[row, :V], x[0, :V], l2_cache_ctrl="NORMAL_PERS")
                    if has_weight:
                        T.copy(W[:V], w[0, :V])
                    accumulate_stats(x, w, state, target, argmax, 0, V, 0)
                else:
                    for block in T.Pipelined(full_blocks, num_stages=2):
                        T.copy(X[row, block * tile : (block + 1) * tile], x[block % 2, :], l2_cache_ctrl="NORMAL_PERS")
                        if has_weight:
                            T.copy(W[block * tile : (block + 1) * tile], w[block % 2, :])
                        accumulate_stats(x, w, state, target, argmax, block * tile, tile, block % 2)
                    if tail > 0:
                        T.copy(X[row, full_blocks * tile : V], x[0, :tail], l2_cache_ctrl="NORMAL_PERS")
                        if has_weight:
                            T.copy(W[full_blocks * tile : V], w[0, :tail])
                        accumulate_stats(x, w, state, target, argmax, full_blocks * tile, tail, 0)
                with T.SimdVF():
                    mask = S.pset(32)
                    S.mem_bar("VST_VLD")
                    m = S.vld(state[0], dist="BRC_B32")
                    d = S.vld(state[1], dist="BRC_B32")
                    chosen = S.vld(state[2], dist="BRC_B32")
                    label = S.vld(target[0], dist="BRC_B32")
                    zero = S.vdup(0.0, T.float32, mask)
                    ce = S.vadd(S.vsub(m, chosen, mask), S.vln(d, mask), mask)
                    if has_weight:
                        ce = S.vmul(ce, S.vld(state[5], dist="BRC_B32"), mask)
                    if smoothing > 0:
                        smooth = S.vsub(
                            S.vmuls(S.vln(d, mask), weight_sum, mask), S.vld(state[6], dist="BRC_B32"), mask
                        )
                        ce = S.vadd(S.vmuls(ce, 1.0 - smoothing, mask), S.vmuls(smooth, smoothing / V, mask), mask)
                    result = S.vdiv(ce, S.vdup(denominator, T.float32, mask), mask)
                    z = zero
                    if z_scale != 0:
                        lse = S.vadd(m, S.vln(d, mask), mask)
                        z = S.vdiv(
                            S.vmuls(S.vmul(lse, lse, mask), z_scale, mask), S.vdup(z_denominator, T.float32, mask), mask
                        )
                        result = S.vadd(result, z, mask)
                    selected = S.vsel(zero, result, S.vcmps(label, -1, mask, "eq"))
                    single = S.pset(32, "PAT_VL1")
                    S.vsts(loss[0], selected, single, "ONEPT_B32", extent=1)
                    if return_z_loss:
                        logged_z = S.vsel(zero, z, S.vcmps(label, -1, mask, "eq"))
                        S.vsts(zloss[0], logged_z, single, "ONEPT_B32", extent=1)
                    if need_argmax:
                        prediction = S.vld(argmax[0], dist="BRC_B32")
                        ignored = S.vcmps(label, -1, mask, "eq")
                        if return_token_accuracy:
                            correct = S.vcmp(prediction, label, mask, "eq")
                            accuracy = S.vsel(S.vdup(1.0, T.float32, mask), zero, correct)
                            S.vsts(loss[8], S.vsel(zero, accuracy, ignored), single, "ONEPT_B32", extent=1)
                        if return_predicted_tokens:
                            prediction = S.vsel(S.vdup(-1, T.int32, mask), prediction, ignored)
                            S.vsts(argmax[0], prediction, single, "ONEPT_B32", extent=1)
                    if save_stats:
                        S.vsts(state[8], m, single, "ONEPT_B32", extent=1)
                        inv_sum = S.vdiv(S.vdup(1.0, T.float32, mask), d, mask, precision="exact")
                        S.vsts(state[9], inv_sum, single, "ONEPT_B32", extent=1)
                        # Store exact int32 label bits beside the two FP32 statistics.
                        S.vsts(state[10], T.reinterpret(label, "float32x64"), single, "ONEPT_B32", extent=1)
                        if has_weight or z_scale != 0:
                            weight_y = S.vld(state[5], dist="BRC_B32") if has_weight else S.vdup(1.0, T.float32, mask)
                            S.vsts(state[11], weight_y, single, "ONEPT_B32", extent=1)
                        if z_scale != 0:
                            S.vsts(state[12], lse, single, "ONEPT_B32", extent=1)
                T.copy(loss[:1], Loss[row : row + 1])
                if return_z_loss:
                    T.copy(zloss[:1], ZLoss[row : row + 1])
                if return_token_accuracy:
                    T.copy(loss[8:9], Accuracy[row : row + 1])
                if return_predicted_tokens:
                    T.copy(argmax[:1], Predictions[row : row + 1])
                if save_stats:
                    T.copy(
                        state[8 : 8 + (5 if z_scale != 0 else 4 if has_weight else 3)],
                        Stats[row, : (5 if z_scale != 0 else 4 if has_weight else 3)],
                    )
                if need_grad:
                    if resident:
                        write_gradients(x, x, w, state, target, grad, 0, V, 0, denominator, z_denominator, weight_sum)
                        T.copy(x[0, :V], DX[row, :V])
                    else:
                        with T.SimdVF():
                            mask = S.pset(32)
                            one = S.vdup(1.0, T.float32, mask)
                            sum_value = S.vld(state[1], dist="BRC_B32")
                            inv_sum = S.vdiv(one, sum_value, mask, precision="exact")
                            inv_den = S.vdiv(one, S.vdup(denominator, T.float32, mask), mask, precision="exact")
                            S.vsts(state[3], inv_sum, mask, "ONEPT_B32")
                            S.vsts(state[4], inv_den, mask, "ONEPT_B32")
                        for block in T.Pipelined(full_blocks, num_stages=2):
                            T.copy(
                                X[row, block * tile : (block + 1) * tile], x[block % 2, :], l2_cache_ctrl="NORMAL_PERS"
                            )
                            if has_weight:
                                T.copy(W[block * tile : (block + 1) * tile], w[block % 2, :])
                            write_gradients(
                                x,
                                dx,
                                w,
                                state,
                                target,
                                grad,
                                block * tile,
                                tile,
                                block % 2,
                                denominator,
                                z_denominator,
                                weight_sum,
                            )
                            T.copy(dx[block % 2, :], DX[row, block * tile : (block + 1) * tile])
                        if tail > 0:
                            T.copy(X[row, full_blocks * tile : V], x[0, :tail], l2_cache_ctrl="NORMAL_PERS")
                            if has_weight:
                                T.copy(W[full_blocks * tile : V], w[0, :tail])
                            write_gradients(
                                x,
                                dx,
                                w,
                                state,
                                target,
                                grad,
                                full_blocks * tile,
                                tail,
                                0,
                                denominator,
                                z_denominator,
                                weight_sum,
                            )
                            T.copy(dx[0, :tail], DX[row, full_blocks * tile : V])

    # Internal logits can be overwritten without aliasing two kernel parameters.
    if in_place:

        @T.prim_func
        def reused(
            X_handle: T.handle,
            Target_handle: T.handle,
            W_handle: T.handle,
            Loss_handle: T.handle,
            ZLoss_handle: T.handle,
            denominator: T.float32,
            z_denominator: T.float32,
            weight_sum: T.float32,
            Stats_handle: T.handle,
            Accuracy_handle: T.handle,
            Predictions_handle: T.handle,
            Grad_handle: T.handle,
            N: T.int64,
        ):
            X = T.match_buffer(X_handle, (N, V), dtype)
            Target = T.match_buffer(Target_handle, (N,), "int32")
            W = T.match_buffer(W_handle, (V if has_weight else 0,), "float32")
            Loss = T.match_buffer(Loss_handle, (N,), "float32")
            ZLoss = T.match_buffer(ZLoss_handle, (N,), "float32")
            Stats = T.match_buffer(Stats_handle, (N, 8) if save_stats else (0, 8), "float32")
            Accuracy = T.match_buffer(Accuracy_handle, (N,), "float32")
            Predictions = T.match_buffer(Predictions_handle, (N,), "int32")
            Grad = T.match_buffer(Grad_handle, (N if vector_grad else 1,) if apply_grad else (0,), grad_dtype)
            execute(
                X,
                Target,
                W,
                Loss,
                ZLoss,
                X,
                denominator,
                z_denominator,
                weight_sum,
                Stats,
                Accuracy,
                Predictions,
                Grad,
                N,
            )

        return reused

    @T.prim_func
    def main(
        X_handle: T.handle,
        Target_handle: T.handle,
        W_handle: T.handle,
        Loss_handle: T.handle,
        ZLoss_handle: T.handle,
        DX_handle: T.handle,
        denominator: T.float32,
        z_denominator: T.float32,
        weight_sum: T.float32,
        Stats_handle: T.handle,
        Accuracy_handle: T.handle,
        Predictions_handle: T.handle,
        Grad_handle: T.handle,
        N: T.int64,
    ):
        X = T.match_buffer(X_handle, (N, V), dtype)
        Target = T.match_buffer(Target_handle, (N,), "int32")
        W = T.match_buffer(W_handle, (V if has_weight else 0,), "float32")
        Loss = T.match_buffer(Loss_handle, (N,), "float32")
        ZLoss = T.match_buffer(ZLoss_handle, (N,), "float32")
        DX = T.match_buffer(DX_handle, (N, V), dtype)
        Stats = T.match_buffer(Stats_handle, (N, 8) if save_stats else (0, 8), "float32")
        Accuracy = T.match_buffer(Accuracy_handle, (N,), "float32")
        Predictions = T.match_buffer(Predictions_handle, (N,), "int32")
        Grad = T.match_buffer(Grad_handle, (N if vector_grad else 1,) if apply_grad else (0,), grad_dtype)
        execute(
            X, Target, W, Loss, ZLoss, DX, denominator, z_denominator, weight_sum, Stats, Accuracy, Predictions, Grad, N
        )

    return main


@tilelang.jit(target="ascend", out_idx=[])
def cross_entropy_backward_kernel(
    V,
    dtype,
    cores,
    grad_dtype=None,
    in_place=False,
    vector_grad=False,
    has_weight=False,
    smoothing=0.0,
    softcap=0.0,
    z_scale=0.0,
):
    """Apply the real upstream in FP32 before writing scalar or per-token gradients."""
    narrow = dtype != "float32"
    grad_dtype = grad_dtype or dtype
    narrow_grad = grad_dtype != "float32"
    general = has_weight or smoothing > 0 or softcap > 0 or z_scale != 0
    tile = min(tilelang.cdiv(V, 128) * 64, 8192 if has_weight else _STREAM_TILES[dtype])
    full_blocks, tail = divmod(V, tile)
    blocks = tilelang.cdiv(V, tile)
    fields = 5 if z_scale != 0 else 4 if has_weight else 3
    store_dist = "PK_B32" if narrow else "NORM_B32"
    _, gradient = _ce_math(V, has_weight, smoothing, softcap, z_scale)

    @T.macro
    def compute(x, dx, w, stats, grad, scale, length, start, slot, denominator, z_denominator, weight_sum):
        with T.SimdVF():
            mask = S.pset(32)
            S.mem_bar("VST_VLD")
            maximum = S.vld(stats[slot, 0], dist="BRC_B32")
            inverse = S.vld(stats[slot, 1], dist="BRC_B32")
            label = T.reinterpret(S.vld(stats[slot, 2], dist="BRC_B32"), "int32x64")
            zero = S.vdup(0.0, T.float32, mask)
            ignored = S.vcmps(label, -1, mask, "eq")
            if general or vector_grad:
                raw = S.vld(grad[slot, 0] if vector_grad else grad[0], dist="BRC_B16" if narrow_grad else "BRC_B32")
                upstream = S.vcvt(raw, T.float32) if narrow_grad else raw
            if general:
                inv_den = S.vld(scale[0], dist="BRC_B32")
                target_weight = S.vld(stats[slot, 3], dist="BRC_B32") if has_weight else None
                lse = S.vld(stats[slot, 4], dist="BRC_B32") if z_scale != 0 else None
            else:
                normalizer = (
                    S.vdiv(upstream, S.vdup(denominator, T.float32, mask), mask, precision="exact")
                    if vector_grad
                    else S.vld(scale[0], dist="BRC_B32")
                )
                probability_scale = S.vmul(inverse, normalizer, mask)
            lane = S.vci(T.int32(0), T.int32)
            for vec in T.serial(T.ceildiv(length, 64)):
                live = mask if length % 64 == 0 else S.vcmps(lane, length - vec * 64, mask, "lt")
                columns = S.vadds(lane, start + vec * 64, mask)
                packed = S.vld(x[slot, vec * 64], dist="UNPK_B16" if narrow else "NORM")
                value = S.vcvt(packed, T.float32) if narrow else packed
                if general:
                    wi = S.vld(w[slot, vec * 64], dist="NORM") if has_weight and smoothing > 0 else None
                    result = gradient(
                        value,
                        maximum,
                        inverse,
                        columns,
                        label,
                        inv_den,
                        z_denominator,
                        weight_sum,
                        mask,
                        target_weight,
                        wi,
                        lse,
                    )
                    result = S.vmul(result, upstream, mask)
                else:
                    selected = S.vcmp(columns, label, mask, "eq")
                    probability = S.vmul(S.vexp(S.vsub(value, maximum, mask), mask), probability_scale, mask)
                    result = S.vsub(probability, S.vsel(normalizer, zero, selected), mask)
                result = S.vsel(zero, result, ignored)
                converted = S.vcvt(result, dtype, sat=False) if narrow else result
                S.vsts(dx[slot, vec * 64], converted, live, store_dist)

    @T.macro
    def execute(X, Stats, W, Grad, DX, denominator, z_denominator, weight_sum, N):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((2, tile), dtype)
            dx = T.alloc_shared((2, tile), dtype)
            w = T.alloc_shared((2, tile) if has_weight else (0,), "float32")
            stats = T.alloc_shared((2, 8), "float32")
            grad = T.alloc_shared((2, 16) if vector_grad else (16,), grad_dtype)
            scale = T.alloc_shared((8,), "float32")
            T.annotate_buffer_versions({scale: 1})
            multi_buffers = [x, dx, stats]
            if has_weight:
                multi_buffers.append(w)
            if vector_grad:
                multi_buffers.append(grad)
            else:
                T.annotate_buffer_versions({grad: 1})
                T.copy(Grad[:1], grad[:1])
            T.annotate_manual_multi_buffer(*multi_buffers)
            if general or not vector_grad:
                with T.SimdVF():
                    mask = S.pset(32)
                    if general:
                        numerator = S.vdup(1.0, T.float32, mask)
                    else:
                        raw = S.vld(grad[0], dist="BRC_B16" if narrow_grad else "BRC_B32")
                        numerator = S.vcvt(raw, T.float32) if narrow_grad else raw
                    value = S.vdiv(numerator, S.vdup(denominator, T.float32, mask), mask, precision="exact")
                    S.vsts(scale[0], value, mask, "ONEPT_B32")
            begin = N * blocks * T.cast(core, "int64") // cores
            end = N * blocks * T.cast(core + 1, "int64") // cores
            for task in T.Pipelined(end - begin, num_stages=2):
                index = begin + task
                row = index // blocks
                start = T.cast(index % blocks, "int32") * tile
                length = T.min(tile, V - start)
                slot = task % 2
                T.copy(Stats[row, :fields], stats[slot, :fields])
                T.copy(X[row, start : start + length], x[slot, :length], l2_cache_ctrl=4)
                if vector_grad:
                    T.copy(Grad[row : row + 1], grad[slot, :1])
                if has_weight:
                    T.copy(W[start : start + length], w[slot, :length])
                if tail > 0 and start == full_blocks * tile:
                    compute(x, dx, w, stats, grad, scale, tail, start, slot, denominator, z_denominator, weight_sum)
                else:
                    compute(x, dx, w, stats, grad, scale, tile, start, slot, denominator, z_denominator, weight_sum)
                T.copy(dx[slot, :length], DX[row, start : start + length], l2_cache_ctrl=0)

    if in_place:

        @T.prim_func
        def reused(
            X_handle: T.handle,
            Stats_handle: T.handle,
            W_handle: T.handle,
            Grad_handle: T.handle,
            denominator: T.float32,
            z_denominator: T.float32,
            weight_sum: T.float32,
            N: T.int64,
        ):
            X = T.match_buffer(X_handle, (N, V), dtype)
            Stats = T.match_buffer(Stats_handle, (N, 8), "float32")
            W = T.match_buffer(W_handle, (V if has_weight else 0,), "float32")
            Grad = T.match_buffer(Grad_handle, (N if vector_grad else 1,), grad_dtype)
            execute(X, Stats, W, Grad, X, denominator, z_denominator, weight_sum, N)

        return reused

    @T.prim_func
    def main(
        X_handle: T.handle,
        Stats_handle: T.handle,
        W_handle: T.handle,
        Grad_handle: T.handle,
        DX_handle: T.handle,
        denominator: T.float32,
        z_denominator: T.float32,
        weight_sum: T.float32,
        N: T.int64,
    ):
        X = T.match_buffer(X_handle, (N, V), dtype)
        Stats = T.match_buffer(Stats_handle, (N, 8), "float32")
        W = T.match_buffer(W_handle, (V if has_weight else 0,), "float32")
        Grad = T.match_buffer(Grad_handle, (N if vector_grad else 1,), grad_dtype)
        DX = T.match_buffer(DX_handle, (N, V), dtype)
        execute(X, Stats, W, Grad, DX, denominator, z_denominator, weight_sum, N)

    return main


@tilelang.jit(target="ascend", out_idx=[])
def target_metadata_kernel(V, words, cores=64, tile=_TARGET_TILE):

    @T.prim_func
    def main(
        TargetWords_handle: T.handle,
        Labels_handle: T.handle,
        Meta_handle: T.handle,
        ignore_low: T.int32,
        ignore_high: T.int32,
        N: T.int64,
    ):
        TargetWords = T.match_buffer(TargetWords_handle, (N * words,), "int32")
        Labels = T.match_buffer(Labels_handle, (N,), "int32")
        Meta = T.match_buffer(Meta_handle, (cores, 8), "int32")
        with T.Kernel(cores) as core:
            raw = T.alloc_shared((tile * words,), "int32")
            labels = T.alloc_shared((tile,), "int32")
            totals = T.alloc_shared((8,), "int32")
            with T.SimtVF(threads=128):
                for i in T.Parallel(8):
                    totals[i] = 0
            for step in T.serial(T.ceildiv(N, cores * tile)):
                begin = (step * cores + core) * tile
                if begin < N:
                    valid = T.cast(T.min(tile, N - begin), "int32")
                    T.copy(TargetWords[begin * words : (begin + valid) * words], raw[: valid * words])
                    with T.SimtVF(threads=128):
                        live = T.alloc_fragment((tile,), "int32")
                        bad = T.alloc_fragment((tile,), "int32")
                        count = T.alloc_fragment((1,), "int32")
                        invalid = T.alloc_fragment((1,), "int32")
                        for i in T.Parallel(tile):
                            if i < valid:
                                low = raw[i * words]
                                high = raw[i * words + 1] if words == 2 else T.if_then_else(low < 0, -1, 0)
                                ignored = (low == ignore_low) & (high == ignore_high)
                                in_range = (high == 0) & (low >= 0) & (low < V)
                                live[i] = T.if_then_else(ignored, 0, 1)
                                bad[i] = T.if_then_else(ignored | in_range, 0, 1)
                                labels[i] = T.if_then_else(ignored, -1, low)
                            else:
                                live[i] = 0
                                bad[i] = 0
                        T.reduce_sum(live, count, dim=0)
                        T.reduce_sum(bad, invalid, dim=0)
                        for i in T.Parallel(1):
                            totals[0] = totals[0] + count[0]
                            totals[1] = totals[1] + invalid[0]
                    T.copy(labels[:valid], Labels[begin : begin + valid])
            T.copy(totals, Meta[core, :])

    return main


def _validate(
    input,
    target,
    weight,
    ignore_index,
    z_scale,
    smoothing,
    reduction,
    softcap,
    return_z_loss,
    return_token_accuracy,
    return_predicted_tokens,
    loss_dtype,
    in_place,
    vocab_size=None,
):
    if not isinstance(input, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("input and target must be tensors")
    if input.ndim != 2 or min(input.shape) <= 0:
        raise ValueError("input must have positive shape [N,V]")
    if input.dtype not in DTYPE_MAP:
        raise TypeError("input must be float16, bfloat16 or float32")
    if input.device.type != "npu" or target.device != input.device:
        raise ValueError("input and target must be on the same NPU")
    if not torch.npu.get_device_name(input.device).startswith("Ascend950"):
        raise ValueError("tilelang CrossEntropy requires Ascend950")
    if target.shape != (input.shape[0],) or target.dtype not in (torch.int32, torch.int64):
        raise ValueError("target must be an integer vector of length N")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("reduction must be none, sum or mean")
    if not isinstance(ignore_index, int) or not -(2**63) <= ignore_index < 2**63:
        raise ValueError("ignore_index must fit int64")
    if not math.isfinite(float(smoothing)) or not 0 <= smoothing <= 1:
        raise ValueError("label_smoothing must lie in [0,1]")
    if not math.isfinite(float(z_scale)):
        raise ValueError("lse_square_scale must be finite")
    if softcap is not None and (not math.isfinite(float(softcap)) or softcap <= 0):
        raise ValueError("softcap must be positive and finite")
    if loss_dtype not in (None, torch.float32):
        raise ValueError("loss_dtype must be None (the input dtype) or torch.float32")
    for name, value in (
        ("return_z_loss", return_z_loss),
        ("return_token_accuracy", return_token_accuracy),
        ("return_predicted_tokens", return_predicted_tokens),
        ("in_place", in_place),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be bool")
    if weight is not None:
        if not isinstance(weight, torch.Tensor):
            raise TypeError("weight must be a tensor or None")
        if (
            weight.shape != (input.shape[1] if vocab_size is None else vocab_size,)
            or weight.device != input.device
            or (not weight.is_floating_point())
        ):
            raise ValueError("weight must be a floating vector of length V on the same NPU")
        if weight.requires_grad:
            raise ValueError("weight gradients are unsupported")


def _target_metadata(target, classes, ignore_index):
    """Validate full-width integer labels before exposing their int32 kernel view.

    Ascend vector arithmetic uses int32 labels. Inspect both words of an int64
    target so values such as 2**32 cannot wrap to a valid class. Ignored labels
    are normalized to -1, including ignore_index values outside int32 range.
    Counts remain integer until the single small D2H copy.
    """
    target = target.contiguous()
    labels = torch.empty(target.numel(), device=target.device, dtype=torch.int32)
    cores = 1 if target.numel() <= _TARGET_TILE else get_npu_vector_cores(target.device.index)
    partial = torch.empty((cores, 8), device=target.device, dtype=torch.int32)
    with torch.npu.device(target.device):
        target_metadata_kernel(classes, target.element_size() // 4, cores)(
            target.view(torch.int32),
            labels,
            partial,
            (ignore_index + 2**31) % 2**32 - 2**31,
            ignore_index >> 32,
            target.numel(),
        )
    return labels, partial[0] if cores == 1 else partial.sum(dim=0)


def _prepare_targets(target, classes, ignore_index):
    labels, metadata = _target_metadata(target, classes, ignore_index)
    totals = metadata.cpu().tolist()
    if totals[1]:
        raise ValueError("target is out of bounds")
    return labels, int(totals[0])


def _forward(
    input,
    target,
    weight,
    ignore_index,
    z_scale,
    smoothing,
    reduction,
    softcap,
    need_grad,
    return_z_loss=False,
    return_token_accuracy=False,
    return_predicted_tokens=False,
    loss_dtype=None,
    in_place=False,
    return_row_losses=False,
    prepared_targets=None,
):
    # Linear CE validates before its projection and overlaps metadata transfer with GEMM.
    if prepared_targets is None:
        _validate(
            input,
            target,
            weight,
            ignore_index,
            z_scale,
            smoothing,
            reduction,
            softcap,
            return_z_loss,
            return_token_accuracy,
            return_predicted_tokens,
            loss_dtype,
            in_place,
        )
    z_scale, smoothing = float(z_scale), float(smoothing)
    # Every training configuration keeps compact row statistics. Backward
    # applies the actual scalar/per-token upstream before the final dtype cast.
    N, V = input.shape
    labels, count = prepared_targets if prepared_targets is not None else _prepare_targets(target, V, ignore_index)
    if weight is None:
        weights = torch.empty((0,), dtype=torch.float32, device=input.device)
        weight_sum = float(V)
        denominator = float(count)
    else:
        weights = weight.float().contiguous()
        # Validated labels allow a fixed-size gather, including ignored rows.
        selected = weights[labels.clamp(min=0).long()]
        selected = torch.where(labels != -1, selected, 0.0)
        weight_sum, denominator = torch.stack((weights.sum(), selected.sum())).cpu().tolist()
    if reduction != "mean":
        denominator = 1.0
    elif weight is not None:
        # Match Triton-Ascend for empty or zero-total class weights.
        denominator = max(1e-12, denominator)
    z_denominator = float(max(1, count)) if reduction == "mean" else 1.0
    # All-ignored rows return zero; do not introduce 0/0 in that branch.
    if count == 0:
        denominator = 1.0
    x = input.contiguous()
    stats = torch.empty((N if need_grad else 0, 8), device=input.device, dtype=torch.float32)
    loss = torch.empty((N,), device=input.device, dtype=torch.float32)
    zloss = torch.empty_like(loss) if return_z_loss else loss
    accuracy = torch.empty_like(loss) if return_token_accuracy else loss
    predictions = torch.empty_like(labels) if return_predicted_tokens else labels
    # Forward never computes unit gradients. The unused DX binding aliases x;
    # no caller input is written by this specialization.
    with torch.npu.device(input.device):
        cores = min(N, get_npu_vector_cores(input.device.index))
        kernel = cross_entropy_kernel(
            V,
            DTYPE_MAP[input.dtype],
            cores,
            False,
            save_stats=need_grad,
            return_z_loss=return_z_loss,
            has_weight=weight is not None,
            smoothing=smoothing,
            softcap=float(softcap or 0),
            z_scale=z_scale,
            return_token_accuracy=return_token_accuracy,
            return_predicted_tokens=return_predicted_tokens,
        )
        buffers = (x, labels, weights, loss, zloss, x)
        kernel(
            *buffers,
            denominator,
            z_denominator,
            weight_sum,
            stats,
            accuracy,
            predictions,
            loss[:0],
            N,
        )
    if reduction != "none" and not return_row_losses:
        loss = loss.sum()
        if return_z_loss:
            zloss = zloss.sum()
        if return_token_accuracy:
            accuracy = accuracy.sum() / max(1, count)
    output_dtype = torch.float32 if return_row_losses else loss_dtype or input.dtype
    outputs = (
        loss.to(output_dtype),
        zloss.to(output_dtype) if return_z_loss else None,
        accuracy if return_token_accuracy else None,
        predictions.long() if return_predicted_tokens else None,
    )
    return outputs, (x, stats, weights), (denominator, z_denominator, weight_sum)


def _backward(saved, upstream, normalizers, z_scale=0.0, smoothing=0.0, softcap=None, in_place=False, out=None):
    """Share the scaled CE backward between standalone CE and disposable LCE logits."""
    x, stats, weights = saved
    N, V = x.shape
    result = x if in_place else out if out is not None else torch.empty_like(x)
    vector_grad = upstream.ndim > 0
    with torch.npu.device(x.device):
        cores = min(N, get_npu_vector_cores(x.device.index))
        kernel = cross_entropy_backward_kernel(
            V,
            DTYPE_MAP[x.dtype],
            cores,
            DTYPE_MAP[upstream.dtype],
            in_place,
            vector_grad=vector_grad,
            has_weight=weights.numel() != 0,
            smoothing=float(smoothing),
            softcap=float(softcap or 0),
            z_scale=float(z_scale),
        )
        buffers = (x, stats, weights, upstream.contiguous().reshape(-1))
        if not in_place:
            buffers += (result,)
        kernel(*buffers, *normalizers, N)
    return result


def _normalizers_from_stats(ce_stats, weight, vocab):
    """Decode Ascend's three-value CE normalization buffer."""
    inv_n, inv_weight, weight_sum = ce_stats.cpu().tolist()
    return (
        1.0 / (inv_weight if weight is not None else inv_n),
        1.0 / inv_n,
        weight_sum if weight is not None else float(vocab),
    )


@torch.no_grad()
def cross_entropy_forward(
    _input,
    target,
    weight,
    ignore_index,
    lse_square_scale,
    label_smoothing,
    reduction,
    softcap,
    return_z_loss,
    return_lse=False,
    return_token_accuracy=False,
    return_predicted_tokens=False,
    loss_dtype=None,
):
    """Manual forward with the Triton-Ascend eight-result contract.

    Return loss, z-loss, accuracy, predictions, contiguous logits, optional
    FP32 LSE, the three-value normalization buffer and FP32 per-token losses.
    These helpers do not build an autograd graph; use the Function for training.
    """
    outputs, saved, normalizers = _forward(
        _input,
        target,
        weight,
        ignore_index,
        lse_square_scale,
        label_smoothing,
        reduction,
        softcap,
        return_lse,
        return_z_loss=return_z_loss,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        loss_dtype=loss_dtype,
        return_row_losses=True,
    )
    loss_rows, z_rows, accuracy, predictions = outputs
    loss, z_loss = loss_rows, z_rows
    if reduction != "none":
        loss = loss.sum()
        if z_loss is not None:
            z_loss = z_loss.sum()
        if accuracy is not None:
            accuracy = accuracy.sum() / (target != ignore_index).sum().clamp(min=1)
    dtype = loss_dtype or _input.dtype
    denominator, z_denominator, weight_sum = normalizers
    ce_stats = torch.tensor(
        (
            1.0 / z_denominator,
            1.0 / denominator if weight is not None else 1.0,
            weight_sum if weight is not None else 0.0,
        ),
        device=_input.device,
        dtype=torch.float32,
    )
    logits, stats, _ = saved
    lse = stats[:, 0] - stats[:, 1].log() if return_lse else None
    return (
        loss.to(dtype),
        z_loss.to(dtype) if z_loss is not None else None,
        accuracy,
        predictions,
        logits,
        lse,
        ce_stats,
        loss_rows,
    )


@torch.no_grad()
def cross_entropy_backward(
    _input,
    target,
    weight,
    lse,
    grad_output,
    ignore_index,
    lse_square_scale,
    label_smoothing,
    reduction,
    softcap,
    ce_stats=None,
    derive_lse_from_loss: bool = False,
    out=None,
):
    """Manual Ascend-compatible backward; only an explicit ``out`` may be overwritten.

    Ascend's LSE/derive flag are accepted for signature compatibility. Rebuild
    TileLang's compact max/inverse statistics instead: an FP32 LSE alone loses
    softmax precision when logits have a large common offset. The Function
    saves these statistics directly and does not pay for this extra pass.
    """
    if reduction != "none" and grad_output.numel() == 1:
        grad_output = grad_output.reshape(())
    _, saved, normalizers = _forward(
        _input,
        target,
        weight,
        ignore_index,
        lse_square_scale,
        label_smoothing,
        reduction,
        softcap,
        True,
        loss_dtype=torch.float32,
    )
    if ce_stats is not None:
        normalizers = _normalizers_from_stats(ce_stats, weight, _input.shape[1])
    logits = saved[0]
    if out is not None:
        if out.shape != logits.shape or out.dtype != logits.dtype or out.device != logits.device:
            raise ValueError("out must match the logits shape, dtype and device")
    destination = out if out is None or out.is_contiguous() else None
    in_place = destination is not None and destination.data_ptr() == logits.data_ptr()
    result = _backward(
        saved, grad_output, normalizers, lse_square_scale, label_smoothing, softcap, in_place, destination
    )
    return result if destination is out else out.copy_(result)


def cross_entropy(
    input,
    target,
    weight=None,
    ignore_index=-100,
    lse_square_scale=0.0,
    label_smoothing=0.0,
    reduction="mean",
    softcap=None,
    return_z_loss=False,
    return_token_accuracy=False,
    return_predicted_tokens=False,
    loss_dtype=None,
    in_place=False,
):
    """Compute cross-entropy without modifying inputs or class weights.

    Logits have shape [N, V] and FP16/BF16/FP32 dtype. All-ignored inputs return
    zero loss and gradients. Class weights are constants; only first-order
    input gradients are supported. Auxiliary outputs are for logging; their
    upstream gradients are ignored, matching Triton. The total loss includes
    z-loss regularization. Gradients use private output storage. For compatibility,
    in_place=True with reduction='none' permits a single backward; caller logits
    are preserved.
    """
    if torch.is_grad_enabled() and isinstance(input, torch.Tensor) and input.requires_grad:
        return LigerCrossEntropyFunction.apply(
            input,
            target,
            weight,
            ignore_index,
            lse_square_scale,
            label_smoothing,
            reduction,
            softcap,
            return_z_loss,
            return_token_accuracy,
            return_predicted_tokens,
            loss_dtype,
            in_place,
        )
    outputs, _, _ = _forward(
        input,
        target,
        weight,
        ignore_index,
        lse_square_scale,
        label_smoothing,
        reduction,
        softcap,
        False,
        return_z_loss=return_z_loss,
        return_token_accuracy=return_token_accuracy,
        return_predicted_tokens=return_predicted_tokens,
        loss_dtype=loss_dtype,
        in_place=in_place,
    )
    return outputs


class LigerCrossEntropyFunction(torch.autograd.Function):
    """First-order autograd with private gradient storage and logging-only auxiliary outputs."""

    @staticmethod
    def forward(
        ctx,
        input,
        target,
        weight=None,
        ignore_index=-100,
        z_scale=0.0,
        smoothing=0.0,
        reduction="mean",
        softcap=None,
        return_z_loss=False,
        return_token_accuracy=False,
        return_predicted_tokens=False,
        loss_dtype=None,
        in_place=False,
    ):
        outputs, saved, normalizers = _forward(
            input,
            target,
            weight,
            ignore_index,
            z_scale,
            smoothing,
            reduction,
            softcap,
            ctx.needs_input_grad[0],
            return_z_loss=return_z_loss,
            return_token_accuracy=return_token_accuracy,
            return_predicted_tokens=return_predicted_tokens,
            loss_dtype=loss_dtype,
            in_place=in_place,
        )
        ctx.normalizers = normalizers
        ctx.ce_options = (z_scale, smoothing, softcap)
        ctx.in_place = in_place and reduction == "none"
        ctx.backward_used = False
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(*saved)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, _grad_z, _grad_accuracy, _grad_tokens):
        # Auxiliary outputs are for logging; only the total loss contributes gradients.
        if ctx.in_place and ctx.backward_used:
            raise RuntimeError(
                "in_place=True with reduction='none' does not support a second backward (retain_graph=True)"
            )
        result = _backward(ctx.saved_tensors, grad_output, ctx.normalizers, *ctx.ce_options)
        ctx.backward_used = True
        return (result,) + (None,) * (len(ctx.needs_input_grad) - 1)
