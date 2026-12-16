"""SwiGLU with AscendC SIMD kernels.

The input dimensions stay dynamic. Each Vector core processes a persistent
sequence of element tiles, with double-buffered global-memory transfers.
Gate scaling uses FP32. Down scaling keeps the rounding of the forward output
and upstream gradient. Backward writes independent gradients.
"""

from math import prod

import tilelang
import tilelang.ascend.language as T
import torch

from torch.autograd.function import once_differentiable

from liger_kernel.ops.tilelang.ascend.utils import DTYPE_MAP
from liger_kernel.ops.tilelang.ascend.utils import get_npu_vector_cores
from liger_kernel.ops.tilelang.ascend.utils import load_float
from liger_kernel.ops.tilelang.ascend.utils import store_float

try:
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor import distribute_tensor
except ImportError:
    DTensor = ()


@T.macro
def _round_to_dtype(value, dtype):
    if dtype != "float32":
        value = T.simd.vcvt(T.simd.vcvt(value, dtype, sat=False), "float32")
    return value


@T.macro
def _sigmoid(value, one, zero):
    denominator = T.simd.vadds(T.simd.vexpdif(zero, value), 1.0)
    return T.simd.vdiv(one, denominator, precision="ftz_true")


@tilelang.jit(target="ascend", out_idx=[])
def swiglu_forward_kernel(
    dtype, block=16384, cores=64, aligned=False, ndim=1, stages=2, b_dtype=None, *, scale_gate=False, scale_down=False
):
    b_dtype = b_dtype or dtype
    shape = tuple(T.dynamic(f"s{i}", "int64") for i in range(ndim))
    n = prod(shape)

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),
        B: T.Tensor(shape, b_dtype),
        C: T.Tensor(shape, dtype),
        gate: T.float32,
        down: T.float32,
    ):
        A_flat = T.Tensor((n,), dtype, A.data)
        B_flat = T.Tensor((n,), b_dtype, B.data)
        C_flat = T.Tensor((n,), dtype, C.data)
        with T.Kernel(cores) as core:
            a = T.alloc_shared((block,), dtype)
            b = T.alloc_shared((block,), b_dtype)
            c = T.alloc_shared((block,), dtype)
            T.annotate_buffer_versions({a: stages, b: stages, c: stages})
            for step in T.Pipelined(T.ceildiv(T.ceildiv(n, block) - core, cores), num_stages=stages):
                start = (T.cast(step, "int64") * cores + core) * block
                if aligned:
                    T.assume(start >= 0)
                    T.assume(start + block <= n)
                valid = block if aligned else T.min(block, n - start)
                T.copy(A_flat[start : start + valid], a[:valid], l2_cache_ctrl=4)
                T.copy(B_flat[start : start + valid], b[:valid], l2_cache_ctrl=4)
                with T.SimdVF():
                    one = T.simd.vdup(1.0, "float32")
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.serial(T.ceildiv(valid, 64)):
                        offset = i * 64
                        x = load_float(a, offset, dtype)
                        if scale_gate:
                            x = T.simd.vmuls(x, gate)
                        silu = T.simd.vmul(x, _sigmoid(x, one, zero))
                        if b_dtype == "float32":
                            product = T.simd.vmul(silu, T.simd.vld(b[offset]))
                        else:
                            silu_b = T.simd.vcvt(silu, b_dtype, sat=False)
                            product = T.simd.vmul(silu_b, T.simd.vld(b[offset], dist="UNPK_B16"))
                        if not scale_down and dtype == b_dtype and dtype != "float32":
                            T.simd.vsts(c[offset], product, dist="PK_B32")
                        else:
                            value = product if b_dtype == "float32" else T.simd.vcvt(product, "float32")
                            if scale_down:
                                if dtype != b_dtype:
                                    value = _round_to_dtype(value, dtype)
                                value = T.simd.vmuls(value, down)
                            store_float(c, offset, value, dtype)
                T.copy(c[:valid], C_flat[start : start + valid], l2_cache_ctrl=0)

    return main


@tilelang.jit(target="ascend", out_idx=[])
def swiglu_backward_kernel(
    dtype,
    block=8192,
    cores=64,
    aligned=False,
    ndim=1,
    stages=2,
    b_dtype=None,
    dc_dtype=None,
    *,
    scale_gate=False,
    scale_down=False,
):
    b_dtype = b_dtype or dtype
    dc_dtype = dc_dtype or dtype
    shape = tuple(T.dynamic(f"s{i}", "int64") for i in range(ndim))
    n = prod(shape)

    @T.prim_func
    def main(
        A: T.Tensor(shape, dtype),
        B: T.Tensor(shape, b_dtype),
        DC: T.Tensor(shape, dc_dtype),
        DA: T.Tensor(shape, dtype),
        DB: T.Tensor(shape, b_dtype),
        gate: T.float32,
        down: T.float32,
    ):
        A_flat = T.Tensor((n,), dtype, A.data)
        B_flat = T.Tensor((n,), b_dtype, B.data)
        DC_flat = T.Tensor((n,), dc_dtype, DC.data)
        DA_flat = T.Tensor((n,), dtype, DA.data)
        DB_flat = T.Tensor((n,), b_dtype, DB.data)
        with T.Kernel(cores) as core:
            a = T.alloc_shared((block,), dtype)
            b = T.alloc_shared((block,), b_dtype)
            dc = T.alloc_shared((block,), dc_dtype)
            da = T.alloc_shared((block,), dtype)
            db = T.alloc_shared((block,), b_dtype)
            T.annotate_buffer_versions({a: stages, b: stages, dc: stages, da: stages, db: stages})
            for step in T.Pipelined(T.ceildiv(T.ceildiv(n, block) - core, cores), num_stages=stages):
                start = (T.cast(step, "int64") * cores + core) * block
                if aligned:
                    T.assume(start >= 0)
                    T.assume(start + block <= n)
                valid = block if aligned else T.min(block, n - start)
                T.copy(A_flat[start : start + valid], a[:valid], l2_cache_ctrl=4)
                T.copy(B_flat[start : start + valid], b[:valid], l2_cache_ctrl=4)
                T.copy(DC_flat[start : start + valid], dc[:valid], l2_cache_ctrl=4)
                with T.SimdVF():
                    one = T.simd.vdup(1.0, "float32")
                    zero = T.simd.vdup(0.0, "float32")
                    for i in T.serial(T.ceildiv(valid, 64)):
                        offset = i * 64
                        x = load_float(a, offset, dtype)
                        bv = load_float(b, offset, b_dtype)
                        grad = load_float(dc, offset, dc_dtype)
                        if scale_gate:
                            x = T.simd.vmuls(x, gate)
                        if scale_down:
                            grad = _round_to_dtype(T.simd.vmuls(grad, down), dc_dtype)
                        sigmoid = _sigmoid(x, one, zero)
                        silu = T.simd.vmul(x, sigmoid)
                        derivative = T.simd.vadd(T.simd.vmul(silu, T.simd.vsub(one, sigmoid)), sigmoid)
                        grad_a = T.simd.vmul(T.simd.vmul(grad, bv), derivative)
                        grad_b = T.simd.vmul(grad, silu)
                        if scale_gate:
                            grad_a = T.simd.vmuls(grad_a, gate)
                        store_float(da, offset, grad_a, dtype)
                        store_float(db, offset, grad_b, b_dtype)
                T.copy(da[:valid], DA_flat[start : start + valid], l2_cache_ctrl=0)
                T.copy(db[:valid], DB_flat[start : start + valid], l2_cache_ctrl=0)

    return main


def _flatten_inputs(a, *others):
    """Keep matching shapes, or view scalars and mismatched shapes as 1D."""
    shape = a.shape
    if shape and all(t.shape == shape for t in others):
        return (a, *others)
    numel = a.numel()
    return tuple(t.view(numel) for t in (a, *others))


def _launch_config(n, dtype, device, backward=False):
    """Choose a tile size and core count for a nonempty input."""
    cores = get_npu_vector_cores(device.index)
    cap = 8192 if backward else 16384
    if dtype == torch.float32:
        cap //= 2
    if n >= cap * cores:
        return cap, cores
    per_core = (n + cores - 1) // cores
    # Use fewer cores for small inputs while bounding the tile for tiny inputs.
    block = min(cap, max(1024, 1 << (per_core - 1).bit_length()))
    if block > 1024 and 4 * ((n + block - 1) // block) < 3 * cores:
        # Split once more when the rounded tile leaves many vector cores idle.
        block //= 2
    block = min(block, max(128, 1 << (n - 1).bit_length()))
    return block, min(cores, (n + block - 1) // block)


def swiglu_forward(a, b, *, gate_multiplier: float = 1.0, down_multiplier: float = 1.0):
    a, b = a.contiguous(), b.contiguous()
    a_in, b_in = _flatten_inputs(a, b)
    result = torch.empty_like(a_in)
    n = a.numel()
    if n:
        with torch.npu.device(a.device.index):
            tile_dtype = torch.float32 if b.dtype == torch.float32 else a.dtype
            block, cores = _launch_config(n, tile_dtype, a.device)
            kernel = swiglu_forward_kernel(
                DTYPE_MAP[a.dtype],
                b_dtype=DTYPE_MAP[b.dtype],
                block=block,
                cores=cores,
                aligned=n % block == 0,
                ndim=a_in.ndim,
                scale_gate=gate_multiplier != 1.0,
                scale_down=down_multiplier != 1.0,
            )
            kernel(a_in, b_in, result, gate_multiplier, down_multiplier)
    return result if a_in is a else result.view(a.shape)


def swiglu_backward(a, b, dc, *, gate_multiplier: float = 1.0, down_multiplier: float = 1.0):
    a, b, dc = a.contiguous(), b.contiguous(), dc.contiguous()
    a_in, b_in, dc_in = _flatten_inputs(a, b, dc)
    da, db = torch.empty_like(a_in), torch.empty_like(b_in)
    n = a.numel()
    if n:
        with torch.npu.device(a.device.index):
            tile_dtype = torch.float32 if torch.float32 in (b.dtype, dc.dtype) else a.dtype
            block, cores = _launch_config(n, tile_dtype, a.device, backward=True)
            kernel = swiglu_backward_kernel(
                DTYPE_MAP[a.dtype],
                b_dtype=DTYPE_MAP[b.dtype],
                dc_dtype=DTYPE_MAP[dc.dtype],
                block=block,
                cores=cores,
                aligned=n % block == 0,
                ndim=a_in.ndim,
                scale_gate=gate_multiplier != 1.0,
                scale_down=down_multiplier != 1.0,
            )
            kernel(a_in, b_in, dc_in, da, db, gate_multiplier, down_multiplier)
    if a_in is not a:
        return da.view(a.shape), db.view(b.shape)
    return da, db


def _to_local(tensor, metadata):
    if not isinstance(tensor, DTensor):
        mesh, placements, _, _ = metadata
        tensor = distribute_tensor(tensor, mesh, placements)
    return tensor.to_local()


def _from_local(local, metadata):
    mesh, placements, shape, stride = metadata
    return DTensor.from_local(local, mesh, placements, shape=shape, stride=stride)


class LigerSiLUMulFunction(torch.autograd.Function):
    """First-order autograd, preserving saved inputs and upstream gradients."""

    @staticmethod
    def forward(ctx, a, b, gate_multiplier: float = 1.0, down_multiplier: float = 1.0):
        ctx.gate_multiplier = float(gate_multiplier)
        ctx.down_multiplier = float(down_multiplier)
        ctx.dtensor_metadata = None
        if isinstance(a, DTensor) or isinstance(b, DTensor):
            ref = a if isinstance(a, DTensor) else b
            ctx.dtensor_metadata = (ref.device_mesh, ref.placements, ref.shape, ref.contiguous().stride())
            a, b = _to_local(a, ctx.dtensor_metadata), _to_local(b, ctx.dtensor_metadata)
        # Save contiguous buffers for backward to reuse.
        a, b = a.contiguous(), b.contiguous()
        result = swiglu_forward(a, b, gate_multiplier=ctx.gate_multiplier, down_multiplier=ctx.down_multiplier)
        ctx.save_for_backward(a, b)
        return _from_local(result, ctx.dtensor_metadata) if ctx.dtensor_metadata is not None else result

    @staticmethod
    @once_differentiable
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        metadata = ctx.dtensor_metadata
        if metadata is not None:
            dc = _to_local(dc, metadata)
        da, db = swiglu_backward(a, b, dc, gate_multiplier=ctx.gate_multiplier, down_multiplier=ctx.down_multiplier)
        if metadata is not None:
            da, db = _from_local(da, metadata), _from_local(db, metadata)
        return (da, db, None, None)[: len(ctx.needs_input_grad)]
