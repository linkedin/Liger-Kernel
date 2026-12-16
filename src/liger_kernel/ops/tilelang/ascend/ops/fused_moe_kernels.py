"""TileLang grouped GEMMs and vector epilogues for Ascend fused MoE."""

import tilelang
import tilelang.ascend.language as T

from liger_kernel.ops.tilelang.ascend.utils import load_float
from liger_kernel.ops.tilelang.ascend.utils import store_float

BLOCK_M = 64
FUSED_GATE_UP_BLOCK_N = 128
# Triton-Ascend rounds one route-score contribution per 192 intermediate columns.
ROUTER_GRAD_COLS = 192
TOKEN_GATHER_PIPELINE_STAGES = 3
TOKEN_GATHER_VECTOR_WIDTH = 64


@T.macro
def _sigmoid(value, one, zero):
    return T.simd.vdiv(one, T.simd.vadds(T.simd.vexpdif(zero, value), 1.0), precision="ftz_true")


@T.macro
def _broadcast_route_score(scores, k, score_dtype):
    if score_dtype == "float32":
        score = T.simd.vld(scores[k], dist="BRC_B32")
    else:
        score = T.simd.vcvt(T.simd.vld(scores[k], dist="BRC_B16"), "float32")
    return score


# Routing metadata


@tilelang.jit(target="ascend", out_idx=[])
def bucket_histogram_kernel(experts: int, cores: int = 64, block: int = 1024):
    routes = T.dynamic("routes")
    blocks = T.ceildiv(routes, block)

    @T.prim_func
    def main(
        Indices: T.Tensor((routes,), "int32"),
        Hist: T.Tensor((blocks, experts), "int32"),
        LocalRank: T.Tensor((routes,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            indices = T.alloc_shared((block,), "int32")
            ranks = T.alloc_shared((block,), "int32")
            counts = T.alloc_shared((experts,), "int32")
            for step in T.serial(T.ceildiv(blocks - bx, cores)):
                owner = step * cores + bx
                base = owner * block
                valid = T.min(block, routes - base)
                T.copy(Indices[base : base + valid], indices[:valid])
                with T.SimdVF():
                    one = T.simd.vdup(1.0, "float32")
                    zero = T.simd.vdup(0.0, "float32")
                    for expert in T.serial(experts):
                        running = T.simd.alloc_var("float32")
                        running = zero
                        for j in T.serial(T.ceildiv(valid, 64)):
                            mask = T.simd.update_mask(T.min(64, valid - j * 64))
                            ids = T.simd.vld(indices[j * 64])
                            selected = T.simd.vcmps(ids, expert, mask, "eq")
                            prefix = T.simd.vusqz(selected, "int32")
                            position = T.simd.vadd(prefix, T.simd.vcvt(running, "int32"))
                            T.simd.vsts(ranks[j * 64], position, selected)
                            flags = T.simd.vsel(one, zero, selected)
                            count = T.simd.vcadd(flags)
                            running = T.simd.vadd(running, T.simd.vdupv(count))
                        T.simd.vsts(counts[expert], T.simd.vcvt(running, "int32"), dist="ONEPT_B32")
                T.copy(counts, Hist[owner, :])
                T.copy(ranks[:valid], LocalRank[base : base + valid])

    return main


@tilelang.jit(target="ascend", out_idx=[])
def bucket_prefix_kernel(experts: int, block_m: int, block: int = 1024, chunk: int = 32):
    routes = T.dynamic("routes")
    blocks = T.ceildiv(routes, block)

    @T.prim_func
    def main(
        # Bind the route count used to size Hist; only the histogram data is read.
        LocalRank: T.Tensor((routes,), "int32"),
        Hist: T.Tensor((blocks, experts), "int32"),
        Counts: T.Tensor((experts,), "int32"),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileStarts: T.Tensor((experts + 1,), "int32"),
    ):
        with T.Kernel(1):
            histogram = T.alloc_shared((chunk, experts), "int32")
            offsets = T.alloc_shared((chunk, experts), "int32")
            carry = T.alloc_shared((experts,), "int32")
            starts = T.alloc_shared((experts + 1,), "int32")
            tile_starts = T.alloc_shared((experts + 1,), "int32")
            with T.SimtVF(threads=128):
                T.fill(carry, 0)
            for step in T.serial(T.ceildiv(blocks, chunk)):
                base = step * chunk
                valid = T.min(chunk, blocks - base)
                T.copy(Hist[base : base + valid, :], histogram[:valid, :])
                with T.SimtVF(threads=128):
                    for expert in T.Parallel(experts):
                        total = T.alloc_var("int32")
                        total = carry[expert]
                        for j in T.serial(valid):
                            offsets[j, expert] = total
                            total = total + histogram[j, expert]
                        carry[expert] = total
                T.copy(offsets[:valid, :], Hist[base : base + valid, :])
            with T.SimtVF(threads=128):
                for lane in T.Parallel(1):
                    total = T.alloc_var("int32")
                    tiles = T.alloc_var("int32")
                    total = 0
                    tiles = 0
                    starts[0] = 0
                    tile_starts[0] = 0
                    for expert in T.serial(experts):
                        total = total + carry[expert]
                        tiles = tiles + (carry[expert] + block_m - 1) // block_m
                        starts[expert + 1] = total
                        tile_starts[expert + 1] = tiles
            T.copy(carry, Counts)
            T.copy(starts, Starts)
            T.copy(tile_starts, TileStarts)

    return main


@tilelang.jit(target="ascend", out_idx=[])
def bucket_scatter_kernel(experts: int, top_k: int, block_m: int, cores: int = 64, block: int = 1024):
    routes = T.dynamic("routes")
    blocks = T.ceildiv(routes, block)
    capacity = T.dynamic("capacity")

    @T.prim_func
    def main(
        Indices: T.Tensor((routes,), "int32"),
        LocalRank: T.Tensor((routes,), "int32"),
        BlockOffsets: T.Tensor((blocks, experts), "int32"),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileStarts: T.Tensor((experts + 1,), "int32"),
        Permutation: T.Tensor((routes,), "int32"),
        Reverse: T.Tensor((routes,), "int32"),
        Gather: T.Tensor((routes,), "int32"),
        TileRows: T.Tensor((capacity,), "int32"),
        TileExperts: T.Tensor((capacity,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            indices = T.alloc_shared((block,), "int32")
            ranks = T.alloc_shared((block,), "int32")
            offsets = T.alloc_shared((experts,), "int32")
            starts = T.alloc_shared((experts + 1,), "int32")
            tile_starts = T.alloc_shared((experts + 1,), "int32")
            T.copy(Starts, starts)
            T.copy(TileStarts, tile_starts)
            for step in T.serial(T.ceildiv(blocks - bx, cores)):
                owner = step * cores + bx
                base = owner * block
                valid = T.min(block, routes - base)
                T.copy(Indices[base : base + valid], indices[:valid])
                T.copy(LocalRank[base : base + valid], ranks[:valid])
                T.copy(BlockOffsets[owner, :], offsets)
                with T.SimtVF(threads=128):
                    for j in T.Parallel(block):
                        if j < valid:
                            expert = indices[j]
                            if expert >= 0 and expert < experts:
                                position = starts[expert] + offsets[expert] + ranks[j]
                                Permutation[position] = base + j
                                Gather[position] = (base + j) // top_k
                                Reverse[base + j] = position
            for step in T.serial(T.ceildiv(T.ceildiv(capacity, 256) - bx, cores)):
                base = (step * cores + bx) * 256
                with T.SimtVF(threads=128):
                    for j in T.Parallel(256):
                        index = base + j
                        if index < capacity:
                            low = T.alloc_var("int32")
                            high = T.alloc_var("int32")
                            low = 0
                            high = experts
                            while low < high:
                                middle = (low + high) // 2
                                if tile_starts[middle + 1] <= index:
                                    low = middle + 1
                                else:
                                    high = middle
                            expert = T.min(low, experts - 1)
                            TileExperts[index] = low
                            TileRows[index] = starts[expert] + (index - tile_starts[expert]) * block_m

    return main


@tilelang.jit(target="ascend", out_idx=[])
def routing_prefix_kernel(experts: int, block_m: int, block: int = 256):
    """Build row and tile prefixes with bounded on-chip storage."""

    @T.prim_func
    def main(
        Counts: T.Tensor((experts,), "int32"),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileStarts: T.Tensor((experts + 1,), "int32"),
    ):
        with T.Kernel(1):
            counts = T.alloc_shared((block,), "int32")
            starts = T.alloc_shared((block,), "int32")
            tiles = T.alloc_shared((block,), "int32")
            row_carry = T.alloc_shared((1,), "int32")
            tile_carry = T.alloc_shared((1,), "int32")
            with T.SimtVF(threads=128):
                for lane in T.Parallel(1):
                    row_carry[0] = 0
                    tile_carry[0] = 0
            for chunk in T.serial(T.ceildiv(experts, block)):
                base = chunk * block
                valid = T.min(block, experts - base)
                T.copy(Counts[base : base + valid], counts[:valid])
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(1):
                        total = T.alloc_var("int32")
                        tile_total = T.alloc_var("int32")
                        total = row_carry[0]
                        tile_total = tile_carry[0]
                        for expert in T.serial(valid):
                            starts[expert] = total
                            tiles[expert] = tile_total
                            total = total + counts[expert]
                            tile_total = tile_total + (counts[expert] + block_m - 1) // block_m
                        row_carry[0] = total
                        tile_carry[0] = tile_total
                T.copy(starts[:valid], Starts[base : base + valid])
                T.copy(tiles[:valid], TileStarts[base : base + valid])
            T.copy(row_carry, Starts[experts : experts + 1])
            T.copy(tile_carry, TileStarts[experts : experts + 1])

    return main


@tilelang.jit(target="ascend", out_idx=[])
def routing_finish_kernel(experts: int, top_k: int, block_m: int, cores: int = 64, block: int = 256):
    routes = T.dynamic("routes")
    capacity = T.dynamic("capacity")

    @T.prim_func
    def main(
        Sorted: T.Tensor((routes,), "int64"),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileStarts: T.Tensor((experts + 1,), "int32"),
        Permutation: T.Tensor((routes,), "int32"),
        Reverse: T.Tensor((routes,), "int32"),
        Gather: T.Tensor((routes,), "int32"),
        TileRows: T.Tensor((capacity,), "int32"),
        TileExperts: T.Tensor((capacity,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            permutation = T.alloc_shared((block,), "int64")
            for step in T.serial(T.ceildiv(T.ceildiv(routes, block) - bx, cores)):
                base = (step * cores + bx) * block
                valid = T.min(block, routes - base)
                T.copy(Sorted[base : base + valid], permutation[:valid])
                with T.SimtVF(threads=128):
                    for j in T.Parallel(block):
                        if j < valid:
                            original = T.cast(permutation[j], "int32")
                            Permutation[base + j] = original
                            Reverse[original] = base + j
                            Gather[base + j] = original // top_k
            for step in T.serial(T.ceildiv(T.ceildiv(capacity, block) - bx, cores)):
                base = (step * cores + bx) * block
                with T.SimtVF(threads=128):
                    for j in T.Parallel(block):
                        index = base + j
                        if index < capacity:
                            low = T.alloc_var("int32")
                            high = T.alloc_var("int32")
                            low = 0
                            high = experts
                            while low < high:
                                middle = (low + high) // 2
                                if TileStarts[middle + 1] <= index:
                                    low = middle + 1
                                else:
                                    high = middle
                            expert = T.min(low, experts - 1)
                            TileExperts[index] = low
                            TileRows[index] = Starts[expert] + (index - TileStarts[expert]) * block_m

    return main


# Expert projections


@tilelang.jit(target="ascend", out_idx=[])
def grouped_matmul_kernel(
    dtype: str,
    out_dtype: str,
    experts: int,
    in_dim: int,
    out_dim: int,
    transpose_weight: bool = True,
    cores: int = 24,
    block_n: int = 64,
    block_k: int = 64,
    block_m: int = 64,
    use_l1: bool = False,
    native_store: bool = False,
):
    """Expert-sorted rows times their expert's weight, with K padded by the launcher."""
    rows = T.dynamic("rows")
    tiles = T.dynamic("tiles")
    weight_shape = (experts, out_dim, in_dim) if transpose_weight else (experts, in_dim, out_dim)
    n_tiles = T.ceildiv(out_dim, block_n)

    @T.prim_func
    def main(
        X: T.Tensor((rows, in_dim), dtype),
        W: T.Tensor(weight_shape, dtype),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileRows: T.Tensor((tiles,), "int32"),
        TileExperts: T.Tensor((tiles,), "int32"),
        Out: T.Tensor((rows, out_dim), out_dtype),
    ):
        with T.MixedKernel(cores, sids=1) as (bx, _):
            a = T.alloc_l1((block_m, block_k), dtype)
            b = T.alloc_l1((block_n, block_k) if transpose_weight or use_l1 else (block_k, block_n), dtype)
            if not use_l1:
                a_l0 = T.alloc_l0a((block_m, block_k), dtype)
                b_l0 = T.alloc_l0b((block_n, block_k), dtype)
            acc = T.alloc_l0c((block_m, block_n), "float32")
            if not native_store:
                result = T.alloc_shared((block_m, block_n), "float32")
                if out_dtype != "float32":
                    narrow = T.alloc_shared((block_m, block_n), out_dtype)
            for step in T.serial(T.ceildiv(tiles * n_tiles - bx, cores)):
                tile = (step * cores + bx) // n_tiles
                col = (step * cores + bx) % n_tiles * block_n
                expert = TileExperts[tile]
                if expert < experts:
                    row = TileRows[tile]
                    valid_m = T.min(block_m, Starts[expert + 1] - row)
                    valid_n = T.min(block_n, out_dim - col)
                    for ki in T.Pipelined(T.ceildiv(in_dim, block_k), num_stages=2):
                        k = ki * block_k
                        T.copy(X[row : row + valid_m, k : k + block_k], a[:valid_m, :])
                        if transpose_weight:
                            T.copy(
                                W[expert, col : col + valid_n, k : k + block_k],
                                b[:valid_n, :],
                            )
                        elif use_l1:
                            T.copy(W[expert, k : k + block_k, col : col + valid_n], b[:valid_n, :], transpose=True)
                        else:
                            T.copy(W[expert, k : k + block_k, col : col + valid_n], b[:, :valid_n])
                        if use_l1:
                            T.gemm(a, b, acc, transpose_B=True, clear_accum=ki == 0)
                        else:
                            T.copy(a, a_l0)
                            T.copy(b, b_l0, transpose=not transpose_weight)
                            T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=ki == 0)
                    if native_store:
                        T.copy(acc, Out[row : row + valid_m, col : col + valid_n])
                    else:
                        T.copy(acc, result)
                        if out_dtype == "float32":
                            T.copy(
                                result[:valid_m, :valid_n],
                                Out[row : row + valid_m, col : col + valid_n],
                            )
                        else:
                            with T.SimdVF():
                                for i in T.serial(valid_m):
                                    for j in T.serial(T.ceildiv(valid_n, 64)):
                                        value = T.simd.vld(result[i, j * 64])
                                        store_float(
                                            T.view(narrow, (block_m * block_n,)),
                                            i * block_n + j * 64,
                                            value,
                                            out_dtype,
                                        )
                            T.copy(
                                narrow[:valid_m, :valid_n],
                                Out[row : row + valid_m, col : col + valid_n],
                            )

    return main


@tilelang.jit(target="ascend", out_idx=[])
def fused_gate_up_kernel(
    dtype: str,
    experts: int,
    hidden: int,
    intermediate: int,
    cores: int = 32,
    block_n: int = FUSED_GATE_UP_BLOCK_N,
    block_k: int = 128,
    block_m: int = 64,
):
    rows = T.dynamic("rows")
    tiles = T.dynamic("tiles")
    n_tiles = T.ceildiv(intermediate, block_n)

    @T.prim_func
    def main(
        X: T.Tensor((rows, hidden), dtype),
        W: T.Tensor((experts, 2 * intermediate, hidden), dtype),
        Starts: T.Tensor((experts + 1,), "int32"),
        TileRows: T.Tensor((tiles,), "int32"),
        TileExperts: T.Tensor((tiles,), "int32"),
        Pre: T.Tensor((rows, 2 * intermediate), dtype),
        Post: T.Tensor((rows, intermediate), dtype),
    ):
        with T.MixedKernel(cores, sids=1) as (bx, _):
            a = T.alloc_l1((block_m, block_k), dtype)
            bg = T.alloc_l1((block_n, block_k), dtype)
            bu = T.alloc_l1((block_n, block_k), dtype)
            a_l0 = T.alloc_l0a((block_m, block_k), dtype)
            bg_l0 = T.alloc_l0b((block_n, block_k), dtype)
            bu_l0 = T.alloc_l0b((block_n, block_k), dtype)
            gate_acc = T.alloc_l0c((block_m, block_n), "float32")
            up_acc = T.alloc_l0c((block_m, block_n), "float32")
            gate = T.alloc_shared((block_m, block_n), dtype)
            up = T.alloc_shared((block_m, block_n), dtype)
            post = T.alloc_shared((block_m, block_n), dtype)
            gf = T.view(gate, (block_m * block_n,))
            uf = T.view(up, (block_m * block_n,))
            pf = T.view(post, (block_m * block_n,))
            for step in T.serial(T.ceildiv(tiles * n_tiles - bx, cores)):
                tile = (step * cores + bx) // n_tiles
                col = (step * cores + bx) % n_tiles * block_n
                expert = TileExperts[tile]
                if expert < experts:
                    row = TileRows[tile]
                    valid_m = T.min(block_m, Starts[expert + 1] - row)
                    valid_n = T.min(block_n, intermediate - col)
                    for ki in T.Pipelined(T.ceildiv(hidden, block_k), num_stages=2):
                        k = ki * block_k
                        T.copy(X[row : row + valid_m, k : k + block_k], a[:valid_m, :])
                        T.copy(
                            W[expert, col : col + valid_n, k : k + block_k],
                            bg[:valid_n, :],
                        )
                        T.copy(
                            W[
                                expert,
                                intermediate + col : intermediate + col + valid_n,
                                k : k + block_k,
                            ],
                            bu[:valid_n, :],
                        )
                        T.copy(a, a_l0)
                        T.copy(bg, bg_l0)
                        T.copy(bu, bu_l0)
                        T.gemm(a_l0, bg_l0, gate_acc, transpose_B=True, clear_accum=ki == 0)
                        T.gemm(a_l0, bu_l0, up_acc, transpose_B=True, clear_accum=ki == 0)
                    # Preserve the BF16/FP16 rounding of saved pre-activations.
                    T.copy(gate_acc, gate)
                    T.copy(up_acc, up)
                    T.copy(
                        gate[:valid_m, :valid_n],
                        Pre[row : row + valid_m, col : col + valid_n],
                    )
                    T.copy(
                        up[:valid_m, :valid_n],
                        Pre[
                            row : row + valid_m,
                            intermediate + col : intermediate + col + valid_n,
                        ],
                    )
                    with T.SimdVF():
                        one = T.simd.vdup(1.0, "float32")
                        zero = T.simd.vdup(0.0, "float32")
                        for i in T.serial(valid_m):
                            for j in T.serial(T.ceildiv(valid_n, 64)):
                                g = load_float(gf, i * block_n + j * 64, dtype)
                                u = load_float(uf, i * block_n + j * 64, dtype)
                                sig = _sigmoid(g, one, zero)
                                act = T.simd.vmul(T.simd.vmul(g, sig), u)
                                store_float(pf, i * block_n + j * 64, act, dtype)
                    T.copy(
                        post[:valid_m, :valid_n],
                        Post[row : row + valid_m, col : col + valid_n],
                    )

    return main


@tilelang.jit(target="ascend", out_idx=[])
def grouped_weight_grad_kernel(
    dtype: str,
    experts: int,
    out_dim: int,
    in_dim: int,
    *,
    cores: int,
    block_m: int,
    block_n: int,
    block_k: int,
):
    """Reduce each expert's routed rows with a double-buffered L1 and L0 pipeline."""
    rows = T.dynamic("rows")
    m_tiles, n_tiles = T.ceildiv(out_dim, block_m), T.ceildiv(in_dim, block_n)
    mad_k = 64

    @T.prim_func
    def main(
        A: T.Tensor((rows, out_dim), dtype),
        B: T.Tensor((rows, in_dim), dtype),
        Starts: T.Tensor((experts + 1,), "int32"),
        DW: T.Tensor((experts, out_dim, in_dim), dtype),
    ):
        with T.MixedKernel(cores, sids=1) as (bx, _):
            a = T.alloc_l1((block_m, block_k), dtype)
            b = T.alloc_l1((block_n, block_k), dtype)
            a_l0 = T.alloc_l0a((block_m, mad_k), dtype)
            b_l0 = T.alloc_l0b((block_n, mad_k), dtype)
            T.annotate_buffer_versions({a: 2, b: 2, a_l0: 2, b_l0: 2})
            acc = T.alloc_l0c((block_m, block_n), "float32")
            zero_tile = T.alloc_shared((block_m, block_n), dtype)
            for step in T.serial(T.ceildiv(experts * m_tiles * n_tiles - bx, cores)):
                tile = step * cores + bx
                expert = tile // (m_tiles * n_tiles)
                m = tile // n_tiles % m_tiles * block_m
                n = tile % n_tiles * block_n
                valid_m = block_m if out_dim % block_m == 0 else T.min(block_m, out_dim - m)
                valid_n = block_n if in_dim % block_n == 0 else T.min(block_n, in_dim - n)
                start, end = Starts[expert], Starts[expert + 1]
                if start < end:
                    for ki in T.serial(T.ceildiv(end - start, block_k)):
                        k = start + ki * block_k
                        valid_k = T.min(end - k, block_k)
                        T.assume(k >= 0)
                        T.assume(k + valid_k <= rows)
                        with T.Task():
                            T.copy(A[k : k + valid_k, m : m + valid_m], a[:valid_m, :valid_k], transpose=True)
                            T.copy(B[k : k + valid_k, n : n + valid_n], b[:valid_n, :valid_k], transpose=True)
                        for q in T.serial(T.ceildiv(valid_k, mad_k)):
                            off = q * mad_k
                            count = T.min(mad_k, valid_k - off)
                            with T.Task():
                                T.copy(a[:, off : off + count], a_l0[:, :count])
                                T.copy(b[:, off : off + count], b_l0[:, :count])
                            # The last MAD takes the exact remaining K, avoiding L1 zero-fill.
                            with T.Task():
                                T.gemm(
                                    a_l0[:, :count],
                                    b_l0[:, :count],
                                    acc,
                                    transpose_B=True,
                                    clear_accum=ki == 0 and q == 0,
                                )
                    T.copy(acc, DW[expert, m : m + valid_m, n : n + valid_n])
                else:
                    with T.SimtVF(threads=128):
                        T.fill(zero_tile, 0)
                    T.copy(zero_tile[:valid_m, :valid_n], DW[expert, m : m + valid_m, n : n + valid_n])

    return main


# Expert activations and router gradients


@tilelang.jit(target="ascend", out_idx=[])
def moe_swiglu_forward_kernel(dtype: str, intermediate: int, cores: int = 64, block: int = 1024, row_tile: int = 8):
    rows = T.dynamic("rows")
    n_cols = T.ceildiv(intermediate, block)

    @T.prim_func
    def main(
        Pre: T.Tensor((rows, 2 * intermediate), dtype),
        Post: T.Tensor((rows, intermediate), dtype),
    ):
        with T.Kernel(cores) as bx:
            gate = T.alloc_shared((row_tile, block), dtype)
            up = T.alloc_shared((row_tile, block), dtype)
            out = T.alloc_shared((row_tile, block), dtype)
            gf = T.view(gate, (row_tile * block,))
            uf = T.view(up, (row_tile * block,))
            of = T.view(out, (row_tile * block,))
            T.annotate_buffer_versions({gate: 2, up: 2, out: 2})
            for step in T.Pipelined(T.ceildiv(T.ceildiv(rows, row_tile) * n_cols - bx, cores), num_stages=2):
                tile = step * cores + bx
                row = tile // n_cols * row_tile
                col = tile % n_cols * block
                valid_r = T.min(row_tile, rows - row)
                valid_c = T.min(block, intermediate - col)
                T.copy(
                    Pre[row : row + valid_r, col : col + valid_c],
                    gate[:valid_r, :valid_c],
                )
                T.copy(
                    Pre[
                        row : row + valid_r,
                        intermediate + col : intermediate + col + valid_c,
                    ],
                    up[:valid_r, :valid_c],
                )
                with T.SimdVF():
                    one = T.simd.vdup(1.0, "float32")
                    zero = T.simd.vdup(0.0, "float32")
                    for r in T.serial(valid_r):
                        for j in T.serial(T.ceildiv(valid_c, 64)):
                            g = load_float(gf, r * block + j * 64, dtype)
                            u = load_float(uf, r * block + j * 64, dtype)
                            sigmoid = _sigmoid(g, one, zero)
                            result = T.simd.vmul(T.simd.vmul(g, sigmoid), u)
                            store_float(of, r * block + j * 64, result, dtype)
                T.copy(
                    out[:valid_r, :valid_c],
                    Post[row : row + valid_r, col : col + valid_c],
                )

    return main


@tilelang.jit(target="ascend", out_idx=[])
def moe_swiglu_backward_kernel(
    dtype: str,
    score_dtype: str,
    intermediate: int,
    score_stride: int,
    cores: int = 64,
    block: int = 256,
    row_tile: int = 8,
    score_tile: int = 0,
    needs_scores: bool = True,
    needs_dpre: bool = True,
    needs_weighted_post: bool = True,
):
    """Recompute requested SwiGLU intermediates and router gradients in FP32."""
    rows = T.dynamic("rows")
    score_tile = score_tile or block
    tiles = T.ceildiv(intermediate, block)
    needs_dpost = needs_dpre or needs_scores
    needs_weights = needs_dpre or needs_weighted_post

    @T.prim_func
    def main(
        Pre: T.Tensor((rows, 2 * intermediate), dtype),
        DPost: T.Tensor((rows, intermediate) if needs_dpost else (rows,), "float32" if needs_dpost else score_dtype),
        Scores: T.Tensor((rows,), score_dtype),
        DPre: T.Tensor((rows, 2 * intermediate), dtype),
        WeightedPost: T.Tensor((rows, intermediate if needs_weighted_post else 2 * intermediate), dtype),
        DScoreParts: T.Tensor(
            (rows, tiles * score_stride) if needs_scores else (rows,), "float32" if needs_scores else score_dtype
        ),
    ):
        with T.Kernel(cores) as bx:
            gate = T.alloc_shared((row_tile, block), dtype)
            up = T.alloc_shared((row_tile, block), dtype)
            grad = T.alloc_shared((row_tile, block), "float32")
            dgate = T.alloc_shared((row_tile, block), dtype)
            dup = T.alloc_shared((row_tile, block), dtype)
            weighted = T.alloc_shared((row_tile, block), dtype)
            score = T.alloc_shared((row_tile,), score_dtype)
            total = T.alloc_shared((row_tile, score_stride), "float32")
            gate_flat = T.view(gate, (row_tile * block,))
            up_flat = T.view(up, (row_tile * block,))
            grad_flat = T.view(grad, (row_tile * block,))
            dgate_flat = T.view(dgate, (row_tile * block,))
            dup_flat = T.view(dup, (row_tile * block,))
            weighted_flat = T.view(weighted, (row_tile * block,))
            total_flat = T.view(total, (row_tile * score_stride,))
            T.annotate_buffer_versions(
                {
                    gate: 2,
                    up: 2,
                    grad: 2 if needs_dpost else 1,
                    dgate: 2 if needs_dpre else 1,
                    dup: 2 if needs_dpre else 1,
                    weighted: 2 if needs_weighted_post else 1,
                    score: 2 if needs_weights else 1,
                    total: 2 if needs_scores else 1,
                }
            )
            for step in T.Pipelined(T.ceildiv(T.ceildiv(rows, row_tile) * tiles - bx, cores), num_stages=2):
                tile = step * cores + bx
                row = tile // tiles * row_tile
                part = tile % tiles
                col = part * block
                valid_r = T.min(row_tile, rows - row)
                valid_c = T.min(block, intermediate - col)
                T.copy(
                    Pre[row : row + valid_r, col : col + valid_c],
                    gate[:valid_r, :valid_c],
                )
                T.copy(
                    Pre[
                        row : row + valid_r,
                        intermediate + col : intermediate + col + valid_c,
                    ],
                    up[:valid_r, :valid_c],
                )
                if needs_dpost:
                    T.copy(
                        DPost[row : row + valid_r, col : col + valid_c],
                        grad[:valid_r, :valid_c],
                    )
                if needs_weights:
                    T.copy(Scores[row : row + valid_r], score[:valid_r])
                with T.SimdVF():
                    zero = T.simd.vdup(0.0, "float32")
                    one = T.simd.vdup(1.0, "float32")
                    for r in T.serial(valid_r):
                        if needs_weights:
                            weight = _broadcast_route_score(score, r, score_dtype)
                        for group in T.serial(T.ceildiv(valid_c, score_tile)):
                            group_valid = T.min(score_tile, valid_c - group * score_tile)
                            if needs_scores:
                                acc = T.simd.alloc_var("float32")
                                acc = zero
                            for j in T.serial(T.ceildiv(group_valid, 64)):
                                offset = r * block + group * score_tile + j * 64
                                g = load_float(gate_flat, offset, dtype)
                                u = load_float(up_flat, offset, dtype)
                                if needs_dpost:
                                    dy = T.simd.vld(grad_flat[offset])
                                sig = _sigmoid(g, one, zero)
                                silu = T.simd.vmul(g, sig)
                                if needs_scores or needs_weighted_post:
                                    act = T.simd.vmul(silu, u)
                                if needs_dpre:
                                    weighted_grad = T.simd.vmul(dy, weight)
                                    derivative = T.simd.vadds(T.simd.vmul(g, T.simd.vsub(one, sig)), 1.0)
                                    dg = T.simd.vmul(
                                        T.simd.vmul(T.simd.vmul(weighted_grad, u), sig),
                                        derivative,
                                    )
                                    du = T.simd.vmul(weighted_grad, silu)
                                if needs_weighted_post:
                                    wa = T.simd.vmul(act, weight)
                                if needs_dpre:
                                    store_float(dgate_flat, offset, dg, dtype)
                                    store_float(dup_flat, offset, du, dtype)
                                if needs_weighted_post:
                                    store_float(weighted_flat, offset, wa, dtype)
                                if needs_scores:
                                    # Clear padded lanes before the router-gradient reduction.
                                    mask = T.simd.update_mask(T.min(64, group_valid - j * 64))
                                    acc = T.simd.vadd(acc, T.simd.vmul(dy, act, mask=mask))
                            if needs_scores:
                                reduced = T.simd.vcadd(acc)
                                T.simd.vsts(total_flat[r * score_stride + group], reduced, dist="ONEPT_B32")
                if needs_dpre:
                    T.copy(
                        dgate[:valid_r, :valid_c],
                        DPre[row : row + valid_r, col : col + valid_c],
                    )
                    T.copy(
                        dup[:valid_r, :valid_c],
                        DPre[
                            row : row + valid_r,
                            intermediate + col : intermediate + col + valid_c,
                        ],
                    )
                if needs_weighted_post:
                    T.copy(
                        weighted[:valid_r, :valid_c],
                        WeightedPost[row : row + valid_r, col : col + valid_c],
                    )
                if needs_scores:
                    T.copy(
                        total[:valid_r, : T.ceildiv(valid_c, score_tile)],
                        DScoreParts[
                            row : row + valid_r,
                            part * score_stride : part * score_stride + T.ceildiv(valid_c, score_tile),
                        ],
                    )

    return main


@tilelang.jit(target="ascend", out_idx=[])
def router_score_grad_kernel(dtype: str, score_dtype: str, parts: int, groups: int, score_stride: int, cores: int):
    """Sum each route's partials in activation precision, then restore token order."""
    routes = T.dynamic("routes")
    lanes = 128
    stored_parts = T.ceildiv(parts, groups) * score_stride

    @T.prim_func
    def main(
        Partials: T.Tensor((routes, stored_parts), "float32"),
        Reverse: T.Tensor((routes,), "int32"),
        DScores: T.Tensor((routes,), score_dtype),
    ):
        with T.Kernel(cores) as bx:
            for step in T.serial(T.ceildiv(T.ceildiv(routes, lanes) - bx, cores)):
                with T.SimtVF(threads=lanes):
                    for lane in T.Parallel(lanes):
                        index = (step * cores + bx) * lanes + lane
                        if index < routes:
                            row = Reverse[index]
                            acc = T.alloc_var("float32")
                            acc = 0.0
                            for part in T.serial(parts):
                                offset = part // groups * score_stride + part % groups
                                term = T.cast(T.cast(Partials[row, offset], dtype), "float32")
                                acc = T.cast(T.cast(acc + term, dtype), "float32")
                            DScores[index] = T.cast(acc, score_dtype)

    return main


# Token aggregation


@tilelang.jit(target="ascend", out_idx=[])
def token_gather_kernel(
    dtype: str,
    score_dtype: str,
    hidden: int,
    top_k: int,
    weighted: bool,
    cores: int = 64,
    block: int = 2048,
):
    tokens = T.dynamic("tokens")
    rows = tokens * top_k
    n_cols = T.ceildiv(hidden, block)
    route_tile = min(8, top_k)

    @T.prim_func
    def main(
        Src: T.Tensor((rows, hidden), dtype),
        Scores: T.Tensor((rows,), score_dtype),
        Reverse: T.Tensor((rows,), "int32"),
        Out: T.Tensor((tokens, hidden), dtype),
    ):
        with T.Kernel(cores) as bx:
            src = T.alloc_shared((route_tile, block), dtype)
            sf = T.view(src, (route_tile * block,))
            scores = T.alloc_shared((64,), score_dtype)
            partial = T.alloc_shared((block,), "float32")
            out = T.alloc_shared((block,), dtype)
            for step in T.serial(T.ceildiv(tokens * n_cols - bx, cores)):
                tile = step * cores + bx
                token = tile // n_cols
                col = tile % n_cols * block
                valid = T.min(block, hidden - col)
                for chunk in T.serial(T.ceildiv(top_k, route_tile)):
                    start = chunk * route_tile
                    valid_k = T.min(route_tile, top_k - start)
                    if weighted:
                        T.copy(
                            Scores[token * top_k + start : token * top_k + start + valid_k],
                            scores[:valid_k],
                        )
                    for k in T.serial(valid_k):
                        row = Reverse[token * top_k + start + k]
                        T.copy(Src[row, col : col + valid], src[k, :valid])
                    with T.SimdVF():
                        for j in T.serial(T.ceildiv(valid, 64)):
                            acc = T.simd.alloc_var("float32")
                            if chunk == 0:
                                acc = T.simd.vdup(0.0, "float32")
                            else:
                                acc = T.simd.vld(partial[j * 64])
                            for k in T.serial(valid_k):
                                value = load_float(sf, k * block + j * 64, dtype)
                                if weighted:
                                    score = _broadcast_route_score(scores, k, score_dtype)
                                    acc = T.simd.vadd(acc, T.simd.vmul(value, score))
                                else:
                                    acc = T.simd.vadd(acc, value)
                            if chunk + 1 == T.ceildiv(top_k, route_tile):
                                store_float(out, j * 64, acc, dtype)
                            else:
                                T.simd.vsts(partial[j * 64], acc)
                T.copy(out[:valid], Out[token, col : col + valid])

    return main


@tilelang.jit(target="ascend", out_idx=[])
def pipelined_token_gather_kernel(
    dtype: str, score_dtype: str, hidden: int, top_k: int, weighted: bool, cores: int, block: int
):
    """Overlap copies of routed rows with FP32 accumulation."""
    stages = TOKEN_GATHER_PIPELINE_STAGES
    lanes = TOKEN_GATHER_VECTOR_WIDTH
    score_buffer = T.ceildiv(top_k, lanes) * lanes
    # Keep the unrolled reduction and the array of live weight registers bounded.
    unroll_routes = top_k <= 32
    unroll_factor = None if unroll_routes else 4
    tokens = T.dynamic("tokens")
    n_cols = T.ceildiv(hidden, block)

    @T.prim_func
    def main(
        Src: T.Tensor((tokens * top_k, hidden), dtype),
        Scores: T.Tensor((tokens * top_k,), score_dtype),
        Reverse: T.Tensor((tokens * top_k,), "int32"),
        Out: T.Tensor((tokens, hidden), dtype),
    ):
        with T.Kernel(cores) as bx:
            src = T.alloc_shared((top_k, block), dtype)
            sf = T.view(src, (top_k * block,))
            scores = T.alloc_shared((score_buffer,), score_dtype)
            out = T.alloc_shared((block,), dtype)
            T.annotate_buffer_versions({src: stages, scores: stages, out: stages})
            for step in T.Pipelined(T.ceildiv(tokens * n_cols - bx, cores), num_stages=stages):
                tile = step * cores + bx
                token, col = tile // n_cols, tile % n_cols * block
                valid = T.min(block, hidden - col)
                if weighted:
                    T.copy(Scores[token * top_k : (token + 1) * top_k], scores[:top_k])
                for k in T.unroll(top_k, unroll_factor=unroll_factor):
                    row = Reverse[token * top_k + k]
                    T.copy(Src[row, col : col + valid], src[k, :valid])
                with T.SimdVF():
                    if weighted and unroll_routes:
                        scale = T.simd.alloc_local((top_k,), "float32")
                        for k in T.unroll(top_k, explicit=True):
                            scale[k] = _broadcast_route_score(scores, k, score_dtype)
                    for j in T.serial(T.ceildiv(valid, lanes)):
                        acc = T.simd.alloc_var("float32")
                        acc = T.simd.vdup(0.0, "float32")
                        for k in T.unroll(top_k, explicit=unroll_routes, unroll_factor=unroll_factor):
                            value = load_float(sf, k * block + j * lanes, dtype)
                            if weighted:
                                if unroll_routes:
                                    score = scale[k]
                                else:
                                    score = _broadcast_route_score(scores, k, score_dtype)
                                acc = T.simd.vadd(acc, T.simd.vmul(value, score))
                            else:
                                acc = T.simd.vadd(acc, value)
                        store_float(out, j * lanes, acc, dtype)
                T.copy(out[:valid], Out[token, col : col + valid])

    return main
