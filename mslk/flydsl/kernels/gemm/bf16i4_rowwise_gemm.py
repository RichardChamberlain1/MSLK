# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BF16 x INT4 GEMM on plain weights, with groupwise scale and zero.

The weight is read as the producer stores it, ``[N, K / 2]`` int8 with two
INT4 per byte and the even k in the low nibble, straight from HBM into
registers, and dequantised there just before the MFMA. A goes through LDS as in
the grouped GEMM's bf16 path (fp8_grouped_gemm_common.py).

    w[n, k] = q[n, k] * scale[k // group_size, n] + zero[k // group_size, n]
    out[m, n] = sum_k X[m, k] * w[n, k]

with q the signed INT4 value.

**The k permutation.** The K loop advances one 128-k window per step. A bf16
MFMA wants lane ``n mod 16 + 16 * g`` (lane group ``g``) to hold a run of
consecutive k of column n, eight per MFMA on gfx950 and four on gfx942. One
16-byte load of a plain weight row covers 32 consecutive k, so lane group g
loads bytes ``16 * g`` to ``16 * g + 15`` of its row's 64-byte window: its
dword ``j`` holds k ``32 * g + 8 * j`` to ``32 * g + 8 * j + 7``, and feeds MFMA
step ``j``. The MFMA at step ``j`` reads A from LDS slot ``4 * j + g`` (16-byte
slots of the tile row), so the A loader fills that slot from global chunk
``4 * g + j``, the same eight k. A dot product does not depend on the order of
its terms, so every output is the same sum, accumulated in another order.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T, Vector
from flydsl.runtime.device import get_rocm_arch as get_hip_arch
from flydsl.utils.smem_allocator import SmemAllocator, SmemPtr
from mslk.flydsl import buffer_ops, vector_ops as vector
from mslk.flydsl.kernels.common.kernels_common import default_f8_type
from mslk.flydsl.kernels.gemm.fp8_grouped_gemm import CSHUFFLE_NLANE
from mslk.flydsl.kernels.gemm.fp8_grouped_gemm_common import (
    _check_lds_budget,
    compute_compile_constants,
    compute_mfma_tiling,
    init_accumulators,
    make_compute_tile,
    make_epilogue_writers,
    make_lds_loader,
    out_mlir_for,
    SCALING_NONE,
    validate_params,
)
from mslk.flydsl.kernels.gemm.int4_dequant_common import (
    int4_nibble_to_f32_over_16,
    K_PER_WINDOW,
    make_int4_dequantizer,
    make_permuted_plain_group_param_loader,
    RawGroupParams,
    SCALE_BYTES,
)
from mslk.flydsl.kernels.mma.mfma_epilogues import mfma_epilog
from mslk.flydsl.kernels.mma.mfma_preshuffle_pipeline import (
    lds_store_16b_xor16,
    tile_chunk_coord_i32,
)

BF16_BYTES = 2
# A tile row is one window of bf16: 256 bytes, sixteen 16-byte chunks, four per
# MFMA step (one per lane group) and four steps.
CHUNK_BYTES = 16
CHUNK_DWORDS = CHUNK_BYTES // 4
CHUNKS_PER_STEP = 4
STEPS_PER_WINDOW = 4
A_ROW_BYTES = K_PER_WINDOW * BF16_BYTES
A_ROW_DWORDS = A_ROW_BYTES // 4
# A plain weight row's window is 64 bytes; lane group g reads 16 of them.
B_WINDOW_BYTES = K_PER_WINDOW // 2
B_DWORDS_PER_LANE = 4
LANES_PER_GROUP = 16


def make_permuted_a_tile_loaders(
    *,
    a_rsrc,
    lds_a,
    layout_lds,
    tx,
    tile_m,
    k,
    num_a_loads,
    chunk_i32_a,
    total_threads,
):
    """Build the loaders of one A tile, with k permuted to match the plain B.

    The A tile is ``tile_m`` rows of one window. Each thread moves whole 16-byte
    chunks: chunk ``c`` of a tile row lands in LDS slot ``c`` (with the grouped
    GEMM's XOR swizzle), and the slot ``4 * step + g`` is filled from global
    chunk ``4 * g + step``. Rows are counted from ``a_rsrc``'s base, the tile's
    first row.

    Returns ``(prefetch_a_tile(window) -> parts, store_a_tile_to_lds(parts,
    lds_base), k_blocks16)``; ``k_blocks16`` is what the LDS reader swizzles with.
    """
    if chunk_i32_a != CHUNK_DWORDS:
        raise ValueError(
            f"the k permutation moves whole 16-byte chunks; a {tile_m}-row tile "
            f"over {total_threads} threads gives {chunk_i32_a * 4}-byte loads"
        )
    layout_a_tile_div4 = fx.make_layout(
        (tile_m, A_ROW_DWORDS), stride=(A_ROW_DWORDS, 1)
    )
    tx_i32_base = tx * fx.Index(CHUNK_DWORDS)
    row_stride_dwords = fx.Index(k * BF16_BYTES // 4)
    k_blocks16 = arith.index(A_ROW_BYTES // CHUNK_BYTES)
    c4_bytes = fx.Index(4)

    row_local = []
    lds_col_i32 = []
    source_col_i32 = []
    for i in range_constexpr(num_a_loads):
        row, col_i32 = tile_chunk_coord_i32(
            arith,
            tx_i32_base=tx_i32_base,
            i=i,
            total_threads=total_threads,
            layout_tile_div4=layout_a_tile_div4,
            chunk_i32=CHUNK_DWORDS,
        )
        lds_slot = col_i32 // fx.Index(CHUNK_DWORDS)
        step = lds_slot // fx.Index(CHUNKS_PER_STEP)
        lane_group = lds_slot % fx.Index(CHUNKS_PER_STEP)
        source_chunk = lane_group * fx.Index(CHUNKS_PER_STEP) + step
        row_local.append(row)
        lds_col_i32.append(col_i32)
        source_col_i32.append(source_chunk * fx.Index(CHUNK_DWORDS))

    def prefetch_a_tile(window):
        window_first_dword = fx.Index(window) * fx.Index(A_ROW_DWORDS)
        parts = []
        for i in range_constexpr(num_a_loads):
            dword_index = (
                row_local[i] * row_stride_dwords
                + window_first_dword
                + source_col_i32[i]
            )
            loaded = buffer_ops.buffer_load(
                a_rsrc, dword_index, vec_width=CHUNK_DWORDS, dtype=T.i32
            )
            parts.append(Vector(loaded).bitcast(fx.Int32))
        return parts

    def store_a_tile_to_lds(parts, lds_base):
        for i in range_constexpr(num_a_loads):
            lds_store_16b_xor16(
                arith,
                vector,
                lds_memref=lds_a,
                vec16_ty=T.vec(16, default_f8_type()),
                layout_lds=layout_lds,
                row_local=row_local[i],
                col_local_i32=lds_col_i32[i],
                tx_c4=c4_bytes,
                k_blocks16=k_blocks16,
                lds_base=lds_base,
                vec_part_i32x4=parts[i],
                # The LDS arena is byte-typed and layout_lds is in bytes.
                elem_bytes=1,
            )

    return prefetch_a_tile, store_a_tile_to_lds, k_blocks16


def make_plain_b_window_loader(
    *, b_rsrc, k, n_tile_base, lane_mod_16, lane_div_16, num_acc_n
):
    """Build the loader of one window of plain INT4 weights.

    Returns ``load_b_window(window) -> [i32x4 per 16-column block]``: lane group
    g's 16 bytes ``16 * g`` to ``16 * g + 15`` of its row's window, one
    ``buffer_load_dwordx4``. Rows are counted from ``b_rsrc``'s base, the
    block's first weight row; rows past N lie past its range and load zero.
    """
    row_bytes = fx.Index(k // 2)
    lane_group_bytes = fx.Index(lane_div_16) * fx.Index(CHUNK_BYTES)
    first_row = n_tile_base + fx.Index(lane_mod_16)

    def load_b_window(window):
        window_bytes = fx.Index(window) * fx.Index(B_WINDOW_BYTES)
        raw_dwords = []
        for ni in range_constexpr(num_acc_n):
            row = first_row + fx.Index(ni * LANES_PER_GROUP)
            lane_bytes = row * row_bytes + window_bytes + lane_group_bytes
            loaded = buffer_ops.buffer_load(
                b_rsrc,
                lane_bytes // fx.Index(4),
                vec_width=B_DWORDS_PER_LANE,
                dtype=T.i32,
            )
            raw_dwords.append(Vector(loaded))
        return raw_dwords

    return load_b_window


def stored_order_q_over_16(dword):
    """A plain dword's eight q / 16 in k order: byte t holds k 2t in its low
    nibble and k 2t + 1 in its high nibble."""
    high_nibbles = dword >> fx.Int32(4)
    return [
        int4_nibble_to_f32_over_16(source, byte)
        for byte in range_constexpr(4)
        for source in (dword, high_nibbles)
    ]


def make_plain_b_tile_dequantizer(*, dequantize, num_acc_n):
    """Build the assembler of one window's B operand.

    Returns ``dequantize_b_tile(raw_window, params) -> [(packs0, packs1)]``,
    one entry per MFMA step, the form ``compute_tile`` takes. Step ``j`` uses
    dword ``j`` of every block; ``params[ni]`` is the one group a lane needs
    for the whole window (``make_permuted_plain_group_param_loader``).
    """

    def dequantize_b_tile(raw_window, params):
        b_tile = []
        for step in range_constexpr(STEPS_PER_WINDOW):
            packs = dequantize(
                [
                    stored_order_q_over_16(ArithValue(Vector(raw_window[ni])[step]))
                    for ni in range_constexpr(num_acc_n)
                ],
                [params[ni].scale_x16 for ni in range_constexpr(num_acc_n)],
                [params[ni].zero for ni in range_constexpr(num_acc_n)],
            )
            b_tile.append(([b0 for b0, _ in packs], [b1 for _, b1 in packs]))
        return b_tile

    return dequantize_b_tile


def flatten_window_state(b_raw, params_raw):
    """List a window's B registers and raw scales and zeros as loop state."""
    values = list(b_raw)
    for raw in params_raw:
        values.extend(raw)
    return values


def unflatten_window_state(values, num_acc_n):
    """Inverse of ``flatten_window_state``."""
    b_raw = [Vector(v) for v in values[:num_acc_n]]
    fields = len(RawGroupParams._fields)
    rest = values[num_acc_n:]
    params_raw = [
        RawGroupParams(*[ArithValue(v) for v in rest[ni * fields : (ni + 1) * fields]])
        for ni in range_constexpr(num_acc_n)
    ]
    return b_raw, params_raw


def lds_bytes(tile_m: int, tile_n: int) -> int:
    """LDS one block uses: B never touches LDS, the K loop uses one A window
    buffer, and the bf16 epilogue tile aliases the same arena afterwards."""
    return max(tile_m * A_ROW_BYTES, tile_m * tile_n * BF16_BYTES)


@functools.lru_cache(maxsize=1024)
def compile_bf16i4_rowwise_gemm(
    *,
    n: int,
    k: int,
    group_size: int,
    scale_dtype: str,
    tile_m: int = 16,
    tile_n: int = 64,
    waves_m: int = 1,
    waves_n: int = 4,
    waves_per_eu: int | None = None,
):
    """Compile the plain-weight BF16 x INT4 GEMM and return the JIT launcher.

    Args:
        n, k: output columns and reduction length; K is a multiple of 128 (one
            window per K step) and N a multiple of 8 (16-byte output stores).
        group_size: K extent of one scale and zero, a multiple of 64 dividing K.
        scale_dtype: "f32" or "bf16", the dtype of scale and zero.
        tile_m, tile_n: output tile, whole 16 x 16 MFMA tiles per wave.
        waves_m, waves_n: the wave grid over the output tile.
        waves_per_eu: minimum waves per EU asked of the register allocator.

    The launcher takes ``(out, x, w, scale, zero, m, batch, stream)``: ``x`` is
    ``[batch * M, K]`` bf16, ``w`` ``[batch * N, K / 2]`` int8, ``scale`` and
    ``zero`` ``[batch * K / group_size, N]``, ``out`` ``[batch * M, N]`` bf16.
    M and the batch count are runtime; the batch is the grid's z axis.
    """
    if scale_dtype not in SCALE_BYTES:
        raise ValueError(
            f"scale_dtype must be one of {tuple(SCALE_BYTES)}, got {scale_dtype!r}"
        )
    if k % K_PER_WINDOW != 0 or k == 0:
        raise ValueError(f"k ({k}) must be a positive multiple of {K_PER_WINDOW}")
    if group_size % (K_PER_WINDOW // 2) != 0 or k % group_size != 0:
        raise ValueError(
            f"group_size ({group_size}) must be a multiple of 64 dividing k ({k})"
        )
    if waves_m < 1 or waves_n < 1:
        raise ValueError(f"wave grid must be positive, got {waves_m}x{waves_n}")
    if tile_m % (waves_m * 16) or tile_n % (waves_n * 16):
        raise ValueError(
            f"tile {tile_m}x{tile_n} does not divide into a {waves_m}x{waves_n} "
            "wave grid of whole 16x16 MFMA tiles"
        )
    num_waves = waves_m * waves_n
    num_windows = k // K_PER_WINDOW
    n_padding = n % tile_n != 0

    gpu_arch = get_hip_arch()
    is_gfx950 = str(gpu_arch).startswith("gfx95")

    validate_params(
        n=n,
        k=k,
        tile_n=tile_n,
        tile_k=K_PER_WINDOW,
        scale_block_k=K_PER_WINDOW,
        scale_block_n=tile_n,
        out_dtype="bf16",
        scaling=SCALING_NONE,
        in_dtype="bf16",
        n_padding=n_padding,
    )
    _c = compute_compile_constants(
        n=n,
        k=k,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=K_PER_WINDOW,
        scale_block_k=K_PER_WINDOW,
        scale_block_n=tile_n,
        k_padding=False,
        in_dtype="bf16",
        scaling=SCALING_NONE,
        num_waves=num_waves,
    )
    total_threads = _c.total_threads

    # Checked before tracing: an overflow during tracing kills the process.
    _check_lds_budget(
        variant="bf16i4_rowwise",
        total=lds_bytes(tile_m, tile_n),
        detail=f"A {tile_m * A_ROW_BYTES}, epilogue {tile_m * tile_n * BF16_BYTES}",
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=K_PER_WINDOW,
        arch=gpu_arch,
    )
    allocator = SmemAllocator(
        None, arch=gpu_arch, global_sym_name="smem_bf16i4_rowwise_gemm"
    )
    lds_alloc_offset = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_alloc_offset + lds_bytes(tile_m, tile_n)
    out_mlir = out_mlir_for("bf16")

    x_row_bytes = k * BF16_BYTES
    w_row_bytes = k // 2
    out_row_bytes = n * BF16_BYTES
    batch_scale_bytes = (k // group_size) * n * SCALE_BYTES[scale_dtype]

    _wpe = f"_wpe{int(waves_per_eu)}" if waves_per_eu else ""
    module_name = (
        f"bf16i4_rowwise_{scale_dtype}_n{n}_k{k}_gs{group_size}"
        f"_t{tile_m}x{tile_n}x{K_PER_WINDOW}_w{waves_m}x{waves_n}{_wpe}"
    )
    _kernel_attrs = (
        {"known_block_size": [total_threads, 1, 1]} if total_threads > 256 else {}
    )

    @flyc.kernel(name=module_name, **_kernel_attrs)
    def bf16i4_rowwise_gemm_kernel(
        arg_d: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale: fx.Tensor,
        arg_zero: fx.Tensor,
        i32_m: fx.Int32,
    ):
        m_in = fx.Index(i32_m)
        n_in = fx.Index(n)

        tx = gpu.thread_id("x")
        n_tile_index = gpu.block_id("x")
        m_tile_index = gpu.block_id("y")
        batch = gpu.block_id("z")
        n_tile_start = n_tile_index * fx.Index(tile_n)
        m_tile_start = m_tile_index * fx.Index(tile_m)

        layout_wave_lane = fx.make_layout((num_waves, 64), stride=(64, 1))
        coord_wave_lane = fx.idx2crd(fx.Int32(tx), layout_wave_lane)
        wave_id = fx.get(coord_wave_lane, 0)
        lane_id = fx.get(coord_wave_lane, 1)
        if const_expr(waves_m > 1):
            m_wave_base = (wave_id // fx.Index(waves_n)) * fx.Index(tile_m // waves_m)
        else:
            m_wave_base = None
        layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))
        coord_lane16 = fx.idx2crd(fx.Int32(lane_id), layout_lane16)
        lane_div_16 = fx.get(coord_lane16, 0)
        lane_mod_16 = fx.get(coord_lane16, 1)

        base_ptr = allocator.get_base()
        lds_x = SmemPtr(
            base_ptr, lds_alloc_offset, default_f8_type(), shape=(tile_m * A_ROW_BYTES,)
        ).get()
        layout_lds = fx.make_layout((tile_m, A_ROW_BYTES), stride=(A_ROW_BYTES, 1))
        lds_base = fx.Index(0)
        lds_out = SmemPtr(
            base_ptr, lds_alloc_offset, out_mlir(), shape=(tile_m * tile_n,)
        ).get()

        def clamp(left, cap):
            return fx.Index(arith.select(left < fx.Index(cap), left, fx.Index(cap)))

        # Each descriptor is based at this block's own first row, so a 32-bit
        # offset only ever spans one tile; the bases are index (64-bit) values,
        # which is what lets X and W pass 2^31 bytes. A masked or out-of-range
        # load past the rows the tile owns reads zero.
        rows_x = clamp(m_in - m_tile_start, tile_m)
        rows_w = clamp(n_in - n_tile_start, tile_n)
        row_x0 = batch * m_in + m_tile_start
        row_w0 = batch * n_in + n_tile_start
        rows_x_i32 = arith.index_cast(T.i32, rows_x)

        def tile_resource(arg, row_bytes, rows, first_row):
            return buffer_ops.create_buffer_resource(
                arg,
                max_size=False,
                num_records_bytes=rows * fx.Index(row_bytes),
                base_byte_offset=first_row * fx.Index(row_bytes),
            )

        x_rsrc = tile_resource(arg_x, x_row_bytes, rows_x, row_x0)
        w_rsrc = tile_resource(arg_w, w_row_bytes, rows_w, row_w0)
        # Whole rows: the epilogue adds the absolute column and masks past N.
        d_rsrc = tile_resource(arg_d, out_row_bytes, rows_x, row_x0)
        # A tile's column slice of scale spans every group row, so scale and
        # zero are based per batch entry; the host keeps one entry below 2^31.
        scale_rsrc = tile_resource(arg_scale, batch_scale_bytes, fx.Index(1), batch)
        zero_rsrc = tile_resource(arg_zero, batch_scale_bytes, fx.Index(1), batch)

        _t = compute_mfma_tiling(
            tile_m=tile_m, tile_n=tile_n, waves_m=waves_m, waves_n=waves_n
        )
        num_acc_n = _t.num_acc_n
        acc_init, accs = init_accumulators(_t.num_accs)
        n_tile_base = (wave_id % fx.Index(waves_n)) * fx.Index(_t.n_per_wave)

        prefetch_x_tile, store_x_tile_to_lds, k_blocks16 = make_permuted_a_tile_loaders(
            a_rsrc=x_rsrc,
            lds_a=lds_x,
            layout_lds=layout_lds,
            tx=tx,
            tile_m=tile_m,
            k=k,
            num_a_loads=_c.num_a_loads,
            chunk_i32_a=_c.chunk_i32_a,
            total_threads=total_threads,
        )
        compute_tile = make_compute_tile(
            m_wave_base=m_wave_base,
            _use_hw_scale=False,
            _is_gfx950=is_gfx950,
            lds_load_packs_k64=make_lds_loader(
                lds_a=lds_x, layout_lds=layout_lds, k_blocks16=k_blocks16
            ),
            sa_rsrc=None,
            sb_rsrc=None,
            group_idx=batch,
            scale_n=0,
            scale_k=0,
            c_scale_k=None,
            n_block_for_scale=None,
            bx_m=fx.Index(0),
            lane_mod_16=lane_mod_16,
            lane_div_16=lane_div_16,
            m_in=m_in,
            sb_per_tile=_c.sb_per_tile,
            m_repeat=_t.m_repeat,
            num_acc_n=num_acc_n,
            ku_per_sb=_c.ku_per_sb,
            col_offset_base_bytes=lane_div_16 * fx.Index(16),
            mfma_res_ty=T.f32x4,
            acc_init=acc_init,
            scaling=SCALING_NONE,
            in_dtype="bf16",
            prefetch_next_a_rows=True,
        )
        load_w_window = make_plain_b_window_loader(
            b_rsrc=w_rsrc,
            k=k,
            n_tile_base=n_tile_base,
            lane_mod_16=lane_mod_16,
            lane_div_16=lane_div_16,
            num_acc_n=num_acc_n,
        )
        # Scale columns are absolute: the scale descriptor spans a whole entry.
        load_params_raw, to_group_params = make_permuted_plain_group_param_loader(
            scale_rsrc=scale_rsrc,
            zero_rsrc=zero_rsrc,
            scale_dtype=scale_dtype,
            group_size=group_size,
            n_in=n_in,
            by_n=n_tile_start,
            n_tile_base=n_tile_base,
            lane_mod_16=lane_mod_16,
            lane_div_16=lane_div_16,
            num_acc_n=num_acc_n,
        )
        dequantize_w_tile = make_plain_b_tile_dequantizer(
            dequantize=make_int4_dequantizer(is_gfx950=is_gfx950),
            num_acc_n=num_acc_n,
        )

        def load_window(window):
            return load_w_window(window), load_params_raw(window)

        def window_step(accs, x_regs, w_raw, params_raw, window, *, is_last):
            # The next window's weight and scale loads go out first, so they
            # are in flight across this window's LDS round trip and MFMAs.
            # This window's scales convert only now, after loads issued a
            # window ago: vector-memory loads retire in issue order, so
            # converting one just issued would also wait for the weights.
            following = None if is_last else load_window(window + fx.Index(1))
            params = to_group_params(params_raw)
            store_x_tile_to_lds(x_regs, lds_base)
            gpu.barrier()
            if not is_last:
                x_regs = prefetch_x_tile(window + fx.Index(1))
            w_tile = dequantize_w_tile(w_raw, params)
            accs = compute_tile(accs, window, lds_base, w_tile, None)
            gpu.barrier()
            return accs, x_regs, following

        x_regs = prefetch_x_tile(fx.Index(0))
        w_raw, params_raw = load_window(fx.Index(0))

        # Every window but the last as one rolled loop, carrying the
        # accumulators, the next X tile and the next window's W and scales;
        # the last window is peeled so the loop body has no tail test.
        if const_expr(num_windows > 1):
            num_accs = len(accs)
            num_x = len(x_regs)
            for window, state in fx.range(
                0,
                num_windows - 1,
                1,
                init=list(accs)
                + list(x_regs)
                + flatten_window_state(w_raw, params_raw),
            ):
                accs_in = [Vector(v) for v in state[:num_accs]]
                x_in = [Vector(v) for v in state[num_accs : num_accs + num_x]]
                w_in, params_in = unflatten_window_state(
                    state[num_accs + num_x :], num_acc_n
                )
                accs_out, x_out, (w_out, params_out) = window_step(
                    accs_in, x_in, w_in, params_in, window, is_last=False
                )
                results = yield (
                    list(accs_out)
                    + list(x_out)
                    + flatten_window_state(w_out, params_out)
                )
            accs = [Vector(v) for v in results[:num_accs]]
            x_regs = [Vector(v) for v in results[num_accs : num_accs + num_x]]
            w_raw, params_raw = unflatten_window_state(
                results[num_accs + num_x :], num_acc_n
            )
        accs, _, _ = window_step(
            accs,
            x_regs,
            w_raw,
            params_raw,
            fx.Index(num_windows - 1),
            is_last=True,
        )

        # ===== Epilogue: the grouped GEMM's CShuffle vectorised stores =====
        e_vec = 4 if (tile_n % (CSHUFFLE_NLANE * 4)) == 0 else 2
        write_row_to_lds, store_pair = make_epilogue_writers(
            accs=accs,
            d_rsrc=d_rsrc,
            out_mlir=out_mlir,
            e_vec=e_vec,
            c_n=n_in,
            n_padding=n_padding,
        )

        def precompute_row(*, row_local, row):
            row_i32 = arith.index_cast(T.i32, row)
            row_valid = arith.cmpi(arith.CmpIPredicate.ult, row_i32, rows_x_i32)
            return (None, row_valid)

        mfma_epilog(
            use_cshuffle=True,
            m_wave_base=m_wave_base,
            arith=arith,
            vector=vector,
            gpu=gpu,
            scf=scf,
            range_constexpr=range_constexpr,
            tile_m=tile_m,
            tile_n=tile_n,
            e_vec=e_vec,
            block_size=total_threads,
            m_repeat=_t.m_repeat,
            num_acc_n=num_acc_n,
            tx=tx,
            lane_div_16=lane_div_16,
            lane_mod_16=lane_mod_16,
            bx_m=fx.Index(0),
            by_n=n_tile_start,
            n_tile_base=n_tile_base,
            lds_out=lds_out,
            frag_elem_type=out_mlir(),
            write_row_to_lds=write_row_to_lds,
            precompute_row=precompute_row,
            store_pair=store_pair,
        )

    @flyc.jit
    def launch_bf16i4_rowwise_gemm(
        arg_d: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_scale: fx.Tensor,
        arg_zero: fx.Tensor,
        i32_m: fx.Int32,
        i32_batch: fx.Int32,
        stream: fx.Stream,
    ):
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()

        gx = fx.Index((n + tile_n - 1) // tile_n)
        gy = (fx.Index(i32_m) + fx.Index(tile_m - 1)) // fx.Index(tile_m)
        gz = fx.Index(i32_batch)

        launcher = bf16i4_rowwise_gemm_kernel(
            arg_d, arg_x, arg_w, arg_scale, arg_zero, i32_m
        )
        if waves_per_eu is not None and int(waves_per_eu) >= 1:
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = ir.IntegerAttr.get(
                        T.i32, int(waves_per_eu)
                    )
        launcher.launch(grid=(gx, gy, gz), block=(total_threads, 1, 1), stream=stream)

    return launch_bf16i4_rowwise_gemm
