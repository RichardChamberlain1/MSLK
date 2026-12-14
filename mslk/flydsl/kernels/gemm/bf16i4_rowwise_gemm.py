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

import flydsl.expr as fx
from flydsl.expr import arith, range_constexpr
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T, Vector
from mslk.flydsl import buffer_ops, vector_ops as vector
from mslk.flydsl.kernels.common.kernels_common import default_f8_type
from mslk.flydsl.kernels.gemm.int4_dequant_common import (
    int4_nibble_to_f32_over_16,
    K_PER_WINDOW,
    RawGroupParams,
)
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
                row_local[i] * row_stride_dwords + window_first_dword + source_col_i32[i]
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
