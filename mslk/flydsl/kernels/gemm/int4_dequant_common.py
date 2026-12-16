# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""INT4 weight arithmetic shared by the BF16 x INT4 FlyDSL kernels.

A weight is dequantised as ``q * scale + zero``, with ``q`` a signed 4-bit value
in [-8, 7] and one scale and one zero per group of ``group_size`` consecutive k
of each output column, stored ``[K / group_size, N]``.

This module holds what does not depend on where a kernel's weights sit in
memory: the conversion of one nibble, the scale arithmetic, the bf16 packing of
an MFMA operand, and the loaders of the scales and zeros. Which nibble holds
which k is each kernel's own business; a kernel extracts its nibbles in its own
k order and hands the converted values to ``make_int4_dequantizer``.

Two weight layouts select scales differently, so there are two scale loaders.
In both, a window is 128 consecutive k, and a lane of a wave serves column
``n mod 16`` of each 16-column block the wave covers:

- reordered (``preshuffle_int4_mfma``): dword j of every lane holds the eight k
  from ``32 * j + 8 * (lane // 16)``, so dwords 0-1 lie in the window's first
  64-k half and dwords 2-3 in its second; the half is chosen per dword.
- permuted plain (``[N, K / 2]`` as stored, k permuted in A and B alike): dword
  j of lane group ``g = lane // 16`` holds the eight k from ``32 * g + 8 * j``,
  so lane groups 0-1 lie in the first half and 2-3 in the second; the half is
  chosen per lane group, and each lane needs one scale per window.
"""

from collections import namedtuple

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm, math as math_dialect
from flydsl.expr import arith, range_constexpr
from flydsl.expr.arith import ArithValue
from flydsl.expr.typing import T, Vector
from mslk.flydsl import buffer_ops, vector_ops as vector

K_PER_WINDOW = 128
K_PER_HALF_WINDOW = 64
HALVES_PER_WINDOW = 2
LANES_PER_GROUP = 16
WEIGHTS_PER_DWORD = 8
BYTES_PER_DWORD = 4

SCALE_DTYPES = ("f32", "bf16")
SCALE_BYTES = {"f32": 4, "bf16": 2}

# scale_x16 is 16 * scale: v_cvt_off_f32_i4 returns q / 16, and folding the 16
# into the scale makes fma(q / 16, 16 * s, z) = q * s + z with one rounding.
GroupParams = namedtuple("GroupParams", ["scale", "zero", "scale_x16"])

# The loaded bits of a scale and a zero, as i32: a bf16 in the low 16 bits, or an
# f32 whole. A K loop carries these to the next window and converts them there,
# so the loads issued for a window are not waited for in the step that issues them.
RawGroupParams = namedtuple("RawGroupParams", ["scale_bits", "zero_bits"])

# 16 * scale overflows f32 for |scale| > (2 - 2^-23) * 2^123, about 2.13e37, and
# a zero weight would then dequantize to 0 * inf = NaN. scale_x16 is clamped to
# the largest finite f32: results are unchanged below that bound; past it, zero
# weights stay zero but other weights are wrong (q = 1, scale = 2^126 gives
# 2^124), though finite wherever q * s + z is. int4_row_quantize_zp reaches that
# bound only for a group whose weights span more than 3.2e38, nearly the largest
# bf16, so the dequant keeps one FMA per weight rather than an overflow-safe
# form with a second multiply. A NaN scale stays NaN.
F32_MAX = 3.4028234663852886e38


def clamped_scale_x16(scale):
    scale_x16 = scale * fx.Float32(16.0)
    below_max = arith.minimumf(
        arith.unwrap(scale_x16), arith.unwrap(fx.Float32(F32_MAX))
    )
    return type(scale_x16)(
        arith.maximumf(below_max, arith.unwrap(fx.Float32(-F32_MAX)))
    )


def int4_nibble_to_f32_over_16(source, byte):
    """Convert the low nibble of byte ``byte`` of the i32 ``source`` to q / 16.

    v_cvt_off_f32_i4 reads bits 3:0 of its operand. The shifts below are the
    forms LLVM folds into an SDWA byte or word select instead of a separate
    shift. For a high nibble, pass ``source >> 4``.
    """
    if byte == 0:
        shifted = source
    elif byte == 1:
        shifted = (source >> fx.Int32(8)) & fx.Int32(0xFF)
    else:
        shifted = source >> fx.Int32(8 * byte)
    return llvm.call_intrinsic(
        T.f32, "llvm.amdgcn.cvt.off.f32.i4", [arith._to_raw(shifted)], [], []
    )


def make_int4_dequantizer(*, is_gfx950):
    """Build the dequant of eight weights of consecutive k per 16-column block.

    Returns ``dequantize(q_over_16_per_block, scales_x16, zeros) -> [(b0, b1), ...]``,
    one entry per 16-column block. ``q_over_16_per_block[ni]`` holds the eight
    q / 16 of one lane's dword in k order, as ``int4_nibble_to_f32_over_16``
    gives them. ``b0`` and ``b1`` are i64s of four bf16 each, k to k + 3 and
    k + 4 to k + 7: one gfx942 MFMA operand each, or one gfx950 operand together.

    Each weight is ``fma(q / 16, 16 * s, z)``, one f32 rounding of ``q * s + z``.
    The round to bf16 is to nearest on gfx950, with v_cvt_pk_bf16_f32, as the
    Triton kernel rounds. gfx942 has no such instruction and keeps the upper 16
    bits, which rounds towards zero by up to one bf16 ULP; rounding to nearest
    with integer operations measured 1.3x to 2x slower there. A NaN whose
    payload lies only in the low 16 bits becomes inf; weights are NaN only when
    the scale or zero is.

    Both conversions are emitted as LLVM operations, not through FlyDSL's
    inline-asm wrappers for the same instructions. LLVM does not look inside
    inline asm, so it cannot insert the wait states CDNA requires between an
    MFMA reading a VGPR as SrcC and a VALU write to it (CDNA4 ISA 7.6; LLVM pads
    this MFMA's SrcC reads to 3 wait states). With the dequant interleaved with
    the MFMAs, the inline forms overwrote a live accumulator.

    WORKAROUND (gfx950 hardware bug in v_pk_{add,mul,fma}_f32 with invalid
    op_sel, fixed in LLVM by https://github.com/llvm/llvm-project/pull/233970):
    remove once FlyDSL's bundled LLVM includes that fix.

    The FMAs are written as two-wide vector FMAs that pair column block ni
    with ni + 1, so that the multiplier is a genuine pair (16 * s of each
    block) rather than one scalar shared by both halves. Written as scalars,
    LLVM pairs them itself into v_pk_fma_f32 and can address a shared scalar
    held in an odd VGPR as the high half of a pair, with op_sel selecting that
    high half for the low result. On gfx950, a packed FP32 op of that form
    issued while an MFMA executes and followed by another MFMA within 2 wait
    states reads that operand as 0 on lanes 48-63, in about half the runs; the
    LLVM bundled with FlyDSL 0.4.0 predates the fix. A block with no partner
    (an odd number of blocks per wave) still pairs consecutive weights over one
    shared multiplier, which leaves that form possible.
    """
    c16 = fx.Int32(16)
    upper_half_mask = fx.Int32(0xFFFF0000)

    def pack_two_bf16(low, high):
        if is_gfx950:
            pair = Vector.from_elements([low, high], fx.Float32)
            as_bf16x2 = arith.trunc_f(T.vec(2, T.bf16), pair)
            return vector.extract(
                vector.bitcast(T.vec(1, T.i32), as_bf16x2),
                static_position=[0],
                dynamic_position=[],
            )
        low_bits = ArithValue(arith.bitcast(T.i32, arith._to_raw(low)))
        high_bits = ArithValue(arith.bitcast(T.i32, arith._to_raw(high)))
        return (low_bits >> c16) | (high_bits & upper_half_mask)

    def pack_four_bf16(weights):
        low_pair = pack_two_bf16(weights[0], weights[1])
        high_pair = pack_two_bf16(weights[2], weights[3])
        as_i32x2 = vector.from_elements(T.vec(2, T.i32), [low_pair, high_pair])
        as_i64x1 = vector.bitcast(T.vec(1, T.i64), as_i32x2)
        return fx.Int64(
            vector.extract(as_i64x1, static_position=[0], dynamic_position=[])
        )

    def fma_pair(multiplicands, multipliers, addends):
        """Two FMAs as one two-wide vector FMA; returns the two results."""
        result = Vector(
            math_dialect.fma(
                Vector.from_elements(multiplicands, fx.Float32),
                Vector.from_elements(multipliers, fx.Float32),
                Vector.from_elements(addends, fx.Float32),
            )
        )
        return result[0], result[1]

    def dequantize(q_over_16_per_block, scales_x16, zeros):
        num_blocks = len(q_over_16_per_block)
        weights = [[None] * WEIGHTS_PER_DWORD for _ in range(num_blocks)]
        paired_blocks = num_blocks - num_blocks % 2
        for first in range_constexpr(0, paired_blocks, 2):
            second = first + 1
            for k in range_constexpr(WEIGHTS_PER_DWORD):
                weights[first][k], weights[second][k] = fma_pair(
                    [q_over_16_per_block[first][k], q_over_16_per_block[second][k]],
                    [scales_x16[first], scales_x16[second]],
                    [zeros[first], zeros[second]],
                )
        if num_blocks % 2:
            last = num_blocks - 1
            for k in range_constexpr(0, WEIGHTS_PER_DWORD, 2):
                weights[last][k], weights[last][k + 1] = fma_pair(
                    [q_over_16_per_block[last][k], q_over_16_per_block[last][k + 1]],
                    [scales_x16[last], scales_x16[last]],
                    [zeros[last], zeros[last]],
                )
        return [(pack_four_bf16(w[0:4]), pack_four_bf16(w[4:8])) for w in weights]

    return dequantize


def _group_param_core(*, scale_rsrc, zero_rsrc, scale_dtype, group_size):
    """Load-and-convert pieces both scale selections share.

    Returns ``(load_raw, to_group_params)``: ``load_raw(element_index)`` issues
    the scale and zero loads of one element and returns ``RawGroupParams``;
    ``to_group_params(raw)`` converts one to ``GroupParams`` of f32, which is
    where the loads are waited for.
    """
    if scale_dtype not in SCALE_DTYPES:
        raise ValueError(
            f"scale_dtype must be one of {SCALE_DTYPES}, got {scale_dtype!r}"
        )
    if group_size % K_PER_HALF_WINDOW != 0:
        raise ValueError(f"group_size ({group_size}) must be a multiple of 64")

    def load_as_i32_bits(rsrc, element_index):
        if scale_dtype == "f32":
            return buffer_ops.buffer_load(rsrc, element_index, vec_width=1, dtype=T.i32)
        # buffer_load_ushort zero-fills the upper 16 bits, so the extension is free.
        bf16_bits = buffer_ops.buffer_load(
            rsrc, element_index, vec_width=1, dtype=T.i16
        )
        return ArithValue(bf16_bits).extui(T.i32)

    def bits_to_f32(bits):
        if scale_dtype == "f32":
            return ArithValue(arith.bitcast(T.f32, bits))
        # A bf16 is the upper half of the f32 with the same value.
        f32_bits = ArithValue(bits) << fx.Int32(16)
        return ArithValue(arith.bitcast(T.f32, f32_bits))

    def load_raw(element_index):
        return RawGroupParams(
            scale_bits=load_as_i32_bits(scale_rsrc, element_index),
            zero_bits=load_as_i32_bits(zero_rsrc, element_index),
        )

    def to_group_params(raw):
        scale = bits_to_f32(raw.scale_bits)
        return GroupParams(
            scale=scale,
            zero=bits_to_f32(raw.zero_bits),
            scale_x16=clamped_scale_x16(scale),
        )

    return load_raw, to_group_params


def make_reordered_group_param_loader(
    *,
    scale_rsrc,
    zero_rsrc,
    scale_dtype,
    group_size,
    n_in,
    by_n,
    n_tile_base,
    lane_mod_16,
    num_acc_n,
):
    """Build the scale and zero loader for the reordered weight layout.

    Each 64-k half of a window lies inside one group (``group_size`` is a
    multiple of 64): dwords 0 and 1 of every lane share the first half's group,
    dwords 2 and 3 the second's, so the consumer picks ``half = dword // 2``.

    Returns ``(load_group_params_raw, to_group_params)``, split so that loading
    and converting can sit in different iterations of the K loop:

    - ``load_group_params_raw(window, *, half_window=False)`` issues the loads
      and gives, per 16-column block, a list indexed by window half of
      ``RawGroupParams``. Nothing reads the loaded registers.
    - ``to_group_params(raw_params, *, half_window=False)`` turns that into the
      same structure of ``GroupParams`` holding f32 values.

    When ``group_size`` is a multiple of 128 both halves are one group, loaded
    and converted once and listed twice. A half window has only the first half.
    """
    load_raw, convert_raw = _group_param_core(
        scale_rsrc=scale_rsrc,
        zero_rsrc=zero_rsrc,
        scale_dtype=scale_dtype,
        group_size=group_size,
    )
    one_group_per_window = group_size % K_PER_WINDOW == 0
    columns = [
        by_n + n_tile_base + fx.Index(ni * LANES_PER_GROUP) + lane_mod_16
        for ni in range_constexpr(num_acc_n)
    ]

    def distinct_halves(half_window):
        return 1 if (half_window or one_group_per_window) else HALVES_PER_WINDOW

    def load_group_params_raw(window, *, half_window=False):
        window_first_k = fx.Index(window) * fx.Index(K_PER_WINDOW)
        loaded_halves = distinct_halves(half_window)
        raw_params = []
        for ni in range_constexpr(num_acc_n):
            per_half = []
            for half in range_constexpr(loaded_halves):
                half_first_k = window_first_k + fx.Index(half * K_PER_HALF_WINDOW)
                group = half_first_k // fx.Index(group_size)
                scale_index = group * n_in + columns[ni]
                per_half.append(load_raw(scale_index))
            if not half_window and loaded_halves == 1:
                per_half.append(per_half[0])
            raw_params.append(per_half)
        return raw_params

    def to_group_params(raw_params, *, half_window=False):
        converted_halves = distinct_halves(half_window)
        params = []
        for raw_per_half in raw_params:
            per_half = [
                convert_raw(raw_per_half[half])
                for half in range_constexpr(converted_halves)
            ]
            if not half_window and converted_halves == 1:
                per_half.append(per_half[0])
            params.append(per_half)
        return params

    return load_group_params_raw, to_group_params


def make_permuted_plain_group_param_loader(
    *,
    scale_rsrc,
    zero_rsrc,
    scale_dtype,
    group_size,
    n_in,
    by_n,
    n_tile_base,
    lane_mod_16,
    lane_div_16,
    num_acc_n,
):
    """Build the scale and zero loader for the permuted plain weight layout.

    All four dwords of lane group ``g = lane // 16`` hold k from
    ``32 * g`` to ``32 * g + 31`` of the window, which lie in its first 64-k
    half for g 0-1 and its second for g 2-3. Each lane therefore loads, per
    window and 16-column block, the one group holding k
    ``128 * window + 64 * (g // 2)``; the group size is a multiple of 64, so
    that group covers all 32 of the lane's k.

    Returns ``(load_group_params_raw, to_group_params)``:

    - ``load_group_params_raw(window)`` issues the loads and gives one
      ``RawGroupParams`` per 16-column block. Nothing reads the loaded registers.
    - ``to_group_params(raw_params)`` gives one ``GroupParams`` of f32 per block.
    """
    load_raw, convert_raw = _group_param_core(
        scale_rsrc=scale_rsrc,
        zero_rsrc=zero_rsrc,
        scale_dtype=scale_dtype,
        group_size=group_size,
    )
    lane_half = fx.Index(lane_div_16) // fx.Index(HALVES_PER_WINDOW)
    lane_half_first_k = lane_half * fx.Index(K_PER_HALF_WINDOW)
    columns = [
        by_n + n_tile_base + fx.Index(ni * LANES_PER_GROUP) + lane_mod_16
        for ni in range_constexpr(num_acc_n)
    ]

    def load_group_params_raw(window):
        lane_first_k = fx.Index(window) * fx.Index(K_PER_WINDOW) + lane_half_first_k
        group = lane_first_k // fx.Index(group_size)
        group_row_start = group * n_in
        return [
            load_raw(group_row_start + columns[ni]) for ni in range_constexpr(num_acc_n)
        ]

    def to_group_params(raw_params):
        return [convert_raw(raw) for raw in raw_params]

    return load_group_params_raw, to_group_params
