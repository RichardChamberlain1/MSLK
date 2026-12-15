# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# Helper functions for using MSLK quantized operators.

from typing import NamedTuple, Tuple

import torch
from mslk.quantize.triton.fp8_quantize import quantize_fp8_row


def pack_int4(x: torch.Tensor) -> torch.Tensor:
    # Given int8 x, pack adjacent int4 values into a single int8.
    low_x = x[:, ::2]
    high_x = x[:, 1::2]

    # High bits need to left shift, this also masks off extra bits.
    high_x = torch.bitwise_left_shift(high_x, 4)
    # Low bits need to have sign bits removed.
    low_x = torch.bitwise_and(low_x, 0xF)

    # Recombine into a single value with bitwise or.
    return torch.bitwise_or(low_x, high_x).contiguous()


def int4_row_quantize_zp(
    x: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_bit = 4  # Number of target bits.
    # Split input into chunks of group_size. This approach allows K that isnt divisible by group_size.
    to_quant = torch.split(x.to(torch.float), group_size, dim=-1)

    max_val = [chunk.amax(dim=1, keepdim=True) for chunk in to_quant]
    min_val = [chunk.amin(dim=1, keepdim=True) for chunk in to_quant]
    max_int = 2**n_bit - 1
    min_int = 0
    scales = [
        (max_chunk - min_chunk).clamp(min=1e-6) / max_int
        for max_chunk, min_chunk in zip(max_val, min_val)
    ]

    zeros = [
        min_chunk + scale_chunk * (2 ** (n_bit - 1))
        for min_chunk, scale_chunk in zip(min_val, scales)
    ]

    out = [
        chunk.sub(min_chunk).div(scale_chunk).round().clamp_(min_int, max_int)
        for chunk, min_chunk, scale_chunk in zip(to_quant, min_val, scales)
    ]

    # Recenter output and move to int8.
    out = [(chunk - 2 ** (n_bit - 1)).to(dtype=torch.int8) for chunk in out]

    # Recombine chunks.
    out = torch.cat(out, dim=-1)

    # Cutlass expects column major layout for scale and zero point,
    # so we transpose here and make them contiguous.
    scales = torch.cat(scales, dim=-1).t().contiguous()
    zeros = torch.cat(zeros, dim=-1).t().contiguous()

    return out, scales, zeros


def int4_row_quantize(
    x: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Helper function to quantize a tensor to int4 with groupwise scales.

    Args:
        x (Tensor): [N, K] Higher precision weight tensor to quantize.
        group_size (int): Number of elements to calculate group scale for.
    Returns:
        wq (Tensor): [N, K // 2] Quantized int4 tensor stored in int8 elements.
        group_scale (Tensor): [K / group_size, N] FP32 Scale per group.
    """
    n_bit = 4  # Number of target bits.
    # Split input into chunks of group_size. This approach allows K that isnt divisible by group_size.
    to_quant = torch.split(x.to(torch.float), group_size, dim=-1)

    max_val = [torch.abs(chunk).amax(dim=-1, keepdim=True) for chunk in to_quant]
    max_int = 2 ** (n_bit - 1)
    min_int = -(2 ** (n_bit - 1))
    scales = [chunk.clamp(min=1e-6) / max_int for chunk in max_val]

    out = [
        chunk.div(chunk_scale).round().clamp_(min_int, max_int - 1)
        for chunk, chunk_scale in zip(to_quant, scales)
    ]
    # Recombine chunks.
    out = torch.cat(out, dim=-1)

    # Cast to int8 and restore shape.
    out = out.to(dtype=torch.int8)

    # Scales should be in [num_groups, N] layout.
    scales = torch.cat(scales, dim=-1).t().contiguous()

    return out, scales


def quantize_int4_preshuffle(
    w: torch.Tensor, group_size: int = 128, dtype: str = "fp8", use_zp: bool = True
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Quantizes an input weight tensor to int4 using preshuffling and scale packing.
    This function is intended to be used with MSLKs mixed dtype kernels and is expected
    to be applied to weights ahead of time. As such, it is not perfectly optimized.

    Args:
        w (Tensor): [N, K] Higher precision weight tensor to quantize. May optionally have a batch dimension.
        group_size (int): Number of elements to calculate group scale for, must be at least 128.
        dtype (torch.dtype): Type of corresponding activations. Must be fp8 or bf16.
        use_zp (bool): If true, uses zero points during weight quantization. Only relevant for bf16 currently.
    Returns:
        wq (Tensor): [N, K // 2] Quantized int4 weight tensor packed into int8 elements, in
        the order torch.ops.mslk.preshuffle_i4 leaves it. On ROCm with dtype="bf16" that is
        the layout of the FlyDSL bf16i4_gemm kernel, which needs N % 16 == 0 and K % 64 == 0.
        scales (Tuple[Tensor]): Scale tensors for the specified activation type. When FP8 is used,
        scales is a tuple of row_scale ([N]) and group_scale ([K / group_size, 8, N]). When BF16 is
        used, scales is a tuple of group_scale([K / group_size, N]) and group_zero ([K / group_size, N])
    """

    def _quantize(
        w: torch.Tensor, dtype: str = "fp8"
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if dtype == "fp8":
            # Start by lowering weights to FP8 and producing row scales.
            wq, row_scale = quantize_fp8_row(w)

            # Now reduce to INT4.
            wq, group_scale = int4_row_quantize(wq, group_size)
            # Reduce group scale to FP8.
            group_scale = group_scale.to(torch.float8_e4m3fn)
            # Take quantized weights and pack them efficiently.
            wq = pack_int4(wq)
            # Finally pack weights and scales into efficient preshuffled format.
            wq, group_scale = torch.ops.mslk.preshuffle_i4(wq, group_scale)
            return wq, (group_scale, row_scale)

        elif dtype == "bf16":
            if use_zp:
                wq, group_scale, group_zero = int4_row_quantize_zp(w, group_size)
            else:
                wq, group_scale = int4_row_quantize(w, group_size)
                group_zero = torch.zeros_like(group_scale)
            # Set scales to activation type.
            group_scale = group_scale.to(torch.bfloat16)
            group_zero = group_zero.to(torch.bfloat16)
            # Take quantized weights and pack them efficiently.
            wq = pack_int4(wq)
            # Finally pack weights and scales into efficient preshuffled format.
            wq, group_scale = torch.ops.mslk.preshuffle_i4(wq, group_scale)
            return wq, (group_scale, group_zero)
        else:
            raise NotImplementedError("Only fp8 and bf16 activations supported.")

    if w.ndim >= 3:
        orig_shape = w.shape
        # Flatten to 3 dimensions then iterate over batches.
        wq, scales = zip(*[_quantize(i, dtype=dtype) for i in w])
        wq = torch.stack(wq).view(*orig_shape[:-2], *wq[0].shape)
        # Decompose then stack scales back into a tuple.
        a_scales, b_scales = zip(*scales)
        scales = (
            torch.stack(a_scales).view(*orig_shape[:-2], *a_scales[0].shape),
            torch.stack(b_scales).view(*orig_shape[:-2], *b_scales[0].shape),
        )
    else:
        wq, scales = _quantize(w, dtype=dtype)

    return wq, scales


def ck_preshuffle(src: torch.Tensor, NXdl: int = 16) -> torch.Tensor:
    """
    Applies shuffling to make weights more efficient for use with CK kernels.
    Args:
        src (torch.Tensor): Input tensor with dtype float8_e4m3fnuz.
        NXdl (int): Wave tile size along N.
    Returns:
        torch.Tensor: The shuffled tensor.
    """
    # Check input datatype
    if src.dtype != torch.float8_e4m3fnuz:
        raise TypeError("Input must be type float8_e4m3fnuz.")
    N, K = src.shape
    KPack = 16
    NLane = NXdl
    KLane = 64 // NLane
    K0 = K // (KLane * KPack)
    # Reshape src to enable the required permutation
    # Original shape: (N, K)
    # Desired intermediate shape for permutation: (N0, NLane, K0, KLane, KPack)
    src = src.reshape(N // NLane, NLane, K0, KLane, KPack)
    # Apply permutation: (N0, NLane, K0, KLane, KPack) -> (N0, K0, KLane, NLane, KPack)
    dst = src.permute(0, 2, 3, 1, 4).contiguous()
    # Reshape to original input shape.
    dst = dst.reshape(N, K)
    return dst


def preshuffle_b_mfma(src: torch.Tensor) -> torch.Tensor:
    """Swizzle FP8 weights into the layout MFMA A8 GEMM kernels load B from.

    Rearranges the trailing ``(N, K)`` of ``src`` into
    ``(N0, K0, KLane, NLane, KPack)`` order, which places each wave's 16x64 B
    fragment contiguously so it can be read without a transpose. A leading group
    dimension is preserved, so both a single weight ``[N, K]`` and per-group
    weights ``[G, N, K]`` are accepted.

    The tile dimensions are fixed at ``NLane=16``, ``KLane=4``, ``KPack=16``
    because the consuming kernels build their B layout with those extents
    hardcoded (see ``make_preshuffle_b_layout``); any other choice produces a
    layout they cannot read.

    Args:
        src: FP8 weights, ``[N, K]`` or ``[G, N, K]``.

    Returns:
        The swizzled tensor, same shape and dtype as ``src``.
    """
    NLane, KLane, KPack = 16, 4, 16
    N, K = src.shape[-2], src.shape[-1]
    if N % NLane or K % (KLane * KPack):
        raise ValueError(
            f"preshuffle_b_mfma needs N % {NLane} == 0 and K % {KLane * KPack} == 0, "
            f"got N={N} K={K}"
        )
    K0 = K // (KLane * KPack)
    lead = src.shape[:-2]
    src = src.reshape(*lead, N // NLane, NLane, K0, KLane, KPack)
    ndim = src.ndim
    # Permute only the trailing 5 dims: (N0, NLane, K0, KLane, KPack) ->
    # (N0, K0, KLane, NLane, KPack), keeping any leading group dim in place.
    lead_axes = tuple(range(ndim - 5))
    n0, nlane, k0, klane, kpack = range(ndim - 5, ndim)
    dst = src.permute(*lead_axes, n0, k0, klane, nlane, kpack).contiguous()
    return dst.reshape(*lead, N, K)


# INT4 weights for the FlyDSL BF16 x INT4 GEMM (bf16i4_gemm).
#
# A plain weight is ``int8 [N, K/2]``, k even in the low nibble of each byte. The
# kernel reads it reordered so that each lane of a wave finds the weights of one
# MFMA operand in one contiguous 16-byte run: one ``buffer_load_dwordx4`` per
# lane per 128-k window instead of four 4-byte loads.
#
# The reordered weight keeps the plain shape, ``int8 [N, K/2]``, as CUDA's
# preshuffle_i4 and preshuffle_b_mfma do; only the byte order inside each block
# of 16 rows changes. Each 16-row block (``8K`` bytes) holds blocks of one 128-k
# window each (1 KiB), or the last 64 k when K is an odd multiple of 64 (512 B).
# Inside a block, with ``n = 16 * row_block + row`` and
# ``k = 128 * window + 32 * dword + 8 * lane_group + 4 * nibble + byte``:
#
# * lane ``16 * lane_group + row`` owns bytes ``[bytes_per_lane * lane, ...)``,
#   where ``bytes_per_lane`` is 16 in a full block and 8 in a half block;
# * its dword ``dword`` holds k ``32 * dword + 8 * lane_group`` to ``+ 7``, the
#   bf16 MFMA operand order on gfx950 and gfx942 alike;
# * inside that dword, byte ``byte`` holds ``k + byte`` in its low nibble and
#   ``k + 4 + byte`` in its high nibble, the order ``unpack_b_w4a16`` unpacks
#   into consecutive k without an interleave.
#
# So the layout needs N to be a multiple of 16 and K a multiple of 64. None of
# this imports FlyDSL, so producers run it in any process.

INT4_MFMA_ROWS_PER_BLOCK = 16
INT4_MFMA_K_PER_WINDOW = 128
INT4_MFMA_BYTES_PER_FULL_BLOCK = 1024
_INT4_MFMA_LANE_GROUPS = 4
_INT4_MFMA_K_PER_DWORD = 8
# A weight window is 128 k and the last may be a half window.
INT4_MFMA_K_GRANULE = 64


class Int4MfmaLayout(NamedTuple):
    """Shape facts of a reordered ``[N, K/2]`` weight."""

    row_block_bytes: int
    full_windows: int
    has_half_window: bool


def int4_mfma_layout(k: int) -> Int4MfmaLayout:
    full_windows, k_remainder = divmod(k, INT4_MFMA_K_PER_WINDOW)
    return Int4MfmaLayout(
        row_block_bytes=INT4_MFMA_ROWS_PER_BLOCK * k // 2,
        full_windows=full_windows,
        has_half_window=k_remainder != 0,
    )


def preshuffle_int4_mfma(WQ: torch.Tensor) -> torch.Tensor:
    """Reorder plain INT4 weights ``int8 [..., N, K/2]`` into the layout
    bf16i4_gemm reads, returned as a new tensor of the same shape.

    Leading dimensions are reordered slice by slice. N must be a multiple of 16
    and K of 64: other shapes have no reordered form.
    """
    if WQ.dtype != torch.int8 or WQ.dim() < 2:
        raise ValueError(
            f"preshuffle_int4_mfma needs int8 [..., N, K/2], got {WQ.dtype} {list(WQ.shape)}"
        )
    n, k = WQ.shape[-2], 2 * WQ.shape[-1]
    if n % INT4_MFMA_ROWS_PER_BLOCK or k % INT4_MFMA_K_GRANULE:
        raise ValueError(
            f"preshuffle_int4_mfma needs N % {INT4_MFMA_ROWS_PER_BLOCK} == 0 and "
            f"K % {INT4_MFMA_K_GRANULE} == 0, got N={n}, K={k}"
        )
    if WQ.dim() > 2:
        return torch.stack([preshuffle_int4_mfma(weight) for weight in WQ])
    return _preshuffle_int4_mfma_2d(WQ)


def _preshuffle_int4_mfma_2d(WQ: torch.Tensor) -> torch.Tensor:
    n, k_bytes = WQ.shape
    k = 2 * k_bytes
    layout = int4_mfma_layout(k)

    stored = WQ.contiguous().view(torch.uint8)
    low_nibbles = stored & 0xF
    high_nibbles = stored >> 4
    nibbles = torch.stack((low_nibbles, high_nibbles), dim=-1).reshape(n, k)

    k_in_full_windows = layout.full_windows * INT4_MFMA_K_PER_WINDOW
    row_blocks = [
        _pack_int4_mfma_blocks(nibbles[:, :k_in_full_windows], dwords_per_lane=4)
    ]
    if layout.has_half_window:
        row_blocks.append(
            _pack_int4_mfma_blocks(nibbles[:, k_in_full_windows:], dwords_per_lane=2)
        )
    # One row per 16-row block, [N/16, 8K]: the same bytes as [N, K/2].
    return torch.cat(row_blocks, dim=1).view(torch.int8).view(n, k_bytes)


def _pack_int4_mfma_blocks(nibbles: torch.Tensor, dwords_per_lane: int) -> torch.Tensor:
    """Pack ``[N, windows * k_per_block]`` nibbles into blocks.

    Returns ``[N / 16, windows * block_bytes]`` uint8, one row per 16-row block.
    """
    n = nibbles.shape[0]
    k_per_block = dwords_per_lane * _INT4_MFMA_LANE_GROUPS * _INT4_MFMA_K_PER_DWORD
    row_blocks = n // INT4_MFMA_ROWS_PER_BLOCK
    windows = nibbles.shape[1] // k_per_block

    # Split n and k into the coordinates named in the comment above.
    by_coordinate = nibbles.view(
        row_blocks,
        INT4_MFMA_ROWS_PER_BLOCK,  # row
        windows,
        dwords_per_lane,  # dword
        _INT4_MFMA_LANE_GROUPS,  # lane_group
        2,  # nibble: k + byte (low) or k + 4 + byte (high)
        4,  # byte
    )
    # Block order, then lane = 16 * lane_group + row, then the lane's bytes.
    in_block_order = by_coordinate.permute(0, 2, 4, 1, 3, 6, 5)
    low = in_block_order[..., 0]
    high = in_block_order[..., 1]
    packed = low | (high << 4)
    return packed.reshape(row_blocks, -1)


def unshuffle_int4_mfma(WQ: torch.Tensor) -> torch.Tensor:
    """The plain INT4 weight ``int8 [..., N, K/2]`` that ``preshuffle_int4_mfma``
    reordered into ``WQ``, returned as a new tensor of the same shape.

    For backends that read plain weights only. It runs on WQ's device without
    a host sync, so it can be captured in a CUDA graph.
    """
    if WQ.dtype != torch.int8 or WQ.dim() < 2:
        raise ValueError(
            f"unshuffle_int4_mfma needs int8 [..., N, K/2], got {WQ.dtype} {list(WQ.shape)}"
        )
    n, k = WQ.shape[-2], 2 * WQ.shape[-1]
    if n % INT4_MFMA_ROWS_PER_BLOCK or k % INT4_MFMA_K_GRANULE:
        raise ValueError(
            f"unshuffle_int4_mfma needs N % {INT4_MFMA_ROWS_PER_BLOCK} == 0 and "
            f"K % {INT4_MFMA_K_GRANULE} == 0, got N={n}, K={k}"
        )
    if WQ.dim() > 2:
        return torch.stack([unshuffle_int4_mfma(weight) for weight in WQ])
    return _unshuffle_int4_mfma_2d(WQ)


def _unshuffle_int4_mfma_2d(WQ: torch.Tensor) -> torch.Tensor:
    n, k_bytes = WQ.shape
    layout = int4_mfma_layout(2 * k_bytes)
    row_blocks = n // INT4_MFMA_ROWS_PER_BLOCK

    stored = WQ.contiguous().view(torch.uint8).view(row_blocks, -1)
    full_window_bytes = layout.full_windows * INT4_MFMA_BYTES_PER_FULL_BLOCK
    nibble_parts = [
        _unpack_int4_mfma_blocks(stored[:, :full_window_bytes], dwords_per_lane=4)
    ]
    if layout.has_half_window:
        nibble_parts.append(
            _unpack_int4_mfma_blocks(stored[:, full_window_bytes:], dwords_per_lane=2)
        )
    nibbles = torch.cat(nibble_parts, dim=1)

    # Plain packing: even k in the low nibble, odd k in the high one.
    even_k = nibbles[:, 0::2]
    odd_k = nibbles[:, 1::2]
    return (even_k | (odd_k << 4)).view(torch.int8)


def _unpack_int4_mfma_blocks(
    packed: torch.Tensor, dwords_per_lane: int
) -> torch.Tensor:
    """The inverse of ``_pack_int4_mfma_blocks``.

    Takes ``[N / 16, windows * block_bytes]`` uint8 and returns
    ``[N, windows * k_per_block]`` nibbles in plain k order.
    """
    row_blocks = packed.shape[0]
    k_per_block = dwords_per_lane * _INT4_MFMA_LANE_GROUPS * _INT4_MFMA_K_PER_DWORD
    block_bytes = k_per_block * INT4_MFMA_ROWS_PER_BLOCK // 2
    windows = packed.shape[1] // block_bytes

    in_block_order = packed.view(
        row_blocks,
        windows,
        _INT4_MFMA_LANE_GROUPS,  # lane_group
        INT4_MFMA_ROWS_PER_BLOCK,  # row
        dwords_per_lane,  # dword
        4,  # byte
    )
    # nibble 0 holds k + byte, nibble 1 holds k + 4 + byte.
    with_nibbles = torch.stack((in_block_order & 0xF, in_block_order >> 4), dim=-1)
    # Back to row_block, row, window, dword, lane_group, nibble, byte.
    by_coordinate = with_nibbles.permute(0, 3, 1, 4, 2, 6, 5)
    return by_coordinate.reshape(row_blocks * INT4_MFMA_ROWS_PER_BLOCK, -1)
