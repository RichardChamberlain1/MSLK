# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""
How the Triton BF16 x INT4 kernels read a weight that preshuffle_int4_mfma
reordered (layout: mslk/quantize/shuffle.py, above INT4_MFMA_ROWS_PER_BLOCK).

A GEMM sums over K in any order, provided the activations and the weights
agree. So instead of the plain byte order, the kernels walk each weight row
along a logical byte axis ``j`` in ``[0, K/2)`` that follows the reordered
bytes. Split ``j`` as

    j = 64 * window + 32 * dword_half + 8 * lane_group + 4 * dword_low + byte

The byte holds weight ``k_low`` in its low nibble and ``k_low + 4`` in its high
nibble, with

    k_low = 128 * window + 64 * dword_half + 32 * dword_low + 8 * lane_group + byte

and ``dword = 2 * dword_half + dword_low`` in the layout's terms. A row reads
8 contiguous bytes at a time, and every 32 logical bytes hold one contiguous
run of 64 k, so a tile of 32, 64 or 128 bytes meets the same scale groups as
on a plain weight. The last window holds only 64 k (``dword_half`` 0) when K is
an odd multiple of 64, and is laid out with 8 bytes per lane instead of 16.
"""

import torch
import triton  # @manual
import triton.language as tl  # @manual
from mslk.quantize.shuffle import INT4_MFMA_K_PER_WINDOW

LOGICAL_BYTES_PER_WINDOW = INT4_MFMA_K_PER_WINDOW // 2


@triton.jit
def reordered_weight_offsets(offs_n, offs_k2, K2):
    """Byte offsets, ``[len(offs_n), len(offs_k2)]``, of logical bytes
    ``offs_k2`` of rows ``offs_n`` in a reordered ``[N, K2]`` weight."""
    full_windows = K2 // 64
    row_block = offs_n // 16
    row = offs_n % 16
    window = offs_k2 // 64
    in_window = offs_k2 % 64
    dword_half = in_window // 32
    lane_group = (in_window % 32) // 8
    dword_low = (in_window % 8) // 4
    byte = in_window % 4

    row_block_start = row_block * (16 * K2)
    window_start = window * 1024
    bytes_per_lane = tl.where(window < full_windows, 16, 8)
    lane = 16 * lane_group[None, :] + row[:, None]
    in_lane = (2 * dword_half + dword_low) * 4 + byte
    return (
        row_block_start[:, None]
        + window_start[None, :]
        + lane * bytes_per_lane[None, :]
        + in_lane[None, :]
    )


@triton.jit
def reordered_weight_tile_offsets(offs_n, k2_start, K2, BLOCK_K: tl.constexpr):
    """reordered_weight_offsets of logical bytes ``[k2_start, k2_start +
    BLOCK_K)``, for a ``k2_start`` that is a multiple of ``min(BLOCK_K, 64)``
    and a BLOCK_K of at least 32.

    Within full windows, every tile has the same byte pattern relative to its
    first byte, shifted by 1024 bytes per window and by 8 bytes for the
    window's second half. The pattern depends only on the rows and BLOCK_K,
    so it is computed once per kernel; each tile adds a scalar. A half window
    (K an odd multiple of 64) is only ever met by BLOCK_K 32 and has its own
    pattern."""
    in_tile = tl.arange(0, BLOCK_K)
    row_block_start = (offs_n // 16) * (16 * K2)
    row = offs_n % 16
    window_in_tile = in_tile // 64
    in_window = in_tile % 64
    dword_half = in_window // 32
    lane_group = (in_window % 32) // 8
    in_run = in_window % 8
    lane = 16 * lane_group[None, :] + row[:, None]

    full_window_pattern = (
        row_block_start[:, None]
        + (window_in_tile * 1024 + dword_half * 8 + in_run)[None, :]
        + lane * 16
    )
    full_window_shift = (k2_start // 64) * 1024 + ((k2_start % 64) // 32) * 8

    full_bytes = (K2 // 64) * 64
    half_window_offsets = (
        row_block_start[:, None] + (K2 // 64) * 1024 + lane * 8 + in_run[None, :]
    )
    offsets = tl.where(
        k2_start < full_bytes,
        full_window_pattern + full_window_shift,
        half_window_offsets,
    )
    # Each row reads runs of 8 bytes that start on a multiple of 8.
    return tl.max_contiguous(tl.multiple_of(offsets, [1, 8]), [1, 8])


@triton.jit
def weight_tile_offsets(
    offs_n,
    k2_start,
    K2,
    stride_wn,
    stride_wk,
    W_REORDERED: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Byte offsets of the weight tile at rows ``offs_n`` and bytes
    ``[k2_start, k2_start + BLOCK_K)``: plain bytes on a plain weight, logical
    bytes on a reordered one."""
    if W_REORDERED:
        offsets = reordered_weight_tile_offsets(offs_n, k2_start, K2, BLOCK_K)
    else:
        offs_k2 = k2_start + tl.arange(0, BLOCK_K)
        offsets = offs_n[:, None] * stride_wn + offs_k2[None, :] * stride_wk
    return offsets


@triton.jit
def low_nibble_k(offs_k2):
    """The k whose weight is in the low nibble of logical byte ``offs_k2``;
    the high nibble holds ``k + 4``."""
    window = offs_k2 // 64
    in_window = offs_k2 % 64
    dword_half = in_window // 32
    lane_group = (in_window % 32) // 8
    dword_low = (in_window % 8) // 4
    byte = in_window % 4
    return 128 * window + 64 * dword_half + 32 * dword_low + 8 * lane_group + byte


@triton.jit
def low_nibble_k_of_tile(k2_start, BLOCK_K: tl.constexpr):
    """low_nibble_k of logical bytes ``[k2_start, k2_start + BLOCK_K)``, under
    reordered_weight_tile_offsets' condition on ``k2_start``: a tile starting
    at logical byte ``k2_start`` starts at ``k = 2 * k2_start``."""
    return 2 * k2_start + low_nibble_k(tl.arange(0, BLOCK_K))


def split_activations_by_nibble(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[M, K]`` activations as two contiguous ``[M, K/2]`` halves in logical
    byte order: the columns that meet the low nibbles, and those that meet the
    high nibbles. One copy per half and per window kind."""
    M, K = X.shape
    full_windows, half_window_k = divmod(K, INT4_MFMA_K_PER_WINDOW)
    full_k = full_windows * INT4_MFMA_K_PER_WINDOW
    low = torch.empty((M, K // 2), dtype=X.dtype, device=X.device)
    high = torch.empty_like(low)

    # k = 128 * window + 64 * dword_half + 32 * dword_low + 8 * lane_group + 4 * nibble + byte
    full = X[:, :full_k].reshape(M, full_windows, 2, 2, 4, 2, 4)
    # Logical order: window, dword_half, lane_group, dword_low, byte.
    full_logical = full.permute(0, 1, 2, 4, 3, 5, 6)
    full_bytes = full_windows * LOGICAL_BYTES_PER_WINDOW
    low[:, :full_bytes].view(M, full_windows, 2, 4, 2, 4).copy_(full_logical[..., 0, :])
    high[:, :full_bytes].view(M, full_windows, 2, 4, 2, 4).copy_(
        full_logical[..., 1, :]
    )

    if half_window_k:
        # k = 32 * dword_low + 8 * lane_group + 4 * nibble + byte; dword_half is 0.
        half = X[:, full_k:].reshape(M, 2, 4, 2, 4).permute(0, 2, 1, 3, 4)
        low[:, full_bytes:].view(M, 4, 2, 4).copy_(half[..., 0, :])
        high[:, full_bytes:].view(M, 4, 2, 4).copy_(half[..., 1, :])
    return low, high
