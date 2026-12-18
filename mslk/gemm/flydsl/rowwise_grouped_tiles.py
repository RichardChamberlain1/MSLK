# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Tile choice for the FP8 rowwise grouped GEMM on plain (not preshuffled) weights.

One table serves both ways of running the kernel: the Python path takes its
untuned tile from it, and the native library, which cannot tune, has the same
table generated into it (see grouped_dispatch.native_ops), so both run the same
tile for the same problem.

A problem is keyed per group: its rows, columns and contraction length as one
group sees them, with rows rounded up to a power of two. That makes the key
independent of the group count, as CK's tile heuristic is. A key the table
lists exactly takes its tile; otherwise the tile for the nearest row bucket of
the layout; otherwise DEFAULT.

The entries are the fastest of TILES on MI350X (gfx950) for each shape measured,
from per-shape autotuning of DeepSeek-V3 and Llama 3 70B and 405B expert and
projection shapes at 8 groups. On those shapes the table's tiles take 1.022x the
time of the per-shape best of every candidate tried, on average. gfx942 uses the
same table, untuned, with any tile that does not fit its LDS replaced by DEFAULT.
"""

from typing import Dict, Tuple


def _tile(
    tile_m: int, tile_n: int, tile_k: int, waves_m: int, waves_n: int, waves_per_eu: int
) -> Dict[str, int]:
    return {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "waves_m": waves_m,
        "waves_n": waves_n,
        "waves_per_eu": waves_per_eu,
    }


#: The layouts the table covers: the torch-native grouped mm's four.
LAYOUTS = ("offsets", "batched", "n_offsets", "k_offsets")

TILES = {
    "t64x64x256_w2x2_e2": _tile(64, 64, 256, 2, 2, 2),
    "t64x128x128_w2x2_e0": _tile(64, 128, 128, 2, 2, 0),
    "t64x256x128_w1x4_e2": _tile(64, 256, 128, 1, 4, 2),
    "t128x128x128_w2x2_e2": _tile(128, 128, 128, 2, 2, 2),
    "t128x256x128_w1x4_e2": _tile(128, 256, 128, 1, 4, 2),
    "t256x128x128_w4x1_e2": _tile(256, 128, 128, 4, 1, 2),
}

EXACT = {
    ("batched", 128, 1280, 8192): "t64x64x256_w2x2_e2",
    ("batched", 128, 2048, 7168): "t64x64x256_w2x2_e2",
    ("batched", 128, 7168, 2304): "t128x128x128_w2x2_e2",
    ("batched", 128, 8192, 1024): "t128x128x128_w2x2_e2",
    ("batched", 128, 13312, 16384): "t128x256x128_w1x4_e2",
    ("batched", 128, 16384, 6656): "t128x256x128_w1x4_e2",
    ("batched", 512, 1280, 8192): "t64x64x256_w2x2_e2",
    ("batched", 512, 2048, 7168): "t128x128x128_w2x2_e2",
    ("batched", 512, 7168, 2304): "t128x128x128_w2x2_e2",
    ("batched", 512, 8192, 1024): "t128x128x128_w2x2_e2",
    ("batched", 512, 13312, 16384): "t256x128x128_w4x1_e2",
    ("batched", 512, 16384, 6656): "t256x128x128_w4x1_e2",
    ("k_offsets", 128, 1280, 1024): "t64x64x256_w2x2_e2",
    ("k_offsets", 128, 2048, 896): "t64x128x128_w2x2_e0",
    ("k_offsets", 128, 7168, 256): "t128x128x128_w2x2_e2",
    ("k_offsets", 128, 8192, 128): "t128x128x128_w2x2_e2",
    ("k_offsets", 128, 13312, 2048): "t128x256x128_w1x4_e2",
    ("k_offsets", 128, 16384, 768): "t128x256x128_w1x4_e2",
    ("k_offsets", 512, 1280, 1024): "t64x64x256_w2x2_e2",
    ("k_offsets", 512, 2048, 896): "t128x128x128_w2x2_e2",
    ("k_offsets", 512, 7168, 256): "t64x128x128_w2x2_e0",
    ("k_offsets", 512, 8192, 128): "t64x128x128_w2x2_e0",
    ("k_offsets", 512, 13312, 2048): "t128x256x128_w1x4_e2",
    ("k_offsets", 512, 16384, 768): "t128x256x128_w1x4_e2",
    ("n_offsets", 128, 160, 8192): "t64x64x256_w2x2_e2",
    ("n_offsets", 128, 256, 7168): "t64x64x256_w2x2_e2",
    ("n_offsets", 128, 896, 2304): "t64x64x256_w2x2_e2",
    ("n_offsets", 128, 1024, 1024): "t64x64x256_w2x2_e2",
    ("n_offsets", 128, 1664, 16384): "t64x64x256_w2x2_e2",
    ("n_offsets", 128, 2048, 6656): "t64x64x256_w2x2_e2",
    ("n_offsets", 512, 160, 8192): "t64x64x256_w2x2_e2",
    ("n_offsets", 512, 256, 7168): "t64x64x256_w2x2_e2",
    ("n_offsets", 512, 896, 2304): "t64x128x128_w2x2_e0",
    ("n_offsets", 512, 1024, 1024): "t64x256x128_w1x4_e2",
    ("n_offsets", 512, 1664, 16384): "t128x128x128_w2x2_e2",
    ("n_offsets", 512, 2048, 6656): "t64x256x128_w1x4_e2",
    ("offsets", 1, 1280, 8192): "t64x64x256_w2x2_e2",
    ("offsets", 1, 2048, 7168): "t64x64x256_w2x2_e2",
    ("offsets", 1, 7168, 2304): "t64x128x128_w2x2_e0",
    ("offsets", 1, 8192, 1024): "t64x128x128_w2x2_e0",
    ("offsets", 1, 13312, 16384): "t64x256x128_w1x4_e2",
    ("offsets", 1, 16384, 6656): "t64x256x128_w1x4_e2",
    ("offsets", 16, 2048, 7168): "t64x256x128_w1x4_e2",
    ("offsets", 16, 7168, 2304): "t64x256x128_w1x4_e2",
    ("offsets", 128, 1280, 8192): "t64x64x256_w2x2_e2",
    ("offsets", 128, 2048, 7168): "t128x128x128_w2x2_e2",
    ("offsets", 128, 7168, 2304): "t128x128x128_w2x2_e2",
    ("offsets", 128, 8192, 1024): "t128x128x128_w2x2_e2",
    ("offsets", 128, 13312, 16384): "t128x256x128_w1x4_e2",
    ("offsets", 128, 16384, 6656): "t128x256x128_w1x4_e2",
    ("offsets", 512, 2048, 7168): "t256x128x128_w4x1_e2",
    ("offsets", 512, 7168, 2304): "t256x128x128_w4x1_e2",
    ("offsets", 1024, 1280, 8192): "t256x128x128_w4x1_e2",
    ("offsets", 1024, 2048, 7168): "t256x128x128_w4x1_e2",
    ("offsets", 1024, 7168, 2304): "t128x128x128_w2x2_e2",
    ("offsets", 1024, 8192, 1024): "t128x128x128_w2x2_e2",
    ("offsets", 1024, 13312, 16384): "t256x128x128_w4x1_e2",
    ("offsets", 1024, 16384, 6656): "t128x256x128_w1x4_e2",
    ("offsets", 4096, 1280, 8192): "t128x256x128_w1x4_e2",
    ("offsets", 4096, 2048, 7168): "t256x128x128_w4x1_e2",
    ("offsets", 4096, 7168, 2304): "t256x128x128_w4x1_e2",
    ("offsets", 4096, 8192, 1024): "t128x128x128_w2x2_e2",
    ("offsets", 4096, 13312, 16384): "t256x128x128_w4x1_e2",
    ("offsets", 4096, 16384, 6656): "t256x128x128_w4x1_e2",
}

BY_M = {
    ("batched", 128): "t64x128x128_w2x2_e0",
    ("batched", 512): "t128x128x128_w2x2_e2",
    ("k_offsets", 128): "t64x128x128_w2x2_e0",
    ("k_offsets", 512): "t128x128x128_w2x2_e2",
    ("n_offsets", 128): "t64x64x256_w2x2_e2",
    ("n_offsets", 512): "t64x128x128_w2x2_e0",
    ("offsets", 1): "t64x64x256_w2x2_e2",
    ("offsets", 16): "t64x256x128_w1x4_e2",
    ("offsets", 128): "t128x128x128_w2x2_e2",
    ("offsets", 512): "t256x128x128_w4x1_e2",
    ("offsets", 1024): "t256x128x128_w4x1_e2",
    ("offsets", 4096): "t128x256x128_w1x4_e2",
}

#: The tile for anything the table does not place, and for whatever needs an
#: addressing form other tiles are not built in.
DEFAULT = "t128x128x128_w2x2_e2"


def next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


def per_group(
    layout: str, total_m: int, n: int, k: int, g: int
) -> Tuple[int, int, int]:
    """The key's (rows, columns, contraction) for one group.

    total_m, n and k are the extents the kernel sees: A's rows, B's
    output columns (the total where the groups divide N) and the contraction
    (the total where they divide K).
    """
    g = max(g, 1)
    if layout == "k_offsets":
        return total_m, n, k // g
    if layout == "n_offsets":
        return total_m // g, n // g, k
    return total_m // g, n, k


def choose(layout: str, m: int, n: int, k: int) -> str:
    """The tile name for one group's (m, n, k) under layout."""
    m_bucket = next_pow2(max(m, 1))
    name = EXACT.get((layout, m_bucket, n, k))
    if name is not None:
        return name
    buckets = [b for (lay, b) in BY_M if lay == layout]
    if not buckets:
        return DEFAULT
    # Nearest bucket by ratio, the smaller one on a tie.
    nearest = min(
        buckets, key=lambda b: (abs(b.bit_length() - m_bucket.bit_length()), b)
    )
    return BY_M[(layout, nearest)]
