# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Tile choice for the FP8 rowwise grouped GEMM on plain (not preshuffled) weights.

The kernel's tile table, ``tables/fp8_rowwise_grouped.csv``, is a per-shape
table in the format of :mod:`mslk.utils.shape_table`, written by
``bench/flydsl/tune_fp8_rowwise_grouped.py``. One table serves both ways of
running the kernel: the Python path takes its untuned tile from it, and the
native library has its rows generated into it (see grouped_dispatch.native_ops),
so both run the same tile for the same problem. Choosing between this kernel and
another backend is a separate, higher-level table's job, which sees the kernel
with whatever tile this table gives it.

A problem is keyed, as MSLK's routing tables for grouped ops key it, by its
layout, the group count G, one group's weight [N, K], and the rows of A it
multiplies, bucketed by ``M_max``. Rows with ``*`` for G, N and K serve any
shape of their layout and bucket that has no row of its own. Anything else takes
its architecture's default tile.

A tile is named by everything that sets it, e.g. ``t128x128x128_w2x2_e2``:
tile_m x tile_n x tile_k, the wave grid, and the waves-per-EU target.
"""

import contextlib
import functools
import re
from typing import Dict, Iterator, Optional, Set, Tuple

from mslk.utils.shape_table import DeviceKey, ShapeTable

#: The layouts the table covers: the torch-native grouped mm's four.
LAYOUTS = ("offsets", "batched", "n_offsets", "k_offsets")

TABLE = "tables/fp8_rowwise_grouped.csv"
KEY_COLUMNS = ("layout", "G", "N", "K")
BUCKET_COLUMN = "M_max"
VALUE_COLUMN = "tile"
FALLBACK_COLUMNS = ("G", "N", "K")

#: Each architecture's tile for anything its rows do not place. A shape no row
#: covers is as likely small as large, so this is a middle-sized tile.
DEFAULTS: Dict[str, str] = {
    "gfx942": "t128x128x128_w2x2_e2",
    "gfx950": "t128x128x128_w2x2_e2",
}
_DEFAULT = "t128x128x128_w2x2_e2"

#: The tiles tuning chooses among, the default first. Six tiles came within
#: 0.8% of the per-shape best of a 108-tile sweep, on average, over DeepSeek-V3
#: and Llama 3 expert and projection shapes on MI350X.
CANDIDATES: Tuple[str, ...] = (
    "t128x128x128_w2x2_e2",
    "t64x64x256_w2x2_e2",
    "t128x256x128_w1x4_e2",
    "t64x128x128_w2x2_e0",
    "t64x256x128_w1x4_e2",
    "t256x128x128_w4x1_e2",
)

_NAME = re.compile(r"t(\d+)x(\d+)x(\d+)_w(\d+)x(\d+)_e(\d+)")


def tile_name(tile: Dict[str, int]) -> str:
    return "t{tile_m}x{tile_n}x{tile_k}_w{waves_m}x{waves_n}_e{waves_per_eu}".format(
        **tile
    )


@functools.lru_cache(maxsize=None)
def parse(name: str) -> Dict[str, int]:
    """The tile parameters ``name`` stands for."""
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"not a tile name: {name!r}")
    fields = ("tile_m", "tile_n", "tile_k", "waves_m", "waves_n", "waves_per_eu")
    return dict(zip(fields, map(int, match.groups())))


def default(gfx: str) -> str:
    return DEFAULTS.get(gfx, _DEFAULT)


@functools.lru_cache(maxsize=None)
def table() -> ShapeTable:
    return ShapeTable.from_package(
        "mslk.gemm.flydsl",
        TABLE,
        KEY_COLUMNS,
        BUCKET_COLUMN,
        VALUE_COLUMN,
        FALLBACK_COLUMNS,
    )


def key_shape(
    layout: str, total_m: int, n: int, k: int, g: int
) -> Tuple[int, int, int]:
    """A problem's (M, N, K) as the table keys them: the rows of A, and one
    group's weight, [N, K].

    ``total_m``, ``n`` and ``k`` are the extents the kernel sees: A's rows, B's
    output columns (the total where the groups divide N) and the contraction
    (the total where they divide K).
    """
    g = max(g, 1)
    if layout == "k_offsets":
        return total_m, n, k // g
    if layout == "n_offsets":
        return total_m, n // g, k
    return total_m, n, k


def kernel_extents(layout: str, m: int, n: int, k: int, g: int) -> Tuple[int, int, int]:
    """key_shape's inverse: the kernel's (A's rows, B's columns, contraction)."""
    if layout == "k_offsets":
        return m, n, k * g
    if layout == "n_offsets":
        return m, n * g, k
    return m, n, k


_forced: Optional[str] = None


@contextlib.contextmanager
def force(name: str) -> Iterator[None]:
    """Make :func:`choose` return ``name`` for every problem, as tuning needs.
    Not thread-safe."""
    global _forced
    previous, _forced = _forced, name
    try:
        yield
    finally:
        _forced = previous


def choose(device: DeviceKey, layout: str, g: int, m: int, n: int, k: int) -> str:
    """The tile for a problem keyed as key_shape gives it, with ``g`` groups."""
    if _forced is not None:
        return _forced
    found = table().lookup(device, (layout, g, n, k), max(m, 1))
    return found if found is not None else default(device[0])


def tiles_for(gfx: str) -> Set[str]:
    """Every tile the table can choose on ``gfx``, its default included."""
    return {default(gfx)} | {r[VALUE_COLUMN] for r in table().rows if r["gfx"] == gfx}


def exact_rows(gfx: str) -> Iterator[Dict[str, str]]:
    """The rows for specific shapes, rather than fallback rows, on ``gfx``."""
    for row in table().rows:
        if row["gfx"] == gfx and row["G"] != "*":
            yield row
