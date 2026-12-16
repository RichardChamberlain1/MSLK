# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""The FlyDSL BF16 x INT4 GEMM behind the three _shuffled ops on ROCm.

``matmul_bf16i4bf16_shuffled``, its ``_batched`` and its ``_grouped`` variant
check their operands, pick a tile and launch the kernel. They take the weight
as preshuffle_i4 leaves it, reordered into the kernel's layout, and trust that
layout as the CUDA ops trust theirs: a plain weight gives wrong results, not an
error.

Tile selection goes through mslk.flydsl.autotune, as for the grouped GEMM
(grouped_dispatch.py): tuning runs only when MSLK_AUTOTUNE_ENABLE is set, and
otherwise the default comes from ``default_tile_config``, which depends on M,
N, the group count and the GPU's CU count.

Tensor contract (2D; the batched and grouped variants add a leading B or G
to w, scale and zero, and the grouped one takes m_sizes [G], int64 or int32;
the batched one also takes scale and zero flat, [B * K / group_size, N], as
the CUDA op does):
  x     : [..., K] bf16
  w     : [N, K/2] int8, reordered by preshuffle_i4 (N % 16 == 0, K % 64 == 0)
  scale : [K / group_size, N] bf16 or fp32
  zero  : same shape and dtype as scale
  out   : [..., N] bf16
"""

import functools
from typing import Optional

import torch
from mslk.flydsl.autotune import next_pow2, prune_by_divisibility, tunable
from mslk.flydsl.jit import run_compiled
from mslk.gemm.flydsl.grouped_dispatch import _BUFFER_LIMIT_BYTES, unused_group_meta
from mslk.quantize.shuffle import (
    INT4_MFMA_K_GRANULE,
    int4_mfma_layout,
    INT4_MFMA_ROWS_PER_BLOCK,
)
from mslk.utils.device import get_gfx_arch_name, is_gfx942, is_gfx950

SUPPORTED_ARCHS = ("gfx942", "gfx950")

SCALE_DTYPES = {torch.bfloat16: "bf16", torch.float32: "f32"}

# Untuned tiles, measured on gfx950 at N = 13312, K 6656 and 16384.
# Decode (M <= 128) has too few output tiles to fill the GPU, so its default
# takes more, narrower workgroups: tile_n 64 and half the rows of next_pow2(M).
# That tile with tile_k 128 was the fastest variant of a sweep at every
# measured M, and the autotuner's choice as well.
DECODE_MAX_M = 128
DECODE_TILE_N = 64
DECODE_TILE_K = 128
# From M = 256 the grid is full; at tile_m 256 tile_k 64 ran faster than 128 at
# every measured M and K.
LARGE_M_TILE_N = 128
LARGE_M_TILE_K = 64

# Architectures where an unrolled K loop can beat a rolled one, at tile_m 256,
# tile_k 64. On gfx950 the unrolled loop fits in at most 256 VGPRs, so two
# workgroups share a CU, while the rolled one needs more and runs one per CU.
# That only pays once the grid has more workgroups than CUs; below that each
# workgroup has a CU to itself and the rolled loop is as fast. On gfx942
# rolled was faster or level everywhere.
UNROLLED_K_LOOP_ARCHS = ("gfx950",)
UNROLLED_K_LOOP_TILE_M = 256
UNROLLED_K_LOOP_TILE_K = 64

# The A loader copies the tile into LDS with all 256 threads in whole 16-byte
# loads, so a bf16 A tile must hold a multiple of 4096 bytes: tile_m = 16 reaches
# that only at tile_k = 128.
SMALLEST_TILE_M = 16
SMALLEST_TILE_M_TILE_K = 128
LARGEST_TILE_M = 256

_CANDIDATE_TILE_M = (16, 32, 64, 128, 256)
# The per-tile byte bound (_shape_error) is evaluated at LARGEST_TILE_M, so no
# candidate may exceed it.
assert max(_CANDIDATE_TILE_M) <= LARGEST_TILE_M
_CANDIDATE_TILE_N = (64, 128, 256)
_CANDIDATE_TILE_K = (64, 128)
# Swept as in grouped_dispatch (_WAVES_PER_EU, _WAVE_GRIDS): 0 leaves the
# occupancy hint to the compiler, and the four waves of a block can split the
# tile 1x4, 2x2 or 4x1.
_CANDIDATE_WAVES_PER_EU = (0, 2)
_CANDIDATE_WAVE_GRIDS = ((1, 4), (2, 2), (4, 1))
MFMA_TILE = 16
_ROLLED_CANDIDATE_TILES = tuple(
    {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "waves_m": waves_m,
        "waves_n": waves_n,
        "waves_per_eu": waves_per_eu,
        "roll_k": True,
    }
    for tile_m in _CANDIDATE_TILE_M
    for tile_n in _CANDIDATE_TILE_N
    for tile_k in _CANDIDATE_TILE_K
    for waves_m, waves_n in _CANDIDATE_WAVE_GRIDS
    for waves_per_eu in _CANDIDATE_WAVES_PER_EU
    if not (tile_m == SMALLEST_TILE_M and tile_k != SMALLEST_TILE_M_TILE_K)
    # The wave grid has to cut the tile into whole 16x16 MFMA tiles, the rule
    # the kernel factory enforces.
    and tile_m % (waves_m * MFMA_TILE) == 0
    and tile_n % (waves_n * MFMA_TILE) == 0
)
# Unrolled twins only of the tile shape where unrolling has been measured to
# win: an unrolled candidate's compile grows with K (over a minute at K = 16384),
# so the sweep stays small. _prune keeps them only for the grid size and
# architecture that unrolled_k_loop_measured_faster allows.
_UNROLLED_CANDIDATE_TILES = tuple(
    {**tile, "roll_k": False}
    for tile in _ROLLED_CANDIDATE_TILES
    if tile["tile_m"] == UNROLLED_K_LOOP_TILE_M
    and tile["tile_k"] == UNROLLED_K_LOOP_TILE_K
)
CANDIDATE_TILES = _ROLLED_CANDIDATE_TILES + _UNROLLED_CANDIDATE_TILES

# A tile that overruns N or K still compiles, masked, but wastes part of its work;
# when nothing divides, prune_by_divisibility falls back to the whole list.
_prune_by_divisibility = prune_by_divisibility({"tile_n": "n", "tile_k": "k"})
# The architecture is not in the key because FlyDSL's tuning cache already
# records the device.
_KEY = ["m_bucket", "n", "k", "group_size", "scale_dtype", "num_groups", "layout"]


def _workgroup_count(
    m_bucket: int, n: int, num_groups: int, tile_m: int, tile_n: int
) -> int:
    """Workgroups a launch with this tile puts on the grid, counting every M
    row of the bucket and every group."""
    column_tiles = -(-n // tile_n)
    row_tiles_per_group = -(-m_bucket // tile_m)
    return column_tiles * row_tiles_per_group * num_groups


def unrolled_k_loop_measured_faster(
    m_bucket: int,
    n: int,
    num_groups: int,
    arch: str,
    compute_units: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
) -> bool:
    """True where an unrolled K loop has been measured to beat a rolled one:
    on an architecture in UNROLLED_K_LOOP_ARCHS, at tile_m 256 and tile_k 64,
    when the grid has more workgroups than the GPU has CUs.

    Everywhere else the loop stays rolled: its code size does not grow with K,
    and it compiles in about a second. The workgroup count takes the M bucket
    (next_pow2(M)), not M, because the autotune key holds only the bucket and
    the default and the prune must agree; M from 1025 to 2048 counts as 2048.
    """
    if arch not in UNROLLED_K_LOOP_ARCHS:
        return False
    if tile_m != UNROLLED_K_LOOP_TILE_M or tile_k != UNROLLED_K_LOOP_TILE_K:
        return False
    workgroups = _workgroup_count(m_bucket, n, num_groups, tile_m, tile_n)
    return workgroups > compute_units


def _prune(configs, named_args, **kwargs):
    """Divisibility pruning, then drop tiles that overflow this device's LDS
    (they would only fail to compile) and unrolled candidates where they cannot
    win."""
    from mslk.flydsl.common import lds_capacity_bytes
    from mslk.flydsl.kernels.gemm.bf16i4_gemm import lds_bytes

    divisible = _prune_by_divisibility(configs, named_args, **kwargs)
    arch = _arch()
    compute_units = _compute_units()
    capacity = lds_capacity_bytes(arch)
    kept = []
    for config in divisible:
        tile = config.kwargs
        if lds_bytes(tile["tile_m"], tile["tile_n"], tile["tile_k"]) > capacity:
            continue
        if tile["roll_k"] or unrolled_k_loop_measured_faster(
            named_args["m_bucket"],
            named_args["n"],
            named_args["num_groups"],
            arch,
            compute_units,
            tile["tile_m"],
            tile["tile_n"],
            tile["tile_k"],
        ):
            kept.append(config)
    return kept


def default_tile_config(
    m: int, n: int, num_groups: int, arch: str, compute_units: int
) -> dict:
    """The untuned tile for M rows per group, N columns and ``num_groups``
    groups on ``arch`` with ``compute_units`` CUs.

    Decode (M <= DECODE_MAX_M) uses tile_m = next_pow2(M) / 2, at least 16, so
    a call computes next_pow2(M) rows or 16, whichever is more (M = 65 computes
    128); larger M uses the largest tile. The K loop is unrolled where
    unrolled_k_loop_measured_faster says so.
    """
    rows = next_pow2(m)
    if rows <= DECODE_MAX_M:
        tile_m = max(SMALLEST_TILE_M, rows // 2)
        tile_n, tile_k = DECODE_TILE_N, DECODE_TILE_K
    else:
        tile_m = min(LARGEST_TILE_M, rows)
        tile_n, tile_k = LARGE_M_TILE_N, LARGE_M_TILE_K
    unrolled = unrolled_k_loop_measured_faster(
        rows, n, num_groups, arch, compute_units, tile_m, tile_n, tile_k
    )
    return {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "roll_k": not unrolled,
    }


def is_supported() -> bool:
    """Whether the kernel runs on this GPU."""
    return is_gfx942() or is_gfx950()


@functools.lru_cache(maxsize=1)
def _arch() -> str:
    """The current GPU's gfx target, without feature suffixes (gfx942:sramecc+ -> gfx942)."""
    return get_gfx_arch_name().split(":")[0]


@functools.lru_cache(maxsize=1)
def _compute_units() -> int:
    """The current GPU's CU count; under a compute partition, the partition's."""
    return torch.cuda.get_device_properties("cuda").multi_processor_count


# Limits of the kernel's addressing.
# Masked lanes are sent to byte offset 0x7FFFFFFF, which is dropped only if it is
# past the descriptor's end, so one tile of A or of the output must stay below it.
_MASKED_DESCRIPTOR_LIMIT_BYTES = 0x7FFFFFFF
# FlyDSL packs each tensor extent as int32, and the weight goes to the kernel as
# one row per 16-row block.
_EXTENT_LIMIT = 1 << 31


# The operand rules of the _shuffled ops. Each function returns the message of
# the first rule a call breaks, or None when it is valid.


def _shape_error(
    n: int, k: int, group_size: int, scale_dtype: torch.dtype
) -> Optional[str]:
    """The shapes the kernel runs, from N, K, the group size and the scale dtype.

    M has no limit: the kernel addresses A and the output one tile at a time.
    """
    if k % INT4_MFMA_K_GRANULE or n % INT4_MFMA_ROWS_PER_BLOCK:
        return (
            f"N = {n} and K = {k} must be multiples of {INT4_MFMA_ROWS_PER_BLOCK} "
            f"and {INT4_MFMA_K_GRANULE}, the reordered layout's blocks"
        )
    if group_size <= 0 or group_size % INT4_MFMA_K_GRANULE:
        return f"the group size {group_size} is not a multiple of {INT4_MFMA_K_GRANULE}"
    if scale_dtype not in SCALE_DTYPES:
        return f"the scale dtype {scale_dtype} is not one of {list(SCALE_DTYPES)}"
    row_block_bytes = int4_mfma_layout(k).row_block_bytes
    if row_block_bytes >= _EXTENT_LIMIT:
        return f"one 16-row block of the weight ({row_block_bytes} B) reaches 2^31 B"
    scale_bytes = (k // group_size) * n * (torch.finfo(scale_dtype).bits // 8)
    for operand, nbytes in {"weight": n * k // 2, "scale": scale_bytes}.items():
        if nbytes >= _BUFFER_LIMIT_BYTES:
            return f"the {operand} of one group ({nbytes} B) reaches 4 GiB"
    largest_tile_bytes = {
        "activation": LARGEST_TILE_M * k * 2,
        "output": LARGEST_TILE_M * n * 2,
    }
    for operand, nbytes in largest_tile_bytes.items():
        if nbytes >= _MASKED_DESCRIPTOR_LIMIT_BYTES:
            return (
                f"one {LARGEST_TILE_M}-row tile of the {operand} ({nbytes} B) "
                "reaches 0x7FFFFFFF B"
            )
    return None


def _operand_error(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    stack_dims: tuple,
) -> Optional[str]:
    """The rules the three ops share; ``stack_dims`` is () or (B,) or (G,)."""
    if not (x.is_cuda and torch.version.hip is not None):
        return "the activation is not on a ROCm GPU"
    if x.dtype != torch.bfloat16:
        return f"the activation must be bf16, got {x.dtype}"
    if not (x.device == w.device == scale.device == zero.device):
        return "the activation, weight, scale and zero point must be on one device"
    stack = list(stack_dims)
    if w.dim() != len(stack) + 2 or list(w.shape[:-2]) != stack:
        return f"the weight must be {[*stack, 'N', 'K/2']}, got {list(w.shape)}"
    if scale.dim() != len(stack) + 2 or list(scale.shape[:-2]) != stack:
        return f"the scale must be {[*stack, 'K/g', 'N']}, got {list(scale.shape)}"
    if zero.dtype != scale.dtype or zero.shape != scale.shape:
        return (
            f"the zero point {zero.dtype} {list(zero.shape)} does not match "
            f"the scale {scale.dtype} {list(scale.shape)}"
        )
    # int8, as pack_int4 produces; the kernel reads its bytes.
    if w.dtype != torch.int8:
        return f"the weight must be int8, got {w.dtype}"
    # The kernel views the weight's bytes in place; a copy would cost a pass
    # over the weight on every call.
    if not w.is_contiguous():
        return "the weight must be contiguous"
    n, k = w.shape[-2], x.shape[-1]
    if 2 * w.shape[-1] != k:
        return f"the weight {list(w.shape)} does not hold K = {k} (from the activation)"
    num_scale_groups = scale.shape[-2]
    if scale.shape[-1] != n or num_scale_groups == 0 or k % num_scale_groups:
        return f"the scale {list(scale.shape)} is not [K/g, N] for N = {n}, K = {k}"
    return _shape_error(n, k, k // num_scale_groups, scale.dtype)


def shuffled_error(x, w, scale, zero) -> Optional[str]:
    """``bf16i4bf16_shuffled``."""
    if x.dim() not in (2, 3):
        return f"the activation must be [M, K] or [B, M, K], got {list(x.shape)}"
    return _operand_error(x, w, scale, zero, ())


def batched_error(x, w, scale, zero) -> Optional[str]:
    """``bf16i4bf16_shuffled_batched``."""
    if x.dim() != 3:
        return f"the activation must be [B, M, K], got {list(x.shape)}"
    return _operand_error(x, w, scale, zero, (x.shape[0],))


def grouped_error(x, w, scale, zero, m_sizes) -> Optional[str]:
    """``bf16i4bf16_shuffled_grouped``."""
    if x.dim() != 2 or w.dim() != 3:
        return (
            "the activation must be [M_total, K] and the weight [G, N, K/2], got "
            f"{list(x.shape)} and {list(w.shape)}"
        )
    num_groups = w.shape[0]
    # Read on the device only, so the call stays capturable; the kernel reads
    # one entry per group, so a shorter M_sizes would be read past its end.
    if (
        m_sizes.dtype not in (torch.int64, torch.int32)
        or m_sizes.device != x.device
        or tuple(m_sizes.shape) != (num_groups,)
    ):
        return (
            f"M_sizes must be int64 or int32 [{num_groups}] on {x.device}, got "
            f"{m_sizes.dtype} {list(m_sizes.shape)} on {m_sizes.device}"
        )
    return _operand_error(x, w, scale, zero, (num_groups,))


def _stacked_by_batch(scale: torch.Tensor, batch: int) -> torch.Tensor:
    """A flat [B * K/g, N] scale or zero point as [B, K/g, N].

    The CUDA op reads the flat form (num_groups = w_scale.size(0) / B in
    bf16i4bf16_rowwise_batched.cu), and quantize_int4_preshuffle returns the
    stacked one; both hold the same bytes. Anything else is returned as it is,
    for batched_error to reject.
    """
    if scale.dim() != 2 or batch == 0 or scale.shape[0] % batch:
        return scale
    return scale.reshape(batch, scale.shape[0] // batch, scale.shape[1])


def _raise_on(op_name: str, error: Optional[str]) -> None:
    torch._check(error is None, lambda: f"mslk::{op_name}: {error}")


def launch(
    x,
    w_reordered,
    scale,
    zero,
    out,
    m_bucket,
    n,
    k,
    group_size,
    scale_dtype,
    num_groups=1,
    layout="batched",
    m_sizes=None,
    *,
    tile_m,
    tile_n,
    tile_k,
    waves_m=1,
    waves_n=4,
    waves_per_eu=0,
    roll_k=True,
):
    """Compile (cached) and launch the kernel for one tile config.

    ``x`` is [M_total, K] and ``out`` [M_total, N]: one GEMM, ``num_groups``
    equal slabs ("batched"), or groups packed along M with row counts in
    ``m_sizes`` ("sizes"). ``m_bucket`` (rows per group, rounded up to a power
    of two), ``n``, ``k``, ``group_size``, ``scale_dtype``, ``num_groups`` and
    ``layout`` form the autotune key; ``m_bucket``, ``n`` and ``num_groups``
    also select the default tile. The wave defaults (a 1x4 grid, occupancy left to the compiler) are
    what the untuned path runs; ``roll_k`` comes from the tile config.
    """
    from mslk.flydsl.kernels.gemm.bf16i4_gemm import compile_bf16i4_gemm

    m_total = x.shape[0]
    if layout == "batched":
        rows_per_slab = m_total // num_groups
        num_m_tiles = -(-rows_per_slab // tile_m)
        m_sizes = unused_group_meta(x.device)
    else:
        # Each group's last tile may be partial, so one extra tile per group
        # bounds the count without reading m_sizes on the host.
        num_m_tiles = m_total // tile_m + num_groups
    launcher = compile_bf16i4_gemm(
        n=n,
        k=k,
        num_groups=num_groups,
        group_size=group_size,
        scale_dtype=scale_dtype,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        waves_m=waves_m,
        waves_n=waves_n,
        # 0 means the compiler picks.
        waves_per_eu=None if waves_per_eu <= 0 else waves_per_eu,
        layout=layout,
        n_padding=(n % tile_n != 0),
        roll_k=roll_k,
    )
    # Every operand is addressed as flat bytes by the kernel, so its shape only
    # has to keep each extent below 2^31. x, out, scale and zero go in
    # their natural shape; the reordered weight goes as one row per 16-row
    # block, which _shape_error keeps below the limit.
    weight_row_blocks = w_reordered.view(torch.uint8).view(
        -1, int4_mfma_layout(k).row_block_bytes
    )
    run_compiled(
        launcher,
        out.view(torch.int8),
        x.view(torch.int8),
        weight_row_blocks,
        scale.view(torch.int8),
        zero.view(torch.int8),
        m_sizes,
        m_total,
        n,
        k,
        num_groups,
        num_m_tiles,
        torch.cuda.current_stream(x.device),
    )
    return out


def _default_for_call(args) -> dict:
    return default_tile_config(
        args["m_bucket"], args["n"], args["num_groups"], _arch(), _compute_units()
    )


_tuned_launch = tunable(
    configs=CANDIDATE_TILES, default=_default_for_call, key=_KEY, prune=_prune
)(launch)


def _run(x_rows, w, scale, zero, n, rows_per_group, num_groups, layout, m_sizes):
    """Launch on [M_total, K] rows into a new [M_total, N] bf16 output."""
    m_total, k = x_rows.shape
    out = torch.empty((m_total, n), dtype=torch.bfloat16, device=x_rows.device)
    if m_total == 0 or n == 0:
        return out
    group_size = k // scale.shape[-2]
    _tuned_launch(
        x_rows,
        w,
        scale.contiguous(),
        zero.contiguous(),
        out,
        next_pow2(max(1, rows_per_group)),
        n,
        k,
        group_size,
        SCALE_DTYPES[scale.dtype],
        num_groups,
        layout,
        m_sizes,
    )
    return out


def matmul_bf16i4bf16_shuffled(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor
) -> torch.Tensor:
    """x [..., K] @ dequant(w).T -> [..., N] bf16, w reordered [N, K/2]."""
    _raise_on("bf16i4bf16_shuffled", shuffled_error(x, w, scale, zero))
    k = x.shape[-1]
    n = w.shape[-2]
    x_rows = x.reshape(-1, k).contiguous()
    out = _run(x_rows, w, scale, zero, n, x_rows.shape[0], 1, "batched", None)
    return out.view(*x.shape[:-1], n)


def matmul_bf16i4bf16_shuffled_batched(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor
) -> torch.Tensor:
    """x [B, M, K] against B reordered weights [B, N, K/2] -> [B, M, N].

    The scale and zero are [B, K/g, N] or flat [B * K/g, N]; each batch element
    is one slab of the kernel's "batched" layout.
    """
    if x.dim() == 3:
        scale = _stacked_by_batch(scale, x.shape[0])
        zero = _stacked_by_batch(zero, x.shape[0])
    _raise_on("bf16i4bf16_shuffled_batched", batched_error(x, w, scale, zero))
    batch, m, k = x.shape
    n = w.shape[-2]
    x_rows = x.reshape(-1, k).contiguous()
    out = _run(x_rows, w, scale, zero, n, m, batch, "batched", None)
    return out.view(batch, m, n)


def matmul_bf16i4bf16_shuffled_grouped(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    m_sizes: torch.Tensor,
) -> torch.Tensor:
    """x [M_total, K], groups packed along M with row counts ``m_sizes`` [G]
    on the GPU, against G reordered weights [G, N, K/2] -> [M_total, N].
    Rows past sum(m_sizes) are not written.

    m_sizes is read on the device only, so the call can be captured in a graph.
    The kernel reads it as int64, so int32 row counts, which the CUDA op also
    takes, are converted first, on the device.
    """
    _raise_on("bf16i4bf16_shuffled_grouped", grouped_error(x, w, scale, zero, m_sizes))
    if m_sizes.dtype == torch.int32:
        m_sizes = m_sizes.to(torch.int64)
    m_total, k = x.shape
    num_groups, n = w.shape[0], w.shape[-2]
    rows_per_group = m_total // num_groups if num_groups else 0
    return _run(
        x.contiguous(), w, scale, zero, n, rows_per_group, num_groups, "sizes", m_sizes
    )
