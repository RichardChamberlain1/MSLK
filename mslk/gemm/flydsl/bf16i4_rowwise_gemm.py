# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""BF16 x INT4 GEMM on plain weights via FlyDSL (ROCm implementation of
``mslk::bf16i4bf16_rowwise`` and ``mslk::bf16i4bf16_rowwise_batched``).

The kernel, ``mslk.flydsl.kernels.gemm.bf16i4_rowwise_gemm``, reads the weight
as the producer stores it (``int4_row_quantize_zp`` then ``pack_int4``): no
reorder pass and no second copy of the weight. Calls it cannot take go to the
Triton kernel; the check functions below decide which, and the ops raise with
the same functions, so routing and the kernel accept the same calls.

Tensor contract (matches the Triton and CUDA ops):
  X      : [..., K]          BF16       ([B, M, K] for the batched op)
  W      : [N, K / 2]        INT8       ([B, N, K / 2] batched); two INT4 per
                                        byte along K, even k in the low nibble
  scale  : [K / g, N]        FP32 or BF16, one per group of g k and column
  zero   : [K / g, N]        same dtype as scale ([B * K / g, N] batched, both)
  Output : [..., N]          BF16       ([B, M, N] batched)

  out[m, n] = sum_k X[m, k] * (q[n, k] * scale[k // g, n] + zero[k // g, n])
"""

import functools
from math import prod
from typing import Optional

import torch
from mslk.flydsl.autotune import next_pow2, prune_by_divisibility, tunable
from mslk.utils.device import is_gfx942, is_gfx950

# The kernel's K loop advances one 128-k window per step and permutes k inside
# it, so K must be whole windows.
K_PER_WINDOW = 128
# Each scale covers whole 64-k halves of a window.
GROUP_SIZE_MULTIPLE = 64
# Output rows are written in 16-byte stores of eight bf16.
N_MULTIPLE = 8
# The largest tile_m and tile_n of any config this module launches. The
# per-tile descriptor bound is checked against it, so whether a call is
# accepted does not depend on the config autotune picks.
MAX_TILE_EDGE = 256
# A buffer store at this byte offset or beyond is dropped: the kernel's
# epilogue gives masked-off stores this offset, so no real offset may reach it.
OUT_OF_RANGE = 0x7FFFFFFF

BF16_BYTES = 2
SCALE_DTYPES = (torch.float32, torch.bfloat16)
SCALE_DTYPE_NAMES = {torch.float32: "f32", torch.bfloat16: "bf16"}

# Configs used when autotuning is off, one per M range, on both architectures:
# no single config came within 1.9x of the per-shape best at both decode and
# M 2048, while these three came within 1.02x, 1.02x and 1.11x of it in their
# ranges. A row tile taller than M only adds padded MFMA work to each
# workgroup's walk along K, which sets the time when N gives few workgroups.
# Calls with next_pow2(M) up to DECODE_M_MAX_BUCKET take the decode config,
# up to SMALL_M_MAX_BUCKET the small-M config. On gfx950 at K 6656 the decode
# config was faster than the small-M one at M 32 (N 4096 and 13312), and at
# N 13312 the small-M config was faster up to M 128 and the large-M one from
# M 256 (K 6656 and 16384).
DECODE_M_MAX_BUCKET = 32
DECODE_TILE = {
    "tile_m": 16,
    "tile_n": 64,
    "waves_m": 1,
    "waves_n": 4,
    "waves_per_eu": 0,
}
SMALL_M_MAX_BUCKET = 128
SMALL_M_TILE = {
    "tile_m": 32,
    "tile_n": 64,
    "waves_m": 1,
    "waves_n": 4,
    "waves_per_eu": 0,
}
LARGE_M_TILE = {
    "tile_m": 128,
    "tile_n": 128,
    "waves_m": 1,
    "waves_n": 4,
    "waves_per_eu": 0,
}

# Candidates swept by autotune, from a 16 x 64 tile for decode to 256 x 256.
# Configs the kernel cannot build (A loads narrower than 16
# bytes, LDS overflow) raise when compiled, and the autotuner skips them.
_TILE_M = (16, 32, 64, 128, 256)
_TILE_N = (64, 128, 256)
_WAVE_GRIDS = ((1, 4), (1, 2), (2, 2), (4, 1), (2, 4))
_WAVES_PER_EU = (0, 2)
_TILES = tuple(
    {
        "tile_m": tm,
        "tile_n": tn,
        "waves_m": wm,
        "waves_n": wn,
        "waves_per_eu": wpe,
    }
    for tm in _TILE_M
    for tn in _TILE_N
    for (wm, wn) in _WAVE_GRIDS
    for wpe in _WAVES_PER_EU
)
assert max(_TILE_M + _TILE_N) <= MAX_TILE_EDGE
_PRUNE = prune_by_divisibility({"tile_n": "n"})
# N, K, the group size and the scale dtype are compiled in.
_KEY = ["m_bucket", "n", "k", "group_size", "scale_dtype", "batch"]


def _launch_bf16i4_rowwise(
    X,
    W,
    scale,
    zero,
    out,
    m_bucket,
    n,
    k,
    group_size,
    scale_dtype,
    batch,
    *,
    tile_m,
    tile_n,
    waves_m,
    waves_n,
    waves_per_eu=0,
):
    """Compile (cached) and launch the kernel for one config.

    ``X``/``out`` are the batch's rows stacked, ``[batch * M, K]`` and
    ``[batch * M, N]``; ``W`` is ``[batch * N, K / 2]``, scale and zero
    ``[batch * K / group_size, N]``. ``m_bucket`` only feeds the autotune key.
    """
    from mslk.flydsl.jit import run_compiled
    from mslk.flydsl.kernels.gemm.bf16i4_rowwise_gemm import compile_bf16i4_rowwise_gemm

    launcher = compile_bf16i4_rowwise_gemm(
        n=n,
        k=k,
        group_size=group_size,
        scale_dtype=scale_dtype,
        tile_m=tile_m,
        tile_n=tile_n,
        waves_m=waves_m,
        waves_n=waves_n,
        # 0 means the compiler picks.
        waves_per_eu=None if waves_per_eu <= 0 else waves_per_eu,
    )
    run_compiled(
        launcher,
        out,
        X,
        W,
        scale,
        zero,
        X.shape[0] // batch,
        batch,
        torch.cuda.current_stream(X.device),
    )
    return out


def _launcher_named(name):
    """``_launch_bf16i4_rowwise`` under another ``__name__``, same signature.

    FlyDSL's autotuner keeps one cache file per function name, rewritten
    whole on each save, so each M range needs its own name for its tuned
    configs to survive the other's saves.
    """

    @functools.wraps(_launch_bf16i4_rowwise)
    def launch(*args, **kwargs):
        return _launch_bf16i4_rowwise(*args, **kwargs)

    launch.__name__ = launch.__qualname__ = name
    return launch


_tuned_decode = tunable(configs=_TILES, default=DECODE_TILE, key=_KEY, prune=_PRUNE)(
    _launcher_named("_launch_bf16i4_rowwise_decode")
)
_tuned_small_m = tunable(configs=_TILES, default=SMALL_M_TILE, key=_KEY, prune=_PRUNE)(
    _launcher_named("_launch_bf16i4_rowwise_small_m")
)
_tuned_large_m = tunable(configs=_TILES, default=LARGE_M_TILE, key=_KEY, prune=_PRUNE)(
    _launcher_named("_launch_bf16i4_rowwise_large_m")
)


def _run(
    X: torch.Tensor,
    W: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    m: int,
    n: int,
    k: int,
) -> None:
    # One canonical shape per operand: the compiled launcher fixes each
    # argument's rank, and is shared by every caller with the same N and K.
    num_groups = scale.numel() // (batch * n)
    m_bucket = next_pow2(m)
    if m_bucket <= DECODE_M_MAX_BUCKET:
        tuned = _tuned_decode
    elif m_bucket <= SMALL_M_MAX_BUCKET:
        tuned = _tuned_small_m
    else:
        tuned = _tuned_large_m
    tuned(
        X.view(batch * m, k),
        W.view(batch * n, k // 2),
        scale.view(batch * num_groups, n),
        zero.view(batch * num_groups, n),
        out.view(batch * m, n),
        m_bucket,
        n,
        k,
        k // num_groups,
        SCALE_DTYPE_NAMES[scale.dtype],
        batch,
    )


@functools.lru_cache(maxsize=1)
def is_supported() -> bool:
    """Whether the kernel can run on the current GPU: it issues CDNA MFMAs."""
    return is_gfx950() or is_gfx942()


def _operand_error(
    X: torch.Tensor, W: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor
) -> Optional[str]:
    """The rules both ops share, before any shape arithmetic."""
    if not is_supported():
        return "The FlyDSL BF16 x INT4 kernel needs gfx942 or gfx950."
    if X.dtype != torch.bfloat16:
        return f"X must be bfloat16, got {X.dtype}"
    if W.dtype != torch.int8:
        return f"W must be int8 (two INT4 per byte), got {W.dtype}"
    if scale.dtype not in SCALE_DTYPES:
        return f"scale must be float32 or bfloat16, got {scale.dtype}"
    if zero.dtype != scale.dtype:
        return f"zero must have scale's dtype {scale.dtype}, got {zero.dtype}"
    if not (X.device == W.device == scale.device == zero.device and X.is_cuda):
        return "X, W, scale and zero must be on the same GPU"
    for name, tensor in (("X", X), ("W", W), ("scale", scale), ("zero", zero)):
        if not tensor.is_contiguous():
            return f"{name} must be contiguous"
    return None


def _shape_error(
    n: int, k: int, num_groups: int, scale_element_bytes: int
) -> Optional[str]:
    """The rules the kernel's tiling and addressing set, for one batch entry."""
    if k % K_PER_WINDOW != 0:
        return f"K ({k}) must be a multiple of {K_PER_WINDOW}"
    if n % N_MULTIPLE != 0:
        return f"N ({n}) must be a multiple of {N_MULTIPLE}"
    if k == 0 and num_groups == 0:
        # A contraction over nothing: the output is zeros, nothing is loaded.
        return None
    if num_groups == 0 or k % num_groups != 0:
        return f"K ({k}) must be a whole number of scale groups, got {num_groups}"
    group_size = k // num_groups
    if group_size % GROUP_SIZE_MULTIPLE != 0:
        return f"group size ({group_size}) must be a multiple of {GROUP_SIZE_MULTIPLE}"
    # Each tile's descriptors are based at the tile's first row, so only one
    # tile's bytes must stay below the masked-off offset.
    tile_bytes = {
        "W": MAX_TILE_EDGE * k // 2,
        "X": MAX_TILE_EDGE * k * BF16_BYTES,
        "output": MAX_TILE_EDGE * n * BF16_BYTES,
    }
    for operand, nbytes in tile_bytes.items():
        if nbytes >= OUT_OF_RANGE:
            return f"one {MAX_TILE_EDGE}-row tile of {operand} is {nbytes} bytes, past 2^31 - 1"
    # Scale and zero are based per batch entry; a tile's column slice still
    # spans every group row, so the whole entry must stay below the bound.
    scale_bytes = num_groups * n * scale_element_bytes
    if scale_bytes >= OUT_OF_RANGE:
        return f"scale of one batch entry is {scale_bytes} bytes, past 2^31 - 1"
    return None


def bf16i4bf16_rowwise_error(
    X: torch.Tensor,
    W: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
) -> Optional[str]:
    """The first rule a ``bf16i4bf16_rowwise`` call breaks, or None if the
    FlyDSL kernel takes it."""
    error = _operand_error(X, W, w_scale_group, w_zero_group)
    if error is not None:
        return error
    if W.dim() != 2:
        return f"W must be [N, K / 2], got {tuple(W.shape)}"
    if X.dim() < 1 or X.shape[-1] != 2 * W.shape[1]:
        return f"K mismatch: X {tuple(X.shape)} vs W {tuple(W.shape)}"
    n = W.shape[0]
    k = X.shape[-1]
    if w_scale_group.dim() != 2 or w_scale_group.shape[1] != n:
        return f"w_scale_group must be [K / g, {n}], got {tuple(w_scale_group.shape)}"
    if w_zero_group.shape != w_scale_group.shape:
        return f"w_zero_group must be {tuple(w_scale_group.shape)}, got {tuple(w_zero_group.shape)}"
    return _shape_error(n, k, w_scale_group.shape[0], w_scale_group.element_size())


def bf16i4bf16_rowwise_batched_error(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp: torch.Tensor,
) -> Optional[str]:
    """The first rule a ``bf16i4bf16_rowwise_batched`` call breaks, or None if
    the FlyDSL kernel takes it. Scale and zero are the op's flat
    ``[B * K / g, N]``, batch entry b's groups at rows ``b * K / g`` onward."""
    error = _operand_error(X, WQ, w_scale, w_zp)
    if error is not None:
        return error
    if X.dim() != 3 or WQ.dim() != 3:
        return f"X must be [B, M, K] and WQ [B, N, K / 2], got {tuple(X.shape)} and {tuple(WQ.shape)}"
    batch, _, k = X.shape
    if WQ.shape[0] != batch or 2 * WQ.shape[2] != k:
        return f"X {tuple(X.shape)} and WQ {tuple(WQ.shape)} do not match"
    n = WQ.shape[1]
    if w_scale.dim() != 2 or w_scale.shape[1] != n:
        return f"w_scale must be [B * K / g, {n}], got {tuple(w_scale.shape)}"
    if w_zp.shape != w_scale.shape:
        return f"w_zp must be {tuple(w_scale.shape)}, got {tuple(w_zp.shape)}"
    if batch == 0:
        return None
    if w_scale.shape[0] % batch != 0:
        return (
            f"w_scale's {w_scale.shape[0]} rows do not split into {batch} batch entries"
        )
    return _shape_error(n, k, w_scale.shape[0] // batch, w_scale.element_size())


def _raise_on(error: Optional[str]) -> None:
    torch._check(error is None, lambda: str(error))


def matmul_bf16i4bf16_rowwise(
    X: torch.Tensor,
    W: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
) -> torch.Tensor:
    """FlyDSL impl of ``mslk::bf16i4bf16_rowwise``."""
    _raise_on(bf16i4bf16_rowwise_error(X, W, w_scale_group, w_zero_group))
    n = W.shape[0]
    k = X.shape[-1]
    m = prod(X.shape[:-1])
    output = X.new_empty((*X.shape[:-1], n), dtype=torch.bfloat16)
    if m == 0 or n == 0:
        return output
    if k == 0:
        # A contraction over nothing sums to zero.
        return output.zero_()
    _run(X, W, w_scale_group, w_zero_group, output, 1, m, n, k)
    return output


def matmul_bf16i4bf16_rowwise_batched(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp: torch.Tensor,
) -> torch.Tensor:
    """FlyDSL impl of ``mslk::bf16i4bf16_rowwise_batched``."""
    _raise_on(bf16i4bf16_rowwise_batched_error(X, WQ, w_scale, w_zp))
    batch, m, k = X.shape
    n = WQ.shape[1]
    output = X.new_empty((batch, m, n), dtype=torch.bfloat16)
    if batch == 0 or m == 0 or n == 0:
        return output
    if k == 0:
        return output.zero_()
    _run(X, WQ, w_scale, w_zp, output, batch, m, n, k)
    return output


# This module registers nothing: the ops are registered (lazily) in
# mslk/gemm/__init__.py, keeping FlyDSL an opt-in dependency.
