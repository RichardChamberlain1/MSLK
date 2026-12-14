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
from typing import Optional

import torch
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
# A buffer load at this byte offset or beyond reads zero: the kernel gives
# masked-off loads this offset, so no real offset may reach it.
OUT_OF_RANGE = 0x7FFFFFFF

BF16_BYTES = 2
SCALE_DTYPES = (torch.float32, torch.bfloat16)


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
    return _shape_error(
        n, k, w_scale_group.shape[0], w_scale_group.element_size()
    )


def _raise_on(error: Optional[str]) -> None:
    torch._check(error is None, lambda: str(error))


# This module registers nothing: the ops are registered (lazily) in
# mslk/gemm/__init__.py, keeping FlyDSL an opt-in dependency.
