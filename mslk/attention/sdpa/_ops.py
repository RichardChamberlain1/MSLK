# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""SDPA ops matching aten's _scaled_dot_product_{flash,efficient}_attention.

Inputs are [B, H, L, E] (aten convention). Internally the ops convert to
MSLK's [B, L, H, K] layout, run the fmha dispatch, and convert back.

The aten override registers these as ROCm implementations of the two aten
operators, so ``torch.nn.functional.scaled_dot_product_attention`` routes
through MSLK's kernels instead of falling back to the slow math kernel.
"""

from typing import Optional, Tuple

import torch


def _bhld_to_bmhk(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2)


def _bmhk_to_bhld(t: torch.Tensor) -> torch.Tensor:
    return t.transpose(1, 2)


def _fold_heads(*tensors: torch.Tensor) -> bool:
    """Whether to run [B, H, L, E] tensors as [B*H, L, 1, E] rather than [B, L, H, E].

    The kernels read a [B, L, H, E] view in place only if its heads are adjacent
    (stride(1) == E in [B, H, L, E] terms) and copy it otherwise, while folding
    heads into the batch is free for [B, H, L, E] storage. Pick the layout that
    copies fewer elements.
    """
    H = tensors[0].shape[1]
    if H == 1 or any(t.shape[1] != H for t in tensors):
        return False

    def foldable(t: torch.Tensor) -> bool:
        return t.stride(0) == H * t.stride(1) and t.stride(2) == t.shape[-1]

    def heads_adjacent(t: torch.Tensor) -> bool:
        return t.stride(1) == t.shape[-1]

    fold_copies = sum(t.numel() for t in tensors if not foldable(t))
    bmhk_copies = sum(t.numel() for t in tensors if not heads_adjacent(t))
    return fold_copies < bmhk_copies


def _bhld_to_folded(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0] * t.shape[1], t.shape[2], 1, t.shape[3])


def _folded_to_bhld(t: torch.Tensor, B: int, H: int) -> torch.Tensor:
    return t.reshape(B, H, t.shape[1], t.shape[3])


def _fmha():
    """Lazy import to avoid pulling in FlyDSL at module load."""
    from mslk.attention import fmha

    return fmha


def _flash_causal_bias(is_causal: bool, Lq: int, Lkv: int):
    """Flash path: bottom-right for Lq != Lkv (aten convention)."""
    if not is_causal:
        return None
    from mslk.attention.fmha.attn_bias import (
        LowerTriangularFromBottomRightMask,
        LowerTriangularMask,
    )

    return LowerTriangularMask() if Lq == Lkv else LowerTriangularFromBottomRightMask()


def _efficient_causal_bias(is_causal: bool, Lq: int, Lkv: int):
    """Efficient path: top-left alignment (aten convention)."""
    if not is_causal:
        return None
    from mslk.attention.fmha.attn_bias import LowerTriangularMask

    return LowerTriangularMask()


def _validate_4d(name: str, t: torch.Tensor) -> None:
    if t.ndim != 4:
        raise ValueError(f"MSLK SDPA {name}: expected 4-D [B,H,L,E], got {t.ndim}-D")


def _forward(query, key, value, attn_bias, scale):
    """Run the fmha forward on [B, H, L, E] inputs; returns ([B, H, Lq, Ev], LSE)."""
    B, H = query.shape[:2]
    fmha = _fmha()
    fold = not isinstance(attn_bias, torch.Tensor) and _fold_heads(query, key, value)
    to_k = _bhld_to_folded if fold else _bhld_to_bmhk
    out, lse = fmha.memory_efficient_attention_forward_requires_grad(
        to_k(query), to_k(key), to_k(value), attn_bias=attn_bias, scale=scale
    )
    if not fold:
        return _bmhk_to_bhld(out), lse
    if lse is not None:
        lse = lse.reshape(B, H, lse.shape[-1])
    return _folded_to_bhld(out, B, H), lse


def _backward(grad_out, query, key, value, out, logsumexp, attn_bias, scale):
    """Run the fmha backward on [B, H, L, E] tensors; returns (dq, dk, dv) [B, H, L, E]."""
    B, H = query.shape[:2]
    fmha = _fmha()
    fold = not isinstance(attn_bias, torch.Tensor) and _fold_heads(
        query, key, value, out, grad_out
    )
    if fold:
        to_k = _bhld_to_folded
        lse = logsumexp.reshape(B * H, 1, logsumexp.shape[-1])
    else:
        to_k = _bhld_to_bmhk
        lse = logsumexp
    dq, dk, dv = fmha.memory_efficient_attention_backward(
        to_k(grad_out),
        to_k(out),
        lse,
        to_k(query),
        to_k(key),
        to_k(value),
        attn_bias=attn_bias,
        scale=scale,
    )
    if fold:
        return tuple(_folded_to_bhld(g, B, H) for g in (dq, dk, dv))
    return _bmhk_to_bhld(dq), _bmhk_to_bhld(dk), _bmhk_to_bhld(dv)


# ---------------------------------------------------------------------------
# Flash forward / backward
# ---------------------------------------------------------------------------


def sdpa_flash_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    return_debug_mask: bool = False,
    *,
    scale: Optional[float] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    int,
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _validate_4d("flash_fwd query", query)

    if dropout_p > 0.0:
        return _native_flash_fwd(
            query,
            key,
            value,
            dropout_p,
            is_causal,
            return_debug_mask,
            scale=scale,
        )

    B, H, Lq, D = query.shape
    _, _, Lkv, _ = key.shape

    attn_bias = _flash_causal_bias(is_causal, Lq, Lkv)
    out_bhld, lse = _forward(query, key, value, attn_bias, scale)
    if lse is None:
        lse = torch.empty(B, H, 0, device=query.device, dtype=torch.float32)

    dev = query.device
    return (
        out_bhld,
        lse,
        None,  # cum_seq_q
        None,  # cum_seq_k
        Lq,
        Lkv,
        torch.zeros((), dtype=torch.int64, device=dev),
        torch.zeros((), dtype=torch.int64, device=dev),
        torch.empty(0, device=dev, dtype=query.dtype),
    )


def sdpa_flash_bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    cum_seq_q: Optional[torch.Tensor],
    cum_seq_k: Optional[torch.Tensor],
    max_q: int,
    max_k: int,
    dropout_p: float,
    is_causal: bool,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dropout_p > 0.0:
        return _native_flash_bwd(
            grad_out,
            query,
            key,
            value,
            out,
            logsumexp,
            cum_seq_q,
            cum_seq_k,
            max_q,
            max_k,
            dropout_p,
            is_causal,
            philox_seed,
            philox_offset,
            scale=scale,
        )

    Lq, Lkv = query.shape[2], key.shape[2]
    attn_bias = _flash_causal_bias(is_causal, Lq, Lkv)
    return _backward(grad_out, query, key, value, out, logsumexp, attn_bias, scale)


# ---------------------------------------------------------------------------
# Efficient forward / backward
# ---------------------------------------------------------------------------


def sdpa_efficient_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    compute_log_sumexp: bool,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_4d("efficient_fwd query", query)

    if dropout_p > 0.0:
        return _native_efficient_fwd(
            query,
            key,
            value,
            attn_bias,
            compute_log_sumexp,
            dropout_p,
            is_causal,
            scale=scale,
        )

    if is_causal and attn_bias is not None:
        raise NotImplementedError(
            "MSLK SDPA: is_causal=True with attn_bias is not supported"
        )

    B, H, Lq, D = query.shape
    _, _, Lkv, _ = key.shape

    bias = _efficient_causal_bias(is_causal, Lq, Lkv)
    if attn_bias is not None and bias is None:
        bias = attn_bias

    out_bhld, lse = _forward(query, key, value, bias, scale)
    if not compute_log_sumexp or lse is None:
        lse = torch.empty(B, H, 0, device=query.device, dtype=torch.float32)

    dev = query.device
    return (
        out_bhld,
        lse,
        torch.zeros((), dtype=torch.int64, device=dev),
        torch.zeros((), dtype=torch.int64, device=dev),
    )


def sdpa_efficient_bwd(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[torch.Tensor],
    out: torch.Tensor,
    logsumexp: torch.Tensor,
    philox_seed: torch.Tensor,
    philox_offset: torch.Tensor,
    dropout_p: float,
    grad_input_mask: list,
    is_causal: bool = False,
    *,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if dropout_p > 0.0:
        return _native_efficient_bwd(
            grad_out,
            query,
            key,
            value,
            attn_bias,
            out,
            logsumexp,
            philox_seed,
            philox_offset,
            dropout_p,
            grad_input_mask,
            is_causal,
            scale=scale,
        )

    if is_causal and attn_bias is not None:
        raise NotImplementedError(
            "MSLK SDPA: is_causal=True with attn_bias is not supported"
        )

    if grad_input_mask[3]:
        raise NotImplementedError("MSLK SDPA: bias gradient not supported")

    Lq, Lkv = query.shape[2], key.shape[2]
    bias = _efficient_causal_bias(is_causal, Lq, Lkv)
    if attn_bias is not None and bias is None:
        bias = attn_bias

    dq, dk, dv = _backward(grad_out, query, key, value, out, logsumexp, bias, scale)
    return dq, dk, dv, None


# ---------------------------------------------------------------------------
# Native fallbacks (dropout, unsupported configs)
# ---------------------------------------------------------------------------


def _native_flash_fwd(*args, **kwargs):
    return torch.ops.aten._scaled_dot_product_flash_attention(*args, **kwargs)


def _native_flash_bwd(*args, **kwargs):
    return torch.ops.aten._scaled_dot_product_flash_attention_backward(*args, **kwargs)


def _native_efficient_fwd(*args, **kwargs):
    return torch.ops.aten._scaled_dot_product_efficient_attention(*args, **kwargs)


def _native_efficient_bwd(*args, **kwargs):
    return torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        *args, **kwargs
    )


# ---------------------------------------------------------------------------
# Aten override
# ---------------------------------------------------------------------------

_aten_lib: Optional["torch.library.Library"] = None


def enable_aten_override() -> None:
    """Register MSLK's SDPA as the ROCm implementation of aten's SDPA ops.

    Only registers on ROCm (``torch.version.hip``). After this call,
    ``torch.nn.functional.scaled_dot_product_attention`` routes through
    MSLK's fmha kernels. Dropout falls back to the native kernel.
    """
    global _aten_lib
    if _aten_lib is not None:
        return

    if not getattr(torch.version, "hip", None):
        return

    lib = torch.library.Library("aten", "IMPL")
    lib.impl("_scaled_dot_product_flash_attention", sdpa_flash_fwd, "CUDA")
    lib.impl(
        "_scaled_dot_product_flash_attention_backward",
        sdpa_flash_bwd,
        "CUDA",
    )
    lib.impl(
        "_scaled_dot_product_efficient_attention",
        sdpa_efficient_fwd,
        "CUDA",
    )
    lib.impl(
        "_scaled_dot_product_efficient_attention_backward",
        sdpa_efficient_bwd,
        "CUDA",
    )
    _aten_lib = lib


def disable_aten_override() -> None:
    """Unregister MSLK's SDPA aten override, restoring native kernels."""
    global _aten_lib
    if _aten_lib is None:
        return
    _aten_lib._destroy()
    _aten_lib = None
