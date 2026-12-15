# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""
The Triton backend of the BF16 x INT4 _shuffled ops on ROCm.

The _shuffled ops take weights that preshuffle_i4 reordered for the FlyDSL
kernel (mslk/gemm/flydsl/bf16i4_gemm.py). Where FlyDSL cannot serve the op (it
is not opted into, or the GPU is not one it runs on), these entry points undo
the reorder into a temporary plain weight on every call and run the Triton
kernels that read plain weights. The unshuffle is a few torch ops over the
weight and its unpacked nibbles on every call, which matters most at decode,
where reading the weight is the work.
"""

import torch
from mslk.quantize.shuffle import unshuffle_int4_mfma

from .int4_gemm import matmul_bf16i4_rowwise, matmul_bf16i4_rowwise_batched
from .int4_grouped_gemm import matmul_bf16i4_rowwise_grouped


def matmul_bf16i4bf16_shuffled(
    X: torch.Tensor,
    W: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
) -> torch.Tensor:
    return matmul_bf16i4_rowwise(X, unshuffle_int4_mfma(W), w_scale_group, w_zero_group)


def matmul_bf16i4bf16_shuffled_batched(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp: torch.Tensor,
) -> torch.Tensor:
    # The Triton wrapper takes scales and zero points flat, [B * K/g, N]; the
    # op also accepts them stacked, [B, K/g, N].
    n = w_scale.shape[-1]
    return matmul_bf16i4_rowwise_batched(
        X, unshuffle_int4_mfma(WQ), w_scale.reshape(-1, n), w_zp.reshape(-1, n)
    )


def matmul_bf16i4bf16_shuffled_grouped(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
    M_sizes: torch.Tensor,
) -> torch.Tensor:
    return matmul_bf16i4_rowwise_grouped(
        X, unshuffle_int4_mfma(WQ), w_scale_group, w_zero_group, M_sizes
    )
