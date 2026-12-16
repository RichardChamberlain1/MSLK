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
is not opted into, or the GPU is not one it runs on), these entry points run
the Triton kernels, which read the reordered weight in place
(int4_mfma_reordered.py).
"""

import torch

from .int4_gemm import _matmul_bf16i4_rowwise, _matmul_bf16i4_rowwise_batched
from .int4_grouped_gemm_fused import _matmul_bf16i4_rowwise_grouped_fused


def matmul_bf16i4bf16_shuffled(
    X: torch.Tensor,
    W: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
) -> torch.Tensor:
    return _matmul_bf16i4_rowwise(X, W, w_scale_group, w_zero_group, w_reordered=True)


def matmul_bf16i4bf16_shuffled_batched(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp: torch.Tensor,
) -> torch.Tensor:
    # The Triton wrapper takes scales and zero points flat, [B * K/g, N]; the
    # op also accepts them stacked, [B, K/g, N].
    n = w_scale.shape[-1]
    return _matmul_bf16i4_rowwise_batched(
        X, WQ, w_scale.reshape(-1, n), w_zp.reshape(-1, n), w_reordered=True
    )


def matmul_bf16i4bf16_shuffled_grouped(
    X: torch.Tensor,
    WQ: torch.Tensor,
    w_scale_group: torch.Tensor,
    w_zero_group: torch.Tensor,
    M_sizes: torch.Tensor,
) -> torch.Tensor:
    return _matmul_bf16i4_rowwise_grouped_fused(
        X, WQ, w_scale_group, w_zero_group, M_sizes, w_reordered=True
    )
