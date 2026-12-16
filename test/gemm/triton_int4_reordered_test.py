# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The Triton BF16 x INT4 kernels on a weight preshuffle_int4_mfma reordered,
read in place (mslk/gemm/triton/int4_mfma_reordered.py)."""

import unittest

import torch
import triton  # @manual
import triton.language as tl  # @manual
from mslk.gemm.triton.int4_gemm import (
    _matmul_bf16i4_rowwise,
    _matmul_bf16i4_rowwise_batched,
    matmul_bf16i4_rowwise,
    matmul_bf16i4_rowwise_batched,
)
from mslk.gemm.triton.int4_grouped_gemm_fused import (
    _matmul_bf16i4_rowwise_grouped_fused,
    matmul_bf16i4_rowwise_grouped_fused,
)
from mslk.gemm.triton.int4_mfma_reordered import (
    low_nibble_k,
    split_activations_by_nibble,
    weight_tile_offsets,
)
from mslk.quantize.shuffle import int4_row_quantize_zp, pack_int4, preshuffle_int4_mfma
from mslk.testing.device import skipUnlessRocm
from parameterized import parameterized

# Plain-weight Triton against the same kernel on the reordered weight: equal up
# to the order of the K sum, then bf16 rounding of the output.
ATOL = 1e-3
RTOL = 1.6e-2


def reference_low_nibble_k(j: int) -> int:
    """k of the low nibble of logical byte j, written out from the layout."""
    window, in_window = divmod(j, 64)
    dword_half, rest = divmod(in_window, 32)
    lane_group, rest = divmod(rest, 8)
    dword_low, byte = divmod(rest, 4)
    return 128 * window + 64 * dword_half + 32 * dword_low + 8 * lane_group + byte


@triton.jit
def _read_reordered_kernel(
    W_ptr, bytes_ptr, low_k_ptr, N, K2, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    """Every logical byte of a reordered [N, K2] weight, read at the kernels'
    offsets, into bytes [N, K2]; and low_nibble_k of every logical byte."""
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k2 = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (offs_n[:, None] < N) & (offs_k2[None, :] < K2)
    offsets = weight_tile_offsets(
        offs_n, tl.program_id(1) * BLOCK_K, K2, 0, 0, True, BLOCK_K
    )
    values = tl.load(W_ptr + offsets, mask=mask, other=0)
    tl.store(bytes_ptr + offs_n[:, None] * K2 + offs_k2[None, :], values, mask=mask)
    if tl.program_id(0) == 0:
        tl.store(low_k_ptr + offs_k2, low_nibble_k(offs_k2), mask=offs_k2 < K2)


def quantized_weight(n: int, k: int, group_size: int, scale_dtype: torch.dtype):
    """Plain packed INT4 weight [n, k/2] with scales and zero points [k/g, n]."""
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.01
    wq, scale, zero = int4_row_quantize_zp(w, group_size)
    return pack_int4(wq).contiguous(), scale.to(scale_dtype), zero.to(scale_dtype)


@skipUnlessRocm()
class Int4ReorderedLayoutTest(unittest.TestCase):
    @parameterized.expand([(32, 128), (48, 192), (80, 6656), (16, 320)])
    def test_offsets_find_each_k_in_the_reordered_weight(self, n: int, k: int) -> None:
        torch.manual_seed(0)
        nibbles = torch.randint(0, 16, (n, k), dtype=torch.uint8, device="cuda")
        plain = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).view(torch.int8)
        k2 = k // 2
        read = torch.empty((n, k2), dtype=torch.int8, device="cuda")
        low_k = torch.empty(k2, dtype=torch.int32, device="cuda")
        grid = (triton.cdiv(n, 16), triton.cdiv(k2, 32))
        _read_reordered_kernel[grid](
            preshuffle_int4_mfma(plain), read, low_k, n, k2, BLOCK_N=16, BLOCK_K=32
        )

        expected_low_k = torch.tensor(
            [reference_low_nibble_k(j) for j in range(k2)], device="cuda"
        )
        self.assertTrue(torch.equal(low_k.long(), expected_low_k))
        read = read.view(torch.uint8)
        self.assertTrue(torch.equal(read & 0xF, nibbles[:, expected_low_k]))
        self.assertTrue(torch.equal(read >> 4, nibbles[:, expected_low_k + 4]))

    @parameterized.expand([(128,), (192,), (6656,), (64,)])
    def test_split_activations_follow_the_logical_bytes(self, k: int) -> None:
        x = torch.randn(5, k, dtype=torch.bfloat16, device="cuda")
        low, high = split_activations_by_nibble(x)
        low_k = torch.tensor(
            [reference_low_nibble_k(j) for j in range(k // 2)], device="cuda"
        )
        self.assertTrue(torch.equal(low, x[:, low_k]))
        self.assertTrue(torch.equal(high, x[:, low_k + 4]))


@skipUnlessRocm()
class Int4ReorderedGemmTest(unittest.TestCase):
    @parameterized.expand(
        [
            (f"M{m}_N{n}_K{k}_g{g}_{str(dtype).split('.')[-1]}", m, n, k, g, dtype)
            for m, n, k, g in (
                (1, 13312, 6656, 128),
                (3, 80, 192, 64),
                (17, 48, 320, 64),
                (2048, 256, 1024, 256),
                (16, 512, 1024, 128),
            )
            for dtype in (torch.bfloat16, torch.float32)
        ]
    )
    def test_rowwise_matches_the_plain_weight(
        self, _name: str, m: int, n: int, k: int, group_size: int, dtype: torch.dtype
    ) -> None:
        torch.manual_seed(0)
        wq, scale, zero = quantized_weight(n, k, group_size, dtype)
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
        y = _matmul_bf16i4_rowwise(
            x, preshuffle_int4_mfma(wq), scale, zero, w_reordered=True
        )
        torch.testing.assert_close(
            y, matmul_bf16i4_rowwise(x, wq, scale, zero), atol=ATOL, rtol=RTOL
        )

    def test_batched_matches_the_plain_weight(self) -> None:
        torch.manual_seed(0)
        batch, m, n, k = 2, 9, 96, 320
        parts = [quantized_weight(n, k, 64, torch.bfloat16) for _ in range(batch)]
        wq = torch.stack([p[0] for p in parts])
        scale = torch.cat([p[1] for p in parts])
        zero = torch.cat([p[2] for p in parts])
        x = torch.randn(batch, m, k, dtype=torch.bfloat16, device="cuda") * 0.1
        y = _matmul_bf16i4_rowwise_batched(
            x, preshuffle_int4_mfma(wq), scale, zero, w_reordered=True
        )
        torch.testing.assert_close(
            y, matmul_bf16i4_rowwise_batched(x, wq, scale, zero), atol=ATOL, rtol=RTOL
        )

    @parameterized.expand([("k1024", 1024, 128), ("half_window_k320", 320, 64)])
    def test_grouped_matches_the_plain_weight(
        self, _name: str, k: int, group_size: int
    ) -> None:
        torch.manual_seed(0)
        n, m_sizes = 80, (0, 5, 17)
        parts = [quantized_weight(n, k, group_size, torch.bfloat16) for _ in m_sizes]
        wq = torch.stack([p[0] for p in parts])
        scale = torch.stack([p[1] for p in parts])
        zero = torch.stack([p[2] for p in parts])
        x = torch.randn(sum(m_sizes), k, dtype=torch.bfloat16, device="cuda") * 0.1
        sizes = torch.tensor(m_sizes, dtype=torch.int64, device="cuda")
        y = _matmul_bf16i4_rowwise_grouped_fused(
            x, preshuffle_int4_mfma(wq), scale, zero, sizes, w_reordered=True
        )
        torch.testing.assert_close(
            y,
            matmul_bf16i4_rowwise_grouped_fused(x, wq, scale, zero, sizes),
            atol=ATOL,
            rtol=RTOL,
        )

    def test_a_strided_reordered_weight_matches_the_plain_weight(self) -> None:
        # A view whose rows are padded: the reordered addressing ignores W's
        # strides, so the wrappers must hand the kernels a contiguous copy.
        torch.manual_seed(0)
        m, n, k, group_size = 5, 32, 256, 64
        row_padding_bytes = 64
        wq, scale, zero = quantized_weight(n, k, group_size, torch.bfloat16)
        reordered = preshuffle_int4_mfma(wq)
        padded_rows = torch.zeros(
            n, k // 2 + row_padding_bytes, dtype=torch.int8, device="cuda"
        )
        padded_rows[:, : k // 2] = reordered
        strided = padded_rows[:, : k // 2]
        self.assertFalse(strided.is_contiguous())
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") * 0.1
        y = _matmul_bf16i4_rowwise(x, strided, scale, zero, w_reordered=True)
        torch.testing.assert_close(
            y, matmul_bf16i4_rowwise(x, wq, scale, zero), atol=ATOL, rtol=RTOL
        )

        m_sizes = (3, 4)
        group_count = len(m_sizes)
        padded_groups = torch.zeros(
            group_count, n, k // 2 + row_padding_bytes, dtype=torch.int8, device="cuda"
        )
        padded_groups[:, :, : k // 2] = reordered
        strided_groups = padded_groups[:, :, : k // 2]
        stacked_scale = scale.expand(group_count, *scale.shape).contiguous()
        stacked_zero = zero.expand(group_count, *zero.shape).contiguous()
        x = torch.randn(sum(m_sizes), k, dtype=torch.bfloat16, device="cuda") * 0.1
        sizes = torch.tensor(m_sizes, dtype=torch.int64, device="cuda")
        y = _matmul_bf16i4_rowwise_grouped_fused(
            x, strided_groups, stacked_scale, stacked_zero, sizes, w_reordered=True
        )
        plain_groups = wq.expand(group_count, *wq.shape).contiguous()
        torch.testing.assert_close(
            y,
            matmul_bf16i4_rowwise_grouped_fused(
                x, plain_groups, stacked_scale, stacked_zero, sizes
            ),
            atol=ATOL,
            rtol=RTOL,
        )


if __name__ == "__main__":
    unittest.main()
