# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The C++ f8f8bf16_rowwise_grouped_mm, as native callers get it.

Built with MSLK_FLYDSL_NATIVE, mslk.so serves it with FlyDSL kernels exported
ahead of time, and with CK for any problem none of them serves.
MSLK_GROUPED_MM_BACKEND forces one or the other. The private op
_f8f8bf16_rowwise_grouped_mm_native, which only such a build registers, reaches
that C++ function from here; the public op is served by the Python FlyDSL path
instead.
"""

import os
import unittest
from unittest import mock

import mslk.gemm  # noqa: F401
import torch
from mslk.gemm.flydsl import grouped_dispatch
from mslk.testing.device import skipUnlessGfxArch, skipUnlessRocm
from parameterized import parameterized


def _inputs(group_rows, n, k, seed=0):
    torch.manual_seed(seed)
    device = torch.accelerator.current_accelerator()
    g, m = len(group_rows), sum(group_rows)
    fp8 = torch.float8_e4m3fn
    xq = (torch.randn(m, k, device=device) * 0.5).to(fp8)
    wq = (torch.randn(g, n, k, device=device) * 0.5).to(fp8)
    x_scale = torch.rand(m, device=device) + 0.5
    w_scale = torch.rand(g, n, device=device) + 0.5
    offsets = torch.tensor(group_rows, device=device).cumsum(0).to(torch.int32)
    return xq, wq, x_scale, w_scale, offsets


def _native(backend, xq, wq, x_scale, w_scale, offsets, out_shape):
    out = torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device=xq.device)
    with mock.patch.dict(os.environ, {"MSLK_GROUPED_MM_BACKEND": backend}):
        torch.ops.mslk._f8f8bf16_rowwise_grouped_mm_native(
            xq, wq, x_scale, w_scale, offsets, out
        )
    return out


def _python_flydsl(xq, wq, x_scale, w_scale, offsets):
    """The Python path's kernel for the tile the native build exports."""
    m, k = xq.shape
    g, n, _ = wq.shape
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=xq.device)
    grouped_dispatch.launch(
        xq,
        wq,
        x_scale,
        w_scale,
        offsets,
        out,
        m,
        n,
        k,
        g,
        False,
        "row",
        layout="offsets",
        runtime_shape=True,
        **grouped_dispatch.DEFAULT_TILE,
    )
    return out


def _reference(xq, wq, x_scale, w_scale, offsets):
    out = torch.zeros(xq.shape[0], wq.shape[1], device=xq.device)
    start = 0
    for g, end in enumerate(offsets.tolist()):
        a = xq[start:end].float() * x_scale[start:end, None]
        out[start:end] = a @ (wq[g].float() * w_scale[g][:, None]).T
        start = end
    return out


@skipUnlessRocm()
@skipUnlessGfxArch("gfx950")
@unittest.skipUnless(
    hasattr(torch.ops.mslk, "_f8f8bf16_rowwise_grouped_mm_native"),
    "mslk.so was built without MSLK_FLYDSL_NATIVE",
)
class FlyDSLNativeGroupedMmTest(unittest.TestCase):
    # (group rows, N, K): uneven groups with an empty one, K a whole number of
    # tiles and K ending mid-tile.
    SERVED = [
        ([100, 0, 37, 163], 256, 512),
        ([1, 250, 129], 384, 528),
        ([512, 512, 512, 512], 2048, 1024),
    ]

    @parameterized.expand(SERVED)
    def test_matches_python_path(self, group_rows, n, k) -> None:
        inputs = _inputs(group_rows, n, k)
        native = _native("flydsl", *inputs, (sum(group_rows), n))
        python = _python_flydsl(*inputs)
        self.assertTrue(torch.equal(native, python))

    @parameterized.expand(SERVED)
    def test_matches_ck(self, group_rows, n, k) -> None:
        inputs = _inputs(group_rows, n, k)
        out_shape = (sum(group_rows), n)
        flydsl = _native("flydsl", *inputs, out_shape)
        ck = _native("ck", *inputs, out_shape)
        ref = _reference(*inputs)
        torch.testing.assert_close(flydsl.float(), ref, atol=0.5, rtol=1e-2)
        torch.testing.assert_close(flydsl, ck, atol=0.5, rtol=1e-2)

    def test_auto_prefers_flydsl(self) -> None:
        inputs = _inputs([64, 192], 256, 512)
        auto = _native("auto", *inputs, (256, 256))
        self.assertTrue(torch.equal(auto, _native("flydsl", *inputs, (256, 256))))

    def test_falls_back_to_ck(self) -> None:
        # N ending mid-tile needs a kernel that masks along N, which is not
        # exported, so CK serves it.
        inputs = _inputs([64, 192], 200, 512)
        auto = _native("auto", *inputs, (256, 200))
        self.assertTrue(torch.equal(auto, _native("ck", *inputs, (256, 200))))
        with self.assertRaisesRegex(RuntimeError, "MSLK_GROUPED_MM_BACKEND=flydsl"):
            _native("flydsl", *inputs, (256, 200))

    @parameterized.expand(
        [
            (backend, dtype)
            for backend in ("auto", "ck")
            for dtype in (torch.float8_e4m3fnuz, torch.uint8)
        ]
    )
    def test_rejects_non_native_fp8(self, backend, dtype) -> None:
        # The bytes would be read as e4m3fn whatever the dtype says, so both
        # backends refuse rather than compute a wrong result.
        xq, wq, x_scale, w_scale, offsets = _inputs([64], 256, 512)
        with self.assertRaisesRegex(RuntimeError, "must be"):
            _native(
                backend,
                xq.view(dtype),
                wq.view(dtype),
                x_scale,
                w_scale,
                offsets,
                (64, 256),
            )

    def test_rejects_unknown_backend(self) -> None:
        inputs = _inputs([64], 256, 512)
        with self.assertRaisesRegex(RuntimeError, "must be auto, flydsl or ck"):
            _native("cutlass", *inputs, (64, 256))


if __name__ == "__main__":
    unittest.main()
