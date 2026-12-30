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

Where MSLK_FLYDSL_NATIVE_DIR names the library installed on its own (the
flydsl_native install component), the at::Tensor wrapper it ships is also built
as a build without MSLK's sources would build it, and checked the same way.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import mslk.gemm  # noqa: F401
import torch
from mslk.gemm.flydsl import fp8_rowwise_grouped_gemm, grouped_dispatch
from mslk.testing.device import skipUnlessGfxArch, skipUnlessRocm
from mslk.utils.device import supports_float8_fnuz
from parameterized import parameterized


def _native_fp8():
    return torch.float8_e4m3fnuz if supports_float8_fnuz() else torch.float8_e4m3fn


def _inputs(layout, G, M, N, K, groups=None, device=None, seed=0):
    """Operands and the output shape of one problem, in the torch-native
    grouped mm's terms: for the axis the groups divide (M for 2d3d, N for 3d2d,
    K for 2d2d) ``groups`` gives each group's size, and the total replaces the
    argument."""
    torch.manual_seed(seed)
    device = device or torch.accelerator.current_accelerator()
    fp8 = _native_fp8()

    def q(*shape):
        return (torch.randn(*shape) * 0.5).to(fp8).to(device)

    def s(*shape):
        return (torch.rand(*shape) + 0.5).to(device)

    def offs():
        return torch.tensor(groups).cumsum(0).to(torch.int32).to(device)

    if layout == "2d3d":
        M = sum(groups)
        return (q(M, K), q(G, N, K), s(M), s(G, N), offs()), (M, N)
    if layout == "3d3d":
        return (q(G, M, K), q(G, N, K), s(G, M), s(G, N), None), (G, M, N)
    if layout == "3d2d":
        N = sum(groups)
        return (q(G, M, K), q(N, K), s(G, M), s(N), offs()), (M, N)
    K = sum(groups)
    return (q(M, K), q(N, K), s(G * M), s(G * N), offs()), (G, M, N)


def _empty_out(out_shape, device):
    # NaN, so outputs left unwritten show up.
    return torch.full(out_shape, float("nan"), dtype=torch.bfloat16, device=device)


def _native(backend, args, out_shape):
    out = _empty_out(out_shape, args[0].device)
    with mock.patch.dict(os.environ, {"MSLK_GROUPED_MM_BACKEND": backend}):
        torch.ops.mslk._f8f8bf16_rowwise_grouped_mm_native(*args, out)
    return out


def _python_flydsl(args, out_shape):
    """The Python path, compiling the kernel as the native library exports it:
    N, K and the group count left to runtime, and the tile the shared table
    picks, which the Python path uses whenever it is not autotuning."""
    out = _empty_out(out_shape, args[0].device)
    dispatch = grouped_dispatch.dispatch

    def runtime_dispatch(*a, **kw):
        return dispatch(*a, runtime_shape=True, **kw)

    with mock.patch.object(grouped_dispatch, "dispatch", runtime_dispatch):
        with mock.patch.dict(os.environ, {"MSLK_AUTOTUNE_ENABLE": "0"}):
            fp8_rowwise_grouped_gemm.matmul_f8f8bf16_rowwise_grouped_mm(*args, out)
    return out


def _reference(layout, args, out_shape):
    """FP32 result; outputs no group writes stay NaN, as the kernels leave them."""
    xq, wq, xs, ws, offsets = args
    if layout == "3d3d":
        a = xq.float() * xs[..., None]
        return a @ (wq.float() * ws[..., None]).transpose(1, 2)
    out = torch.full(out_shape, float("nan"), device=xq.device)
    ends = offsets.tolist()
    for g, (lo, hi) in enumerate(zip([0] + ends[:-1], ends)):
        if lo == hi:
            continue
        if layout == "2d3d":
            a = xq[lo:hi].float() * xs[lo:hi, None]
            out[lo:hi] = a @ (wq[g].float() * ws[g][:, None]).T
        elif layout == "3d2d":
            a = xq[g].float() * xs[g][:, None]
            out[:, lo:hi] = a @ (wq[lo:hi].float() * ws[lo:hi, None]).T
        else:
            M, N = out_shape[1:]
            a = xq[:, lo:hi].float() * xs.view(-1, M)[g][:, None]
            b = wq[:, lo:hi].float() * ws.view(-1, N)[g][:, None]
            out[g] = a @ b.T
    return out


def _bits(t):
    # Compares NaNs too, which torch.equal treats as unequal.
    return t.view(torch.int16)


# (name, layout, G, M, N, K, groups): every layout, N and K both whole tiles and
# not, uneven groups with an empty one where the layout has groups to vary, and
# shapes the tile table lists exactly as well as ones it does not.
SERVED = [
    ("2d3d_tiles", "2d3d", 4, 0, 256, 512, [100, 0, 37, 163]),
    ("2d3d_padded", "2d3d", 3, 0, 200, 528, [1, 250, 129]),
    ("2d3d_table_128", "2d3d", 8, 0, 2048, 7168, [128] * 8),
    ("2d3d_table_512", "2d3d", 8, 0, 2048, 7168, [512] * 8),
    ("3d3d_tiles", "3d3d", 3, 50, 256, 512, None),
    ("3d3d_padded", "3d3d", 2, 33, 136, 272, None),
    ("3d2d_tiles", "3d2d", 3, 40, 0, 512, [256, 0, 256]),
    ("3d2d_padded", "3d2d", 3, 40, 0, 272, [64, 0, 136]),
    ("2d2d_tiles", "2d2d", 2, 64, 256, 0, [256, 256]),
    ("2d2d_padded", "2d2d", 3, 72, 200, 0, [128, 0, 96]),
]


def _run_fresh(function, **env):
    """Runs one of this module's functions in a fresh Python process; returns
    the completed process."""
    test_dir = os.path.dirname(os.path.abspath(__file__))
    script = f"import sys; sys.path.insert(0, {test_dir!r}); "
    script += f"import flydsl_native_grouped_mm_test as t; t.{function}()"
    return subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, **env),
        capture_output=True,
        text=True,
    )


def _capture_first_call():
    """Captures the process's first launch of the native op in a CUDA graph,
    replays it, and exits 0 if the replay matches an eager call."""
    args, shape = _inputs("2d3d", 4, 0, 256, 512, [100, 0, 37, 163])
    out = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    op = torch.ops.mslk._f8f8bf16_rowwise_grouped_mm_native
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*args, out)
    graph.replay()
    eager = torch.zeros_like(out)
    op(*args, eager)
    torch.cuda.synchronize()
    sys.exit(0 if torch.equal(out, eager) and out.abs().sum() > 0 else 1)


_STANDALONE_BINDING = """
#include <torch/extension.h>
#include <mslk/gemm/gemm_torch.h>

at::Tensor run(
    at::Tensor a,
    at::Tensor b,
    at::Tensor sa,
    at::Tensor sb,
    std::optional<at::Tensor> offsets,
    at::Tensor out) {
  return mslk::gemm::f8f8bf16_rowwise_grouped_mm(a, b, sa, sb, offsets, out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
}
"""


def _standalone_matches_python_path():
    """Builds the installed wrapper as a build without MSLK's sources would and
    exits 0 if it matches the Python path bitwise on every SERVED problem."""
    from torch.utils import cpp_extension

    root = os.environ["MSLK_FLYDSL_NATIVE_DIR"]
    rocm = os.environ.get("ROCM_PATH") or cpp_extension.ROCM_HOME or "/opt/rocm"
    binding = os.path.join(tempfile.mkdtemp(), "binding.cpp")
    with open(binding, "w") as f:
        f.write(_STANDALONE_BINDING)
    ext = cpp_extension.load(
        name="mslk_flydsl_native_standalone",
        sources=[
            binding,
            os.path.join(root, "src", "fp8_rowwise_grouped_mm_torch.cpp"),
        ],
        extra_include_paths=[
            os.path.join(root, "include"),
            os.path.join(rocm, "include"),
        ],
        extra_cflags=["-DMSLK_FLYDSL_NATIVE_STANDALONE", "-DUSE_ROCM", "-std=c++20"],
        extra_ldflags=[
            os.path.join(root, "lib", "libmslk_flydsl_native.a"),
            f"-L{os.path.join(rocm, 'lib')}",
            "-lamdhip64",
            "-ldl",
        ],
    )
    failed = []
    for name, layout, G, M, N, K, groups in SERVED:
        args, shape = _inputs(layout, G, M, N, K, groups)
        out = _empty_out(shape, args[0].device)
        ext.run(*args, out)
        if not torch.equal(_bits(out), _bits(_python_flydsl(args, shape))):
            failed.append(name)
    print("mismatched:", failed)
    sys.exit(1 if failed else 0)


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942", "gfx950")
@unittest.skipUnless(
    hasattr(torch.ops.mslk, "_f8f8bf16_rowwise_grouped_mm_native"),
    "mslk.so was built without MSLK_FLYDSL_NATIVE",
)
class FlyDSLNativeGroupedMmTest(unittest.TestCase):
    @parameterized.expand(SERVED)
    def test_matches_python_path(self, _, layout, G, M, N, K, groups) -> None:
        args, out_shape = _inputs(layout, G, M, N, K, groups)
        native = _native("flydsl", args, out_shape)
        python = _python_flydsl(args, out_shape)
        self.assertTrue(torch.equal(_bits(native), _bits(python)))

    @parameterized.expand(SERVED)
    def test_matches_ck_and_reference(self, _, layout, G, M, N, K, groups) -> None:
        args, out_shape = _inputs(layout, G, M, N, K, groups)
        flydsl = _native("flydsl", args, out_shape)
        ck = _native("ck", args, out_shape)
        ref = _reference(layout, args, out_shape)
        close = dict(atol=0.5, rtol=1e-2, equal_nan=True)
        torch.testing.assert_close(flydsl.float(), ref, **close)
        torch.testing.assert_close(flydsl, ck, **close)

    def test_auto_prefers_flydsl(self) -> None:
        args, out_shape = _inputs("2d3d", 2, 0, 256, 512, [64, 192])
        auto = _native("auto", args, out_shape)
        self.assertTrue(torch.equal(auto, _native("flydsl", args, out_shape)))

    def test_falls_back_to_ck(self) -> None:
        # Even a masked tail has to reach a 16-byte load, which K 520 does not,
        # so no exported kernel serves it and CK does.
        args, out_shape = _inputs("2d3d", 2, 0, 256, 520, [64, 192])
        auto = _native("auto", args, out_shape)
        self.assertTrue(torch.equal(auto, _native("ck", args, out_shape)))
        with self.assertRaisesRegex(RuntimeError, "MSLK_GROUPED_MM_BACKEND=flydsl"):
            _native("flydsl", args, out_shape)

    @parameterized.expand(
        [
            (backend, dtype)
            for backend in ("auto", "ck")
            for dtype in ("other_fp8", torch.uint8)
        ]
    )
    def test_rejects_non_native_fp8(self, backend, dtype) -> None:
        # The bytes would be read in the GPU's own FP8 format whatever the dtype
        # says, so both backends refuse rather than compute a wrong result.
        if dtype == "other_fp8":
            native = _native_fp8()
            dtype = {
                torch.float8_e4m3fn: torch.float8_e4m3fnuz,
                torch.float8_e4m3fnuz: torch.float8_e4m3fn,
            }[native]
        (xq, wq, *rest), out_shape = _inputs("2d3d", 1, 0, 256, 512, [64])
        with self.assertRaisesRegex(RuntimeError, "must be"):
            _native(backend, (xq.view(dtype), wq.view(dtype), *rest), out_shape)

    def test_rejects_unknown_backend(self) -> None:
        args, out_shape = _inputs("2d3d", 1, 0, 256, 512, [64])
        with self.assertRaisesRegex(RuntimeError, "must be auto, flydsl or ck"):
            _native("cutlass", args, out_shape)

    @unittest.skipUnless(torch.cuda.device_count() > 1, "needs two GPUs")
    def test_operands_on_another_gpu(self) -> None:
        # The operands' GPU is used whatever GPU is current, and the kernels
        # are loaded on it at its first launch there.
        args0, out_shape = _inputs("2d3d", 4, 0, 256, 512, [100, 0, 37, 163])
        args1 = tuple(a.to("cuda:1") for a in args0)
        with torch.cuda.device(0):
            on1 = _native("flydsl", args1, out_shape)
        self.assertEqual(on1.device, torch.device("cuda:1"))
        on0 = _native("flydsl", args0, out_shape)
        self.assertTrue(torch.equal(_bits(on1.cpu()), _bits(on0.cpu())))

    def test_first_call_inside_graph_capture(self) -> None:
        # In a fresh process, so the capture holds the very first launch,
        # which loads the kernel onto the GPU.
        result = _run_fresh("_capture_first_call", MSLK_GROUPED_MM_BACKEND="flydsl")
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


_STANDALONE_DIR = os.environ.get("MSLK_FLYDSL_NATIVE_DIR", "")


@skipUnlessRocm()
@skipUnlessGfxArch("gfx942", "gfx950")
@unittest.skipUnless(
    os.path.exists(os.path.join(_STANDALONE_DIR, "lib", "libmslk_flydsl_native.a")),
    "MSLK_FLYDSL_NATIVE_DIR does not name an installed native library",
)
class FlyDSLNativeStandaloneTest(unittest.TestCase):
    """The installed library's at::Tensor wrapper, built and run as a build
    without MSLK's sources would: compiled from the shipped source against this
    PyTorch, in a process that loads no mslk.so."""

    def test_matches_python_path(self) -> None:
        result = _run_fresh("_standalone_matches_python_path", MSLK_PYTHON_ONLY="1")
        self.assertEqual(
            result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:]
        )


if __name__ == "__main__":
    unittest.main()
