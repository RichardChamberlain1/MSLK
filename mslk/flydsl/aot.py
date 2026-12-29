# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Ahead-of-time (AOT) pre-compilation for FlyDSL kernels.

Builds FlyDSL's on-disk cache for selected kernels in selected
configurations so the front-end compile is skipped at runtime. Each
config is compiled under ``COMPILE_ONLY=1`` into
``FLYDSL_RUNTIME_CACHE_DIR``; at runtime FlyDSL loads from that cache and
falls back to JIT on a miss. The cache stores lowered IR rather than a
standalone binary, so FlyDSL remains a runtime dependency.

AOT-eligible kernel modules declare what to pre-compile via three
attributes:
  - ``AOT_CONFIGS``: list of config dicts (kernel-specific params).
  - ``AOT_ARCHS``: list of gfx arch strings to build for.
  - ``compile_aot_config(config, arch)``: compile one config for one arch
    (under FakeTensorMode; no GPU tensors needed).

The native mode (``--native-out``) serves callers with no Python instead. It
exports selected kernels with FlyDSL's ``export_to_c``, each a relocatable
object holding the launcher, the GPU code and the small HIP runtime that loads
it, and writes the C++ table through which csrc/flydsl_native/ picks among
them. The build runs it when ``MSLK_FLYDSL_NATIVE`` is on; FlyDSL is needed to
build then, but not to run what it builds. Kernel modules taking part expose
``native_ops()``, returning a list of `NativeOp`.
"""

import importlib
import json
import multiprocessing as mp
import os
import subprocess
import tempfile
from concurrent.futures import as_completed, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from mslk.flydsl.common import _BUNDLED_AOT_CACHE

# Module paths of AOT-eligible FlyDSL kernel modules. Each must expose
# AOT_CONFIGS, AOT_ARCHS, and compile_aot_config(config, arch).
_AOT_KERNEL_MODULES: List[str] = [
    "mslk.attention.flydsl.decode.pa_decode_dense",
    "mslk.attention.flydsl.decode.pa_decode_reduce",
    "mslk.attention.flydsl.decode.pa_decode_fp8",
]

# Module paths of kernel modules exported for native callers. Each must expose
# native_ops().
_NATIVE_KERNEL_MODULES: List[str] = [
    "mslk.gemm.flydsl.grouped_dispatch",
]

_DEFAULT_MAX_WORKERS: int = 64

# Native exports compile about a second each, and every worker first spends
# about as long again importing torch on many cores, so a few workers finish
# as soon as many and use a fraction of the CPU.
_NATIVE_DEFAULT_MAX_WORKERS: int = 8


@contextmanager
def _compile_only_env(cache_dir: str) -> Iterator[None]:
    prev_compile = os.environ.get("COMPILE_ONLY")
    prev_cache = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    os.environ["COMPILE_ONLY"] = "1"
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = cache_dir
    try:
        yield
    finally:
        for name, prev in (
            ("COMPILE_ONLY", prev_compile),
            ("FLYDSL_RUNTIME_CACHE_DIR", prev_cache),
        ):
            if prev is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prev


def _affinity_aware_cpu_count() -> int:
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except (AttributeError, OSError):
        return max(os.cpu_count() or 1, 1)


def _resolve_max_workers(num_jobs: int, cap: int = _DEFAULT_MAX_WORKERS) -> int:
    env = os.environ.get("MSLK_FLYDSL_AOT_WORKERS")
    if env is not None:
        workers = max(int(env), 1)
    else:
        workers = min(_affinity_aware_cpu_count(), cap)
    return max(min(workers, num_jobs), 1)


def collect_aot_jobs() -> List[Tuple[str, Dict[str, Any], str]]:
    """Collect (module_path, config, arch) jobs from registered kernels."""
    jobs: List[Tuple[str, Dict[str, Any], str]] = []
    for module_path in _AOT_KERNEL_MODULES:
        mod = importlib.import_module(module_path)
        for arch in mod.AOT_ARCHS:
            for config in mod.AOT_CONFIGS:
                jobs.append((module_path, config, arch))
    return jobs


def _compile_one(module_path: str, config: Dict[str, Any], arch: str) -> bool:
    """Worker: compile one config for one arch. Runs in a child process."""
    mod = importlib.import_module(module_path)
    mod.compile_aot_config(config, arch)
    return True


def compile_aot(cache_dir: str) -> None:
    """Pre-compile all registered FlyDSL kernel configs into ``cache_dir``.

    Raises ``RuntimeError`` if any job fails.
    """
    os.makedirs(cache_dir, exist_ok=True)
    jobs = collect_aot_jobs()
    if not jobs:
        print("[mslk] FlyDSL AOT: no kernels to compile, skipping")
        return

    max_workers = _resolve_max_workers(len(jobs))
    print(
        f"[mslk] FlyDSL AOT: {len(jobs)} jobs, {max_workers} worker processes "
        f"(cache: {cache_dir})"
    )

    errors: List[str] = []
    # Use spawn: workers compile FlyDSL kernels which touch CUDA, and forking
    # a parent that has already initialized CUDA breaks re-initialization.
    with _compile_only_env(cache_dir):
        with ProcessPoolExecutor(
            max_workers=max_workers, mp_context=mp.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(_compile_one, module_path, config, arch): (
                    module_path,
                    config,
                    arch,
                )
                for module_path, config, arch in jobs
            }
            for done, future in enumerate(as_completed(futures), 1):
                module_path, config, arch = futures[future]
                label = f"{module_path} {config} arch={arch}"
                try:
                    future.result()
                    print(f"  [OK] {done}/{len(jobs)} {label}")
                except Exception as e:
                    errors.append(f"{label}: {e}")
                    print(f"  [FAIL] {done}/{len(jobs)} {label}: {e}")

    if errors:
        raise RuntimeError(
            f"FlyDSL AOT failed for {len(errors)}/{len(jobs)} jobs: "
            + "; ".join(errors[:10])
        )


@dataclass(frozen=True)
class NativeOp:
    """One op's kernels as exported for native callers.

    ``name`` ties the op to its hand-written C++ in csrc/flydsl_native/: the
    generated table includes ``<name>_variants.h`` and defines ``variants()``
    in namespace ``mslk::flydsl_native::<name>``.

    ``variants(arch)`` lists the kernels to export for ``arch``, as dicts of the
    op's own choosing. ``label(variant)`` names one by what tells it apart from
    the others, as a C identifier fragment; the exported symbol is
    ``mslk_flydsl_<name>_<arch>_<label>``, so two variants with one label are
    rejected as the same kernel exported twice.
    ``export(variant, out_dir, symbol)`` compiles one, for the architecture in
    ``FLYDSL_GPU_ARCH``, and writes ``<symbol>.o`` and ``<symbol>.h`` with
    ``export_to_c``. ``row(variant, arch, symbol)`` returns its entry in the C++
    table, an initializer of the header's ``Variant``. ``tables()`` returns any
    further C++ definitions the op's header declares, written into its namespace
    once.
    """

    name: str
    archs: Sequence[str]
    variants: Callable[[str], Sequence[Dict[str, Any]]]
    label: Callable[[Dict[str, Any]], str]
    export: Callable[[Dict[str, Any], str, str], None]
    row: Callable[[Dict[str, Any], str, str], str]
    tables: Callable[[], str] = lambda: ""


@contextmanager
def _env(**values: str) -> Iterator[None]:
    """Set environment variables for the duration, which spawned workers inherit."""
    prev = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in prev.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def collect_native_ops() -> List[Tuple[str, NativeOp]]:
    """Collect (module_path, op) for every native op the kernel modules declare."""
    return [
        (module_path, op)
        for module_path in _NATIVE_KERNEL_MODULES
        for op in importlib.import_module(module_path).native_ops()
    ]


def _native_symbol(op: NativeOp, arch: str, variant: Dict[str, Any]) -> str:
    return f"mslk_flydsl_{op.name}_{arch}_{op.label(variant)}"


def _export_native_one(
    module_path: str, op_name: str, arch: str, index: int, out_dir: str, symbol: str
) -> None:
    """Worker: export one variant, for the architecture the pool was made for."""
    for op in importlib.import_module(module_path).native_ops():
        if op.name == op_name:
            op.export(op.variants(arch)[index], out_dir, symbol)
            return
    raise KeyError(f"{module_path} declares no native op {op_name!r}")


def _llvm_tool(llvm_bin: str, name: str) -> str:
    return os.path.join(llvm_bin, name)


def _run(cmd: List[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def _link_kernels(objects: List[str], out: str, llvm_bin: str) -> None:
    """Combine the exported objects into one, internal to whatever links it.

    The exports are linked into a single relocatable object, so the build lists
    one output however many kernels there are. Their debug information is
    dropped: it describes FlyDSL's embedded runtime, not MSLK, and makes up most
    of each object. Every symbol they define is made hidden, so a shared library
    linking them does not export them, and two libraries in one process that
    each carry a copy keep to their own.
    """
    if not objects:
        _run(
            [
                _llvm_tool(llvm_bin, "llvm-mc"),
                "-filetype=obj",
                "-triple=x86_64-unknown-linux-gnu",
                "-o",
                out,
                os.devnull,
            ]
        )
        return
    _run([_llvm_tool(llvm_bin, "ld.lld"), "-r", "-o", out, *objects])
    defined = _run(
        [
            _llvm_tool(llvm_bin, "llvm-nm"),
            "--defined-only",
            "--extern-only",
            "--format=just-symbols",
            out,
        ]
    ).split()
    _run(
        [
            _llvm_tool(llvm_bin, "llvm-objcopy"),
            "--strip-debug",
            *[f"--set-symbol-visibility={sym}=hidden" for sym in defined],
            out,
        ]
    )


def _variant_table(
    ops: List[NativeOp], exported: Dict[str, List[Tuple[str, Dict[str, Any], str]]]
) -> str:
    lines = [
        "// Generated by mslk/flydsl/aot.py from the native ops the kernel modules",
        "// declare. Do not edit.",
        "",
        "#include <span>",
        "",
    ]
    for op in ops:
        lines.append(f'#include "{op.name}_variants.h"')
        lines += [f'#include "{symbol}.h"' for _, _, symbol in exported[op.name]]
    if any(exported.values()):
        lines += [
            "",
            "// The exports' lifecycle statuses, as the code that launches them",
            "// expects them.",
        ]
        for op in ops:
            if exported[op.name]:
                ns = f"mslk::flydsl_native::{op.name}"
                lines += [
                    f"static_assert({ns}::kExportNotInitialized == "
                    "FLYDSL_AOT_ERR_NOT_INITIALIZED);",
                    f"static_assert({ns}::kExportNotLoaded == "
                    "FLYDSL_AOT_ERR_NOT_LOADED);",
                ]
    for op in ops:
        rows = [
            f"      {op.row(variant, arch, symbol)},"
            for arch, variant, symbol in exported[op.name]
        ]
        lines += ["", f"namespace mslk::flydsl_native::{op.name} {{", ""]
        tables = op.tables()
        if tables:
            lines += [tables, ""]
        if rows:
            lines += [
                "std::span<const Variant> variants() {",
                "  static constexpr Variant kVariants[] = {",
                *rows,
                "  };",
                "  return kVariants;",
                "}",
            ]
        else:
            lines.append("std::span<const Variant> variants() { return {}; }")
        lines += ["", f"}} // namespace mslk::flydsl_native::{op.name}"]
    return "\n".join(lines) + "\n"


def _write_whole(path: str, write: Callable[[str], None]) -> None:
    """Have ``write`` fill a temporary file, then rename it to ``path``, so an
    interrupted run never leaves a partial output the build takes as current."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp.")
    os.close(fd)
    try:
        # mkstemp makes the file private to its owner; give it the usual mode.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _text_writer(text: str) -> Callable[[str], None]:
    def write(path: str) -> None:
        with open(path, "w") as f:
            f.write(text)

    return write


def _mslk_commit() -> str:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        return _run(["git", "-C", repo, "rev-parse", "HEAD"]).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def export_native(
    out_dir: str,
    archs: Sequence[str],
    llvm_bin: str,
    rocm_version: Optional[str] = None,
) -> None:
    """Export every native op's variants for ``archs`` into ``out_dir``.

    Writes ``flydsl_kernels.o`` (all kernels), ``flydsl_native_variants.cpp``
    (the table csrc/flydsl_native/ picks from), ``manifest.json`` (what was
    built, from what), and the exports' headers under ``kernels/``, which the
    table includes. An op with no variant for any of ``archs`` gets an empty
    table, so its native entry point reports every problem unsupported.

    No GPU is used: each kernel is compiled for the architecture named in
    ``FLYDSL_GPU_ARCH``, one worker pool per architecture since compiled
    launchers are cached without it.

    Raises ``RuntimeError`` if any export fails.
    """
    import flydsl

    collected = collect_native_ops()
    ops = [op for _, op in collected]
    module_of = {op.name: module_path for module_path, op in collected}
    kernels_dir = os.path.join(out_dir, "kernels")
    os.makedirs(kernels_dir, exist_ok=True)

    exported: Dict[str, List[Tuple[str, Dict[str, Any], str]]] = {
        op.name: [] for op in ops
    }
    errors: List[str] = []
    for arch in archs:
        jobs = [
            (op, index, variant, _native_symbol(op, arch, variant))
            for op in ops
            if arch in op.archs
            for index, variant in enumerate(op.variants(arch))
        ]
        if not jobs:
            continue
        symbols = [symbol for _, _, _, symbol in jobs]
        duplicates = sorted({sym for sym in symbols if symbols.count(sym) > 1})
        if duplicates:
            raise ValueError(
                f"FlyDSL native export: variants declared twice: {duplicates}"
            )
        max_workers = _resolve_max_workers(len(jobs), _NATIVE_DEFAULT_MAX_WORKERS)
        print(
            f"[mslk] FlyDSL native export: {len(jobs)} kernels for {arch}, "
            f"{max_workers} worker processes"
        )
        # The workers import mslk, which must not load a native library that
        # this export is a part of building, nor touch a GPU.
        with _env(
            FLYDSL_GPU_ARCH=arch,
            MSLK_PYTHON_ONLY="1",
            HIP_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
        ):
            with ProcessPoolExecutor(
                max_workers=max_workers, mp_context=mp.get_context("spawn")
            ) as pool:
                futures = {
                    pool.submit(
                        _export_native_one,
                        module_of[op.name],
                        op.name,
                        arch,
                        index,
                        kernels_dir,
                        symbol,
                    ): (variant, symbol)
                    for op, index, variant, symbol in jobs
                }
                for future in as_completed(futures):
                    variant, symbol = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        errors.append(f"{symbol} {variant}: {e}")
        # Table order is declaration order, which is the order the native
        # library tries the variants in.
        for op, _, variant, symbol in jobs:
            exported[op.name].append((arch, variant, symbol))

    if errors:
        raise RuntimeError(
            f"FlyDSL native export failed for {len(errors)} kernels: "
            + "; ".join(errors[:10])
        )

    objects = [
        os.path.join(kernels_dir, f"{symbol}.o")
        for entries in exported.values()
        for _, _, symbol in entries
    ]
    manifest = {
        "mslk_commit": _mslk_commit(),
        "flydsl_version": flydsl.__version__,
        "rocm_version": rocm_version,
        "archs": list(archs),
        "ops": {
            name: [
                {"arch": arch, "symbol": symbol, **variant}
                for arch, variant, symbol in entries
            ]
            for name, entries in exported.items()
        },
    }
    _write_whole(
        os.path.join(out_dir, "flydsl_kernels.o"),
        lambda path: _link_kernels(objects, path, llvm_bin),
    )
    _write_whole(
        os.path.join(out_dir, "flydsl_native_variants.cpp"),
        _text_writer(_variant_table(ops, exported)),
    )
    _write_whole(
        os.path.join(out_dir, "manifest.json"),
        _text_writer(json.dumps(manifest, indent=2) + "\n"),
    )
    print(f"[mslk] FlyDSL native export: {len(objects)} kernels in {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AOT pre-compile FlyDSL kernels")
    parser.add_argument(
        "--cache-dir",
        default=_BUNDLED_AOT_CACHE,
        help="Output cache directory (default: the bundled package cache).",
    )
    parser.add_argument(
        "--native-out",
        help="Export the native ops' kernels into this directory instead of "
        "building the cache.",
    )
    parser.add_argument(
        "--archs",
        default="",
        help="With --native-out: architectures to export for, separated by "
        "spaces, commas or semicolons. Target features such as :xnack- are "
        "ignored.",
    )
    parser.add_argument(
        "--llvm-bin",
        default=os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "llvm", "bin"),
        help="With --native-out: directory holding ld.lld, llvm-nm, "
        "llvm-objcopy and llvm-mc.",
    )
    parser.add_argument(
        "--rocm-version", help="With --native-out: recorded in the manifest."
    )
    args = parser.parse_args()
    if args.native_out:
        archs = [
            a.split(":")[0]
            for a in args.archs.replace(",", " ").replace(";", " ").split()
        ]
        export_native(args.native_out, archs, args.llvm_bin, args.rocm_version)
    else:
        compile_aot(args.cache_dir)
