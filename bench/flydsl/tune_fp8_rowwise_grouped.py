# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tune the tile the FP8 rowwise grouped GEMM runs, per shape.

Reads the shapes in ``bench/flydsl/untuned/fp8_rowwise_grouped.csv`` and updates
the kernel's tile table, ``mslk/gemm/flydsl/tables/fp8_rowwise_grouped.csv``,
which the Python path and the native library both choose their tile from (see
``mslk/gemm/flydsl/rowwise_grouped_tiles.py``). The tuning itself (incremental
runs, multi-GPU, timing, choosing) is :mod:`mslk.utils.tuning`; this file holds
only what is specific to the kernel. Needs FlyDSL and a GPU of the architecture
being tuned; rows for other architectures and CU counts are kept.

The candidates are ``rowwise_grouped_tiles.CANDIDATES``, the architecture's
default first, so another tile is chosen only when it is the configured margin
faster. Each is timed as the native library runs it: the kernel compiled with N,
K and the group count left to runtime.

After the exact rows, the table gets one ``*`` row per layout and bucket: the
tile with the lowest mean time relative to each shape's best, over the shapes
of that layout and bucket, from the times the run recorded. Those rows serve
shapes the table does not list.

Correctness: the reference is the FP32 product of the dequantized operands,
which the kernel matches up to summation order and BF16 rounding.

Usage::

    python bench/flydsl/tune_fp8_rowwise_grouped.py [--mp N] [--all]
"""

import os
import statistics
from typing import Any, Dict, List, Optional
from unittest import mock

# The tile has to be the one the tuner forces, not one autotuning picks.
os.environ["MSLK_AUTOTUNE_ENABLE"] = "0"

import torch  # noqa: E402
from mslk.gemm.flydsl import (  # noqa: E402
    fp8_rowwise_grouped_gemm,
    grouped_dispatch,
    rowwise_grouped_tiles as tiles,
)
from mslk.utils import tuning  # noqa: E402
from mslk.utils.device import supports_float8_fnuz  # noqa: E402
from mslk.utils.tuning import OpTuner, Row  # noqa: E402

UNTUNED = os.path.join(os.path.dirname(__file__), "untuned", "fp8_rowwise_grouped.csv")
TABLE_DIR = ("mslk", "gemm", "flydsl", "tables")


class Tuner(OpTuner):
    op = "f8f8bf16_rowwise_grouped_mm"
    key_columns = tiles.KEY_COLUMNS
    bucket_column = tiles.BUCKET_COLUMN
    value_column = tiles.VALUE_COLUMN
    candidates = tiles.CANDIDATES
    atol = 0.5
    rtol = 1e-2
    outputs = ("out",)

    def select(self, candidate: str):
        return tiles.force(candidate)

    def make_inputs(self, shape: Row) -> Dict[str, Any]:
        layout, G = shape["layout"], int(shape["G"])
        N, K, M = int(shape["N"]), int(shape["K"]), int(shape["M_max"])
        fp8 = torch.float8_e4m3fnuz if supports_float8_fnuz() else torch.float8_e4m3fn

        def q(*s):
            return (torch.randn(*s, device="cuda") * 0.5).to(fp8)

        def scale(*s):
            return torch.rand(*s, device="cuda") + 0.5

        def offsets(total):
            # Equal groups, the last taking any remainder.
            ends = [(g + 1) * (total // G) for g in range(G)]
            ends[-1] = total
            return torch.tensor(ends, dtype=torch.int32, device="cuda")

        bf16 = torch.bfloat16
        if layout == "offsets":
            x = dict(XQ=q(M, K), WQ=q(G, N, K), xs=scale(M), ws=scale(G, N))
            x.update(
                offsets=offsets(M), out=torch.empty(M, N, dtype=bf16, device="cuda")
            )
        elif layout == "batched":
            # Rows per group; rounded up, since a bucket's lower edge can be
            # fewer rows than groups.
            m = -(-M // G)
            x = dict(XQ=q(G, m, K), WQ=q(G, N, K), xs=scale(G, m), ws=scale(G, N))
            x.update(offsets=None, out=torch.empty(G, m, N, dtype=bf16, device="cuda"))
        elif layout == "n_offsets":
            m = -(-M // G)
            x = dict(XQ=q(G, m, K), WQ=q(G * N, K), xs=scale(G, m), ws=scale(G * N))
            out = torch.empty(m, G * N, dtype=bf16, device="cuda")
            x.update(offsets=offsets(G * N), out=out)
        else:
            x = dict(XQ=q(M, G * K), WQ=q(N, G * K), xs=scale(G * M), ws=scale(G * N))
            out = torch.empty(G, M, N, dtype=bf16, device="cuda")
            x.update(offsets=offsets(G * K), out=out)
        return x

    def run(self, inputs: Dict[str, Any]) -> torch.Tensor:
        dispatch = grouped_dispatch.dispatch

        def runtime_dispatch(*args, **kwargs):
            return dispatch(*args, runtime_shape=True, **kwargs)

        with mock.patch.object(grouped_dispatch, "dispatch", runtime_dispatch):
            fp8_rowwise_grouped_gemm.matmul_f8f8bf16_rowwise_grouped_mm(
                inputs["XQ"],
                inputs["WQ"],
                inputs["xs"],
                inputs["ws"],
                inputs["offsets"],
                inputs["out"],
            )
        return inputs["out"]

    def reference(self, shape: Row, inputs: Dict[str, Any]) -> torch.Tensor:
        xq, wq = inputs["XQ"].float(), inputs["WQ"].float()
        xs, ws, offsets = inputs["xs"], inputs["ws"], inputs["offsets"]
        layout, G = shape["layout"], int(shape["G"])
        if layout == "batched":
            return (xq * xs[..., None]) @ (wq * ws[..., None]).transpose(1, 2)
        out = torch.empty(inputs["out"].shape, device="cuda")
        ends = offsets.tolist()
        for g, (lo, hi) in enumerate(zip([0] + ends[:-1], ends)):
            if layout == "offsets":
                out[lo:hi] = (xq[lo:hi] * xs[lo:hi, None]) @ (wq[g] * ws[g][:, None]).T
            elif layout == "n_offsets":
                b = wq[lo:hi] * ws[lo:hi, None]
                out[:, lo:hi] = (xq[g] * xs[g][:, None]) @ b.T
            else:
                M, N = out.shape[1:]
                a = xq[:, lo:hi] * xs.view(G, M)[g][:, None]
                out[g] = a @ (wq[:, lo:hi] * ws.view(G, N)[g][:, None]).T
        return out

    def flops(self, shape: Row) -> Optional[float]:
        G, N, K, M = (int(shape[c]) for c in ("G", "N", "K", "M_max"))
        # Under k_offsets every group multiplies all M rows by its own slice of
        # K; under the others the groups share out the M rows.
        return 2.0 * M * N * K * (G if shape["layout"] == "k_offsets" else 1)


def fallback_rows(table: List[Row], min_improvement_pct: float) -> List[Row]:
    """The ``*`` rows for ``table``'s exact rows; see the module docstring."""
    groups: Dict[tuple, List[Row]] = {}
    for row in table:
        if row["G"] != "*":
            key = (row["gfx"], row["cu_num"], row["layout"], row["M_max"])
            groups.setdefault(key, []).append(row)
    rows = []
    for (gfx, cu_num, layout, m_max), shapes in sorted(groups.items()):
        relative: Dict[str, List[float]] = {c: [] for c in tiles.CANDIDATES}
        for shape in shapes:
            times = {c: shape.get(f"{c}_us", "") for c in tiles.CANDIDATES}
            timed = {c: float(t) for c, t in times.items() if t}
            best = min(timed.values())
            for c in tiles.CANDIDATES:
                relative[c].append(timed[c] / best if c in timed else float("inf"))
        mean = {c: statistics.mean(r) for c, r in relative.items()}
        default = tiles.CANDIDATES[0]
        tile = min(mean, key=mean.get)
        if mean[default] <= mean[tile] * (1 + min_improvement_pct / 100):
            tile = default
        rows.append(
            {
                "gfx": gfx,
                "cu_num": cu_num,
                "layout": layout,
                "G": "*",
                "N": "*",
                "K": "*",
                "M_max": m_max,
                "tile": tile,
            }
        )
    return rows


def main() -> None:
    tuner = Tuner()
    table_file = tuning.default_tune_file(
        __file__, "fp8_rowwise_grouped.csv", TABLE_DIR
    )
    args = tuning.main(tuner, UNTUNED, table_file)
    table = [r for r in tuning.read_csv_rows(args.tune_file) if r["G"] != "*"]
    rows = table + fallback_rows(table, args.min_improvement_pct)
    key_columns = ("gfx", "cu_num") + tiles.KEY_COLUMNS + (tiles.BUCKET_COLUMN,)
    tuning.write_csv_rows(
        args.tune_file,
        tuning.merge_rows([], rows, key_columns),
        tuner.table_columns(),
    )
    print(f"{len(rows) - len(table)} fallback rows -> {args.tune_file}")


if __name__ == "__main__":
    main()
