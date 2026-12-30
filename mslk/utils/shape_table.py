# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-shape tables: what serves each shape of an op on each device.

MSLK keeps two kinds, in one format. A routing table (:mod:`mslk.aiter.routing`)
says which backend serves an op, MSLK's kernel or aiter's. A kernel's tile table
(e.g. ``mslk/gemm/flydsl/tables/``) says which configuration MSLK's own kernel
runs. Each level treats the other as a black box: routing compares backends as
callers get them, whatever tile MSLK's kernel picks for itself.

A table is a CSV with one row per device, key and bucket::

    gfx,cu_num,<key columns>,M_max,<value column>[,informational columns...]
    gfx950,256,8192,8192,64,aiter
    gfx950,256,8192,8192,16384,mslk

A lookup takes the row for its device and key with the smallest bucket bound
(``M_max`` here) at or above its value, e.g. M=100 the row with M_max=128.
A table may also name ``fallback_columns``: rows holding ``*`` in all of those
columns serve, the same way, any lookup its key's own rows do not cover. A
lookup the table does not cover returns None, and the caller uses its default.

Tables are written by tuning scripts built on :mod:`mslk.utils.tuning`.
"""

import bisect
import csv
import functools
import importlib.resources
from typing import Dict, List, Optional, Sequence, Tuple

WILDCARD: str = "*"

DeviceKey = Tuple[str, int]


class ShapeTable:
    """One op's (or kernel's) table; see the module docstring."""

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        key_columns: Sequence[str],
        bucket_column: str,
        value_column: str = "backend",
        fallback_columns: Sequence[str] = (),
    ) -> None:
        self.rows: List[Dict[str, str]] = list(rows)
        self.key_columns: Tuple[str, ...] = tuple(key_columns)
        self.bucket_column: str = bucket_column
        self.value_column: str = value_column
        unknown = set(fallback_columns) - set(self.key_columns)
        if unknown:
            raise ValueError(f"fallback columns {sorted(unknown)} are not key columns")
        self._fallback: Tuple[int, ...] = tuple(
            self.key_columns.index(c) for c in fallback_columns
        )
        # Keys are compared as strings, so key columns can hold any value
        # (sizes, dtypes, layouts, ...); only the bucket column is numeric.
        buckets: Dict[Tuple[str, ...], List[Tuple[int, str]]] = {}
        required_columns = (
            "gfx",
            "cu_num",
            *self.key_columns,
            bucket_column,
            value_column,
        )
        for row_number, row in enumerate(self.rows, start=2):
            missing = [c for c in required_columns if not row.get(c)]
            if missing:
                raise ValueError(
                    f"table row {row_number} is missing required column(s): "
                    + ", ".join(missing)
                )
            try:
                bucket = int(row[bucket_column])
            except ValueError as error:
                raise ValueError(
                    f"table row {row_number} has non-integer "
                    f"{bucket_column}: {row[bucket_column]!r}"
                ) from error
            key = (row["gfx"], row["cu_num"]) + tuple(row[c] for c in self.key_columns)
            buckets.setdefault(key, []).append((bucket, row[value_column]))
        self._bounds: Dict[Tuple[str, ...], List[int]] = {}
        self._values: Dict[Tuple[str, ...], List[str]] = {}
        for key, entries in buckets.items():
            entries.sort()
            self._bounds[key] = [bound for bound, _ in entries]
            self._values[key] = [value for _, value in entries]

    @classmethod
    def from_package(
        cls,
        package: str,
        resource: str,
        key_columns: Sequence[str],
        bucket_column: str,
        value_column: str = "backend",
        fallback_columns: Sequence[str] = (),
    ) -> "ShapeTable":
        text = importlib.resources.files(package).joinpath(resource).read_text()
        return cls(
            list(csv.DictReader(text.splitlines())),
            key_columns,
            bucket_column,
            value_column,
            fallback_columns,
        )

    def _lookup_key(self, full_key: Tuple[str, ...], value: int) -> Optional[str]:
        bounds = self._bounds.get(full_key)
        if bounds is None:
            return None
        i = bisect.bisect_left(bounds, value)
        if i == len(bounds):
            return None
        return self._values[full_key][i]

    def lookup(
        self, device: DeviceKey, key: Sequence[object], value: int
    ) -> Optional[str]:
        """The value for ``value`` (e.g. M) under ``key`` (e.g. (N, K)), or
        ``None`` when the table does not cover it."""
        # Empty calls (e.g. M=0) are never tuned; the caller's default handles them.
        if value < 1:
            return None
        full_key = tuple(str(k) for k in tuple(device) + tuple(key))
        found = self._lookup_key(full_key, value)
        if found is not None or not self._fallback:
            return found
        fallback = list(full_key)
        for i in self._fallback:
            fallback[len(device) + i] = WILDCARD
        return self._lookup_key(tuple(fallback), value)

    def __len__(self) -> int:
        return sum(len(b) for b in self._bounds.values())


@functools.lru_cache(maxsize=None)
def device_key(device_index: int) -> DeviceKey:
    """(gfx arch, CU count) of a GPU, the device part of every table key."""
    import torch

    props = torch.cuda.get_device_properties(device_index)
    return props.gcnArchName.split(":")[0], props.multi_processor_count
