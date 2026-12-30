# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from mslk.utils.shape_table import ShapeTable

DEVICE = ("gfx950", 256)


def _row(layout, G, N, K, m_max, tile, gfx="gfx950", cu_num="256"):
    return {
        "gfx": gfx,
        "cu_num": cu_num,
        "layout": layout,
        "G": G,
        "N": N,
        "K": K,
        "M_max": m_max,
        "tile": tile,
    }


class ShapeTableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.table = ShapeTable(
            [
                _row("offsets", "8", "2048", "7168", "128", "small"),
                _row("offsets", "8", "2048", "7168", "4096", "large"),
                _row("offsets", "*", "*", "*", "1024", "fallback_1024"),
                _row("offsets", "*", "*", "*", "65536", "fallback_65536"),
                _row("offsets", "8", "2048", "7168", "128", "other_cu", cu_num="304"),
            ],
            key_columns=("layout", "G", "N", "K"),
            bucket_column="M_max",
            value_column="tile",
            fallback_columns=("G", "N", "K"),
        )

    def test_exact_key_takes_the_smallest_bucket_at_or_above(self) -> None:
        key = ("offsets", 8, 2048, 7168)
        self.assertEqual(self.table.lookup(DEVICE, key, 1), "small")
        self.assertEqual(self.table.lookup(DEVICE, key, 128), "small")
        self.assertEqual(self.table.lookup(DEVICE, key, 129), "large")

    def test_exact_key_past_its_buckets_takes_the_fallback_rows(self) -> None:
        key = ("offsets", 8, 2048, 7168)
        self.assertEqual(self.table.lookup(DEVICE, key, 4097), "fallback_65536")

    def test_unlisted_key_takes_the_fallback_rows(self) -> None:
        key = ("offsets", 64, 4096, 4096)
        self.assertEqual(self.table.lookup(DEVICE, key, 512), "fallback_1024")
        self.assertEqual(self.table.lookup(DEVICE, key, 2048), "fallback_65536")
        self.assertIsNone(self.table.lookup(DEVICE, key, 65537))

    def test_device_and_layout_are_part_of_the_key(self) -> None:
        key = ("offsets", 8, 2048, 7168)
        self.assertEqual(self.table.lookup(("gfx950", 304), key, 64), "other_cu")
        self.assertIsNone(self.table.lookup(("gfx942", 304), key, 64))
        self.assertIsNone(self.table.lookup(DEVICE, ("batched", 8, 2048, 7168), 64))

    def test_empty_calls_are_not_covered(self) -> None:
        self.assertIsNone(self.table.lookup(DEVICE, ("offsets", 8, 2048, 7168), 0))

    def test_fallback_columns_must_be_key_columns(self) -> None:
        with self.assertRaisesRegex(ValueError, "not key columns"):
            ShapeTable([], ("N", "K"), "M_max", "tile", fallback_columns=("G",))

    def test_rows_need_the_value_column(self) -> None:
        row = {"gfx": "gfx950", "cu_num": "256", "N": "1", "K": "1", "M_max": "1"}
        with self.assertRaisesRegex(ValueError, "tile"):
            ShapeTable([row], ("N", "K"), "M_max", "tile")


if __name__ == "__main__":
    unittest.main()
