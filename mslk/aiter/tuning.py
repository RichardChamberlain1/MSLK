# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tuning which backend serves an op, per shape: the routing tables that
:mod:`mslk.aiter.routing` reads, written by ``bench/aiter/tune_<op>.py``.

The driver is :mod:`mslk.utils.tuning`; see it for how shapes are timed, checked
and chosen. A routing tuner's candidates are the op's backends, MSLK's kernel
first, each selected with :func:`mslk.aiter.routing.force_backend`; it lists
them as ``backends``.

Merging tables from separate runs::

    python -m mslk.aiter.tuning merge <table.csv> <part.csv> ...
"""

from contextlib import AbstractContextManager
from typing import Tuple

from mslk.aiter.routing import force_backend
from mslk.utils import tuning as _tuning
from mslk.utils.tuning import *  # noqa: F401,F403
from mslk.utils.tuning import (  # noqa: F401
    _check,
    _clone,
    _describe,
    _error_stats,
    _input_bytes,
    _worker_init,
    merge_main,
)


class OpTuner(_tuning.OpTuner):
    """A routing table's tuner: its candidates are the op's backends."""

    value_column: str = "backend"
    #: Candidate backends; MSLK's kernel first.
    backends: Tuple[str, ...]

    @property
    def candidates(self) -> Tuple[str, ...]:  # type: ignore[override]
        return self.backends

    def select(self, candidate: str) -> AbstractContextManager[None]:
        return force_backend(self.op, candidate)


if __name__ == "__main__":
    merge_main()
