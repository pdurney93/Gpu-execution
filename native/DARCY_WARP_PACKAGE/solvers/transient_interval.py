# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native accepted-interval interface. The caller owns the physical history."""

from __future__ import annotations

import numpy as np


def solve_picard_transient_interval(*, model, **arguments):
    """Advance one backward Euler interval with an explicit rollback point."""
    if not arguments.get("transient") or not arguments.get("use_device_transient_fast_path"):
        raise ValueError("set transient=True and use_device_transient_fast_path=True")
    initial = arguments.get("initial_head")
    if initial is None:
        raise ValueError("an accepted initial_head is required")
    previous = arguments.get("head_prev")
    if previous is None or not np.array_equal(initial, previous):
        raise ValueError("interval initial_head must equal the accepted head_prev")
    arguments["head_prev"] = initial
    arguments.setdefault("formulation", "unconfined")
    return model.solve(**arguments)
