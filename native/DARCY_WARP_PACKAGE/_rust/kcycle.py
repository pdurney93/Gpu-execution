# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keep the FP64 K-cycle hierarchy in Rust between fine-grid checks."""

import os

from . import dispatch, executor


def prepare(levels, before, after, iterations, *, storage=None):
    """Bind only a single linear solve, with freshly assembled coefficients.

    The generic Rust kernels remain available for FP32, recorded commands,
    compiler-only installations and unusual array layouts. A native error
    after accepting an operator is always propagated.
    """
    if dispatch._scope.get() is None and dispatch._default != "rust":
        return None
    import numpy as np
    import warp as wp

    target = levels[0].x_wp
    if (
        target.dtype is not wp.float64
        or not target.device.is_cpu
        or not target.is_contiguous
        or target.device.is_capturing
        or wp._src.context.runtime.tape is not None
        or os.environ.get("DARCYWARP_RUST_KCYCLE") == "kernels"
    ):
        return None
    try:
        from darcywarp_rust import KCycle2D
    except ImportError:
        return None

    team = executor.team(executor.width())
    pool = team.pool if team else None
    cycle = KCycle2D(before, after, iterations)
    dest = target.numpy().reshape(-1)
    for index, level in enumerate(levels):
        shape = (int(level.ny), int(level.nx))
        masks = (level.active_wp, level.bc_mask_wp, level.gh_mask_wp)
        fields = (level.T_wp, level.ghb_factor_wp, level.bc_values_wp, level.M_inv_wp)
        diag = getattr(level, "storage_diag_wp", None) if storage is not False else None
        if storage is True and diag is None:
            return None
        arrays = (*masks, *fields)
        if diag is not None:
            arrays = (*arrays, diag)
        if index == 0:
            arrays = (*arrays, level.b_wp)
        if any(
            a is None
            or a.shape != shape
            or not a.device.is_cpu
            or not a.is_contiguous
            or a.dtype is not (wp.int32 if i < 3 else wp.float64)
            for i, a in enumerate(arrays)
        ):
            return None
        views = [a.numpy().reshape(-1) for a in arrays]
        if any(np.shares_memory(dest, v) for v in views):
            return None
        initial = (dest, views[-1]) if index == 0 else None
        cycle.push(
            shape,
            views[:3],
            views[3:7],
            views[7] if diag is not None else None,
            initial,
            pool,
        )

    def advance(count):
        cycle.advance(count, dest, pool)
        report = dispatch._scope.get()
        if report is not None:
            report.native_cycles += count

    return advance


def cycles(advance, maximum, interval):
    """Yield exactly the original cycle numbers, batching to the next check."""
    if advance is None:
        yield from range(maximum)
        return
    for first in range(0, maximum, interval):
        stop = min(first + interval, maximum)
        advance(stop - first)
        yield stop - 1


def prepare_v_fcg(model, settings):
    """Bind the native frozen-operator solves in a Rust execution scope."""
    if dispatch._scope.get() is None and dispatch._default != "rust":
        return None
    import numpy as np
    import warp as wp

    dh = settings["dh_rms_tol"]
    if (
        wp._src.context.runtime.tape is not None
        or os.environ.get("DARCYWARP_RUST_KCYCLE") == "kernels"
        or settings["smoother"] != "chebyshev"
        or dh is None
        or dh <= 0
        or settings["dh_max_tol"] != 5.0 * dh
        or not settings["min_coarse_cells"]
        or min(settings["nu_pre"], settings["nu_post"]) <= 0
        or settings["abs_tol_min"] <= 0
    ):
        return None
    try:
        from darcywarp_rust import VFCG2D
    except ImportError:
        return None

    if settings.get("transient") and not getattr(VFCG2D, "SUPPORTS_STORAGE", False):
        return None
    team = executor.team(executor.model_width(None, model.nx * model.ny))
    pool = team.pool if team else None
    fields = (model.active_host, model.bc_mask_host)
    solver = VFCG2D(
        (model.ny, model.nx),
        [np.ascontiguousarray(m != 0, dtype=np.int32).ravel() for m in fields],
        (model.R_field_host * model.dx * model.dx).ravel(),
        [settings[k] for k in ("max_levels", "min_coarse_cells", "check_every_no")],
        [settings[k] for k in ("nu_pre", "nu_post", "nu_coarse")],
        [settings["cheby_lambda_min"], settings["cheby_lambda_max"]],
        [settings["rel_tol"], settings["abs_tol_min"], dh],
    )

    def solve(t, head, limit, storage):
        args = () if storage is None else (tuple(v.ravel() for v in storage),)
        info = solver.solve(t.ravel(), head.ravel(), limit, pool, *args)
        report = dispatch._scope.get()
        if report is not None:
            report.native_cycles += info["n_cycles_used"]
        return info

    return solve
