# SPDX-License-Identifier: AGPL-3.0-or-later
"""Transactional native Picard intervals with explicit accepted history."""

from __future__ import annotations

from math import isfinite
from operator import index
from time import perf_counter

import numpy as np
import pandas as pd

from ..physics import wel
from .transient_config import default_solve_controls


def solve_picard_transient_interval(*, model, **arguments):
    """Advance one period, subdividing only failed numerical trials.

    Physical inputs stay fixed throughout the period. In particular a failed
    trial never becomes the starting head for a smaller step. A successful
    split period returns chronological receipts and time-weighted budgets.
    """
    if not arguments.get("transient") or not arguments.pop("use_device_transient_fast_path", False):
        raise ValueError("set transient=True and use_device_transient_fast_path=True")
    initial = arguments.pop("initial_head", None)
    previous = arguments.pop("head_prev", None)
    if initial is None:
        initial = previous
    if initial is None or (previous is not None and not np.array_equal(initial, previous)):
        raise ValueError("interval initial_head must equal the accepted head_prev")
    head = model._field(initial, "initial_head")
    arguments.setdefault("formulation", "unconfined")
    if arguments["formulation"] != "unconfined":
        raise ValueError("Picard intervals require unconfined flow")
    if any(
        arguments.get(k) is not None
        for k in ("fixed_contact_mask", "fixed_contact_head", "fixed_contact_flux", "surface_reservoir")
    ):
        raise ValueError("the coupling driver must schedule surface contact intervals")
    return _advance_period(model, head, arguments)


def _advance_period(model, head, arguments, *, start_time=None, maximum_dt=None, on_substep=None):
    """Run the accepted steps of one period with fixed forcing and geometry."""
    started = perf_counter()
    period = float(arguments.pop("dt", np.nan))
    return_info = arguments.pop("return_info", True)
    defaults = default_solve_controls()

    def option(key):
        return arguments.pop(key, defaults[key])

    adaptive = option("adaptive_dt_enabled")
    fraction = float(option("adaptive_dt_min_fraction"))
    shrink = float(option("adaptive_dt_shrink_factor"))
    grow = float(option("adaptive_dt_grow_factor"))
    strict = index(option("adaptive_dt_strict_max_outer"))
    max_growth = index(option("adaptive_dt_max_growth_steps"))
    if not (
        isinstance(adaptive, (bool, np.bool_))
        and isfinite(period)
        and period > 0.0
        and 0.0 < fraction <= 1.0
        and 0.0 < shrink < 1.0
        and isfinite(grow)
        and grow >= 1.0
        and strict > 0
        and max_growth >= 0
    ):
        raise ValueError("invalid duration or adaptive Picard controls")
    minimum = fraction * period
    if minimum <= 0.0:
        raise ValueError("adaptive minimum time step below clock resolution")
    limit = index(arguments.get("max_outer_iterations", defaults["max_outer_iterations"]))
    alias = arguments.pop("unconfined_max_picard_iter", None)
    if alias is not None:
        limit = index(alias)
    cap = period if maximum_dt is None else float(maximum_dt)
    if not isfinite(cap) or cap <= 0:
        raise ValueError("maximum_dt must be finite and positive")
    if adaptive:
        arguments["warm_start_picard"] = True
    elapsed = 0.0
    step = min(cap, period)
    rejected = growth_steps = 0
    worst = dict.fromkeys(("budget_ratio", "max_cell_ratio", "max_cell_residual"), 0.0)
    durations, receipts, history = [], [], []
    volumes, totals = {}, {}
    weighted = {}
    counts = (
        "n_outer_iterations",
        "n_cycles_used",
        "band_solves",
        "newton_backtracks",
        "newton_iterations",
        "krylov_iterations",
        "backtrack_count",
    )
    while elapsed < period:
        left = period - elapsed
        # Avoid a spurious final step from floating-point accumulation.
        if left - step <= 8.0 * np.finfo(float).eps * period:
            step = left
        if elapsed + step <= elapsed:
            raise RuntimeError("Picard time step below clock resolution")
        arguments["max_outer_iterations"] = min(strict, limit) if adaptive and step > minimum else limit
        try:
            candidate, info = model.solve(**arguments, dt=step, initial_head=head, head_prev=head)
        except RuntimeError as error:
            if not adaptive or step <= minimum or not str(error).startswith("Picard did not converge"):
                raise
            reduced = max(minimum, step * shrink)
            if reduced >= step:
                raise
            rejected += 1
            growth_steps = 0
            step = reduced
            continue
        head = candidate
        if on_substep is not None:
            on_substep(head=head.copy(), duration_days=step)
        if start_time is not None and "water_receipt_id" in info and return_info:
            history.append(
                {
                    "head": head.copy(),
                    "dt": step,
                    "converged": True,
                    "start_time": start_time + elapsed,
                    "end_time": start_time + (period if step == left else elapsed + step),
                    "water_receipt_id": info["water_receipt_id"],
                }
            )
        durations.append(step)
        elapsed = period if step == left else elapsed + step
        for key in worst:
            worst[key] = max(worst[key], info[key])
        if start_time is None and "water_receipt_id" in info and step < period and return_info:
            receipts.append(model.accepted_water_receipt(head=head, info=info))
        if step < period:
            for name in (
                "qx_rate",
                "qy_rate",
                "storage_total_array",
                "storage_sy_array",
                "storage_ss_array",
                "ghb_rate_array",
                "chd_rate_array",
                "residual_array",
            ):
                if name not in weighted:
                    weighted[name] = step * info[name]
                else:
                    weighted[name] += step * info[name]
        for name, rate in info["budget_summary"].items():
            if name != "case":
                volumes[name] = volumes.get(name, 0.0) + step * rate
        for name in counts:
            if name in info:
                totals[name] = totals.get(name, 0) + info[name]
        for name in ("systems", "batches"):
            if name in info["compute"]:
                totals[name] = totals.get(name, 0) + info["compute"][name]
        # Do not grow into a trial which would have to be immediately
        # subdivided again. The public control caps the number of doublings.
        if adaptive and info["n_outer_iterations"] < strict and growth_steps < max_growth:
            growth_steps += 1
            step = min(cap, period, step * grow)
    if not return_info:
        return head
    if len(durations) > 1:
        # Only the final substep's native boundary token refers to the
        # endpoint. A sequence of FV equations has no single water receipt.
        info.pop("water_receipt_id", None)
        if start_time is None:
            info["accepted_water_receipts"] = tuple(receipts)
        info.update({k: v / period for k, v in weighted.items()})
        info.update({k: totals[k] for k in counts if k in totals})
        for k in ("systems", "batches"):
            if k in totals:
                info["compute"][k] = totals[k]
        summary = info["budget_summary"]
        summary.update({k: v / period for k, v in volumes.items()})
        incoming, outgoing = summary["total_in"], summary["total_out"]
        scale = 0.5 * (incoming + outgoing)
        ratio = (incoming - outgoing) / scale if scale else 0.0
        summary.update(
            in_minus_out=incoming - outgoing,
            throughflow=scale,
            imbalance_fraction=ratio,
            percent_discrepancy=100.0 * ratio,
        )
        info.update(
            **worst,
            budget=pd.DataFrame([summary]),
            dt=period,
            inflow=incoming,
            outflow=outgoing,
            budget_discrepancy_pct=100.0 * ratio,
            ghb_rate=float(info["ghb_rate_array"].sum()),
            sy_rate=float(info["storage_sy_array"].sum()),
            ss_rate=float(info["storage_ss_array"].sum()),
            drn_volume=volumes["drn_out"],
            drn_out_rate=summary["drn_out"],
        )
        wel.attach_accepted_well_state(model=model, head=head, info=info, dt=period)
    if start_time is not None:
        info["water_receipt_steps"] = history
    info.update(
        runtime_seconds=perf_counter() - started,
        period_dt=period,
        adaptive_dt_substep_count=len(durations),
        adaptive_dt_retry_count=rejected,
        adaptive_dt_substep_dts=tuple(durations),
        accepted_steps=len(durations),
        adaptive_dt_rejected_trials=rejected,
        contact_discharge_rate_array=np.zeros_like(head),
    )
    return head, info
