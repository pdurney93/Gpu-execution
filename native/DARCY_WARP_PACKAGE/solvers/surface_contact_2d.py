# SPDX-License-Identifier: AGPL-3.0-or-later
"""Finite-supply atmospheric contact for the public DarcyWarp coupling API."""

from __future__ import annotations

import operator

import numpy as np

from ..physics.inputs_3d import binary_mask


def solve_surface_contact_2d(
    *,
    model,
    contact_mask,
    surface_head,
    ponded_mask,
    solve_arguments,
    maximum_iterations=32,
    maximum_inflow_rate_m3_per_day=None,
):
    """Constrain wet heads and release rows when the surface runs out of water.

    Rates are positive from groundwater to the surface. At each contact
    h <= stage, q >= -supply and (stage - h) * (q + supply) = 0. A dry cell
    has zero supply by default. Every trial uses the original accepted
    previous head, forcing and storage parameters.
    """
    arguments = dict(solve_arguments)
    if arguments.get("transient") and arguments.get("head_prev") is None:
        raise ValueError("transient contact requires an explicit accepted previous head (head_prev)")
    iterations = operator.index(maximum_iterations)
    if iterations < 1:
        raise ValueError("maximum_iterations must be positive")
    shape = (model.ny, model.nx)
    mask = binary_mask(value=contact_mask, name="contact_mask", shape=shape) != 0
    ponded = binary_mask(value=ponded_mask, name="ponded_mask", shape=shape) != 0
    stage = np.array(surface_head, dtype=np.float64, copy=True)
    if stage.shape != shape or not np.all(np.isfinite(stage)):
        raise ValueError("surface_head must be a finite grid")
    if np.any(mask & ((model.active_host == 0) | (model.bc_mask_host != 0))):
        raise ValueError("contact requires active non-prescribed cells")
    cap = (
        np.where(ponded, np.inf, 0.0)
        if maximum_inflow_rate_m3_per_day is None
        else np.array(maximum_inflow_rate_m3_per_day, dtype=np.float64, copy=True)
    )
    if cap.shape != shape or np.any(np.isnan(cap)) or np.any(cap < 0):
        raise ValueError("supply must be a nonnegative matching array")
    arguments["return_info"] = True
    constrained = mask.copy()
    seen = set()
    for count in range(1, iterations + 1):
        state = np.packbits(constrained).tobytes()
        if state in seen:
            raise RuntimeError("surface contact active set repeated without converging")
        seen.add(state)
        limited = mask & ~constrained
        supplied = np.where(limited, -cap, 0.0)
        head, info = model.solve(
            **arguments,
            fixed_contact_mask=constrained,
            fixed_contact_head=stage,
            fixed_contact_flux=supplied,
        )
        if not info.get("converged"):
            return head, info
        rate = np.asarray(info["contact_discharge_rate_array"])
        if rate.shape != shape or not np.all(np.isfinite(rate)) or not np.all(np.isfinite(head[mask])):
            raise RuntimeError("invalid contact solution")
        if not np.array_equal(head[constrained], stage[constrained]):
            raise RuntimeError("the solver did not impose the contact head")
        if not np.allclose(rate[limited], supplied[limited], atol=1e-10, rtol=1e-12):
            raise RuntimeError("the solver did not apply the bounded contact rate")
        release = constrained & (rate < -cap - 1e-10)
        activate = limited & (head > stage + 1e-12)
        if not (release.any() or activate.any()):
            info["contact_active_set_iterations"] = count
            info["contact_supply_limited_mask"] = limited
            info["contact_constrained_mask"] = constrained
            return head, info
        constrained = (constrained & ~release) | activate
    raise RuntimeError("surface contact active set did not converge")
