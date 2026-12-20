# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-period native 2D replay, with scheduled forcing and accepted time."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from ..physics.storage_2d import (
    secant_specific_storage_coeff,
    secant_specific_yield_coeff,
)
from ..physics.wel import validate_well_schedule
from .transient_interval import _advance_period


def _values(values, name, *, shape=None):
    raw = np.asarray(values)
    if (
        raw.dtype.kind not in "iuf"
        or not np.isfinite(raw).all()
        or (shape is not None and raw.shape != shape)
    ):
        raise ValueError(f"invalid {name} schedule")
    return np.array(raw, dtype=np.float64, copy=True)


def _diagnostics(model, periods, previous, heads, dt, sy, ss, bottom, top, reference):
    """Return DW per-area storage terms and effective secant coefficients."""
    old = np.stack(previous)
    ref = old if reference == "previous_period" else heads
    fields = {"head_ref": ref, "head_old": old, "bottom": bottom, "top": top}
    sy_coeff = secant_specific_yield_coeff(**fields, specific_yield=sy)
    ss_coeff = secant_specific_storage_coeff(**fields, specific_storage=ss)
    sy_rate = np.stack([p["storage_sy_array"] for p in periods]) / model.dx**2
    ss_rate = np.stack([p["storage_ss_array"] for p in periods]) / model.dx**2
    for rate, coeff in ((sy_rate, sy_coeff), (ss_rate, ss_coeff)):
        if reference == "previous_period":
            np.divide(rate * dt[:, None, None], heads - old, out=coeff, where=heads != old)
        coeff[:, ~model.free] = 0.0
    return {
        "heads_old_per_period": old,
        "storage_reference_heads_per_period": ref,
        "storage_terms_per_period": sy_rate + ss_rate,
        "sy_storage_terms_per_period": sy_rate,
        "ss_storage_terms_per_period": ss_rate,
        "sy_crossing_volume_terms_per_period": sy_rate,
        "storage_coeffs_per_period": sy_coeff + ss_coeff,
        "sy_storage_coeffs_per_period": sy_coeff,
        "ss_storage_coeffs_per_period": ss_coeff,
    }


def solve_history(
    model,
    *,
    solver=None,
    initial_head,
    recharge_rates,
    k_field,
    zbot_field,
    ztop_field,
    sy,
    ss,
    dt,
    active=None,
    bc_mask=None,
    bc_values=None,
    gh_mask=None,
    gh_head=None,
    gh_width=None,
    gh_alpha=None,
    aq_thickness=None,
    wel_rates=None,
    storage_mode="mf6_convertible_secant_sy",
    storage_reference="current_picard",
    source_fields_per_period=None,
    bc_values_per_period=None,
    solve_controls=None,
    min_saturated_thickness=0.1,
    save_diagnostics=False,
    save_transient_diagnostics=None,
    return_info=True,
):
    """Advance scalar or spatial stress periods from one physical initial head.

    Periods and accepted water receipts use days. With a scheduled failure
    returned for diagnostics the period head stays at the last accepted
    endpoint, and the failed period owns no water, source or boundary token.
    """
    started = perf_counter()
    from .native_2d import _profile

    solver = solver or model.solver_type
    newton = _profile(solver) == "newton-gmres"
    head = model._field(initial_head, "initial_head")
    k = model._field(k_field, "k_field")
    bottom = model._field(zbot_field, "zbot_field")
    top = model._field(ztop_field, "ztop_field")
    controls = dict(solve_controls or {})
    controls.setdefault("min_saturated_thickness", min_saturated_thickness)
    floor = controls["min_saturated_thickness"]
    cap = controls.pop("experimental_max_dt", None)
    if cap is not None and not newton:
        raise ValueError("experimental_max_dt applies to Newton histories")
    allow_failed = controls.pop("allow_unaccepted_transient_period", False)
    fast = controls.pop("use_device_transient_fast_path", False)
    if not isinstance(allow_failed, (bool, np.bool_)) or not isinstance(fast, (bool, np.bool_)):
        raise TypeError("history acceptance and fast path flags must be boolean")
    if not fast or newton:
        controls["adaptive_dt_enabled"] = False
    if save_transient_diagnostics is not None:
        save_diagnostics = save_transient_diagnostics
    options = {
        "formulation": "unconfined",
        "transient": True,
        "K_field": k,
        "zbot_field": bottom,
        "ztop_field": top,
        "sy": sy,
        "ss": ss,
        "unconfined_storage_mode_2d": storage_mode,
        "storage_reference": storage_reference,
        "solver": solver,
    }
    if set(controls) & (set(options) | {"initial_head", "head_prev", "dt", "return_info"}):
        raise ValueError("history driver owns physical inputs and timing")
    if source_fields_per_period is None:
        rates = _values(recharge_rates, "recharge")
        if rates.ndim != 1 or not rates.size:
            raise ValueError("supply at least one scalar recharge rate")
    else:
        rates = _values(source_fields_per_period, "source_fields_per_period")
        if rates.ndim != 3 or not rates.size or rates.shape[1:] != model.shape:
            raise ValueError("supply one source grid per period")
    n = len(rates)
    durations = _values(dt, "dt")
    if durations.ndim == 0:
        durations = np.full(n, float(durations))
    if durations.shape != (n,) or np.any(durations <= 0):
        raise ValueError("positive dt required for every period")
    boundaries = (
        None
        if bc_values_per_period is None
        else _values(bc_values_per_period, "bc_values_per_period", shape=(n, *model.shape))
    )
    installed = model.T_field_host is not None
    if active is None:
        active = model.active_host if installed else np.ones(model.shape, np.int32)
    active = model._mask(active, "active")
    if bc_mask is None:
        bc_mask = model.bc_mask_host if installed else np.zeros(model.shape, np.int32)
    if bc_values is None:
        bc_values = model.bc_values_host if installed else head
    wells = validate_well_schedule(
        wel_rates=wel_rates, periods=n, shape=model.shape, active=active, dtype=np.float64
    )
    if installed and model.use_ghb and gh_mask is None and gh_head is None and gh_width is None:
        gh_mask, gh_head, gh_width = model.gh_mask_host, model.gh_head_host, model.gh_width_host
    extra = {}
    if installed and model.use_riv:
        extra.update(
            riv_mask=model.riv_mask_host,
            riv_stage=model.riv_stage_host,
            riv_cond=model.riv_cond_host,
            riv_rbot=model.riv_rbot_host,
        )
    if installed and model.use_drn:
        extra.update(
            drn_mask=model.drn_mask_host, drn_elev=model.drn_elev_host, drn_cond=model.drn_cond_host
        )
    before = vars(model).copy()
    elapsed = 0.0
    periods, previous, steps, endpoints = [], [], [], []
    try:
        model.build_from_fields(
            k * np.clip(head - bottom, floor, top - bottom),
            rates[0],
            active,
            bc_mask,
            bc_values,
            gh_mask=gh_mask,
            gh_head=gh_head,
            gh_width=gh_width,
            gh_alpha=getattr(model, "gh_alpha", 1.0) if gh_alpha is None else gh_alpha,
            aq_thickness=aq_thickness,
            wel_entries=getattr(model, "wel_entries", None) if wells is None else wells[0],
            **extra,
        )
        for i, (rate, duration) in enumerate(zip(rates, durations, strict=True)):
            if elapsed + duration <= elapsed or not np.isfinite(elapsed + duration):
                raise ValueError("period cannot advance the model clock")
            state = vars(model).copy()
            model.update_R_in_place(rate)
            if wells is not None:
                model.update_wel_in_place(wells[i])
            if boundaries is not None:
                model.update_bc_in_place(boundaries[i])
            args = dict(options, dt=float(duration), **controls)
            try:
                accepted, info = _advance_period(model, head, args, start_time=elapsed, maximum_dt=cap)
            except RuntimeError as error:
                if not (
                    return_info
                    and allow_failed
                    and str(error).startswith(
                        (
                            "Picard did not converge",
                            "Newton iteration limit",
                            "Newton line search stalled",
                        )
                    )
                ):
                    raise
                model.__dict__ = state if i else before
                periods.append(
                    {
                        "converged": False,
                        "stop_reason": str(error),
                        "dt": float(duration),
                        "water_receipt_steps": [],
                    }
                )
                endpoints.append(head)
                break
            if return_info:
                previous.append(head)
                steps.extend(info["water_receipt_steps"])
                if not save_diagnostics:
                    # A long replay should not keep a dozen grids per period.
                    # Retain endpoint boundary arrays for owned rate queries.
                    for name in (
                        "storage_total_array",
                        "storage_ss_array",
                        "storage_sy_array",
                        "saturated_thickness_array",
                        "transmissivity_array",
                        "active_mask",
                        "dry_mask",
                        "qx_rate",
                        "qy_rate",
                        "ghb_rate_array",
                        "chd_rate_array",
                        "residual_array",
                        "contact_discharge_rate_array",
                    ):
                        info.pop(name, None)
                periods.append(info)
            head = accepted
            elapsed += float(duration)
            endpoints.append(head)
    except BaseException:
        model.__dict__ = before
        raise
    heads = np.stack(endpoints)
    if not return_info:
        return heads
    count = len(previous)
    summary = {
        "heads_per_period": heads,
        "heads_final": head.copy(),
        "period_infos": periods,
        "last_info": periods[-1],
        "water_receipt_steps": steps,
        "accepted_periods": count,
        "accepted_time": elapsed,
        "requested_periods": n,
        "n_periods": len(periods),
        "dt": float(np.sum(durations / n)),
        "simulation_time": elapsed,
        "dt_per_period": durations,
        "solve_controls": controls,
        "save_diagnostics": bool(save_diagnostics),
        "storage_reference": storage_reference,
        "solver_backend": "rust_native_2d",
        "total_time": perf_counter() - started,
        "period_times": np.array([item.get("runtime_seconds", 0.0) for item in periods]),
    }
    if save_diagnostics and count:
        summary.update(
            _diagnostics(
                model,
                periods[:count],
                previous,
                heads[:count],
                durations[:count],
                sy,
                ss,
                bottom,
                top,
                storage_reference,
            )
        )
    return heads, summary
