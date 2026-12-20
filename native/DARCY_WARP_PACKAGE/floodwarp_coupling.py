# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synchronize an external FloodWarp step with the native groundwater solve.

Only public surface methods are used. The surface driver owns the rain and
infiltration rate slots, and must specify their background values on each
call. No Warp dependency is imported by this module.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, replace

import numpy as np

from .hydraulic_coupling import HydraulicSession, HydraulicTrial, _same_faces
from .transport import StructuredGrid3D, floodwarp_interval


@dataclass(frozen=True)
class FloodStep:
    """One accepted surface/groundwater step, with the optional transport report."""

    trial: HydraulicTrial
    iterations: int
    transport_report: object | None


def _clock(surface):
    time = getattr(surface, "time", None)
    return float(surface.simulation_time if time is None else time)


def _snapshot(surface):
    # Some CPU arrays are views of live cumulative counters.
    return {
        key: np.array(value, copy=True)
        for key, value in surface.get_cumulative_face_volumes().items()
        if value is not None and (key in ("qx", "qy") or key.endswith("_volume_m3"))
    }


def advance_floodwarp(
    *,
    session: HydraulicSession,
    surface,
    grid: StructuredGrid3D,
    surface_bed,
    solve_arguments,
    remaining_time,
    rain_rate=0.0,
    infiltration_rate=0.0,
    surface_concentration=0.0,
    contact_mask=None,
    richards=None,
    recharge_mode=None,
    link_soil_surface=False,
    transport=None,
    groundwater_inventory=None,
    groundwater_concentration=0.0,
    maximum_iterations=12,
):
    """Advance a globally stepped, coarse surface by one common timestep.

    The public FloodWarp rain and infiltration fields receive the proposed
    groundwater return and withdrawal rates (m/s). Each correction replays
    the full surface step from the same checkpoint so that momentum, source
    ledgers and cumulative face volumes evolve with the corrected depths.
    The groundwater solve uses the measured horizontal transfers, excluding
    the proposed vertical exchange to avoid counting it twice.

    Supply any external rain and infiltration in m/s. Other sources, open
    boundaries, infiltration laws, structures and subgrids are not supported
    by this driver. Source clipping or a changed CFL duration invalidates
    the step. If a Richards packet is supplied it must match the actual step.
    Optional transport requires a callable mapping a 2D head to a physical
    (1, ny, nx) mobile water inventory in m³. Errors restore the surface and
    leave the hydraulic session and solute inventories unadvanced.
    """
    limit = operator.index(maximum_iterations)
    start = session.current_time
    if not np.isfinite(remaining_time) or remaining_time <= 0 or limit < 1:
        raise ValueError("positive remaining_time and iteration count required")
    if not np.isclose(_clock(surface), start, atol=1e-12, rtol=1e-14):
        raise ValueError("surface and groundwater clocks differ")
    if (transport is not None and not callable(groundwater_inventory)) or (
        transport is None and groundwater_inventory is not None
    ):
        raise ValueError("supply both transport and a groundwater_inventory function")
    model = session.model
    if (
        grid.shape != (1, *model.shape)
        or (surface.ny, surface.nx) != model.shape
        or (surface.dx != model.dx or surface.dy != model.dx)
        or not _same_faces(grid.x_faces, session.groundwater_grid.x_faces)
        or not _same_faces(grid.y_faces, session.groundwater_grid.y_faces)
    ):
        raise ValueError("surface and groundwater grids must be co-located")
    area = model.dx**2
    rain = model._field(rain_rate, "rain_rate")
    infil = model._field(infiltration_rate, "infiltration_rate")
    if np.any(rain < 0.0) or np.any(infil < 0.0):
        raise ValueError("external surface source rates must be nonnegative")
    depth = np.array(surface.get_water_depth(), copy=True)
    # Transport requires bitwise continuity. Keep the previously committed
    # volume even if the last source replay rounded its depth by a few ulps.
    previous = session.checkpoint().water.get("flood")
    if previous is not None and not np.allclose(previous[0], depth * area, rtol=1e-13, atol=1e-13):
        raise ValueError("surface depth differs from the accepted hydraulic inventory")
    before = _snapshot(surface)
    checkpoint = surface.capture_state()
    requested = np.zeros_like(rain)
    duration = None
    pending = None
    committed = False
    try:
        for iteration in range(1, limit + 1):
            if iteration > 1:
                surface.restore_state(state=checkpoint)
            surface.set_source_rates(
                rain=rain + np.maximum(requested, 0.0),
                infil=infil + np.maximum(-requested, 0.0),
            )
            dt = float(surface.step(remaining_time=remaining_time if duration is None else duration))
            end = _clock(surface)
            if not (0 < dt <= remaining_time * (1 + 1e-13)) or not np.isclose(
                end, start + dt, atol=1e-12, rtol=1e-14
            ):
                raise RuntimeError("invalid accepted FloodWarp timestep or clock")
            if duration is not None and not np.isclose(dt, duration, rtol=1e-13, atol=0.0):
                raise RuntimeError("surface CFL changed during replay, retry a smaller interval")
            duration = dt
            measured = np.asarray(surface.get_water_depth(), dtype=np.float64)
            predictor = measured - requested * dt
            if np.any(predictor < -1e-13):
                raise RuntimeError("surface predictor overdrawn, retry a smaller interval")
            predictor = np.maximum(predictor, 0.0)
            after = _snapshot(surface)
            absolute = None
            if "cumulative_abs_qx_volume_m3" in before:
                absolute = tuple(
                    after[k] - before[k]
                    for k in ("cumulative_abs_qx_volume_m3", "cumulative_abs_qy_volume_m3")
                )
            packet = floodwarp_interval(
                grid,
                start_time=start,
                end_time=end,
                water_depth_start=depth,
                water_depth_end=predictor,
                cumulative_face_volumes_start=before,
                cumulative_face_volumes_end=after,
                absolute_face_volumes=absolute,
                injection_depth=rain * dt,
                extraction_depth=infil * dt,
                injection_concentration=surface_concentration,
            )
            if previous is not None:
                packet = replace(packet, water_volume_start=previous)
            pending = session.trial(
                end_time=end,
                flood=(grid, packet),
                surface_bed=surface_bed,
                solve_arguments=solve_arguments,
                contact_mask=contact_mask,
                richards=richards,
                recharge_mode=recharge_mode,
                link_soil_surface=link_soil_surface,
            )
            target = pending.surface_volume_end_m3
            if np.allclose(measured * area, target, rtol=1e-13, atol=1e-13):
                # Free the source slots before committing either accepted state.
                surface.set_source_rates(rain=rain, infil=infil)
                report = None
                if transport is None:
                    session.accept(pending)
                else:
                    report = session.accept_with_transport(
                        pending,
                        transport=transport,
                        groundwater_water_start=groundwater_inventory(session.head),
                        groundwater_water_end=groundwater_inventory(pending.head),
                        injection_concentration=groundwater_concentration,
                    )
                committed = True
                return FloodStep(pending, iteration, report)
            requested = (target / area - predictor) / dt
            session.reject(pending)
            pending = None
        raise RuntimeError("surface and groundwater failed to agree within maximum_iterations")
    finally:
        if not committed:
            try:
                if pending is not None:
                    session.reject(pending)
            finally:
                surface.restore_state(state=checkpoint)
