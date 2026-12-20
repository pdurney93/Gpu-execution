# SPDX-License-Identifier: AGPL-3.0-only
"""Translate the integrated model into Rust arrays and audit accepted exchanges."""

from dataclasses import replace
from functools import cached_property

import numpy as np

from ..physics.wel import validate_well_entries
from ..solvers.rust_cpu import RustDarcySolver3D
from ._vendor.rushton_recharge.surface_soil import SurfaceSoilStep
from .balance import Residual, check, paired
from .groundwater import GroundStep, RejectedStep
from .routing import RoutingError


def _flat(x):
    return np.ascontiguousarray(x, dtype=np.float64).reshape(-1)


def terrain(surface, engine=None):
    from darcywarp_rust import Catchment

    return Catchment(
        (*surface.depth.shape, surface.factor),
        (surface.dx, surface.maximum_dt, surface.cfl),
        [_flat(surface.dem), _flat(surface.roughness)],
        np.ascontiguousarray(surface.active, dtype=bool).ravel(),
        np.ascontiguousarray(surface.bx, dtype=np.int64).ravel(),
        np.ascontiguousarray(surface.by, dtype=np.int64).ravel(),
        engine,
    )


class NativeRechargeMap:
    """Build once from grid edges. Reuse for exchanges and their transposes."""

    def __init__(self, source, target, active, receivers):
        from darcywarp_rust import Overlap

        self.source, self.target = source, target
        self.active = np.array(active, bool, copy=True)
        self.receivers = np.array(receivers, bool, copy=True)
        if self.active.shape != source.shape or self.receivers.shape != target.shape:
            raise ValueError("mask shape does not match grid")
        self.native = Overlap(
            [_flat(x) for x in (source.x, source.y, target.x, target.y)],
            self.active.ravel(),
            self.receivers.ravel(),
        )

    @cached_property
    def weights(self):
        """Reconstruct the public SciPy matrix only for diagnostic callers."""
        from .mapping import RechargeMap

        return RechargeMap(
            self.source, self.target, self.active, self.receivers
        ).weights

    def volumes(self, recharge_m3):
        v = np.asarray(recharge_m3, dtype=float)
        if v.shape != self.source.shape:
            raise ValueError("invalid soil recharge volume")
        result = self.native.volumes(_flat(v)).reshape(self.target.shape)
        paired("recharge projection", v.sum(), result.sum())
        return result

    def clear(self, session, head):
        minimum = max(
            session.controls.minimum_clearance_m,
            session.schedule.profile.root_depth_m.max(),
        )
        fields = [
            head,
            session.land.elevation,
            session.land.soil.coefficients["root_depth_m"],
        ]
        return self.native.clear(
            session._native_flow.model._native,
            [_flat(x) for x in fields],
            np.ascontiguousarray(session.aquifer.convertible, dtype=bool).ravel(),
            minimum,
        )


def decide(schedule, day, soil, days, engine=None):
    from darcywarp_rust import demand

    p, system = schedule.profile, schedule.config.system
    fields = [
        soil.smd_mm,
        np.where(soil.active, soil.paw, 0.0),
        days,
        schedule.shares,
        schedule.limits,
    ]
    args = [
        schedule.area,
        p.trigger_depletion_fraction[day],
        p.target_depletion_fraction[day],
        system.minimum_return_interval_days,
        system.application_efficiency,
        system.max_gross_application_mm_day,
    ]
    req, alloc = demand(
        [_flat(x) for x in fields],
        schedule.priority.ravel().tolist(),
        args,
        bool(schedule.season[day] and p.in_crop_season[day]),
        engine,
    )
    return req.reshape(schedule.shape), alloc.reshape(schedule.shares.shape)


def interval(native, land, supply, pet, dt):
    s, surface = land.soil, land.surface
    remaining = 86400 - s.elapsed_seconds % 86400
    if dt > remaining + 1e-7:
        raise ValueError("Soil step crosses midnight")
    s.begin_day(pet)
    end = abs(dt - remaining) < 1e-7
    names = (
        "conductivity_mm_day",
        "moisture_enhancement",
        "mobile_capacity_mm",
        "percolation_mm_day",
        "recharge_mm_day",
        "recharge_delay_days",
        "vadose_capacity_mm",
    )
    fields = [
        supply,
        s.active,
        np.where(s.active, s.paw, 0.0),
        np.where(s.active, s.raw, 0.0),
        s.smd_mm,
        s.mobile_mm,
        s.vadose_mm,
        s.daily_actual_direct_et_mm,
        s.daily_pet_mm,
        *(s.coefficients[k] for k in names),
    ]
    try:
        r = native.step(
            _flat(surface.depth), [_flat(x) for x in fields], dt, end, land.local_runoff
        )
    except RuntimeError as exc:
        raise RoutingError(str(exc)) from exc
    before = land._soil_volume()
    for target, name in (
        (s.smd_mm, "smd"),
        (s.mobile_mm, "mobile"),
        (s.vadose_mm, "vadose"),
        (s.daily_actual_direct_et_mm, "daily"),
    ):
        target[:] = r[name]
    if end:
        s.daily_pet_mm.fill(0.0)
        s._pet_registered = False
    s.elapsed_seconds += remaining if end else dt
    surface.depth = r["depth"].reshape(surface.depth.shape)
    faces = r["faces"]
    x = faces[: surface.bx.size].reshape(surface.bx.shape)
    y = faces[surface.bx.size :].reshape(surface.by.shape)
    uptake, percolation, recharge, root, direct = (
        r[k].reshape(s.shape)
        for k in ("uptake", "percolation", "recharge", "root", "direct")
    )
    residual = (
        before
        + land.soil_area * (uptake - (root + recharge) * 0.001)
        - land._soil_volume()
    )
    accepted = SurfaceSoilStep(
        uptake, percolation, recharge, root, direct * 1000, residual
    )
    return accepted, uptake, direct, x, y, r["steps"]


class Groundwater:
    """Reuse native topology while restarting every trial from the caller's state."""

    def __init__(self, aq, threads, *, sparse=False, device="cpu"):
        self.aq = aq
        nz, ny, nx = aq.active.shape
        model = RustDarcySolver3D(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=np.diff(aq.grid.x),
            dy=np.diff(aq.grid.y),
            threads=threads, sparse=sparse, device=device,
        )
        model.build_from_layers(
            z_interfaces=aq.interfaces,
            initial_head=aq.initial_head,
            kx_field=aq.k,
            ky_field=aq.k,
            kz_field=aq.kz,
            active=aq.active,
            bc_mask=aq.fixed,
            bc_values=aq.initial_head,
            pass_through=aq.pass_through,
        )
        self.model = model
        self.receivers = model._native.receivers().reshape(aq.grid.shape)
        self.area = aq.grid.area

    def solve(self, *, head, channel, seconds, recharge, wells, pumping, lateral):
        aq, m = self.aq, self.model
        dt = seconds / 86400.0
        recharge, pumping, lateral = (
            np.asarray(x, float) for x in (recharge, pumping, lateral)
        )
        if (
            not np.isfinite(dt)
            or dt <= 0.0
            or recharge.shape != aq.grid.shape
            or np.any(recharge[~self.receivers])
            or np.shape(pumping) != (len(wells),)
            or np.shape(lateral) != (aq.nreach,)
            or any(
                not np.isfinite(x).all() or np.any(x < 0)
                for x in (pumping, recharge, lateral)
            )
        ):
            raise ValueError("Invalid coupled trial")
        packages = () if aq.sfr is None else (replace(aq.sfr, lateral=lateral / dt),)
        records = validate_well_entries(
            entries=[(cell, -v / dt) for cell, v in zip(wells, pumping, strict=True)]
            or None,
            shape=aq.active.shape,
            active=aq.active,
        )
        if records is not None and aq.fixed[tuple(records.cells.T)].any():
            raise ValueError("Well needs an active free cell")
        m._history = () if channel is None else (channel,)
        try:
            current, info = m.solve(
                transient=True,
                head_prev=head,
                dt=dt,
                ss=aq.ss,
                sy=aq.sy,
                unconfined=bool(aq.convertible.any()),
                npf_cell_type=aq.convertible,
                _forcing=(
                    m._case.source,
                    recharge / self.area / dt,
                    records,
                    packages,
                    head,
                ),
                # Target 1e-12 when representable while keeping the same
                # acceptance contract as the reference for low-flow steps.
                npf_final_relative_tolerance=1e-11,
                polish_fraction=0.1,
            )
        except RuntimeError as exc:
            raise RejectedStep(str(exc)) from exc
        budget = m._coupled_budget()
        paired("recharge", recharge, budget["recharge"].sum(axis=0) * dt)
        applied = -budget["wel"] * dt
        paired("pumping", pumping, applied)
        boundary = budget["chd"] * dt
        storage = budget["storage"] * dt
        cell = check("groundwater cell", budget["residual"] * dt, budget["gross"] * dt)
        state = None
        stage = gain = outlet = np.empty(0)
        upstream = change = 0.0
        reach = Residual()
        if packages:
            net = aq.sfr.network
            depth, outflow, exchange, inflow, release, _ = info["streams"].T
            stage = depth + net.geometry[:, 2]
            gain = exchange * dt
            upstream = float(aq.sfr.inflow.sum() * dt)
            state = m.sfr_state()[0]
            sent = np.zeros_like(outflow)
            weights = aq.sfr.connection_weights()
            for j, parents in enumerate(net.predecessors):
                incoming = aq.sfr.inflow[j]
                for idx, (i, _, _) in enumerate(parents, net.connection_offsets[j]):
                    q = outflow[i] * weights[idx]
                    incoming += q
                    sent[i] += q
                paired("reach transfer", incoming, inflow[j])
            outlet = np.maximum(0.0, outflow - sent) * dt
            change = -float(release.sum() * dt)
            reach = check(
                "reach water",
                (inflow + exchange + release - outflow) * dt + lateral,
                (inflow + abs(exchange) + abs(release) + outflow) * dt + lateral,
            )
        return GroundStep(
            current,
            state,
            applied,
            stage,
            gain,
            outlet,
            upstream,
            float(boundary.clip(min=0).sum()),
            float(-boundary.clip(max=0).sum()),
            float(storage.sum()),
            change,
            max(cell, reach),
        )


def delay_gradient(session, observations):
    """Differentiate a head objective w.r.t. the delay (days) on the soil grid.

    Replay the remaining timeline on private native workspaces. Until the
    vadose store fills, the delay affects only drainage and groundwater.
    Feedback wells reintroduce a path from heads to surface water and demand.
    """
    if any(w.operating_heads is not None for w in session.schedule.config.wells):
        raise NotImplementedError(
            "Use paired scenarios for head-dependent well delivery"
        )
    aq = session.aquifer
    obs = {}
    observations = tuple(observations)
    if not observations:
        raise ValueError("Supply at least one observation")
    for j, (step, i, y, w) in enumerate(observations):
        if (
            not isinstance(step, (int, np.integer))
            or step < 0
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < aq.active.size
            or not aq.active.flat[i]
            or not np.isfinite([y, w]).all()
            or w < 0
        ):
            raise ValueError("Invalid observation")
        obs.setdefault(step, []).append((j, i, float(y), float(w)))
    live = session._state()
    original = session._native_flow, session._terrain
    scratch = Groundwater(
        aq, original[0].model.threads, sparse=session.backend == "rust-native", device=session.device
    )
    surface = terrain(session.land.surface, scratch.model._native)
    surface.track_delay()
    m = scratch.model
    simulated = np.empty(len(observations))
    last = max(obs)
    checkpoints = []
    capped = 0
    cost = 0.0
    session._native_flow, session._terrain = scratch, surface
    try:
        for t in range(last + 1):
            if session.elapsed == session.ends[-1]:
                raise ValueError("Observation after the simulation ends")
            step = session.advance()
            if step.retries or step.iterations != 1:
                raise RuntimeError("Adaptive retry or feedback, use paired scenarios")
            for j, i, y, w in obs.get(t, ()):
                simulated[j] = session.head.flat[i]
                cost += 0.5 * ((simulated[j] - y) * w) ** 2
            release, count = surface.delay_change()
            capped += count
            checkpoints.append((m.linearize().checkpoint(), step.seconds, release))
        op = m.linearize()
        seed = np.zeros_like(session.head)
        streams = np.zeros((aq.nreach, 4))
        delay = np.zeros(session.land.active.size)
        while checkpoints:
            snap, seconds, release = checkpoints.pop()
            op.restore(snap)
            for j, i, y, w in obs.get(len(checkpoints), ()):
                seed.flat[i] += (simulated[j] - y) * w * w
            g = op.action(
                {"head": seed, "sfr": streams},
                ["source", "previous", "sfr"],
                reverse=True,
            )
            seed = g["previous"]
            streams[:, 3] = g["sfr"][:, 5]
            streams[:, 1] = g["sfr"][:, 6]
            source = m._native.column_values(g["source"].ravel())
            mapped = session.mapping.native.transpose(source)
            delay += (
                release * mapped * (session.land.soil_area / 1000) * (86400 / seconds)
            )
        if not np.isfinite(cost) or not np.isfinite(delay).all():
            raise RuntimeError("Nonfinite recharge derivative")
        return {
            "cost": cost,
            "simulated": simulated,
            "gradient": delay.reshape(session.land.grid.shape),
            "capped_pixel_steps": capped,
        }
    finally:
        session._native_flow, session._terrain = original
        session._restore(live)
        m.close()
