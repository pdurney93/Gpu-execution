# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conservative coupling of native DarcyWarp with accepted hydraulic packets.

Times in the interchange are seconds. DarcyWarp uses days here. All exchanged
amounts are actual signed interval volumes in cubic metres, not endpoint rates.
The scheduler decides whether a trial becomes the next accepted state.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from .physics.inputs_3d import binary_mask
from .solvers.native_2d import NativeDarcySolver2D
from .transport import (
    CoupledTransportSolver,
    ExchangeLinks,
    FlowInterval,
    StructuredGrid3D,
    import_flow_interval,
    import_transport_grid,
)
from .transport_receipts import AcceptedWaterReceipt

_SECONDS_PER_DAY = 86400.0


def _immutable(array):
    source = np.asarray(array, dtype=np.float64, order="C")
    return np.frombuffer(source.tobytes(), dtype=np.float64).reshape(source.shape)


def _same_faces(a, b):
    return a.shape == b.shape and np.allclose(a, b, atol=1e-9, rtol=1e-14)


def _parents(grid, target):
    """Map aligned fine columns to parent groundwater cells. Do not rescale m³."""
    sy, ry = divmod(grid.ny, target.ny)
    sx, rx = divmod(grid.nx, target.nx)
    if (
        ry
        or rx
        or not sy
        or not sx
        or not _same_faces(grid.x_faces[::sx], target.x_faces)
        or not _same_faces(grid.y_faces[::sy], target.y_faces)
    ):
        raise ValueError("Richards horizontal faces must align with the groundwater grid")
    rows = np.arange(grid.ny) // sy
    cols = np.arange(grid.nx) // sx
    return (rows[:, None] * target.nx + cols).ravel()


def _links(first, cells, second, parents, amounts):
    used = amounts != 0.0
    return ExchangeLinks(
        first, cells[used], second, parents[used], amounts[used], absolute_volumes=np.abs(amounts[used])
    )


def _without_linked_faces(packet, prepared, top):
    # The shared link replaces a measured exterior flux. Leaving it in the
    # local packet as well would remove the same water twice.
    qz = prepared.qz_volume.copy()
    qz[0] = 0.0
    if top:
        qz[-1] = 0.0
    absolute = prepared.absolute_face_volumes
    if absolute is not None:
        az = absolute[2].copy()
        az[0] = 0.0
        if top:
            az[-1] = 0.0
        absolute = (*absolute[:2], az)
    return replace(packet, qz_volume=qz, absolute_face_volumes=absolute)


def _without_infiltration(packet, prepared, link):
    """Replace declared gross surface sinks and returns with shared links."""

    def remaining(volumes, coupled):
        total = np.bincount(link.first_cells, weights=coupled, minlength=volumes.size)
        if np.any(total > volumes + 1e-12 + 1e-10 * total):
            raise ValueError(
                "surface predictor must already account for gross soil infiltration and return"
            )
        return np.maximum(0.0, volumes - total).reshape(prepared.shape)

    return replace(
        packet,
        injection_volume=remaining(prepared.injection_volume, np.maximum(-link.volumes, 0.0)),
        extraction_volume=remaining(prepared.extraction_volume, np.maximum(link.volumes, 0.0)),
    )


def _same_grid(a, b):
    return (
        a.shape == b.shape
        and np.array_equal(a.active, b.active)
        and _same_faces(a.x_faces, b.x_faces)
        and _same_faces(a.y_faces, b.y_faces)
        and _same_faces(a.z_faces, b.z_faces)
    )


@dataclass(frozen=True, eq=False)
class HydraulicTrial:
    """Candidate step with gross transfers retained per donor and recipient."""

    start_time: float
    end_time: float
    head: np.ndarray
    receipt: AcceptedWaterReceipt
    exchanges: tuple[ExchangeLinks, ...]
    surface_volume_end_m3: np.ndarray | None
    compute: dict
    _packets: dict
    _local_recharge: np.ndarray

    def transport_intervals(
        self,
        *,
        groundwater_water_start,
        groundwater_water_end,
        injection_concentration=0.0,
        dispersion=0.0,
    ):
        """Create external-only FlowIntervals for CoupledTransportSolver.

        Supply physical mobile inventories in m³, not Sy or Ss. Their change
        must match the accepted hydraulic storage. Pass the returned intervals
        and this trial's exchanges together to the transport solver.
        """
        r = self.receipt
        shape = (1, *self.head.shape)
        start, end = [
            np.asarray(x, dtype=np.float64) for x in (groundwater_water_start, groundwater_water_end)
        ]
        for water in (start, end):
            if (
                water.shape != shape
                or not np.all(np.isfinite(water))
                or np.any(water < 0.0)
                or np.any(water[0][~r.active] != 0.0)
            ):
                raise ValueError("invalid mobile groundwater inventory")
        if not np.allclose(end[0] - start[0], r.dt * r.storage_uptake_rate, atol=1.0e-10, rtol=1.0e-9):
            raise ValueError("mobile inventory change does not match accepted storage")
        incoming = np.maximum(self._local_recharge, 0.0)
        outgoing = np.maximum(-self._local_recharge, 0.0)
        for name, component in r.source_components.items():
            if name not in ("contact", "recharge"):
                incoming += component.injection_rate
                outgoing += component.extraction_rate
        flow = FlowInterval(
            self.start_time,
            self.end_time,
            start,
            end,
            r.dt * r.qx_rate[None],
            r.dt * r.qy_rate[None],
            np.zeros((2, *r.shape)),
            injection_volume=r.dt * incoming[None],
            extraction_volume=r.dt * outgoing[None],
            injection_concentration=injection_concentration,
            dispersion=dispersion,
            label="native groundwater",
        )
        return dict(self._packets, groundwater=flow)


@dataclass(frozen=True, eq=False)
class _Checkpoint:
    owner: object
    time: float
    head: np.ndarray
    water: dict
    grids: dict


class HydraulicSession:
    """Trial, accept and reject interface for a surface/soil/groundwater scheduler.

    The supplied model holds static fields, independent external sources and
    optional wells. A trial never changes that model's forcing or accepted
    heads. Raw surface and soil packets can come from separate installations.
    """

    def __init__(self, model, *, initial_head, start_time=0.0, origin=(0.0, 0.0)):
        if not isinstance(model, NativeDarcySolver2D) or model.T_field_host is None:
            raise TypeError("supply a built native DarcyWarp 2D model")
        if not np.isfinite(start_time):
            raise ValueError("start_time must be finite")
        self.model = model
        self._grid_revision = model._grid_revision
        self.groundwater_grid = StructuredGrid3D(
            model.nx,
            model.ny,
            1,
            x_faces=float(origin[0]) + np.arange(model.nx + 1) * model.dx,
            y_faces=float(origin[1]) + np.arange(model.ny + 1) * model.dx,
            active=model.active_host[None] != 0,
        )
        self._state = _Checkpoint(
            object(),
            float(start_time),
            _immutable(model._field(initial_head, "initial_head")),
            MappingProxyType({}),
            MappingProxyType({}),
        )
        self._pending = None

    @property
    def head(self):
        return self._state.head.copy()

    @property
    def current_time(self):
        return self._state.time

    def checkpoint(self):
        """Return an immutable accepted state. Pending trials are excluded."""
        return self._state

    def restore(self, checkpoint):
        if not isinstance(checkpoint, _Checkpoint) or checkpoint.owner is not self._state.owner:
            raise ValueError("checkpoint belongs to a different hydraulic session")
        self._pending = None
        self._state = checkpoint

    def _prepare(self, name, source, end):
        raw_grid, raw_interval = source
        grid = import_transport_grid(raw_grid)
        packet = import_flow_interval(raw_interval)
        if packet.start_time != self.current_time or packet.end_time != end:
            raise ValueError(f"{name} interval does not match the session clock")
        prepared = packet.prepare(grid)
        if name in self._state.water:
            if not _same_grid(grid, self._state.grids[name]):
                raise ValueError(f"{name} grid changed after acceptance")
            prior = self._state.water[name]
            if prior.shape != grid.shape or not np.allclose(
                prior.ravel(), prepared.water_start, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(f"{name} inventory does not continue the accepted state")
        return grid, packet, prepared

    def trial(
        self,
        *,
        end_time,
        solve_arguments,
        richards=None,
        flood=None,
        surface_bed=None,
        contact_mask=None,
        recharge_mode=None,
        link_soil_surface=False,
    ):
        """Propose one signed exchange using matched, chronological producer intervals.

        `richards` and `flood` are (grid, interval) pairs or their schema-v1
        payload equivalents. Pass an explicit recharge_mode of 'add' or 'replace'
        if the model already has recharge and soil leakage is supplied.
        The flood packet must be the predictor before this groundwater exchange.
        Set link_soil_surface=True when the predictor has already accounted
        for top soil fluxes as surface extraction and injection. This moves
        those fluxes to separate shared links. Then direct groundwater contact
        is off unless an explicit contact mask selects it.
        """
        if self.model._grid_revision is not self._grid_revision:
            raise RuntimeError("model was rebuilt, start a new hydraulic session")
        end_time = float(end_time)
        if not np.isfinite(end_time) or end_time <= self.current_time:
            raise ValueError("end_time must advance the hydraulic clock")
        if self._pending is not None:
            raise RuntimeError("accept or reject the outstanding trial first")
        if self._state.water and set(self._state.water) != {
            k for k, v in (("richards", richards), ("flood", flood)) if v is not None
        }:
            raise ValueError("continue the same coupled domains after acceptance")
        if (richards is None and flood is None) or (
            flood is None and (surface_bed is not None or contact_mask is not None)
        ):
            raise ValueError("supply the corresponding hydraulic interval")
        if link_soil_surface and (flood is None or richards is None):
            raise ValueError("link_soil_surface requires both soil and flood packets")
        dt = (end_time - self.current_time) / _SECONDS_PER_DAY
        args = dict(solve_arguments)
        reserved = {
            "head_prev",
            "initial_head",
            "dt",
            "transient",
            "return_info",
            "fixed_contact_head",
            "fixed_contact_mask",
            "fixed_contact_flux",
            "surface_reservoir",
        }
        if reserved & args.keys():
            raise ValueError("the session owns previous heads, timing and contact fields")
        # Share only immutable inputs and the numerical workspace. Never stage
        # trial recharge, receipts or accepted-rate tokens on the donor model.
        m = copy(self.model)
        m._accepted_well_states, m._accepted_boundaries, m._accepted_water_receipts = {}, {}, {}
        m.enable_water_receipts()
        base = self.model._recharge_input_host.copy()
        recharge = np.zeros(m.shape)
        exchanges, water, packets, grids = [], {}, {}, {}
        if richards is not None:
            grid, packet, p = self._prepare("richards", richards, end_time)
            parent = _parents(grid, self.groundwater_grid)
            # Interchange z increases upward. Integrated downward flow across
            # the physical bottom is positive recharge, including BDF2 history.
            bottom = -p.qz_volume[0].ravel()
            if np.any((bottom != 0.0) & (~m.free.ravel()[parent] | ~grid.active[0].ravel())):
                raise ValueError("Richards leakage targets an inactive or prescribed cell")
            if recharge_mode not in (None, "add", "replace"):
                raise ValueError("expected recharge_mode='add' or 'replace'")
            if recharge_mode is None and np.any(base[m.free] != 0.0):
                raise ValueError("choose recharge_mode explicitly to avoid double counting")
            if recharge_mode == "replace":
                base.fill(0.0)
            volume = np.bincount(parent, weights=bottom, minlength=m.nx * m.ny)
            recharge = volume.reshape(m.shape) / (m.dx**2 * dt)
            exchanges.append(_links("richards", np.arange(bottom.size), "groundwater", parent, bottom))
            water["richards"] = _immutable(p.water_end.reshape(grid.shape))
            grids["richards"] = grid
            packets["richards"] = _without_linked_faces(packet, p, link_soil_surface)
            if link_soil_surface:
                top = -p.qz_volume[-1].ravel()
                soil_cells = (grid.nz - 1) * top.size + np.arange(top.size)
                infiltration = _links("flood", parent, "richards", soil_cells, top)
                exchanges.append(infiltration)
        elif recharge_mode is not None:
            raise ValueError("recharge_mode requires Richards leakage")
        m.update_R_in_place(base + recharge)
        if flood is not None:
            grid, packet, p = self._prepare("flood", flood, end_time)
            if (
                grid.shape != self.groundwater_grid.shape
                or not _same_faces(grid.x_faces, self.groundwater_grid.x_faces)
                or not _same_faces(grid.y_faces, self.groundwater_grid.y_faces)
            ):
                raise ValueError("a co-located one-layer flood grid is required")
            if np.any(p.qz_volume != 0.0):
                raise ValueError("surface predictors must exclude vertical exchange")
            grids["flood"] = grid
            if link_soil_surface:
                if not np.all(grid.active.ravel()[infiltration.first_cells]):
                    raise ValueError("soil infiltration requires active surface cells")
                packet = _without_infiltration(packet, p, infiltration)
            eligible = grid.active[0] & m.free
            default_mask = np.zeros_like(eligible) if link_soil_surface else eligible
            mask = (
                default_mask
                if contact_mask is None
                else binary_mask(value=contact_mask, name="contact_mask", shape=m.shape).astype(bool)
            )
            if np.any(mask & ~eligible):
                raise ValueError("surface contact requires overlapping active free cells")
            if surface_bed is None and np.any(mask):
                raise ValueError("surface_bed is required for direct groundwater contact")
            bed = m._field(0.0 if surface_bed is None else surface_bed, "surface_bed")
            predictor = p.water_end.reshape(m.shape)
            args["surface_reservoir"] = (mask, bed, predictor)
        # A producer packet is indivisible. Any retry must use a new
        # common interval from all producers, including soil and surface.
        if args.pop("use_device_transient_fast_path", False):
            args.pop("adaptive_dt_enabled", None)
        args.setdefault("formulation", "unconfined")
        head, info = m.solve(
            **args,
            transient=True,
            dt=dt,
            initial_head=self._state.head,
            head_prev=self._state.head,
            return_info=True,
        )
        receipt = m.accepted_water_receipt(head=head, info=info)
        surface = None
        if flood is not None:
            surface = _immutable(info["surface_volume_end_m3"])
            amounts = (surface - predictor).ravel()
            cells = np.arange(amounts.size)
            exchanges.append(_links("groundwater", cells, "flood", cells, amounts))
            water["flood"] = _immutable(surface[None])
            packets["flood"] = replace(packet, water_volume_end=surface[None])
        trial = HydraulicTrial(
            self.current_time,
            end_time,
            _immutable(head),
            receipt,
            tuple(exchanges),
            surface,
            info["compute"],
            MappingProxyType(packets),
            _immutable(np.where(m.free, base * m.dx**2, 0.0)),
        )
        candidate = _Checkpoint(
            self._state.owner, end_time, trial.head, MappingProxyType(water), MappingProxyType(grids)
        )
        self._pending = trial, candidate
        return trial

    def _check(self, trial, *, committing=True):
        if self._pending is None or self._pending[0] is not trial:
            raise ValueError("foreign or stale hydraulic trial")
        if committing and self.model._grid_revision is not self._grid_revision:
            raise RuntimeError("model was rebuilt, start a new hydraulic session")

    def accept(self, trial):
        """Publish only the current candidate after the other domains agree."""
        self._check(trial)
        self._state = self._pending[1]
        self._pending = None

    def accept_with_transport(self, trial, *, transport, record_exchange=False, **inventories):
        """Advance the solute ledger and commit this trial only on success.

        CoupledTransportSolver.advance restores its own state on any failed
        solve. Water remains pending so callers can retry or reject explicitly.
        """
        self._check(trial)
        if not isinstance(transport, CoupledTransportSolver):
            raise TypeError("expected a CoupledTransportSolver")
        expected = dict(self._pending[1].grids, groundwater=self.groundwater_grid)
        if set(expected) != set(transport.grids) or any(
            not _same_grid(grid, transport.grids[name]) for name, grid in expected.items()
        ):
            raise ValueError("transport grids do not match this hydraulic trial")
        packets = trial.transport_intervals(**inventories)
        report = transport.advance(packets, trial.exchanges, record_exchange=record_exchange)
        self.accept(trial)
        return report

    def reject(self, trial):
        """Discard the candidate. The next trial starts at the last accepted head."""
        self._check(trial, committing=False)
        self._pending = None
