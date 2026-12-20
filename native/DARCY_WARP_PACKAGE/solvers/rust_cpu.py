# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit FP64 layered backend. Rust owns all numerical solver workspaces.

The public layered array order is (layer, row, column). The independent
acceptance path deliberately uses the existing NumPy / SciPy implementation.
"""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from .._rust.executor import model_width
from ..physics.drn_riv_3d import _entry_records
from ..physics.evt_3d import validate_evt_entries
from ..physics.hfb_3d import validate_hfb_entries
from ..physics.sfr import ChannelState
from ..physics.wel import validate_well_entries
from ..validation.npf662_matrix_free import NPF662MatrixFreeReference
from ..validation.npf662_reference import NPF662LayeredCase
from ..validation.npf662_transient_reference import NPF662TransientReference


def _array(x, shape, dtype=float):
    x = np.asarray(x)
    if x.ndim and x.shape != shape:
        raise ValueError(f"Expected {shape}, got {x.shape}")
    if x.dtype.kind not in "buif":
        raise ValueError("Expected real numeric input")
    if dtype != float and x.dtype.kind != "b" and not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected a binary mask")
    return np.array(np.broadcast_to(x, shape), dtype=dtype, order="C", copy=True)


def _parameter(value, shape, dtype=float):
    """Retain scalar storage and cell-type inputs until native preparation."""
    return _array(value, shape if np.ndim(value) else (), dtype)


def _dense(native, name, shape, mask, *fields):
    if mask is None and all(x is None for x in fields):
        return (None,) * len(fields)
    arrays = []
    for x in fields:
        a = np.asarray(x)
        if a.dtype.kind not in "buif" or (a.ndim and a.shape != shape):
            raise ValueError(f"{name} requires scalar or full-grid numeric fields")
        arrays.append(np.ascontiguousarray(a, dtype=float).ravel())
    if mask is not None:
        if np.shape(mask) != shape:
            raise ValueError(f"Expected {shape} for {name} mask")
        mask = _array(mask, shape, bool).ravel()
    return tuple(
        v.reshape(shape)
        for v in native.boundary(name, arrays, np.ndim(fields[0]) == 0, mask)
    )


def _indices(x):
    return np.ascontiguousarray(x, dtype=np.int64).ravel()


def _well_data(wells, rates=None):
    if wells is None:
        return None
    return _indices(wells.cells), np.ascontiguousarray(
        wells.rates if rates is None else rates, dtype=float
    )


def _prepare_stresses(native, case):
    """Normalise public entry formats once. Rust compiles the CSR columns."""
    args = {"shape": case.active.shape, "active": case.active, "fixed": case.fixed}
    names = ("drn", "riv", "reducing_wel", "evt")
    columns = []
    for name, package in zip(names, ("DRN", "RIV", "WEL", "EVT"), strict=True):
        key = name + "_entries"
        raw = getattr(case, key)
        if name == "evt":
            entries = validate_evt_entries(entries=raw, **args)
        elif raw is None:
            entries = None
        else:
            # Own the Python input records for the independent audit.
            # Native compilation validates and sorts its own copy.
            levels = 1 if name == "drn" else 2
            entries = tuple(_entry_records(raw, case.active.shape, levels)) or None
            if entries and any(len(row) != levels + 2 for row in entries):
                raise ValueError(f"Wrong number of {package} levels")
        setattr(case, key, entries)
        dense = None
        if name == "drn" and case.drn_conductance is not None:
            dense = [case.drn_conductance, case.drn_elevation]
        if name == "riv" and case.riv_conductance is not None:
            dense = [case.riv_conductance, case.riv_stage, case.riv_bottom]
        if dense is not None:
            if entries is not None:
                raise ValueError(f"Both dense and sparse {package} supplied")
            columns.append((None, [x.ravel() for x in dense], None))
        elif entries is None:
            columns.append(None)
        elif name == "evt":
            columns.append(
                (
                    _indices(entries.cells),
                    [entries.parameters.ravel(), entries.knots.ravel()],
                    _indices(entries.knot_offsets),
                )
            )
        else:
            cells, *values = zip(*entries, strict=True)
            columns.append(
                (_indices(cells), [np.asarray(v, dtype=float) for v in values], None)
            )
    ends = native.prepare_stresses(columns)
    return {
        name: slice(start, stop)
        for name, start, stop in zip(names, [0, *ends[:-1]], ends, strict=True)
    }


def _channels(packages, history, dt, independent):
    if history and len(history) != len(packages):
        raise ValueError(
            "Stream schedule and accepted state have different package counts"
        )
    records, physical = [], []
    for p, pkg in enumerate(packages):
        net = pkg.network
        prescribed = np.all(pkg.reach_status == -1) and pkg.storage_weight is None
        if (net.diversions or np.any(pkg.evaporation)
                or (not prescribed and np.any(pkg.reach_status != 1))):
            raise NotImplementedError(
                "Rust routing requires active reaches or a fixed-stage package "
                "without storage, diversions or in-channel evaporation"
            )
        stored = bool(dt and pkg.storage_weight is not None)
        prev = history[p] if history else None
        if prev is None and stored:
            prev = pkg.initial_state()
        if prev is not None and prev.network_id != net.fingerprint:
            raise ValueError("Stream state belongs to another network")
        physical.append(
            replace(
                pkg, previous=prev if stored else None, timestep=dt if stored else None
            )
            if independent
            else pkg
        )
        axes = net._cell_axes if net._mapped_reaches.size else ((), (), ())
        if axes is None or len(axes) != 3:
            raise ValueError("SFR cell outside head grid")
        points, offsets = pkg.packed_sections()
        integer = [
            net._mapped_reaches,
            *axes,
            net.connection_offsets,
            net.connection_sources,
            offsets,
        ]
        fields = [
            pkg.hydraulic_geometry(),
            points,
            net.connection_fractions,
            pkg.inflow,
            pkg.lateral,
            pkg.rainfall,
        ]
        if prescribed:
            fields.append(pkg.constant_stage)
        records.append(
            (
                [_indices(v) for v in integer],
                [np.ascontiguousarray(v, dtype=float).ravel() for v in fields],
                pkg.upstream_fraction,
                [prev.upstream, prev.downstream] if stored else None,
                [
                    pkg.unit_conversion,
                    dt if stored else 0.0,
                    pkg.storage_weight if stored else 1.0,
                    pkg.depth_tolerance,
                ],
            )
        )
    return records, tuple(physical)


class RustDarcySolver3D:
    """Layered solver with native convergence checks and optional independent verification."""

    backend = "rust"
    device = "cpu"

    def __init__(
        self,
        *,
        nx,
        ny,
        nz,
        dx,
        dy=None,
        dz=None,
        device="cpu",
        threads=None,
        formulation="mf6_6_6_2_npf",
        implementation="fast",
        solver="kcycle",
        sparse=False,
    ):
        if (
            (not sparse and str(device) != "cpu")
            or str(device) not in ("cpu", "vulkan", "arc", "vulkan-software", "cuda", "rocm")
            or formulation != "mf6_6_6_2_npf"
            or implementation != "fast"
            or solver != "kcycle"
        ):
            raise ValueError("Rust requires fast layered mf6_6_6_2_npf and a supported device")
        self._sparse = bool(sparse)
        self.backend = "rust-native" if sparse else "rust"
        self.device = str(device)
        threads = model_width(threads, nx * ny * nz)
        if min(nx, ny, nz) < 1 or any(int(n) != n for n in (nx, ny, nz)):
            raise ValueError("Positive integral dimensions required")
        try:
            from darcywarp_rust import Engine
        except ImportError as exc:
            raise ImportError(
                "Build the Rust backend with python -m pip install ./rust/dw-python"
            ) from exc
        self._engine_type = Engine
        self.shape = (nz, ny, nx)
        self.dx = _array(dx, (nx,))
        self.dy = _array(dx if dy is None else dy, (ny,))
        self.dz = dz
        self.threads = threads
        self._native = None
        self._epoch = 0
        self._valid = False
        self._history = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._native = None
        self._invalidate()

    def _invalidate(self):
        self._epoch += 1
        self._valid = False

    def build_from_layers(
        self,
        *,
        z_interfaces,
        kx_field,
        ky_field,
        kz_field,
        active,
        bc_mask,
        bc_values,
        initial_head=None,
        rhs=None,
        R_field=None,
        pass_through=None,
        wel_entries=None,
        ghb_conductance=None,
        ghb_head=None,
        ghb_mask=None,
        drn_conductance=None,
        drn_elevation=None,
        drn_mask=None,
        riv_conductance=None,
        riv_stage=None,
        riv_bottom=None,
        riv_mask=None,
        drn_entries=None,
        riv_entries=None,
        reducing_wel_entries=None,
        evt_entries=None,
        hfb_entries=None,
        sfr_packages=(),
    ):
        shape = self.shape
        nz, ny, nx = shape
        active = _array(active, shape, bool)
        fixed = _array(bc_mask, shape, bool)
        passes = None if pass_through is None else _array(pass_through, shape, bool)
        masks = {"active": active, "fixed": fixed}
        k = tuple(_array(v, shape) for v in (kx_field, ky_field, kz_field))
        z = _array(z_interfaces, (nz + 1, ny, nx))
        barriers = validate_hfb_entries(entries=hfb_entries, active=active)
        grid_masks = [active.ravel(), fixed.ravel()]
        if passes is not None:
            grid_masks.append(passes.ravel())
        native = self._engine_type(
            shape,
            self.dx,
            self.dy,
            z.ravel(),
            grid_masks,
            [a.ravel() for a in k],
            list(barriers or ()),
            self.threads,
        )
        gc, gh = _dense(native, "ghb", shape, ghb_mask, ghb_conductance, ghb_head)
        dc, de = _dense(native, "drn", shape, drn_mask, drn_conductance, drn_elevation)
        rc, rs, rb = _dense(
            native, "riv", shape, riv_mask, riv_conductance, riv_stage, riv_bottom
        )
        case = NPF662LayeredCase(
            **masks,
            dx=self.dx,
            dy=self.dy,
            z_interfaces=z,
            kx=k[0],
            ky=k[1],
            kz=k[2],
            values=_array(bc_values, shape),
            initial=_array(bc_values if initial_head is None else initial_head, shape),
            source=_array(0.0 if rhs is None else rhs, shape),
            pass_through=passes,
            ghb_head=gh,
            ghb_conductance=gc,
            drn_conductance=dc,
            drn_elevation=de,
            riv_conductance=rc,
            riv_stage=rs,
            riv_bottom=rb,
            drn_entries=drn_entries,
            riv_entries=riv_entries,
            reducing_wel_entries=reducing_wel_entries,
            evt_entries=evt_entries,
            hfb_entries=barriers,
            sfr_packages=tuple(sfr_packages),
        )
        for name in ("initial", "values", "source"):
            native.check_field(name, getattr(case, name).ravel())
        wells = validate_well_entries(entries=wel_entries, shape=shape, active=active)
        recharge = _array(0.0 if R_field is None else R_field, (ny, nx))
        native.check_field("recharge", recharge.ravel())
        groups = _prepare_stresses(native, case)
        self._compute = native.enable_sparse(self.device) if self._sparse else None
        self._prepared_groups = groups
        self._native, self._case = native, case
        self._wells, self._recharge = wells, recharge
        self._history = ()
        self._invalidate()

    def update_K_fields(self, *, kx_field, ky_field, kz_field):
        k = [_array(x, self.shape) for x in (kx_field, ky_field, kz_field)]
        self._native.update_k([v.ravel() for v in k])
        self._case = replace(self._case, kx=k[0], ky=k[1], kz=k[2])
        self._invalidate()

    def _change(self, **fields):
        case = replace(self._case, **fields)
        for name in ("initial", "values", "source"):
            if name in fields:
                self._native.check_field(name, fields[name].ravel())
        if any(name.endswith("_entries") for name in fields):
            self._prepared_groups = _prepare_stresses(self._native, case)
        self._case = case
        self._invalidate()

    def update_initial_head(self, *, initial_head):
        self._change(initial=_array(initial_head, self.shape))

    def update_recharge(self, *, R_field):
        recharge = _array(R_field, self.shape[1:])
        self._native.check_field("recharge", recharge.ravel())
        self._recharge = recharge
        self._invalidate()

    def update_wel_entries(self, *, entries):
        self._wells = validate_well_entries(
            entries=entries, shape=self.shape, active=self._case.active
        )
        self._invalidate()

    def update_rhs(self, *, rhs):
        self._change(source=_array(rhs, self.shape))

    def update_boundary_values(self, *, bc_values):
        self._change(values=_array(bc_values, self.shape))

    def update_drn_entries(self, *, entries):
        self._change(drn_entries=entries)

    def update_riv_entries(self, *, entries):
        self._change(riv_entries=entries)

    def update_evt_entries(self, *, entries):
        self._change(evt_entries=entries)

    def update_reducing_wel_entries(self, *, entries):
        self._change(reducing_wel_entries=entries)

    def update_sfr_packages(self, *, packages):
        self._change(sfr_packages=tuple(packages))

    def _update_rhs_and_wel(self, *, rhs, entries):
        wells = validate_well_entries(
            entries=entries, shape=self.shape, active=self._case.active
        )
        self.update_rhs(rhs=rhs)
        self._wells = wells

    def update_ghb(self, *, ghb_conductance, ghb_head, ghb_mask=None):
        c, h = _dense(
            self._native, "ghb", self.shape, ghb_mask, ghb_conductance, ghb_head
        )
        self._change(ghb_conductance=c, ghb_head=h)

    def restore_sfr_state(self, *, states):
        if len(states) != len(self._case.sfr_packages):
            raise ValueError("Stream state count")
        self._history = tuple(states)
        self._invalidate()

    def sfr_state(self):
        return self._history

    def _audit_forcing(self, rhs, recharge, wells):
        """Reassemble from original fields for the independent physical audit."""
        active = self._case.active
        if np.any(recharge[~active.any(axis=0)] != 0):
            raise ValueError("No recharge receiver")
        top = active.argmax(axis=0)
        r = np.zeros_like(rhs)
        np.put_along_axis(
            r, top[None], (recharge * (self.dy[:, None] * self.dx))[None], axis=0
        )
        source = rhs + r
        gross = np.abs(rhs) + np.abs(r)
        if wells is not None:
            np.add.at(source, tuple(wells.cells.T), wells.rates)
            np.add.at(gross, tuple(wells.cells.T), abs(wells.rates))
        return source, np.maximum(gross, abs(source)), r

    def solve(
        self,
        *,
        transient=False,
        dt=None,
        head_prev=None,
        ss=0.0,
        sy=0.0,
        unconfined=False,
        npf_cell_type=None,
        npf_final_relative_tolerance=1e-10,
        npf_final_physical_tolerance=1e-12,
        npf_final_head_tolerance_m=1e-8,
        linear_tolerance=1e-10,
        polish_fraction=0.9,
        acceptance_mode="native",
        npf_layout="packed",
        npf_krylov_method="auto",
        max_cycles=400,
        max_outer=80,
        krylov_restart=24,
        return_info=True,
        _forcing=None,
        _factor=1.0,
        _schedule=None,
    ):
        if self._native is None:
            raise RuntimeError("Build the model first")
        if npf_layout != "packed" or npf_krylov_method not in ("auto", "fgmres"):
            raise ValueError("Rust requires packed storage and auto or fgmres")
        if acceptance_mode not in ("independent", "native"):
            raise ValueError("Unknown acceptance mode")
        if transient and (head_prev is None or dt is None or not dt > 0.0):
            raise ValueError("Transient flow requires previous heads and positive dt")
        if not transient and (dt is not None or head_prev is not None):
            raise ValueError("Set transient=True for storage")
        start = perf_counter()
        base = self._case
        if _forcing is None:
            _forcing = (
                base.source,
                self._recharge,
                self._wells,
                base.sfr_packages,
                base.initial,
            )
        rhs, recharge, wells, packages, initial = _forcing
        duration = float(dt) if transient else 0.0
        independent = acceptance_mode == "independent"
        records, packages = _channels(packages, self._history, duration, independent)
        types = _parameter(
            int(unconfined) if npf_cell_type is None else npf_cell_type,
            self.shape,
            np.int32,
        )
        if types.any() and not unconfined:
            raise ValueError("Convertible cells require unconfined=True")
        groups = self._prepared_groups
        prev = _array(head_prev, self.shape) if transient else None
        ss, sy = _parameter(ss, self.shape), _parameter(sy, self.shape)
        empty = np.empty(0)
        args = [
            initial,
            base.values,
            rhs,
            base.ghb_conductance,
            base.ghb_head,
            prev,
            ss,
            sy,
        ]
        old = self._native.checkpoint() if self._valid and independent else None
        clock = perf_counter()
        result = self._native.solve(
            [(empty if x is None else x).ravel() for x in args],
            types.ravel(),
            duration,
            (
                _factor,
                np.ascontiguousarray(recharge, dtype=float).ravel(),
                _well_data(wells),
            ),
            records,
            [max_outer, max_cycles, krylov_restart],
            [
                npf_final_relative_tolerance,
                npf_final_physical_tolerance,
                npf_final_head_tolerance_m,
                linear_tolerance,
                polish_fraction,
            ],
            npf_krylov_method == "fgmres",
            independent,
            None if _schedule is None else _schedule[0],
        )
        audit = perf_counter()
        head = result.pop("head").reshape(
            self.shape if _schedule is None else (-1, *self.shape)
        )
        r = result.pop("recharge").reshape(self.shape)
        order = result.pop("order")
        if _schedule is None:
            periods = [result]
            result["seconds"] = audit - clock
        else:
            periods = result["periods"]
            result = periods[-1]
            _, duration, wells = _schedule
        streams = np.empty((len(order), 6))
        streams[order] = result.pop("streams").reshape(-1, 6)
        checks = None
        try:
            if independent:
                source, gross, audit_recharge = self._audit_forcing(
                    rhs * _factor, recharge, wells
                )
                if not (
                    np.array_equal(r, audit_recharge)
                    and np.array_equal(source.ravel(), result.pop("source"))
                    and np.array_equal(gross.ravel(), result.pop("gross"))
                ):
                    raise RuntimeError(
                        "Native sources disagree with independent assembly"
                    )
                case = replace(
                    base,
                    cell_type=types,
                    initial=initial,
                    source=source,
                    source_gross=gross,
                    sfr_packages=packages,
                )
                ref = (
                    NPF662TransientReference(
                        case=case, previous=prev, dt=dt, ss=ss, sy=sy
                    )
                    if transient
                    else NPF662MatrixFreeReference(case=case)
                )
                checks, _fields = ref.evaluate(
                    head=head,
                    relative_tolerance=npf_final_relative_tolerance,
                    physical_tolerance=npf_final_physical_tolerance,
                    head_tolerance_m=npf_final_head_tolerance_m,
                )
                if not checks["independent_accepted"]:
                    raise RuntimeError(
                        f"Independent residual failed, RMS {checks['physical_rms']:.5g}, relative {checks['relative_cell_imbalance']:.5g}"
                    )
            offset = 0
            history = []
            for pkg in packages:
                part = streams[offset : offset + len(pkg.inflow)]
                history.append(
                    ChannelState(
                        upstream=part[:, 3],
                        downstream=part[:, 1],
                        network_id=pkg.network.fingerprint,
                    )
                    if pkg.storage_weight is not None
                    else None
                )
                offset += len(part)
        except Exception:
            if old is not None:
                self._native.restore(old)
            else:
                self._invalidate()
            raise
        self._valid = True
        self._history = tuple(history)
        self._order, self._groups = order, groups
        self._last = (streams, wells, r, duration)
        for j, period in enumerate(periods):
            self._epoch += 1
            public = np.empty_like(streams)
            if period is result:
                public[:] = streams
            else:
                public[order] = period.pop("streams").reshape(-1, 6)
            if self._sparse:
                period["compute"] = dict(self._compute, threads=self.threads,
                                         iterations=period["krylov_iterations"])
                period["krylov_method"] = "GMRES"
            period.update(
                backend=self.backend,
                acceptance_mode=acceptance_mode,
                independent_audit_performed=independent,
                npf_layout="packed",
                converged=True,
                stop_reason="accepted",
                numerical_setup_seconds=clock - start if not j else 0.0,
                independent_acceptance_seconds=perf_counter() - audit
                if independent
                else 0.0,
                independent_acceptance=checks,
                revision=self._epoch,
                streams=public,
                physical_acceptance={
                    k: period[k]
                    for k in (
                        "physical_rms",
                        "relative_cell_imbalance",
                        "signed_imbalance",
                        "max_cell_residual",
                    )
                },
            )
        if _schedule is not None:
            return head, {
                "converged": True,
                "accepted_steps": len(periods),
                "periods": periods,
                "backend": self.backend,
            }
        return (head, result) if return_info else head

    def _coupled_budget(self):
        """Water ledger for a recharge, pumping and stream trial."""
        if not self._valid:
            raise RuntimeError("No accepted solution")
        _, wells, recharge, _ = self._last
        data = self._native.coupled_budget(recharge.ravel(), _well_data(wells))
        return dict(
            **{k: v.reshape(self.shape) for k, v in data.items()},
            recharge=recharge,
            wel=np.empty(0) if wells is None else wells.rates,
        )

    def budget(self):
        if not self._valid:
            raise RuntimeError("No accepted solution")
        streams, wells, r, dt = self._last
        data = self._native.budget()
        return dict(
            **{
                k: data[k].reshape(self.shape)
                for k in ("storage", "ghb", "source", "chd", "residual")
            },
            flux=data["flux"].reshape(self.shape + (3,)),
            recharge=r.copy(),
            streams=streams.copy(),
            wel=np.empty(0) if wells is None else wells.rates.copy(),
            dt=dt,
            **{k: data["stress"][v] for k, v in self._groups.items()},
        )

    def solve_transient_npf(
        self,
        *,
        dt,
        head_prev,
        source_factors=None,
        recharge_rates=None,
        wel_rates=None,
        sfr_forcing=None,
        steps=None,
        **kwargs,
    ):
        times = np.asarray(dt, dtype=float)
        if times.ndim > 1:
            raise ValueError("Expected scalar or 1D timestep lengths")
        if steps is not None and (
            not isinstance(steps, (int, np.integer)) or steps < 1
        ):
            raise ValueError("Expected a positive integer number of steps")
        if times.ndim == 0:
            if steps is None:
                if source_factors is not None and np.ndim(source_factors):
                    steps = len(source_factors)
                elif np.ndim(recharge_rates) == 3:
                    steps = len(recharge_rates)
                elif wel_rates is not None:
                    steps = len(wel_rates)
                elif sfr_forcing is not None:
                    steps = len(sfr_forcing)
                else:
                    steps = 1
            times = np.full(steps, times.item())
        n = len(times)
        if steps is not None and steps != n:
            raise ValueError("Schedule length mismatch")
        if kwargs.get("return_info", True) is not True:
            raise ValueError("The history driver requires return_info=True")
        if not n or not np.isfinite(times).all() or np.any(times <= 0):
            raise ValueError("Invalid timestep lengths")
        factors = np.broadcast_to(
            1.0 if source_factors is None else source_factors, (n,)
        )
        rates = np.asarray(self._recharge if recharge_rates is None else recharge_rates)
        if rates.dtype.kind not in "buif":
            raise ValueError("Expected real numeric recharge rates")
        # Convert before broadcasting to preserve the zero-stride constant schedule.
        rates = np.broadcast_to(rates.astype(float, copy=False), (n, *self.shape[1:]))
        if not np.isfinite(factors).all() or not np.isfinite(rates).all():
            raise ValueError("Nonfinite schedule")
        wells = (
            [self._wells] * n
            if wel_rates is None
            else [
                validate_well_entries(
                    entries=x, shape=self.shape, active=self._case.active
                )
                for x in wel_rates
            ]
        )
        packages = [self._case.sfr_packages] * n if sfr_forcing is None else sfr_forcing
        if len(wells) != n or len(packages) != n:
            raise ValueError("Schedule length mismatch")
        head = _array(head_prev, self.shape)
        # Independent acceptance needs a callback after every physical state.
        # A varying SFR package can also change the network between steps.
        if sfr_forcing is None and kwargs.get("acceptance_mode", "native") == "native":
            depths = (
                np.empty(0)
                if rates.strides[0] == 0
                else np.ascontiguousarray(rates).ravel()
            )
            schedule = (
                [
                    np.ascontiguousarray(times),
                    np.ascontiguousarray(factors, dtype=float),
                    depths,
                ],
                None if wel_rates is None else [_well_data(w) for w in wells],
            )
            return self.solve(
                transient=True,
                dt=times[0],
                head_prev=head,
                _forcing=(self._case.source, rates[0], wells[0], packages[0], head),
                _schedule=(schedule, float(times[-1]), wells[-1]),
                **kwargs,
            )
        heads = []
        periods = []
        for j, t in enumerate(times):
            head, info = self.solve(
                transient=True,
                dt=t,
                _factor=factors[j],
                head_prev=head,
                _forcing=(
                    self._case.source,
                    rates[j],
                    wells[j],
                    packages[j],
                    head,
                ),
                **kwargs,
            )
            heads.append(head)
            periods.append(info)
        return np.stack(heads), {
            "converged": True,
            "accepted_steps": n,
            "periods": periods,
            "backend": "rust",
        }

    def linearize(self):
        return RustLinearization(self)

    def history_gradient(self, periods, observations, *, block=None):
        """Differentiate a transient template from its original previous head.

        Each (dt, factor) scales the entire prescribed source, including WEL
        and recharge. Observations are (step, flat cell, target, inverse SD).
        This uses native residual checks on replay and leaves live state alone.
        """
        if not self._valid or self._last[-1] <= 0:
            raise RuntimeError("Solve a transient template first")
        periods = [tuple(row) for row in periods]
        if block is None:
            block = max(1, int(np.ceil(np.sqrt(len(periods)))))
        if not isinstance(block, (int, np.integer)) or block < 1:
            raise ValueError("A positive checkpoint block length is required")
        result = self._native.history_gradient(
            periods, [tuple(row) for row in observations], block
        )
        op = self.linearize()
        g = result["gradient"]
        for key in g:
            if key == "source_factors":
                continue
            shape = (
                (len(self._order), 2)
                if key == "initial_stream"
                else op._shape(key, True)
            )
            g[key] = g[key].reshape(shape)
            if key in ("initial_stream", "sfr"):
                g[key] = g[key][np.argsort(self._order)]
        return result

    def log_k_objective(self, control, observations, *, prior_weight=0.0, **options):
        """Evaluate one log multiplier per cell, relative to the last build.

        A zero-centred independent Gaussian prior uses inverse standard
        deviations in prior_weight. This is a steady, stateless calibration
        map so repeated line-search evaluations start with identical heads.
        """
        if self._native is None:
            raise RuntimeError("Build the model first")
        if options.get("transient") or not options.get("return_info", True):
            raise ValueError("Use a steady solve with return_info=True")
        z, w = (_parameter(x, self.shape) for x in (control, prior_weight))
        scaled, prior = self._native.log_update(z.ravel(), w.ravel())
        kx, ky, kz = (v.reshape(self.shape) for v in scaled)
        self._case = replace(self._case, kx=kx, ky=ky, kz=kz)
        self._invalidate()
        head, info = self.solve(**options)
        loss, g = self._native.log_k_gradient(
            [tuple(row) for row in observations], prior
        )
        return loss, g.reshape(self.shape), head, info

    def log_k_gradient(self, observations):
        """Observations are (flat cell, target, inverse standard deviation)."""
        if not self._valid:
            raise RuntimeError("No accepted solution")
        loss, g = self._native.log_k_gradient([tuple(row) for row in observations])
        return loss, g.reshape(self.shape)


class RustLinearization:
    """Actions on the last accepted physical state, or a replayed checkpoint.

    The raw action accepts 7 stream input columns (external, lateral, rain,
    bed K, roughness, previous inflow and previous outflow) and 4 output
    columns (depth, outflow, exchange and inflow). Public reach order is
    independent of the internal topological sort.
    """

    def __init__(self, solver):
        self.solver = solver
        self._replay = None
        self.diagnostics = {}
        self.refresh()

    def refresh(self, *, conductivity_changed=False):
        s = self.solver
        if s is None or not s._valid:
            raise RuntimeError("Linearization needs an accepted state")
        self._epoch = s._epoch
        self._engine = s._native
        self._order = s._order
        self._groups = s._groups
        self._wells = s._last[1]
        self._replay = None

    def close(self):
        self.solver = self._engine = self._replay = None

    def _check(self):
        if (
            self.solver is None
            or self._epoch != self.solver._epoch
            or not self.solver._valid
        ):
            raise RuntimeError("Stale linearization, refresh after an accepted solve")

    def checkpoint(self):
        self._check()
        return (
            self._engine.checkpoint(),
            self._order.copy(),
            self._groups.copy(),
            self._wells,
        )

    def restore(self, saved):
        self._check()
        if self._replay is None:
            self._replay = self.solver._native.workspace()
        snap, order, groups, wells = saved
        self._replay.restore(snap)
        self._engine = self._replay
        self._order, self._groups, self._wells = order, groups, wells

    def _shape(self, key, controls):
        if key in ("conductivity", "flux"):
            return (*self.solver.shape, 3)
        if key == "sfr":
            return (len(self._order), 7 if controls else 4)
        if key == "stress":
            n = self._groups["evt"].stop
            return (n, 4) if controls else (n,)
        if key == "hfb":
            return (len(self.solver._case.hfb_entries or ()),)
        return self.solver.shape

    def _result(self, data, reverse):
        self.diagnostics = {
            "iterations": data.pop("iterations"),
            "true_relative": data.pop("relative"),
        }
        for key in data:
            data[key] = data[key].reshape(self._shape(key, reverse))
            if key == "sfr":
                data[key] = data[key][np.argsort(self._order)]
        return data

    def _forcing_direction(self, seeds):
        data = dict(seeds)
        if "recharge" not in data and "wel" not in data:
            return data
        s = self.solver
        recharge = _array(data.pop("recharge", 0.0), s.shape[1:])
        source = _array(data.pop("source", 0.0), s.shape)
        entries = None
        if "wel" in data:
            wells = data.pop("wel")
            if self._wells is None or np.shape(wells) != (len(self._wells),):
                raise ValueError("Expected one signed rate per well")
            entries = _well_data(self._wells, wells)
        data["source"] = self._engine.forcing_direction(
            source.ravel(), recharge.ravel(), entries
        ).reshape(s.shape)
        return data

    def _controls(self, fields):
        extra = set(fields).intersection(("recharge", "wel"))
        if "wel" in extra and self._wells is None:
            raise ValueError("No accepted well entries")
        return list(dict.fromkeys("source" if k in extra else k for k in fields))

    def _pullback(self, result, fields):
        """Transpose of recharge depth times area and additive signed wells."""
        if "recharge" in fields or "wel" in fields:
            cells = _indices(self._wells.cells) if "wel" in fields else None
            r, q = self._engine.forcing_transpose(result["source"].ravel(), cells)
            if "recharge" in fields:
                result["recharge"] = r.reshape(self.solver.shape[1:])
            if "wel" in fields:
                result["wel"] = q
        if "source" not in fields:
            result.pop("source", None)
        return result

    def action(self, seeds, fields, *, reverse=False):
        self._check()
        fields = tuple(fields)
        if not reverse:
            seeds = self._forcing_direction(seeds)
        data = {}
        for key, x in seeds.items():
            a = np.asarray(x, dtype=float)
            if a.shape != self._shape(key, not reverse):
                raise ValueError(f"Invalid {key} seed shape")
            if key == "sfr":
                a = a[self._order]
            data[key] = a.ravel()
        keys = self._controls(fields) if reverse else list(fields)
        out = self._result(self._engine.action(data, keys, reverse), reverse)
        return self._pullback(out, fields) if reverse else out

    def jvp(self, direction, *, face_flows=False, boundary_flows=False):
        fields = ["head"]
        if face_flows:
            fields.append("flux")
        if boundary_flows:
            fields.extend(["ghb", "stress", "sfr"])
        data = self.action(direction, fields)
        result = [data["head"]]
        if face_flows:
            result.append(data["flux"])
        if boundary_flows:
            result.append(
                dict(
                    ghb=data["ghb"],
                    sfr=data["sfr"],
                    **{key: data["stress"][sl] for key, sl in self._groups.items()},
                )
            )
        return tuple(result) if len(result) > 1 else result[0]

    def vjp(
        self,
        head_weights,
        *,
        face_forcing=None,
        boundary_forcing=None,
        fields=("conductivity", "source"),
    ):
        seeds = {"head": head_weights}
        if face_forcing is not None:
            seeds["flux"] = face_forcing
        if boundary_forcing:
            seeds["stress"] = np.zeros(self._shape("stress", False))
            for key, v in boundary_forcing.items():
                if key in ("ghb", "sfr"):
                    seeds[key] = v
                else:
                    seeds["stress"][self._groups[key]] = v
        return self.action(seeds, fields, reverse=True)

    def objective_gradient(
        self, residual, weights, *, fields=("conductivity", "source")
    ):
        self._check()
        r, w = (_array(x, self.solver.shape).ravel() for x in (residual, weights))
        fields = tuple(fields)
        loss, result = self._engine.objective_gradient(r, w, self._controls(fields))
        return loss, self._pullback(self._result(result, True), fields)
