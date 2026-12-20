# SPDX-License-Identifier: AGPL-3.0-or-later
"""In-memory DarcyWarp 2D interface to the FP64 Rust solver.

All trial heads, rates and masks belong to the call. Only numerical buffers
and worker threads persist in the extension. Positive recharge enters the
aquifer. Positive DRN, RIV and surface contact rates leave the aquifer.
"""

from __future__ import annotations

import operator
from copy import copy
from functools import wraps
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .._retained import RetainedStateIdentifier
from ..physics import (
    compute_ghb_factor_from_raw_fields,
    exact_unconfined_storage_terms,
    wel,
)
from ..physics.budgets_2d import confined_face_fields, modflow_percent_discrepancy
from ..physics.inputs_3d import binary_mask
from ..physics.storage_2d import (
    secant_specific_storage_coeff,
    secant_specific_yield_coeff,
)
from ..transport_receipts import (
    accepted_water_receipt,
    attach_water_receipt,
    enable_water_receipts,
)
from ..transport_receipts_2d import prepare_2d_receipt
from .transient_config import default_solve_controls


def _grid(value, shape, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.shape not in ((), shape) or not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must be a finite scalar or grid of shape {shape}")
    return np.array(np.broadcast_to(raw, shape), dtype=np.float64, order="C", copy=True)


def _flat(*arrays):
    return [np.ascontiguousarray(a).ravel() for a in arrays]


def _profile(name):
    if name in (
        "kcycle",
        "multigrid",
        "mg",
        "confined_kcycle",
        "unconfined_picard_kcycle",
    ):
        return "v-fcg"
    if name in ("unconfined_semismooth_newton_kcycle", "newton-gmres"):
        return "newton-gmres"
    if name in ("v", "v-fcg", "k", "k-fcg"):
        return name
    raise ValueError(f"unsupported native 2D solver {name!r}")


def _controls(options):
    """Translate only controls with a defined meaning on this implementation."""
    options = dict(options)
    if options.pop("allow_unaccepted_transient_period", False):
        raise ValueError("native flow requires an accepted transient period")
    if "smoother" in options:
        smoother = options.pop("smoother")
        if smoother not in ("chebyshev", "jacobi"):
            raise ValueError("unsupported native smoother")
        options["jacobi"] = smoother == "jacobi"
    for name, target in (
        ("unconfined_min_sat", "min_saturated_thickness"),
        ("unconfined_max_picard_iter", "max_outer_iterations"),
        ("unconfined_head_tol", "hclose"),
        ("unconfined_relax", "omega"),
    ):
        alias = options.pop(name, None)
        if alias is not None:
            options[target] = alias
    if not options.pop("transient_face_operator_enabled", True):
        raise ValueError("native transient flow always uses the face operator")
    for name in ("adaptive_dt_extension_enabled", "adaptive_dt_early_shrink_enabled"):
        if options.get(name) is False:
            options.pop(name)
    strict = options.get("strict_head_residual_tol")
    if strict is not None and strict < 1e-6:
        options["hclose"] = min(options.get("hclose", 1e-4), options.pop("strict_head_residual_tol"))
    # The public replay profile carries scheduling parameters for the Warp
    # engine. Allow its unmodified defaults and disclose them separately.
    defaults = default_solve_controls()
    inherited = {}
    for key in list(options):
        if key in defaults and (
            key.startswith(("adaptive_", "practical_", "unconfined_inner_"))
            or key
            in {
                "residual_floor_tol",
                "inner_picard_scale_max_fraction",
                "transmissivity_relaxation_enabled",
                "unconfined_startup_mode",
                "unconfined_pre_solve_iterations",
                "initial_saturated_thickness",
                "strict_head_residual_tol",
                "min_practical_outer_iterations",
                "use_incremental_picard",
            }
        ):
            if options[key] != defaults[key]:
                raise ValueError(f"native 2D cannot apply nondefault Warp control {key}")
            inherited[key] = options.pop(key)
    return options, inherited


def _build_atomically(build):
    """Keep the original geometry and rates if a replacement fails validation."""

    @wraps(build)
    def prepare(model, *args, **kwargs):
        candidate = copy(model)
        build(candidate, *args, **kwargs)
        model.__dict__.update(candidate.__dict__)
        model._grid_revision = object()

    return prepare


class NativeDarcySolver2D:
    """Native square-grid flow with reusable CPU or FP64 GPU workspace."""

    def __init__(
        self,
        nx,
        ny,
        dx,
        device="cpu",
        *,
        solver_type="kcycle",
        threads=None,
        use_ghb=False,
        use_drn=False,
        use_riv=False,
        aq_thickness=1.0,
        head_scale=1.0,
        diag_preconditioner_backend="auto",
    ):
        from darcywarp_rust import NativeCompute

        from .._rust.executor import model_width

        self.nx, self.ny = operator.index(nx), operator.index(ny)
        self.shape = self.ny, self.nx
        self.dx = float(dx)
        if min(self.shape) <= 0 or not (0 < self.dx and np.isfinite(self.dx**2)):
            raise ValueError("positive finite cell dimensions required")
        if head_scale != 1.0 or diag_preconditioner_backend != "auto":
            raise ValueError("native 2D uses physical heads and its own preconditioner")
        _profile(solver_type)
        self.solver_type = solver_type
        self.device = self.device_str = str(device)
        self.backend = "rust-native"
        self.use_ghb, self.use_drn, self.use_riv = use_ghb, use_drn, use_riv
        self.aq_thickness = _grid(aq_thickness, self.shape, "aq_thickness")
        self.sfr_packages = ()
        self.T_field_host = None
        self._accepted_boundaries = {}
        self._engine = NativeCompute(self.device_str, model_width(threads, self.nx * self.ny))

    def __enter__(self):
        if self._engine is None:
            raise RuntimeError("native solver is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        """Release the worker pool and device workspace."""
        self._engine = None

    def _field(self, value, name):
        return _grid(value, self.shape, name)

    def _mask(self, value, name):
        return binary_mask(value=value, name=name, shape=self.shape)

    def _boundary(self, name, mask, *fields):
        selected = self._mask(mask, name + "_mask")
        if np.any((selected != 0) & ~self.free):
            raise ValueError(f"{name} requires an active non-prescribed cell")
        arrays = [self._field(v, name) for v in fields]
        if np.any(arrays[-1] < 0):
            raise ValueError(f"negative {name} conductance or width")
        return selected, *arrays

    @_build_atomically
    def build_from_fields(
        self,
        T_field,
        R_field,
        active,
        bc_mask,
        bc_values,
        gh_mask=None,
        gh_head=None,
        gh_width=None,
        gh_alpha=1.0,
        aq_thickness=None,
        drn_mask=None,
        drn_elev=None,
        drn_cond=None,
        riv_mask=None,
        riv_stage=None,
        riv_rbot=None,
        riv_cond=None,
        wel_entries=None,
        sfr_packages=None,
    ):
        if self._engine is None:
            raise RuntimeError("native solver is closed")
        if sfr_packages:
            raise NotImplementedError("native 2D does not route SFR packages")
        self.active_host = self._mask(active, "active")
        self.bc_mask_host = self._mask(bc_mask, "bc_mask")
        self.bc_values_host = self._field(bc_values, "bc_values")
        if not self.active_host.any() or np.any(self.bc_mask_host > self.active_host):
            raise ValueError("prescribed heads must be on active cells")
        self.free = (self.active_host != 0) & (self.bc_mask_host == 0)
        self.n_active = int(self.active_host.sum())
        zero = np.zeros(self.shape, dtype=np.int32)
        if not self.use_ghb and any(x is not None for x in (gh_mask, gh_head, gh_width)):
            raise ValueError("enable use_ghb before supplying GHB data")
        if gh_mask is None:
            if gh_head is not None or gh_width is not None:
                raise ValueError("supply a GHB mask with GHB fields")
            gh_mask, gh_head, gh_width = zero, 0.0, 0.0
        self.gh_mask_host, self.gh_head_host, self.gh_width_host = self._boundary(
            "ghb", gh_mask, gh_head, gh_width
        )
        if np.any((self.gh_mask_host != 0) & (self.gh_width_host <= 0)):
            raise ValueError("GHB width must be positive on selected cells")
        self.update_ghb_factor_in_place(gh_alpha=gh_alpha, aq_thickness=aq_thickness)
        if not self.use_drn and any(x is not None for x in (drn_mask, drn_elev, drn_cond)):
            raise ValueError("enable use_drn before supplying DRN data")
        if drn_mask is None:
            if drn_elev is not None or drn_cond is not None:
                raise ValueError("supply a DRN mask with drain fields")
            drn_mask, drn_elev, drn_cond = zero, 0.0, 0.0
        self.drn_mask_host, self.drn_elev_host, self.drn_cond_host = self._boundary(
            "drn", drn_mask, drn_elev, drn_cond
        )
        if not self.use_riv and any(x is not None for x in (riv_mask, riv_stage, riv_rbot, riv_cond)):
            raise ValueError("enable use_riv before supplying RIV data")
        if riv_mask is None:
            if riv_stage is not None or riv_rbot is not None or riv_cond is not None:
                raise ValueError("supply a RIV mask with river fields")
            riv_mask, riv_stage, riv_rbot, riv_cond = zero, 0.0, 0.0, 0.0
        self._river(riv_mask, riv_stage, riv_rbot, riv_cond)
        self._recharge_input_host = self._field(R_field, "R_field")
        self.update_wel_in_place(wel_entries)
        self.update_T_in_place(T_field)

    def _river(self, mask, stage, bottom, conductance):
        fields = self._boundary("riv", mask, stage, bottom, conductance)
        if np.any((fields[0] != 0) & (fields[1] < fields[2])):
            raise ValueError("river stage below river bottom")
        self.riv_mask_host, self.riv_stage_host, self.riv_rbot_host, self.riv_cond_host = fields

    def update_riv_boundary_2d(self, *, mask, stage, bottom, conductance):
        self._river(mask, stage, bottom, conductance)
        self.use_riv = True

    def update_ghb_factor_in_place(self, *, gh_alpha=None, aq_thickness=None):
        factor, alpha, thickness, _ = compute_ghb_factor_from_raw_fields(
            gh_mask=self.gh_mask_host,
            gh_width=self.gh_width_host,
            dx=self.dx,
            gh_alpha=self.gh_alpha if gh_alpha is None else gh_alpha,
            aq_thickness=self.aq_thickness if aq_thickness is None else aq_thickness,
        )
        self.ghb_factor_host = factor
        self.gh_alpha, self.aq_thickness = alpha.copy(), thickness.copy()

    def update_T_in_place(self, T_truth):
        t = self._field(T_truth, "T_field")
        if np.any(t[self.active_host != 0] < 0):
            raise ValueError("negative transmissivity")
        self.T_field_host = t

    def update_T_in_place_fast(self, T_truth, update_diag_preconditioner=False):
        # Every native solve rebuilds its diagonal from the current fields.
        self.update_T_in_place(T_truth)

    update_T_in_place_ultrafast = update_T_in_place_fast

    def update_bc_in_place(self, bc_values):
        self.bc_values_host = self._field(bc_values, "bc_values")

    def update_R_in_place(self, R_field=None, *, R_truth=None):
        if (R_field is None) == (R_truth is None):
            raise ValueError("supply one recharge field")
        self._recharge_input_host = self._field(R_field if R_truth is None else R_truth, "R_field")
        self.R_field_host = self._recharge_input_host + self.wel_depth_rate_host

    def update_uniform_recharge_in_place(self, recharge_rate):
        self.update_R_in_place(float(recharge_rate))

    def update_wel_in_place(self, wel_entries):
        entries = wel.validate_well_entries(
            entries=wel_entries, shape=self.shape, active=self.active_host
        )
        source = wel.well_cell_volume_rates(entries=entries, shape=self.shape)
        self.wel_entries = entries
        self._track_well_sources = entries is not None
        self.wel_depth_rate_host = np.zeros(self.shape) if source is None else source / self.dx**2
        self.R_field_host = self._recharge_input_host + self.wel_depth_rate_host

    def wel_budget(self):
        return wel.signed_rate_budget(rates=None if self.wel_entries is None else self.wel_entries.rates)

    def accepted_wel_rates(self, *, head, info):
        return wel.accepted_well_rates(model=self, head=head, info=info)

    def enable_water_receipts(self, enabled=True):
        enable_water_receipts(model=self, enabled=enabled)

    def accepted_water_receipt(self, *, head, info):
        return accepted_water_receipt(model=self, head=head, info=info)

    def _accepted_rate(self, name, head, info):
        state = self._accepted_boundaries.get(info.get("native_boundary_id"))
        if not info.get("converged") or state is None or name not in state:
            raise RuntimeError(f"no accepted {name} rates for this model")
        if not np.array_equal(head, state["head"]) or not np.array_equal(
            info.get(name + "_discharge_rate_array"), state[name]
        ):
            raise ValueError("accepted head or discharge was changed")
        return state[name].copy()

    def accepted_riv_discharge_2d(self, *, head, info):
        return self._accepted_rate("riv", head, info)

    def accepted_drn_discharge_2d(self, *, head, info):
        return self._accepted_rate("drn", head, info)

    def solve_transient_2d_unconfined(self, **kwargs):
        """Advance scheduled 2D stress periods and return the accepted history."""
        from .native_history import solve_history

        return solve_history(self, **kwargs)

    def _iterate(
        self,
        *,
        prescribed,
        values,
        contact_flux,
        previous,
        guess,
        conductivity,
        bottom,
        top,
        diagonal,
        storage,
        confined,
        profile,
        controls,
        reservoir,
    ):
        """Resolve drain and river switching against the same accepted state."""
        free = (self.active_host == 1) & ~prescribed
        if not np.any(free):
            self._engine.validate_controls(confined, profile, controls)
            return np.where(prescribed, values, 0.0), {
                "n_outer_iterations": 0,
                "n_cycles_used": 0,
                "band_solves": 0,
                "newton_backtracks": 0,
                "max_change": 0.0,
                "max_component_ratio": 0.0,
                "max_head_residual": 0.0,
            }
        ghb = None
        if self.use_ghb:
            ghb = _flat(np.where(free, self.ghb_factor_host, 0.0), self.gh_head_host)
        drn = free & (self.drn_mask_host != 0) & (self.drn_cond_host > 0.0)
        riv = free & (self.riv_mask_host != 0) & (self.riv_cond_host > 0.0)

        def switches(h):
            wet = None if reservoir is None else reservoir[0] & (h >= reservoir[1])
            return drn & (h >= self.drn_elev_host), riv & (h >= self.riv_rbot_host), wet

        draining, connected, wet = switches(guess)
        counts = {"n_cycles_used": 0, "n_outer_iterations": 0, "band_solves": 0, "newton_backtracks": 0}
        for trial in range(1, 33):
            # Below its bottom a river supplies a constant rate. Above it
            # both river and drain enter the diagonal and stage term.
            dc = np.where(draining, self.drn_cond_host, 0.0)
            rc = np.where(connected, self.riv_cond_host, 0.0)
            constant = np.where(
                riv & ~connected, self.riv_cond_host * (self.riv_stage_host - self.riv_rbot_host), 0.0
            )
            d = np.where(free, diagonal, 0.0) + dc + rc
            rhs = dc * self.drn_elev_host + rc * self.riv_stage_host + diagonal * previous
            if reservoir is not None:
                # Wet surface storage: area*(h_new - bed) = V + dt*q.
                # A drained cell transfers at most V to groundwater.
                selected, bed, volume, dt = reservoir
                constant += np.where(selected & ~wet, volume / dt, 0.0)
                d += np.where(wet, self.dx**2 / dt, 0.0)
                rhs += np.where(wet, (self.dx**2 * bed + volume) / dt, 0.0)
            recharge = self.R_field_host + (constant - contact_flux) / self.dx**2
            exchange = None
            if np.any(d):
                stage = np.divide(rhs, d, out=np.zeros_like(d), where=d > 0.0)
                exchange = _flat(d, stage)
            info = self._engine.solve(
                self.shape,
                self.dx,
                _flat(self.active_host, prescribed.astype(np.int32)),
                _flat(values, conductivity, bottom, top, recharge, previous),
                confined,
                profile,
                controls,
                storage,
                ghb,
                exchange,
                guess.ravel(),
            )
            h = info.pop("head").reshape(self.shape)
            for key in counts:
                counts[key] += info[key]
            new_drn, new_riv, new_wet = switches(h)
            if (
                np.array_equal(draining, new_drn)
                and np.array_equal(connected, new_riv)
                and np.array_equal(wet, new_wet)
            ):
                info.update(counts, boundary_iterations=trial)
                return h, info
            draining, connected, wet, guess = new_drn, new_riv, new_wet, h
        raise RuntimeError("surface/DRN/RIV active set failed to converge")

    def solve(
        self,
        formulation="confined",
        solver=None,
        initial_head=None,
        K_field=None,
        zbot_field=None,
        ztop_field=None,
        return_info=True,
        transient=False,
        storage_coeff=None,
        dt=None,
        head_prev=None,
        refresh_diag_with_transient_storage=True,
        *,
        sy=0.0,
        ss=0.0,
        unconfined_storage_mode_2d="mf6_convertible_secant_sy",
        storage_reference="current_picard",
        use_device_transient_fast_path=False,
        fixed_contact_mask=None,
        fixed_contact_head=None,
        fixed_contact_flux=None,
        surface_reservoir=None,
        **kwargs,
    ):
        if self._engine is None:
            raise RuntimeError("native solver is closed")
        if self.T_field_host is None:
            raise RuntimeError("call build_from_fields before solving")
        started = perf_counter()
        if formulation not in ("confined", "unconfined"):
            raise ValueError("expected confined or unconfined flow")
        confined = formulation == "confined"
        requested = solver or self.solver_type
        profile = _profile(requested)
        if (
            requested.startswith("unconfined_")
            and confined
            or requested.startswith("confined_")
            and not confined
        ):
            raise ValueError("incompatible solver and formulation")
        if use_device_transient_fast_path and not transient:
            raise ValueError("transient interval requested for a steady solve")
        if not refresh_diag_with_transient_storage:
            raise ValueError("native flow always refreshes storage on each solve")
        if (
            use_device_transient_fast_path
            and not confined
            and profile != "newton-gmres"
            and fixed_contact_mask is None
            and fixed_contact_head is None
            and fixed_contact_flux is None
            and surface_reservoir is None
        ):
            from .transient_interval import solve_picard_transient_interval

            return solve_picard_transient_interval(
                model=self,
                formulation=formulation,
                solver=requested,
                initial_head=initial_head,
                K_field=K_field,
                zbot_field=zbot_field,
                ztop_field=ztop_field,
                return_info=return_info,
                transient=transient,
                dt=dt,
                head_prev=head_prev,
                storage_coeff=storage_coeff,
                sy=sy,
                ss=ss,
                unconfined_storage_mode_2d=unconfined_storage_mode_2d,
                storage_reference=storage_reference,
                use_device_transient_fast_path=True,
                **kwargs,
            )
        newton = profile == "newton-gmres"
        allow_fallback = False
        if newton:
            if confined:
                raise ValueError("Newton requires unconfined flow")
            allow_fallback = kwargs.pop("newton_fallback_to_picard", True)
            if not isinstance(allow_fallback, (bool, np.bool_)):
                raise ValueError("newton_fallback_to_picard must be boolean")
            if "max_head_change_per_outer_iteration" in kwargs:
                kwargs.setdefault(
                    "newton_max_head_change", kwargs["max_head_change_per_outer_iteration"]
                )
        controls, inherited = _controls(kwargs)
        floor = float(controls.get("min_saturated_thickness", 0.1))
        active = self.active_host != 0
        area = self.dx**2
        if confined:
            conductivity, bottom, top = self.T_field_host, np.zeros(self.shape), np.ones(self.shape)
        else:
            conductivity = self._field(K_field, "K_field")
            bottom = self._field(zbot_field, "zbot_field")
            top = self._field(1.0e19 if ztop_field is None else ztop_field, "ztop_field")
            if np.any((top - bottom)[active] < floor):
                raise ValueError("aquifer thickness below the configured minimum")
        if np.any(conductivity[active] <= 0.0):
            raise ValueError("positive conductivity required on active cells")
        if initial_head is None:
            initial_head = head_prev
        if initial_head is None:
            if transient:
                raise ValueError("transient flow requires the accepted previous head")
            initial_head = np.where(self.bc_mask_host, self.bc_values_host, bottom + floor)
        guess = self._field(initial_head, "initial_head")
        previous = guess if head_prev is None or not transient else self._field(head_prev, "head_prev")
        if use_device_transient_fast_path and not np.array_equal(guess, previous):
            raise ValueError("interval initial_head must equal accepted head_prev")
        storage = None
        diagonal = np.zeros(self.shape)
        frozen_yield = None
        if transient:
            if dt is None or not np.isfinite(dt) or dt <= 0:
                raise ValueError("transient flow requires dt > 0")
            if confined:
                diagonal = self._field(storage_coeff, "storage_coeff") * area / dt
                if np.any(diagonal < 0):
                    raise ValueError("negative storage coefficient")
            else:
                if (
                    storage_reference not in ("current_picard", "previous_period")
                    or unconfined_storage_mode_2d != "mf6_convertible_secant_sy"
                ):
                    raise ValueError("native unconfined flow requires secant Sy storage")
                if storage_coeff is not None:
                    if not newton or np.ndim(storage_coeff) or sy != 0.0:
                        raise ValueError("use sy and ss for native unconfined storage")
                    sy = float(storage_coeff)
                if not (0 <= sy <= 1 and np.isfinite(ss) and ss >= 0):
                    raise ValueError("invalid specific yield or specific storage")
                if storage_reference == "previous_period":
                    if newton:
                        raise ValueError("Newton uses exact nonlinear storage")
                    # Frozen storage is a linear exchange with the previous
                    # head. Resolve both coefficients before the first iterate.
                    ref = {"head_old": previous, "head_ref": previous, "bottom": bottom, "top": top}
                    frozen_yield = secant_specific_yield_coeff(**ref, specific_yield=sy)
                    inward = ((previous == bottom) & (self.R_field_host > 0.0)) | (
                        (previous == top) & (self.R_field_host < 0.0)
                    )
                    frozen_yield[inward] = sy
                    frozen_yield *= area / dt
                    diagonal = (
                        frozen_yield
                        + secant_specific_storage_coeff(**ref, specific_storage=ss) * area / dt
                    )
                else:
                    storage = (float(dt), float(sy), float(ss))
        else:
            dt = None
        contact = np.zeros(self.shape, dtype=bool)
        contact_flux = np.zeros(self.shape)
        values = self.bc_values_host
        if fixed_contact_mask is not None:
            contact = self._mask(fixed_contact_mask, "contact_mask") != 0
            stage = self._field(fixed_contact_head, "contact head")
            if fixed_contact_flux is not None:
                contact_flux = self._field(fixed_contact_flux, "contact rate")
            if np.any((contact | (contact_flux != 0)) & ~self.free) or np.any(
                contact & (contact_flux != 0)
            ):
                raise ValueError("contact and bounded supply must occupy separate free cells")
            if transient and head_prev is None:
                raise ValueError("transient contact requires explicit head_prev")
            values = np.where(contact, stage, values)
        elif fixed_contact_head is not None or fixed_contact_flux is not None:
            raise ValueError("contact fields require a mask")
        reservoir = None
        if surface_reservoir is not None:
            if not transient or fixed_contact_mask is not None:
                raise ValueError("a surface reservoir requires a transient step without imposed contact")
            mask, bed, volume = surface_reservoir
            mask = self._mask(mask, "surface mask") != 0
            bed = self._field(bed, "surface bed")
            volume = self._field(volume, "surface volume")
            if np.any(mask & ~self.free) or np.any(volume < 0):
                raise ValueError("surface water must be nonnegative and connect to free cells")
            reservoir = mask, bed, volume, dt
        before = self._engine.report()
        fields = {
            "prescribed": (self.bc_mask_host != 0) | contact,
            "values": values,
            "contact_flux": contact_flux,
            "previous": previous,
            "guess": guess,
            "conductivity": conductivity,
            "bottom": bottom,
            "top": top,
            "diagonal": diagonal,
            "storage": storage,
            "confined": confined,
            "reservoir": reservoir,
        }
        fallback = None
        try:
            h, info = self._iterate(profile=profile, controls=controls, **fields)
        except RuntimeError as error:
            # Only recover from numerical breakdown. Driver, device, input
            # and independent physical validation failures must propagate.
            recoverable = (
                "Newton line search stalled",
                "Newton iteration limit",
                "zero Newton step",
                "GMRES did not converge",
                "GMRES Arnoldi breakdown",
                "missing or singular CSR diagonal",
            )
            if not allow_fallback or not str(error).startswith(recoverable):
                raise
            fallback = str(error)
            profile = "v-fcg"
            controls = {k: v for k, v in controls.items() if not k.startswith("newton_")}
            h, info = self._iterate(profile=profile, controls=controls, **fields)
        if newton:
            info.update(
                newton_iterations=info["n_outer_iterations"] if fallback is None else 0,
                newton_fallback_used=fallback is not None,
                newton_failure_reason=fallback,
                krylov_iterations=info["n_cycles_used"] if fallback is None else 0,
            )
        device = self._engine.report()
        for key in ("systems", "batches"):
            if key in device:
                device[key] -= before[key]
        thickness = np.clip(h - bottom, 0.0, top - bottom)
        t = conductivity if confined else conductivity * np.maximum(floor, thickness)
        t = np.where(active, t, 0.0)
        if storage is not None:
            _, sy_field, ss_field = exact_unconfined_storage_terms(
                head_new=h,
                head_old=previous,
                bottom=bottom,
                top=top,
                specific_yield=sy,
                specific_storage=ss,
                dt=dt,
            )
            sy_rate, ss_rate = (
                np.where(self.free, sy_field * area, 0.0),
                np.where(self.free, ss_field * area, 0.0),
            )
        else:
            change = np.where(self.free, h - previous, 0.0)
            sy_rate = np.zeros(self.shape) if frozen_yield is None else frozen_yield * change
            ss_rate = diagonal * change - sy_rate
        info.update(
            converged=True,
            formulation=formulation,
            transient=bool(transient),
            dt=dt,
            solver_backend="rust_native_2d",
            solver_type=requested,
            stop_reason="converged",
            backtrack_count=info["newton_backtracks"],
            active_mask=active.copy(),
            dry_mask=active & (h <= bottom + floor) if not confined else np.zeros(self.shape, bool),
            requested_solver=requested,
            profile=profile,
            compute=device,
            warp_profile_defaults=inherited,
            transmissivity_array=t,
            saturated_thickness_array=np.where(active, thickness, 0.0),
            storage_total_array=sy_rate + ss_rate,
            storage_sy_array=sy_rate,
            storage_ss_array=ss_rate,
            sy_rate=float(sy_rate.sum()),
            ss_rate=float(ss_rate.sum()),
        )
        if reservoir is not None:
            mask, bed, volume, dt = reservoir
            water = np.where(mask, area * np.maximum(h - bed, 0.0), volume)
            contact_flux = (water - volume) / dt
            info["surface_volume_end_m3"] = water
        self._audit(
            h,
            info,
            controls,
            contact,
            contact_flux,
            fixed_contact_mask is not None or reservoir is not None,
        )
        if return_info:
            info["budget"] = pd.DataFrame([info["budget_summary"]])
            options = {
                "formulation": formulation,
                "transient": transient,
                "dt": dt,
                "head_prev": previous,
                "K_field": conductivity,
                "zbot_field": bottom,
                "ztop_field": ztop_field,
                "min_saturated_thickness": floor,
                "storage_coeff": storage_coeff,
            }
            context = prepare_2d_receipt(model=self, options=options, confined_diagonal=diagonal)
            attach_water_receipt(model=self, context=context, head=h, info=info)
            wel.attach_accepted_well_state(model=self, head=h, info=info, dt=dt)
            info["runtime_seconds"] = perf_counter() - started
            return h, info
        return h

    def _audit(self, head, info, controls, contact, bounded, with_contact):
        """Recover physical rates on *all* free rows, including contact rows."""
        t = info["transmissivity_array"]
        _, _, east, south = confined_face_fields(T_field=t, head=head, active=self.active_host)
        qx, qy = np.pad(east, ((0, 0), (1, 1))), np.pad(south, ((1, 1), (0, 0)))
        divergence = np.diff(qx, axis=1) + np.diff(qy, axis=0)
        drn = np.where(
            self.drn_mask_host, self.drn_cond_host * np.maximum(head - self.drn_elev_host, 0.0), 0.0
        )
        riv = np.where(
            self.riv_mask_host,
            self.riv_cond_host * (np.maximum(head, self.riv_rbot_host) - self.riv_stage_host),
            0.0,
        )
        ghb = t * self.ghb_factor_host * (self.gh_head_host - head)
        recharge = np.where(self.free, self._recharge_input_host * self.dx**2, 0.0)
        wells = self.wel_depth_rate_host * self.dx**2
        # Do not book the algebraic constraint as a constant-head reservoir.
        # Its reaction includes recharge, wells, lateral flux AND exact storage.
        net = recharge + wells + ghb - drn - riv - info["storage_total_array"] - divergence
        discharge = np.where(contact, net, bounded)
        chd = np.where(self.bc_mask_host, -net, 0.0)
        residual = net + chd - discharge
        rates = [
            recharge,
            ghb,
            -drn,
            -riv,
            -info["storage_sy_array"],
            -info["storage_ss_array"],
            chd,
            -discharge,
        ]
        sources = rates + ([] if self.wel_entries is None else [self.wel_entries.rates])
        incoming = float(sum(np.maximum(x, 0.0).sum() for x in sources))
        outgoing = float(sum(np.maximum(-x, 0.0).sum() for x in sources))
        atol = controls.get("flow_atol", 1.0e-8)
        rtol = controls.get("flow_rtol", 1.0e-6)
        gross = sum(np.abs(x) for x in rates) + np.abs(wells)
        gross += np.abs(qx[:, 1:]) + np.abs(qx[:, :-1]) + np.abs(qy[1:]) + np.abs(qy[:-1])
        cell = np.max(np.abs(residual) / (atol + rtol * gross))
        budget = abs(incoming - outgoing) / (atol + rtol * max(incoming, outgoing))
        if not (np.isfinite(cell) and cell <= 1 and np.isfinite(budget) and budget <= 1):
            raise RuntimeError(f"physical water balance failed (cell {cell}, model {budget})")
        info.update(
            inflow=incoming,
            outflow=outgoing,
            max_cell_ratio=float(cell),
            max_cell_residual=float(np.abs(residual).max()),
            budget_ratio=budget,
            budget_discrepancy_pct=modflow_percent_discrepancy(inflow=incoming, outflow=outgoing),
            ghb_rate=float(ghb.sum()),
            ghb_rate_array=ghb,
            chd_rate_array=chd,
            qx_rate=qx,
            qy_rate=qy,
            residual_array=residual,
        )
        components = {
            "rcha": recharge,
            "chd": chd,
            "ghb": ghb,
            "drn": -drn,
            "riv": -riv,
            "storage": -info["storage_total_array"],
            "contact": -discharge,
            "wel": np.empty(0) if self.wel_entries is None else self.wel_entries.rates,
        }
        summary = {"case": info["requested_solver"]}
        for name, rate in components.items():
            summary[name + "_in"] = float(np.maximum(rate, 0.0).sum())
            summary[name + "_out"] = float(np.maximum(-rate, 0.0).sum())
            summary[name + "_net_out_positive"] = summary[name + "_out"] - summary[name + "_in"]
        throughflow = 0.5 * (incoming + outgoing)
        summary.update(
            total_in=incoming,
            total_out=outgoing,
            in_minus_out=incoming - outgoing,
            throughflow=throughflow,
            percent_discrepancy=info["budget_discrepancy_pct"],
            imbalance_fraction=info["budget_discrepancy_pct"] / 100.0,
        )
        rms = float(np.sqrt(np.mean(np.square(residual[self.free])))) if self.free.any() else 0.0
        info.update(
            budget_summary=summary,
            drn_out_rate=summary["drn_out"],
            drn_volume=summary["drn_out"] * (info["dt"] or 0.0),
            true_nonlinear_residual_rms=rms,
            final_residual=rms,
            contact_active_set_iterations=0,
        )
        snapshots = {}
        for name, rate, enabled in (
            ("drn", drn, self.use_drn),
            ("riv", riv, self.use_riv),
            ("contact", discharge, with_contact),
        ):
            if enabled:
                info[name + "_discharge_rate_array"] = rate
                snapshots[name] = rate.copy()
        if snapshots:
            token = uuid4().hex
            self._accepted_boundaries[token] = dict(snapshots, head=head.copy())
            info["native_boundary_id"] = RetainedStateIdentifier(
                token, owner=self, attribute="_accepted_boundaries"
            )
