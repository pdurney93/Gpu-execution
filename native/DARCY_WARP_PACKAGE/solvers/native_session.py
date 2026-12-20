# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repeated spatial Picard intervals on the native DarcyWarp workspace."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .transient_config import default_solve_controls
from .transient_interval import _advance_period


class TransientUnconfinedSession:
    """Reuse one native model with explicit previous heads and spatial recharge.

    The model owns the compute buffers. Each call resets the nonlinear iterate
    and adaptive schedule. The caller decides whether to keep the returned
    head. Build a new session when changing the grid or boundary conditions.
    """

    def __init__(
        self,
        *,
        model,
        k_field,
        zbot_field,
        ztop_field,
        sy,
        ss,
        active=None,
        bc_mask=None,
        bc_values=None,
        gh_mask=None,
        gh_head=None,
        gh_width=None,
        gh_alpha=None,
        aq_thickness=None,
        storage_mode="mf6_convertible_secant_sy",
        storage_reference="current_picard",
        solve_controls=None,
        min_saturated_thickness=0.1,
        save_diagnostics=False,
        reuse_model=False,
    ):
        if getattr(model, "backend", None) != "rust-native":
            raise TypeError("this spatial session requires a native 2D model")
        if model.use_drn or model.use_riv:
            raise NotImplementedError("use the Newton interface for DRN or RIV")
        self.model = model
        self.shape = model.shape
        self.setup_count = self.period_count = 0
        self._revision = None
        built = model.T_field_host is not None
        if reuse_model and not built:
            raise ValueError("reuse_model requires a built model")
        if active is None:
            active = model.active_host if built else np.ones(self.shape)
        if bc_mask is None:
            bc_mask = model.bc_mask_host if built else np.zeros(self.shape)
        if bc_values is None and built:
            bc_values = model.bc_values_host
        self._parameters = {
            "active": model._mask(active, "active"),
            "bc_mask": model._mask(bc_mask, "bc_mask"),
            "bc_values": None if bc_values is None else model._field(bc_values, "bc_values"),
        }
        if not model.use_ghb and any(v is not None for v in (gh_mask, gh_head, gh_width)):
            raise ValueError("enable use_ghb before supplying GHB fields")
        if model.use_ghb:
            if not built and gh_mask is None:
                if gh_head is not None or gh_width is not None:
                    raise ValueError("supply a GHB mask with GHB fields")
                gh_mask = np.zeros(self.shape, dtype=np.int32)
            for key, value in (
                ("gh_mask", gh_mask),
                ("gh_head", gh_head),
                ("gh_width", gh_width),
                ("gh_alpha", gh_alpha),
                ("aq_thickness", aq_thickness),
            ):
                if value is None:
                    attr = key if key in ("gh_alpha", "aq_thickness") else key + "_host"
                    value = getattr(model, attr, 1.0 if key == "gh_alpha" else 0.0)
                self._parameters[key] = (
                    model._mask(value, key) if key == "gh_mask" else model._field(value, key)
                )
        self._flow = {
            "formulation": "unconfined",
            "solver": "unconfined_picard_kcycle",
            "K_field": model._field(k_field, "k_field"),
            "zbot_field": model._field(zbot_field, "zbot_field"),
            "ztop_field": model._field(ztop_field, "ztop_field"),
            "transient": True,
            "sy": float(sy),
            "ss": float(ss),
            "unconfined_storage_mode_2d": storage_mode,
            "storage_reference": storage_reference,
        }
        controls = default_solve_controls() if solve_controls is None else dict(solve_controls)
        if set(controls) & (set(self._flow) | {"head_prev", "initial_head", "return_info", "dt"}):
            raise ValueError("the session owns physical fields and timing")
        controls.setdefault("min_saturated_thickness", min_saturated_thickness)
        self.solve_controls = controls
        self.save_diagnostics = save_diagnostics

    def invalidate(self):
        """Recheck the model and prepare a fresh workspace on the next call."""
        self._revision = None

    def _prepare(self, previous):
        model = self.model
        if model._engine is None:
            raise RuntimeError("native solver is closed")
        if self._revision is not None and model._grid_revision is not self._revision:
            raise ValueError("grid changed during the session")
        fields = self._parameters
        if model.T_field_host is None:
            if fields["bc_values"] is None:
                fields["bc_values"] = previous.copy()
            floor = self.solve_controls["min_saturated_thickness"]
            bottom = self._flow["zbot_field"]
            thickness = np.clip(previous - bottom, floor, self._flow["ztop_field"] - bottom)
            model.build_from_fields(self._flow["K_field"] * thickness, 0.0, **fields)
        for key, field in fields.items():
            attr = key if key in ("gh_alpha", "aq_thickness") else key + "_host"
            if not np.array_equal(field, getattr(model, attr)):
                raise ValueError(f"built model disagrees with session {key}")
        if self._revision is None:
            self._revision = model._grid_revision
            self.setup_count += 1
            return False
        return True

    def advance(self, *, head_prev, recharge_rate_m_per_day, dt, accepted_substep_callback=None):
        """Run a trial period and restore the model's original recharge on exit."""
        started = perf_counter()
        model = self.model
        if np.shape(head_prev) != self.shape or np.shape(recharge_rate_m_per_day) != self.shape:
            raise ValueError(f"explicit head and recharge grids of shape {self.shape} required")
        previous = model._field(head_prev, "head_prev")
        recharge = model._field(recharge_rate_m_per_day, "recharge_rate_m_per_day")
        if not np.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError("dt must be finite and positive")
        forbidden = (self._parameters["active"] == 0) | (self._parameters["bc_mask"] != 0)
        if np.any(recharge[forbidden] != 0.0):
            raise ValueError("recharge must be zero on inactive and prescribed-head cells")
        controls = self.solve_controls.copy()
        if not controls.pop("use_device_transient_fast_path", True):
            controls["adaptive_dt_enabled"] = False
        args = dict(self._flow, dt=float(dt), **controls)
        reused = self._prepare(previous)
        original = model._recharge_input_host, model.R_field_host
        try:
            model.update_R_in_place(recharge)
            head, info = _advance_period(model, previous, args, on_substep=accepted_substep_callback)
        finally:
            model._recharge_input_host, model.R_field_host = original
        if self.save_diagnostics:
            from .native_history import _diagnostics

            info.update(
                _diagnostics(
                    model,
                    [info],
                    [previous],
                    head[None],
                    np.array([float(dt)]),
                    self._flow["sy"],
                    self._flow["ss"],
                    self._flow["zbot_field"],
                    self._flow["ztop_field"],
                    self._flow["storage_reference"],
                )
            )
        self.period_count += 1
        info.update(
            runtime_seconds=perf_counter() - started,
            transient_session_setup_count=self.setup_count,
            transient_session_period_count=self.period_count,
            transient_workspace_reused=reused,
        )
        return head, info
