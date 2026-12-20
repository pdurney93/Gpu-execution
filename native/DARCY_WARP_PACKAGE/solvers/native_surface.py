# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed-grid local inertia with the public FloodWarp stepping interface."""

from __future__ import annotations

from dataclasses import dataclass, replace
from operator import index

import numpy as np

from ..physics.inputs_3d import binary_mask
from .native_2d import _grid


@dataclass(frozen=True, eq=False)
class _State:
    owner: object
    time: float
    depth: np.ndarray
    faces: np.ndarray
    cumulative: np.ndarray
    absolute: np.ndarray
    rain: np.ndarray
    other: np.ndarray
    infiltration: np.ndarray
    injected: np.ndarray
    extracted: np.ndarray


class LocalInertialSurface:
    """Native FP64 local inertia with closed external and inactive faces.

    Depth in m, face flux in m²/s, source rates in m/s, time in seconds.
    The default coarse vector-friction law uses mean squared Manning n.
    This is a subset of FloodWarp's LI API. All volume diagnostics are on.
    """

    def __init__(
        self,
        *,
        ny,
        nx,
        dx,
        dy,
        bed_elevation,
        manning_n,
        active_mask,
        device="cpu",
        threads=None,
        maximum_dt=60.0,
        floodwarp_exponent=False,
    ):
        from darcywarp_rust import NativeCompute

        from .._rust.executor import model_width

        self.ny, self.nx = index(ny), index(nx)
        self.shape = self.ny, self.nx
        self.dx, self.dy, self.maximum_dt = float(dx), float(dy), float(maximum_dt)
        if min(self.shape) <= 0 or not all(
            np.isfinite(x) and x > 0 for x in (self.dx, self.dy, self.maximum_dt)
        ):
            raise ValueError("positive grid, spacing and maximum_dt required")
        if not isinstance(floodwarp_exponent, bool):
            raise TypeError("floodwarp_exponent must be boolean")
        self.floodwarp_exponent = floodwarp_exponent
        self._active = binary_mask(value=active_mask, name="active_mask", shape=self.shape) != 0
        self._bed = _grid(bed_elevation, self.shape, "bed_elevation")
        roughness = _grid(manning_n, self.shape, "manning_n")
        if np.any(roughness < 0):
            raise ValueError("Manning n must be nonnegative")
        self._resistance = np.where(self._active, np.square(roughness), -1.0)
        self._owner = object()
        self._engine = NativeCompute(device, model_width(threads, self.ny * self.nx))
        self._state = None
        self.set_water_depth(depth=0.0)

    @property
    def simulation_time(self):
        return self._state.time

    @property
    def compute(self):
        return self._engine.report()

    def _water(self, field):
        value = _grid(field, self.shape, "surface depth or rate")
        if np.any(value < 0):
            raise ValueError("negative surface depth or rate")
        return np.where(self._active, value, 0.0)

    def set_water_depth(self, depth):
        z = np.zeros(self.shape)
        q = np.zeros((2, *self.shape))
        rates = (
            (z, z, z)
            if self._state is None
            else (self._state.rain, self._state.other, self._state.infiltration)
        )
        self._state = _State(self._owner, 0.0, self._water(depth), q, q, q, *rates, z, z)

    def set_source_rates(self, rain=None, other=None, infil=None):
        s = self._state
        self._state = replace(
            s,
            rain=s.rain if rain is None else self._water(rain),
            other=s.other if other is None else self._water(other),
            infiltration=s.infiltration if infil is None else self._water(infil),
        )

    def set_face_fluxes(self, qx, qy):
        x = _grid(qx, (self.ny, self.nx + 1), "qx")
        y = _grid(qy, (self.ny + 1, self.nx), "qy")
        a = self._active
        if (
            np.any(x[:, [0, -1]])
            or np.any(y[[0, -1], :])
            or np.any(x[:, 1:-1][~(a[:, :-1] & a[:, 1:])])
            or np.any(y[1:-1, :][~(a[:-1, :] & a[1:, :])])
        ):
            raise ValueError("nonzero discharge on a closed face")
        self._state = replace(self._state, faces=np.stack((x[:, 1:], y[1:, :])))

    def get_water_depth(self):
        return self._state.depth.copy()

    def get_qx(self):
        return np.pad(self._state.faces[0], ((0, 0), (1, 0)))

    def get_qy(self):
        return np.pad(self._state.faces[1], ((1, 0), (0, 0)))

    def get_cumulative_face_volumes(self):
        s = self._state
        results = {}
        for name, fields in (("net", s.cumulative), ("abs", s.absolute)):
            results[f"cumulative_{name}_qx_volume_m3"] = np.pad(fields[0], ((0, 0), (1, 0)))
            results[f"cumulative_{name}_qy_volume_m3"] = np.pad(fields[1], ((1, 0), (0, 0)))
        return results

    def applied_source_depths(self):
        """Gross injection and actual capped infiltration in the last step."""
        return self._state.injected.copy(), self._state.extracted.copy()

    def capture_state(self):
        # The solver only replaces arrays. Freeze independent copies so even
        # a caller retaining a checkpoint cannot mutate the live state.
        s = self._state
        arrays = {}
        for key, value in vars(s).items():
            if isinstance(value, np.ndarray):
                arrays[key] = np.frombuffer(value.tobytes(), dtype=np.float64).reshape(value.shape)
        return replace(s, **arrays)

    def restore_state(self, state):
        if not isinstance(state, _State) or state.owner is not self._owner:
            raise ValueError("surface checkpoint belongs to a different solver")
        self._state = state

    def calculate_stable_timestep(self, remaining_time=None):
        s = self._state
        cap = self.maximum_dt
        if remaining_time is not None:
            if not np.isfinite(remaining_time) or remaining_time <= 0:
                raise ValueError("positive remaining time required")
            cap = min(cap, float(remaining_time))
        peak = np.max(s.depth + cap * (s.rain + s.other))
        if peak > 0.0:
            cap = min(cap, 0.4 * min(self.dx, self.dy) / np.sqrt(9.80665 * peak))
        return float(cap)

    def step(self, remaining_time=None, fixed_dt=None):
        s = self._state
        dt = self.calculate_stable_timestep(remaining_time) if fixed_dt is None else float(fixed_dt)
        if (
            not np.isfinite(dt)
            or dt <= 0.0
            or s.time + dt <= s.time
            or (remaining_time is not None and not (dt <= remaining_time))
        ):
            raise ValueError("invalid surface step duration")
        injected = (s.rain + s.other) * dt
        available = s.depth + injected
        extracted = np.minimum(s.infiltration * dt, available)
        result = self._engine.surface_li(
            self.nx,
            (self.dx, self.dy),
            dt,
            [
                (available - extracted).ravel(),
                self._bed.ravel(),
                self._resistance.ravel(),
                s.faces.ravel(),
            ],
            self.floodwarp_exponent,
        )
        faces = result["discharge"].reshape(s.faces.shape)
        volume = faces * np.array([self.dy * dt, self.dx * dt])[:, None, None]
        self._state = replace(
            s,
            time=s.time + dt,
            depth=result["depth"].reshape(self.shape),
            faces=faces,
            cumulative=s.cumulative + volume,
            absolute=s.absolute + np.abs(volume),
            injected=injected,
            extracted=extracted,
        )
        return dt
