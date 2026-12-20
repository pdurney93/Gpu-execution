# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native dense Richards flow producing DarcyWarp's public soil packet."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transport import FlowInterval, StructuredGrid3D, richardswarp_interval
from .native_2d import _grid


@dataclass(frozen=True, eq=False)
class RichardsStep:
    """A candidate interval, kept separate from the accepted pressure state."""

    grid: StructuredGrid3D
    interval: FlowInterval
    pressure_head: np.ndarray
    iterations: int
    krylov_iterations: int
    max_defect_m3: float
    compute: dict

    @property
    def packet(self):
        """Arguments for HydraulicSession.trial(richards=...)."""
        return self.grid, self.interval


class RichardsSoil:
    """Unsaturated mixed-form Richards flow on a fully active orthogonal grid.

    Inputs are top-down (layer, row, column), in SI units. Spatial fields
    may be scalar or complete arrays. The device solves the linearized
    pressure correction. Retention, assembly and validation run on the host.
    The input pressure is never advanced implicitly, including failed steps.
    """

    def __init__(self, grid, *, theta_r, theta_s, alpha, n, ks, device="cpu", threads=None):
        from darcywarp_rust import NativeCompute

        from .._rust.executor import model_width

        if not isinstance(grid, StructuredGrid3D) or not np.all(grid.active):
            raise ValueError("native Richards flow requires a fully active StructuredGrid3D")
        self.grid = grid
        self._widths = [np.diff(grid.x_faces), np.diff(grid.y_faces), np.diff(grid.z_faces)[::-1].copy()]
        self._parameters = [
            _grid(v, grid.shape, name).ravel()
            for name, v in (
                ("theta_r", theta_r),
                ("theta_s", theta_s),
                ("alpha", alpha),
                ("n", n),
                ("ks", ks),
            )
        ]
        self._engine = NativeCompute(device, model_width(threads, int(np.prod(grid.shape))))

    def step(
        self,
        pressure_head,
        *,
        start_time,
        end_time,
        top_flux=0.0,
        bottom_flux=None,
        bottom_pressure=None,
        inflow_concentrations=None,
        maximum_iterations=50,
        volume_tolerance_m3=1e-13,
        dispersion=0.0,
    ):
        """Compute one backward Euler step, without committing a coupled history.

        Fluxes (m/s) are positive downward. A prescribed lower-face pressure
        is in metres relative to the bottom face. If neither bottom condition
        is supplied, the lower face has a unit downward gradient. A zero
        bottom flux closes that face. Time is in seconds.
        """
        if not np.isfinite(start_time) or not np.isfinite(end_time) or end_time <= start_time:
            raise ValueError("supply a finite, advancing Richards interval")
        if bottom_flux is not None and bottom_pressure is not None:
            raise ValueError("use one bottom flux or pressure condition")
        g = self.grid
        layer = g.ny, g.nx
        dt = float(end_time - start_time)
        kind, bottom = "free", np.empty(0)
        if bottom_flux is not None:
            kind, bottom = "flux", _grid(bottom_flux, layer, "bottom_flux").ravel()
        if bottom_pressure is not None:
            kind, bottom = "pressure", _grid(bottom_pressure, layer, "bottom_pressure").ravel()
        initial = _grid(pressure_head, g.shape, "pressure_head")
        before = self._engine.report()
        raw = self._engine.richards_step(
            self._widths,
            [initial.ravel(), *self._parameters],
            _grid(top_flux, layer, "top_flux").ravel(),
            kind,
            bottom,
            dt,
            min(float(volume_tolerance_m3), 1e-13 * dt),
            maximum_iterations,
        )
        compute = self._engine.report()
        for name in ("systems", "batches"):
            if name in compute:
                compute[name] -= before[name]
        qx = raw["qx_volume"].reshape(g.nz, g.ny, g.nx + 1)
        qy = raw["qy_volume"].reshape(g.nz, g.ny + 1, g.nx)
        qz = raw["qz_volume"].reshape(g.nz + 1, g.ny, g.nx)
        # The packet builder independently checks water balance and converts
        # top-down retention and volumes to the physical upward z coordinate.
        packet = richardswarp_interval(
            g,
            start_time=start_time,
            end_time=end_time,
            theta_start=raw["theta_start"].reshape(g.shape),
            theta_end=raw["theta_end"].reshape(g.shape),
            qx_volume=qx,
            qy_volume=qy,
            qz_volume=qz,
            absolute_face_volumes=(np.abs(qx), np.abs(qy), np.abs(qz)),
            inflow_concentrations=inflow_concentrations,
            dispersion=dispersion,
        )
        pressure = raw["pressure_head"].reshape(g.shape)
        pressure.setflags(write=False)
        return RichardsStep(
            g,
            packet,
            pressure,
            raw["iterations"],
            raw["krylov_iterations"],
            raw["max_defect_m3"],
            compute,
        )
