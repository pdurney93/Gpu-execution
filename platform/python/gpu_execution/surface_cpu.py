# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only, resident Rust Hancock execution using the shared Surface contract."""
import json
import operator
import os
from pathlib import Path

import numpy as np

from .surface import Surface, _plane


def executable():
    configured = os.environ.get("SURFACE_CPU_BIN")
    if configured:
        return Path(configured).resolve(strict=True)
    root = Path(__file__).resolve().parent
    name = "surface-cpu.exe" if os.name == "nt" else "surface-cpu"
    if (root / "_native" / name).is_file():
        from .toolchain import native
        return native("surface-cpu")
    binary = root.parents[2] / "native/rust/surface-cpu/target/release" / name
    if not binary.is_file():
        raise RuntimeError("Install the GPU Execution CPU wheel or set SURFACE_CPU_BIN to a release worker")
    return binary


class CpuSurface(Surface):
    """Run FP64 hydraulics with one persistent native worker and a fixed CPU pool."""

    _full_header = True
    supports_routed_contact = True
    supports_face_options = True
    supports_projected_trajectory = True
    supports_band_trajectory = True

    @staticmethod
    def _face_options(config):
        # FV2 omits the free face key for constant reconstruction.
        return dict(stage_boundary_momentum=config["stage_boundary_momentum"],
                    free_boundary_reconstruction=config.get("free_boundary_reconstruction", "constant"),
                    flux_scheme=config["flux_scheme"])

    def __init__(self, *, threads=4, execution_mode="auto", pressure_layout="auto",
                 pressure_solver="pcg", stage_boundary_momentum="velocity_extrapolation",
                 free_boundary_reconstruction="one_sided", flux_scheme="contact_hll", **options):
        if stage_boundary_momentum not in ("velocity_extrapolation", "discharge_extrapolation", "characteristic"):
            raise ValueError("Unsupported stage boundary momentum")
        if free_boundary_reconstruction not in ("one_sided", "constant"):
            raise ValueError("Unsupported free boundary reconstruction")
        if flux_scheme not in ("contact_hll", "low_froude_hll"):
            raise ValueError("Unsupported Hancock flux")
        if options.get("implicit_gravity") and (flux_scheme != "contact_hll"
                                                or free_boundary_reconstruction != "one_sided"):
            raise ValueError("Gravity requires one-sided contact HLL")
        if pressure_layout not in ("dense", "packed", "auto"):
            raise ValueError("expected dense, packed or auto pressure layout")
        if pressure_solver not in ("pcg", "chebyshev"):
            raise ValueError("expected pcg or chebyshev pressure solver")
        self.pressure_layout = pressure_layout
        self.pressure_solver = pressure_solver
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("threads must be between 1 and 256")
        if execution_mode not in ("dense", "tiles", "compact", "sparse", "auto"):
            raise ValueError("expected dense, compact or auto execution")
        self.mode = "compact" if execution_mode in ("tiles", "sparse") else execution_mode
        if options.get("linearize"):
            if self.mode == "compact":
                raise ValueError("Use dense or auto for hydraulic derivatives")
            self.mode = "dense"
        super().__init__(execution_mode="dense", **options)
        scheme = (stage_boundary_momentum, free_boundary_reconstruction, flux_scheme)
        if scheme != ("velocity_extrapolation", "one_sided", "contact_hll"):
            try:
                self._call("scheme " + " ".join(scheme))
            except BaseException:
                self.close()
                raise
        self.settings.update(stage_boundary_momentum=stage_boundary_momentum,
                             free_boundary_reconstruction=free_boundary_reconstruction, flux_scheme=flux_scheme)

    def _binary(self):
        return executable()

    def _open(self, args, env=None):
        super()._open([args[0], str(self.threads), self.mode, args[1],
                       self.pressure_layout, self.pressure_solver])

    @classmethod
    def from_floodwarp(cls, state, *, execution_mode="auto", threads=4, **controls):
        # The clock still lands on a dry hyetograph's knots. Keep these
        # ordinates and the multiplier available for subsequent rebinds.
        config = dict(state["configuration"])
        routed = config.pop("routed_contact_infiltration", False)
        if not isinstance(routed, bool):
            raise ValueError("routed_contact_infiltration must be boolean")
        fields = state["arrays"]
        shape = state["configuration"]["ny"], state["configuration"]["nx"]
        if not np.any(state["rain_rates"]) and len(state["rain_times"]):
            controls.update(rainfall=(state["rain_times"], state["rain_rates"]),
                            rainfall_multiplier=fields["multiplier"].reshape(shape))
        if not np.any(fields["f0"]) and not np.any(fields["conductivity"]) and np.all(fields["fd"] > 0.):
            controls["exponential_infiltration"] = tuple(
                fields[key].reshape(shape) for key in ("f0", "fd", "conductivity")
            )
        plan = super().from_floodwarp(dict(state, configuration=config), execution_mode=execution_mode,
                                      threads=threads, **controls)
        try:
            if routed:
                plan._call("route_contact")
                plan.settings["routed_contact_infiltration"] = True
            if "maximum_speed" in fields or "maximum_unit_discharge" in fields:
                plan.track_hazard(speed=fields["maximum_speed"].reshape(shape),
                                  unit_discharge=fields["maximum_unit_discharge"].reshape(shape))
            return plan
        except BaseException:
            plan.close()
            raise

    def track_hazard(self, *, speed=0., unit_discharge=0.):
        """Enable accepted endpoint maxima in m/s and m²/s, optionally from a restart."""
        if self.settings.get("hazard"):
            raise RuntimeError("Hazard diagnostics already enabled")
        planes = (_plane(speed, self.shape, "maximum speed", positive=True),
                  _plane(unit_discharge, self.shape, "maximum unit discharge", positive=True))
        self._control(planes, b"track_hazard\n")
        self.settings["hazard"] = True
        self.settings["allocated_bytes"] = int(self._call("allocated"))

    def get_hazard(self):
        if not self.settings.get("hazard"):
            raise RuntimeError("Enable hazard diagnostics before running")
        result = self._call("hazard", out=np.empty((2, *self.shape), dtype="<f8"))
        return dict(maximum_speed=result[0], maximum_unit_discharge=result[1])

    def metrics(self):
        """Return work counts including rejected trials in the most recent interval."""
        return json.loads(self._call("metrics"))
