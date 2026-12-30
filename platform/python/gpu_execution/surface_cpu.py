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
    _keep_dry_sentinel = True
    supports_structures = True
    supports_projected_trajectory = True
    supports_band_trajectory = True

    def __init__(self, *, threads=4, execution_mode="auto", pressure_layout="auto",
                 pressure_solver="pcg", _network=None, **options):
        if _network is not None and options.get("linearize"):
            raise NotImplementedError("Hydraulic structures require forward execution")
        self._network = _network
        self.link_count = self.pump_count = 0
        if _network is not None:
            self.link_count, self.pump_count = map(int, _network[0][:2])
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

    def _write(self, planes, command=b""):
        if self._network is not None and not command:
            # An older worker must reject this layout before accepting any steps.
            header = planes[1].copy()
            header[0] |= 128
            planes = (planes[0], header, *planes[2:], *self._network)
            self._network = None
        return super()._write(planes, command)

    def structure_records(self):
        """Return cumulative opening and pump ledgers and the native pump switches."""
        count, pumps = self.link_count, self.pump_count
        raw = self._call("structure_records", out=np.empty(7*count+9*pumps, dtype="<f8"))
        end = 7*count+8*pumps
        return (raw[:7*count].reshape(count, 7), raw[7*count:end].reshape(pumps, 8),
                raw[end:].astype(np.int32))

    def set_pump_enabled(self, flags):
        values = np.asarray(flags)
        if values.shape != (self.pump_count,) or not np.isin(values, [0, 1]).all():
            raise ValueError("Expected one binary flag per pump")
        self._control((np.ascontiguousarray(values, dtype="<f8"),), b"pump_enabled\n")

    def _binary(self):
        return executable()

    def _open(self, args, env=None):
        super()._open([args[0], str(self.threads), self.mode, args[1],
                       self.pressure_layout, self.pressure_solver])

    @classmethod
    def from_floodwarp(cls, state, *, execution_mode="auto", threads=4, structures=None, **controls):
        fields = state["arrays"]
        if structures is not None:
            links, pumps, points = structures
            sizes = len(links), len(pumps), len(points)
            if max(sizes) > 4_000_000 or not sum(sizes[:2]):
                raise ValueError("Invalid structure counts")
            config = state["configuration"].copy()
            parts = []
            for name, rows, cols in (("links", links, 16), ("pumps", pumps, 12), ("points", points, 2)):
                parts.append(_plane(rows, (len(rows), cols), name))
            for key, count, name, cols in (("structures", sizes[0], "structure_records", 7),
                                            ("pumps", sizes[1], "pump_records", 8)):
                if count:
                    if key not in config:
                        raise ValueError(f"Missing {key} identity")
                    config.pop(key)
                    parts.append(_plane(fields[name], (count, cols), name))
            if sizes[1]:
                parts.append(_plane(fields["pump_enabled"], (sizes[1],), "enabled"))
            controls["_network"] = (np.array(sizes, dtype="<u4"), *[p for p in parts if p.size])
            state = dict(state, configuration=config)
        shape = state["configuration"]["ny"], state["configuration"]["nx"]
        if not np.any(fields["f0"]) and not np.any(fields["conductivity"]) and np.all(fields["fd"] > 0.):
            controls["exponential_infiltration"] = tuple(
                fields[key].reshape(shape) for key in ("f0", "fd", "conductivity")
            )
        plan = super().from_floodwarp(state, execution_mode=execution_mode,
                                      threads=threads, **controls)
        try:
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
