# SPDX-License-Identifier: AGPL-3.0-only
"""Direct FP64 adaptive MUSCL–Hancock shallow water on uniform rectangular cells."""

import json
import operator

import numpy as np

from .finite_volume import _TransientWorker, executable


def _plane(value, shape, name, *, code=None, positive=False):
    raw = np.asarray(value)
    if raw.shape and raw.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}")
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite real values")
    if code is not None and not np.isin(raw, range(code + 1)).all():
        raise ValueError(f"invalid {name} code")
    if positive and np.any(raw < 0):
        raise ValueError(f"negative {name}")
    return np.ascontiguousarray(np.broadcast_to(raw, shape), dtype="<f8" if code is None else "<i4")


class Surface(_TransientWorker):
    """Resident shallow-water plan, with physical fields in SI units.

    Arrays have shape (ny, nx). X and Y faces have one additional column
    and row respectively. Codes 0 and 1 reflect, 2 permits outflow only,
    and 3 prescribes a stage with velocity extrapolation. They apply to
    exterior and mask edges only. Positive hu and hv follow increasing
    column and row. Change forcing between intervals without reconstructing
    the plan. Restore a checkpoint before resuming a failed interval.
    """

    def __init__(
        self,
        *,
        bed_elevation,
        dx,
        dy,
        depth=0.0,
        hu=0.0,
        hv=0.0,
        active_mask=1,
        manning_n=0.0,
        rain=0.0,
        infiltration=0.0,
        boundary_x=0,
        boundary_y=0,
        stage_x=0.0,
        stage_y=0.0,
        gravity=9.81,
        dry_depth=1e-4,
        cfl=0.4,
        maximum_dt=1.0,
        minimum_dt=0.0,
        fp32_power=True,
    ):
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        self.shape = np.shape(bed_elevation)
        if len(self.shape) != 2 or not 0 < np.size(bed_elevation) <= 8_000_000:
            raise ValueError("expected a nonempty 2D bed")
        ny, nx = self.shape
        self.x_faces = (ny, nx + 1)
        self.y_faces = (ny + 1, nx)
        controls = np.array([dx, dy, gravity, dry_depth, cfl, maximum_dt, minimum_dt], dtype="<f8")
        if (
            controls.shape != (7,)
            or not np.isfinite(controls).all()
            or np.any(controls[:6] <= 0)
            or cfl > 0.45
            or not 0 <= minimum_dt <= maximum_dt
        ):
            raise ValueError("invalid mesh or timestep controls")
        planes = (
            np.array([nx, ny, int(bool(fp32_power))], dtype="<i4"),
            _plane(active_mask, self.shape, "mask", code=1),
            _plane(boundary_x, self.x_faces, "boundary_x", code=3),
            _plane(boundary_y, self.y_faces, "boundary_y", code=3),
            controls,
            _plane(bed_elevation, self.shape, "bed"),
            _plane(manning_n, self.shape, "Manning roughness", positive=True),
            *self._rates(rain, infiltration),
            _plane(depth, self.shape, "depth", positive=True),
            _plane(hu, self.shape, "hu"),
            _plane(hv, self.shape, "hv"),
            *self._stages(stage_x, stage_y),
        )
        self._open([binary, "--surface", "-"])
        try:
            self.settings = json.loads(self._write(planes))
        except BaseException:
            self.close()
            raise

    def _rates(self, rain, infiltration):
        return (
            _plane(rain, self.shape, "rain", positive=True),
            _plane(infiltration, self.shape, "infiltration", positive=True),
        )

    def _stages(self, x, y):
        return _plane(x, self.x_faces, "stage_x"), _plane(y, self.y_faces, "stage_y")

    def _write(self, planes, command=b""):
        self._child.stdin.write(command)
        for plane in planes:
            self._child.stdin.write(memoryview(plane).cast("B"))
        self._child.stdin.flush()
        return self._receive()

    def set_source_rates(self, *, rain, infiltration):
        self._write(self._rates(rain, infiltration), b"sources\n")

    def set_stages(self, *, stage_x, stage_y):
        self._write(self._stages(stage_x, stage_y), b"stages\n")

    def run(self, duration, *, max_steps=10_000_000):
        """Advance by duration. Volumes include prior accepted intervals."""
        duration = float(duration)
        max_steps = operator.index(max_steps)
        if not np.isfinite(duration) or duration <= 0 or not 0 < max_steps <= 0xFFFFFFFF:
            raise ValueError("invalid duration or step limit")
        values = self._values(f"run {duration} {max_steps}", 20)
        return dict(
            elapsed=values[1],
            steps=int(values[3]),
            minimum_dt=values[4],
            maximum_dt=values[5],
            rejected_cfl_trials=int(values[6]),
            water_m3=values[11],
            infiltration_m3=values[12],
            rain_m3=values[13],
            boundary_net_m3=values[14],
            balance_error_m3=values[15],
            solve_s=values[16],
            balance_check_s=values[17],
            batches=int(values[18]),
            gpu_s=values[19] if values[19] >= 0 else None,
        )

    def _fields(self, first, count):
        data = np.frombuffer(self._call(f"fields {first} {count}"), dtype="<f8")
        return data.reshape(count, *self.shape)

    def get_conservative_state(self):
        return self._fields(0, 3).transpose(1, 2, 0).copy()

    def get_max_water_depth(self):
        return self._fields(3, 1)[0].copy()

    def get_cumulative_depths(self):
        """Return the infiltration, rain and signed net boundary depths."""
        return self._fields(4, 3).copy()
