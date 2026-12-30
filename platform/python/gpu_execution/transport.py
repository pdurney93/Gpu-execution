# SPDX-License-Identifier: AGPL-3.0-only
"""Resident FP64 finite-volume heat and solute transport on prescribed water flows."""
import json

import numpy as np

from .finite_volume import _TransientWorker, executable


class _ScalarPlan(_TransientWorker):
    def _prepare(self, mode, restart, n, f, k, cell_faces, neighbours, left, right, axis,
                 indptr, indices, fields, updates=None):
        self.n, self.faces, self.terms = n, f, k
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        topology = (([n, f, k], 3), (cell_faces, 6*n), (neighbours, 6*n),
                    (np.column_stack((left, right, axis)), 3*f), (indptr, f+1), (indices, k))
        self.restart = restart
        command = [binary, mode, "-"]
        if restart:
            command.append(str(int(restart)))
        if updates is not None:
            command.append(str(int(updates)))
        self._open(command)
        try:
            for group, dtype in ((topology, "<i4"), (fields, "<f8")):
                for plane, length in group:
                    data = np.ascontiguousarray(plane, dtype=dtype)
                    if data.size != length:
                        raise ValueError("wrong transport field size")
                    self._child.stdin.write(memoryview(data).cast("B"))
            self._child.stdin.flush()
            self.settings = json.loads(self._receive())
        except BaseException:
            self.close()
            raise

    def _array(self, command, values):
        self._child.stdin.write(command)
        self._child.stdin.write(memoryview(np.ascontiguousarray(values, dtype="<f8")).cast("B"))
        self._child.stdin.flush()
        return np.frombuffer(self._receive(), dtype="<f8")

    def _send_fields(self, command, fields):
        arrays = []
        for values, count in fields:
            data = np.ascontiguousarray(values, dtype="<f8")
            if data.size != count:
                raise ValueError("wrong transport field size")
            arrays.append(memoryview(data).cast("B"))
        self.last_upload_bytes = sum(map(len, arrays))
        self._child.stdin.write(command)
        self._child.stdin.writelines(arrays)
        self._child.stdin.flush()
        return self._receive()

    def field(self):
        return np.frombuffer(self._call("field"), dtype="<f8").copy()

    def accept(self):
        # Queue a logical slot swap with the next request. No GPU copy or wait.
        self._child.stdin.write(b"accept\n")


class Transport(_ScalarPlan):
    """Keep a fixed stencil topology across steady or transient water intervals."""

    def __init__(self, *, volume, extraction, injection, loading, widths, centres,
                 discharge, inflow, offset, cell_faces, neighbours, left, right,
                 axis, indptr, indices, coefficients, transient=False, restart=0):
        n, f, k = np.size(volume), np.size(discharge), np.size(coefficients)
        self.transient = transient
        fields = ((volume, n), (extraction, n), (injection, n), (loading, n), (widths, 3*n), (centres, 3*n),
                  (discharge, f), (inflow, f), (offset, f), (coefficients, k))
        if restart and (not transient or not 1 <= restart <= 64):
            raise ValueError("Implicit transport needs a transient plan with restart in [1, 64]")
        mode = "--transport-transient" if transient else "--transport"
        self._prepare(mode, restart, n, f, k, cell_faces, neighbours, left, right, axis,
                      indptr, indices, fields)

    def reset(self, initial, *, mass=None):
        if self.transient != (mass is not None):
            raise ValueError("Transient reset requires the accepted mass")
        fields = [(initial, self.n)]
        if self.transient:
            fields.append((mass, self.n))
        self._send_fields(b"reset\n", fields)

    def forcing(self, extraction, injection, loading, discharge, inflow):
        if not self.transient:
            raise ValueError("Expected a transient transport plan")
        self._send_fields(b"forcing\n", ((extraction, self.n), (injection, self.n),
                          (loading, self.n), (discharge, self.faces), (inflow, self.faces)))

    def endpoint(self, volume, offset, coefficients, *, fixed=False):
        """Bind a single implicit endpoint, optionally for reuse across steps."""
        if not self.restart:
            raise ValueError("Expected a Krylov transport plan")
        self._send_fields(b"fixed\n" if fixed else b"endpoint\n",
                          ((volume, self.n), (offset, self.faces), (coefficients, self.terms)))

    def stage(self, start, end):
        if not self.transient:
            raise ValueError("Expected a transient transport plan")
        fields = []
        for volume, offset, coefficients in (start, end):
            fields.extend(((volume, self.n), (offset, self.faces), (coefficients, self.terms)))
        self._send_fields(b"stage\n", fields)

    def proportional(self, volume, start_scale, end_scale, *, reference=None):
        """Bind a fully wet stage on a fixed normal dispersion stencil.

        Supply (face offsets, CSR coefficients) at the first step and
        after reset, restore or general stage bindings. Both scale factors
        refer to this same operator. Volume is the exact end storage.
        """
        if not self.transient or self.n < 2 or not self.settings.get("proportional_dispersion"):
            raise ValueError("Expected a transient plan supporting proportional dispersion")
        fields = []
        if reference is not None:
            offset, coefficients = reference
            fields.extend(((offset, self.faces), (coefficients, self.terms)))
        fields.extend((([start_scale, end_scale], 2), (volume, self.n)))
        self._send_fields(b"normal\n" if reference is not None else b"rescale\n", fields)

    def inventory(self):
        return np.frombuffer(self._call("inventory"), dtype="<f8").copy()

    def sample(self, cells):
        if len(cells) == 0:
            return np.empty(0)
        if len(cells) > self.n:
            unique, inverse = np.unique(cells, return_inverse=True)
            return self.sample(unique)[inverse]
        return self._array(f"sample {len(cells)}\n".encode(), cells)

    def trial(self, dt, advection, *, implicit=False, relative_tolerance=1.e-10,
              absolute_tolerance=1.e-12, maximum_iterations=300):
        if advection not in ("muscl", "upwind"):
            raise ValueError("Unsupported advection")
        command = f"{advection} {float(dt)}"
        if implicit:
            if not self.restart or advection != "upwind":
                raise ValueError("Implicit transport requires an upwind Krylov plan")
            command = (f"implicit {float(dt)} {float(relative_tolerance)} "
                       f"{float(absolute_tolerance)} {int(maximum_iterations)}")
        report = np.frombuffer(self._call(command), dtype="<f8")
        keys = ("boundary_in", "boundary_out", "injection", "extraction", "loading", "limited_faces",
                "mass_before", "mass_after", "minimum", "maximum", "seconds", "gpu_seconds")
        metrics = dict(zip(keys, report[1:13].tolist(), strict=True), finite=bool(np.isfinite(report[1:11]).all()))
        if self.transient:
            metrics["minimum_mass"] = float(report[13])
            metrics["dry_mass_after"] = float(report[14])
        metrics.update(linear_converged=not implicit or bool(report[16] <= report[17]),
                       linear_iterations=int(report[15]) if implicit else 0,
                       linear_residual=float(report[16]) if implicit else 0.)
        return metrics


class Heat(_ScalarPlan):
    """Signed temperature increments on a fixed orthogonal face stencil."""

    def __init__(self, *, active, solid, dry, slope, widths, volumes, porosity, areas,
                 cell_faces, neighbours, left, right, axis, indptr, indices, restart,
                 advection="upwind", maximum_nonlinear_iterations=30):
        if not 1 <= restart <= 64:
            raise ValueError("Heat needs restart in [1, 64]")
        n, f = np.size(active), np.size(areas)
        fields = ((active, n), (solid, n), (dry, n), (slope, n), (widths, 3*n),
                  (volumes, n), (porosity, n), (areas, f))
        modes = {"upwind": "--heat", "tvd": "--heat-tvd", "mf6_tvd": "--heat-strongest"}
        if advection not in modes:
            raise ValueError("Unknown heat advection scheme")
        updates = None if advection == "upwind" else int(maximum_nonlinear_iterations)
        if updates is not None and updates < 1:
            raise ValueError("maximum_nonlinear_iterations must be positive")
        self.advection = advection
        self._prepare(modes[advection], restart, n, f, np.size(indices), cell_faces, neighbours, left,
                      right, axis, indptr, indices, fields, updates)

    def reset(self, temperature):
        self._send_fields(b"reset\n", ((temperature, self.n),))

    def trial(self, *, capacity, inverse_dt, water_atol, water_rtol, flow, incoming,
              prescribed, flux, start, theta, injection, extraction, injected_temperature,
              power, end, maximum_iterations, uniform=False):
        if maximum_iterations < 1:
            raise ValueError("Positive maximum_iterations required")
        n, f = self.n, self.faces
        controls = ([capacity, inverse_dt, water_atol, water_rtol], 4)
        cells = (start, theta, injection, extraction, injected_temperature, power, end)
        if uniform:
            # xyz flow, six sides per boundary field, seven cell scalars.
            fields = ((flow, 3), (incoming, 6), (prescribed, 6), (flux, 6), (cells, 7), controls)
            command = "uniform"
        else:
            fields = (controls, (flow, f), (incoming, f), (prescribed, f), (flux, f),
                      *((field, n) for field in cells))
            command = "heat"
        self.upload_bytes = 8 * sum(count for _, count in fields)
        raw = self._send_fields(f"{command} {int(maximum_iterations)}\n".encode(), fields)
        report = np.frombuffer(raw, dtype="<f8")
        flags = int(report[19])
        if flags & 2:
            raise ValueError("Invalid water inventory, saturation or source rate")
        if flags & 4:
            raise ValueError("Water transfers do not balance storage")
        if flags:
            raise ValueError("Invalid coefficients or missing inflow / injection temperature")
        if report[16] > report[17]:
            raise RuntimeError(f"Heat solve failed at {int(report[15])} iterations, residual {report[16]} W")
        self.seconds = float(report[11])
        self.gpu_seconds = float(report[12])
        self.nonlinear_iterations = int(report[18])
        return report[1:7].copy(), int(report[15]), float(report[16])
