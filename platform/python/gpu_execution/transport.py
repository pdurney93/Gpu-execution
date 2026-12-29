# SPDX-License-Identifier: AGPL-3.0-only
"""Resident FP64 explicit finite-volume transport on prescribed water flows."""
import json

import numpy as np

from .finite_volume import _Worker, executable


class Transport(_Worker):
    """Send one stationary stencil, then trial steps and acceptance decisions."""

    def __init__(self, *, volume, extraction, injection, loading, widths, centres,
                 discharge, inflow, offset, cell_faces, neighbours, left, right,
                 axis, indptr, indices, coefficients):
        self.n, f, k = np.size(volume), np.size(discharge), np.size(coefficients)
        n = self.n
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        fields = ((volume, n), (extraction, n), (injection, n), (loading, n), (widths, 3*n), (centres, 3*n),
                  (discharge, f), (inflow, f), (offset, f), (coefficients, k))
        topology = (([n, f, k], 3), (cell_faces, 6*n), (neighbours, 6*n),
                    (np.column_stack((left, right, axis)), 3*f), (indptr, f+1), (indices, k))
        self._open([binary, "--transport", "-"])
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

    def reset(self, initial):
        if np.size(initial) != self.n:
            raise ValueError("wrong concentration size")
        self._array(b"reset\n", initial)

    def field(self):
        return np.frombuffer(self._call("field"), dtype="<f8").copy()

    def sample(self, cells):
        if len(cells) == 0:
            return np.empty(0)
        if len(cells) > self.n:
            unique, inverse = np.unique(cells, return_inverse=True)
            return self.sample(unique)[inverse]
        return self._array(f"sample {len(cells)}\n".encode(), cells)

    def trial(self, dt, advection):
        if advection not in ("muscl", "upwind"):
            raise ValueError("Unsupported advection")
        report = np.frombuffer(self._call(f"{advection} {float(dt)}"), dtype="<f8")
        keys = ("boundary_in", "boundary_out", "injection", "extraction", "loading", "limited_faces",
                "mass_before", "mass_after", "minimum", "maximum", "seconds", "gpu_seconds")
        return dict(zip(keys, report[1:13].tolist(), strict=True), finite=bool(np.isfinite(report[1:11]).all()))

    def accept(self):
        # Queue a logical slot swap with the next request. No GPU copy or wait.
        self._child.stdin.write(b"accept\n")
