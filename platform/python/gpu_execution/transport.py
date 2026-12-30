# SPDX-License-Identifier: AGPL-3.0-only
"""Resident FP64 explicit finite-volume transport on prescribed water flows."""
import json
import weakref

import numpy as np

from .finite_volume import _Worker, executable


class _InventoryCheckpoint:
    def __init__(self, plan):
        self.plan = plan
        self.slot = int(plan._values("checkpoint", 1)[0])
        self.release = weakref.finalize(self, self._release, plan, self.slot)

    @staticmethod
    def _release(plan, slot):
        if not plan._child.stdin.closed and plan._child.poll() is None:
            plan._call(f"release {slot}")


class Transport(_Worker):
    """Keep a fixed stencil topology across steady or transient water intervals."""

    def __init__(self, *, volume, extraction, injection, loading, widths, centres,
                 discharge, inflow, offset, cell_faces, neighbours, left, right,
                 axis, indptr, indices, coefficients, transient=False):
        self.n, f, k = np.size(volume), np.size(discharge), np.size(coefficients)
        self.transient = transient
        self.faces, self.terms = f, k
        n = self.n
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        fields = ((volume, n), (extraction, n), (injection, n), (loading, n), (widths, 3*n), (centres, 3*n),
                  (discharge, f), (inflow, f), (offset, f), (coefficients, k))
        topology = (([n, f, k], 3), (cell_faces, 6*n), (neighbours, 6*n),
                    (np.column_stack((left, right, axis)), 3*f), (indptr, f+1), (indices, k))
        self._open([binary, "--transport-transient" if transient else "--transport", "-"])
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
        self._child.stdin.write(command)
        self._child.stdin.writelines(arrays)
        self._child.stdin.flush()
        self._receive()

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

    def stage(self, start, end):
        if not self.transient:
            raise ValueError("Expected a transient transport plan")
        fields = []
        for volume, offset, coefficients in (start, end):
            fields.extend(((volume, self.n), (offset, self.faces), (coefficients, self.terms)))
        self._send_fields(b"stage\n", fields)

    def checkpoint(self):
        return _InventoryCheckpoint(self)

    def restore(self, saved):
        if saved.plan is not self or not saved.release.alive:
            raise ValueError("Inventory checkpoint belongs to another plan")
        self._call(f"restore {saved.slot}")

    def inventory(self):
        return np.frombuffer(self._call("inventory"), dtype="<f8").copy()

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
        metrics = dict(zip(keys, report[1:13].tolist(), strict=True), finite=bool(np.isfinite(report[1:11]).all()))
        if self.transient:
            metrics["minimum_mass"] = float(report[13])
        return metrics

    def accept(self):
        # Queue a logical slot swap with the next request. No GPU copy or wait.
        self._child.stdin.write(b"accept\n")
