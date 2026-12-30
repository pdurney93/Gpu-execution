# SPDX-License-Identifier: AGPL-3.0-only
"""Resident CPU worker for signed FloodWarp leaf graphs."""
import operator

import numpy as np

from .leaf import _Leaf, _field
from .surface_cpu import executable


class LeafSurface(_Leaf):
    """CPU-only executable using the common signed leaf protocol."""

    _report_size = 8
    _rollback = False

    def _start(self, payload, *, threads=4):
        self.pressure = self.subcycle = False
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("Expected 1 to 256 threads")
        self._open([executable(), str(self.threads), "leaf"])
        self._send(b"", payload)

    def _details(self, reply):
        report = dict(backend="rust_cpu", threads=self.threads)
        if self.pressure or self.subcycle:
            report.update(self._summary())
        return report

    @classmethod
    def from_floodwarp(cls, solver, **options):
        plan = super().from_floodwarp(solver, **options)
        try:
            if getattr(solver, "implicit_gravity", False):
                plan.bind_pressure(solver)
            sub = getattr(solver, "_subcycle", None)
            if sub is not None:
                count = sub.cells.size
                ids = _field(sub.cells.numpy(), (count,), "<u4")
                plan._send(f"subcycle {count}\n".encode(), (ids,))
                plan.subcycle = True
            return plan
        except BaseException:
            plan.close()
            raise

    def bind_pressure(self, model):
        """Reuse FloodWarp's packed row order and static multigrid aggregates."""
        cycle = model._pressure.mg
        count = cycle.ids.size
        arrays = [_field(cycle.ids.numpy(), (count,), "<u4")]
        rows = count
        for transfer in cycle.transfers:
            parent = _field(transfer.parent.numpy(), (rows,), "<u4")
            arrays.append(parent)
            rows = int(parent.max()) + 1
        self._send(f"pressure {count} {len(arrays)} {int(model.auto_switch)}\n".encode(), arrays)
        self.pressure = True

    def _summary(self):
        values = self._call("statistics", out=np.empty(12, dtype="<f8"))
        report = dict(pressure_rows=int(values[0]), pressure_levels=int(values[1]),
                      pressure_solves=int(values[2]), pressure_iterations=int(values[3]),
                      pressure_max_residual_ratio=float(values[4]),
                      pressure_prepare_s=float(values[5]), pressure_s=float(values[6]),
                      correction_s=float(values[7]))
        if self.subcycle:
            report.update(subcycle_cells=int(values[9]), substeps=int(values[10]),
                          rejected_substeps=int(values[11]))
        count = int(values[8])
        if count:
            modes = self._call("schedules", out=np.empty((count, 4), dtype="<f8"))
            report["schedules"] = [dict(mode="implicit" if kind else "compact", step=int(step),
                                        elapsed_s=float(elapsed), list_cells=int(size))
                                   for kind, step, elapsed, size in modes]
        return report
