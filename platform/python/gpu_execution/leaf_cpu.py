# SPDX-License-Identifier: AGPL-3.0-only
"""Resident CPU worker for signed FloodWarp leaf graphs."""
import operator

import numpy as np

from .leaf import _Leaf, _field
from .surface_cpu import executable


class LeafSurface(_Leaf):
    """CPU-only executable using the common signed leaf protocol."""

    supports_face_prediction = True
    supports_pressure_actions = True
    supports_sparse_pressure = True
    _report_size = 8
    _rollback = False

    def _start(self, payload, *, threads=4):
        self.pressure = self.subcycle = False
        self.warm_pressure = False
        self.maximum_substep = None
        self.cpu_policy = "hydraulic"
        self.predictor = "cell"
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("Expected 1 to 256 threads")
        self._open([executable(), str(self.threads), "leaf"])
        self._upload_bytes = self._download_bytes = self._sampling_bytes = 0
        flags = self._send(b"", payload)
        self._sparse_pressure = b"leaf_sparse_pressure" in flags
        self._pressure_actions = b"leaf_projected" in flags
        self._plane_updates = b"leaf_planes" in flags
        self._rollback = b"leaf_undo" in flags
        self.settings = dict(leaf_undo=self._rollback, leaf_fast_cap=b"leaf_fast_cap" in flags,
                             leaf_separate_state=b"leaf_separate_state" in flags,
                             leaf_forward_roots=b"leaf_forward_roots" in flags,
                             leaf_selected_gradients=b"leaf_selected_gradients" in flags,
                             leaf_gauges=b"leaf_gauges" in flags,
                             leaf_separate_fields=b"leaf_separate_fields" in flags,
                             leaf_actions=b"leaf_actions" in flags)

    def _send(self, command, values, *, out=None):
        frames = tuple(values)
        count = sum(v.nbytes for v in frames)
        if command.startswith((b"gauges ", b"trajectory ")):
            self._sampling_bytes += count
        else:
            self._upload_bytes += count
        return super()._send(command, frames, out=out)

    def _receive(self, out=None):
        result = super()._receive(out)
        if out is not None:
            self._download_bytes += out.nbytes
        return result

    def take_transfers(self):
        """Count array payloads on the CPU worker pipe, with gauge metadata separate."""
        report = dict(transport="cpu_pipe", bulk_upload_bytes=self._upload_bytes,
                      bulk_download_bytes=self._download_bytes, sampling_request_bytes=self._sampling_bytes)
        self._upload_bytes = self._download_bytes = self._sampling_bytes = 0
        return report

    def undo_interval(self):
        """Restore the previous accepted signed state, volumes and pressure counters once."""
        if not self._rollback:
            raise RuntimeError("Update the CPU worker for local interval undo")
        self._call("undo")

    def _check_support(self, sparse):
        if self.pressure and sparse and not self._sparse_pressure:
            raise RuntimeError("Update the Rust CPU worker for sparse single-rate pressure")

    def record_observations(self, durations, groups, *, limit=1000000):
        """Record a fixed single-rate method and its accepted pressure statistics."""
        if self.pressure and not self._pressure_actions:
            raise RuntimeError("Update the Rust CPU worker to record local pressure actions")
        result = super().record_observations(durations, groups, limit=limit)
        if self.pressure:
            result.update(self._summary())
        return result

    def fixed_action(self, *, controls=None, direction=None, seed=None, checkpoints=0, gradients=None):
        report, values = super().fixed_action(controls=controls, direction=direction, seed=seed,
                                              checkpoints=checkpoints, gradients=gradients)
        if self.pressure:
            report.update(self._summary())
        return report, values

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
            policy = getattr(solver, "cpu_policy", "hydraulic")
            predictor = getattr(solver, "subcycle_predictor", "cell")
            if policy != "hydraulic" or predictor != "cell":
                plan.configure_policy(policy, predictor=predictor)
            return plan
        except BaseException:
            plan.close()
            raise

    def configure_policy(self, policy, *, predictor="cell"):
        """Choose an opt-in CPU schedule on a prepared automatic pressure model."""
        if policy not in ("hydraulic", "measured"):
            raise ValueError("Unknown local CPU policy")
        measured = int(policy == "measured")
        if predictor not in ("cell", "face") or (predictor == "face" and not self.subcycle):
            raise ValueError("Expected a valid local subcycle predictor")
        feedback = int(predictor == "face")
        self._call(f"policy {measured} {feedback}")
        self.cpu_policy = policy
        self.predictor = predictor

    def set_maximum_substep(self, seconds):
        """Cap only the fast mesh clock without changing the outer synchronisation."""
        if not self.settings.get("leaf_fast_cap"):
            raise RuntimeError("Update the CPU worker for fast-step control")
        if (not self.subcycle or isinstance(seconds, (bool, np.bool_))
                or not np.isfinite(seconds) or seconds <= 0.):
            raise ValueError("A positive finite maximum substep and a subcycle mask are required")
        self._call(f"fast-cap {float(seconds)!r}")
        self.maximum_substep = float(seconds)

    def set_warm_pressure(self, enabled):
        """Reuse the last accepted inner pressure increment within each outer trial."""
        if not (self.pressure and self.subcycle and isinstance(enabled, bool)):
            raise ValueError("A boolean and a two-rate pressure plan are required")
        self._call(f"warm {int(enabled)}")
        self.warm_pressure = enabled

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
        report = dict(warm_pressure=self.warm_pressure, pressure_rows=int(values[0]), pressure_levels=int(values[1]),
                      pressure_solves=int(values[2]), pressure_iterations=int(values[3]),
                      pressure_max_residual_ratio=float(values[4]),
                      pressure_prepare_s=float(values[5]), pressure_s=float(values[6]),
                      correction_s=float(values[7]))
        if self.subcycle:
            report.update(subcycle_predictor=self.predictor, maximum_substep=self.maximum_substep,
                          subcycle_cells=int(values[9]), substeps=int(values[10]),
                          rejected_substeps=int(values[11]))
        count = int(values[8])
        if count:
            modes = self._call("schedules", out=np.empty((count, 4), dtype="<f8"))
            labels = ("compact", "implicit", "dense", "subcycled", "single-packed", "packed")
            report["cpu_policy"] = self.cpu_policy
            report["schedules"] = [dict(mode=labels[int(kind)], step=int(step),
                                        elapsed_s=float(elapsed), list_cells=int(size))
                                   for kind, step, elapsed, size in modes]
        return report
