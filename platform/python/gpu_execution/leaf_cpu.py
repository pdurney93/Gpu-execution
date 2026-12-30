# SPDX-License-Identifier: AGPL-3.0-only
"""Resident CPU worker for signed FloodWarp leaf graphs."""
import operator

import numpy as np

from .leaf import _Leaf, _field
from .surface_cpu import executable


class LeafSurface(_Leaf):
    """CPU-only executable using the common signed leaf protocol."""

    supports_face_prediction = True
    _report_size = 8
    _rollback = False

    def _start(self, payload, *, threads=4):
        self.pressure = self.subcycle = False
        self.warm_pressure = False
        self.cpu_policy = "hydraulic"
        self.predictor = "cell"
        self.threads = operator.index(threads)
        if isinstance(threads, bool) or not 1 <= self.threads <= 256:
            raise ValueError("Expected 1 to 256 threads")
        self._open([executable(), str(self.threads), "leaf"])
        flags = self._send(b"", payload)
        self._plane_updates = b"leaf_planes" in flags
        self.settings = dict(leaf_gauges=b"leaf_gauges" in flags,
                             leaf_separate_fields=b"leaf_separate_fields" in flags,
                             leaf_actions=b"leaf_actions" in flags)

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
            report.update(subcycle_predictor=self.predictor, subcycle_cells=int(values[9]), substeps=int(values[10]),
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

    _action_planes = ("depth", "hu", "hv", "bed", "manning", "rain", "infil", "boundary")

    def record_observations(self, durations, groups, *, limit=1000000):
        """Reserve this worker for single-rate fixed-clock trials from the current state."""
        if not self.settings.get("leaf_actions"):
            raise RuntimeError("Update GPU Execution for CPU leaf actions")
        if self.pressure or self.subcycle or not self.has_state or not self.has_controls:
            raise ValueError("Bind an explicit single-rate leaf model")
        if getattr(self, "_sample_count", 0):
            raise RuntimeError("This plan already holds a recorded trajectory")
        count = len(groups)
        times = _field(durations, (count,))
        if (not 1 <= count <= 65536 or np.any(times <= 0.) or isinstance(limit, bool)
                or not 1 <= operator.index(limit) <= 2**24):
            raise ValueError("Invalid local record durations or step limit")
        planes = ("depth", "hu", "hv", "rain", "infiltration", "boundary_inflow",
                  "boundary_outflow", "volume", "bed")
        ids = []
        sizes = []
        for group in groups:
            size = 0
            for name, nodes in group:
                offset = 7*self.n+self.m if name == "bed" else planes.index(name)*self.n
                index = _field(nodes, (len(nodes),), "<u4")
                if not len(index) or index.max() >= (self.m if name == "volume" else self.n):
                    raise ValueError("Invalid signed-grid sample index")
                ids.append(index+offset)
                size += len(index)
            sizes.append(size)
        samples = sum(sizes)
        if min(sizes) <= 0 or samples > 1048576:
            raise ValueError("Expected nonempty groups with at most 1048576 samples in total")
        line = f"trajectory {count} {samples} {int(limit)}\n"
        raw = self._send(line.encode(), (times, np.array(sizes, dtype="<u4"), np.concatenate(ids)))
        data = np.frombuffer(raw, dtype="<f8")
        if len(data) < 4 or len(data) != 4+count+samples+int(data[0]) or not np.isfinite(data).all():
            self.close()
            raise RuntimeError("Invalid local trajectory")
        self._sample_count = samples
        return dict(steps=int(data[0]), rejected_cfl_trials=int(data[1]), loop_seconds=float(data[2]),
                    action_bytes=int(data[3]), stops=data[4:4+count].astype(np.int64),
                    predictions=data[4+count:4+count+samples], clock=data[4+count+samples:])

    def _planes(self, fields):
        parts = [np.array([len(fields)], dtype="<u4")]
        for name, value in fields.items():
            slot = self._action_planes.index(name)
            size = self.m-self.interior if name == "boundary" else self.n
            parts.extend((np.array([slot], dtype="<u4"), _field(value, (size,))))
        return parts

    def fixed_action(self, *, controls=None, direction=None, seed=None, checkpoints=0):
        """Apply the resident map, its tangent or its transpose at replacement controls."""
        count = getattr(self, "_sample_count", 0)
        if not count or self.closed:
            raise RuntimeError("Record observations before applying local actions")
        if direction is not None and seed is not None:
            raise ValueError("Supply either a tangent direction or adjoint weights")
        if isinstance(checkpoints, bool) or not 0 <= operator.index(checkpoints) <= 32:
            raise ValueError("Invalid local checkpoint budget")
        frames = self._planes({} if controls is None else controls)
        action = "replay"
        length = count
        if direction is not None:
            action = "jvp"
            frames.extend(self._planes(direction))
        if seed is not None:
            action = "vjp"
            length = 7*self.n+self.m-self.interior
            frames.append(_field(seed, (count,)))
        reply = np.empty(length+3, dtype="<f8")
        self._send(f"leaf-{action} {int(checkpoints)}\n".encode(), frames, out=reply)
        if not np.isfinite(reply).all():
            raise ArithmeticError("Nonfinite local action")
        stats = dict(replay_steps=int(reply[0]), seconds=float(reply[1]), action_bytes=int(reply[2]))
        if seed is None:
            return stats, reply[3:]
        grad = {}
        for j, name in enumerate(self._action_planes):
            grad[name] = reply[3+j*self.n:3+(j+1)*self.n] if j < 7 else reply[3+j*self.n:]
        return stats, grad
