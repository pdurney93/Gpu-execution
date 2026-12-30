# SPDX-License-Identifier: AGPL-3.0-only
"""Resident workers for signed FloodWarp leaf graphs."""
import operator
import json
import os

import numpy as np

from .finite_volume import _Worker, executable


def _field(values, shape, dtype="<f8"):
    raw = np.asarray(values)
    if raw.shape != shape or raw.dtype.kind not in "buif" or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite local input of shape {shape}")
    if dtype == "<u4" and (raw.dtype.kind not in "bui" or raw.min(initial=0) < 0 or raw.max(initial=0) >= 2**32):
        raise ValueError("Expected unsigned local indices")
    return np.ascontiguousarray(raw, dtype=dtype)


_METHODS = ("compact", "implicit", "dense", "subcycled", "single-packed", "packed")


class _Leaf(_Worker):
    """One prepared graph, with explicit state and forcing rebinds at output times."""

    _capacity = None
    auto_switch = False
    _plane_updates = False

    def __init__(self, *, sites, coverage, endpoints, geometry, metric, interior, rule,
                 gravity, dry, cfl, minimum, maximum, **options):
        n, m = len(sites), len(endpoints)
        if not (0 < n <= 4_000_000 and 0 < m <= 6*n and 0 <= interior <= m):
            raise ValueError("Invalid leaf graph size")
        self.n, self.m, self.interior = n, m, interior
        self._minimum_dt = minimum
        self.maximum_substep = None
        self.has_state = self.has_controls = False
        self._bound = None
        payload = (_field([n, m, interior, rule], (4,), "<u4"),
                   _field([gravity, dry, cfl, minimum, maximum], (5,)),
                   _field(sites, (n, 9)), _field(coverage, (n,), "<u4"),
                   _field(endpoints, (m, 3), "<u4"), _field(geometry, (m, 6)),
                   _field(metric, (2*interior,)))
        self._start(payload, **options)

    def set_maximum_substep(self, seconds):
        """Cap only the fast mesh clock without changing the outer synchronisation."""
        if not self.settings.get("leaf_fast_cap"):
            raise RuntimeError("Update the signed mesh worker for fast-step control")
        if (not self.subcycle or isinstance(seconds, (bool, np.bool_))
                or not np.isfinite(seconds) or seconds <= 0. or seconds < self._minimum_dt):
            raise ValueError("A positive finite maximum substep and a subcycle mask are required")
        self._call(f"fast-cap {float(seconds)!r}")
        self.maximum_substep = float(seconds)

    def _send(self, command, values, *, out=None):
        try:
            self._child.stdin.write(command)
            for value in values:
                if value.size:
                    self._child.stdin.write(memoryview(value).cast("B"))
            self._child.stdin.flush()
            if out is None:
                return self._receive()
        except BaseException:
            self.close()
            raise
        # The worker has rolled back a failed observation window. Keep
        # the connection alive for the prior ledger and the next request.
        return self._receive(out)

    def set_controls(self, rates, kinds, values):
        count = self.m-self.interior
        arrays = (_field(rates, (self.n, 2)), _field(kinds, (count,), "<u4"), _field(values, (count,)))
        if np.any(arrays[0] < 0.) or not np.isin(arrays[1], (1, 2, 3, 4, 5)).all():
            raise ValueError("Invalid local sources or boundary types")
        self._send(b"controls\n", arrays)
        self.has_controls = True
        self._bound = None

    def set_state(self, q, totals):
        water = _field(q, (self.n, 3))
        ledger = _field(totals, (self.n, 4))
        if np.any(water[:, 0] < 0.):
            raise ValueError("Negative local depth")
        if self.settings.get("leaf_separate_state"):
            self._send(b"state-fields\n", (water, ledger))
        else:
            self._send(b"state\n", (np.column_stack((water, ledger)),))
        self.has_state = True

    _separate_fields = False

    def separate_fields(self):
        """Request (conservative, totals) views for a solver with two host arrays."""
        if not self.settings.get("leaf_separate_fields"):
            raise RuntimeError("This worker requires interleaved state replies")
        self._call("separate-fields")
        self._separate_fields = True

    def _accepted_fields(self, reply, start):
        values = reply[start:start+7*self.n]
        if self._separate_fields:
            water = values[:3*self.n].reshape(self.n, 3)
            fields = water, values[3*self.n:].reshape(self.n, 4)
            depth = water[:, 0]
        else:
            fields = values.reshape(self.n, 7)
            depth = fields[:, 0]
        if not np.isfinite(reply).all() or depth.min() < 0.:
            self.close()
            raise ArithmeticError("Invalid accepted leaf state")
        return fields

    def advance(self, duration, limit, *, sparse, one=False, fixed=False):
        if not self.has_state or not self.has_controls:
            raise ValueError("Bind local hydraulic state and forcing first")
        if not np.isfinite(duration) or duration <= 0 or not 1 <= operator.index(limit) < 2**53:
            raise ValueError("Invalid local interval")
        self._check_support(sparse)
        auto = self.auto_switch and not one
        mode = 2 if auto else int(bool(sparse))
        command = (f"advance {float(duration)!r} {int(limit)} {mode} "
                   f"{int(bool(one))} {int(bool(fixed))}")
        offset = self._report_size + 3*int(auto)
        reply = np.empty(offset+(11 if one else 7)*self.n, dtype="<f8")
        try:
            self._call(command, out=reply)
        except RuntimeError:
            if not self._rollback:
                self.close()
            raise
        fields = self._accepted_fields(reply, offset)
        stats = self._report(reply[:offset], auto)
        exchange = reply[offset+7*self.n:].reshape(self.n, 4) if one else None
        return stats, fields, exchange

    def advance_gauges(self, durations, gauges, limit, *, sparse):
        """Sample signed-grid fields at successive common times in one transaction."""
        self._check_support(sparse)
        if not self.settings.get("leaf_gauges"):
            raise RuntimeError("Update GPU Execution for signed-grid gauge histories")
        if not self.has_state or not self.has_controls:
            raise ValueError("Bind local hydraulic state and forcing first")
        rows = len(durations)
        times = _field(durations, (rows,))
        if not 1 <= rows <= 65536 or np.any(times <= 0.) or not 1 <= operator.index(limit) < 2**53:
            raise ValueError("Invalid local observation windows")
        planes = ("depth", "hu", "hv", "rain", "infiltration", "boundary_inflow",
                  "boundary_outflow", "volume")
        offsets = []
        for name, nodes in gauges:
            index = planes.index(name)
            ids = _field(nodes, (len(nodes),), "<u4")
            if len(ids) == 0 or ids.max() >= (self.m if name == "volume" else self.n):
                raise ValueError("Invalid leaf gauge indices")
            offsets.append(ids + index*self.n)
        width = sum(ids.size for ids in offsets)
        if width == 0 or rows*width > 8_388_608:
            raise ValueError("Expected between one and 8,388,608 samples")
        mode = 2 if self.auto_switch else int(bool(sparse))
        command = f"gauges {rows} {width} {int(limit)} {mode}\n"
        size = self._report_size + 3*int(self.auto_switch)
        reply = np.empty(rows*(size+width)+7*self.n, dtype="<f8")
        self._send(command.encode(), (times, np.concatenate(offsets)), out=reply)
        fields = self._accepted_fields(reply, reply.size-7*self.n-width)
        # The final sample follows the full checkpoint mirror.
        prior = reply[:(rows-1)*(size+width)].reshape(rows-1, size+width)
        last = reply[(rows-1)*(size+width):rows*(size+width)-width]
        reports = np.vstack((prior[:, :size], last))
        samples = np.vstack((prior[:, size:], reply[-width:]))
        summary = reports.sum(axis=0)
        if getattr(self, "hierarchy", None) is not None:
            summary[11] = reports[:, 11].max()
        if self.auto_switch:
            summary[-2:] = last[-2:]
        stats = self._report(summary, self.auto_switch)
        if self.auto_switch:
            begin = 0
            elapsed = 0.
            steps = 0
            for report in reports:
                end = begin + int(report[-3])
                for event in stats["schedules"][begin:end]:
                    event["step"] += steps
                    event["elapsed_s"] += elapsed
                begin = end
                steps += int(report[1])
                elapsed += report[0]
        stats.update(gauges=samples, window_steps=reports[:, 1].astype(np.int64),
                     window_seconds=reports[:, 7].copy())
        return stats, fields, None

    def _report(self, reply, auto):
        offset = len(reply)
        stats = dict(cuda_graph=False, duration_s=float(reply[0]),
                     steps=int(reply[1]), rejected_cfl_trials=int(reply[2]), cells=int(reply[3]),
                     faces=int(reply[4]), rebuilds=int(reply[5]), list_s=float(reply[6]),
                     loop_seconds=float(reply[7]))
        stats.update(self._details(reply))
        if auto:
            count = int(reply[offset-3])
            events = self._call("schedules", out=np.empty((count, 4), dtype="<f8"))
            stats.update(active_cells=int(reply[offset-2]), active_faces=int(reply[offset-1]),
                         packs=stats["rebuilds"], schedules=[
                dict(mode=_METHODS[int(kind)], step=int(step),
                     elapsed_s=float(elapsed), list_cells=int(size))
                for kind, step, elapsed, size in events
            ])
        return stats

    def face_volumes(self):
        return self._call("volume", out=np.empty(self.m, dtype="<f8"))

    @classmethod
    def from_floodwarp(cls, solver, **options):
        """Bind the model's exact integer-tick reconstruction and signed graph."""
        c, f, g = solver.cells, solver.faces, solver._geometry
        sites = np.column_stack((c.bed.numpy(), c.roughness.numpy(), c.area.numpy(),
                                 g.width.numpy(), g.skew.numpy()))
        endpoints = np.column_stack((f.conn.left.numpy()+1, f.conn.right.numpy()+1, f.axis.numpy()))
        geometry = np.column_stack((f.geometry.numpy(), g.offset.numpy()))
        plan = cls(**options, sites=sites, coverage=g.complete.numpy(), endpoints=endpoints,
                   geometry=geometry, metric=g.metric.numpy(), interior=solver.graph.m, rule=solver._rule,
                   gravity=solver.gravity, dry=solver.dry_depth, cfl=solver.cfl,
                   minimum=solver.minimum_dt, maximum=solver.maximum_dt)
        try:
            plan.set_state(c.q.numpy(), c.totals.numpy())
            plan.bind_forcing(solver)
            return plan
        except BaseException:
            plan.close()
            raise

    def bind_forcing(self, solver):
        c, f = solver.cells, solver.faces
        # Public CPU-backed fields can be edited in place. Compare values
        # against owned copies, including the boundary type and its level.
        fields = (c.rain.numpy(), c.infil.numpy(), f.kind.numpy()[self.interior:],
                  f.boundary_value.numpy())
        old = self._bound
        changed = tuple(old is None or not np.array_equal(field, old[i])
                        for i, field in enumerate(fields))
        if not any(changed):
            return
        if self._plane_updates:
            mask = int(changed[0]) + 2*int(changed[1]) + 4*int(any(changed[2:]))
            arrays = []
            for i in (0, 1):
                if changed[i]:
                    rate = _field(fields[i], (self.n,))
                    if np.any(rate < 0.):
                        raise ValueError("Negative local source rate")
                    arrays.append(rate)
            if mask & 4:
                size = (self.m-self.interior,)
                arrays.extend((_field(fields[2], size, "<u4"), _field(fields[3], size)))
            self._send(f"planes {mask}\n".encode(), arrays)
            self.has_controls = True
        else:
            self.set_controls(np.column_stack(fields[:2]), fields[2], fields[3])
        self._bound = tuple(field.copy() if changed[i] else old[i]
                            for i, field in enumerate(fields))

    _action_planes = ("depth", "hu", "hv", "bed", "manning", "rain", "infil", "boundary")

    def record_observations(self, durations, groups, *, limit=1000000):
        """Reserve this worker for single-rate fixed-clock trials from the current state."""
        if not self.settings.get("leaf_actions"):
            raise RuntimeError("Prepare a signed-grid action worker before recording observations")
        if self.subcycle or not self.has_state or not self.has_controls:
            raise ValueError("Bind a single-rate leaf model")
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
        if self._capacity and (limit > self._capacity[0] or samples > self._capacity[1]):
            raise ValueError("Observation request exceeds the prepared action workspace")
        line = f"trajectory {count} {samples} {int(limit)}\n"
        raw = self._send(line.encode(), (times, np.array(sizes, dtype="<u4"), np.concatenate(ids)))
        data = np.frombuffer(raw, dtype="<f8")
        extra = 3 if self.settings.get("leaf_pressure_actions") else 0
        if len(data) < 4 or len(data) != 4+extra+count+samples+int(data[0]) or not np.isfinite(data).all():
            self.close()
            raise RuntimeError("Invalid local trajectory")
        self._sample_count = samples
        end = 4+count+samples
        result = dict(steps=int(data[0]), rejected_cfl_trials=int(data[1]), loop_seconds=float(data[2]),
                      action_bytes=int(data[3]), stops=data[4:4+count].astype(np.int64),
                      predictions=data[4+count:end], clock=data[end:len(data)-extra])
        if extra:
            self._pressure_stats(result, data[-3:])
        return result

    def _planes(self, fields):
        parts = [np.array([len(fields)], dtype="<u4")]
        for name, value in fields.items():
            slot = self._action_planes.index(name)
            size = self.m-self.interior if name == "boundary" else self.n
            parts.extend((np.array([slot], dtype="<u4"), _field(value, (size,))))
        return parts

    def fixed_action(self, *, controls=None, direction=None, seed=None, checkpoints=0, gradients=None):
        """Apply the resident map, its tangent or its transpose at replacement controls."""
        count = getattr(self, "_sample_count", 0)
        if not count or self.closed:
            raise RuntimeError("Record observations before applying local actions")
        if direction is not None and seed is not None:
            raise ValueError("Supply either a tangent direction or adjoint weights")
        if isinstance(checkpoints, bool) or not 0 <= operator.index(checkpoints) <= 32:
            raise ValueError("Invalid local checkpoint budget")
        names = self._action_planes
        selected = names
        mask = ""
        if gradients is not None:
            requested = set(gradients)
            if seed is None or not requested or not requested.issubset(names):
                raise ValueError("Select known control planes for a reverse action")
            selected = tuple(name for name in names if name in requested)
            if selected != names and self.settings.get("leaf_selected_gradients"):
                mask = " " + str(sum(1 << names.index(name) for name in selected))
                names = selected
        frames = self._planes({} if controls is None else controls)
        action = "replay"
        length = count
        if direction is not None:
            action = "jvp"
            frames.extend(self._planes(direction))
        if seed is not None:
            action = "vjp"
            length = sum(self.m-self.interior if name == "boundary" else self.n for name in names)
            frames.append(_field(seed, (count,)))
        capacity = self.settings.get("leaf_history", 0)
        header = 5 if capacity else 3
        if self.settings.get("leaf_pressure_actions"):
            header += 3
        reply = np.empty(length+header, dtype="<f8")
        self._send(f"leaf-{action} {int(checkpoints)}{mask}\n".encode(), frames, out=reply)
        if not np.isfinite(reply).all():
            raise ArithmeticError("Nonfinite local action")
        stats = dict(replay_steps=int(reply[0]), seconds=float(reply[1]), action_bytes=int(reply[2]))
        if capacity:
            stats.update(tape_steps=capacity, hydraulic_batches=int(reply[3]), retained_steps=int(reply[4]))
        if self.settings.get("leaf_pressure_actions"):
            self._pressure_stats(stats, reply[5:8])
        values = reply[header:]
        if seed is None:
            return stats, values
        grad = {}
        for j, name in enumerate(names):
            if name in selected:
                grad[name] = values[j*self.n:] if name == "boundary" else values[j*self.n:(j+1)*self.n]
        return stats, grad


class LeafSurface(_Leaf):
    """Direct Vulkan signed-face Hancock execution in the finite-volume worker."""

    supports_local_actions = True
    supports_pressure_actions = True
    supports_sparse_pressure = True
    supports_subcycles = True
    supports_face_prediction = True
    supports_measured_switching = True
    _report_size = 9
    _rollback = True

    @classmethod
    def from_floodwarp(cls, solver, **options):
        policy = getattr(solver, "switch_policy", "hydraulic")
        if policy == "measured" and not solver.auto_switch:
            raise ValueError("Measured scheduling requires automatic switching")
        options["policy"] = policy
        if solver.implicit_gravity:
            options["hierarchy"] = solver._pressure.mg
        if solver._subcycle is not None:
            mask = np.zeros(solver.grid.n, dtype="<i4")
            mask[solver._subcycle.cells.numpy()] = 1
            options["fast"] = mask
            options["predictor"] = getattr(solver, "subcycle_predictor", "cell")
        plan = super().from_floodwarp(solver, **options)
        plan.auto_switch = solver.auto_switch
        return plan

    def _start(self, payload, *, hierarchy=None, fast=None, predictor="cell", policy="hydraulic",
               action_capacity=None):
        if policy not in ("hydraulic", "measured") or (policy == "measured" and hierarchy is None):
            raise ValueError("Invalid local switching policy")
        self.policy = policy
        if predictor not in ("cell", "face") or (predictor == "face" and fast is None):
            raise ValueError("Invalid local subcycle predictor")
        self.predictor = predictor
        self.hierarchy = None
        command = "--surface-leaf"
        self.pressure = hierarchy is not None
        self.subcycle = fast is not None
        if hierarchy is not None:
            command = "--surface-leaf-pressure"
            levels = hierarchy.levels
            self.hierarchy = len(levels)
            self.pressure_rows = hierarchy.ids.size
            arrays = [[len(levels)]]
            for level in levels:
                arrays.append([level.area.size, level.weight.size])
            arrays.extend((hierarchy.ids.numpy(), hierarchy.faces.numpy()))
            for j, level in enumerate(levels):
                arrays.extend((level.offsets.numpy(), level.column.numpy(), level.edge.numpy()))
                if j < len(hierarchy.transfers):
                    t = hierarchy.transfers[j]
                    arrays.extend((t.parent.numpy(), t.start.numpy(), t.children.numpy(),
                                   [t.contributors.size], t.first.numpy(), t.contributors.numpy()))
            maps = np.concatenate(arrays).astype("<i4")
            payload += (np.array([maps.size], dtype="<u4"), maps)
            self._report_size += 3
        if action_capacity is not None:
            steps, samples = action_capacity
            if (self.subcycle or not 1 <= operator.index(steps) <= 2**24
                    or not 1 <= operator.index(samples) <= 2**20):
                raise ValueError("Expected single-rate local action dimensions")
            self._capacity = steps, samples
            command = "--surface-leaf-pressure-actions" if self.pressure else "--surface-leaf-actions"
            payload += (np.array(self._capacity, dtype="<u4"),)
        self.fast = 0
        if fast is not None:
            if hierarchy is None:
                payload += (np.zeros(1, dtype="<u4"),)
            payload += (_field(fast, (self.n,), "<u4"),)
            command = "--surface-leaf-cycle"
            self.fast = int(np.count_nonzero(fast))
            self._report_size += 2
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        self._open([binary, command, "-"], env=dict(os.environ, DW_VK_REPLY_TIMINGS="1"))
        self.settings = json.loads(self._send(b"", payload))
        if self.settings.get("leaf_version") != 1:
            self.close()
            raise RuntimeError("Unsupported signed leaf worker")
        self._plane_updates = self.settings.get("control_planes", False)
        if policy == "measured":
            self._send(b"measure-methods\n", ())
        if predictor == "face":
            self._send(b"predict-substeps\n", ())

    def _check_support(self, sparse):
        if sparse and self.pressure and not self.settings.get("leaf_sparse_pressure"):
            raise RuntimeError("Update the direct Vulkan worker for compact single-rate pressure")

    def undo_interval(self):
        """Restore the water, totals and signed face ledger from before the last advance."""
        if not self.settings.get("leaf_undo"):
            raise RuntimeError("Update the direct Vulkan worker for local interval undo")
        self._call("undo")

    def _pressure_stats(self, result, counters):
        result.update(pressure_rows=self.pressure_rows, pressure_levels=self.hierarchy,
                      pressure_solves=int(counters[0]), pressure_iterations=int(counters[1]),
                      pressure_max_residual_ratio=float(counters[2]))

    def _details(self, reply):
        result = dict(backend="direct_vulkan", adapter=self.settings["device"], host_state_syncs=int(reply[8]))
        if self.auto_switch:
            result.update(switch_policy=self.policy)
            if self.policy == "measured":
                timings = np.frombuffer(self._call("samples"), dtype="<f8").reshape(-1, 8)
                result["method_samples"] = [
                    dict(mode=_METHODS[int(kind)], steps=int(steps), duration_s=float(dt),
                         wall_s=float(wall), rejected_cfl_trials=int(rejected),
                         substeps=int(inner), rejected_substeps=int(retries),
                         pressure_iterations=int(iterations))
                    for kind, steps, dt, wall, rejected, inner, retries, iterations in timings
                ]
        if self.hierarchy is not None:
            self._pressure_stats(result, reply[9:12])
        if self.fast:
            result.update(subcycle_predictor=self.predictor, maximum_substep=self.maximum_substep,
                          subcycle_cells=self.fast, substeps=int(reply[self._report_size-2]),
                          rejected_substeps=int(reply[self._report_size-1]))
        return result
