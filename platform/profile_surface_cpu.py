# SPDX-License-Identifier: AGPL-3.0-only
"""Profile explicit hydraulics and dry-region scheduling on CPU only."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from time import perf_counter

import numpy as np

from gpu_execution.surface_cpu import CpuSurface


def report(model, seconds, tag, expected=None):
    started = perf_counter()
    with model as plan:
        stats = plan.run(seconds, statistics=True)
        finished = perf_counter()
        q = plan.get_conservative_state()
        fluxes = plan.get_cumulative_face_volumes()
        read = perf_counter()
        record = dict(case=tag, **plan.metrics(), **plan.settings,
                      seconds=seconds, loop=stats["solve_s"], wall=finished-started, read=read-finished,
                      residual=stats["balance_error_m3"], steps=stats["steps"],
                      rejected=stats["rejected_cfl_trials"], mode=plan.mode)
        assert np.isfinite(q).all() and q[..., 0].min() >= 0
        actual = q, fluxes["qx"], fluxes["qy"]
        if expected is not None:
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        print("measurement", json.dumps(record), flush=True)
        return actual


def channels():
    # Fully active walls bound a coherent wet reach at fixed elevations.
    for nx, ny, fractions in ((512, 256, (2, 25, 50, 75, 90, 100)),
                              (1024, 512, (2, 50, 100)), (1024, 1024, (2, 100)), (2048, 1024, (2,))):
        y, x = np.indices((ny, nx))
        for percent in fractions:
            wet = abs(2*y+1-ny) <= ny*percent/100
            options = dict(dx=2., dy=2., maximum_dt=.1, bed_elevation=np.where(wet, 0., 3.),
                           depth=np.where(wet, 1.2+.015*np.cos(np.pi*(x+.5)/nx), 0.),
                           manning_n=.03, threads=4, fp32_power=True)
            tag = f"{nx}x{ny}-{percent}%"
            control = report(CpuSurface(**options, execution_mode="dense"), 1., tag)
            report(CpuSurface(**options, execution_mode="compact"), 1., tag, control)
            del control


def occupancy():
    """Measure the schedule crossover for coherent channel widths on a full raster."""
    y, x = np.indices((512, 1024))
    for percent in (64, 80, 90, 95, 98):
        wet = abs(2*y+1-512) <= 512*percent/100
        opts = dict(dx=2., dy=2., maximum_dt=.1, bed_elevation=np.where(wet, 0., 3.),
                    depth=np.where(wet, 1.2+.015*np.cos(np.pi*(x+.5)/1024), 0.),
                    manning_n=.03, threads=4, fp32_power=True)
        tag = f"width-{percent}"
        ref = report(CpuSurface(**opts, execution_mode="dense"), 3., tag)
        for mode in ("compact", "auto"):
            report(CpuSurface(**opts, execution_mode=mode), 3., tag, ref)


def after_rain(control):
    """Enter the dense schedule during a shower, then drain the upper banks."""
    y, x = np.indices((512, 1024))
    wet = abs(2*y+1-512) <= 512*.64
    options = dict(dx=2., dy=2., maximum_dt=.1, bed_elevation=np.where(wet, 0., 3.),
                   depth=np.where(wet, 1.2+.015*np.cos(np.pi*(x+.5)/1024), 0.),
                   rainfall=([0., .1, 4.], [.0001, 0., 0.]), infiltration=np.where(wet, 0., .0002),
                   manning_n=.03, threads=4, fp32_power=True)
    with select_worker(control):
        state = report(CpuSurface(**options, execution_mode="auto"), 4., "rain-control")
    report(CpuSurface(**options, execution_mode="auto"), 4., "rain-candidate", state)
    report(CpuSurface(**options, execution_mode="compact"), 4., "rain-compact", state)


def lateral_support(control):
    """A winding reach, scattered basins and a wet front on the same 524,288 cells."""
    y, x = np.indices((512, 1024))
    middle = 480 + 152*np.sin(2.*np.pi*y/512.)
    winding = abs(x-middle) < 11.
    ponds = ((x % 256)-94)**2 + ((y % 128)-51)**2 < 16**2
    front = ((x-449)**2+(y-207)**2 < 58**2) | ((x-189)**2+(y-360)**2 < 41**2)
    for name, wet in (("bends", winding), ("ponds", ponds), ("spreading", front)):
        options = dict(dx=2., dy=2., maximum_dt=.1,
                       bed_elevation=np.zeros_like(x, dtype=float) if name == "spreading" else np.where(wet, 0., 3.),
                       depth=np.where(wet, 1.2+.015*np.cos(np.pi*(y+.5)/512.), 0.),
                       manning_n=.03, threads=4, fp32_power=True)
        print("occupancy", name, float(wet.mean()), flush=True)
        expected = report(CpuSurface(**options, execution_mode="dense"), 3., name+"-dense")
        for label, binary in (("control", control), ("candidate", None)):
            with select_worker(binary):
                report(CpuSurface(**options, execution_mode="compact"), 3., name+"-"+label, expected)
        report(CpuSurface(**options, execution_mode="auto"), 3., name+"-auto", expected)


def gravity_run(state, threads, method, name):
    with CpuSurface.from_floodwarp(state, execution_mode="dense", threads=threads,
                                   pressure_solver=method) as plan:
        stats = plan.run(8., statistics=True)
        stats["dt_histogram"] = stats["dt_histogram"].tolist()
        assert stats["pressure_steps"] > 0 and stats["pressure_residual_fraction"]**2 <= 1.01
        row = dict(label=name, cells=int(np.prod(plan.shape)), threads=threads,
                   solver=method, report=stats, metrics=plan.metrics(), memory=plan.settings["allocated_bytes"])
        print("basin", json.dumps(row), flush=True)
        q = plan.get_conservative_state()
        v = plan.get_cumulative_face_volumes()
        return q, v["qx"], v["qy"]


def pressure(control):
    """Compare the total hydraulic loop, including assembly, reductions and correction."""
    from validation.warp_default import basin, raster

    for nx, ny in ((256, 128), (512, 256), (1024, 512)):
        solver = raster(**basin(nx, ny), implicit_gravity=True, local_switching=False,
                        explicit_maximum_dt=2.)
        state = solver.capture_state()
        os.environ["SURFACE_CPU_BIN"] = str(control)
        try:
            baseline = gravity_run(state, 4, "pcg", "control")
        finally:
            del os.environ["SURFACE_CPU_BIN"]
        current = gravity_run(state, 4, "pcg", "candidate")
        serial = gravity_run(state, 1, "pcg", "candidate")
        polynomial = gravity_run(state, 4, "chebyshev", "candidate")
        for previous, parallel, one, other in zip(baseline, current, serial, polynomial, strict=True):
            np.testing.assert_array_equal(parallel, one)
            np.testing.assert_array_equal(parallel, previous)
            np.testing.assert_allclose(parallel, other, atol=1.e-8, rtol=1.e-8)



def pressure_fit(control):
    """Measure the shared twelve-step pressure fit with one public root."""
    from benchmarks.rust_inverse import pressure
    from examples.orton_bradley.rust_calibration import scipy_fit

    for label in ("control", "candidate"):
        with select_worker(control if label == "control" else None):
            result = pressure(scipy_fit, 3, fixed_clock=True)
            rows = result["evaluations"]
            last = rows[-1]
            if label == "control":
                parameters = result["final"]
                objectives = result["history"]
            else:
                np.testing.assert_array_equal(parameters, result["final"])
                np.testing.assert_array_equal(objectives, result["history"])
                assert last["diagnostics"]["reverse_replay_steps"] == 12
            stats = dict(label=label, fit_s=result["fit_s"], mean=result["mean_seconds"],
                         median={k: float(np.median([row[k] for row in rows])) for k in result["mean_seconds"]},
                         history=result["history"], held=last["held_rms"], diagnostics=last["diagnostics"])
            print("pressure fit", json.dumps(stats), flush=True)


def front_actions():
    """Resolve every cell and face across a wet front, dry sources and a trial rebind."""
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 2, 2) for y in range(0, 16, 2) for x in range(0, 8, 2)]
    leaves.extend((x, y, 1, 1) for y in range(16) for x in range(8, 60))
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    model = create_local_solver(grid, device="rust:cpu", solver_method="hancock", maximum_dt=.018,
                                bed_elevation=.0001*y, manning_n=.023+.0001*x)
    with model:
        model.set_water_depth(np.where(x < 8, .4+.001*y, 0.))
        model.set_source_rates(rain=np.where((x > 42) & (y > 12), .001, 0.),
                               infil=np.where(y > 8, .0003, 0.))
        model.set_boundary_inflow(side="west", discharge_m3_s=.03)
        model.set_boundary_normal_depth(side="east", friction_slope=.003)
        rng = np.random.default_rng(7015)
        steps = [.018, .054, .09]
        rows = [(field, np.arange(grid.n)) for field in ("depth", "hu", "hv", "rain", "infiltration",
                "boundary_inflow", "boundary_outflow", "bed")]
        rows.append(("volume", np.arange(model.faces.axis.size)))
        results = []
        with LeafSurface.from_floodwarp(model, threads=4) as plan:
            out = plan.record_observations(steps, [rows]*len(steps))
            seed = rng.normal(size=out["predictions"].size)
            params = ("depth", "hu", "hv", "rain", "infil", "bed", "manning")
            direction = {key: rng.normal(size=grid.n) for key in params}
            direction["boundary"] = rng.normal(size=plan.m-plan.interior)
            for changes in ({}, {"rain": np.full(grid.n, .0005)}, {}):
                _, samples = plan.fixed_action(controls=changes)
                if not changes:
                    np.testing.assert_array_equal(samples, out["predictions"])
                _, tangent = plan.fixed_action(controls=changes, direction=direction)
                _, grad = plan.fixed_action(controls=changes, seed=seed, checkpoints=2)
                lhs = tangent @ seed
                rhs = sum(grad[key] @ direction[key] for key in direction)
                np.testing.assert_allclose(lhs, rhs, rtol=1.e-11, atol=1.e-11)
                results.extend([samples, tangent, *[grad[key] for key in direction]])
    return results


def river_actions(control, *, contraction=False):
    """Compare the same four-checkpoint action on the actual dry floodplain."""
    from benchmarks.rust_local_actions import measure

    os.environ["SURFACE_CPU_BIN"] = str(control)
    try:
        reference = measure()
        fields = front_actions()
    finally:
        del os.environ["SURFACE_CPU_BIN"]
    candidate = measure()
    error = 0.
    for observed, expected in zip(front_actions(), fields, strict=True):
        np.testing.assert_allclose(observed, expected, rtol=1.e-12, atol=1.e-12)
        error = max(error, float(np.max(np.abs(observed-expected))))
    print("front action max error", error, flush=True)
    print("river result", json.dumps(dict(control=reference, candidate=candidate)), flush=True)
    for name in ("gauges", "active", "identity", "gradient_norm", "forecast", "prediction_norm", "tangent_norm", "direct", "projected"):
        if contraction and name == "gradient_norm":
            assert candidate[name].keys() == reference[name].keys()
            for key in candidate[name]:
                np.testing.assert_allclose(candidate[name][key], reference[name][key], rtol=1.e-12, atol=1.e-12)
        elif contraction and name == "projected":
            np.testing.assert_allclose(candidate[name], reference[name], rtol=1.e-12, atol=1.e-12)
        else:
            assert candidate[name] == reference[name], name
    for action in ("reverse", "replay", "tangent"):
        key = "replay_steps"
        assert reference["diagnostics"][action][key] == candidate["diagnostics"][action][key]


def channel(control):
    """Pair explicit sparse commits, full-window readbacks and resident gauges."""
    from benchmarks import floodplain_six_weeks as flood
    from benchmarks.floodplain_crest import CASE, _forcing

    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    wet = np.flatnonzero(case.depth > .001)
    nodes = wet[np.linspace(0, len(wet)-1, 64, dtype=int)]
    gauges = [("depth", nodes), ("hu", nodes)]
    times = np.arange(20., 901., 20.)
    print("mesh input", flood.input_id(CASE), flush=True)
    reference = {}
    for label in ("control", "candidate"):
        if label == "control":
            os.environ["SURFACE_CPU_BIN"] = str(control)
        try:
            for mode in ("single", "windows", "gauges"):
                with case.solver("rust:cpu", integration="auto") as solver:
                    _forcing(solver, case, table[0])
                    settings = solver.prepare()
                    assert settings["threads"] == 4
                    split = solver._plan.settings.get("leaf_separate_fields", False)
                    if split and not solver._plan._separate_fields:
                        solver._plan.separate_fields()
                    worker = solver._plan
                    setup_traffic = worker.take_transfers()
                    started = perf_counter()
                    if mode == "gauges":
                        row = solver.run_gauges(times=times, gauges=gauges)
                        rows = [row]
                        samples = row["gauges"]
                    else:
                        rows = []
                        samples = []
                        for time in (times if mode == "windows" else times[-1:]):
                            rows.append(solver.run_device_loop(duration=float(time)-solver.time))
                            q = solver.cells.q.numpy()
                            samples.append(np.r_[q[nodes, 0], q[nodes, 1]])
                    elapsed = perf_counter()-started
                    traffic = worker.take_transfers()
                    state = solver.get_conservative_state().copy()
                    totals = solver.cells.totals.numpy().copy()
                    faces = solver.get_interval_face_volumes().copy()
                    fields = (state, totals, faces, np.array(samples))
                    if label == "control":
                        reference[mode] = fields
                    else:
                        for actual, expected in zip(fields, reference[mode], strict=True):
                            np.testing.assert_array_equal(actual, expected)
                    if mode == "gauges":
                        for j in (0, 1, 3):
                            np.testing.assert_array_equal(fields[j], reference["windows"][j])
                    stats = {k: sum(row[k] for row in rows) for k in (
                        "steps", "rejected_cfl_trials", "pressure_solves", "list_s", "rebuilds",
                        "cells", "faces", "loop_seconds", "setup_seconds")}
                    residual = solver.cumulative_accounting()["residual"]
                    assert abs(residual) < 1.e-4
                    undo_s = 0.
                    if label == "candidate" and mode == "windows" and worker.settings.get("leaf_undo"):
                        worker.take_transfers()
                        begin = perf_counter()
                        worker.undo_interval()
                        undo_s = perf_counter()-begin
                        assert worker.take_transfers()["bulk_upload_bytes"] == 0
                        previous = worker.face_volumes().copy()
                        with np.testing.assert_raises_regex(RuntimeError, "local interval rolled back"):
                            worker.advance(20., 1, sparse=False)
                        np.testing.assert_array_equal(worker.face_volumes(), previous)
                        _, (q, ledger), _ = worker.advance(20., 1000, sparse=False)
                        np.testing.assert_array_equal(q, state)
                        np.testing.assert_array_equal(ledger, totals)
                        np.testing.assert_array_equal(worker.face_volumes(), faces)
                    print("channel result", json.dumps(dict(label=label, mode=mode, split=split,
                          setup_traffic=setup_traffic, interval_traffic=traffic, undo_s=undo_s,
                          wall_s=elapsed, residual_m3=residual, **stats)), flush=True)
        finally:
            if label == "control":
                del os.environ["SURFACE_CPU_BIN"]


def refined(control):
    """Compare installed and control workers on the original refined channel."""
    from benchmarks import floodplain_six_weeks as flood
    from benchmarks.floodplain_crest import CASE, _forcing
    from benchmarks.floodplain_switching import hydrograph

    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    base, crest, _, recession = hydrograph(table)[:4]
    print("mesh input", flood.input_id(CASE), flush=True)
    with case.solver("rust:cpu") as spin:
        _forcing(spin, case, (0, 0, *base[2:]))
        spin.run_device_loop(duration=base[1], sparse=True)
        initial = spin.get_conservative_state().copy()
    for method in ("auto", "subcycled", "explicit"):
        reference = {}
        for label in ("control", "candidate"):
            if label == "control":
                os.environ["SURFACE_CPU_BIN"] = str(control)
            try:
                with case.solver("rust:cpu", integration=method) as solver:
                    solver.set_water_depth(initial[:, 0])
                    solver.set_momentum(hu=initial[:, 1], hv=initial[:, 2])
                    settings = solver.prepare()
                    assert settings["threads"] == 4
                    for name, duration, q, rain in (base, crest, recession):
                        seconds = min(duration, 60) if name == "recession" else duration
                        _forcing(solver, case, (0, 0, q, rain))
                        stats = solver.run_device_loop(duration=seconds, sparse=method=="explicit" and rain==0.)
                        state = (solver.get_conservative_state().copy(), solver.get_interval_face_volumes().copy(),
                                 solver.cells.totals.numpy().copy())
                        budget = solver.cumulative_accounting()
                        assert abs(budget["residual"]) < 1.e-4
                        work = {k: stats.get(k) for k in ("steps", "rejected_cfl_trials", "pressure_iterations",
                                                          "substeps", "rejected_substeps", "cells", "faces")}
                        if label == "control":
                            reference[name] = (work, state)
                        else:
                            assert work == reference[name][0]
                            for field, expected in zip(state, reference[name][1], strict=True):
                                np.testing.assert_array_equal(field, expected)
                        print("mesh result", json.dumps(dict(label=label, method=method, phase=name,
                              seconds=seconds, stats=stats, budget=budget)), flush=True)
            finally:
                if label == "control":
                    del os.environ["SURFACE_CPU_BIN"]


@contextmanager
def select_worker(control):
    """Use the supplied executable only for the duration of a control run."""
    previous = os.environ.get("SURFACE_CPU_BIN")
    if control:
        os.environ["SURFACE_CPU_BIN"] = str(control)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SURFACE_CPU_BIN", None)
        else:
            os.environ["SURFACE_CPU_BIN"] = previous


def projected_river(control, *, both_sparse=False):
    """Compare complete fields and fixed-clock actions using the same prepared mask."""
    from benchmarks import floodplain_six_weeks as flood
    from benchmarks.floodplain_crest import CASE, _forcing
    from gpu_execution.leaf_cpu import LeafSurface

    case, table = flood.read_case(CASE)
    assert case.grid.n == 304552
    wet = np.flatnonzero(case.depth > .01)
    ids = wet[np.linspace(0, len(wet)-1, 512, dtype=int)]
    print("mesh input", flood.input_id(CASE), flush=True)
    for label in ("control", "candidate"):
        worker = control if label == "control" else None
        with select_worker(worker), case.solver("rust:cpu", integration="single-packed") as model:
            _forcing(model, case, table[0])
            outlets = np.flatnonzero(model.faces.kind.numpy() == 5)
            gauges = [("depth", ids), ("hu", ids), ("volume", outlets)]
            with LeafSurface.from_floodwarp(model, threads=4) as plan:
                clock = np.full(45, 20.)
                started = perf_counter()
                stats, fields, _ = plan.advance_gauges(clock, gauges, 10000, sparse=both_sparse or worker is None)
                elapsed = perf_counter()-started
                volumes = plan.face_volumes()
                if worker:
                    expected, water, samples = fields, volumes, stats
                else:
                    np.testing.assert_array_equal(fields, expected)
                    np.testing.assert_array_equal(volumes, water)
                    np.testing.assert_array_equal(stats["gauges"], samples["gauges"])
                    for k in ("steps", "rejected_cfl_trials", "pressure_solves", "pressure_iterations"):
                        assert stats[k] == samples[k]
                    if both_sparse:
                        assert stats["cells"] == samples["cells"]
                    else:
                        assert stats["cells"] < .25*samples["cells"]
                assert stats["pressure_solves"] > 0 and stats["pressure_max_residual_ratio"]**2 <= 1.01
                report = {key: value for key, value in stats.items() if not isinstance(value, np.ndarray)}
                print("packed river", json.dumps(dict(label=label, wall_s=elapsed, **report)), flush=True)
            with LeafSurface.from_floodwarp(model, threads=4) as plan:
                sample = plan.record_observations([1.]*8, [gauges]*8)
                assert sample["pressure_solves"] > 0
                rng = np.random.default_rng(583219)
                direction = dict(manning=.005*rng.normal(size=case.grid.n))
                seed = rng.normal(size=sample["predictions"].size)
                start = perf_counter()
                replay, values = plan.fixed_action()
                forward = perf_counter()
                jvp, tangent = plan.fixed_action(direction=direction)
                middle = perf_counter()
                vjp, gradient = plan.fixed_action(seed=seed, checkpoints=3)
                finish = perf_counter()
                np.testing.assert_array_equal(values, sample["predictions"])
                lhs, rhs = seed @ tangent, gradient["manning"] @ direction["manning"]
                np.testing.assert_allclose(lhs, rhs, rtol=2.e-9, atol=2.e-10)
                if worker:
                    target = (values, tangent, gradient)
                else:
                    np.testing.assert_array_equal(values, target[0])
                    np.testing.assert_array_equal(tangent, target[1])
                    for key in gradient:
                        np.testing.assert_allclose(gradient[key], target[2][key], rtol=1.e-12, atol=1.e-12)
                print("packed actions", json.dumps(dict(label=label, n=len(values), dot=[float(lhs), float(rhs)],
                      record_loop_s=sample["loop_seconds"], replay_s=forward-start, tangent_s=middle-forward,
                      reverse_s=finish-middle, replay=replay, jvp=jvp, vjp=vjp)), flush=True)
                if plan.settings.get("leaf_forward_roots"):
                    for slots in (1, 3, 7):
                        start = perf_counter()
                        saved, output = plan.fixed_action(checkpoints=slots)
                        middle = perf_counter()
                        cached, result = plan.fixed_action(seed=seed, checkpoints=slots)
                        finish = perf_counter()
                        np.testing.assert_array_equal(output, values)
                        for key in gradient:
                            np.testing.assert_array_equal(result[key], gradient[key])
                        if slots == 7:
                            assert cached["replay_steps"] == sample["steps"]
                        print("river roots", json.dumps(dict(slots=slots, saved=saved, reverse=cached,
                              replay_s=middle-start, reverse_s=finish-middle)), flush=True)
                    # The same keys with different bits must also invalidate.
                    n = case.roughness.copy()
                    plan.fixed_action(controls=dict(manning=n), checkpoints=3)
                    n[ids[0]] *= 1.01
                    fresh, changed = plan.fixed_action(controls=dict(manning=n), seed=seed, checkpoints=3)
                    assert fresh["replay_steps"] == vjp["replay_steps"]
                    plan.fixed_action(controls=dict(manning=n), checkpoints=3)
                    hit, repeated = plan.fixed_action(controls=dict(manning=n), seed=seed, checkpoints=3)
                    assert hit["replay_steps"] < fresh["replay_steps"]
                    for key in changed:
                        np.testing.assert_array_equal(repeated[key], changed[key])


def pressure_start(control=None):
    """Compare packed solves on both builds or test warm initialisation."""
    from benchmarks import floodplain_six_weeks as flood
    from benchmarks.floodplain_crest import CASE, _forcing, _set_state
    from benchmarks.floodplain_switching import hydrograph

    case, table = flood.read_case(CASE)
    base, crest, _, recession = hydrograph(table)[:4]
    with case.solver("rust:cpu") as spin:
        _forcing(spin, case, (0,0,*base[2:]))
        spin.run_device_loop(duration=base[1], sparse=True)
        initial = spin.get_conservative_state().copy()
    for method in ("packed", "diagonal"):
        reference = {}
        for label in ("control", "candidate"):
            warm = control is None and label == "candidate"
            worker = control if label == "control" else None
            with select_worker(worker), case.solver("rust:cpu", integration=method) as solver:
                _set_state(solver, initial)
                solver.prepare()
                solver._plan.set_warm_pressure(warm)
                for name, seconds, flow, rain in (crest, recession):
                    seconds = min(seconds, 120)
                    _forcing(solver, case, (0,0,flow,rain))
                    stats = solver.run_device_loop(duration=seconds)
                    budget = solver.cumulative_accounting()
                    assert abs(budget["residual"]) < 1.e-4
                    assert stats["pressure_max_residual_ratio"]**2 <= 1.01
                    q = solver.get_conservative_state().copy()
                    volume = solver.get_interval_face_volumes().copy()
                    totals = solver.cells.totals.numpy().copy()
                    work = {key: stats[key] for key in ("steps", "substeps", "rejected_substeps",
                            "pressure_iterations", "pressure_solves", "pressure_max_residual_ratio")}
                    if label == "control":
                        reference[name] = (q, volume, totals, work)
                    old, faces, ledger, counts = reference[name]
                    if control is not None and label == "candidate":
                        np.testing.assert_array_equal(q, old)
                        np.testing.assert_array_equal(volume, faces)
                        np.testing.assert_array_equal(totals, ledger)
                        assert counts == work
                    print("initial guess", json.dumps(dict(method=method, phase=name, warm=warm, label=label,
                          stats=stats, budget=budget, maximum=np.max(abs(q-old), axis=0).tolist(),
                          rms=np.sqrt(np.mean((q-old)**2,axis=0)).tolist(),
                          face_max_m3=float(np.max(abs(faces-volume))))), flush=True)


def adjoint(directory, control):
    """Same control mapping, four accepted steps and 4,096 calibration gauges."""
    from examples.orton_bradley.rust_calibration import scipy_fit
    from examples.orton_bradley.spatial_adjoint import recover

    histories = []
    for label in ("control", "candidate"):
        if label == "control":
            os.environ["SURFACE_CPU_BIN"] = str(control)
        try:
            report = recover(directory, iterations=2, device="rust:cpu", optimizer=scipy_fit)
            rows = report["evaluations"]
            histories.append(report["history"])
            timing = {key: float(np.mean([item[key] for item in rows]))
                      for key in ("binding_s","forward_s","reverse_s","projection_s")}
            print("pullback", json.dumps(dict(label=label, evaluations=len(rows), average=timing,
                  timing=report)), flush=True)
        finally:
            if label == "control":
                del os.environ["SURFACE_CPU_BIN"]
    np.testing.assert_array_equal(histories[0], histories[1])


def series(directory, control, *, contraction=False, tape=False):
    """Compare full-grid pullbacks, including final flux and integrated volume seeds."""
    from examples.orton_bradley.run_model import build_model
    from floodwarp.hydraulic_adjoint import Observation

    expected = None
    control_budget = 8 if contraction or tape else 2
    variants = [("control", (control_budget,), 0, 1)]
    if tape:
        variants.extend([("quarter", (2,), 275, 4), ("full", (2,), 1100, 1)])
    else:
        variants.append(("candidate", (2, 8), 0, 1))
    for label, budgets, mib, stride in variants:
        config = dict(SURFACE_CPU_TAPE_MIB=str(mib), SURFACE_CPU_TAPE_STRIDE=str(stride))
        if label == "control":
            config["SURFACE_CPU_BIN"] = str(control)
        with patch.dict(os.environ, config):
            model = build_model(directory=directory, method="hancock", device="rust:cpu",
                                maximum_dt=.18, rainfall_start_s=86250., timestep_predictor="damped")
            with model.solver as solver:
                settings = solver.prepare(linearize=True)
                solver.run_device_loop(duration=30.)
                initial = solver.capture_device_state()
                active = np.flatnonzero(solver._fields["active"].numpy())
                coast = np.flatnonzero(solver._fields["types_y"].numpy() == 3)
                rng = np.random.default_rng(1395)
                nodes = rng.choice(active, size=5120, replace=False)
                times = [30.+.68*(k+1) for k in range(6)]
                observations = []
                for t in times:
                    for component in range(3):
                        observations.append(Observation(t, nodes, "q", component))
                    observations.append(Observation(t, nodes[:64], "flux_x"))
                    observations.append(Observation(t, coast, "volume_y"))
                for budget in budgets:
                    solver.restore_device_state(state=initial)
                    start = perf_counter()
                    with solver.record_trajectory(observations, checkpoint_budget=budget, linearize=True) as op:
                        forward = perf_counter()-start
                        weights = np.random.default_rng(101).normal(size=op.predictions.shape)
                        start = perf_counter()
                        grad = op.vjp(weights, fields=["manning", "f0", "rain_rates", "q", "bed"])
                        reverse = perf_counter()-start
                        grad["samples"] = op.predictions.copy()
                        if expected is None:
                            expected = grad
                        if contraction and label == "candidate" and budget == 2:
                            # Changing the order of a transpose contraction changes
                            # rounding. Check the entire gradient field against
                            # the previous Jacobian and require exact agreement
                            # between the two new checkpoint budgets.
                            np.testing.assert_array_equal(grad["samples"], expected["samples"])
                            errors = {}
                            for field, value in grad.items():
                                diff = np.linalg.norm(value - expected[field])
                                scale = np.linalg.norm(expected[field])
                                errors[field] = float(diff/max(1.e-30, scale))
                                assert errors[field] < 1.e-12
                            print("contraction", json.dumps(errors), flush=True)
                            expected = grad
                        for field, value in grad.items():
                            np.testing.assert_array_equal(value, expected[field], err_msg=field)
                        if mib:
                            assert settings["surface_tape_stride"] == stride
                            assert settings["surface_tape_bytes"] <= mib << 20
                            assert op.diagnostics["reverse_replay_steps"] == (24 if stride == 1 else 60)
                        size = solver._plan.metrics().get("checkpoint_bytes")
                        print("series", json.dumps(dict(label=label, budget=budget, forward_s=forward,
                              reverse_s=reverse, checkpoint_bytes=size, samples=len(weights),
                              tape_mib=mib, stride=stride, detail=op.diagnostics)), flush=True)


def long_clock():
    """Compare accepted tapes on the shared 192-cell multi-day channel."""
    from benchmarks.hancock_month import history

    for days, spatial, cases in (
        (4, False, [(0, 1), (16, 4), (64, 1)]),
        (4, True, [(0, 1), (64, 1)]),
        (42, False, [(64, 10), (640, 1)]),
    ):
        expected = None
        for mib, stride in cases:
            config = dict(SURFACE_CPU_TAPE_MIB=str(mib), SURFACE_CPU_TAPE_STRIDE=str(stride))
            with patch.dict(os.environ, config):
                record, grad = history("rust:cpu", days=days, weekly=days == 42, asymmetric=spatial,
                                       budget=6 if days == 42 else 8, verify=spatial and mib > 0)
            diagnostics = record["diagnostics"]
            if mib and stride == 1:
                assert diagnostics["reverse_replay_steps"] == 1440*days
            if expected is not None:
                np.testing.assert_array_equal(grad, expected)
            else:
                expected = grad.copy()
            print("long clock", json.dumps(dict(mib=mib, stride=stride, gradient=grad.tolist(), **record)), flush=True)


def compare(directory, control):
    """Use identical inputs, runner and Python stack for both release workers."""
    from examples.orton_bradley.rust_cpu import run
    output = Path("compare")
    output.mkdir()
    for seconds in (30, 180):
        os.environ["SURFACE_CPU_BIN"] = str(control)
        try:
            run(directory, seconds, 4, "dense", output)
        finally:
            del os.environ["SURFACE_CPU_BIN"]
        run(directory, seconds, 4, "dense", output)
        rows = (output/"timings.jsonl").read_text().splitlines()
        baseline, candidate = [json.loads(line) for line in rows[-2:]]
        assert baseline["matched_work"] and candidate["matched_work"]
        assert max(candidate["max_error"].values()) == 0.


def observation_history(control):
    """Compare one-scratch-slot pullbacks across a 96-step gauge history."""
    rng = np.random.default_rng(2297)
    y, x = np.indices((128, 512))
    depth = 1.+.015*np.cos(np.pi*(x+.5)/x.shape[1])
    opts = dict(bed_elevation=.002*np.sin(.05*y), dx=2., dy=2., depth=depth,
                hu=.1*depth, hv=.002*np.sin(.087*x), manning_n=.03, maximum_dt=1./32.,
                execution_mode="dense", linearize=True, fp32_power=False, threads=4)
    ids = np.unique(rng.integers(x.size, size=512))
    observations = []
    for stop in range(8, 97, 8):
        observations.append((stop, [(name, ids, rng.normal(size=ids.size))
                                    for name in ("depth", "hu", "volume_x")]))
    expected = {}
    for label in ("control", "candidate"):
        if label == "control":
            os.environ["SURFACE_CPU_BIN"] = str(control)
        try:
            with CpuSurface(**opts) as plan:
                root = plan.checkpoint()
                forward = plan.run(3., record_clock=True)
                clock = forward["schedule"]
                assert len(clock) == 96
                start = perf_counter()
                plan.begin_reverse()
                if label == "control":
                    calls = replayed = memory = 0
                    for i in range(len(observations)-1, -1, -1):
                        stop, rows = observations[i]
                        plan.seed_reverse(rows)
                        first = observations[i-1][0] if i else 0
                        report = plan.reverse_steps(root, clock[:stop], first=first, checkpoints=1)
                        calls += 1
                        replayed += report["replayed"]
                        memory = max(memory, report["allocated_bytes"])
                else:
                    report = plan.reverse_steps(root, clock, observations=observations, checkpoints=1)
                    calls = 1
                    replayed = report["replayed"]
                    memory = report["allocated_bytes"]
                elapsed = perf_counter()-start
                print("gauge history", json.dumps(dict(label=label, cells=x.size, steps=len(clock),
                      gauges=len(ids), groups=len(observations), forward_s=forward["solve_s"],
                      reverse_s=elapsed, calls=calls, replayed=replayed, bytes=memory)), flush=True)
                for name in ("depth", "bed", "hu", "hv", "manning", "rain", "infil"):
                    gradient = plan.gradient(name)
                    if label == "control":
                        expected[name] = gradient
                    else:
                        np.testing.assert_array_equal(gradient, expected[name])
        finally:
            if label == "control":
                del os.environ["SURFACE_CPU_BIN"]


def regimes(directory):
    """Separate layout cost from physical gravity selection on the matched clock."""
    from examples.orton_bradley.run_model import build_model

    for seconds in (30, 180):
        reference = None
        variants = (("dense", False), ("compact", False), ("auto", False), ("auto", True))
        if seconds == 180:
            variants = (("dense", False), ("auto", True))
        for mode, gravity in variants:
            started = perf_counter()
            model = build_model(directory=directory, method="hancock", device="rust:cpu", maximum_dt=1.,
                                rainfall_start_s=86250., timestep_predictor="damped", implicit_gravity=gravity)
            assert model.terrain.active.sum() == 559985
            with model.solver as solver:
                solver.configure_execution(mode=mode)
                constructed = perf_counter()
                setup = solver.prepare()
                prepared = perf_counter()
                reports = []
                for _ in range(3):
                    run = solver.run_device_loop(duration=seconds/3.)
                    reports.append(dict(steps=run["steps"], rejected=run["rejected_cfl_trials"],
                                        seconds=run["loop_seconds"], pressure_steps=run.get("pressure_steps", 0),
                                        **solver.execution_diagnostics()))
                loop = sum(row["seconds"] for row in reports)
                steps = sum(row["steps"] for row in reports)
                rejected = sum(row["rejected"] for row in reports)
                projected = sum(row["pressure_steps"] for row in reports)
                flux = solver.get_cumulative_face_volumes()
                outputs = (solver.get_conservative_state(), solver.get_max_water_depth(), flux["qx"], flux["qy"])
                if reference is None:
                    reference = outputs
                differences = [float(np.max(abs(v-w))) for v,w in zip(outputs, reference, strict=True)]
                print("regime", json.dumps(dict(seconds=seconds, mode=mode, gravity=gravity,
                      build_s=constructed-started, prepare_s=prepared-constructed, settings=setup,
                      steps=steps, rejected=rejected, projected=projected, loop_s=loop,
                      peak_m=float(outputs[1].max()), error=differences, intervals=reports)), flush=True)
                assert (steps, rejected) == (110 if seconds == 30 else 745, 1)
                assert projected == 0 and max(differences) == 0.


def orton(directory):
    from examples.orton_bradley.run_model import build_model
    model = build_model(directory=directory, method="hancock", device="rust:cpu", maximum_dt=1.,
                        rainfall_start_s=86250., timestep_predictor="damped")
    assert model.terrain.active.sum() == 559985
    with model.solver as solver:
        state = solver.capture_state()
    # A single output for compiler comparisons. Use the three-output
    # FloodWarp benchmark when comparing with the physical GPU results.
    plan = CpuSurface.from_floodwarp(state, execution_mode="dense", threads=4)
    report(plan, 30., "orton-single-output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--occupancy", action="store_true", help="time dense and compact near the crossover")
    parser.add_argument("--tape", action="store_true", help="measure multi-day and spatial checkpoint costs")
    parser.add_argument("--lateral", type=Path, help="compare sparse row-edge coverage")
    parser.add_argument("--orton", type=Path)
    parser.add_argument("--projected", type=Path, help="compare signed pressure work and actions")
    parser.add_argument("--matrix", type=Path, help="compare packed CPU pressure builds")
    parser.add_argument("--warm", action="store_true", help="profile pressure initialisation")
    parser.add_argument("--contraction", type=Path, help="compare two transpose factorizations")
    parser.add_argument("--series", type=Path, help="control worker for repeated samples")
    parser.add_argument("--adjoint", type=Path, help="control worker for spatial inverse runs")
    parser.add_argument("--compare", type=Path, help="path to the release control worker")
    parser.add_argument("--history", type=Path, help="release control worker for reverse histories")
    parser.add_argument("--regimes", action="store_true", help="time the layout and gravity policies")
    parser.add_argument("--signed", type=Path, help="compare signed-mesh face transposes")
    parser.add_argument("--channel", type=Path, help="pair 45-window baseflow runs")
    parser.add_argument("--refined", type=Path, help="release control worker for local mesh timing")
    parser.add_argument("--pressure", type=Path, help="release control worker for pressure profiling")
    args = parser.parse_args()
    if args.occupancy:
        occupancy()
    elif args.tape:
        long_clock()
        if args.series is not None:
            series(args.orton, args.series, tape=True)
    elif args.lateral is not None:
        lateral_support(args.lateral)
    elif args.projected is not None:
        projected_river(args.projected)
    elif args.matrix is not None:
        after_rain(args.matrix)
        pressure_start(args.matrix)
        projected_river(args.matrix, both_sparse=True)
    elif args.warm:
        pressure_start()
    elif args.contraction is not None:
        series(args.orton, args.contraction, contraction=True)
    elif args.history is not None:
        observation_history(args.history)
    elif args.regimes:
        regimes(args.orton)
    elif args.signed is not None:
        river_actions(args.signed, contraction=True)
        projected_river(args.signed, both_sparse=True)
        pressure_fit(args.signed)
    elif args.channel is not None:
        channel(args.channel)
        river_actions(args.channel)
        pressure_fit(args.channel)
    elif args.refined is not None:
        refined(args.refined)
    elif args.pressure is not None:
        pressure(args.pressure)
    elif args.series is not None:
        series(args.orton, args.series)
    elif args.adjoint is not None:
        adjoint(args.orton,args.adjoint)
    elif args.compare is not None:
        compare(args.orton, args.compare)
    elif args.orton is not None:
        orton(args.orton)
    else:
        channels()
