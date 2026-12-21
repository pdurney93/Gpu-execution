# SPDX-License-Identifier: AGPL-3.0-only
"""Run the original RichardsWarp packed V-cycle and check it against Warp CPU.

The fixed experiment setup and acceptance quantities follow RichardsWarp's
validation/nmpfa_reuse/{cases,measure,packed,verify}.py (AGPL-3.0).
The operators, nonlinear solver, time integration, inputs and water-table
calculation are imported from the upstream checkout.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import warp as wp
import richardswarp
from cases import build, source
from verify import water_table
from richardswarp.fv.boundaries import FaceBoundary, FVBoundaryConditions
from richardswarp.fv3d.materials import Material3D, Materials3D
from richardswarp.fv3d.nmpfa import WarpNmpfaSystem
from richardswarp.fv3d.nmpfa_session import WarpNmpfaSession
from richardswarp.fv3d.physical_accuracy import PhysicalAccuracy
from richardswarp.fv3d.terrain_grid import TerrainGrid
from host_timing import Measurement

CASES = {
    "slope": ("convertible", "100k", "steady", 0),
    "flat": ("convertible", "100k", "steady", 0),
    "seasonal": ("seasonal", "100k", "be", 4),
    "pumping": ("pumping", "100k", "fixed_bdf2", 20),
    "million": ("convertible", "1m", "steady", 0),
}
STEADY = dict(maximum_cell_rate_per_day=1.e-8, maximum_cell_flux_m3_day=1.e-6,
              maximum_global_flux_m3_day=1.e-5, maximum_wall_s=604800,
              maximum_iterations=100, linear_backend="native")


def prepare(name, device):
    case, size, scheme, steps = CASES[name]
    g = build(case, size)
    surface = np.full((g.ny, g.nx), 10.)
    if name != "flat":
        x, y = g.x[0], g.y[0]
        relief = .025*(x-80) + 1.2*np.sin(np.pi*x/80)*np.cos(np.pi*y/80)
        surface += relief
        g.z += relief
    grid = TerrainGrid(nx=g.nx, ny=g.ny, nz=g.nz, dx=g.dx, dy=g.dy,
                       zeta_faces=np.linspace(0, 10, g.nz+1), surface_elevation_m=surface)
    laws = {}
    for key, (kh, kv) in enumerate(g.laws):
        laws[key] = Material3D(theta_s=.36, theta_r=.06, alpha=1.2, n=2., k_rel_min=1.e-10,
                               k_s_x=kh, k_s_y=kh, k_s_z=kv, specific_storage=1.e-5)
    materials = Materials3D(grid=grid, laws=laws, material_id=g.labels)
    bcs = FVBoundaryConditions(bottom=FaceBoundary(kind="dirichlet", head=g.basal))
    system = WarpNmpfaSystem(grid=grid, materials=materials, bcs=bcs,
                             source_rate=source(g, 0, steps), device=device)
    p = (g.initial-g.z).ravel()
    system.load_state(pressure=p, pressure_old=p)
    dt = 365 / max(1, steps)
    session = WarpNmpfaSession(
        system=system, grid=grid, physical_accuracy=PhysicalAccuracy(1.e-7, 1.e-5, 1.e-6, 1.e-6, 1.e-6),
        timestepping=dict(initial_dt_days=dt, maximum_dt_days=dt, minimum_dt_days=dt),
        mutable_sources=bool(steps), newton_options={},
        time_scheme="bdf2" if scheme == "fixed_bdf2" else "backward_euler")
    return g, system, session, dt


def reference(args):
    # Use the original measurement, including its compiler-event log and
    # native acceptance criteria. Add contention measurements inside the
    # solver calls only. measure imports Warp's private compiler interface.
    import measure

    case, size, scheme, steps = CASES[args.case]
    timings = []
    original = measure.WarpNmpfaSession

    class MeasuredSession(original):
        def timed(self, method, **options):
            pc = self.newton.preconditioner
            assert pc.coarse_operator == "packed" and pc.smoothing_relaxation == "red_black_lines"
            timer = Measurement()
            result = method(**options)
            wp.synchronize_device("cpu")
            interval = timer.finish("cpu")
            interval["hierarchy_columns"] = [int(level.columns) for level in pc.levels]
            timings.append(interval)
            return result

        def initialize_steady(self, **options):
            return self.timed(super().initialize_steady, **options)

        def advance(self, **options):
            return self.timed(super().advance, **options)

    if hasattr(wp, "device_stats"):
        raise RuntimeError("reference needs upstream Warp CPU")
    measure.WarpNmpfaSession = MeasuredSession
    try:
        report = measure.run("cpu", "default", case, size, scheme, steps, args.output, terrain=args.case != "flat")
    finally:
        measure.WarpNmpfaSession = original
    with (args.output/"timing.json").open("x") as stream:
        json.dump(timings, stream, allow_nan=False, indent=2)
    if report["status"] != "solved":
        raise RuntimeError(report.get("error", "Warp CPU solve failed"))
    assert report["coarse_operator"] == "packed" and len(timings) == max(steps, 1)


def interval(g, session, case, steps, i, dt):
    if not steps:
        info = session.initialize_steady(**STEADY)
        assert info["physical_accuracy_met"]
    else:
        if i and (case == "seasonal" or i == steps//2):
            session.set_source_rate(values=source(g, i, steps),
                                    history_policy="preserve_if_unchanged" if case == "seasonal" else "restart")
        info = session.advance(duration_s=dt*86400)
        assert info["requested_accuracy_met"] and info["dts_days"] == [dt]
    return info


def summarize(info, steps, columns):
    work = info["convergence"] if steps else [info]
    linear = [entry for v in work for entry in v["linear_history"]]
    cycles = [entry["preconditioner"] for entry in linear]
    assert cycles and all(c["coarse_operator"] == "packed" and
                          c["smoothing_relaxation"] == "red_black_lines" and
                          c["hierarchy_columns"] == columns and c["endpoint_mobility"] for c in cycles)
    row = dict(newton=sum(v["iterations"] for v in work), krylov=info["krylov_iterations"],
               matvecs=sum(v["matvecs"] for v in linear),
               accepted=len(info.get("dts_days", [])), rejected=len(info.get("rejected_steps", [])),
               bdf2=info.get("accepted_bdf2_steps", 0),
               defect=info["independent_request_water_budget_m3"] if steps else info["steady_balance_m3_day"],
               storage=info["storage_change_m3"],
               volume_out=info["boundary_water_m3"] if steps else info["exterior_water_m3"],
               operator_s=sum(v["operator_seconds"] for v in linear),
               mg_setup_s=sum(c["setup_seconds"] for c in cycles),
               mg_apply_s=sum(c["application_seconds"] for c in cycles),
               graph_launches=sum(c["graph_launches"] for c in cycles),
               applications=sum(c["applications"] for c in cycles))
    assert np.isfinite(list(row.values())).all() and abs(row["defect"]) <= 1.e-5
    assert row["applications"] > 0
    return row


def source_digest():
    # Same source set as validation/nmpfa_reuse/measure.py. Keep this
    # outside the timer and refuse a stale control even on an uncommitted tree.
    root = Path(richardswarp.__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for path in sorted((root/"richardswarp").rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def compare(folder, report, g, fields):
    ref = json.loads((folder/"result.json").read_text())
    for key in ("case", "size", "scheme", "steps", "coarse_operator", "active_cells"):
        assert ref[key] == report[key], key
    assert ref["status"] == "solved" and ref["device"] == "cpu" and ref["profile"] == "default"
    assert bool(ref.get("terrain_range_m")) == report["terrain"]
    assert ref["cached_geometry"] == report["cached_geometry"] and ref["cached_tangent"] == report["cached_tangent"]
    assert not ref["resident_forcing"]
    report["source_digest"] = source_digest()
    assert report["source_digest"] == ref["source_digest"], "upstream source changed since reference"
    report["reference_revision"] = ref["revision"]
    for launch in report["setup_trace"] + report["trace"]:
        assert launch["source_commit"] == ref["revision"], "reference and bridge revision differ"
    report["iteration_differences"] = []
    for i, (a, b) in enumerate(zip(report["intervals"], ref["intervals"], strict=True)):
        info = json.loads((folder/f"step{i:04}.json").read_text())
        work = info["convergence"] if report["steps"] else [info]
        cycles = [entry["preconditioner"] for v in work for entry in v["linear_history"]]
        assert cycles and all(c["hierarchy_columns"] == report["hierarchy_columns"] and
                              c["smoothing_relaxation"] == report["smoother"] and
                              c["coarse_operator"] == "packed" and c["endpoint_mobility"] for c in cycles)
        assert np.isfinite(b["defect"]) and abs(b["defect"]) <= 1.e-5
        a["defect_difference"] = a["defect"] - b["defect"]
        report["iteration_differences"].append({k: a[k]-b[k] for k in ("newton", "krylov", "matvecs")})
        for key in ("accepted", "rejected", "bdf2"):
            assert a[key] == b[key], key
        for key in ("storage", "volume_out"):
            assert abs(a[key]-b[key]) <= 2.e-5, key
    report["matched_iterations"] = all(not any(row.values()) for row in report["iteration_differences"])
    with np.load(folder/"fields.npz", allow_pickle=False) as ref_fields:
        errors = {}
        for key, data in fields.items():
            original = ref_fields[key]
            assert original.dtype == data.dtype and original.shape == data.shape and np.isfinite(original).all()
            errors[key] = float(np.max(np.abs(data-original)))
        np.testing.assert_allclose(fields["boundary_flux"], ref_fields["boundary_flux"],
                                   atol=1.e-7, rtol=1.e-8, equal_nan=False)
        errors["water_table"] = float(np.max(np.abs(water_table(g, fields["head"])-water_table(g, ref_fields["head"]))))
    report["max_errors"] = errors
    assert np.isfinite(list(errors.values())).all()
    assert max(errors["head"], errors["water_table"]) <= 1.e-7, errors


def solve(args, report):
    case, size, scheme, steps = CASES[args.case]
    if not hasattr(wp, "device_stats"):
        raise RuntimeError("converted solve needs the generated extension")
    device = args.method
    start = time.perf_counter()
    wp.init()
    dev = wp.get_device(device)
    report["before_setup"] = wp.device_stats(device)
    wp.start_kernel_trace(device, timing=args.profile)
    try:
        timer = Measurement()
        g, system, session, dt = prepare(args.case, dev)
        wp.synchronize_device(dev)
        report["setup_timing"] = timer.finish(device)
        report["after_setup"] = wp.device_stats(device)
    finally:
        report["setup_trace"] = wp.stop_kernel_trace()
    assert report["setup_trace"] and all(t["execution_mode"] in ("standard", "checked_parallel") and
                                         t["completed"] and t["device"] == device for t in report["setup_trace"])
    pc = session.newton.preconditioner
    assert pc.coarse_operator == "packed" and pc.smoothing_relaxation == "red_black_lines"
    columns = [int(level.columns) for level in pc.levels]
    report.update(terrain=args.case != "flat", case=case, size=size, scheme=scheme, steps=steps, method=args.method, profile=args.profile,
                  setup_wall=time.perf_counter()-start, coarse_operator=pc.coarse_operator,
                  smoother=pc.smoothing_relaxation, hierarchy_columns=columns, active_cells=system.cells,
                  compact_flat_donor=bool(getattr(system, "_compact_flat_donor", False)),
                  cached_geometry=system._donor_geometry is not None, cached_tangent=system._donor_tangent is not None,
                  peak_numerical_bytes=session.newton.linear.total_numerical_peak_bytes, intervals=[])
    print(device, report["active_cells"], report["coarse_operator"], report["smoother"], columns, flush=True)
    wp.start_kernel_trace(device, timing=args.profile)
    try:
        for i in range(max(1, steps)):
            before = wp.device_stats(device)
            timer = Measurement()
            info = interval(g, session, case, steps, i, dt)
            wp.synchronize_device(dev)
            timing = timer.finish(device)
            row = summarize(info, steps, columns)
            row["solve_timing"] = timing
            after = wp.device_stats(device)
            row["counters"] = {k: after[k]-v for k, v in before.items() if k not in ("peak_bytes", "allocated_bytes")}
            report["intervals"].append(row)
            print(i, timing["wall_s"], row["krylov"], row["defect"], flush=True)
    finally:
        report["trace"] = wp.stop_kernel_trace()
    report["end_to_end_s"] = time.perf_counter()-start
    fields = dict(head=system.state.pressure.numpy().reshape(g.shape)+g.z,
                  boundary_flux=system.state.boundary_flux.numpy())
    assert all(np.isfinite(x).all() for x in fields.values())
    trace = report["trace"]
    assert trace and all(t["execution_mode"] in ("standard", "checked_parallel") and
                         t["completed"] and t["device"] == device for t in trace)
    active = {t["name"] for t in trace if t["launches"] and "nmpfa_packed" in t["module"]}
    assert {"relax", "prolong", "restrict"} <= active, active
    report["packed_kernels"] = sorted(active)
    report["device_stats"] = wp.device_stats(device)
    validation_start = time.perf_counter()
    compare(args.reference, report, g, fields)
    report["validation_s"] = time.perf_counter()-validation_start
    report["status"] = "solved"


def run(args, report):
    start = time.perf_counter()
    if args.warmup:
        # Exercise every steady or transient specialization on a disposable
        # session. Keep the device and its pipelines. Never carry a head,
        # nonlinear history or Krylov workspace into the measured run.
        warmup = dict(status="failed")
        report["warmup"] = warmup
        solve(args, warmup)
        gc.collect()
        wp.synchronize_device(args.method)
        report["warmup_s"] = time.perf_counter()-start
    report["warmed"] = args.warmup
    solve(args, report)
    if args.warmup:
        assert report["hierarchy_columns"] == warmup["hierarchy_columns"]
        for first, second in zip(warmup["intervals"], report["intervals"], strict=True):
            for key in ("newton", "krylov", "matvecs", "accepted", "rejected", "bdf2"):
                assert first[key] == second[key], key
    report["full_run_s"] = time.perf_counter()-start


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("method")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--warmup", action="store_true", help="validate a disposable full converted solve first")
    options = parser.parse_args()
    if options.method != "reference" and options.reference is None:
        parser.error("converted runs require --reference")
    if not __debug__:
        parser.error("acceptance requires assertions")
    if options.method in ("reference", "cpu") and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    options.output.mkdir()
    if options.method == "reference":
        reference(options)
        raise SystemExit(0)
    result = dict(status="failed")
    try:
        run(options, result)
    finally:
        result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with (options.output/"result.json").open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
