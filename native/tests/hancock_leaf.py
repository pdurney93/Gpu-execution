# SPDX-License-Identifier: AGPL-3.0-only
"""Compare identical upstream quadtree methods, including the full crest segments."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import time

import numpy as np
import warp as wp
from benchmarks import floodplain_crest as study
from host_timing import Measurement, launch_policy


def initial(args, case, table, identity):
    if args.phase == "crest":
        peak = int(np.argmax(table[:, 3]))
        np.testing.assert_array_equal(table[peak, 2:], table[peak+1, 2:])
        start = args.reference / "start.npz"
        if args.device != "reference" and not start.is_file():
            raise FileNotFoundError("The matched Warp initial checkpoint is required")
        q = study.initial_state(case, table, peak, "cpu", start, identity)
        return q, table[peak], study.SEGMENTS, 3.
    if args.phase == "switch":
        from benchmarks.floodplain_switching import hydrograph

        phases = hydrograph(table)
        return (np.column_stack((case.depth, case.hu, case.hv)), phases,
                tuple(segment[1] for segment in phases), 8.)
    record = 0
    if args.phase == "minor":
        record = np.flatnonzero(table[:, 1] == 102 * study.flood.HOUR).item()
    return np.column_stack((case.depth, case.hu, case.hv)), table[record], (study.flood.PERIOD,), 8.


def verify(report, args, state, interval, ordinal):
    root = args.reference
    if args.phase != "crest":
        root = root / args.phase
    path = root / f"{args.method}_{int(interval['end_s'])}.npz"
    if args.device == "reference":
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, q=state, initial=report["initial_q_sha256"])
        return
    oracle = json.loads((root / f"{args.method}.json").read_text())
    for key in ("inputs", "method", "initial_q_sha256"):
        assert oracle[key] == report[key], key
    if args.phase == "switch":
        assert oracle["hydrograph_sha256"] == report["hydrograph_sha256"]
    reference = oracle["intervals"][ordinal]
    for key in ("name", "end_s", "duration_s", "steps", "active_cells", "active_faces", "packs",
                "subcycle_cells", "substeps", "pressure_levels", "pressure_rows",
                "pressure_solves", "pressure_iterations"):
        assert interval.get(key) == reference.get(key), (key, interval.get(key), reference.get(key))
    with np.load(path, allow_pickle=False) as control:
        assert str(control["initial"]) == report["initial_q_sha256"]
        expected = control["q"]
        assert state.dtype == expected.dtype == np.float64 and expected.shape == state.shape
        assert np.isfinite(expected).all()
        interval["max_errors_h_hu_hv"] = np.abs(expected-state).max(axis=0).tolist()
        np.testing.assert_allclose(state, expected, rtol=2.e-13, atol=2.e-14, equal_nan=False)


def run(args, report):
    engine = args.device != "reference"
    assert engine == hasattr(wp, "device_stats")
    device = args.device if engine else "cpu"
    start = time.perf_counter()
    case, table = study.flood.read_case(study.CASE)
    identity = study.flood.input_id(study.CASE)
    q, record, segments, warm = initial(args, case, table, identity)
    assert q.dtype == np.float64 and np.isfinite(q).all()
    report.update(inputs=identity, initial_q_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                  cells=len(q), input_s=time.perf_counter()-start)
    built = time.perf_counter()
    model = case.solver(device, integration=args.method)
    switching = args.phase == "switch"
    if switching:
        np.testing.assert_array_equal(model.get_conservative_state(), q)
        report["hydrograph_sha256"] = hashlib.sha256(json.dumps(record).encode()).hexdigest()
    else:
        study._set_state(model, q)
        study._forcing(model, case, record)
    sparse = not switching and args.method == "explicit" and record[3] == 0
    wp.synchronize_device(device)
    ready = time.perf_counter()
    report.update(adapter=wp.get_device(model.device).name, sparse=bool(sparse),
                  construction_and_upload_s=ready-built, warmup_duration_s=warm)
    if switching:
        for _, _, discharge, rain in record[:2]:
            study._forcing(model, case, (0, 0, discharge, rain))
            model.run_device_loop(duration=warm, sparse=args.method == "explicit" and rain == 0)
            model._restore_previous_state(0., 0)
    else:
        model.run_device_loop(duration=warm, sparse=sparse)
        model._restore_previous_state(0., 0)
    np.testing.assert_array_equal(model.get_conservative_state(), q)
    assert not model.cells.totals.numpy().any()
    wp.synchronize_device(device)
    report["warmup_and_restore_s"] = time.perf_counter()-ready
    inflow = rainfall = 0.
    for ordinal, duration in enumerate(segments):
        if switching:
            name, _, discharge, rain = record[ordinal]
            study._forcing(model, case, (0, 0, discharge, rain))
            sparse = args.method == "explicit" and rain == 0
            inflow += duration*discharge
            rainfall += duration*rain*case.grid.areas.sum()/3.6e6
            wp.synchronize_device(device)
        if engine:
            before = wp.device_stats(device)
            wp.start_kernel_trace(device, timing=args.profile)
        timer = Measurement()
        try:
            stats = model.run_device_loop(duration=duration, sparse=sparse)
            wp.synchronize_device(device)
            timing = timer.finish(device)
        finally:
            if engine:
                trace = wp.stop_kernel_trace()
        interval = dict(end_s=model.time, **stats, timing=timing)
        report["intervals"].append(interval)
        if engine:
            after = wp.device_stats(device)
            interval["counters"] = {k: after[k]-v for k, v in before.items()
                                    if k not in ("peak_bytes", "allocated_bytes")}
            interval["peak_bytes"] = after["peak_bytes"]
            interval["trace"] = trace
            interval["tuning"] = launch_policy(wp, device)
            assert trace and all(t["device"] == device and t["completed"] and
                                 t["execution_mode"] in ("standard", "checked_parallel") for t in trace)
        state = model.get_conservative_state()
        budget = model.cumulative_accounting()
        interval["water_m3"] = budget
        interval["sparse"] = bool(sparse)
        if switching:
            interval["name"] = name
            np.testing.assert_allclose([budget["boundary_inflow"], budget["rain"]],
                                       [inflow, rainfall], rtol=1.e-8, atol=1.e-6, equal_nan=False)
        assert model.time == sum(segments[:ordinal+1])
        assert np.isfinite(state).all() and state[:, 0].min() >= 0.
        assert np.isfinite(list(budget.values())).all() and abs(budget["residual"]) <= 1.e-4
        verify(report, args, state, interval, ordinal)
        print(args.phase, args.method, interval["steps"], timing, flush=True)
    report["end_to_end_with_verification_s"] = time.perf_counter()-start
    report["validated"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("device")
    parser.add_argument("phase", choices=("base", "minor", "crest", "switch"))
    parser.add_argument("method", choices=study.METHODS)
    parser.add_argument("--profile", action="store_true")
    options = parser.parse_args()
    if not re.fullmatch(r"reference|cpu|vulkan-software|vulkan:[0-9]+", options.device):
        parser.error("choose reference, cpu, vulkan-software or vulkan:N")
    if not __debug__:
        parser.error("acceptance requires assertions")
    folder = options.reference if options.phase == "crest" else options.reference / options.phase
    folder.mkdir(parents=True, exist_ok=True)
    tag = options.method
    if options.device != "reference":
        tag += f"-{options.device}"
    result = dict(phase=options.phase, method=options.method, device=options.device,
                  profiled=options.profile, validated=False, intervals=[])
    with (folder / f"{tag}.json").open("x") as output:
        try:
            run(options, result)
        finally:
            result["maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(result, output, indent=2, allow_nan=False)
