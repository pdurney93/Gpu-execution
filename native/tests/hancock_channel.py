# SPDX-License-Identifier: AGPL-3.0-only
"""Original FloodWarp channel, initial flow from the reservoir across a dry floodplain."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import warp as wp
from validation.hancock_channel import CELL_SIZE, PEAKS_MM_H, channel, fingerprint, rainfall

from host_timing import Measurement, launch_policy


def run(device, label):
    converted = label != "reference"
    assert converted == hasattr(wp, "device_stats")
    nx, ny = map(int, os.getenv("WARP_HANCOCK_GRID", "128x80").split("x"))
    if min(nx, ny) < 8 or nx * ny > 2**31 - 1:
        raise ValueError("Invalid channel dimensions")
    precision = os.getenv("WARP_HANCOCK_MANNING", "fp64")
    if precision not in ("fp32_power", "fp64"):
        raise ValueError("Choose fp32_power or fp64 Manning power")
    layout = os.getenv("WARP_HANCOCK_LAYOUT", "dense")
    if layout not in ("dense", "sparse", "dynamic", "tiles", "hybrid"):
        raise ValueError("Choose dense, sparse, dynamic, tiles or hybrid scheduling")
    storms = os.getenv("WARP_HANCOCK_STORMS", "0")
    if storms not in ("0", "1"):
        raise ValueError("WARP_HANCOCK_STORMS must be 0 or 1")
    storms = storms == "1"
    # Follow validation.hancock_channel.compare, including the dry intervals.
    period = 120.
    intervals = [(3., "initial")]
    if storms:
        intervals = []
        for pulse, phase in enumerate(("film", "wet", "film"), start=1):
            intervals.append((period*pulse-30., "base" if pulse == 1 else "recovery"))
            intervals.append((period*pulse, phase))
        intervals.append(((len(PEAKS_MM_H)+1)*period, "recovery"))
    scenario = f"hancock-channel-{nx}x{ny}-{precision}"
    if storms:
        scenario += "-storms"
    dense = scenario
    if layout != "dense":
        scenario += f"-{layout}"
    case = scenario + "-" + label

    def counters():
        return wp.device_stats(device) if converted else {}

    def change(before):
        after = counters()
        return {k: after[k]-v for k, v in before.items() if k not in ("allocated_bytes", "peak_bytes")}

    start = time.perf_counter()
    solver, river = channel(nx=nx, ny=ny, mode=layout, device=device, manning_precision=precision)
    initial = solver.capture_state()
    wp.synchronize_device(device)
    built = time.perf_counter()

    def restore():
        for name, values in initial["arrays"].items():
            solver._fields[name].assign(values)
        solver.time, solver.steps = initial["time"], initial["steps"]
        solver.ctrl.assign(initial["control"])
        if solver._tiles is not None:
            solver._tiles.previous.fill_(1)
        wp.synchronize_device(device)

    # Follow the upstream warm-up and in-place restore protocol.
    warm = solver.run_device_loop(duration=1., use_cuda_graph=False)
    restore()
    ready = time.perf_counter()
    runs = []
    trace = []
    previous_inflow = 0.
    fingerprints = []
    for stop, phase in intervals:
        duration = stop - solver.time
        policy = launch_policy(wp, device)
        if converted:
            wp.start_kernel_trace(device)
        try:
            before = counters()
            timer = Measurement()
            stats = solver.run_device_loop(duration=duration, use_cuda_graph=False)
            wp.synchronize_device(device)
            timing = timer.finish(device)
            counts = change(before)
        finally:
            if converted:
                trace.extend(wp.stop_kernel_trace())
        end = time.perf_counter()
        if policy:
            adjusted = launch_policy(wp, device)["adjusted_launches"]
            policy["adjusted_launches"] = adjusted - policy["adjusted_launches"]
        water = solver.cumulative_accounting()
        diagnostics = solver.execution_diagnostics()
        if layout in ("tiles", "hybrid"):
            assert diagnostics["execution"] == "hancock_" + layout
        assert solver.execution_mode == layout and solver.compact_step
        assert np.isfinite(list(water.values())).all()
        assert abs(water["residual"]) <= 1.e-9 * max(1., solver.initial_volume)
        assert water["boundary_inflow"] > previous_inflow and water["boundary_outflow"] > 0.
        previous_inflow = water["boundary_inflow"]
        assert stats["graph_capture_seconds"] == 0.
        if storms:
            floodplain = solver.get_water_depth()[~river]
            assert np.isfinite(floodplain).all() and floodplain.min() >= 0.
            fingerprints.append(fingerprint(solver))
        runs.append(dict(layout=layout, solve_timing=timing, duration_s=duration, phase=phase,
                         steps=stats["steps"], rejected=int(stats["rejected_cfl_trials"]),
                         counters=counts, tuning=policy, scheduling=diagnostics, water=water,
                         compilation_s=stats["compilation_seconds"], loop_s=stats["loop_seconds"],
                         host_state_syncs=stats.get("host_state_syncs"),
                         graph_capture_s=stats["graph_capture_seconds"]))
    if storms:
        times, rates = rainfall(period_s=period)
        expected_rain = np.trapezoid(rates, times) * nx * ny * CELL_SIZE**2
        np.testing.assert_allclose(water["rain"], expected_rain, rtol=1.e-12, atol=1.e-10)
    steps = sum(row["steps"] for row in runs)
    rejected = sum(row["rejected"] for row in runs)
    fields = dict(state=solver.get_conservative_state().copy(), peak=solver.get_max_water_depth(),
                  infiltration=solver.cumulative_infiltration_m(),
                  steps=np.array([steps, rejected]),
                  time=np.array(solver.time))
    fields.update(solver.get_cumulative_face_volumes())
    errors = {}
    scope = ("480 seconds with three storms, infiltration and recovery" if storms else
             "Three seconds of adaptive Hancock flow with reservoir inflow and an open outlet")
    report = dict(device=device, scenario=scenario, level="model", trace=trace,
                  steps=steps, rejected_cfl_trials=rejected, duration_s=intervals[-1][0],
                  scope=scope, fingerprints=fingerprints,
                  precision=solver.numerical_precision(), construction_and_upload_s=built-start,
                  warmup_and_restore_s=ready-built, warmup_compilation_s=warm["compilation_seconds"],
                  runs=runs, water=water, validated=False, max_errors=errors,
                  counters=counters(), process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  end_to_end_s=end-start)
    try:
        assert np.isfinite(list(water.values())).all()
        assert abs(water["residual"]) <= 1.e-9 * max(1., solver.initial_volume)
        assert water["boundary_inflow"] > 0. and water["boundary_outflow"] > 0.
        assert all(np.isfinite(x).all() for x in fields.values())
        assert fields["state"][:, :, 0].min() >= 0. and river.any()
        oracle = Path(scenario + ".npz")
        if storms and layout != "dense" and not converted:
            baseline = json.loads(Path(dense + "-reference.json").read_text())
            assert baseline["validated"] and fingerprints == baseline["fingerprints"]
        if converted:
            assert trace and all(row["launches"] > 0 and row["completed"] and row["device"] == device
                                 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            if layout == "dynamic":
                assert any(row["name"] == "schedule_faces" for row in trace)
            with np.load(oracle) as expected:
                assert set(fields) == set(expected.files)
                for key, value in fields.items():
                    ref = expected[key]
                    assert value.shape == ref.shape and value.dtype == ref.dtype
                    assert np.isfinite(ref).all()
                    if value.dtype.kind == "f":
                        errors[key] = float(np.max(np.abs(value-ref), initial=0.))
                        np.testing.assert_allclose(value, ref, rtol=2.e-13, atol=2.e-14,
                                                   equal_nan=False, err_msg=key)
                    else:
                        np.testing.assert_array_equal(value, ref, err_msg=key)
        else:
            with oracle.open("xb") as stream:
                np.savez(stream, **fields)
        if os.getenv("WARP_HANCOCK_PROFILE") == "1":
            # The diagnostic run is separate. Synchronising each launch
            # perturbs scheduling and cannot supply the whole-solver time.
            restore()
            calls = defaultdict(Counter)
            launch = wp.launch

            def profile(*args, **kwargs):
                kernel = kwargs["kernel"] if "kernel" in kwargs else args[0]
                row = calls[kernel.key.split(".")[-1]]
                prior = counters()
                wall = time.perf_counter_ns()
                cpu = time.process_time_ns()
                result = launch(*args, **kwargs)
                wp.synchronize_device(device)
                row["process_cpu_ns"] += time.process_time_ns()-cpu
                row["wall_ns"] += time.perf_counter_ns()-wall
                row["calls"] += 1
                row.update(change(prior))
                return result

            wp.launch = profile
            try:
                for stop, phase in intervals:
                    solver.run_device_loop(duration=stop-solver.time, use_cuda_graph=False)
                wp.synchronize_device(device)
            finally:
                wp.launch = launch
            np.testing.assert_array_equal(solver.get_conservative_state(), fields["state"])
            report["synchronized_launches"] = calls
        report["validated"] = True
    finally:
        with Path(case+".json").open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
    print(case, steps, sum(row["solve_timing"]["wall_s"] for row in runs), max(errors.values(), default=0.), flush=True)


run(*sys.argv[1:])
