# SPDX-License-Identifier: AGPL-3.0-only
"""Use upstream Orton Bradley qualification inputs and Hancock solver."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import tempfile
import time

import numpy as np
import warp as wp
from validation.final_catchment_qualification import load_solver
from host_timing import Measurement, launch_policy


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(directory, path):
    from validation.fv2_orton_matrix import forcing_check, geometry, release_initial

    # Use the release DEM and source forcing, exactly as in the public
    # full-domain replay. Prepare the same NPZ schema as prepare_orton.
    state = release_initial(directory=directory)
    data, mapping = geometry(state=state, factor=2)
    dx = 2 * state["configuration"]["dx"]
    forcing = forcing_check(state=state, data=data, dx=dx)
    ny, nx = data["active"].shape
    config = dict(state["configuration"], nx=nx, ny=ny, dx=dx, dy=dx)
    files = ("inputs/manifest.json", "inputs/inputs_f64.bin", "inputs/roughness.asc",
             "outputs/orton_bradley_dem_5m.tif")
    provenance = dict(geometry=mapping, forcing=forcing,
                      sha256={name: digest(directory / name) for name in files})
    with path.open("xb") as stream:
        np.savez(stream, **data, times=state["rain_times"], rates=state["rain_rates"],
                 settings=json.dumps(config), provenance=json.dumps(provenance))
    return provenance


def build(args, device):
    solver, provenance = load_solver(source=args.source, method="hancock", execution=args.layout, device=device)
    assert solver.method_name == "fv1_hancock" and solver.limiter == "adaptive"
    assert solver.execution_mode == args.layout
    policy = solver.numerical_precision()
    assert policy["state_storage"] == "float64" and policy["face_flux"] == policy["predictor"] == "fp64"
    assert solver.manning_precision == "fp32_power"
    return solver, provenance


def measure(solver, device, duration, converted):
    if converted:
        before = wp.device_stats(device)
        wp.start_kernel_trace(device)
    timer = Measurement()
    try:
        stats = solver.run_device_loop(duration=float(duration), use_cuda_graph=True)
        wp.synchronize_device(device)
        interval = dict(timing=timer.finish(device))
    finally:
        if converted:
            trace = wp.stop_kernel_trace()
    if converted:
        after = wp.device_stats(device)
        assert trace and all(t["execution_mode"] in ("standard", "checked_parallel")
                             and t["device"] == device and t["completed"] for t in trace)
        interval.update(trace=trace, peak_bytes=after["peak_bytes"],
                        counters={k: after[k]-v for k, v in before.items()
                                  if k not in ("peak_bytes", "allocated_bytes")})
    for key in ("steps", "rejected_cfl_trials", "loop_seconds", "compilation_seconds",
                "cuda_graph", "host_state_syncs", "dt_min_s", "dt_max_s", "dt_rms_s"):
        if key in stats:
            interval[key] = stats[key]
    budget = solver.cumulative_accounting()
    assert np.isfinite(list(budget.values())).all()
    assert abs(budget["residual"]) <= 1.e-8 * max(1., budget["rain"] + budget["boundary_inflow"])
    interval.update(time_s=solver.time, budget=budget)
    return interval


def fields(solver):
    q = solver.get_conservative_state().copy()
    assert np.isfinite(q).all() and q[..., 0].min() >= 0
    values = dict(q=q, maximum=solver.get_max_water_depth().copy(),
                  infiltration=solver.cumulative_infiltration_m().copy())
    values.update(solver.get_cumulative_face_volumes())
    assert all(np.isfinite(x).all() for x in values.values())
    return values


def run(args, result):
    converted = args.device != "reference"
    assert converted == hasattr(wp, "device_stats")
    device = args.device if converted else "cpu"
    wp.init()
    start = time.perf_counter()
    if args.directory:
        assert not converted
        result["provenance"] = prepare(args.directory, args.source)
        result["prepare_s"] = time.perf_counter()-start
    result["input_sha256"] = digest(args.source)
    begin = time.perf_counter()
    warm, _ = build(args, device)
    warm.run_device_loop(duration=1., use_cuda_graph=True)
    wp.synchronize_device(device)
    del warm
    result["warmup_s"] = time.perf_counter()-begin
    begin = time.perf_counter()
    solver, provenance = build(args, device)
    wp.synchronize_device(device)
    result.update(setup_s=time.perf_counter()-begin, provenance=provenance,
                  device=args.device, adapter=wp.get_device(device).name, layout=args.layout,
                  cells=solver.nx * solver.ny, active_cells=int(solver._active.sum()),
                  method=solver.method_name, manning_precision=solver.manning_precision,
                  precision=solver.numerical_precision(), configuration=solver.numerical_configuration(),
                  start_s=args.start, seconds=args.seconds, intervals=[], restarted=False)
    if converted:
        ref = json.loads((args.output / "reference.json").read_text())
        assert ref["validated"]
        for key in ("input_sha256", "layout", "cells", "active_cells", "method", "manning_precision",
                    "precision", "configuration", "start_s", "seconds"):
            assert result[key] == ref[key], key
    assert solver.time == 0.0 and solver.initial_volume == 0.0
    if args.start:
        # Start the measured window from one original trajectory.
        # Only the converted process reloads the reference checkpoint.
        checkpoint = args.output / "initial.npz"
        begin = time.perf_counter()
        if converted:
            assert digest(checkpoint) == ref["initial_sha256"]
            solver.load_checkpoint(path=checkpoint)
            wp.synchronize_device(device)
            result["initial_load_s"] = time.perf_counter()-begin
        else:
            for end in range(300, args.start+1, 300):
                measure(solver, device, end-solver.time, False)
            result["advance_to_start_s"] = time.perf_counter()-begin
            with tempfile.TemporaryDirectory(dir=args.output) as temporary:
                saved = Path(temporary)/"initial.npz"
                solver.save_checkpoint(path=saved)
                os.link(saved, checkpoint)
            result["initial_sha256"] = digest(checkpoint)
        assert solver.time == args.start
    end_time = args.start + args.seconds
    for index, stop in enumerate(range(args.start+300, end_time+1, 300)):
        row = measure(solver, device, stop-solver.time, converted)
        result["intervals"].append(row)
        assert solver.time == stop
        print(device, stop, row["steps"], row["timing"]["wall_s"], row["budget"]["residual"], flush=True)
        if converted:
            prior = ref["intervals"][index]
            for key in ("time_s", "steps", "rejected_cfl_trials"):
                assert prior[key] == row[key], key
            for name, value in row["budget"].items():
                np.testing.assert_allclose(value, prior["budget"][name], atol=1.e-9, rtol=2.e-13, err_msg=name)
            if index == 0 and stop < end_time:
                before = fields(solver)
                begin = time.perf_counter()
                with tempfile.TemporaryDirectory(dir=args.output) as temporary:
                    checkpoint = Path(temporary)/"solver.npz"
                    solver.save_checkpoint(path=checkpoint)
                    del solver
                    solver, _ = build(args, device)
                    solver.load_checkpoint(path=checkpoint)
                wp.synchronize_device(device)
                result["restart_s"] = time.perf_counter()-begin
                assert solver.time == stop
                for name, value in fields(solver).items():
                    np.testing.assert_array_equal(value, before[name], err_msg=name)
                del before
                result["restarted"] = True
    result.update(end_to_end_s=time.perf_counter()-start, total_steps=solver.steps,
                  tuning=launch_policy(wp, device))
    values = fields(solver)
    path = args.output/"fields.npz"
    if converted:
        assert solver.steps == ref["total_steps"]
        with np.load(path, allow_pickle=False) as oracle:
            assert set(values) == set(oracle.files)
            result["max_errors"] = {}
            for name, value in values.items():
                expected = oracle[name]
                assert value.shape == expected.shape and value.dtype == expected.dtype
                result["max_errors"][name] = float(np.max(np.abs(value-expected)))
                np.testing.assert_allclose(value, expected, atol=2.e-14, rtol=2.e-13, equal_nan=False, err_msg=name)
    else:
        with path.open("xb") as stream:
            np.savez(stream, **values)
    result["validated"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("device")
    parser.add_argument("--layout", choices=("dense", "sparse", "tiles"), default="dense")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    options = parser.parse_args()
    if not __debug__ or not re.fullmatch(r"reference|cpu|vulkan-software|vulkan:[0-9]+", options.device):
        parser.error("enable assertions and choose reference, cpu or an explicit Vulkan device")
    if not (options.start >= 0 and options.start % 300 == 0 and options.seconds >= 300
            and options.start+options.seconds <= 259200 and options.seconds % 300 == 0):
        parser.error("duration must be a multiple of 300 s through the 72-hour endpoint")
    report = dict(validated=False)
    with (options.output/f"{options.device}.json").open("x") as stream:
        try:
            run(options, report)
        finally:
            report["maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(report, stream, allow_nan=False, indent=2)
