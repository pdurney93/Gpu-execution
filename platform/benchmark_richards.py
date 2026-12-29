# SPDX-License-Identifier: AGPL-3.0-only
"""Compare checked pointwise replay on RichardsWarp's FP64 3-D BDF2 system."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from benchmark_device import adapter_key, changes, check_pointwise, cool


def make_session(device, terrain, graph):
    from richardswarp.fv.boundaries import FVBoundaryConditions
    from richardswarp.fv3d.nmpfa import WarpNmpfaSystem
    from richardswarp.fv3d.nmpfa_session import WarpNmpfaSession
    from tests.fv3d.native_fixtures import requirements, warp_problem

    grid, _, materials = warp_problem(terrain=terrain, anisotropy=2., masked=False, heterogeneous=True)
    initial = np.full(grid.n_cells, -1.1, dtype=np.float64)
    system = WarpNmpfaSystem(device=device, grid=grid, materials=materials, bcs=FVBoundaryConditions(),
                             source_rate=np.full(grid.shape, 0.01))
    system.load_state(pressure=initial, pressure_old=initial)
    dt = 1. / 86400.
    session = WarpNmpfaSession(
        system=system, grid=grid, physical_accuracy=requirements(), time_scheme="bdf2",
        timestepping=dict(initial_dt_days=dt, minimum_dt_days=dt, maximum_dt_days=dt),
        newton_options=dict(basis_storage="fp64"))
    if graph:
        preconditioner = session.newton.preconditioner
        if not hasattr(preconditioner, "use_cuda_graph"):
            raise ValueError("fixture requires the packed cycle")
        # Opt into the existing cycle in this disposable session only.
        preconditioner.use_cuda_graph = True
    session.capture_state()
    return session


def benchmark(args, package):
    device = f"vulkan:{args.ordinal}"
    os.environ.update(GPU_EXECUTION_DEVICE=device, GPU_EXECUTION_SOURCES=str(package),
                      GPU_EXECUTION_RUNTIME="portable", GPU_EXECUTION_GPU_ONLY="1",
                      WARP_IMPORT_ROOTS=str(package), WARP_CHECKED="1", WARP_ORDERED="0", WARP_FLOAT="f64")
    sys.path.insert(0, str(args.repo))
    import warp as wp
    wp.init()
    adapter = adapter_key(wp, device)
    if not adapter or "Rust" not in getattr(wp, "__implementation__", ""):
        raise ValueError("requires physical Vulkan and the portable runtime")
    sessions = {}
    setup = {}
    for name in ("stock", "control", "pointwise"):
        start = perf_counter()
        sessions[name] = make_session(device, args.terrain, name != "stock")
        wp.synchronize_device(device)
        setup[name] = perf_counter() - start
    samples = []
    expected = None
    for rnd in range(args.repeat + 1):
        trial = {}
        temp = cool(args.max_temperature, adapter["pci"])
        order = list(sessions)
        if rnd and rnd % 2 == 0:
            order.reverse()
        for position, name in enumerate(order):
            os.environ["GPU_EXECUTION_POINTWISE"] = "on" if name == "pointwise" else "off"
            session = sessions[name]
            session.restore_state()
            wp.synchronize_device(device)
            before = dict(**wp.device_stats(device), **wp.graph_stats())
            start = perf_counter()
            report = session.advance(duration_s=2.)
            wp.synchronize_device(device)
            elapsed = perf_counter() - start
            after = dict(**wp.device_stats(device), **wp.graph_stats())
            counts = changes(before, after)
            pressure = session.system.state.pressure.numpy()
            if not (pressure.dtype == np.float64 and np.isfinite(pressure).all()
                    and report["requested_accuracy_met"] and report["accepted_duration_s"] == 2.
                    and report["accepted_be_steps"] == report["accepted_bdf2_steps"] == 1
                    and abs(report["independent_request_water_budget_m3"]) <= session.accuracy.global_water_volume_m3
                    and counts["dispatches"] and report["krylov_iterations"] > 0):
                raise ValueError("failed transient acceptance")
            if name == "stock" and (counts["replays"] or counts["captures"]):
                raise ValueError("unexpected graph work in the stock control")
            if name != "stock" and (not counts["replays"] or bool(counts["captures"]) != (rnd == 0)):
                raise ValueError("packed graph was not reused")
            if expected is None:
                expected = pressure.copy(), report["krylov_iterations"]
            np.testing.assert_array_equal(pressure, expected[0])
            if report["krylov_iterations"] != expected[1]:
                raise ValueError("Krylov iteration mismatch")
            sample = dict(mode=name, round=rnd, position=position, temperature_c=temp, solve_s=elapsed,
                          state_sha256=sha256(pressure.tobytes()).hexdigest(), counters=counts,
                          krylov_iterations=report["krylov_iterations"], steps=report["dts_days"],
                          mass_error_m3=report["independent_request_water_budget_m3"],
                          peak_bytes=after["peak_bytes"], retained_bytes=after["allocated_bytes"])
            trial[name] = sample
            samples.append(sample)
            print(rnd, name, round(1000 * elapsed, 3), "ms", counts["replays"], "replays", flush=True)
        check_pointwise(trial["control"], trial["pointwise"])
    times = {}
    for name in sessions:
        times[name] = median(s["solve_s"] for s in samples if s["round"] and s["mode"] == name)
    with args.output.open("x") as stream:
        json.dump(dict(adapter=adapter, terrain=args.terrain, shape=[4, 3, 3], setup_s=setup,
                       packed_sha256=sha256((package / "fv3d/nmpfa_packed.py").read_bytes()).hexdigest(),
                       samples=samples, warm_solve_s=times), stream, allow_nan=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--terrain", choices=["flat", "rolling"], default="flat")
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-temperature", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.repeat < 1:
        parser.error("use a new output and a positive repeat count")
    args.repo = args.repo.resolve(strict=True)
    benchmark(args, args.repo / "richardswarp")


if __name__ == "__main__":
    main()
