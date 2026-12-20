# SPDX-License-Identifier: AGPL-3.0-only
"""Observe the original RichardsWarp steady initializer at both refinements."""
import json
import resource
import sys
import time
from pathlib import Path

from host_timing import Measurement, launch_policy

import numpy as np
import warp as wp
from tests.fv3d import test_nmpfa_steady as suite


def observe(device):
    factory = suite.recharge_column
    fields = {}
    timings = []

    def create(**options):
        start = time.perf_counter()
        system, solver, depth = factory(**options)
        wp.synchronize_device(device)
        setup = time.perf_counter() - start
        solve = solver.solve_steady
        n = options["layers"]

        def measured(**kwargs):
            before = wp.device_stats(device) if hasattr(wp, "device_stats") else {}
            policy = launch_policy(wp, device)
            timer = Measurement()
            report = solve(**kwargs)
            wp.synchronize_device(device)
            timing = timer.finish(device)
            if policy:
                adjusted = launch_policy(wp, device)["adjusted_launches"]
                policy["adjusted_launches"] = adjusted - policy["adjusted_launches"]
            elapsed = timing["wall_s"]
            counters = {}
            if before:
                after = wp.device_stats(device)
                counters = {k: after[k] - v for k, v in before.items()
                            if k not in ("peak_bytes", "allocated_bytes")}
                counters["peak_bytes"] = after["peak_bytes"]
            for key in ("pressure", "pressure_old", "boundary_flux", "flux"):
                fields[f"{n}_{key}"] = getattr(system.state, key).numpy().copy()
            for key in ("iterations", "krylov_iterations", "storage_change_m3", "steady_balance_m3_day"):
                fields[f"{n}_{key}"] = np.asarray(report[key])
            timings.append(dict(layers=n, construction_and_upload_s=setup,
                                solve_and_sync_s=elapsed, solve_timing=timing, tuning=policy, counters=counters,
                                iterations=int(report["iterations"]),
                                krylov_iterations=int(report["krylov_iterations"]),
                                balance_m3_day=float(report["steady_balance_m3_day"])))
            return report

        solver.solve_steady = measured
        return system, solver, depth

    suite.recharge_column = create
    try:
        suite.test_native_steady_analytical_recharge_and_hydrostatic_columns(device)
    finally:
        suite.recharge_column = factory
    assert [row["layers"] for row in timings] == [8, 16]
    return fields, timings


def main(label, output):
    converted = label != "reference"
    assert hasattr(wp, "device_stats") == converted
    device = label if converted else "cpu"
    wp.init()
    name = "nmpfa-steady"
    if converted:
        wp.start_kernel_trace(device)
    start = time.perf_counter()
    try:
        fields, timings = observe(device)
    finally:
        trace = wp.stop_kernel_trace() if converted else []
    elapsed = time.perf_counter() - start
    data = output / (name + ".npz")
    assert all(np.isfinite(values).all() for values in fields.values())
    errors = {}
    report = dict(scenario=name, level="model", device=device, trace=trace, elapsed=elapsed,
                  scope="Original direct steady recharge, refinement, flux and storage checks",
                  process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  columns=timings, max_errors=errors, validated=False)
    try:
        if not converted:
            with data.open("xb") as stream:
                np.savez(stream, **fields)
        else:
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(data) as oracle:
                assert set(fields) == set(oracle.files)
                for key, actual in fields.items():
                    expected = oracle[key]
                    assert np.isfinite(expected).all() and actual.shape == expected.shape, key
                    assert actual.dtype == expected.dtype, key
                    if actual.dtype.kind == "f":
                        errors[key] = float(np.max(np.abs(actual - expected), initial=0.))
                        np.testing.assert_allclose(actual, expected, rtol=1.e-13, atol=1.e-14,
                                                   equal_nan=False, err_msg=key)
                    else:
                        np.testing.assert_array_equal(actual, expected, err_msg=key)
        report["validated"] = True
    finally:
        with (output / f"{name}-{label}.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2, sort_keys=True)
    print(name, label, len(fields), "fields, maximum absolute errors", errors)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
