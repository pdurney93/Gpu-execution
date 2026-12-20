# SPDX-License-Identifier: AGPL-3.0-only
"""Compare an original DarcyWarp confined solve with identical zero initial heads."""
import json
import resource
import sys
import time
from pathlib import Path

from host_timing import Measurement, launch_policy


# This particular MF6 truth setup uses metres and days (model_builder
# and modflow_truth). Do not apply a head tolerance to residuals or fluxes.
MAX_HEAD_ERROR_M = 1.e-7


def main(label, nx, ny, output):
    start = time.perf_counter()
    import numpy as np
    import warp as wp
    from DARCY_WARP_PACKAGE.warped_darcy import WarpDarcySolver

    converted = label != "reference"
    device = label if converted else "cpu"
    assert hasattr(wp, "device_stats") == converted
    wp.init()
    if converted:
        wp.start_kernel_trace(device)
    ready = time.perf_counter()
    model = WarpDarcySolver(nx=nx, ny=ny, dx=100., device=device,
                            diag_preconditioner_backend="device")
    wp.synchronize_device(device)
    created = time.perf_counter()
    initial = np.zeros((ny, nx), dtype=np.float64)
    model.build_from_truth_inputs(T_truth=50., R_truth=.00025)
    wp.synchronize_device(device)
    built = time.perf_counter()
    before = wp.device_stats(device) if converted else {}
    policy = launch_policy(wp, device)
    timer = Measurement()
    head, info = model.solve(solver="confined_pcg", initial_head=initial.copy(),
                             max_iter=5*max(nx, ny), history_every=1)
    wp.synchronize_device(device)
    end = time.perf_counter()
    timing = timer.finish(device)
    if policy:
        adjusted = launch_policy(wp, device)["adjusted_launches"]
        policy["adjusted_launches"] = adjusted - policy["adjusted_launches"]
    after = wp.device_stats(device) if converted else {}
    trace = wp.stop_kernel_trace() if converted else []
    history = np.array([row["rms_res_phys"] for row in info["history"]])
    residual = info["rms_res_final_phys"]
    tolerance = info["tol_abs_phys"]
    iterations = info["n_iter_used"]
    scenario = f"confined-pcg-{nx}x{ny}"
    seconds = dict(imports=ready-start, construction=created-ready,
                   assembly_and_upload=built-created, solve_and_sync=timing["wall_s"],
                   end_to_end=end-start)
    counts = {k: after[k]-v for k, v in before.items() if k not in ("peak_bytes", "allocated_bytes")}
    metrics = {"head_unit": "m", "max_head_error_m": MAX_HEAD_ERROR_M}
    report = dict(scenario=scenario, level="model", validated=False, device=device,
                  scope="WarpDarcySolver confined PCG, zero initial heads, history and iteration count",
                  trace=trace, counters=counts, initial=before, final=after, seconds=seconds,
                  solve_timing=timing, tuning=policy, metrics=metrics, residual=residual, tolerance=tolerance, iterations=iterations,
                  process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    oracle = output / (scenario + ".npz")
    try:
        assert info["converged"] and np.isfinite([residual, tolerance]).all() and residual <= tolerance
        assert head.shape == initial.shape and history.size > 0
        assert np.isfinite(head).all() and np.isfinite(history).all()
        if not converted:
            with oracle.open("xb") as stream:
                np.savez(stream, initial=initial, head=head, history=history, iterations=iterations)
        else:
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(oracle) as expected:
                np.testing.assert_array_equal(initial, expected["initial"])
                metrics["reference_iterations"] = int(expected["iterations"])
                failures = []
                for name, actual in (("head", head), ("history", history)):
                    ref = expected[name]
                    assert np.isfinite(ref).all()
                    if actual.shape != ref.shape or actual.dtype != ref.dtype:
                        failures.append(name + " shape or dtype")
                        continue
                    metrics[name] = float(np.max(np.abs(actual-ref)))
                    strict = bool(np.allclose(actual, ref, rtol=1.e-12, atol=1.e-10, equal_nan=False))
                    if name == "head":
                        metrics["head_strict_allclose"] = strict
                        if metrics[name] > MAX_HEAD_ERROR_M:
                            failures.append(name)
                    elif not strict:
                        failures.append(name)
                if iterations != metrics["reference_iterations"]:
                    failures.append("iterations")
                if failures:
                    raise AssertionError(f"{label} {scenario} failed {failures}, errors {metrics}")
        report["validated"] = True
    finally:
        with (output / f"{scenario}-{label}.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2, sort_keys=True)
    print(scenario, label, iterations, "iterations, maximum absolute errors", metrics)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
