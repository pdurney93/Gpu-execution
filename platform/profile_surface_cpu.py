# SPDX-License-Identifier: AGPL-3.0-only
"""Compare explicit sweep lengths and dry-region scheduling on CPU only."""
import argparse
import json
from pathlib import Path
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


def orton(directory):
    from examples.orton_bradley.run_model import build_model
    model = build_model(directory=directory, method="hancock", device="rust:cpu", maximum_dt=1.,
                        rainfall_start_s=86250., timestep_predictor="damped")
    assert model.terrain.active.sum() == 559985
    with model.solver as solver:
        state = solver.capture_state()
    expected = None
    # This single advance is a locality microbenchmark. Use FloodWarp's
    # three-output runner for matched GTX comparisons.
    for rows in (0, 16, 48, 128):
        plan = CpuSurface.from_floodwarp(state, execution_mode="dense", cache_rows=rows, threads=4)
        result = report(plan, 30., "orton-single-output", expected)
        if expected is None:
            expected = result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orton", type=Path)
    args = parser.parse_args()
    if args.orton is not None:
        orton(args.orton)
    else:
        channels()
