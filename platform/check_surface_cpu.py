# SPDX-License-Identifier: AGPL-3.0-only
"""Compare whole resident intervals on the FloodWarp perennial channel."""
import argparse
import time

import numpy as np
from gpu_execution.surface_cpu import CpuSurface
from validation.hancock_channel import channel


def build(nx, ny, mode):
    solver, _ = channel(nx=nx, ny=ny, mode=mode, device="cpu", timestep_predictor="damped")
    return solver


def run(nx, ny, duration):
    for mode in ("dense", "tiles"):
        warm = build(nx, ny, mode)
        warm.run_device_loop(duration=1., use_cuda_graph=False)
        del warm
        started = time.perf_counter()
        solver = build(nx, ny, mode)
        prepared = time.perf_counter()-started
        initial = solver.capture_state()
        result = solver.run_device_loop(duration=duration, use_cuda_graph=False)
        print("Warp", mode, "setup", prepared, result, solver.cumulative_accounting(), flush=True)
    reference = solver.get_conservative_state()
    for mode in ("dense", "compact", "auto"):
        for threads in (1, 2, 4):
            started = time.perf_counter()
            with CpuSurface.from_floodwarp(initial, threads=threads, execution_mode=mode) as plan:
                prepared = time.perf_counter()-started
                saved = plan.checkpoint()
                checkpoint = time.perf_counter()-started-prepared
                plan.run(1.)
                plan.restore(saved)
                started = time.perf_counter()
                stats = plan.run(duration)
                loop = time.perf_counter()-started
                q = plan.get_conservative_state()
                output = time.perf_counter()-started-loop
                error = np.max(abs(q-reference), axis=(0, 1))
                print("Rust", mode, threads, plan.settings, stats, plan.metrics(),
                      "prepare", prepared, "checkpoint", checkpoint, "call", loop,
                      "output", output, "max errors", error, flush=True)
                for name in ("steps", "rejected_cfl_trials"):
                    assert stats[name] == result[name]
                np.testing.assert_allclose(q, reference, atol=1.e-7, rtol=1.e-6)
                np.testing.assert_allclose(plan.get_max_water_depth(), solver.get_max_water_depth(), atol=1.e-7)
                for axis, values in solver.get_cumulative_face_volumes().items():
                    np.testing.assert_allclose(plan.get_cumulative_face_volumes()[axis], values,
                                               atol=1.e-6, rtol=1.e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--duration", type=float, default=30.)
    run(**vars(parser.parse_args()))
