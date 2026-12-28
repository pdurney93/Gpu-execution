# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the FloodWarp standing wave at a specified grid size on one device."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--device", required=True, help="cpu or physical vulkan:N")
    parser.add_argument("--reference", action="store_true", help="use NVIDIA Warp 1.17.0 on CPU")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("NY", "NX"), required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device != "cpu" and (args.reference or not re.fullmatch(r"vulkan:[0-9]+", args.device)):
        parser.error("select cpu for the reference, cpu or vulkan:N for the candidate")
    if min(args.shape) < 2 or args.repeat < 1 or args.output.exists():
        parser.error("use dimensions >= 2, positive repetitions and a new output file")
    root = args.repo.resolve(strict=True)
    package = root / "src/floodwarp"
    source = root / "validation/warp_gravity.py"
    sys.path[:0] = [str(root), str(package.parent)]
    if not args.reference:
        os.environ.update(
            GPU_EXECUTION_DEVICE=args.device,
            GPU_EXECUTION_GPU_ONLY=str(int(args.device != "cpu")),
            GPU_EXECUTION_SOURCES=os.pathsep.join(map(str, [package, source])),
            WARP_IMPORT_ROOTS=str(package), WARP_CHECKED="1", WARP_ORDERED="0", WARP_FLOAT="f64",
        )
    import warp as wp
    native = "Rust" in getattr(wp, "__implementation__", "")
    if native == args.reference or (args.reference and wp.__version__ != "1.17.0"):
        parser.error("use separate GPU Execution and NVIDIA Warp 1.17.0 environments")
    from validation.warp_gravity import ImplicitBasin

    wp.init()
    ny, nx = args.shape
    # The lowest standing mode, as in FloodWarp's discrete midpoint test.
    dx, dt = 2., 2.
    x = np.cos(np.pi * (np.arange(nx) + 0.5) / nx)
    y = np.cos(np.pi * (np.arange(ny) + 0.5) / ny)
    depth = 1. + 1.e-5 * np.outer(y, x)
    frequency = 2. * np.sqrt(9.80665 * (np.sin(np.pi / (2 * nx)) ** 2
                                      + np.sin(np.pi / (2 * ny)) ** 2)) / dx
    expected = 1. + (depth - 1.) * np.cos(2. * np.arctan(0.5 * dt * frequency))
    model = ImplicitBasin(depth=depth, bed=np.zeros_like(depth), dx=dx, dt=dt,
                          rough=0., device=args.device, multigrid=False)
    samples = []
    for index in range(args.repeat + 1):
        wp.synchronize_device(args.device)
        before = wp.launch_count(args.device) if native else None
        start = perf_counter()
        final, solve, iterations, fraction = model.run(depth, 1)
        wp.synchronize_device(args.device)
        elapsed = perf_counter() - start
        launches = wp.launch_count(args.device) - before if native else None
        error = float(np.max(np.abs(final - expected)))
        drift = abs(float(np.mean(final - depth)))
        if not ((not native or launches > 0) and iterations > 0 and fraction <= 1.01
                and error <= 3.e-10 and drift <= 2.e-14):
            raise ValueError((launches, iterations, fraction, error, drift))
        sample = dict(wall_s=elapsed, solve_s=solve, iterations=int(iterations),
                      residual_ratio=float(fraction), max_error=error,
                      mean_mass_error=drift, launches=launches)
        print(index, sample, flush=True)
        samples.append(sample)
    report = dict(shape=args.shape, device=args.device, samples=samples, reference=args.reference,
                  warm_median_s=median(s["wall_s"] for s in samples[1:]),
                  stats=wp.device_stats(args.device) if native else None)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
