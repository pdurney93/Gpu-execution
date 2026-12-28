# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the FloodWarp standing wave at a specified grid size on one device."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

import numpy as np

from benchmark_device import adapter_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--device", required=True, help="cpu, physical vulkan:N or reference cuda:N")
    parser.add_argument("--reference", action="store_true", help="use NVIDIA Warp 1.17.0")
    parser.add_argument("--save-depth", type=Path, help="save the last solution for comparison")
    parser.add_argument("--compare-depth", type=Path, help="check every solution against a saved array")
    parser.add_argument("--cuda-target", type=Path, help="compare solve time with a same-card CUDA report")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("NY", "NX"), required=True)
    parser.add_argument("--roughness", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--profile", action="store_true", help="collect portable enqueue times without tracing")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backend = "cuda" if args.reference else "vulkan"
    if args.device != "cpu" and not re.fullmatch(backend + r":[0-9]+", args.device):
        parser.error(f"select cpu or {backend}:N for this runtime")
    if args.save_depth and args.save_depth.exists():
        parser.error("use a new output file for the depth array")
    if args.cuda_target and (not args.compare_depth or backend != "vulkan" or args.device == "cpu"):
        parser.error("--cuda-target requires --compare-depth and a Vulkan device")
    if args.steps < 1 or args.roughness < 0. or not np.isfinite(args.roughness):
        parser.error("use positive steps and finite nonnegative roughness")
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
    if args.device.startswith("cuda:"):
        wp.config.enable_backward = False
    from validation.warp_gravity import ImplicitBasin

    wp.init()
    ny, nx = args.shape
    reference = np.load(args.compare_depth, allow_pickle=False) if args.compare_depth else None
    if reference is not None and (reference.shape != (ny, nx) or reference.dtype != np.float64):
        parser.error("depth reference must be an FP64 array of the requested shape")
    adapter = None if args.device == "cpu" else adapter_key(wp, args.device)
    if args.cuda_target:
        target = json.loads(args.cuda_target.read_text())
        if not (target["reference"] and target["device"].startswith("cuda:")
                and adapter and adapter == target.get("adapter") and args.shape == target["shape"]
                and target.get("roughness", 0.) == args.roughness and target.get("steps", 1) == args.steps
                and target.get("depth_sha256") == sha256(reference.tobytes()).hexdigest()):
            parser.error("use a CUDA report and depth array from this host, card and grid")
    # The lowest standing mode, as in FloodWarp's discrete midpoint test.
    dx, dt = 2., 2.
    x = np.cos(np.pi * (np.arange(nx) + 0.5) / nx)
    y = np.cos(np.pi * (np.arange(ny) + 0.5) / ny)
    depth = 1. + 1.e-5 * np.outer(y, x)
    frequency = 2. * np.sqrt(9.80665 * (np.sin(np.pi / (2 * nx)) ** 2
                                      + np.sin(np.pi / (2 * ny)) ** 2)) / dx
    expected = 1. + (depth - 1.) * np.cos(args.steps * 2. * np.arctan(0.5 * dt * frequency))
    model = ImplicitBasin(depth=depth, bed=np.zeros_like(depth), dx=dx, dt=dt,
                          rough=args.roughness, device=args.device, multigrid=False)
    samples = []
    for index in range(args.repeat + 1):
        wp.synchronize_device(args.device)
        before = wp.launch_count(args.device) if native else None
        if args.profile and native:
            wp.start_execution_profile()
        start = perf_counter()
        final, solve, iterations, fraction = model.run(depth, args.steps)
        wp.synchronize_device(args.device)
        elapsed = perf_counter() - start
        profile = wp.stop_execution_profile() if args.profile and native else None
        launches = wp.launch_count(args.device) - before if native else None
        error = float(np.max(np.abs(final - expected)))
        drift = abs(float(np.mean(final - depth)))
        if not ((not native or launches > 0) and iterations > 0 and fraction <= 1.01
                and error <= 3.e-10 and drift <= 2.e-14):
            raise ValueError((launches, iterations, fraction, error, drift))
        sample = dict(wall_s=elapsed, solve_s=solve, iterations=int(iterations),
                      residual_ratio=float(fraction), max_error=error,
                      mean_mass_error=drift, launches=launches)
        if profile is not None:
            sample["profile"] = profile
        if reference is not None:
            np.testing.assert_allclose(final, reference, rtol=0., atol=3.e-10)
            sample["max_depth_difference"] = float(np.max(np.abs(final - reference)))
        print(index, {k: v for k, v in sample.items() if k != "profile"}, flush=True)
        samples.append(sample)
    if args.save_depth:
        with args.save_depth.open("xb") as stream:
            np.save(stream, final, allow_pickle=False)
    report = dict(shape=args.shape, roughness=args.roughness, steps=args.steps, device=args.device, adapter=adapter, samples=samples, reference=args.reference,
                  warm_solve_median_s=median(s["solve_s"] for s in samples[1:]),
                  warm_median_s=median(s["wall_s"] for s in samples[1:]),
                  stats=wp.device_stats(args.device) if native else None)
    if args.save_depth:
        report["depth_sha256"] = sha256(final.tobytes()).hexdigest()
    if args.cuda_target:
        if len({s["iterations"] for s in samples + target["samples"]}) != 1:
            parser.error("the solvers did not perform the same number of iterations")
        ratio = report["warm_solve_median_s"] / target["warm_solve_median_s"]
        report.update(solve_time_over_cuda=ratio, meets_cuda_target=ratio <= 1.)
        print(f"Vulkan / CUDA solve time {ratio:.3f}x, target met: {ratio <= 1.}")
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
