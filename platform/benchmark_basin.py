# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the FloodWarp standing wave at a specified grid size on one device."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from profile_vulkan import SolveRanges
from benchmark_device import CaptureTimer, ReplayTimer, adapter_key, changes, cool, emit, receive


def alternate(args):
    """Keep each graph alive and reverse the order of the warm pairs."""
    workers = {}
    samples = []
    metadata = {}
    with TemporaryDirectory() as scratch:
        path = Path(scratch)
        oracle = path / "depth.npy"
        try:
            for name in ("cuda", "vulkan"):
                env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                filename = path / (name + ".json")
                cmd = [__file__, str(args.repo), "--shape", *map(str, args.shape),
                       "--repeat", str(args.repeat), "--roughness", str(args.roughness),
                       "--steps", str(args.steps), "--output", str(filename), "--paired",
                       "--device", name + ":" + args.device.split(":")[1]]
                if name == "cuda":
                    env.pop("PYTHONPATH", None)
                    python = args.reference_python
                    cmd.extend(["--reference", "--save-depth", str(oracle)])
                else:
                    python = sys.executable
                    env["CUDA_VISIBLE_DEVICES"] = "-1"
                    cmd.extend(["--compare-depth", str(oracle)])
                    if args.nvtx:
                        cmd.append("--nvtx")
                    if args.profile:
                        cmd.append("--profile")
                proc = subprocess.Popen([str(python), "-Bu", *cmd], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, env=env)
                workers[name] = proc
                metadata[name] = receive(proc, "ready")
            adapter = metadata["cuda"]["adapter"]
            if not adapter or adapter != metadata["vulkan"]["adapter"]:
                raise ValueError("expected the same host and physical GPU")
            iterations = None
            for rnd in range(args.repeat + 1):
                temperature = cool(args.max_temperature, adapter["pci"])
                order = list(workers)
                if rnd > 0 and rnd % 2 == 0:
                    order.reverse()
                for pos, name in enumerate(order):
                    proc = workers[name]
                    proc.stdin.write("run\n")
                    proc.stdin.flush()
                    sample = receive(proc, "solve")
                    sample.update(mode=name, round=rnd, position=pos, temperature_c=temperature)
                    if iterations is None:
                        iterations = sample["iterations"]
                    if iterations != sample["iterations"]:
                        raise ValueError("pressure iteration counts differ")
                    samples.append(sample)
                    print(rnd, name, round(1000 * sample["solve_s"], 3), "ms",
                          iterations, "iterations", flush=True)
        finally:
            for proc in workers.values():
                proc.stdin.close()
            for proc in workers.values():
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()
        reports = {}
        for name, proc in workers.items():
            if proc.returncode:
                raise RuntimeError(f"{name} worker failed")
            reports[name] = json.loads((path / (name + ".json")).read_text())
            reports[name].pop("samples")
        times = {}
        for mode in workers:
            times[mode] = [s["solve_s"] for s in samples if s["round"] and s["mode"] == mode]
        throughput = median(a / b for a, b in zip(times["cuda"], times["vulkan"], strict=True))
        with args.output.open("x") as stream:
            json.dump(dict(reports=reports, samples=samples, throughput=throughput),
                      stream, indent=2, allow_nan=False)
        print(f"Matched Vulkan throughput {throughput:.2%}")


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
    parser.add_argument("--nvtx", action="store_true", help="mark each Vulkan solve for Nsight Systems")
    parser.add_argument("--profile", action="store_true", help="collect portable enqueue times without tracing")
    parser.add_argument("--reference-python", type=Path, help="alternate with a native CUDA worker")
    parser.add_argument("--paired", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-temperature", type=int)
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
    if args.reference_python:
        if (not args.device.startswith("vulkan:") or args.cuda_target or args.compare_depth
                or args.save_depth or args.paired):
            parser.error("paired mode needs a Vulkan device and manages its own CUDA depth oracle")
        return alternate(args)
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
    started = perf_counter()
    import warp as wp
    native = "Rust" in getattr(wp, "__implementation__", "")
    if native == args.reference or (args.reference and wp.__version__ != "1.17.0"):
        parser.error("use separate GPU Execution and NVIDIA Warp 1.17.0 environments")
    if args.device.startswith("cuda:"):
        wp.config.enable_backward = False
    wp.init()
    runtime_s = perf_counter() - started
    started = perf_counter()
    from validation.warp_gravity import ImplicitBasin
    import_s = perf_counter() - started
    if not native and args.device != "cpu":
        capture = CaptureTimer(wp.ScopedCapture)
        replay = ReplayTimer(wp.capture_launch)
        wp.ScopedCapture = capture
        wp.capture_launch = replay

    def counters():
        if native:
            return dict(**wp.device_stats(args.device), **wp.graph_stats())
        if args.device == "cpu":
            return {}
        return dict(captures=capture.count, replays=replay.count,
                    capture_ns=round(capture.elapsed * 1e9), replay_ns=round(replay.elapsed * 1e9))
    ny, nx = args.shape
    reference = None
    if args.compare_depth and not args.paired:
        reference = np.load(args.compare_depth, allow_pickle=False)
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
    started = perf_counter()
    model = ImplicitBasin(depth=depth, bed=np.zeros_like(depth), dx=dx, dt=dt,
                          rough=args.roughness, device=args.device, multigrid=False)
    wp.synchronize_device(args.device)
    construction_s = perf_counter() - started
    if args.paired:
        emit("ready", adapter=adapter)
    samples = []
    ranges = SolveRanges(args.nvtx and native)
    for index in range(args.repeat + 1):
        if args.paired:
            if sys.stdin.readline().strip() != "run":
                raise RuntimeError("expected a paired solve")
            if args.compare_depth and index == 0:
                reference = np.load(args.compare_depth, allow_pickle=False)
                if reference.shape != depth.shape or reference.dtype != depth.dtype:
                    raise ValueError("invalid CUDA oracle")
        wp.synchronize_device(args.device)
        before = wp.launch_count(args.device) if native else None
        graph = counters()
        if args.profile and native:
            wp.start_execution_profile()
        ranges.start()
        start = perf_counter()
        final, solve, iterations, fraction = model.run(depth, args.steps)
        wp.synchronize_device(args.device)
        elapsed = perf_counter() - start
        ranges.stop()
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
        if graph:
            sample["counters"] = changes(graph, counters())
            if sample["counters"]["replays"] != args.steps:
                raise ValueError("pressure graph replay count mismatch")
        if args.paired and args.save_depth and index == 0:
            with args.save_depth.open("xb") as stream:
                np.save(stream, final, allow_pickle=False)
            reference = final.copy()
        if reference is not None:
            np.testing.assert_allclose(final, reference, rtol=0., atol=3.e-10)
            sample["max_depth_difference"] = float(np.max(np.abs(final - reference)))
        if args.paired:
            emit("solve", **sample)
        else:
            print(index, {k: v for k, v in sample.items() if k not in ("profile", "counters")}, flush=True)
        samples.append(sample)
    if args.save_depth and not args.paired:
        with args.save_depth.open("xb") as stream:
            np.save(stream, final, allow_pickle=False)
    report = dict(shape=args.shape, roughness=args.roughness, steps=args.steps, device=args.device, adapter=adapter, samples=samples, reference=args.reference,
                  translation=wp.translation_stats() if hasattr(wp, "translation_stats") else None,
                  runtime_init_s=runtime_s, model_import_s=import_s, construction_s=construction_s,
                  sequences=os.getenv("GPU_EXECUTION_SEQUENCES") if native else None,
                  indirect=os.getenv("GPU_EXECUTION_INDIRECT") if native else None,
                  warm_solve_median_s=median(s["solve_s"] for s in samples[1:]),
                  warm_median_s=median(s["wall_s"] for s in samples[1:]),
                  stats=wp.device_stats(args.device) if native else None)
    if args.save_depth:
        report["depth_sha256"] = sha256((reference if args.paired else final).tobytes()).hexdigest()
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
