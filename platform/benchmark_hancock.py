# SPDX-License-Identifier: AGPL-3.0-only
"""Qualify FloodWarp's explicit Hancock channel with dry banks and roughness."""
import argparse
from hashlib import sha256
import json
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from profile_vulkan import SolveRanges
from benchmark_device import NativeGraphs, adapter_key, alternate_workers, changes, emit


def alternate(args):
    commands = {}
    with TemporaryDirectory() as scratch:
        path = Path(scratch)
        modes = ["cuda", "vulkan"]
        if args.compare_pointwise:
            modes.append("pointwise")
        if args.vulkan_baseline:
            modes.append("baseline")
        for name in modes:
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            cmd = [__file__, str(args.repo), "--shape", *map(str, args.shape),
                   "--repeat", str(args.repeat), "--duration", str(args.duration),
                   "--ordinal", str(args.ordinal), "--output", str(path / (name + ".json")),
                   "--paired"]
            if name == "cuda":
                env.pop("PYTHONPATH", None)
                python = args.reference_python
                cmd.append("--reference")
            else:
                python = sys.executable
                if name == "baseline":
                    root = args.vulkan_baseline.resolve(strict=True)
                    if not (root / "gpu_execution/_native/sha256.json").is_file():
                        raise ValueError("expected an unpacked native wheel for the baseline")
                    env["PYTHONPATH"] = str(root)
                    env["GPU_EXECUTION_GROUP_TRANSFERS"] = args.baseline_transfers
                    env["GPU_EXECUTION_COMPILER"] = args.baseline_compiler
                    env["GPU_EXECUTION_REDUCER"] = "reference"
                    env["GPU_EXECUTION_TYPED_REPLAY"] = "off"
                    env["GPU_EXECUTION_CONTRACT"] = "reference"
                    env["GPU_EXECUTION_TRANSACTIONS"] = args.baseline_transactions
                    env["GPU_EXECUTION_SCAN"] = "reference"
                if args.compare_pointwise:
                    env["GPU_EXECUTION_POINTWISE"] = "on" if name == "pointwise" else "off"
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                cmd.extend(["--cuda-target", str(path / "oracle.json")])
                if args.vulkan_graph:
                    cmd.append("--vulkan-graph")
                if args.profile:
                    cmd.append("--profile")
                if args.nvtx:
                    cmd.append("--nvtx")
            commands[name] = ([str(python), "-Bu", *cmd], env)
        alternate_workers(args, path, commands, "loop_seconds", ["steps", "rejected_cfl_trials"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--shape", type=int, nargs=2, metavar=("NY", "NX"), default=[128, 256])
    parser.add_argument("--duration", type=float, default=4.)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--nvtx", action="store_true", help="mark Vulkan solve ranges without per-kernel waits")
    parser.add_argument("--baseline-compiler", choices=("reference", "flow"), default="reference")
    parser.add_argument("--baseline-transactions", choices=("on", "off"), default="off")
    parser.add_argument("--baseline-transfers", choices=("on", "off"), default="off")
    parser.add_argument("--vulkan-baseline", type=Path, help="alternate an additional Vulkan wheel with native CUDA")
    parser.add_argument("--compare-pointwise", action="store_true",
                        help="compare Vulkan pointwise fusion off and on against the same CUDA graph")
    parser.add_argument("--max-temperature", type=int)
    parser.add_argument("--paired", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--vulkan-graph", action="store_true",
                        help="allow the existing conditional loop in a private model fixture")
    parser.add_argument("--output", type=Path, required=True)
    pairs = parser.add_mutually_exclusive_group(required=True)
    pairs.add_argument("--reference-python", type=Path, help="alternate with native Warp CUDA")
    pairs.add_argument("--reference", action="store_true", help="use CUDA and save a checkpoint")
    pairs.add_argument("--cuda-target", type=Path, help="compare to a same-card CUDA JSON and checkpoint")
    args = parser.parse_args()
    if args.vulkan_baseline and not args.reference_python:
        parser.error("--vulkan-baseline needs --reference-python")
    if args.compare_pointwise and not args.reference_python:
        parser.error("--compare-pointwise needs --reference-python")
    saved = args.output.with_suffix(".npy")
    if args.output.exists() or saved.exists() or args.output == saved:
        parser.error("supply a new JSON output path")
    if min(args.shape) < 8 or args.duration <= 0 or args.repeat < 1 or not np.isfinite(args.duration):
        parser.error("use dimensions >= 8, positive duration and repetitions")
    if args.reference_python:
        return alternate(args)
    root = args.repo.resolve(strict=True)
    package = root / "src/floodwarp"
    if args.vulkan_graph:
        if args.reference:
            parser.error("the graph fixture is for Vulkan only")
        with TemporaryDirectory(prefix="hancock-graph-") as scratch:
            candidate = Path(scratch) / "floodwarp"
            shutil.copytree(package, candidate, ignore=shutil.ignore_patterns("__pycache__"))
            path = candidate / "full_swe_solver.py"
            if sha256(path.read_bytes()).hexdigest() != "a003e8ca53dac064955162dd36a18a16f1523afebb1f42055ec78c8d62bcc4a9":
                raise ValueError("unexpected graph fixture source")
            # Preserve the model's own ScopedDevice and capability check.
            guard = "graph = on_accepted_step is None and use_cuda_graph is not False"
            path.write_text(path.read_text().replace(guard + " and self.device.is_cuda", guard))
            benchmark(args, root, candidate, saved)
    else:
        benchmark(args, root, package, saved)


def benchmark(args, root, package, saved):
    device = ("cuda:" if args.reference else "vulkan:") + str(args.ordinal)
    if not args.reference:
        os.environ.update(GPU_EXECUTION_DEVICE=device, GPU_EXECUTION_GPU_ONLY="1",
                          GPU_EXECUTION_SOURCES=str(package), GPU_EXECUTION_RUNTIME="portable",
                          WARP_CHECKED="1", WARP_ORDERED="0", WARP_FLOAT="f64",
                          WARP_IMPORT_ROOTS=str(package))
    sys.path[:0] = [str(package.parent), str(root)]
    start = perf_counter()
    import warp as wp
    if ("Rust" in getattr(wp, "__implementation__", "")) == args.reference or wp.__version__ != "1.17.0":
        raise ValueError("use the portable runtime and a separate NVIDIA Warp 1.17.0 interpreter")
    if args.reference:
        wp.config.enable_backward = False
    from validation.hancock_channel import channel
    wp.init()
    adapter = adapter_key(wp, device)
    if not adapter:
        raise ValueError("cannot identify physical adapter")
    init_s = perf_counter() - start
    cuda_graphs = NativeGraphs(wp) if args.reference else None
    case = dict(shape=args.shape, duration=args.duration, adapter=adapter, mode="dense",
                source=sha256((root / "validation/hancock_channel.py").read_bytes()).hexdigest())
    target = None
    ny, nx = args.shape
    start = perf_counter()
    model, river = channel(nx=nx, ny=ny, mode="dense", device=device)
    initial = model.capture_state()
    depth = model.get_water_depth()
    if not ((depth[river] > 0).all() and (depth[~river] == 0).all()):
        raise ValueError("expected dry banks and a wet channel")
    wp.synchronize_device(device)
    setup_s = perf_counter() - start
    ranges = SolveRanges(args.nvtx and not args.reference)
    samples = []
    baseline = None
    if args.paired:
        emit("ready", adapter=adapter)
    for rnd in range(args.repeat + 1):
        if args.paired and sys.stdin.readline().strip() != "run":
            raise RuntimeError("expected a paired solve")
        if args.cuda_target and not rnd:
            target = json.loads(args.cuda_target.read_text())
            if not (target["device"].startswith("cuda:") and case == target["case"]):
                raise ValueError("use the matching same-card CUDA case")
            expected = np.load(args.cuda_target.with_suffix(".npy"), allow_pickle=False)
            if target["final_hash"] != sha256(expected.tobytes()).hexdigest():
                raise ValueError("CUDA checkpoint mismatch")
        start = perf_counter()
        # Use the validation fixture's in-place reset to preserve graph addresses.
        for name, values in initial["arrays"].items():
            model._fields[name].assign(values)
        model.time, model.steps = initial["time"], initial["steps"]
        model.ctrl.assign(initial["control"])
        wp.synchronize_device(device)
        before = cuda_graphs.counters() if cuda_graphs else wp.device_stats(device)
        if not args.reference:
            before.update(wp.graph_stats())
            if args.profile:
                wp.start_execution_profile()
        ranges.start()
        try:
            tick = perf_counter()
            result = model.run_device_loop(duration=args.duration)
            wp.synchronize_device(device)
            wall = perf_counter() - tick
        finally:
            ranges.stop()
        profile = None
        if args.reference:
            counts = changes(before, cuda_graphs.counters())
            peak = wp.get_mempool_used_mem_high(device)
            if (not result["cuda_graph"] or counts["replays"] != 1
                    or (rnd and (counts["captures"] or result["graph_capture_seconds"]))):
                raise RuntimeError("native CUDA did not reuse its graph")
        else:
            after = wp.device_stats(device)
            peak = after["peak_bytes"]
            after.update(wp.graph_stats())
            counts = changes(before, after)
            if args.profile:
                profile = wp.stop_execution_profile()
            if args.vulkan_graph and (not result["cuda_graph"] or counts["replays"] == 0
                                      or (rnd and counts["captures"])):
                raise RuntimeError("conditional graph was not reused")
            if counts["dispatches"] <= 0:
                raise RuntimeError("missing Vulkan dispatches")
        verification = perf_counter()
        state = np.stack((model.get_water_depth(), *model.get_momentum()))
        budget = model.cumulative_accounting()
        if (state.dtype != np.float64 or not np.isfinite(state).all() or state[0].min() < 0.
                or not (budget["boundary_inflow"] > 0. and budget["boundary_outflow"] > 0.)
                or not abs(budget["residual"]) <= 1.e-9 * max(1., model.initial_volume)
                or not np.isclose(model.time, args.duration, rtol=0., atol=1.e-12)):
            raise ArithmeticError(budget)
        if baseline is None:
            baseline = state.copy()
        np.testing.assert_array_equal(state, baseline)
        row = {k: result[k] for k in ("loop_seconds", "steps", "rejected_cfl_trials", "dt_min_s",
                                      "dt_max_s", "host_state_syncs", "graph_capture_seconds", "compilation_seconds")}
        row.update(cuda_graph=args.reference and result["cuda_graph"],
                   vulkan_graph=args.vulkan_graph, profile=profile)
        row.update(wall_s=wall, total_s=perf_counter() - start, residual_m3=budget["residual"],
                   counters=counts, peak_bytes=peak)
        if target:
            np.testing.assert_allclose(state, expected, rtol=0., atol=1.e-10, equal_nan=False)
            row["state_sha256"] = sha256(state.tobytes()).hexdigest()
            row["max_error"] = float(np.max(np.abs(state - expected)))
            for key in ("steps", "rejected_cfl_trials"):
                if row[key] != target["samples"][0][key]:
                    raise ValueError(f"different Hancock {key}")
        row["verification_s"] = perf_counter() - verification
        if args.paired:
            if args.reference and not rnd:
                oracle = args.output.with_name("oracle.json")
                with oracle.with_suffix(".npy").open("xb") as stream:
                    np.save(stream, state, allow_pickle=False)
                with oracle.open("x") as stream:
                    json.dump(dict(device=device, case=case, samples=[row],
                                   final_hash=sha256(state.tobytes()).hexdigest()), stream, allow_nan=False)
            emit("solve", **row)
        else:
            print(rnd, {k: v for k, v in row.items() if k not in ("profile", "counters")}, flush=True)
        samples.append(row)
    if args.reference and not args.paired:
        with saved.open("xb") as stream:
            np.save(stream, state, allow_pickle=False)
    build = None
    if not args.reference:
        import gpu_execution
        native = Path(gpu_execution.__file__).resolve().parent / "_native"
        build = json.loads((native / "sha256.json").read_text())
        for binary, expected_hash in build.items():
            if sha256((native / binary).read_bytes()).hexdigest() != expected_hash:
                raise ValueError("native wheel identity mismatch")
    report = dict(device=device, binaries=build, solver_sha256=sha256((package / "full_swe_solver.py").read_bytes()).hexdigest(),
                  case=case, samples=samples, init_s=init_s, setup_s=setup_s,
                  settings={key: value for key, value in os.environ.items()
                            if key in ("GPU_EXECUTION_GROUP_TRANSFERS", "GPU_EXECUTION_COMPILER", "GPU_EXECUTION_REDUCER",
                                       "GPU_EXECUTION_TYPED_REPLAY", "GPU_EXECUTION_CONTRACT", "GPU_EXECUTION_TRANSACTIONS", "GPU_EXECUTION_SCAN",
                                       "GPU_EXECUTION_SEQUENCES", "GPU_EXECUTION_TYPED_READS",
                                       "GPU_EXECUTION_SWEEPS", "GPU_EXECUTION_INDIRECT",
                                       "GPU_EXECUTION_INDIRECT_BATCH")} if not args.reference else None,
                  shader=os.getenv("GPU_EXECUTION_STRUCTURED_SHADER") if not args.reference else None,
                  extended=os.getenv("GPU_EXECUTION_EXTENDED_SHADER") if not args.reference else None,
                  pointwise=os.getenv("GPU_EXECUTION_POINTWISE", "off") if not args.reference else None,
                  final_hash=sha256(state.tobytes()).hexdigest(),
                  median_s=median(s["loop_seconds"] for s in samples[1:]))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
