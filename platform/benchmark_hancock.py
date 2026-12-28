# SPDX-License-Identifier: AGPL-3.0-only
"""Qualify FloodWarp's explicit Hancock channel with dry banks and roughness."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from benchmark_device import adapter_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--shape", type=int, nargs=2, metavar=("NY", "NX"), default=[128, 256])
    parser.add_argument("--duration", type=float, default=4.)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    pairs = parser.add_mutually_exclusive_group(required=True)
    pairs.add_argument("--reference", action="store_true", help="use CUDA and save a checkpoint")
    pairs.add_argument("--cuda-target", type=Path, help="compare to a same-card CUDA JSON and checkpoint")
    args = parser.parse_args()
    saved = args.output.with_suffix(".npy")
    if args.output.exists() or saved.exists() or args.output == saved:
        parser.error("supply a new JSON output path")
    if min(args.shape) < 8 or args.duration <= 0 or args.repeat < 1 or not np.isfinite(args.duration):
        parser.error("use dimensions >= 8, positive duration and repetitions")
    root = args.repo.resolve(strict=True)
    package = root / "src/floodwarp"
    device = ("cuda:" if args.reference else "vulkan:") + str(args.ordinal)
    if not args.reference:
        os.environ.update(GPU_EXECUTION_DEVICE=device, GPU_EXECUTION_GPU_ONLY="1",
                          GPU_EXECUTION_SOURCES=str(package), GPU_EXECUTION_RUNTIME="portable",
                          WARP_CHECKED="1", WARP_ORDERED="0", WARP_FLOAT="f64",
                          WARP_IMPORT_ROOTS=str(package))
    sys.path[:0] = [str(root), str(package.parent)]
    start = perf_counter()
    import warp as wp
    if ("Rust" in getattr(wp, "__implementation__", "")) == args.reference or wp.__version__ != "1.17.0":
        parser.error("use the portable runtime and a separate NVIDIA Warp 1.17.0 interpreter")
    if args.reference:
        wp.config.enable_backward = False
    from validation.hancock_channel import channel
    wp.init()
    adapter = adapter_key(wp, device)
    if not adapter:
        parser.error("cannot identify physical adapter")
    init_s = perf_counter() - start
    case = dict(shape=args.shape, duration=args.duration, adapter=adapter, mode="dense",
                source=sha256((root / "validation/hancock_channel.py").read_bytes()).hexdigest())
    target = None
    if args.cuda_target:
        target = json.loads(args.cuda_target.read_text())
        if not (target["device"].startswith("cuda:") and case == target["case"]):
            parser.error("use the matching same-card CUDA case")
        expected = np.load(args.cuda_target.with_suffix(".npy"), allow_pickle=False)
        if target["final_hash"] != sha256(expected.tobytes()).hexdigest():
            parser.error("CUDA checkpoint mismatch")
    ny, nx = args.shape
    start = perf_counter()
    model, river = channel(nx=nx, ny=ny, mode="dense", device=device)
    initial = model.capture_state()
    depth = model.get_water_depth()
    if not ((depth[river] > 0).all() and (depth[~river] == 0).all()):
        raise ValueError("expected dry banks and a wet channel")
    wp.synchronize_device(device)
    setup_s = perf_counter() - start
    samples = []
    baseline = None
    for rnd in range(args.repeat + 1):
        start = perf_counter()
        # Use the validation fixture's in-place reset to preserve graph addresses.
        for name, values in initial["arrays"].items():
            model._fields[name].assign(values)
        model.time, model.steps = initial["time"], initial["steps"]
        model.ctrl.assign(initial["control"])
        wp.synchronize_device(device)
        before = None if args.reference else wp.device_stats(device)
        tick = perf_counter()
        result = model.run_device_loop(duration=args.duration)
        wp.synchronize_device(device)
        wall = perf_counter() - tick
        counts = {}
        if args.reference:
            if not result["cuda_graph"] or (rnd and result["graph_capture_seconds"]):
                raise RuntimeError("native CUDA did not reuse its graph")
        else:
            after = wp.device_stats(device)
            for key in ("dispatches", "d2h_count", "d2h_bytes", "synchronizations", "replay_hits"):
                counts[key] = after[key] - before[key]
            if counts["dispatches"] <= 0:
                raise RuntimeError("missing Vulkan dispatches")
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
                                      "dt_max_s", "cuda_graph", "graph_capture_seconds", "compilation_seconds")}
        row.update(wall_s=wall, total_s=perf_counter() - start, residual_m3=budget["residual"], counters=counts)
        if target:
            np.testing.assert_allclose(state, expected, rtol=0., atol=1.e-10, equal_nan=False)
            row["max_error"] = float(np.max(np.abs(state - expected)))
            for key in ("steps", "rejected_cfl_trials"):
                if row[key] != target["samples"][0][key]:
                    raise ValueError(f"different Hancock {key}")
        print(rnd, row, flush=True)
        samples.append(row)
    if args.reference:
        with saved.open("xb") as stream:
            np.save(stream, state, allow_pickle=False)
    report = dict(device=device, case=case, samples=samples, init_s=init_s, setup_s=setup_s,
                  final_hash=sha256(state.tobytes()).hexdigest(),
                  median_s=median(s["loop_seconds"] for s in samples[1:]))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
