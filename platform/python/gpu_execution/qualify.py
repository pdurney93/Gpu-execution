# SPDX-License-Identifier: AGPL-3.0-only
"""Compare a device with a CPU reference in separate Python processes."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np


CASES = Path(__file__).with_name("qualification_cases.py")


def execute(args, folder, *, reference=False):
    device = "cpu" if reference else args.device
    physical = device not in ("cpu", "vulkan-software")
    env = dict(os.environ, GPU_EXECUTION_DEVICE=device, GPU_EXECUTION_GPU_ONLY=str(int(physical)),
               GPU_EXECUTION_SOURCES=str(CASES), WARP_CHECKED="1", WARP_ORDERED="0",
               WARP_FLOAT="f64", CUDA_VISIBLE_DEVICES="-1")
    for name in ("WARP_IMPORT_ROOTS", "WARP_GLOBALS", "WARP_ONLY_KERNELS", "GPU_EXECUTION_CPU_ORDERED"):
        env.pop(name, None)
    cmd = [sys.executable, "-B"]
    if reference and args.reference_python:
        cmd = [args.reference_python, "-I", "-B"]
    cmd.extend([str(CASES), str(folder), device, str(args.seed), str(args.size),
                str(args.steps), str(1 if reference else args.repeat)])
    if reference and args.reference_python:
        cmd.append("--reference")
    subprocess.run(cmd, env=env, check=True)
    report = json.loads((folder / "execution.json").read_text())
    if not (reference and args.reference_python):
        validate_trace(report["trace"], device, 2 * (args.steps + 1))
    return report


def validate_trace(trace, device, routed):
    backend = "cpu" if device == "cpu" else "vulkan"
    if not trace or any(row["device"] != device or row["backend"] != backend
                        or not row["completed"] or row["skipped_launches"]
                        or row["launches"] < 1 or (backend == "vulkan" and
                        row["software"] != (device == "vulkan-software")) for row in trace):
        raise ValueError("missing, skipped or wrong-device kernel execution")
    counts = {}
    for row in trace:
        counts[row["name"]] = counts.get(row["name"], 0) + row["launches"]
    if counts.get("relax", 0) < 1 or any(counts.get(k) != routed // 2 for k in ("route32", "route64")):
        raise ValueError(f"incomplete workload {counts}")


def compare(reference, actual):
    errors = {}
    with np.load(reference) as expected, np.load(actual) as observed:
        if set(expected.files) != set(observed.files):
            raise ValueError("output fields differ")
        for name in expected.files:
            a, b = expected[name], observed[name]
            if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"invalid {name} shape, precision or values")
            tol = 4e-5 if a.dtype == np.float32 else 2e-12
            np.testing.assert_allclose(b, a, atol=tol, rtol=tol, err_msg=name)
            errors[name] = float(np.max(np.abs(a - b)))
    return errors


def qualify(args):
    with tempfile.TemporaryDirectory() as base:
        baseline, candidate = Path(base) / "baseline", Path(base) / "candidate"
        execute(args, baseline, reference=True)
        report = execute(args, candidate)
        report["max_abs_error"] = compare(baseline / "fields.npz", candidate / "fields.npz")
    row = report["trace"][0]
    report["workload"] = dict(schema=1, device=args.device, adapter=row["adapter"],
                              driver=row["driver"], seed=args.seed, size=args.size, steps=args.steps)
    report["reference"] = "warp-lang 1.17.0 CPU" if args.reference_python else "standalone CPU"
    report["median_seconds"] = median(report["seconds"][1:])
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        if not isinstance(previous, dict) or previous.get("workload") != report["workload"]:
            raise ValueError("timing comparison requires the same adapter, driver and workload")
        timing = previous.get("median_seconds")
        if type(timing) not in (float, int) or not np.isfinite(timing) or timing <= 0:
            raise ValueError("invalid baseline timing")
        if report["median_seconds"] > timing * (1 + args.max_slowdown):
            raise ValueError("warm median exceeds the selected performance budget")
    if args.max_growth_mib is not None:
        allocated = [sample["allocated_bytes"] for sample in report["memory"]]
        if max(allocated[1:]) - allocated[1] > args.max_growth_mib * 2**20:
            raise ValueError("live and cached allocations exceeded the warm growth budget")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-execution qualify", description=__doc__)
    parser.add_argument("--device", default="vulkan:0")
    parser.add_argument("--reference-python", help="Python with warp-lang 1.17.0 installed")
    parser.add_argument("--seed", type=int, default=891)
    parser.add_argument("--size", type=int, default=257)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-slowdown", type=float, default=0.20)
    parser.add_argument("--max-growth-mib", type=float)
    args = parser.parse_args(argv)
    if args.device not in ("cpu", "vulkan-software") and not (
            args.device.startswith("vulkan:") and args.device[7:].isascii() and args.device[7:].isdigit()):
        parser.error("select cpu, vulkan-software or vulkan:N")
    if args.device in ("cpu", "vulkan-software") and os.getenv("GPU_EXECUTION_GPU_ONLY") == "1":
        parser.error("GPU-only mode requires physical hardware")
    if args.max_growth_mib is not None and args.repeat < 3:
        parser.error("a growth comparison needs at least three repetitions")
    if args.size < 5 or args.repeat < 2 or args.steps < 2 or args.seed < 0:
        parser.error("require size >= 5, steps and repeat >= 2, seed >= 0")
    if any(not np.isfinite(v) or v < 0 for v in (args.max_slowdown, args.max_growth_mib) if v is not None):
        parser.error("budgets must be finite and nonnegative")
    if args.output.exists():
        parser.error("choose a new output file")
    try:
        report = qualify(args)
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    except (OSError, ValueError, AssertionError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"{args.device} passed against {report['reference']}, warm median {report['median_seconds']:.4f} s")


if __name__ == "__main__":
    main()
