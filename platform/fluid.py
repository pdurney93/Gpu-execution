# SPDX-License-Identifier: AGPL-3.0-only
"""Run Warp 1.17.0's unchanged headless fluid example and check all seven fields."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


SHA256 = "2386b0c817144ad21176afa8bec0ea58a6fda08e7e9f8f97e3655e43df6fba0c"
FIELDS = ("u0", "u1", "rho0", "rho1", "p0", "p1", "div")
KERNELS = ("init", "integrate", "divergence", "pressure_solve", "pressure_apply", "advect")
# Maximum error relative to reference peak, and RMS relative to reference RMS.
BOUNDS = {1: (2e-5, 2e-6), 5: (2e-4, 2e-5), 20: (2e-3, 2e-4)}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def load_example(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == SHA256,
            "expected the original Warp 1.17.0 example_fluid.py")
    spec = importlib.util.spec_from_file_location("example_fluid", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate(name, field):
    expected = (256, 128, 2) if name in ("u0", "u1") else (256, 128)
    require(field.shape == expected and field.dtype == np.float32,
            f"{name} has unexpected shape or precision")
    require(np.isfinite(field).all() and np.any(field), f"{name} is non-finite or empty")
    if name in ("rho0", "rho1"):
        require(field.min() >= 0 and field.max() <= 1, f"{name} outside density bounds")


def run(args):
    import warp as wp

    reference = args.command == "reference"
    require(wp.__version__ == "1.17.0", "requires Warp 1.17.0")
    if reference:
        require(not hasattr(wp, "__implementation__"), "expected original NVIDIA Warp")
    else:
        require(getattr(wp, "__implementation__", "").startswith("gpu-execution"),
                "expected the compiled compatibility extension")
    module = load_example(args.source)
    args.output.mkdir()
    with wp.ScopedDevice(args.device) as device:
        require(str(device) == args.device, "unexpected device")
        print(wp.__file__, device.name)
        if not reference:
            for name in KERNELS:
                print(name, getattr(module, name).execution_mode)
        app = module.Example()
        require(app.use_graph_capture and app.iterations == 100 and app.sim_substeps == 2,
                "expected two substeps with 100 captured Jacobi iterations each")
        if not reference:
            wp.start_kernel_trace(device)
        for frame in range(1, args.frames + 1):
            app.step()
            if frame not in BOUNDS:
                continue
            fields = {}
            for name in FIELDS:
                array = getattr(app, name)
                require(str(array.device) == args.device, f"{name} on unexpected device")
                fields[name] = array.numpy()
                validate(name, fields[name])
            with (args.output / f"{frame}.npz").open("xb") as file:
                np.savez(file, **fields)
            if not reference:
                print("Frame", frame, wp.device_stats())
        if not reference:
            trace = wp.stop_kernel_trace()
            with (args.output / "trace.json").open("x") as file:
                json.dump(trace, file, indent=2)
            # Physical submissions can include checks or copies. Count
            # logical launches per kernel, including all graph replays.
            counts = Counter()
            for row in trace:
                print(row["name"], row["execution_path"], row["launches"])
                require(row["completed"] and row["device"] == args.device, "unexpected trace")
                counts[row["name"]] += row["launches"]
            expected = dict.fromkeys(KERNELS, 2 * args.frames)
            expected["pressure_solve"] *= 100
            require(counts == expected, f"unexpected kernel launches {counts}")


def compare(args):
    failures = []
    for frame, (peak_limit, rms_limit) in BOUNDS.items():
        if frame > args.frames:
            break
        path = f"{frame}.npz"
        with np.load(args.reference / path) as reference, np.load(args.candidate / path) as candidate:
            for name in FIELDS:
                validate(name, reference[name])
                validate(name, candidate[name])
                oracle = reference[name].astype(np.float64)
                diff = candidate[name] - oracle
                absolute = float(np.abs(diff).max())
                relative = absolute / float(np.abs(oracle).max())
                rms = float(np.sqrt(np.mean(diff ** 2)))
                rel_l2 = rms / float(np.sqrt(np.mean(oracle ** 2)))
                passed = relative <= peak_limit and rel_l2 <= rms_limit
                print(json.dumps(dict(frame=frame, field=name, max_abs=absolute,
                                      peak_relative=relative, rms=rms, rel_l2=rel_l2, passed=passed)))
                if not passed:
                    failures.append(f"{frame}/{name}")
    require(not failures, "fluid mismatch at " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("reference", "translated", "compare"):
        sub = commands.add_parser(command)
        sub.add_argument("--frames", type=int, choices=BOUNDS, default=max(BOUNDS))
        if command == "compare":
            sub.add_argument("reference", type=Path)
            sub.add_argument("candidate", type=Path)
            sub.set_defaults(handler=compare)
        else:
            sub.add_argument("source", type=Path)
            sub.add_argument("output", type=Path)
            sub.set_defaults(handler=run, device="cpu")
            if command == "translated":
                sub.add_argument("device")
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
