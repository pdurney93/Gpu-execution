# SPDX-License-Identifier: AGPL-3.0-only
"""Headless differential test for NVIDIA Warp's unchanged example_wave.py."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np


SOURCE_SHA256 = "d07adc9c407b39819dbe50ed8dfaf20f570e2839ea8a2be37939ff0055293cda"
POINTS = 128 * 128
# Frame number -> maximum absolute and RMS errors on each height field.
# These bounds are in simulation units, with imposed displacement 0.5.
BOUNDS = {1: (1e-5, 1e-6), 100: (1e-3, 1e-4), 300: (3e-3, 3e-4)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_source(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == SOURCE_SHA256, f"{path} differs from Warp 1.17.0 ({digest})")


def load_example(path, *, trace=False):
    check_source(path)
    module_name = "core.example_wave" if trace else "example_wave"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_fields(fields):
    heights, previous, vertices = fields
    for field, shape in zip(fields, [(POINTS,), (POINTS,), (POINTS, 3)], strict=True):
        require(field.dtype == np.float32, "expected FP32")
        require(field.shape == shape, f"unexpected shape {field.shape}")
        require(np.isfinite(field).all(), "non-finite wave field")
    require(np.any(heights) and np.any(previous), "missing wave displacement")
    np.testing.assert_array_equal(vertices[:, 1], heights)
    z, x = np.indices((128, 128))
    np.testing.assert_array_equal(vertices[:, 0], (x.ravel() * 0.1).astype(np.float32))
    np.testing.assert_array_equal(vertices[:, 2], (z.ravel() * 0.1).astype(np.float32))


def simulate(args):
    import warp as wp

    reference = args.command == "reference"
    require(wp.__version__ == "1.17.0", "expected Warp 1.17.0 API")
    if reference:
        require(not hasattr(wp, "__implementation__"), "expected original NVIDIA Warp")
    else:
        require(getattr(wp, "__implementation__", "").startswith("gpu-execution"),
                "expected compiled gpu-execution extension")
    trace = not reference and args.trace_against is not None
    require(not (trace and args.single_step), "inventory traces require original frame scheduling")
    unit = "step" if args.single_step else "frame"
    module = load_example(args.source, trace=trace)
    args.output.mkdir()
    with wp.ScopedDevice(args.device) as device:
        require(str(device) == args.device, "unexpected device")
        print(f"Running {wp.__file__} on {device.name}")
        app = module.Example(stage_path=None)
        arrays = (app.sim_grid0, app.sim_grid1, app.sim_verts)
        require(all(str(a.device) == args.device for a in arrays), "array on unexpected device")
        require(app.sim_substeps == 16, "unexpected frame definition")
        if args.single_step:
            # Change only the frequency of the mesh update. Preserve sim_dt.
            app.sim_substeps = 1
        if trace:
            wp.start_kernel_trace(args.device)
        start = time.perf_counter()
        for frame in range(1, max(BOUNDS) + 1):
            app.step()
            app.render()
            if frame in BOUNDS:
                fields = (app.sim_grid0.numpy(), app.sim_grid1.numpy(), app.sim_verts.numpy())
                validate_fields(fields)
                with (args.output / f"{unit}-{frame}.f32").open("xb") as snapshot:
                    for field in fields:
                        field.astype("<f4", copy=False).tofile(snapshot)
                print(f"{unit} {frame}, elapsed {time.perf_counter() - start:.4f} s")
        if trace:
            records = wp.stop_kernel_trace()
        if not reference:
            launches = wp.launch_count()
            require(launches == max(BOUNDS) * (2 * app.sim_substeps + 1), f"unexpected launch count {launches}")
            print("Execution modes", module.wave_displace.execution_mode,
                  module.wave_solve.execution_mode, module.grid_update.execution_mode)
            print("Device statistics", wp.device_stats())
    if trace:
        counts = {}
        for row in records:
            require(row["module"] == "core.example_wave" and row["completed"], "invalid trace")
            counts[row["name"]] = counts.get(row["name"], 0) + row["launches"]
        frames = max(BOUNDS)
        expected = {"wave_displace": frames * 16, "wave_solve": frames * 16, "grid_update": frames}
        require(counts == expected, f"unexpected wave trace {counts}")
        results = compare_fields(args.trace_against, args.output)
        report = {
            "device": args.device,
            "scenario": "wave",
            "scope": "Warp 1.17.0 CPU vs headless numerical sequence at frames 1, 100, 300",
            "level": "sequence",
            "trace": records,
            "fields": results,
            "validated": all(row["passed"] for row in results),
        }
        with (args.output / "comparison.json").open("x") as output:
            json.dump(report, output, indent=2)
            output.write("\n")
        check_results(results)


def read_snapshot(directory, frame, unit):
    path = directory / f"{unit}-{frame}.f32"
    require(path.stat().st_size == 5 * POINTS * 4, "incomplete or extra field data")
    raw = np.fromfile(path, dtype="<f4").astype(np.float32, copy=False)
    fields = raw[:POINTS], raw[POINTS:2 * POINTS], raw[2 * POINTS:].reshape(POINTS, 3)
    validate_fields(fields)
    return fields


def compare_fields(reference_dir, candidate_dir, unit="frame"):
    results = []
    for frame, (abs_limit, rms_limit) in BOUNDS.items():
        reference = read_snapshot(reference_dir, frame, unit)
        candidate = read_snapshot(candidate_dir, frame, unit)
        for name, ref, actual in zip(("grid0", "grid1", "vertices"), reference, candidate, strict=True):
            diff = actual.astype(np.float64) - ref
            max_abs = float(np.max(np.abs(diff)))
            rms = float(np.sqrt(np.mean(diff ** 2)))
            rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref.astype(np.float64)))
            passed = max_abs <= abs_limit and rms <= rms_limit
            result = dict(frame=frame, unit=unit, field=name, max_abs=max_abs, rms=rms,
                          rel_l2=rel_l2, minimum=float(actual.min()),
                          maximum=float(actual.max()), passed=passed)
            print(json.dumps(result))
            results.append(result)
    return results


def check_results(results):
    failures = [f"{row['frame']}/{row['field']}" for row in results if not row["passed"]]
    require(not failures, "wave mismatches at " + ", ".join(failures))


def compare(args):
    unit = "step" if args.single_step else "frame"
    check_results(compare_fields(args.reference, args.candidate, unit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("reference", "translated"):
        run = commands.add_parser(name)
        run.add_argument("--single-step", action="store_true",
                         help="update the mesh after each integration step")
        run.add_argument("source", type=Path)
        run.add_argument("output", type=Path)
        run.set_defaults(handler=simulate, device="cpu")
        if name == "translated":
            run.add_argument("device")
            run.add_argument("--trace-against", type=Path, metavar="REFERENCE",
                             help="record sequence evidence against trusted Warp CPU snapshots")
    comparison = commands.add_parser("compare")
    comparison.add_argument("--single-step", action="store_true")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.set_defaults(handler=compare)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
