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


def load_example(path):
    check_source(path)
    spec = importlib.util.spec_from_file_location("example_wave", path)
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
    module = load_example(args.source)
    args.output.mkdir()
    with wp.ScopedDevice(args.device) as device:
        require(str(device) == args.device, "unexpected device")
        print(f"Running {wp.__file__} on {device.name}")
        app = module.Example(stage_path=None)
        arrays = (app.sim_grid0, app.sim_grid1, app.sim_verts)
        require(all(str(a.device) == args.device for a in arrays), "array on unexpected device")
        require(app.sim_substeps == 16, "unexpected frame definition")
        start = time.perf_counter()
        for frame in range(1, max(BOUNDS) + 1):
            app.step()
            app.render()
            if frame in BOUNDS:
                fields = (app.sim_grid0.numpy(), app.sim_grid1.numpy(), app.sim_verts.numpy())
                validate_fields(fields)
                with (args.output / f"frame-{frame}.f32").open("xb") as snapshot:
                    for field in fields:
                        field.astype("<f4", copy=False).tofile(snapshot)
                print(f"Frame {frame}, elapsed {time.perf_counter() - start:.4f} s")
        if not reference:
            launches = wp.launch_count()
            require(launches == max(BOUNDS) * 33, f"unexpected launch count {launches}")
            print("Execution modes", module.wave_displace.execution_mode,
                  module.wave_solve.execution_mode, module.grid_update.execution_mode)
            print("Device statistics", wp.device_stats())


def read_snapshot(directory, frame):
    path = directory / f"frame-{frame}.f32"
    require(path.stat().st_size == 5 * POINTS * 4, "incomplete or extra field data")
    raw = np.fromfile(path, dtype="<f4").astype(np.float32, copy=False)
    fields = raw[:POINTS], raw[POINTS:2 * POINTS], raw[2 * POINTS:].reshape(POINTS, 3)
    validate_fields(fields)
    return fields


def compare(args):
    failures = []
    for frame, (abs_limit, rms_limit) in BOUNDS.items():
        reference = read_snapshot(args.reference, frame)
        candidate = read_snapshot(args.candidate, frame)
        for name, ref, actual in zip(("grid0", "grid1", "vertices"), reference, candidate, strict=True):
            diff = actual.astype(np.float64) - ref
            max_abs = float(np.max(np.abs(diff)))
            rms = float(np.sqrt(np.mean(diff ** 2)))
            rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref.astype(np.float64)))
            passed = max_abs <= abs_limit and rms <= rms_limit
            print(json.dumps(dict(frame=frame, field=name, max_abs=max_abs, rms=rms,
                                  rel_l2=rel_l2, minimum=float(actual.min()),
                                  maximum=float(actual.max()), passed=passed)))
            if not passed:
                failures.append(f"{frame}/{name}")
    require(not failures, "wave mismatches at " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("reference", "translated"):
        run = commands.add_parser(name)
        run.add_argument("source", type=Path)
        run.add_argument("output", type=Path)
        run.set_defaults(handler=simulate, device="cpu")
        if name == "translated":
            run.add_argument("device")
    comparison = commands.add_parser("compare")
    comparison.add_argument("reference", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.set_defaults(handler=compare)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
