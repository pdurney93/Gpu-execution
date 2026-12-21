# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the original Warp 1.17 graph and validate its full fields headlessly."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import warp as wp

SOURCE = "d6f76cba761b4471abb567fed353fe2eb5049dcbfe57aeb61b1f567a0924465a"
FRAMES = (1, 100, 1000)
MAX_ABS = 1e-5
RMS = 1e-6


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_example(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE,
            "expected unmodified Warp 1.17.0 example_graph_capture.py")
    spec = importlib.util.spec_from_file_location("core.example_graph_capture", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def snapshot(app):
    data = {}
    for name, shape in (("x", (128,)), ("y", (128,)), ("pixel_values", (128, 128))):
        field = getattr(app, name).numpy()
        require(field.dtype == np.float32 and field.shape == shape, f"invalid {name} layout")
        require(np.isfinite(field).all() and np.any(field), f"invalid {name} values")
        data[name] = field.copy()
    return data


def compare(path, data):
    with np.load(path, allow_pickle=False) as reference:
        for key in ("x", "y"):
            np.testing.assert_array_equal(data[key], reference[key])
        ref = reference["pixel_values"].astype(np.float64)
        delta = data["pixel_values"] - ref
        maximum = float(np.max(np.abs(delta)))
        rms = float(np.sqrt(np.mean(delta ** 2)))
        relative = float(np.linalg.norm(delta) / np.linalg.norm(ref))
        print(json.dumps(dict(snapshot=path.name, max_abs=maximum, rms=rms, rel_l2=relative)))
        return maximum <= MAX_ABS and rms <= RMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--device", help="candidate selector, omit for the independent CPU reference")
    args = parser.parse_args()
    require(wp.__version__ == "1.17.0", "expected Warp 1.17.0")
    if args.device is None:
        require(not hasattr(wp, "__implementation__"), "expected original Warp CPU")
        args.reference.mkdir()
    else:
        require(getattr(wp, "__implementation__", "").startswith("gpu-execution"),
                "expected gpu-execution extension")
    module = load_example(args.source)
    failures = []
    target = args.device or "cpu"
    with wp.ScopedDevice(target) as device:
        print(wp.__file__, device.name)
        app = module.Example()
        for array in (app.x, app.y, app.pixel_values):
            require(str(array.device) == target, "unexpected device")
        for frame in range(1, FRAMES[-1] + 1):
            app.step()
            if frame not in FRAMES:
                continue
            fields = snapshot(app)
            path = args.reference / f"frame-{frame}.npz"
            if args.device is None:
                np.savez(path, **fields)
            elif not compare(path, fields):
                failures.append(frame)
        if args.device is not None:
            print("Execution modes", module.fbm.execution_mode, module.slide.execution_mode)
            print("Device statistics", wp.device_stats())
            require(wp.launch_count() == 17 * FRAMES[-1], "expected 17 launches per frame")
    require(not failures, f"graph mismatches at frames {failures}")


if __name__ == "__main__":
    main()
