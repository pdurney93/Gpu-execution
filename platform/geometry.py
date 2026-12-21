# SPDX-License-Identifier: AGPL-3.0-only
"""Compare three Warp 1.17.0 numerical workloads with an independent CPU run."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import warp as wp


DIGESTS = {
    "raymarch": "2e72bbed70600ed81de5f872a1ff69572fc37f628b64d936a5ee54021837c7cc",
    "sph": "715b4e3fe9d59b460740a01204f9edbca8690d0a08247e64f674858e059acdfa",
    "marching_cubes": "8ffbb617b9a18f1c0ed1d1151fa7c7604cec051f9bc20060d41b39b3d6ddd1f2",
}


def load(core, name):
    path = core / f"example_{name}.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"expected Warp 1.17.0 {path.name}")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def snapshots(core, target):
    ray = load(core, "raymarch").Example(height=64, width=128)
    ray.render()
    if str(ray.pixels.device) != target:
        raise ValueError("unexpected pixel device")
    yield "pixels", ray.pixels.numpy(), 2e-6

    particles = wp.zeros(62500, dtype=wp.vec3)
    if str(particles.device) != target:
        raise ValueError("unexpected particle device")
    wp.launch(load(core, "sph").initialize_particles, dim=len(particles),
              inputs=[particles, 0.8, 80.0, 80.0, 80.0])
    yield "positions", particles.numpy(), 8e-6

    make_field = load(core, "marching_cubes").make_field
    field = wp.zeros((64, 64, 64), dtype=float)
    if str(field.device) != target:
        raise ValueError("unexpected field device")
    for i, time in enumerate((0.0, 0.5, 1.0, 2.75)):
        wp.launch(make_field, dim=field.shape,
                  inputs=[-0.5, 0.5, 0.1, 0.5, 64, time], outputs=[field])
        yield f"field_{i}", field.numpy(), 2e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--device", help="candidate device, omit to save Warp CPU reference")
    args = parser.parse_args()
    candidate = getattr(wp, "__implementation__", "").startswith("gpu-execution")
    if wp.__version__ != "1.17.0" or candidate != (args.device is not None):
        raise ValueError("expected Warp CPU for reference or gpu-execution for candidate")
    target = args.device or "cpu"
    if not candidate:
        args.reference.mkdir()
    with wp.ScopedDevice(target) as device:
        print(device.name)
        for name, data, tolerance in snapshots(args.core, target):
            if data.dtype != np.float32 or not np.isfinite(data).all() or not np.any(data):
                raise ValueError(f"invalid {name}")
            path = args.reference / f"{name}.npy"
            if candidate:
                expected = np.load(path, allow_pickle=False)
                np.testing.assert_allclose(data, expected, rtol=0, atol=tolerance, strict=True)
                print(name, data.shape, "maximum absolute error", np.max(np.abs(data - expected)))
            else:
                with path.open("xb") as output:
                    np.save(output, data)


if __name__ == "__main__":
    main()
