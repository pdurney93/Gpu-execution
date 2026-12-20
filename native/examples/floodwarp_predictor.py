# SPDX-License-Identifier: AGPL-3.0-or-later
"""Produce a closed 2D test interval with FloodWarp's public Python API.

Run in the FloodWarp environment. Import the result in a separate native
DarcyWarp installation with examples/native_coupling.py.
"""

import argparse

import numpy as np


def produce(path, method):
    from floodwarp import create_overland_solver

    ny, nx, dx = 9, 13, 1.0
    active = np.ones((ny, nx), dtype=np.int32)
    bed = np.full((ny, nx), 2.0)
    options = {}
    if method == "li":
        options.update(track_cumulative_face_volumes=True, track_absolute_face_volumes=True)
    surface = create_overland_solver(
        solver_method=method,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dx,
        bed_elevation=bed,
        manning_n=np.full_like(bed, 0.035),
        active_mask=active,
        device="cpu",
        **options,
    )
    depth = np.full((ny, nx), 0.3)
    depth[ny // 2, nx // 2] += 0.015
    surface.set_water_depth(depth=depth)
    start = surface.get_water_depth().copy()
    # CPU diagnostics may expose live NumPy views into solver storage.
    before = {
        k: np.array(v, copy=True)
        for k, v in surface.get_cumulative_face_volumes().items()
        if v is not None
    }
    # One accepted hydraulic step, with no rainfall, infiltration or open
    # boundaries. Do not approximate the transported volume as final q * dt.
    dt = surface.step(remaining_time=0.05)
    after = surface.get_cumulative_face_volumes()
    faces = {}
    for axis in ("qx", "qy"):
        key = axis if axis in before else f"cumulative_net_{axis}_volume_m3"
        faces[axis + "_volume"] = np.asarray(after[key]) - np.asarray(before[key])
        absolute = f"cumulative_abs_{axis}_volume_m3"
        if after.get(absolute) is not None:
            faces["absolute_" + axis] = np.asarray(after[absolute]) - np.asarray(before[absolute])
    np.savez(
        path,
        active=active,
        surface_bed=bed,
        dx=dx,
        start_time=0.0,
        end_time=dt,
        water_depth_start=start,
        water_depth_end=surface.get_water_depth(),
        **faces,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--method", choices=("fv1_hancock", "fv1", "li", "fv2"), default="fv1_hancock")
    args = parser.parse_args()
    produce(args.path, args.method)
