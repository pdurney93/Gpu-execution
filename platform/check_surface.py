# SPDX-License-Identifier: AGPL-3.0-only
"""Serial matched shallow-water qualification. See results/surface-gtx1050."""

import argparse
from time import perf_counter as now

import numpy as np


def compare(first, second):
    with np.load(first) as a, np.load(second) as b:
        start = now()
        np.testing.assert_array_equal(a["work"], b["work"])
        for name in ("q", "peak"):
            x, y = a[name], b[name]
            print(name, "maximum absolute error", np.max(np.abs(x - y), axis=(0, 1)))
            np.testing.assert_allclose(x, y, rtol=1.0e-6, atol=1.0e-7)
        print("independent comparison s", now() - start)


def run(device, path):
    nx, ny = 512, 256
    duration = 4.0
    if device == "cuda":
        import warp as wp
        from floodwarp.solver_factory import create_overland_solver

        wp.init()
    else:
        from python.gpu_execution.surface import Surface
    t = now()
    y, x = np.indices((ny, nx))
    mask = (x - nx * 0.5) ** 2 + (y - ny * 0.5) ** 2 >= (ny / 8.0) ** 2
    bed = 0.01 * np.sin(x * 0.03) + 0.015 * np.cos(y * 0.07) - x * 0.0001
    depth = np.where(mask, np.where(x < nx * 0.35, 0.55, np.where(x < nx * 0.85, 0.17, 0.0)), 0.0)
    bx = np.zeros((ny, nx + 1), np.int32)
    bx[:, 0] = 3
    bx[:, -1] = 2
    by = np.zeros((ny + 1, nx), np.int32)
    by[0] = 3
    sx = np.full(bx.shape, 0.61)
    sy = np.full(by.shape, 0.1)
    rain = np.where(mask, 1.5e-5, 0)
    infil = np.where(mask, 8e-6, 0)
    params = dict(dx=2.0, dy=1.5, bed_elevation=bed, active_mask=mask, manning_n=np.full_like(bed, 0.03))
    hu = depth * 0.025
    hv = depth * -0.05
    print("prep", now() - t)
    t = now()
    if device == "cuda":
        solver = create_overland_solver(nx=nx, ny=ny, device="cuda:0", explicit_maximum_dt=0.5, **params)
        solver.set_water_depth(depth=depth)
        solver.set_momentum(hu=hu, hv=hv)
        solver.set_boundary_type_qx(boundary_type=bx)
        solver.set_boundary_type_qy(boundary_type=by)
        solver.set_boundary_stage_qx(stage=sx)
        solver.set_boundary_stage_qy(stage=sy)
        solver.set_source_rates(rain=rain, infil=infil)
        wp.synchronize()
        print(type(solver), solver.execution_mode, solver.manning_precision)
        orig = solver.capture_state()
    else:
        solver = Surface(
            **params,
            depth=depth,
            hu=hu,
            hv=hv,
            boundary_x=bx,
            boundary_y=by,
            stage_x=sx,
            stage_y=sy,
            rain=rain,
            infiltration=infil,
            maximum_dt=0.5,
        )
        print(solver.settings)
        orig = solver.checkpoint()
    print("setup", now() - t)
    for trial in range(2):
        t = now()
        if trial:
            if device == "cuda":
                solver.restore_state(state=orig)
                wp.synchronize()
            else:
                solver.restore(orig)
        start = now()
        if device == "cuda":
            report = solver.run_device_loop(duration=duration, use_cuda_graph=True)
        else:
            report = solver.run(duration)
        end = now()
        q = solver.get_conservative_state()
        peak = solver.get_max_water_depth()
        print("restore", start - t, "loop", end - start, "output", now() - end, report)
        if device == "cuda":
            print(solver.cumulative_accounting())
    if device == "vulkan":
        solver.close()
    np.savez(path, q=q, peak=peak, work=[report["steps"], report["rejected_cfl_trials"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cuda", "vulkan", "compare"))
    parser.add_argument("path")
    parser.add_argument("candidate", nargs="?")
    args = parser.parse_args()
    if args.mode == "compare":
        if not args.candidate:
            parser.error("supply both receipts")
        compare(args.path, args.candidate)
    else:
        run(args.mode, args.path)
