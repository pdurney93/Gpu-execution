# SPDX-License-Identifier: AGPL-3.0-only
"""Serial matched shallow-water qualification. See results/surface-gtx1050."""

import argparse
from time import perf_counter as now

import numpy as np


def compare(first, second):
    with np.load(first) as a, np.load(second) as b:
        start = now()
        if set(a.files) != set(b.files):
            raise ValueError("Different output schedules")
        np.testing.assert_array_equal(a["work"], b["work"])
        for name in a.files:
            if name == "work":
                continue
            x, y = a[name], b[name]
            print(
                name,
                "maximum absolute error",
                np.max(np.abs(x - y), axis=tuple(range(x.ndim - 1)) if name == "q" else None),
            )
            np.testing.assert_allclose(x, y, rtol=1.0e-6, atol=1.0e-7)
        print("independent comparison s", now() - start)


def north_channels(device, mode, path):
    """Two narrow channels wet every row of an otherwise dry floodplain."""
    from floodwarp import create_overland_solver

    ny, nx = 384, 768
    y, x = np.indices((ny, nx))
    river = (abs(x - 63.5) < 2) | (abs(x - 615.5) < 2)
    h = np.where(river, 0.45, 0.0)
    bed = -0.004 * y + np.where(river, 0.0, 1.0)
    start = now()
    solver = create_overland_solver(
        nx=nx,
        ny=ny,
        dx=10.0,
        dy=10.0,
        bed_elevation=bed,
        active_mask=np.ones_like(river),
        manning_n=0.035,
        device=device,
        execution_mode=mode,
        explicit_maximum_dt=1.0,
    )
    solver.set_water_depth(depth=h)
    solver.set_momentum(hu=0.0, hv=h * 0.45 ** (2.0 / 3.0) * 0.02 / 0.035)
    b = np.zeros((ny + 1, nx), dtype=int)
    b[0, river[0]] = 3
    b[-1, river[-1]] = 2
    solver.set_boundary_type_qy(boundary_type=b)
    solver.set_boundary_stage_qy(stage=np.full_like(b, 0.5, dtype=float))
    print("model s", now() - start)
    if device == "vulkan:0":
        print(solver.prepare(), solver.execution_diagnostics())
    before = solver.capture_device_state()
    print("warmup", solver.run_device_loop(duration=1.0))
    solver.restore_device_state(state=before)
    start = now()
    report = solver.run_device_loop(duration=90.0)
    end = now()
    q = solver.get_conservative_state()
    peak = solver.get_max_water_depth()
    vol = solver.get_cumulative_face_volumes()
    wall = now() - start
    print(report, "retrieval", wall - (end - start), "wall", wall, solver.cumulative_accounting())
    np.savez(
        path, q=q, peak=peak, x=vol["qx"], y=vol["qy"], work=[report["steps"], report["rejected_cfl_trials"]]
    )
    if device == "vulkan:0":
        solver.close()


def channel_case(mode, path):
    """Use the seven original channel output times and a warm captured graph."""
    import warp as wp
    from validation.hancock_channel import channel
    from python.gpu_execution.surface import Surface

    vk = mode == "vulkan"
    device = "cpu" if vk else "cuda:0"
    wp.init()
    start = now()
    solver, _ = channel(nx=256, ny=128, mode=None if mode in ("vulkan", "cuda") else mode, device=device)
    initial = solver.capture_state()
    print("fixture with initial snapshot s", now() - start, solver.execution_mode)
    if vk:
        start = now()
        plan = Surface.from_floodwarp(initial)
        saved = plan.checkpoint()
        print("setup s", now() - start, plan.settings)
        plan.run(1.0)
        plan.restore(saved)
    else:
        plan = solver
        print("warmup", solver.run_device_loop(duration=1.0, use_cuda_graph=True))
        # Same in-place graph warmup as FloodWarp validation/hancock_channel.py.
        for name, values in initial["arrays"].items():
            solver._fields[name].assign(values)
        solver.time, solver.steps = initial["time"], initial["steps"]
        solver.ctrl.assign(initial["control"])
        if solver._tiles is not None:
            solver._tiles.previous.fill_(1)
        wp.synchronize_device(device)
    elapsed = 0.0
    steps = 0
    rejected = 0
    solve = 0.0
    retrieval = 0.0
    gates = 0.0
    outputs = []
    start = now()
    for end in (90.0, 120.0, 210.0, 240.0, 330.0, 360.0, 480.0):
        if vk:
            report = plan.run(end - elapsed)
            solve += report["solve_s"]
            gates += report["balance_check_s"]
        else:
            report = plan.run_device_loop(duration=end - elapsed, use_cuda_graph=True)
            if report["graph_capture_seconds"]:
                raise RuntimeError("Unexpected graph recapture")
            solve += report["loop_seconds"]
        steps += report["steps"]
        rejected += report["rejected_cfl_trials"]
        elapsed = end
        t = now()
        outputs.append(plan.get_conservative_state())
        retrieval += now() - t
    print("wall s", now() - start, "solve s", solve, "outputs s", retrieval, "volume gate s", gates)
    print("steps", steps, "rejections", rejected)
    print(report if vk else plan.cumulative_accounting())
    if vk:
        plan.close()
    np.savez(path, q=outputs, work=[steps, rejected])


def run(device, path, graded=False, directional=False, geometric=False, limiter="adaptive"):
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
    params.update(
        limiter=limiter,
        cfl_policy="directional" if directional else "legacy",
        timestep_predictor="geometric" if geometric else "legacy",
    )
    if graded:
        params.update(dx=np.linspace(1.0, 3.0, nx), dy=np.linspace(2.0, 1.0, ny))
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
        if device == "cuda":
            q = solver.get_conservative_state()
            peak = solver.get_max_water_depth()
        else:
            q, peak = solver.get_state_and_peak()
        print("restore", start - t, "loop", end - start, "output", now() - end, report)
        if device == "cuda":
            print(solver.cumulative_accounting())
    start = now()
    volumes = solver.get_cumulative_face_volumes()
    if device == "vulkan":
        last = solver.get_face_discharge()
        incoming, outgoing = solver.get_boundary_volumes()
    else:
        last = dict(qx=solver.get_qx(), qy=solver.get_qy())
        incoming = solver._fields["inflow"].numpy().reshape(mask.shape)
        outgoing = solver._fields["outflow"].numpy().reshape(mask.shape)
    print("ledger retrieval s", now() - start)
    if device == "vulkan":
        solver.close()
    np.savez(
        path,
        q=q,
        peak=peak,
        volume_x=volumes["qx"],
        volume_y=volumes["qy"],
        qx=last["qx"],
        qy=last["qy"],
        inflow=incoming,
        outflow=outgoing,
        work=[report["steps"], report["rejected_cfl_trials"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cuda", "vulkan", "tiles", "hybrid", "compare"))
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--north", choices=("auto", "dense", "tiles", "hybrid"))
    cases.add_argument("--channel", action="store_true")
    cases.add_argument("--graded", action="store_true")
    parser.add_argument("--directional", action="store_true")
    parser.add_argument("--geometric", action="store_true")
    parser.add_argument("--limiter", choices=("adaptive", "mc", "minmod"), default="adaptive")
    parser.add_argument("path")
    parser.add_argument("candidate", nargs="?")
    args = parser.parse_args()
    if (args.channel or args.north or args.mode == "compare") and (
        args.directional or args.geometric or args.limiter != "adaptive"
    ):
        parser.error("Hancock options require a dam-break run")
    if args.mode == "compare":
        if not args.candidate:
            parser.error("supply both receipts")
        compare(args.path, args.candidate)
    elif args.north:
        if args.mode not in ("cuda", "vulkan"):
            parser.error("--north requires cuda or vulkan")
        north_channels(args.mode + ":0", args.north, args.path)
    elif args.channel:
        channel_case(args.mode, args.path)
    elif args.mode in ("tiles", "hybrid"):
        parser.error("tiles and hybrid require --channel")
    else:
        run(args.mode, args.path, args.graded, args.directional, args.geometric, args.limiter)
