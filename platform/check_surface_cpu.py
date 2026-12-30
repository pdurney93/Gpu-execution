# SPDX-License-Identifier: AGPL-3.0-only
"""Compare whole resident intervals on the FloodWarp perennial channel."""
import argparse
import time

import numpy as np
from gpu_execution.surface_cpu import CpuSurface
from validation.hancock_channel import channel


def build(nx, ny, mode):
    solver, _ = channel(nx=nx, ny=ny, mode=mode, device="cpu", timestep_predictor="damped")
    return solver


def run(nx, ny, duration):
    for mode in ("dense", "tiles"):
        warm = build(nx, ny, mode)
        warm.run_device_loop(duration=1., use_cuda_graph=False)
        del warm
        started = time.perf_counter()
        solver = build(nx, ny, mode)
        prepared = time.perf_counter()-started
        initial = solver.capture_state()
        result = solver.run_device_loop(duration=duration, use_cuda_graph=False)
        print("Warp", mode, "setup", prepared, result, solver.cumulative_accounting(), flush=True)
    reference = solver.get_conservative_state()
    for mode in ("dense", "compact", "auto"):
        for threads in (1, 2, 4):
            started = time.perf_counter()
            with CpuSurface.from_floodwarp(initial, threads=threads, execution_mode=mode) as plan:
                prepared = time.perf_counter()-started
                saved = plan.checkpoint()
                checkpoint = time.perf_counter()-started-prepared
                plan.run(1.)
                plan.restore(saved)
                started = time.perf_counter()
                stats = plan.run(duration)
                loop = time.perf_counter()-started
                q = plan.get_conservative_state()
                output = time.perf_counter()-started-loop
                error = np.max(abs(q-reference), axis=(0, 1))
                print("Rust", mode, threads, plan.settings, stats, plan.metrics(),
                      "prepare", prepared, "checkpoint", checkpoint, "call", loop,
                      "output", output, "max errors", error, flush=True)
                for name in ("steps", "rejected_cfl_trials"):
                    assert stats[name] == result[name]
                np.testing.assert_allclose(q, reference, atol=1.e-7, rtol=1.e-6)
                np.testing.assert_allclose(plan.get_max_water_depth(), solver.get_max_water_depth(), atol=1.e-7)
                for axis, values in solver.get_cumulative_face_volumes().items():
                    np.testing.assert_allclose(plan.get_cumulative_face_volumes()[axis], values,
                                               atol=1.e-6, rtol=1.e-6)


def check_pressure_trajectory(*, smooth, local=False):
    """Probe the composite pressure map on a frozen clock, including wall corrections."""
    from floodwarp import create_overland_solver

    shape = (39, 97) if local else (9, 17)
    rng = np.random.default_rng(7107)
    n = int(np.prod(shape))
    # For the original realization max |second difference of eta| is
    # 0.00166 m. The 125x exposure screen correctly keeps it explicit.
    # Preserve it and also exercise the projected operator on smooth water.
    amplitude = .00001 if smooth else .0001
    initial = dict(depth=1.+2.*amplitude*rng.normal(size=shape), bed=amplitude*rng.normal(size=shape),
                   hu=.012+.003*rng.normal(size=shape), hv=.022+.003*rng.normal(size=shape),
                   manning=np.full(shape,.025))
    direction = {key: .003*rng.normal(size=shape) for key in initial}
    ids = np.arange(n)
    if local:
        y,x = np.indices(shape)
        block = (abs(x-48)<=2) & (abs(y-19)<=2)
        initial["depth"] += .08*block
        initial["hu"] += .2*block
        initial["hv"] += .1*block
        ids = np.unique(np.r_[ids[::37], n//2+np.arange(-15,16)])
    requests = [(key, ids) for key in ("depth","hu","hv","flux_x","volume_y")]

    def state(epsilon):
        fields = {key: values+epsilon*direction[key] for key, values in initial.items()}
        model = create_overland_solver(
            nx=shape[1], ny=shape[0], dx=1., dy=1., device="cpu", active_mask=np.ones(shape,bool),
            manning_n=fields["manning"], manning_precision="fp64", bed_elevation=fields["bed"],
            implicit_gravity=True, local_switching=local)
        model.set_water_depth(depth=fields["depth"])
        model.set_momentum(hu=fields["hu"], hv=fields["hv"])
        return model.capture_state()

    with CpuSurface.from_floodwarp(state(0.), linearize=True, pressure_layout="packed") as plan:
        origin = plan.checkpoint()
        stats = plan.run(.41, record_clock=True)
        assert bool(stats["local_steps"]) == local
        if smooth:
            assert stats["pressure_steps"] == stats["steps"] == 1
        else:
            assert stats["pressure_steps"] == 0 and stats["steps"] > 1
        clock = stats["schedule"]
        truth = plan.gauges(requests)
        plan.restore(origin)
        plan.set_direction(direction)
        plan.replay_steps(clock,tangent=True)
        np.testing.assert_array_equal(plan.gauges(requests), truth)
        tangent = plan.gauges(requests, tangent=True)
        seeds = rng.normal(size=(len(requests),len(ids)))
        plan.begin_reverse()
        plan.seed_reverse([(name, cells, seeds[i]) for i, (name,cells) in enumerate(requests)])
        plan.reverse_steps(origin, clock, checkpoints=1)
        dot = sum(plan.gradient(key) @ values.ravel() for key,values in direction.items())
        print("Hydraulic transpose", stats["pressure_steps"], tangent @ seeds.ravel(), dot, flush=True)
        np.testing.assert_allclose(tangent @ seeds.ravel(), dot, rtol=1.e-7, atol=1.e-10)
    check = []
    # The x slope immediately upstream of gauge 3034 crosses zero at
    # -1.21e-7. Stay on the executed limiter branch on both sides.
    eps = 1.e-7 if local else 1.e-6
    if local:
        eta = initial["depth"] + initial["bed"]
        deta = direction["depth"] + direction["bed"]
        assert eta[30, 93] - eta[30, 92] > eps * abs(deta[30, 93] - deta[30, 92])
    for amount in (0., eps, -eps):
        with CpuSurface.from_floodwarp(state(amount)) as plan:
            plan.replay_steps(clock)
            check.append(plan.gauges(requests))
    np.testing.assert_array_equal(check[0],truth)
    numeric = (check[1]-check[2])/(2.*eps)
    print("Hydraulic derivative", len(clock), np.max(abs(tangent-numeric)), flush=True)
    np.testing.assert_allclose(tangent,numeric,rtol=1.e-5,atol=5.e-8)


def check_gravity():
    from check_floodwarp import compare_pressure_actions
    from check_gravity import corridor
    from floodwarp import create_overland_solver

    y, x = np.indices((5, 9))
    reference = create_overland_solver(
        nx=9, ny=5, dx=2., dy=2., active_mask=np.ones_like(y, dtype=bool),
        bed_elevation=np.zeros_like(x), manning_n=0., device="cpu",
        implicit_gravity=True, local_switching=False, explicit_maximum_dt=2.)
    reference.set_water_depth(depth=1. + .003*np.cos(np.pi*(x+.5)/9))
    with CpuSurface.from_floodwarp(reference.capture_state()) as plan:
        for interval in (1.26, .5):
            reference.run_device_loop(duration=interval)
            plan.run(interval)
            compare_pressure_actions(plan, reference)

    for local in (False, True):
        y, x = np.indices((39, 97))
        raised = (abs(x-48) <= 2) & (abs(y-19) <= 2)
        solver = create_overland_solver(
            nx=97, ny=39, dx=2., dy=2., device="cpu", bed_elevation=np.zeros_like(x), manning_n=0., active_mask=np.ones_like(raised),
            implicit_gravity=True, local_switching=local)
        solver.set_water_depth(depth=1.+.08*raised)
        solver.set_momentum(hu=.2*raised, hv=.1*raised)
        solver.set_source_rates(rain=2.e-5, infil=1.e-5)
        qualify_projection(solver, 1.2, local)
    explicit, dt = corridor("cpu", implicit_gravity=False, local_switching=False)
    with CpuSurface.from_floodwarp(explicit.capture_state(), threads=4) as plan:
        report = plan.run(dt)
        reference = explicit.run_device_loop(duration=dt)
        print("Corridor explicit", report["steps"], report["solve_s"], plan.metrics(),
              reference["loop_seconds"], flush=True)
        assert report["steps"] == reference["steps"]
        np.testing.assert_allclose(plan.get_conservative_state(), explicit.get_conservative_state(), atol=1.e-9)
    solver, dt = corridor("cpu", implicit_gravity=True, local_switching=True)
    qualify_projection(solver, dt, False)


def qualify_projection(solver, duration, band):
    initial = solver.capture_state()
    reference = solver.run_device_loop(duration=duration)
    expected = solver.get_conservative_state()
    print("Warp pressure", reference, solver.cumulative_accounting(), flush=True)
    for method, layout in (("pcg", "packed"), ("chebyshev", "dense"), ("chebyshev", "packed")):
        with CpuSurface.from_floodwarp(initial, threads=4, pressure_solver=method,
                                       pressure_layout=layout) as plan:
            start = plan.checkpoint()
            report = plan.run(duration, record_clock=True)
            schedule = report.pop("schedule")
            q = plan.get_conservative_state()
            print("Rust pressure", method, layout, report, plan.metrics(),
                  "max error", np.max(abs(q-expected)), flush=True)
            for name in ("steps", "pressure_steps", "rejected_cfl_trials"):
                assert report[name] == reference[name]
            if band:
                assert report["local_steps"] == reference["local_steps"] == 2
                assert report["local_peak_cells"] == reference["local_peak_cells"]
            assert report["pressure_residual_fraction"] <= 1.005
            np.testing.assert_allclose(q, expected, atol=1.e-9)
            for key, value in solver.get_cumulative_face_volumes().items():
                np.testing.assert_allclose(plan.get_cumulative_face_volumes()[key], value, atol=1.e-8)
            plan.restore(start)
            plan.replay_steps(schedule)
            np.testing.assert_array_equal(plan.get_conservative_state(), q)


def check_leaf():
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    # One transition with split faces and one exposed half face.
    leaves = [(x, y, 2, 2) for y in range(0, 16, 2) for x in range(0, 16, 2)]
    leaves += [(x, y, 1, 1) for y in range(16) for x in range(16, 48) if (x, y) != (16, 3)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    model = create_local_solver(grid, bed_elevation=.002*(48.-x), manning_n=.027+.001*y,
                                maximum_dt=.3, device="cpu")
    model.set_boundary_inflow(side="west", discharge_m3_s=.5)
    model.set_boundary_normal_depth(side="east", friction_slope=.002)
    model.set_water_depth(np.where(y<4., .08, 0.))
    model.set_source_rates(rain=np.where(y>14., 2.e-5, 0.), infil=1.e-5)
    with LeafSurface.from_floodwarp(model, threads=1) as dense, LeafSurface.from_floodwarp(model) as compact:
        for duration in (.8, 2.):
            warp = model.run_device_loop(duration=duration)
            direct, fields, _ = dense.advance(duration, 10000, sparse=False)
            packed, other, _ = compact.advance(duration, 10000, sparse=True)
            expected = np.column_stack((model.cells.q.numpy(), model.cells.totals.numpy()))
            print("Leaf", warp, direct, packed, np.max(abs(expected-fields), axis=0), flush=True)
            assert direct["steps"] == warp["steps"] == packed["steps"]
            np.testing.assert_array_equal(fields, other)
            np.testing.assert_array_equal(dense.face_volumes(), compact.face_volumes())
            np.testing.assert_allclose(fields, expected, rtol=1.e-7, atol=1.e-10)
            model.set_source_rates(rain=0., infil=1.e-5)
            dense.bind_forcing(model)
            compact.bind_forcing(model)


def check_leaf_pressure():
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 2, 2) for y in range(0, 24, 2) for x in range(0, 24, 2)]
    leaves += [(x, y, 1, 1) for y in range(24) for x in range(24, 72)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    for preconditioner, automatic in (("packed", False), ("diagonal", False), ("packed", True)):
        bed = .012*np.sin(x/8.) + .005*np.cos(y/5.)
        model = create_local_solver(grid, bed_elevation=bed, manning_n=.025, device="cpu",
                                    maximum_dt=1., implicit_gravity=True, auto_switch=automatic,
                                    pressure_preconditioner=preconditioner)
        model.set_water_depth(1.-bed+.003*np.cos(x/6.))
        model.set_source_rates(rain=1.e-5)
        with LeafSurface.from_floodwarp(model) as worker:
            warp = model.run_device_loop(duration=4.)
            direct, fields, _ = worker.advance(4., 10000, sparse=False)
            expected = np.column_stack((model.cells.q.numpy(), model.cells.totals.numpy()))
            print("Leaf pressure", warp, direct, np.max(abs(expected-fields), axis=0), flush=True)
            assert direct["steps"] == warp["steps"]
            assert direct["pressure_solves"] == warp["pressure_solves"] > 0
            assert direct["pressure_max_residual_ratio"]**2 <= 1.01
            np.testing.assert_allclose(fields, expected, rtol=1.e-7, atol=1.e-10)


def check_sparse_projection():
    """Dry pressure rows and remote sources survive switches of support."""
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 1, 1) for y in range(48) for x in range(112)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 1, "quadtree")
    x, y = grid.centres.T
    channel = (y < 5) | ((y > 18) & (y < 21) & (x < 50))
    model = create_local_solver(grid, bed_elevation=np.where(y < 5, 0., 2.),
                                manning_n=.027, maximum_dt=.16, device="cpu",
                                implicit_gravity=True, pressure_mask=channel)
    model.set_water_depth(np.where(y < 5, 1.+.006*np.sin(x/5.), 0.))
    with LeafSurface.from_floodwarp(model, threads=1) as full, LeafSurface.from_floodwarp(model, threads=4) as thin:
        for index, rate in enumerate((0., np.where((x > 80) & (y > 36), .005, 0.), .001, 0.)):
            model.set_source_rates(rain=rate, infil=np.where(y > 5, .0005, 0.))
            full.bind_forcing(model)
            thin.bind_forcing(model)
            expected, fields, _ = full.advance(.85, 1000, sparse=False)
            stats, values, _ = thin.advance(.85, 1000, sparse=True)
            for key in ("steps", "rejected_cfl_trials", "pressure_solves", "pressure_iterations"):
                assert stats[key] == expected[key]
            assert stats["pressure_solves"] > 0
            if index < 2:
                assert stats["cells"] < expected["cells"]
            np.testing.assert_array_equal(values, fields)
            np.testing.assert_array_equal(thin.face_volumes(), full.face_volumes())


def check_signed_projection():
    """Both sides of the packed operator, including a partial pressure mask."""
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 2, 2) for y in range(0, 12, 2) for x in range(0, 12, 2)]
    leaves += [(x, y, 1, 1) for y in range(12) for x in range(12, 27)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    rng = np.random.default_rng(38219)
    n = grid.n
    x, y = grid.centres.T
    bed = .001*(27.-x)+.006*rng.normal(size=n)
    model = create_local_solver(grid, device="cpu", bed_elevation=bed, manning_n=.028+.0001*y,
                                maximum_dt=.11, implicit_gravity=True, pressure_mask=x < 23,
                                pressure_preconditioner="packed")
    model.set_water_depth(1.-bed+.02*rng.normal(size=n))
    model.set_momentum(hu=.015+.002*rng.normal(size=n), hv=.001*rng.normal(size=n))
    model.set_source_rates(rain=.0003, infil=.0001)
    model.set_boundary_inflow(side="west", discharge_m3_s=.21)
    fields = dict(manning=model.cells.roughness.numpy(), bed=bed, boundary=model.faces.boundary_value.numpy())
    direction = {k: rng.normal(size=v.shape)*.002 for k, v in fields.items()}
    rows = [(field, np.arange(n)) for field in ("depth", "hu", "hv")]
    rows.append(("volume", np.arange(model.faces.axis.size)))
    seed = rng.normal(size=3*(3*n+model.faces.axis.size))
    for threads in (1, 4):
        with LeafSurface.from_floodwarp(model, threads=threads) as plan:
            forward = plan.record_observations([.11]*3, [rows]*3)
            assert forward["pressure_solves"] == forward["steps"] == 3
            _, values = plan.fixed_action()
            np.testing.assert_array_equal(forward["predictions"], values)
            _, tangent = plan.fixed_action(direction=direction)
            stats, gradient = plan.fixed_action(seed=seed, checkpoints=1)
            lhs = tangent @ seed
            rhs = sum(gradient[k] @ value for k, value in direction.items())
            assert stats["pressure_solves"] == stats["replay_steps"]+3
            assert stats["pressure_max_residual_ratio"]**2 <= 1.01
            np.testing.assert_allclose(lhs, rhs, rtol=2.e-9, atol=1.e-10)
            if threads == 1:
                baseline = gradient
            for k in gradient:
                np.testing.assert_array_equal(gradient[k], baseline[k])
            trials = []
            for eps in (-1.e-5, 1.e-5):
                change = {k: x0+eps*direction[k] for k, x0 in fields.items()}
                trials.append(plan.fixed_action(controls=change)[1])
            error = np.max(abs(tangent-(trials[1]-trials[0])/2.e-5))
            print("Signed projection", threads, stats, "transpose", abs(lhs-rhs), "direction", error, flush=True)
            assert error < 2.e-8


def check_two_rate():
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 4, 4) for y in range(0, 24, 4) for x in range(0, 32, 4)]
    leaves += [(x, y, 1, 1) for y in range(24) for x in range(32, 100)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 4, "quadtree")
    x, y = grid.centres.T
    for implicit, front in ((False, False), (True, False), (False, True)):
        model = create_local_solver(grid, manning_n=.023, device="cpu", maximum_dt=2.,
                                    subcycle_mask=x>32., implicit_gravity=implicit)
        if front:
            model.set_water_depth(np.where(x>34., .6, 0.))
        else:
            model.set_water_depth(.6+.005*np.cos(x/8.)+.003*np.sin(y/4.))
            model.set_source_rates(rain=2.e-5, infil=1.e-5)
        with LeafSurface.from_floodwarp(model) as worker:
            warp = model.run_device_loop(duration=4.)
            direct, fields, _ = worker.advance(4., 10000, sparse=False)
            expected = np.column_stack((model.cells.q.numpy(), model.cells.totals.numpy()))
            print("Two rate", implicit, front, warp, direct, np.max(abs(expected-fields), axis=0), flush=True)
            assert direct["steps"] == warp["steps"]
            assert direct["substeps"] == warp["substeps"] > direct["steps"]
            if front:
                assert direct["rejected_cfl_trials"] > 0
            np.testing.assert_allclose(fields, expected, rtol=1.e-7, atol=1.e-10)
            if implicit:
                worker.undo_interval()
                worker.set_maximum_substep(.025)
                limited, updated, _ = worker.advance(4., 10000, sparse=False)
                assert limited["maximum_substep"] == .025 and limited["substeps"] >= 160
                assert limited["steps"] < limited["substeps"]
                volumes = worker.face_volumes().copy()
                worker.undo_interval()
                _, repeated, _ = worker.advance(4., 10000, sparse=False)
                np.testing.assert_array_equal(updated, repeated)
                np.testing.assert_array_equal(volumes, worker.face_volumes())
    check_policy(grid, x, y)


def check_policy(grid, x, y):
    from floodwarp import create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    model = create_local_solver(grid, manning_n=.023, device="cpu", maximum_dt=2.,
                                subcycle_mask=x>32., implicit_gravity=True, auto_switch=True)
    model.set_water_depth(.6+.005*np.cos(x/8.)+.003*np.sin(y/4.))
    model.set_source_rates(rain=2.e-5)
    with LeafSurface.from_floodwarp(model) as worker:
        worker.configure_policy("measured", predictor="face")
        report, fields, _ = worker.advance(8., 10000, sparse=False)
        print("Measured", report, flush=True)
        modes = [item["mode"] for item in report["schedules"]]
        assert modes[:4] == ["packed", "subcycled", "single-packed", "dense"]
        assert report["pressure_max_residual_ratio"]**2 <= 1.01
        residual = grid.areas*(fields[:, 0]-model.cells.q.numpy()[:, 0]-8.*2.e-5)
        volumes = worker.face_volumes()
        for sign, cells in ((1., model.faces.conn.left), (-1., model.faces.conn.right)):
            ids = cells.numpy()
            np.add.at(residual, ids[ids>=0], sign*volumes[ids>=0])
        np.testing.assert_allclose(residual, 0., atol=1.e-12)


def check_dry_clock():
    from floodwarp import create_overland_solver

    model = create_overland_solver(
        nx=8, ny=3, dx=10., dy=10., active_mask=np.ones((3, 8), bool),
        bed_elevation=np.zeros((3, 8)), manning_n=.02, device="cpu", explicit_maximum_dt=1.)
    knots = [0., .25, .5, 1., 2.]
    model.set_rainfall_hyetograph(times_s=knots, rates_m_s=[0.]*5)
    with CpuSurface.from_floodwarp(model.capture_state()) as plan:
        assert model.run_device_loop(duration=1.)["steps"] == plan.run(1.)["steps"] == 3
        rates = [0., 0., 0., 0., .0001]
        model.set_rainfall_hyetograph(times_s=knots, rates_m_s=rates)
        plan.set_rainfall_rates(rates_m_s=rates)
        model.run_device_loop(duration=1.)
        plan.run(1.)
        np.testing.assert_allclose(plan.get_water_depth(), 5.e-5, atol=1.e-15)
        np.testing.assert_allclose(plan.get_water_depth(), model.get_water_depth(), atol=1.e-15)



def check_boundary_actions():
    """Exercise both orientations of the boundary and the pressure penalty derivative."""
    from floodwarp import create_overland_solver

    rng = np.random.default_rng(60134)
    shape = (9, 21)
    ny, nx = shape
    n = ny * nx
    bed = rng.normal(0., .002, shape)
    depth = rng.normal(.8, .01, shape)
    hu = rng.normal(.11, .025, shape)
    hv = rng.normal(.017, .008, shape)
    types = np.zeros((ny, nx+1), np.int32)
    types[:, 0] = 3
    types[:, -1] = 2
    levels = np.full(types.shape, .838)
    direction = {"hu": rng.normal(0., .01, shape), "stages_x": rng.normal(0., .01, types.shape)}
    observations = [("depth", np.arange(n)), ("hv", np.arange(n)), ("flux_x", np.arange(types.size))]
    weights = [(key, cells, rng.normal(size=cells.size)) for key, cells in observations]

    def build_boundary(mode, scheme, change):
        solver = create_overland_solver(
            nx=nx, ny=ny, dx=1., dy=1., active_mask=np.ones(shape, bool), bed_elevation=bed,
            device="cpu", manning_precision="fp64", stage_boundary_momentum=mode,
            free_boundary_reconstruction="constant", flux_scheme=scheme, explicit_maximum_dt=.025)
        solver.set_water_depth(depth=depth)
        solver.set_momentum(hu=hu+change*direction["hu"], hv=hv)
        solver.set_boundary_type_qx(boundary_type=types)
        solver.set_boundary_stage_qx(stage=levels+change*direction["stages_x"])
        return solver

    for mode, scheme in (("characteristic", "contact_hll"), ("discharge_extrapolation", "low_froude_hll")):
        solver = build_boundary(mode, scheme, 0.)
        with CpuSurface.from_floodwarp(solver.capture_state(), linearize=True) as plan:
            origin = plan.checkpoint()
            stats = plan.run(.05, record_clock=True)
            solver.run_device_loop(duration=.05, use_cuda_graph=False)
            delta = np.max(abs(solver.get_conservative_state() - plan.get_conservative_state()))
            assert delta < 1.e-11, (mode, delta)
            clock = stats["schedule"]
            plan.restore(origin)
            plan.set_direction(direction)
            plan.replay_steps(clock, tangent=True)
            tangent = plan.gauges(observations, tangent=True)
            plan.begin_reverse()
            plan.seed_reverse(weights)
            plan.reverse_steps(origin, clock, checkpoints=1)
            dot = sum(plan.gradient(key) @ values.ravel() for key, values in direction.items())
            np.testing.assert_allclose(tangent @ np.concatenate([row[2] for row in weights]), dot,
                                       atol=1.e-10, rtol=1.e-9)
        trial = []
        eps = 1.e-6
        for change in (eps, -eps):
            with CpuSurface.from_floodwarp(build_boundary(mode, scheme, change).capture_state()) as plan:
                plan.replay_steps(clock)
                trial.append(plan.gauges(observations))
        derivative = (trial[0]-trial[1])/(2.*eps)
        print("Boundary", mode, scheme, delta, np.max(abs(tangent-derivative)), flush=True)
        np.testing.assert_allclose(tangent, derivative, atol=2.e-8, rtol=1.e-5)


def check_local_actions():
    """Compare single-rate actions over split sides, rated and forced boundaries."""
    from floodwarp import LocalGrid, create_local_solver
    from gpu_execution.leaf_cpu import LeafSurface

    leaves = [(x, y, 2, 2) for y in range(0, 8, 2) for x in range(0, 8, 2)]
    leaves += [(x, y, 1, 1) for y in range(8) for x in range(8, 22) if (x, y) != (8, 3)]
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    rng = np.random.default_rng(7312)
    x, y = grid.centres.T
    n = len(x)
    solver = create_local_solver(grid, device="cpu", maximum_dt=.017,
                                 bed_elevation=.002*(22.-x)+.003*rng.normal(size=n),
                                 manning_n=.027+.001*y, boundaries={"north": .36, "south": "free"})
    solver.set_boundary_inflow(side="west", discharge_m3_s=.48)
    solver.set_boundary_normal_depth(side="east", friction_slope=.002)
    solver.set_water_depth(.35+.012*rng.normal(size=n))
    solver.set_momentum(hu=.015+.001*rng.normal(size=n), hv=-.002+.003*rng.normal(size=n))
    solver.set_source_rates(rain=.0011, infil=.0003)
    c = solver.cells
    q = c.q.numpy().copy()
    fields = dict(depth=q[:, 0], hu=q[:, 1], hv=q[:, 2], manning=c.roughness.numpy(),
                  rain=c.rain.numpy(), infil=c.infil.numpy(), bed=c.bed.numpy(),
                  boundary=solver.faces.boundary_value.numpy())
    direction = {k: rng.normal(size=v.shape)*(.0001 if k in ("rain", "infil") else .001)
                 for k, v in fields.items()}
    rows = [(name, np.arange(n)) for name in ("depth", "hu", "hv", "rain", "infiltration",
            "boundary_inflow", "boundary_outflow", "bed")]
    durations = [.031, .04, .05]
    m = solver.faces.axis.size
    groups = [rows+[("volume", np.arange(m))] for _ in durations]
    expected = None
    for threads in (1, 4):
        with LeafSurface.from_floodwarp(solver, threads=threads) as plan:
            forward = plan.record_observations(durations, groups)
            _, samples = plan.fixed_action()
            np.testing.assert_array_equal(forward["predictions"], samples)
            if expected is None:
                expected = samples
                seed = rng.normal(size=len(samples))
            np.testing.assert_array_equal(expected, samples)
            _, tangent = plan.fixed_action(direction=direction)
            stats, gradient = plan.fixed_action(seed=seed, checkpoints=2)
            assert plan.settings["leaf_selected_gradients"]
            _, selected = plan.fixed_action(seed=seed, checkpoints=2, gradients=["boundary", "hu", "rain"])
            assert set(selected) == {"boundary", "hu", "rain"}
            for key in selected:
                np.testing.assert_array_equal(selected[key], gradient[key])
            lhs = tangent @ seed
            rhs = sum(gradient[key] @ value for key, value in direction.items())
            np.testing.assert_allclose(lhs, rhs, rtol=2.e-11, atol=1.e-12)
            if threads == 1:
                baseline = gradient
            for key in direction:
                np.testing.assert_array_equal(baseline[key], gradient[key])
            eps = 1.e-6
            trial = []
            for delta in (-eps, eps):
                replacement = {k: value+delta*direction[k] for k, value in fields.items()}
                trial.append(plan.fixed_action(controls=replacement)[1])
            error = np.max(abs(tangent-(trial[1]-trial[0])/(2*eps)))
            print("Signed derivative", threads, stats, "transpose", abs(lhs-rhs), "direction", error, flush=True)
            assert error < 2.e-8
    reference = []
    for duration in durations:
        solver.run_device_loop(duration=duration)
        reference.extend([c.q.numpy().T.ravel(), c.totals.numpy().T.ravel(), c.bed.numpy()])
    cells = expected.reshape(len(durations), -1)[:, :8*n].ravel()
    np.testing.assert_allclose(cells, np.concatenate(reference), atol=1.e-10, rtol=1.e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=256)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--duration", type=float, default=30.)
    run(**vars(parser.parse_args()))
    check_gravity()
    check_pressure_trajectory(smooth=False)
    check_pressure_trajectory(smooth=True)
    check_pressure_trajectory(smooth=True, local=True)
    check_leaf()
    check_local_actions()
    check_leaf_pressure()
    check_signed_projection()
    check_sparse_projection()
    check_two_rate()
    check_dry_clock()
    check_boundary_actions()
