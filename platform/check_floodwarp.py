# SPDX-License-Identifier: AGPL-3.0-only
"""Small cross-wheel test on Mesa Lavapipe. Run outside both checkouts."""
from importlib.metadata import version
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp

from floodwarp import create_overland_solver
from floodwarp.hydraulic_adjoint import Observation
from floodwarp.inputs import terrain_from_array
from floodwarp.model import advance, create_model, diagnostics
from gpu_execution import finite_volume
from gpu_execution.surface import Surface


def storm(device):
    y, x = np.indices((4, 13))
    terrain = terrain_from_array(elevation=.002 * (x + y), dx=1.1, dy=1.5,
                                 row_order="south_to_north", vertical_datum="local")
    faces = np.zeros((4, 14), dtype=int)
    faces[:, 0] = 3
    faces[:, -1] = 1
    model = create_model(terrain=terrain, device=device, solver_method="hancock",
                         execution_mode="dense", manning_n=.028 + .001*x,
                         initial_depth=np.where(x < 4, .2, 0.),
                         rainfall_series=([0., .12, .5], [0., .002, 0.]),
                         stage_datum="local", boundary_qx=faces,
                         stage_series_qx=([0., .18, .5], [.2, .24, .21]),
                         explicit_maximum_dt=.025)
    model.solver.set_exponential_infiltration(f0=.0001, fd=.002, conductivity=.00002)
    return model


def installed_worker():
    assert os.environ["DW_VK_PCI"] == "lavapipe"
    assert not os.environ.get("FINITE_VOLUME_BIN")
    binary = finite_volume.executable()
    assert binary is not None and binary.is_file()
    assert binary.parent == Path(finite_volume.__file__).parent / "_native"
    assert warp.__version__ == version("warp-lang")
    print("Installed direct worker", binary, version("gpu-execution-warp"))
    print("FloodWarp", version("floodwarp"), "Warp", warp.__version__)


def compare_storm():
    reference = storm("cpu")
    direct = storm("vulkan:0")
    gauges = [Observation(.1, [0, 4, 8]), Observation(.3, [0, 5], "volume_x"),
              Observation(.3, [0, 4], "soil"), Observation(.3, [1, 4], "flux_x")]
    with direct.solver as solver:
        settings = solver.prepare()
        assert settings["device"].startswith("llvmpipe")
        assert solver.execution_diagnostics()["backend"] == "direct_vulkan"
        assert settings["surface_replay_steps"] > 0
        assert settings["surface_stage_controls"] and settings["surface_initial_state"]
        print("Vulkan adapter", settings["device"])
        initial = solver.get_conservative_state().copy()
        before = solver.capture_device_state()
        for t in (.1, .3):
            advance(model=reference, end_time=t)
        with solver.record_trajectory(gauges, checkpoint_budget=2) as track:
            assert solver.time == .3 and solver.steps == reference.solver.steps
            ends = track.schedule.sum(axis=1)
            for knot in (.1, .12, .18, .3):
                assert knot in ends
            state = solver.get_conservative_state()
            assert state[..., 0].min() >= 0. and state[0, 4, 0] > 0.
            np.testing.assert_allclose(state, reference.solver.get_conservative_state(), atol=2.e-8)
            for model in (reference, direct):
                balance = diagnostics(model=model)
                assert abs(balance["residual_m3"]) < 1.e-10
                assert balance["rain"] > 0. and balance["infiltration"] > 0.
            np.testing.assert_allclose(solver.get_qx(), reference.solver.get_qx(), atol=2.e-8)
            np.testing.assert_allclose(solver.get_cumulative_face_volumes()["qx"],
                                       reference.solver.get_cumulative_face_volumes()["qx"], atol=2.e-8)
            np.testing.assert_array_equal(track.replay(), track.predictions)
            initial[0, 0, 0] += .001
            controls = dict(q=initial, levels_x=[.203, .241, .21], manning=.04,
                            rain_rates=[0., .0022, 0.], f0=.00012)
            changed = track.replay(controls=controls)
            assert np.max(abs(changed - track.predictions)) > 1.e-6
            np.testing.assert_array_equal(track.replay(), track.predictions)
            np.testing.assert_array_equal(track.replay(controls=controls), changed)
            np.testing.assert_array_equal(solver.get_conservative_state(), state)
        solver.restore_device_state(state=before)
        before["checkpoint"].release()
        assert solver.time == 0. and solver.steps == 0
        report = advance(model=direct, end_time=.1)
        assert report["backend"] == "direct_vulkan" and report["setup_seconds"] == 0.
        np.testing.assert_allclose(solver.get_water_depth().flat[[0, 4, 8]], track.predictions[:3])


def dry_down():
    terrain = terrain_from_array(elevation=np.zeros((2, 3)), dx=1., dy=1.,
                                 row_order="south_to_north", vertical_datum="local")
    model = create_model(terrain=terrain, solver_method="hancock", device="vulkan:0",
                         initial_depth=.001, infiltration=.01, explicit_maximum_dt=.05)
    with model.solver as solver:
        advance(model=model, end_time=.2)
        np.testing.assert_array_equal(solver.get_water_depth(), 0.)
        np.testing.assert_allclose(solver.cumulative_infiltration_m(), .001)
        assert abs(diagnostics(model=model)["residual_m3"]) < 1.e-12


def compare_pressure_actions(plan, reference):
    """Check the converged solve, independently of the chosen recurrence."""
    system = plan.pressure_system()
    pressure = reference._pressure
    for name, actual in (("east", pressure.level.east), ("north", pressure.level.north),
                         ("rhs", pressure.b), ("delta", pressure.delta)):
        np.testing.assert_allclose(system[name].ravel(), actual.numpy(), atol=1.e-10)
    rng = np.random.default_rng(128)
    seed = rng.standard_normal(plan.shape)
    directions = {key: rng.standard_normal(plan.shape) for key in ("rhs", "east", "north")}
    tangent = plan.pressure_jvp(**directions)
    reverse = plan.pressure_vjp(seed)
    assert max(tangent["residual_fraction"], reverse["residual_fraction"]) <= 1.005
    np.testing.assert_allclose(np.vdot(tangent["delta"], seed),
                               sum(np.vdot(directions[k], reverse[k]) for k in directions),
                               atol=1.e-8, rtol=1.e-8)

    def solve(step):
        matrix = np.eye(seed.size)
        for name, stride in (("east", 1), ("north", plan.shape[1])):
            for i, w in enumerate(system[name].ravel()):
                if w > 0.:
                    j = i + stride
                    edge = w + step * directions[name].ravel()[i]
                    matrix[i, i] += edge
                    matrix[j, j] += edge
                    matrix[i, j] -= edge
                    matrix[j, i] -= edge
        rhs = system["rhs"] + step*directions["rhs"]
        return np.linalg.solve(matrix, rhs.ravel()).reshape(plan.shape)

    fd = (solve(1.e-6) - solve(-1.e-6)) / 2.e-6
    np.testing.assert_allclose(tangent["delta"], fd, atol=2.e-9, rtol=1.e-8)
    restored = plan.pressure_system()
    for name, value in system.items():
        np.testing.assert_array_equal(restored[name], value)


def gravity_wave():
    """Exercise both pressure recurrences on the same changing hydraulic state."""
    y, x = np.indices((5, 9))
    reference = create_overland_solver(
        nx=9, ny=5, dx=2., dy=2., active_mask=np.ones_like(y, dtype=bool),
        bed_elevation=np.zeros_like(x), manning_n=0., device="cpu",
        implicit_gravity=True, local_switching=False, explicit_maximum_dt=2.,
    )
    reference.set_water_depth(depth=1. + .003*np.cos(np.pi*(x+.5)/9))
    with Surface.from_floodwarp(reference.capture_state()) as plan:
        assert plan.settings["device"].startswith("llvmpipe")
        assert plan.settings["surface_implicit_gravity"]
        for duration, method in ((1.26, "pressure_iterations"), (.5, "pressure_chebyshev_sweeps")):
            native = reference.run_device_loop(duration=duration)
            report = plan.run(duration, record_clock=True)
            compare_pressure_actions(plan, reference)
            assert report[method] > 0 and report["pressure_retries"] == 0
            assert report["pressure_steps"] == native["pressure_steps"] == report["steps"]
            assert report["pressure_residual_fraction"] <= 1.005
            assert abs(report["balance_error_m3"]) < 1.e-10
            np.testing.assert_allclose(plan.get_conservative_state(),
                                       reference.get_conservative_state(), atol=1.e-10)


def packed_channel():
    """A dry high bank leaves only a narrow interior with coupled rows."""
    y, x = np.indices((37, 101))
    wet = abs(y - 18) < 2
    depth = np.where(wet, 1.2 + .015*np.cos(np.pi*(x+.5)/101), 0.)
    reference = create_overland_solver(
        nx=101, ny=37, dx=2., dy=2., active_mask=np.ones_like(wet),
        bed_elevation=np.where(wet, 0., 3.), manning_n=.03, device="cpu",
        implicit_gravity=True, explicit_maximum_dt=2.,
    )
    reference.set_water_depth(depth=depth)
    with Surface.from_floodwarp(reference.capture_state(), execution_mode="tiles") as plan:
        initial = plan.checkpoint()
        report = plan.run(2., record_clock=True)
        native = reference.run_device_loop(duration=2.)
        assert 0 < report["packed_pressure_solves"] <= report["pressure_steps"]
        assert 0 < report["packed_pressure_rows"] < report["packed_pressure_solves"] * x.size // 2
        assert report["steps"] == native["steps"] and report["pressure_retries"] == 0
        assert abs(report["balance_error_m3"]) < 1.e-9
        state = plan.get_conservative_state()
        np.testing.assert_allclose(state, reference.get_conservative_state(), atol=1.e-9)
        np.testing.assert_array_equal(state[~wet], 0.)
        plan.restore(initial)
        plan.replay_steps(report["schedule"])
        np.testing.assert_array_equal(plan.get_conservative_state(), state)
        initial.release()


def local_channel():
    """Installed-package check on a real 2:1 interface with projected short steps."""
    from floodwarp import LocalGrid, create_local_solver

    leaves = [(x, y, 2, 2) for y in range(0, 8, 2) for x in range(0, 8, 2)]
    leaves.extend((x, y, 1, 1) for y in range(8) for x in range(8, 28))
    grid = LocalGrid(leaves, np.zeros(2), np.ones(2), 2, "quadtree")
    x, y = grid.centres.T
    options = dict(subcycle_mask=x > 8., implicit_gravity=True, auto_switch=True, maximum_dt=1.)
    model = create_local_solver(grid, device="cpu", **options)
    with create_local_solver(grid, device="vulkan:0", **options) as worker:
        for solver in (model, worker):
            solver.set_water_depth(.35+.002*np.sin(x+y))
            solver.set_source_rates(rain=.0001, infil=.00001)
        expected = model.run_device_loop(duration=1.5)
        stats = worker.run_device_loop(duration=1.5)
        assert stats["backend"] == "direct_vulkan"
        assert stats["substeps"] == expected["substeps"] > 0
        assert stats["pressure_iterations"] and stats["pressure_max_residual_ratio"]**2 <= 1.01
        np.testing.assert_allclose(worker.get_conservative_state(), model.get_conservative_state(), atol=1.e-11)
        assert abs(worker.cumulative_accounting()["residual"]) < 1.e-10
        # Repeated output windows retain forcing on the device. Exercise
        # edits in place, including changes to a previously set boundary.
        plan = worker._plan
        plan.take_transfers()
        worker.set_source_rates(rain=.0001, infil=.00001)
        plan.bind_forcing(worker)
        assert plan.take_transfers()["bulk_upload_bytes"] == 0
        worker.cells.rain.numpy()[3] *= 2.
        plan.bind_forcing(worker)
        assert plan.take_transfers()["bulk_upload_bytes"] == grid.n * 8
        worker.cells.infil.numpy()[0] *= 2.
        plan.bind_forcing(worker)
        assert plan.take_transfers()["bulk_upload_bytes"] == grid.n * 8
        for inflow in (.1, .2):
            worker.set_boundary_inflow(side="west", discharge_m3_s=inflow)
            plan.bind_forcing(worker)
            assert plan.take_transfers()["bulk_upload_bytes"] == 16*(plan.m-plan.interior)
        before = worker.cumulative_accounting()
        plan.set_maximum_substep(.025)
        capped = worker.run_device_loop(duration=.25)
        assert capped["maximum_substep"] == .025 and capped["substeps"] >= 10
        after = worker.cumulative_accounting()
        np.testing.assert_allclose(after["boundary_inflow"]-before["boundary_inflow"], .05, atol=1.e-12)
        expected = .25*.0001*(grid.areas.sum()+grid.areas[3])
        np.testing.assert_allclose(after["rain"]-before["rain"], expected, atol=1.e-12)

    # Use a single-rate projected plan to check local storage sensitivity
    # and conservation through the 2:1 interface. An arbitrary dual
    # exercises the same metric and pressure weights in reverse.
    from gpu_execution.leaf import LeafSurface

    model = create_local_solver(grid, device="cpu", implicit_gravity=True, maximum_dt=.28)
    model.set_water_depth(1.+.002*np.sin(x+y))
    cells = np.arange(grid.n)
    with LeafSurface.from_floodwarp(model, action_capacity=(4, grid.n)) as plan:
        assert plan.settings["leaf_pressure_actions"]
        track = plan.record_observations([.56], [[("depth", cells)]], limit=4)
        assert track["pressure_solves"] == track["steps"] == 2
        dq = .01*np.cos(x-y)
        forward, dh = plan.fixed_action(direction={"depth": dq})
        assert forward["pressure_solves"] == 4
        np.testing.assert_allclose(grid.areas @ dh, grid.areas @ dq, atol=1.e-12)
        seed = np.sin(y)
        reverse, gradient = plan.fixed_action(seed=seed)
        assert reverse["pressure_solves"] == 4
        assert reverse["pressure_max_residual_ratio"]**2 <= 1.01
        np.testing.assert_allclose(seed @ dh, gradient["depth"] @ dq, atol=1.e-10)


    # Restrict the hydraulic dispatch without changing the pressure graph.
    # The dry shelf leaves a narrow channel. Its diagonal pressure solve
    # must resume beyond the first nine-iteration command block.
    channel = x > 24.
    model = create_local_solver(grid, device="cpu", implicit_gravity=True, maximum_dt=.28,
                                bed_elevation=np.where(channel, 0., 2.), pressure_preconditioner="diagonal")
    model.set_water_depth(np.where(channel, 1.+.002*np.sin(x+y), 0.))
    with LeafSurface.from_floodwarp(model) as plan:
        assert plan.settings["leaf_sparse_pressure"]
        assert plan.settings["leaf_separate_state"]
        expected = model.run_device_loop(duration=.56)
        with np.testing.assert_raises_regex(RuntimeError, "step limit"):
            plan.advance(.56, 1, sparse=True)
        report, q, _ = plan.advance(.56, 2, sparse=True)
        assert report["steps"] == expected["steps"] == 2
        assert report["cells"] < 2*grid.n
        assert report["pressure_iterations"] > 9*report["steps"]
        assert report["pressure_max_residual_ratio"]**2 <= 1.01
        np.testing.assert_allclose(q[:, :3], model.get_conservative_state(), atol=1.e-11, rtol=1.e-9)
        expected_water = np.sum(1.+.002*np.sin(x[channel]+y[channel]))
        np.testing.assert_allclose(grid.areas @ q[:, 0], expected_water, atol=1.e-12, rtol=0.)
        ledger = plan.face_volumes()
        plan.advance(.28, 1, sparse=True)
        plan.take_transfers()
        plan.undo_interval()
        assert plan.take_transfers()["bulk_upload_bytes"] == 0
        np.testing.assert_array_equal(plan.face_volumes(), ledger)
        with np.testing.assert_raises_regex(RuntimeError, "no accepted local interval"):
            plan.undo_interval()


def bank_overtopping():
    """Skip the dry bank until an actual face flux crosses the guarded cut."""
    from floodwarp import RectilinearGrid, as_local_grid, create_local_solver

    grid = as_local_grid(RectilinearGrid.uniform(nx=120, ny=6, dx=1.))
    x, y = grid.centres.T
    opts = dict(bed_elevation=np.where(x < 5., 0., .64), maximum_dt=.05,
                boundaries={"west": 1.4}, device="vulkan:0")
    with create_local_solver(grid, **opts) as dense, create_local_solver(
        grid, implicit_gravity=True, auto_switch=True, subcycle_mask=x < 12., **opts,
    ) as compact:
        for solver in (dense, compact):
            solver.set_water_depth(np.where(x < 5., .5 + .02*np.sin(y), 0.))
        for duration in (.25, 1.):
            reference = dense.run_device_loop(duration=duration)
            stats = compact.run_device_loop(duration=duration)
            assert stats["backend"] == "direct_vulkan"
            assert stats["steps"] == reference["steps"]
            assert [row["mode"] for row in stats["schedules"]] == ["compact"]
            if duration == .25:
                assert stats["schedules"][0]["list_cells"] == 42
                assert stats["active_cells"] == 30
            else:
                assert stats["rebuilds"] > 1
                assert compact.get_water_depth()[x > 5.].max() > 0.
            np.testing.assert_array_equal(compact.get_conservative_state(), dense.get_conservative_state())
            np.testing.assert_array_equal(compact.cells.totals.numpy(), dense.cells.totals.numpy())
            np.testing.assert_array_equal(compact.get_interval_face_volumes(), dense.get_interval_face_volumes())
            assert abs(compact.cumulative_accounting()["residual"]) < 1.e-10


@patch.dict(os.environ, DW_VK_SURFACE_TAPE_STEPS="16")
def pressure_series():
    """Seed multiple accepted times across tape and recursive checkpoint cuts."""
    rng = np.random.default_rng(129)
    shape = (7, 11)
    bed = .00005*rng.normal(size=shape)
    dz = .001*rng.normal(size=shape)
    with Surface(dx=1., dy=1., bed_elevation=bed, depth=1.+.00004*rng.normal(size=shape),
                 manning_n=.023, fp32_power=False, maximum_dt=.39,
                 implicit_gravity=True, linearize=True) as plan:
        initial = plan.checkpoint()
        steps = plan.run(13., record_clock=True)
        assert steps["pressure_steps"] > 0
        clock = steps["schedule"]
        tape = plan.settings["surface_tape_steps"]
        assert len(clock) > 2*tape
        nodes = np.array([1, 5, 5, 33])
        observations = [(stop, [("depth", nodes, rng.normal(size=nodes.size))])
                        for stop in (1, tape, tape+1, len(clock))]
        plan.begin_reverse()
        retained = plan.reverse_steps(initial, clock, checkpoints=2, observations=observations)
        first = plan.gradient("bed").copy()
        # Save a cut off the tape boundary. The first five inputs have
        # expired by the end. Dropping that prefix must keep the rotation.
        cut = 5
        plan.restore(initial)
        plan.replay_steps(clock[:cut], retain=True)
        middle = plan.checkpoint()
        plan.replay_steps(clock[cut:], retain=True)
        plan.begin_reverse()
        later = [(stop-cut, group) for stop, group in observations if stop > cut]
        tail = plan.reverse_steps(middle, clock[cut:], checkpoints=2, observations=later)
        assert tail["replayed"] == len(clock)-cut-tape
        middle.release()
        plan.reverse_steps(initial, clock[:cut], observations=observations[:1])
        np.testing.assert_allclose(first, plan.gradient("bed"), rtol=1.e-9, atol=1.e-11)
        plan.restore(initial)
        plan.take_transfers()
        plan.set_direction({"bed": dz})
        assert plan.take_transfers()["bulk_upload_bytes"] == dz.nbytes
        start, lhs = 0, 0.
        for stop, group in observations:
            plan.replay_steps(clock[start:stop], tangent=True)
            lhs += plan.gauges([("depth", nodes)], tangent=True) @ group[0][2]
            start = stop
        plan.begin_reverse()
        replay = plan.reverse_steps(initial, clock, checkpoints=2, observations=observations)
        assert retained["replayed"] < replay["replayed"]
        np.testing.assert_allclose(first, plan.gradient("bed"), rtol=1.e-9, atol=1.e-11)
        rhs = plan.gradient("bed") @ dz.ravel()
        assert abs(lhs) > 1.e-7
        np.testing.assert_allclose(lhs, rhs, rtol=1.e-7, atol=1.e-10)
        print("Pressure observations", len(clock), steps["pressure_steps"], lhs, rhs)


@patch.dict(os.environ, DW_VK_SURFACE_TAPE_STEPS="3")
def signed_budget():
    """Differentiate volume on both sides of a face between unequal cells."""
    from gpu_execution.leaf import LeafSurface

    sites = [[0., .02, 2., 2., 1., 0., 0., 0., 0.], [.01, .025, 1., 1., 1., 0., 0., 0., 0.]]
    ends = [[1, 2, 0], [0, 1, 0], [2, 0, 0], [0, 1, 1], [1, 0, 1], [0, 2, 1], [2, 0, 1]]
    geometry = [[1., 1., .5, 0., -.5, 0.], [1., 2., 0., 0., -.5, 0.],
                [1., 1., .5, 0., 0., 0.], [2., 1., 0., 0., 0., -.5],
                [2., 1., 0., .5, 0., 0.], [1., 1., 0., 0., 0., -.5], [1., 1., 0., .5, 0., 0.]]
    with LeafSurface(sites=sites, coverage=[0, 0], endpoints=ends, geometry=geometry,
                     metric=[1., 1.], interior=1, rule=2, gravity=9.81, dry=1.e-8, cfl=.8,
                     minimum=0., maximum=.01, action_capacity=(16, 16)) as plan:
        plan.set_state([[.25, .03, 0.], [.23, .01, 0.]], np.zeros((2, 4)))
        plan.set_controls([[.02, .001], [.01, .004]], [4, 3, 1, 1, 1, 1], [.03, .235, 0., 0., 0., 0.])
        groups = [[("volume", [0, 0])], [("depth", [0, 1]), ("rain", [0, 1]),
                  ("infiltration", [0, 1]), ("volume", [0, 1, 2]),
                  ("boundary_inflow", [0]), ("boundary_outflow", [1])]]
        track = plan.record_observations([.01, .09], groups, limit=16)
        assert track["steps"] == 10
        np.testing.assert_allclose(track["predictions"][9], .003, atol=1.e-14)
        direction = dict(boundary=[.07, -.023, 0., 0., 0., 0.], rain=[.003, .004], infil=[.002, .001])
        forward, v = plan.fixed_action(direction=direction)
        # The duplicated volume at step one lies inside the first
        # eight-step command. Sampling must not break the batch.
        assert forward["hydraulic_batches"] == 3
        assert v[0] == v[1]
        np.testing.assert_allclose(v[9], .007, atol=1.e-14)
        np.testing.assert_allclose(v[2:4]*[2., 1.]-v[4:6]+v[6:8]+[v[8]-v[9], v[10]-v[8]], 0., atol=1.e-13)
        np.testing.assert_allclose(v[11:], v[9:11], atol=1.e-13)
        weights = np.linspace(-1., 2., len(v))
        stats, gradient = plan.fixed_action(seed=weights, checkpoints=2)
        assert stats["tape_steps"] == stats["retained_steps"] == 3
        assert stats["replay_steps"] > 10
        rhs = sum(gradient[name] @ value for name, value in direction.items())
        np.testing.assert_allclose(weights @ v, rhs, atol=1.e-12)
        assert plan.settings["leaf_forward_roots"]
        _, replay = plan.fixed_action(checkpoints=2)
        np.testing.assert_array_equal(replay, track["predictions"])
        reused, saved = plan.fixed_action(seed=weights, checkpoints=2)
        assert reused["replay_steps"] == 17 < stats["replay_steps"]
        for name in saved:
            np.testing.assert_array_equal(saved[name], gradient[name])
        plan.fixed_action(checkpoints=2)
        resized, again = plan.fixed_action(seed=weights, checkpoints=1)
        assert resized["replay_steps"] > reused["replay_steps"]
        np.testing.assert_array_equal(again["manning"], saved["manning"])
        plan.fixed_action(checkpoints=1)
        changed = dict(manning=[.04, .06])
        fresh, shifted = plan.fixed_action(seed=weights, controls=changed, checkpoints=1)
        assert fresh["retained_steps"] == 0
        _, dv = plan.fixed_action(direction=direction, controls=changed)
        np.testing.assert_allclose(weights @ dv, sum(shifted[key] @ value for key, value in direction.items()),
                                   atol=1.e-12)
        assert np.max(abs(shifted["manning"]-gradient["manning"])) > 1.e-9
        _, repeat = plan.fixed_action(seed=weights, checkpoints=0)
        for key, value in gradient.items():
            np.testing.assert_allclose(repeat[key], value, rtol=1.e-12, atol=1.e-13)
        assert plan.settings["leaf_selected_gradients"]
        plan.take_transfers()
        selected = ("boundary", "rain", "depth", "hu")
        _, subset = plan.fixed_action(seed=weights, gradients=selected)
        assert subset.keys() == set(selected)
        for key in selected:
            np.testing.assert_array_equal(subset[key], repeat[key])
        traffic = plan.take_transfers()
        assert traffic["bulk_download_bytes"] == sum(v.nbytes for v in subset.values())
        print("Signed face budget", plan.settings["device"], stats["replay_steps"], weights @ v, rhs)


if __name__ == "__main__":
    installed_worker()
    compare_storm()
    dry_down()
    gravity_wave()
    packed_channel()
    local_channel()
    bank_overtopping()
    pressure_series()
    signed_budget()
    print("Installed direct Vulkan hydraulic checks passed")
