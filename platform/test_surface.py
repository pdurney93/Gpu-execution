# SPDX-License-Identifier: AGPL-3.0-only
"""Resident shallow-water checks. Set FINITE_VOLUME_BIN to a release worker."""

import os
import unittest

import numpy as np

from python.gpu_execution.surface import ReplayCFLViolation, Surface


@unittest.skipUnless(os.environ.get("FINITE_VOLUME_BIN"), "release Vulkan worker required")
class SurfaceTest(unittest.TestCase):
    def test_submerged_weir_unequal_areas(self):
        """The two disconnected cells exchange only through the link."""
        model = dict(bed_elevation=np.zeros((1, 3)), active_mask=[[1, 0, 1]],
                     depth=[[1., 0., .5]], dx=[1., 1., 2.], dy=2.)
        # Slots, sharp crest, unused opening columns, crest, length,
        # coefficient, one-way flag and capacity.
        params = [[0, 2, 2, 0, 0, .25, .25, 0, 0, 0, 0, .25, .5, 1.2, 0, 10]]
        network = (np.array([1, 0, 0], dtype="<u4"), np.array(params, dtype="<f8"), np.zeros((1, 7)))
        flow = .5*1.2*.75**1.5*(1-(.25/.75)**1.5)**.385
        with Surface(**model, _network=network) as plan:
            saved = plan.checkpoint()
            self.assertEqual(plan.run(.01)["steps"], 1)
            np.testing.assert_allclose(plan.structure_records()[0][0],
                                       [flow, .01*flow, 0., flow, .5, 0., .01*flow], atol=1.e-13)
            np.testing.assert_allclose(plan.get_water_depth(), [[1.-.005*flow, 0., .5+.0025*flow]],
                                       rtol=0., atol=1.e-13)
            plan.restore(saved)
            np.testing.assert_array_equal(plan.structure_records()[0], np.zeros((1, 7)))
        network[1][0, 1] = 1.
        with self.assertRaisesRegex(RuntimeError, "inactive hydraulic structure endpoint"):
            Surface(**model, _network=network)

    def test_replay_bulk_transfer_accounting(self):
        with Surface(bed_elevation=np.zeros((5, 7)), depth=.2, dx=1., dy=2.) as plan:
            self.assertGreater(plan.take_transfers()["bulk_upload_bytes"], 0)
            initial = plan.checkpoint()
            self.assertFalse(any(plan.take_transfers().values()))
            run = plan.run(.2, record_clock=True)
            forward = plan.take_transfers()
            self.assertEqual(forward["bulk_download_bytes"], (66 + 2 * run["steps"]) * 8)
            plan.restore(initial)
            plan.set_manning(manning_n=.03)
            plan.replay_steps(run["schedule"])
            plan.gauges([("depth", [0, 1]), ("volume_x", [10])])
            replay = plan.take_transfers()
            self.assertEqual(replay["bulk_upload_bytes"], (35 + 2 * run["steps"] + 2) * 8)
            self.assertEqual(replay["bulk_download_bytes"], (66 + 3) * 8)
            self.assertGreater(replay["bulk_download_seconds"], 0.)
            self.assertFalse(any(plan.take_transfers().values()))

    def test_bed_checkpoint_and_sparse_tangent_upload(self):
        x, y = np.indices((7, 11))
        z = .0005*np.sin(x+2.*y)
        with Surface(bed_elevation=z, depth=.9+.001*np.cos(2.*x-y), dx=1., dy=1.,
                     manning_n=.02, linearize=True, fp32_power=False) as plan:
            before = plan.checkpoint()
            clock = plan.run(.1, record_clock=True)["schedule"]
            state = plan.get_conservative_state()
            plan.restore(before)
            plan.set_bed(bed_elevation=-z)
            bed = [("bed", [4, 12, 4])]
            sample = z.ravel()[[4, 12, 4]]
            np.testing.assert_array_equal(plan.gauges(bed), -sample)
            plan.replay_steps(clock)
            self.assertGreater(abs(plan.get_conservative_state()-state).max(), 1.e-5)
            plan.restore(before)
            plan.take_transfers()
            plan.set_direction({"bed": z})
            self.assertEqual(plan.take_transfers()["bulk_upload_bytes"], z.nbytes)
            plan.replay_steps(clock, tangent=True)
            np.testing.assert_array_equal(state, plan.get_conservative_state())
            np.testing.assert_array_equal(plan.gauges(bed), sample)
            np.testing.assert_array_equal(plan.gauges(bed, tangent=True), sample)
            gauges = [("depth", np.arange(z.size))]
            first = plan.gauges(gauges, tangent=True)
            self.assertGreater(abs(first).max(), 1.e-6)
            plan.restore(before)
            plan.set_direction({})
            plan.replay_steps(clock, tangent=True)
            np.testing.assert_array_equal(plan.gauges(gauges, tangent=True), 0.)

    def test_accepted_tape_only_matches_its_control_checkpoint(self):
        shape = (5, 9)
        with Surface(dx=1., dy=1., bed_elevation=np.zeros(shape), depth=.5, hu=.07,
                     maximum_dt=.02, manning_n=.024, fp32_power=False, linearize=True) as plan:
            initial = plan.checkpoint()
            clock = plan.run(.08, record_clock=True)["schedule"]
            seed = [("hu", [5, 20], [1., -.2])]

            def gradient(saved, times):
                plan.begin_reverse()
                plan.seed_reverse(seed)
                stats = plan.reverse_steps(saved, times)
                return stats["replayed"], plan.gradient("manning")

            count, first = gradient(initial, clock)
            self.assertEqual(count, 0)
            plan.set_manning(manning_n=.031)
            changed = plan.checkpoint()
            fixed = plan.run(.08, record_clock=True)["schedule"]
            np.testing.assert_array_equal(clock, fixed)
            count, other = gradient(changed, fixed)
            self.assertEqual(count, 0)
            self.assertGreater(abs(first-other).max(), 1.e-5)
            count, restored = gradient(initial, clock)
            self.assertEqual(count, len(clock))
            np.testing.assert_allclose(first, restored, rtol=1.e-11, atol=1.e-13)
            plan.restore(initial)
            plan.run(.08, record_clock=True)
            count, _ = gradient(initial, clock[:-1])
            self.assertEqual(count, len(clock)-1)

    def test_initial_state_trials_rebase_storage_and_peak(self):
        dx, dy = np.linspace(.5, 2., 12), np.linspace(.8, 1.5, 5)
        mask = np.ones((5, 12), dtype=int)
        mask[3, 1] = 0
        depth = np.broadcast_to(np.linspace(.01, .2, 12), mask.shape) * mask
        hu, hv = .04 * depth, -.03 * depth
        options = dict(bed_elevation=np.zeros_like(depth), active_mask=mask,
                       dx=dx, dy=dy, execution_mode="tiles")
        with Surface(**options, depth=depth, hu=hu, hv=hv) as fresh:
            fresh.run(.1)
            expected = fresh.get_conservative_state()
        with Surface(**options, depth=.5) as plan:
            before = plan.checkpoint()
            for invalid in (dict(depth=.1), dict(depth=0., hu=.01)):
                with self.assertRaisesRegex(RuntimeError, "dry or inactive"):
                    plan.set_initial_state(**invalid)
            plan.set_initial_state(depth=depth, hu=hu, hv=hv)
            np.testing.assert_array_equal(plan.get_max_water_depth(), depth)
            report = plan.run(.1)
            self.assertAlmostEqual(report["water_m3"], (depth * dx * dy[:, None]).sum())
            np.testing.assert_array_equal(plan.get_conservative_state(), expected)
            with self.assertRaisesRegex(RuntimeError, "initial checkpoint"):
                plan.set_initial_state(depth=0.)
            np.testing.assert_array_equal(plan.get_conservative_state(), expected)
            plan.restore(before)
            np.testing.assert_array_equal(plan.get_max_water_depth(), .5 * mask)
            plan.set_initial_state(depth=0.)
            self.assertEqual(plan.run(.1)["water_m3"], 0.)

    def test_stage_control_offsets_restore_and_negative_datum(self):
        west = np.zeros((5, 14), dtype=int)
        south = np.zeros((6, 13), dtype=int)
        west[:, 0] = south[0, :] = 3
        options = dict(bed_elevation=np.full((5, 13), -2.), depth=.1, dx=1., dy=2.,
                       execution_mode="tiles", boundary_x=west, boundary_y=south,
                       rainfall=([0., .03, .05, .2], [0., .002, .001, 0.]),
                       exponential_infiltration=(1.e-4, .002, 1.e-5))
        tx, ty = [0., .04, .2], [0., .2]
        x, y = [-1.8, -1.7, -1.6], [-1.9, -1.7]
        with Surface(**options, stage_series_x=(tx, x), stage_series_y=(ty, y)) as fresh:
            fresh.run(.15)
            expected = fresh.get_conservative_state()
        with Surface(**options, stage_series_x=(tx, [-1.9]*3), stage_series_y=(ty, [-1.9]*2)) as plan:
            before = plan.checkpoint()
            plan.run(.15)
            baseline = plan.get_conservative_state()
            plan.restore(before)
            for axis, levels in (("x", y), ("z", y), ("y", [0., np.nan])):
                with self.assertRaises(ValueError):
                    plan.set_stage_levels(axis=axis, levels=levels)
            plan.set_stage_levels(axis="x", levels=x)
            plan.set_stage_levels(axis="y", levels=y)
            plan.run(.15)
            np.testing.assert_array_equal(plan.get_conservative_state(), expected)
            self.assertGreater(np.max(abs(expected-baseline)), .001)
            plan.restore(before)
            plan.run(.15)
            np.testing.assert_array_equal(plan.get_conservative_state(), baseline)

    def test_control_rebind_and_checkpoint(self):
        y, x = np.indices((4, 11))
        times = [0., .13, .4]
        rates = [.02, .03, .01]
        soil = (.015, .004, .001)
        multiplier = .5 + x * .1
        roughness = .01 + y * .01
        options = dict(bed_elevation=.01 * y, depth=.1 + .01 * x, dx=1., dy=1.2,
                       stage_series_x=([0., .4], [.18, .23]), execution_mode="tiles")
        with Surface(**options, manning_n=roughness, rainfall=(times, rates),
                     rainfall_multiplier=multiplier, exponential_infiltration=soil) as fresh:
            fresh.run(.3)
            expected = fresh.get_conservative_state()
            uptake = fresh.get_infiltration_depth()
        with Surface(**options, rainfall=(times, [0., .01, 0.]),
                     exponential_infiltration=(.001, .002, .0001)) as plan:
            before = plan.checkpoint()
            plan.run(.3)
            original = plan.get_conservative_state()
            plan.restore(before)
            plan.set_manning(manning_n=roughness)
            plan.set_rainfall_rates(rates_m_s=rates)
            plan.set_rainfall_spatial_multiplier(multiplier=multiplier)
            plan.set_exponential_infiltration(f0=soil[0], fd=soil[1], conductivity=soil[2])
            with self.assertRaises(ValueError):
                plan.set_rainfall_rates(rates_m_s=[0., .1])
            with self.assertRaises(ValueError):
                plan.set_exponential_infiltration(f0=.1, fd=0., conductivity=.2)
            plan.run(.3)
            np.testing.assert_array_equal(plan.get_conservative_state(), expected)
            np.testing.assert_array_equal(plan.get_infiltration_depth(), uptake)
            self.assertGreater(np.max(abs(original-expected)), .0001)
            plan.restore(before)
            plan.run(.3)
            np.testing.assert_array_equal(plan.get_conservative_state(), original)

    def test_clock_wrap_and_checkpoint_replay(self):
        # One rejected start, then enough accepted steps to wrap the
        # bounded device clock. A rain knot clips a proposal exactly.
        with Surface(bed_elevation=np.zeros((3, 4)), depth=1., dx=1., dy=1.,
                     rainfall=([0., .213, 350.], [0., 1.e-6, 0.])) as plan:
            before = plan.checkpoint()
            result = plan.run(320., record_clock=True)
            clock = result["schedule"]
            self.assertGreater(len(clock), 4096)
            self.assertGreater(result["rejected_cfl_trials"], 0)
            self.assertEqual(len(clock), result["steps"])
            self.assertIn(.213, clock[:, 0])
            np.testing.assert_array_equal(clock[1:, 0], clock[:-1, 0] + clock[:-1, 1])
            self.assertEqual(clock[-1].sum(), 320.)
            self.assertEqual(int(result["dt_histogram"].sum()), len(clock))
            head = plan.get_water_depth()
            plan.restore(before)
            replay = plan.run(320.)
            self.assertEqual(result["steps"], replay["steps"])
            np.testing.assert_array_equal(plan.get_water_depth(), head)
            self.assertNotIn("schedule", replay)

            plan.restore(before)
            fixed = plan.replay_steps(clock)
            self.assertEqual(fixed["steps"],len(clock))
            self.assertEqual(fixed["rejected_cfl_trials"],0)
            self.assertEqual(fixed["time_s"],320.)
            self.assertLess(fixed["batches"],len(clock)//8)
            np.testing.assert_array_equal(fixed["dt_histogram"], result["dt_histogram"])
            np.testing.assert_allclose(fixed["dt_rms_s"],result["dt_rms_s"],rtol=1.e-12)
            np.testing.assert_array_equal(plan.get_water_depth(),head)

    def test_clock_replay_guards_and_rollback(self):
        y,x = np.indices((4,11))
        with Surface(bed_elevation=.01*y, depth=1., dx=1., dy=1., execution_mode="tiles",
                     timestep_predictor="damped",
                     rainfall=([0., .01, 1.], [0., .01, .02])) as plan:
            before = plan.checkpoint()
            for bad in ([], [[0.,0.]], [[0.,.01],[.011,.02]], [[0.,np.inf]]):
                with self.assertRaises(ValueError):
                    plan.replay_steps(bad)
            for invalid, reason in (([[.01, .005]], "device clock"), ([[0., .011]], "forcing knot"),
                                    ([[0., .01], [.01, .5]], "CFL limit")):
                error = ReplayCFLViolation if reason == "CFL limit" else RuntimeError
                with self.assertRaisesRegex(error, reason):
                    plan.replay_steps(invalid)
                plan.restore(before)
                np.testing.assert_array_equal(plan.get_water_depth(),1.)
            result = plan.run(.3,record_clock=True)
            expected = plan.get_conservative_state()
            plan.restore(before)
            fixed = plan.replay_steps(result["schedule"])
            self.assertEqual(fixed["time_s"],result["time_s"])
            np.testing.assert_array_equal(plan.get_conservative_state(),expected)
            self.assertEqual(fixed["next_dt"],result["next_dt"])
            plan.run(.1)

    def test_gauges_preserve_field_order_and_repeated_nodes(self):
        y, x = np.indices((4, 11))
        with Surface(bed_elevation=.01 * y, depth=.1 + .01 * x, dx=1., dy=1.2,
                     rain=.01, infiltration=.001, execution_mode="tiles") as plan:
            plan.run(.6)
            cells = [32, 33, 34, 34, 0]
            faces = [17, 16, 0]
            requests = [("depth", cells), ("hu", 16), ("hv", 22), ("peak", cells),
                        ("soil", cells), ("flux_y", faces), ("flux_x", faces),
                        ("volume_x", faces), ("volume_y", faces)]
            state, peak = plan.get_state_and_peak()
            flux = plan.get_face_discharge()
            volume = plan.get_cumulative_face_volumes()
            expected = np.r_[state[..., 0].ravel()[cells], state[..., 1].flat[16],
                             state[..., 2].flat[22], peak.ravel()[cells],
                             plan.get_infiltration_depth().ravel()[cells],
                             flux["qy"].ravel()[faces], flux["qx"].ravel()[faces],
                             volume["qx"].ravel()[faces], volume["qy"].ravel()[faces]]
            np.testing.assert_array_equal(plan.gauges(requests), expected)
            with self.assertRaises(ValueError):
                plan.gauges([("depth", 44)])
            with self.assertRaises(RuntimeError):
                plan._call("gauges 99999999")
            ids = np.arange(4160) % 44
            np.testing.assert_array_equal(plan.gauges([("depth", ids)]), state[..., 0].ravel()[ids])

    def test_lake_at_rest_over_bed_steps(self):
        y, x = np.indices((13, 37))
        z = 0.35 * np.sin(x / 6) + 0.2 * (y > 5)
        mask = (x != 5) | (y > 3)
        h = np.where(mask, 1 - z, 0)
        with Surface(bed_elevation=z, dx=1.3, dy=0.8, active_mask=mask, depth=h) as plan:
            status = plan.run(1.0)
            q = plan.get_conservative_state()
            self.assertGreater(status["rejected_cfl_trials"], 0)
            self.assertLess(status["batches"], status["steps"])
            np.testing.assert_allclose(q[..., 0], h, atol=1e-12)
            np.testing.assert_allclose(q[..., 1:], 0, atol=1e-12)
            self.assertAlmostEqual(status["water_m3"], h.sum() * 1.3 * 0.8)

    def test_indirect_tiles_wet_front_and_recession(self):
        # Partial tiles, a masked opening, a stage on a tile boundary and
        # two rain pulses with a dry interval longer than one device batch.
        ny, nx = 39, 139
        y, x = np.indices((ny, nx))
        mask = (x != 63) | (y > 26)
        bx = np.zeros((ny, nx + 1), dtype=int)
        bx[8, 64] = 3
        depth = np.where((x == 31) & (y == 15), 0.8, 0.0)
        depth[-1, -1] = 1.0e-10
        options = dict(
            bed_elevation=0.002 * (x + y),
            active_mask=mask,
            depth=depth,
            dx=np.linspace(0.7, 1.5, nx),
            dy=1.1,
            boundary_x=bx,
            stage_series_x=([0.0, 0.8, 2.0, 5.0], [0.144, 0.45, 0.144, 0.144]),
            rainfall=([0.0, 0.6, 1.0, 1.2, 3.6, 4.0, 5.0], [0.0, 0.0, 0.004, 0.0, 0.0, 0.002, 0.0]),
            rainfall_multiplier=np.where(mask & (x > 66), 1.0, 0.0),
            infiltration=np.where((x > 66) & (x < 120), 0.002, 0.0),
            maximum_dt=0.09,
            cfl_policy="directional",
            timestep_predictor="geometric",
        )
        with Surface(**options) as dense, Surface(**options, execution_mode="tiles") as sparse:
            saved = sparse.checkpoint()
            for duration in (0.6, 1.4, 1.6, 1.4):
                a, b = dense.run(duration), sparse.run(duration)
                for key in ("steps", "rejected_cfl_trials"):
                    self.assertEqual(a[key], b[key])
                np.testing.assert_allclose(
                    dense.get_conservative_state(), sparse.get_conservative_state(), atol=1.0e-11
                )
                np.testing.assert_allclose(
                    dense.get_max_water_depth(), sparse.get_max_water_depth(), atol=1.0e-11
                )
                for reader in ("get_face_discharge", "get_cumulative_face_volumes", "get_water_ledger"):
                    left, right = getattr(dense, reader)(), getattr(sparse, reader)()
                    for key in left:
                        np.testing.assert_allclose(left[key], right[key], atol=1.0e-11)
            sparse.restore(saved)
            np.testing.assert_array_equal(sparse.get_water_depth(), depth)

    def test_single_accepted_step_and_ledger(self):
        with Surface(dx=1.0, dy=1.0, bed_elevation=np.zeros((5, 6)), depth=0.5, infiltration=1.0e-5) as plan:
            start = plan.checkpoint()
            report = plan.step(1.0)
            self.assertGreater(report["rejected_cfl_trials"], 0)
            self.assertEqual(report["steps"], 1)
            self.assertEqual(sum(report["dt_histogram"]), 1)
            self.assertAlmostEqual(report["dt_rms_s"], report["elapsed"])
            ledger = plan.get_water_ledger()
            np.testing.assert_allclose(plan.get_infiltration_depth(), ledger["soil"])
            np.testing.assert_allclose(plan.get_water_depth() + ledger["soil"], 0.5)
            plan.restore(start)
            self.assertEqual(plan.step(0.001)["elapsed"], 0.001)

    def test_directional_cfl_rectangular_lake(self):
        # At rest c=2 m/s. The directional bound is 0.4/(2/1+2/4).
        with Surface(
            bed_elevation=np.zeros((5, 11)),
            dx=1.0,
            dy=4.0,
            gravity=4.0,
            depth=1.0,
            maximum_dt=0.2,
            cfl=0.4,
            cfl_policy="directional",
        ) as plan:
            status = plan.run(0.2)
            self.assertEqual(status["rejected_cfl_trials"], 1)
            self.assertEqual(status["steps"], 2)
            self.assertAlmostEqual(status["maximum_dt"], 0.95 * 0.16)
            self.assertAlmostEqual(status["water_m3"], 220.0)

    def test_graded_cell_ledger(self):
        ny, nx = 9, 23
        dx = np.geomspace(0.8, 3.5, nx)
        dy = np.geomspace(2.1, 0.6, ny)
        y, x = np.indices((ny, nx))
        mask = (x != 6) | (y > 5)
        depth = np.where(mask & (x < 7), 0.15, 0.0)
        area = dy[:, None] * dx
        bx = np.zeros((ny, nx + 1))
        bx[:, 0] = 3
        with Surface(
            dx=dx,
            dy=dy,
            bed_elevation=0.002 * (x + y),
            active_mask=mask,
            depth=depth,
            rain=1e-4,
            infiltration=4e-5,
            boundary_x=bx,
            stage_x=0.3,
        ) as plan:
            report = plan.run(1.2)
            soil, rain, boundary = plan.get_cumulative_depths()
            h = plan.get_conservative_state()[..., 0]
            faces = plan.get_cumulative_face_volumes()
            net = -np.diff(faces["qx"], axis=1) - np.diff(faces["qy"], axis=0)
            np.testing.assert_allclose(((h - depth + soil - rain) * area)[mask], net[mask], atol=1.0e-12)
            self.assertAlmostEqual((h * area).sum(), report["water_m3"])
            self.assertAlmostEqual((boundary * area).sum(), report["boundary_net_m3"])
        for invalid in ([1.0, 0.0], [-1.0, 2.0], [np.nan, 1.0], [1.0], [[1.0, 2.0]]):
            with self.assertRaises(ValueError):
                Surface(dx=invalid, dy=1.0, bed_elevation=[[0.0, 0.0]])

    @unittest.skipUnless(os.environ.get("FLOODWARP_CUDA_RESTART") == "1", "requires FloodWarp CUDA")
    def test_graded_floodwarp_restart(self):
        for limiter, cfl, predictor in (
            ("adaptive", "legacy", "legacy"),
            ("adaptive", "directional", "geometric"),
            ("minmod", "legacy", "geometric"),
            ("mc", "directional", "legacy"),
        ):
            with self.subTest(limiter=limiter, cfl=cfl, predictor=predictor):
                self._check_graded_restart(limiter, cfl, predictor)

    def _check_graded_restart(self, limiter, cfl, predictor):
        import warp as wp
        from floodwarp.solver_factory import create_overland_solver

        wp.init()
        nx, ny = 47, 17
        y, x = np.indices((ny, nx))
        solver = create_overland_solver(
            nx=nx,
            ny=ny,
            device="cuda:0",
            explicit_maximum_dt=0.25,
            limiter=limiter,
            cfl_policy=cfl,
            timestep_predictor=predictor,
            dx=np.linspace(0.7, 1.8, nx),
            dy=1.5,
            bed_elevation=0.002 * (x + y),
            active_mask=np.ones_like(x, dtype=bool),
            manning_n=np.full(x.shape, 0.035),
        )
        solver.set_water_depth(depth=np.where(x < 18, 0.5, 0.1))
        solver.run_device_loop(duration=0.7, use_cuda_graph=True)
        saved = solver.capture_state()
        solver.run_device_loop(duration=0.5, use_cuda_graph=True)
        end = solver.capture_state()
        wp.synchronize_device("cuda:0")
        with Surface.from_floodwarp(saved) as plan:
            self._compare_snapshot(plan, saved, 0.0)
            result = plan.run(0.5, statistics=True)
            ref = end["arrays"]
            np.testing.assert_array_equal(
                result["dt_histogram"], ref["dt_histogram"] - saved["arrays"]["dt_histogram"]
            )
            self.assertAlmostEqual(result["next_dt"], ref["fv2_cfl_predictor"].item(), places=6)
            self.assertAlmostEqual(result["dt_rms_s"], np.sqrt(end["control"][6] / result["steps"]), places=6)
            self.assertEqual(result["total_steps"], end["steps"])
            self._compare_snapshot(plan, end, 1.0e-7)

    def test_sparse_rows_follow_sources_and_masked_stages(self):
        # An unused positive rain curve asks the worker to visit all rows.
        # The zero multiplier keeps the two physical models identical.
        shape = (81, 117)
        bed = np.zeros(shape)
        active = np.ones(shape, dtype=bool)
        active[39, 18:46] = False
        by = np.zeros((82, 117), dtype=int)
        by[40, 30] = 3
        bx = np.zeros((81, 118), dtype=int)
        bx[42, 0] = 3
        fields = dict(
            bed_elevation=bed,
            active_mask=active,
            dx=1.0,
            dy=1.0,
            boundary_y=by,
            stage_y=0.4,
            boundary_x=bx,
            stage_x=0.2,
        )
        for dense in (True, False):
            options = {}
            if dense:
                options.update(rainfall=([0.0, 10.0], [1.0, 1.0]), rainfall_multiplier=0.0)
            results = []
            with Surface(**fields, **options) as plan:
                for row in (None, 4, 75, None):
                    rain = np.zeros(shape)
                    if row is not None:
                        rain[row, 50] = 0.01
                    plan.set_source_rates(rain=rain, infiltration=0.002)
                    report = plan.run(0.45)
                    results.extend(
                        (
                            plan.get_conservative_state(),
                            plan.get_max_water_depth(),
                            plan.get_cumulative_depths(),
                            plan.get_boundary_volumes(),
                            *plan.get_face_discharge().values(),
                            *plan.get_cumulative_face_volumes().values(),
                            [report["steps"], report["rejected_cfl_trials"]],
                        )
                    )
            if dense:
                reference = results
            else:
                for actual, expected in zip(results, reference, strict=True):
                    np.testing.assert_allclose(actual, expected, atol=1.0e-12, rtol=1.0e-12)

    def test_failed_interval_and_device_restore(self):
        z = np.zeros((6, 25))
        h = np.zeros_like(z)
        h[:, :6] = 0.5
        with Surface(bed_elevation=z, dx=1, dy=1, depth=h, manning_n=0.04) as plan:
            slot = plan.checkpoint()
            with self.assertRaisesRegex(RuntimeError, "step limit"):
                plan.run(1.5, max_steps=2)
            with self.assertRaisesRegex(RuntimeError, "restore"):
                plan.get_conservative_state()
            plan.restore(slot)
            plan.run(0.8)
            midpoint = plan.checkpoint()
            status = plan.run(0.7)
            q, peak = plan.get_state_and_peak()
            with self.assertRaisesRegex(RuntimeError, "wrong Vulkan output length"):
                plan._call("fields 0 1", out=np.empty(1))
            np.testing.assert_array_equal(q, plan.get_conservative_state())
            np.testing.assert_array_equal(peak, plan.get_max_water_depth())
            self.assertGreater(q[3, 8, 0], 0)
            self.assertTrue(np.all(q[..., 0] >= 0))
            self.assertAlmostEqual(status["water_m3"], h.sum())
            plan.set_source_rates(rain=0.05, infiltration=0)
            plan.run(0.1)
            plan.restore(midpoint)
            replay = plan.run(0.7)
            self.assertEqual(replay["steps"], status["steps"])
            self.assertEqual(replay["rain_m3"], 0)
            np.testing.assert_allclose(plan.get_conservative_state(), q, atol=1e-12)
            np.testing.assert_allclose(plan.get_max_water_depth(), peak, atol=1e-12)
            slot.release()
            with self.assertRaises(ValueError):
                plan.restore(slot)

    def test_supply_limited_infiltration_and_stages(self):
        z = np.zeros((1, 1))
        with Surface(bed_elevation=z, dx=2, dy=3, rain=1e-4, infiltration=1e-3, boundary_x=[[3, 2]]) as plan:
            status = plan.run(0.2)
            self.assertEqual(status["water_m3"], 0)
            self.assertAlmostEqual(status["infiltration_m3"], 1.2e-4)
            plan.set_stages(stage_x=0.2, stage_y=0.0)
            plan.set_source_rates(rain=0.0, infiltration=0.0)
            status = plan.run(1)
            self.assertGreater(status["boundary_net_m3"], 0)
            self.assertAlmostEqual(status["boundary_net_m3"], status["water_m3"])
            np.testing.assert_allclose(
                plan.get_cumulative_depths()[:, 0, 0], [2e-5, 2e-5, status["boundary_net_m3"] / 6]
            )

    def test_timed_rainfall_and_absolute_clock(self):
        z = np.zeros((1, 3))
        factor = np.array([[0.0, 1.0, 3.0]])
        with Surface(
            bed_elevation=z,
            dx=1,
            dy=1,
            active_mask=[[1, 0, 1]],
            rainfall=([0.0, 0.55, 0.7], [0.0, 0.1, 0.1]),
            rainfall_multiplier=factor,
        ) as plan:
            plan.run(0.4)
            save = plan.checkpoint()
            report = plan.run(0.6)
            self.assertEqual(report["time_s"], 1.0)
            self.assertAlmostEqual(report["rain_m3"], 3 * (0.055 / 2 + 0.015))
            self.assertAlmostEqual(report["water_m3"], report["rain_m3"])
            plan.restore(save)
            replay = plan.run(0.7)
            self.assertEqual(replay["time_s"], 1.1)
            self.assertAlmostEqual(replay["water_m3"], report["water_m3"])

    def test_exponential_infiltration(self):
        # A single step has two split source intervals. Compute each
        # midpoint with the history carried forward from the prior split.
        history = 0.0
        for _ in range(2):
            rate = 0.01 + 0.09 * np.exp(-history / 0.2)
            history += 0.05 * (0.01 + 0.09 * np.exp(-(history + 0.025 * rate) / 0.2))
        with Surface(
            bed_elevation=[[0]], depth=1, dx=4, dy=4, exponential_infiltration=(0.1, 0.2, 0.01)
        ) as plan:
            report = plan.run(0.1)
            self.assertEqual(report["steps"], 1)
            self.assertAlmostEqual(report["infiltration_m3"], 16 * history, places=12)

    def test_overlapping_forcing_and_stage_coverage(self):
        with Surface(
            bed_elevation=[[0]],
            dx=3,
            dy=3,
            boundary_x=[[3, 0]],
            boundary_y=[[0], [3]],
            stage_series_x=([0, 0.1, 0.25], [0, 0.02, 0.1]),
            stage_series_y=([0, 0.05, 0.25], [0, 0.1, 0.05]),
        ) as plan:
            backup = plan.checkpoint()
            report = plan.run(0.25)
            self.assertEqual(report["steps"], 3)
            self.assertGreater(report["boundary_net_m3"], 0)
            q = plan.get_conservative_state()
            plan.restore(backup)
            plan.run(0.05)
            plan.run(0.05)
            plan.run(0.15)
            np.testing.assert_allclose(q, plan.get_conservative_state(), atol=1e-12)
            with self.assertRaisesRegex(RuntimeError, "solver guard"):
                plan.run(0.1)

    def test_masked_face_ownership_and_restore(self):
        y, x = np.indices((7, 19))
        mask = (x + y) % 7 != 2
        bed = 0.01 * x + 0.002 * y
        h = np.where(mask, 0.3, 0.0)
        bx = 3 * np.diff(mask, axis=1, prepend=False, append=False)
        by = 3 * np.diff(mask, axis=0, prepend=False, append=False)
        with Surface(
            bed_elevation=bed,
            active_mask=mask,
            depth=h,
            dx=1.5,
            dy=2,
            boundary_x=bx,
            boundary_y=by,
            stage_x=0.7,
            stage_y=0.05,
        ) as plan:
            report = plan.run(0.4)
            self.assertGreater(report["rejected_cfl_trials"], 0)
            checkpoint = plan.checkpoint()
            net = plan.get_cumulative_face_volumes()
            flux = plan.get_face_discharge()
            delta = plan.get_conservative_state()[..., 0] - h
            by_faces = -np.diff(net["qx"], axis=1) - np.diff(net["qy"], axis=0)
            np.testing.assert_allclose(3 * delta[mask], by_faces[mask], atol=1.0e-12)
            incoming, outgoing = plan.get_boundary_volumes()
            self.assertGreater(incoming.sum(), 0)
            self.assertGreater(outgoing.sum(), 0)
            self.assertAlmostEqual(incoming.sum(), report["boundary_inflow_m3"])
            self.assertAlmostEqual(outgoing.sum(), report["boundary_outflow_m3"])
            self.assertAlmostEqual(report["boundary_net_m3"], by_faces[mask].sum())
            plan.run(0.1)
            plan.restore(checkpoint)
            for key, values in plan.get_cumulative_face_volumes().items():
                np.testing.assert_array_equal(values, net[key])
            for key, values in plan.get_face_discharge().items():
                np.testing.assert_array_equal(values, flux[key])

    @unittest.skipUnless(os.environ.get("FLOODWARP_CUDA_RESTART") == "1", "requires FloodWarp CUDA")
    def test_floodwarp_storm_restart(self):
        import warp as wp
        from validation.hancock_channel import channel

        wp.init()
        solver, _ = channel(nx=48, ny=16, mode=None, device="cuda:0")
        solver.run_device_loop(duration=132.0, use_cuda_graph=True)
        saved = solver.capture_state()
        report = solver.run_device_loop(duration=19.0, use_cuda_graph=True)
        end = solver.capture_state()
        wp.synchronize_device("cuda:0")
        with Surface.from_floodwarp(saved) as plan:
            self._compare_snapshot(plan, saved, 0.0)
            slot = plan.checkpoint()
            result = plan.run(19.0)
            self.assertEqual(result["steps"], report["steps"])
            self.assertEqual(result["total_steps"], end["steps"])
            self.assertEqual(result["rejected_cfl_trials"], report["rejected_cfl_trials"])
            self.assertAlmostEqual(result["time_s"], end["time"])
            self.assertLess(abs(result["balance_error_m3"]), 1.0e-8)
            self._compare_snapshot(plan, end, 1.0e-7)
            plan.restore(slot)
            self._compare_snapshot(plan, saved, 0.0)
            self.assertEqual(plan.run(1.0)["total_steps"], saved["steps"] + 2)
        with self.assertRaisesRegex(ValueError, "clock"):
            Surface.from_floodwarp(dict(saved, steps=0))
        with self.assertRaisesRegex(RuntimeError, "solver guard"):
            Surface.from_floodwarp(dict(saved, initial_volume=0.0))
        saved["arrays"]["maximum"][:] = 0.0
        with self.assertRaisesRegex(RuntimeError, "peak"):
            Surface.from_floodwarp(saved)

    def _compare_snapshot(self, plan, state, tolerance):
        ref = state["arrays"]
        soil, rain, _ = plan.get_cumulative_depths()
        incoming, outgoing = plan.get_boundary_volumes()
        actual = dict(
            q=plan.get_conservative_state(),
            maximum=plan.get_max_water_depth(),
            soil=soil,
            rain_sum=rain,
            inflow=incoming,
            outflow=outgoing,
        )
        for kind, faces in (
            ("flux", plan.get_face_discharge()),
            ("volume", plan.get_cumulative_face_volumes()),
        ):
            for axis in ("x", "y"):
                actual[kind + "_" + axis] = faces["q" + axis]
        for name, values in actual.items():
            target = ref[name]
            if name.startswith("flux"):
                target = target[:, 0]
            np.testing.assert_allclose(
                values, target.reshape(values.shape), atol=tolerance, rtol=tolerance, err_msg=name
            )

    def test_guard_and_validation(self):
        z = np.zeros((2, 2))
        for bad in (
            {"boundary_x": 4},
            {"depth": -1},
            {"cfl": 0.5},
            {"hu": np.inf},
            {"active_mask": 0.1},
            {"rain": [1, 2]},
        ):
            with self.assertRaises(ValueError):
                Surface(bed_elevation=z, dx=1, dy=1, **bad)
        with Surface(bed_elevation=z, dx=1, dy=1, depth=2, minimum_dt=0.2) as plan:
            with self.assertRaisesRegex(RuntimeError, "solver guard"):
                plan.run(1.0)


if __name__ == "__main__":
    unittest.main()
