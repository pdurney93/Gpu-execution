# SPDX-License-Identifier: AGPL-3.0-only
"""Check the installed CPU-only release without loading a GPU runtime."""
import unittest

import numpy as np
from gpu_execution.surface import ReplayCFLViolation
from gpu_execution.leaf_cpu import LeafSurface
from gpu_execution.surface_cpu import CpuSurface


def observe(plan):
    q, peak = plan.get_state_and_peak()
    return (q, peak, *plan.get_water_ledger().values(), *plan.get_face_discharge().values(),
            *plan.get_cumulative_face_volumes().values())


def storm():
    y, x = np.indices((48, 191))
    active = (x < 17) | (y != 15)
    boundary = np.zeros((48, 192), dtype=int)
    boundary[3:9, 0] = 3
    boundary[:, -1] = 2
    return dict(bed_elevation=.007*(y-x), depth=np.where((x < 10) & active, .3, 0.),
                active_mask=active, dx=np.linspace(.7, 1.4, 191), dy=.9, maximum_dt=.25,
                manning_n=.025 + .0001*x, boundary_x=boundary,
                stage_series_x=([0., .13, 1.], [.2, .4, .25]),
                rainfall=([0., .09, .2, .3, .6], [0., 0., .002, .001, 0.]),
                rainfall_multiplier=np.where(x > 160, 1., 0.),
                exponential_infiltration=(.0001, .003, .00001), timestep_predictor="damped")


class CpuTests(unittest.TestCase):
    def test_sweep_crosses_row_boundaries(self):
        # Includes a one-row tail, internal holes and a moving dry front.
        # The separate compact passes provide an independent schedule.
        y, x = np.indices((159, 139))
        live = (x < 83) | (y % 32 != 31)
        options = dict(dx=.9, dy=1.2, maximum_dt=.5, active_mask=live,
                       bed_elevation=.0008*(x+y), manning_n=.03,
                       depth=np.where((x < 64) & live, .21+.02*np.cos(.3*y), 0.),
                       rainfall=([0., .3, .6], [0., .002, 0.]), timestep_predictor="damped")
        with CpuSurface(**options, threads=1, execution_mode="compact") as plan:
            direct = plan.run(.6, record_clock=True)
            expected = observe(plan)
            self.assertEqual(plan.metrics()["sweep_s"], 0.)
        with CpuSurface(**options, threads=4, execution_mode="dense") as plan:
            result = plan.run(.6, record_clock=True)
            self.assertGreater(plan.metrics()["sweep_s"], 0.)
            self.assertGreater(result["rejected_cfl_trials"], 0)
            np.testing.assert_array_equal(result["schedule"], direct["schedule"])
            for a, b in zip(observe(plan), expected, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_ordered_reverse_reduction(self):
        # A non-aligned grid crossing a batch boundary, with coupled stencils
        # and shared storm and stage ordinates. Exercise both sparse and
        # heavily seeded observations on the same accepted trajectory.
        shape = (204, 251)
        y, x = np.indices(shape)
        rng = np.random.default_rng(736)
        edge = np.zeros((shape[0],shape[1]+1), dtype=int)
        edge[:,0] = 3
        args = dict(dx=1.,dy=1.,maximum_dt=.05,bed_elevation=.0001*x,
                    depth=.1+.002*rng.normal(size=shape), manning_n=.025,
                    hu=.01*rng.normal(size=shape), hv=.01*rng.normal(size=shape),
                    boundary_x=edge, stage_series_x=([0.,.2],[.12,.105]),
                    rainfall=([0.,.2],[.0001,.0002]), linearize=True,
                    exponential_infiltration=(.00008,.002,.00001))
        n = int(np.prod(shape))
        rows = [("depth", np.arange(n), rng.normal(size=n)),
                ("flux_x", np.arange(0,n,17), rng.normal(size=len(range(0,n,17)))),
                ("volume_y", np.arange(0,n,23), rng.normal(size=len(range(0,n,23))))]
        for threads in (1,4):
            with CpuSurface(**args,threads=threads) as plan:
                before = plan.checkpoint()
                result = plan.run(.1,record_clock=True)
                plan.begin_reverse()
                plan.seed_reverse(rows)
                plan.reverse_steps(before,result["schedule"],checkpoints=1)
                keys = ("depth","hu","hv","manning","bed","soil","f0","fd","rain_rates","levels_x")
                values = np.concatenate([plan.gradient(key) for key in keys])
                self.assertTrue(np.isfinite(values).all())
                if threads == 1:
                    expected = values
                else:
                    np.testing.assert_array_equal(values,expected)

    def test_single_leaf_balance(self):
        with LeafSurface(threads=1, sites=[[0., .03, 1., 1., 1., 0., 0., 0., 0.]],
                         coverage=[0], endpoints=[[0,1,0], [1,0,0], [0,1,1], [1,0,1]],
                         geometry=[[1., 1., 0., 0., -.5, 0.], [1., 1., .5, 0., 0., 0.],
                                   [1., 1., 0., 0., 0., -.5], [1., 1., 0., .5, 0., 0.]],
                         metric=[], interior=0, rule=2, gravity=9.81, dry=1.e-8, cfl=.8,
                         minimum=0., maximum=.25) as plan:
            plan.set_state([[0., 0., 0.]], np.zeros((1, 4)))
            plan.set_controls([[.01, .004]], np.ones(4, dtype=int), np.zeros(4))
            report, fields, _ = plan.advance(1., 100, sparse=True)
            self.assertEqual(report["steps"], 4)
            np.testing.assert_allclose(fields, [[.006, 0., 0., .01, .004, 0., 0.]], atol=1.e-15)
            np.testing.assert_array_equal(plan.face_volumes(), 0.)

            self.assertTrue(plan.settings["leaf_separate_state"])
            self.assertTrue(plan.settings["leaf_undo"])
            plan.take_transfers()
            plan.undo_interval()
            self.assertEqual(plan.take_transfers()["bulk_upload_bytes"], 0)
            with self.assertRaisesRegex(RuntimeError, "no interval available"):
                plan.undo_interval()
            with self.assertRaisesRegex(RuntimeError, "local interval rolled back.*step limit"):
                plan.advance(1., 1, sparse=True)
            _, again, _ = plan.advance(1., 100, sparse=True)
            np.testing.assert_array_equal(again, fields)
            gauges = [("rain", [0]), ("depth", [0, 0]), ("volume", [1])]
            with self.assertRaisesRegex(RuntimeError, "local observation rolled back"):
                plan.advance_gauges([.25, .25], gauges, 1, sparse=True)
            report, fields, _ = plan.advance_gauges([.25, .25], gauges, 2, sparse=True)
            np.testing.assert_array_equal(report["window_steps"], [1, 1])
            np.testing.assert_allclose(report["gauges"], [[.0125, .0075, .0075, 0.],
                                                           [.015, .009, .009, 0.]], atol=1.e-15)
            np.testing.assert_allclose(fields, [[.009, 0., 0., .015, .006, 0., 0.]], atol=1.e-15)

            plan.separate_fields()
            _, (q, totals), _ = plan.advance(.25, 1, sparse=True)
            np.testing.assert_allclose(q, [[.0105, 0., 0.]], atol=1.e-15)
            np.testing.assert_allclose(totals, [[.0175, .007, 0., 0.]], atol=1.e-15)
            _, (q, totals), _ = plan.advance_gauges([.25, .25], gauges, 2, sparse=True)
            np.testing.assert_allclose(q, [[.0135, 0., 0.]], atol=1.e-15)
            np.testing.assert_allclose(totals, [[.0225, .009, 0., 0.]], atol=1.e-15)

            rows = [[("depth", [0]), ("rain", [0])], [("depth", [0])]]
            track = plan.record_observations([.25, .5], rows)
            np.testing.assert_allclose(track["predictions"], [.015, .025, .018], atol=1.e-15)
            _, jvp = plan.fixed_action(direction={"rain": [1.]})
            np.testing.assert_allclose(jvp, [.25, .25, .75], atol=1.e-15)
            _, adjoint = plan.fixed_action(seed=[1., 2., 3.], checkpoints=2)
            np.testing.assert_allclose(adjoint["rain"], [3.], atol=1.e-15)
            np.testing.assert_allclose(adjoint["infil"], [-2.5], atol=1.e-15)
            with self.assertRaisesRegex(RuntimeError, "negative local input"):
                plan.fixed_action(controls={"rain": [-1.]})
            _, values = plan.fixed_action()
            np.testing.assert_array_equal(track["predictions"], values)

            # A VJP consumes at most one set of matching forward roots.
            seed = [1., 2., 3.]
            for budget in (1, 2, 4):
                _, sample = plan.fixed_action(checkpoints=budget)
                cached, gradient = plan.fixed_action(seed=seed, checkpoints=budget)
                full, original = plan.fixed_action(seed=seed, checkpoints=budget)
                np.testing.assert_array_equal(sample, track["predictions"])
                self.assertLess(cached["replay_steps"], full["replay_steps"])
                for key in gradient:
                    np.testing.assert_array_equal(gradient[key], original[key])
                plan.fixed_action(controls=dict(rain=[.027]), checkpoints=budget)
                reset, gradient = plan.fixed_action(seed=seed, checkpoints=budget)
                self.assertEqual(reset["replay_steps"], full["replay_steps"])
                for key in gradient:
                    np.testing.assert_array_equal(gradient[key], original[key])
            # Replay a fully retired cell. Its rain ledger remains
            # differentiable, even with no packed cells or incident faces.
            for sink in (.004, 0.):
                dry = dict(depth=[0.], rain=[0.], infil=[sink])
                _, tangent = plan.fixed_action(controls=dry, direction=dict(rain=[1.]))
                trace = 0. if sink else .125
                np.testing.assert_array_equal(tangent, [trace, .25, trace])
                _, gradient = plan.fixed_action(controls=dry, seed=[1., 2., 3.])
                np.testing.assert_array_equal(gradient["rain"], [.5+4*trace])
                np.testing.assert_array_equal(gradient["infil"], [-4*trace])
            _, values = plan.fixed_action()
            np.testing.assert_array_equal(track["predictions"], values)

    def test_restart_replay_and_parallel(self):
        options = storm()
        with CpuSurface(**options, threads=1, execution_mode="dense") as plan:
            result = plan.run(.7, record_clock=True)
            self.assertGreater(result["rejected_cfl_trials"], 0)
            self.assertLess(abs(result["balance_error_m3"]), 1.e-10)
            self.assertGreater(result["infiltration_m3"], 0.)
            np.testing.assert_array_equal(result["dt_histogram"].sum(), result["steps"])
            schedule = result["schedule"]
            for knot in (.09, .13, .2, .3, .6):
                self.assertIn(knot, schedule[:, 0])
            expected = observe(plan)
            self.assertGreater(expected[0][0, -2, 0], 0.)
        for mode in ("compact", "auto"):
            with CpuSurface(**options, threads=4, execution_mode=mode) as plan:
                saved = plan.checkpoint()
                other = plan.run(.7, record_clock=True)
                np.testing.assert_array_equal(other["schedule"], schedule)
                for left, right in zip(observe(plan), expected):
                    np.testing.assert_array_equal(left, right)
                plan.restore(saved)
                with self.assertRaises(ReplayCFLViolation):
                    plan.replay_steps([[0., .09]])
                plan.restore(saved)
                plan.replay_steps(schedule)
                np.testing.assert_array_equal(plan.get_conservative_state(), expected[0])
                np.testing.assert_array_equal(plan.gauges([("depth", [0, 1])]), expected[0][0, :2, 0])

    def test_retire_dry_banks_after_a_shower(self):
        y, x = np.indices((150, 192))
        wet = (y >= 27) & (y < 123)
        opts = dict(dx=2., dy=2., maximum_dt=.1, bed_elevation=np.where(wet, 0., 3.),
                    depth=np.where(wet, 1.+.015*np.cos(np.pi*(x+.5)/192), 0.),
                    rainfall=([0., .1, .9, 1., 1.6], [.0001, 0., 0., .0004, .0003]),
                    infiltration=np.where(wet, 0., .0002), manning_n=.03, threads=4)
        for mode in ("dense", "auto"):
            with CpuSurface(**opts, execution_mode=mode) as plan:
                stats = plan.run(1.6, record_clock=True)
                self.assertLess(abs(stats["balance_error_m3"]), 1.e-8)
                if mode == "dense":
                    reference = observe(plan)
                    clock = stats["schedule"]
                else:
                    self.assertGreater(plan.metrics()["dense_trials"], 0)
                    self.assertGreater(plan.metrics()["compact_trials"], 0)
                    np.testing.assert_array_equal(stats["schedule"], clock)
                    for a, b in zip(observe(plan), reference, strict=True):
                        np.testing.assert_array_equal(a, b)
                    self.assertGreater(plan.get_conservative_state()[0, 0, 0], 0.)

    def test_two_fronts_cross_block_edges(self):
        # Physical columns 62 and 63 straddle the padded worker boundary.
        # Both initially dry end cells receive water from their own side.
        bed = np.zeros((16, 704))
        depth = np.zeros_like(bed)
        depth[4:9, 59:62] = .48
        depth[5:11, 64:68] = .26
        depth[7, 316] = .2
        multiplier = np.zeros_like(bed)
        multiplier[7, 510] = 1.
        config = dict(bed_elevation=bed, depth=depth, dx=1., dy=1., manning_n=.025,
                      rainfall=([0., .6, .8, 1., 1.8], [0., 0., .04, 0., 0.]),
                      rainfall_multiplier=multiplier, maximum_dt=.05)
        with CpuSurface(**config, threads=1, execution_mode="dense") as full, \
                CpuSurface(**config, threads=4, execution_mode="compact") as small:
            for duration in (.35, .25, .4, .8):
                baseline = full.run(duration)
                result = small.run(duration)
                self.assertEqual(baseline["steps"], result["steps"])
                self.assertLess(abs(result["balance_error_m3"]), 1.e-10)
                for a, b in zip(full.get_state_and_peak(), small.get_state_and_peak(), strict=True):
                    np.testing.assert_array_equal(a, b)
                for key, q in full.get_cumulative_face_volumes().items():
                    np.testing.assert_array_equal(q, small.get_cumulative_face_volumes()[key])
            h = small.get_water_depth()
            self.assertTrue(np.all(h[7, 62:64] > 0.))
            self.assertGreater(h[7, 511], 0.)

    def test_projected_channel_and_reactivation(self):
        # Use a wall at a strip boundary and a hole inside the channel.
        # Rebind to a detached reach after projection, then restore.
        y, x = np.indices((137, 263))
        use = (x != 63) | (y > 12)
        low = ((y >= 6) & (y < 21)) | ((y >= 104) & (y < 125))
        depth = np.where(low & use, 1.2 + .00005*np.sin(.04*x), 0.)
        reference = []
        for mode, layout, threads in (("dense", "dense", 1), ("compact", "packed", 4), ("auto", "auto", 4)):
            with CpuSurface(dx=1., dy=1., bed_elevation=np.where(low, 0., 3.), active_mask=use,
                            threads=threads, execution_mode=mode, pressure_layout=layout,
                            local_switching=True, implicit_gravity=True, maximum_dt=2.) as plan:
                start = plan.checkpoint()
                for trial, wet in enumerate((y < 60, y >= 60, y < 60)):
                    plan.restore(start)
                    water = np.where(wet, depth, 0.)
                    plan.set_initial_state(depth=water, hu=2.*water if trial == 2 else 0.)
                    report = plan.run(.11 if trial == 2 else 1.)
                    if trial == 2:
                        self.assertEqual(report["pressure_steps"], 0)
                    else:
                        self.assertGreater(report["pressure_steps"], 0)
                        self.assertLessEqual(report["pressure_residual_fraction"]**2, 1.01)
                    self.assertLess(abs(report["balance_error_m3"]), 1.e-8)
                    v = plan.get_cumulative_face_volumes()
                    actual = (plan.get_conservative_state(), v["qx"], v["qy"])
                    if mode == "dense":
                        reference.append(actual)
                    else:
                        self.assertGreater(plan.metrics()["compact_trials"], 0)
                        for check, expected in zip(actual, reference[trial], strict=True):
                            np.testing.assert_allclose(check, expected, atol=1.e-9, rtol=1.e-9)

    def test_strided_explicit_intervals(self):
        import os
        from unittest.mock import patch

        y, x = np.indices((12, 16))
        settings = dict(SURFACE_CPU_TAPE_MIB="1", SURFACE_CPU_TAPE_STRIDE="4")
        with patch.dict(os.environ, settings):
            worker = CpuSurface(dx=2., dy=2., bed_elevation=.0001*(x+y), manning_n=.025,
                                depth=.25+.0005*np.sin(.2*x), hu=.004, maximum_dt=1./32.,
                                execution_mode="dense", threads=1, linearize=True)
        with worker as plan:
            self.assertEqual(plan.settings["surface_tape_stride"], 4)
            self.assertLessEqual(plan.settings["surface_tape_bytes"], 1 << 20)
            fields = ("depth", "hu", "bed", "manning", "volume_x")
            obs = [(4, [("depth", [17], [.5])]), (9, [("volume_x", [33, 34], [-.2, .3])]),
                   (13, [("hu", [22], [.7])])]
            initial = plan.checkpoint()
            with self.assertRaisesRegex(RuntimeError, "exceeds maximum timestep"):
                plan.replay_steps([[0., 1./16]])
            plan.restore(initial)
            blocks = []
            for _ in range(2):
                other = plan.checkpoint()
                saved = plan.checkpoint()
                clock = plan.run(13./32, record_clock=True)["schedule"]
                self.assertEqual(len(clock), 13)
                blocks.append((saved, other, clock))
            for saved, other, clock in blocks:
                for key, cost in ((other, 85), (saved, 25)):
                    plan.begin_reverse()
                    report = plan.reverse_steps(key, clock, first=3, observations=obs)
                    self.assertEqual(report["replayed"], cost)
                    actual = np.concatenate([plan.gradient(name) for name in fields])
                    if key is other:
                        expected = actual
                    else:
                        np.testing.assert_array_equal(actual, expected)
                shorter = clock.copy()
                shorter[-1, 1] *= .95
                plan.begin_reverse()
                report = plan.reverse_steps(saved, shorter, first=3, observations=obs)
                self.assertEqual(report["replayed"], 85)
                saved.release()
                other.release()

    def test_pressure_history_matches_ordinary_reverse(self):
        y, x = np.indices((24, 48))
        u, v = np.pi*(x+.5)/48, np.pi*(y+.5)/24
        circulation = (.001*np.cos(u)*np.cos(v), .020*np.sin(u)*np.cos(v), -.010*np.cos(u)*np.sin(v))
        wall = (.001*np.cos(.1*y)*np.sin(.1*x), .01*np.sin(.1*x), 0.)
        for mixed, (bed, hu, hv) in enumerate((circulation, wall)):
            with self.subTest(mixed=mixed):
                self.check_history(bed, hu, hv, mixed)

    def check_history(self, bed, hu, hv, mixed):
        with CpuSurface(bed_elevation=bed, depth=1.-bed, manning_n=.045, dx=1., dy=1.,
                        hu=hu, hv=hv, maximum_dt=.375, implicit_gravity=True, local_switching=False,
                        linearize=True, threads=4) as plan:
            self.assertTrue(plan.settings["surface_record_replay"])
            other = plan.checkpoint()
            root = plan.checkpoint()
            record = plan.run(2.625 if mixed else 3., record_clock=True)
            clock = record["schedule"]
            count = len(clock)
            if mixed:
                self.assertGreater(record["pressure_steps"], 0)
                self.assertLess(record["pressure_steps"], count)
                self.assertGreater(record["rejected_cfl_trials"], 0)
            else:
                self.assertEqual(record["pressure_steps"], 8)
                self.assertEqual(count, 8)
            capacity = plan.settings["surface_tape_steps"]
            if mixed:
                # The full clock exceeds capacity. Only a complete matching
                # prefix may use the retained states, even across rejection.
                self.assertGreater(count, capacity)
                plan.begin_reverse()
                work = plan.reverse_steps(root, clock)
                self.assertEqual(work["replayed"], count*(count+1)//2)
                clock = clock[:capacity]
                count = len(clock)
            self.assertLessEqual(count, capacity)
            full = count*(count+1)//2
            obs = [(2, [("depth", [8], [1.])]), (count, [("volume_x", [12], [-.1])])]
            fields = ("depth", "hu", "manning", "bed")
            for index, saved in enumerate((root, other)):
                plan.begin_reverse()
                work = plan.reverse_steps(saved, clock, observations=obs)
                self.assertEqual(work["replayed"], count if index == 0 else full)
                grad = np.concatenate([plan.gradient(k) for k in fields])
                if index == 0:
                    self.assertGreater(np.linalg.norm(grad), 0.)
                    expected = grad
                else:
                    np.testing.assert_array_equal(grad, expected)
            plan.restore(root)
            fixed = plan.checkpoint()
            for part in (clock[:3], clock[3:]):
                plan.replay_steps(part, retain=True)
                plan.gauges([("depth", [7])])
            plan.begin_reverse()
            work = plan.reverse_steps(fixed, clock, observations=obs)
            self.assertEqual(work["replayed"], count)
            np.testing.assert_array_equal(np.concatenate([plan.gradient(k) for k in fields]), expected)
            different = clock.copy()
            different[-1, 1] *= .9
            plan.begin_reverse()
            work = plan.reverse_steps(fixed, different, observations=obs)
            self.assertEqual(work["replayed"], full)

    def test_grouped_endpoints_on_one_scratch_slot(self):
        rng = np.random.default_rng(3401)
        y, x = np.indices((9, 29))
        ids = np.array([0, 4, 92, 161, 254])
        stops = (1, 13, 35, 72, 96)
        observations = []
        for stop in stops:
            rows = [(name, ids, rng.normal(size=ids.size)) for name in ("depth", "hu", "volume_y", "flux_x")]
            observations.append((stop, rows))
        with CpuSurface(dx=2., dy=2., bed_elevation=.0001*(x+y), manning_n=.025,
                        depth=.25+.0005*np.sin(.2*x), hu=.004, maximum_dt=1./32.,
                        execution_mode="dense", threads=1, linearize=True) as plan:
            root = plan.checkpoint()
            clock = plan.run(3., record_clock=True)["schedule"]
            self.assertEqual(len(clock), 96)
            plan.begin_reverse()
            report = plan.reverse_steps(root, clock, observations=observations, checkpoints=1)
            self.assertEqual(report["replayed"], 889)
            self.assertEqual(report["block_size"], 1)
            self.assertGreater(plan.settings["surface_reverse_seeds"], 0)
            fields = ("depth", "hu", "bed", "manning", "rain", "infil")
            joined = {name: plan.gradient(name) for name in fields}
            self.assertGreater(np.linalg.norm(joined["depth"]), .1)
            plan.begin_reverse()
            for i in range(len(stops)-1, -1, -1):
                stop, rows = observations[i]
                plan.seed_reverse(rows)
                first = stops[i-1] if i else 0
                plan.reverse_steps(root, clock[:stop], first=first, checkpoints=0)
            for name in fields:
                np.testing.assert_array_equal(joined[name], plan.gradient(name))

    def test_shared_transfer_limits(self):
        # Two donors, two receivers and no overland connections. Both
        # aggregate limits bind, with a capacity-limited third conduit.
        links = np.array([
            [0, 4, 1, 60, .2, .1, .02, 1, .02, .2, .2, 0, 0, 0, 0, 100],
            [0, 6, 1, 50, .2, .2, .03, 1, .02, .2, .2, 0, 0, 0, 0, 100],
            [2, 4, 1, 45, .2, .3, .04, 1, .02, .2, .2, 0, 0, 0, 0, .8],
        ], dtype="<f8")
        options = dict(bed_elevation=np.zeros((1, 7)), dx=1., dy=1.,
                       depth=np.array([[.7, 0, .56, 0, .22, 0, .18]]),
                       active_mask=np.array([[1, 0, 1, 0, 1, 0, 1]]), maximum_dt=.015,
                       _network=(np.array([3, 0, 0], dtype="<u4"), links,
                                 np.zeros((3, 7), dtype="<f8")), linearize=True)
        rows = [("depth", [0, 2, 4, 6]), ("structure_volume", [0, 1, 2]),
                ("structure_discharge", [0, 1, 2])]
        rng = np.random.default_rng(606)
        with CpuSurface(**options) as plan:
            self.assertTrue(plan.settings["surface_opening_actions"])
            root = plan.checkpoint()
            clock = plan.run(.015, record_clock=True)["schedule"]
            end = plan.gauges(rows)
            np.testing.assert_allclose(end[:4].sum(), 1.66, atol=1.e-15, rtol=0.)
            self.assertLess(end[4], .24)
            self.assertLess(end[6], .8*.015)
            saved = plan.checkpoint()
            plan.restore(root)
            values = dict(zip(plan.structure_controls, links[:, [3,4,5,6,11,8,7,9,10,13,12,15]].T, strict=True))
            vector = {key: rng.normal(size=3)*.01 for key in values}
            plan.set_direction(vector)
            plan.replay_steps(clock, tangent=True)
            tangent = plan.gauges(rows, tangent=True)
            plan.begin_reverse()
            seeds = [(key, ids, rng.normal(size=len(ids))) for key, ids in rows]
            plan.seed_reverse(seeds)
            weights = np.concatenate([s for _, _, s in seeds])
            plan.reverse_steps(root, clock)
            adjoint = sum(plan.gradient(key) @ vector[key] for key in vector)
            np.testing.assert_allclose(adjoint, tangent @ weights, rtol=1.e-11, atol=1.e-13)
            samples = []
            for eps in (-1.e-5, 1.e-5):
                plan.restore(root)
                plan.set_structure_controls({k: values[k]+eps*vector[k] for k in values})
                plan.replay_steps(clock)
                samples.append(plan.gauges(rows))
            np.testing.assert_allclose(tangent, (samples[1]-samples[0])/2.e-5, atol=1.e-9)
            plan.restore(saved)
            np.testing.assert_array_equal(plan.gauges(rows), end)

    def test_fixed_clock_actions(self):
        y, x = np.indices((9, 23))
        rng = np.random.default_rng(357)
        options = dict(bed_elevation=.003*(x+y), dx=1.5, dy=1.5, depth=.3+.001*rng.normal(size=x.shape),
                       hu=.02+.01*rng.normal(size=x.shape), hv=.003*rng.normal(size=x.shape), fp32_power=False,
                       manning_n=.03, maximum_dt=.07, rainfall=([0., .3, 1.], [0., .001, .0001]),
                       exponential_infiltration=(.0002, .003, .00001), linearize=True)
        vector = dict(depth=rng.normal(size=x.size)*.01, manning=rng.normal(size=x.size)*.003,
                      rain_rates=np.array([0., .0002, 0.]), f0=rng.normal(size=x.size)*1.e-5)
        ids = np.array([4, 19, 42, 107])
        rows = [("depth", ids), ("hu", ids), ("volume_y", ids), ("soil", ids)]
        weights = rng.normal(size=(len(rows), len(ids)))
        with CpuSurface(**options, threads=4) as plan:
            root = plan.checkpoint()
            schedule = plan.run(.7, record_clock=True)["schedule"]
            plan.restore(root)
            self.assertTrue(plan.settings["surface_direction_ranges"])
            self.assertTrue(plan.settings["surface_bed_control"])
            plan.set_direction(dict(bed=np.ones(x.shape)))
            plan.set_direction(vector)
            plan.replay_steps(schedule, tangent=True)
            tangent = plan.gauges(rows, tangent=True)
            plan.begin_reverse()
            plan.seed_reverse([(key, index, seed) for (key, index), seed in zip(rows, weights, strict=True)])
            report = plan.reverse_steps(root, schedule, checkpoints=2)
            self.assertGreater(report["replayed"], len(schedule))
            projected = sum(np.dot(plan.gradient(k), value) for k, value in vector.items())
            np.testing.assert_allclose(tangent @ weights.ravel(), projected, rtol=1.e-10, atol=1.e-12)
            self.assertGreater(np.linalg.norm(tangent), 1.e-5)
            plan.restore(root)
            plan.replay_steps(schedule)
            endpoint = plan.get_conservative_state()
            plan.restore(root)
            plan.set_bed(bed_elevation=options["bed_elevation"]+.0005*y)
            plan.set_manning(manning_n=.035)
            plan.set_exponential_infiltration(f0=.0001, fd=.002, conductivity=.00002)
            modified = plan.checkpoint()
            saved_bytes = plan.metrics()["checkpoint_bytes"]
            duplicate = plan.checkpoint()
            extra = plan.metrics()["checkpoint_bytes"] - saved_bytes
            self.assertGreater(extra, 0)
            self.assertGreater(saved_bytes, 2*extra)
            duplicate.release()
            self.assertEqual(plan.metrics()["checkpoint_bytes"], saved_bytes)
            plan.replay_steps(schedule)
            other = plan.get_conservative_state()
            self.assertGreater(np.max(abs(endpoint-other)),1.e-6)
            for snapshot, value in ((root, endpoint),(modified, other)):
                plan.restore(snapshot)
                plan.replay_steps(schedule)
                np.testing.assert_array_equal(plan.get_conservative_state(), value)

    def test_hazard_endpoints(self):
        with CpuSurface(**storm(), execution_mode="compact") as plan:
            plan.track_hazard()
            initial = plan.checkpoint()
            speed = np.zeros(plan.shape)
            unit = np.zeros(plan.shape)
            for _ in range(6):
                plan.step(.1)
                q = plan.get_conservative_state()
                discharge = np.hypot(q[..., 1], q[..., 2])
                np.maximum(unit, discharge, out=unit)
                velocity = np.divide(discharge, q[..., 0], out=np.zeros_like(speed), where=q[..., 0]>0.)
                np.maximum(speed, velocity, out=speed)
            peaks = plan.get_hazard()
            np.testing.assert_allclose(peaks["maximum_speed"], speed, rtol=1.e-14)
            np.testing.assert_allclose(peaks["maximum_unit_discharge"], unit, rtol=1.e-14)
            self.assertGreater(speed.max(), 0.)
            plan.restore(initial)
            np.testing.assert_array_equal(plan.get_hazard()["maximum_speed"], 0.)

    def test_lake_and_dry_reactivation(self):
        y, x = np.indices((34, 192))
        z = .001*x + .002*y
        with CpuSurface(bed_elevation=z, dx=1., dy=1., depth=.5-z, threads=4) as plan:
            plan.run(.5)
            q = plan.get_conservative_state()
            np.testing.assert_allclose(q[..., 0], .5-z, atol=1.e-14, rtol=0.)
            np.testing.assert_allclose(q[..., 1:], 0., atol=1.e-14)
        with CpuSurface(bed_elevation=z, dx=1., dy=1., execution_mode="compact") as plan:
            plan.run(.5)
            self.assertEqual(plan.metrics()["cells"], 0)
            plan.set_source_rates(rain=np.where(x==127, .001, 0.), infiltration=0.)
            plan.run(.5)
            self.assertGreater(plan.get_water_depth().sum(), 0.)
            plan.set_source_rates(rain=0., infiltration=.2)
            plan.run(4.)
            np.testing.assert_array_equal(plan.get_water_depth(), 0.)
            np.testing.assert_array_equal(plan.get_face_discharge()["qx"], 0.)


if __name__ == "__main__":
    unittest.main()
