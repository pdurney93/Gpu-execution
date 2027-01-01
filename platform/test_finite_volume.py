# SPDX-License-Identifier: AGPL-3.0-only
"""End-to-end session checks. Set FINITE_VOLUME_BIN to a release executable."""
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from finite_volume import Session, write_input


def calibration(source=4.0):
    """One harmonic edge of weight two and an elastic second step."""
    data = bytearray(struct.pack('<8s3I2B', b'DWVK0009', 2, 1, 1, 1, 2))
    data.extend(struct.pack('<12d', 10, 10, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0))
    data.extend(struct.pack('<I10d', 2, .25, .25, .25, 1, .5, 11, 2, 0, 8, 1))
    data.extend(struct.pack('<I', 2))
    for q, rate, fixed in ((source, 0, 10), (0, 2, 8)):
        data.extend(struct.pack('<2I8d', int(rate > 0), 0, q, abs(q), rate, 0, 0, 0, 0, fixed))
    return data


class InputTest(unittest.TestCase):
    def test_calibration_bytes(self):
        import numpy as np
        state = np.array([[[1, 2]]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'series'
            write_input(path, state=state, initial=[10, 10],
                        faces=(2.*(state == 1), state*0, state*0),
                        periods=[dict(source=[4], prescribed=[10]),
                                 dict(source=[0], prescribed=[8], storage=[2], transient=True)],
                        calibration=(([.25], [.25], [.25]), [1], [([.5], [11], [2]), ([0], [8], [1])]))
            self.assertEqual(path.read_bytes(), calibration())




@unittest.skipUnless(os.environ.get('FINITE_VOLUME_BIN'), 'requires FP64 Vulkan worker')
class ClientTest(unittest.TestCase):
    def test_resident_transport(self):
        import numpy as np
        from python.gpu_execution.transport import Transport

        # Single cell of volume two with prescribed concentration 3 at the
        # inlet. dt=1 advances by half a residence time at each stage.
        with Transport(volume=[2], extraction=[0], injection=[0], loading=[0],
                       widths=[1]*3, centres=[0]*3, discharge=[1, 1, 0, 0, 0, 0],
                       inflow=[3, 0, 0, 0, 0, 0], offset=[0]*6, cell_faces=range(6),
                       neighbours=[-1]*6, left=[-1, 0]*3, right=[0, -1]*3,
                       axis=[0, 0, 1, 1, 2, 2], indptr=[0]*7,
                       indices=[], coefficients=[]) as plan:
            plan.reset([1])
            report = plan.trial(1., 'upwind')
            self.assertAlmostEqual(report['mass_after'], 3.5)
            self.assertAlmostEqual(report['boundary_in'], 3)
            self.assertAlmostEqual(report['boundary_out'], 1.5)
            np.testing.assert_equal(plan.field(), [1])
            value = 1.
            for _ in range(4):
                plan.trial(1., 'muscl')
                plan.accept()
                value = 3 + (value - 3) * .625
                np.testing.assert_allclose(plan.sample([0]), [value])
            np.testing.assert_allclose(plan.field(), [value])

    def test_transient_inventory_checkpoint(self):
        import numpy as np
        from python.gpu_execution.transport import Transport

        with Transport(volume=[2], extraction=[0], injection=[3], loading=[0],
                       widths=[1]*3, centres=[0]*3, discharge=[0]*6, inflow=[0]*6,
                       offset=[0]*6, cell_faces=range(6), neighbours=[-1]*6,
                       left=[-1, 0]*3, right=[0, -1]*3, axis=[0, 0, 1, 1, 2, 2],
                       indptr=[0]*7, indices=[], coefficients=[], transient=True) as plan:
            plan.reset([1], mass=[2])
            saved = plan.checkpoint()
            plan.stage(([2], [0]*6, []), ([3], [0]*6, []))
            report = plan.trial(1., "upwind")
            self.assertAlmostEqual(report["minimum_mass"], 5.)
            np.testing.assert_equal(plan.inventory(), [2])
            plan.accept()
            np.testing.assert_allclose(plan.field(), [5./3.])
            updated = plan.checkpoint()
            with self.assertRaisesRegex(RuntimeError, "wet/dry"):
                plan.stage(([3], [0]*6, []), ([0], [0]*6, []))
            plan.restore(saved)
            np.testing.assert_equal(plan.inventory(), [2])
            plan.restore(updated)
            np.testing.assert_equal(plan.inventory(), [5])

    def test_implicit_inventory_and_retained_mass(self):
        from python.gpu_execution.transport import Transport

        with Transport(volume=[1], extraction=[1], injection=[0], loading=[0],
                       widths=[1]*3, centres=[0]*3, discharge=[0]*6, inflow=[0]*6,
                       offset=[0]*6, cell_faces=range(6), neighbours=[-1]*6,
                       left=[-1, 0]*3, right=[0, -1]*3, axis=[0, 0, 1, 1, 2, 2],
                       indptr=[0]*7, indices=[], coefficients=[], transient=True, restart=8) as plan:
            plan.reset([2], mass=[6])
            plan.endpoint([3], [0]*6, [], fixed=True)
            for expected in (1.5, 1.125):
                report = plan.trial(1., "upwind", implicit=True)
                self.assertEqual(report["linear_iterations"], 1)
                self.assertAlmostEqual(report["extraction"], expected)
                plan.accept()
                self.assertAlmostEqual(plan.field()[0], expected)
            plan.forcing([0], [0], [.125], [0]*6, [0]*6)
            plan.endpoint([0], [0]*6, [])
            report = plan.trial(1., "upwind", implicit=True)
            self.assertAlmostEqual(report["dry_mass_after"], 3.5)
            self.assertEqual(report["linear_iterations"], 0)
            plan.accept()
            self.assertAlmostEqual(plan.inventory()[0], 3.5)
            self.assertEqual(plan.field()[0], 0.)

    def test_proportional_transport_stencil_and_rollback(self):
        import numpy as np
        from python.gpu_execution.transport import Transport

        # Two wet cells, dispersion across the shared face and a prescribed
        # dispersive concentration on the left boundary.
        offset = np.array([.25] + [0.]*10)
        data = np.array([-.25, .1, -.1])
        with Transport(volume=[1, 1], extraction=[0, 0], injection=[0, 0], loading=[0, 0],
                       widths=[1]*6, centres=[0]*6, discharge=[0]*11, inflow=[0]*11,
                       offset=offset, cell_faces=[0, 1, 3, 4, 5, 6, 1, 2, 7, 8, 9, 10],
                       neighbours=[-1, 1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1],
                       left=[-1, 0, 1]+[-1, 0]*2+[-1, 1]*2,
                       right=[0, 1, -1]+[0, -1]*2+[1, -1]*2, axis=[0]*3+[1, 1, 2, 2]*2,
                       indptr=[0, 1]+[3]*10, indices=[0, 0, 1], coefficients=data,
                       transient=True, restart=2) as plan:
            plan.reset([.3, .1], mass=[.3, .1])
            saved = plan.checkpoint()
            for implicit in (False, True):
                results = []
                for compact in (False, True):
                    plan.restore(saved)
                    with self.assertRaisesRegex(RuntimeError, "bind the reference"):
                        plan.proportional([1.1]*2, 1., 1.1)
                    for start, end in ((1., 1.1), (1.1, .9)):
                        if compact:
                            reference = (offset, data) if start == 1. else None
                            plan.proportional([end]*2, start, end, reference=reference)
                        else:
                            plan.stage(([start]*2, start*offset, start*data),
                                       ([end]*2, end*offset, end*data))
                        report = plan.trial(.25, "upwind", implicit=implicit)
                        plan.accept()
                    results.append(np.r_[plan.inventory(), plan.field(), report["boundary_in"]])
                np.testing.assert_allclose(results[1], results[0], rtol=1.e-12, atol=1.e-13)
                self.assertEqual(plan.last_upload_bytes, 32)
                with self.assertRaisesRegex(RuntimeError, "invalid proportional"):
                    plan.proportional([0., .9], .9, 1.)

    def test_signed_heat_and_storage_checkpoint(self):
        from python.gpu_execution.transport import Heat

        with Heat(active=[1], solid=[2.], dry=[1.], slope=[1.], widths=[1]*3, volumes=[1],
                  porosity=[.5], areas=[1]*6, cell_faces=range(6), neighbours=[-1]*6,
                  left=[-1, 0]*3, right=[0, -1]*3, axis=[0, 0, 1, 1, 2, 2],
                  indptr=range(7), indices=[0]*6, restart=1) as plan:
            plan.reset([-3.])
            saved = plan.checkpoint()
            controls = dict(capacity=4., inverse_dt=.5, water_atol=1.e-12, water_rtol=1.e-10,
                            incoming=[0]*6, prescribed=[float("nan")]*6, flux=[0]*6,
                            start=.5, theta=.5, injection=0., extraction=0., injected_temperature=0.,
                            power=4., end=.5, maximum_iterations=10)
            for uniform in (True, False):
                rates, iterations, residual = plan.trial(flow=[0]*(3 if uniform else 6),
                                                         uniform=uniform, **controls)
                self.assertEqual(iterations, 1)
                self.assertAlmostEqual(residual, 0.)
                self.assertAlmostEqual(rates[0], 4.)
                self.assertAlmostEqual(plan.field()[0], -3.)
                plan.accept()
                self.assertAlmostEqual(plan.field()[0], -1.)
                plan.restore(saved)

    def test_thermal_limited_face_power(self):
        from python.gpu_execution.transport import Heat

        # A linear temperature ramp has face temperatures 1, 1, 2.5, 3.
        # Conductive power is -1 on both interior faces.
        left = [-1, 0, 1, 2] + [-1, 0, -1, 1, -1, 2]*2
        right = [0, 1, 2, -1] + [0, -1, 1, -1, 2, -1]*2
        faces = [[i, i+1, 4+i*2, 5+i*2, 10+i*2, 11+i*2] for i in range(3)]
        for scheme in ("tvd", "mf6_tvd"):
            with self.subTest(scheme=scheme), Heat(
                active=[1]*3, solid=[.5]*3, dry=[1.]*3, slope=[0.]*3, widths=[1]*9,
                volumes=[1]*3, porosity=[.5]*3, areas=[1]*16, cell_faces=faces,
                neighbours=[[-1, 1]+[-1]*4, [0, 2]+[-1]*4, [1, -1]+[-1]*4],
                left=left, right=right, axis=[0]*4+[1]*6+[2]*6, indptr=[0, 1, 3, 5, *range(6, 19)],
                indices=[0, 0, 1, 1, 2, 2]+[0, 0, 1, 1, 2, 2]*2, restart=3, advection=scheme,
            ) as plan:
                plan.reset([0.]*3)
                rates, _, _ = plan.trial(
                    capacity=1., inverse_dt=1., water_atol=1.e-12, water_rtol=1.e-10,
                    flow=[1.]*4+[0.]*12, incoming=[1.]*16, prescribed=[float("nan")]*16, flux=[0.]*16,
                    start=[.5]*3, theta=[.5]*3, injection=[0.]*3, extraction=[0.]*3,
                    injected_temperature=[0.]*3, power=[0., 3.5, 4.5], end=[.5]*3, maximum_iterations=15)
                self.assertGreater(plan.nonlinear_iterations, 0)
                self.assertAlmostEqual(rates[0], 6.)
                plan.accept()
                for i, temperature in enumerate(plan.field()):
                    self.assertAlmostEqual(temperature, i+1.)

    def test_damped_single_row(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "damped"
            state = np.array([[[2, 1, 2]]])
            write_input(path, state=state, initial=[[[200., 0., 300.]]],
                        faces=(np.array([[[1., 1., 0.]]]), state*0, state*0),
                        periods=[dict(source=[20.], prescribed=[200., 300.])])
            with Session(os.environ["FINITE_VOLUME_BIN"], path, 3) as plan:
                report, = plan.run()
                self.assertAlmostEqual(plan.field(0)[0], 260.)
                self.assertTrue(all(step["iterations"] == 1 for step in report["linear"]))
                self.assertLess(report["linear"][0]["alpha"], 1.)
                self.assertEqual(report["linear"][-1]["alpha"], 1.)

    def test_single_sweeps(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"series"
            state = np.array([[[1, 2]]])
            steady = dict(source=[4], prescribed=[10])
            write_input(path, state=state, initial=[10, 10],
                        faces=(2.*(state == 1), state*0, state*0),
                        periods=[steady, dict(source=[0], prescribed=[8], storage=[2], transient=True), steady])
            with Session(os.environ["FINITE_VOLUME_BIN"], path, 4, linearize=True) as plan:
                self.assertEqual(len(plan.run()), 3)
                tangent, reports = plan.solve_linearized([[2], [0], [4]])
                np.testing.assert_allclose(tangent[:, 0], [1., .5, 2.])
                self.assertEqual([r["direction"] for r in reports], ["jvp"]*3)
                adjoint, reports = plan.solve_linearized([[0], [4], [6]], transpose=True)
                np.testing.assert_allclose(adjoint[:, 0], [1., 1., 3.])
                self.assertEqual([r["step"] for r in reports], [2, 1, 0])
                self.assertEqual(plan.trajectory()["heads"].tolist(), [[12.], [10.], [12.]])

    def test_single_steady_linearization_rebind(self):
        import numpy as np

        state = np.array([[[1, 2]]])
        fields = dict(state=state, initial=[10., 10.], faces=(2.*(state == 1), state*0, state*0),
                      periods=[dict(source=[4.], prescribed=[10.])])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4, linearize=True) as plan:
            for source in (4., 8.):
                fields["periods"][0]["source"] = [source]
                plan.rebind(fields)
                plan.run()
                self.assertAlmostEqual(plan.field(0)[0], 10. + source/2)
                for transpose in (False, True):
                    derivative, _ = plan.solve_linearized([[1.]], transpose=transpose)
                    self.assertAlmostEqual(derivative[0, 0], .5)

    def test_conductivity_rebind_keeps_grounding_and_old_jacobian(self):
        import numpy as np

        state = np.array([[[2, 1, 1]]])
        face = np.array([[[2., 4., 0.]]])
        source = np.array([0., 4.])
        fields = dict(state=state, initial=[10., 10., 10.], faces=(face, state*0, state*0),
                      periods=[dict(source=source, prescribed=[10.])])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4, linearize=True) as plan:
            plan.run()
            old = plan.checkpoint_linearized()
            face *= 2.
            plan.rebind(fields)
            self.assertEqual(plan.last_input_bytes, 3 * state.size * 8)
            plan.run()
            np.testing.assert_allclose(plan.field(0), [11., 11.5])
            for transpose in (False, True):
                saved, _ = plan.solve_linearized([[0., 4.]], transpose=transpose, checkpoint=old)
                live, _ = plan.solve_linearized([[0., 4.]], transpose=transpose)
                np.testing.assert_allclose(saved, [[2., 3.]])
                np.testing.assert_allclose(live, [[1., 1.5]])
            old.close()
            face.flat[0] = 0.
            with self.assertRaisesRegex(RuntimeError, "ungrounded"):
                plan.rebind(fields)
            face.flat[0] = np.nan
            with self.assertRaisesRegex(RuntimeError, "invalid"):
                plan.rebind(fields)
            np.testing.assert_allclose(plan.field(0), [11., 11.5])
            face.flat[0] = 4.
            source[1] = 8.
            plan.rebind(fields)
            self.assertGreater(plan.last_input_bytes, 3 * state.size * 8)
            plan.run()
            np.testing.assert_allclose(plan.field(0), [12., 13.])

    def test_forward_period_grid_rebind(self):
        import numpy as np

        state = np.array([[[2, 1]], [[2, 1]]])
        horizontal = np.array([[[2., 0.]], [[4., 0.]]])
        vertical = np.array([[[0., 1.]], [[0., 0.]]])
        step = dict(source=[.25, -.5], prescribed=[9., 8.], transient=True,
                    storage=[.5, 1.], yield_rates=[1., 0.])
        fields = dict(state=state, initial=[9., 9., 8., 8.], faces=(horizontal, state*0, vertical),
                      mobility=([6., 0., 6., 0.], [5., -6., 5., -6.]), periods=[step])
        binary = os.environ["FINITE_VOLUME_BIN"]
        with Session(binary, fields, 4, lines=True) as plan:
            plan.run()
            fields["initial"] = [8., 8., 9., 9.]
            step["source"] = [.5, -.25]
            plan.rebind(fields)
            self.assertTrue(plan.last_period_rebind)
            self.assertLess(plan.last_input_bytes, plan.last_expanded_bytes)
            plan.run()
            accepted = np.array(plan.field(0))
            with Session(binary, fields, 4, lines=True) as reference:
                reference.run()
                np.testing.assert_array_equal(accepted, reference.field(0))
            step["storage"][0] = -1.
            with self.assertRaises(RuntimeError):
                plan.rebind(fields)
            np.testing.assert_array_equal(accepted, plan.field(0))
            step["storage"][0] = .5
            horizontal *= .75
            plan.rebind(fields)
            self.assertFalse(plan.last_period_rebind)
            plan.run()
            with Session(binary, fields, 4, lines=True) as reference:
                reference.run()
                np.testing.assert_array_equal(plan.field(0), reference.field(0))

    def test_transient_line_conductivity_rebind(self):
        import numpy as np

        state = np.array([[[2, 1]], [[2, 1]]])
        horizontal = np.array([[[2., 0.]], [[4., 0.]]])
        vertical = np.array([[[0., 1.]], [[0., 0.]]])
        start = dict(source=[.25, -.5], prescribed=[9., 8.])
        end = dict(start, transient=True, storage=[.5, 1.], yield_rates=[1., 0.])
        fields = dict(state=state, initial=[9., 9., 8., 8.], faces=(horizontal, state*0, vertical),
                      mobility=([6., 0., 6., 0.], [5., -6., 5., -6.]), periods=[start, end])
        binary = os.environ["FINITE_VOLUME_BIN"]
        with Session(binary, fields, 4, linearize=True, lines=True) as plan:
            plan.run()
            horizontal *= .75
            vertical *= 1.5
            plan.rebind(fields)
            self.assertEqual(plan.last_input_bytes, 3 * state.size * 8)
            plan.run()
            with Session(binary, fields, 4, linearize=True, lines=True) as reference:
                reference.run()
                np.testing.assert_allclose(plan.trajectory()["heads"], reference.trajectory()["heads"])
                for transpose in (False, True):
                    rhs = [[.2, .1], [.05, .3]]
                    result, _ = plan.solve_linearized(rhs, transpose=transpose)
                    expected, _ = reference.solve_linearized(rhs, transpose=transpose)
                    np.testing.assert_allclose(result, expected)

    def test_directed_perched_group_and_wet_inflow(self):
        import numpy as np

        # Free cells precede prescribed cells in the mobility arrays.
        # A northern donor remains wet at the lower zero-flow endpoint.
        state = np.array([2, 1, 1, 0, 1]).reshape(1, 5, 1)
        north = np.array([1., 1., 0., 0., 0.]).reshape(state.shape)
        for fixed in (1., 3.):
            step = dict(source=[0., 0., .25], prescribed=[fixed],
                        exchanges=[(2, 1., 4., 0., 0.)])
            fields = dict(state=state, initial=np.full(5, 4.),
                          faces=(state*0, north, state*0),
                          mobility=([2., 2., 0., 0.], [2., 2., 4., 4.]),
                          drain=(.08, 1., 50.), periods=[step])
            for paired in (False, True):
                with self.subTest(fixed=fixed, paired=paired), Session(
                        os.environ["FINITE_VOLUME_BIN"], fields, 8, head_pair=paired) as plan:
                    report, = plan.run()
                    self.assertTrue(report["physical_accepted"])
                    self.assertEqual(report["failed_local_rows"], 0)
                    want = max(2., fixed)
                    np.testing.assert_allclose(plan.field(0), [want, want, 4.25], atol=1.e-8, rtol=0.)

    def test_directed_singletons_and_prescribed_components_share_tiles(self):
        import numpy as np

        # More than a workgroup of each kind. Each pair of free cells
        # touches CHD. Each isolated wet row relies on its own drain.
        count = 257
        state = np.tile([2, 1, 1, 0, 1, 0], count).reshape(1, 1, -1)
        east = np.tile([1., 1., 0., 0., 0., 0.], count).reshape(state.shape)
        drain = [(3*j+2, 1., 4., 0., 0.) for j in range(count)]
        step = dict(source=np.tile([0., 0., .25], count), prescribed=np.full(count, 3.),
                    exchanges=drain)
        bottom = np.r_[np.tile([2., 2., 0.], count), np.zeros(count)]
        fields = dict(state=state, initial=np.full(state.size, 4.),
                      faces=(east, state*0, state*0), mobility=(bottom, np.full(4*count, 5.)),
                      drain=(.08, 1., 50.), periods=[step])
        controls = (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
        binary = os.environ["FINITE_VOLUME_BIN"]
        with Session(binary, fields, 8, routed_flow=controls, allow_head_retry=True) as plan:
            report, = plan.run()
            self.assertTrue(report["physical_accepted"])
            self.assertEqual(report["failed_local_rows"], 0)
            np.testing.assert_allclose(plan.field(0), np.tile([3., 3., 4.25], count), atol=6.e-5, rtol=0.)
        # Removing just the last isolated restraint must still fail.
        step["exchanges"] = drain[:-1]
        with self.assertRaises(RuntimeError):
            with Session(binary, fields, 8, routed_flow=controls) as plan:
                plan.run()

    def test_directed_plane_inverse_and_checkpoint(self):
        import numpy as np

        state = np.ones((1, 1, 4), dtype=np.uint8)
        ones = np.ones(4)
        base = np.array([.75, 0., 0., 0.])
        step = dict(source=base, transfer=[0., 0., 0., 1.], ambient=5.*ones,
                    prescribed=[], exchanges=[(0, 1., 5., 0., 0.)])
        fields = dict(state=state, initial=5.*ones, faces=(np.array([[[1., 2., 1., 0.]]]), state*0, state*0),
                      mobility=(0.*ones, 10.*ones), drain=(.08, 1., 50.), periods=[step])
        x = np.array([[.3, -.5, .8, .4]])
        y = np.array([[-.2, .55, .142, .037]])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8, linearize=True, head_pair=True) as plan:
            plan.run()
            self.assertTrue(plan.settings["directed"])
            self.assertFalse(plan.settings["face_rebind"])
            saved = plan.checkpoint_linearized()
            try:
                tangent, _ = plan.solve_linearized(x)
                adjoint, _ = plan.solve_linearized(y, transpose=True)
                self.assertAlmostEqual(np.vdot(tangent, y), np.vdot(x, adjoint), places=9)
                values = []
                for delta in (1.e-4, -1.e-4):
                    plan.rebind(dict(fields, periods=[dict(step, source=base + delta*x[0])]))
                    plan.run()
                    values.append(np.array(plan.field(0)))
                np.testing.assert_allclose(tangent[0], (values[0]-values[1])/2.e-4, atol=1.e-7)
                low = np.array(plan.low_field())
                restored, _ = plan.solve_linearized(x, checkpoint=saved)
                np.testing.assert_allclose(restored, tangent, atol=1.e-10)
                np.testing.assert_array_equal(plan.field(0), values[1])
                np.testing.assert_array_equal(plan.low_field(), low)
            finally:
                saved.close()

    def test_exact_directed_drain_switch_rejects_linearization(self):
        import numpy as np

        # The second cell is restrained but sits at its own drain switch.
        state = np.ones((1, 1, 2), dtype=np.uint8)
        step = dict(source=[.75, 0.], transfer=[1., 1.], ambient=[5., 5.], prescribed=[],
                    exchanges=[(0, 1., 5., 0., 0.), (1, 1., 5., 0., 0.)])
        fields = dict(state=state, initial=[5., 5.], faces=(state*0,)*3,
                      mobility=([0., 0.], [10., 10.]), drain=(.08, 1., 50.), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8, linearize=True) as plan:
            plan.run()
            self.assertEqual(plan.field(0)[1], 5.)
            with self.assertRaises(RuntimeError):
                plan.solve_linearized([[0., 1.]])

    def test_device_linearization_checkpoint(self):
        import numpy as np

        state = np.array([[[1, 2]]])
        fields = dict(state=state, initial=[10.,10.], faces=(2.*(state == 1), state*0, state*0),
                      periods=[dict(source=[4], prescribed=[10]),
                               dict(source=[0], prescribed=[8], storage=[2], transient=True)])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4, linearize=True) as plan:
            plan.run()
            old = plan.checkpoint_linearized()
            self.assertFalse(plan.closed)
            self.assertGreater(old.memory_bytes, 0)
            fields["periods"][1]["storage"] = [6.]
            plan.rebind(fields)
            plan.run()
            heads = plan.trajectory()["heads"].copy()
            for transpose, rhs, expected, changed in (
                    (False, [[2], [0]], [1., .5], [1., .75]),
                    (True, [[0], [4]], [1., 1.], [1.5, .5])):
                saved, _ = plan.solve_linearized(rhs, transpose=transpose, checkpoint=old)
                current, _ = plan.solve_linearized(rhs, transpose=transpose)
                np.testing.assert_allclose(saved[:, 0], expected)
                np.testing.assert_allclose(current[:, 0], changed)
                np.testing.assert_array_equal(plan.trajectory()["heads"], heads)
            slot = old.slot
            old.close()
            newer = plan.checkpoint_linearized()
            self.assertEqual(newer.slot, slot)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                plan.solve_linearized(rhs, checkpoint=old)
            newer.close()
        self.assertTrue(plan.closed)

    def test_previous_field_distinct_from_initial_guess(self):
        import numpy as np

        state = np.ones((1, 1, 3), dtype=np.uint8)
        step = dict(transient=True, source=[2.]*3, storage=[1.]*3, prescribed=[])
        first = dict(step, previous=[5., 7., 9.])
        fields = dict(state=state, initial=[30.]*3, faces=(np.array([[[1., 1., 0.]]]), state*0, state*0),
                      periods=[first, step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 3) as plan:
            plan.run()
            np.testing.assert_allclose(plan.trajectory()["heads"], [[8., 9., 10.], [10.5, 11., 11.5]])
            initial = plan.take_transfers()
            self.assertGreater(initial["bulk_upload_bytes"], 0)
            self.assertEqual(initial["bulk_download_bytes"], 6 * 8)
            self.assertGreater(initial["bulk_upload_seconds"], 0.)
            self.assertGreater(initial["bulk_download_seconds"], 0.)
            self.assertFalse(any(plan.take_transfers().values()))
            first["previous"] = [8.]*3
            plan.rebind(fields)
            plan.run()
            rebound = plan.take_transfers()
            self.assertGreater(rebound["bulk_upload_bytes"], 0)
            self.assertEqual(rebound["bulk_download_bytes"], 0)
            np.testing.assert_allclose(plan.trajectory()["heads"], [[10.]*3, [12.]*3])
            step["previous"] = [7.]*3
            with self.assertRaisesRegex(ValueError, "first step"):
                plan.rebind(fields)

    def test_stream_uses_checked_wet_horizontal_grounding(self):
        import numpy as np

        state = np.ones((1, 1, 4), dtype=np.uint8)
        zeros = 0.*state
        step = dict(source=[0.]*4, transfer=[1., 0., 0., 0.], ambient=[8.]*4, prescribed=[],
                    channels=[(0, 1, 7., 1., 0., 1., 1., 0., 0., 0.)])
        fields = dict(state=state, initial=[8.]*4, faces=(np.array([[[1., 1., 1., 0.]]]), zeros, zeros),
                      mobility=([0.]*4, [10.]*4), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            self.assertTrue(plan.settings["require_open_faces"])
            plan.run()
            np.testing.assert_allclose(plan.field(0), [8.]*4)
            # Every row still has a conductive neighbour, but the dry
            # middle face isolates the right pair from the restraint.
            plan.rebind(dict(fields, initial=[8., -1., -1., 8.]))
            with self.assertRaisesRegex(RuntimeError, "solver guard"):
                plan.run()
            with self.assertRaisesRegex(RuntimeError, "no complete solve"):
                plan.trajectory()
            plan.rebind(fields)
            plan.run()
            np.testing.assert_allclose(plan.field(0), [8.]*4)

    def test_resident_chain_linearization(self):
        import numpy as np

        state = np.ones((1, 1, 3), dtype=np.uint8)
        zeros = 0.*state
        step = dict(source=[0.]*3, transfer=[2.]*3, ambient=[8.]*3, prescribed=[],
                    channels=[(i, int(i == 0), 7., 1., 0., 1., 1., 0., 0., 0.) for i in (0, 1, 2)])
        fields = dict(state=state, initial=[8.]*3, faces=(np.array([[[1., 1., 0.]]]), zeros, zeros),
                      mobility=([0.]*3, [-1.]*3), periods=[step])
        forcing = np.array([[1., 2., -1.]])
        matrix = np.array([[3.4, -1., 0.], [-1.08, 4.5, -1.], [-.032, -1.05, 3.6]])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8, linearize=True) as plan:
            plan.run()
            plan.bind_channel_partials([[[.4, -.3, .4, .7], [.5, -.2, .5, .8], [.6, -.1, .6, .9]]])
            for transpose in (False, True):
                actual, _ = plan.solve_linearized(forcing, transpose=transpose)
                expected = np.linalg.solve(matrix.T if transpose else matrix, forcing[0])
                np.testing.assert_allclose(actual[0], expected, rtol=1.e-10, atol=1.e-12)
            plan.run()
            with self.assertRaisesRegex(RuntimeError, "bind channel"):
                plan.solve_linearized(forcing)

    def test_tabulated_section_rating_and_changing_geometry(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        # A three-unit flat bed between two vertical walls. At depth one
        # the conveying slice has area three and wetted perimeter five.
        flow = 3.*(3./5.)**(2./3.)
        section = [(0., 2., 1.), (0., 0., 1.), (3., 0., 1.), (3., 2., 1.)]
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[],
                    channels=[(0, 1, 7., 1., 0., 1., flow, 0., 1.e-10, 100)])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]),
                      periods=[dict(step, channel_sections=[section]), step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4) as plan:
            plan.run()
            self.assertAlmostEqual(plan.channel_state(0)[1], 1., places=9)
            self.assertAlmostEqual(plan.channel_state(1)[1], flow**.6, places=9)
            section[-1] = (1., 2., 1.)
            with self.assertRaisesRegex(RuntimeError, "station"):
                plan.rebind(fields)

    def test_kinematic_channel_transpose(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        period = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], transient=True,
                      channels=[(0, 1, 7., 1., 0., 1., 1., 0., 1.e-9, 100)],
                      channel_storage=[(1., 1., .1, .8, 1., 1.)])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]),
                      periods=[period]*3)
        # Exchange is .5 h + .4 previous_out and outflow is .3 h + .8 previous_out.
        matrix = np.array([[2.5, 0., 0.], [.12, 2.5, 0.], [.096, .12, 2.5]])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 2, linearize=True) as plan:
            plan.run()
            plan.bind_channel_partials([[[.5, 0., .3, 0., 0., .4, 0., .8, 1.]]]*3)
            for transpose, rhs in ((False, [1., 2., -1.]), (True, [0., 0., -1.]), (False, [0., 1., 0.])):
                actual, _ = plan.solve_linearized(np.asarray(rhs)[:, None], transpose=transpose)
                expected = np.linalg.solve(matrix.T if transpose else matrix, rhs)
                np.testing.assert_allclose(actual[:, 0], expected, atol=1.e-12, rtol=1.e-10)

    def test_parallel_kinematic_tiles(self):
        """Check partial tiles, a tile seam, independent channels and a confluence."""
        import numpy as np
        from unittest.mock import patch

        state = np.ones((1, 1, 1), dtype=np.uint8)
        count = 325
        starts = (0, 256, 321)
        for split in (False, True):
            periods = []
            for dt, inflow in ((0., 2.), (.1, 2.), (10., 2.1)):
                reaches = [(0, int(i in starts), 7., 1., .00001, 10000.,
                            inflow if i in starts else 0., 0., 1.e-9, 100)
                           for i in range(count)]
                step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[],
                            transient=dt > 0., channels=reaches,
                            channel_evaporation=[(0., 100)]*count,
                            channel_storage=[(1., 1., dt, 1., 2., 2.)]*count)
                if split:
                    # Cross a tile boundary with a nonlocal scheduled dependency.
                    reaches[256] = (0, 0, *reaches[256][2:])
                    step['connections'] = [
                        (i-1, i, 1.) for i in range(1, count)
                        if i not in (250, 251, 252, 321)
                    ] + [(249, 250, .4), (249, 251, .6), (250, 252, 1.), (251, 252, 1.)]
                periods.append(step)
            fields = dict(state=state, initial=[8.], faces=(state*0,)*3,
                          mobility=([0.], [-1.]), periods=periods)
            with patch.dict(os.environ, DW_VK_SERIAL_WAVE='1'):
                with Session(os.environ['FINITE_VOLUME_BIN'], fields, 8) as plan:
                    self.assertFalse(plan.settings['parallel_wave'])
                    plan.run()
                    expected = plan.trajectory()
            with Session(os.environ['FINITE_VOLUME_BIN'], fields, 8) as plan:
                self.assertTrue(plan.settings['parallel_wave'])
                for _ in range(2):
                    plan.run()
                    actual = plan.trajectory()
                    for name in ('heads', 'channels', 'channel_storage'):
                        np.testing.assert_array_equal(actual[name], expected[name])

    def test_kinematic_storage_replay(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        periods = []
        for dt, inflow in ((0., 1.), (.1, 1.), (10., 2.)):
            step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], transient=dt > 0.,
                        channels=[(0, 1, 7., 1., 0., 1., inflow, 0., 1.e-9, 100)],
                        channel_storage=[(1., 1., dt, .8, 1., 1.)])
            periods.append(step)
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]), periods=periods)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            for _ in range(2):
                plan.run()
                output = plan.trajectory()
                saved = output["channel_storage"][:, 0]
                self.assertTrue(0. < saved[1, 2] < 1. < saved[2, 2])
                release = (1.-2.**.6)/10.
                np.testing.assert_allclose(saved[:, 1], [0., 0., release], atol=1.e-12)
                np.testing.assert_allclose(output["channels"][:, 0, 3], [1., 1., 2.+release])
                np.testing.assert_allclose(plan.channel_storage(2), saved[2])
                np.testing.assert_allclose(plan.channel_state(1), output["channels"][1, 0])

    def test_active_channel_evaporation(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[],
                    channels=[(0, 1, 7., 1., 0., 1., 1., 0., 1.e-12, 100)])
        wet = dict(step, channel_evaporation=[(.1, 100)])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]),
                      periods=[step, wet])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            plan.run()
            self.assertAlmostEqual(plan.channel_state(0)[3], 1.)
            self.assertAlmostEqual(plan.channel_state(1)[3], .9)
            self.assertAlmostEqual(plan.channel_state(1)[1], .95**.6)
            wet["channel_evaporation"] = [(.1, 1)]
            plan.rebind(fields)
            with self.assertRaises(RuntimeError):
                plan.run()

    def test_split_network_one_groundwater_cell(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        reaches = [(0, int(i == 0), 7., 1., 1., .5, 10. if i == 0 else 0., 0., 0., 0.) for i in range(4)]
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], channels=reaches,
                    connections=[(0, 1, .4), (0, 2, .6), (1, 3, 1.), (2, 3, 1.)])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            plan.run()
            self.assertAlmostEqual(plan.field(0)[0], 46./6.)
            streams = np.asarray(plan.channel_state(0)).reshape(4, 5)
            np.testing.assert_allclose(streams[1:3, 0], streams[0, 3]*np.array([.4, .6]))
            self.assertAlmostEqual(streams[3, 3], 10.+4./6.)
            step["connections"][0] = (0, 1, .3)
            with self.assertRaisesRegex(RuntimeError, "fractions"):
                plan.rebind(fields)
            self.assertAlmostEqual(plan.field(0)[0], 46./6.)

    def test_routed_priority_and_scheduled_split(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        channels = [(0, int(i == 0), 7., 1., 0., .5, 10. if i == 0 else 0., 0., 0., 0.) for i in range(7)]
        # Priority is independent of the downstream ordering. Ordinary splits
        # consume the remainder, including when the threshold is unmet.
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], channels=channels,
                    connections=[(0, 2, 1), (0, 3, 2), (0, 6, 3), (0, 4, 4), (0, 1, 0), (0, 5, 0)])
        steps = [dict(step, allocations=[8., .25, 4., 1., .25, .75]),
                 dict(step, allocations=[11., .2, 9., 2., .5, .5])]
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]), periods=steps)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            plan.run()
            for i, expected in enumerate(([.25, 2., 2., 1., .75, 4.], [3., 0., 2., 2., 3., 0.])):
                streams = np.asarray(plan.channel_state(i)).reshape(-1, 5)
                np.testing.assert_allclose(streams[1:, 0], expected)
            steps[0]["allocations"][1] = 1.2
            with self.assertRaisesRegex(RuntimeError, "allocation"):
                plan.rebind(fields)

    def test_lake_shared_stage_and_rebind(self):
        import numpy as np

        state = np.ones((1, 1, 2), dtype=np.uint8)
        # Two isolated aquifers coupled only through a lake. The exact
        # balances are 2*(ambient-h)=h-stage and dV=2*dStage.
        records = np.array([
            [2, 4, 1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1.e-10, 30, 1, 4, 6, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
            [20, 40, 2, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=float)
        step = dict(source=[0., 0.], transfer=[2., 2.], ambient=[4., 8.], prescribed=[],
                    transient=True, lake_count=1, lake_records=records)
        later = records.copy()
        later[1, 1] = 3.
        fields = dict(state=state, initial=[2., 7.], faces=(state*0,)*3, mobility=([0., 0.], [-1., -1.]),
                      periods=[step, dict(step, lake_records=later)])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            for ambient in (4., 10.):
                step["ambient"][0] = ambient
                if ambient != 4.:
                    plan.rebind(fields)
                reports = plan.run()
                previous = 1.
                for i, dt in enumerate((1., 3.)):
                    stage = (previous + dt*(ambient+8.)/3.)/(1.+dt*2./3.)
                    head = (np.array(step["ambient"])*2.+stage)/3.
                    np.testing.assert_allclose(plan.field(i), head, rtol=1.e-10)
                    values = np.asarray(plan.lake_state(i)).reshape(-1, 5)
                    np.testing.assert_allclose(values[0, :3], [stage, 2*stage, 2*(previous-stage)/dt])
                    np.testing.assert_allclose(values[2:4, 2], head-stage, atol=1.e-10)
                    self.assertLess(abs(values[1, 2]), 1.e-10)
                    balance = 2 * (np.asarray(step["ambient"]) - np.asarray(plan.field(i))) - values[2:4, 2]
                    peak = reports[i]["max_cell_residual"]
                    self.assertAlmostEqual(peak, np.max(abs(balance)), delta=2.e-15)
                    self.assertLessEqual(peak, np.sqrt(2.) * reports[i]["physical_rms"])
                    np.testing.assert_array_equal(values[4:], 0.)
                    previous = stage
            installed = plan.field(1)
            later[2, 0] = 1.
            with self.assertRaisesRegex(RuntimeError, "contact mapping"):
                plan.rebind(fields)
            # Both steps now agree with each other, but the binding must
            # still reject their common change to the installed row lists.
            records[2, 0] = 1.
            with self.assertRaisesRegex(RuntimeError, "contact mapping"):
                plan.rebind(fields)
            np.testing.assert_array_equal(plan.field(1), installed)
            records[2, 0] = later[2, 0] = 0.
            plan.rebind(fields)
            plan.run()
            np.testing.assert_array_equal(plan.field(1), installed)

    def test_lake_internal_constant_balance(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        # A specified release of two is wholly internal. Storage is
        # unchanged, so the prescribed stages have opposite reactions.
        lake = np.array([
            [4, 5, -1, 5, 0, 0, 0, 0, 0, 0],
            [5, 1, 0, 1.e-9, 10, 0, 6, 6, 0, 6],
            [5, 6, -1, 4, 0, 0, 0, 0, 0, 0],
            [4, 1, 0, 1.e-9, 10, 0, 6, 6, 1, 0],
            [0, 0, 0, 1, 0, 1, 7, 0, 0, 0],
            [0, 0, 0, 1, 0, 1, 0, 7, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, -2, 0, 0, 0, 0, 0],
        ], dtype=float)
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], lake_count=2, lake_records=lake)
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3,
                      mobility=([0.], [-1.]), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            plan.run()
            result = np.asarray(plan.lake_state(0)).reshape(-1, 5)
            np.testing.assert_array_equal(result[[1, 3], 1], [2., -2.])
            np.testing.assert_array_equal(result[[1, 3], 4], 0.)
            lake[2, 2] = 0.
            plan.rebind(fields)
            plan.run()
            result = np.asarray(plan.lake_state(0)).reshape(-1, 5)
            np.testing.assert_array_equal(result[[1, 3], 1], 0.)
            self.assertEqual(result[2, 1], 4.)
            self.assertEqual(result[7, 0], 0.)
            lake[3, 8] = 0.
            with self.assertRaisesRegex(RuntimeError, "dependency"):
                plan.rebind(fields)

    def test_uzf_infiltration_and_invalid_history(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        records = np.zeros((14, 10))
        records[1] = [1, 5, 2, 1, 1.e-6, 1.e-9, 1, 0, 0, 0]
        records[2] = [0, 1, len(records), 1, 10, 12, 0, .25, .2, 0]
        records[3] = [.1, .3, 4., 1., .02, 0., 0., 0., 0., 0.]
        records[4, :5] = [0, 1, 5, .2, 12]
        records[7, :3] = [7., .2, .0625]
        step = dict(source=[0.], transfer=[2.], ambient=[5.], prescribed=[], lake_count=0,
                    soil_start=1, soil_count=1, lake_records=records)
        fields = dict(state=state, initial=[5.], faces=(state*0,)*3,
                      mobility=([0.], [-1.]), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            report = plan.run()[0]
            self.assertEqual(report["max_cell_residual"], report["physical_rms"])
            self.assertEqual(report["dry_zero_rows"], 0)
            # Infiltration of .02 over area 10 balances 2 * (head - 5).
            self.assertEqual(report["storage_accumulation"], 0.)
            self.assertEqual(report["ghb_inflow"], 0.)
            self.assertAlmostEqual(report["ghb_outflow"], .2)
            np.testing.assert_allclose(plan.field(0), [5.1], rtol=1.e-10)
            records[4, 1] = 6
            with self.assertRaisesRegex(RuntimeError, "wave history"):
                plan.rebind(fields)

    def test_uzf_peak_across_workgroups(self):
        """One finite imbalance below the local gate in the last workgroup."""
        import numpy as np

        n = 513
        state = np.ones((1, 1, n), dtype=np.uint8)
        records = np.zeros((14, 10))
        records[1] = [1, 5, 2, 1, 1.e-6, 1.e-9, 1, 0, 0, 0]
        records[2] = [0, 1, len(records), 1, 10, 12, 0, .25, .2, 0]
        records[3] = [.1, .3, 4., 1., 0., 0., 0., 0., 0., 0.]
        records[4, :5] = [0, 1, 5, .2, 12]
        records[7, :3] = [7., .2, .0625]
        source = np.zeros(n)
        source[-1] = 5.e-13
        step = dict(source=source, transfer=np.ones(n), ambient=np.full(n, 5.),
                    prescribed=[], lake_count=0, soil_start=1, soil_count=1,
                    lake_records=records)
        fields = dict(state=state, initial=np.full(n, 5.), faces=(state*0,)*3,
                      mobility=(np.zeros(n), -np.ones(n)), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            report = plan.run()[0]
            self.assertEqual(report["newton"], 0)
            self.assertEqual(report["max_cell_residual"], source[-1])
            self.assertEqual(report["failed_local_rows"], 0)

    def test_device_wave_export(self):
        """Mixed prefix lengths span more than 256 workgroups and one partial tile."""
        import numpy as np

        def fields(side):
            n = side**2
            state = np.ones((1, side, side), dtype=np.uint8)
            records = np.zeros((2+4*n, 10))
            records[1] = [n, 16, 2, 1, 1.e-6, 1.e-9, 0, 0, 0, 0]
            rows = records[2:].reshape(n, 40)
            rows[:, 0] = np.arange(n)
            rows[:, 1] = np.arange(1, n+1)
            rows[:, 2:10] = [len(records), 1, 10, 12, 0, .25, .2, 0]
            rows[:, 10:15] = [.1, .3, 4., 1., .02]
            rows[1::2, 14] = .08
            rows[:, 21:25] = [1, 5, .2, 12]
            seed = np.zeros((n, 3, 4))
            seed[:, 1, :3] = [7., .2, .0625]
            step = dict(source=np.zeros(n), transfer=np.full(n, 2.), ambient=np.full(n, 5.),
                        prescribed=[], lake_count=0, transient=True, soil_start=1,
                        soil_count=n, lake_records=records, live_waves=seed.reshape(-1, 4))
            return dict(state=state, initial=np.full(n, 5.), faces=(state*0,)*3,
                        mobility=(np.zeros(n), -np.ones(n)), periods=[step])

        with Session(os.environ["FINITE_VOLUME_BIN"], fields(2), 8) as plan:
            self.assertFalse(plan.settings["device_wave_export"])
            plan.run()
            small = plan.trajectory()
            counts = small["channels"][0, 5::4, 2].astype(int)
            self.assertNotEqual(counts[0], counts[1])
            pair = small["soil_waves"][:counts[:2].sum()+4]
        # Uniform lengths with one changing water table exercise the
        # alternative output and its uncompressed device-side seed.
        from unittest.mock import patch
        uniform = fields(71)
        first = uniform["periods"][0]
        planes = first["lake_records"][2:].reshape(-1, 40)
        planes[:, 14] = .02
        uniform["initial"][0] = 5.25
        first["ambient"][0] = 5.25
        with Session(os.environ["FINITE_VOLUME_BIN"], uniform, 8) as session:
            session.run()
            with patch.dict(os.environ, DW_VK_WAVE_REPLY="raw"):
                raw = session.trajectory()
            if sys.platform == "linux" and os.path.isdir("/proc/self/fd"):
                with patch.dict(os.environ, DW_VK_TRAJECTORY="mapped", DW_VK_WAVE_REPLY="columns"):
                    with Session(os.environ["FINITE_VOLUME_BIN"], uniform, 8) as mapped:
                        mapped.run()
                        kept = mapped.trajectory()
                        self.assertGreater(mapped.last_mapped_bytes, 0)
                        counters = mapped.take_transfers()
                        self.assertEqual(counters["worker_mapped_bytes"], mapped.last_mapped_bytes)
                        self.assertEqual(counters["worker_trajectory_bytes"], mapped.last_mapped_bytes)
                        mapped.run()
                        second = mapped.trajectory()
                        self.assertEqual(mapped.last_mapped_bytes, 0)
                        for key in raw:
                            self.assertEqual(kept[key].tobytes(), raw[key].tobytes())
                            self.assertEqual(second[key].tobytes(), raw[key].tobytes())
                        del kept
                        mapped.run()
                        latest = mapped.trajectory()
                        self.assertGreater(mapped.last_mapped_bytes, 0)
                    self.assertEqual(latest["heads"].tobytes(), raw["heads"].tobytes())
            with patch.dict(os.environ, DW_VK_FRAME="columns"):
                with Session(os.environ["FINITE_VOLUME_BIN"], uniform, 8) as compressed:
                    self.assertLess(compressed.last_input_bytes, compressed.last_expanded_bytes)
                    compressed.run()
                    for key, values in compressed.trajectory().items():
                        self.assertEqual(values.tobytes(), raw[key].tobytes())
            with patch.dict(os.environ, DW_VK_WAVE_REPLY="columns"):
                compact = session.trajectory()
                self.assertLess(session.last_wave_reply_bytes, compact["soil_waves"].nbytes)
                for key in raw:
                    self.assertEqual(raw[key].tobytes(), compact[key].tobytes())
                planes[:, 21] = compact["channels"][0, 5::4, 2]
                deferred = session.trajectory(defer_wave_seed=True)["soil_waves"]
                self.assertEqual(deferred.array().tobytes(), raw["soil_waves"].tobytes())
                for j in range(4):
                    buffer = np.empty((len(planes), deferred.width // 4 + 1))
                    deferred.fill_component(j, buffer[:, :-1])
                    self.assertEqual(buffer[:, :-1].tobytes(), raw["soil_waves"][:, j].tobytes())
                first["live_waves"] = deferred
                session.rebind(uniform)
                self.assertEqual(session.last_device_seed_bytes, compact["soil_waves"].nbytes)
                session.run()
                retained = session.trajectory()
                # An earlier snapshot still uploads its own original bytes.
                session.rebind(uniform)
                self.assertEqual(session.last_device_seed_bytes, 0)
                session.run()
                for key, values in session.trajectory().items():
                    self.assertEqual(values.tobytes(), retained[key].tobytes())
            with Session(os.environ["FINITE_VOLUME_BIN"], uniform, 8) as fresh:
                fresh.run()
                for key, values in fresh.trajectory().items():
                    self.assertEqual(values.tobytes(), retained[key].tobytes())

        model = fields(257)
        n = model["state"].size
        with Session(os.environ["FINITE_VOLUME_BIN"], model, 8) as plan:
            self.assertTrue(plan.settings["device_wave_export"])
            expected = np.concatenate((np.tile(pair, (n//2, 1)), pair[:counts[0]+2]))
            for i in range(2):
                if i:
                    plan.rebind(model)
                plan.run()
                for _ in range(2):
                    actual = plan.trajectory()
                    np.testing.assert_array_equal(actual["soil_waves"], expected)

            step = model["periods"][0]
            rows = step["lake_records"][2:].reshape(n, 40)
            rows[:, 21] = actual["channels"][0, 5::4, 2]
            step["live_waves"] = actual["soil_waves"]
            # A rejected candidate must leave both the old export and the
            # next command usable, without publishing a partial binding.
            rows[0, 21] = 0
            with self.assertRaisesRegex(RuntimeError, "invalid UZF"):
                plan.rebind(model)
            rows[0, 21] = counts[0]
            plan.take_transfers()
            # Compare device traffic against the uncompressed payload.
            with patch.dict(os.environ, DW_VK_FRAME="raw"):
                plan.rebind(model)
            self.assertEqual(plan.last_device_seed_bytes, expected.nbytes)
            transmitted = plan.last_input_bytes
            rebound_bytes = plan.take_transfers()["bulk_upload_bytes"]
            self.assertLess(rebound_bytes, transmitted)
            plan.run()
            continued = plan.trajectory()
            plan.run()
            repeated = plan.trajectory()
            for name, values in continued.items():
                np.testing.assert_array_equal(repeated[name], values)
            # Rebind from the earlier snapshot. A newer trajectory is now
            # resident and must not replace the client's requested state.
            with patch.dict(os.environ, DW_VK_FRAME="raw"):
                plan.rebind(model)
            self.assertEqual(plan.last_device_seed_bytes, 0)
            self.assertEqual(plan.last_input_bytes, transmitted + expected.nbytes)
            plan.run()
            uploaded = plan.trajectory()
            for name, values in continued.items():
                np.testing.assert_array_equal(uploaded[name], values)
            # A new vertical datum must replace the resident geometry
            # even when the initial heads and connectivity are unchanged.
            model["mobility"][0][:] = 0.5
            with patch.dict(os.environ, DW_VK_FRAME="columns"):
                plan.rebind(model)
            self.assertLess(plan.last_input_bytes, transmitted)
            plan.run()
            updated = plan.trajectory()
            with Session(os.environ["FINITE_VOLUME_BIN"], model, 8) as fresh:
                fresh.run()
                for name, values in fresh.trajectory().items():
                    np.testing.assert_array_equal(updated[name], values)

    def test_uzf_legacy_and_compact_uptake(self):
        import numpy as np

        # The old layout returned a redundant ET backup for each step.
        # Both layouts must give the same active waves and budget after
        # changing infiltration and root demand on a resident schedule.
        state = np.ones((1, 1, 1), dtype=np.uint8)
        results = []
        for stride in (38, 19):
            records = np.zeros((6+stride, 10))
            records[1] = [1, 16, 2, 1, 1.e-6, 1.e-9, 0, 0, 0, 1]
            records[2] = [0, 1, len(records), 1, 10, 12, 0, .25, .2, 1]
            records[3] = [.1, .3, 4., 1., .02, .003, 4., .11, 0., 0.]
            records[4, :5] = [0, 1, 5, .2, 12]
            records[7, :3] = [7., .2, .0625]
            step = dict(source=[0.], transfer=[2.], ambient=[5.], prescribed=[], lake_count=0,
                        transient=True, soil_start=1, soil_count=1, lake_records=records)
            later = records.copy()
            later[3, 4:6] = [.04, .001]
            later[1, 3] = 3.
            fields = dict(state=state, initial=[5.], faces=(state*0,)*3,
                          mobility=([0.], [-1.]), periods=[step, dict(step, lake_records=later)])
            with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
                plan.run()
                for i in range(2):
                    output = np.asarray(plan.channel_state(i)).reshape(-1, 5)
                    balance = output[2:6].ravel()
                    self.assertGreater(balance[11], 0.)
                    waves = output[7:7+int(balance[17]), :4]
                    results.append((plan.field(i), balance.copy(), waves.copy()))
        for old, compact in zip(results[:2], results[2:]):
            for x, y in zip(old, compact):
                np.testing.assert_array_equal(x, y)

        # The resident schedule carries only forcing and diagnostic rows
        # per period. Supply the wave seed once at the initial boundary.
        seed = records[6:, :4].copy().reshape(1, 19, 4)
        for period in fields["periods"]:
            table = period["lake_records"][:6].copy()
            table[2, 2] = 6
            period["lake_records"] = table
        step["soil_waves"] = seed
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            for replay in range(3):
                if replay == 2:
                    plan.rebind(fields)
                plan.run()
                bulk = plan.trajectory()
                for i, (head, balance, waves) in enumerate(results[2:]):
                    np.testing.assert_array_equal(head, bulk["heads"][i])
                    np.testing.assert_array_equal(balance, bulk["channels"][i, 2:6].ravel())
                np.testing.assert_array_equal(waves, bulk["soil_waves"][0, 1:len(waves)+1])
            step["soil_waves"] = seed[:, :-1]
            with self.assertRaisesRegex(RuntimeError, "stride|capacity|layout"):
                plan.rebind(fields)
            np.testing.assert_array_equal(plan.trajectory()["heads"], bulk["heads"])

        # DWVK000M keeps the same resident capacity but sends and reads
        # only the live prefix. Invalid rebinds preserve the accepted state.
        del step["soil_waves"]
        step["live_waves"] = seed[0, :3]
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            self.assertTrue(plan.settings["compact_waves"])
            plan.run()
            compact = plan.trajectory()
            for key in ("heads", "channels"):
                np.testing.assert_array_equal(compact[key], bulk[key])
            n = int(compact["channels"][-1, 5, 2])
            self.assertEqual(compact["soil_waves"].shape, (n + 2, 4))
            self.assertIsNot(compact["soil_waves"].base, compact["heads"].base)
            self.assertFalse(compact["soil_waves"].flags.writeable)
            self.assertEqual(compact["soil_waves"].base.nbytes, (n + 2)*32)
            np.testing.assert_array_equal(compact["soil_waves"], bulk["soil_waves"][0, :n+2])
            step["live_waves"] = seed[0, :4]
            with self.assertRaisesRegex(RuntimeError, "seed length"):
                plan.rebind(fields)
            np.testing.assert_array_equal(plan.trajectory()["heads"], compact["heads"])
            step["live_waves"] = compact["soil_waves"]
            step["lake_records"][4, 1] = n
            plan.rebind(fields)
            plan.run()
            self.assertTrue(np.isfinite(plan.trajectory()["soil_waves"]).all())

    @unittest.skipUnless(os.path.isdir("/proc/self/fd") and (hasattr(os, "memfd_create") or os.path.isdir("/dev/shm")), "Requires Linux memory files")
    def test_resident_frame_bit_identity_and_resize(self):
        import numpy as np
        from python.gpu_execution.finite_volume import _ResidentFrame

        frame = _ResidentFrame()
        self.addCleanup(frame.stream.close)
        plane = np.arange(2000, dtype="<f8")
        part = memoryview(plane).cast("B")
        header = b"DWVK000M"
        full = len(header) + len(part)
        self.assertEqual(frame.replace([header, part]), (full, full))
        self.assertEqual(frame.replace([header, part]), (len(header), full))
        plane[0] = -0.
        self.assertEqual(frame.replace([header, part]), (full, full))
        for block in (part[:5000], part, part[8:]):
            frame.replace([header, block])
            frame.stream.seek(0)
            self.assertEqual(frame.stream.read(), header + bytes(block))

    def test_shared_river_head_tolerance(self):
        """Small free-row fluxes can drive a large common displacement."""
        import numpy as np

        state = np.ones((1, 1, 2), dtype=np.uint8)
        faces = (np.array([[[100., 0.]]]), state*0, state*0)
        step = dict(source=[1.e-5, 0.], prescribed=[], exchanges=[[1, .01, 5., 3., 1.]])
        fields = dict(state=state, initial=[5., 5.], faces=faces, periods=[step])
        controls = (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4, routed_flow=controls) as plan:
            self.assertTrue(plan.settings["shared_restraint"])
            report, = plan.run()
            self.assertGreater(report["newton"], 0)
            self.assertTrue(report["physical_accepted"])
            np.testing.assert_allclose(plan.field(0), [5.0010001, 5.001], atol=1.e-9, rtol=0.)
            step["exchanges"][0][1] = .002
            plan.rebind(fields)
            plan.run()
            np.testing.assert_allclose(plan.field(0), [5.0050001, 5.005], atol=1.e-9, rtol=0.)

    def test_river_only_grounding_and_singular_rebind(self):
        import numpy as np

        state = np.ones((1, 1, 2), dtype=np.uint8)
        step = dict(source=[1., 0.], prescribed=[], exchanges=[[1, 2., 5., 3., 1.]])
        fields = dict(state=state, initial=[5., 5.],
                      faces=(np.array([[[1., 0.]]]), state*0, state*0), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4) as plan:
            plan.run()
            original = plan.field(0)
            np.testing.assert_allclose(original, [6.5, 5.5])
            # At four units of extraction all heads below the bed
            # balance the river. More extraction has no solution.
            for rate in (-4., -5.):
                step["source"] = [rate, 0.]
                with self.assertRaisesRegex(RuntimeError, "ungrounded"):
                    plan.rebind(fields)
                np.testing.assert_array_equal(plan.field(0), original)
            step["source"] = [-3., 0.]
            plan.rebind(fields)
            plan.run()
            np.testing.assert_allclose(plan.field(0), [.5, 3.5])

    def test_lake_exhaustion_rejects_endpoint(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        # An isolated reservoir with positive inflow and no sinks
        # cannot reach steady state, regardless of groundwater closure.
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], lake_count=1,
                    lake_records=[[2, 3, 1, 1, 0, 0, 0, 5, 0, 0],
                                  [1, 1, 0, 1.e-10, 2, 1, 3, 3, 0, 0],
                                  [0, 0, 0, 1, 0, 1, 0, 0, 0, 0]])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3,
                      mobility=([0.], [-1.]), periods=[step])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            with self.assertRaises(RuntimeError):
                plan.run()

    def test_routed_mover_rights(self):
        import numpy as np

        state = np.ones((1, 1, 1), dtype=np.uint8)
        channels = [(0, int(i == 0), 7., 1., 0., .5, 12. if i == 0 else 0., 0., 0., 0.) for i in range(8)]
        # A prior diversion leaves ten. Both factors use that same base.
        step = dict(source=[0.], transfer=[2.], ambient=[8.], prescribed=[], channels=channels,
                    connections=[(0, 2, 4), (0, 3, 6), (0, 6, 6), (0, 4, 7),
                                 (0, 1, 5), (0, 5, 8), (0, 7, 0)])
        steps = [dict(step, allocations=[2., .25, .25, 6., 3., 2., 1.]),
                 dict(step, allocations=[2., .25, .9, 6., 3., 2., 1.])]
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3, mobility=([0.], [-1.]), periods=steps)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8) as plan:
            plan.run()
            for i, expected in enumerate(([2., 2., 2.5, 0., 2., 2.5, 1.], [0., 2., 2.5, 0., 0., 7.5, 0.])):
                streams = np.asarray(plan.channel_state(i)).reshape(-1, 5)
                np.testing.assert_allclose(streams[1:, 0], expected)
                self.assertEqual(streams[1:, 0].sum(), 12.)
            steps[0]["allocations"][2] = 1.2
            with self.assertRaisesRegex(RuntimeError, "allocation"):
                plan.rebind(fields)

    def test_prescribed_stage_forcing(self):
        import numpy as np
        from unittest.mock import patch

        binary = os.environ["FINITE_VOLUME_BIN"]
        state = np.ones((1, 1, 1), dtype=np.uint8)
        step = dict(source=[1.], transfer=[2.], ambient=[8.], prescribed=[],
                    channels=[(0, 1, 1., 1., 0., 0., 1., 0., 0., 0.)])
        fields = dict(state=state, initial=[8.], faces=(state*0,)*3,
                      mobility=([0.], [-1.]), periods=[step])
        for bad in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                Session(binary, fields, 8, prescribed_stage=True, stage_linear_tolerance=bad)
        with self.assertRaises(ValueError):
            Session(binary, fields, 8, stage_linear_tolerance=.0003)
        with patch.dict(os.environ, {"DW_VK_STAGE_LINEAR_TOLERANCE": "0.0003"}):
            with Session(binary, fields, 8, prescribed_stage=True, stage_linear_tolerance=1.e-5) as plan:
                reference = plan.run()[0]["linear"][0]["target"]
            with Session(binary, fields, 8, prescribed_stage=True) as plan:
                self.assertEqual(plan.settings["stage_linear_tolerance"], .0003)
                for _ in range(2):
                    result = plan.run()[0]
                    self.assertAlmostEqual(result["linear"][0]["target"]/reference, 30.)
                    self.assertTrue(result["physical_accepted"])
                    self.assertAlmostEqual(plan.field(0)[0], 8.5)
                    plan.rebind(fields)

        closure = (3.e-5, 3.e-5, .002, .001, .0003)
        with self.assertRaises(ValueError):
            Session(binary, fields, 8, prescribed_stage=True, stage_closure=closure[:-1])
        with Session(binary, fields, 8, prescribed_stage=True, stage_linear_tolerance=.01,
                     stage_closure=closure) as plan:
            self.assertEqual(plan.settings["experimental_stage_closure"], list(closure))
            result = plan.run()[0]
            self.assertAlmostEqual(result["linear"][0]["target"]/reference, 30.)
            self.assertTrue(result["physical_accepted"])
            self.assertAlmostEqual(plan.field(0)[0], 8.5)

    def test_forward_prescribed_restraint(self):
        """Detect fixed stages across the schedule independently of the solver profile."""
        import numpy as np

        binary = os.environ["FINITE_VOLUME_BIN"]
        state = np.ones((1, 1, 2), dtype=np.uint8)
        x = state.copy()
        x[:, :, -1] = 0
        steady = dict(source=[1., 0.], transfer=[2., 0.], ambient=[8., 0.], prescribed=[],
                      channels=[(0, 1, 1., 1., .5, 1., 1., 0., 0., 0.)])
        transient = dict(steady, transient=True, storage=[.05, .05])
        fields = dict(state=state, initial=[8., 8.], faces=(x, state*0, state*0),
                      mobility=([0., 0.], [-1., -1.]), periods=[steady, transient])
        limits = (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
        with Session(binary, fields, 24, routed_flow=limits) as plan:
            self.assertTrue(plan.settings["shared_ghb_restraint"])
            self.assertEqual(plan.settings["routed_flow"], list(limits))
            for row in plan.run():
                self.assertTrue(row["physical_accepted"])
            heads = plan.trajectory()["heads"].copy()
            plan.rebind(fields)
            plan.run()
            np.testing.assert_array_equal(plan.trajectory()["heads"], heads)
            # A later routed reach changes the recorded component bound.
            transient["channels"] = [(0, 1, 1., 1., .5, 1., 1., 0., 1.e-8, 100.)]
            with self.assertRaisesRegex(RuntimeError, "layout"):
                plan.rebind(fields)
        with Session(binary, fields, 24, routed_flow=limits) as plan:
            self.assertFalse(plan.settings["shared_ghb_restraint"])
            self.assertTrue(all(row["physical_accepted"] for row in plan.run()))
        with self.assertRaisesRegex(RuntimeError, "fixed stages"):
            Session(binary, fields, 24, prescribed_stage=True)

    def test_forward_controls_without_streams(self):
        """Read the true forcing from both steady and transient Arnoldi steps."""
        import numpy as np

        state = np.ones((1, 1, 12), dtype=np.uint8)
        x = state.copy()
        x[:, :, -1] = 0
        ones = np.ones(state.size)
        steady = dict(source=ones, transfer=ones, ambient=8.*ones, prescribed=[])
        transient = dict(steady, source=3.*ones, transient=True, storage=ones)
        fields = dict(state=state, initial=8.*ones, faces=(x, state*0, state*0),
                      periods=[steady, transient])
        controls = (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8, routed_flow=controls) as plan:
            for row, forcing in zip(plan.run(), controls[4:6], strict=True):
                first = row["linear"][0]
                self.assertAlmostEqual(first["target"] / first["residuals"][0], forcing)
                self.assertTrue(row["physical_accepted"])

    def test_directed_forward_controls(self):
        import numpy as np

        state = np.array([2, 1, 1, 0, 1]).reshape(1, 5, 1)
        north = np.array([1., 1., 0., 0., 0.]).reshape(state.shape)
        step = dict(source=[0., 0., .25], prescribed=[3.], exchanges=[(2, 1., 4., 0., 0.)])
        fields = dict(state=state, initial=np.full(5, 4.), faces=(state*0, north, state*0),
                      mobility=([2., 2., 0., 0.], [2., 2., 4., 4.]),
                      drain=(.08, 1., 50.), periods=[step])
        controls = (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 8, routed_flow=controls) as plan:
            report, = plan.run()
            self.assertTrue(report["physical_accepted"])
            self.assertEqual(report["failed_local_rows"], 0)
            first = report["linear"][0]
            self.assertAlmostEqual(first["target"] / first["residuals"][0], controls[4])

    def test_routed_forward_controls(self):
        """Bounded FGMRES always verifies its true residual, also on rebind."""
        import numpy as np

        state = np.ones((1, 1, 12), dtype=np.uint8)
        x = np.ones_like(state)
        x[:, :, -1] = 0
        ones = np.ones(state.size)
        step = dict(source=ones, transfer=ones, ambient=8.*ones, prescribed=[],
                    channels=[(0, 1, 7., 1., 0., .5, 10., 0., 0., 0.)])
        fields = dict(state=state, initial=8.*ones, faces=(x, state*0, state*0),
                      mobility=(0.*ones, -ones), periods=[step])
        binary = os.environ["FINITE_VOLUME_BIN"]
        controls = (1.e-8, 1.e-10, 1.e-12, 1.e-12, 1.e-6, 1.e-6, 80, 400)
        with Session(binary, fields, 8, routed_flow=controls) as plan:
            for offset in (0., 1.):
                step["source"] = ones + offset
                plan.rebind(fields)
                report = plan.run()[0]
                self.assertEqual(plan.settings["routed_flow"], list(controls))
                self.assertTrue(report["physical_accepted"])
                np.testing.assert_allclose(plan.field(0), 9. + offset)
                first = report["linear"][0]
                self.assertAlmostEqual(first["target"] / first["residuals"][0], 1.e-6)
        with Session(binary, fields, 8, routed_flow=controls[:-1] + (1,)) as plan:
            with self.assertRaisesRegex(RuntimeError, "Krylov budget 1 exhausted"):
                plan.run()

    def test_routed_compensated_boundary_storage_and_restart(self):
        import numpy as np

        grid = np.ones((2, 1, 6), dtype=np.uint8)
        x = grid.copy()
        x[..., -1] = 0
        z = grid.copy()
        z[-1] = 0
        ones = np.ones(grid.size)
        stage = 340.9093
        weight = 1.e10
        control = (1.e-8, 1.e-10, 1.e-12, 1.e-12, 1.e-6, 1.e-6, 80, 400)
        source = np.linspace(0.5, 1.75, grid.size)
        step = dict(source=source, transfer=weight*ones, ambient=stage*ones, prescribed=[],
                    channels=[(0, 1, 339., 1., 0., .5, 10., 0., 0., 0.)])
        later = dict(step, transient=True, storage=ones*weight, source=2.*ones)
        fields = dict(state=grid, initial=stage*ones, faces=(x, grid*0, z),
                      mobility=(0.*ones, -ones), periods=[step, later])
        binary = os.environ["FINITE_VOLUME_BIN"]
        with Session(binary, fields, 8, routed_flow=control, lines=True, head_pair=True) as plan:
            plan.run()
            both = plan.trajectory()
            flow = ((both["heads"]-stage)+both["low"])*weight
            np.testing.assert_allclose(flow[0], source, atol=2.e-10, rtol=0.)
            np.testing.assert_allclose(flow[1], (source+2.)*0.5, atol=2.e-10, rtol=0.)
            plan.run()
            np.testing.assert_array_equal(plan.trajectory()["low"], both["low"])
        fields.update(initial=both["heads"][0], periods=[later])
        with Session(binary, fields, 8, routed_flow=control, lines=True, head_pair=True) as plan:
            plan.initial_low(both["low"][0])
            plan.run()
            np.testing.assert_array_equal(plan.field(0), both["heads"][1])
            np.testing.assert_allclose(plan.low_field(), both["low"][1], atol=1.e-20, rtol=0.)

    def test_routed_rebind_changes_active_exchange_count(self):
        import numpy as np

        state = np.ones((1, 32, 32), dtype=np.uint8)
        x = np.ones_like(state)
        y = np.ones_like(state)
        x[:, :, -1] = 0
        y[:, -1, :] = 0
        ones = np.ones(state.size)
        step = dict(source=0.*ones, transfer=ones, ambient=8.*ones, prescribed=[],
                    channels=[(0, 1, 1., 1., 0., 0., 1., 0., 0., 0)])
        fields = dict(state=state, initial=8.*ones, faces=(x, y, state*0),
                      mobility=(0.*ones, -ones), periods=[step, step])
        drain = (1, 1., 7., 0., 0.)
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 16) as plan:
            plan.run()
            np.testing.assert_allclose(plan.field(1), 8.)
            for count in (1, 3, 0):
                step["exchanges"] = [drain]*count
                plan.rebind(fields)
                self.assertLess(plan.last_input_bytes, plan.last_expanded_bytes)
                _, accepted = plan.run()
                heads = np.asarray(plan.field(1))
                self.assertAlmostEqual(accepted["ghb_inflow"] - accepted["ghb_outflow"],
                                       float((8.-heads).sum()), places=8)
                self.assertAlmostEqual(float((8.-heads).sum()), count*(heads[1]-7.), places=7)
            # Changed values in an already sent array must reach the next frame.
            step["ambient"][:] = 7.
            plan.rebind(fields)
            plan.run()
            np.testing.assert_allclose(plan.field(1), 7., atol=1.e-8)
            step["exchanges"] = [drain]*33
            with self.assertRaisesRegex(RuntimeError, "exchange count"):
                plan.rebind(fields)
            np.testing.assert_allclose(plan.field(1), 7., atol=1.e-8)

    def test_shared_stresses_recheck_new_frames_and_live_storage(self):
        import numpy as np

        state = np.ones((1, 1, 2), dtype=np.uint8)
        first = dict(source=[0., 0.], prescribed=[], transfer=[2., 2.], ambient=[8., 8.],
                     storage=[0.5, 0.5], transient=True, exchanges=[(1, 1., 12., 0., 0.)])
        second = dict(first, storage=[1., 1.])
        fields = dict(state=state, initial=[8., 8.], faces=(np.array([[[1., 0.]]]), state*0, state*0),
                      periods=[first, second])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4) as plan:
            plan.run()
            np.testing.assert_allclose(plan.field(1), 8.)
            # Identical slots are shared only within the current frame.
            for bad, error in ((dict(transfer=[-1., 2.]), "scheduled row"),
                               (dict(source=[np.nan, 0.]), "scheduled row"),
                               (dict(exchanges=[(1, -1., 12., 0., 0.)]), "negative exchange")):
                with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, error):
                    plan.rebind(dict(fields, periods=[dict(first, **bad), dict(second, **bad)]))
            for change, error in ((dict(storage=[-1., 1.]), "scheduled row"),
                                  (dict(ambient=[8., np.nan]), "shared fields diverged"),
                                  (dict(source=[0., -0.]), "shared fields diverged"),
                                  (dict(exchanges=[(0, 1., 12., 0., 0.)]), "shared fields diverged"),
                                  (dict(exchanges=[(1, -1., 12., 0., 0.)]), "shared fields diverged")):
                with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, error):
                    plan.rebind(dict(fields, periods=[first, dict(second, **change)]))
            np.testing.assert_allclose(plan.field(1), 8.)
            plan.rebind(dict(fields, periods=[dict(first, ambient=[9., 9.]),
                                              dict(second, ambient=[9., 9.], storage=[3., 3.])]))
            plan.run()
            np.testing.assert_allclose(plan.field(0), 8.8)
            np.testing.assert_allclose(plan.field(1), 8.88)

    def test_streamed_plan_and_failed_rebind(self):
        import numpy as np
        state = np.array([[[1, 2]]])
        fields = dict(state=state, initial=[10., 10.], faces=(2.*(state == 1), state*0, state*0),
                      periods=[dict(source=[4], prescribed=[10]),
                               dict(source=[0], prescribed=[8], storage=[2], transient=True)])
        with Session(os.environ["FINITE_VOLUME_BIN"], fields, 4) as plan:
            steady, transient = plan.run()
            self.assertEqual(steady["storage_inflow"], 0.)
            self.assertAlmostEqual(transient["storage_inflow"], 4.)
            self.assertEqual(transient["storage_outflow"], 0.)
            self.assertEqual(plan.trajectory()["heads"].tolist(), [[12.], [10.]])
            with self.assertRaises(RuntimeError):
                plan.rebind(dict(fields, initial=[np.nan, 10.]))
            self.assertEqual(list(plan.field(0)), [12.])
            fields["periods"][0]["source"] = [6.]
            plan.rebind(fields)
            plan.run()
            self.assertEqual(plan.trajectory()["heads"].tolist(), [[13.], [10.5]])

    def test_session(self):
        binary = os.environ['FINITE_VOLUME_BIN']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'two steps'
            path.write_bytes(calibration())
            with Session(binary, path, 4) as plan:
                with self.assertRaises(RuntimeError):
                    plan.field(0)
                for _ in range(2):
                    reports = plan.run()
                    self.assertEqual(len(reports), 6)
                    bulk = plan.trajectory()
                    self.assertEqual(bulk["heads"].tolist(), [[12.], [10.]])
                    self.assertEqual(bulk["pairs"][0].tolist(), [[-.75], [2.5]])
                    self.assertEqual(bulk["log_gradient"].tolist(), [-6.])
                    self.assertEqual(list(plan.field(0)), [12])
                    self.assertEqual(list(plan.field(1)), [10])
                    self.assertEqual(list(plan.log_gradient()), [-6])
                    tangent, source = plan.endpoint_derivatives(0)
                    self.assertEqual(list(tangent), [-.75])
                    self.assertEqual(list(source), [2.5])
                observations = [([2], [10], [1]), ([0], [10], [1])]
                steps = plan.differentiate([0], observations)
                self.assertEqual(len(steps), 4)
                reseeded = plan.trajectory(derivatives_only=True)
                self.assertNotIn("heads", reseeded)
                self.assertEqual(reseeded["log_gradient"].tolist(), [-2.])
                self.assertEqual([r['loss'] for r in steps if r['direction'] == 'vjp'], [0, 2])
                self.assertEqual(list(plan.log_gradient()), [-2])
                self.assertEqual(list(plan.endpoint_derivatives(1)[0]), [.5])
                self.assertEqual(list(plan.field(0)), [12])
                with self.assertRaisesRegex(RuntimeError, 'invalid sensitivity'):
                    plan.differentiate([float('nan')], observations)
                self.assertEqual(list(plan.log_gradient()), [-2])
                with self.assertRaises(ValueError):
                    plan.differentiate([], observations)
                path.write_bytes(b'truncated')
                with self.assertRaises(RuntimeError):
                    plan.rebind(path)
                self.assertEqual(list(plan.field(0)), [12])
                # The new source equals the second prescribed field.
                # Preserve separate slots so that it can change again.
                path.write_bytes(calibration(8))
                plan.rebind(path)
                plan.run()
                self.assertEqual(list(plan.field(1)), [11])
                path.write_bytes(calibration(6))
                plan.rebind(path)
                with self.assertRaises(RuntimeError):
                    plan.log_gradient()
                plan.run()
                self.assertEqual(list(plan.field(0)), [13])
                self.assertEqual(list(plan.field(1)), [10.5])
                updated = plan.log_gradient()
            # Construct with the two fields already sharing one slot.
            path.write_bytes(calibration(8))
            with Session(binary, path, 4) as plan:
                plan.run()
                path.write_bytes(calibration(6))
                with self.assertRaisesRegex(RuntimeError, 'shared fields diverged'):
                    plan.rebind(path)
                self.assertEqual(list(plan.field(1)), [11])
            with Session(binary, path, 4, gradient_only=True) as plan:
                self.assertEqual(len(plan.run()), 4)
                self.assertEqual(updated, plan.log_gradient())
                records = plan.differentiate([0], [([0], [11], [1]), ([0], [10.5], [1])])
                self.assertEqual(len(records), 2)
                self.assertEqual(list(plan.log_gradient()), [-3])
                self.assertEqual(list(plan.field(1)), [10.5])
                with self.assertRaises(RuntimeError):
                    plan.endpoint_derivatives(0)


if __name__ == '__main__':
    unittest.main()
