# SPDX-License-Identifier: AGPL-3.0-only
"""Resident shallow-water checks. Set FINITE_VOLUME_BIN to a release worker."""

import os
import unittest

import numpy as np

from python.gpu_execution.surface import Surface


@unittest.skipUnless(os.environ.get("FINITE_VOLUME_BIN"), "release Vulkan worker required")
class SurfaceTest(unittest.TestCase):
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
            q = plan.get_conservative_state()
            peak = plan.get_max_water_depth()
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
