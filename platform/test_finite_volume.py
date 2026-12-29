# SPDX-License-Identifier: AGPL-3.0-only
"""End-to-end session checks. Set FINITE_VOLUME_BIN to a release executable."""
import os
from pathlib import Path
import struct
import tempfile
import unittest

from finite_volume import Session


def calibration(source=4.0):
    """One harmonic edge of weight two and an elastic second step."""
    data = bytearray(struct.pack('<8s3I2B', b'DWVK0009', 2, 1, 1, 1, 2))
    data.extend(struct.pack('<12d', 10, 10, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0))
    data.extend(struct.pack('<I10d', 2, .25, .25, .25, 1, .5, 11, 2, 0, 8, 1))
    data.extend(struct.pack('<I', 2))
    for q, rate, fixed in ((source, 0, 10), (0, 2, 8)):
        data.extend(struct.pack('<2I8d', int(rate > 0), 0, q, abs(q), rate, 0, 0, 0, 0, fixed))
    return data


@unittest.skipUnless(os.environ.get('FINITE_VOLUME_BIN'), 'requires FP64 Vulkan worker')
class ClientTest(unittest.TestCase):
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
                    self.assertEqual(list(plan.field(0)), [12])
                    self.assertEqual(list(plan.field(1)), [10])
                    self.assertEqual(list(plan.log_gradient()), [-6])
                    tangent, source = plan.endpoint_derivatives(0)
                    self.assertEqual(list(tangent), [-.75])
                    self.assertEqual(list(source), [2.5])
                path.write_bytes(b'truncated')
                with self.assertRaises(RuntimeError):
                    plan.rebind(path)
                self.assertEqual(list(plan.field(0)), [12])
                # Eight now aliases the second prescribed field. Replaying
                # the original addresses would silently corrupt that step.
                path.write_bytes(calibration(8))
                with self.assertRaisesRegex(RuntimeError, 'layout changed'):
                    plan.rebind(path)
                self.assertEqual(list(plan.field(1)), [10])
                path.write_bytes(calibration(6))
                plan.rebind(path)
                with self.assertRaises(RuntimeError):
                    plan.log_gradient()
                plan.run()
                self.assertEqual(list(plan.field(0)), [13])
                self.assertEqual(list(plan.field(1)), [10.5])
                updated = plan.log_gradient()
            with Session(binary, path, 4, gradient_only=True) as plan:
                self.assertEqual(len(plan.run()), 4)
                self.assertEqual(updated, plan.log_gradient())
                with self.assertRaises(RuntimeError):
                    plan.endpoint_derivatives(0)


if __name__ == '__main__':
    unittest.main()
