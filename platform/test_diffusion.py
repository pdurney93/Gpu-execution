# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the Rust diffusion example on a physical Vulkan device."""
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

import benchmark_diffusion


class Controls(unittest.TestCase):
    def test_replay_requires_matching_work_and_verified_residuals(self):
        path = Path(__file__).parent / 'results/reductions-gtx1050/diffusion-restart.json'
        report = json.loads(path.read_text())
        work = benchmark_diffusion.checked_control(report)
        self.assertEqual(work, (8, 145, 6))
        trial = report['shared'][0]
        raw = trial['raw']
        self.assertEqual(benchmark_diffusion.inspect(raw, 3, work), trial['median_s'])
        row = report['trials'][0]['raw']['runs'][1]
        row['krylov_restarts'] += 1
        with self.assertRaisesRegex(ValueError, 'unstable control'):
            benchmark_diffusion.checked_control(report)
        row['krylov_restarts'] -= 1
        row['sparse_recovery_solves'] = 1
        with self.assertRaisesRegex(ValueError, 'iterative graph'):
            benchmark_diffusion.checked_control(report)
        raw['samples'][-1]['result']['steps'][0]['true_norms'][-1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'true residual'):
            benchmark_diffusion.inspect(raw, 3, work)


def write_case(path, state, head, source, faces, diagonal):
    n = len(state)
    with path.open('wb') as stream:
        stream.write(struct.pack('<8sIII', b'DWVK0001', n, 1, 1))
        stream.write(bytes(state))
        for values in (head, source, diagonal, faces, [0.]*n, [0.]*n):
            stream.write(struct.pack(f'<{n}d', *values))


@unittest.skipUnless(os.getenv('GPU_EXECUTION_FLEXIBLE'), 'set GPU_EXECUTION_FLEXIBLE to the Vulkan example')
class Diffusion(unittest.TestCase):
    def solve(self, directory, batch):
        return subprocess.run([os.environ['GPU_EXECUTION_FLEXIBLE'], os.getenv('DW_TEST_DEVICE', 'vulkan:0'),
                               directory / 'grid', '1', 'diffusion', directory / 'values', '3', str(batch)],
                              capture_output=True, text=True, timeout=120)

    def test_damped_step_and_early_breakdown(self):
        # Two distinct prescribed endpoints and a single forced free row.
        # Each happy breakdown stops after the first column of a three-wide
        # tail. Five limited steps and one full step reach the exact value.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_case(root/'grid', [2, 1, 2], [200., 0., 300.], [0., 20., 0.], [1., 1., 0.], [1., 2., 1.])
            result = self.solve(root, 4)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(struct.unpack('<d', (root/'values').read_bytes()), (260.,))
            for sample in json.loads(result.stdout)['samples']:
                steps = sample['result']['steps']
                self.assertEqual([step['iterations'] for step in steps], [1]*6)
                self.assertEqual(steps[0]['alpha'], 50./260.)
                self.assertEqual(steps[-1]['alpha'], 1.)
                self.assertEqual(sample['result']['local_failures'], 0)
                self.assertEqual(sample['result']['rms'], 0.)

    def test_unrestrained_component_with_positive_diagonals(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_case(root/'grid', [2, 1, 1, 1], [1.]*4, [0.]*4, [1., 0., 1., 0.], [1.]*4)
            result = self.solve(root, 1)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unrestrained diffusion component', result.stderr)
            self.assertFalse((root/'values').exists())


if __name__ == '__main__':
    unittest.main()
