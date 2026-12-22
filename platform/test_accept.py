# SPDX-License-Identifier: AGPL-3.0-only
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from accept import metrics
from validate_native import revision
from warp_core import SOURCE_COMMIT, verify_launch


class Acceptance(unittest.TestCase):
    def test_exact_large_words(self):
        data = np.array([2**32, 2**53, 2**53+1, 2**63, 2**64-1], np.uint64)
        result = metrics(data, data[::-1])
        self.assertEqual(result['outside'], 4)
        self.assertEqual(metrics(data[1:2], data[2:3])['max_abs'], 1)

    def test_nonfinite_and_ulp(self):
        data = np.array([-1., 1.], np.float32)
        self.assertEqual(metrics(data, np.nextafter(data, 0))['max_ulp'], 1)
        bad = np.array([np.nan, np.inf], np.float32)
        self.assertEqual(metrics(data, bad)['outside'], 2)

    def test_launch_identity(self):
        row = dict(specializations={'fixed': {'precision':'fp32'}}, translation_path='standard_parallel', file='a.py', name='f', translation_id='id')
        trace = dict(precision='fp32', execution_mode='standard', schema=3, engine_commit='a'*40, source_commit=SOURCE_COMMIT,
                     device='vulkan:1', backend='vulkan', software=False, outcome='completed',
                     module='core.a', name='f', translation_id='id', skipped_launches=0,
                     launches=1, specialization='fixed', completed=True, adapter='board',
                     driver='v1', execution_path='compiled_device')

        def validate(dispatches=1, **updates):
            verify_launch(row, dict(trace, **updates), 'a'*40, 'vulkan:1', dict(dispatches=dispatches))

        validate()
        for key, value in dict(engine_commit='b'*40, source_commit='c'*40, device='vulkan:0',
                               translation_id='other', precision='fp64', execution_mode='ordered', software=True, completed=False, launches=0,
                               skipped_launches=1, backend='cpu', specialization='fp64',
                               execution_path='compiled_cpu', dispatches=0, outcome='skipped').items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(**{key: value})

    def test_export_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root/'SOURCE_REVISION'
            marker.write_text('b'*40+'\n')
            self.assertEqual(revision(root), 'b'*40)
            marker.write_text('invalid')
            with self.assertRaises(ValueError):
                revision(root)
            (root/'.git').touch()
            with patch('subprocess.check_output', return_value='a'*40):
                self.assertEqual(revision(root), 'a'*40)


if __name__ == '__main__':
    unittest.main()
