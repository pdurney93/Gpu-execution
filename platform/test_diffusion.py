# SPDX-License-Identifier: AGPL-3.0-only
"""Enforce the historical release receipt gates without the retired solver."""
import json
import math
from pathlib import Path
import statistics
import unittest


def inspect(rows, count, expected):
    samples = rows['samples']
    if count < 1 or len(samples) != (count+1)*2:
        raise ValueError('incomplete paired trial')
    medians = {}
    for replay in (False, True):
        values = []
        for i, s in enumerate(samples):
            if s['round'] != i//2 or s['replay'] != bool((i//2+i%2) % 2):
                raise ValueError('unexpected sampling order')
            if s['replay'] != replay:
                continue
            if replay and not s['replays']:
                raise ValueError('expected at least one replay')
            result = s['result']
            steps = result['steps']
            if not all(math.isfinite(result[k]) for k in ('head_rms', 'rms', 'relative', 'signed')):
                raise ValueError('nonfinite balance')
            if result['local_failures'] or result['head_rms'] > 1.e-6 or (
                    result['rms'] > 1.e-12 and result['relative'] > 1.e-11):
                raise ValueError('physical gate failed')
            for step in steps:
                norms = step['true_norms']
                target = step['target']
                if (len(norms) < 2 or not math.isfinite(target) or target <= 0 or
                        any(not math.isfinite(r) or r < 0 for r in norms) or norms[-1] > target):
                    raise ValueError('failed true residual')
            work = (len(steps), sum(step['iterations'] for step in steps),
                    sum(len(step['true_norms'])-2 for step in steps))
            if expected is not None and work != expected:
                raise ValueError(f'different iteration counts {work} vs {expected}')
            if s['round']:
                values.append(s['wall_ns']*1.e-9)
        medians['replay' if replay else 'ordinary'] = statistics.median(values)
    return medians


def checked_control(report):
    """Require a graph run with identical iteration counts across restores."""
    trial = report['trials'][0]
    cuda = trial['raw']
    if trial['name'] != 'cuda' or not cuda['graph'] or len(cuda['runs']) < 2:
        raise ValueError('expected a warm graph control')
    work = set()
    for row in cuda['runs']:
        if row['sparse_recovery_solves'] or row['fallback_count']:
            raise ValueError('expected iterative graph control')
        if len(row['linear']) != row['outer_iterations'] or any(
                not (0 <= step['true_residual'] <= step['target'] < math.inf) for step in row['linear']):
            raise ValueError('failed graph true residual')
        work.add((row['outer_iterations'], row['krylov_iterations'], row['krylov_restarts']))
    if len(work) != 1:
        raise ValueError('unstable control iteration counts')
    return work.pop()


class Controls(unittest.TestCase):
    def test_replay_requires_matching_work_and_verified_residuals(self):
        path = Path(__file__).parent / 'results/reductions-gtx1050/diffusion-restart.json'
        report = json.loads(path.read_text())
        work = checked_control(report)
        self.assertEqual(work, (8, 145, 6))
        trial = report['shared'][0]
        raw = trial['raw']
        self.assertEqual(inspect(raw, 3, work), trial['median_s'])
        row = report['trials'][0]['raw']['runs'][1]
        row['krylov_restarts'] += 1
        with self.assertRaisesRegex(ValueError, 'unstable control'):
            checked_control(report)
        row['krylov_restarts'] -= 1
        row['sparse_recovery_solves'] = 1
        with self.assertRaisesRegex(ValueError, 'iterative graph'):
            checked_control(report)
        raw['samples'][-1]['result']['steps'][0]['true_norms'][-1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'true residual'):
            inspect(raw, 3, work)


if __name__ == '__main__':
    unittest.main()
