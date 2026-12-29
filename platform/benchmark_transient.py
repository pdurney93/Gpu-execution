# SPDX-License-Identifier: AGPL-3.0-only
"""Pair two established preconditioners on one audited four-step input.

Use an external feature/native-vulkan checkout for the case, file encoder
and independent CPU and MF6 evaluation. Numerical execution is entirely
inside the shared Rust binary. No checkpoint or head arrays are retained.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


def run(args, work):
    sys.path[:0] = [str(args.model/'vulkan'), str(args.model)]
    from benchmark import digest, metadata, timed
    from convertible import (DT, FACTORS, SS, SY, audit, make_case, reference,
                             steps, write_steps)

    revision = git(ROOT, 'rev-parse', 'HEAD')
    changes = git(ROOT, 'status', '--porcelain', '--', 'native/rust/vulkan-solver')
    if changes:
        raise ValueError('commit solver changes before measurement')
    os.chdir(args.model)
    result = metadata(args.binary)
    if result['changes']:
        raise ValueError('expected clean model preparation and validation sources')
    result.update(solver_revision=revision, driver_revision=result.pop('revision'),
                  model='masked dry start', grid=[3, *args.grid], seed=561, dt=DT,
                  ss=SS, sy=SY, factors=FACTORS, trials=[], restart=24)
    data = work/'series'
    start = perf_counter()
    case = make_case(args.grid, True)
    write_steps(case, steps(case, True), len(FACTORS), SS, SY, data)
    result.update(export_s=perf_counter()-start, input_sha256=digest(data))
    expected = None
    if args.mf6:
        start = perf_counter()
        expected, ok = reference(case, work/'mf6', args.mf6, True)
        if not ok:
            raise ValueError('MF6 failed the independent physical checks')
        result.update(mf6_sha256=digest(args.mf6), mf6_reference_s=perf_counter()-start)
    control = None
    for mode in args.order:
        heads = work/'heads'
        log = work/'trial.log'
        sample = timed([args.binary, data, heads, '24', str(args.repeat)], log,
                       {'DW_VK_LINES': str(int(mode == 'lines'))})
        settings, *runs = [json.loads(row) for row in log.read_text().splitlines()]
        if (settings['lines'] != (mode == 'lines') or not settings['convertible']
                or settings['z_bits'] != 64 or settings['steps'] != len(FACTORS)):
            raise RuntimeError('unexpected solver configuration')
        times = []
        if len(runs) != len(FACTORS)*(args.repeat+1):
            raise RuntimeError('incomplete run')
        for trial in range(args.repeat+1):
            rows = runs[trial*len(FACTORS):(trial+1)*len(FACTORS)]
            for i, row in enumerate(rows):
                if (row['step'], row['run']) != (i, trial):
                    raise RuntimeError('incomplete schedule')
                if any(not 0 <= r['residuals'][-1] <= r['target'] < np.inf
                       for r in row['linear']):
                    raise RuntimeError('true residual failed')
            times.append(sum(r['solve_s'] for r in rows))
        start = perf_counter()
        checks = audit(case, True, heads, expected)
        values = np.fromfile(heads, dtype='<f8')
        if control is None:
            control = values
        diff = float(np.max(np.abs(control-values)))
        if not diff < 1.e-7:
            raise RuntimeError(f'endpoint difference {diff}')
        sample.update(mode=mode, settings=settings, runs=runs, checks=checks,
                      verification_s=perf_counter()-start, max_vs_first_m=diff,
                      heads_sha256=digest(heads), cold_s=times[0], warm_s=times[1:],
                      median_s=statistics.median(times[1:]))
        result['trials'].append(sample)
        print(mode, times[1:], diff, flush=True)
    result['end_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mf6', type=Path)
    parser.add_argument('--grid', nargs=2, type=int, default=[161, 257])
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--order', nargs='+', choices=['point', 'lines'],
                        default=['lines', 'point'])
    options = parser.parse_args()
    if options.repeat < 1 or min(options.grid) < 7:
        parser.error('expected a warm sample and at least a 7 by 7 grid')
    options.output = options.output.resolve()
    options.model = options.model.resolve(strict=True)
    options.binary = options.binary.resolve(strict=True)
    if options.mf6:
        options.mf6 = options.mf6.resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        run(options, Path(directory))
