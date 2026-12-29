# SPDX-License-Identifier: AGPL-3.0-only
"""Test repeated observations using accepted nonlinear transient endpoints."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

import numpy as np

from benchmark_transient import ROOT, git
from finite_volume import Session


def snapshot(plan):
    count = plan.settings['steps']
    fields = [plan.field(i) for i in range(count)]
    for i in range(count):
        fields.extend(plan.endpoint_derivatives(i))
    fields.append(plan.log_gradient())
    return np.asarray(fields, dtype='<f8')


def measure(plan, inputs, repeat):
    """Time full reruns and direction requests in alternating order."""
    samples = []
    for i in range(repeat):
        for reuse in [False, True] if i % 2 == 0 else [True, False]:
            start = perf_counter()
            reports = plan.differentiate(*inputs) if reuse else plan.run()
            wall = perf_counter()-start
            forwards = [row for row in reports if 'direction' not in row]
            derivatives = [row for row in reports if 'direction' in row]
            n = plan.settings['steps']
            if len(forwards) != (0 if reuse else n) or len(derivatives) != 2*n:
                raise RuntimeError('incomplete series')
            for row in forwards:
                if any(not 0 <= r['residuals'][-1] <= r['target'] < np.inf for r in row['linear']):
                    raise RuntimeError('forward residual check failed')
            if any(not 0 <= r['residuals'][-1] <= r['target'] < np.inf for r in derivatives):
                raise RuntimeError('sensitivity residual check failed')
            samples.append(dict(reuse=reuse, wall_s=wall,
                                solve_s=sum(r.get('solve_s', r.get('seconds')) for r in reports),
                                krylov=sum(r['krylov'] for r in forwards),
                                derivative_iterations=sum(r['iterations'] for r in derivatives),
                                submissions=sum(r['submissions'] for r in reports),
                                losses=[r['loss'] for r in derivatives if r['direction']=='vjp']))
    return samples


def run(args, work):
    rev = git(ROOT, 'rev-parse', 'HEAD')
    if git(ROOT, 'status', '--porcelain', '--', 'native/rust/vulkan-solver', 'platform/finite_volume.py'):
        raise RuntimeError('commit the Rust library and Python client first')
    sys.path[:0] = [str(args.model/'vulkan'), str(args.model)]
    os.chdir(args.model)
    from benchmark import digest, metadata, cpu_sample, GPU_FIELDS
    from transient_sensitivity import directions, experiment, verify, write_steps

    report = metadata(args.binary)
    if report['changes']:
        raise ValueError('expected a clean independent verifier')
    report.update(solver_revision=rev, driver_revision=report.pop('revision'),
                  grid=[3, *args.grid], seed=732, cpu_start=cpu_sample())
    series, ss, sy = experiment(args.grid, convertible=True)
    case = series[0][0]
    free = (case.active != 0) & (case.fixed == 0)
    count = len(series)
    seed = list(directions(case, count))
    original = [(seed[0][0], q, h, w) for _, q, h, w in seed]
    changed = [(seed[1][0], -q, h+.02, .75*w) for _, q, h, w in seed]
    first, second = work/'first', work/'second'
    for path, fields in ((first, original), (second, changed)):
        write_steps(case, series, count, ss, sy, path, derivatives=fields, shared_k=True)
    new = (changed[0][0][free], [(q[free], h[free], w[free]) for _, q, h, w in changed])
    log = work/'telemetry.csv'
    with log.open('w') as output:
        monitor = None
        if shutil.which('nvidia-smi'):
            monitor = subprocess.Popen(['nvidia-smi', '--query-gpu='+GPU_FIELDS,
                                        '--format=csv,noheader,nounits', '-lms', '250'], stdout=output)
        try:
            with Session(args.binary, first, lines=True) as plan:
                report['settings'] = plan.settings
                plan.run()
                prior = snapshot(plan)
                derivatives = plan.differentiate(*new)
                updated = snapshot(plan)
                np.testing.assert_array_equal(updated[:count].view('<u8'), prior[:count].view('<u8'))
                if np.array_equal(updated[-1], prior[-1]):
                    raise RuntimeError('unchanged gradient')
                samples = measure(plan, new, args.repeat)
                np.testing.assert_array_equal(snapshot(plan).view('<u8'), updated.view('<u8'))
            with Session(args.binary, second, lines=True) as control:
                control.run()
                np.testing.assert_array_equal(snapshot(control).view('<u8'), updated.view('<u8'))
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
    report['gpu_samples'] = log.read_text().splitlines()
    heads = work/'fields'
    updated.tofile(heads)
    start = perf_counter()
    checks = verify(series, ss, sy, changed, heads, derivatives, args.fd, False, True)
    report.update(verification_s=perf_counter()-start, checks=checks, samples=samples,
                  input_sha256=digest(first), changed_sha256=digest(second),
                  fields_sha256=digest(heads), bitwise_fresh=True, cpu_end=cpu_sample())
    for reuse in (True, False):
        key = 'sweep' if reuse else 'full'
        report[key] = {k: median(s[k] for s in samples if s['reuse']==reuse)
                       for k in ('solve_s', 'wall_s', 'submissions')}
        print(key, report[key])
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--grid', type=int, nargs=2, default=[15, 23])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--fd', action='store_true')
    options = parser.parse_args()
    if min(options.grid) < 7 or options.repeat < 1:
        parser.error('expected a positive repeat and at least a 7 by 7 grid')
    options.model = options.model.resolve(strict=True)
    options.binary = options.binary.resolve(strict=True)
    options.output = options.output.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        run(options, Path(tmp))
