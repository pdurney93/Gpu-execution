# SPDX-License-Identifier: AGPL-3.0-only
"""Compare restored static diffusion solves against graph CUDA and direct Vulkan.

Requires the DarcyWarp feature/native-vulkan checkout. The Rust shared
executable needs only the original Cartesian input and a Vulkan device.
Python prepares the fixture and independently audits the exported heads.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def inspect(rows, count, expected):
    samples = rows['samples']
    if len(samples) != (count+1)*2:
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
            if result['local_failures'] or result['head_rms'] > 1.e-6 or (
                    result['rms'] > 1.e-12 and result['relative'] > 1.e-11):
                raise ValueError('physical gate failed')
            if any(step['true_norms'][-1] > step['target'] for step in steps):
                raise ValueError('failed true residual')
            work = (len(steps), sum(step['iterations'] for step in steps),
                    sum(len(step['true_norms'])-2 for step in steps))
            if expected is not None and work != expected:
                raise ValueError(f'different iteration counts {work} vs {expected}')
            if s['round']:
                values.append(s['wall_ns']*1.e-9)
        medians['replay' if replay else 'ordinary'] = statistics.median(values)
    return medians


def run(args, directory):
    # Reuse the existing workload, telemetry, controls and independent
    # verification. Put both children and this process on the same source.
    sys.path[:0] = [str(args.darcy / 'vulkan'), str(args.darcy)]
    os.environ['PYTHONPATH'] = os.pathsep.join((str(args.darcy), os.getenv('PYTHONPATH', '')))
    import benchmark as control
    if Path(control.__file__).resolve() != args.darcy / 'vulkan' / 'benchmark.py':
        raise ImportError('unexpected native benchmark module')
    controls = directory / 'controls.json'
    options = argparse.Namespace(binary=args.native, output=controls, case=args.case, reference=None,
                                 independent_only=args.independent_only, repeat=args.repeat,
                                 order=['auto'] if args.independent_only else ['cuda', 'auto'])
    control.run(options, directory)
    report = json.loads(controls.read_text())
    log = directory / 'shared.log'
    expected = None
    reference = None
    if not args.independent_only:
        reference = directory / 'heads.npy'
        cuda = report['trials'][0]['raw']
        warm = cuda['runs'][1]
        expected = (warm['outer_iterations'], warm['krylov_iterations'], warm['krylov_restarts'])
        if not cuda['graph'] or any(r['sparse_recovery_solves'] for r in cuda['runs']):
            raise ValueError('expected iterative graph control')
    case = control.problem(report['grid'], report['contrast'])
    files = ['native/rust/gpu-execution/examples/flexible.rs',
             'native/rust/gpu-execution/examples/support/balance.rs',
             'native/rust/gpu-execution/examples/support/cartesian.rs',
             'platform/benchmark_diffusion.py']
    report['platform'] = dict(revision=git('rev-parse', 'HEAD'),
                              changes=git('status', '--porcelain', '--', *files),
                              binary_sha256=control.digest(args.shared),
                              source_sha256={name: control.digest(ROOT / name) for name in files},
                              device=args.device, compiler=args.compiler)
    report['shared'] = []
    for batch in args.batch:
        heads = directory / f'heads-{batch}'
        trial = control.timed([args.shared, args.device, directory / 'fixture', str(args.repeat),
                               'diffusion', heads, str(report['restart']), str(batch)], log)
        raw = json.loads(log.read_text())
        medians = inspect(raw, args.repeat, expected)
        start = perf_counter()
        checks = control.verify(case, heads, reference)
        if not checks['local_balance_valid']:
            raise ValueError('independent local balance failed')
        trial.update(raw=raw, median_s=medians, verification_s=perf_counter()-start,
                     heads_sha256=control.digest(heads), checks=checks)
        report['shared'].append(trial)
        args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
        print(args.case, batch, medians, checks, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('darcy', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--shared', type=Path, required=True)
    parser.add_argument('--case', default='primary', choices=('small', 'primary', 'restart', 'million', 'large'))
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--batch', nargs='+', type=int, choices=(1, 2, 4), default=[1, 4])
    parser.add_argument('--device', default='vulkan:0')
    parser.add_argument('--compiler', help='compiler revision, build flags and linked crate revision')
    parser.add_argument('--independent-only', action='store_true', help='skip the CUDA control')
    options = parser.parse_args()
    if options.repeat < 1:
        parser.error('expected at least one warm solve')
    for name in ('darcy', 'native', 'shared'):
        setattr(options, name, getattr(options, name).resolve(strict=True))
    with tempfile.TemporaryDirectory() as folder:
        run(options, Path(folder))
