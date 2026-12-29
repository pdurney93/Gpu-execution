# SPDX-License-Identifier: AGPL-3.0-only
"""Compare restored static diffusion solves against graph CUDA and direct Vulkan.

Requires the DarcyWarp feature/native-vulkan checkout. The Rust shared
executable needs only the original Cartesian input and a Vulkan device.
Python prepares the fixture and independently audits the exported heads.
"""
import argparse
import json
import math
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


def replay_control(args, control, directory):
    """Re-export the original fields. A saved timing never enters the new samples."""
    old = json.loads(args.baseline.read_text())
    grid, contrast, restart = control.CASES[args.case]
    if (old['case'] != args.case or tuple(old['grid']) != grid or old['contrast'] != contrast
            or old['seed'] != 561 or old['relative_tolerance'] != 1.e-11 or old['physical_tolerance'] != 1.e-12
            or old['restart'] != restart or not old['fp64'] or not old['reference_sha256']):
        raise ValueError('incompatible baseline')
    expected = checked_control(old)
    hashes = set()
    for trial in old['shared']:
        checks = trial['checks']
        if not (checks['independent_accepted'] and checks['local_balance_valid']
                and checks['max_head_difference'] <= 1.e-8):
            raise ValueError('unverified baseline')
        inspect(trial['raw'], len(trial['raw']['samples'])//2-1, expected)
        hashes.add(trial['heads_sha256'])
    if len(hashes) != 1:
        raise ValueError('missing or inconsistent baseline fields')
    report = control.metadata(args.shared)
    report['shared_binary_sha256'] = report.pop('binary_sha256')
    start = perf_counter()
    case = control.problem(grid, contrast)
    control.export(case, directory / 'fixture')
    elapsed = perf_counter() - start
    fingerprint = control.digest(directory / 'fixture')
    if old['fixture_sha256'] != fingerprint:
        raise ValueError('different initial fields')
    report.update(case=args.case, grid=grid, contrast=contrast, restart=restart, fp64=True,
                  seed=old['seed'], export_s=elapsed, fixture_sha256=fingerprint,
                  baseline_sha256=control.digest(args.baseline), baseline_heads_sha256=hashes.pop(),
                  baseline_platform_revision=old['platform']['revision'], trials=[])
    return report, case, expected


def run(args, directory):
    # Reuse the existing workload, telemetry, controls and independent
    # verification. Put both children and this process on the same source.
    sys.path[:0] = [str(args.darcy / 'vulkan'), str(args.darcy)]
    os.environ['PYTHONPATH'] = os.pathsep.join((str(args.darcy), os.getenv('PYTHONPATH', '')))
    import benchmark as control
    if Path(control.__file__).resolve() != args.darcy / 'vulkan' / 'benchmark.py':
        raise ImportError('unexpected native benchmark module')
    log = directory / 'shared.log'
    expected = None
    reference = None
    if args.baseline:
        report, case, expected = replay_control(args, control, directory)
    else:
        controls = directory / 'controls.json'
        options = argparse.Namespace(binary=args.native, output=controls, case=args.case, reference=None,
                                     independent_only=args.independent_only, repeat=args.repeat,
                                     order=['auto'] if args.independent_only else ['cuda', 'auto'])
        control.run(options, directory)
        report = json.loads(controls.read_text())
        if not args.independent_only:
            reference = directory / 'heads.npy'
            expected = checked_control(report)
        case = control.problem(report['grid'], report['contrast'])
    files = ['native/rust/gpu-execution/examples/flexible.rs',
             'native/rust/gpu-execution/examples/support/balance.rs',
             'native/rust/gpu-execution/examples/support/cartesian.rs',
             'native/rust/gpu-execution/src/stencil.rs',
             'native/rust/gpu-execution/src/reduction/projection.rs',
             'native/rust/gpu-execution/src/two_colour.rs',
             'native/rust/gpu-execution/src/two_colour/gpu.rs',
             'platform/benchmark_diffusion.py']
    report['operating_system'] = report.pop('platform')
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
        if args.baseline and trial['heads_sha256'] != report['baseline_heads_sha256']:
            raise ValueError('field differs from baseline')
        report['shared'].append(trial)
        args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
        print(args.case, batch, medians, checks, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('darcy', type=Path)
    parser.add_argument('output', type=Path)
    controls = parser.add_mutually_exclusive_group(required=True)
    controls.add_argument('--native', type=Path)
    controls.add_argument('--baseline', type=Path,
                          help='rerun only shared solves against an audited report, requiring exact field hashes')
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
    if options.baseline and (options.independent_only or options.baseline.resolve() == options.output.resolve()):
        parser.error('use a separate output and omit --independent-only with --baseline')
    for name in ('darcy', 'baseline' if options.baseline else 'native', 'shared'):
        setattr(options, name, getattr(options, name).resolve(strict=True))
    with tempfile.TemporaryDirectory() as folder:
        run(options, Path(folder))
