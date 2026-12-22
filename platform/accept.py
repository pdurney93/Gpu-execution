#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run isolated original Warp kernels with separate reference and candidate processes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import isolated
import warp_core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def metrics(actual, expected, exact=False):
    if actual.dtype != expected.dtype or actual.shape != expected.shape or not actual.size:
        raise ValueError("missing data or shape/dtype mismatch")
    finite = np.isfinite(actual) & np.isfinite(expected)
    # These fixtures have finite expected outputs.
    floats = actual.dtype.kind == 'f'
    if floats:
        a, b = actual.astype(np.float64), expected.astype(np.float64)
        error = np.abs(a - b)
        uint = np.dtype(f'u{actual.itemsize}')
        sign = np.array(1 << (actual.itemsize*8 - 1), dtype=uint)
        def ordered(x):
            bits = x.view(uint)
            return np.where(bits & sign, ~bits, bits ^ sign)
        x, y = ordered(actual), ordered(expected)
        ulp = int(np.max(np.maximum(x, y) - np.minimum(x, y)))
    else:
        error = np.abs(actual.astype(object) - expected.astype(object)).astype(float)
        ulp = None
    rtol, atol = (0., 0.) if exact or not floats else (
        (1e-5, 1e-6) if actual.itemsize == 4 else (1e-12, 1e-13))
    scale = np.abs(expected.astype(float))
    outside = ~finite | (error > atol + rtol*scale)
    valid = error[finite]
    nonzero = finite & (scale != 0)
    return dict(max_abs=float(valid.max(initial=0)), max_ulp=ulp,
                max_rel=float((error[nonzero]/scale[nonzero]).max(initial=0)),
                rmse=float(np.sqrt(np.mean(valid**2))) if valid.size else None,
                differing=int((actual != expected).sum()), elements=actual.size,
                outside=int(outside.sum()), nonfinite=int((~finite).sum()),
                nan_mismatches=int((np.isnan(actual) != np.isnan(expected)).sum()),
                infinity_mismatches=int(((np.isinf(actual) | np.isinf(expected)) & (actual != expected)).sum()),
                rtol=rtol, atol=atol)


def compare(root, name, writes, dim):
    fields = {}
    for seed in sorted(root.glob('initial*.npy')):
        index = int(seed.stem[7:])
        initial = np.load(seed)
        expected = np.load(root/f'reference{index}.npy')
        observed = np.load(root/f'candidate{index}.npy')
        unchanged = index not in writes
        if unchanged and not np.array_equal(initial, expected):
            raise ValueError(f'reference changed input {index}')
        if isinstance(dim, int) and initial.shape[0] > dim and name not in ('process_queue', 'accumulate_cdf'):
            np.testing.assert_array_equal(initial[dim:], observed[dim:])
        field = metrics(observed, expected, unchanged or name == 'tiled_transpose')
        if name in ('fft_tiled', 'ifft_tiled') and not unchanged:
            # Both paths use unnormalised transforms. Allow eight FP32 eps
            # per butterfly stage in relative row 2-norm against complex128.
            src = np.load(root/'initial0.npy').view(np.complex64)[..., 0].astype(np.complex128)
            size = src.shape[-1]
            truth = np.fft.fft(src) if name == 'fft_tiled' else np.fft.ifft(src)*size
            limit = 8*np.finfo(np.float32).eps*np.log2(size)
            field['pointwise_outside'] = field.pop('outside')
            field['relative_l2_limit'] = float(limit)
            failed = np.zeros(len(src), dtype=bool)
            for label, value in [('reference', expected), ('candidate', observed)]:
                diff = value.view(np.complex64)[..., 0] - truth
                rel = np.linalg.norm(diff, axis=1)/np.linalg.norm(truth, axis=1)
                field[label+'_max_relative_l2'] = float(rel.max())
                failed |= ~(rel <= limit)
            field['outside'] = int(failed.sum())
        fields[index] = field
    if not fields or not set(writes).issubset(fields):
        raise ValueError("incomplete output comparison")
    return fields


def execute(args):
    _, kernels = warp_core.reference(args.core)
    if args.device == 'cuda':
        args.device = 'cuda:0'
    fixtures = {(f'example_{family}.py', name)
                for family, group in isolated.cases(9).items() for name in group}
    if fixtures != {(file, name) for file, _, name in kernels}:
        raise ValueError("fixture coverage differs from source inventory")
    args.output.mkdir(parents=True)
    env = dict(os.environ, WARP_CHECKED='1', WARP_ORDERED='0',
               GPU_EXECUTION_DEVICE=args.device, GPU_EXECUTION_IMPORTER=str(args.importer),
               GPU_EXECUTION_GPU_ONLY='0' if args.device in ('cpu', 'vulkan-software') else '1',
               PYTHONPATH=str(HERE/'python'))
    for key in ('WARP_FLOAT', 'WARP_IMPORT_ROOTS', 'WARP_GLOBALS'):
        env.pop(key, None)
    for n in (0, 9, 13, 17):
        dest = args.output/str(n)
        dest.mkdir()
        script = HERE/'isolated.py'
        with (dest/'reference.log').open('w') as log:
            subprocess.run([args.reference, '-I', script, args.core, dest, 'reference', 'cpu', str(n)],
                           check=True, stdout=log)
        family = args.core/'example_fdtd_3d.py'
        if n:
            env['WARP_GLOBALS'] = json.dumps({str(family): {k: repr(v) for k, v in isolated.coefficients(n).items()}})
        subprocess.run([sys.executable, HERE/'warp_core.py', args.core, dest/'inventory.json',
                        '--importer', args.importer], env=env, check=True)
        sources = [args.core/f'example_{f}.py' for f in isolated.cases(n) if (f == 'fdtd_3d') == bool(n)]
        env['GPU_EXECUTION_SOURCES'] = os.pathsep.join(map(str, sources))
        with (dest/'candidate.log').open('w') as log:
            subprocess.run([sys.executable, '-B', script, args.core, dest, 'candidate', args.device, str(n)],
                           env=env, check=True, stdout=log)



def summarize(args):
    reports = {}
    identity = None
    for n in (0, 9, 13, 17):
        dest = args.output/str(n)
        raw = dest/'inventory.json'
        reports[n] = json.loads(raw.read_text())
        candidates = json.loads((dest/'candidate.json').read_text())
        refs = json.loads((dest/'reference.json').read_text())
        for row in reports[n]['kernels']:
            file, name = row['file'], row['name']
            key = file+'/'+name
            row['source_sha256'] = hashlib.sha256((args.core/file).read_bytes()).hexdigest()
            if key not in refs:
                row['result'] = 'unknown' if row['translated'] else 'unsupported'
                continue
            ref, candidate = refs[key], candidates[key]
            row['measurement'] = candidate
            if 'error' in ref or 'error' in candidate:
                row['result'] = 'error'
                row['diagnostic'] = ref.get('error') or candidate['error']
                if 'error' not in ref and row['diagnostic'].strip().endswith((
                    'unsupported device geometry operation', 'device NanoVDB sampling is unavailable')):
                    row['result'] = 'unsupported'
                continue
            try:
                trace, = candidate['trace']
                warp_core.verify_launch(row, trace, reports[n]['engine_commit'], args.device, candidate['launch_stats'])
                adapter = candidate['adapter']
                if (trace['adapter'] != adapter['name'] or trace['software'] != adapter['software']
                    or adapter['gpu_only'] != (args.device not in ('cpu','vulkan-software'))):
                    raise ValueError("adapter or GPU-only enforcement mismatch")
                current = (trace['engine_commit'], trace['backend'], trace['driver'], adapter)
                if identity is not None and identity != current:
                    raise ValueError("mixed adapters, drivers or engine versions")
                identity = current
                if ref['dim'] != candidate['dim'] or ref['writes'] != candidate['writes']:
                    raise ValueError("incompatible replay")
                if name == 'process_queue':
                    logs = {}
                    for side in ('reference', 'candidate'):
                        logs[side] = [line for line in (dest/(side+'.log')).read_text().splitlines()
                                      if line.startswith(('Processed item:', 'Failed to enqueue item:'))]
                    row['diagnostics'] = logs
                    if not logs['reference'] or logs['candidate'] != logs['reference']:
                        raise ValueError("queue diagnostics differ")
                fields = compare(dest/Path(file).stem/name, name, ref['writes'], ref['dim'])
                row['fields'] = fields
                row['cpu_compiled' if trace['backend']=='cpu' else 'gpu_host_compiled'] = True
                row['execution_path'] = trace['execution_path']
                row['adapter'] = trace['adapter']
                row['dispatches'] = candidate['launch_stats']['dispatches']
                row['result'] = 'passed' if not any(f['outside'] for f in fields.values()) else 'failed'
            except Exception as exc:
                row['result'] = 'error'
                row['diagnostic'] = str(exc)
    report = reports[0]
    for i, row in enumerate(report['kernels']):
        if row['file'] == 'example_fdtd_3d.py':
            variants = {str(n): reports[n]['kernels'][i] for n in (9, 13, 17)}
            status = [v['result'] for v in variants.values()]
            row.update(variants['9'])
            row['configurations'] = variants
            row['result'] = next((s for s in status if s != 'passed'), 'passed')
    report['device'] = args.device
    report['translations'] = dict(warp_core.collections.Counter(r['translation_path'] for r in report['kernels']))
    (args.output/'matrix.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    keys = ['file','line','name','source_sha256','translation_id','translation_path','cpu_compiled',
            'gpu_host_compiled','execution_path','dispatches','adapter','result','diagnostic']
    with (args.output/'matrix.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(report['kernels'])
    print(warp_core.collections.Counter(r['result'] for r in report['kernels']))
    return all(r['result']=='passed' for r in report['kernels'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('core', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--importer', type=Path, default=ROOT/'target/debug/warp-import')
    args = parser.parse_args()
    args.core = args.core.resolve()
    execute(args)
    if not summarize(args):
        raise SystemExit("incomplete acceptance")
