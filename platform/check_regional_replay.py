# SPDX-License-Identifier: AGPL-3.0-only
"""Check a direct Vulkan replay against a qualified archived DEM solution.

The external feature checkout supplies translation and the original receipts.
Only input data enter the solver. Compare hashes after the new solve exits.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

from benchmark_transient import ROOT, git


def run(args, directory):
    rev = git(ROOT, 'rev-parse', 'HEAD')
    if git(ROOT, 'status', '--porcelain', '--', 'native/rust/vulkan-solver'):
        raise RuntimeError('commit solver changes first')
    sys.path[:0] = [str(args.model/'vulkan'), str(args.model)]
    os.chdir(args.model)
    from benchmark import digest, metadata, timed
    from scheduled import PreparedSetup, write_schedule

    source = args.receipt
    prior = json.loads(source.read_text())
    checks = prior['checks']
    if not (prior['qualified'] and checks['strict']['independent_accepted']
            and checks['strict']['local_balance_valid'] and checks['tight']['passed']
            and checks['tight']['gate_count'] == 30 and not checks['tight']['failed']):
        raise ValueError('expected a qualified tight reference and an independent audit')
    for key in list(os.environ):
        if key.startswith('DW_VK_'):
            del os.environ[key]
    os.environ.update(prior['environment'])
    report = metadata(args.binary)
    if report['changes']:
        raise ValueError('commit the verification sources first')
    data = directory/'input'
    start = perf_counter()
    setup = PreparedSetup(path=args.setup)
    m = setup.model
    initial = np.where(m.active, m.initial, 0.).astype('<f8')
    dem = hashlib.sha256(initial.tobytes()).hexdigest()
    if dem != prior['initial_head_sha256']:
        raise ValueError('wrong starting head')
    write_schedule(setup, data, directed=True)
    export = perf_counter()-start
    if digest(data) != prior['input_sha256']:
        raise ValueError('model inputs differ')
    log = directory/'timing'
    heads = directory/'heads'
    restart = prior['settings']['restart']
    timing = timed([args.binary, data, heads, str(restart), '0'], log)
    settings, row = map(json.loads, log.read_text().splitlines())
    for key in ('levels', 'head_pair', 'directed', 'restart', 'z_bits', 'reduction'):
        if settings[key] != prior['settings'][key]:
            raise ValueError(f'different {key}')
    for key in ('newton', 'krylov', 'restarts'):
        if row[key] != prior['runs'][-1][key]:
            raise ValueError(f'different {key}')
    if any(not 0 <= block['residuals'][-1] <= block['target'] < np.inf for block in row['linear']):
        raise RuntimeError('failed true residual check')
    digest_heads = digest(heads)
    if digest_heads != prior['heads_sha256']:
        raise RuntimeError('different output, repeat independent qualification')
    report.update(solver_revision=rev, driver_revision=report.pop('revision'),
                  input_sha256=prior['input_sha256'], initial_head_sha256=dem,
                  heads_sha256=digest_heads, reference_sha256=digest(source),
                  model=prior['model'], matched_checkpoint=True, export_s=export,
                  scope='One cold solve. Exact checkpoint comparison against prior qualification.',
                  settings=settings, result=row, **timing)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(prior['model'], row['solve_s'], row['newton'], row['krylov'], digest_heads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'binary', 'setup', 'receipt', 'output'):
        parser.add_argument(key, type=Path)
    options = parser.parse_args()
    for key, path in vars(options).items():
        setattr(options, key, path.resolve(strict=key != 'output'))
    with tempfile.TemporaryDirectory() as tmp:
        run(options, Path(tmp))
