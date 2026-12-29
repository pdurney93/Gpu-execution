# SPDX-License-Identifier: AGPL-3.0-only
"""Check native ordered and 32-way fused folds against distinct FP64 oracles."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def total(values, serial):
    while len(values) > 1:
        rows = (len(values) + 255) // 256
        work = np.zeros((rows, 256))
        work.flat[:len(values)] = values
        if not serial:
            lanes = work.reshape(-1, 32)
            for step in (16, 8, 4, 2, 1):
                lanes[:, :step] += lanes[:, step:2*step]
            work = lanes[:, 0].reshape(rows, 8)
        values = np.zeros(rows)
        for column in work.T:
            values += column
    return values[0]


def check(args, scratch, n):
    rng = np.random.default_rng(n)
    x = rng.uniform(0.5, 1.5, n)
    y = rng.normal(size=n)
    # Cancellation across several tile boundaries distinguishes the orders.
    for start in (0, 30, 254, 1023, 65534):
        if start + 3 <= n:
            x[start:start+3] = 1.
            y[start:start+3] = (2.**54, 1., -2.**54)
    inputs, output = scratch / 'xy', scratch / 'checkpoint'
    np.concatenate((x, y)).tofile(inputs)
    commands = []
    expected = []
    distinct = 0
    for kind in ('dot', 'project'):
        z = x.copy()
        if kind == 'project':
            for _ in range(3):
                z -= 0.125*x
        products = x*(z if kind == 'project' else y)
        left, tree = total(products, True), total(products, False)
        distinct += int(left != tree)
        for mode in ['direct', 'serial', 'shared'] + (['shuffle'] if args.shuffle else []):
            op = kind if mode == 'direct' else mode+'_'+kind
            commands.extend([op+' 3', 'run', 'run'])
            value = left if mode in ('direct', 'serial') else tree
            expected.extend([(op, np.append(z, value))]*2)
    with subprocess.Popen([args.probe, args.shaders, str(n), args.pci, output, inputs],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        if proc.stdout.readline().strip() != 'ready':
            raise RuntimeError('probe initialization failed')
        replay = iter(expected)
        for command in commands:
            print(command, file=proc.stdin, flush=True)
            reply = proc.stdout.readline().strip()
            if command == 'run':
                if not reply.startswith('{'):
                    raise RuntimeError('replay failed')
                op, want = next(replay)
                got = np.fromfile(output, dtype=np.float64)
                np.testing.assert_array_equal(got.view('u8'), want.view('u8'), err_msg=f'{op} n={n}')
            elif reply != 'ready':
                raise RuntimeError('command recording failed')
        print('exit', file=proc.stdin, flush=True)
        if proc.wait():
            raise RuntimeError('probe failed')
    return distinct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('shaders', type=Path)
    parser.add_argument('pci')
    parser.add_argument('--shuffle', action='store_true', help='requires 32-lane relative shuffle')
    args = parser.parse_args()
    sizes = (2, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 65537, 1000003)
    with TemporaryDirectory() as folder:
        distinct = sum(check(args, Path(folder), n) for n in sizes)
    if not distinct:
        raise AssertionError('fixtures did not distinguish the reduction orders')
    print(f'{len(sizes)} sizes passed, {distinct} distinct order results')


if __name__ == '__main__':
    main()
