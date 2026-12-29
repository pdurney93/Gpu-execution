# SPDX-License-Identifier: AGPL-3.0-only
"""Warp CUDA graph control for a verified FP64RB01 two-colour V-cycle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import warp as wp


I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)


def kernels(width):
    @wp.func
    def adjacent(i: int, links: I, fields: F, x: F):
        total = wp.float64(0.)
        group = wp.float64(0.)
        for k in range(wp.static(width)):
            if wp.static(k % 4 == 0):
                total += group
                group = wp.float64(0.)
            slot = k*x.shape[0] + i
            j = links[slot]
            if j >= 0:
                group += fields[slot]*x[j]
        return total + group

    @wp.kernel(enable_backward=False)
    def relax(links: I, fields: F, b: F, x: F, base: int, first: int):
        t = wp.tid() + base
        value = b[t]
        if first == 0:
            value += adjacent(t, links, fields, x)
        x[t] = value * fields[wp.static(width+1)*x.shape[0]+t]

    @wp.kernel(enable_backward=False)
    def residual(links: I, fields: F, b: F, x: F, r: F):
        i = wp.tid()
        r[i] = b[i] + adjacent(i, links, fields, x) - fields[wp.static(width)*x.shape[0]+i]*x[i]

    return relax, residual


@wp.kernel(enable_backward=False)
def gather(children: I, r: F, b: F, slots: int):
    i = wp.tid()
    total = wp.float64(0.)
    for k in range(slots):
        j = children[k*b.shape[0]+i]
        if j >= 0:
            total += r[j]
    b[i] = total


@wp.kernel(enable_backward=False)
def prolong(parent: I, coarse: F, x: F, gain: wp.float64):
    i = wp.tid()
    x[i] += gain*coarse[parent[i]]


def read_array(stream, dtype, size):
    values = np.fromfile(stream, dtype, size)
    if values.size != size or not np.isfinite(values).all():
        raise ValueError('missing or invalid level data')
    return values


def load(path):
    levels = []
    programs = {}
    with path.open('rb') as f:
        if f.read(8) != b'FP64RB01':
            raise ValueError('expected FP64RB01')
        count, pairs = map(int, read_array(f, '<i4', 2))
        if not 1 <= count <= 64 or not 1 <= pairs <= 1024:
            raise ValueError('invalid cycle size')
        for _ in range(count):
            n, red, width, size = map(int, read_array(f, '<i4', 4))
            if not (0 <= red <= n and 1 <= n <= 16777216 and 1 <= width <= 16 and 0 <= size <= 268435456):
                raise ValueError('invalid dimensions')
            gain = read_array(f, '<f8', 1)[0]
            links = read_array(f, '<i4', n*width)
            fields = read_array(f, '<f8', (width+1)*n)
            diag = fields[-n:]
            if np.any(diag <= 0.) or not np.isfinite(1./diag).all():
                raise ValueError('invalid diagonal')
            for plane in links.reshape(width, n):
                if plane.min() < -1 or plane.max() >= n or np.any((plane[:red] >= 0) & (plane[:red] < red)) or np.any(plane[red:] >= red):
                    raise ValueError('edge must be absent or connect opposite colours')
            if width not in programs:
                programs[width] = kernels(width)
            levels.append(dict(n=n, red=red, gain=gain, links=wp.array(links),
                               fields=wp.array(np.concatenate((fields, 1./diag))),
                               children=read_array(f, '<i4', size), ops=programs[width],
                               b=wp.empty(n, dtype=wp.float64), x=wp.empty(n, dtype=wp.float64)))
        n = levels[0]['n']
        levels[0]['b'] = wp.array(read_array(f, '<f8', n))
        expected = read_array(f, '<f8', n)
        if f.read(1) or levels[-1]['children'].size or not np.any(expected):
            raise ValueError('invalid end of fixture')
    for level, coarse in zip(levels, levels[1:]):
        red, nc = level['red'], coarse['n']
        children = level.pop('children')
        order = children[children >= 0]
        if children.size % nc or not 1 <= children.size//nc <= 16 or children.min() < -1 or not np.array_equal(np.sort(order), np.arange(red)):
            raise ValueError('invalid aggregate map')
        parent = np.empty(red, dtype=np.int32)
        parent[order] = np.flatnonzero(children >= 0) % nc
        level.update(kids=wp.array(children), slots=children.size//nc, parent=wp.array(parent),
                     r=wp.empty(max(1, red), dtype=wp.float64))
    return levels, pairs, expected


def cycle(levels, depth, pairs):
    level = levels[depth]
    n, red = level['n'], level['red']
    relax, residual = level['ops']
    args = [level[k] for k in ('links', 'fields', 'b', 'x')]
    if red:
        wp.launch(relax, dim=red, inputs=[*args, 0, 1])
    if depth+1 < len(levels):
        coarse = levels[depth+1]
        if n > red:
            wp.launch(relax, dim=n-red, inputs=[*args, red, 0])
        if red:
            wp.launch(residual, dim=red, inputs=[*args, level['r']])
        wp.launch(gather, dim=coarse['n'], inputs=[level['kids'], level['r'], coarse['b'], level['slots']])
        cycle(levels, depth+1, pairs)
        if red:
            wp.launch(prolong, dim=red, inputs=[level['parent'], coarse['x'], level['x'], level['gain']])
        pairs = 1
    for _ in range(pairs):
        if n > red:
            wp.launch(relax, dim=n-red, inputs=[*args, red, 0])
        if red:
            wp.launch(relax, dim=red, inputs=[*args, 0, 0])


def measure(path, repeat):
    with wp.ScopedDevice('cuda:0'):
        levels, pairs, expected = load(path)
        begin = wp.Event(enable_timing=True)
        end = wp.Event(enable_timing=True)
        cycle(levels, 0, pairs)
        wp.synchronize_device()
        with wp.ScopedCapture() as capture:
            cycle(levels, 0, pairs)
        samples = []
        for i in range(repeat+1):
            wp.synchronize_device()
            start = perf_counter_ns()
            wp.record_event(begin)
            wp.capture_launch(capture.graph)
            wp.record_event(end)
            wp.synchronize_device()
            elapsed = perf_counter_ns()-start
            values = levels[0]['x'].numpy()
            if i == 0:
                first = values.copy()
                difference = np.abs(first-expected).max()
                relative = difference / np.abs(expected).max()
                if not relative <= 1.e-12:
                    raise RuntimeError(f'relative infinity error {relative}')
            elif not np.array_equal(first.view('u8'), values.view('u8')):
                raise RuntimeError('replay changed correction')
            samples.append(dict(round=i, wall_ns=elapsed, gpu_ns=1.e6*wp.get_event_elapsed_time(begin, end)))
    with path.open('rb') as f:
        checksum = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(fixture_sha256=checksum, levels=[s['n'] for s in levels], max_abs=float(difference),
                relative_inf=float(relative), different=int(np.count_nonzero(first.view('u8') != expected.view('u8'))),
                warp=wp.__version__, adapter=wp.get_device('cuda:0').name, graph=True,
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), samples=samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeat', type=int, default=20)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('expected a positive repeat count')
    report = measure(args.fixture, args.repeat)
    args.output.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n')
