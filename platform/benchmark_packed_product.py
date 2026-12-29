# SPDX-License-Identifier: AGPL-3.0-only
"""CUDA graph control for the same FP64ELL1 file as the Rust packed_stencil example."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import warp as wp


def make_action(width):
    @wp.kernel(enable_backward=False)
    def action(order: wp.array(dtype=wp.int32), links: wp.array(dtype=wp.int32),
               fields: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
               out: wp.array(dtype=wp.float64), v: wp.array(dtype=wp.float64),
               partial: wp.array(dtype=wp.float64)):
        i = wp.tid()
        n = order.shape[0]
        term = wp.float64(0.)
        if i < n:
            t = order[i]
            h = x[t]
            a = wp.float64(0.)
            for k in range(wp.static(width)):
                slot = k*n + t
                j = links[slot]
                if j != -1:
                    weight = fields[slot]
                    a += weight*h
                    if j >= 0:
                        a -= weight*x[j]
            y = (a + fields[wp.static(width)*n+t]*h) / fields[wp.static(width+1)*n+t]
            out[i] = y
            term = y*v[i]
        wp.tile_store(partial, wp.tile_sum(wp.tile(term)), offset=i//256)

    return action


@wp.kernel(enable_backward=False)
def finish(partial: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.float64)):
    i = wp.tid()
    total = wp.float64(0.)
    for k in range(i, partial.shape[0], 256):
        total += partial[k]
    wp.tile_store(result, wp.tile_sum(wp.tile(total)), offset=0)


def read_fixture(path):
    with path.open('rb') as f:
        if f.read(8) != b'FP64ELL1':
            raise ValueError('expected FP64ELL1')
        n, k = map(int, np.fromfile(f, '<u4', 2))
        if not (1 <= k <= 16 and 1 <= n <= 16777216) or path.stat().st_size != 24 + n*(44+12*k):
            raise ValueError('incorrect dimensions or size')
        order = np.fromfile(f, '<i4', n)
        links = np.fromfile(f, '<i4', n*k)
        if not np.array_equal(np.sort(order), np.arange(n)) or links.min() < -2 or links.max() >= n:
            raise ValueError('invalid stencil index')
        fields = np.fromfile(f, '<f8', n*(k+2))
        x, v, expected = [np.fromfile(f, '<f8', n) for _ in range(3)]
        dot = np.fromfile(f, '<f8', 1)
        if np.any(fields[-n:] == 0) or any(not np.isfinite(t).all() for t in (fields, x, v, expected, dot)):
            raise ValueError('invalid numerical input')
        return n, k, order, links, fields, x, v, expected, dot


def measure(path, repetitions):
    n, k, order, links, fields, x, v, expected, dot = read_fixture(path)
    device = wp.get_device('cuda:0')
    with wp.ScopedDevice(device):
        tiles = (n+255)//256
        out = wp.empty(n, dtype=wp.float64)
        partial = wp.empty(tiles, dtype=wp.float64)
        scalar = wp.empty(1, dtype=wp.float64)
        args = [wp.array(order), wp.array(links), wp.array(fields), wp.array(x), out, wp.array(v), partial]
        action = make_action(k)

        def launch():
            wp.launch(action, dim=tiles*256, inputs=args, block_dim=256)
            wp.launch(finish, dim=256, inputs=[partial, scalar], block_dim=256)

        begin = wp.Event(enable_timing=True)
        end = wp.Event(enable_timing=True)
        launch()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as capture:
            launch()
        samples = []
        for i in range(repetitions+1):
            wp.synchronize_device(device)
            start = perf_counter_ns()
            wp.record_event(begin)
            wp.capture_launch(capture.graph)
            wp.record_event(end)
            wp.synchronize_device(device)
            elapsed = perf_counter_ns()-start
            values, result = out.numpy(), scalar.numpy()
            if not np.array_equal(expected.view('u8'), values.view('u8')):
                raise RuntimeError(f'row mismatch, maximum absolute error {np.max(np.abs(expected-values))}')
            if not np.array_equal(dot.view('u8'), result.view('u8')):
                raise RuntimeError(f'dot mismatch, expected {dot} got {result}')
            samples.append(dict(round=i, wall_ns=elapsed, gpu_ns=1.e6*wp.get_event_elapsed_time(begin, end)))
    with path.open('rb') as f:
        checksum = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(fixture_sha256=checksum, n=n, width=k, bitwise=True, product=float(dot[0]),
                warp=wp.__version__, adapter=device.name, graph=True, dispatches=2,
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                samples=samples)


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
