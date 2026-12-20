# SPDX-License-Identifier: AGPL-3.0-only
"""Isolate host replay latency and the cost of one exact checked alias."""
import json
import sys
import time

import numpy as np
import warp as wp

wp.init()


@wp.kernel
def advance(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
            c: wp.array(dtype=wp.float64), d: wp.array(dtype=wp.float64),
            e: wp.array(dtype=wp.float64), f: wp.array(dtype=wp.float64),
            alpha: wp.float64, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] += alpha * (a[i] + b[i] + c[i] + d[i] + e[i] + f[i])


@wp.kernel
def scatter(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
            rows: wp.array(dtype=int), peer: int):
    i = wp.tid()
    j = rows[i] % b.shape[0]
    b[j] = wp.float64(i + 1)
    if peer != 0:
        b[j] += a[i]
    else:
        b[j] += a[j]


def run(device, kernel, params, out, items, steps, expected):
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(kernel, items, inputs=params, device=device)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    before = wp.device_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    elapsed = time.perf_counter() - start
    after = wp.device_stats(device)
    np.testing.assert_array_equal(out.numpy(), expected)
    counters = {k: after[k] - before[k] for k in after if k not in ("allocated_bytes", "peak_bytes")}
    print(json.dumps(dict(mode=kernel.execution_mode, device=device, items=items, steps=steps,
                          elapsed=elapsed, peak_bytes=after["peak_bytes"], counters=counters),
                     allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    target = sys.argv[1]
    if target == "cpu":
        result = wp.zeros(1, dtype=wp.float64, device=target)
        fields = [wp.array([float(i)], dtype=wp.float64, device=target) for i in range(1, 7)]
        run(target, advance, fields + [wp.float64(.5), result], result, 1, 30000, [30001 * 10.5])
    n = 100003
    indices = np.arange(n, dtype=np.int32)[::-1].copy()
    array = wp.zeros(n, dtype=wp.float64, device=target)
    order = wp.array(indices, dtype=int, device=target)
    run(target, scatter, [array, array, order, 0], array, n, 3, 2 * (indices + 1))
