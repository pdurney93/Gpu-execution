# SPDX-License-Identifier: AGPL-3.0-only
"""Measure a replayed FP64 graph using the native Rust wheel."""
import argparse
import json
import os
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from test_portable import add, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    if args.size < 1 or args.repeats < 3:
        parser.error("need a positive size and at least three samples")
    wp.init()
    device = wp.get_device()
    values = np.arange(args.size, dtype=np.float64)
    src = wp.array(values.copy(), device=device)
    intermediate, out = wp.zeros_like(src), wp.zeros_like(src)
    with wp.ScopedCapture(device=device) as cap:
        wp.launch(scale, args.size, inputs=[src, intermediate], device=device)
        wp.launch(add, args.size, inputs=[intermediate, out], device=device)
    graph = cap.graph
    assert graph.fused_pairs == int(os.getenv("GPU_EXECUTION_FUSION") != "0")
    for _ in range(3):
        wp.capture_launch(graph)
    wp.synchronize_device(device)
    before = wp.device_stats(device)
    samples = []
    for _ in range(args.repeats):
        start = perf_counter()
        wp.capture_launch(graph)
        wp.synchronize_device(device)
        samples.append(perf_counter() - start)
    after = wp.device_stats(device)
    np.testing.assert_array_equal(intermediate.numpy(), values * 2)
    np.testing.assert_array_equal(out.numpy(), values * 2 + 3)
    print(json.dumps(dict(device=str(device), size=args.size, fused_pairs=graph.fused_pairs,
                          structured=os.getenv("GPU_EXECUTION_STRUCTURED_SHADER", "default"),
                          dispatches=after["dispatches"] - before["dispatches"],
                          bytes_growth=after["allocated_bytes"] - before["allocated_bytes"],
                          median_seconds=median(samples), samples=samples)))


if __name__ == "__main__":
    main()
