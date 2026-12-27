# SPDX-License-Identifier: AGPL-3.0-only
"""Measure direct and recorded launches of a generated FP64 kernel."""
import argparse
import json
import os
import statistics
import time

import numpy as np
import warp as wp


def flux(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    raise AssertionError("The generated kernel must run on the selected device")


SOURCE = """def flux(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i] * x[i] + wp.float64(2.0) * x[i]
"""


def benchmark(device, size, repeats, batch):
    values = np.linspace(0.125, 2.0, size)
    kernel = wp.Kernel(flux, key="flux", module=wp.get_module("benchmark"), source=SOURCE)
    x = wp.array(values, dtype=wp.float64, device=device, requires_grad=True)
    y = wp.zeros_like(x)
    seed = wp.array(np.ones(size), dtype=wp.float64, device=device)
    results = []
    for reverse in (False, True):
        kwargs = dict(dim=size, device=device, inputs=[x, y])
        if reverse:
            kwargs.update(adjoint=True, adj_inputs=[x.grad, seed])
        for recorded in (False, True):
            def direct():
                wp.launch(kernel, **kwargs)

            run = wp.launch(kernel, record_cmd=True, **kwargs).launch if recorded else direct
            x.grad.zero_()
            run()
            wp.synchronize_device(device)
            samples = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                for _ in range(batch):
                    run()
                wp.synchronize_device(device)
                samples.append((time.perf_counter_ns() - start) / (batch * 1000))
            if reverse:
                np.testing.assert_allclose(x.grad.numpy(), (1 + repeats * batch) * (2 * values + 2))
                np.testing.assert_array_equal(seed.numpy(), np.ones(size))
            else:
                np.testing.assert_allclose(y.numpy(), values * values + 2 * values)
            results.append(dict(size=size, adjoint=reverse, recorded=recorded,
                                median_us=statistics.median(samples), samples_us=samples))
    return results


def cascade(x: wp.array(dtype=wp.float64)):
    raise AssertionError("The chain must run through the checked evaluator")


def ordered(size, repeats):
    source = """def cascade(x: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x[i + 1] = x[i] + wp.float64(1.0)
"""
    kernel = wp.Kernel(cascade, key="cascade", module=wp.get_module("ordered"), source=source)
    x = wp.zeros(size + 1, dtype=wp.float64, device="cpu")
    command = wp.launch(kernel, dim=size, inputs=[x], device="cpu", record_cmd=True)
    samples = []
    previous = os.environ.get("GPU_EXECUTION_CPU_ORDERED")
    os.environ["GPU_EXECUTION_CPU_ORDERED"] = "1"
    try:
        command.launch()
        for _ in range(repeats):
            start = time.perf_counter_ns()
            command.launch()
            wp.synchronize_device("cpu")
            samples.append((time.perf_counter_ns() - start) / 1000)
    finally:
        if previous is None:
            del os.environ["GPU_EXECUTION_CPU_ORDERED"]
        else:
            os.environ["GPU_EXECUTION_CPU_ORDERED"] = previous
    np.testing.assert_array_equal(x.numpy(), np.arange(size + 1))
    return dict(size=size, median_us=statistics.median(samples), samples_us=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 2048])
    parser.add_argument("--ordered-sizes", nargs="+", type=int, default=[],
                        help="Also time a dependent CPU chain for each length")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch", type=int, default=10)
    args = parser.parse_args()
    if args.ordered_sizes and args.device != "cpu":
        parser.error("ordered chains require --device cpu")
    if min(args.repeats, args.batch, *args.sizes, *args.ordered_sizes) < 1:
        parser.error("sizes, repeats and batch must be positive")
    wp.init()
    rows = [row for n in args.sizes for row in benchmark(args.device, n, args.repeats, args.batch)]
    chains = [ordered(n, args.repeats) for n in args.ordered_sizes]
    print(json.dumps(dict(device=args.device, batch=args.batch, results=rows, ordered=chains), indent=2))
