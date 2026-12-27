# SPDX-License-Identifier: AGPL-3.0-only
"""Run in a separate interpreter for each implementation under test."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import warp as wp


@wp.kernel
def route32(q: wp.array(dtype=wp.float32), fraction: wp.array(dtype=wp.float32),
            count: int, out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    left = (i + count - 1) % count
    out[i] = (q[i] - q[i] * fraction[i]) + q[left] * fraction[left]


@wp.kernel
def route64(q: wp.array(dtype=wp.float64), fraction: wp.array(dtype=wp.float64),
            count: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    left = (i + count - 1) % count
    out[i] = (q[i] - q[i] * fraction[i]) + q[left] * fraction[left]


@wp.kernel
def relax(q: wp.array(dtype=wp.float64), rhs: wp.array(dtype=wp.float64),
          count: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    l = (i + count - 1) % count
    r = (i + 1) % count
    out[i] = (rhs[i] + (q[l] + q[r])) * wp.float64(0.25)


def run(device, seed, size, steps):
    rng = np.random.default_rng(seed)
    results = {}
    for dtype, kernel, tolerance in ((np.float32, route32, 4e-5), (np.float64, route64, 2e-12)):
        initial = rng.random(size).astype(dtype)
        fractions = rng.uniform(0.01, 0.98, size).astype(dtype)
        initial[::4] = 0
        fractions[::4] = 0
        fractions[1::4] = 1
        state = wp.array(initial.copy(), device=device)
        rates = wp.array(fractions, device=device)
        target = wp.zeros_like(state)
        backup = wp.clone(state)
        expected = initial
        checkpoints = []
        for tick in range(steps):
            if tick == steps // 2:
                wp.copy(backup, state)
                wp.launch(kernel, size, inputs=[state, rates, size, target], device=device)
                state.zero_()
                wp.copy(state, backup)
                np.testing.assert_array_equal(state.numpy(), backup.numpy())
            wp.launch(kernel, size, inputs=[state, rates, size, target], device=device)
            state, target = target, state
            flux = expected * fractions
            expected = (expected - flux) + np.roll(flux, 1)
            if tick in (0, steps // 2, steps - 1):
                actual = state.numpy().copy()
                if not np.isfinite(actual).all() or actual.min() < 0:
                    raise ValueError("invalid water depth")
                if tick == 0 and (not np.all(actual[::4][1:] > 0) or np.any(actual[1::4] != 0)):
                    raise ValueError("wetting and drying front mismatch")
                np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
                np.testing.assert_allclose(actual.sum(dtype=np.float64), initial.sum(dtype=np.float64),
                                           rtol=tolerance, atol=0)
                checkpoints.append(actual)
        results[dtype.__name__] = np.stack(checkpoints)
    # Jacobi iteration for a strictly diagonally dominant periodic system.
    rhs = rng.standard_normal(size)
    field = wp.array(rhs, device=device)
    state = wp.zeros_like(field)
    target = wp.zeros_like(field)
    history = []
    for iteration in range(64):
        wp.launch(relax, size, inputs=[state, field, size, target], device=device)
        state, target = target, state
        x = state.numpy().copy()
        residual = rhs - (4 * x - np.roll(x, 1) - np.roll(x, -1))
        history.append(np.linalg.norm(residual, ord=np.inf))
        if history[-1] <= 1e-10:
            break
    if not np.isfinite(history).all() or history[-1] > 1e-10 or np.any(np.diff(history) > 1e-12):
        raise ValueError("residual failed to converge")
    results["residual"] = np.asarray(history)
    results["heads"] = x
    wp.synchronize_device(device)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("device")
    parser.add_argument("seed", type=int)
    parser.add_argument("size", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("repeat", type=int)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    native = "Rust" in getattr(wp, "__implementation__", "")
    if native == args.reference:
        raise RuntimeError("wrong Warp implementation for the selected role")
    if args.reference and (args.device != "cpu" or wp.__version__ != "1.17.0"):
        raise RuntimeError("use a separate warp-lang 1.17.0 CPU environment")
    wp.init()
    device = wp.get_device(args.device)
    timings, memory = [], []
    for index in range(args.repeat):
        if native and index == 0:
            wp.start_kernel_trace(device=device)
        start = time.perf_counter()
        result = run(device, args.seed, args.size, args.steps)
        timings.append(time.perf_counter() - start)
        if native:
            if index == 0:
                trace = wp.stop_kernel_trace()
            memory.append(wp.device_stats(device))
        if index == 0:
            first = result
        else:
            for name in first:
                np.testing.assert_array_equal(first[name], result[name])
    report = {"seconds": timings, "version": wp.__version__}
    if native:
        report.update(trace=trace, memory=memory)
    args.folder.mkdir()
    np.savez(args.folder / "fields.npz", **first)
    (args.folder / "execution.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
