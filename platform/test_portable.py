# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise file-backed checked Rust plans, graph capture and rollback."""
import os
from typing import Any
import numpy as np
import warp as wp


@wp.func
def times_two(x: wp.float64):
    return wp.float64(2.0) * x


@wp.kernel(enable_backward=False)
def scale(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = times_two(x[i])


@wp.kernel
def add(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i] + wp.float64(3.0)


@wp.kernel
def shift(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i + 1]


@wp.kernel
def duplicate(a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = wp.tid()
    b[i] = a[i] + a[i]


@wp.kernel
def logarithms(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = wp.log(x[i]) + wp.log2(x[i]) + wp.acos(x[i])


def main():
    wp.init()
    device = wp.get_device(os.getenv("GPU_EXECUTION_DEVICE", "cpu"))
    n = 513
    values = np.arange(n, dtype=np.float64)
    for dtype in (np.float32, np.float64, np.float32):
        a = wp.array(values.astype(dtype), device=device)
        b = wp.zeros_like(a)
        wp.launch(duplicate, n, inputs=[a, b], device=device)
        assert b.numpy().dtype == dtype
        np.testing.assert_array_equal(b.numpy(), values * 2)
    fraction = np.linspace(0.125, 1.0, n, dtype=np.float32)
    a = wp.array(fraction, device=device)
    b = wp.zeros_like(a)
    wp.launch(logarithms, n, inputs=[a, b], device=device)
    expected = np.log(fraction) + np.log2(fraction) + np.arccos(fraction)
    np.testing.assert_allclose(b.numpy(), expected, rtol=2e-6, atol=5e-7)
    x = wp.array(values.copy(), device=device)
    y, z = wp.zeros_like(x), wp.zeros_like(x)
    assert scale.translation_id and scale.execution_mode == "checked_parallel"
    stream = wp.Stream(device=device)
    assert str(wp.get_stream(device).device) == str(device)
    begin = wp.Event(device=device, enable_timing=True)
    end = wp.Event(device=device, enable_timing=True)
    wp.record_event(event=begin)
    stream.wait_event(begin)
    transferred = wp.zeros_like(x)
    wp.copy(transferred, x, stream=stream)
    stream.record_event(end)
    wp.synchronize_event(end)
    assert end.is_complete and wp.get_event_elapsed_time(begin, end, synchronize=False) >= 0
    np.testing.assert_array_equal(transferred.numpy(), values)
    y.zero_()
    assert wp.get_mempool_used_mem_high(device) >= wp.get_mempool_used_mem_current(device) >= 3*n*8
    assert wp.get_mempool_release_threshold(device) >= 0
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(scale, n, inputs=[x, y], device=device)
        wp.launch(add, n, inputs=[y, z], device=device)
    graph = capture.graph
    assert graph.fused_pairs == int(os.getenv("GPU_EXECUTION_FUSION") != "0"), graph.fused_pairs
    np.testing.assert_array_equal(y.numpy(), np.zeros_like(values))
    for _ in range(4):
        wp.capture_launch(graph)
        np.testing.assert_array_equal(y.numpy(), values * 2)
        np.testing.assert_array_equal(z.numpy(), values * 2 + 3)
        y.zero_()
        z.zero_()
    wp.start_kernel_trace(device=device)
    wp.capture_launch(graph)
    assert [r["name"] for r in wp.stop_kernel_trace()] == ["scale", "add"]
    np.testing.assert_array_equal(z.numpy(), values * 2 + 3)
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(scale, n, inputs=[x, y], device=device)
        wp.launch(add, n, inputs=[y, x], device=device)
    assert capture.graph.fused_pairs == 0
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(scale, n, inputs=[x, y], device=device)
        wp.launch(shift, n, inputs=[y, z], device=device)
    assert capture.graph.fused_pairs == 0
    z.zero_()
    try:
        wp.capture_launch(capture.graph)
    except ValueError as error:
        assert "outside" in str(error), error
    else:
        raise AssertionError("out-of-range access accepted")
    np.testing.assert_array_equal(z.numpy(), np.zeros_like(values))
    if os.environ.get("GPU_EXECUTION_MEMORY_MIB") == "4":
        try:
            wp.zeros(600_000, dtype=wp.float64, device=device)
        except ValueError as error:
            assert "budget exceeded" in str(error)
        else:
            raise AssertionError("allocation exceeded the session budget")
        assert wp.zeros_like(y).numpy().size == n
    print("Portable graph checks passed", device)


if __name__ == "__main__":
    main()
