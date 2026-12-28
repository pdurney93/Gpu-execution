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
def gather_five(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                c: wp.array(dtype=wp.float64), d: wp.array(dtype=wp.float64),
                e: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = a[i] + b[i] * c[i] - d[i] + e[i]


@wp.kernel
def permute_output(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[out.shape[0] - 1 - i] = x[i]


@wp.kernel
def sparse_output(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if i % 2 == 0:
        out[i] = x[i]


def check_window_replay(device):
    values = np.arange(516, dtype=np.float64)
    root = wp.array(values.copy(), device=device)
    view = root[1:514]
    result = wp.zeros_like(view)
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(scale, 513, inputs=[view, result], device=device)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(result.numpy(), 2 * values[1:514])
    before = wp.device_stats(device)["d2d_bytes"]
    wp.capture_launch(capture.graph)
    if str(device).startswith("vulkan:") and "GPU_EXECUTION_STRUCTURED_SHADER" not in os.environ:
        assert wp.device_stats(device)["d2d_bytes"] - before < 513 * 8

    # A write through another view, a reshape, or the child itself must
    # be observed by exactly the same captured command.
    root[2:5].fill_(7.)
    values[2:5] = 7.
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(result.numpy(), 2 * values[1:514])
    root.reshape((2, 258)).fill_(6.)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(result.numpy(), np.full(513, 12.))
    check_structured_launch(add, 513, [view, view], device)
    with np.testing.assert_raises(ValueError):
        wp.launch(shift, 513, inputs=[view, view], device=device)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(result.numpy(), np.full(513, 18.))
    np.testing.assert_array_equal(root.numpy()[1:514], np.full(513, 9.))


def check_input_bindings(device):
    # The first four immutable FP64 inputs can be bound directly. The
    # fifth still uses the packed bank. Rebind all slots on the second run.
    values = [np.arange(513, dtype=np.float64) + j for j in range(5)]
    inputs = [wp.array(value.copy(), device=device) for value in values]
    out = wp.zeros_like(inputs[0])
    for order in ([0, 1, 2, 3, 4], [4, 2, 3, 0, 1]):
        a, b, c, d, e = [values[j] for j in order]
        check_structured_launch(gather_five, 513, [inputs[j] for j in order] + [out], device)
        np.testing.assert_array_equal(out.numpy(), a + b * c - d + e)
    short = wp.zeros(512, dtype=wp.float64, device=device)
    before = out.numpy().copy()
    with np.testing.assert_raises(ValueError):
        wp.launch(gather_five, 513, inputs=[short, *inputs[1:], out], device=device)
    np.testing.assert_array_equal(out.numpy(), before)
    # A permutation is valid but cannot claim the per-lane overwrite path.
    wp.launch(permute_output, 513, inputs=[inputs[0], out], device=device)
    expected = values[0][::-1].copy()
    np.testing.assert_array_equal(out.numpy(), expected)
    wp.launch(sparse_output, 513, inputs=[inputs[1], out], device=device)
    expected[::2] = values[1][::2]
    np.testing.assert_array_equal(out.numpy(), expected)


@wp.kernel
def partial_energy(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    tid = wp.tid()
    begin = tid * 256
    end = wp.min(begin + 256, x.shape[0])
    total = wp.float64(0.)
    for i in range(begin, end):
        value = x[i] + x[i] * x[i]
        total += value * value + x[i]
    out[tid] = total


@wp.kernel
def partial_sum(x: wp.array(dtype=wp.float64), count: int, out: wp.array(dtype=wp.float64)):
    tid = wp.tid()
    begin = tid * 256
    end = wp.min(begin + 256, count)
    total = wp.float64(0.)
    for i in range(begin, end):
        total += x[i]
    out[tid] = total


@wp.kernel
def grid_power(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    col = i % 257
    left = x[i]
    right = x[i]
    if col > 0:
        left = x[i - 1]
    if col < 256 and i + 1 < x.shape[0]:
        right = x[i + 1]
    out[i] = (wp.pow(left, wp.float64(3.0))
              + wp.pow(wp.abs(right), wp.float64(7.0) / wp.float64(3.0)))


def check_structured_launch(kernel, dim, inputs, device):
    wp.start_kernel_trace(device=device)
    wp.launch(kernel, dim=dim, inputs=inputs, device=device)
    row, = wp.stop_kernel_trace()
    if row["backend"] == "vulkan" and "GPU_EXECUTION_STRUCTURED_SHADER" not in os.environ:
        assert row["execution_path"] == "compiled_device_structured", row
        assert "retry_from" not in row, row


def check_grid_power(device):
    # Uneven final row and one extra worker in the first completion counter.
    indices = np.arange(65_537)
    values = (indices % 17 - 8).astype(np.float64)
    x = wp.array(values.copy(), device=device)
    out = wp.zeros_like(x)
    check_structured_launch(grid_power, len(values), [x, out], device)
    left = np.where(indices % 257 == 0, values, np.roll(values, 1))
    right = np.where(indices % 257 == 256, values, np.roll(values, -1))
    right[-1] = values[-1]
    np.testing.assert_allclose(out.numpy(), left ** 3 + np.abs(right) ** (7 / 3),
                               rtol=1e-12, atol=1e-12)
    short = wp.zeros(len(values) - 1, dtype=wp.float64, device=device)
    try:
        wp.launch(grid_power, len(values), inputs=[x, short], device=device)
    except ValueError as error:
        assert "outside" in str(error), error
    else:
        raise AssertionError("out-of-range grid result accepted")
    np.testing.assert_array_equal(short.numpy(), np.zeros(len(values) - 1))


def check_chunked_loop(device):
    values = np.arange(513, dtype=np.float64) % 13
    x = wp.array(values.copy(), device=device)
    out = wp.zeros(3, dtype=wp.float64, device=device)
    check_structured_launch(partial_energy, 3, [x, out], device)
    expected = (values + values * values) ** 2 + values
    np.testing.assert_array_equal(out.numpy(), np.add.reduceat(expected, [0, 256, 512]))
    check_structured_launch(partial_sum, 3, [x, 511, out], device)
    np.testing.assert_array_equal(out.numpy(), [values[:256].sum(), values[256:511].sum(), 0.])
    # A partial workgroup, an empty chunk and cancellation-sensitive terms.
    terms = np.resize(np.array([1.e18, 1., -1.e18, 3.]), 32 * 256 + 141)
    source = wp.array(terms.copy(), device=device)
    totals = wp.zeros(34, dtype=wp.float64, device=device)
    check_structured_launch(partial_sum, 34, [source, len(terms), totals], device)
    expected = []
    for start in range(0, 34 * 256, 256):
        total = 0.
        for term in terms[start:start + 256]:
            total += term
        expected.append(total)
    np.testing.assert_array_equal(totals.numpy(), expected)
    # An out-of-range store by the last worker must discard earlier writes.
    short = wp.zeros(2, dtype=wp.float64, device=device)
    try:
        wp.launch(partial_energy, dim=3, inputs=[x, short], device=device)
    except ValueError as error:
        assert "outside" in str(error), error
    else:
        raise AssertionError("out-of-range partial result accepted")
    np.testing.assert_array_equal(short.numpy(), np.zeros(2))


@wp.kernel
def duplicate(a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = wp.tid()
    b[i] = a[i] + a[i]


@wp.kernel
def logarithms(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = wp.log(x[i]) + wp.log2(x[i]) + wp.acos(x[i])


@wp.kernel
def block_sums(values: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.float64)):
    i = wp.tid()
    block = i // 32
    wp.tile_store(result, wp.tile_sum(wp.tile(values[i])), offset=block)


@wp.kernel
def partials(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), lanes: int):
    i = wp.tid()
    group = i // lanes
    value = x[i]
    if lanes == 1:
        out[group] = value
    else:
        wp.tile_store(out, wp.tile_sum(wp.tile(value)), offset=group)


@wp.kernel
def select_even(indices: wp.array(dtype=wp.int32), doubled: wp.array(dtype=wp.int32)):
    i = wp.tid()
    doubled[i] = 2 * i
    if i % 2 == 0:
        slot = wp.atomic_add(indices, 0, 1)
        indices[slot + 1] = i


@wp.kernel
def mark_bits(bits: wp.array(dtype=wp.uint32)):
    i = wp.tid()
    wp.atomic_or(bits, i // 32, wp.uint32(1) << wp.uint32(i % 32))


@wp.kernel
def finite_shift(x: wp.array(dtype=Any), out: wp.array(dtype=Any), offset: wp.vec2d):
    i = wp.tid()
    v = wp.float64(x[i])
    if wp.isinf(v):
        v = offset[0]
    out[i] = v + offset[1]


def make_step(delta):
    @wp.kernel
    def step(values: wp.array(dtype=wp.int32)):
        i = wp.tid()
        values[i] = values[i] + wp.static(delta)
    return step


step_two = make_step(2)
step_five = make_step(5)


@wp.struct
class State:
    field: wp.array(dtype=wp.float64)


@wp.kernel
def save_state(state: State, handle: wp.array(dtype=State)):
    i = wp.tid()
    if i == 0:
        handle[0] = state


@wp.kernel
def read_state(handle: wp.array(dtype=State), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    state = handle[0]
    out[i] = state.field[i]


def check_layouts(device):
    for dtype in (np.float64, np.float32, np.int32):
        source = np.arange(128, dtype=dtype)[::-2]
        dest = wp.zeros(64, dtype=dtype, device=device)
        dest.assign(source)
        expected = source.copy()
        source.fill(0)
        np.testing.assert_array_equal(dest.numpy(), expected)
        with np.testing.assert_raises(ValueError):
            dest.assign(np.arange(65, dtype=dtype))
        np.testing.assert_array_equal(dest.numpy(), expected)

    values = np.arange(64, dtype=np.float64)
    x = wp.array(values.copy(), device=device)
    sums = wp.zeros(2, dtype=wp.float64, device=device)
    wp.launch(block_sums, 64, inputs=[x, sums], block_dim=32, device=device)
    np.testing.assert_array_equal(sums.numpy(), values.reshape(2, 32).sum(axis=1))
    with np.testing.assert_raises(ValueError):
        wp.launch(block_sums, 63, inputs=[x, sums], device=device)

    for lanes in (1, 32):
        result = wp.zeros(64 // lanes, dtype=wp.float64, device=device)
        wp.launch(partials, 64, inputs=[x, result, lanes], block_dim=32, device=device)
        np.testing.assert_array_equal(result.numpy(), values.reshape(-1, lanes).sum(axis=1))
    with np.testing.assert_raises(ValueError):
        wp.launch(partials, 64, inputs=[x, sums, 32], block_dim=16, device=device)

    doubled = wp.zeros(8, dtype=wp.int32, device=device)
    small = wp.zeros(2, dtype=wp.int32, device=device)
    with np.testing.assert_raises(ValueError):
        wp.launch(select_even, 8, inputs=[small, doubled], device=device)
    np.testing.assert_array_equal(doubled.numpy(), np.zeros(8))
    indices = wp.zeros(5, dtype=wp.int32, device=device)
    wp.launch(select_even, 8, inputs=[indices, doubled], device=device)
    np.testing.assert_array_equal(indices.numpy(), [4, 0, 2, 4, 6])
    for kernel in (step_two, step_five):
        wp.launch(kernel, 8, inputs=[doubled], device=device)
    np.testing.assert_array_equal(doubled.numpy(), 2 * np.arange(8) + 7)

    bits = wp.zeros(2, dtype=wp.uint32, device=device)
    wp.launch(mark_bits, 35, inputs=[bits], device=device)
    np.testing.assert_array_equal(bits.numpy(), [0xffffffff, 7])
    for dtype in (np.float32, np.float64):
        inp = wp.array(np.array([2, np.inf, -np.inf, np.nan], dtype=dtype), device=device)
        out = wp.zeros(4, dtype=wp.float64, device=device)
        wp.launch(finite_shift, 4, inputs=[inp, out, [7., 3.]], device=device)
        np.testing.assert_array_equal(out.numpy(), [5., 10., 10., np.nan])

    state = State()
    state.field = x
    handle = wp.empty(1, dtype=State, device=device)
    output = wp.zeros_like(x)
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(save_state, 1, inputs=[state, handle], device=device)
        wp.launch(read_state, 64, inputs=[handle, output], device=device)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(output.numpy(), values)


def main():
    wp.init()
    device = wp.get_device(os.getenv("GPU_EXECUTION_DEVICE", "cpu"))
    check_window_replay(device)
    check_input_bindings(device)
    check_chunked_loop(device)
    check_grid_power(device)
    check_layouts(device)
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
