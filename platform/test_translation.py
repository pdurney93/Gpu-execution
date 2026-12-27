# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise checked Warp features on the installed CPU or Vulkan bridge."""
import os
from typing import Any

import numpy as np
import warp as wp

WP_FLOAT = wp.float32 if os.getenv("WARP_FLOAT") == "f32" else wp.float64
IS_SINGLE = wp.constant(int(WP_FLOAT is wp.float32))
EPSILON = 2.0**-23 if WP_FLOAT == wp.float32 else 2.0**-52


@wp.func
def save_sum(x: wp.float64, dst: wp.array(dtype=wp.float64), slot: int, width: int):
    if width == 1:
        dst[slot] = x
    else:
        wp.tile_store(dst, wp.tile_sum(wp.tile(x)), offset=slot)


@wp.kernel
def partials(src: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), lanes: int):
    i = wp.tid()
    save_sum(src[i], out, i // lanes, lanes)


@wp.kernel
def math_ops(src: wp.array(dtype=wp.float64), out: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    x = src[i]
    out[i, 0] = wp.atan(x)
    out[i, 1] = wp.tan(x)
    out[i, 2] = wp.tanh(x)
    out[i, 3] = wp.cbrt(x)
    out[i, 4] = wp.cos(x)


@wp.kernel
def select_array(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64)):
    i = wp.tid()
    flag = i == 0
    selected = wp.where(flag, a, b)
    flag = not flag
    selected[i] = selected[i] + wp.float64(1.0)


@wp.func
def convert(x: wp.array(dtype=Any), i: int):
    return wp.float64(x.dtype(x[i]))


@wp.kernel
def flags(src: wp.array2d(dtype=wp.float64), status: wp.array(dtype=int),
          values: wp.array(dtype=WP_FLOAT), out: wp.array2d(dtype=wp.float64)):
    if status[0] != 0:
        return
    j, i = wp.tid()
    if src[j, i] < 0.0:
        wp.atomic_max(status, 0, 7)
        return
    factor = wp.float64(wp.static(2.0 * EPSILON))
    out[j, i] = convert(values, i) + wp.float64(IS_SINGLE) + factor


@wp.kernel
def wide_scatter(src: wp.array(dtype=wp.int64), keys: wp.array(dtype=int),
                 seed: wp.uint64, delta: wp.int64, out: wp.array(dtype=wp.uint64),
                 counts: wp.array(dtype=wp.int64), floats: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x = src[i] + delta
    if x < wp.int64(0):
        x = x - wp.int64(i)
    key = wp.uint64(x) ^ seed
    z = (key ^ (key >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    out[i] = z
    floats[i] = wp.cast(wp.cast(floats[i], wp.uint64) + wp.uint64(1), wp.float64)
    if counts.shape[0] != 0:
        wp.atomic_add(counts, keys[i], x)
        wp.atomic_max(counts, 3, x)


@wp.kernel
def reduce_blocks(src: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), width: int):
    i = wp.tid()
    wp.tile_store(out, wp.tile_max(wp.tile(src[i])), offset=i // width)


@wp.kernel
def extract_row(src: wp.array2d(dtype=Any), dst: wp.array(dtype=Any)):
    i = wp.tid()
    dst[i] = src[1, i]


@wp.kernel
def promote(src: wp.array(ndim=1), dst: wp.array(dtype=Any)):
    i = wp.tid()
    dst[i] = wp.float64(src[i]) + wp.float64(0.5)


@wp.kernel
def bounded(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    dst[i] = wp.float64(0.0)
    if i < src.shape[0]:
        dst[i] = src[i]


@wp.kernel
def broadcast_first(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    dst[i] = src[0]


@wp.kernel
def optional_peak(src: wp.array2d(dtype=wp.float64), dst: wp.array2d(dtype=wp.float64),
                  peak: wp.array2d(dtype=wp.float64), track: int):
    j, i = wp.tid()
    dst[j, i] = src[j, i]
    if track == 1:
        peak[j, i] = wp.max(peak[j, i], dst[j, i])


@wp.kernel
def weighted(src: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64), mode: int):
    i = wp.tid()
    if mode == 1:
        weight = wp.float64(2.)
    elif mode == 2:
        weight = wp.float64(3.)
    out[i] = weight * src[i]


@wp.struct
class Coefficients:
    scale: wp.float64
    data: wp.array(dtype=wp.float64)


@wp.kernel
def remember(coeff: Coefficients, dst: wp.array(dtype=wp.float64),
             handle: wp.array(dtype=Coefficients)):
    i = wp.tid()
    if i == 0:
        handle[0] = coeff
    dst[i] = coeff.data[i] * coeff.scale


@wp.kernel
def reuse(handle: wp.array(dtype=Coefficients), dst: wp.array(dtype=wp.float64)):
    i = wp.tid()
    coeff = handle[0]
    dst[i] = coeff.data[i] * coeff.scale


def make_sum(n):
    column = wp.types.vector(length=n, dtype=wp.float64)

    @wp.kernel
    def total(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64)):
        i = wp.tid()
        local = column()
        result = wp.float64(0.)
        for j in range(wp.static(n)):
            local[j] = src[i + j]
            result += local[j]
        dst[i] = result

    return total


SUMS = {width: make_sum(width) for width in (1, 3)}


@wp.kernel
def eigen(src: wp.array3d(dtype=wp.float64), q: wp.array3d(dtype=wp.float64),
          d: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    matrix = wp.mat33d(wp.float64(0.0))
    for row in range(3):
        for col in range(3):
            matrix[row, col] = src[i, row, col]
    vectors, values = wp.eig3(wp.transpose(matrix))
    for row in range(3):
        d[i, row] = values[row]
        for col in range(3):
            q[i, row, col] = vectors[row, col]


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __syncwarp();
#endif
""")
def sync_lanes():
    ...


@wp.kernel
def phases(data: wp.array(dtype=wp.float64), count: int):
    lane = wp.tid()
    for step in range(count):
        index = (step + 1) * 32 + lane
        data[index] = data[step * 32 + (lane + 1) % 32] + wp.float64(1.)
        sync_lanes()


@wp.kernel
def sparse_phases(offsets: wp.array(dtype=int), data: wp.array(dtype=int), count: int):
    lane = wp.tid()
    for step in range(count):
        index = offsets[step] + lane
        if index < offsets[step + 1]:
            data[index] = data[offsets[step] - 1] + 1
        sync_lanes()


BLOCK = 64


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __shared__ unsigned int votes[2];
    const unsigned int ballot = __ballot_sync(0xffffffffu, hit);
    if ((threadIdx.x & 31) == 0)
        votes[threadIdx.x >> 5] = ballot;
    __syncthreads();
    if (threadIdx.x != 0)
        return 0;
    const unsigned int combined = votes[0] | votes[1];
    return (combined >> 31) | ((votes[1] != 0) << 1);
#else
    return hit ? 1 : 0;
#endif
""")
def union_mask(hit: bool) -> int:
    ...


@wp.kernel
def masks(src: wp.array(dtype=int), dst: wp.array(dtype=int)):
    i = wp.tid()
    group = i // BLOCK
    hit = src[i] != 0
    mask = union_mask(hit)
    if i % BLOCK == 0:
        dst[group] = mask


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __shared__ unsigned int votes[2];
    const unsigned int ballot = __ballot_sync(0xffffffffu, hit);
    if ((threadIdx.x & 31) == 0)
        votes[threadIdx.x >> 5] = ballot;
    __syncthreads();
    if (threadIdx.x != 0)
        return 0;
    const unsigned int combined = votes[0] & votes[1];
    return combined;
#else
    return hit ? 1 : 0;
#endif
""")
def intersection_mask(hit: bool) -> int:
    ...


@wp.kernel
def intersections(src: wp.array(dtype=int), dst: wp.array(dtype=int)):
    i = wp.tid()
    group = i // BLOCK
    hit = src[i] != 0
    mask = intersection_mask(hit)
    if i % BLOCK == 0:
        dst[group] = mask


def check():
    wp.init()
    device = os.getenv("GPU_EXECUTION_DEVICE", "cpu")

    def upload(x, dtype=np.float64):
        return wp.array(np.asarray(x, dtype=dtype), device=device)

    def launch(kernel, n, *args):
        wp.launch(kernel, dim=n, inputs=list(args), device=device)

    assert wp.is_device_available(device)
    assert wp.is_device_available(wp.get_device(device))
    assert not wp.is_device_available("invalid-backend")
    assert list(Coefficients.vars) == ["scale", "data"]
    assert Coefficients.vars["scale"].type is wp.float64
    wp.load_module(module=extract_row.module, device=device, recursive=True)
    wp.load_module(extract_row.module, [device], True, 32, 0)
    with np.testing.assert_raises(ValueError):
        wp.load_module(extract_row.module, [device], block_dim=0)
    for dtype, big in ((np.int32, 2**30 + 1), (np.int64, 2**60 + 1),
                       (np.float32, 1.25), (np.float64, -2.5)):
        src = upload([[0, 0], [big, -big]], dtype)
        dest = upload([3, 4], dtype)
        launch(extract_row, 2, src, dest)
        np.testing.assert_array_equal(dest.numpy(), np.array([big, -big], dtype=dtype))
    with np.testing.assert_raises(ValueError):
        launch(extract_row, 2, upload([[1, 2], [3, 4]], np.int64), dest)
    owner = upload([1., 2., 3., 4.])
    np.testing.assert_array_equal(np.asarray(owner), [1., 2., 3., 4.])
    assert np.asarray(owner, dtype=np.float32).dtype == np.float32
    isolated = np.array(owner, copy=True)
    isolated[0] = 42.
    assert owner.numpy()[0] == 1.
    with np.testing.assert_raises(ValueError):
        owner.__array__(dtype=np.int32, copy=False)
    view = owner[1:][1:]
    assert owner._ref is None and view._ref.ptr == owner.ptr and view._ref.capacity == owner.capacity
    out = wp.zeros(4, dtype=wp.float64, device=device)
    for dtype in (np.float32, np.float64):
        launch(promote, 4, upload([0., 1., 2., 3.], dtype), out)
        np.testing.assert_array_equal(out.numpy(), [.5, 1.5, 2.5, 3.5])
    launch(broadcast_first, 4, owner, out)
    np.testing.assert_array_equal(out.numpy(), [1.] * 4)
    for size in (0, 2, 4):
        launch(bounded, 4, upload([3.] * size), out)
        np.testing.assert_array_equal(out.numpy(), [3.] * size + [0.] * (4 - size))

    cell = upload([[0., 0.]])
    launch(optional_peak, (1, 2), upload([[3., 4.]]), cell, cell, 0)
    np.testing.assert_array_equal(cell.numpy(), [[3., 4.]])
    other = upload([[0., 5.]])
    launch(optional_peak, (1, 2), upload([[2., 3.]]), cell, other, 1)
    np.testing.assert_array_equal(other.numpy(), [[2., 5.]])

    x = np.array([-1e100, -27., -1.5, -1., -0.125, -1e-20, 0., 1e-20,
                  0.25, 1., np.pi / 2, 2., 8., 1e100])
    out = wp.zeros((len(x), 5), dtype=wp.float64, device=device)
    launch(math_ops, len(x), upload(x), out)
    expected = np.column_stack([op(x) for op in (np.arctan, np.tan, np.tanh, np.cbrt, np.cos)])
    np.testing.assert_allclose(out.numpy(), expected, rtol=2e-13, atol=0.)

    a, b = upload([3.]), upload([9., 7.])
    launch(select_array, 2, a, b)
    np.testing.assert_array_equal(a.numpy(), [4.])
    np.testing.assert_array_equal(b.numpy(), [9., 8.])

    status = upload([0], np.int32)
    grid = upload(np.zeros((2, 3)))
    values = upload([1., 2., 3.], np.float32 if IS_SINGLE else np.float64)
    launch(flags, (2, 3), upload(np.ones((2, 3))), status, values, grid)
    np.testing.assert_array_equal(grid.numpy(), np.tile(values.numpy().astype(float) + IS_SINGLE + 2 * EPSILON, (2, 1)))
    launch(flags, (2, 3), upload(-np.ones((2, 3))), status, values, grid)
    np.testing.assert_array_equal(status.numpy(), [7])

    # Exercise both packet sizes and signed, high-bit and NaN-shaped payloads.
    seed = 0xFEDCBA9876543210
    delta = -(2**55 + 1)
    for n in (7, 513):
        raw = np.resize(np.array([0, 1, -1, 2**63-1, -2**63, 2**60+3], np.int64), n)
        keys = np.arange(n, dtype=np.int32) % 3
        initial = np.array([2**60+5, -7, 2**63-1, -2**63], np.int64)
        counts = upload(initial, np.int64)
        src = upload(raw, np.int64)
        bits = upload(np.zeros(n, np.uint64), np.uint64)
        floats = upload(raw.view(np.float64))
        launch(wide_scatter, n, src, upload(keys, np.int32), wp.uint64(seed),
               wp.int64(delta), bits, upload([], np.int64), upload(raw.view(np.float64)))
        launch(wide_scatter, n, src, upload(keys, np.int32), wp.uint64(seed),
               wp.int64(delta), bits, counts, floats)
        shifted = raw + delta
        shifted -= np.where(shifted < 0, np.arange(n), 0)
        key = shifted.view(np.uint64) ^ np.uint64(seed)
        expected = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        np.testing.assert_array_equal(bits.numpy(), expected)
        np.testing.assert_array_equal(floats.numpy().view(np.uint64), raw.view(np.uint64) + 1)
        np.add.at(initial, keys, shifted)
        initial[3] = shifted.max()
        np.testing.assert_array_equal(counts.numpy(), initial)
        keys[-1] = 4
        try:
            launch(wide_scatter, n, src, upload(keys, np.int32), wp.uint64(seed),
                   wp.int64(delta), bits, counts, floats)
        except (ValueError, RuntimeError) as error:
            assert "index" in str(error), error
        else:
            raise AssertionError("out-of-bounds wide atomic succeeded")
        np.testing.assert_array_equal(counts.numpy(), initial)
        np.testing.assert_array_equal(floats.numpy().view(np.uint64), raw.view(np.uint64) + 1)

    src, dst = upload([2., 3.]), upload([0., 0.])
    launch(partials, 2, src, dst, 1)
    np.testing.assert_array_equal(dst.numpy(), [2., 3.])
    for width in (0, 2):
        try:
            launch(partials, 2, src, dst, width)
        except (ValueError, RuntimeError) as error:
            assert "guarded tile" in str(error), error
        else:
            raise AssertionError("unsupported tile width ran")
        np.testing.assert_array_equal(dst.numpy(), [2., 3.])
    data = upload([-3., -4., -2., -7., -8.])
    out = upload([99., 99., 99.])
    wp.launch(reduce_blocks, dim=5, inputs=[data, out, 2], block_dim=2, device=device)
    np.testing.assert_array_equal(out.numpy(), [-3., -2., -8.])
    launch(weighted, 3, data, out, 2)
    np.testing.assert_array_equal(out.numpy(), [-9., -12., -6.])
    try:
        launch(weighted, 3, data, out, 0)
    except (ValueError, RuntimeError) as error:
        assert "before assignment" in str(error), error
    else:
        raise AssertionError("uninitialized conditional local accepted")
    np.testing.assert_array_equal(out.numpy(), [-9., -12., -6.])

    for width, kernel in SUMS.items():
        launch(kernel, 1, data, out)
        assert out.numpy()[0] == data.numpy()[:width].sum()

    handle = wp.empty(1, dtype=Coefficients, device=device)
    try:
        launch(reuse, 3, handle, out)
    except (ValueError, RuntimeError) as error:
        assert "uninitialized" in str(error), error
    else:
        raise AssertionError("read an uninitialized record")
    coeff = Coefficients()
    coeff.scale = 3.
    coeff.data = data
    launch(remember, 3, coeff, out, handle)
    with wp.ScopedCapture(device=device) as capture:
        wp.launch(reuse, dim=3, inputs=[handle, out], device=device)
    coeff.scale = 5.
    data.fill_(2.)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(out.numpy(), [6., 6., 6.])
    launch(remember, 3, coeff, out, handle)
    data.fill_(4.)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(out.numpy(), [20., 20., 20.])

    samples = np.random.default_rng(42).normal(size=(16, 3, 3))
    samples += samples.transpose(0, 2, 1)
    samples[0] = np.eye(3)
    samples[1] = 0.
    q = upload(np.zeros_like(samples))
    d = upload(np.zeros((len(samples), 3)))
    launch(eigen, len(samples), upload(samples), q, d)
    vectors = q.numpy()
    transpose = vectors.transpose(0, 2, 1)
    np.testing.assert_allclose((vectors * d.numpy()[:, None, :]) @ transpose, samples, atol=1e-12)
    np.testing.assert_allclose(vectors @ transpose, np.broadcast_to(np.eye(3), samples.shape), atol=1e-12)

    votes = np.zeros(4 * BLOCK, dtype=np.int32)
    votes[[31, BLOCK + 35, BLOCK * 2 + 63]] = 1
    masks_out = upload([-1] * 5, np.int32)
    wp.launch(masks, dim=len(votes), inputs=[upload(votes, np.int32), masks_out],
              block_dim=BLOCK, device=device)
    np.testing.assert_array_equal(masks_out.numpy(), [1, 2, 3, 0, -1])
    try:
        wp.launch(masks, dim=len(votes), inputs=[upload(1 - votes[:-1], np.int32), masks_out],
                  block_dim=BLOCK, device=device)
        wp.synchronize_device(device)
    except (ValueError, RuntimeError) as error:
        assert "index" in str(error), error
    else:
        raise AssertionError("out-of-bounds ballot succeeded")
    np.testing.assert_array_equal(masks_out.numpy(), [1, 2, 3, 0, -1])

    votes[[4, 36, 45]] = 1
    wp.launch(intersections, dim=len(votes), inputs=[upload(votes, np.int32), masks_out],
              block_dim=BLOCK, device=device)
    np.testing.assert_array_equal(masks_out.numpy(), [16, 0, 0, 0, -1])

    offsets = upload([1, 2, 2, 5, 6], np.int32)
    data = upload([10] + [0] * 6, np.int32)
    wp.launch(sparse_phases, dim=32, inputs=[offsets, data, 4], block_dim=32, device=device)
    np.testing.assert_array_equal(data.numpy(), [10, 11, 12, 12, 12, 13, 0])

    source = np.arange(32.)
    rows = upload(np.concatenate([source, np.zeros(64)]))
    wp.launch(phases, dim=32, inputs=[rows, 2], block_dim=32, device=device)
    np.testing.assert_array_equal(rows.numpy()[64:], np.roll(source, -2) + 2.)

    print("Checked translations passed", device, os.getenv("WARP_FLOAT"))


if __name__ == "__main__":
    check()
