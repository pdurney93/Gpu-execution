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


def check():
    wp.init()
    device = os.getenv("GPU_EXECUTION_DEVICE", "cpu")

    def upload(x, dtype=np.float64):
        return wp.array(np.asarray(x, dtype=dtype), device=device)

    def launch(kernel, n, *args):
        wp.launch(kernel, dim=n, inputs=list(args), device=device)

    x = np.array([-1e100, -27., -1.5, -1., -0.125, -1e-20, 0., 1e-20,
                  0.25, 1., np.pi / 2, 2., 8., 1e100])
    out = wp.zeros((len(x), 4), dtype=wp.float64, device=device)
    launch(math_ops, len(x), upload(x), out)
    expected = np.column_stack([op(x) for op in (np.arctan, np.tan, np.tanh, np.cbrt)])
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
    print("Checked translations passed", device, os.getenv("WARP_FLOAT"))


if __name__ == "__main__":
    check()
