# SPDX-License-Identifier: AGPL-3.0-only
"""Checked ownership across slices, face updates and independent integer indices."""
import os
from typing import Any

import numpy as np
import warp as wp


@wp.kernel
def project(source: wp.array(dtype=wp.float64), slot: int, out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    selected = wp.where(slot < 0, out, source)
    out[i] = selected[i + slot] + wp.float64(1.0)


@wp.kernel
def rescale(q: wp.array2d(dtype=wp.float64)):
    j, i = wp.tid()
    right = q[j, i + 1]
    left = q[j, i]
    if right > wp.float64(0.0):
        q[j, i + 1] = right * wp.float64(0.5)
    if left < wp.float64(0.0):
        q[j, i] = left * wp.float64(0.5)


@wp.kernel
def lookup(table: wp.array2d(dtype=Any), idx: wp.array(dtype=Any), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.float64(table[int(idx[i]), 0])


@wp.kernel
def combine(a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = wp.tid()
    a[i] = a[i] + b[i]


def check(device):
    for lanes in (2, 3, 4):
        for suffix in ("f", "d"):
            dtype = getattr(wp, f"vec{lanes}{suffix}")
            data = np.arange(lanes * 3).reshape(3, lanes)
            dst = wp.array(data, dtype=dtype, device=device)
            src = wp.array(data + 1, dtype=dtype, device=device)
            wp.launch(combine, 3, inputs=[dst, src], device=device)
            np.testing.assert_array_equal(dst.numpy(), data * 2 + 1)
    with np.testing.assert_raises(ValueError):
        wp.launch(combine, 3, inputs=[dst, wp.zeros(3, dtype=wp.vec3d, device=device)], device=device)

    def array(values, dtype=np.float64):
        return wp.array(np.asarray(values, dtype=dtype), device=device)

    assert project.execution_mode == "checked_parallel"
    a = array([1., 4., 9., 16.])
    wp.launch(project, 1, inputs=[a, 1, a[2:3]], device=device)
    np.testing.assert_array_equal(a.numpy(), [1, 4, 5, 16])
    with np.testing.assert_raises_regex(ValueError, "cross-worker"):
        wp.launch(project, 2, inputs=[a, 0, a[1:3]], device=device)
    np.testing.assert_array_equal(a.numpy(), [1, 4, 5, 16])
    if device == "cpu":
        os.environ["GPU_EXECUTION_CPU_ORDERED"] = "1"
        try:
            wp.launch(project, 2, inputs=[a, 0, a[1:3]], device=device)
            np.testing.assert_array_equal(a.numpy(), [1, 2, 3, 16])
            chain = array(np.zeros(1025))
            wp.launch(project, 1024, inputs=[chain, 0, chain[1:]], device=device)
            np.testing.assert_array_equal(chain.numpy(), np.arange(1025))
        finally:
            del os.environ["GPU_EXECUTION_CPU_ORDERED"]
        a.assign([1., 4., 5., 16.])
    with np.testing.assert_raises(ValueError):
        wp.launch(project, 2, inputs=[a, 0, a[3:]], device=device)
    np.testing.assert_array_equal(a.numpy(), [1, 4, 5, 16])

    block = array([[2., 3.], [5., 7.]])
    stride, step = block.strides
    column = wp.array(ptr=block.ptr + step, shape=(2,), strides=(stride,),
                      dtype=wp.float64, device=device)
    column.assign([11., 13.])
    np.testing.assert_array_equal(block.numpy(), [[2., 11.], [5., 13.]])
    with np.testing.assert_raises(ValueError):
        wp.array(ptr=block.ptr + step, shape=(3,), strides=(stride,),
                 dtype=wp.float64, device=device)
    block.requires_grad = True
    block.flatten().grad.assign([2., 3., 4., 5.])
    np.testing.assert_array_equal(block.grad.numpy(), [[2., 3.], [4., 5.]])
    q = array([[-2., 6., -4., 10.], [-6., -2., 8., 0.]])
    wp.launch(rescale, (2, 3), inputs=[q], device=device)
    np.testing.assert_array_equal(q.numpy(), [[-1, 3, -2, 5], [-3, -1, 4, 0]])
    for precision in (np.float32, np.float64):
        table = array([[4.], [2.], [9.]], precision)
        for integer in (np.uint16, np.int32):
            dst = array([0., 0., 0.])
            wp.launch(lookup, 3, inputs=[table, array([1, 2, 0], integer), dst], device=device)
            np.testing.assert_array_equal(dst.numpy(), [2., 9., 4.])
        b = array([3., 8., 7.], precision)
        b.assign([5., 6.])
        np.testing.assert_array_equal(b.numpy(), [5., 6., 7.])
        with np.testing.assert_raises(ValueError):
            b.assign([1., 2., 3., 4.])
        diff = b - array([1., 2., 3.], precision)
        np.testing.assert_array_equal(diff.numpy(), [4., 4., 4.])
        np.testing.assert_array_equal(b.numpy(), [5., 6., 7.])


if __name__ == "__main__":
    wp.init()
    check(os.environ.get("GPU_EXECUTION_DEVICE", "cpu"))
