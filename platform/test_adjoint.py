# SPDX-License-Identifier: AGPL-3.0-only
"""Compare explicit Warp adjoints against analytic vector-Jacobian products."""
import os
import numpy as np
import warp as wp


@wp.kernel
def nonlinear(x: wp.array(dtype=wp.float64), p: wp.array(dtype=wp.float64),
              out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = x[i]
    if x[i] > wp.float64(0.0):
        out[i] = x[i] * x[i] + p[0] * wp.sin(x[i])


@wp.kernel
def gather(x: wp.array(dtype=wp.float64), ptr: wp.array(dtype=wp.int32),
           col: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    value = wp.float64(0.0)
    for j in range(ptr[i], ptr[i + 1]):
        value = value + x[col[j]] * wp.float64(j + 1)
    out[i] = value


@wp.kernel
def vector_component(x: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = x[i][1] * x[i][2]


def check(device):
    def array(values):
        return wp.array(values, dtype=wp.float64, device=device, requires_grad=True)

    values = np.array([-2., 0.2, 3.])
    seeds = np.array([3., -5., 4.])
    x = array(values)
    p = array([2.])
    y = wp.zeros_like(x, requires_grad=True)
    y.grad.assign(seeds)
    cmd = wp.launch(nonlinear, 3, inputs=[x, p], outputs=[y], device=device,
                    adjoint=True, adj_inputs=[x.grad, p.grad], adj_outputs=[y.grad], record_cmd=True)
    for repeat in (1, 2):
        cmd.launch()
        expected = np.where(values > 0, 2 * values + 2 * np.cos(values), 1.)
        np.testing.assert_allclose(x.grad.numpy(), repeat * seeds * expected, atol=1.e-12, rtol=1.e-12)
        np.testing.assert_allclose(p.grad.numpy(), [repeat * (seeds[1:] @ np.sin(values[1:]))], atol=1.e-12)
    np.testing.assert_array_equal(y.numpy(), [0., 0., 0.])
    np.testing.assert_array_equal(y.grad.numpy(), seeds)
    x.grad.zero_()
    ptr = wp.array([0, 2, 3, 4], dtype=wp.int32, device=device)
    col = wp.array([1, 0, 0, 2], dtype=wp.int32, device=device)

    def transpose():
        wp.launch(gather, 3, inputs=[x, ptr, col, y], device=device,
                  adjoint=True, adj_inputs=[x.grad, None, None, y.grad])

    transpose()
    np.testing.assert_array_equal(x.grad.numpy(), [-9., 3., 16.])
    wp.config.enable_backward = False
    with np.testing.assert_raises(NotImplementedError):
        transpose()
    wp.config.enable_backward = True
    col.assign([1, 0, 0, 3])
    with np.testing.assert_raises(ValueError):
        transpose()
    np.testing.assert_array_equal(x.grad.numpy(), [-9., 3., 16.])

    v = wp.array([[1., 2., 3.], [4., 5., 6.]], dtype=wp.vec3d, device=device)
    v.grad = wp.zeros_like(v)
    out = array([0., 0.])
    out.grad.assign([2., -3.])
    wp.launch(vector_component, 2, inputs=[v], outputs=[out], device=device, adjoint=True,
              adj_inputs=[v.grad], adj_outputs=[out.grad])
    np.testing.assert_array_equal(v.grad.numpy(), [[0., 6., 4.], [0., -18., -15.]])
    with np.testing.assert_raises(ValueError):
        v.grad = out.grad


if __name__ == "__main__":
    wp.init()
    check(os.getenv("GPU_EXECUTION_DEVICE", "cpu"))
