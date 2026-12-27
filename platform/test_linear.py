# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise public Warp solver callbacks and prefix counts on the selected device."""
import os

import numpy as np
import warp as wp
from warp.optim.linear import GMRES, LinearOperator, bicgstab


@wp.kernel
def apply(x: wp.array(), z: wp.array()):
    i = wp.tid()
    if i == 0:
        z[i] = x[i] + x[i] + x[i] + x[1]
    else:
        z[i] = x[i] + x[i] - x[0]


@wp.kernel
def identity(x: wp.array(), z: wp.array()):
    i = wp.tid()
    z[i] = x[i]


def check(device, dtype):
    def operator(kernel):
        def matvec(x, y, z, alpha, beta):
            assert alpha == 1. and beta == 0.
            wp.launch(kernel, dim=2, inputs=[x, z], device=device)
        return LinearOperator((2, 2), dtype, device, matvec, batch_offsets=offsets)

    offsets = wp.array([0, 2], dtype=wp.int32, device=device)
    matrix = operator(apply)
    b = wp.array([5., 3.], dtype=dtype, device=device)
    diagonal = wp.array([1. / 3., 1. / 2.], dtype=dtype, device=device)
    for preconditioner in (None, diagonal, operator(identity)):
        x = wp.array([0.125, -0.5], dtype=dtype, device=device)
        history = []
        tolerance = 1.e-6 if dtype is wp.float32 else 1.e-12
        it, residual, limit = bicgstab(matrix, b, x, M=preconditioner, tol=tolerance,
                                       atol=0., maxiter=8, check_every=1,
                                       callback=lambda *args: history.append(args))
        assert 0 < it <= 8 and residual <= limit and history[-1] == (it, residual, limit)
        np.testing.assert_allclose(x.numpy(), [1., 2.], rtol=5 * tolerance, atol=0.)

    for left in (False, True):
        x = wp.zeros(2, dtype=dtype, device=device)
        solver = GMRES(matrix, b, x, M=operator(identity), restart=2, maxiter=4,
                       tol=tolerance, atol=0., is_left_preconditioner=left)
        solver._maxiter = 1
        it, residual, limit = solver()
        assert it == 1 and residual > limit
        solver._maxiter = 4
        it, residual, limit = solver()
        assert it <= 4 and residual <= limit
        np.testing.assert_allclose(x.numpy(), [1., 2.], rtol=5 * tolerance, atol=0.)
        assert solver()[0] == 0
        with np.testing.assert_raises(ValueError):
            solver(x=b)
    x = wp.array([1., 2.], dtype=dtype, device=device)
    assert bicgstab(matrix, b, x)[0] == 0
    with np.testing.assert_raises(ValueError):
        bicgstab(matrix, b, b)
    with np.testing.assert_raises(NotImplementedError):
        bicgstab(matrix, b, x, run=False)


def scan(device):
    counts = np.arange(1031, dtype=np.int32) % 3
    a = wp.array(counts, dtype=wp.int32, device=device)
    b = wp.empty_like(a)
    wp.utils.array_scan(a, b)
    np.testing.assert_array_equal(b.numpy(), np.cumsum(counts))
    wp.utils.array_scan(a, b, inclusive=False)
    np.testing.assert_array_equal(b.numpy(), np.cumsum(counts) - counts)
    for bad in ([-1, 0], [2147483647, 1]):
        src = wp.array(bad, dtype=wp.int32, device=device)
        out = wp.array([7, 9], dtype=wp.int32, device=device)
        with np.testing.assert_raises(ValueError):
            wp.utils.array_scan(src, out)
        np.testing.assert_array_equal(out.numpy(), [7, 9])


if __name__ == "__main__":
    wp.init()
    target = wp.get_device(os.getenv("GPU_EXECUTION_DEVICE", "cpu"))
    for precision in (wp.float32, wp.float64):
        check(target, precision)
    scan(target)
    print("Linear solver and scan passed", target)
