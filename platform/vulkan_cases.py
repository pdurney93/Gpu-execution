# SPDX-License-Identifier: AGPL-3.0-only
"""FP64 kernels shared by the native Warp and portable benchmark workers."""
import warp as wp


@wp.kernel
def add(x: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64)):
    i = wp.tid()
    z[i] = z[i] + x[i]


@wp.kernel
def axpy(x: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64)):
    i = wp.tid()
    z[i] = z[i] + wp.float64(0.125) * x[i]


@wp.kernel
def triad(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64)):
    i = wp.tid()
    z[i] = x[i] + wp.float64(0.125) * y[i]


@wp.kernel
def stencil(x: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64)):
    i = wp.tid()
    # Zero outward flux at the edge of an incomplete 37 by 31 plane.
    v = x[i]
    t = wp.float64(0.)
    if i % 37 > 0:
        t += x[i - 1] - v
    if i % 37 < 36 and i + 1 < x.shape[0]:
        t += x[i + 1] - v
    if i % 1147 >= 37:
        t += x[i - 37] - v
    if i % 1147 < 1110 and i + 37 < x.shape[0]:
        t += x[i + 37] - v
    if i >= 1147:
        t += x[i - 1147] - v
    if i + 1147 < x.shape[0]:
        t += x[i + 1147] - v
    z[i] = z[i] + wp.float64(0.125) * t


@wp.kernel
def gather(x: wp.array(dtype=wp.float64), neighbours: wp.array2d(dtype=wp.int32),
           z: wp.array(dtype=wp.float64)):
    i = wp.tid()
    z[i] = z[i] + wp.float64(0.125) * (x[neighbours[i, 0]] + x[neighbours[i, 1]])


@wp.kernel
def relax(x: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64), colour: int):
    i = wp.tid()
    if i > 0 and i + 1 < x.shape[0] and i % 2 == colour:
        z[i] = wp.float64(0.25) * (z[i - 1] + z[i + 1]) + wp.float64(0.5) * x[i]


@wp.kernel
def flux(h: wp.array(dtype=wp.float64), q: wp.array(dtype=wp.float64),
         f: wp.array(dtype=wp.float64)):
    i = wp.tid()
    j = wp.min(i + 1, h.shape[0] - 1)
    a = wp.abs(q[i] / h[i]) + wp.sqrt(wp.float64(9.80665) * h[i])
    b = wp.abs(q[j] / h[j]) + wp.sqrt(wp.float64(9.80665) * h[j])
    f[i] = wp.float64(0.5) * ((q[i] + q[j]) - wp.max(a, b) * (h[j] - h[i]))


@wp.kernel
def update(h: wp.array(dtype=wp.float64), f: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if i > 0:
        h[i] = h[i] - wp.float64(0.015625) * (f[i] - f[i - 1])


@wp.kernel
def project(x: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64),
            product: wp.array(dtype=wp.float64)):
    i = wp.tid()
    v = z[i] - wp.float64(0.125) * x[i]
    z[i] = v
    product[i] = v * x[i]


@wp.kernel
def dot(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64),
        product: wp.array(dtype=wp.float64)):
    i = wp.tid()
    product[i] = x[i] * y[i]


@wp.kernel
def reduce_ordered(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    start = i * 256
    total = wp.float64(0.)
    for j in range(start, wp.min(start + 256, x.shape[0])):
        total += x[j]
    out[i] = total
