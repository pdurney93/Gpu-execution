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
def overwrite(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if i > 0:
        x[i] = x[i] * wp.float64(2.0)
        y[i] = x[i] + wp.float64(1.0)


@wp.kernel
def vector_component(x: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = x[i][1] * x[i][2]


@wp.func
def factor(t: wp.float64):
    return t * t


def square(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    raise AssertionError("Python body must not be called")


F64 = wp.float64
COEFFICIENT = wp.constant(wp.float64(2.0))


def generated(device):
    source = """def square(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if i > 0:
        offset = F64(wp.float64(0.0))
    y[i] = factor(x[i]) + COEFFICIENT * offset
"""
    kernel = wp.Kernel(square, key="square", module=wp.get_module("derived"), source=source)
    x = wp.array([1., 2., 3.], dtype=wp.float64, requires_grad=True, device=device)
    y = wp.zeros_like(x)
    wp.start_kernel_trace(device=device)
    wp.launch(kernel, dim=3, device=device, inputs=[x, y], record_cmd=True).launch()
    np.testing.assert_allclose(y.numpy(), [1., 4., 9.])
    y.grad.assign([1., 1., 1.])
    wp.launch(kernel, dim=3, device=device, inputs=[x, y], adjoint=True, adj_inputs=[x.grad, y.grad])
    trace = wp.stop_kernel_trace()
    assert {row["specialization"] for row in trace} == {"generated", "generated_adjoint"}
    assert all(row["completed"] and row["launches"] == 1 for row in trace)
    np.testing.assert_allclose(x.grad.numpy(), [2., 4., 6.])
    np.testing.assert_allclose(wp.clone(x).grad.numpy(), x.grad.numpy())
    wp.copy(y, x)
    np.testing.assert_allclose(y.grad.numpy(), x.grad.numpy())


@wp.struct
class Link:
    kind: int
    depth: wp.float64
    area: wp.float64


def flux(links: wp.array(dtype=Link), out: wp.array(dtype=wp.float64), scale: wp.float64):
    raise AssertionError("Python body must not be called")


def observe(x, peak, counts):
    raise AssertionError("Python body must not be called")


def reductions(device):
    source = """def observe(x: wp.array(dtype=wp.float64), peak: wp.array(dtype=wp.float64),
            counts: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if counts.shape[0] > 0:
        wp.atomic_add(counts, 0, 1)
    wp.atomic_max(peak, 0, x[i])
"""
    kernel = wp.Kernel(observe, key="observe", module=wp.get_module("reductions"), source=source)
    x = wp.array([2., 3., 1.], dtype=wp.float64, device=device, requires_grad=True)
    peak = wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
    counts = wp.zeros(1, dtype=wp.int32, device=device)
    for arg in (None, counts):
        wp.launch(kernel, dim=3, inputs=[x, peak, arg], device=device)
    np.testing.assert_array_equal(peak.numpy(), [3.])
    np.testing.assert_array_equal(counts.numpy(), [3])
    peak.grad.assign([5.])
    wp.launch(kernel, dim=3, inputs=[x, peak, counts], device=device, adjoint=True,
              adj_inputs=[x.grad, peak.grad, None])
    np.testing.assert_array_equal(x.grad.numpy(), [0., 5., 0.])
    np.testing.assert_array_equal(counts.numpy(), [3])


def record_fields(device):
    source = """def flux(links: wp.array(dtype=Link), out: wp.array(dtype=wp.float64), scale: wp.float64):
    i = wp.tid()
    data = links[i]
    out[i] = scale * data.area * data.depth
"""
    kernel = wp.Kernel(flux, key="flux", module=wp.get_module("records"), source=source)
    original = wp.array([Link(1, 3., 2.), Link(2, 2., 4.)], dtype=Link, device=device)
    links = original.view(dtype=original.dtype)
    assert links.capacity == links.shape[0] * links.strides[0]
    links.requires_grad = True
    links.grad.zero_()
    depth = wp.array(ptr=links.grad.ptr + links.dtype.ctype.depth.offset, dtype=wp.float64,
                     device=device, shape=links.shape, strides=links.strides)
    out = wp.zeros(2, dtype=wp.float64, requires_grad=True, device=device)
    cmd = wp.launch(kernel, dim=2, inputs=[links, out, 1.], device=device, record_cmd=True)
    cmd.set_param_by_name("scale", 2.)
    cmd.launch()
    np.testing.assert_array_equal(out.numpy(), [12., 16.])
    out.grad.assign([1., 2.])
    wp.launch(kernel, dim=2, inputs=[links, out, 2.], device=device, adjoint=True,
              adj_inputs=[links.grad, out.grad, None])
    np.testing.assert_array_equal(depth.numpy(), [4., 16.])


@wp.struct
class Map:
    order: wp.array(dtype=wp.int32)
    offset: int


@wp.func
def resolve(i: int, lookup: Map):
    return lookup.order[i] + lookup.offset


@wp.func
def resolve(i: int, lookup: wp.array(dtype=wp.int32)):
    return lookup[i]


def pair(x, y, out, lookup):
    raise AssertionError("Python body must not be called")


def shared_gradients(device):
    source = """def pair(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64),
            out: wp.array(dtype=wp.float64), lookup: Map):
    i = wp.tid()
    j = resolve(i, lookup)
    out[i] = x[j] + wp.float64(2.) * y[j]
"""
    kernel = wp.Kernel(pair, key="pair", module=wp.get_module("mapping"), source=source)
    lookup = Map()
    lookup.order = wp.array([1, 0], dtype=wp.int32, device=device)
    lookup.offset = 0
    x = wp.array([2., 5.], dtype=wp.float64, device=device, requires_grad=True)
    out = wp.zeros_like(x)
    args = [x, x, out, lookup]
    command = wp.launch(kernel, dim=1, inputs=args, device=device, record_cmd=True)
    command.launch()
    np.testing.assert_array_equal(out.numpy(), [15., 0.])
    command.set_dim(2)
    with np.testing.assert_raises(ValueError):
        command.set_dim((1, 2))
    command.launch()
    np.testing.assert_array_equal(out.numpy(), [15., 6.])
    x.grad.assign([1., 2.])
    out.grad.assign([3., 4.])
    wp.launch(kernel, dim=2, inputs=args, device=device, adjoint=True,
              adj_inputs=[x.grad, x.grad, out.grad, None])
    np.testing.assert_array_equal(x.grad.numpy(), [13., 11.])
    np.testing.assert_array_equal(out.grad.numpy(), [0., 0.])
    # Reuse one declaration with different active arguments, shape and buffers.
    for mask, expected in [((True, False), 3.), ((False, True), 6.), ((True, False), 3.)]:
        z = wp.array([7.], dtype=wp.float64, device=device, requires_grad=True)
        dest = wp.zeros_like(z)
        dest.grad.assign([3.])
        mapping = Map()
        mapping.order = wp.array([0], dtype=wp.int32, device=device)
        mapping.offset = 0
        grads = [z.grad if active else None for active in mask]
        wp.launch(kernel, dim=1, inputs=[z, z, dest, mapping], device=device, adjoint=True,
                  adj_inputs=[*grads, dest.grad, None])
        np.testing.assert_array_equal(z.grad.numpy(), [expected])
        np.testing.assert_array_equal(dest.grad.numpy(), [0.])
    np.testing.assert_array_equal(x.grad.numpy(), [13., 11.])
    grad = wp.zeros(3, dtype=wp.float64, device=device)
    with np.testing.assert_raises(NotImplementedError):
        wp.launch(kernel, dim=2, inputs=args, device=device, adjoint=True,
                  adj_inputs=[grad[:2], grad[1:], out.grad, None])


def check(device):
    shared_gradients(device)
    generated(device)
    reductions(device)
    record_fields(device)
    def array(values):
        return wp.array(values, dtype=wp.float64, device=device, requires_grad=True)

    a, b = array([1., 2.]), array([0., 0.])
    a.grad.assign([3., 4.])
    b.grad.assign([5., 6.])
    wp.launch(overwrite, 2, inputs=[a, b], adjoint=True, adj_inputs=[a.grad, b.grad], device=device)
    np.testing.assert_array_equal(a.grad.numpy(), [3., 20.])
    np.testing.assert_array_equal(b.grad.numpy(), [5., 0.])
    np.testing.assert_array_equal(a.numpy(), [1., 2.])
    # Matrix-free solvers reuse external seeds across transpose products.
    external = array([7., 8.])
    a.grad.zero_()
    wp.launch(overwrite, 2, inputs=[a, b], adjoint=True, adj_inputs=[a.grad, external], device=device)
    np.testing.assert_array_equal(a.grad.numpy(), [0., 16.])
    np.testing.assert_array_equal(external.numpy(), [7., 8.])
    b.grad.assign([7., 8.])
    b.retain_grad = True
    assert b.retain_grad
    retained = wp.array([1.], dtype=wp.float64, device=device, requires_grad=True, retain_grad=True)
    assert retained.retain_grad
    retained.requires_grad = False
    assert not retained.retain_grad
    with np.testing.assert_raises(ValueError):
        retained.retain_grad = True
    a.grad.zero_()
    wp.launch(overwrite, 2, inputs=[a, b], adjoint=True, adj_inputs=[a.grad, b.grad], device=device)
    np.testing.assert_array_equal(a.grad.numpy(), [0., 16.])
    np.testing.assert_array_equal(b.grad.numpy(), [7., 8.])
    values = np.array([-2., 0.2, 3.])
    seeds = np.array([3., -5., 4.])
    x = array(values)
    p = array([2.])
    y = wp.zeros_like(x, requires_grad=True)
    y.grad.assign(seeds)
    cmd = wp.launch(nonlinear, 3, inputs=[x, p], outputs=[y], device=device,
                    adjoint=True, adj_inputs=[x.grad, p.grad], adj_outputs=[y.grad], record_cmd=True)
    for repeat in (1, 2):
        y.grad.assign(seeds)
        cmd.launch()
        expected = np.where(values > 0, 2 * values + 2 * np.cos(values), 1.)
        np.testing.assert_allclose(x.grad.numpy(), repeat * seeds * expected, atol=1.e-12, rtol=1.e-12)
        np.testing.assert_allclose(p.grad.numpy(), [repeat * (seeds[1:] @ np.sin(values[1:]))], atol=1.e-12)
    np.testing.assert_array_equal(y.numpy(), [0., 0., 0.])
    np.testing.assert_array_equal(y.grad.numpy(), [0., 0., 0.])
    y.grad.assign(seeds)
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
    y.grad.assign(seeds)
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
