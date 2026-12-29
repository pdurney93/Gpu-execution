# SPDX-License-Identifier: AGPL-3.0-only
"""Execute the numerical regressions through the installed compatibility layer."""
import os

import numpy as np
import warp as wp


@wp.kernel
def ordered(idx: wp.array(dtype=wp.int32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    j = idx[i]
    wp.atomic_add(y, j, wp.float32(1.0))
    wp.atomic_add(y, j, wp.float32(-16777216.0))


@wp.kernel
def fixed(y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    wp.atomic_add(y, 0, wp.float32(1.0))
    wp.atomic_sub(y, 0, wp.float32(16777216.0))


@wp.kernel
def checked(idx: wp.array(dtype=wp.int32), idx2: wp.array(dtype=wp.int32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    j = idx[i]
    wp.atomic_add(y, j, wp.float32(1.0))
    wp.atomic_add(y, idx2[i], wp.float32(-16777216.0))


@wp.kernel
def add_vertical_link_residual(upper: wp.array(dtype=wp.int32), lower: wp.array(dtype=wp.int32),
                               conductance: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
                               fixed: wp.array(dtype=wp.int32), x: wp.array(ndim=1),
                               residual: wp.array(ndim=1)):
    edge = wp.tid()
    a, b = upper[edge], lower[edge]
    g = type(x[0])(conductance[edge])
    if active[a] != 0 and fixed[a] == 0:
        wp.atomic_add(residual, a, g * x[b])
    if active[b] != 0 and fixed[b] == 0:
        wp.atomic_add(residual, b, g * x[a])


@wp.kernel
def prior_value(parent: wp.array(dtype=wp.int32), links: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    j = links[i]
    v = wp.atomic_cas(parent, j, 0, 128)
    # Keep these operations unrolled to cross the sparse CPU compilation threshold.
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    v = v + 1
    out[i] = v


@wp.func
def splitmix_uniform(seed: wp.uint64, pid: wp.int64) -> wp.float64:
    key = seed ^ (wp.uint64(pid + wp.int64(1)) * wp.uint64(0x9E3779B97F4A7C15))
    z = key + wp.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    z = z ^ (z >> wp.uint64(31))
    return wp.float64(z >> wp.uint64(12)) * wp.float64(2.220446049250313e-16)


@wp.kernel
def hash_out(seed: wp.array(dtype=wp.uint64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = splitmix_uniform(seed[i], wp.int64(i))


def check():
    device = os.environ.get("GPU_EXECUTION_DEVICE", "cpu")
    wp.init()

    def upload(values, dtype=np.int32):
        return wp.array(np.array(values, dtype=dtype), device=device)

    wp.start_kernel_trace(wp.get_device(device))
    for kernel in (ordered, checked):
        index = upload([0])
        out = upload([16777216], np.float32)
        inputs = [index, out] if kernel is ordered else [index, upload([0]), out]
        wp.launch(kernel, dim=1, inputs=inputs, device=device)
        np.testing.assert_array_equal(out.numpy(), [0])

    out = upload([16777216], np.float32)
    wp.launch(fixed, dim=1, inputs=[out], device=device)
    np.testing.assert_array_equal(out.numpy(), [0])

    # Two updates per lane. Exercise tiny, direct, scalar and grouped packets.
    # At 2**24 adding one rounds away in FP32, but must survive in FP64.
    cases = [
        (1, np.float32, [16777216], [16777216]),
        (20, np.float32, [16777216], [16777216]),
        (300, np.float32, [16777216], [16777216]),
        (300, np.float64, [16777216], [16777816]),
        (300, np.float32, [16777216, 1], [16777216, 301]),
        (16384, np.float32, [1], [32769]),
        (16385, np.float32, [1], [32771]),
    ]
    for count, dtype, initial, expected in cases:
        cells = len(initial)
        index = np.arange(count) % cells
        out = upload(initial, dtype)
        args = [upload(index), upload(index), upload([1] * count, np.float64),
                upload([1] * cells), upload([0] * cells), upload([1] * cells, dtype), out]
        wp.launch(add_vertical_link_residual, dim=count, inputs=args, device=device)
        np.testing.assert_array_equal(out.numpy(), expected)

    parent, out = upload([7, 8, 0]), upload([0, 0, 0])
    wp.launch(prior_value, dim=3, inputs=[parent, upload([1, 0, 2]), out], device=device)
    np.testing.assert_array_equal(parent.numpy(), [7, 8, 128])
    np.testing.assert_array_equal(out.numpy(), [38, 37, 30])

    out = wp.zeros(3, dtype=wp.float64, device=device)
    wp.launch(hash_out, dim=3, inputs=[upload([1, 2, 7], np.uint64), out], device=device)
    # Independent NVIDIA Warp 1.17 CPU outputs.
    np.testing.assert_array_equal(out.numpy(), [0.9125972035944532, 0.8157512234965083, 0.15940421119544657])
    rows = wp.stop_kernel_trace()
    paths = {row["name"]: row["execution_path"] for row in rows}
    assert sum(row["launches"] for row in rows) == 5 + len(cases) and all(row["completed"] for row in rows)
    if device == "cpu":
        assert paths["prior_value"] == "compiled_cpu_sparse", paths
    else:
        # File-backed and ahead-of-time builds have different lowering
        # contracts. Check the exact path for each, including GPU residency.
        portable = hasattr(wp, "translation_stats")
        expected_path = "checked_device_interpreter" if portable else "compiled_device"
        assert paths["ordered"] == expected_path, paths
        assert paths["hash_out"] == expected_path, paths
        assert paths["checked"] == "checked_device_interpreter", paths
        assert all(row["device"] == device for row in rows)
        if device.startswith("vulkan:"):
            assert all(row["backend"] == "vulkan" and not row["software"] for row in rows)
    print("Numerics passed", device, paths)


if __name__ == "__main__":
    check()
