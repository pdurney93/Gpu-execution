# SPDX-License-Identifier: AGPL-3.0-only
"""Host regressions shared by Warp 1.17 CPU and the compiled bridge."""
import sys

import numpy as np
import warp as wp


def check(device):
    wp.init()
    value = np.array(1.25, dtype=np.float64)
    result = wp.zeros(1, dtype=wp.float64, device=device)
    with wp.ScopedCapture(device=device) as cap:
        result.fill_(value)
    for changed in (7, -42):
        value[()] = changed
        result.zero_()
        wp.capture_launch(cap.graph)
        np.testing.assert_array_equal(result.numpy(), [1.25])

    backing = wp.ones(1, dtype=wp.float32, device=device)
    flag = backing.view(wp.int32)

    def affirmative():
        result.fill_(12.0)

    def negative():
        result.fill_(-3.0)

    wp.capture_if(flag, affirmative, negative)
    np.testing.assert_array_equal(result.numpy(), [12.0])
    # The storage now holds int32. Reject the float view regardless.
    try:
        wp.capture_if(backing, affirmative)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError("capture_if accepted a float view")
    with wp.ScopedCapture(device=device) as conditional:
        wp.capture_if(flag, affirmative, negative)
    for number, expected in ((0.0, -3.0), (1.0, 12.0)):
        backing.fill_(number)
        wp.capture_launch(conditional.graph)
        np.testing.assert_array_equal(result.numpy(), [expected])
    wp.capture_while(flag, flag.zero_)
    np.testing.assert_array_equal(backing.numpy(), [0.0])

    for number, dtype, expected in (
        (16777217, wp.int32, 16777217),
        (wp.float64(1.000000000001), wp.float64, 1.000000000001),
        (1.000000000001, wp.float32, 1.0),
    ):
        full = wp.full(1, number, device=device)
        if full.dtype != dtype:
            raise AssertionError((number, full.dtype, dtype))
        np.testing.assert_array_equal(full.numpy(), [expected])
    if wp.ones(1, device=device).dtype != wp.float32:
        raise AssertionError("ones must default to float32")
    print("Graph capture, integer views and scalar inference passed on", device)


def check_shape(device):
    for raw, dtype in (
        (np.array([1.000000000001, -2.0], dtype=np.float64), wp.float64),
        (np.array([16777217, -16777217], dtype=np.int32), wp.int32),
    ):
        for copy in (True, False):
            src = wp.array(raw, shape=(2, 1), device=device, copy=copy)
            if src.dtype != dtype:
                raise AssertionError((src.dtype, dtype))
            np.testing.assert_array_equal(src.numpy(), raw.reshape(2, 1))
            for result, value in (
                (wp.full_like(src, raw[0].item()), raw[0]),
                (wp.ones_like(src, device=device), 1),
                (wp.zeros_like(src, device=device), 0),
            ):
                if result.dtype != dtype or str(result.device) != device:
                    raise AssertionError((result.dtype, result.device))
                np.testing.assert_array_equal(result.numpy(), np.full((2, 1), value))
    print("Reshape inference and template allocations passed on", device)


def check_overlap():
    # Distinct Rust buffers can write back into intersecting borrowed memory.
    raw = np.array([1., 2., 3., 4.])
    source = wp.array(raw[:3], device="cpu", copy=False)
    other = wp.array(raw[1:], device="cpu", copy=False)
    for i in (0, 2):
        result = wp.array(raw[i:i + 1], device="cpu", copy=False)
        try:
            wp.utils.array_sum(source, out=result)
        except ValueError as err:
            if "overlap" not in str(err):
                raise
        else:
            raise AssertionError("array_sum overwrote input through a borrowed view")
        np.testing.assert_array_equal(raw, [1., 2., 3., 4.])
    # Only the second operand overlaps. Reject while recording.
    result = wp.array(raw[3:], device="cpu", copy=False)
    try:
        with wp.ScopedCapture(device="cpu"):
            wp.utils.array_inner(source, other, out=result)
    except ValueError as err:
        if "overlap" not in str(err):
            raise
    else:
        raise AssertionError("captured inner product allowed overlapping output")
    np.testing.assert_array_equal(raw, [1., 2., 3., 4.])
    wp.utils.array_sum(source, out=result)
    np.testing.assert_array_equal(raw, [1., 2., 3., 6.])
    print("Overlapping and adjacent reduction checks passed on cpu")

if __name__ == "__main__":
    check(sys.argv[1])
    check_shape(sys.argv[1])
    if sys.argv[1] == "cpu" and hasattr(wp, "device_stats"):
        check_overlap()
