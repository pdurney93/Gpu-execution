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


if __name__ == "__main__":
    check(sys.argv[1])
