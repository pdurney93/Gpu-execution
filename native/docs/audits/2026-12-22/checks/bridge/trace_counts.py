"""A masked launch can submit auxiliary work without running the user kernel."""
import sys

import numpy as np
import warp as wp
from src.atoms import accumulate


def check(device):
    values = wp.array(np.array([1., 7.]), device=device)
    masked = wp.array(np.array([-1, -1], dtype=np.int32), device=device)
    active = wp.array(np.array([-1, 0], dtype=np.int32), device=device)
    dest = wp.zeros(1, dtype=wp.float64, device=device)
    prior = wp.zeros(2, dtype=wp.float64, device=device)

    def submit(keys):
        wp.launch(accumulate, 2, inputs=[keys, values, dest, prior], device=device)

    wp.start_kernel_trace(device)
    before = wp.device_stats(device)
    submit(masked)
    cold = wp.device_stats(device)
    submit(masked)
    warm = wp.device_stats(device)
    submit(active)
    submit(masked)
    rows = wp.stop_kernel_trace()
    if warm["dispatches"] != cold["dispatches"]:
        raise AssertionError("cached all-masked map dispatched work")
    if len(rows) != 2:
        raise AssertionError(rows)
    skipped, ran = rows
    if (skipped["completed"] or skipped["outcome"] != "skipped"
            or skipped["skip_reason"] != "all_rows_masked"
            or skipped["execution_path"] != "skipped"
            or skipped["launches"] != 0 or skipped["skipped_launches"] != 3):
        raise AssertionError(skipped)
    if (not ran["completed"] or ran["outcome"] != "completed"
            or ran["launches"] != 1 or ran["skipped_launches"] != 0):
        raise AssertionError(ran)
    np.testing.assert_array_equal(dest.numpy(), [7.])
    print(device, "masked auxiliary dispatches", cold["dispatches"] - before["dispatches"],
          "cached dispatches", warm["dispatches"] - cold["dispatches"],
          "skipped", skipped["skipped_launches"], "completed", ran["launches"])


if __name__ == "__main__":
    for target in sys.argv[1:] or ("cpu", "vulkan-software"):
        check(target)
