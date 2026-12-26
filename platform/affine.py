# SPDX-License-Identifier: AGPL-3.0-only
"""Use the explicitly selected compatibility extension and verify every output."""
import sys

import numpy as np
import warp as wp


@wp.kernel
def affine(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
    i = wp.tid()
    y[i] = x[i] * 3.0 + 1.0


def main(device):
    if "Rust" not in getattr(wp, "__implementation__", ""):
        raise RuntimeError("Use an isolated environment with gpu-execution-warp installed")
    wp.init()
    x = wp.array(np.arange(4, dtype=np.float32), dtype=wp.float32, device=device)
    y = wp.zeros(len(x), dtype=wp.float32, device=device)
    wp.launch(affine, dim=len(x), inputs=[x, y], device=device)
    wp.synchronize_device(device)
    result = y.numpy()
    np.testing.assert_array_equal(result, [1, 4, 7, 10])
    print(wp.__implementation__, device, result)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else wp.get_device())
