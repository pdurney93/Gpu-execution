import numpy as np
import warp as wp

@wp.kernel
def angle(inp: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.acos(inp[i])

