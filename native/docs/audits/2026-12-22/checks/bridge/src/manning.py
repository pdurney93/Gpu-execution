import numpy as np
import warp as wp

@wp.kernel
def power_manning(x: wp.array(dtype=wp.float64), direct: wp.array(dtype=wp.float64), indirect: wp.array(dtype=wp.float64)):
    i = wp.tid()
    h = x[i]
    direct[i] = wp.float64(wp.pow(wp.float32(h), wp.float32(7.0) / wp.float32(3.0)))
    temp = wp.pow(wp.float32(h), wp.float32(7.0) / wp.float32(3.0))
    indirect[i] = wp.float64(temp)

