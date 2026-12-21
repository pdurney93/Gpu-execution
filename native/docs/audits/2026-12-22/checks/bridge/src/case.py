import warp as wp

@wp.kernel
def atomic_where(rows: wp.array(dtype=wp.int32), a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.where(i == 0, wp.atomic_add(a, rows[i], wp.float64(1.0)), wp.float64(-1.0))

@wp.kernel
def atomic_ifexp(rows: wp.array(dtype=wp.int32), a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = wp.atomic_add(a, rows[i], wp.float64(1.0)) if i == 0 else wp.float64(-1.0)

