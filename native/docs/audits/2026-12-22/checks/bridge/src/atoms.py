import warp as wp

@wp.kernel
def accumulate(tags: wp.array(dtype=int), values: wp.array(dtype=wp.float64), dest: wp.array(dtype=wp.float64), prior: wp.array(dtype=wp.float64)):
    i = wp.tid()
    key = tags[i]
    if key < 0:
        return
    prior[i] = wp.atomic_add(dest,key,values[i])
