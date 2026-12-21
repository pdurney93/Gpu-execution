import sys
import numpy as np
import warp as wp


def affirmative():
    print('Integer condition evaluated true')


def check(device):
    wp.init()
    value = np.array(1.25, dtype=np.float64)
    result = wp.zeros(1, dtype=wp.float64, device=device)
    with wp.ScopedCapture(device=device) as cap:
        result.fill_(value)
    value[()] = 7
    wp.capture_launch(cap.graph)
    print('captured fill expected 1.25, got', result.numpy())
    flag = wp.ones(1, dtype=wp.float32, device=device).view(wp.int32)
    try:
        wp.capture_if(flag, affirmative)
    except Exception as error:
        print('int view', type(error).__name__, error)
    for number in (16777217, wp.float64(1.000000000001)):
        full = wp.full(1, number, device=device)
        print('full', number, full.dtype, repr(full.numpy()[0]))


if __name__ == '__main__':
    check(sys.argv[1])
