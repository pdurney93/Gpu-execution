import sys
from pathlib import Path

import numpy as np
import warp as wp
from src.manning import power_manning


def compare(field, reference, label):
    difference = np.abs(field.astype(np.float32).view(np.int32).astype(np.int64)
                        - reference.astype(np.float32).view(np.int32).astype(np.int64))
    print(label, 'changed', int(np.count_nonzero(difference)), 'max ULP', int(difference.max()))


def check(target, reference):
    wp.init()
    depth = np.arange(1, 100001, dtype=np.float64) / 10000.
    x = wp.array(depth, dtype=wp.float64, device=target)
    direct = wp.zeros(len(depth), dtype=wp.float64, device=target)
    temporary = wp.zeros(len(depth), dtype=wp.float64, device=target)
    wp.launch(power_manning, dim=len(depth), inputs=[x, direct, temporary], device=target)
    if not hasattr(wp, 'device_stats'):
        with reference.open('xb') as stream:
            np.save(stream, direct.numpy())
    control = np.load(reference, allow_pickle=False)
    compare(direct.numpy(), control, 'direct versus Warp')
    compare(temporary.numpy(), control, 'temporary versus Warp')


if __name__ == '__main__':
    check(sys.argv[1], Path(sys.argv[2]))
