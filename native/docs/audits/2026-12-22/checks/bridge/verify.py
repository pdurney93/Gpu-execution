import sys
import numpy as np
import warp as wp
from src import first, second, case, case_math

def verify(target):
    wp.init()
    print('device', target, 'implementation', wp.__file__)
    for module, expected in ((first, [21, 10]), (second, [203, 101])):
        fields = module.Mesh()
        fields.left.data = wp.array(np.array([[[10,20]]], dtype=np.int32), device=target)
        fields.right.data = wp.array(np.array([[[101,202]]], dtype=np.int32), device=target)
        result = wp.zeros((1,1,2), dtype=wp.int32, device=target)
        wp.launch(module.rotate3,(1,1,2), inputs=[fields,result,0], device=target)
        actual = result.numpy().ravel().tolist()
        np.testing.assert_array_equal(actual, expected, err_msg=module.__name__)
        print(module.__name__, 'got', actual)
    for kernel in (case.atomic_where, case.atomic_ifexp):
        rows = wp.zeros(2, dtype=wp.int32, device=target)
        total = wp.zeros(1, dtype=wp.float64, device=target)
        out = wp.zeros(2, dtype=wp.float64, device=target)
        wp.launch(kernel, dim=2, inputs=[rows,total,out], device=target)
        print('sum', total.numpy(), 'out', out.numpy())
    values = np.array([np.nextafter(1., 2.), np.nextafter(-1., -2.), 0.])
    inp = wp.array(values, dtype=wp.float64, device=target)
    out = wp.zeros(3, dtype=wp.float64, device=target)
    wp.launch(case_math.angle, dim=3, inputs=[inp,out], device=target)
    print('acos', out.numpy())

if __name__ == "__main__":
    verify(sys.argv[1])
