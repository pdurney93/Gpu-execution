"""Check whether a field-path change invalidates the compiled extension."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DRIVER = """
import first
import numpy as np
import warp as wp
fields = first.Mesh()
fields.left.data = wp.array(np.array([[[10, 20]]], dtype=np.int32), device='cpu')
fields.right.data = wp.array(np.array([[[101, 202]]], dtype=np.int32), device='cpu')
result = wp.zeros((1, 1, 2), dtype=wp.int32, device='cpu')
wp.launch(first.rotate3, (1, 1, 2), inputs=[fields, result, 0], device='cpu')
print('Requested right field after compiling left. Expected rejection or [203, 101]. Got',
      result.numpy().ravel().tolist())
"""


def check(importer):
    env = os.environ.copy()
    env.update(WARP_CHECKED='1', WARP_ORDERED='0', WARP_FLOAT='f64', GPU_EXECUTION_DEVICE='cpu')
    env.pop('WARP_IMPORT_ROOTS', None)
    src = Path(__file__).resolve().with_name('src')
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        code = work / 'input'
        code.mkdir()
        extension = work / 'bridge'
        shutil.copy(src / 'first.py', code / 'first.py')
        subprocess.run([importer, 'build', code, extension, 'cpu', '--strict'], check=True, env=env)
        shutil.copy(src / 'second.py', code / 'first.py')
        env['PYTHONPATH'] = os.pathsep.join([str(extension), str(code)])
        subprocess.run([sys.executable, '-B', '-c', DRIVER], cwd=work, check=True, env=env)


if __name__ == '__main__':
    check(str(Path(sys.argv[1]).resolve()))
