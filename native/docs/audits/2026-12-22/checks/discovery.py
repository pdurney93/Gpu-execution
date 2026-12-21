"""Run two strict scans with identical executable statements."""
import subprocess
import sys
import tempfile
from pathlib import Path

OPS = """import warp as wp

def register(fn):
    return wp.kernel(fn)

@wp.kernel
def direct(arr: wp.array(dtype=int)):
    i = wp.tid()
    arr[i] = i
"""

MORE = """import warp as wp
from .ops import register

@register
def custom(arr: wp.array(dtype=int)):
    i = wp.tid()
    arr[i] = i + 1
"""


def check(importer):
    with tempfile.TemporaryDirectory() as scratch:
        package = Path(scratch) / 'registration'
        package.mkdir()
        (package / '__init__.py').touch()
        (package / 'ops.py').write_text(OPS)
        for note in ['', '\n# kernel\n']:
            (package / 'more.py').write_text(MORE + note)
            print('With comment' if note else 'Without comment', flush=True)
            subprocess.run([importer, 'audit', package, '--strict'], check=True)


if __name__ == '__main__':
    check(sys.argv[1])
