# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the installed wheel with fresh, isolated Python interpreters."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


PROGRAM = """
import sys
import warp as wp
from helper import scale

@wp.kernel
def apply(x: wp.array(dtype=wp.float32)):
    i = wp.tid()
    x[i] = scale(wp.float32(2.0))

x = wp.zeros(4, dtype=wp.float32, device='cpu')
wp.launch(apply, dim=4, inputs=[x], device='cpu')
if x.numpy().tolist() != [float(sys.argv[1])] * 4:
    raise AssertionError(x.numpy())
print(wp.__file__)
"""

HELPER = """
import warp as wp

@wp.func
def scale(x: wp.float32):
    return x * 3.0
"""


def run(env, *args, failure=None):
    start = time.monotonic()
    output = subprocess.run([sys.executable, "-B", *args], capture_output=True, text=True, env=env)
    print(f"{args[0]} took {time.monotonic() - start:.3f} s")
    if failure:
        if output.returncode == 0 or failure not in output.stderr:
            raise AssertionError(output.stdout + output.stderr)
        return None
    if output.returncode:
        raise RuntimeError(output.stdout + output.stderr)
    return Path(output.stdout.strip().splitlines()[-1])


def check(root):
    cache = root / "cache"
    env = dict(os.environ, GPU_EXECUTION_CACHE=str(cache), GPU_EXECUTION_DEVICE="cpu")
    for name in ("PYTHONPATH", "GPU_EXECUTION_SOURCES", "WARP_IMPORT_ROOTS", "WARP_FLOAT"):
        env.pop(name, None)
    program = root / "run.py"
    helper = root / "helper.py"
    program.write_text(PROGRAM)
    helper.write_text(HELPER)
    initial = run(env, program, "6")
    if initial.parent.parent != cache:
        raise AssertionError(f"Expected the installed Rust loader, found {initial}")
    stamp = initial.stat().st_mtime_ns
    if run(env, program, "6") != initial or initial.stat().st_mtime_ns != stamp:
        raise AssertionError("Warm import failed to reuse its cached artifact")

    times = helper.stat()
    helper.write_text(HELPER.replace("3.0", "4.0"))
    os.utime(helper, ns=(times.st_atime_ns, times.st_mtime_ns))
    edited = run(env, program, "8")
    if edited == initial:
        raise AssertionError("Changed helper reused the old build")
    edited.write_bytes(b"invalid")
    run(env, program, "8", failure="Corrupt cached extension")
    run(dict(env, GPU_EXECUTION_DEVICE="unknown"), program, "8", failure="Unsupported GPU_EXECUTION_DEVICE")

    host = run(env, "-c", "import warp as wp; wp.init(); print(wp.__file__)")
    if host.parent.parent != cache or host in (edited, initial):
        raise AssertionError("Expected a separate host-only extension")
    print("Installed loader, cache reuse, imported helper invalidation and rejection checks passed")


GUARDED_BOUNDS = """
import sys
import warp as wp

@wp.kernel
def mix(qx: wp.array2d(dtype=wp.float64), qy: wp.array2d(dtype=wp.float64), bnd: wp.array2d(dtype=wp.int32)):
    j, i = wp.tid()
    if j < qx.shape[0]:
        qx[j, i] = wp.float64(bnd[j, i]) + wp.float64(i)
    if i < qy.shape[1]:
        qy[j, i] = wp.float64(j * 10 + i)

mode = sys.argv[1]
ny, nx = 3, 4
qx = wp.zeros((ny, nx + 1), dtype=wp.float64, device='cpu')
qy = wp.zeros((ny + 1, nx), dtype=wp.float64, device='cpu')
bnd = wp.zeros((ny, nx + 1), dtype=wp.int32, device='cpu')
if mode == 'narrow_qx':
    qx = wp.zeros((ny, nx), dtype=wp.float64, device='cpu')
elif mode == 'small_bnd':
    bnd = wp.zeros((ny - 1, nx + 1), dtype=wp.int32, device='cpu')
wp.launch(mix, dim=(ny + 1, nx + 1), inputs=[qx, qy, bnd], device='cpu')
wp.synchronize_device('cpu')
assert qx.numpy().tolist() == [[float(i) for i in range(nx + 1)] for _ in range(ny)], qx.numpy()
assert qy.numpy().tolist() == [[float(j * 10 + i) for i in range(nx)] for j in range(ny + 1)], qy.numpy()
print('guarded-bounds-ok')
"""


def check_guarded_bounds(root):
    cache = root / "guarded-cache"
    program = root / "guarded_bounds.py"
    program.write_text(GUARDED_BOUNDS)
    env = dict(os.environ, GPU_EXECUTION_CACHE=str(cache), GPU_EXECUTION_DEVICE="cpu")
    for name in ("PYTHONPATH", "GPU_EXECUTION_SOURCES", "WARP_IMPORT_ROOTS", "WARP_FLOAT"):
        env.pop(name, None)
    run(env, program, "ok")
    run(env, program, "narrow_qx", failure="array is smaller than the launch along an axis")
    run(env, program, "small_bnd", failure="array is smaller than the launch along an axis")
    print("Guarded union-grid launch acceptance and bounds rejection checks passed")


ONLY_SOURCE = """
import warp as wp

@wp.kernel
def keep_kernel(a: wp.array(dtype=wp.float32)):
    i = wp.tid()
    a[i] = a[i] + 1.0

@wp.kernel
def drop_kernel(a: wp.array(dtype=wp.float32)):
    i = wp.tid()
    a[i] = a[i] + 10.0
"""

ONLY_CHECK = """
import sys
import warp as wp
from kernels import keep_kernel, drop_kernel

mode = sys.argv[1]
a = wp.zeros(4, dtype=wp.float32, device='cpu')
if mode == 'keep_first':
    wp.launch(keep_kernel, dim=4, inputs=[a], device='cpu')
    wp.synchronize_device('cpu')
    assert a.numpy().tolist() == [1.0] * 4
    try:
        wp.launch(drop_kernel, dim=4, inputs=[a], device='cpu')
    except NotImplementedError:
        print('allowlist-ok')
    else:
        raise AssertionError('unselected kernel did not raise NotImplementedError')
else:
    wp.launch(drop_kernel, dim=4, inputs=[a], device='cpu')
    wp.synchronize_device('cpu')
    assert a.numpy().tolist() == [10.0] * 4
    try:
        wp.launch(keep_kernel, dim=4, inputs=[a], device='cpu')
    except NotImplementedError:
        print('allowlist-ok')
    else:
        raise AssertionError('unselected kernel did not raise NotImplementedError')
"""


def check_only_kernels(root):
    package = root / "only-pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "kernels.py").write_text(ONLY_SOURCE)
    program = root / "only_main.py"
    program.write_text(ONLY_CHECK)
    cache = root / "only-cache"
    base = dict(os.environ, GPU_EXECUTION_CACHE=str(cache), GPU_EXECUTION_DEVICE="cpu",
                PYTHONPATH=str(package), GPU_EXECUTION_SOURCES=str(package / "kernels.py"))
    for name in ("WARP_IMPORT_ROOTS", "WARP_FLOAT"):
        base.pop(name, None)
    run(dict(base, WARP_ONLY_KERNELS="keep_kernel"), program, "keep_first")
    # Same cache directory with a different allowlist must compile a different artifact.
    run(dict(base, WARP_ONLY_KERNELS="drop_kernel"), program, "drop_second")
    print("Kernel allowlist selection, unselected rejection and cache-key checks passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        check(Path(scratch))
        check_guarded_bounds(Path(scratch))
        check_only_kernels(Path(scratch))
