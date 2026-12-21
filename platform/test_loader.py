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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        check(Path(scratch))
