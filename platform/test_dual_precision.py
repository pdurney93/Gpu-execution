# SPDX-License-Identifier: AGPL-3.0-only
"""One cached WP_FLOAT extension serves both float64 and float32 module precision."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


MODULE = """
import os
import warp as wp

_mode = os.environ.get("TEST_WP_FLOAT", "float64")
WP_FLOAT = wp.float64 if _mode == "float64" else wp.float32

@wp.kernel
def store_linear(out: wp.array(dtype=WP_FLOAT)):
    i = wp.tid()
    out[i] = WP_FLOAT(i) + WP_FLOAT(1.5)
"""

RUNNER = """
import json
import os
import sys
from wpf import store_linear
import warp as wp

device = os.environ["DUAL_PRECISION_DEVICE"]
dtype = wp.float64 if sys.argv[1] == "float64" else wp.float32
dev = wp.get_device(device)
trace_on = device == "vulkan-software"
if trace_on:
    wp.start_kernel_trace(dev)
x = wp.zeros(4, dtype=dtype, device=device)
wp.launch(store_linear, dim=4, inputs=[x], device=device)
trace = wp.stop_kernel_trace() if trace_on else []
values = x.numpy().tolist()
expected = [1.5, 2.5, 3.5, 4.5]
assert values == expected, (values, expected)
assert x.dtype == dtype, (x.dtype, dtype)
if trace_on:
    assert trace, "no Vulkan kernels traced"
    for row in trace:
        assert row["backend"] == "vulkan" and row["software"] is True, row
print("RESULT " + json.dumps({"file": wp.__file__, "values": values}))
"""


def run_case(env, tag):
    result = subprocess.run(
        [sys.executable, "-B", env["_CHILD_SCRIPT"], tag],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stdout + "\n" + result.stderr)
    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    raise AssertionError(result.stdout + result.stderr)


def check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "wpf.py").write_text(MODULE)
        script = root / "child.py"
        script.write_text(RUNNER)
        device = os.environ.get("DUAL_PRECISION_DEVICE", "cpu")
        env = dict(
            os.environ,
            GPU_EXECUTION_CACHE=str(root / "cache"),
            GPU_EXECUTION_SOURCES=str(root / "wpf.py"),
            GPU_EXECUTION_DEVICE=device,
            GPU_EXECUTION_PROFILE="debug",
            DUAL_PRECISION_DEVICE=device,
            WARP_FLOAT="f64",
            PYTHONPATH=str(root),
            _CHILD_SCRIPT=str(script),
        )
        for key in ("WARP_ONLY_KERNELS", "WARP_CHECKED", "WARP_ORDERED", "WARP_IMPORT_ROOTS"):
            env.pop(key, None)
        for flag in ("f64", None):
            if flag is None:
                env.pop("WARP_FLOAT")
            f64 = run_case(dict(env, TEST_WP_FLOAT="float64"), "float64")
            f32 = run_case(dict(env, TEST_WP_FLOAT="float32"), "float32")
            assert f64["file"] == f32["file"], (f64, f32)
            print("dual precision OK on", device, f64["file"])


if __name__ == "__main__":
    check()
