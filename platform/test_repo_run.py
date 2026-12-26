# SPDX-License-Identifier: AGPL-3.0-only
"""Test the installed launcher with a src-layout package and script arguments."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ENTRY = """
from pathlib import Path
import sys
import warp as wp
from demo import evaluate

Path("started").touch()
out = wp.zeros(3, dtype=wp.float32)
wp.launch(evaluate, dim=3, inputs=[out])
assert out.numpy().tolist() == [1., 2., 3.]
assert sys.argv[1:] == ["--model-option", "arg with spaces"]
"""

KERNEL = """
import warp as wp
from .helper import increment

@wp.kernel
def evaluate(out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    out[i] = increment(wp.float32(i))
"""

HELPER = """
import warp as wp

@wp.func
def increment(x: wp.float32):
    return x + 1.0
"""


def check(root):
    package = root / "src/demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .kernels import evaluate\n")
    (package / "helper.py").write_text(HELPER)
    kernels = package / "kernels.py"
    kernels.write_text(KERNEL)
    (root / "main.py").write_text(ENTRY)
    (root / "unreachable.py").write_text("not valid Python!")
    start = root / "started"
    trace = root / "trace.json"
    stats = root / "stats.json"
    device = os.getenv("GPU_EXECUTION_DEVICE", "cpu")
    binary = os.getenv("GPU_EXECUTION_BIN")
    command = [binary, "run"] if binary else [sys.executable, "-I", "-m", "gpu_execution_run"]

    def run(*options, error=None):
        proc = subprocess.run([*command, root, "--entry", "main.py", "--device", device, *options],
                              env=dict(os.environ, GPU_EXECUTION_PYTHON=sys.executable),
                              capture_output=True, text=True)
        if error is None:
            assert proc.returncode == 0, proc.stderr
        else:
            assert proc.returncode and error in proc.stderr, proc.stderr

    run("--preflight")
    run("--kernel", "unknown", error="missing kernel unknown")
    if device in ("cpu", "vulkan-software"):
        run("--gpu-only", error="requires physical hardware")
    kernels.write_text(KERNEL + "\n@wp.kernel\ndef unsupported():\n    mystery()\n")
    run(error="unsupported")
    manifest = root / "workflow.json"
    manifest.write_text(json.dumps({"sources": ["src/demo/kernels.py"], "names": ["evaluate"]}))
    run("--preflight", "--manifest", manifest)
    run("--preflight", "--source", "unreachable.py", error="preflight failed")
    assert not start.exists()
    run("--kernel", "evaluate", "--trace", trace, "--stats", stats, "--", "--model-option", "arg with spaces")
    assert start.is_file()
    assert json.loads(stats.read_text())["counters"]["peak_bytes"] >= 12
    rows = json.loads(trace.read_text())
    assert len(rows) == 1 and rows[0]["name"] == "evaluate" and rows[0]["completed"]
    assert rows[0]["device"] == device
    print("Repository launcher passed", device)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
