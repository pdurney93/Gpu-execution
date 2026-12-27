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
    run("--preflight", "--source", "src/demo")
    run("--preflight", "--source", "src", "--kernel", "evaluate")
    (root / "main.py").write_text(ENTRY.replace(
        "from demo import evaluate", 'import importlib; evaluate = importlib.import_module(sys.argv[1]).evaluate'
    ))
    run("--preflight", error="no kernels found")
    run("--preflight", "--source", "src/demo", "--kernel", "evaluate")
    for statement in (
        'import importlib as il; evaluate = il.import_module("demo.kernels").evaluate',
        'from importlib import import_module as load; evaluate = load(".kernels", "demo").evaluate',
        'evaluate = __import__("demo.kernels", fromlist=["evaluate"]).evaluate',
    ):
        (root / "main.py").write_text(ENTRY.replace("from demo import evaluate", statement))
        run("--preflight", "--kernel", "evaluate")
    (root / "main.py").write_text(ENTRY)
    (package / "__init__.py").write_text(
        'from importlib import import_module\nevaluate = import_module(".kernels", __package__).evaluate\n'
    )
    run("--preflight", "--kernel", "evaluate")
    run("--source", "..", error="inside")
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
    # A plain Python launch must discover the same dynamically loaded kernel.
    kernels.write_text(KERNEL)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), GPU_EXECUTION_DEVICE=device)
    for name in ("GPU_EXECUTION_SOURCES", "WARP_IMPORT_ROOTS", "WARP_ONLY_KERNELS",
                 "WARP_CHECKED", "WARP_ORDERED", "WARP_FLOAT"):
        env.pop(name, None)
    subprocess.run([sys.executable, root / "main.py", "--model-option", "arg with spaces"],
                   cwd=root, env=env, check=True)
    # Resolve imports inside the host function and track helper-only edits.
    (root / "main.py").write_text("""
def solve():
    import warp as wp
    from demo import helper

    @wp.kernel
    def evaluate(out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = helper.increment(wp.float32(i))

    out = wp.zeros(2, dtype=wp.float32)
    wp.launch(evaluate, dim=2, inputs=[out])
    return out.numpy().tolist()

import sys
assert solve() == [float(sys.argv[1]), float(sys.argv[1]) + 1.]
""")
    (package / "__init__.py").write_text("")
    run("--kernel", "solve.evaluate", "--", "1")
    (package / "helper.py").write_text(HELPER.replace("1.0", "2.0"))
    run("--kernel", "solve.evaluate", "--", "2")
    print("Repository launcher passed", device)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
