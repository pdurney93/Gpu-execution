# SPDX-License-Identifier: AGPL-3.0-only
"""Smoke test a wheel in a fresh environment outside the checkout."""
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from gpu_execution.toolchain import workspace


def check():
    engine = workspace()
    assert engine.name == "_engine", "install the wheel before running this check"
    assert {p.name for p in (engine / "native/rust").iterdir()} == {
        "execution-ir", "gpu-execution", "gpu-execution-macros", "warp-import", "warp-compat",
    }
    assert 'name = "dw-' not in (engine / "Cargo.lock").read_text()
    files = distribution("gpu-execution-warp").files
    assert any(str(p).endswith("/licenses/native/LICENSE") for p in files)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(Path(__file__).with_name("affine.py"), root / "main.py")
        env = os.environ.copy()
        for key in ("PYTHONPATH", "GPU_EXECUTION_IMPORTER", "GPU_EXECUTION_SOURCES",
                    "GPU_EXECUTION_GPU_ONLY", "WARP_IMPORT_ROOTS", "WARP_ONLY_KERNELS"):
            env.pop(key, None)
        env.setdefault("GPU_EXECUTION_CACHE", str(root / "cache"))

        def run(*args):
            return subprocess.check_output(args, cwd=root, env=env, text=True)

        plan = json.loads(run("warp-import", "plan", "main.py"))
        assert [row["kernel"] for row in plan["kernels"]] == ["affine"]
        command = ("gpu-execution", "run", ".", "--entry", "main.py", "--device", "cpu")
        run(*command, "--preflight")
        first = run(*command, "--stats", "stats.json")
        assert "Rust" in first and json.loads((root / "stats.json").read_text())["device"] == "cpu"
        assert first == run(*command)
        assert not (engine / "target").exists()
        assert not (root / "target").exists()


if __name__ == "__main__":
    check()
