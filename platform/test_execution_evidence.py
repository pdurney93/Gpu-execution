# SPDX-License-Identifier: AGPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark_device import check_pointwise
from warp_core import matrix


class Evidence(unittest.TestCase):
    def test_pointwise_control(self):
        control = dict(state_sha256="initial", counters=dict(
            pointwise_recorded_savings=0, pointwise_replay_savings=0))
        candidate = dict(state_sha256="initial", counters=dict(
            pointwise_recorded_savings=3, pointwise_replay_savings=6))
        check_pointwise(control, candidate)
        check_pointwise(control, control)
        with self.assertRaisesRegex(ValueError, "changed"):
            check_pointwise(control, dict(candidate, state_sha256="other"))
        with self.assertRaisesRegex(ValueError, "control"):
            check_pointwise(candidate, control)
        with self.assertRaisesRegex(ValueError, "counters"):
            check_pointwise(control, dict(candidate, counters={}))

    def test_backend_evidence(self):
        status = dict(translated=True, runs=[])
        item = dict(file="a.py", line=1, name="kernel", status=status, execution_mode="standard")
        inv = dict(definitions=[item], issues=[], engine_commit="test", allow_checked=True, allow_ordered=False)
        for software, launches, physical in [(None, 1, None), (True, 1, None), (False, 0, None), (False, 1, True)]:
            status["runs"] = [dict(backend="vulkan", completed=True, software=software, launches=launches)]
            row = matrix(["a.py"], [("a.py", 1, "kernel")], inv)["kernels"][0]
            self.assertIs(row["physical_vulkan_executed"], physical)
            self.assertIs(row["software_vulkan_executed"], True if software else None)
            self.assertIsNone(row["cpu_executed"])

    def test_native_cache_inputs(self):
        loader = Path(__file__).parent / "python" / "warp.py"
        scope = {}
        exec(compile(loader.read_text().rstrip().removesuffix("_load()"), str(loader), "exec"), scope)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "native/rust/gpu-execution"
            header = runtime / "warp-native/grid.h"
            header.parent.mkdir(parents=True)
            for crate in ("execution-ir", "gpu-execution", "gpu-execution-macros", "warp-import", "warp-compat"):
                folder = runtime.parent / crate
                folder.mkdir(exist_ok=True)
                (folder / "Cargo.toml").touch()
            importer = root / "importer"
            for path in (importer, root / "Cargo.lock", root / "Cargo.toml", header, runtime / "warp_spatial.cpp"):
                path.touch()
            report = dict(schema=1, workspace=tmp, engine="test", has_kernels=True, sources=[])
            with patch("subprocess.check_output", return_value=json.dumps(report)):
                key = scope["_key"]
                before = key(importer, [], {})
                header.write_text("changed")
                after = key(importer, [], {})
                self.assertNotEqual(before, after)
                (runtime / "warp_spatial.cpp").write_text("changed")
                self.assertNotEqual(after, key(importer, [], {}))


if __name__ == "__main__":
    unittest.main()
