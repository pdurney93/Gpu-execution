# SPDX-License-Identifier: AGPL-3.0-only
"""Check loader policy and optional compiled Warp bindings without dispatching kernels."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent


class GPUOnly(unittest.TestCase):
    def test_loader(self):
        for selector, mode, expected in [
            (None, "1", "GPU-only mode requires"),
            ("cpu", "1", "GPU-only mode requires"),
            ("vulkan-software", "1", "GPU-only mode requires"),
            ("vulkan:0", "true", "GPU_EXECUTION_GPU_ONLY must be"),
            ("vulkan:0", "1", "Build warp-import"),
            ("arc", "1", "Build warp-import"),
            ("cuda", "1", "Build warp-import"),
            ("cuda:0", "1", "Build warp-import"),
            ("rocm", "1", "Build warp-import"),
            ("cuda:1", "1", "Unsupported GPU_EXECUTION_DEVICE"),
            ("cpu", "0", "Build warp-import"),
        ]:
            with self.subTest(selector=selector, mode=mode):
                env = dict(os.environ, GPU_EXECUTION_GPU_ONLY=mode, GPU_EXECUTION_RUNTIME="aot",
                           GPU_EXECUTION_IMPORTER=str(ROOT / "missing-importer"))
                env.pop("GPU_EXECUTION_DEVICE", None)
                if selector:
                    env["GPU_EXECUTION_DEVICE"] = selector
                result = subprocess.run(
                    [sys.executable, "-B", "-c", "import warp"], cwd=ROOT / "python",
                    env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ImportError: " + expected, result.stderr)

    def test_backend_selection(self):
        loader = ROOT / "python" / "warp.py"
        scope = {}
        exec(compile(loader.read_text().rstrip().removesuffix("_load()"), str(loader), "exec"), scope)
        for selector, backend in [("cuda", "cuda"), ("cuda:0", "cuda"), ("rocm", "rocm"),
                                  ("arc", "vulkan"), ("vulkan:1", "vulkan")]:
            with self.subTest(selector=selector), tempfile.TemporaryDirectory() as tmp:
                env = dict(GPU_EXECUTION_DEVICE=selector, GPU_EXECUTION_GPU_ONLY="1", GPU_EXECUTION_RUNTIME="aot",
                           GPU_EXECUTION_IMPORTER=sys.executable, GPU_EXECUTION_PROFILE="release",
                           GPU_EXECUTION_CACHE=str(Path(tmp) / "cache"), GPU_EXECUTION_SOURCES=str(loader))
                with patch.dict(os.environ, env), patch.dict(scope, {"_key": Mock(side_effect=StopIteration)}):
                    with self.assertRaises(StopIteration):
                        scope["_compile"]()
                    self.assertEqual(scope["_key"].call_args.args[2], [backend, "--release"])

    @unittest.skipUnless(os.environ.get("GPU_ONLY_EXTENSION"), "set GPU_ONLY_EXTENSION to extension directory")
    def test_extension(self):
        extension = Path(os.environ["GPU_ONLY_EXTENSION"]).resolve()
        settings = patch.dict(os.environ, GPU_EXECUTION_GPU_ONLY="1", GPU_EXECUTION_DEVICE="vulkan:0")
        settings.start()
        self.addCleanup(settings.stop)
        sys.path.insert(0, str(extension))
        self.addCleanup(sys.path.remove, str(extension))
        import warp as wp

        self.assertEqual(Path(wp.__file__).resolve().parent, extension)
        self.assertTrue(wp.__implementation__.startswith("gpu-execution"))
        self.assertFalse(any(d.is_cpu or str(d) == "vulkan-software" for d in wp.get_devices()))
        for selector in ("cpu", "vulkan-software"):
            with self.assertRaisesRegex(ValueError, "GPU-only mode rejects"):
                wp.ScopedDevice(selector)
            with self.assertRaisesRegex(ValueError, "GPU-only mode rejects"):
                wp.zeros(4, dtype=wp.float32, device=selector)


if __name__ == "__main__":
    unittest.main()
