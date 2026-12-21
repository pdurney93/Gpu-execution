# SPDX-License-Identifier: AGPL-3.0-only
"""Check loader policy and optional compiled Warp bindings without dispatching kernels."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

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
            ("cpu", "0", "Build warp-import"),
        ]:
            with self.subTest(selector=selector, mode=mode):
                env = dict(os.environ, GPU_EXECUTION_GPU_ONLY=mode,
                           GPU_EXECUTION_IMPORTER=str(ROOT / "missing-importer"))
                env.pop("GPU_EXECUTION_DEVICE", None)
                if selector:
                    env["GPU_EXECUTION_DEVICE"] = selector
                result = subprocess.run(
                    [sys.executable, "-B", "-c", "import warp"], cwd=ROOT / "python",
                    env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ImportError: " + expected, result.stderr)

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
