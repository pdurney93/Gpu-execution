"""Run the maintained host regressions shipped with the standalone bridge."""
import runpy
from pathlib import Path


if __name__ == "__main__":
    native = Path(__file__).resolve().parents[5]
    runpy.run_path(str(native / "rust/warp-compat/tests/host_arrays.py"), run_name="__main__")
