"""Exercise checked field identity in fresh interpreters, including stale source."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def launch(module, target, expected):
    import numpy as np
    import warp as wp

    fields = module.Mesh()
    fields.left.data = wp.array(np.array([[[10, 20]]], dtype=np.int32), device=target)
    fields.right.data = wp.array(np.array([[[101, 202]]], dtype=np.int32), device=target)
    result = wp.zeros((1, 1, 2), dtype=wp.int32, device=target)
    wp.launch(module.rotate3, (1, 1, 2), inputs=[fields, result, 0], device=target)
    np.testing.assert_array_equal(result.numpy().ravel(), expected)
    print(target, module.__name__, module.rotate3.translation_id, expected)


def run_driver(mode, target):
    import first

    if mode == "stale":
        try:
            launch(first, target, [203, 101])
        except NotImplementedError as error:
            if "source is new or changed" not in str(error):
                raise
            print(target, "rejected stale field binding")
        else:
            raise AssertionError("stale extension accepted a changed field path")
        return

    import second

    if first.rotate3.translation_id == second.rotate3.translation_id:
        raise AssertionError("nested field paths share a translation ID")
    launch(first, target, [21, 10])
    launch(second, target, [203, 101])


def check(importer, target):
    env = os.environ.copy()
    env.update(WARP_CHECKED="1", WARP_ORDERED="0", WARP_FLOAT="f64", GPU_EXECUTION_DEVICE=target)
    env.pop("WARP_IMPORT_ROOTS", None)
    src = Path(__file__).resolve().with_name("src")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        code = work / "input"
        code.mkdir()
        left = code / "first.py"
        right = code / "second.py"
        shutil.copy(src / "second.py", right)
        for mode, files in (("both", [left, right]), ("reverse", [right, left]), ("stale", [left])):
            shutil.copy(src / "first.py", left)
            extension = work / mode
            args = [importer, "build", files[0], extension, target, "--strict"]
            for path in files[1:]:
                args.extend(["--also", path])
            subprocess.run(args, check=True, env=env)
            if mode == "stale":
                shutil.copy(right, left)
            env["PYTHONPATH"] = os.pathsep.join([str(extension), str(code)])
            subprocess.run(
                [sys.executable, "-B", Path(__file__).resolve(), "--driver", mode, target],
                cwd=work, check=True, env=env,
            )


if __name__ == "__main__":
    if sys.argv[1] == "--driver":
        run_driver(*sys.argv[2:])
    else:
        check(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "cpu")
