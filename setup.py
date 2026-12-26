# SPDX-License-Identifier: AGPL-3.0-only
"""Bundle the five platform crates. Python wheels contain portable sources."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


def standalone(root):
    manifest = root / "Cargo.toml"
    text = manifest.read_text(encoding="utf-8")
    if "default-members =" in text:
        # Drop the historical solver members. Cargo removes only unreachable
        # lock entries and reconciles version-qualified dependency names.
        prefix, members = text.split("default-members =", 1)
        text = prefix.split("members =", 1)[0] + "members =" + members
        manifest.unlink()  # The sdist command can use hard links.
        manifest.write_text(text, encoding="utf-8")
        lock = root / "Cargo.lock"
        original = lock.read_bytes()
        lock.unlink()
        lock.write_bytes(original)
        subprocess.run(["cargo", "tree", "-p", "warp-import", "--depth", "0"],
                       cwd=root, check=True, stdout=subprocess.DEVNULL)


class SourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        standalone(Path(base_dir))


class BuildPython(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        self.run_command("egg_info")
        with TemporaryDirectory() as temp:
            src = Path(temp)
            for name in self.get_finalized_command("egg_info").filelist.files:
                path = Path(name)
                if path.parts[:2] == ("native", "rust") or name in {"Cargo.toml", "Cargo.lock"}:
                    dest = src / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, dest)
            standalone(src)
            shutil.copytree(src, Path(self.build_lib) / "gpu_execution/_engine", dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildPython, "sdist": SourceDistribution})
