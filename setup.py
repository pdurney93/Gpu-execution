# SPDX-License-Identifier: AGPL-3.0-only
"""Bundle the five platform crates. Python wheels contain portable sources."""
import hashlib
import json
import os
from pathlib import Path
import sys
import shutil
import subprocess

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build import build
from setuptools.command.build_py import build_py


class Build(build):
    def finalize_options(self):
        super().finalize_options()
        if os.getenv("GPU_EXECUTION_NATIVE_WHEEL"):
            self.build_lib = self.build_platlib
            if os.getenv("GPU_EXECUTION_NATIVE_WHEEL") in ("direct", "cpu"):
                self.build_lib += "-" + os.environ["GPU_EXECUTION_NATIVE_WHEEL"]


class Wheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.native = os.getenv("GPU_EXECUTION_NATIVE_WHEEL")
        if self.native:
            if self.native == "cpu":
                if sys.platform not in ("linux", "win32", "darwin"):
                    raise ValueError("select cpu on Linux, Windows or macOS")
            elif self.native not in ("debug", "release", "direct") or sys.platform not in ("linux", "win32"):
                raise ValueError("select debug, release, direct or cpu on Linux or Windows")
            self.root_is_pure = False

    def get_tag(self):
        if self.native == "cpu" and sys.platform == "darwin":
            # A universal Python can launch Cargo, but Cargo produces one
            # executable for its host by default. Advertise only that slice.
            from platform import mac_ver, machine
            target = os.getenv("MACOSX_DEPLOYMENT_TARGET") or mac_ver()[0]
            major, minor, *_ = (target + ".0").split(".")
            if int(major) >= 11:
                minor = "0"
            return "py3", "none", f"macosx_{major}_{minor}_{machine()}"
        if self.native in ("direct", "cpu"):
            return "py3", "none", super().get_tag()[2]
        if self.native:
            return "cp310", "abi3", super().get_tag()[2]
        return super().get_tag()


def native_tools(dest, profile):
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_")}
    env.setdefault("PYO3_PYTHON", sys.executable)
    target = Path(env.get("CARGO_TARGET_DIR", "target")).absolute()
    command = ["cargo", "build", "--locked", "--target-dir", str(target)]
    direct = profile == "direct"
    cpu = profile == "cpu"
    if direct or cpu:
        profile = "release"
    if profile == "release":
        command.append("--release")
    windows = sys.platform == "win32"
    files = {}
    if cpu:
        manifest = Path("native/rust/surface-cpu/Cargo.toml")
        subprocess.run([*command, "--manifest-path", str(manifest)], env=env, check=True)
        worker = "surface-cpu.exe" if windows else "surface-cpu"
        files[worker] = worker
    elif direct:
        manifest = Path("native/rust/vulkan-solver/Cargo.toml")
        subprocess.run([*command, "--manifest-path", str(manifest), "--features", "hydrology"],
                       env=env, check=True)
        worker = "finite-volume.exe" if windows else "finite-volume"
        files[worker] = worker
    else:
        runtime = "vulkan-cache" if env.get("GPU_EXECUTION_BUILD_SPIRV_CACHE") == "1" else "vulkan"
        # Resolve the shared Vulkan dependency graph once for all three outputs.
        subprocess.run([*command, "-p", "warp-import", "-p", "gpu-execution", "-p", "warp-compat",
                        "--features", f"warp-compat/portable,warp-compat/{runtime}"], env=env, check=True)
        files = {"warp.pyd": "warp.dll"} if windows else {"warp.so": "libwarp.so"}
        for name in ("warp-import", "gpu-execution"):
            binary = name + (".exe" if windows else "")
            files[binary] = binary
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, source in files.items():
        path = dest / name
        shutil.copy(target / profile / source, path)
        with path.open("rb") as stream:
            h = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                h.update(block)
            hashes[name] = h.hexdigest()
    (dest / "sha256.json").write_text(json.dumps(hashes), encoding="ascii")


class BuildPython(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if os.getenv("GPU_EXECUTION_NATIVE_WHEEL") == "cpu":
            return [m for m in modules if m[1] in ("__init__", "finite_volume", "surface", "surface_cpu", "leaf", "leaf_cpu", "toolchain")]
        if os.getenv("GPU_EXECUTION_NATIVE_WHEEL") == "direct":
            return [m for m in modules if m[1] in ("__init__", "finite_volume", "surface", "leaf", "transport", "toolchain")]
        return modules

    def run(self):
        direct = os.getenv("GPU_EXECUTION_NATIVE_WHEEL") in ("direct", "cpu")
        if direct:
            self.py_modules = []
            self.distribution.entry_points = {}
        super().run()
        if self.editable_mode:
            return
        profile = os.getenv("GPU_EXECUTION_NATIVE_WHEEL")
        binaries = Path(self.build_lib) / "gpu_execution/_native"
        if profile:
            native_tools(binaries, profile)
        elif binaries.exists():
            raise RuntimeError("use a clean build directory for a source wheel after a native build")
        if direct:
            return
        self.run_command("egg_info")
        src = Path(self.build_lib) / "gpu_execution/_engine"
        for name in self.get_finalized_command("egg_info").filelist.files:
            path = Path(name)
            if path.parts[:3] in (("native", "rust", "vulkan-solver"), ("native", "rust", "surface-cpu")):
                continue
            if path.parts[:2] == ("native", "rust") or name in {"Cargo.toml", "Cargo.lock"}:
                dest = src / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)



setup(cmdclass={"build": Build, "bdist_wheel": Wheel, "build_py": BuildPython})
