# SPDX-License-Identifier: AGPL-3.0-only
"""Prepare the five-crate workspace for every source distribution."""
from pathlib import Path
import subprocess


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


if __name__ == "__main__":
    standalone(Path.cwd())
