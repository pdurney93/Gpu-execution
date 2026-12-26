# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import tomllib

root = Path(__file__).resolve().parents[1]
project = "GPU Execution"
release = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"{project} {release}"
html_show_sourcelink = False
nitpicky = True
