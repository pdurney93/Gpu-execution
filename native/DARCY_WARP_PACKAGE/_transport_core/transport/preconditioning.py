# SPDX-License-Identifier: AGPL-3.0-only
"""Select the optional Warp packed preconditioner before loading its kernels."""

from importlib.util import find_spec


def enabled(choice, device):
    if choice not in ("auto", "packed", "diagonal"):
        raise ValueError("linear_preconditioner must be auto, packed or diagonal")
    cpu = str(device) == "cpu"
    if choice == "packed" and not cpu:
        raise ValueError("packed requires a CPU device")
    if not cpu or choice == "diagonal":
        return False
    if find_spec("warp") is None:
        if choice == "packed":
            raise ImportError("the packed preconditioner requires warp-lang")
        return False
    return True
