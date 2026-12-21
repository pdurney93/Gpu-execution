# SPDX-License-Identifier: AGPL-3.0-only
"""Shared Python host checks for NVIDIA Warp 1.17 and gpu-execution."""
import sys
from typing import Literal

import numpy as np
import warp as wp
import warp.render


def check(device):
    wp.init()
    assert wp.array[float].dtype is wp.float32
    assert wp.array[int, Literal[2]].dtype is wp.int32
    assert wp.array[wp.vec3, Literal[2]].ndim == 2
    assert wp.array[wp.vec3].dtype is wp.vec3f
    assert wp.vec2 is wp.vec2f and wp.vec3 is wp.vec3f and wp.vec4 is wp.vec4f
    for rank, alias in enumerate((wp.array1d, wp.array2d, wp.array3d), start=1):
        assert alias[float].ndim == rank
        assert alias(dtype=wp.vec2).ndim == rank
        assert alias[wp.vec2].dtype is wp.vec2
        data = np.ones((2,) * rank, dtype=np.float32)
        np.testing.assert_array_equal(alias(data, dtype=float, device=device).numpy(), data)
        try:
            alias[int, rank]
        except TypeError:
            pass
        else:
            raise AssertionError("fixed-rank aliases require one type parameter")
    before = str(wp.get_device())
    with wp.ScopedDevice(device) as active:
        assert str(active) == device
        with wp.ScopedTimer("upload", print=False) as timer:
            contents = [(1, 2, 3), (4, 5, 6)]
            points = wp.array(contents, dtype=wp.vec3)
        assert timer.elapsed >= 0
        assert points.shape == (2,)
        assert points.dtype is wp.vec3
        assert str(points.device) == device
        np.testing.assert_array_equal(points.numpy(), contents)
        try:
            with wp.ScopedDevice("cpu"):
                assert str(wp.get_device()) == "cpu"
                raise ArithmeticError()
        except ArithmeticError:
            pass
        assert str(wp.get_device()) == device
    assert str(wp.get_device()) == before
    if hasattr(wp, "__implementation__"):
        try:
            wp.render.UsdRenderer("unavailable.usd")
        except NotImplementedError as error:
            assert "headless" in str(error)
        else:
            raise AssertionError("unexpected renderer")


if __name__ == "__main__":
    check(sys.argv[1])
