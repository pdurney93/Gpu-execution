# SPDX-License-Identifier: AGPL-3.0-only
"""Run with the installed compatibility wheel and WARP_CHECKED=1."""
import os

import numpy as np
import warp as wp


@wp.kernel
def forward(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):
    i = wp.tid()
    tile = wp.tile_load(x, shape=(3, 4), offset=(i, 0))
    wp.tile_fft(tile)
    wp.tile_store(y, tile, offset=(i, 0))


@wp.kernel
def inverse(x: wp.array2d[wp.vec2f], y: wp.array2d[wp.vec2f]):
    i = wp.tid()
    tile = wp.tile_load(x, shape=(3, 4), offset=(i, 0))
    wp.tile_ifft(tile)
    wp.tile_store(y, tile, offset=(i, 0))


if __name__ == "__main__":
    device = os.environ.get("FFT_DEVICE", "cpu")
    samples = np.random.default_rng(22).normal(size=(3, 4, 2)).astype(np.float32)
    samples[0] = 0
    samples[1] = 0
    samples[1, 1, 0] = 1
    z = samples[..., 0] + 1j * samples[..., 1]
    x = wp.array(samples, dtype=wp.vec2f, device=device)
    y = wp.zeros((3, 4), dtype=wp.vec2f, device=device)
    for kernel, expected in [(forward, np.fft.fft(z, axis=1)), (inverse, 4 * np.fft.ifft(z, axis=1))]:
        wp.launch(kernel, dim=1, inputs=[x, y], device=device)
        result = y.numpy()
        np.testing.assert_allclose(result[..., 0] + 1j * result[..., 1], expected, atol=2e-6, rtol=2e-6)
