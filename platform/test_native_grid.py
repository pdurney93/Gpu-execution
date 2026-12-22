# SPDX-License-Identifier: AGPL-3.0-only
"""Independent nearest-neighbour oracle and optional installed bridge tests."""
import os
import unittest

import numpy as np


def cases():
    rng = np.random.default_rng(20261222)
    yield np.empty((0, 3), np.float32), (1, 1, 1), 1.0
    yield np.zeros((1, 3), np.float32), (1, 2, 1), 1.0
    yield np.array([[0, 0, 0], [-1, 0, 0], [1, 0, 0], [9, 0, 0],
                    [9, 0, 0], [42, 0, 0]], np.float32), (1, 2, 3), 1.0
    for dims in [(1, 1, 1), (2, 3, 1), (11, 7, 5)]:
        for n in [31, 128, 129, 513]:
            for radius in [0.25, 1.0, 2.75]:
                xyz = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
                xyz[1] = xyz[0]
                yield xyz, dims, radius


def reference(xyz, radius):
    if not len(xyz):
        return np.empty(0, dtype=np.int32)
    delta = xyz[:, None, :] - xyz[None, :, :]
    d2 = np.sum(delta * delta, axis=2)
    np.fill_diagonal(d2, np.inf)
    ids = np.argmin(d2, axis=1)
    return np.where(d2[np.arange(len(ids)), ids] <= np.float32(radius)**2, ids, -1).astype(np.int32)


class NativeGrid(unittest.TestCase):
    def test_reference(self):
        xyz, _, radius = list(cases())[2]
        np.testing.assert_array_equal(reference(xyz, radius), [1, 0, 0, 4, 3, -1])

    @unittest.skipUnless(os.environ.get("DW_TEST_DEVICE"), "select an installed bridge device")
    def test_device(self):
        import warp as wp

        self.assertTrue(wp.__implementation__.startswith("gpu-execution"))
        target = os.environ["DW_TEST_DEVICE"]
        for xyz, dims, radius in cases():
            with self.subTest(size=len(xyz), dims=dims, radius=radius):
                expected = reference(xyz, radius)
                points = wp.array(xyz.copy(), dtype=wp.vec3f, device=target)
                index = wp.NeighbourGrid(points, dims, radius)
                points.zero_()
                np.testing.assert_array_equal(index.nearest().numpy(), expected)
                np.testing.assert_array_equal(index.nearest().numpy(), expected)

    @unittest.skipUnless(os.environ.get("DW_TEST_DEVICE"), "select an installed bridge device")
    def test_mesh(self):
        import warp as wp

        self.assertTrue(wp.__implementation__.startswith("gpu-execution"))
        device = os.environ["DW_TEST_DEVICE"]
        rng = np.random.default_rng(517)
        vertices = rng.normal(size=(80, 3)).astype(np.float32)
        triangles = rng.integers(0, len(vertices), (113, 3), dtype=np.int32)
        faces = rng.integers(0, len(triangles), 257, dtype=np.int32)
        uv = rng.random((len(faces), 2), dtype=np.float32)
        weights = np.column_stack((uv, 1 - uv[:, 0] - uv[:, 1]))
        expected = np.sum(vertices[triangles[faces]] * weights[:, :, None], axis=1)
        actual = wp.mesh_positions(
            wp.array(vertices, dtype=wp.vec3f, device=device),
            wp.array(triangles.ravel(), dtype=wp.int32, device=device),
            wp.array(faces, dtype=wp.int32, device=device),
            wp.array(uv, dtype=wp.vec2f, device=device),
        )
        np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-6, atol=5e-7)

    @unittest.skipUnless(os.environ.get("DW_TEST_DEVICE"), "select an installed bridge device")
    def test_integer_storage(self):
        import warp as wp

        self.assertTrue(wp.__implementation__.startswith("gpu-execution"))
        data = np.array([0, 2**53 + 1, 2**63, 2**64 - 1], dtype=np.uint64)
        x = wp.array(data.copy(), dtype=wp.uint64, device=os.environ["DW_TEST_DEVICE"])
        np.testing.assert_array_equal(x.numpy(), data)
        x.fill_(2**64 - 1)
        np.testing.assert_array_equal(x.numpy(), np.full_like(data, 2**64 - 1))


if __name__ == "__main__":
    unittest.main()
