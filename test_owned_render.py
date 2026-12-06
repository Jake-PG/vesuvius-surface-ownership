import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numba import get_num_threads, set_num_threads
from numcodecs import Blosc, Delta, Shuffle

from owned_render import Surface, ZarrVolume, competing_triangle, point_to_triangle2, render, render_tile
from verify_owned_render import squared_distances


def two_planes():
    vertices = np.full((5, 11, 3), -1.0)
    y, x = np.meshgrid(np.arange(1, 6), np.arange(1, 6), indexing="ij")
    vertices[:, :5] = np.stack([x, y, np.full_like(x, 4)], axis=2)
    vertices[:, 6:] = np.stack([x, y, np.full_like(x, 9)], axis=2)
    return Surface(vertices, (vertices != -1).any(axis=2))


def write_zarr(path, data, chunks, *, compressor=None, filters=(), order="C", fill=0):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": data.shape, "chunks": chunks, "dtype": data.dtype.str,
        "order": order, "dimension_separator": ".",
        "compressor": compressor.get_config() if compressor else None,
        "filters": [codec.get_config() for codec in filters] or None, "fill_value": fill,
    }), encoding="utf-8")
    counts = np.ceil(np.asarray(data.shape) / np.asarray(chunks)).astype(int)
    for index in np.ndindex(tuple(counts)):
        lo = np.asarray(index) * chunks
        hi = np.minimum(lo + chunks, data.shape)
        part = np.zeros(chunks, dtype=data.dtype)
        part[tuple(slice(0, n) for n in hi - lo)] = data[tuple(slice(a, b) for a, b in zip(lo, hi))]
        payload = part.ravel(order=order)
        for codec in filters:
            payload = codec.encode(payload)
        if compressor:
            payload = compressor.encode(payload)
        (path / ".".join(map(str, index))).write_bytes(bytes(payload))


class TestOwnership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_num_threads(min(4, get_num_threads()))

    def test_point_to_triangle_interior_edge_vertex_and_degenerate(self):
        t = np.array([[0., 0., 0.], [4., 0., 0.], [0., 3., 0.]])
        self.assertAlmostEqual(point_to_triangle2(1, 1, 2, t), 4)
        self.assertAlmostEqual(point_to_triangle2(2, -2, 1, t), 5)
        self.assertAlmostEqual(point_to_triangle2(-2, -2, 1, t), 9)
        self.assertAlmostEqual(point_to_triangle2(6, 6, 0, t), (18 + 24 - 12) ** 2 / 25)
        t[2] = [1, 0, 0]
        self.assertAlmostEqual(point_to_triangle2(2, 3, 1, t), 10)

    def test_distant_bright_plane_removed_and_boundary_corner_renormalized(self):
        surface = two_planes()
        values = np.full((15, 8, 8), 40, dtype=np.float32)
        values[7:] = 200
        base = np.array([[2.5, 2.5, 4.]])
        offsets = np.array([0., 2., 2.75, 3., 5.])
        args = (base, np.array([[0., 0., 1.]]), np.array([[1, 1]]), offsets, values,
                np.zeros(3, dtype=int), surface.geometry)
        baseline, owned, weights, witnesses = render_tile(*args, 1)
        np.testing.assert_array_equal(baseline, [[40, 40, 160, 200, 200]])
        np.testing.assert_array_equal(owned[0, :3], [40, 40, 40])
        self.assertTrue(np.isnan(owned[0, 3:]).all())
        np.testing.assert_array_equal(weights, [[1, 1, .25, 0, 0]])
        self.assertTrue((surface.triangle_cells[witnesses[0, 2:], 1] >= 6).all())
        # Reversing the sampling order must not affect tap reuse.
        reverse = (*args[:3], offsets[::-1], *args[4:])
        exact = [array[:, ::-1] for array in render_tile(*reverse, 1)]
        for actual, expected in zip([baseline, owned, weights, witnesses], exact):
            np.testing.assert_equal(actual, expected)

    def test_whole_pipeline_with_multichunk_ct_and_two_pixels_across_a_cell(self):
        surface = two_planes()
        values = np.full((13, 7, 7), 40, dtype=np.uint8)
        values[7:] = 200
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            base = Path(tmp)
            write_zarr(base / "0", values, (4, 3, 3))
            volume = ZarrVolume(str(base / "0"), base / "cache")
            crop, origin = volume.read_region([3, 1, 1], [12, 6, 6], 100)
            np.testing.assert_equal(origin, [3, 1, 1])
            np.testing.assert_equal(crop, values[3:12, 1:6, 1:6])
            with self.assertRaisesRegex(ValueError, "ROI needs"):
                volume.read_region([3, 1, 1], [12, 6, 6], 1)
            x, y, z = [1.25, 2.75], [1.25, 2.75], np.arange(-1., 5.)
            result = render(surface, volume, x, y, z, tile_size=1, local_cells=1)
            same = render(surface, volume, x, y, z, tile_size=2, local_cells=1)
            for key in result:
                np.testing.assert_equal(result[key], same[key])
            np.testing.assert_equal(result["baseline"][:, 0, 0], [40, 40, 40, 40, 200, 200])
            np.testing.assert_equal(result["owned"][:, 0, 0], [40, 40, 40, 40, np.nan, np.nan])
            self.assertTrue(np.isfinite(result["owned"][:4]).all())

    def test_compressed_filtered_fortran_chunks_and_bad_payload(self):
        values = (11 * np.arange(6 * 7 * 5)).astype(">u2").reshape(6, 7, 5)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            base = Path(tmp)
            compressor = Blosc(cname="zstd", clevel=2, shuffle=Blosc.NOSHUFFLE)
            filters = (Delta(dtype=values.dtype), Shuffle(elementsize=2))
            write_zarr(base / "0", values, (4, 3, 3), compressor=compressor, filters=filters,
                       order="F", fill=1234)
            volume = ZarrVolume(str(base / "0"), base / "cache")
            region, _ = volume.read_region([1, 1, 1], [6, 7, 5], 40)
            np.testing.assert_equal(region, values[1:6, 1:7, 1:5])
            (base / "0" / "1.0.0").unlink()
            region, _ = volume.read_region([4, 0, 0], [6, 3, 3], 1)
            np.testing.assert_equal(region, np.full((2, 3, 3), 1234))
            (base / "0" / "1.0.0").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Could not decode Zarr chunk 1.0.0"):
                volume.read_region([4, 0, 0], [6, 3, 3], 1)

    def test_equal_distance_corner_is_not_attributed_to_either_side(self):
        original = two_planes()
        verts = original.vertices.copy()
        verts[:, 6:, 2] = 8
        surface = Surface(verts, original.valid)
        out = render_tile(np.array([[2., 2., 4.]]), np.array([[0., 0., 1.]]), np.array([[1, 1]]),
                          np.array([2.]), np.ones((12, 8, 8), dtype=np.float32), np.zeros(3, dtype=int),
                          surface.geometry, 1)
        self.assertEqual(out[0].item(), 1)
        self.assertTrue(np.isnan(out[1].item()))
        self.assertEqual(out[2].item(), 0)

    def test_acceleration_matches_all_triangle_oracle_on_perturbed_surface(self):
        rng = np.random.default_rng(1150)
        source = two_planes()
        vertices = source.vertices.copy()
        vertices[source.valid] += rng.normal(0, 1.2, size=(source.valid.sum(), 3))
        vertices[source.valid] += 11_000
        surface = Surface(vertices, source.valid)
        rays = rng.choice(len(surface.triangles), 12, replace=False)
        for tri in rays:
            row, col = surface.triangle_cells[tri]
            anchor = surface.triangles[tri].mean(axis=0)
            points = np.rint(anchor + rng.normal(0, 3, (35, 3)))
            squared = squared_distances(points, surface.triangles)
            local = (np.abs(surface.triangle_cells - [row, col]) <= 1).all(axis=1)
            foreign = ~local
            tolerance = 1e-10 * np.maximum(1, np.sum((points - anchor) ** 2, axis=1))
            expect_foreign = squared[:, foreign].min(axis=1) <= squared[:, local].min(axis=1) + tolerance
            stack = np.empty(surface.geometry[-1], dtype=np.int64)
            for q, expect, distances in zip(points, expect_foreign, squared):
                winner = competing_triangle(*q, *anchor, row, col, *surface.geometry[:-1], 1, stack)
                self.assertEqual(winner >= 0, expect)
                if expect:
                    self.assertTrue(foreign[winner])
                    self.assertAlmostEqual(distances[winner], distances[foreign].min(), places=9)


if __name__ == "__main__":
    unittest.main()
