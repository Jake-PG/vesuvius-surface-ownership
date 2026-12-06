"""Render a TIFXYZ chart while excluding CT voxels owned by a distant part of the mesh."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.spatial import cKDTree


def read_tifxyz(folder: Path):
    """Read the standard XYZ float TIFF planes, using the optional vertex mask."""
    def plane(name):
        result = cv2.imread(str(folder / name), cv2.IMREAD_UNCHANGED)
        if result is None or result.ndim != 2:
            raise ValueError(f"Expected one TIFF plane in {folder / name}")
        return result

    vertices = np.stack([plane(f"{axis}.tif") for axis in "xyz"], axis=-1)
    if not np.issubdtype(vertices.dtype, np.floating):
        raise ValueError("TIFXYZ coordinate TIFFs must store floating-point coordinates")
    metadata = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    scale = np.asarray(metadata["scale"], dtype=np.float64)
    if scale.shape != (2,) or not np.isfinite(scale).all() or not np.all(scale > 0):
        raise ValueError("TIFXYZ scale must contain two positive finite values")
    valid = np.isfinite(vertices).all(axis=2) & (vertices != -1).any(axis=2)
    if (folder / "mask.tif").exists():
        mask = plane("mask.tif")
        if mask.shape != valid.shape:
            raise ValueError("The optional mask must be stored at the coordinate-plane resolution")
        valid &= mask != 0
    return np.ascontiguousarray(vertices, dtype=np.float64), valid, scale


def unit_vectors(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


class Surface:
    """A piecewise planar surface, with a fixed diagonal and a stable UV chart."""

    def __init__(self, vertices, valid):
        if vertices.ndim != 3 or vertices.shape[2] != 3 or min(vertices.shape[:2]) < 2:
            raise ValueError("Expected a vertex grid with at least two rows and two columns")
        if valid.shape != vertices.shape[:2]:
            raise ValueError("The vertex mask does not match the grid")
        if not np.isfinite(vertices[valid]).all():
            raise ValueError("Valid surface vertices must have finite coordinates")
        self.vertices = vertices
        self.valid = valid
        mask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        self.cell_valid = mask
        rows, columns = np.nonzero(mask)
        if not len(rows):
            raise ValueError("The surface has no complete cells")
        upper_left = vertices[rows, columns]
        upper_right = vertices[rows, columns + 1]
        lower_left = vertices[rows + 1, columns]
        lower_right = vertices[rows + 1, columns + 1]
        upper = np.stack([upper_left, upper_right, lower_right], axis=1)
        lower = np.stack([upper_left, lower_right, lower_left], axis=1)
        upper_normal = np.cross(upper_right - upper_left, lower_right - upper_left)
        lower_normal = np.cross(lower_right - upper_left, lower_left - upper_left)
        vertex_normals = np.zeros_like(vertices)
        vertex_normals[rows, columns] += upper_normal + lower_normal
        vertex_normals[rows, columns + 1] += upper_normal
        vertex_normals[rows + 1, columns] += lower_normal
        vertex_normals[rows + 1, columns + 1] += upper_normal + lower_normal
        self.normals = unit_vectors(vertex_normals)
        self.triangles = np.ascontiguousarray(np.concatenate([upper, lower], axis=0))
        self.triangle_cells = np.tile(np.column_stack([rows, columns]), (2, 1))
        cell_ids = np.full(mask.shape, -1, dtype=np.int64)
        cell_ids[rows, columns] = np.arange(len(rows))
        triangle_bounds = np.stack([self.triangles.min(axis=1), self.triangles.max(axis=1)], axis=1)
        self.geometry = (self.triangles, self.triangle_cells, cell_ids, triangle_bounds,
                         *build_bounds_tree(self.triangles.mean(axis=1), triangle_bounds))

    def raster(self, x, y):
        """Evaluate XYZ and smoothly blended vertex normals at UV grid indices."""
        rows, columns = self.valid.shape
        if np.any((x < 0) | (x > columns - 1) | (y < 0) | (y > rows - 1)):
            raise ValueError("Requested raster crosses the extents of the surface grid")
        c = np.minimum(np.floor(x).astype(int), columns - 2)
        r = np.minimum(np.floor(y).astype(int), rows - 2)
        u = x - c
        v = y - r
        upper = u >= v
        w00 = 1 - np.maximum(u, v)
        w11 = np.minimum(u, v)
        w10 = np.maximum(u - v, 0)
        w01 = np.maximum(v - u, 0)
        position = (self.vertices[r, c] * w00[..., None]
                    + self.vertices[r, c + 1] * w10[..., None]
                    + self.vertices[r + 1, c] * w01[..., None]
                    + self.vertices[r + 1, c + 1] * w11[..., None])
        blended = (self.normals[r, c] * w00[..., None]
                   + self.normals[r, c + 1] * w10[..., None]
                   + self.normals[r + 1, c] * w01[..., None]
                   + self.normals[r + 1, c + 1] * w11[..., None])
        base = self.vertices[r, c]
        across = np.where(upper[..., None], self.vertices[r, c + 1], self.vertices[r + 1, c])
        diagonal = self.vertices[r + 1, c + 1]
        fallback = unit_vectors(np.cross(across - base, diagonal - base))
        fallback *= np.where(upper, 1.0, -1.0)[..., None]
        use_fallback = np.linalg.norm(blended, axis=2) < 1e-9
        normals = np.where(use_fallback[..., None], fallback, unit_vectors(blended))
        good = self.cell_valid[r, c] & (np.linalg.norm(normals, axis=2) > 0)
        return position, normals, np.stack([r, c], axis=-1), good


def build_bounds_tree(centroids, triangle_bounds):
    """Use centroid partitions, then bound the entire triangles in each partition."""
    tree = cKDTree(centroids, leafsize=12)
    indices = tree.indices
    bounds, children, ranges = [], [], []

    def add(node):
        index = len(bounds)
        bounds.append(None)
        children.append((-1, -1))
        ranges.append((node.start_idx, node.end_idx))
        if node.split_dim == -1:
            block = triangle_bounds[indices[node.start_idx:node.end_idx]]
            bounds[index] = np.stack([block[:, 0].min(axis=0), block[:, 1].max(axis=0)])
            return index, 1
        left, left_depth = add(node.lesser)
        right, right_depth = add(node.greater)
        children[index] = (left, right)
        bounds[index] = np.stack([np.minimum(bounds[left][0], bounds[right][0]),
                                  np.maximum(bounds[left][1], bounds[right][1])])
        return index, max(left_depth, right_depth) + 1

    _, depth = add(tree.tree)
    return np.asarray(bounds), np.asarray(children), np.asarray(ranges), indices, depth


@njit(cache=True, inline="always")
def seg_dist2(px, py, pz, dx, dy, dz):
    length2 = dx * dx + dy * dy + dz * dz
    along = 0.0 if length2 == 0 else (px * dx + py * dy + pz * dz) / length2
    along = max(0.0, min(1.0, along))
    x, y, z = px - along * dx, py - along * dy, pz - along * dz
    return x * x + y * y + z * z


@njit(cache=True, inline="always")
def point_to_triangle2(x, y, z, vertices):
    a, b, c = vertices[0], vertices[1], vertices[2]
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = x - a[0], y - a[1], z - a[2]
    ux = aby * acz - abz * acy
    uy = abz * acx - abx * acz
    uz = abx * acy - aby * acx
    area2 = ux * ux + uy * uy + uz * uz
    if area2 > 0:
        beta = ((apy * acz - apz * acy) * ux + (apz * acx - apx * acz) * uy
                + (apx * acy - apy * acx) * uz) / area2
        gamma = ((aby * apz - abz * apy) * ux + (abz * apx - abx * apz) * uy
                 + (abx * apy - aby * apx) * uz) / area2
        if beta >= 0.0 and gamma >= 0.0 and beta + gamma <= 1.0:
            plane = apx * ux + apy * uy + apz * uz
            return plane * plane / area2
    return min(seg_dist2(apx, apy, apz, abx, aby, abz),
               seg_dist2(apx, apy, apz, acx, acy, acz),
               seg_dist2(x - b[0], y - b[1], z - b[2], c[0] - b[0], c[1] - b[1], c[2] - b[2]))


@njit(cache=True, inline="always")
def box_distance2(x, y, z, bounds):
    lo, hi = bounds
    dx = max(lo[0] - x, x - hi[0], 0.0)
    dy = max(lo[1] - y, y - hi[1], 0.0)
    dz = max(lo[2] - z, z - hi[2], 0.0)
    return dx * dx + dy * dy + dz * dz


@njit(cache=True, inline="always")
def beyond(bound, distance):
    # Leave a guard at the pruning boundary; only triangle distances decide ownership.
    return bound > distance + 1e-12 * max(1.0, distance)


@njit(cache=True)
def competing_triangle(x, y, z, px, py, pz, row, column, triangles, triangle_cells, cell_ids,
                       triangle_bounds, node_bounds, children, ranges, indices, local_cells, stack):
    dx, dy, dz = x - px, y - py, z - pz
    local_distance = dx * dx + dy * dy + dz * dz
    tolerance = 1e-10 * max(1.0, local_distance)
    foreign_distance = local_distance + tolerance
    foreign_id = -1

    stack[0] = 0
    pending = 1
    while pending:
        pending -= 1
        node = stack[pending]
        if beyond(box_distance2(x, y, z, node_bounds[node]), foreign_distance):
            continue
        first, second = children[node]
        if first >= 0:
            if box_distance2(x, y, z, node_bounds[first]) > box_distance2(x, y, z, node_bounds[second]):
                first, second = second, first
            stack[pending] = second
            stack[pending + 1] = first
            pending += 2
            continue
        start, stop = ranges[node]
        for index in range(start, stop):
            triangle_id = indices[index]
            r, c = triangle_cells[triangle_id]
            if abs(r - row) <= local_cells and abs(c - column) <= local_cells:
                continue
            if beyond(box_distance2(x, y, z, triangle_bounds[triangle_id]), foreign_distance):
                continue
            distance = point_to_triangle2(x, y, z, triangles[triangle_id])
            if distance < foreign_distance or (distance == foreign_distance
                                                and (foreign_id < 0 or triangle_id < foreign_id)):
                foreign_distance = distance
                foreign_id = triangle_id

    if foreign_id < 0:
        return -1
    half = len(triangles) // 2
    for r in range(max(0, row - local_cells), min(cell_ids.shape[0], row + local_cells + 1)):
        for c in range(max(0, column - local_cells), min(cell_ids.shape[1], column + local_cells + 1)):
            first = cell_ids[r, c]
            if first < 0:
                continue
            for triangle_id in (first, first + half):
                if beyond(box_distance2(x, y, z, triangle_bounds[triangle_id]), local_distance):
                    continue
                local_distance = min(local_distance, point_to_triangle2(x, y, z, triangles[triangle_id]))
                if local_distance + tolerance < foreign_distance:
                    return -1
    return foreign_id


def render_tile(positions, normals, owners, offsets, values, origin, geometry, local_cells):
    return sample_tiles(positions, normals, owners, offsets, values, origin, *geometry, local_cells)


@njit(cache=True, parallel=True)
def sample_tiles(positions, normals, owners, offsets, values, origin, triangles, triangle_cells, cell_ids,
                 triangle_bounds, node_bounds, children, ranges, indices, tree_depth, local_cells):
    """Use identical trilinear taps for both arms; filter foreign taps before blending."""
    count, layers = len(positions), len(offsets)
    baseline = np.full((count, layers), np.nan, dtype=np.float32)
    cleaned = np.full_like(baseline, np.nan)
    ownership = np.zeros((count, layers), dtype=np.float32)
    witnesses = np.full((count, layers), -1, dtype=np.int32)
    oz, oy, ox = origin
    nz, ny, nx = values.shape
    for i in prange(count):
        px, py, pz = positions[i]
        vx, vy, vz = normals[i]
        row, column = owners[i]
        stack = np.empty(tree_depth, dtype=np.int64)
        previous = np.full(8, -2, dtype=np.int64)
        current = np.empty(8, dtype=np.int64)
        old_x, old_y, old_z = 0, 0, 0
        for layer in range(layers):
            t = offsets[layer]
            x, y, z = px + t * vx, py + t * vy, pz + t * vz
            ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
            fx, fy, fz = x - ix, y - iy, z - iz
            total, intensity, owned_weight, owned_value = 0.0, 0.0, 0.0, 0.0
            for dz in range(2):
                wz = fz if dz else 1 - fz
                for dy in range(2):
                    wy = fy if dy else 1 - fy
                    for dx in range(2):
                        corner = (dz * 2 + dy) * 2 + dx
                        current[corner] = -2
                        wx = fx if dx else 1 - fx
                        weight = wx * wy * wz
                        if weight == 0:
                            continue
                        a, b, c = iz + dz - oz, iy + dy - oy, ix + dx - ox
                        if not (0 <= a < nz and 0 <= b < ny and 0 <= c < nx):
                            continue
                        value = values[a, b, c]
                        if not np.isfinite(value):
                            continue
                        total += weight
                        intensity += value * weight
                        tx, ty, tz = ix + dx, iy + dy, iz + dz
                        bx, by, bz = tx - old_x, ty - old_y, tz - old_z
                        hit = -2
                        if 0 <= bx < 2 and 0 <= by < 2 and 0 <= bz < 2:
                            hit = previous[(bz * 2 + by) * 2 + bx]
                        if hit == -2:
                            hit = competing_triangle(tx, ty, tz, px, py, pz, row, column,
                                                     triangles, triangle_cells, cell_ids, triangle_bounds,
                                                     node_bounds, children, ranges, indices, local_cells, stack)
                        current[corner] = hit
                        if hit >= 0:
                            witnesses[i, layer] = hit
                        else:
                            owned_weight += weight
                            owned_value += value * weight
            previous, current = current, previous
            old_x, old_y, old_z = ix, iy, iz
            if total > 0:
                baseline[i, layer] = intensity / total
                ownership[i, layer] = owned_weight / total
                if owned_weight > 0:
                    cleaned[i, layer] = owned_value / owned_weight
    return baseline, cleaned, ownership, witnesses


class ZarrVolume:
    """Read bounded regions of a local or HTTPS Zarr v2 scalar array (ZYX)."""

    def __init__(self, source, cache, *, cached_only=False):
        self.source = source.rstrip("/")
        self.cache = cache
        self.remote = self.source.startswith("https://")
        self.cached_only = cached_only
        self.cache_namespace = self.cache / hashlib.sha256(self.source.encode()).hexdigest()[:20]
        metadata = json.loads(self.fetch(".zarray"))
        self.order = metadata["order"]
        if metadata["zarr_format"] != 2 or self.order not in ("C", "F"):
            raise ValueError("This reader accepts Zarr v2 arrays in C or Fortran order")
        self.shape = np.asarray(metadata["shape"], dtype=int)
        self.chunk = np.asarray(metadata["chunks"], dtype=int)
        self.dtype = np.dtype(metadata["dtype"])
        self.fill = metadata["fill_value"]
        self.separator = metadata.get("dimension_separator", ".")
        supported_dtype = ((self.dtype.kind in "ui" and self.dtype.itemsize <= 2)
                           or (self.dtype.kind == "f" and self.dtype.itemsize <= 4))
        if (not supported_dtype or self.shape.shape != (3,) or self.chunk.shape != (3,)
                or not np.all(self.shape > 0) or not np.all(self.chunk > 0) or self.separator not in ("/", ".")):
            raise ValueError("Expected a scalar ZYX CT array with 8/16-bit integers or up to 32-bit floats")
        if self.fill is not None:
            self.fill = self.dtype.type(self.fill)
        self.compressor, self.filters = None, []
        compressor = metadata["compressor"]
        filters = metadata["filters"] or []
        if compressor is not None or filters:
            try:
                from numcodecs import get_codec
            except ImportError as exc:
                raise RuntimeError("Install numcodecs to read compressed or filtered Zarr arrays") from exc
            self.compressor = get_codec(compressor) if compressor is not None else None
            self.filters = [get_codec(config) for config in filters]

    def fetch(self, key):
        if not self.remote:
            return (Path(self.source) / key).read_bytes()
        from urllib.error import HTTPError
        from urllib.request import urlopen

        path = self.cache_namespace / key.replace("/", "_")
        if path.exists():
            return path.read_bytes()
        if self.cached_only:
            raise RuntimeError(f"Required Zarr chunk is absent from the verified cache: {key}")
        try:
            with urlopen(f"{self.source}/{key}", timeout=25) as response:
                payload = response.read()
        except HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(key) from exc
            raise
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            temporary = Path(temp) / path.name
            temporary.write_bytes(payload)
            temporary.replace(path)
        return payload

    def decode(self, payload):
        if self.compressor is not None:
            payload = self.compressor.decode(payload)
        for codec in reversed(self.filters):
            payload = codec.decode(payload)
        if isinstance(payload, np.ndarray):
            payload = payload.ravel(order="A")
        return np.frombuffer(payload, dtype=self.dtype).reshape(self.chunk, order=self.order)

    def read_region(self, lower, upper, max_chunks):
        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, self.shape)
        if np.any(upper <= lower):
            raise ValueError("The raster has no overlap with the CT volume")
        first = lower // self.chunk
        stop = (upper - 1) // self.chunk + 1
        chunk_count = math.prod(stop - first)
        if chunk_count > max_chunks:
            raise ValueError(f"ROI needs {chunk_count} chunks. Limit is {max_chunks}. Use smaller tiles or crops.")
        data = np.full(upper - lower, np.nan, dtype=np.float32)
        for index in itertools.product(*(range(a, b) for a, b in zip(first, stop))):
            key = self.separator.join(map(str, index))
            chunk_start = np.asarray(index) * self.chunk
            begin = np.maximum(lower, chunk_start)
            end = np.minimum(upper, chunk_start + self.chunk)
            dest = tuple(slice(a, b) for a, b in zip(begin - lower, end - lower))
            try:
                payload = self.fetch(key)
            except FileNotFoundError:
                if self.fill is not None:
                    data[dest] = self.fill
                continue
            try:
                block = self.decode(payload)
            except Exception as exc:
                raise ValueError(f"Could not decode Zarr chunk {key}") from exc
            src = tuple(slice(a, b) for a, b in zip(begin - chunk_start, end - chunk_start))
            data[dest] = block[src]
        return data, lower


def render(surface, volume, x_values, y_values, offsets, tile_size=32, local_cells=2, max_chunks=128):
    x_values, y_values, offsets = (np.asarray(v, dtype=np.float64) for v in (x_values, y_values, offsets))
    if any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in (x_values, y_values, offsets)):
        raise ValueError("The two raster axes and signed offsets must be finite, non-empty vectors")
    if tile_size < 1 or local_cells < 0 or max_chunks < 1:
        raise ValueError("Invalid tile dimensions, local neighborhood, or chunk budget")
    width, height = len(x_values), len(y_values)
    shape = (len(offsets), height, width)
    result = {key: np.full(shape, np.nan, dtype=np.float32) for key in ("baseline", "owned", "owned_weight")}
    result["witness"] = np.full(shape, -1, dtype=np.int32)
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            rect = (slice(row, min(row + tile_size, height)), slice(col, min(col + tile_size, width)))
            x, y = np.meshgrid(x_values[rect[1]], y_values[rect[0]])
            positions, normals, owners, valid = surface.raster(x, y)
            if not valid.any():
                continue
            p, n = positions[valid], normals[valid]
            ends = np.vstack([p + offsets.min() * n, p + offsets.max() * n])
            lower = np.floor(ends.min(axis=0)[::-1]).astype(int)
            upper = np.floor(ends.max(axis=0)[::-1]).astype(int) + 2
            if np.any(upper <= 0) or np.any(lower >= volume.shape):
                continue
            data, origin = volume.read_region(lower, upper, max_chunks)
            outputs = render_tile(p, n, owners[valid], offsets, data, origin,
                                  surface.geometry, local_cells)
            for key, out in zip(result, outputs):
                result[key][:, rect[0], rect[1]][:, valid] = out.T
    return result


def comparison(result):
    original, owned, weights = result["baseline"], result["owned"], result["owned_weight"]
    finite = np.isfinite(original)
    partial = finite & (weights > 0) & (weights < 1)
    removed = finite & (weights == 0)
    revised = partial & (original != owned)
    baseline_max = np.max(np.where(finite, original, -np.inf), axis=0)
    owned_max = np.max(np.where(np.isfinite(owned), owned, -np.inf), axis=0)
    both = np.isfinite(baseline_max) & np.isfinite(owned_max)
    difference = baseline_max[both] - owned_max[both]
    return {
        "sample_count": int(finite.sum()), "partially_filtered": int(partial.sum()),
        "fully_filtered": int(removed.sum()), "sample_values_changed_partially": int(revised.sum()),
        "comparable_max_pixels": int(both.sum()), "max_pixels_decrease_by_10": int((difference >= 10).sum()),
        "median_max_difference": float(np.median(difference)) if len(difference) else None,
        "largest_max_decrease": float(np.max(difference)) if len(difference) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path, help="TIFXYZ directory")
    parser.add_argument("--array", required=True, help="Path or HTTPS URL to the level-0 Zarr v2 array")
    parser.add_argument("--output", required=True, type=Path, help="New NPZ with ZYX stacks and ownership weights")
    parser.add_argument("--cache", type=Path, default=Path("ct-cache"))
    parser.add_argument("--cached-only", action="store_true", help="Fail if an HTTPS-array chunk is absent from cache")
    parser.add_argument("--xywh", required=True, nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Crop in flattened raster pixels, relative to node (0, 0)")
    parser.add_argument("--pitch", type=float, default=1, help="Nominal raster pitch, in source-level voxels")
    parser.add_argument("--radius", type=int, default=12, help="Half-depth in units of --slice-step")
    parser.add_argument("--slice-step", type=float, default=1, help="Plane spacing in source-level voxels")
    parser.add_argument("--local-cells", type=int, default=2, help="Exclude this many cells around the source cell")
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--max-chunks", type=int, default=128, help="Upper limit on chunks per tile")
    parser.add_argument("--flip-normals", action="store_true")
    args = parser.parse_args()
    x, y, width, height = args.xywh
    if (min(width, height) < 1 or args.radius < 0 or not math.isfinite(args.pitch) or args.pitch <= 0
            or not math.isfinite(args.slice_step) or args.slice_step <= 0):
        parser.error("Crop dimensions, pitch and slice step must be positive and the radius non-negative.")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Use a new output path ending in .npz.")
    if width * height * (2 * args.radius + 1) > 80_000_000:
        parser.error("Crop exceeds 80 million samples. Render smaller spatial windows.")
    set_num_threads(min(4, get_num_threads()))
    start = perf_counter()
    vertices, valid, scale = read_tifxyz(args.mesh)
    volume = ZarrVolume(args.array, args.cache, cached_only=args.cached_only)
    surface = Surface(vertices, valid)
    x_values = np.arange(x, x + width) * args.pitch * scale[0]
    y_values = np.arange(y, y + height) * args.pitch * scale[1]
    offsets = np.arange(-args.radius, args.radius + 1, dtype=np.float64) * args.slice_step
    if args.flip_normals:
        offsets *= -1
    result = render(surface, volume, x_values, y_values, offsets, args.tile_size, args.local_cells, args.max_chunks)
    summary = comparison(result)
    if not summary["sample_count"]:
        raise ValueError("No CT samples were rendered. Check the crop and coordinate frame.")
    summary["wall_seconds"] = round(perf_counter() - start, 3)
    summary["input_triangle_count"] = len(surface.triangles)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / args.output.name
        np.savez_compressed(staged, **result, signed_offsets=offsets, xywh=args.xywh, pitch=args.pitch,
                            scale=scale, local_cells=args.local_cells, summary=json.dumps(summary))
        if args.output.exists():
            raise FileExistsError(args.output)
        staged.rename(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
