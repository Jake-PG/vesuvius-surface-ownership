"""Verify an experiment against an independent exhaustive-box/Gram-matrix oracle."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from owned_render import Surface, ZarrVolume, read_tifxyz


def squared_distances(points, triangles):
    """Project onto each triangle and its edges. Return one distance per pair."""
    a, b, c = triangles.transpose(1, 0, 2)
    ab = b - a
    ac = c - a
    w = points[:, None] - a
    g00 = np.einsum("tj,tj->t", ab, ab)
    g11 = np.einsum("tj,tj->t", ac, ac)
    g01 = np.einsum("tj,tj->t", ab, ac)
    det = g00 * g11 - g01 ** 2
    rhs0 = np.einsum("ntj,tj->nt", w, ab)
    rhs1 = np.einsum("ntj,tj->nt", w, ac)
    u = np.divide(rhs0 * g11 - rhs1 * g01, det, where=det > 0, out=np.zeros_like(rhs0))
    v = np.divide(rhs1 * g00 - rhs0 * g01, det, where=det > 0, out=np.zeros_like(rhs1))
    delta = w - u[..., None] * ab - v[..., None] * ac
    face = np.einsum("ntj,ntj->nt", delta, delta)
    best = np.where((det > 0) & (u >= 0) & (v >= 0) & (u + v <= 1), face, np.inf)
    for start, end in ((a, b), (a, c), (b, c)):
        edge = end - start
        w = points[:, None] - start
        norm = np.einsum("tj,tj->t", edge, edge)
        along = np.einsum("ntj,tj->nt", w, edge)
        fraction = np.clip(np.divide(along, norm, where=norm > 0, out=np.zeros_like(along)), 0, 1)
        dist = w - fraction[..., None] * edge
        best = np.minimum(best, np.einsum("ntj,ntj->nt", dist, dist))
    return best


def oracle_ray(p, normal, cell, offsets, volume, triangles, cells, minima, maxima, local_cells):
    positions = p + offsets[:, None] * normal
    corner = np.floor(positions).astype(int)
    fraction = positions - corner
    delta = np.asarray(list(itertools.product((0, 1), repeat=3)))
    taps = corner[:, None] + delta
    weights = np.where(delta, fraction[:, None], 1 - fraction[:, None]).prod(axis=2)
    unique, reverse = np.unique(taps.reshape(-1, 3), return_inverse=True, axis=0)
    lower_xyz = unique.min(axis=0)
    upper_xyz = unique.max(axis=0)
    # A triangle further away than p cannot decide a tap. A single axis-aligned
    # box around the union of tap balls keeps every potentially decisive triangle.
    anchor_distances = np.sum((unique - p) ** 2, axis=1)
    tiebreak = 1e-10 * np.maximum(1, anchor_distances)
    reach = np.sqrt((anchor_distances + tiebreak).max()) + 1e-7
    possible = ((minima <= upper_xyz + reach) & (maxima >= lower_xyz - reach)).all(axis=1)
    local = (np.abs(cells[possible] - cell) <= local_cells).all(axis=1)
    squared = squared_distances(unique, triangles[possible])
    if not local.any():
        raise AssertionError("The source cell was not included by the oracle")
    nearest_local = squared[:, local].min(axis=1)
    nearest_foreign = squared[:, ~local].min(axis=1, initial=np.inf)
    mask = (nearest_local + tiebreak < nearest_foreign).astype(bool)
    image, origin = volume.read_region(lower_xyz[::-1], upper_xyz[::-1] + 1, 128)
    az, ay, ax = (unique[:, ::-1] - origin).T
    in_array = ((unique[:, ::-1] - origin >= 0) & (unique[:, ::-1] - origin < image.shape)).all(axis=1)
    values = np.full(len(unique), np.nan)
    values[in_array] = image[az[in_array], ay[in_array], ax[in_array]]
    values = values[reverse].reshape(-1, 8)
    weights *= np.isfinite(values)
    correct_weights = weights * mask[reverse].reshape(-1, 8)
    values = np.nan_to_num(values, nan=0.0)
    total = weights.sum(axis=1)
    filtered_total = correct_weights.sum(axis=1)
    baseline = np.divide((values * weights).sum(axis=1), total, where=total != 0, out=np.full(len(total), np.nan))
    owned = np.divide((values * correct_weights).sum(axis=1), filtered_total, where=filtered_total != 0,
                      out=np.full(len(total), np.nan))
    support = np.divide(filtered_total, total, where=total != 0, out=np.zeros(len(total)))
    return baseline, owned, support, int(((weights > 0) & ~mask[reverse].reshape(-1, 8)).sum())


def verify(surface, volume, saved, *, draws, seed):
    x, y, width, height = saved["xywh"]
    pitch, (sx, sy) = float(saved["pitch"]), saved["scale"]
    offsets = saved["signed_offsets"]
    local_cells = int(saved["local_cells"])
    # This selection is independent of output intensities and ownership results.
    rng = np.random.default_rng(seed)
    selected = rng.choice(width * height, min(draws, width * height), replace=False)
    rows, cols = np.unravel_index(selected, (height, width))
    p, n, cells, valid = surface.raster((x + cols[None]) * pitch * sx, (y + rows[None]) * pitch * sy)
    minima = surface.triangles.min(axis=1)
    maxima = surface.triangles.max(axis=1)
    tap_rejections = 0
    ray_count = 0
    for i in range(len(selected)):
        if not valid[0, i]:
            continue
        baseline, owned, weight, rejections = oracle_ray(
            p[0, i], n[0, i], cells[0, i], offsets, volume, surface.triangles,
            surface.triangle_cells, minima, maxima, local_cells)
        ray_count += 1
        tap_rejections += rejections
        for key, expected in (("baseline", baseline), ("owned", owned), ("owned_weight", weight)):
            actual = saved[key][:, rows[i], cols[i]]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5, equal_nan=True,
                                       err_msg=f"{key} at raster row {rows[i]}, column {cols[i]}")
    if not ray_count:
        raise AssertionError("No valid rays were checked")
    original, filtered, weight = saved["baseline"], saved["owned"], saved["owned_weight"]
    np.testing.assert_array_equal(original[weight == 1], filtered[weight == 1])
    if np.any(np.isfinite(filtered[np.isfinite(original) & (weight == 0)])):
        raise AssertionError("Missing support became an intensity value")
    return {"rays": ray_count, "samples": int(ray_count * len(offsets)),
            "rejected_nonzero_taps": tap_rejections, "untouched_samples_exact": int((weight == 1).sum()),
            "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--array", required=True)
    parser.add_argument("--cache", default=Path("ct-cache"), type=Path)
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--draws", default=24, type=int)
    parser.add_argument("--seed", default=20261205, type=int)
    parser.add_argument("renders", nargs="+", type=Path)
    args = parser.parse_args()
    vertices, valid, _ = read_tifxyz(args.mesh)
    surface = Surface(vertices, valid)
    volume = ZarrVolume(args.array, args.cache, cached_only=args.cached_only)
    for path in args.renders:
        with np.load(path) as saved:
            print(json.dumps({"render": path.name, **verify(surface, volume, saved, draws=args.draws, seed=args.seed)}),
                  flush=True)


if __name__ == "__main__":
    main()
