"""Select a fixed-size, fully mapped test crop using only a TIFXYZ mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from owned_render import Surface, competing_triangle, read_tifxyz


WIDTH = 64
HALF = WIDTH // 2
DEPTHS = (3, 6, 12, 24, 36, 54)


def select(mesh):
    vertices, valid, scale = read_tifxyz(mesh)
    surface = Surface(vertices, valid)
    # Require mapped cells out to the rounded crop's most distant possible corner.
    margin_x, margin_y = np.ceil((HALF + 1) * scale + 0.5).astype(int)
    interior = minimum_filter(surface.cell_valid, size=(2 * margin_y + 1, 2 * margin_x + 1),
                              mode="constant", cval=False)
    rows, cols = np.nonzero(interior)
    positions, normals, owners, good = surface.raster(cols[None, :] + 0.5, rows[None, :] + 0.5)
    stack = np.empty(surface.geometry[-1], dtype=np.int64)
    choices = []
    for p, n, (row, col) in zip(positions[good], normals[good], owners[good]):
        tested = np.asarray([direction * depth for depth in DEPTHS for direction in (-1, 1)])
        voxels = np.rint(p + tested[:, None] * n)
        hits = [int(d) for d, voxel in zip(tested, voxels)
                if competing_triangle(*voxel, *p, row, col, *surface.geometry[:-1], 2, stack) >= 0]
        centre_distance = ((row - (interior.shape[0] - 1) / 2) ** 2
                           + (col - (interior.shape[1] - 1) / 2) ** 2)
        earliest = min(map(abs, hits), default=np.inf)
        choices.append(((-len(hits), earliest, centre_distance, row, col), hits))
    if not choices:
        raise ValueError("This mesh has no fully mapped candidate crop")
    (_, _, _, row, col), hits = min(choices)
    x, y = np.rint((np.array([col, row]) + 0.5) / scale).astype(int) - HALF
    return {"xywh": [int(x), int(y), WIDTH, WIDTH], "radius": max(DEPTHS),
            "candidate_centres": len(choices), "selected_cell_row_col": [int(row), int(col)],
            "depths_tested_both_signs": list(DEPTHS), "contested_depths_at_selected_cell": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    args = parser.parse_args()
    print(json.dumps(select(args.mesh), indent=2))
