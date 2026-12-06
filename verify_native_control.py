"""Check a native VC3D centre-plane TIFF against independent bilinear sampling."""

from itertools import product

import cv2
import numpy as np

from owned_render import read_tifxyz


def verify_native_control(mesh, volume, fixture, xywh):
    vertices, valid, _ = read_tifxyz(mesh)
    x, y, width, height = xywh
    row_slices = (slice(y, y + height), slice(y + 1, y + height + 1))
    column_slices = (slice(x, x + width), slice(x + 1, x + width + 1))
    points = []
    for rows, columns in product(row_slices, column_slices):
        if not valid[rows, columns].all():
            raise AssertionError("The native control requires valid bilinear corners")
        points.append(vertices[rows, columns])
    zyx = np.mean(points, axis=0)[..., ::-1]
    box = np.floor(zyx).astype(int)
    fraction = zyx - box
    data, origin = volume.read_region(box.min(axis=(0, 1)), box.max(axis=(0, 1)) + 2, 128)
    predicted = np.zeros((height, width))
    for delta in product((0, 1), repeat=3):
        weight = np.where(delta, fraction, 1 - fraction).prod(axis=2)
        z, y, x = np.moveaxis(box + delta - origin, -1, 0)
        predicted += weight * data[z, y, x]
    observed = cv2.imread(str(fixture), cv2.IMREAD_UNCHANGED)
    if observed is None:
        raise ValueError(f"Could not read reference TIFF: {fixture}")
    np.testing.assert_array_equal(np.rint(predicted).astype(np.uint8), observed)
    return int(observed.size)
