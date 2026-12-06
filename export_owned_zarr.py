"""Export a verified render with separate intensity and support OME-Zarr arrays."""

import argparse
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def write_ome_zarr(root, image, spacing, origin, missing, name):
    root.mkdir()
    level = root / "0"
    level.mkdir()
    (root / ".zgroup").write_text('{"zarr_format":2}\n', encoding="utf-8")
    axes = [{"name": axis, "type": "space", "unit": "micrometer"} for axis in "zyx"]
    transform = [{"type": "scale", "scale": spacing}, {"type": "translation", "translation": origin}]
    layout = {"multiscales": [{"version": "0.4", "name": name, "axes": axes,
                              "datasets": [{"path": "0", "coordinateTransformations": transform}]}]}
    (root / ".zattrs").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    chunks = (min(image.shape[0], 16), min(image.shape[1], 128), min(image.shape[2], 128))
    array = {"zarr_format": 2, "shape": image.shape, "chunks": chunks, "dtype": image.dtype.str,
             "order": "C", "dimension_separator": "/", "compressor": None, "filters": None,
             "fill_value": missing}
    (level / ".zarray").write_text(json.dumps(array, indent=2) + "\n", encoding="utf-8")
    counts = [range((n + d - 1) // d) for n, d in zip(image.shape, chunks)]
    for index in itertools.product(*counts):
        starts = [i * d for i, d in zip(index, chunks)]
        stops = [min(a + d, size) for a, d, size in zip(starts, chunks, image.shape)]
        source = image[tuple(slice(a, b) for a, b in zip(starts, stops))]
        storage = np.full(chunks, np.nan if missing == "NaN" else missing, dtype=image.dtype)
        storage[tuple(slice(size) for size in source.shape)] = source
        chunk_path = level.joinpath(*map(str, index))
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(storage.tobytes())


def export(render, destination, voxel_um):
    if not np.isfinite(voxel_um) or voxel_um <= 0:
        raise ValueError("The source-level voxel size must be positive and finite")
    with np.load(render) as result:
        offsets = result["signed_offsets"]
        px, py, _, _ = result["xywh"]
        pitch = float(result["pitch"]) * voxel_um
        axial = abs(float(offsets[1] - offsets[0])) * voxel_um if len(offsets) > 1 else voxel_um
        spacing = [axial, pitch, pitch]
        origin = [-float(np.max(np.abs(offsets))) * voxel_um, float(py) * pitch, float(px) * pitch]
        intensity = np.asarray(result["owned"], dtype="<f4")
        support = np.where(np.isfinite(intensity), result["owned_weight"], 0).astype("<f4")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Use a new destination: {destination}")
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staging = Path(tmp) / "results"
            staging.mkdir()
            write_ome_zarr(staging / "intensity.zarr", intensity, spacing, origin, "NaN", "Owned CT intensity")
            write_ome_zarr(staging / "support.zarr", support, spacing, origin, 0.0, "Retained interpolation weight")
            (staging / "coordinates.json").write_text(json.dumps({
                "voxel_um": voxel_um, "signed_offsets_in_source_voxels": offsets.tolist(),
                "raster_origin_pixels_xy": [int(px), int(py)],
                "z_axis": "increasing stack order; see signed_offsets_in_source_voxels for normal direction",
            }, indent=2) + "\n", encoding="utf-8")
            staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--voxel-um", type=float, required=True)
    args = parser.parse_args()
    export(args.render, args.destination, args.voxel_um)
