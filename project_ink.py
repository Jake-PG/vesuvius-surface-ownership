"""Render a bounded TIFXYZ crop from a registered 3D ink-probability array."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numba import get_num_threads, set_num_threads

from ink_projection import coherent_projection
from owned_render import Surface, ZarrVolume, read_tifxyz, render


DEPTH_RADIUS = 27
CONTEXT = 24
FOCUS_WIDTH = 9


def projection_surface(mesh, mesh_stride, volume_factor):
    vertices, valid, scale = read_tifxyz(mesh)
    factor = float(volume_factor)
    # Coordinates describe the centres of voxels; pooled voxel i is centred
    # at f*i+(f-1)/2 in the original volume.
    coords = (vertices[::mesh_stride, ::mesh_stride] - (factor-1)/2) / factor
    return Surface(coords, valid[::mesh_stride, ::mesh_stride].copy()), scale / mesh_stride


def projection_axes(scale, level, xywh):
    x, y, w, h = xywh
    f = 2**level
    return ((np.arange(x, x+w)*f + (f-1)/2)*scale[0],
            (np.arange(y, y+h)*f + (f-1)/2)*scale[1])


def project(surface, volume, scale, level, xywh, radius=DEPTH_RADIUS):
    x, y = projection_axes(scale, level, xywh)
    data = render(surface, volume, x, y, np.arange(-radius, radius+1), tile_size=48)
    trace_valid = np.isfinite(data["baseline"][radius])
    baseline = np.max(
        np.where(np.isfinite(data["baseline"][radius-2:radius+3]),
                 data["baseline"][radius-2:radius+3] / 255., -np.inf), axis=0)
    score, focus = coherent_projection(
        data["baseline"] / 255., data["owned_weight"], context=CONTEXT,
        width=FOCUS_WIDTH, ownership=True,
    )
    return {
        "score": np.where(trace_valid, np.nan_to_num(score, nan=0.), np.nan),
        "focus": np.where(trace_valid, focus, np.nan),
        "baseline": np.where(trace_valid, baseline, np.nan),
        "valid": trace_valid,
    }


def write_image(path, values):
    if not cv2.imwrite(str(path), np.ascontiguousarray(values)):
        raise OSError(f"Could not write {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--array", required=True, help="Local path or HTTPS URL of a uint8 Zarr v2 ZYX array.")
    parser.add_argument("--xywh", type=int, nargs=4, required=True, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--uv-level", type=int, default=0, help="Pyramid level of XY crop coordinates.")
    parser.add_argument("--volume-factor", type=int, default=1,
                        help="Voxel spacing of the prediction grid divided by that of the mesh's source grid.")
    parser.add_argument("--mesh-stride", type=int, default=1, help="Retain every Nth TIFXYZ vertex row and column.")
    parser.add_argument("--radius", type=int, default=DEPTH_RADIUS)
    parser.add_argument("--cache", type=Path, default=Path("projection-cache"))
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the result.")
    parser.add_argument("--threads", type=int, default=min(8, get_num_threads()))
    args = parser.parse_args()
    x, y, width, height = args.xywh
    if (min(x, y, args.uv_level) < 0 or args.uv_level > 6 or min(width,height) <= 0
            or args.volume_factor < 1 or args.mesh_stride < 1 or not 2 <= args.radius <= 128
            or not 1 <= args.threads <= get_num_threads()):
        parser.error("Invalid crop, grid factor, depth radius, or thread count.")
    if (2*args.radius+1)*width*height > 30_000_000:
        parser.error("Crop exceeds 30 million requested depth samples. Choose a smaller crop.")
    if args.out.exists():
        parser.error("Choose a new result directory.")
    set_num_threads(args.threads)
    volume = ZarrVolume(args.array, args.cache, cached_only=args.cached_only)
    if volume.dtype != np.dtype(np.uint8):
        parser.error("The probability array must use uint8 (0 to 255).")
    surface, scale = projection_surface(args.mesh, args.mesh_stride, args.volume_factor)
    result = project(surface, volume, scale, args.uv_level, args.xywh, args.radius)
    if not np.any(result["valid"]):
        parser.error("The requested crop has no mapped surface samples in the array.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as stage:
        folder = Path(stage) / "result"
        folder.mkdir()
        for stem, key in (("ink", "score"), ("five-plane", "baseline")):
            score = result[key]
            np.save(folder / f"{stem}-score.npy", score, allow_pickle=False)
            write_image(folder / f"{stem}-score.tif", score.astype(np.float32))
            shown = np.rint(255*np.clip(np.nan_to_num(score, nan=0.), 0, 1)).astype(np.uint8)
            write_image(folder / f"{stem}.png", shown)
        np.save(folder / "focus-depth.npy", result["focus"], allow_pickle=False)
        write_image(folder / "mapped.png", result["valid"].astype(np.uint8)*255)
        (folder / "projection.json").write_text(json.dumps({
            "array": args.array, "mesh": str(args.mesh), "xywh": args.xywh,
            "uv_level": args.uv_level, "volume_factor": args.volume_factor,
            "mesh_stride": args.mesh_stride, "radius": args.radius, "context": CONTEXT,
            "focus_width": FOCUS_WIDTH, "mapped_pixels": int(result["valid"].sum()),
            "ink_score": "Uncalibrated score in [0,1]. NaN means an unmapped pixel.",
            "focus_depth": "Signed depth in units of input voxels, relative to the traced surface.",
        }, indent=2) + "\n", encoding="utf-8")
        folder.rename(args.out.resolve())


if __name__ == "__main__":
    main()
