"""Replay all four comparisons from pinned public Scroll Prize source bytes."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from evaluate_profiles import evaluate
from export_owned_zarr import export
from owned_render import ZarrVolume
from select_geometry_crop import select
from verify_native_control import verify_native_control

BASE = Path(__file__).resolve().parent


def sha256(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def fetch(url, target, expected_hash, offline):
    if not target.exists():
        if offline:
            raise FileNotFoundError(f"Offline replay needs {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as response, TemporaryDirectory(dir=target.parent) as temp:
            payload = response.read()
            if hashlib.sha256(payload).hexdigest() != expected_hash:
                raise RuntimeError(f"The published input differs from the evidence manifest: {url}")
            staged = Path(temp) / target.name
            staged.write_bytes(payload)
            staged.replace(target)
    if sha256(target) != expected_hash:
        raise RuntimeError(f"Cached source differs from the evidence manifest: {target}")


def run(script, *args):
    subprocess.run([sys.executable, str(BASE / script), *map(str, args)], check=True, cwd=BASE)


def verify_export(result, volume_info, directory):
    export(result, directory, volume_info["voxel_um"])
    with np.load(result) as saved:
        checks = {
            "intensity": saved["owned"],
            "support": np.where(np.isfinite(saved["owned"]), saved["owned_weight"], 0),
        }
        offsets = saved["signed_offsets"]
        for name, expected in checks.items():
            group = directory / f"{name}.zarr"
            store = ZarrVolume(str(group / "0"), directory)
            data, origin = store.read_region([0, 0, 0], store.shape, 128)
            np.testing.assert_array_equal(origin, [0, 0, 0])
            np.testing.assert_array_equal(data, expected)
            attrs = json.loads((group / ".zattrs").read_text(encoding="utf-8"))
            axes = [axis["name"] for axis in attrs["multiscales"][0]["axes"]]
            np.testing.assert_array_equal(axes, ["z", "y", "x"])
        coordinates = json.loads((directory / "coordinates.json").read_text(encoding="utf-8"))
        np.testing.assert_array_equal(coordinates["signed_offsets_in_source_voxels"], offsets)
        return int(checks["intensity"].size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=BASE / "replayed")
    parser.add_argument("--offline", action="store_true", help="Require all published source bytes in workspace")
    args = parser.parse_args()
    manifest = json.loads((BASE / "evidence/manifest.json").read_text(encoding="utf-8"))
    replay = args.workspace.resolve()
    cache = replay / "cache"
    replay.mkdir(parents=True, exist_ok=True)
    for name, source in manifest["sources"].items():
        mesh = replay / f"{name}.tifxyz"
        for filename, digest in source["mesh_sha256"].items():
            fetch(f"{source['mesh']}/{filename}", mesh / filename, digest, args.offline)
        # Pin the chunk payloads used by the recorded paired comparisons.
        namespace = hashlib.sha256(source["array"].encode()).hexdigest()[:20]
        for filename, digest in source["array_sha256"].items():
            fetch(f"{source['array']}/{filename}", cache / namespace / filename.replace("/", "_"),
                  digest, args.offline)
        if "selection" in source and select(mesh) != source["selection"]:
            raise AssertionError("Geometry-only crop selection changed")
        if name == "w013":
            fixture = BASE / "evidence/villa-bilinear-control.tif"
            control = manifest["checks"]["native_vc3d"]
            if sha256(fixture) != control["fixture_sha256"]:
                raise AssertionError("Native TIFF fixture does not match the manifest")
            n = verify_native_control(mesh, ZarrVolume(source["array"], cache, cached_only=True),
                                      fixture, control["crop_xywh"])
            print(f"Native centre-plane control matched {n} pixels.", flush=True)
        current = []
        for case in manifest["cases"]:
            if case["source"] != name:
                continue
            filename = case["filename"]
            result = replay / filename
            evidence = BASE / "evidence" / filename
            if sha256(evidence) != case["sha256"]:
                raise AssertionError(f"Evidence file does not match the manifest: {filename}")
            with TemporaryDirectory(dir=replay) as temp:
                staged = Path(temp) / filename
                run("owned_render.py", "--mesh", mesh, "--array", source["array"], "--output", staged,
                    "--cache", cache, "--cached-only", "--xywh", *case["xywh"], "--radius", case["radius"])
                with np.load(staged) as new, np.load(evidence) as old:
                    for key in ("baseline", "owned", "owned_weight"):
                        np.testing.assert_allclose(new[key], old[key], rtol=0, atol=2e-5, equal_nan=True)
                    for key in ("xywh", "pitch", "signed_offsets", "scale", "local_cells"):
                        np.testing.assert_array_equal(new[key], old[key])
                    np.testing.assert_array_equal(new["witness"] >= 0, old["witness"] >= 0)
                    for radius, expected in case["profiles"].items():
                        if evaluate(old, float(radius)) != expected:
                            raise AssertionError(f"Recorded metrics do not match {filename} at radius {radius}")
                if case.get("check_ome_zarr"):
                    n = verify_export(staged, source, Path(temp) / "ome")
                    print(f"OME-Zarr round trip matched {n} intensity and {n} support elements.", flush=True)
                staged.replace(result)
            current.append(result)
        run("verify_owned_render.py", "--mesh", mesh, "--array", source["array"], "--cache", cache,
            "--cached-only", "--draws", 64, *current)
    print(f"Replay matches the recorded evidence. Results in {replay}")


if __name__ == "__main__":
    main()
