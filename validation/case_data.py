"""Stage public TIFXYZ meshes and sparse September 2026 ink annotations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import struct
import time
from urllib.request import urlopen

import numpy as np
from numcodecs import Blosc

from .public_index import BASE, list_bucket


@dataclass(frozen=True)
class Case:
    scroll: str
    name: str
    segment: str
    scan: str
    um: str
    label_level: int

    @property
    def source(self):
        return f"{self.scroll}/segments/{self.segment}"

    @property
    def mesh(self):
        return f"{self.source}/mesh/{self.segment[:14]}-on-{self.scan}-{self.um}um.tifxyz"

    @property
    def label_root(self):
        return f"{self.source}/ink-labels/{self.um}um-volume-{self.scan}/20260918/"

    @property
    def key(self):
        return f"{self.scroll}-{self.name}"


PARIS = {
    "w00": "20231016151002",
    "w01": "20230702185753",
    "w02": "20231007101619",
    "w03": "20231106155351",
    "w05": "20231012184424",
    "w06": "20231210121321",
    "w07": "20231031143852",
    "w09": "20230929220926",
}
SCROLL4 = {
    "w013": "20240304141531-w013_20240304141531_flatboi",
    "w018": "20240304144031-w018_20240304144031_flatboi",
    "w023": "20240304161941-w023_20240304161941_flatboi",
    "w028": "20251208130119-w028_20251208130119156_flatboi",
    "w029": "20251212185248-w029_20251212185248662_flatboi",
    "w031": "20251223230000-w031_2025122323_flatboi",
}
SCROLL139 = {
    "w035": "20260317000000-w035_2026031718",
    "w039": "20260302000000-w039_2026030210",
    "w040": "20250831000000-w040_2025083102",
    "w041": "20260108000000-w041_2026010816",
    "w044": "20260115000000-w044_2026011522",
}
CASES = (
    [Case("PHercParis4", n, s, "20260411134726", "2.4", 2) for n, s in PARIS.items()]
    + [Case("PHerc1667", n, s, "20251217075048", "2.399", 2) for n, s in SCROLL4.items()]
    + [Case("PHerc0139", n, s, "20250728140407", "9.362", 0) for n, s in SCROLL139.items()]
)
PARIS_INK = (
    BASE + "PHercParis4/representations/predictions/ink-3d/"
    "20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/0"
)
PARIS_INK_V3 = (
    BASE + "PHercParis4/representations/predictions/ink-3d/"
    "20260411134726-ink3d-20260428123845-v3-78k-fullsup.zarr/1"
)
NAMES = ("inklabels", "supervision")
MISSING = (1 << 64) - 1


def download(path, url):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return path
    for attempt in range(3):
        pending = path.with_name(path.name + ".part")
        try:
            with urlopen(url, timeout=35) as stream, pending.open("wb") as output:
                size = stream.length
                while block := stream.read(1 << 20):
                    output.write(block)
            if size is not None and pending.stat().st_size != size:
                raise OSError(f"Truncated download of {url}")
            pending.replace(path)
            return path
        except OSError:
            pending.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def collect_metadata(case, root):
    folder = root / case.key
    def grab(relative, remote):
        return download(folder / relative, BASE + remote)
    files = {}
    for name in NAMES:
        prefix = f"{case.label_root}{name}.zarr/{case.label_level}/"
        meta = grab(f"{name}/zarr.json", prefix + "zarr.json")
        shard_shape = json.loads(meta.read_bytes())["chunk_grid"]["configuration"]["chunk_shape"]
        shape = json.loads(meta.read_bytes())["shape"]
        for indices in itertools.product(*(range((a+b-1)//b) for a,b in zip(shape, shard_shape))):
            chunk = "c/" + "/".join(map(str, indices))
            path = folder / name / chunk
            if not path.is_file():
                sub = prefix + chunk.rsplit("/", 1)[0] + "/"
                _, keys = list_bucket(sub)
                if prefix + chunk not in {key for key, _ in keys}:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.with_suffix(".absent").touch()
                    continue
                grab(f"{name}/{chunk}", prefix + chunk)
            files[f"{name}/{chunk}"] = BASE + prefix + chunk
        files[f"{name}/zarr.json"] = BASE + prefix + "zarr.json"
    grab("mesh/meta.json", f"{case.mesh}/meta.json")
    for name in ("x", "y", "z"):
        grab(f"mesh/{name}.tif", f"{case.mesh}/{name}.tif")
        files[f"mesh/{name}.tif"] = f"{BASE}{case.mesh}/{name}.tif"
    files["mesh/meta.json"] = f"{BASE}{case.mesh}/meta.json"
    rows = {}
    for rel, url in files.items():
        rows[rel] = {"url": url, "sha256": hashlib.file_digest((folder / rel).open("rb"), "sha256").hexdigest()}
    (folder / "sources.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def crc32c(payload):
    """Small Zarr shard indices need no system CRC extension."""
    crc = 0xffffffff
    for value in payload:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return crc ^ 0xffffffff


class SparseLabel:
    def __init__(self, folder):
        meta = json.loads((folder / "zarr.json").read_bytes())
        self.shape = tuple(meta["shape"])
        self.outer = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        config = meta["codecs"][0]["configuration"]
        self.inner = tuple(config["chunk_shape"])
        if (meta["zarr_format"], meta["data_type"], meta["fill_value"], config["index_location"],
            meta["codecs"][0]["name"], [c["name"] for c in config["codecs"]],
            [c["name"] for c in config["index_codecs"]]) != (
            3, "uint8", 0, "end", "sharding_indexed", ["bytes", "blosc"], ["bytes", "crc32c"]
        ):
            raise ValueError(f"Unexpected label Zarr layout at {folder}")
        self.decoder = Blosc(cname="zstd")
        self._blocks = {}
        for path in sorted((folder / "c").glob("*/*")):
            if path.suffix == ".absent":
                continue
            outer = (int(path.parent.name), int(path.name))
            self._read_shard(path.read_bytes(), outer)

    def _read_shard(self, data, outer):
        grid = tuple(o // i for o, i in zip(self.outer, self.inner))
        tail = grid[0] * grid[1] * 16 + 4
        if len(data) < tail or crc32c(data[-tail:-4]) != struct.unpack("<I", data[-4:])[0]:
            raise ValueError("Label shard integrity check failed")
        index = np.frombuffer(data[-tail:-4], dtype="<u8").reshape(*grid, 2)
        for y, x in np.argwhere(index[:, :, 0] != MISSING):
            start, size = map(int, index[y, x])
            if start + size > len(data) - tail:
                raise ValueError("Invalid label chunk bounds")
            decoded = self.decoder.decode(data[start:start+size])
            value = np.frombuffer(decoded, np.uint8).reshape(self.inner)
            if np.any(value):
                self._blocks[outer[0] * grid[0] + y, outer[1] * grid[1] + x] = value

    def nonzero(self):
        for (r, c), block in sorted(self._blocks.items()):
            y, x = np.nonzero(block)
            y, x = r * self.inner[0] + y, c * self.inner[1] + x
            good = (y < self.shape[0]) & (x < self.shape[1])
            if np.any(good):
                yield y[good], x[good]

    def crop(self, y, x, height, width):
        output = np.zeros((height, width), dtype=np.uint8)
        bh, bw = self.inner
        for r in range(y//bh, (y+height-1)//bh+1):
            for c in range(x//bw, (x+width-1)//bw+1):
                value = self._blocks.get((r,c))
                if value is None:
                    continue
                ya, yb = max(y, r*bh), min(y+height, (r+1)*bh)
                xa, xb = max(x, c*bw), min(x+width, (c+1)*bw)
                output[ya-y:yb-y, xa-x:xb-x] = value[ya-r*bh:yb-r*bh, xa-c*bw:xb-c*bw]
        return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--scroll", choices=sorted({case.scroll for case in CASES}), required=True)
    parser.add_argument("--names", nargs="+")
    args = parser.parse_args()
    cases = [c for c in CASES if c.scroll == args.scroll and (not args.names or c.name in args.names)]
    def stage(case):
        collect_metadata(case, args.data)
        folder = args.data / case.key
        ink, mask = (SparseLabel(folder / name) for name in NAMES)
        print(case.key, ink.shape, "ink", sum(len(y) for y, _ in ink.nonzero()),
              "supervision", sum(len(y) for y, _ in mask.nonzero()), flush=True)
    if not cases:
        parser.error("No matching cases")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(stage, cases))
