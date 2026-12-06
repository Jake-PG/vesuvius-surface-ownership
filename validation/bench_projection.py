"""Paired projection study of a fixed public 3D ink field and published 2D labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from numba import njit, prange, set_num_threads

from .case_data import CASES, PARIS_INK, PARIS_INK_V3, SparseLabel
from ink_projection import coherent_projection
from owned_render import ZarrVolume, competing_triangle, render
from project_ink import CONTEXT, FOCUS_WIDTH, projection_axes, projection_surface


TILE = 96
MAX_RADIUS = 27
BASELINES = (0, 2, 4, 6, 8, 12, 18, 27)
REF = "plain_27"
OWN = "owned_27"
COUNT_PER_STRATUM = 5
FIT = {"w00", "w01"}
DEV_SEED = "december-2026-sheet-ownership-ink-v1"


@njit(cache=True, parallel=True)
def probe(positions, normals, cells, steps, triangles, triangle_cells, cell_ids,
          triangle_bounds, node_bounds, children, ranges, indices, tree_depth):
    result = np.zeros((len(positions), len(steps)), dtype=np.bool_)
    for i in prange(len(positions)):
        stack = np.empty(tree_depth, dtype=np.int64)
        p = positions[i]
        n = normals[i]
        row, col = cells[i]
        for j in range(len(steps)):
            qx, qy, qz = p + steps[j] * n
            result[i, j] = competing_triangle(
                qx, qy, qz, p[0], p[1], p[2], row, col,
                triangles, triangle_cells, cell_ids, triangle_bounds, node_bounds,
                children, ranges, indices, 2, stack,
            ) >= 0
    return result


def grid_axes(case, scale, y, x, size=TILE):
    return projection_axes(scale, case.label_level, (x,y,size,size))


def tile_counts(sparse):
    result = {}
    nx = (sparse.shape[1] + TILE - 1) // TILE
    for y, x in sparse.nonzero():
        where = (y // TILE) * nx + x // TILE
        ids, counts = np.unique(where, return_counts=True)
        for i, n in zip(ids, counts):
            r, c = divmod(int(i), nx)
            key = (r*TILE, c*TILE)
            result[key] = result.get(key, 0) + int(n)
    return result


def select_tiles(case, surface, scale, ink, supervision, limit=None):
    counts = tile_counts(supervision)
    def order(pair):
        return hashlib.sha256(f"{DEV_SEED}:{case.key}:{pair[0]}:{pair[1]}".encode()).digest()
    candidates = sorted((p for p, n in counts.items() if n >= 400), key=order)[:800]
    rows = []
    rays, normals, owners = [], [], []
    for y, x in candidates:
        w, h = grid_axes(case, scale, y, x)
        if w[-1] > surface.valid.shape[1]-1 or h[-1] > surface.valid.shape[0]-1:
            continue
        positives = ink.crop(y, x, TILE, TILE) > 0
        supervised = supervision.crop(y, x, TILE, TILE) > 0
        if np.sum(positives & supervised) < 100 or np.sum(~positives & supervised) < 100:
            continue
        # Probe a regular set of 36 rays per tile. This rank uses mesh geometry only.
        p, n, o, v = surface.raster(*np.meshgrid(w[8::16], h[8::16]))
        if v.sum() < 30:
            continue
        rows.append((y, x, len(p[v])))
        rays.append(p[v])
        normals.append(n[v])
        owners.append(o[v])
    if not rows:
        return []
    flags = probe(np.concatenate(rays), np.concatenate(normals), np.concatenate(owners),
                  np.array([-27., -18., -8., 8., 18., 27.]), *surface.geometry)
    end = 0
    ranked = []
    for y, x, count in rows:
        hits = flags[end:end+count]
        ranked.append({"y": y, "x": x, "risk": int(hits.sum()),
                       "risk_depth": hits.sum(axis=0).tolist(), "probes": count})
        end += count
    chosen = []
    for name, seq in (("overlap", sorted((e for e in ranked if e["risk"] > 0),
                                       key=lambda r: (-r["risk"], order((r["y"], r["x"]))))),
                      ("regular", [e for e in ranked if e["risk"] == 0])):
        n = 0
        for e in seq:
            if any(max(abs(e["y"] - old["y"]), abs(e["x"] - old["x"])) < 2*TILE for old in chosen):
                continue
            chosen.append({**e, "stratum": name})
            n += 1
            if n >= (limit or COUNT_PER_STRATUM):
                break
    print(case.key, "geometry prior", len(ranked), "valid candidate tiles;",
          sum(x["risk"] > 0 for x in ranked), "with nonlocal hits;", len(chosen), "selected", flush=True)
    return chosen


def needed_chunks(surface, volume, x, y, radius):
    p, n, _, valid = surface.raster(*np.meshgrid(x, y))
    if not np.any(valid):
        return set()
    ends = np.vstack([p[valid] - radius * n[valid], p[valid] + radius * n[valid]])
    lower = np.maximum(0, np.floor(ends.min(axis=0)[::-1]).astype(int))
    upper = np.minimum(volume.shape, np.floor(ends.max(axis=0)[::-1]).astype(int) + 2)
    return {volume.separator.join(map(str, idx)) for idx in itertools.product(*(
        range(a,b+1) for a,b in zip(lower//volume.chunk, (upper-1)//volume.chunk)
    ))}


def swept_bounds(surface, x, y, radius):
    p, n, _, valid = surface.raster(*np.meshgrid(x, y))
    first, last = p[valid]-radius*n[valid], p[valid]+radius*n[valid]
    both = np.concatenate([first,last])
    return (np.floor(both.min(axis=0)).astype(int).tolist(),
            (np.floor(both.max(axis=0)).astype(int)+1).tolist())


def prefetch(volume, chunks):
    def get(key):
        try:
            volume.fetch(key)
        except FileNotFoundError:
            return False
        return True
    with ThreadPoolExecutor(max_workers=10) as pool:
        return sum(pool.map(get, sorted(chunks)))


def max_in(stack, radius):
    mid = stack.shape[0] // 2
    values = np.max(np.where(np.isfinite(stack[mid-radius:mid+radius+1]),
                             stack[mid-radius:mid+radius+1], -np.inf), axis=0)
    return np.where(np.isfinite(values), values, np.nan)


def projection_scores(result, restricted=False):
    original, owned, support = (result[k] for k in ("baseline", "owned", "owned_weight"))
    if restricted:
        scores = {f"plain_{r}":max_in(original,r) for r in (2,12,27)}
        scores["owned_27"] = max_in(owned,27)
        scores["shifted_-3_12"] = max_in(original[MAX_RADIUS-15:MAX_RADIUS+10], 12)
        for use_geometry, name in ((False, "plain"),(True, "owned")):
            scores[f"coherent_{name}_24_9"], _ = coherent_projection(
                original/255., support, context=CONTEXT, width=FOCUS_WIDTH, ownership=use_geometry,
            )
        return scores
    scores = {f"plain_{r}": max_in(original, r) for r in BASELINES}
    scores.update({f"owned_{r}": max_in(owned, r) for r in BASELINES})
    depth = np.arange(-MAX_RADIUS, MAX_RADIUS+1)[:, None, None]
    # Scores are probabilities on an 8-bit storage scale. This fixed soft-depth
    # prior is an additional baseline for the effect of centre preference.
    for sigma in [3, 6, 12]:
        prior = np.exp(-0.5 * (depth/sigma)**2)
        scores[f"weighted_{sigma}"] = max_in(original*prior, MAX_RADIUS)
        scores[f"owned_weighted_{sigma}"] = max_in(owned*prior, MAX_RADIUS)
    # Discard partial foreign contributions without allowing a tiny remainder to dominate.
    scores["owned_half_27"] = max_in(np.where(support >= 0.5, owned, np.nan), MAX_RADIUS)
    scores["owned_half_12"] = max_in(np.where(support >= 0.5, owned, np.nan), 12)
    for r in (6, 8, 12):
        scores[f"hybrid_{r}"] = np.fmax(scores[f"plain_{r}"], scores["owned_half_27"])
    for shift in (-6, -3, 3, 6):
        for radius in (4, 8, 12):
            start, stop = MAX_RADIUS+shift-radius, MAX_RADIUS+shift+radius+1
            scores[f"shifted_{shift:+d}_{radius}"] = max_in(original[start:stop], radius)
    for context, width in ((6, 3), (8, 5), (12, 5), (12, 7), (18, 7), (24, 9)):
        for use_geometry in (False, True):
            name = "coherent" + ("_owned" if use_geometry else "_plain") + f"_{context}_{width}"
            score, _ = coherent_projection(original / 255., support, context=context, width=width,
                                          ownership=use_geometry)
            scores[name] = score
    return scores


def statistics(label, score):
    if len(label) == 0 or not np.any(label) or np.all(label):
        return None
    ids = np.argsort(-score, kind="stable")
    values, target = score[ids], label[ids]
    stop = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values)-1]
    tp = np.cumsum(target)[stop]
    fp = stop + 1 - tp
    recall = tp / tp[-1]
    precision = tp / (stop + 1)
    at = int(np.searchsorted(recall, 0.8))
    last_recall = recall[at-1] if at else 0.
    fpr = fp/fp[-1]
    last_fpr = fpr[at-1] if at else 0.
    # Interpolate within the tied score group at 80% recall. This is an ROC
    # summary, with uniform tie breaking, rather than a deployment threshold.
    at_target = last_fpr + (fpr[at]-last_fpr) * (0.8-last_recall)/(recall[at]-last_recall)
    return {
        "ap": float(np.dot(np.diff(recall, prepend=0), precision)),
        "fpr_at_recall80":float(at_target),
        "deterministic_recall_at_cutoff":float(recall[at]),
    }


def read_case(case, args):
    target = args.out / case.key
    target.mkdir(parents=True, exist_ok=True)
    volume = ZarrVolume(args.volume, args.out/"chunk-cache")
    expected_xyz = (37892, 16347, 16347)
    if args.volume == PARIS_INK and tuple(volume.shape) != expected_xyz:
        raise RuntimeError("4.8-µm prediction grid changed")
    folder = args.data / case.key
    tick = time.monotonic()
    surface, scale = projection_surface(folder / "mesh", 2 ** case.label_level, 2)
    ink, supervision = [SparseLabel(folder / name) for name in ("inklabels", "supervision")]
    tiles = select_tiles(case, surface, scale, ink, supervision, args.limit)
    inputs = [e for path in sorted(args.out.glob("PHercParis4-*/selection.json"))
              if path.parent.name.removeprefix("PHercParis4-") in FIT
              for e in json.loads(path.read_bytes()) if "xyz_bounds" in e]
    for e in tiles:
        x, y = grid_axes(case, scale, e["y"], e["x"])
        e["xyz_bounds"] = swept_bounds(surface, x, y, MAX_RADIUS)
    if case.name not in FIT:
        def intersects(test, dev):
            return all(l1 <= h2 and l2 <= h1
                       for l1,h1,l2,h2 in zip(test[0], test[1], dev[0], dev[1]))
        before = len(tiles)
        tiles = [e for e in tiles if not any(intersects(e["xyz_bounds"], d["xyz_bounds"]) for d in inputs)]
        print(case.key, "excluded", before-len(tiles), "tiles whose sample boxes meet calibration", flush=True)
    (target/"selection.json").write_text(json.dumps(tiles, indent=2)+"\n", encoding="utf-8")
    tiles = [e for e in tiles if args.refresh or not (target/f"{e['y']}-{e['x']}.npz").exists()]
    chunks = set()
    for e in tiles:
        x, y = grid_axes(case, scale, e["y"], e["x"])
        chunks |= needed_chunks(surface, volume, x, y, MAX_RADIUS)
    if chunks:
        print(case.key, "prefetch", len(chunks), "probability chunks", flush=True)
        print(case.key, "loaded", prefetch(volume, chunks), "chunks", flush=True)
    for e in tiles:
        y0, x0 = e["y"], e["x"]
        path = target/f"{y0}-{x0}.npz"
        x, y = grid_axes(case, scale, y0, x0)
        sampled = render(surface, volume, x, y, np.arange(-MAX_RADIUS, MAX_RADIUS+1), tile_size=48)
        scores = projection_scores(sampled, restricted=args.locked)
        label = ink.crop(y0, x0, TILE, TILE) > 0
        supervised = supervision.crop(y0, x0, TILE, TILE) > 0
        valid = np.isfinite(sampled["baseline"][MAX_RADIUS])
        scores = {k: np.where(valid, np.nan_to_num(v, nan=0.), np.nan) for k,v in scores.items()}
        keep = valid & supervised
        if keep.sum() < 0.9 * supervised.sum():
            print(case.key, y0, x0, "label coverage", round(keep.sum()/supervised.sum(),3), flush=True)
        risk = np.any(sampled["owned_weight"] < 1, axis=0)
        depth = np.nan_to_num(sampled["baseline"], nan=-1.).argmax(axis=0)
        np.savez_compressed(path, ink=label, supervised=supervised, valid=valid, risk=risk,
                            max_depth=depth-MAX_RADIUS,
                            **scores)
    print(case.key, "finished in", round(time.monotonic()-tick, 1), "s", flush=True)


def score_case(case, out):
    target = out / case.key
    tiles = json.loads((target/"selection.json").read_bytes())
    rows = []
    records = {}
    for e in tiles:
        with np.load(target/f"{e['y']}-{e['x']}.npz") as a:
            keep = a["valid"] & a["supervised"]
            labels = a["ink"][keep]
            scores = {k: a[k][keep] for k in a.files if k.startswith(
                ("plain_", "owned_", "weighted_", "hybrid_", "coherent_", "shifted_"))}
            rows.append({**e, "supervised": int(a["supervised"].sum()), "scored": len(labels),
                         "ink": int(labels.sum()), "at_risk": int(a["risk"][keep].sum()),
                         "stats": {k: statistics(labels,v) for k,v in scores.items()}})
            for sub in ("all",e["stratum"]):
                group = records.setdefault(sub, {"label": []})
                group["label"].append(labels)
                for k,v in scores.items():
                    group.setdefault(k,[]).append(v)
    groups = {}
    for sub, group in records.items():
        labels = np.concatenate(group.pop("label"))
        groups[sub] = {k: statistics(labels, np.concatenate(v)) for k,v in group.items()}
    return dict(case=asdict(case), tiles=rows, groups=groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "paris-ink")
    parser.add_argument("--which", choices=["dev", "holdout", "all"], default="dev")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--limit", type=int, help="Override the number of tiles per stratum for a smoke run.")
    parser.add_argument("--older-field", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--locked", action="store_true", help="Render only the seven locked projection arms.")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    args.volume = PARIS_INK_V3 if args.older_field else PARIS_INK
    cases = [c for c in CASES if c.scroll == "PHercParis4" and
             (args.which=="all" or (c.name in FIT)==(args.which=="dev")) and
             (args.names is None or c.name in args.names)]
    set_num_threads(8)
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.score_only:
        for c in cases:
            read_case(c, args)
    if args.render_only:
        return
    report = {c.name: score_case(c, args.out) for c in cases}
    (args.out/f"{args.which}-metrics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    for name, case in report.items():
        print(name, len(case["tiles"]), "tiles", sum(t["scored"] for t in case["tiles"]), "pixels",
              sum(t["at_risk"] for t in case["tiles"]), "at risk")
        for k, group in case["groups"].items():
            print(" ", k, {key: round(value["ap"], 4) for key,value in group.items() if value})


if __name__ == "__main__":
    main()
