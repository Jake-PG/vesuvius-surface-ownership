"""Recreate the reported per-segment values from the bundled score arrays."""
from collections import defaultdict
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .audit_projection import ARMS, PROPOSED, overlap, scores


def verify(folder):
    with (folder/"files.sha256.json").open(encoding="utf-8") as f:
        hashes=json.load(f)
    for rel,digest in hashes.items():
        with (folder/rel).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError(f"Hash mismatch for {rel}")
    expected = json.loads((folder/"results.json").read_bytes())
    selection = json.loads((folder/"tiles.json").read_bytes())
    per_segment=defaultdict(list)
    keep_samples = 0
    with np.load(folder/"patch_scores.npz",allow_pickle=False) as values:
        standard = len(selection),96,96
        blocks={name:values[name] for name in (*ARMS,"ink","valid","supervised")}
        for name,values in blocks.items():
            if values.shape != standard:
                raise ValueError(f"Unexpected {name} evidence dimensions")
        for i,e in enumerate(selection):
            a={name:values[i] for name,values in blocks.items()}
            valid=a["valid"]
            if np.any(a[PROPOSED][valid] > a["plain_27"][valid]/255. + 2e-7):
                raise ValueError("The adaptive score exceeded the maximum input probability.")
            keep_samples+=int((a["valid"]&a["supervised"]).sum())
            per_segment[e["segment"]].append((e,a))
    counts=0
    recalc={}
    for segment,group in per_segment.items():
        recalc[segment]={}
        for label in ("all","overlap","regular"):
            actual=scores(group,label)
            ref=expected["per_segment"][segment][label]
            if actual is None or ref is None:
                if actual != ref:
                    raise ValueError(f"Incorrect empty stratum in {segment}: {label}")
                continue
            for key in ("tiles","officially_supervised_pixels","labelled_pixels","ink_pixels"):
                if actual[key]!=ref[key]:
                    raise ValueError(f"Coverage mismatch in {segment}: {label}, {key}")
            for arm in ARMS:
                for metric in actual["metrics"][arm]:
                    if not math.isclose(actual["metrics"][arm][metric],ref["metrics"][arm][metric],
                                        rel_tol=0,abs_tol=1e-12):
                        raise ValueError(f"Metric mismatch in {segment}: {label}, {arm}, {metric}")
                    counts+=len(actual["metrics"][arm])
            recalc[segment][label]=actual
    develop=[e for e in selection if e["segment"] in expected["calibration_cases"]]
    assess=[e for e in selection if e["segment"] in expected["assessment_cases"]]
    if any(overlap(a,b) for a,b in itertools.product(develop,assess)):
        raise ValueError("Assessment and calibration use intersecting sampling boxes")
    for label,stratum in expected["by_stratum"].items():
        rows=[recalc[segment][label] for segment in expected["assessment_cases"]
              if label in recalc[segment]]
        if sum(g["labelled_pixels"] for g in rows)!=stratum["pixels"]:
            raise ValueError(f"Aggregate coverage is inconsistent for stratum {label}")
        for arm,checks in stratum["means"].items():
            for key,v in checks.items():
                mean=np.mean([g["metrics"][arm][key] for g in rows])
                if not math.isclose(mean,v,rel_tol=0,abs_tol=1e-12):
                    raise ValueError(f"Aggregate {label} {arm} {key} mismatch")
    print(f"Verified {counts} metric values on {keep_samples:,} supervised pixels "
          f"({len(assess)} assessment crops, {len(develop)} calibration crops).")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path,nargs="?",
                        default=Path(__file__).resolve().parent.parent/"evidence"/"ink"/"primary")
    args=parser.parse_args()
    verify(args.folder)
