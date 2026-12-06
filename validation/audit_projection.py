"""Summarize paired projection scores and check the spatial split and metric."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .bench_projection import FIT, statistics
from .case_data import CASES, PARIS_INK, PARIS_INK_V3


ARMS = (
    "plain_2", "plain_12", "shifted_-3_12", "plain_27", "owned_27",
    "coherent_plain_24_9", "coherent_owned_24_9",
)
PROPOSED = ARMS[-1]


def overlap(a, b):
    lo, hi = a["xyz_bounds"]
    other_lo, other_hi = b["xyz_bounds"]
    return all(x0 <= y1 and y0 <= x1 for x0,x1,y0,y1 in zip(lo,hi,other_lo,other_hi))


def independent_ap(label, score):
    # Build per-score counts directly instead of sorting the individual samples.
    _, inv = np.unique(-score, return_inverse=True)
    n = np.bincount(inv)
    pos = np.bincount(inv, weights=label.astype(float))
    return float(np.sum((pos / np.sum(pos)) * (np.cumsum(pos) / np.cumsum(n))))


def read_rows(root):
    report = {}
    samples = {}
    for case in [c.name for c in CASES if c.scroll == "PHercParis4"]:
        directory = root/f"PHercParis4-{case}"
        selection = json.loads((directory/"selection.json").read_bytes())
        assert selection, f"Empty selection for {case}"
        samples[case] = []
        for e in selection:
            with np.load(directory/f"{e['y']}-{e['x']}.npz", allow_pickle=False) as a:
                if not all(k in a.files for k in ARMS):
                    raise ValueError(f"Incomplete predictions for {case} {e['x']} {e['y']}")
                samples[case].append((e, {k:a[k] for k in a.files}))
        report[case] = dict(count=len(selection), role="development" if case in FIT else "assessment")
    return report,samples


def scores(samples, stratum="all"):
    grouped = [(e,a) for e,a in samples if stratum=="all" or e["stratum"]==stratum]
    if not grouped:
        return None
    labels = []
    fields = {}
    supervised = 0
    for _, a in grouped:
        keep = a["supervised"] & a["valid"]
        labels.append(a["ink"][keep])
        supervised += int(a["supervised"].sum())
        for k in ARMS:
            fields.setdefault(k, []).append(a[k][keep])
    y = np.concatenate(labels)
    if y.sum() == 0 or y.all():
        raise ValueError("A scored group must contain both positive and negative references.")
    summaries = {}
    for k,parts in fields.items():
        pred = np.concatenate(parts)
        if not np.isfinite(pred).all():
            raise ValueError(f"Found an undefined score on a mapped label pixel in {k}")
        m = statistics(y,pred)
        if not math.isclose(m["ap"], independent_ap(y,pred), abs_tol=1e-12):
            raise ValueError(f"Independent AP disagrees on {k}")
        summaries[k] = m
    return {"tiles":len(grouped), "officially_supervised_pixels":supervised,
            "labelled_pixels":len(y), "ink_pixels":int(y.sum()), "metrics":summaries}


def review(root, output, *, source=PARIS_INK):
    output.mkdir(parents=True,exist_ok=True)
    report, samples = read_rows(root)
    evaluation = [k for k in samples if k not in FIT]
    develop = [(k,e) for k,row in samples.items() if k in FIT for e,_ in row]
    assess = [(k,e) for k,row in samples.items() if k not in FIT for e,_ in row]
    for (s,e),(t,f) in itertools.product(develop,assess):
        if overlap(e,f):
            raise ValueError(f"Calibration and assessment boxes overlap: {s}, {t}.")
    other_boxes = sum(overlap(e,f) for (s,e),(t,f) in itertools.combinations(assess, 2) if s != t)
    for case,row in samples.items():
        report[case].update({label:scores(row,label) for label in ("all","regular","overlap")})
    by_group = {}
    for label in ("all", "overlap", "regular"):
        pool = [report[v][label] for v in evaluation if report[v][label] is not None]
        if not pool:
            continue
        by_group[label] = {
            "segments":len(pool),
            "tiles":sum(r["tiles"] for r in pool),
            "pixels":sum(r["labelled_pixels"] for r in pool),
            "ink":sum(r["ink_pixels"] for r in pool),
            "means":{k:{metric:float(np.mean([r["metrics"][k][metric] for r in pool]))
                        for metric in pool[0]["metrics"][k]} for k in ARMS},
            "wins_by_ap":{k:sum(r["metrics"][PROPOSED]["ap"] > r["metrics"][k]["ap"] for r in pool)
                          for k in ARMS[:-1]},
        }
    with (output/"segment_scores.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["segment","role","stratum","tiles","mapped_label_pixels","ink_label_pixels",
                         "method","average_precision","false_positive_rate_at_80pct_recall","achieved_recall"])
        for case,row in report.items():
            for label in ("all","overlap","regular"):
                group=row[label]
                if group is None:
                    continue
                for method,stats in group["metrics"].items():
                    writer.writerow([case,row["role"],label,group["tiles"],group["labelled_pixels"],group["ink_pixels"],
                                     method,stats["ap"],stats["fpr_at_recall80"],stats["deterministic_recall_at_cutoff"]])
    results = dict(probability_source=source, assessment_cases=evaluation, calibration_cases=sorted(FIT),
                   assessment_cross_segment_box_intersections=other_boxes, proposed_method=PROPOSED,
                   by_stratum=by_group, per_segment=report)
    (output/"results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(by_group,indent=2))
    print("Cross-segment intersections between assessment sample boxes:",other_boxes)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--older-field",action="store_true")
    args = parser.parse_args()
    review(args.cache,args.out,source=PARIS_INK_V3 if args.older_field else PARIS_INK)


if __name__ == "__main__":
    main()
