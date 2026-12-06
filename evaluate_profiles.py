"""Evaluate projections and paired depth profiles on saved, registered CT crops."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from owned_render import comparison


def peaks(stencils, drop):
    left, previous, centre, following, right = np.moveaxis(stencils, -1, 0)
    return ((centre > previous) & (centre >= following) &
            (centre - left >= drop) & (centre - right >= drop))


def evaluate(saved, radius):
    offsets = saved["signed_offsets"]
    layers = np.abs(offsets) <= radius
    arrays = {key: saved[key][layers] for key in ("baseline", "owned", "owned_weight")}
    b, a, support = (arrays[key] for key in ("baseline", "owned", "owned_weight"))
    raw_max = np.max(np.where(np.isfinite(b), b, -np.inf), axis=0)
    own_max = np.max(np.where(np.isfinite(a), a, -np.inf), axis=0)
    paired = np.isfinite(own_max) & np.isfinite(raw_max)
    central = offsets[layers] == 0
    if len(b) >= 5:
        b_windows = sliding_window_view(b, 5, axis=0)
        a_windows = sliding_window_view(a, 5, axis=0)
    else:
        b_windows, a_windows = (np.empty((0, *b.shape[1:], 5)) for _ in (b, a))
    raw_windows = np.isfinite(b_windows).all(axis=-1)
    both = raw_windows & np.isfinite(a_windows).all(axis=-1)
    result = {
        **comparison(arrays), "raw_only_max_pixels": int((np.isfinite(raw_max) & ~np.isfinite(own_max)).sum()),
        "max_pixels_increase_by_10": int((own_max[paired] - raw_max[paired] >= 10).sum()),
        "central_samples": int(np.isfinite(b[central]).sum()),
        "central_samples_unchanged": int((np.isfinite(b[central]) & (a[central] == b[central])).sum()),
        "raw_finite_five_sample_windows": int(raw_windows.sum()),
        "common_finite_five_sample_windows": int(both.sum()),
        "peak_drop_levels": {},
    }
    for drop in (10, 20):
        before, after = peaks(b_windows, drop), peaks(a_windows, drop)
        raw_peaks = before & raw_windows
        result["peak_drop_levels"][str(drop)] = {
            "raw_peak_centres": int(raw_peaks.sum()),
            "raw_peak_centres_with_zero_support": int((raw_peaks & (support[2:-2] == 0)).sum()),
            "common_windows_before_peaks": int((before & both).sum()),
            "common_windows_after_peaks": int((after & both).sum()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", nargs="+", type=Path)
    args = parser.parse_args()
    report = {}
    for file in args.renders:
        with np.load(file) as saved:
            aperture = float(np.max(np.abs(saved["signed_offsets"])))
            report[file.name] = {f"{radius:g}": evaluate(saved, radius) for radius in (aperture, 8)}
    print(json.dumps(report, indent=2))
