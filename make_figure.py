"""Render the side-by-side figure from the two pinned PHerc.1667 evidence files."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def plot(evidence, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": "#142538",
                         "axes.labelcolor": "#31465a", "xtick.color": "#41556a", "ytick.color": "#41556a"})
    fig = plt.figure(figsize=(10.7, 9.5), facecolor="#f5f7fa")
    grid = fig.add_gridspec(3, 4, left=.095, bottom=.103, right=.933, top=.82,
                           width_ratios=[1, 1, 1, .064], height_ratios=[1, 1, .90],
                           wspace=.12, hspace=.30)
    fig.text(.095, .946, "Reducing cross-turn signal in scroll CT", fontsize=26, fontweight="bold")
    fig.text(.095, .906, "PHerc.1667 w013  ·  Two 96 × 80 crops  ·  109 layers over ±427 µm",
             fontsize=11, color="#41556a")
    fig.text(.095, .872, "Max-intensity projections from identical sampling rays and CT inputs",
             fontsize=10.5, color="#41556a")
    labels = ("Unfiltered reference", "Ownership-filtered", "Unfiltered minus filtered")
    for i, name in enumerate(("w013-a.npz", "w013-b.npz")):
        with np.load(evidence / name) as d:
            before, after = d["baseline"], d["owned"]
            first, second = np.nanmax(before, axis=0), np.nanmax(after, axis=0)
            change = first - second
            panels = [fig.add_subplot(grid[i, j]) for j in range(3)]
            for j, (image, axis) in enumerate(zip((first, second, change), panels)):
                if j < 2:
                    axis.imshow(image, vmin=0, vmax=255, cmap="gray", interpolation="nearest")
                else:
                    scale = TwoSlopeNorm(vmin=-130, vcenter=0, vmax=130)
                    delta = axis.imshow(image, norm=scale, cmap="RdBu_r", interpolation="nearest")
                if i == 0:
                    axis.set_title(labels[j], fontsize=10.5, color="#142538", pad=11, loc="left")
                axis.set_xticks([])
                axis.set_yticks([])
                axis.spines[:].set_visible(False)
            panels[0].set_ylabel(f"Crop {'AB'[i]}", fontsize=11, weight="bold", labelpad=10)
            if i == 0:
                r, c = np.unravel_index(np.argmax(change), change.shape)
                for axis in panels[:2]:
                    axis.plot(c, r, "o", ms=10.5, mfc="none", mec="#ffd46c", mew=1.9)
                microns = d["signed_offsets"] * 7.91
                trace_before, trace_after = before[:, r, c], after[:, r, c]
    bar = fig.colorbar(delta, cax=fig.add_subplot(grid[:2, 3]), ticks=[-130, -65, 0, 65, 130])
    bar.outline.set_visible(False)
    bar.ax.set_title("CT levels", fontsize=8.5, pad=10)
    profile = fig.add_subplot(grid[2, :3], facecolor="#f5f7fa")
    profile.plot(microns, trace_before, color="#ae4523", lw=2, label="Unfiltered reference")
    profile.plot(microns, trace_after, color="#236b9a", lw=2, label="Ownership-filtered")
    profile.axvline(0, ymax=.88, color="#60778b", lw=1, ls="--", label="Traced surface")
    profile.set_title("Depth profile at the largest decrease in crop A", loc="left", fontsize=12, pad=8)
    profile.set_xlabel("Depth from the traced surface (µm)")
    profile.set_ylabel("CT intensity")
    profile.set_xlim(microns.min(), microns.max())
    profile.grid(axis="y", color="#dde4ec")
    profile.spines[["left", "right", "top"]].set_visible(False)
    profile.spines["bottom"].set_color("#a8b6c4")
    profile.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")
    fig.text(.095, .035, "Gaps in the filtered trace mark depths where no interpolation voxel was retained.",
             color="#41556a", size=9)
    fig.savefig(destination, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--output", type=Path, default=Path("CT-comparison.png"))
    args = parser.parse_args()
    plot(args.evidence, args.output)
