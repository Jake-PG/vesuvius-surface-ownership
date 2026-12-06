# Data attribution

The MIT licence applies to the original renderer, utilities and tests. The CT comparisons, numeric evidence arrays and the native TIFF fixture are derived from the sources below and are supplied under the applicable data terms. Vesuvius Challenge lists CC BY-NC 4.0 unless an asset specifies otherwise. The exact source URLs and hashes are recorded in the evidence manifest. [Vesuvius Challenge data terms](https://scrollprize.org/data#licenses) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Evidence manifest](evidence/manifest.json)

- PHerc.1667 scan 20231117161658 and w013 mesh 20240304141531. CT data obtained from **EduceLab-Scrolls**, EduceLab and the University of Kentucky, distributed by Vesuvius Challenge. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., and Seales, W. B. (2023), *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*. [Dataset paper](https://doi.org/10.48550/arXiv.2304.02084)
- PHerc.0139 scan 20250728140407 and w035 mesh 20260317000000, and PHerc.0800 scan 20250521135224 and mesh 20251028213516. **Vesuvius Challenge – CT Scans of Herculaneum Papyri**. [Vesuvius Challenge Data Browser](https://scrollprize.org/data)

The supplied evidence renders are cropped, resampled CT intensity arrays. The package records the upstream source identities, voxel sizes and reproduction settings.

## Paris 4 ink projection

The Paris 4 study uses the public 2.400 µm scan `20260411134726`, TIFXYZ meshes, September 18 supervision masks and ink labels, and the student v12A and v3 78 keV 3D ink predictions released by the Vesuvius Challenge. The derived comparison images and score evidence retain the source data's CC BY-NC 4.0 attribution. The original projection code is covered by the repository's MIT licence. See the exact object URLs and hashes in [primary sources](evidence/ink/primary/sources.json) and [older-field sources](evidence/ink/older/sources.json). Closely related resources are the [Curated Datasets](https://scrollprize.org/data_datasets#ink-labels-2026-07), [Paris 4 detector model card](https://huggingface.co/scrollprize/ink_paris4_3d_4.8um_gambiarra), and [2026 paper](https://arxiv.org/abs/2606.29085).
