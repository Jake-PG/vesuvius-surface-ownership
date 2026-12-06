# Surface ownership for scroll CT renders

Flattening a traced scroll surface makes it possible to sample CT intensity above and below the papyrus. Where the sheet winds close to itself, a depth stack can pick up the adjacent turn. A maximum-intensity projection can then display that turn's brighter signal on the target surface. This renderer checks each interpolation voxel against the traced mesh before blending it into the image.

![Before and after from two PHerc.1667 crops](CT-comparison.png)

## Evidence from three scrolls

The paired arms use the same mesh, ray positions, offsets, CT voxels and interpolation weights. Only voxel eligibility changes. A radius of 54 source voxels gives 109 layers. The renderer preserves the central plane in all four crops.

| Scroll and crop | Depth radius | CT samples | Partly filtered | Fully filtered | Projection pixels down ≥10 / up ≥10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc.1667 w013 A | 54 | 837,120 | 13,070 | 273,208 | 3,859 / 21 |
| PHerc.1667 w013 B | 54 | 837,120 | 24,397 | 467,023 | 1,504 / 3 |
| PHerc.0139 w035 control | 8 | 69,632 | 0 | 0 | 0 / 0 |
| PHerc.0800 geometry-selected control | 54 | 446,464 | 0 | 0 | 0 / 0 |

The largest drop in a projected pixel was **129.70 intensity levels** on the original 8-bit CT scale. All four crops retained a usable projected value at every pixel. The largest changes occurred in the wide-aperture stress test. At ±8 voxels, 124 pixels in crop A and 1 in crop B decreased by at least 10 levels. Renormalization can also raise the intensity when dropping a dark voxel. The results include increases, missing depth samples, and unchanged pixels.

The 109-layer unfiltered PHerc.1667 stacks had 53,655 depth peaks at the 10-level threshold. Of those centres, 20,209 had zero support under the ownership rule. Across the 872,561 five-sample windows that remained finite in both arms, the peak count went from 32,435 to 32,338. These quantities distinguish loss of depth support from changes within common support. A peak here is a depth sample greater than its previous sample and at least as high as its following sample, with both samples two steps away at least 10 levels lower. The manifest records the 10- and 20-level thresholds.

The two PHerc.1667 stress crops surround the overlap locations reported by koreanjys in Villa issue #1150. The renderer puts the proposed ownership idea into the CT interpolation step and emits a usable stack and support map. For PHerc.0800, the earliest timestamped public mesh on the reference volume was selected. The crop selector ranked 4,570 fully mapped centres using **mesh geometry alone**, before loading CT intensities. The selected crop was preserved element for element, as was the PHerc.0139 control. [Issue #1150 and original diagnostic](https://github.com/ScrollPrize/villa/issues/1150)

These measurements establish the effect of applying mesh ownership to the depth stack and its max projection. Impact on ink-model accuracy and human legibility remains unmeasured. If the mesh omits a turn or traces it incorrectly, the ownership rule can only use the geometry it receives. The measurements cover these bounded crops and the specified sampling geometry.

## Method

Each complete TIFXYZ quad becomes two triangles with a fixed diagonal. For each output pixel, locate its point \(p\) on that triangulation. Its local part of the surface consists of cells within a configurable UV neighbourhood of the source cell, with a radius of two cells by default. A depth sample uses up to eight trilinear CT voxels.

Let \(q\) be a contributing voxel centre, \(L\) the union of the local triangles, and \(F\) the union of the remaining triangles. Let \(D(q,S)=\min_{s\in S}\|q-s\|^2\) be the squared distance to a set of points, with infinity for an empty set. The rule retains \(q\) if \(D(q,L)+\tau<D(q,F)\), where \(\tau=10^{-10}\max(1,\|q-p\|^2)\). The distance to each closed triangle uses the face projection when it lies inside the triangle and the minimum over the edges otherwise.

Because \(p\) belongs to \(L\), \(\|q-p\|^2\) is an upper bound for \(D(q,L)\). A foreign triangle can change the decision only if its squared distance is at most this upper bound plus \(\tau\). Each tree node's box encloses all its triangles, so the distance to the box is a lower bound on all of their distances. The search prunes a node only when that bound exceeds the current threshold, with a small floating-point guard. It then checks the actual triangles in the local cells. When two local neighbourhoods are disjoint, the same voxel cannot satisfy the strict ownership inequality for both.

The output renormalizes the original weights among surviving CT voxel values. If every eligible voxel survives, the weighted sum is identical to the baseline. If none survives, the intensity is NaN and retained weight is zero. The retained weight allows downstream code to distinguish unsupported depth samples from physically dark voxels.

## Reproduce the submission

Tested with Python 3.11 on Windows. Run these commands from this directory.

    python -m pip install -r requirements.txt
    python -m unittest -v
    python reproduce.py

The replay downloads only the necessary chunks from the public HTTPS sources. It verifies SHA-256 hashes of the inputs and reference evidence, reproduces the geometry-only crop selection, rerenders all four cases, and compares the results with the supplied evidence. It independently checks 256 rays and 22,016 depth samples with an exhaustive box search and a separate Gram-matrix distance calculation. It checks 25 centre-plane pixels against an official VC3D bilinear TIFF fixture and verifies all 837,120 intensity and 837,120 support elements of an OME-Zarr round trip. The native TIFF control checks the coordinate convention. The paired renderer uses its own piecewise-planar surfaces and vertex normals.

On an AMD Ryzen 5 5500 under Windows, a warmed four-thread run processed the two 109-layer PHerc.1667 crops in **7.62 and 6.74 seconds**. The previous local implementation took 83.85 and 105.87 seconds on the same crops. The baseline, filtered intensity, support and witness arrays matched byte for byte. The timings include mesh loading and indexing and exclude output writes and network access.

[The evidence manifest](evidence/manifest.json) gives source versions, crop coordinates, apertures, and statistics. The four NPZ files contain the paired float32 stacks, relative interpolation support, witness triangle IDs, and raster metadata. [Data attribution and terms](DATA-LICENSE.md)

To regenerate the comparison figure, install Matplotlib and run python make_figure.py.

## Render a different crop or export the output

Pass the level array directory or URL ending in /0 for a conventional OME-Zarr volume, together with its matching TIFXYZ mesh. The mesh coordinates must be expressed in voxels of the chosen array. Zarr v2 scalar ZYX arrays may be raw or use a supported Numcodecs decoder. Native VCD3D shards and Zarr v3 require another reader. The TIFXYZ reader takes coordinate-plane-resolution TIFFs and an optional same-resolution mask. Crop coordinates are in flattened pixels from TIFXYZ node (0, 0).

    python owned_render.py --mesh replayed/w013.tifxyz --array https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0 --cache replayed/cache --xywh 3692 4060 96 80 --radius 54 --output example.npz
    python export_owned_zarr.py example.npz example-zarr --voxel-um 7.91

The export creates separate OME-Zarr v0.4 intensity and support groups plus a signed offset list. The Python entry point is render(surface, volume, x_values, y_values, offsets). A native VC3D port would hook into the trilinear tap stage called by vcr::grid::sample through sampleTile in vc_render_tifxyz.cpp. It would preserve the native ray geometry and apply the ownership test before reducers receive the samples. The present tool is a standalone CPU renderer. [VC3D renderer source](https://github.com/ScrollPrize/villa/blob/20d3626e9ef32ce2cb0be3f75a157c4375d815a9/volume-cartographer/apps/src/vc_render_tifxyz.cpp)
