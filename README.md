# Sheet-aware projection of 3D ink predictions

A narrow render can miss ink when the traced sheet drifts above or below the centre plane. A wide render can bring in marks from a neighbouring turn. This tool estimates the local writing depth from the existing 3D ink predictions, using the mesh to downweight competing turns. It produces a flattened image and a map of the depth used to score each pixel.

On six assessment segments of **PHerc. Paris 4**, mean average precision rose from **0.734 to 0.827** against a five-plane maximum projection, with gains on all six segments. The tuned fixed-band comparison also scored **0.827**. In the 30 crops selected for overlap, adding mesh support to the same adaptive projection improved average precision from **0.699 to 0.753**, with gains on all six segments. All arms projected the same released 3D field and were scored against the same annotations.

![Segment results and paired examples](ink-comparison.png)

![A larger before-and-after image of Paris 4 w07](ink-strokes-w07.png)

## The measured result

The assessment uses **53 crops and 422,043 supervised pixels** on w02, w03, w05, w06, w07 and w09. The tuning crops were on w00 and w01. None of the 3D sample boxes in different assessment segments intersected, and none intersected a tuning box. The averages below give each assessment segment equal weight.

| Projection on the same 3D field | Average precision ↑ | False-positive rate at 80% recall ↓ |
| --- | ---: | ---: |
| Five-plane max (±9.6 µm) | 0.734 | 47.9% |
| Centred 25-plane max (±57.6 µm) | 0.825 | 23.1% |
| Tuned fixed band (25 planes, centre shifted −14.4 µm) | 0.827 | 22.1% |
| Wide max (±129.6 µm) | 0.790 | 28.5% |
| Wide max with hard ownership | 0.804 | 31.5% |
| Adaptive without mesh support | 0.799 | 25.2% |
| **Adaptive with mesh support** | **0.827** | **24.6%** |

Average precision measures how well each image ranks labelled ink above labelled background. The second column of metrics compares the proportion of labelled background called ink at the same 80% ink recovery, using interpolation for ties. It describes the score distributions rather than a deployed threshold. The adaptive method reduced false positives versus the five-plane and widest bands. The tuned fixed band retained an advantage on the false-positive metric across all crops. In the overlap crops, the false-positive rates were 33.2% for the tuned fixed band, 34.0% for adaptive without mesh support and 32.8% for adaptive with mesh support.

The model and scan are the public Paris 4 student v12A 4.8 µm predictions and the associated 2.400 µm scan `20260411134726`. The reference uses Vesuvius Challenge's September 18 ink and supervision masks at 9.6 µm. The comparison measures projection on this scroll. The released upstream detector may already have seen parts of it, the reference annotations include model refinements, and the assessment did not score letter-by-letter reading or discovery of new text. The larger w07 image is a separate illustration.

On a second official Paris 4 ink field, the older v3 78 keV map sampled at 4.8 µm, the same settings improved mean average precision from **0.718 to 0.800** against five planes, again on all six segments. The tuned fixed band scored **0.809**. Mesh support improved the overlap-stratum adaptive score from **0.678 to 0.756**, again on all six segments. Both studies use the same scan and the same assessment regions. [Second-field scores](evidence/ink/older/segment_scores.csv)

[All segment scores](evidence/ink/primary/segment_scores.csv) · [Frozen assessment plan](validation/evaluation_plan.md) · [Methods and limits](INK-METHOD.md) · [Data and model attribution](DATA-LICENSE.md)

## Run this on a crop

Use Python 3.11 and the dependencies in `requirements.txt`. The input is a TIFXYZ chart and a registered 8-bit ZYX ink array. The program writes a PNG, numeric ink scores as a float32 TIFF and a NumPy array, the chosen depth, and a mask for mapped pixels. It also writes a five-plane reference using the same rays.

```text
python -m pip install -r requirements.txt
python -m validation.verify_evidence
python -m validation.case_data --scroll PHercParis4 --names w07 --data validation-data
python project_ink.py --mesh validation-data/PHercParis4-w07/mesh --array https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/representations/predictions/ink-3d/20260411134726-ink3d-20260926084000-student-v12A-25000-c7766be9-L1.zarr/0 --volume-factor 2 --uv-level 2 --mesh-stride 4 --xywh 6576 5376 384 576 --out w07-demo
```

The example uses 9.6 µm crop coordinates and a 4.8 µm input array. `--volume-factor 2` maps the mesh from the source scan's 2.4 µm grid to that prediction grid. `--uv-level 2` expresses XY on the fourth-resolution chart. Use the actual scale factors for a different scan. For a same-resolution source and chart, both defaults (`--volume-factor 1 --uv-level 0`) apply. Choose a crop inside the chart. Output from the larger example is illustrative, and for reproducible scored tiles use the benchmark below.

## Replay the assessment

The offline verification recomputes every table entry from the bundled predictions and labels. The online replay fetches the published meshes, sparse annotations and the required chunks of the prediction field. The full base projection study uses about 0.8 GB of probability chunks plus the TIFXYZ meshes. It does not download the full volume.

```text
python -m validation.case_data --scroll PHercParis4 --data validation-data
python -m validation.bench_projection --which all --locked --data validation-data --out validation-output
python -m validation.audit_projection validation-output validation-report
```

To replay the second field, use `--older-field` for both commands and a separate output folder. `python -m validation.verify_evidence evidence/ink/older` checks the bundled secondary scores offline.

The earlier **CT rendering experiment** tested the interpolation mask directly on PHerc. 1667 w013, PHerc. 0139 w035, and PHerc. 0800. Its implementation, evidence and OME-Zarr exporter remain available in [the CT renderer documentation](CT-RENDERER.md). The Paris 4 study adds a downstream projection in place of using changed CT intensity as a measure of ink recovery. The work was developed with OpenAI Codex assistance.
