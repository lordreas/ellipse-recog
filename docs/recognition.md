# Recognition Pipeline

Recognition has four stages: tuple sampling, KD-tree lookup, Procrustes alignment, and geometric consensus.

## Index sampling

`build-index` samples local tuples from the ground-truth map. The tuple size comes from `--hash-kind`:

- `ellipse5`: five-point ellipse tuples
- `quad4`: four-point Astrometry tuples

`--gamma` is the requested mean number of tuple appearances per map point. For `N` points and tuple size `k`, the target tuple count is approximately:

```text
ceil(gamma * N / k)
```

When `--ensure-coverage` is enabled, sampling prioritizes points that have not appeared in any tuple. For `ellipse5`, invalid conic fits are discarded, so the index builder samples in rounds until valid tuple appearances reach the requested budget or `--max-sampling-rounds` is reached. Metadata reports valid mean appearances and valid uncovered points.

## Span bounds

`--min-tuple-span-m` and `--max-tuple-span-m` are required for index and recognition commands. They should be chosen for the expected query radius.

- The minimum span removes numerically fragile, nearly coincident tuples.
- The maximum span keeps tuples local enough to appear together in a crop.
- For scale-aware ellipse hashes, `max_tuple_span_m` also normalizes focal distance before KD-tree search.

## KD-tree lookup

The index stores raw hashes and normalized hashes in Parquet. The KD tree is rebuilt from normalized hashes when an index is loaded.

Scale-aware ellipse normalized vector:

```text
[focal_distance_m / max_tuple_span_m, log_axis_ratio, arc_fraction_0..4]
```

Scale-invariant ellipse normalized vector:

```text
[log_axis_ratio, arc_fraction_0..4]
```

Quad normalized vector:

```text
[xC, yC, xD, yD]
```

## Procrustes transform

Each query tuple hash retrieves `--index-neighbors` candidate map tuples. The canonical tuple ordering gives point correspondences for Procrustes:

- `se2`: rotation and translation
- `sim2`: uniform scale, rotation, and translation

For `ellipse5`, `sim2` is allowed only with `--scale-invariant`, because a scale-aware ellipse index includes focal distance in meters.

## Consensus

After a candidate transform is estimated, all query points are transformed into the map frame. A point is an inlier if its nearest map point is within `--ransac-inlier-threshold-m`. The best result is the candidate with the highest inlier count, using KD hash distance as a tie breaker.

`--success-inlier-fraction` controls visualization labels. A candidate is marked successful when its inlier count is at least this fraction of the query size, with a floor at the tuple size. Successful candidate ellipses are drawn in green; failed candidate ellipses are drawn in red.

In a dense random point map, a wrong transform can still find nearest-neighbor coincidences. A moderate inlier fraction is not proof of a correct place unless the index is dense enough to produce a coherent cluster of true local tuple matches. For quintuple experiments, raise `--gamma`, `--query-tuple-samples`, and `--index-neighbors` when the visualization shows successful ellipses away from the ground-truth query area.

## Visualization output

Run `visualize` with `--predictions` to inspect a recognized query:

```bash
uv run ellipse-recog visualize \
  --dataset data/datasets/default \
  --queries data/queries/default \
  --predictions data/predictions/default.json \
  --out viewer.html
```

For `ellipse5` predictions, the viewer draws each selected candidate ellipse in all three panels:

- map panel: matched index ellipse in map coordinates
- query panel: query tuple ellipse in local query coordinates
- prediction panel: query ellipse transformed by that candidate pose

For `quad4` predictions, the viewer draws the Astrometry polygon through the ordered tuple as:

```text
farthest1 -> central1 -> farthest2 -> central2 -> farthest1
```

The best transformed query points are drawn as blue open circles in the prediction panel.

Prediction overlays include a `Hash focus` dropdown. `Show all hashes` restores the normal red/green overlay. Choosing one hash id highlights that candidate in all panels and dims the other candidate hashes to gray, which makes it easier to compare a single map/query/prediction correspondence without losing context.

## Interactive workbench

The `ellipse-recog app` command launches a local Dash app. It loads the dataset, both indices, the full map KD-tree, and a plotting sample once at startup. The browser only sends UI events; crop extraction, tuple hashing, KD lookup, Procrustes, and consensus all run through the Python recognition code.

The top-left plot selects the query center by map click. Radius and dropout sliders rebuild the crop immediately. The top-right plot shows all cropped points in a local centered and randomly rotated query frame: active points are black, dropped or manually removed points are red. Right-clicking a query point toggles whether it participates in recognition.

Pressing `Search` recognizes the active black points with both app rows:

- `ellipse5`: fitted ellipse quintuples
- `quad4`: Astrometry.net polygons

Each row shows candidate status, a candidate selector, query-side hash geometry, map-side hash geometry, blue transformed query points, and green open circles around consensus inliers. The map plot may be sampled for browser responsiveness; recognition always uses the full map and full indices.

## Timings

All CLI commands print hierarchical timings. Build and recognition timings include repeated hash-function calls, so the table shows how much time is spent in `compute_tuple_hash`, `ellipse5_hash`, or `quad4_hash`. Each row reports calls, mean, median, standard deviation, minimum, maximum, and total runtime.

## Evaluation reports

`evaluate` runs both supported descriptors over the same generated query set:

- `ellipse5`: quintuple ellipse descriptor
- `astrometry_quad4`: Astrometry.net-style quad descriptor

The evaluator writes `results.csv`, `summary.json`, `report.md`, compact prediction JSON files, the generated queries, and both indices under the chosen output directory.

Precision in the report is:

```text
correct predictions / predictions returned
```

Recall is:

```text
correct predictions / total queries
```

A prediction is correct only if its estimated local-query-to-map transform is close to the stored ground truth:

- translation error <= `--success-translation-error-m`
- rotation error <= `--success-rotation-error-deg`

The runtime section separates query generation, index build, context loading, total recognition time, and per-query recognition time. The CLI timing tree still contains deeper instrumentation down to `compute_tuple_hash`; the Markdown report is meant as the stable comparison artifact for repeated descriptor experiments.

The evaluator also prints a small progress bar over descriptor/query recognition runs. Use `--no-progress` when running unattended experiments where clean logs matter more than live feedback.
