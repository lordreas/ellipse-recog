# Quintuple Ellipse Hash

The `ellipse5` matcher hashes five points by fitting an ellipse and describing its shape plus the spacing of the points along the ellipse.

## Ellipse fit

The implementation uses a conic pencil construction. Four points define two degenerate conics:

- `C1`: the product of the line through points `0,1` and the line through points `2,3`
- `C2`: the product of the line through points `0,2` and the line through points `1,3`

Every conic through the first four points is a linear combination `C(lambda) = C1 + lambda C2`. The fifth point determines the scale:

```text
lambda = -C1(p4) / C2(p4)
```

The resulting conic is converted into center, major axis, minor axis, and orientation. Degenerate conics, non-ellipses, duplicate points, and numerically unstable fits are rejected.

## Hash values

For a scale-aware index, the raw hash is:

```text
[focal_distance_m, log(major_axis / minor_axis), arc_fraction_0..4]
```

For a scale-invariant index, the raw hash is:

```text
[log(major_axis / minor_axis), arc_fraction_0..4]
```

The focal distance is still stored as a diagnostic column for scale-invariant indices, but it is not part of the raw hash or KD-tree vector.

## Arc fractions

The five tuple points are transformed into the fitted ellipse frame and sorted counterclockwise by ellipse parameter angle. The arc length between each consecutive point is divided by the full ellipse circumference.

The sequence is then rotated so segment `0` starts at the counterclockwise point closest to either major-axis extremum. In code, this is the sorted point with maximum absolute projection on the fitted ellipse major axis. If two points tie numerically, the lexicographically smallest rolled arc-fraction sequence is used as a deterministic tie breaker. Index metadata records this as:

```json
"hash_canonicalization": "major_axis_extremum"
```

Older ellipse indices without this metadata should be rebuilt before using the interactive app.

## Scale mode

| Mode | Flag | KD-tree vector | Transform models |
| --- | --- | --- | --- |
| Scale-aware | `--scale-aware` | `focal_distance_m / max_tuple_span_m`, `log_axis_ratio`, arc fractions | `se2` |
| Scale-invariant | `--scale-invariant` | `log_axis_ratio`, arc fractions | `se2`, `sim2` |

Use scale-aware mode when map and query use the same metric scale. Use scale-invariant mode when the query may only be known up to a uniform scale.

## Important parameters

| Parameter | Meaning |
| --- | --- |
| `--min-tuple-span-m` | Rejects tiny tuples whose geometry is unstable. |
| `--max-tuple-span-m` | Keeps tuples local and normalizes focal distance in scale-aware mode. |
| `--gamma` | Controls index density as mean point appearances in sampled tuples. |
| `--query-tuple-samples` | Controls how many query quintuples are tried during recognition. |
| `--index-neighbors` | Controls how many KD-tree neighbors become Procrustes/RANSAC candidates. |
| `--success-inlier-fraction` | Candidate ellipses above this consensus fraction are shown as successful in visualization. |
| `--max-candidate-hashes` | Limits how many successful/failed ellipses are drawn in the HTML viewer. The old `--max-candidate-ellipses` alias is still accepted. |
