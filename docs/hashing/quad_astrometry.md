# Astrometry Quad Hash

The `quad4` matcher implements the classic Astrometry.net idea: four points are normalized into a canonical coordinate system and stored in a KD tree.

## Construction

1. Choose the widest point pair as `A,B`.
2. Treat `A,B` as the diagonal of a unit square, so `A -> (0,0)` and `B -> (1,1)`.
3. Express the remaining two points as `C=(xC,yC)` and `D=(xD,yD)`.
4. Keep only the canonical labeling where `xC <= xD` and `xC + xD <= 1`.
5. Reject quads where `C` or `D` falls outside the circle with `A,B` as diameter.

The hash is:

```text
[xC, yC, xD, yD]
```

This hash is invariant to translation, rotation, and uniform scale.

## Recognition

Because the quad hash is scale-invariant, recognition can use either:

- `se2`: rotation and translation only
- `sim2`: uniform scale, rotation, and translation

`sim2` is useful when query coordinates are not in the same metric scale as the map.

## Visualization

When a `quad4` prediction JSON is passed to `visualize`, each candidate is shown as a four-point Astrometry polygon in the map, query, and prediction panels. The display order is:

```text
farthest1 -> central1 -> farthest2 -> central2 -> farthest1
```

The two farthest points are the canonical `A,B` pair used to define the quad coordinate frame. The two central points are the canonical `C,D` points from the hash. The viewer's `Hash focus` dropdown can highlight one polygon across all panels and gray out the rest.

## Important parameters

| Parameter | Meaning |
| --- | --- |
| `--hash-kind quad4` | Selects this matcher for indexing and recognition. |
| `--min-tuple-span-m` | Rejects tiny quads that are unstable under point noise. |
| `--max-tuple-span-m` | Keeps sampled quads local enough to appear inside query crops. |
| `--gamma` | Controls map index density as mean point appearances. |
| `--transform-model` | `se2` or `sim2`; both are valid for quads. |
| `--max-candidate-hashes` | Limits how many successful/failed polygons are drawn in the HTML viewer. |
