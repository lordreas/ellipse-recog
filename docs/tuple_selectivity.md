# Tuple selectivity: bits of the triple descriptor, landmark attributes, key points (agent "selectivity", 2026-12-06/07)

Branch `tuple-selectivity` (from `nclt-diagnosis`). Question of the user: on large joint maps the chance candidates per
query grow with the map, and the time per query grows almost linearly with them. Which information in the landmarks
and in the tuple descriptor makes the chance candidates fall while the true candidates are still found? Development
data only: KITTI 07, 09, 13, 15, 16, 18; NCLT 2012-01-15 (map) and 2012-05-26 (queries); MulRan Riverside01 (map),
Riverside03 (queries); Oxford Spires tuning sequences (Christ Church 02, 03, Keble College 02, 03, 04, Observatory
Quarter 01). Test sequences, Spires validation sequences and locked sites appear only as distractor map content of the
joint maps of `data/work/demos/mapsize/` (built by the map-size study, not changed here). Every number labelled ORACLE
uses the ground truth of development queries to label pairs; the ground truth never reaches a method.

Code: `scripts/selectivity/` (study), `src/ellipse_recog/landmarks/wall_edges.py` (new front-end, off by default).
Data: `data/work/demos/selectivity/` of the main checkout.

## Summary

- **Bit budget (task 1).** The present triple descriptor resolves about 12 bits per probe on every map from 0.6 to
  100 km (b_probe 11.6-12.4; the cell entropy stays near 12 bits), so the chance candidates grow in proportion to the
  map: 16,891 per probe and 26.7 M per query at 100 km (above the 4 M cap). About one chance candidate per query triple
  needs 14.7 more bits at 100 km and 18.0 more at 1,000 km (estimate). Triples of three top-view corners hold 33% of
  the map triples but draw 61% of the chance candidates (15 times the candidates of a probe of three objects).
  Handedness is already in the descriptor (worth 1 bit).
- **Attributes (task 2, ORACLE, three development sets).** Only the 32-bit shape code of the occupancy around each
  landmark, compared at the candidate's heading, adds several bits: 2.5-3.1 bits on the mean (2-4.4 per set) at 93-96%
  of the true pairs, 4 bytes per map landmark. Landmark type 1.2 bits at 81%; corner band 0.5 bits at 99%; height
  1.4 bits at 88% (with the corners; the object height alone 0.1 bit); corner bisector, opening and convex side about
  1 bit each at 56-91%; object axis nothing; tighter residual or radius trade true pairs at the descriptor's own rate.
  Best combination at >= 90% in every set: code + fit residual, 2.7 bits. Smaller tuples with oriented corners: the
  corner arms are not repeatable enough (bisector right within 20 deg for 33-55% of the true corner pairs).
- **Key points (task 3).** The 3-D wall edge (two wall planes meeting, with both wall directions) is the most
  selective landmark measured: chance 0.01-0.3% at 0.3 m, error 0.16-0.31 m, but only 1-4 per scan. Wall edges + wall
  ends: 9-48 per scan with the ratio of the objects and 2-5 times the ratio of the top-view corners.
- **Built (task 4).** Option `attr_filter` of `ours_gpu` (off by default): landmark type and shape code tested on the
  lookup candidates in one CUDA kernel. On the k13 development bench at 100 km: type + code keeps 1 in 45 candidates,
  finds 170 of 400 against 162 for U (178 on the own map), at 128 ms against 303 ms per query. The lookup itself
  (107 ms) is now the cost. With the bounded lookup of `scale-lookup` (section 4.2), NCLT n0526 at 100 km: the true
  place is first (ORACLE) for 801 of 901 positives with type + code against 753 without (849 on the own map); found
  686 / 704 (code alone) against 676, no wrong place at 100 km; but on the own maps the frozen pairs give 1 wrong
  place with the test on, so a pair must be calibrated with the option on.
- **Recommendation.** (1) Keep the shape code and the type as the candidate test; move the type into the lookup key
  and the code test into the write pass of the in-place lookup, so that the chance pairs are not written. (2) Replace
  the top-view corners (the source of most chance candidates) by wall edges + wall ends, and test the tuples end to
  end. (3) Attributes of the present landmarks give about a factor 10-45, not the factor 26,000 that 100 km needs;
  the rest must come from fewer examined cells (the engine side, branch `scale-lookup`) and from more selective key
  points.

## 1. The bit budget of the present descriptor (task 1)

Script `scripts/selectivity/bits.py`; numbers in `bits/maps.json`. Descriptor of U (`ours_gpu_tri_comb`,
`core/triples.py`): h = [L, c_along, c_across, z_B - z_A, z_C - z_A] in metres, radius 0.8 m. The sign of c_across
is in the descriptor: the triple already carries its handedness.

Definitions:
- lookup cell: the 1.6 m cell (2 x radius) of the descriptor, the cell of the map-tuple stop list;
- H_cell: Shannon entropy of the share of map triples per occupied cell (bits); log2(N) is the most it can be;
- probe: one ordering of a query triple (the slack rule of `core/triples.variants`; 1.54-1.70 probes per query
  triple); candidates per probe = map triples within 0.8 m of the probe (the engine's test);
- b_probe = log2(N / mean candidates per probe): the bits that one probe resolves. Chance near one per probe needs
  log2(N) bits, so the missing bits = log2(mean candidates per probe).

Probes: query triples of development scans with the U front-end. Own maps: 60 scans of the map's own development
query sequence (KITTI 13: KITTI 07, 09, 15, 16, 18; NCLT 2012-05-26; MulRan Riverside03). These probes also find
their true map triples (at most a few per probe), which is negligible against the counts below. Spires tuning maps
and the joint maps: the KITTI development probes; KITTI is not in these maps, so every candidate there is chance. The
joint maps are the distractor parts of the map-size study (`ours_u_kitti00_all_x10/x30/x100`: map content only, car
values, no KITTI). Maps above 12 M triples are counted on a random 12 M subsample (counts scaled).

| Map | km | map triples N | log2 N | H_cell (bits) | b_probe (bits) | candidates per probe: mean / median / p90 | per query triple | per query | missing bits |
|---|---|---|---|---|---|---|---|---|---|
| KITTI 13, frames 0-899 | 0.6 | 0.63 M | 19.3 | 10.8 | 11.6 | 206 / 22 / 572 | 317 | 0.32 M | 7.7 |
| Spires tuning (6 sequences) | 2.6 | 0.72 M | 19.5 | 10.8 | 11.8 | 203 / 19 / 573 | 313 | 0.32 M | 7.7 |
| MulRan Riverside01 | 4.7 | 3.25 M | 21.6 | 11.7 | 12.3 | 630 / 84 / 1,645 | 987 | 0.97 M | 9.3 |
| MulRan Riverside03 | 5.6 | 4.51 M | 22.1 | 11.2 | 12.2 | 932 / 102 / 2,337 | 1,460 | 1.43 M | 9.9 |
| NCLT 2012-01-15 | 7.1 | 4.56 M | 22.1 | 11.6 | 11.6 | 1,484 / 242 / 4,088 | 2,523 | 2.54 M | 10.5 |
| joint 10 km | 10 | 7.53 M | 22.8 | 11.4 | 12.4 | 1,368 / 222 / 3,949 | 2,108 | 2.16 M | 10.4 |
| joint 30 km | 30 | 24.6 M | 24.6 | 12.0 | 12.4 | 4,528 / 692 / 12,759 | 6,979 | 7.15 M | 12.1 |
| joint 100 km | 100 | 84.2 M | 26.3 | 11.9 | 12.3 | 16,891 / 2,274 / 44,760 | 26,036 | 26.7 M | 14.0 |

(km of the joint maps: the nominal length of the study's steps; the keyframe count x 2 m gives 8.9 / 25.9 / 86.9 km.)

- **The present descriptor resolves about 12 bits per probe on every map** (b_probe 11.6-12.4 from 0.6 to 100 km),
  and H_cell stays near 12 bits from 10 to 100 km: the map triples fill the same part of the descriptor space more
  densely, and the chance candidates per probe grow in proportion to N (206 at 0.6 km, 16,891 at 100 km).
- At 100 km a query has 26.7 M chance candidates (1,024 query triples, the query cap, x 1.54 probes x 16,891); this
  is above the engine's cap of 4 M candidates, so the cap cuts the queries at 100 km.
- **Bits needed** for about one chance candidate per query triple: at 100 km log2(26,036) = 14.7 more bits; at
  1,000 km (estimate: N x 10, the density grows linearly as measured from 10 to 100 km) 18.0 more bits. Per probe:
  14.0 and 17.3 bits. In other words the descriptor would need about 26-30 bits in place of 12.
- **Handedness** is already used (signed c_across). Without the sign, a probe would also take the mirrored triples:
  measured on every map, the mirrored probe has as many candidates as the probe (16,889 against 16,891 at 100 km), so
  dropping the sign would double the chance candidates. It is worth 1 bit and it is in.
- The resolution per dimension (entropy of the 1.6 m cells of one number at 100 km): L 3.5, c_along 2.3, c_across
  3.0, z_B - z_A 2.4, z_C - z_A 2.2 bits; the sum (13.4) is above the joint 11.9 bits, so the numbers are partly
  dependent. The two height differences carry about 2.3 bits each.

By landmark type (corners per triple: 0 = three objects ... 3 = three top-view corners), 100 km joint map:

| Corners per triple | share of map triples | H_cell of these map triples (bits) | candidates per probe of this kind | share of all candidates that are map triples of this kind |
|---|---|---|---|---|
| 0 (objects only) | 24% | 14.6 | 2,489 | 6% |
| 1 | 17% | 12.5 | 8,366 | 10% |
| 2 | 26% | 10.9 | 16,796 | 23% |
| 3 (corners only) | 33% | 9.3 | 38,292 | 61% |

- **The top-view corners make the descriptor dense.** Triples of three corners hold 33% of the map triples and
  draw 61% of all chance candidates; a probe of three corners gets 15 times the candidates of a probe of three
  objects (38,292 against 2,489). Corner triples use 9.3 bits of the cell entropy, object triples 14.6 bits. The
  corners lie on a few straight walls with repeated spacings and at two fixed heights (band middles 1.25 m and 3.5 m
  above the ground), so their triples repeat. The same holds on every map (NCLT: 2,877 against 480; MulRan
  Riverside03: 2,394 against 267; Spires tuning: 466 against 28).

## 2. Attributes at tuple level: true pairs kept against chance candidates (task 2, ORACLE)

Scripts `scripts/selectivity/pairs.py` (candidates and labels), `attrs.py` (landmark attributes), `analysis.py`
(tables). Development sets (150 queries each, evenly spaced; every query has a map keyframe within 5 m):

| Set | Map (U map, 2 m keyframes) | Queries |
|---|---|---|
| KITTI 13 | frames 0-899 (303 keyframes, 16,722 landmarks, 0.63 M triples) | frames 1000-3280 with a map keyframe within 5 m |
| NCLT | 2012-01-15 (3,549 keyframes, 119,396 landmarks, 4.56 M triples) | 2012-05-26 |
| MulRan | Riverside01 (2,338 keyframes, 96,225 landmarks, 3.25 M triples) | Riverside03 |

Candidates: every probe of every query against the map triples within 0.8 m (the engine's lookup). ORACLE label: a
candidate is true when each of its three ordered query landmarks, moved with the true pose, lies within 1.0 m of its
map landmark; every other candidate is chance. True candidates are taken for every probe; chance candidates on 400
random probes per query (weighted to all probes; at most 40,000 rows per query, weighted).

Landmark attributes (`attrs.py`), from the points of the scan around each landmark; the same rule on both sides.
Map landmarks: the observations of every map keyframe again (the extractor run again on the scan; the counts per
keyframe equal the stored landmark map in all three sets), merged by the stored observation owners (median, circular
mean, bitwise majority); directions turned into the map frame with the keyframe yaw.

- type: object (tag 0) or top-view corner (tag 1);
- corner band (low 0.5-2 m / high 2-5 m) and `top` (highest point within 0.6 m, above the local ground);
- corner arms: the two strongest directions of the occupied 0.15 m pixels of the corner's band at 0.3-1.2 m
  (10 deg histogram); bisector beta, opening omega, convex (the sensor outside the opening);
- object axis: major horizontal direction of the points above 0.3 m within 1 m, elongation sqrt(l1 / l2);
- shape code: 32 bits = 2 height layers (0.3-2 m, 2-6 m) x 2 rings (0.4-1.5 m, 1.5-3 m) x 8 sectors; a bit is set
  when 2 or more distinct 0.15 m pixels fall in its cell. Map codes are in the map frame. Query codes at 36
  rotations; a candidate reads the rotation of its heading (10 deg steps).

Tests at tuple level (all three landmark pairs of a candidate must pass; a pair without the attribute passes):
heading-free tests (type, band, top, opening, convex) and heading tests (bisector, axis, shape code: the heading of
the candidate's 4-DoF fit). The fit residual per landmark and the descriptor radius are tests without new data.

### 2.1 Candidates and labels

| Set | Queries | Probes per query (median) | True candidates per query (median, ORACLE) | Chance candidates per query (median) |
|---|---|---|---|---|
| KITTI 13 | 150 | 1,527 | 167 | 143,096 |
| NCLT | 150 | 1,705 | 25 | 1,646,009 |
| MulRan Riverside03 | 150 | 1,600 | 79 | 415,282 |

MulRan was first run as Riverside01 (map) -> Riverside03 (queries): the stored ground truth of the two sessions does
not align (docs/unified_method.md: 113 queries within 5 m), so the labels failed (median 0 true candidates). The
table uses Riverside03 alone (map: the 2 m keyframes of frames older than 90 s before frame 5000, 1,157 keyframes;
queries: frames 5000 and later, one per metre, with a map keyframe within 5 m).

### 2.2 The attribute table (ORACLE; true kept / candidate factor per set; mean = mean of the kept shares and the
harmonic mean of the factors)

Bits = log2(factor of the mean). The factor of KITTI 13 is the smallest in most rows: its map is 0.6 km, so many of
its chance candidates are at the same place with one wrong landmark (code Hamming of the chance candidates: median 10
on KITTI 13, 15 on NCLT and MulRan).

| Attribute (test on all three landmark pairs) | KITTI 13 | NCLT | MulRan | mean: true kept / factor / bits | cost per map landmark |
|---|---|---|---|---|---|
| handedness (sign of c_across) | already in the descriptor | | | factor 2.0 (task 1) / 1 bit | 0 |
| landmark type (object / corner) | 91.4% / 2.93 | 72.9% / 1.70 | 79.9% / 2.85 | 81.4% / 2.34 / 1.2 | 1 bit (tag in the map) |
| corner band (low / high) | 99.4% / 1.19 | 98.8% / 1.58 | 99.6% / 1.44 | 99.3% / 1.38 / 0.5 | 1 bit |
| object top above ground, +-1.0 m (objects only; the November key) | 86.5% / 1.09 | 98.0% / 1.05 | 82.2% / 1.18 | 88.9% / 1.10 / 0.1 | 1 byte |
| top above ground of every landmark, +-1.5 m | 92.2% / 1.45 | 86.2% / 4.68 | 86.2% / 4.24 | 88.2% / 2.63 / 1.4 | 1 byte |
| top of every landmark, +-1.0 m | 82.3% / 2.38 | 75.7% / 9.49 | 73.7% / 7.60 | 77.2% / 4.56 / 2.2 | 1 byte |
| corner bisector at the candidate heading, +-30 deg | 87.7% / 2.10 | 56.4% / 4.15 | 76.9% / 2.15 | 73.7% / 2.54 / 1.3 | 1 byte |
| corner opening angle, +-20 deg | 87.8% / 1.92 | 58.3% / 3.46 | 78.4% / 1.98 | 74.8% / 2.28 / 1.2 | 4 bits |
| convex / concave corner | 91.0% / 1.62 | 67.1% / 2.37 | 83.2% / 1.66 | 80.4% / 1.83 / 0.9 | 1 bit |
| object axis at the heading, +-30 deg (elongation >= 2) | 93.3% / 1.05 | 97.5% / 1.01 | 98.0% / 1.02 | 96.2% / 1.03 / 0.04 | 1 byte |
| fit residual per landmark: corners <= 0.4 m, objects <= 0.5 m | 97.3% / 1.44 | 92.5% / 1.51 | 96.3% / 1.44 | 95.3% / 1.46 / 0.55 | 0 |
| fit residual: corners <= 0.3 m, objects <= 0.5 m | 90.5% / 2.63 | 69.6% / 3.36 | 85.0% / 2.60 | 81.7% / 2.82 / 1.5 | 0 |
| descriptor radius 0.7 m (in place of 0.8 m) | 89.3% / 1.74 | 86.3% / 1.70 | 88.8% / 1.73 | 88.1% / 1.72 / 0.8 | 0 |
| descriptor radius 0.6 m | 76.4% / 3.32 | 69.1% / 3.19 | 73.9% / 3.28 | 73.1% / 3.26 / 1.7 | 0 |
| shape code (32 bits), one bank, summed Hamming <= 18 | 92.6% / 10.3 | 72.4% / 48.1 | 74.2% / 25.9 | 79.8% / 19.2 / 4.3 | 4 bytes |
| shape code, best of 3 banks, summed Hamming <= 15 | 90.7% / 13.0 | 70.2% / 60.9 | 70.2% / 28.4 | 77.0% / 23.3 / 4.5 | 4 bytes |
| shape code, best of 3 banks, <= 21 | 98.3% / 4.13 | 89.1% / 21.5 | 90.7% / 15.1 | 92.7% / 8.45 / 3.1 | 4 bytes |
| shape code, best of 3 banks, <= 24 | 99.3% / 2.81 | 93.2% / 13.6 | 95.5% / 10.8 | 96.0% / 5.74 / 2.5 | 4 bytes |

Full table (every tolerance): `pairs/table_min.md`. The heading of the candidate's 4-DoF fit and the heading of the
descriptor frame (A -> B) give the same results for the code (rows `code_sum` and `code_ab`, equal within 0.1 point).

**Best combination with at least 90% of the true pairs in every set** (beam search over one setting per attribute):
shape code (best of 3 banks, <= 24) + fit residual (corners <= 0.45 m, objects <= 0.6 m): true kept 98.5% / 90.8% /
94.1%, factor 3.28 / 16.2 / 12.4 (2.7 bits on the harmonic mean; 1.7 / 4.0 / 3.6 bits per set). Adding a third or
fourth attribute (band, axis) does not raise the factor under this rule. With the rule on the mean kept share (90%):
code <= 21 + residual + band: 97.1% / 86.0% / 89.1% kept, factor 5.1 / 29.1 / 18.0 (3.4 bits; 2.3 / 4.9 / 4.2 per set).

Repeatability of the attributes on the true candidates (landmark pairs; medians): code Hamming 3 / 5 / 4 (p90 7 /
10 / 9) against 10 / 15 / 15 for chance; |d top| of objects 0.21 / 0.12 / 0.20 m against 0.63 / 1.22 / 1.29 m;
corner arms found in 56-62% of the query corners and 81-88% of the map corners; |d bisector| median 7 / 21 / 20 deg
but p90 119-140 deg (the arms are often taken from other walls); convex agrees in 72-81%; type agrees in 73-91%
(objects and corners lie within 1 m of each other at walls, poles and trunks).

Reading:
- **The shape code is the only attribute that adds several bits**: 2.5-3.1 bits on the mean (2-4.4 bits per set) at
  93-96% of the true pairs, 4 bytes per map landmark. It is the LiDAR form of the satellite branch's corner code
  (docs/scale_plan.md 10.43, 10.52: 85% of the true pairs at 1/64 of the chance pairs, tested at the candidate's
  heading).
- Height carries only when the corners are included (top of every landmark: 1.4 bits at 88%); the object height alone
  (the November key) adds 0.1 bits here, since the descriptor already holds the height differences.
- The oriented-corner attributes (bisector, opening, convex) carry about 1 bit each but keep only 56-91% of the true
  pairs: the arms of a top-view corner are not repeatable enough.
- The landmark type keeps only 81% (73% on NCLT) for 1.2 bits; a tighter fit residual or radius trades true pairs for
  chance at about the rate of the descriptor itself (no free bits).
- Object axis: no information (factor 1.03).
- All combined stay far below the 14.7 bits needed at 100 km (task 1): attributes of the present landmarks can remove
  about a factor 10 of the chance candidates, not a factor 26,000.

### 2.3 Smaller tuples with oriented corners (ORACLE)

`analysis.py small`. Single oriented corner: a query corner with arms against the map corners with arms; true pair =
the map corner within 0.5 m at the true pose; chance = 20 random map corners per query corner. A single corner gives
a pose from its position and bisector, so its true pair is useful only when the bisector agrees (within 20 deg here).

| Set | true pairs with the bisector within 20 deg (no test) | test: opening +-20 deg, convex, band, own-frame code <= 6 bits: true kept (with bisector within 20 deg) | random pass |
|---|---|---|---|
| KITTI 13 | 55% | 36% (29%) | 1.4% |
| NCLT | 33% | 18% (11%) | 0.66% |
| MulRan Riverside03 | 45% | 29% (21%) | 0.91% |

Estimate at 100 km (not measured end to end): the joint map holds 1.44 M corners (about 1.27 M with arms), so a
query corner draws 8,400-17,800 chance candidates; with 125-192 corners per scan, 1.0-2.7 M chance pose hypotheses
per query against 26.7 M for the triples. True hypotheses per query: 43 / 8 / 23 (KITTI / NCLT / MulRan) against 167
/ 25 / 79 true triple candidates. The ratio of true to chance hypotheses is 2.5-8 times that of the triples, and the
chance count 10 times lower, but the true count is 3-4 times lower and rests on the bisector, which is right within
20 deg for only 33-55% of the true corner pairs.

Pair of oriented corners (each corner with its 16 nearest corners at 4-20 m; descriptor = distance, height difference,
both bisectors against the pair line, both openings; box 0.5 m, 25 deg, 20 deg; convex and band equal): only 4-14% of
the true corner pairs keep both bisectors and openings within the box. Not usable with the present arms.

## 3. Better key points: wall edges in 3-D against top-view corners and objects (task 3)

New front-end `src/ellipse_recog/landmarks/wall_edges.py` (extractor kind `wall_edges`, off by default, no method
uses it). It is the 3-D form of the structure that the top-view corners find in an image: the vertical edge where
two wall planes meet, with its two wall directions. All steps on the GPU (PyTorch):

1. height above the local ground (lowest point of the 3 x 3 cells of 2 m, the rule of the top-view corners);
   points 0.3-6 m above it, range 1-40 m;
2. voxels of 0.15 m; normal of each voxel from the covariance of the voxel centres in its 5 x 5 x 5 block; wall
   voxels are flat (smallest eigenvalue < 0.15 x the middle one) with a normal within 0.3 (z component) of
   horizontal; the normal is turned toward the sensor;
3. top view at 0.15 m: a wall pixel holds wall voxels over at least 0.6 m of height;
4. wall segments: connected wall pixels (8 neighbours) whose normals differ by less than 20 deg (label propagation
   with pointer jumping on the GPU), a line fit per segment; length >= 1 m, width <= 0.25 m;
5. an edge: two segments at 35-145 deg whose lines meet within 0.6 m of an end of each; position = the meeting point,
   z = ground + 1.25 m; attributes: the two wall directions, the opening angle, convex / concave (from the wall
   normals), score = the shorter wall; radius suppression 0.5 m.

No pyramid or scale space (dropped by the user). Bench `scripts/selectivity/kp_bench.py`: the measures of
docs/spires_tls_bench.md section 2 with a mobile map. Map = the 2 m keyframes of the map sequence within 60 m of a
query, each detector's landmarks moved with the true poses and merged (0.6 m, at least 2 keyframes). Found(r) =
share of query landmarks with a map landmark of the same detector within r (3-D) at the true pose; chance(r) = the
same at 20 wrong poses per query (turned about the vertical, shifted 3-20 m); ratio = found / chance; error = median
distance of the landmarks matched within 1 m. Single scans; 150 queries per set (one per 2 m with a map keyframe
within 5 m). Objects and top-view corners: the U front-end (car values; NCLT: the U NCLT object values). Time: wall
clock per scan on the GPU (objects and corners: `FrontendCuda`, whose corner peaks run on the processor as in U;
wall edges: all steps on the GPU) and the GPU time of the CUDA events.

Variants: `walledges` = the edges only; `wallends` = the edges plus both ends of every wall segment that is not within
0.5 m of an edge (a wall end is the vertical edge of a wall that ends, the building corner seen from one side, or
the edge of an occlusion). Wall-edge values after a short look at six scans per set (development): end tolerance
1.5 m, normals within 25 deg, segments of 0.8 m or more (the first values, 0.6 m / 20 deg / 1 m, gave 1-2 edges per
scan on KITTI).

| Set | Detector | landmarks per scan (median / mean) | 0.3 m: found % / chance % / ratio | 0.5 m | 1.0 m | error (m) | time per scan (ms, shared GPU) |
|---|---|---|---|---|---|---|---|
| KITTI 13 | objects | 110 / 116 | 51.4 / 0.3 / 189 | 72.4 / 1.2 / 62 | 85.6 / 6.6 / 12.9 | 0.26 | 30 |
| | top-view corners | 268 / 276 | 53.6 / 1.3 / 42 | 75.6 / 5.2 / 14.5 | 89.6 / 20.9 / 4.3 | 0.25 | 33 |
| | wall edges | 2 / 2.4 | 53.8 / 0.01 / 3,860 | 65.5 / 0.1 / 671 | 71.3 / 0.6 / 114 | 0.16 | 131 |
| | wall edges + ends | 48 / 46 | 45.7 / 0.4 / 126 | 70.7 / 1.5 / 48 | 85.3 / 7.2 / 11.8 | 0.29 | 131 |
| NCLT 2012-05-26 | objects | 46 / 46 | 12.1 / 0.3 / 41 | 28.9 / 1.2 / 24 | 58.1 / 6.3 / 9.2 | 0.50 | 19 |
| | top-view corners | 158 / 167 | 21.0 / 2.1 / 9.9 | 54.3 / 7.7 / 7.1 | 86.0 / 21.8 / 3.9 | 0.43 | 23 |
| | wall edges | 0 / 1.1 | 36.9 / 0.1 / 393 | 61.9 / 0.6 / 99 | 77.5 / 2.2 / 34 | 0.31 | 94 |
| | wall edges + ends | 0 / 9.1 | 23.7 / 0.7 / 35 | 52.8 / 2.5 / 21 | 79.1 / 9.7 / 8.2 | 0.40 | 94 |
| Spires Keble 03 -> 02 | objects | 22 / 22 | 29.7 / 0.1 / 210 | 45.2 / 0.6 / 78 | 63.8 / 3.3 / 19.0 | 0.32 | 20 |
| | top-view corners | 60 / 59 | 55.9 / 1.1 / 51 | 74.6 / 3.5 / 21 | 90.5 / 12.5 / 7.3 | 0.23 | 22 |
| | wall edges | 2 / 2.7 | 60.8 / 0.2 / 319 | 71.9 / 0.6 / 123 | 80.1 / 2.4 / 33 | 0.20 | 132 |
| | wall edges + ends | 19 / 19.5 | 53.9 / 0.7 / 72 | 74.9 / 2.5 / 30 | 89.9 / 8.3 / 10.8 | 0.25 | 132 |
| Spires Christ Church 03 -> 02 | objects | 32 / 32 | 34.6 / 1.1 / 31 | 56.6 / 4.3 / 13.3 | 79.3 / 16.8 / 4.7 | 0.34 | 23 |
| | top-view corners | 89 / 89 | 54.5 / 4.1 / 13.3 | 80.1 / 11.5 / 6.9 | 96.4 / 28.2 / 3.4 | 0.27 | 25 |
| | wall edges | 3 / 3.9 | 63.0 / 0.3 / 236 | 78.5 / 1.0 / 79 | 86.2 / 3.8 / 23 | 0.17 | 136 |
| | wall edges + ends | 18 / 22 | 51.8 / 1.0 / 50 | 74.8 / 3.5 / 22 | 91.1 / 12.3 / 7.4 | 0.27 | 136 |

Times: wall clock per scan with other agents on the same GPU (about 90% busy with their jobs); a run under the
exclusive lock waited behind other agents' long jobs and is not in this table (the bench queue of the other agents held the GPU for more than 30 minutes). The U front-end times
of the test runs on an idle GPU are 4-5 ms (KITTI) and 31 ms (NCLT, objects on the processor), docs/unified_method.md.

Reading:
- **The wall edge is the most selective landmark measured so far**: at 0.3 m its chance is 0.01-0.3% (ratio 236-3,860)
  and its error 0.16-0.31 m (corners 0.23-0.43 m, objects 0.26-0.50 m). It is the 3-D form of the structure the
  top-view corner stands for, with two wall directions, an opening angle and a convex / concave side that are
  measured, not guessed from an image.
- **But it is rare**: 1-4 per scan. Two walls that meet with both sides in view are few in a single scan of a street
  or a campus (most facades are seen along one side, or the corner is hidden). A triple of wall edges is almost never
  in one scan, so the wall edge cannot carry the tuples alone.
- Wall edges plus wall ends give 9-48 landmarks per scan with the ratio of the objects (KITTI 126 / 48 / 11.8 at 0.3 /
  0.5 / 1 m against objects 189 / 62 / 12.9) and 2-5 times the ratio of the top-view corners at every radius on every
  set. On NCLT (32 rings) the wall pixels are too sparse (9 per scan).
- The top-view corners are many and are found again (54-90%) but have the lowest ratio of the three detectors
  (4-14 at 0.5 m): this matches task 1, where corner triples draw 61% of the chance candidates.
- Recommendation for key points: replace the top-view corners by wall edges + wall ends (or keep the corners and give
  the wall edges a tag), and measure the tuples end to end; the GPU implementation is a first version (PyTorch with
  Python loops for the normals and the label propagation, about 100-130 ms on a shared GPU; a CUDA version of the
  same steps is estimated at a few ms, not measured).

## 4. Built into the engine: the option `attr_filter` (task 4)

What is built (all off by default; with the option off the code paths are those of before):

- `src/ellipse_recog/landmarks/shape_code.py`: the 32-bit shape code of section 2 (processor reference `codes_numpy`,
  GPU version `codes_torch`; equal on a synthetic scene in 99.5% or more of the codes, test `tests/test_attr_filter.py`).
- `src/ellipse_recog/gpu/attr_filter.py`: one CUDA kernel on the candidates of the in-place lookup: for each
  candidate (query triple ordering, map triple) it reads the three landmark pairs and tests (a) `type`: the same type
  in each pair, (b) `code_sum` = K: the summed Hamming distance of the codes at the bank of the descriptor-frame
  heading (A -> B in the map minus A -> B in the query), best of the bank and its two neighbours (`spread` 1), at most
  K. The twin masks of the kept candidates keep only the orderings that pass. Kept candidates stay in the lookup's
  order (stable compaction), then the engine's cap (4 M) applies to the kept ones.
- `TripleBackend.set_attr` / `query_attr` (`gpu/backend_tri.py`, compact pipeline): with the option on, the lookup
  returns all pairs (no cap), the kernel keeps the candidates, then the cap. Result key `candidates_kept`.
- `ours_gpu` option `attr_filter = {type, code_sum, banks, spread, map_codes}`: the map codes (uint32 per map landmark,
  a file next to the map) and the map tags (`LandmarkMap.tag`) go to the GPU at the map load; the query codes are
  computed on the GPU from the query cloud (`codes_torch`, 36 banks) before the back-end (time key `attr_codes_s`).
- Map side: `scripts/selectivity/map_attrs.py` reads the scans of every map keyframe again (the map builder holds them),
  computes the codes in the map frame and merges them by the stored observation owners (bitwise majority). 4 bytes per
  map landmark: 9.6 MB for the 2.4 M landmarks of the 100 km joint map.
- Tests (the whole suite passes, 3 skipped): `tests/test_attr_filter.py` (GPU code against the processor code; the kernel against a direct evaluation
  of the type and code test; a filter that keeps every candidate gives the result of the run without it; the wall
  edge of a synthetic L-shaped wall).
- Change to the tuple hash: none. The descriptor, the lookup radius and the map triples are unchanged; the filter acts
  on the lookup's candidates.

Bench: `scripts/scale_lookup/bench.py` of the branch `scale-lookup` (merged into this branch, commit cc64f73; no second
bench script): query set k13 (KITTI 13 in the stage-1 form: map frames 0-1416, queries over frames 1617-3280,
development), own map, 10, 30 and 100 km of distractor parts of the map-size study (no KITTI part). New variant keys
of that script: `code=K` and `type`; options `--runs` (folder of the runs) and `--codes` (map codes). Method U with the
frozen KITTI pair (41.75, 25) applied in its evaluation.

### 4.1 Results (k13, 400 of the 1,000 queries evenly spaced, 155 of them within 5 m of the map; exclusive GPU lock)

**Map codes of distractor parts without the placement yaw: chance side optimistic at 10-100 km and x100 for the rows with the code test; own-map rows stand; corrected rows in section 4.8.**

Found / near / wrong on all 400 queries with the frozen pair; no variant gives a wrong place, a near answer or an
answer in a distractor part, except one wrong answer of `type` on the own map. Candidates = pairs of the lookup
(median); kept = after the test (median). Time = whole call, median (p90), ms; query codes = the GPU shape codes of the
query (part of the whole call).

| Step | Variant | found / near / wrong | candidates | kept | factor | ms median (p90) | query codes ms | lookup ms |
|---|---|---|---|---|---|---|---|---|
| own (1.1 M map triples) | U | 178 / 0 / 0 | 185,572 | - | - | 9.9 (22.5) | - | 2.5 |
| | code <= 21 | 180 / 0 / 0 | 185,572 | 45,418 | 4.1 | 19.1 (31.3) | 10.7 | 2.5 |
| | type | 176 / 0 / 1 | 185,572 | 53,144 | 3.5 | 5.8 (14.5) | - | 2.5 |
| | type + code <= 21 | 178 / 0 / 0 | 185,572 | 14,221 | 13.0 | 16.7 (21.6) | 10.6 | 2.5 |
| 10 km (8.6 M) | U | 173 / 0 / 0 | 814,021 | - | - | 40.8 (94.4) | - | 11.8 |
| | code <= 21 | 178 / 0 / 0 | 814,021 | 91,113 | 8.9 | 39.1 (89.6) | 10.7 | 11.9 |
| | type | 171 / 0 / 0 | 814,021 | 216,634 | 3.8 | 16.3 (74.2) | - | 11.7 |
| | type + code <= 21 | 177 / 0 / 0 | 814,021 | 25,291 | 32 | 26.6 (51.4) | 10.7 | 11.9 |
| 30 km (25.7 M) | U | 171 / 0 / 0 | 2,166,526 | - | - | 109.6 (215.1) | - | 34.1 |
| | code <= 21 | 175 / 0 / 0 | 2,166,526 | 192,342 | 11.3 | 88.0 (217.9) | 10.8 | 34.1 |
| | type | 170 / 0 / 0 | 2,166,526 | 622,728 | 3.5 | 44.5 (213.1) | - | 33.6 |
| | type + code <= 21 | 174 / 0 / 0 | 2,166,526 | 57,765 | 37 | 48.1 (134.8) | 10.7 | 33.4 |
| 100 km (≈84 M) | U | 162 / 0 / 0 | 6,807,428 (cap 4 M) | - | - | 303.5 (510.5) | - | 94.9 |
| | code <= 21 | 173 / 0 / 0 | 6,807,428 | 494,586 | 13.8 | 292.9 (751.5) | 10.9 | 110.1 |
| | code <= 24 | 171 / 0 / 0 | 6,807,428 | 790,075 | 8.6 | 315.2 (762.2) | 10.8 | 109.4 |
| | type | 169 / 0 / 0 | 6,807,428 | 1,989,334 | 3.4 | 170.8 (633.9) | - | 110.3 |
| | type + code <= 21 | 170 / 0 / 0 | 6,807,428 | 151,078 | 45 | 128.0 (484.9) | 10.8 | 106.7 |

Positives found by pose (map entry within 5 m): 154-156 of 155 in every row. Runs: `data/work/demos/selectivity/
sl_runs/k13/` (rows with the kept counts: tag `_k`; the first pass without the tag stored the same answers without
the kept counts). Stage times: `scripts/selectivity/sl_times.py`.

Reading:
- **At 100 km, the shape code recovers the answers that the cap costs**: U falls from 178 found on the own map to
  162 at 100 km (its 6.8 M candidates are cut at 4 M); with the code test 173 (code <= 21), with type + code 170.
- **Type + code is 2.4 times faster at 100 km** (128 ms against 303 ms median) and 2.3 times at 30 km (48 against
  110 ms), with 8 and 3 more found. The kept candidates fall 45 times at 100 km (151,078 against 6.8 M), close to the
  ORACLE factors of section 2 (code alone 13.8 measured against 4-22 in section 2; type 3.4 against 2.3).
- After the test, the lookup itself is the cost: about 107 ms of the 128 ms at 100 km (U: 95 ms, capped at 4 M). It examines and writes every
  pair within the radius (no cap with the option on), and the test acts after it. The code alone (kept 0.49 M) is no
  faster than U at 100 km; its p90 is higher (752 against 511 ms), because the lookup writes all pairs instead of the
  first 4 M.
- On the own map the query codes cost 10.7 ms (PyTorch, not tuned), more than the U back-end (10 ms); type alone
  costs nothing there and halves the time, but loses 2 found and gives one wrong answer.
- What remains to reach 1,000 km: the lookup must not examine the chance pairs. The type test can go into the lookup
  key (one sub-table per type triple, 4 composition classes x orderings; no probe multiplication, as the type of a
  query landmark is known exactly), and the code test into the write pass of the in-place lookup (a failing pair is
  never written; the examined pairs stay). Neither is built.

### 4.2 The bounded lookup with and without the test (request of the lead, 2026-12-07; all queries; exclusive GPU lock)

**Map codes of distractor parts without the placement yaw: chance side optimistic at 10-100 km and x100 for the rows with the code test; own-map rows stand; corrected rows in section 4.8.**

Bounded reference of `scale-lookup` (merged at 132609f): `member=65536+ccap=4096` on the 1.0 m grid
(`--hash-radius 0.5`, run tag `_g05`). With the filter on, the lookup has no candidate cap; the cell cap bounds it
(checked: the run passes `ccap` and the test radius to the lookup in both paths; the member room is set per variant).
Frozen pairs: NCLT (27.75, 2) for n0526, KITTI (41.75, 25) for k13. ORACLE = the first stored group lies within 5 m of
the truth (the definition of `scale_lookup/analyze.py true_rank`), counted among the positives (map entry within 5 m).

| Query set | Step | Variant | found / near / wrong / distractor | ORACLE true place first | candidates (median) | kept (median) | ms median (p90) | query codes ms |
|---|---|---|---|---|---|---|---|---|
| n0526 (1,000) | 100 km | bounded reference | 676 / 0 / 0 / 0 | 753 of 901 | 874,546 | - | 17.0 (21.3) | - |
| | | + type + code <= 21 | 686 / 1 / 0 / 0 | 801 of 901 | 874,546 | 8,730 | 17.7 (22.7) | 4.0 |
| | | + code <= 24 | 704 / 1 / 0 / 0 | 796 of 901 | 874,546 | 40,500 | 18.2 (23.2) | 4.0 |
| | own | bounded reference | 776 / 2 / 0 / 0 | 849 of 901 | 216,819 | - | 7.0 (9.6) | - |
| | | + type + code <= 21 | 756 / 0 / **1** / 0 | 851 of 901 | 216,819 | 5,488 | 9.8 (13.7) | 4.0 |
| | | + code <= 24 | 770 / 3 / **1** / 0 | 856 of 901 | 216,819 | 17,466 | 10.0 (14.0) | 4.0 |
| k13 (1,000) | 100 km | bounded reference | 413 / 0 / 0 / 0 | 387 of 390 | 441,733 | - | 11.3 (15.3) | - |
| | | + type + code <= 21 | 420 / 0 / 0 / 0 | 389 of 390 | 441,733 | 11,656 | 16.8 (20.5) | 7.3 |
| | own | bounded reference | 435 / 0 / 0 / 0 | 390 of 390 | 24,228 | - | 4.2 (5.0) | - |
| | | + type + code <= 21 | 436 / 0 / **1** / 0 | 390 of 390 | 24,228 | 2,276 | 11.1 (12.5) | 7.3 |

| n0526 (1,000) | 30 km | bounded reference | 736 / 3 / 0 / **2** | 810 of 901 | 639,572 | - | 13.0 (17.5) | - |
| | | + type + code <= 21 | 724 / 2 / 0 / **1** | 839 of 901 | 639,572 | 8,002 | 14.6 (19.5) | 4.0 |
| | 10 km | bounded reference | 762 / 1 / 0 / 0 | 831 of 901 | 485,034 | - | 10.2 (14.8) | - |
| | | + type + code <= 21 | 738 / 0 / 0 / 0 | 848 of 901 | 485,034 | 7,492 | 12.2 (16.9) | 4.0 |

(distractor = an answer in a distractor part: a false answer at another place.)

Reading:
- **On NCLT at 100 km the test brings back about half of the lost true places**: ORACLE true place first 753 of 901
  (bounded reference) against 849 on the own map; with type + code 801, with code alone 796. Found with the frozen pair:
  676 -> 686 (type + code) and 704 (code). No wrong place and no distractor answer at 100 km.
- At 10 and 30 km the test also puts the true place first more often (848 against 831, 839 against 810), but the
  frozen pair accepts fewer of them (found 738 against 762, 724 against 736): the test lowers the scores of the test2
  rule. At 30 km the reference gives 2 answers in a distractor part, the test 1.
- On KITTI at 100 km the bounded reference loses only 3 true places; the test recovers 2 (389 of 390) and finds 7
  more (420 against 413).
- **The frozen pairs are not safe with the test on**: on the own maps, type + code gives 1 wrong place on n0526 and 1
  on k13, code <= 24 one on n0526 (the bounded reference gives 0). The test changes the vote groups and so the scores of
  the test2 rule; the pairs were calibrated without it. A pair calibrated with the option on is needed before any test
  run.
- Time: the back-end becomes faster (kept candidates 8,730 of 874,546 on NCLT at 100 km), but the query codes
  (PyTorch, 4.0 ms on NCLT, 7.3 ms on KITTI) cost about as much as the back-end saves at these bounded sizes: whole
  call 17.7 against 17.0 ms on NCLT at 100 km, 16.8 against 11.3 ms on KITTI. A CUDA kernel for the codes (estimate
  below 1 ms, not built) would make the option about as fast as the reference or faster.
- Fix made for these runs: the GPU codes of a query with many landmarks ran out of the 4 GB GPU budget on NCLT; the
  code computation now runs in chunks of banks (same codes; the tests pass).

### 4.3 The test with deeper or full reads (follow-up of the lead, 2026-12-07; all 1,000 queries; 1.0 m grid)

**Map codes of distractor parts without the placement yaw: chance side optimistic at 10-100 km and x100 for the rows with the code test; own-map rows stand; corrected rows in section 4.8.**

Question: with the candidate test on (no candidate cap) and deeper or full reads, how many first ranks come back? The
ceiling of a finer table index plus the test. Shared GPU lock: the times of these rows include other agents' jobs
(the query codes alone took 4-136 ms, against 4 ms with the exclusive lock), so only the counts are compared. The
lookup without a cell cap and without a candidate cap fits in the GPU budget at 100 km (no memory failure).
ORACLE votes = medians over the positives with the true group in the stored list.

| Query set | Step | Variant | found / near / wrong / distractor | ORACLE true place first / in the 10 groups (of positives) | ORACLE votes: true / best other | map tuples read | candidates | kept |
|---|---|---|---|---|---|---|---|---|
| n0526 | 100 km | ccap 4,096 (bounded reference, 4.2) | 676 / 0 / 0 / 0 | 753 / 760 of 901 | 70 / 22 | 63.6 M | 874,546 | - |
| | | ccap 4,096 + code <= 24 (4.2) | 704 / 1 / 0 / 0 | 796 / 813 | 56 / 14 | 63.6 M | 874,546 | 40,500 |
| | | ccap 8,192 + code <= 24 | 722 / 1 / **1** / 0 | 808 / 824 | 75 / 18 | 101 M | 1,455,632 | 64,334 |
| | | ccap 16,384 + code <= 24 | 739 / 2 / 0 / 0 | 821 / 833 | 94 / 23 | 143 M | 2,239,724 | 93,156 |
| | | no cell cap + code <= 24 | 748 / 3 / **1** / **1** | 829 / 839 | 125 / 31 | 248 M | 5,057,439 | 189,913 |
| | | no cell cap + type + code <= 21 | 736 / 0 / 0 / **1** | 820 / 835 | 78 / 18 | 248 M | 5,057,439 | 51,934 |
| | own | ccap 4,096 (bounded reference, 4.2) | 776 / 2 / 0 / 0 | 849 / 856 | 139 / 41 | 10.8 M | 216,819 | - |
| | | ccap 16,384 + code <= 24 | 770 / 2 / **1** / 0 | 855 / 868 | 120 / 26 | 11.0 M | 221,368 | 17,782 |
| | | no cell cap + code <= 24 | 770 / 2 / **1** / 0 | 855 / 868 | 120 / 26 | 11.0 M | 221,368 | 17,782 |
| k13 | 100 km | ccap 4,096 (bounded reference, 4.2) | 413 / 0 / 0 / 0 | 387 / 388 of 390 | 172 / 20 | 32.5 M | 441,733 | - |
| | | ccap 16,384 + code <= 24 | 420 / 0 / 0 / 0 | 388 / 388 | 194 / 24 | 48.3 M | 756,018 | 88,904 |
| | | no cell cap + code <= 24 | 426 / 0 / 0 / 0 | 387 / 387 | 199 / 28 | 52.9 M | 872,585 | 104,006 |

Reading:
- **Ceiling on NCLT at 100 km: 829 of 901 first ranks** with full reads and the code test (849-856 on the own map),
  against 753 for the bounded reference and 796 for the bounded reference with the test. Of the 96 first ranks that
  the bounded reference loses between the own map and 100 km, the test with full reads brings back 76 (to within 20-27
  of the own map); the cell cap of 16,384 already brings back 68 (821).
- The true votes come back with deeper reads (median 56 -> 94 -> 125 with the code test at ccap 4,096 / 16,384 / none),
  while the best other group grows less (14 -> 23 -> 31): the test removes the diffuse chance floor faster than the
  true votes.
- On the own map the deeper read changes nothing (855 with ccap 16,384 or none; the own map needs no cap).
- With full reads the test lets one wrong place (code <= 24) and one distractor answer through with the frozen NCLT
  pair; type + code with full reads gives 0 wrong and 1 distractor. The frozen pair is not calibrated for the test
  (as in 4.2): the found counts are a lower bound of what a recalibrated pair gives, and the false answers must be
  checked again with a pair calibrated with the option on.
- KITTI k13 at 100 km is close to its ceiling already (387-389 of 390 in every row); deeper reads add found answers
  (420 -> 426) through the decision, not through the first rank.

### 4.4 Design D2 with rule A (request of the lead, 2026-12-07; development; all 1,000 queries)

**Map codes of distractor parts without the placement yaw: chance side optimistic at 10-100 km and x100 for the rows with the code test; own-map rows stand; corrected rows in section 4.8.**

**D2** = U + member room 65,536 + 1.0 m grid (`--hash-radius 0.5`) + cell cap 16,384 + shape code <= 24 (best of 3
banks; no type test). **Rule A** of docs/map_null.md section 10 (branch `map-null` merged at ee3a1ef, `scale-lookup` at
06fe27f): the frozen tail model, level 1e-3 on the count and on the lead, statistics of the OWN map computed with D2
(map-only step: every view of the own map as a query, hypotheses within 30 m dropped), never refitted on a joint map.
Script `scripts/selectivity/d2.py` (the loop of `map_null.run_views` with the test). **Codes of a map view:** the view
is the map landmarks seen by one keyframe, in its frame; their query codes are computed from the scan of that keyframe
(the map builder holds it) at the positions of the map landmarks, at the 36 banks, as for a query. No extra map data.
Levels (theta / delta in counts): k13 48.0 / 25.1 (509 views), NCLT 2012-01-15 30.9 / 17.3 (3,549 views). D1 under rule
A: copied from docs/map_null.md section 10 (U + cell cap 4,096 + member room, radius 0.8; 0 false answers).

| Query set | Step | D2, frozen pair: found / near / wrong / distractor | D2, rule A | D1, rule A: found (0 false) |
|---|---|---|---|---|
| k13 | own | 436 / 0 / 0 / 0 | 436 / 0 / 0 / 0 | 443 |
| | 10 km | 433 / 0 / 0 / 0 | 433 / 0 / 0 / 0 | 426 |
| | 30 km | 432 / 0 / 0 / 0 | 432 / 0 / 0 / 0 | 427 |
| | 100 km | 420 / 0 / 0 / 0 | 420 / 0 / 0 / 0 | 416 |
| | x100 (out of map) | 0 answers | 0 answers | - |
| n0526 | own | 770 / 2 / **1** / 0 | 722 / 1 / 0 / 0 | 762 |
| | 10 km | 766 / 2 / **1** / 0 | 718 / 1 / 0 / 0 | 749 |
| | 30 km | 748 / 4 / 0 / 0 | 707 / 1 / 0 / 0 | 712 |
| | 100 km | 739 / 2 / 0 / 0 | 695 / 2 / 0 / 0 | 639 |
| | x100 (out of map) | **2** answers | 0 answers | - |

Reading:
- **D2 with rule A gives zero false answers on every development run** (no wrong place, no distractor answer, no
  out-of-map answer on k13 and n0526 at own, 10, 30, 100 km and x100). The frozen pair gives 2 wrong places and 2
  out-of-map answers on NCLT with D2.
- **At 100 km D2 adds 56 found answers on NCLT** (695 against 639 for D1 under rule A) and 4 on KITTI (420 against
  416). The fall from the own map to 100 km is 27 answers on NCLT (722 -> 695) against 123 for D1 (762 -> 639).
- On the own map and at 10 km D2 finds fewer than D1 on NCLT (722 against 762, 718 against 749) and on KITTI (436
  against 443): its own-map levels are higher (the test changes the scores of the count rule), and its first ranks on
  the own map are no better (855 against 849 of 901). The crossing is between 30 and 100 km (707 against 712 at 30 km).
- On KITTI rule A and the frozen pair accept the same queries with D2 (levels 48.0 / 25.1 against the pair 41.75 / 25).

### 4.5 Query codes in a CUDA kernel; times of D2 (exclusive GPU lock, 400 queries)

`codes_torch(..., kernel=True)` (`landmarks/shape_code.py`; `ours_gpu` option `attr_filter.kernel`, off by default;
bench key `ck`): one CUDA block per landmark and bank turns the offsets, puts the distinct (cell, pixel) keys into a
hash set in shared memory and counts them per cell. The ground grid and the landmark-point pairs stay in PyTorch.
Same codes as the PyTorch path within the tolerance of the test (>= 99.5% equal, `tests/test_attr_filter.py`).

Stages (median ms): query codes, lookup, candidate test, rest (fits, votes, groups, count rule, transfer). D2 = member
room + 1.0 m grid + cell cap 16,384 + code <= 24; bounded reference = member room + 1.0 m grid + cell cap 4,096 (no
test).

| Query set | Step | Variant | whole call median (p90) | query codes | lookup | test | rest | candidates | kept |
|---|---|---|---|---|---|---|---|---|---|
| n0526 | 100 km | D2, codes in the CUDA kernel | 33.4 (46.8) | 3.2 | 25.8 | 0.3 | 4.0 | 2,246,244 | 94,806 |
| | | D2, codes in PyTorch | 34.9 (49.5) | 4.2 | 26.0 | 0.4 | 4.1 | 2,246,244 | 94,806 |
| | | bounded reference | 17.3 (21.4) | - | 10.6 | - | 6.7 | 870,402 | - |
| | own | D2, CUDA kernel | 9.5 (13.4) | 3.2 | 2.8 | 0.1 | 3.2 | 220,665 | 17,938 |
| | | D2, PyTorch | 10.5 (15.7) | 4.1 | 2.8 | 0.1 | 3.2 | 220,665 | 17,938 |
| | | bounded reference | 7.0 (9.6) | - | 2.6 | - | 4.3 | 215,192 | - |
| k13 | 100 km | D2, CUDA kernel | 19.4 (28.9) | 4.4 | 10.7 | 0.2 | 4.2 | 756,018 | 88,008 |
| | | D2, PyTorch | 22.8 (32.4) | 7.4 | 10.6 | 0.2 | 4.2 | 756,018 | 88,008 |
| | | bounded reference | 11.3 (15.2) | - | 5.9 | - | 5.3 | 442,180 | - |
| | own | D2, CUDA kernel | 8.4 (9.3) | 4.4 | 0.7 | 0.1 | 3.2 | 23,690 | 9,028 |
| | | D2, PyTorch | 11.5 (12.8) | 7.4 | 0.8 | 0.1 | 3.1 | 23,690 | 9,028 |
| | | bounded reference | 4.2 (5.0) | - | 0.7 | - | 3.4 | 23,690 | - |

Reading:
- The kernel takes 1-3 ms off the query codes (4.2 -> 3.2 ms on NCLT, 7.4 -> 4.4 ms on KITTI), not the 10 times of my
  estimate: the rest of the 3-4 ms is the ground grid and the landmark-point pairs in PyTorch (nine searches, each with
  a wait for the host). Moving these into the kernel is the next step (estimate: about 1 ms in all; not built).
- The cost of D2 is the deeper read: the lookup of the cell cap 16,384 takes 25.8 ms against 10.6 ms at 4,096 on NCLT
  at 100 km. The test itself costs 0.1-0.4 ms, and the rest falls (4.0 against 6.7 ms) because 1 in 24 candidates is
  kept. D2 at 100 km: 33 ms on NCLT, 19 ms on KITTI, about twice the bounded reference, for 56 more found answers on
  NCLT under rule A (section 4.4).

### 4.6 Sub-cell index of `scale-lookup` with and without the test: designs S1-S5 (request of the lead, 2026-12-07)

**Map codes of distractor parts without the placement yaw: chance side optimistic at 10-100 km and x100 for the rows with the code test; own-map rows stand; corrected rows in section 4.8.**

Merged `scale-lookup` 65efce4 (sub-cell order of the lookup cells, `inplace:fmt=f32,sub=1`, cell cap per sub-cell
K_s). **The option `attr_filter` needed no change on the sub-cell path**: the sub-cell layout keeps the map triples
in layout order (`grid.mtup`) and the candidates carry layout rows, as the plain in-place lookup; the test reads both.
One difference to state: with the filter on, the lookup runs without the candidate cap, so the reference-order sort
of the bucket that straddles the cap (sub-cell mode) is not done; the cap then keeps the first kept candidates in the
sub-cell order. No run here reached the 4 M cap after the test. Runs on n0526 at 100 km need a GPU budget of 8 GB
(`--gpu-gb 8`; the stored descriptors of 113 M map triples take 2.25 GB).

Designs (hash radius 0.8 m, member room 65,536, sub-cell index, stored descriptors): S1 = K_s 256; S2 = K_s 512;
S3 = K_s 512 + code <= 24; S4 = K_s 1,024 + code <= 24; S5 = K_s 2,048 + code <= 24 (codes with the CUDA kernel).
Rule A with the own-map statistics of each design (`d2.py nullstat --design`), never refitted. All 1,000 queries, each
run under the exclusive GPU lock (times from the same runs: median / p90 of all 1,000 queries).

| Design | Set | Step | rule A: found / near / wrong / distractor | frozen pair | ORACLE true place first | reads | candidates / kept | ms median (p90) | codes / lookup / test / rest |
|---|---|---|---|---|---|---|---|---|---|
| S1 | k13 | own | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 389 of 390 | 2 M | 0.16 M / - | 4.8 (5.5) | 0.0 / 0.5 / 0.0 / 4.3 |
| S1 | k13 | 100 | 418 / 0 / 0 / 0 | 420 / 0 / 2 / 0 | 388 of 390 | 22 M | 1.24 M / - | 9.4 (11.0) | 0.0 / 1.3 / 0.0 / 8.1 |
| S1 | n0526 | own | 778 / 0 / 0 / 0 | 790 / 2 / 0 / 0 | 857 of 901 | 11 M | 0.80 M / - | 7.0 (8.6) | 0.0 / 0.7 / 0.0 / 6.3 |
| S1 | n0526 | 100 | 691 / 0 / 0 / 0 | 701 / 0 / 0 / 0 | 768 of 901 | 28 M | 1.75 M / - | 12.8 (15.1) | 0.0 / 3.2 / 0.0 / 9.6 |
| S2 | k13 | own | 442 / 0 / 0 / 0 | 442 / 0 / 0 / 0 | 389 of 390 | 2 M | 0.18 M / - | 4.9 (5.8) | 0.0 / 0.5 / 0.0 / 4.4 |
| S2 | k13 | 100 | 415 / 0 / 0 / 0 | 417 / 0 / 0 / 0 | 388 of 390 | 34 M | 1.98 M / - | 12.2 (15.8) | 0.0 / 1.7 / 0.0 / 10.5 |
| S2 | n0526 | own | 778 / 1 / 0 / 0 | 795 / 1 / 0 / 0 | 860 of 901 | 14 M | 1.09 M / - | 8.0 (10.9) | 0.0 / 0.8 / 0.0 / 7.2 |
| S2 | n0526 | 100 | 704 / 0 / 0 / 0 | 714 / 1 / 0 / 0 | 784 of 901 | 51 M | 3.20 M / - | 19.2 (23.8) | 0.0 / 4.8 / 0.0 / 14.3 |
| S3 | k13 | own | 442 / 0 / 0 / 0 | 443 / 0 / 0 / 0 | 389 of 390 | 2 M | 0.18 M / 64 k | 9.0 (9.6) | 4.4 / 0.5 / 0.1 / 4.0 |
| S3 | k13 | 100 | 422 / 0 / 0 / 0 | 424 / 0 / 1 / 0 | 388 of 390 | 34 M | 1.98 M / 258 k | 11.3 (12.7) | 4.4 / 1.7 / 0.3 / 4.8 |
| S3 | n0526 | own | 766 / 0 / 0 / 0 | 798 / 2 / 0 / 0 | 872 of 901 | 14 M | 1.09 M / 80 k | 8.2 (9.4) | 3.2 / 0.8 / 0.2 / 4.0 |
| S3 | n0526 | 100 | 709 / 0 / 0 / 0 | 733 / 1 / 0 / 0 | 811 of 901 | 51 M | 3.20 M / 158 k | 12.8 (15.6) | 3.2 / 4.8 / 0.5 / 4.4 |
| S4 | k13 | own | 443 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 389 of 390 | 2 M | 0.19 M / 68 k | 9.0 (9.7) | 4.4 / 0.5 / 0.1 / 4.1 |
| S4 | k13 | 100 | 423 / 0 / 0 / 0 | 425 / 0 / 0 / 0 | 388 of 390 | 48 M | 2.98 M / 362 k | 12.3 (14.4) | 4.4 / 2.3 / 0.4 / 5.2 |
| S4 | n0526 | own | 750 / 1 / 0 / 0 | 795 / 2 / 0 / 0 | 875 of 901 | 16 M | 1.34 M / 97 k | 8.4 (9.8) | 3.2 / 0.9 / 0.2 / 4.1 |
| S4 | n0526 | 100 | 714 / 0 / 0 / 0 | 756 / 1 / 0 / 0 | 828 of 901 | 89 M | 5.67 M / 261 k | 15.6 (19.8) | 3.2 / 6.7 / 0.8 / 4.7 |
| S5 | k13 | own | 443 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 389 of 390 | 2 M | 0.19 M / 68 k | 9.0 (9.7) | 4.4 / 0.5 / 0.1 / 4.1 |
| S5 | k13 | 100 | 424 / 0 / 0 / 0 | 424 / 0 / 0 / 0 | 389 of 390 | 63 M | 4.13 M / 485 k | 13.8 (16.7) | 4.4 / 3.1 / 0.6 / 5.6 |
| S5 | n0526 | own | 748 / 0 / 0 / 0 | 800 / 1 / 0 / 0 | 873 of 901 | 18 M | 1.56 M / 112 k | 8.6 (10.3) | 3.2 / 1.1 / 0.2 / 4.1 |
| S5 | n0526 | 100 | 727 / 0 / 0 / 0 | 770 / 1 / 0 / 0 | 838 of 901 | 146 M | 9.59 M / 409 k | 18.8 (25.3) | 3.1 / 9.0 / 1.2 / 5.2 |

D1 and D2 for comparison (rule A): D1 k13 443 / 426 / 427 / 416, n0526 762 / 749 / 712 / 639 at own / 10 / 30 / 100 km,
6.5 / 18.9 ms (k13) and 14.2 / 22.6 ms (n0526) at own / 100 km; D2 (section 4.4-4.5) k13 436 / 433 / 432 / 420, n0526 722 /
718 / 707 / 695; 8.4 / 19.4 and 9.5 / 33.4 ms.

Steps 10 and 30 km of S1-S5 (`scripts/selectivity/run_s2.sh`) were started at 05:50 and are not in this table; x100
and m300 were not run for S1-S5 (no sub-cell layouts of these maps under the 10 GB host rule; m300 codes need the
placement yaw of section 4.7 as well as the mirror).

Reading (own map and 100 km):
- **Rule A gives zero false answers for S1-S5 on both sets at own and 100 km.** The frozen pair gives 2 wrong places
  with S1 and 1 with S3 on k13 at 100 km.
- **With the test, larger K_s keeps adding answers at 100 km without the candidate-cap loss**: n0526 under rule A
  S1 691, S2 704, S3 709, S4 714, S5 727 (D1 639, D2 695); ORACLE true place first 768 / 784 / 811 / 828 / 838 of 901.
  Times 12.8 / 19.2 / 12.8 / 15.6 / 18.8 ms. S3 has S1's time with 18 more answers; S5 has S2's time with 23 more.
- On the own maps the test costs answers under rule A on NCLT (S3-S5 748-766 against S1-S2 778) and the query codes
  add 3-4 ms (k13 own: 9.0 against 4.8 ms).
- Choice: small maps S1 (fastest, most found on the own maps); large maps S5 (or S4 at lower time). One design for
  both: S4 or S5 loses 12-30 answers on the NCLT own map against S1 and wins 23-36 at 100 km. The 10-100 km rows with
  the test carry the error of section 4.7.

### 4.7 Error found: the map codes of the distractor parts are in the frame of each part

The map codes of the distractor parts (`map_attrs.py parts`, 2026-12-06) were computed in the frame of each part. In
the joint maps each part is turned by its placement yaw (`mapsize.G_of`), so a chance candidate at a distractor part
reads a map code turned by that yaw. The own maps are not affected (no placement), so the true candidates and the
own-map rows are right; the rows at 10, 30 and 100 km and x100 with the code test (sections 4.1-4.6) carry the error.
Size (ORACLE pairs of section 2, map codes turned exactly by k x 45 deg): the code test (<= 24, best of 3 banks) passes
7.4% of the chance candidates on NCLT with right codes and 5.7-6.6% with turned codes; MulRan 9.2% against 5.2-8.2%;
KITTI 13 35.6% against 18.4-33.8%. So at a distractor part the test passed 1.1-1.9 times fewer chance candidates
than it would with right codes: the kept counts and the false-answer margin at 10-100 km are optimistic by up to
that factor. Fix: `map_attrs.py` now adds the placement yaw (folder `map_attrs_v2`). Checked the same point for the rest: the own
part of every joint map is placed with the identity (`union2` / `mapsize.union`: block `(own, np.eye(4))`), and the
map views of the own-map statistics use the own map without placement, with query codes from their own keyframe scans:
neither is affected. The k13 100 km codes in the joint-map frame and a rerun of S3 and S5 with them were started at 05:50
(`run_s2.sh`); the NCLT parts need about 2.5 h of extraction and were not redone.

### 4.8 Corrected rows (map codes in the joint-map frame)

The part codes were extracted again with the placement yaw (`map_attrs.py`, folder `map_attrs_v2`; all parts of the
kitti00/all and nclt0204/all plans up to 100 km), the joint-map codes rebuilt (`bench_codes_v2`) and every design with
the code test run again on the same queries (tag `_v2`; S designs under the exclusive lock, the 1.0 m grid ceiling rows
under the shared lock). Rule A with the own-map statistics of each design (unchanged: the own map is not placed). The
full-read ceiling row has no own-map statistics (frozen pair only). Cells: found / near / wrong / distractor; first =
ORACLE true place first among the positives; kept = median kept candidates.

| query set | step | design | old: rule A; frozen pair; first; kept | corrected: rule A; frozen pair; first; kept | ratio corrected / old: kept; first; found |
|---|---|---|---|---|---|
| k13 | 100 | S3 | 422 / 0 / 0 / 0; 424 / 0 / 1 / 0; 388 of 390; 258,203 | 422 / 0 / 0 / 0; 424 / 0 / 1 / 0; 388 of 390; 291,370 | 1.13; 1.000; 1.000 |
| k13 | 100 | S5 | 424 / 0 / 0 / 0; 424 / 0 / 0 / 0; 389 of 390; 485,264 | 423 / 0 / 0 / 0; 423 / 0 / 0 / 0; 388 of 390; 569,658 | 1.17; 0.997; 0.998 |
| k13 | 30 | S3 | 429 / 0 / 0 / 0; 430 / 0 / 1 / 0; 389 of 390; 170,980 | 428 / 0 / 0 / 0; 428 / 0 / 1 / 0; 388 of 390; 199,536 | 1.17; 0.997; 0.998 |
| k13 | 30 | S5 | 436 / 0 / 0 / 0; 436 / 0 / 0 / 0; 389 of 390; 268,918 | 433 / 0 / 0 / 0; 433 / 0 / 1 / 0; 388 of 390; 320,097 | 1.19; 0.997; 0.993 |
| k13 | 10 | S3 | 438 / 0 / 0 / 0; 438 / 0 / 0 / 0; 389 of 390; 106,758 | 438 / 0 / 0 / 0; 438 / 0 / 0 / 0; 389 of 390; 124,634 | 1.17; 1.000; 1.000 |
| k13 | 10 | S5 | 439 / 0 / 0 / 0; 440 / 0 / 0 / 0; 389 of 390; 134,616 | 439 / 0 / 0 / 0; 439 / 0 / 0 / 0; 388 of 390; 159,168 | 1.18; 0.997; 1.000 |
| n0526 | 100 | S3 | 709 / 0 / 0 / 0; 733 / 1 / 0 / 0; 811 of 901; 157,573 | 705 / 0 / 0 / 0; 728 / 1 / 0 / 0; 801 of 901; 182,564 | 1.16; 0.988; 0.994 |
| n0526 | 100 | S4 | 714 / 0 / 0 / 0; 756 / 1 / 0 / 0; 828 of 901; 260,510 | 707 / 0 / 0 / 0; 748 / 1 / 0 / 0; 818 of 901; 303,072 | 1.16; 0.988; 0.990 |
| n0526 | 100 | S5 | 727 / 0 / 0 / 0; 770 / 1 / 0 / 0; 838 of 901; 408,714 | 723 / 0 / 0 / 0; 767 / 0 / 0 / 0; 835 of 901; 476,558 | 1.17; 0.996; 0.994 |
| n0526 | 100 | 1.0 m grid, ccap 16,384 + code <= 24 (D2) | 695 / 2 / 0 / 0; 739 / 2 / 0 / 0; 821 of 901; 93,156 | 690 / 2 / 0 / 0; 734 / 3 / 0 / 0; 812 of 901; 112,130 | 1.20; 0.989; 0.993 |
| n0526 | 100 | 1.0 m grid, full read + code <= 24 | -; 748 / 3 / 1 / 1; 829 of 901; 189,913 | -; 738 / 1 / 1 / 2; 814 of 901; 231,426 | 1.22; 0.982; 0.987 |
| n0526 | 30 | S3 | 741 / 0 / 0 / 0; 777 / 0 / 0 / 0; 845 of 901; 129,074 | 738 / 0 / 0 / 0; 775 / 0 / 0 / 0; 841 of 901; 147,808 | 1.15; 0.995; 0.996 |
| n0526 | 30 | S5 | 747 / 0 / 0 / 0; 793 / 1 / 0 / 0; 865 of 901; 276,613 | 742 / 0 / 0 / 0; 790 / 0 / 0 / 0; 858 of 901; 325,657 | 1.18; 0.992; 0.993 |
| n0526 | 10 | S3 | 757 / 0 / 0 / 0; 796 / 1 / 0 / 0; 867 of 901; 100,938 | 755 / 0 / 0 / 0; 791 / 1 / 0 / 0; 861 of 901; 115,448 | 1.14; 0.993; 0.997 |
| n0526 | 10 | S5 | 747 / 1 / 0 / 0; 792 / 2 / 0 / 0; 871 of 901; 173,420 | 749 / 0 / 0 / 0; 791 / 2 / 0 / 0; 862 of 901; 200,758 | 1.16; 0.990; 1.003 |

Ratio corrected / old over these 15 rows: **kept candidates 1.13-1.22** (the test passes 13-22% more chance candidates
with right codes), **ORACLE first rank 0.982-1.000**, **found 0.987-1.003**. Rule A stays at zero false answers in every
corrected row (k13 and n0526, 10, 30, 100 km). The frozen pair keeps its single false answers (k13 30 km S3 and S5;
full-read ceiling 1 wrong and 2 distractor answers).

Corrected values that replace the old ones: n0526 at 100 km under rule A S3 705, S4 707, S5 723 (old 709, 714, 727),
D2 690 (old 695); first ranks S5 835, full read + code 814 (old 838, 829). The ceiling of section 4.3 is 814 of 901
(old 829): full reads plus the test bring back 61 of the 96 lost first ranks (old 76); the cell cap 16,384 row 812
(old 821).

S1 and S2 (no test, not affected) at 10 and 30 km, for the table of section 4.6 (rule A; frozen pair; first; reads;
candidates; ms (p90); stages):

| Design | Set | Step | rule A | frozen pair | first | reads | candidates / kept | ms median (p90) | codes / lookup / test / rest |
|---|---|---|---|---|---|---|---|---|---|
| S1 | k13 | 10 | 429 / 0 / 0 / 0 | 432 / 0 / 0 / 0 | 389 of 390 | 8 M | 0.51 M / - | 6.1 (7.6) | 0.0 / 0.6 / 0.0 / 5.5 |
| S1 | k13 | 30 | 425 / 0 / 0 / 0 | 428 / 0 / 1 / 0 | 388 of 390 | 14 M | 0.85 M / - | 7.5 (9.0) | 0.0 / 0.8 / 0.0 / 6.7 |
| S1 | n0526 | 10 | 758 / 0 / 0 / 0 | 770 / 1 / 0 / 0 | 839 of 901 | 18 M | 1.17 M / - | 8.3 (10.1) | 0.0 / 0.8 / 0.0 / 7.5 |
| S1 | n0526 | 30 | 736 / 0 / 0 / 0 | 740 / 0 / 0 / 0 | 815 of 901 | 24 M | 1.48 M / - | 10.2 (12.3) | 0.0 / 1.5 / 0.0 / 8.7 |
| S2 | k13 | 10 | 426 / 0 / 0 / 0 | 428 / 0 / 0 / 0 | 388 of 390 | 9 M | 0.65 M / - | 6.7 (9.2) | 0.0 / 0.7 / 0.0 / 6.0 |
| S2 | k13 | 30 | 426 / 0 / 0 / 0 | 426 / 0 / 0 / 0 | 388 of 390 | 19 M | 1.22 M / - | 9.0 (11.9) | 0.0 / 1.0 / 0.0 / 7.9 |
| S2 | n0526 | 10 | 763 / 0 / 0 / 0 | 788 / 1 / 0 / 0 | 842 of 901 | 26 M | 1.82 M / - | 10.6 (14.1) | 0.0 / 1.1 / 0.0 / 9.5 |
| S2 | n0526 | 30 | 735 / 0 / 0 / 0 | 760 / 2 / 0 / 0 | 828 of 901 | 39 M | 2.55 M / - | 14.1 (18.5) | 0.0 / 2.1 / 0.0 / 12.1 |

Summary of the S designs under rule A after the correction (found, own / 10 / 30 / 100 km; 0 false answers in every
cell):

| Design | k13 | n0526 | ms at own / 100 km (k13; n0526) |
|---|---|---|---|
| D1 (map_null.md 10) | 443 / 426 / 427 / 416 | 762 / 749 / 712 / 639 | 6.5 / 18.9; 14.2 / 22.6 |
| D2 (corrected at 100 km) | 436 / 433 / 432 / 420 | 722 / 718 / 707 / 690 | 8.4 / 19.4; 9.5 / 33.4 |
| S1 (K_s 256) | 444 / 429 / 425 / 418 | 778 / 758 / 736 / 691 | 4.8 / 9.4; 7.0 / 12.8 |
| S2 (K_s 512) | 442 / 426 / 426 / 415 | 778 / 763 / 735 / 704 | 4.9 / 12.2; 8.0 / 19.2 |
| S3 (K_s 512 + code, corrected) | 442 / 438 / 428 / 422 | 766 / 755 / 738 / 705 | 9.0 / 11.3; 8.2 / 12.8 |
| S5 (K_s 2,048 + code, corrected) | 443 / 439 / 433 / 423 | 748 / 749 / 742 / 723 | 9.0 / 13.8; 8.6 / 18.8 |

(D2 at 10 and 30 km and S3 / S5 times: from the old runs; the times do not depend on the code frame within the noise of
the shared machine.) After the correction the reading of section 4.6 stands: S1 for small maps, S5 (or S3 at S1's time)
for 100 km; S5 loses 30 answers on the NCLT own map against S1 and wins 32 at 100 km.

## 4b. Night of 2026-12-08 (branch work/selectivity on devel)

Check of devel first: n0526 own map, finer index 256 per sub-cell, and 512 per sub-cell + code <= 24, rerun into a new
folder: all 1,000 answers, test2 scores, picks, leads, group lists and counts equal to the stored runs
(`scripts/selectivity/compare_runs.py`).

### 4b.1 Which entries of a full sub-cell to keep: map-only orders (task 1)

**What was built** (off by default): lookup option `order=<name>` of the sub-cell index (`inplace:...,sub=1,order=...`)
reads a layout file whose entries are placed inside each sub-cell by a map-only order
(`layout_cache.reorder_layout_sub`, built from the plain sub-cell layout; `scripts/selectivity/sub_order.py`). The
kernel is unchanged: a read capped at K takes the positions floor(i n0 / K); these position sets are nested for K = 2^j,
so placing the r-th best entry at the r-th position by read level (`layout_cache.read_slots`) makes every capped read
with a power of two K take exactly the K best entries of the order (unit test `tests/test_sub_order.py`). Without a cap
the ordered layout gives the answers of the plain layout (n0526 own map, 1,000 answers equal). The order is a separate
function of the score, so it joins the fixed-quota table of the scaling agent ("the first K of the stored order") by
placing the ranks at the front instead of at the read levels. No change of the tuple hash.

Orders (map only; higher is read first): `stabmin` = the triple's weakest landmark by the number of map keyframes that
observed it (ties: the sum); `stabsum` = the sum; `spread` = places in turn (the 30 m cell of the triple's centroid),
the most stable first inside a place, so the kept K cover as many places as they can; `objfirst` = fewer top-view
corners first, then `stabmin`. `even` = the present even selection. Design: hash radius 0.8, member room, sub-cell index
with stored descriptors, no code. Rule A with the own-map statistics of the same order and K. Right pose among the
candidates (ORACLE) = one of the 5 candidates of the count check within 2 m. All 1,000 queries, exclusive GPU lock.

| query set | step | order | K | right pose among the candidates | rule A: found / near / wrong / distractor | frozen pair | reads | ms median (p90) |
|---|---|---|---|---|---|---|---|---|
| n0526 | own | even | 256 | 909 | 778 / 0 / 0 / 0 | 790 / 2 / 0 / 0 | 11 M | 8.1 (10.1) |
| n0526 | own | even | 128 | 910 | 785 / 0 / 0 / 0 | 787 / 0 / 0 / 0 | 8 M | 7.0 (8.2) |
| n0526 | own | stabmin | 256 | 886 | 763 / 1 / 0 / 0 | 778 / 1 / 0 / 0 | 11 M | 8.1 (10.2) |
| n0526 | own | stabmin | 128 | 875 | 755 / 0 / 0 / 0 | 772 / 0 / 0 / 0 | 8 M | 7.0 (8.1) |
| n0526 | own | stabsum | 256 | 874 | 760 / 0 / 0 / 0 | 768 / 0 / 0 / 0 | 11 M | 7.7 (9.6) |
| n0526 | own | stabsum | 128 | 852 | 748 / 1 / 0 / 0 | 750 / 1 / 0 / 0 | 8 M | 6.6 (7.7) |
| n0526 | own | spread | 256 | 915 | 782 / 0 / 0 / 0 | 794 / 1 / 0 / 0 | 11 M | 7.4 (9.1) |
| n0526 | own | spread | 128 | 917 | 772 / 0 / 0 / 0 | 789 / 1 / 0 / 0 | 8 M | 6.4 (7.4) |
| n0526 | own | objfirst | 256 | 879 | 764 / 0 / 0 / 0 | 779 / 1 / 0 / 0 | 11 M | 7.6 (9.5) |
| n0526 | own | objfirst | 128 | 864 | 762 / 0 / 0 / 0 | 751 / 1 / 0 / 0 | 8 M | 6.6 (7.5) |
| n0526 | 10 | even | 256 | 888 | 758 / 0 / 0 / 0 | 770 / 1 / 0 / 0 | 18 M | 9.7 (11.8) |
| n0526 | 10 | even | 128 | 879 | 763 / 1 / 0 / 0 | 765 / 1 / 0 / 0 | 11 M | 7.7 (8.9) |
| n0526 | 10 | stabmin | 256 | 843 | 724 / 0 / 0 / 0 | 737 / 0 / 0 / 0 | 18 M | 9.7 (11.8) |
| n0526 | 10 | stabmin | 128 | 816 | 705 / 0 / 0 / 0 | 720 / 0 / 0 / 0 | 11 M | 7.5 (8.7) |
| n0526 | 10 | stabsum | 256 | 814 | 704 / 0 / 0 / 0 | 707 / 0 / 0 / 0 | 18 M | 9.4 (11.6) |
| n0526 | 10 | stabsum | 128 | 793 | 695 / 0 / 0 / 0 | 694 / 0 / 0 / 0 | 11 M | 7.5 (8.7) |
| n0526 | 10 | spread | 256 | 883 | 763 / 0 / 0 / 0 | 775 / 0 / 0 / 0 | 18 M | 8.6 (10.5) |
| n0526 | 10 | spread | 128 | 864 | 737 / 0 / 0 / 0 | 750 / 0 / 0 / 0 | 11 M | 6.8 (8.0) |
| n0526 | 10 | objfirst | 256 | 847 | 721 / 0 / 0 / 0 | 734 / 0 / 0 / 0 | 18 M | 9.1 (10.9) |
| n0526 | 10 | objfirst | 128 | 829 | 723 / 0 / 0 / 0 | 720 / 0 / 0 / 0 | 11 M | 7.1 (8.0) |
| n0526 | 30 | even | 256 | 866 | 736 / 0 / 0 / 0 | 740 / 0 / 0 / 0 | 24 M | 11.6 (14.0) |
| n0526 | 30 | even | 128 | 843 | 719 / 1 / 0 / 0 | 726 / 1 / 0 / 0 | 13 M | 8.7 (10.0) |
| n0526 | 30 | stabmin | 256 | 798 | 686 / 0 / 0 / 0 | 700 / 0 / 0 / 0 | 24 M | 11.7 (14.3) |
| n0526 | 30 | stabmin | 128 | 769 | 654 / 0 / 0 / 1 | 668 / 0 / 0 / 2 | 13 M | 8.7 (10.0) |
| n0526 | 30 | stabsum | 256 | 766 | 662 / 0 / 0 / 0 | 667 / 0 / 0 / 0 | 24 M | 11.7 (14.2) |
| n0526 | 30 | stabsum | 128 | 730 | 632 / 0 / 0 / 1 | 628 / 0 / 0 / 1 | 13 M | 8.5 (9.7) |
| n0526 | 30 | spread | 256 | 840 | 720 / 0 / 0 / 0 | 730 / 0 / 0 / 0 | 24 M | 10.7 (12.9) |
| n0526 | 30 | spread | 128 | 805 | 683 / 0 / 0 / 0 | 698 / 0 / 0 / 1 | 13 M | 7.9 (9.2) |
| n0526 | 30 | objfirst | 256 | 769 | 643 / 0 / 0 / 0 | 645 / 0 / 0 / 0 | 24 M | 10.8 (12.6) |
| n0526 | 30 | objfirst | 128 | 697 | 579 / 0 / 0 / 0 | 570 / 0 / 0 / 0 | 13 M | 8.0 (8.8) |
| n0526 | 100 | even | 256 | 817 | 691 / 0 / 0 / 0 | 701 / 0 / 0 / 0 | 28 M | 14.1 (16.6) |
| n0526 | 100 | even | 128 | 796 | 647 / 0 / 0 / 0 | 655 / 0 / 0 / 0 | 15 M | 9.4 (10.8) |
| n0526 | 100 | stabmin | 256 | 712 | 606 / 0 / 0 / 0 | 615 / 0 / 0 / 2 | 28 M | 14.6 (17.4) |
| n0526 | 100 | stabmin | 128 | 675 | 576 / 0 / 0 / 1 | 574 / 0 / 0 / 3 | 15 M | 10.1 (11.6) |
| n0526 | 100 | stabsum | 256 | 653 | 559 / 1 / 0 / 0 | 562 / 1 / 0 / 1 | 28 M | 14.3 (16.9) |
| n0526 | 100 | stabsum | 128 | 597 | 500 / 0 / 0 / 2 | 503 / 0 / 0 / 1 | 15 M | 9.8 (11.1) |
| n0526 | 100 | spread | 256 | 762 | 657 / 0 / 0 / 2 | 663 / 0 / 0 / 2 | 28 M | 13.3 (15.9) |
| n0526 | 100 | spread | 128 | 721 | 601 / 1 / 0 / 0 | 609 / 1 / 0 / 0 | 15 M | 9.2 (10.6) |
| n0526 | 100 | objfirst | 256 | 601 | 479 / 0 / 0 / 0 | 483 / 0 / 0 / 0 | 28 M | 13.3 (15.2) |
| n0526 | 100 | objfirst | 128 | 490 | 388 / 2 / 0 / 0 | 374 / 2 / 0 / 0 | 15 M | 9.2 (10.3) |
| k13 | own | even | 256 | 455 | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 2 M | 4.8 (5.4) |
| k13 | own | even | 128 | 457 | 444 / 0 / 0 / 0 | 445 / 0 / 1 / 0 | 2 M | 4.6 (5.1) |
| k13 | own | stabmin | 256 | 449 | 438 / 0 / 0 / 0 | 439 / 0 / 0 / 0 | 2 M | 4.8 (5.4) |
| k13 | own | stabmin | 128 | 454 | 439 / 0 / 0 / 0 | 440 / 0 / 1 / 0 | 2 M | 4.6 (5.1) |
| k13 | own | stabsum | 256 | 453 | 442 / 0 / 0 / 0 | 443 / 0 / 0 / 0 | 2 M | 5.2 (6.0) |
| k13 | own | stabsum | 128 | 450 | 436 / 0 / 0 / 0 | 437 / 0 / 0 / 0 | 2 M | 5.1 (5.6) |
| k13 | own | spread | 256 | 460 | 447 / 0 / 0 / 0 | 448 / 0 / 0 / 0 | 2 M | 4.7 (5.4) |
| k13 | own | spread | 128 | 459 | 446 / 0 / 0 / 0 | 447 / 0 / 0 / 0 | 2 M | 4.6 (5.1) |
| k13 | own | objfirst | 256 | 456 | 443 / 0 / 0 / 0 | 443 / 0 / 1 / 0 | 2 M | 4.7 (5.4) |
| k13 | own | objfirst | 128 | 460 | 447 / 0 / 0 / 0 | 450 / 0 / 1 / 0 | 2 M | 5.0 (5.6) |
| k13 | 10 | even | 256 | 438 | 429 / 0 / 0 / 0 | 432 / 0 / 0 / 0 | 8 M | 6.1 (7.5) |
| k13 | 10 | even | 128 | 438 | 425 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 6 M | 5.6 (6.3) |
| k13 | 10 | stabmin | 256 | 433 | 423 / 0 / 0 / 0 | 424 / 0 / 0 / 0 | 8 M | 6.2 (7.7) |
| k13 | 10 | stabmin | 128 | 433 | 426 / 0 / 0 / 0 | 427 / 0 / 0 / 0 | 6 M | 5.6 (6.4) |
| k13 | 10 | stabsum | 256 | 434 | 423 / 0 / 0 / 0 | 423 / 0 / 1 / 0 | 8 M | 6.9 (8.6) |
| k13 | 10 | stabsum | 128 | 434 | 424 / 0 / 0 / 0 | 426 / 0 / 0 / 0 | 6 M | 6.2 (7.2) |
| k13 | 10 | spread | 256 | 440 | 433 / 0 / 0 / 0 | 434 / 0 / 0 / 0 | 8 M | 6.1 (7.5) |
| k13 | 10 | spread | 128 | 443 | 433 / 0 / 0 / 0 | 436 / 0 / 0 / 0 | 6 M | 5.6 (6.3) |
| k13 | 10 | objfirst | 256 | 437 | 428 / 0 / 0 / 0 | 430 / 0 / 0 / 0 | 8 M | 7.5 (9.3) |
| k13 | 10 | objfirst | 128 | 436 | 427 / 0 / 0 / 0 | 427 / 0 / 0 / 0 | 6 M | 6.8 (8.1) |
| k13 | 30 | even | 256 | 432 | 425 / 0 / 0 / 0 | 428 / 0 / 1 / 0 | 14 M | 7.5 (9.1) |
| k13 | 30 | even | 128 | 434 | 421 / 0 / 0 / 0 | 425 / 0 / 1 / 0 | 9 M | 6.3 (7.0) |
| k13 | 30 | stabmin | 256 | 427 | 418 / 0 / 0 / 0 | 419 / 0 / 0 / 0 | 14 M | 7.6 (9.3) |
| k13 | 30 | stabmin | 128 | 424 | 412 / 0 / 0 / 0 | 416 / 0 / 1 / 0 | 9 M | 6.5 (7.3) |
| k13 | 30 | stabsum | 256 | 426 | 418 / 0 / 0 / 0 | 420 / 0 / 0 / 0 | 14 M | 8.5 (10.3) |
| k13 | 30 | stabsum | 128 | 421 | 409 / 0 / 0 / 0 | 412 / 0 / 0 / 0 | 9 M | 7.1 (8.0) |
| k13 | 30 | spread | 256 | 435 | 426 / 0 / 0 / 0 | 428 / 0 / 1 / 0 | 14 M | 7.5 (9.1) |
| k13 | 30 | spread | 128 | 432 | 424 / 0 / 0 / 0 | 426 / 0 / 2 / 0 | 9 M | 6.4 (7.1) |
| k13 | 30 | objfirst | 256 | 430 | 421 / 0 / 0 / 0 | 422 / 0 / 1 / 0 | 14 M | 9.1 (11.2) |
| k13 | 30 | objfirst | 128 | 429 | 419 / 0 / 0 / 0 | 419 / 0 / 0 / 0 | 9 M | 7.7 (8.7) |
| k13 | 100 | even | 256 | 428 | 418 / 0 / 0 / 0 | 420 / 0 / 2 / 0 | 22 M | 9.4 (11.0) |
| k13 | 100 | even | 128 | 429 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 13 M | 7.4 (8.1) |
| k13 | 100 | stabmin | 256 | 414 | 408 / 0 / 0 / 0 | 408 / 0 / 1 / 0 | 22 M | 9.5 (11.3) |
| k13 | 100 | stabmin | 128 | 409 | 400 / 0 / 0 / 0 | 402 / 0 / 0 / 0 | 13 M | 7.4 (8.3) |
| k13 | 100 | stabsum | 256 | 411 | 404 / 0 / 0 / 0 | 406 / 0 / 0 / 0 | 22 M | 10.4 (12.3) |
| k13 | 100 | stabsum | 128 | 400 | 393 / 0 / 0 / 0 | 394 / 0 / 0 / 0 | 13 M | 8.1 (9.0) |
| k13 | 100 | spread | 256 | 421 | 414 / 0 / 0 / 0 | 414 / 0 / 0 / 0 | 22 M | 9.5 (11.3) |
| k13 | 100 | spread | 128 | 419 | 406 / 0 / 0 / 0 | 407 / 0 / 1 / 0 | 13 M | 7.4 (8.2) |
| k13 | 100 | objfirst | 256 | 423 | 414 / 0 / 0 / 0 | 415 / 0 / 0 / 0 | 22 M | 11.2 (13.2) |
| k13 | 100 | objfirst | 128 | 420 | 411 / 0 / 0 / 0 | 414 / 0 / 0 / 0 | 13 M | 8.8 (9.8) |

Not run: the orders at 300 km (m300) and at x100. The engine cache of the 300 km map was deleted by its owner
(disk budget of the night) before the runs; rebuilding it needs about 25 GB of disk. The even selection at 300 km:
741 right poses among the candidates (docs/map_null.md). The out-of-map step x100 was run for the even selection only
(section 4b.2: S1, 0 answers).

Reading:
- **Every map-only order loses against the even selection, and the loss grows with the map.** NCLT at 100 km, K 256:
  right pose among the candidates even 817, spread 762, stabmin 712, objfirst 601; found under rule A 691 / 657 / 606 /
  479. KITTI 13 at 100 km: even 428, spread 421, stabmin 414. On the own maps the spread order is level with the even
  selection (NCLT 915 against 909; KITTI 460 against 455) and the others are below.
- The orders also let false answers through rule A at 30 and 100 km (stabmin 1 distractor at 30 km K 128 and at 100
  km K 128; spread 2 at 100 km K 256); the even selection gives none.
- Why: a map-only score is the same for every query, so a capped read keeps the same few entries of a crowded sub-cell
  for every probe; these come from the places that the map saw most often (stability) or from the object triples.
  The even selection keeps an unbiased sample, so the true triple of any place is kept with the same chance K / n.
  Spreading over places removes part of the bias but chooses the most stable triple inside each place.
- **Recommendation: leave it.** Keep the even selection (or, in the fixed-quota form, a stored order that is a random
  or even sample of the sub-cell).

### 4b.2 The shape code on large maps (task 2; codes in the joint-map frame)

S1 = 256 per sub-cell, S2 = 512 (no code); S3 = 512 + code <= 24, S5 = 2,048 + code <= 24 (codes with the CUDA kernel).
Hash radius 0.8, member room, sub-cell index with stored descriptors. Rule A with the own-map statistics of each
design. Times: whole call (query codes, lookup, test, fits, votes, groups, count rule, transfer; the front-end of the
landmarks is not included), median (p90), exclusive GPU lock, all 1,000 queries. GPU peak = the run's peak of the
method's allocator. Stored MB per km: map triples x 36 B (12 B triple, 4 B original row, 20 B stored descriptor) +
landmarks x 24 B (+ 4 B code), over the nominal km of the step.

| query set | step | design | rule A: found / near / wrong / distractor (out-of-map: answers) | ms median (p90) | GPU peak GB | map triples | stored MB per km (triples 36 B, landmarks 28 B) |
|---|---|---|---|---|---|---|---|
| n0526 | own | S1 | 778 / 0 / 0 / 0 | 7.0 (8.6) | 0.23 | 4.6 M | nan |
| n0526 | own | S2 | 778 / 1 / 0 / 0 | 8.0 (10.9) | 0.24 | 4.6 M | nan |
| n0526 | own | S3 | 766 / 0 / 0 / 0 | 8.2 (9.4) | 0.20 | 4.6 M | nan |
| n0526 | own | S5 | 748 / 0 / 0 / 0 | 8.6 (10.3) | 0.21 | 4.6 M | nan |
| n0526 | 10 | S1 | 758 / 0 / 0 / 0 | 8.3 (10.1) | 1.23 | 13.8 M | 51 |
| n0526 | 10 | S2 | 763 / 0 / 0 / 0 | 10.6 (14.1) | 1.25 | 13.8 M | 51 |
| n0526 | 10 | S3 | 755 / 0 / 0 / 0 | 8.7 (10.1) | 1.20 | 13.8 M | 51 |
| n0526 | 10 | S5 | 749 / 0 / 0 / 0 | 9.9 (11.9) | 1.23 | 13.8 M | 51 |
| n0526 | 30 | S1 | 736 / 0 / 0 / 0 | 10.2 (12.3) | 1.44 | 36.6 M | 45 |
| n0526 | 30 | S2 | 735 / 0 / 0 / 0 | 14.1 (18.5) | 1.48 | 36.6 M | 45 |
| n0526 | 30 | S3 | 738 / 0 / 0 / 0 | 10.0 (11.7) | 1.44 | 36.6 M | 45 |
| n0526 | 30 | S5 | 742 / 0 / 0 / 0 | 12.8 (16.4) | 1.47 | 36.6 M | 45 |
| n0526 | 100 | S1 | 691 / 0 / 0 / 0 | 12.8 (15.1) | 4.58 | 120.8 M | 44 |
| n0526 | 100 | S2 | 704 / 0 / 0 / 0 | 19.2 (23.8) | 4.62 | 120.8 M | 44 |
| n0526 | 100 | S3 | 705 / 0 / 0 / 0 | 13.0 (15.7) | 4.58 | 120.8 M | 44 |
| n0526 | 100 | S5 | 723 / 0 / 0 / 0 | 19.2 (25.7) | 4.63 | 120.8 M | 44 |
| n0526 | x100 | S1 | 0 out-of-map answers | 12.8 (15.1) | 4.41 | 116.3 M | 43 |
| n0526 | x100 | S2 | 0 out-of-map answers | 19.1 (23.8) | 4.45 | 116.3 M | 43 |
| n0526 | x100 | S3 | 1 out-of-map answers | 13.1 (15.9) | 4.41 | 116.3 M | 43 |
| n0526 | x100 | S5 | 1 out-of-map answers | 19.2 (25.6) | 4.46 | 116.3 M | 43 |
| k13 | own | S1 | 444 / 0 / 0 / 0 | 4.8 (5.5) | 0.09 | 1.1 M | nan |
| k13 | own | S2 | 442 / 0 / 0 / 0 | 4.9 (5.8) | 0.09 | 1.1 M | nan |
| k13 | own | S3 | 442 / 0 / 0 / 0 | 9.0 (9.6) | 0.09 | 1.1 M | nan |
| k13 | own | S5 | 443 / 0 / 0 / 0 | 9.0 (9.7) | 0.09 | 1.1 M | nan |
| k13 | 10 | S1 | 429 / 0 / 0 / 0 | 6.1 (7.6) | 0.63 | 8.6 M | 32 |
| k13 | 10 | S2 | 426 / 0 / 0 / 0 | 6.7 (9.2) | 0.63 | 8.6 M | 32 |
| k13 | 10 | S3 | 438 / 0 / 0 / 0 | 9.6 (10.3) | 0.63 | 8.6 M | 32 |
| k13 | 10 | S5 | 439 / 0 / 0 / 0 | 10.0 (11.3) | 0.63 | 8.6 M | 32 |
| k13 | 30 | S1 | 425 / 0 / 0 / 0 | 7.5 (9.0) | 1.04 | 25.7 M | 31 |
| k13 | 30 | S2 | 426 / 0 / 0 / 0 | 9.0 (11.9) | 1.06 | 25.7 M | 31 |
| k13 | 30 | S3 | 428 / 0 / 0 / 0 | 10.3 (11.1) | 1.03 | 25.7 M | 32 |
| k13 | 30 | S5 | 433 / 0 / 0 / 0 | 11.7 (13.5) | 1.03 | 25.7 M | 32 |
| k13 | 100 | S1 | 418 / 0 / 0 / 0 | 9.4 (11.0) | 3.30 | 85.3 M | 31 |
| k13 | 100 | S2 | 415 / 0 / 0 / 0 | 12.2 (15.8) | 3.35 | 85.3 M | 31 |
| k13 | 100 | S3 | 422 / 0 / 0 / 0 | 11.5 (12.9) | 3.26 | 85.3 M | 31 |
| k13 | 100 | S5 | 423 / 0 / 0 / 0 | 14.1 (17.4) | 3.29 | 85.3 M | 31 |
| k13 | x100 | S1 | 0 out-of-map answers | 9.3 (11.0) | 3.26 | 84.2 M | 31 |
| k13 | x100 | S2 | 0 out-of-map answers | 12.2 (15.8) | 3.30 | 84.2 M | 31 |
| k13 | x100 | S3 | 0 out-of-map answers | 11.5 (12.9) | 3.22 | 84.2 M | 31 |
| k13 | x100 | S5 | 0 out-of-map answers | 13.9 (17.1) | 3.25 | 84.2 M | 31 |

300 km: not run (the 300 km map was deleted, see 4b.1; its mirrored parts also need codes with the mirror and the
placement yaw: a new extraction of about 200 km).

**False answers out of map:** on n0526 x100, S3 and S5 each give 1 out-of-map answer under rule A; S1 and S2 give 0;
k13 x100 gives 0 for all four. So rule A with the own-map statistics is not free of false answers for the code designs
on the 100 km out-of-map map. This must be checked before the code is taken (own-map statistics of a design with the
test may be too low for a map without the place: the test removes the chance votes of the own map more than those of
the distractor parts).

Reading:
- **At the same time per query the code adds answers from 30 km on (NCLT) and from 10 km on (KITTI).** NCLT at 100 km:
  S3 705 against S1 691 (13.0 against 12.8 ms), S5 723 against S2 704 (19.2 ms both). At 30 km S5 742 against S2 735
  and faster (12.8 against 14.1 ms). KITTI 13 at 100 km: S3 422 against S1 418 (+2.1 ms), S5 423 against S2 415 (+1.9
  ms); at 10 km +9 and +13.
- **On the small NCLT maps the code costs answers** (own map S3 766 / S5 748 against 778; 10 km 755 / 749 against 758 /
  763): with the test the own-map statistics give higher levels of rule A. KITTI is level on its own map but pays
  4 ms for the query codes.
- Memory: no difference on the GPU (NCLT 100 km 4.58 against 4.58 GB with stored descriptors); the code adds 4 B per
  landmark, 0.12 MB per km (31 k landmarks per km), 0.3% of the 44 MB per km of the map.
- **Recommendation: not yet.** The code adds answers at the same time per query from 30 km on (S5 at the time of S2, or
  S3 at the time of S1), but it gives 1 out-of-map answer on n0526 x100 under rule A where the designs without the code
  give none. Take it only after rule A is made safe for it (for example statistics of the map-only step against a
  joint map without the own place); leave it off for a single drive's own map. The 4 bytes per landmark cost nothing that matters; the time cost is the query codes
  (3.2 ms NCLT, 4.4 ms KITTI, half of them the PyTorch ground grid and pair search).
- Fixed quota of 256 per sub-cell without stored descriptors (the scaling agent's final form, about 50% more engine
  time, 1,000 km in 4.59 GB): the code test does not depend on the stored descriptors (it reads the map triples and
  the codes), so the same answers are expected with that table; not measured here.

### 4b.3 Why the shape code added an out-of-map answer (task A, 2026-12-09; n0526, development)

The two answers on n0526 x100 (`scripts/selectivity/taskA.py`; codes in the joint-map frame):

| Query | Design | count / lead of the answer | rule A levels (count / lead) | same query, no code (256 / 512): count / lead |
|---|---|---|---|---|
| frame 22668 | 512 + code <= 24 | 30.0 / 21.1 | 29.5 / 16.4 | 12.5 / 2.6 and 9.6 / 0.9 (levels 27.0 / 16.1 and 27.9 / 16.2) |
| frame 21092 | 2,048 + code <= 24 | 30.4 / 22.5 | 30.2 / 17.3 | 6.5 / 0.4 and 4.6 / 0.6 |

Both answers lie at one distractor place (joint-map x about 70.5-71.3 km, y 6.3 km). The answering place is the first
stored group of the code design and is not among the 10 stored groups of any design without the code (frame 22668: not in
256, 512 or 2,048 + code; frame 21092: not in 256, 512 or 512 + code).

Test of the causes: "256 per sub-cell + code <= 24" reads the same sub-cell entries as the design without the code
and keeps a subset of its candidates.

| Design (n0526) | statistics of rule A (levels) | own: found / near / wrong / distractor | 100 km | x100: out-of-map answers |
|---|---|---|---|---|
| 256, no code | own (27.0 / 16.1) | 778 / 0 / 0 / 0 | 691 / 0 / 0 / 0 | 0 |
| 256 + code | own (29.1 / 16.0) | 759 / 0 / 0 / 0 | 669 / 2 / 0 / 0 | **2** |
| 256 + code | of 256 without code (27.0 / 16.1) | 782 / 1 / 0 / 0 | 684 / 3 / 0 / 0 | **3** |
| 256 + code | the larger of both levels | 759 / 0 / 0 / 0 | 669 / 2 / 0 / 0 | **2** |
| 512 + code | own; larger of own and of 512 | 766 / 0 / 0 / 0 | 705 / 0 / 0 / 0 | **1** |
| 2,048 + code | own; larger of own and of 512 | 748 / 0 / 0 / 0 | 723 / 0 / 0 / 0 | **1** |
| 256 + code, level 1e-4 | own (36.6 / 21.6) | 657 / 0 / 0 / 0 | 579 / 0 / 0 / 0 | 0 |
| 512 + code, level 1e-4 | own (37.1 / 22.0) | 661 / 0 / 0 / 0 | 604 / 0 / 0 / 0 | 0 |
| 2,048 + code, level 1e-4 | own (37.8 / 23.3) | 647 / 0 / 0 / 0 | 616 / 0 / 0 / 0 | 0 |
| 256, no code, level 1e-4 | own (33.5 / 21.7) | 707 / 0 / 0 / 0 | 630 / 0 / 0 / 0 | 0 |

- Cause (1), lower thresholds, is refuted: the levels with the code are higher (29.1-30.2 against 27.0-27.9).
- Cause (2), more entries read, is refuted: the subset design (256 + code) gives the out-of-map answers too (2).
- Cause (3) holds: with fewer candidates another pose enters the 5 candidates of the count check.

How the code can add an answer: the code test removes chance votes, so the vote list is no longer filled by random
poses, and a look-alike place whose triples agree in geometry and in shape rises into the 5 candidates of the count
check. The count check does not use the code; it counts the landmarks at the pose, and a look-alike place has as many
as a weak true place (30.0 against a level of 29.5). The own-map statistics of rule A cannot see look-alike places of
other maps, so the code lets the count check meet places it was not calibrated for.

Simplest safe forms tested: the larger of the two levels does not help (the code levels are already the larger). A
level of 1e-4 removes the out-of-map answers but costs more answers than the code brings (2,048 + code 616 at 100 km
against 691 for 256 without code at 1e-3). **Verdict: the code does not enter the design.**

## 5. Changes to the tuple hash and the engine (record)

- Tuple hash (descriptor, radius, map triples, stop list): **no change**.
- New, off by default: `landmarks/wall_edges.py` (front-end), `landmarks/shape_code.py` (front-end attribute),
  `gpu/attr_filter.py` (candidate test), `TripleBackend.set_attr` / `query_attr` / result key `candidates_kept`,
  `ours_gpu` option `attr_filter`. With the option off, `run_compact` runs the lookup with the cap as before (the
  lookup timing mark stays after the candidate count).
- Merged: branch `scale-lookup` (commit cc64f73), for its bench script; its options are off by default. Its bench got
  the variant keys `code=K`, `type` and the options `--runs`, `--codes`; its evaluation writes `eval.json` next to the
  runs folder given by `--runs`.
- Not combined: the option `attr_filter` with the anytime loop of `scale-lookup` (the query attributes are cleared
  after the first back-end run).

## 6. Caveats

- The ORACLE labels use a 1.0 m radius per landmark; true candidates with one landmark pair farther than 1 m count as
  chance.
- The attribute factors of KITTI 13 are the smallest because its map is 0.6 km long (chance candidates at the same
  place); on the joint maps the measured code factor (13.8 at 100 km) is in the range of NCLT and MulRan.
- Query codes: PyTorch 4-11 ms per query, with the CUDA kernel of the bank part 3.2-4.4 ms (section 4.5).
- The wall-edge GPU times (94-136 ms) were measured with other agents on the GPU, PyTorch with Python loops.
- MulRan across sessions (Riverside01 -> 03) could not be labelled (the stored ground truth of the two sessions does
  not align); Riverside03 alone was used.
- One bench query set (k13, 400 queries); NCLT was not run on the size bench (its distractor parts need codes with the
  NCLT values: a second extraction of about 100 km).
