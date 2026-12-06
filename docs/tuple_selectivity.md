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

TASK3_RESULTS
