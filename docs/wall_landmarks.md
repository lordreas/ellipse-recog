# Wall landmarks in place of the top-view corners (2026-12-07, development data only)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Branch `wall-landmarks` (from `tuple-selectivity`). Question of the user: the top-view corners of method U (Harris
corners of two top-view occupancy images) are ad hoc. Can the 3-D wall landmarks of docs/tuple_selectivity.md task 3
(the vertical edge where two wall planes meet, and the ends of wall segments) replace them? Verdict at the end.

Data: KITTI 13 (query set `k13` of the size bench), NCLT 2012-05-26 against the 2012-01-15 map (`n0526`), Oxford
Spires tuning sequences of Christ Church, Keble College and Observatory Quarter (Keble 03 -> 02 and Christ Church
03 -> 02 in task 1). No test sequence as query, no Spires validation sequence, no Bodleian, no locked site. Test
sequences appear only as distractor map content (MulRan DCC01 in the 10 km step of task 3). Ground truth is read only
by the map builder, the evaluation and the ORACLE rows.

Code: `scripts/wall_landmarks/` (`wl.py`: k13 and n0526; `spires_w.py`: Spires; `run_task*.sh`), front-end
`src/ellipse_recog/landmarks/objects_walls.py`, configs `configs/wall_landmarks/w.toml`. Outputs:
`data/work/demos/wall_landmarks/` of the main checkout (`eval.json`, `spires/score.json`, `keypoints/`).

## What was changed (all new behaviour is off by default)

| Change | Where | Default |
|---|---|---|
| Wall-pixel rule without voxel normals: option `wall_rule = "span"` (keys `min_span`, `min_levels`, `level`, `dir_radius`, `max_lin`) | `landmarks/wall_edges.py` | `"normals"` (the rule of task 3, unchanged; the new keys are stored only with the option on) |
| Extractor kind `objects_walls`: U's landmarks (read from U's landmark cache) with the top-view corners replaced by wall landmarks (tag 1), or added as a third type (`keep_corners`, tag 2) | `landmarks/objects_walls.py` (new) | not used by any frozen method |
| Engine option `extra.drop_tag`: query triples whose three landmarks all have this tag are not looked up | `core/engine.py` (EXTRA), `gpu/backend_tri.py` (`_scale_select`), `methods/ours_gpu.py` | None |
| Map selection key `map_select.drop_tag`: map triples of this tag only are removed before the stop list | `methods/ours_engine.py` (`build_engine`) | absent (the cache key changes only when it is set) |
| Bench options `--wv`, `--out`, `--no-time` | `scripts/selectivity/kp_bench.py` | the old run is unchanged |

Tuple hash: **no change** (descriptor, radius, lookup and vote as U). The tests of the touched modules pass with the
options off (`tests/test_map_select.py`, `test_gpu_scale.py`, `test_gpu_triples.py`, `test_engine.py`,
`test_tag_weight.py`, `test_ours_options.py`).

Variants (one engine, `ours_gpu_tri_comb` with `engine.groups` 50, lmrule test2, member_cap 65536 as the size bench):

- **U**: objects (tag 0) + top-view corners (tag 1); configs/lidar_benchmarks/unified.toml.
- **W**: objects (tag 0, the same objects as U) + wall edges + wall ends (tag 1). Wall values: KITTI and Spires the
  values of task 3 (`wallends`: normals rule, end tolerance 1.5 m, normals within 25 deg, segments 0.8 m or more);
  NCLT the span rule of task 1 with `min_span` 1.0 m (variant s10). **W2**: W with the denser NCLT values s07L6.
- **W+** (task 4): objects + top-view corners + wall landmarks (tags 0, 1, 2), no triple made of corners only (map and
  query, the two `drop_tag` options). The stop list (20%) is applied after the corner-only triples are removed.

## 1. Wall landmarks for sparse scanners (task 1)

Why the rule of task 3 fails on NCLT: a wall voxel needs a flat normal from the voxel centres of its 0.75 m block, and
the 32 rings of the HDL-32E often leave too few voxels in a block (task 3: 9 wall landmarks per NCLT scan, most
scans none).

New wall-pixel rule (option `wall_rule = "span"`, no voxel normals): a top-view pixel (0.3 m) is a wall pixel when its
points (0.3-6 m above the local ground) span at least `min_span` of height and fill at least 3 height bins of 0.15 m.
The pixel direction is the principal axis of the wall pixels in its 5 x 5 window (top view); pixels whose window is not
line-like (smaller eigenvalue above 0.25 times the larger) are dropped; the pixel normal is the perpendicular, turned
toward the sensor. Segments, edges and ends as in task 3 (segments split where the normal turns by more than 25 deg).
A vertical column of a wall gets one point per ring, so the rule works with 32 rings.

Bench `kp_bench.py` (150 single scans per set, map = the 2 m keyframes within 60 m, chance at 20 wrong poses; the
measures of docs/tuple_selectivity.md section 3). All wall variants = edges + ends. Variant names: s = span rule with
`min_span` 1.0 / 1.5 / 0.7 m; L6 = segments of 0.6 m or more and 3 pixels; p2 = pixel 0.2 m; l4 = `max_lin` 0.4.
`wallends` = the normals rule of task 3.

| Set | Detector | landmarks per scan (median / mean) | 0.3 m: found % / chance % / ratio | 0.5 m | 1.0 m | error (m) |
|---|---|---|---|---|---|---|
| NCLT 2012-05-26 | objects | 46 / 46.2 | 12.1 / 0.30 / 40.6 | 28.9 / 1.23 / 23.6 | 58.1 / 6.29 / 9.2 | 0.50 |
| | top-view corners | 158 / 167.2 | 21.0 / 2.12 / 9.9 | 54.3 / 7.68 / **7.1** | 86.0 / 21.77 / 3.9 | 0.43 |
| | wallends (normals) | 0 / 9.2 | 23.8 / 0.67 / 35.5 | 52.4 / 2.52 / 20.8 | 79.3 / 9.71 / 8.2 | 0.41 |
| | s10 (used in W) | 15 / 16.2 | 16.0 / 0.69 / 23.2 | 41.1 / 2.55 / 16.1 | 69.3 / 9.82 / 7.1 | 0.44 |
| | s15 | 0 / 12.2 | 15.2 / 0.60 / 25.5 | 38.1 / 2.33 / 16.3 | 67.8 / 9.00 / 7.5 | 0.46 |
| | s10L6 | 27 / 26.0 | 15.4 / 0.84 / 18.4 | 40.8 / 3.14 / 13.0 | 72.3 / 11.70 / 6.2 | 0.46 |
| | s07L6 (used in W2) | **30** / 29.0 | 16.3 / 0.88 / 18.5 | 43.2 / 3.30 / **13.1** | 75.1 / 12.35 / 6.1 | 0.45 |
| | s10p2 | 20 / 20.0 | 17.5 / 0.71 / 24.8 | 42.8 / 2.69 / 15.9 | 71.9 / 9.89 / 7.3 | 0.44 |
| | s10L6l4 | 54 / 53.6 | 17.6 / 1.45 / 12.1 | 49.1 / 5.42 / 9.1 | 83.7 / 16.83 / 5.0 | 0.45 |
| KITTI 13 | objects | 110 / 116.1 | 51.4 / 0.27 / 188.7 | 72.4 / 1.17 / 61.9 | 85.6 / 6.65 / 12.9 | 0.26 |
| | top-view corners | 268 / 275.8 | 53.6 / 1.29 / 41.7 | 75.6 / 5.22 / **14.5** | 89.6 / 20.95 / 4.3 | 0.25 |
| | wallends (normals, used in W) | **48** / 45.9 | 45.7 / 0.36 / 125.6 | 70.7 / 1.47 / **48.2** | 85.3 / 7.24 / 11.8 | 0.29 |
| | s10 | 53 / 50.4 | 41.2 / 0.40 / 104.2 | 65.4 / 1.62 / 40.4 | 82.0 / 7.92 / 10.4 | 0.30 |
| | s15 | 34 / 28.6 | 37.2 / 0.22 / 166.9 | 58.8 / 0.98 / 60.0 | 76.5 / 4.98 / 15.4 | 0.31 |
| | s10L6 | 64 / 66.3 | 41.3 / 0.46 / 90.1 | 67.2 / 1.88 / 35.8 | 83.8 / 8.93 / 9.4 | 0.30 |
| | s07L6 | 84 / 87.3 | 41.4 / 0.59 / 70.1 | 66.9 / 2.50 / 26.7 | 83.5 / 11.75 / 7.1 | 0.30 |
| | s10p2 | 63 / 60.0 | 45.8 / 0.42 / 109.5 | 69.2 / 1.74 / 39.9 | 84.6 / 8.02 / 10.5 | 0.28 |
| | s10L6l4 | 84 / 80.7 | 40.2 / 0.53 / 75.9 | 68.4 / 2.23 / 30.7 | 85.8 / 10.21 / 8.4 | 0.31 |
| Spires Keble 03 -> 02 | objects | 22 / 22.0 | 29.7 / 0.14 / 209.5 | 45.2 / 0.58 / 78.2 | 63.8 / 3.35 / 19.0 | 0.32 |
| | top-view corners | 60 / 59.1 | 55.9 / 1.10 / 50.7 | 74.6 / 3.48 / **21.4** | 90.5 / 12.46 / 7.3 | 0.23 |
| | wallends (normals, used in W) | 19 / 19.5 | 54.0 / 0.75 / 72.2 | 74.9 / 2.47 / 30.4 | 89.9 / 8.31 / 10.8 | 0.25 |
| | s10 | 34 / 30.9 | 48.9 / 0.82 / 59.9 | 79.4 / 2.54 / 31.2 | 93.8 / 8.24 / 11.4 | 0.29 |
| | s15 | 32 / 28.2 | 50.9 / 0.76 / 67.0 | 82.5 / 2.46 / 33.5 | 95.3 / 7.79 / 12.2 | 0.28 |
| | s10L6 | 42 / 40.3 | 48.1 / 0.92 / 52.2 | 80.8 / 2.96 / 27.3 | 95.1 / 8.94 / 10.6 | 0.30 |
| | s07L6 | 45 / 43.3 | 47.6 / 1.00 / 47.5 | 81.0 / 3.17 / 25.6 | 94.7 / 9.36 / 10.1 | 0.30 |
| | s10p2 | 32 / 28.6 | 52.6 / 0.84 / 62.4 | 82.1 / 2.84 / 28.9 | 94.2 / 8.62 / 10.9 | 0.28 |
| | s10L6l4 | 41 / 39.1 | 45.7 / 0.94 / 48.5 | 79.4 / 3.06 / 26.0 | 94.8 / 9.28 / 10.2 | 0.31 |
| Spires Christ Church 03 -> 02 | objects | 32 / 32.4 | 34.6 / 1.10 / 31.4 | 56.6 / 4.25 / 13.3 | 79.3 / 16.77 / 4.7 | 0.34 |
| | top-view corners | 89 / 88.9 | 54.5 / 4.09 / 13.3 | 80.1 / 11.55 / **6.9** | 96.4 / 28.17 / 3.4 | 0.27 |
| | wallends (normals, used in W) | 18 / 22.2 | 51.8 / 1.05 / 49.6 | 74.8 / 3.46 / 21.6 | 91.1 / 12.32 / 7.4 | 0.27 |
| | s10 | 29 / 29.0 | 43.9 / 1.10 / 40.0 | 72.6 / 3.65 / 19.9 | 92.2 / 12.52 / 7.4 | 0.31 |
| | s15 | 24 / 22.3 | 42.4 / 0.88 / 48.1 | 71.9 / 2.97 / 24.2 | 91.8 / 10.37 / 8.9 | 0.32 |
| | s10L6 | 35 / 35.9 | 43.9 / 1.32 / 33.3 | 73.3 / 4.26 / 17.2 | 92.7 / 13.80 / 6.7 | 0.31 |
| | s07L6 | 40 / 40.6 | 42.2 / 1.46 / 28.9 | 71.5 / 4.75 / 15.1 | 89.8 / 14.97 / 6.0 | 0.31 |
| | s10p2 | 28 / 28.5 | 46.0 / 1.12 / 41.0 | 74.6 / 3.68 / 20.3 | 92.7 / 12.21 / 7.6 | 0.30 |
| | s10L6l4 | 30 / 32.7 | 36.1 / 1.20 / 30.1 | 64.6 / 4.03 / 16.0 | 87.7 / 13.63 / 6.4 | 0.35 |

Reading:
- **Target (30 or more per scan, ratio at 0.5 m at least 2 times the corners) not reached on NCLT.** The span rule
  makes wall landmarks on NCLT (15-54 per scan against 0-9 with the normals rule), but count and ratio trade against
  each other: s10 has 2.3 times the corner ratio with 15 per scan; s07L6 has 30 per scan with 1.85 times; s10L6l4 has
  54 per scan with 1.3 times. No variant has both.
- KITTI 13: the target is met by the normals rule of task 3 (48 per scan, 3.3 times the corner ratio) and by s10,
  s15, s10L6 and s10p2. Spires (single scans of the hand-held scanner): the span rule gives more landmarks than the
  normals rule (Keble 32-45 against 19, Christ Church 24-40 against 18) at 1.2-1.6 (Keble) and 2.2-3.5 times
  (Christ Church) the corner ratio; the target holds at Christ Church for s10L6 and s07L6, at Keble for none.
- Speed was not measured (not a task tonight). In a short test on six scans on the shared GPU both rules took about
  10-70 ms per scan.
- Edges alone stay rare with every rule (1-4 per scan); the count comes from the segment ends.

## 2. End to end: U against W (task 2)

Protocol. k13: KITTI 13 in the stage-1 form of the size bench (map = 2 m keyframes of frames 0-1416, 1,000 queries
over frames 1617-3280, 390 with a map frame within 5 m). n0526: 1,000 NCLT 2012-05-26 queries (one per metre, evenly
spread) against the 2 m keyframes of 2012-01-15 (901 within 5 m). Spires: the U protocol of docs/unified_method.md
(1 s submaps of the tuning sequences, 1,294 queries, against the TLS map of virtual 1 s submaps on the 5 m grid; control
2,588 = every query against the two other sites' maps).

Decision. The runs store the test2 score and lead of every query (theta and delta off); the pair (theta, delta) is set
after the run with the policy of U's freeze (`u_freeze.py`, docs/spires_tls_bench.md 19.0): for each delta of 0, 1, 2,
3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 80, theta = largest negative score with that lead + 2; the delta with the most
found answers (ties: the larger delta). Negatives = wrong answers (beyond 15 m) and control answers. U's frozen pairs
were set on the full development sets (KITTI: 13,679 loop-closure queries; NCLT: 2012-05-26 and 08-20 with the KITTI 00
map as control). That control map is a test sequence, so here the pair is set **again for U and for W on the same
sets**: k13 + 500 control queries of KITTI 15 against the k13 map (U's control sequence of KITTI 13); n0526 + 500 of
its queries against the k13 map (a map without NCLT); Spires as in U (form B + both controls). U's frozen pair is
reported as a second row. When no negative reaches the lead, theta is the margin 2 alone.

Forms: (a) the papers' rule, queries with a map frame within 5 m: right by place (5 m) / by pose (2 m, 5 deg), wrong
= answer beyond 5 m; (b) all queries: found (2 m, 5 deg) / near / wrong (beyond 15 m), c = control answers. Recall at
100% precision: score swept over the queries whose lead reaches delta; (a) over the positives, (b) over all queries
with control answers as false. Times: median engine + decision per query (landmarks cached; the GPU was shared with
other agents' jobs, so times are indicative only).

### 2.1 Landmarks, map, work per query, ORACLE diagnosis

| Set | Variant | landmarks per query (median) | map landmarks | landmark map (13 B per landmark: xyz float32 + tag) | + views (4 B per observation) | map triples | candidates per query (median) | map tuples read per query (median) | ORACLE: true place first / in top 10 of the stored groups | ORACLE: votes of the true group / best false group (median) | engine + decision ms (median, indicative) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k13 | U | 400 | 29,722 | 0.39 MB | 0.68 MB | 1.08 M | 189,103 | 8.3 M | 99.5% / 99.5% | 635 / 82 | 59 |
| k13 | W | 163 | 14,074 | 0.18 MB | 0.29 MB | 0.68 M | 75,405 | 4.7 M | 100.0% / 100.0% | 400 / 27 | 55 |
| k13 | W+ | 443 | 33,931 | 0.44 MB | 0.76 MB | 0.80 M | 144,900 | 6.3 M | 99.5% / 99.5% | 612 / 102 | 51 |
| n0526 | U | 217 | 119,396 | 1.55 MB | 2.32 MB | 4.56 M | 1,653,554 | 72.7 M | 95.1% / 95.7% | 563 / 195 | 108 |
| n0526 | W | 62 | 44,807 | 0.58 MB | 0.66 MB | 1.72 M | 49,276 | 3.9 M | 84.9% / 87.6% | 82 / 23 | 43 |
| n0526 | W2 (NCLT wall values s07L6) | 77 | 54,572 | 0.71 MB | 0.82 MB | 2.18 M | 152,399 | 8.7 M | 83.9% / 86.6% | 120 / 46 | 62 |
| n0526 | W+ | 232 | 132,986 | 1.73 MB | 2.54 MB | 2.79 M | 428,768 | 25.4 M | 89.9% / 90.3% | 296 / 130 | 69 |
| Spires (3 sites) | U | 174 | 18,749 | 0.24 MB | 0.34 MB | 0.78 M | 67,768 | - | 78.6% / 80.8% | 139 / 48 | 53 |
| Spires (3 sites) | W | 100 | 15,474 | 0.20 MB | 0.29 MB | 0.68 M | 37,384 | - | 73.3% / 76.7% | 89 / 47 | 46 |
| Spires (3 sites) | W+ | 230 | 23,735 | 0.31 MB | 0.45 MB | 0.80 M | 54,394 | 2.6 M | 76.3% / 79.4% | 109 / 63 | 59 |

ORACLE: the true place = the first stored group within 5 m of the true position (position only); the false group =
the group with the most votes beyond 15 m. Candidates = all candidates of the lookup (true ones are a few hundred at
most, so this is the chance count). Map tuples read = the counter of the size bench (`examined`); the Spires runs of U
and W did not switch the counter on (-). Map numbers of Spires: the sum of the three site maps. The query landmarks of
W on Spires: 46 objects + 56 wall landmarks (median); U: 46 objects + 128 corners.

### 2.2 Answers

| Set | Variant | pair (theta, delta) set here | (a) place / pose of positives (wrong) | (b) found / near / wrong, c | recall at 100% precision (a) / (b) % | U's frozen pair: (b) found / near / wrong, c |
|---|---|---|---|---|---|---|
| k13 | U | (2, 25) | 388 / 388 of 390 (0) | 443 / 0 / 0, c 0 | 99.5 / 44.3 | (41.75, 25): 441 / 0 / 0, c 0 |
| k13 | W | (2, 12) | 390 / 390 of 390 (0) | **457** / 0 / 0, c 0 | 100.0 / 45.7 | (41.75, 25): 418 / 0 / 0, c 0 |
| k13 | W+ | (44.875, 25) | 388 / 388 of 390 (0) | 427 / 0 / 0, c 0 | 99.5 / 42.7 | (41.75, 25): 427 / 0 / 1, c 0 |
| n0526 | U | (19.5, 8) | 830 / 829 of 901 (0) | **866** / 1 / 0, c 0 | 93.1 / 87.0 | (27.75, 2): 796 / 0 / 0, c 1 |
| n0526 | W | (2, 8) | 412 / 411 of 901 (0) | 423 / 1 / 0, c 0 | 45.7 / 42.3 | (27.75, 2): 57 / 0 / 0, c 0 |
| n0526 | W2 (NCLT wall values s07L6) | (12.75, 5) | 504 / 503 of 901 (0) | 519 / 1 / 0, c 0 | 68.5 / 58.4 | (27.75, 2): 92 / 0 / 0, c 0 |
| n0526 | W+ | (2, 12) | 762 / 761 of 901 (0) | 797 / 1 / 0, c 0 | 84.6 / 79.7 | (27.75, 2): 750 / 1 / 0, c 0 |
| Spires | U | (18.75, 5) | every query in the map: pose 953 of 1,294 | **953** / 1 / 0, c 0 | - / 74.2 | (18.8, 5): 953 / 1 / 0, c 0 |
| Spires | W | (18.5, 3) | pose 795 of 1,294 | 795 / 0 / 0, c 0 | - / 64.6 | (18.8, 5): 786 / 0 / 0, c 0 |
| Spires | W+ | (21.75, 12) | pose 917 of 1,294 | 917 / 1 / 0, c 0 | - / 71.3 | (18.8, 5): 942 / 3 / **7**, c **2** |

Theta 2 = the margin alone: no wrong or control answer reached the lead delta (the calibration sets are small; the
pair would be stricter on the full development sets). U's pair set here gives U more answers than its frozen pair on
k13 and n0526 (443 against 441, 866 against 796), so the comparison U / W is made with the pairs set here.

Where W loses (Spires, U answers that W does not give: 188; W answers that U does not give: 30): by wall landmarks
per query, W answers 1 of the 117 queries with fewer than 20 wall landmarks (U: 70), 40 of 252 with 20-40 (U: 105),
and as many as U with 40 or more (754 against 778). By site: Christ Church 65 against 206, Keble 569 against 596,
Observatory Quarter 161 against 151. Per query (medians): k13 W 112 objects + 56 wall landmarks, U 112 + 277 corners;
n0526 W 47 objects + 13 wall landmarks, U 47 + 166 corners.

## 3. One size point: k13 with 10 km of distractors (task 3)

The size bench's step 10 (MulRan DCC01, 4.9 km, and NCLT 2012-01-15, first 5.1 km; car values, as the size bench).
For W the two parts were built again from the same keyframes (4,439 keyframes; wall landmarks extracted on the shared
GPU in 397 s + about 450 s, well under the 1.5 h limit). Same 1,000 queries, same pair as on the own map.

| Variant | map | map triples | map objects (landmarks) | candidates per query (median) | map tuples read per query (median) | ORACLE: true place first / in top 10 | ORACLE: votes true / best false group | (b) found / near / wrong (pair of the own map) | ms (indicative) |
|---|---|---|---|---|---|---|---|---|---|
| U | k13 own | 1.08 M | 29,722 | 189,103 | 8.3 M | 99.5% / 99.5% | 635 / 82 | 443 / 0 / 0 | 59 |
| U | k13 + 10 km | 8.61 M | 254,492 | 849,987 | 46.5 M | 99.2% / 99.2% | 635 / 114 | 432 / 0 / 0 | 100 |
| W | k13 own | 0.68 M | 14,074 | 75,405 | 4.7 M | 100.0% / 100.0% | 400 / 27 | 457 / 0 / 0 | 55 |
| W | k13 + 10 km | 5.27 M | 118,108 | 256,346 | 18.6 M | 100.0% / 100.0% | 400 / 29 | 456 / 0 / **1** | 69 |

At 10 km W has 3.3 times fewer candidates and 2.5 times fewer map tuples read than U, and its true group stays first
for every positive. The best false group grows from 27 to 29 votes for W and from 82 to 114 for U. The one wrong
answer of W at 10 km comes from theta = 2 (no negative on the small calibration set); U's frozen pair (41.75, 25)
gives W 0 wrong at 10 km (not in the table: same rows, stricter pair).

## 4. W+: objects + top-view corners + wall landmarks, no triple of corners only (task 4)

Run because W loses answers for lack of landmarks (section 2.2: on Spires W answers 41 of 369 queries with fewer than
40 wall landmarks per query, U 175; on n0526 W has 13 wall landmarks per query). Numbers in the tables of section 2
(rows W+). The corner-only triples removed from the maps: 5-18% (the three Spires sites), 27% (k13), 41% (n0526) of the
map triples before the stop list.

| Set | found (b), U / W / W+ | candidates per query, U / W / W+ | ORACLE true place first, U / W / W+ |
|---|---|---|---|
| k13 | 443 / **457** / 427 | 189,103 / 75,405 / 144,900 | 99.5 / 100.0 / 99.5% |
| n0526 | **866** / 423 (W2: 519) / 797 | 1,653,554 / 49,276 / 428,768 | 95.1 / 84.9 / 89.9% |
| Spires | **953** / 795 / 917 | 67,768 / 37,384 / 54,394 | 78.6 / 73.3 / 76.3% |

- W+ recovers most of what W loses on n0526 and Spires, but stays below U on all three sets (-4% to -8% found) and
  below W on k13. It cuts the candidates by 1.2 (Spires) to 3.9 times (n0526) against U, with 0 wrong and 0 control
  answers at its own pair.
- With U's frozen Spires pair (18.8, 5) W+ gives 7 wrong places and 2 control answers on Spires: the scores of W+ are
  not on U's scale, its own pair is stricter (21.75, 12).
- W+ changes two things at once (a third landmark type, and no corner-only triples). Which of the two costs the
  answers was not separated.

## Verdict

**Drop (do not replace the top-view corners, do not add the wall landmarks as a third type for now); keep the code as
options.** The one reason that decides it: a single scan holds too few wall landmarks outside dense streets (13 per
query on NCLT, fewer than 40 in 29% of the Spires queries), and the found answers follow the landmark count: W keeps
49% of U's answers on n0526 (60% with the denser NCLT values W2) and 83% on Spires.

What speaks for the wall landmarks:
- On KITTI (64 rings, streets) W is better than U in every column: 457 against 443 found, 0 wrong, 2.5 times fewer
  candidates, half the landmark map, true group first for every positive; at 10 km of distractors 3.3 times fewer
  candidates and 2.5 times fewer map tuples read, best false group 29 votes against 114.
- Per wall landmark the chance is lower than per corner (task 1, docs/tuple_selectivity.md task 3), and every variant
  with wall landmarks needs fewer candidates per query than U.

Why not the third type: W+ recovers most of the loss but stays below U on all three sets (-4% to -8% found). It is a
trade of answers for fewer candidates (1.2-3.9 times), not a better key point. If the size study needs that trade,
W+ (or W on 64-ring car data) is ready as options; a per-sensor choice of the landmark type would break the "one
method U" rule.

Not done: the span rule was not tuned further for NCLT (the count / ratio trade of section 1 holds for every value
tried); W+ was not split into its two changes; the 30 km size point was not run (10 km only); Spires times and map
tuples read of U and W were not counted (the counter was off in those runs).
