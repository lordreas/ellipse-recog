# Submaps on the query side and the map side

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "submap", night of 2026-11-17. Item S6 C of [scale_plan.md](scale_plan.md) and the user's decision D4:
the query may be a short submap of several scans with odometry; ablation scan to scan, scan to submap map,
submap to scan map, submap to submap. Frozen method: the triples `ours_engine_tri` with the decision without a
line (`decision = "nfa"`); the frozen line `count >= 24 + 0.13 N` is evaluated on the same groups. Choices are
made on Glen Shields validation only; Glen Shields test and the freeway are reported once.

Status (2026-11-18, 03:00): all five steps done: construction (section 1), choices on Glen Shields validation
(2), the 2 x 2 table on Glen Shields validation and test (3), the freeway report on a fixed subsample (4), the ICP
odometry in place of the oracle odometry on Glen Shields validation and the far carriageway (5); verdict in
section 6. Extra: the lead's local term of the bound on the rows with wrong answers; the cells on the kernel
methods (section 8).

## 1. Submap construction

Code: [src/ellipse_recog/submap/](../src/ellipse_recog/submap/__init__.py) (construction),
[methods/ours_submap.py](../src/ellipse_recog/methods/ours_submap.py) (map variants and the engine call),
[scripts/study/lidar_submap_run.py](../scripts/study/lidar_submap_run.py) (driver: the standard runner passes
one scan, so submap queries need their own loop; rows in the runner's format, report by `eval.runner.finalize`),
[configs/boreas/scale_submap.toml](../configs/boreas/scale_submap.toml), tests in
[tests/test_submap.py](../tests/test_submap.py). The engine is unchanged.

**Query submap.** The scans within `length` metres of travel before the query scan, at least `spacing` metres
apart, the query scan last. Frame: the query frame of the runner (the query scan at its reference time, the
paired camera time), so the answer is the pose of the last scan and the evaluation is unchanged.

**Undistortion.** Every scan is de-skewed to the middle of its sweep (point time 0; the point times of a Boreas
scan run from -52 to +52 ms around the scan stamp) with the body rate of the motion source, then moved with the
relative pose of that source into the frame of the query scan's sweep middle, then by the rigid motion of the
query scan's body rate from its sweep middle to the query reference time. For the query scan this composition
equals `Sequence.deskewed_scan` exactly (test `test_last_scan_of_oracle_submap_is_the_query_frame`, 1e-4 m; an
earlier scan of the submap lands on the same structure, median nearest-point distance below 0.15 m). The
de-skew runs on the GPU (`submap.build.deskew_torch`, the formula of `boreas.sequence.deskew`, checked against
it to 1e-9 m).

**Motion sources** ([motion.py](../src/ellipse_recog/submap/motion.py),
[odometry.py](../src/ellipse_recog/submap/odometry.py)):

- *oracle odometry*: relative poses and body rates of `applanix/lidar_poses.csv`. Ground truth is used only for
  the motion inside the submap, never for the place. An upper bound for any odometry.
- *ICP odometry* (no ground truth): KISS-ICP was not installed. Four agents share one environment tonight, and a
  change of `pyproject.toml` and `uv.lock` re-syncs it under them. The odometry uses `small_gicp` (already
  installed) with the KISS-ICP recipe: scan to local map (VGICP against a Gaussian voxel map of 1 m; scan points
  every 3rd, downsampled to 0.5 m), constant-velocity prediction, every scan de-skewed with the odometry's own
  velocity (relative pose to the neighbouring scan divided by the stamp difference). It runs backwards in time
  from the query scan (pose of the query scan = identity), so it needs no start position and stops at its own
  travelled distance (submap length + 10 m). The first pair is registered three times to give the query scan a
  velocity for its own de-skew.

**Drift of the ICP odometry** ([lidar_submap_odometry.py](../scripts/study/lidar_submap_odometry.py), all 523
Glen Shields validation queries, window 50 m; error of the relative pose scan to query scan against the pose
file, `data/work/demos/scale/submap/odometry_gs_val.csv`):

| Travel before the query | 5 m | 10 m | 20 m | 40 m |
|---|---|---|---|---|
| translation, median / p90 / largest | 0.023 / 0.050 / 0.148 m | 0.030 / 0.059 / 0.187 m | 0.046 / 0.081 / 0.286 m | 0.087 / 0.130 / 0.210 m |
| rotation, median / p90 / largest | 0.048 / 0.125 / 0.587 deg | 0.057 / 0.144 / 0.587 deg | 0.069 / 0.152 / 0.648 deg | 0.095 / 0.182 / 0.504 deg |

Freeway, far carriageway (FC subsample of section 4, 496 queries, 26 m/s median; only the scans within 40 m before
the query are on disk, so 337 windows reach 40 m): 0.028 / 0.076 / 0.50 m and 0.033 / 0.062 / 0.17 deg at 10 m,
0.042 / 0.116 / 0.70 m and 0.052 / 0.084 / 0.16 deg at 20 m, 0.076 / 0.152 / 0.67 m and 0.097 / 0.139 / 0.26 deg
at 40 m (median / p90 / largest); velocity error 0.17 m/s median, 1.1 m/s p99, 2.3 m/s largest
(`odometry_fw_fc.csv`).

Velocity of the query scan (its de-skew): error 0.14 m/s median, 0.32 m/s p90 (2% at the median speed of 7.6
m/s). One query is the first scan of its sequence: no scan before it, so its submap is the query scan alone, de-
skewed with zero velocity (error 9.2 m/s). Two earlier versions of the first registration failed: from zero
motion it locked at zero motion on 21 of the 109 E queries (off-route drive at 22-23 m/s; up to 22 m drift over
40 m); coarse to fine it still failed on 6 of 361 FC windows (26-32 m/s), because two scans de-skewed with zero
velocity (a sweep spans 3 m at 30 m/s) align best at a wrong shift on a freeway. Final rule
(`OdometryMotion._first_pair`): 25 motion hypotheses (none; 1.5, 3, 4.5 m in 8 horizontal directions), each
with both scans de-skewed with its own velocity and registered coarsely; the result with the most inliers that
agrees with its hypothesis within 1 m is refined. The tables are those of the final rule (no failure on Glen
Shields validation or FC).

**Two forms** ([build.py](../src/ellipse_recog/submap/build.py)):

- form (i) `points`: accumulate the de-skewed points, extract objects once;
- form (ii) `objects`: extract objects per scan (de-skewed to its sweep middle), move the centroids, merge them
  with `landmarks.map.merge` (merge radius 0.6 m; an object must be seen in `min_obs` = 2 scans of the submap,
  which also removes most moving vehicles).

Object extraction: `landmarks.objects_gpu.ObjectsGPU` with the frozen values (same voxels, clusters and float32
positions as the processor version). 10 accumulated scans (2.1 million points) take 13 ms, 29 scans 71 ms; the
processor version needs 16 s for 10 scans.

**Map side.** Map keyframes only (Glen Shields 2 m apart; freeway about 2.6 m, the only scans on disk there),
ground-truth map poses (the map builder may read them).

- form (i) `points` (`submap.build.MapWindows`): windows of `length` metres of keyframes, one window every
  `length / 2` metres (half overlap), points accumulated in the frame of the keyframe nearest the window centre,
  objects extracted once per window, moved into the map frame, merged over windows (0.6 m; an object must be
  seen in `map_min_obs` windows, 2 unless stated). One engine view per window.
- form (ii) `objects` (`submap.build.window_views`): the objects of the frozen scan map; one view per window:
  the objects seen by at least `min_obs` keyframes of the window.

Maps and engine caches: `data/work/demos/scale/submap/maps/<map split>/<name>-<key>/`; query objects:
`data/work/demos/scale/submap/query_objects/`; runs: `data/work/runs/scale-s-*`.

**Check of the driver.** Scan to scan through the driver (run `scale-s-val-scan-scan`) reproduces `noline-val`
exactly: 384 of 414 in-map queries found with the decision without a line (A 68, B 21, B2 21, C 200, D 74), 387
with the line, 0 wrong, 0 of 109 not-in-map queries answered. Its oracle numbers equal those of the map agent
(set A: 68% of the query objects within 0.8 m, 14.1% of the query triples with a true hit).

**Objects of the forms** (Glen Shields validation, 414 in-map queries, medians; table
`data/work/demos/scale/submap/tables/val_objects.csv`; voxels per object of form objects: the largest observation):

| Query | scans | objects | extent | voxels per object | objects before the merge |
|---|---|---|---|---|---|
| one scan | 1 | 187 | 1.59 m | 14 | |
| form points, 20 m, 2 m apart | 9 | 221 | 1.60 m | 14 | |
| form objects, 10 m, every scan | 13 | 468 | 1.64 m | 21 | 2,486 |
| form objects, 20 m, every scan | 25 | 882 | 1.62 m | 21 | 4,865 |
| form objects, 20 m, every scan, seen in 3 | 25 | 482 | 1.68 m | 27 | 4,865 |
| form objects, 20 m, 4 m apart | 5 | 135 | 1.75 m | 27 | 936 |
| form objects, 40 m, 4 m apart | 10 | 279 | 1.72 m | 26 | 1,815 |
| form objects, 40 m, 2 m apart | 18 | 566 | 1.67 m | 24 | 3,266 |

**Form points needs no other extractor values, and changing them does not help.** On 320 m of the map drive
([lidar_submap_objects.py](../scripts/study/lidar_submap_objects.py), windows of keyframes on the true poses), the
share of the objects of a window that reappear within 0.8 m in the window 10 m further is 30% for one scan, 32%
(10 m windows), 41% (20 m), 48% (40 m). With 20 m windows, a smaller link distance of the clustering (slope 0.006
instead of 0.012; or 0 with base 0.3 m), a larger footprint limit (8 m) or more points per object (12) give 41-44%;
smaller link distances split objects (315 to 1,175 objects per window). The frozen values stay. The accumulated
cloud joins neighbouring clusters that a single scan separates, so its objects are other objects than the
single-scan objects of the scan map: at the true pose only 48% of them (20 m, 2 m apart) lie within 0.8 m of a
scan-map object, against 61% for one scan.

## 2. Choices on Glen Shields validation

Map split `outbound`, `--split validation`, sets A, B, B2, C, D (414 in-map queries) and E (109 not in map).
Decision without a line; the frozen line is in the run files. No ICP in the choice runs (the 2 x 2 runs of
section 3 have it). Found = answered and within 2 m and 5 deg. obj 0.8 = median share of the query objects with
a map object within 0.8 m at the true pose; hit = share of all query triples with a true hit (definitions of
[scale_map.md](scale_map.md) section 1).

### 2.1 Query submap against the scan map

Runs `scale-s-val-scan-scan`, `scale-s-x-*-scan`; table `data/work/demos/scale/submap/tables/val_query.csv`.

| Query (length, spacing, form, scans that must see an object) | found, no line | found per set A/B/B2/C/D | found, line | wrong answers, no line / line | E answered | obj 0.8 | hit | true hits (median) | query objects | candidates | at query cap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one scan | 92.8% (384) | 68/21/21/200/74 | 387 | 0 / 0 | 0 / 0 | 61% | 11.2% | 143 | 187 | 43k | 96% |
| 5 m, 0 m, objects, 2 | 95.7% (396) | 68/21/20/209/78 | 392 | 1 / 0 | 1 / 0 | 66% | 14.5% | 180 | 250 | 49k | 98% |
| 10 m, 0 m, objects, 2 | 94.7% (392) | 68/21/21/204/78 | 388 | 0 / 0 | 0 / 0 | 62% | 11.5% | 147 | 468 | 55k | 99% |
| 20 m, 0 m, objects, 2 | 90.8% (376) | 66/21/21/192/76 | 372 | 0 / 0 | 0 / 0 | 57% | 8.2% | 106 | 882 | 62k | 99% |
| 40 m, 2 m, objects, 2 | 96.9% (401) | 69/21/21/209/81 | 400 | 0 / 0 | 0 / 0 | 66% | 10.1% | 133 | 566 | 50k | 99% |
| 10 m, 2 m, objects, 2 | 98.3% (407) | 69/21/21/213/83 | 401 | 0 / 0 | 0 / 0 | 76% | 18.0% | 242 | 147 | 52k | 93% |
| 20 m, 2 m, objects, 2 | 98.8% (409) | 69/21/21/214/84 | 404 | 1 / 0 | 1 / 0 | 70% | 14.4% | 195 | 286 | 48k | 98% |
| 20 m, 4 m, objects, 2 | 97.3% (403) | 69/21/21/209/83 | 401 | 0 / 0 | 0 / 0 | 78% | 19.7% | 284 | 134 | 52k | 90% |
| 40 m, 4 m, objects, 2 | 99.0% (410) | 69/21/21/213/86 | 407 | 0 / 0 | 0 / 0 | 74% | 14.7% | 201 | 279 | 44k | 97% |
| 20 m, 0 m, objects, 3 | 96.1% (398) | 68/21/21/206/82 | 396 | 0 / 0 | 0 / 0 | 66% | 12.1% | 154 | 482 | 55k | 99% |
| 40 m, 1 m, objects, 2 | 94.7% (392) | 67/21/21/206/77 | 391 | 1 / 0 | 0 / 0 | 60% | 7.3% | 92 | 964 | 57k | 99% |
| 60 m, 4 m, objects, 2 | 98.1% (406) | 69/21/21/209/86 | 403 | 0 / 0 | 0 / 0 | 73% | 12.5% | 162 | 420 | 43k | 97% |
| 80 m, 4 m, objects, 2 | 98.3% (407) | 69/21/21/210/86 | 402 | 0 / 0 | 0 / 0 | 72% | 11.6% | 146 | 556 | 40k | 97% |
| 30 m, 4 m, objects, 2 | 98.3% (407) | 69/21/21/211/85 | 400 | 0 / 0 | 0 / 0 | 76% | 17.0% | 236 | 204 | 46k | 97% |
| 40 m, 2 m, objects, 3 | 99.3% (411) | 69/21/21/214/86 | 409 | 0 / 0 | 0 / 0 | 81% | 17.2% | 243 | 253 | 47k | 97% |
| 40 m, 6 m, objects, 2 | 98.6% (408) | 69/21/21/211/86 | 400 | 0 / 0 | 0 / 0 | 79% | 18.1% | 258 | 173 | 44k | 96% |
| 40 m, 8 m, objects, 2 | 96.9% (401) | 68/21/21/206/85 | 388 | 0 / 0 | 0 / 0 | 83% | 22.2% | 324 | 113 | 55k | 78% |
| 60 m, 8 m, objects, 2 | 98.1% (406) | 68/21/21/210/86 | 398 | 0 / 0 | 0 / 0 | 81% | 18.1% | 256 | 190 | 43k | 94% |
| 20 m, 2 m, points | 87.0% (360) | 62/19/18/191/70 | 348 | 0 / 0 | 0 / 0 | 48% | 4.6% | 56 | 221 | 27k | 96% |
| 10 m, 2 m, points | 93.5% (387) | 69/21/20/201/76 | 373 | 0 / 0 | 0 / 0 | 53% | 6.7% | 86 | 214 | 29k | 96% |
| 40 m, 4 m, points | 84.8% (351) | 61/19/17/185/69 | 341 | 0 / 0 | 0 / 0 | 47% | 4.1% | 44 | 235 | 26k | 97% |
| 5 m, 1 m, points | 93.0% (385) | 69/21/19/205/71 | 375 | 0 / 0 | 0 / 0 | 54% | 7.5% | 96 | 204 | 31k | 95% |

Spacing 0 m = every scan (0.7-1 m apart at the speeds of Glen Shields). Wrong answers count near and wrong-place
answers of all sets, E included. "At query cap": share of the queries with 1,024 query triples.

Reading:

- **Form objects beats one scan; form points does not.** The best rows find 407-411 of 414 (98.3-99.3%) against
  384 (92.8%) for one scan, with the same scan map, the same engine and no wrong answer. Form points finds 385-387
  with 5-10 m and 351-360 with 20-40 m: its objects are other objects than those of the scan map (47-54% within 0.8
  m against 61%).
- **The spacing decides, not the length.** An object of form objects must be seen in 2 scans of the submap. With
  every scan (0.7-1 m apart) noise and fragments pass this test: 20 m gives 882 objects of which 57% match, and
  finds 376, fewer than one scan. With 4 m between the scans the merged objects match the scan map better than
  the objects of one scan (74-78% within 0.8 m against 61%) and 15-20% of the query triples have a true hit (one
  scan 11%). 40 m at 2 m with 3 scans per object (411) and 40 m at 4 m with 2 scans (410) are the same rule in
  other words: an object must be seen from points at least about 4 m apart. At 8 m the submap has too few scans
  (5) and loses objects (401).
- **Length: 30-80 m are equal (406-410); 10-20 m at 4 m have only 3-5 scans.** 20 m at 2 m finds 409 but answered
  one not-in-map query (wrong place, 27 of 270 objects matched, bound 10^-2.2, just below 10^-2): rejected.
- **The decision has a thinner margin on not-in-map queries.** One scan: no E query passes the ratio test (largest
  ratio 2.70); with submaps 1-2 of 109 E queries pass it (40 m at 4 m: 1, ratio 3.30) and are stopped by the bound
  alone (smallest log10 NFA of an E query -7.1 for 40 m at 4 m, -7.3 for one scan). 5 m every scan answered one E
  query (3 scans, 31 objects, 10 matched): with few scans the merge leaves fewer objects than one scan (median 64
  against 98 on E), and the bound with N = 31 is weak.
- The query cap acts on 97% of the submap queries (1,024 triples) as on 96% of the single scans; the candidate cap
  (400,000) never acts on in-map queries (at most 3.7% of E queries for 80 m).

**Choice (query): 40 m before the query, scans at least 4 m apart, form objects, an object seen in 2 scans of the
submap** (410 of 414, 0 wrong; frozen line 407). Of the two equal rows it needs half the scans (10 instead of
18), so half the downloads on the freeway and half the work per query.

### 2.2 Map submaps

Runs `scale-s-x-*m*`; table `data/work/demos/scale/submap/tables/val_map.csv`. Map size on the GPU per km of map
route (Glen Shields outbound: 4.48 km): the frozen scan map holds 380 MB, 84.8 MB per km.

| Map | Query | found, no line | found, line | wrong answers | E answered | obj 0.8 | hit | candidates | map objects | map triples | views | MB per km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| points, 20 m windows, seen in 2 windows | one scan | 70.5% (292) | 152 | 0 / 0 | 0 / 0 | 24% | 2.4% | 7k | 18,420 | 0.55 M | 446 | 16 |
| points, 20 m windows, seen in 1 window | one scan | 75.1% (311) | 274 | 0 / 0 | 0 / 0 | 39% | 2.7% | 13k | 48,904 | 1.16 M | 446 | 28 |
| points, 20 m windows, seen in 2 windows | points, 20 m, 2 m apart | 85.5% (354) | 256 | 0 / 0 | 0 / 0 | 29% | 4.1% | 4k | 18,420 | 0.55 M | 446 |  |
| points, 20 m windows, seen in 1 window | points, 20 m, 2 m apart | 87.9% (364) | 335 | 0 / 0 | 0 / 0 | 42% | 4.5% | 8k | 48,904 | 1.16 M | 446 | 28 |
| points, 40 m windows, seen in 1 window | points, 40 m, 4 m apart | 75.1% (311) | 255 | 0 / 0 | 0 / 0 | 31% | 2.2% | 4k | 29,879 | 0.60 M | 222 | 17 |
| points, 40 m windows, seen in 1 window | one scan | 58.5% (242) | 148 | 0 / 0 | 0 / 0 | 25% | 1.1% | 7k | 29,879 | 0.60 M | 222 | 17 |
| objects, 20 m windows, seen by 2 keyframes | one scan | 90.3% (374) | 353 | 2 / 0 | 0 / 0 | 55% | 4.7% | 15k | 56,550 | 1.96 M | 446 | 43 |
| objects, 20 m windows, seen by 1 keyframe | objects, 40 m, 4 m apart, 2 scans | 94.4% (391) | 389 | 1 / 1 | 0 / 0 | 74% | 6.7% | 15k | 68,699 | 2.93 M | 446 | 61 |
| objects, 20 m windows, seen by 1 keyframe | one scan | 77.5% (321) | 317 | 1 / 0 | 0 / 0 | 61% | 2.5% | 14k | 68,699 | 2.93 M | 446 | 61 |
| objects, 20 m windows, seen by 2 keyframes | objects, 40 m, 4 m apart, 2 scans | 98.6% (408) | 399 | 1 / 0 | 1 / 0 | 70% | 10.9% | 17k | 56,550 | 1.96 M | 446 | 43 |
| objects, 10 m windows, seen by 2 keyframes | objects, 40 m, 4 m apart, 2 scans | 98.6% (408) | 401 | 0 / 0 | 0 / 0 | 68% | 12.1% | 23k | 50,403 | 1.92 M | 894 | 42 |
| objects, 10 m windows, seen by 2 keyframes | one scan | 93.7% (388) | 361 | 0 / 0 | 0 / 0 | 53% | 7.8% | 21k | 50,403 | 1.92 M | 894 | 42 |
| objects, 40 m windows, seen by 2 keyframes | objects, 40 m, 4 m apart, 2 scans | 92.5% (383) | 380 | 0 / 0 | 0 / 0 | 72% | 6.1% | 10k | 61,351 | 1.78 M | 222 | 39 |
| objects, 40 m windows, seen by 2 keyframes | one scan | 73.9% (306) | 294 | 1 / 0 | 0 / 0 | 58% | 2.2% | 9k | 61,351 | 1.78 M | 222 | 39 |
| objects, 20 m windows, seen by 2 keyframes | objects, 20 m, 0 m apart, 2 scans | 89.6% (371) | 363 | 0 / 0 | 0 / 0 | 51% | 8.5% | 36k | 56,550 | 1.96 M | 446 | 43 |
| objects, 20 m windows, seen by 3 keyframes | objects, 40 m, 4 m apart, 2 scans | 97.3% (403) | 390 | 0 / 0 | 0 / 0 | 57% | 10.1% | 13k | 28,848 | 0.98 M | 446 | 24 |
| objects, 20 m windows, seen by 3 keyframes | one scan | 91.5% (379) | 331 | 0 / 0 | 0 / 0 | 42% | 5.9% | 11k | 28,848 | 0.98 M | 446 | 24 |
| objects, 40 m windows, seen by 3 keyframes | objects, 40 m, 4 m apart, 2 scans | 95.7% (396) | 385 | 0 / 0 | 0 / 0 | 61% | 9.1% | 10k | 33,407 | 1.04 M | 222 | 25 |
| objects, 40 m windows, seen by 3 keyframes | one scan | 85.3% (353) | 323 | 0 / 0 | 0 / 0 | 46% | 3.6% | 9k | 33,407 | 1.04 M | 222 | 25 |
| objects, 40 m windows, seen by 4 keyframes | objects, 40 m, 4 m apart, 2 scans | 96.9% (401) | 375 | 1 / 0 | 0 / 0 | 51% | 8.9% | 9k | 20,879 | 0.65 M | 222 | 18 |
| objects, 40 m windows, seen by 4 keyframes | one scan | 87.9% (364) | 305 | 0 / 0 | 0 / 0 | 37% | 4.3% | 7k | 20,879 | 0.65 M | 222 | 18 |
| objects, 20 m windows, seen by 4 keyframes | objects, 40 m, 4 m apart, 2 scans | 96.1% (398) | 363 | 0 / 0 | 0 / 0 | 45% | 7.2% | 7k | 17,192 | 0.53 M | 446 | 16 |
| objects, 40 m windows, seen by 5 keyframes | objects, 40 m, 4 m apart, 2 scans | 96.6% (400) | 364 | 0 / 0 | 0 / 0 | 43% | 7.7% | 6k | 14,318 | 0.43 M | 222 | 14 |
| objects, 80 m windows, seen by 4 keyframes | objects, 40 m, 4 m apart, 2 scans | 92.3% (382) | 369 | 0 / 0 | 0 / 0 | 55% | 6.5% | 6k | 23,616 | 0.66 M | 110 | 18 |
| objects, 80 m windows, seen by 6 keyframes | objects, 40 m, 4 m apart, 2 scans | 92.3% (382) | 345 | 0 / 0 | 0 / 0 | 41% | 6.5% | 5k | 12,518 | 0.35 M | 110 | 12 |
| objects, 20 m windows, seen by 4 keyframes | one scan | 88.4% (366) | 293 | 0 / 0 | 0 / 0 | 32% | 5.4% | 7k | 17,192 | 0.53 M | 446 | 16 |
| objects, 40 m windows, seen by 5 keyframes | one scan | 87.2% (361) | 273 | 1 / 0 | 0 / 0 | 31% | 4.5% | 6k | 14,318 | 0.43 M | 222 | 14 |
| objects, 80 m windows, seen by 4 keyframes | one scan | 80.0% (331) | 288 | 0 / 0 | 0 / 0 | 40% | 2.5% | 5k | 23,616 | 0.66 M | 110 | 18 |
| objects, 80 m windows, seen by 6 keyframes | one scan | 80.7% (334) | 254 | 0 / 0 | 0 / 0 | 29% | 3.2% | 4k | 12,518 | 0.35 M | 110 | 12 |

Windows have half overlap (one window every half length); keyframes are 2 m apart. "Seen by k keyframes": a
merged object of the scan map is in the view of a window if at least k keyframes of the window observed it; the
map keeps the objects of some view. Points windows: form (i), objects extracted once per window, merged over
windows.

Reading:

- **Form points on the map side fails** for both query kinds (292-364 of 414): the window objects reappear in
  the next window only for 41-48% (section 1), so a query object rarely meets the same window object.
- **Form objects (views of windows over the scan-map objects) shrinks the map without loss.** Fewer views give
  fewer and other triples: 10 m windows with 2 keyframes hold 1.92 M triples (46% of 4.18 M) and 42 MB per km
  (half); one-scan queries find 388 (scan map 384) and submap queries 408 (scan map 410), no wrong answer.
- **With submap queries the map can keep only stable objects.** Objects seen by 3 keyframes of a 20 m window:
  28,848 objects (42%), 0.98 M triples (23%), 24 MB per km (28%); submap queries still find 403, more than one
  scan on the scan map (384), no wrong answer; one-scan queries find 379. 40 m windows with 3 keyframes are worse
  at the same size (33,407 objects, 1.04 M triples; 396 and 353). With 4 keyframes of 40 m (20,879 objects, 0.65 M
  triples, 18 MB per km) submap queries find 401 with one near answer (0.65 m, 5.02 deg). The map oracle of the
  agent "map" found that the scan map cannot be thinned to stable objects for one-scan queries; a submap query
  is itself made of stable objects (seen from points 4 m apart), so it matches them.
- **The decision becomes less safe on some window maps.** 20 m windows with 2 keyframes answered one not-in-map
  query with a submap query (18 of 189 objects matched at a wrong place 20 km away, chance p = 0.006 in that map
  cell, log10 NFA -11): the a-contrario bound assumes independent objects, and a submap of stable roadside objects
  is not. The line rejects it. Near answers (0.3-1.3 m, 5.0-6.0 deg) appear on 20 m windows (1-2 per run).

**Choice (map): two operating points, both from this table.** (a) Half map: windows of 10 m, objects seen by 2
keyframes (no loss for either query kind). (b) Stable map: windows of 20 m, objects seen by 3 keyframes (28% of
the map in MB; small loss for one-scan queries, gain for submap queries). The 40 m windows with 3 keyframes were
chosen first and replaced by (b) before any test or freeway run, when the 20 m row arrived (it was queued behind
other jobs). Both are relative to the keyframe spacing of the map drive (2 m on Glen Shields, 2.6 m on the
freeway). Section 3 and the freeway report both.

**How far the map can shrink for submap queries** (rows with 4-6 keyframes): 40 m windows, objects seen by 5
keyframes: 14,318 objects (21%), 0.43 M triples (10%), 14 MB per km; submap queries find 400 (more than one scan on
the full map, 384), no wrong answer, but the frozen line finds only 364 there (the line was tuned for single
scans on the full map). 80 m windows lose (382 with 4 or 6 keyframes): one view per 40 m is too coarse for the
triples. These rows were not taken into section 3; they are the next step if the map must shrink further.

## 3. The 2 x 2 table on Glen Shields

Query: one scan, or the chosen submap (40 m, 4 m apart, form objects, oracle odometry). Map: the frozen scan map,
or the chosen window maps (objects of the scan map, one view per window: (a) 10 m windows, objects seen by 2
keyframes; (b) 20 m windows, objects seen by 3 keyframes). Runs `scale-s-val-2x2` (validation) and `scale-s-test-2x2` (test, 9 jobs), with the common ICP and the
oracle; table script `lidar_submap_table.py --two-by-two`; tables `val_2x2.csv`, `test_2x2.csv`. The first two test
jobs (sets A, B, B2) also ran the 40 m window map that (b) replaced; those rows are kept apart in
`data/work/runs/scale-s-test-2x2/extra_m40o3/` and are not in the tables.

### 3.1 Validation

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 92.2% (200) | 86.0% (74) | 92.8% (384) | 0 of 109 |
| submap to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 98.2% (213) | 100.0% (86) | 99.0% (410) | 0 of 109 |
| scan to window map 10 m, 2 keyframes | 100.0% (69) | 100.0% (21) | 95.2% (20) | 94.0% (204) | 86.0% (74) | 93.7% (388) | 0 of 109 |
| submap to window map 10 m, 2 keyframes | 98.6% (68) | 100.0% (21) | 100.0% (21) | 97.7% (212) | 100.0% (86) | 98.6% (408) | 0 of 109 |
| scan to window map 20 m, 3 keyframes | 98.6% (68) | 100.0% (21) | 95.2% (20) | 91.2% (198) | 83.7% (72) | 91.5% (379) | 0 of 109 |
| submap to window map 20 m, 3 keyframes | 98.6% (68) | 100.0% (21) | 100.0% (21) | 95.4% (207) | 100.0% (86) | 97.3% (403) | 0 of 109 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 93.5% (203) | 84.9% (73) | 93.5% (387) | 0 of 109 |
| submap to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 97.2% (211) | 100.0% (86) | 98.3% (407) | 0 of 109 |
| scan to window map 10 m, 2 keyframes | 100.0% (69) | 100.0% (21) | 95.2% (20) | 84.8% (184) | 77.9% (67) | 87.2% (361) | 0 of 109 |
| submap to window map 10 m, 2 keyframes | 97.1% (67) | 100.0% (21) | 100.0% (21) | 95.4% (207) | 98.8% (85) | 96.9% (401) | 0 of 109 |
| scan to window map 20 m, 3 keyframes | 95.7% (66) | 95.2% (20) | 95.2% (20) | 74.7% (162) | 73.3% (63) | 80.0% (331) | 0 of 109 |
| submap to window map 20 m, 3 keyframes | 97.1% (67) | 100.0% (21) | 100.0% (21) | 90.3% (196) | 98.8% (85) | 94.2% (390) | 0 of 109 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 384 / 377 | 61% | 11.2% | 143 | 187 | 1024 | 96% | 43k | 0% | 68,699 | 4.18 M | 85 |
| submap to scan map | 410 / 402 | 74% | 14.7% | 201 | 279 | 1024 | 97% | 44k | 0% | 68,699 | 4.18 M | 85 |
| scan to window map 10 m, 2 keyframes | 388 / 380 | 53% | 7.8% | 96 | 187 | 1024 | 96% | 21k | 0% | 50,403 | 1.92 M | 42 |
| submap to window map 10 m, 2 keyframes | 408 / 400 | 68% | 12.1% | 155 | 279 | 1024 | 97% | 23k | 0% | 50,403 | 1.92 M | 42 |
| scan to window map 20 m, 3 keyframes | 379 / 372 | 42% | 5.9% | 66 | 187 | 1024 | 96% | 11k | 0% | 28,848 | 0.98 M | 24 |
| submap to window map 20 m, 3 keyframes | 403 / 394 | 57% | 10.1% | 126 | 279 | 1024 | 97% | 13k | 0% | 28,848 | 0.98 M | 24 |

No wrong answer in any cell (decision without a line and line). The common ICP moves 7-9 right answers per cell
out of (2 m, 5 deg), all in set C (other seasons), as in the stored runs.

### 3.2 Test

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.6% (1523) | 99.6% (1275) | 99.7% (3816) | 0 of 615 |
| submap to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1528) [1 wrong] | 99.9% (1279) | 99.9% (3825) [1 wrong] | 0 of 615 |
| scan to window map 10 m, 2 keyframes | 100.0% (382) | 100.0% (318) | 99.7% (317) | 99.3% (1519) [1 wrong] | 99.1% (1268) [2 wrong] | 99.4% (3804) [3 wrong] | 0 of 615 |
| submap to window map 10 m, 2 keyframes | 100.0% (382) | 100.0% (318) | 100.0% (318) | 100.0% (1529) | 99.9% (1279) | 100.0% (3826) | 0 of 615 |
| scan to window map 20 m, 3 keyframes | 100.0% (382) | 100.0% (318) | 99.7% (317) | 98.4% (1505) | 98.4% (1260) [3 wrong] | 98.8% (3782) [3 wrong] | 0 of 615 |
| submap to window map 20 m, 3 keyframes | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1527) [1 wrong] | 99.8% (1277) | 99.9% (3822) [1 wrong] | 0 of 615 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1527) | 99.5% (1273) | 99.8% (3818) | 0 of 615 |
| submap to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1528) [1 wrong] | 100.0% (1280) | 100.0% (3826) [1 wrong] | 0 of 615 |
| scan to window map 10 m, 2 keyframes | 100.0% (382) | 100.0% (318) | 99.7% (317) | 99.1% (1516) | 98.8% (1264) | 99.2% (3797) | 0 of 615 |
| submap to window map 10 m, 2 keyframes | 100.0% (382) | 100.0% (318) | 100.0% (318) | 100.0% (1529) | 99.9% (1279) | 100.0% (3826) | 0 of 615 |
| scan to window map 20 m, 3 keyframes | 100.0% (382) | 100.0% (318) | 99.7% (317) | 95.9% (1467) | 96.2% (1231) | 97.1% (3715) | 0 of 615 |
| submap to window map 20 m, 3 keyframes | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1527) | 99.7% (1276) | 99.8% (3821) | 0 of 615 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 3816 / 3811 | 59% | 7.7% | 93 | 191 | 1024 | 100% | 22k | 0% | 68,699 | 4.18 M | 85 |
| submap to scan map | 3825 / 3821 | 71% | 12.9% | 177 | 301 | 1024 | 100% | 29k | 0% | 68,699 | 4.18 M | 85 |
| scan to window map 10 m, 2 keyframes | 3804 / 3802 | 53% | 5.3% | 61 | 191 | 1024 | 100% | 9k | 0% | 50,403 | 1.92 M | 42 |
| submap to window map 10 m, 2 keyframes | 3826 / 3821 | 67% | 10.6% | 136 | 301 | 1024 | 100% | 14k | 0% | 50,403 | 1.92 M | 42 |
| scan to window map 20 m, 3 keyframes | 3782 / 3780 | 45% | 4.1% | 44 | 191 | 1024 | 100% | 5k | 0% | 28,848 | 0.98 M | 24 |
| submap to window map 20 m, 3 keyframes | 3822 / 3818 | 59% | 9.3% | 114 | 301 | 1024 | 100% | 8k | 0% | 28,848 | 0.98 M | 24 |

All wrong answers on test are near answers at the right place (2.0-4.3 m or 6.4 deg; after the common ICP 0.02-0.07
m); no not-in-map query is answered. Scan to scan reproduces the stored offline check (3,816 of 3,827).

Reading: Glen Shields test is nearly saturated for one scan (99.7%), so the cells differ by at most 44 queries.
The submap keeps the map-size gain without loss: submap to the 10 m window map 3,826 (100.0%, no wrong answer),
to the 20 m window map 3,822 with 24% of the map triples. One scan on the 20 m window map loses 34 queries (C and
D, other seasons).

## Local term of the bound (variant)

Lead's request (engine option `nfa_local`, commit 9539876): the rows of section 2 with a wrong answer, rerun on Glen
Shields validation without ICP with `engine.extra.nfa_local = true` (driver option `--extra nfa_local=true`; the
method passes `engine.extra` through unchanged), plus the chosen row and the one-scan row. Without the term: the
stored runs of section 2 on the same 523 queries (same engine path; the term only adds to the bound). Runs
`scale-s-x-local-q`, `scale-s-x-local-m`; script [lidar_submap_local.py](../scripts/study/lidar_submap_local.py);
tables `val_local.csv`, `val_local_wrong.csv`. Wrong = near or wrong place, all sets.

| Query | Map | found without / with | wrong without / with | E answered without / with |
|---|---|---|---|---|
| one scan | scan map | 384 / 384 | 0 / 0 | 0 / 0 |
| 20 m, 2 m apart | scan map | 409 / 409 | 1 / 0 | 1 / 0 |
| 40 m, 1 m apart | scan map | 392 / 392 | 1 / 1 | 0 / 0 |
| 40 m, 4 m apart | scan map | 410 / 410 | 0 / 0 | 0 / 0 |
| 5 m, 0 m apart | scan map | 396 / 396 | 1 / 0 | 1 / 0 |
| one scan | 20 m windows, 1 keyframe | 321 / 321 | 1 / 1 | 0 / 0 |
| 40 m, 4 m apart | 20 m windows, 1 keyframe | 391 / 391 | 1 / 1 | 0 / 0 |
| one scan | 20 m windows, 2 keyframes | 374 / 374 | 2 / 2 | 0 / 0 |
| 40 m, 4 m apart | 20 m windows, 2 keyframes | 408 / 408 | 1 / 0 | 1 / 0 |
| one scan | 40 m windows, 2 keyframes | 306 / 306 | 1 / 1 | 0 / 0 |
| 40 m, 4 m apart | 40 m windows, 2 keyframes | 383 / 383 | 0 / 0 | 0 / 0 |
| one scan | 40 m windows, 4 keyframes | 364 / 364 | 0 / 0 | 0 / 0 |
| 40 m, 4 m apart | 40 m windows, 4 keyframes | 401 / 401 | 1 / 1 | 0 / 0 |

Every wrong answer of the rows (without the term), and what the term does:

| Query | Map | set | error | count / n | count_far | shift_max | log10 NFA without / with | answered with |
|---|---|---|---|---|---|---|---|---|
| 20 m, 2 m apart | scan map | E | 19.7 km | 27 / 270 | 6 | 25 | -2.2 / 0.2 | no |
| 40 m, 1 m apart | scan map | D | 0.77 m, 5.53 deg | 124 / 978 | 25 | 69 | -14.6 / -9.5 | yes |
| 40 m, 4 m apart | 20 m windows, 1 keyframe | C | 1.26 m, 5.23 deg | 54 / 217 | 12 | 20 | -23.8 / -10.9 | yes |
| 40 m, 4 m apart | 20 m windows, 2 keyframes | E | 20.0 km | 18 / 189 | 6 | 11 | -11.1 / -1.2 | no |
| 40 m, 4 m apart | 40 m windows, 4 keyframes | C | 0.65 m, 5.02 deg | 25 / 229 | 7 | 7 | -4.0 / -4.0 | yes |
| 5 m, 0 m apart | scan map | E | 19.3 km | 10 / 31 | 3 | 9 | -5.4 / -0.1 | no |
| one scan | 20 m windows, 1 keyframe | C | 0.36 m, 5.96 deg | 28 / 167 | 5 | 13 | -3.6 / -3.3 | yes |
| one scan | 20 m windows, 2 keyframes | C | 0.33 m, 5.67 deg | 25 / 167 | 7 | 11 | -2.5 / -2.4 | yes |
| one scan | 20 m windows, 2 keyframes | D | 2.07 m, 2.01 deg | 32 / 170 | 7 | 16 | -6.4 / -3.5 | yes |
| one scan | 40 m windows, 2 keyframes | C | 2.60 m, 1.59 deg | 38 / 127 | 5 | 10 | -25.1 / -12.5 | yes |

Reading: the term refuses all three wrong-place answers (not-in-map queries answered 19-20 km away: shift counts
up to 9-25 of the top count 10-27, so the same query lands as well 6-18 m beside the answer) and loses no right
answer in any row (found identical in all 13 rows). The near answers stay: they are at the right place (0.3-2.6 m)
with a heading error of 5.0-6.0 deg or a position error just above 2 m, and the term is not meant to refuse
them.

## 4. Freeway (report; nothing chosen here)

Map `freeway` (57.4 km, frozen objects and triples), the choices of section 2 applied once. Engine: the PyTorch
engine under the exclusive GPU lock (GPU cap 16 GB; the kernel method with the in-place lookup of the agent
"kernels" was not committed when these runs started). Common ICP: the tiled refiner of the freeway split.

**Subsample and data.** Every 10th query of FA, FB, FC and every 20th of FN in route order (files
`data/work/demos/scale/submap/freeway/uids_*.txt`): FA 568, FB 59, FC 496, FN 259. Only the map keyframes and
the query frames of the freeway were on disk; the scans of the query submaps were fetched with
`scripts/boreas/download.py --first <list> --only --no-images` (lists from
[lidar_submap_freeway.py](../scripts/study/lidar_submap_freeway.py)): FC every scan within 40 m before the query
(6,695 files, 27.9 GB; also for the odometry), FA and FB only the scans an oracle submap of 40 m at 4 m takes
(2,944 files, 11.8 GB; 374 files, 1.6 GB). FN queries are Glen Shields frames, whose sequences are complete.
41.3 GB in total.

Runs `scale-s-fw-scanmap` (scan map), `scale-s-fw-winmap` (window maps), `scale-s-fw-odometry` (ICP odometry);
table `data/work/demos/scale/submap/tables/fw_*.csv`. FN is not in the map by its label (more than 50 m from every
freeway keyframe); its answers are Glen Shields frames 90-127 m from the freeway that the map sees (all within
0.6 m of the truth), as in the stored runs.

### 4.1 The 2 x 2 table on the freeway

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FA | FB | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map | FN |
|---|---|---|---|---|---|---|---|---|
| scan to scan map | 94.9% (539) | 93.2% (55) | 42.5% (211) | 77.1% (74) | 44.4% (76) | 26.6% (61) | 71.7% (805) | 1 of 259 |
| submap to scan map | 97.9% (556) | 94.9% (56) | 59.7% (296) | 87.5% (84) | 62.6% (107) | 45.9% (105) | 80.9% (908) | 3 of 259 |
| scan to window map 10 m, 2 keyframes | 95.4% (542) | 93.2% (55) | 37.7% (187) [1 wrong] | 74.0% (71) | 39.8% (68) | 21.0% (48) [1 wrong] | 69.8% (784) [1 wrong] | 0 of 259 |
| submap to window map 10 m, 2 keyframes | 98.8% (561) | 94.9% (56) | 58.3% (289) | 85.4% (82) | 60.8% (104) | 45.0% (103) | 80.7% (906) | 3 of 259 |
| scan to window map 20 m, 3 keyframes | 91.9% (522) [1 wrong] | 93.2% (55) | 36.3% (180) | 69.8% (67) | 34.5% (59) | 23.6% (54) | 67.4% (757) [1 wrong] | 0 of 259 |
| submap to window map 20 m, 3 keyframes | 97.4% (553) | 94.9% (56) | 57.9% (287) [1 wrong] | 84.4% (81) [1 wrong] | 60.8% (104) | 44.5% (102) | 79.8% (896) [1 wrong] | 2 of 259 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FA | FB | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map | FN |
|---|---|---|---|---|---|---|---|---|
| scan to scan map | 95.1% (540) | 91.5% (54) | 40.3% (200) | 72.9% (70) | 41.5% (71) | 25.8% (59) | 70.7% (794) | 0 of 259 |
| submap to scan map | 97.9% (556) | 94.9% (56) | 59.3% (294) | 86.5% (83) | 62.6% (107) | 45.4% (104) | 80.7% (906) | 0 of 259 |
| scan to window map 10 m, 2 keyframes | 94.5% (537) | 93.2% (55) | 33.1% (164) | 67.7% (65) | 33.3% (57) | 18.3% (42) | 67.3% (756) | 0 of 259 |
| submap to window map 10 m, 2 keyframes | 98.8% (561) | 94.9% (56) | 57.5% (285) | 85.4% (82) | 60.8% (104) | 43.2% (99) | 80.3% (902) | 0 of 259 |
| scan to window map 20 m, 3 keyframes | 89.6% (509) [1 wrong] | 89.8% (53) | 26.2% (130) | 62.5% (60) | 21.6% (37) | 14.4% (33) | 61.6% (692) [1 wrong] | 0 of 259 |
| submap to window map 20 m, 3 keyframes | 97.5% (554) | 93.2% (55) | 51.8% (257) | 81.2% (78) | 54.4% (93) | 37.6% (86) | 77.1% (866) | 0 of 259 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 805 / 792 | 59% | 6.0% | 51 | 159 | 1024 | 94% | 507k | 78% | 626,189 | 34.38 M | 51 |
| submap to scan map | 908 / 886 | 73% | 10.1% | 103 | 222 | 1024 | 99% | 546k | 89% | 626,189 | 34.38 M | 51 |
| scan to window map 10 m, 2 keyframes | 784 / 773 | 52% | 4.2% | 34 | 159 | 1024 | 94% | 277k | 28% | 447,686 | 15.18 M | 23 |
| submap to window map 10 m, 2 keyframes | 906 / 887 | 67% | 7.6% | 69 | 222 | 1024 | 99% | 336k | 37% | 447,686 | 15.18 M | 23 |
| scan to window map 20 m, 3 keyframes | 757 / 749 | 42% | 3.2% | 24 | 159 | 1024 | 94% | 150k | 7% | 264,738 | 7.77 M | 12 |
| submap to window map 20 m, 3 keyframes | 896 / 880 | 56% | 6.4% | 53 | 222 | 1024 | 99% | 185k | 8% | 264,738 | 7.77 M | 12 |

All wrong answers in this table are near answers at the right place (2.1-4.4 m, 1.5-4.5 deg; after the common ICP
0.04-0.13 m). The FN answers are at the true place (see above).

Reading:

- **A submap query helps most where the map drive saw least: the far carriageway.** FC 42.5 to 59.7% on the scan
  map; per band 77 to 88% (15-30 m), 44 to 63% (30-40 m), 27 to 46% (40-50 m). Same direction (FA) 94.9 to 97.9%,
  near opposite direction (FB) 55 to 56 of 59. Matched query objects 59 to 73% and true triple hits 6.0 to 10.1%
  of the query triples (in-map sets). No wrong answer.
- **The window maps keep this gain at a quarter of the map.** Submap queries on 10 m windows (23 MB per km, 15.2 M
  triples against 34.4 M) find 80.7% of the in-map subsample (scan map 80.9%), on 20 m windows with 3 keyframes
  (12 MB per km, 7.8 M triples) 79.8%; one scan on the full scan map finds 71.7%. One-scan queries lose on the
  window maps (69.8% and 67.4%).
- **The window maps also cut the work of a query.** Candidates per query (median) fall from 507-546k to 150-336k,
  and the share of queries at the candidate cap of 400,000 from 78-89% to 7-37%.
- The frozen line gives the same picture (submap to scan map 80.7% against 70.7%), with larger losses on the
  20 m windows for one scan (61.6%).

## 5. ICP odometry in place of the oracle odometry

The chosen submap (40 m, 4 m apart, form objects) with the ICP odometry of section 1 (no pose file; its own
velocity for the de-skew of every scan, the query scan included): Glen Shields validation (run
`scale-s-val-odometry`) and the far carriageway FC (run `scale-s-fw-odometry`), on the scan map and both window
maps. Glen Shields test was not run with the odometry: an odometry window costs 1-6 s of processor time per query
(4,442 queries).

### 5.1 Far carriageway (FC subsample, 496 queries)

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map |
|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 58.7% (291) [1 wrong] | 86.5% (83) | 62.0% (106) [1 wrong] | 44.5% (102) | 58.7% (291) [1 wrong] |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 58.9% (292) | 84.4% (81) | 62.6% (107) | 45.4% (104) | 58.9% (292) |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 57.7% (286) [1 wrong] | 83.3% (80) [1 wrong] | 60.8% (104) | 44.5% (102) | 57.7% (286) [1 wrong] |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map |
|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 58.5% (290) [1 wrong] | 84.4% (81) | 62.6% (107) [1 wrong] | 44.5% (102) | 58.5% (290) [1 wrong] |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 56.7% (281) | 83.3% (80) | 61.4% (105) | 41.9% (96) | 56.7% (281) |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 50.6% (251) | 79.2% (76) | 53.2% (91) | 36.7% (84) | 50.6% (251) |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 291 / 270 | 47% | 3.5% | 26 | 221 | 1024 | 99% | 546k | 90% | 626,189 | 34.38 M | 51 |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 292 / 273 | 41% | 2.6% | 17 | 221 | 1024 | 99% | 345k | 40% | 447,686 | 15.18 M | 23 |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 286 / 267 | 34% | 2.2% | 13 | 221 | 1024 | 99% | 190k | 7% | 264,738 | 7.77 M | 12 |

With the oracle odometry (section 4): 296 (scan map), 289 (10 m windows), 287 (20 m windows), against 291, 292, 286
with the ICP odometry. The two wrong answers of the odometry rows are near answers at the right place (2.04 m and
2.79 m, 2.6 and 2.8 deg). On FC the ICP odometry loses at most 5 of 496 queries (1%) and gains 3 on the 10 m
windows: its submaps differ from the oracle submaps by the drift of section 1 (0.08 m median over 40 m), which
changes single queries in both directions.

### 5.2 Glen Shields validation (523 queries)

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 98.6% (214) | 98.8% (85) | 99.0% (410) | 0 of 109 |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 100.0% (69) | 100.0% (21) | 100.0% (21) | 98.2% (213) | 96.5% (83) | 98.3% (407) | 0 of 109 |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 100.0% (69) | 100.0% (21) | 100.0% (21) | 97.2% (211) | 97.7% (84) | 98.1% (406) | 0 of 109 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 96.8% (210) | 98.8% (85) | 97.8% (405) | 0 of 109 |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 98.6% (68) | 100.0% (21) | 100.0% (21) | 96.8% (210) | 96.5% (83) | 97.3% (403) | 0 of 109 |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 95.7% (66) | 100.0% (21) | 100.0% (21) | 92.6% (201) | 97.7% (84) | 94.9% (393) | 0 of 109 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| submap (ICP odometry) to scan map | 410 / 401 | 75% | 14.6% | 200 | 280 | 1024 | 97% | 44k | 0% | 68,699 | 4.18 M | 85 |
| submap (ICP odometry) to window map 10 m, 2 keyframes | 407 / 398 | 68% | 11.9% | 151 | 280 | 1024 | 97% | 23k | 0% | 50,403 | 1.92 M | 42 |
| submap (ICP odometry) to window map 20 m, 3 keyframes | 406 / 397 | 57% | 10.0% | 124 | 280 | 1024 | 97% | 13k | 0% | 28,848 | 0.98 M | 24 |

With the oracle odometry: 410, 408, 403. The ICP odometry loses nothing on the scan map and 1 query on the 10 m
windows, and gains 3 on the 20 m windows; no wrong answer, no not-in-map query answered.

**What the odometry variant loses** (both data sets): at most 1% of the found queries in one cell, and it needs
every scan of the window (10 Hz) for the registration, not only the scans of the submap, so 2-3 times more scans
are read per query (Glen Shields 61 scans per window median, FC 15) and 1.0-2.2 s of processor time per window
(median; p90 5.5 s on Glen Shields, shared machine) with this unoptimised odometry. The first registration needs care at freeway speed (section 1).

## 6. Verdict

- **A query submap helps, in form objects only.** 40 m of travel, scans at least 4 m apart, objects extracted per
  scan and kept if seen in 2 scans of the submap. On the frozen scan map with the frozen engine and the decision
  without a line: Glen Shields validation 384 to 410 of 414 in-map queries; freeway FA 94.9 to 97.9%, FB 93.2 to
  94.9%, far carriageway FC 42.5 to 59.7% (40-50 m from the map drive: 26.6 to 45.9%); no wrong answer in any of
  these cells. Why: the merged objects are seen from points at least 4 m apart, so they match a map object within
  0.8 m more often than the objects of one scan (Glen Shields 61 to 74%, freeway 59 to 73%), and 1.3-1.9 times
  more query triples have a true hit in the map.
- **Accumulated points (form i) do not help** on either side: clustering the denser cloud gives other objects
  than the single-scan objects of the map, and objects of two windows 10 m apart coincide for only 41-48%.
- **The map can shrink with submap queries.** Map views over windows of the frozen objects: 10 m windows, objects
  seen by 2 keyframes: half the map (Glen Shields 42 MB per km against 85; freeway 23 against 51) with no loss for
  either query kind; 20 m windows, objects seen by 3 keyframes: 24 MB per km on Glen Shields and 12 MB per km on
  the freeway, and submap queries still beat one scan on the full map (validation 403 against 384; FA 97.4 against
  94.9%; FC 57.9 against 42.5%; Glen Shields test 3,822 against 3,816). One-scan queries lose on that map. The
  plan's budget of 10 MB per km (D3) is within reach together with the 36-byte triples of item S7 (about 5 MB per
  km for this map, computed from 89 to 36 bytes per triple, not measured).
- **Odometry costs almost nothing.** The ICP odometry (no pose file, own de-skew) drifts 0.08-0.09 m over 40 m
  (median) and changes the found count by -5 to +3 of 496 FC queries and by -1 to +3 of 414 Glen Shields
  validation queries against the oracle odometry, without a wrong answer at a wrong place.
- **Risk: the decision without a line has a thinner margin with submaps.** Among the exploration rows, three
  answered not-in-map queries at a wrong place (none of them a chosen row); the lead's local term of the bound
  removes all three and no right answer. Near answers (right place, 2-4 m or 5-6 deg; the common ICP corrects
  them) appear in some cells.
- **On the kernel methods (D1)** the submap cells are identical to the PyTorch cells (523 of 523 queries, all
  six cells of validation), and on the combined kernel method (stop list, cap 4 million, local term) the submap
  gives validation 391 to 410, test 3,817 to 3,825, FA 97.7 to 99.5%, FC 45.6 to 67.9% (ICP odometry 65.1%), no
  wrong answer at a wrong place (section 8).
- **Not shown:** the scans of a query submap must exist before the query: 40 m at 4 m apart is about 10 scans
  (Glen Shields) and 1-2 s of driving on the freeway. Times were not measured (shared GPU); the GPU object
  extraction takes 13 ms for 10 accumulated scans and about 1 ms per scan.

## 7. Further variant tried: a larger query cap (negative)

The query cap of 1,024 triples acts on 97-100% of the submap queries. Labelled ablation (driver option
`--query-cap 2048`, run `scale-s-x-qcap2048`, Glen Shields validation, no ICP): submap to scan map 410 (same) but
one not-in-map query answered at a wrong place; submap to the 20 m window map 408 (+5); one scan to scan map 374
(-10; line 391, +4); one scan to the 20 m window map 375 (-4). Candidates per query 4 times larger (190k against
44k on the scan map). No gain that pays for the work and the wrong answer; the cap stays at 1,024.

## 8. On the kernel methods

User's decision D1: every compared method runs in CUDA kernels. The kernel methods of the agent "kernels"
(`methods/ours_gpu.py`, triples on custom kernels; configs `kernels_gs.toml`, `freeway_gpu.toml`) answer the query
objects of this work through the driver option `--kernel <config>:<method>` (class `KernelMethod` of
[lidar_submap_run.py](../scripts/study/lidar_submap_run.py), as `scripts/study/kernel_bench.py`: query objects in,
`TripleBackend.run_compact`, the method's own `_decide`). Scan map: the method's own `load_map` (its map folder,
engine cache, stop list). Window maps: the method's `TripleBackend` built from the window map's objects and
triples; the number of views and the chance table of the decision without a line come from the window map. No
file of the agent "kernels" was changed.

**Identity check** (`ours_gpu_tri_k_noline`, Glen Shields validation, 523 queries, no ICP; run `scale-s-k-val-id`,
script [lidar_submap_kernels.py](../scripts/study/lidar_submap_kernels.py)): against the PyTorch cells of
`scale-s-val-2x2`, the same status for all 523 queries in all six cells (one scan and the chosen submap on the scan
map and on both window maps; found 384, 410, 388, 408, 379, 403; frozen line 387 and 407 on the scan map), largest
position difference of the answers 1.1e-12 m. The kernel method forms, caps (1,024) and orders the query triples
of a submap query like the engine; nothing differs.

**The scan-map column on `ours_gpu_tri_comb`** (kernels: stop list 20% of the map triples, candidate cap 4
million, decision without a line with the local term; scan map only: the stop list is a property of the method's
own map, and window maps with a stop list were not built). Runs `scale-s-k-val`, `scale-s-k-test` (4 jobs),
`scale-s-k-fw` (the freeway subsample of section 4; FA, FB, FC, FN), common ICP and oracle (the oracle against the
method's selected map triples). "Map MB per km": GPU memory allocated by the method's map load (PyTorch counter),
divided by the route length.

Glen Shields validation:

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 95.4% (207) | 86.0% (74) | 94.4% (391) | 0 of 109 |
| submap to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 98.2% (213) | 100.0% (86) | 99.0% (410) | 0 of 109 |
| submap (ICP odometry) to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 97.7% (212) | 98.8% (85) | 98.6% (408) | 0 of 109 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (69) | 100.0% (21) | 100.0% (21) | 92.6% (201) | 86.0% (74) | 93.2% (386) | 0 of 109 |
| submap to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 96.8% (210) | 100.0% (86) | 98.1% (406) | 0 of 109 |
| submap (ICP odometry) to scan map | 98.6% (68) | 100.0% (21) | 100.0% (21) | 97.2% (211) | 98.8% (85) | 98.1% (406) | 0 of 109 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 391 / 383 | 61% | 9.7% | 117 | 187 | 1024 | 96% | 30k | 0% | 68,699 | 3.35 M | 15 |
| submap to scan map | 410 / 402 | 74% | 13.0% | 168 | 279 | 1024 | 97% | 33k | 0% | 68,699 | 3.35 M | 15 |
| submap (ICP odometry) to scan map | 408 / 400 | 75% | 12.9% | 167 | 280 | 1024 | 97% | 33k | 0% | 68,699 | 3.35 M | 15 |

Freeway subsample (FA 568, FB 59, FC 496, FN 259):

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FA | FB | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map | FN |
|---|---|---|---|---|---|---|---|---|
| scan to scan map | 97.7% (555) | 94.9% (56) | 45.6% (226) | 77.1% (74) | 48.0% (82) | 30.6% (70) | 74.5% (837) | 0 of 259 |
| submap to scan map | 99.5% (565) | 96.6% (57) | 67.9% (337) | 89.6% (86) | 71.3% (122) | 56.3% (129) | 85.4% (959) | 3 of 259 |
| submap (ICP odometry) to scan map |  |  | 65.1% (323) | 89.6% (86) | 69.6% (119) | 51.5% (118) | 65.1% (323) |  |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | FA | FB | FC | FC 15-30 m | FC 30-40 m | FC 40-50 m | in-map | FN |
|---|---|---|---|---|---|---|---|---|
| scan to scan map | 97.7% (555) | 93.2% (55) | 46.0% (228) | 74.0% (71) | 48.5% (83) | 32.3% (74) | 74.6% (838) | 0 of 259 |
| submap to scan map | 99.5% (565) | 96.6% (57) | 68.5% (340) | 89.6% (86) | 71.3% (122) | 57.6% (132) | 85.7% (962) | 0 of 259 |
| submap (ICP odometry) to scan map |  |  | 67.5% (335) | 88.5% (85) | 70.8% (121) | 56.3% (129) | 67.5% (335) |  |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 837 / 823 | 59% | 5.4% | 46 | 159 | 1024 | 94% | 471k | 0% | 626,189 | 27.50 M | 6 |
| submap to scan map | 959 / 934 | 73% | 9.2% | 89 | 222 | 1024 | 99% | 577k | 0% | 626,189 | 27.50 M | 6 |
| submap (ICP odometry) to scan map | 323 / 299 | 47% | 3.1% | 22 | 221 | 1024 | 99% | 588k | 0% | 626,189 | 27.50 M | 6 |

Glen Shields test:

Decision without a line: found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.5% (1522) | 99.8% (1277) | 99.7% (3817) | 0 of 615 |
| submap to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1528) [1 wrong] | 99.9% (1279) [1 wrong] | 99.9% (3825) [2 wrong] | 0 of 615 |

Decision line (frozen): found % (count), wrong answers in brackets when not 0; not-in-map sets: answered (of them wrong)

| Cell | A | B | B2 | C | D | in-map | E |
|---|---|---|---|---|---|---|---|
| scan to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1527) | 99.7% (1276) | 99.8% (3821) | 0 of 615 |
| submap to scan map | 100.0% (382) | 100.0% (318) | 100.0% (318) | 99.9% (1528) [1 wrong] | 99.8% (1278) [1 wrong] | 99.9% (3824) [2 wrong] | 0 of 615 |

In-map queries, decision without a line: found before / after the common ICP; oracle at the true pose; query and map sizes (medians per query)

| Cell | found before / after ICP | objects within 0.8 m | triples with a true hit | true hits | query objects | query triples | at query cap | candidates | at candidate cap | map objects | map triples | map MB per km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan to scan map | 3817 / 3812 | 59% | 7.4% | 88 | 191 | 1024 | 100% | 19k | 0% | 68,699 | 3.35 M | 15 |
| submap to scan map | 3825 / 3822 | 71% | 12.4% | 164 | 301 | 1024 | 100% | 25k | 0% | 68,699 | 3.35 M | 15 |

The two wrong answers on test are near answers at the right place (2.44 m and 1.7 deg; 1.25 m and 5.03 deg; after
the common ICP 0.05 and 0.10 m). One scan reproduces the kernels agent's count (3,817).

Reading: on the combined kernel method the submap keeps its gain and nothing goes wrong. Glen Shields validation
391 to 410 (ICP odometry 408); freeway FA 97.7 to 99.5%, FB 56 to 57 of 59, far carriageway FC 45.6 to 67.9%
(ICP odometry 65.1%); per FC band 77 to 90% (15-30 m), 48 to 71% (30-40 m), 31 to 56% (40-50 m). The larger
candidate cap helps submap queries more than single scans on FC (PyTorch frozen engine at the cap of 400,000:
42.5 and 59.7%). No wrong answer in any cell; the 3 FN answers of the submap are at the true place (as in section
4).

## Commands

GPU jobs under `scripts/tools/gpu_lock.sh shared` (Glen Shields) or `exclusive` (freeway, with
`scripts/tools/mem_run.sh 12` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`); every Python call as
`env -u PYTHONPATH uv run python ...` with at most 4 threads.

    # choices (section 2): query variants on the scan map, map variants (window maps are built on first use;
    # form objects also on the processor: --build-map)
    scripts/study/lidar_submap_run.py --run-id scale-s-x-qA1-scan --map scan --oracle --no-icp \
        --query L10:2:objects L20:2:objects L20:4:objects L40:4:objects
    scripts/study/lidar_submap_run.py --run-id scale-s-x-m10o --map L10:0:objects --oracle --no-icp --query scan L40:4:objects
    # 2 x 2 (section 3); test in parts by set and shard (--part, --shard, --shards)
    scripts/study/lidar_submap_run.py --run-id scale-s-val-2x2 --map scan L10:0:objects L20:0:objects:oracle:3 \
        --oracle --query scan L40:4:objects
    scripts/study/lidar_submap_run.py --run-id scale-s-test-2x2 --part c0 --split test --sets C --shard 0 --shards 2 \
        --map scan L10:0:objects L20:0:objects:oracle:3 --oracle --query scan L40:4:objects
    # freeway (section 4): subsample, scan lists, downloads, runs
    scripts/study/lidar_submap_freeway.py --set FC --every 10 --span 40
    scripts/study/lidar_submap_freeway.py --set FA --every 10 --span 40 --spacing 4
    scripts/boreas/download.py --sequences boreas-2025-08-13-07-54 --first <scans csv> --only --no-images
    scripts/study/lidar_submap_run.py --run-id scale-s-fw-scanmap --part fc --map-split freeway --split all --sets FC \
        --uids data/work/demos/scale/submap/freeway/uids_FC_e10.txt --map scan --gpu-gb 16 --oracle --query scan L40:4:objects
    # odometry (sections 1 and 5)
    scripts/study/lidar_submap_odometry.py --tag gs_val
    scripts/study/lidar_submap_run.py --run-id scale-s-val-odometry --map scan L10:0:objects L20:0:objects:oracle:3 \
        --oracle --query L40:4:objects:odometry
    # tables
    scripts/study/lidar_submap_table.py --runs scale-s-test-2x2 --two-by-two --out test_2x2
    scripts/study/lidar_submap_objects.py; scripts/study/lidar_submap_local.py

Specs: `length:spacing:form[:motion[:min_obs]]` in metres; on the map side `min_obs` is the number of keyframes of
a window (form objects) and `--map-min-obs` the number of windows (form points).
