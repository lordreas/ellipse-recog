# NCLT diagnosis (2026-12-04)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Question: why ours finds 6,676 of 27,970 NCLT test queries (BEVPlace++ 19,872), when it finds the most on KITTI and
MulRan. Setup of docs/lidar_benchmarks.md part C. Steps 1-3 use only the development sessions (queries 2012-05-26 and
2012-08-20, map 2012-01-15). Ground truth is read only by the map builder and by the metrics after the run. Every
"oracle" number reads the ground truth.

Code: `scripts/lidar_benchmarks/nclt_diag.py` (sample, metrics, overlay, control, KITTI reference),
`scripts/lidar_benchmarks/nclt_diag_chain.sh` (one run per value change). Outputs:
`data/work/demos/lidar_benchmarks/nclt_diag/<tag>/` (`metrics.json`, `rows.jsonl`, `control.json`).

## Result

**The loss is in the decision, not in the reader and not in the vote.** With the car values the true place (2 m,
5 deg) is the first hypothesis for 67.1% of the sample (oracle), but the decision accepts only 21.7%. A scan of the
HDL-32E gives 56 objects (KITTI 102). The decision needs a count of matched landmarks that a scan with 56 objects
reaches seldom. Scanner values that give more landmarks raise the accepted share to 42.4%. The decision thresholds
were not changed.

## Method

- Sample: every 7th query of the 1 m rule of each development session (805 + 769 = 1,574 queries). Fixed.
- Found again: share of the query landmarks with a map landmark within 1 m at the true pose. Chance: the same at 20
  false poses per query (turn about the vertical, uniform; horizontal shift 3-20 m). Ratio = found again / chance
  (definition of docs/spires_tls_bench.md). Map landmarks: all landmarks of the map keyframes in the world.
- Oracle top 1 / top 5: the true place is the first hypothesis / among the first 5 hypotheses (yaw only for the
  5 deg). Accepted = found by the decision (within 2 m and 5 deg).
- Distance to the map path: horizontal distance of the true query position to the nearest map keyframe.
- Front-end: the processor extractors with the landmark cache (the car row of part C used the GPU objects; the
  same objects). Top-view corners on the GPU (`topview_cuda`).

## Step 1: reader and loss with the car values

**1a. Reader.** Query scan at the true pose against the cloud of the 10 nearest map scans (80 queries, points within
30 m, median share of points within 0.3 m of a map point):

| Session | True pose | Pose turned 90 deg | Mirrored (y to -y) |
|---|---|---|---|
| 2012-05-26 | 80.2% | 25.1% | 27.9% |
| 2012-08-20 | 77.5% | 27.5% | 33.4% |

Frame, handedness and levelling are correct.

**1b-1d.** Car values (`kernels_gs.toml`, `ours_gpu_tri_comb`), 1,574 queries:

| Split | Queries | Landmarks per scan (median) | Found again | Chance | Ratio | Oracle top 1 | Oracle top 5 | Accepted |
|---|---|---|---|---|---|---|---|---|
| All | 1,574 | 56 | 80.1% | 16.0% | 5.0 | 67.1% | 68.6% | 21.7% (342) |
| 2012-05-26 | 805 | 55 | 83.1% | 16.3% | 5.1 | 72.5% | 73.7% | 24.5% |
| 2012-08-20 | 769 | 57 | 77.0% | 15.7% | 4.9 | 61.4% | 63.2% | 18.9% |
| Map path 0-2 m | 1,241 | 55 | 85.6% | 17.4% | 4.9 | 71.8% | 73.0% | 24.6% |
| 2-5 m | 157 | 49 | 81.3% | 13.1% | 6.2 | 77.1% | 80.9% | 17.8% |
| 5-15 m | 73 | 64 | 72.3% | 13.7% | 5.3 | 53.4% | 56.2% | 12.3% |
| over 15 m | 103 | 79 | 17.7% | 4.8% | 3.7 | 4.9% | 4.9% | 0.0% |

Map views: 57 landmarks per keyframe (median). KITTI 07 reference (car values, 12 revisit queries, map = 2 m
keyframes older than 100 frames): 102 landmarks per scan, found again 78.4%, chance 7.3%, ratio 10.8.

Reading:
- The detector finds the same objects again (80%, as on KITTI), but the chance level is twice that of KITTI. The
  campus map is dense in objects near the path, so the ratio is 5 against 10.8.
- The vote puts the true place first for 67% of the queries. BEVPlace++ finds 70% of the development queries.
- The decision accepts one third of the correct first hypotheses (21.7% of 67.1%). This is the main loss.
- The later session (2012-08-20, summer leaves against the winter map) loses 11 points of top 1. Queries more than
  15 m from the map path are not in the map (5% top 1).

## Step 2: scanner values, one change at a time (development sample)

| Tag | Change from the car values | Landmarks per scan | Found again / chance (ratio) | Top 1 | Top 5 | Found | Near / wrong | ms |
|---|---|---|---|---|---|---|---|---|
| car | none | 56 | 80.1 / 16.0 (5.0) | 67.1 | 68.6 | 342 | 0 / 0 | 33 |
| link04 | `link_slope` 0.012 -> 0.04 (1.33 deg rings) | 37 | 71.1 / 12.5 (5.7) | 65.7 | 66.5 | 457 | 0 / 0 | 31 |
| minpts4 | `min_points` 6 -> 4 | 64 | 81.7 / 17.1 (4.8) | 69.7 | 71.2 | 382 | 0 / 0 | 36 |
| minr1 | `min_range` 2.5 -> 1.0 m | 56 | 80.1 / 16.0 (5.0) | 67.9 | 69.1 | 353 | 0 / 0 | 33 |
| maxr50 | `max_range` 100 -> 50 m | 56 | 80.2 / 16.0 (5.0) | 67.4 | 69.1 | 355 | 0 / 0 | 33 |
| gcell4 | ground cell 2 -> 4 m (new option `ground_cell`) | 52 | 80.3 / 16.4 (4.9) | 65.1 | 65.9 | 288 | 0 / 0 | 33 |
| gcell1 | ground cell 2 -> 1 m | 61 | 79.9 / 15.3 (5.2) | 70.1 | 71.2 | 416 | 0 / 0 | 34 |
| tv | + top-view corners (`frontend_cuda`, defaults) | 227 | 88.5 / 28.7 (3.1) | 80.2 | 80.4 | 573 | 0 / 0 | 35 |
| obj | link04 + minpts4 + gcell1 | 47 | 73.7 / 13.1 (5.6) | 70.9 | 71.6 | 559 | 0 / 0 | 33 |
| **best** | obj + top-view corners (new kind `objects_topview`) | 220 | 87.9 / 28.6 (3.1) | 79.3 | 79.5 | **668** | 0 / 0 | 62 |
| best_tv30 | best, top-view `max_range` 40 -> 30 m | 198 | 87.7 / 28.2 (3.1) | 79.4 | 79.6 | 600 | 0 / 0 | 61 |
| sm5 (variant) | car, causal submap of the last 5 scans | 97 | 77.1 / 20.2 (3.8) | 71.2 | 71.8 | 661 | 0 / 0 | 218 |
| best_sm5 (variant) | best, causal submap of the last 5 scans | 501 | 91.8 / 47.4 (1.9) | 64.8 | 64.9 | 461 | 0 / 0 | 293 |

Submap variant: the query joins its last 5 scans with the wheel odometry (`odometry_mu_100hz.csv`, sensor data);
the map keyframes join theirs with the map-builder poses. The baselines use single scans; the variant is not
the comparison row. min_range, max_range and the ground cell of 4 m change little. Values within about 10 found of
the car row are within the run-to-run spread of the sample (minr1 and maxr50 have the same landmarks as car).

Control (every 10th sample query, 158, against a KITTI 00 map of 2 m keyframes with the same values): car 0, obj 0,
best 0 answers.

## Step 3: best development configuration against the car values

`configs/lidar_benchmarks/nclt_scanner.toml`, method `ours_nclt_scanner` (runner name `ours_scanner`): objects with
`min_points` 4, `link_slope` 0.04, `ground_cell` 1.0, plus top-view corners (defaults) in one landmark set. Engine,
tuple hash and decision values are those of the car row.

| Numbers on the development sample (1,574) | Car values | Best values |
|---|---|---|
| Landmarks per scan / per map view (median) | 56 / 57 | 220 / 199 |
| Found again / chance / ratio | 80.1% / 16.0% / 5.0 | 87.9% / 28.6% / 3.1 |
| Oracle top 1 / top 5 | 67.1% / 68.6% | 79.3% / 79.5% |
| Accepted (found) | 21.7% (342) | 42.4% (668) |
| Near / wrong | 0 / 0 | 0 / 0 |
| Control answers | 0 of 158 | 0 of 158 |
| 2012-05-26: top 1 / accepted | 72.5% / 24.5% | 83.6% / 45.3% |
| 2012-08-20: top 1 / accepted | 61.4% / 18.9% | 74.8% / 39.4% |
| Map path 0-2 / 2-5 / 5-15 / over 15 m: accepted | 24.6 / 17.8 / 12.3 / 0.0% | 45.8 / 45.9 / 35.6 / 1.9% |
| Median ms per query | 33 (processor objects) | 62 (processor objects + GPU corners) |

Full development sessions (11,012 queries, `xs.py`, protocol of C.2): car values 2,458 / 9 / 0, best values
**4,719 / 0 / 0** (+92%), 0 control answers. BEVPlace++ 7,737 / 90 / 0.

What limits the method: the vote finds the true place first for 79% of the queries, more than BEVPlace++ finds
(70%). The decision then accepts about half of these. Its count threshold (`accept_count` 24, `accept_slope` 0.13)
was set for car scans; the campus has a high chance level (28.6% of corners and objects match at a false pose), so
correct groups seldom reach the count. Other limits: queries more than 15 m from the map path (7% of the sample) and
the season (2012-08-20 9 points lower in top 1).

## Step 4: test sessions (second run of ours on the test sessions; first run with car values)

The development result improved by more than half (4,719 against 2,458), so the values were frozen in commit
58a36b9 before the run. Each test session ran once (exclusive GPU lock). Threshold: none (own decision, 0 wrong on
development).

| Method | Found per session (02-04 / 03-17 / 06-15 / 09-28 / 11-16 / 2013-02-23) | Found, sum (of 27,970) | Near | Wrong place | Control answers | Recall@1 at 5 m per session | ms per query (median) |
|---|---|---|---|---|---|---|---|
| Ours, car values (first run) | 1,706 / 1,728 / 725 / 770 / 688 / 1,059 | 6,676 | 93 | 0 | 0 of 2,799 | 34.9 / 34.2 / 23.5 / 17.7 / 21.1 / 26.1 | 3.6-4.2 |
| Ours, scanner values (second run) | 2,861 / 2,872 / 1,558 / 1,920 / 1,499 / 2,166 | 12,876 | 130 | 2 | 0 of 2,799 | 58.7 / 56.1 / 48.3 / 42.3 / 43.0 / 51.5 | 46-61 |
| BEVPlace++ | 4,125 / 4,239 / 2,523 / 3,229 / 2,546 / 3,210 | 19,872 | 355 | 9 | 0 | 95.6 / 93.3 / 92.2 / 90.0 / 91.0 / 90.3 | 13.1-13.6 |

The second run finds 65% of what BEVPlace++ finds (first run 34%). It has 2 wrong places (2012-02-04, 2013-02-23).
The time per query is higher because the objects run on the processor (`link_slope` and `ground_cell` are not in
the GPU front-end). Full table: `data/work/demos/lidar_benchmarks/nclt_xs/tables.md`.

## Changes to the code (all off by default)

- `landmarks/objects.py`: option `ground_cell` (default 2.0 m; stored in the cache key only when set).
- `landmarks/objects_topview.py`: new extractor kind `objects_topview` (processor objects + GPU top-view corners,
  tags 0 / 1, as `frontend_cuda`).
- `lc.OursLC`: optional config file and method name; `xs.py` / `xs_eval.py` / `c_runs.sh`: method `ours_scanner`
  with its own map folders (`maps/ours_scanner/scanner_*`).
- No change to the tuple hash, the matching logic or a decision threshold.

Note for later runs: the engine cache name depends only on the map folder names (`ours_engine`: parent and folder
name), and the landmark map cache is shared by all maps of one parent folder. Two maps with other landmarks need
other folder names. A first control check of this study failed because of this (fixed before every number above).

## Follow-ups (not started)

1. The decision on dense campus maps: a count threshold that depends on the chance level of the map region
   (a decision change; needs the lead's approval).
2. `link_slope` and `ground_cell` in the GPU objects front-end (time per query back to about 5 ms).
3. Season: winter map against summer queries; a map from two sessions.
4. Top-view corner values for the HDL-32E (pixel, blur, bands); only `max_range` 30 m was tried.

## Follow-up: decision from the landmark map (option `lmrule`, docs/spires_tls_bench.md sections 19-20)

Scanner values (objects + top-view corners), engine list of 50 (`engine.groups = 50`), development sessions in
full (11,012 queries) and control every 10th query against a KITTI 00 map of 2 m keyframes with the same values
(1,103). Code: `nclt_diag.py stats` / `lmrun`, `nclt_lmeval.py` (thresholds applied to the stored scores).

- **test2**: the rule of `core/lmrules.py` (score = count of one-to-one same-type pairs within 0.3 m minus the mean
  at 8 moved copies, re-ranked among the top 5; gap to the best other place more than 5 m away). The implemented
  score is this excess, not the plain count. Policy of 19.0: delta 0-12, theta = largest negative + 2.
- **llr**: round 11, eps 1e-4. Detector statistics at the true pose (sample of step 1): 2012-05-26 objects sigma
  0.332 m, p_d 0.512; corners (2-D) 0.223 m, 0.776. 2012-08-20 objects 0.342 m, 0.448; corners 0.230 m, 0.712.
- Harder control (NCLT map with the true place removed): not run; it needs one map per query (not cheap).

| Rule (development, 11,012 queries) | Found / near / wrong | Control answers | Oracle top 1 (list of 50) |
|---|---|---|---|
| Present rule (scanner values, list of 8) | 4,719 / 0 / 0 | 0 | 79.3% (sample) |
| test2, calibrated on both sessions (theta 27.0, delta 11) | 8,333 / 6 / 0 | 0 of 1,103 | 86.9% |
| llr, statistics of 2012-05-26 | 2,461 / 0 / 0 | 0 | 87.1% |
| llr, statistics of 2012-08-20 | 2,757 / 0 / 0 | 0 | 87.1% |
| BEVPlace++ (28 inliers) | 7,737 / 90 / 0 | 0 | - |

Leave-one-session-out:

| Calibrated on -> applied to | test2 (theta, delta): found / near / wrong, control | llr: found / near / wrong, control |
|---|---|---|
| 2012-05-26 -> 2012-08-20 | (27.0, 0): 3,866 / 7 / 0, 0 | 956 / 0 / 0, 0 |
| 2012-08-20 -> 2012-05-26 | (22.5, 12): 4,677 / 2 / **1**, **1** | 1,643 / 0 / 0, 0 |

test2 fails the check (1 wrong place and 1 control answer in one fold; delta at the end of the grid). llr passes
and was frozen (commit 91e366b, `configs/lidar_benchmarks/nclt_scanner.toml` `rows.llr_scanner`, statistics of
2012-08-20), although on development it finds fewer than the present rule.

### Spare session 2013-04-05 against 2012-01-15 (run once; never used before)

| Row | Queries | Found / near / wrong | Control answers | Recall@1 at 5 m |
|---|---|---|---|---|
| Ours, scanner values, present rule | 4,097 | 1,612 / 2 / 0 | 0 of 410 | 44.3 |
| Ours, scanner values, llr (frozen) | 4,097 | 1,799 / 0 / 0 | 0 of 410 | - |
| BEVPlace++ (28 inliers) | 4,097 | 2,490 / 34 / 0 | 0 of 410 | 88.0 |

Oracle top 1 of the llr run on the spare session: 77.8%.

GPU front-end for the scanner values: `FrontendCuda.objects` must take the ground cell (now the constant 2.0 in the
`range_cells` call and the grid size `gsize`) and the link slope (now the constant `LINK` of `objects_gpu`) as
values; `min_points` is already a value.
