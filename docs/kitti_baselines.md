# Ours and the baselines on KITTI odometry (stage 1: map and queries inside one sequence)

Agent "spires-baselines", 2026-12-03, branch `kitti-baselines` (from `spires-baselines` at e300f3e). Task of the
lead: benchmark our method and the baselines of [spires_baselines.md](spires_baselines.md) on KITTI odometry, with
the map and the queries taken from one sequence. Code: `scripts/kitti_baselines/`; outputs
`data/work/demos/kitti_baselines/` (main checkout).

## Summary

Stage 1: map = the first frames of a sequence, queries = single scans of the later pass (BEVPlace++ split; 08 split
from its code). Thresholds of the baselines frozen on development sequences (07, 09, 13, 15, 16, 18; negatives 03,
04, 10); test sequences 00, 02, 05, 06, 08 run once. Ours = the Boreas reference (objects, triples), unchanged.

- **Found (within 2 m and 5 deg; SemanticKITTI poses, re-anchored) over the five test sequences: ours 2,121,
  BEVPlace++ 2,102, EgoNN 1,832, Scan Context 1,343, STD 1,312, BTC 1,006.** Ours: 0 wrong places and 0 control
  answers on every test sequence; BEVPlace++ and Scan Context also 0; EgoNN 20 wrong (02); STD 37 wrong and 9 control
  answers; BTC 13 wrong and 2 control answers.
- **Where a baseline is better than ours:** BEVPlace++ on 00 (685 against 654), 02 (273 against 179) and 06 (273
  against 194); EgoNN on 00 (670), 02 (273) and 06 (268); STD (297), BTC (261) and Scan Context (205) on 06; on 02 the
  curve of BEVPlace++ (maximum F1 0.995 against 0.741) and its recall at 100% precision (99.0% against 52.6%). Ours
  is ahead on 05 (693 against 534) and 08 (401 against 337).
- **Run time**: ours 95 ms per scan (object detection 93 ms on the processor, engine 1.9 ms); BEVPlace++ 18 ms, EgoNN
  23 ms, Scan Context 6 ms, BTC 21 ms, STD 31 ms, KISS-Matcher 1.2 s.
- **Reproduction**: BEVPlace++ recall@1 99.9 / 99.0 / 98.0 / 100.0 / 91.5 (KITTI poses) and 100.0 / 99.4 / 98.2 /
  100.0 / 99.4 (SemanticKITTI poses) against the paper's 100.0 / 99.3 / 100.0 / 100.0 / 99.1: reproduced except 05
  (1.8 points, not explained). The KITTI ground truth differs from the SemanticKITTI poses by 0.8 m (00), 1.7 m (02)
  and 2.8 m (08) at the revisits (median); found counts are given with both.
- **Failed**: KISS-Matcher on the maps of 00, 02, 08 (stopped by the 10 GB memory limit); on 05 and 06 it finds 12
  and 0 (every 5th query).

## 1. Protocol (fixed on 2026-12-03 before the first run on a test sequence)

### 1.1 Data, splits, poses

- **Data**: KITTI odometry on the T9 drive (`datasets/kitti_odometry/`, read only): Velodyne HDL-64E scans
  (float32 x, y, z, reflectance; reflectance not used), KITTI ground-truth poses (`dataset/poses/XX.txt`, 00-10) and
  SemanticKITTI poses (`sequences/XX/poses.txt`, 00-21). LiDAR pose in a z-up map frame (the LiDAR frame of scan 0):
  T_map_lidar = Tr^-1 P Tr with `Tr` of `calib.txt`.
- **Test sequences and split (BEVPlace++ code, `kitti_dataset.py`, checked)**: map = frames [0, s), queries = frames
  [s + 200, end); s = 3000 (00), 3400 (02), 1000 (05), 600 (06), 1000 (08). The value for 08 is in the BEVPlace++ code
  (`kitti_seq_split_points`) but not in its paper; its queries pass the map in the opposite direction. Every scan of
  the map range is a map view; every scan of the query range is a query (single scans, the set-up of the baseline
  papers).

| sequence | frames | map frames | query frames | queries | queries with a map frame within 5 m (positives) | within 2 m |
|---|---|---|---|---|---|---|
| 00 | 4,541 | 0-2999 | 3200-4540 | 1,341 | 682 | 648 |
| 02 | 4,661 | 0-3399 | 3600-4660 | 1,061 | 304 | 114 |
| 05 | 2,761 | 0-999 | 1200-2760 | 1,561 | 446 | 409 |
| 06 | 1,101 | 0-599 | 800-1100 | 301 | 270 | 265 |
| 08 | 4,071 | 0-999 | 1200-4070 | 2,871 | 305 | 82 |

- **Query truth**: the KITTI ground truth (`poses/XX.txt`, the file of the BEVPlace++ evaluation). **Check on the
  revisits** (query and nearest map frame within 5 m; relative pose with KITTI against SemanticKITTI poses):
  difference of the relative position median / p90 / max 0.76 / 1.04 / 1.56 m (00), 1.69 / 3.54 / 4.40 m (02),
  0.14 / 0.48 / 0.59 m (05), 0.06 / 0.12 / 0.18 m (06), 2.77 / 5.01 / 5.79 m (08). Above 1 m on 00, 02 and 08: the
  found counts are reported with both pose files. The maps are built with the KITTI poses; for the SemanticKITTI count
  the answer is re-anchored to its nearest map frame (T = S_m A_m^-1 T_est, A = KITTI, S = SemanticKITTI poses).
- **Development data** (thresholds; nothing is tuned on a test sequence): 07 and 09 (KITTI poses) give only 56 and 18
  positives, so 13, 15, 16, 18 are added (SemanticKITTI poses, the only poses there). Split of our own by the rule
  "map = the first pass, queries = the later pass": r = the first frame with an earlier frame (more than 300 frames
  back) within 5 m; map = [0, r - 200), queries = [r, end). Maps / queries / positives: 07 0-844 / 56 / 56; 09 0-1372 /
  18 / 18; 13 0-1416 / 1,664 / 648; 15 0-1600 / 100 / 100; 16 0-563 / 967 / 273; 18 0-1387 / 213 / 213; together
  3,018 queries and 1,308 positives. Negatives: every 5th scan of 03, 04, 10 (457 queries) against the map of 13.
- **Control**: every query against the map of another sequence: 00 -> 02, 02 -> 05, 05 -> 06, 06 -> 08, 08 -> 00;
  development 07 <-> 09, 13 -> 15 -> 16 -> 18 -> 13. Every answer there is false.

### 1.2 Labels and metrics

- Found = within 2 m and 5 deg of the truth; wrong place = beyond 15 m; near = between (as on Spires). No in-map label
  by distance: every query is scored, also the queries without a map frame nearby (they can only be near or wrong).
- Retrieval (the papers' metrics): a query is a positive if a map frame lies within 5 m; recall@1 and recall@5 over
  the positives (the BEVPlace++ definition). Precision-recall over the own queries (answers ranked by the method's
  score; true positive = answer within 5 m): maximum F1, average precision, recall at 100% precision. Our curve uses
  the ratio of our decision (count / max(count of the best rival, 1) where log10 NFA < -2) and the first hypothesis.
- Pose: median error of the found answers.
- Accept threshold of each baseline: the lowest score with 0 wrong places on the development queries and 0 answers on
  the development control and negative queries; frozen and committed before the test runs. Ours uses its own
  decision (no threshold).
- Timing: per query from the test runs, each run alone on the machine except the user's own work, with the load
  average at its start and end; stages descriptor / retrieval / pose as on Spires; map build time and map size.

### 1.3 Methods (published KITTI settings, public weights, no ICP added, no fine-tuning on KITTI)

| Row | Method | Settings | Weights trained on |
|---|---|---|---|
| ours | `ours_gpu_tri_comb` of `configs/boreas/kernels_gs.toml` (the Boreas reference, unchanged), clustering objects | map keyframes one per 2 m of travel in the map range (the Boreas rule), ground-truth poses, map builder of the repository; the scan as recorded (no levelling: the car LiDAR is upright, as on Boreas) | - |
| sc | Scan Context (re-implementation of the repository) | 20 x 60, 80 m, 10 ring-key candidates (paper and KITTI values) | - |
| std | STD released core | `config_kitti.yaml` (single scans; the paper uses key frames of 10 accumulated scans) | - |
| btc | BTC released core | `config_outdoor.yaml` (single scans) | - |
| kiss_cpp | KISS-Matcher C++, map features computed once | the map = the map scans joined with the ground-truth poses, thinned to 0.1 m; default configuration (voxel 0.3 m). Every 5th query only (run time); the library's threads limited to 8 cores | - |
| bevplace | BEVPlace++ official network | KITTI values of the code (crop 40 m, 0.4 m cells), first candidate | **KITTI 00** (frames 0-3000 of the map range): 00 is not held out for it |
| egonn | EgoNN official code (graphics-processor build) | KITTI loader of the code (ground cut at z = -1.5 m), 128 key points, RANSAC | MulRan Sejong and Apollo-SouthBay |

Our method's front-end keeps its Boreas values (footprint 4 m, extent 0.25 m, 6 voxels, range 100 m); no value is
changed for the HDL-64E.

### 1.4 Values of the papers (reproduction check)

| Method | Paper value on the same data | Comparable |
|---|---|---|
| BEVPlace++ | recall@1 at 5 m, this split: 00 100.0, 02 99.3, 05 100.0, 06 100.0, 08 99.1 (T-RO 2025, Table II; the repository's earlier port with the released weights: 100.0 / 99.4 / 98.2 / 100.0 / 99.4) | yes |
| EgoNN | KITTI 00, map = first 170 s, queries the rest: recall@1 0.974 at 5 m, success 0.997 within 2 m and 5 deg | split differs |
| KISS-Matcher | success 100% on the KITTI 10 m pair benchmark (registration of two scans 10 m apart) | task differs |
| Scan Context, STD | precision-recall curves of loop closure (every scan against all earlier scans) | task differs |

## 2. Results

### 2.0 Frozen thresholds (development runs; written 2026-12-03 before the test runs)

Development: 3,018 queries (1,308 positives) of 07, 09, 13, 15, 16, 18, their control queries and 457 negative
queries of 03, 04, 10. Accept if the score is above the value. Found / near / wrong place on the development queries
at the threshold; the control and negative queries give 0 answers for every row.

| Method (score) | threshold | development at the threshold |
|---|---|---|
| ours (own decision, unchanged) | - | 1,240 / 18 / 2 |
| BEVPlace++ (RANSAC inliers) | 66 | 1,260 / 18 / 0 |
| EgoNN (RANSAC inliers) | 75 | 1,146 / 18 / 0 |
| Scan Context (1 - cosine distance) | 0.8859 | 878 / 9 / 0 |
| BTC (plane verification score) | 0.1271 | 529 / 12 / 0 |
| STD (plane verification score) | 0.6787 | 451 / 15 / 0 |
| KISS-Matcher C++ (final inliers; every 5th query, 606) | 23 | 12 / 3 / 0 |

The 18 near answers of most rows are the 18 queries of 09: with the KITTI poses no map frame of 09 lies within 2 m
of them (the KITTI and SemanticKITTI poses of 09 differ by 3.9 m at the revisit, section 1.1). Our 2 wrong places
are on 13. A first development run of our method used one landmark-map cache for every sequence (the cache is keyed
by the parent folder); it was discarded and run again with one folder per map.


### 2.1 Per test sequence

Found / near / wrong place at the frozen threshold (ours: its own decision). Primary truth: KITTI poses; second count:
SemanticKITTI poses with the answer re-anchored (section 1.1). Recall@N and the curve: positives = queries with a
map frame within 5 m. KISS-Matcher: every 5th query; its maps of 00, 02 and 08 did not run (section 2.4). Times: median
of the whole call per query, load average 2.4-5.8 during the runs (section 2.3). Tables `tables.md`.

#### 00

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1341 (682) | 654 / 0 / 0 | 654 | 0 of 1341 | - | 0.999 / 1.000 / 96.9% | - | 0.999 / 1.000 / 96.9% | 0.75, 0.33 | 93.9 |
| BEVPlace++ | 1341 (682) | 685 / 0 / 0 | 685 | 0 of 1341 | 99.9 / 99.9 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.77, 0.53 | 18.0 |
| EgoNN | 1341 (682) | 670 / 0 / 0 | 670 | 0 of 1341 | 98.4 / 98.8 | 0.994 / 0.988 / 98.8% | 98.8 | 0.996 / 0.991 / 99.1% | 0.76, 0.55 | 22.2 |
| Scan Context | 1341 (682) | 586 / 0 / 0 | 586 | 0 of 1341 | 98.2 / 98.7 | 0.972 / 0.978 / 91.9% | 98.7 | 0.975 / 0.983 / 92.3% | 0.75, 0.79 | 6.1 |
| STD | 1341 (682) | 366 / 0 / 0 | 365 | 1 of 1341 | 62.2 / - | 0.788 / 0.711 / 55.9% | 62.6 | 0.788 / 0.713 / 56.0% | 0.76, 1.05 | 45.1 |
| BTC | 1341 (682) | 404 / 1 / 0 | 403 | 1 of 1341 | 56.2 / - | 0.741 / 0.588 / 58.8% | 56.1 | 0.741 / 0.589 / 58.9% | 0.73, 0.63 | 28.7 |

#### 02

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1061 (304) | 57 / 123 / 0 | 179 | 0 of 1061 | - | 0.741 / 0.612 / 52.6% | - | 0.756 / 0.620 / 53.1% | 1.36, 0.52 | 97.8 |
| BEVPlace++ | 1061 (304) | 99 / 187 / 0 | 273 | 0 of 1061 | 99.0 / 100.0 | 0.995 / 0.999 / 99.0% | 99.4 | 0.997 / 1.000 / 99.4% | 1.56, 0.53 | 18.1 |
| EgoNN | 1061 (304) | 100 / 187 / 20 | 273 | 0 of 1061 | 92.4 / 96.4 | 0.951 / 0.932 / 84.5% | 91.6 | 0.945 / 0.921 / 83.2% | 1.53, 0.65 | 22.6 |
| Scan Context | 1061 (304) | 57 / 172 / 0 | 196 | 0 of 1061 | 84.9 / 87.8 | 0.860 / 0.810 / 43.1% | 84.8 | 0.852 / 0.802 / 42.4% | 1.55, 0.40 | 6.2 |
| STD | 1061 (304) | 40 / 156 / 31 | 154 | 6 of 1061 | 43.4 / - | 0.594 / 0.510 / 11.2% | 48.5 | 0.616 / 0.536 / 13.3% | 1.17, 1.24 | 35.0 |
| BTC | 1061 (304) | 4 / 38 / 1 | 42 | 0 of 1061 | 11.5 / - | 0.233 / 0.132 / 13.2% | 12.3 | 0.234 / 0.133 / 13.3% | 1.20, 1.05 | 19.7 |

#### 05

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1561 (446) | 693 / 0 / 0 | 693 | 0 of 1561 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.20, 0.17 | 94.6 |
| KISS-Matcher (C++) | 313 (90) | 12 / 0 / 0 | 12 | 0 of 313 | - | 0.135 / 0.051 / 2.2% | - | 0.136 / 0.052 / 2.2% | 0.38, 0.44 | 1298.6 |
| BEVPlace++ | 1561 (446) | 534 / 0 / 0 | 534 | 0 of 1561 | 98.0 / 98.7 | 0.993 / 0.987 / 98.7% | 98.2 | 0.993 / 0.987 / 98.7% | 0.18, 0.55 | 17.9 |
| EgoNN | 1561 (446) | 418 / 0 / 0 | 418 | 0 of 1561 | 95.1 / 97.8 | 0.983 / 0.966 / 96.6% | 95.3 | 0.983 / 0.966 / 96.6% | 0.18, 0.46 | 23.0 |
| Scan Context | 1561 (446) | 297 / 0 / 0 | 297 | 0 of 1561 | 94.6 / 95.3 | 0.916 / 0.921 / 82.3% | 94.8 | 0.917 / 0.923 / 82.5% | 0.41, 0.49 | 6.2 |
| STD | 1561 (446) | 232 / 0 / 0 | 232 | 0 of 1561 | 57.4 / - | 0.714 / 0.655 / 46.2% | 57.3 | 0.715 / 0.656 / 46.3% | 0.30, 1.00 | 32.4 |
| BTC | 1561 (446) | 178 / 0 / 0 | 178 | 0 of 1561 | 35.0 / - | 0.552 / 0.381 / 38.1% | 34.8 | 0.553 / 0.382 / 38.2% | 0.20, 0.51 | 20.8 |

#### 06

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 301 (270) | 194 / 0 / 0 | 194 | 0 of 301 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.07, 0.17 | 71.6 |
| KISS-Matcher (C++) | 61 (54) | 0 / 0 / 0 | 0 | - | - | 0.071 / 0.037 / 3.7% | - | 0.071 / 0.037 / 3.7% | - | 1054.2 |
| BEVPlace++ | 301 (270) | 273 / 0 / 0 | 273 | 0 of 301 | 100.0 / 100.0 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.10, 0.24 | 17.9 |
| EgoNN | 301 (270) | 268 / 0 / 0 | 268 | 0 of 301 | 100.0 / 100.0 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.10, 0.23 | 19.9 |
| Scan Context | 301 (270) | 205 / 0 / 0 | 205 | 0 of 301 | 99.6 / 99.6 | 0.993 / 0.996 / 98.5% | 99.6 | 0.993 / 0.996 / 98.5% | 0.28, 0.44 | 6.1 |
| STD | 301 (270) | 297 / 1 / 0 | 297 | 0 of 301 | 80.0 / - | 1.000 / 1.000 / 100.0% | 79.6 | 1.000 / 1.000 / 100.0% | 0.19, 0.68 | 33.9 |
| BTC | 301 (270) | 261 / 1 / 12 | 261 | 0 of 301 | 91.1 / - | 0.969 / 0.941 / 94.1% | 91.1 | 0.969 / 0.941 / 94.1% | 0.11, 0.40 | 32.8 |

#### 08

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 2871 (305) | 152 / 301 / 0 | 401 | 0 of 2871 | - | 0.792 / 0.609 / 1.0% | - | 1.000 / 1.000 / 100.0% | 1.02, 0.32 | 98.0 |
| BEVPlace++ | 2871 (305) | 110 / 227 / 0 | 337 | 0 of 2871 | 91.5 / 97.4 | 0.887 / 0.876 / 18.4% | 99.4 | 1.000 / 1.000 / 100.0% | 1.11, 1.87 | 17.9 |
| EgoNN | 2871 (305) | 100 / 103 / 0 | 203 | 0 of 2871 | 83.6 / 95.4 | 0.915 / 0.898 / 55.4% | 92.9 | 0.956 / 0.936 / 90.5% | 1.09, 1.81 | 23.3 |
| Scan Context | 2871 (305) | 16 / 43 / 0 | 59 | 0 of 2871 | 82.3 / 91.1 | 0.695 / 0.709 / 42.6% | 92.6 | 0.701 / 0.756 / 38.6% | 1.19, 1.41 | 6.2 |
| STD | 2871 (305) | 61 / 229 / 6 | 264 | 2 of 2871 | 49.5 / - | 0.766 / 0.684 / 0.7% | 61.7 | 0.839 / 0.818 / 0.6% | 1.10, 1.13 | 24.3 |
| BTC | 2871 (305) | 24 / 104 / 0 | 122 | 1 of 2871 | 21.3 / - | 0.519 / 0.346 / 3.9% | 25.2 | 0.520 / 0.352 / 27.6% | 1.10, 1.05 | 19.3 |


### 2.2 Totals over the five test sequences (found, SemanticKITTI poses; wrong places; control answers)

| method | 00 | 02 | 05 | 06 | 08 | sum found | wrong places (KITTI poses) | control answers |
|---|---|---|---|---|---|---|---|---|
| ours | 654 | 179 | **693** | 194 | **401** | **2,121** | 0 | 0 |
| BEVPlace++ | **685** | **273** | 534 | 273 | 337 | 2,102 | 0 | 0 |
| EgoNN | 670 | **273** | 418 | 268 | 203 | 1,832 | 20 (02) | 0 |
| Scan Context | 586 | 196 | 297 | 205 | 59 | 1,343 | 0 | 0 |
| STD | 365 | 154 | 232 | **297** | 264 | 1,312 | 37 (02, 08) | 9 |
| BTC | 403 | 42 | 178 | 261 | 122 | 1,006 | 13 (02, 06) | 2 |

### 2.3 Time per query and map cost (test runs, own queries of all five sequences)

Each run alone among our jobs (at most 8 threads of ours), the user's work on the machine: load average 2.4-5.8
(KISS-Matcher 5.4-11.5 with its 8 cores). NVIDIA GeForce RTX 5090, AMD Ryzen 7 9800X3D. Median ms per query.

| method | descriptor / front-end | retrieval | pose / engine | whole call | map build 00 / 02 / 05 / 06 / 08 (s) | map size 00 / 02 / 05 / 06 / 08 (MB) |
|---|---|---|---|---|---|---|
| ours | 92.8 (object detection, processor) | - | 1.9 (engine, graphics processor) | 95.4 | 89 / 151 / 31 / 21 / 36 | landmarks and index 23 / 27 / 7 / 13 / 13; engine files 46 / 53 / 15 / 25 / 26 |
| BEVPlace++ | 16.8 | 0.1 | 0.6 | 17.9 | 41 / 48 / 15 / 9 / 15 | 612 / 723 / 217 / 185 / 269 (with the stored BEV images) |
| EgoNN (graphics processor) | 19.1 | 0.2 | 3.2 | 22.9 | 73 / 83 / 24 / 14 / 24 | 204 / 232 / 68 / 41 / 68 |
| Scan Context | 2.9 | 0.1 | 2.8 | 6.1 | 22 / 26 / 8 / 4 / 8 | 14 / 16 / 5 / 3 / 5 |
| STD | - | - | - | 30.7 (native 23.0) | 23 / 33 / 10 / 6 / 10 | 919 / 1,137 / 328 / 282 / 414 (stored clouds; descriptors built at start) |
| BTC | - | - | - | 21.3 (native 13.7) | 30 / 31 / 10 / 6 / 11 | as STD |
| KISS-Matcher C++ | 28.3 (query features) | 1,198.5 (matching) | 16.8 | 1,243.3 | 95 / 79 / 13 / 8 / 20 (joined map) | 407 / 582 / 122 / 93 / 270 (map points) |

### 2.4 What did not run or ran short

- **KISS-Matcher on the maps of 00, 02 and 08**: the server was stopped by the 10 GB memory limit while it computed
  the map features (joined maps of 34, 48 and 22.5 million points after the 0.1 m thinning); also its control runs
  against these maps. It ran on 05 and 06 (every 5th query): 12 and 0 found, and 12 found on the development data.
- STD and BTC ran on single scans; their papers use key frames of 10 accumulated scans (not run in stage 1).
- A first development run of our method used one landmark-map cache for every map (the cache is keyed by the parent
  folder of the map); it was discarded and run again before the thresholds were frozen.

### 2.5 Reproduction check

| method | value of the paper | measured here | reading |
|---|---|---|---|
| BEVPlace++ recall@1 at 5 m (00 / 02 / 05 / 06 / 08) | 100.0 / 99.3 / 100.0 / 100.0 / 99.1 | KITTI poses 99.9 / 99.0 / 98.0 / 100.0 / 91.5; SemanticKITTI poses 100.0 / 99.4 / 98.2 / 100.0 / 99.4 | reproduced except 05 (98.2 against 100.0; the earlier port of the repository gave 98.2 as well; not explained) and 08 with the KITTI poses: the 8-point gap is the pose file (the KITTI and SemanticKITTI poses of 08 differ by 2.8 m median at the revisits); with SemanticKITTI poses 99.4 |
| EgoNN recall@1 at 5 m, KITTI 00 | 97.4 (its own split: map = first 170 s) | 98.4 (BEVPlace++ split) | consistent (other split) |
| EgoNN pose success within 2 m and 5 deg, KITTI 00 | 99.7 (over the retrieval successes, ground truth refined by ICP) | found 670 of 682 positives (98.2%), KITTI poses | consistent |
| KISS-Matcher success | 100% (pairs of scans 10 m apart) | 12 found of 90 positives on 05, 0 of 54 on 06 (one scan against the whole map range) | not comparable: our task registers one scan against a 1-3 km map without a candidate; flagged, not a reproduction |
| Scan Context, STD | loop-closure curves only (every scan against all earlier scans) | - | not comparable in stage 1 |

## 2R. Stage 1 again with SemanticKITTI as the primary pose file (user decision of 2026-12-03)

Every map rebuilt with the SemanticKITTI poses; the queries, the split and the thresholds frozen in 8af0207 unchanged;
truth = SemanticKITTI poses. Outputs `data/work/demos/kitti_baselines/sem/`. Section 2 above stays as the reference
with the KITTI poses. KISS-Matcher ran alone with a 32 GB memory limit and 6 cores (every 5th query).

| method | 00 | 02 | 05 | 06 | 08 | sum found | wrong places | control answers |
|---|---|---|---|---|---|---|---|---|
| ours | 646 | 190 | **700** | 197 | **491** | **2,224** | 0 | 1 (08 against the map of 00) |
| BEVPlace++ | **685** | **273** | 534 | 273 | 337 | 2,102 | 0 | 0 |
| EgoNN | 670 | 273 | 417 | 268 | 203 | 1,831 | 18 (02) | 0 |
| Scan Context | 586 | 196 | 297 | 205 | 59 | 1,343 | 0 | 0 |
| STD | 366 | 154 | 232 | **297** | 289 | 1,338 | 39 (02, 08) | 9 |
| BTC | 404 | 42 | 178 | 261 | 128 | 1,013 | 13 (02, 06) | 2 |
| KISS-Matcher C++ (every 5th query) | 9 of 269 | 0 of 213 | 8 of 313 | 0 of 61 | 0 of 575 | 17 of 1,431 | 0 | 0 |

**KISS-Matcher memory** (peak resident memory of the server, map features computed once): 00 8.1 GB, 02 16.9 GB, 05
3.0 GB, 06 2.4 GB, 08 5.5 GB; with the Python process the job exceeded 10 GB on 00, 02 and 08 in section 2.4. Time
per query 1.2-4.1 s (median), most of it in the matching against the map features.

Pose error of the found answers with the SemanticKITTI poses (median): ours 0.05-0.19 m and 0.17-0.97 deg;
BEVPlace++ 0.07-0.43 m, 0.32-2.03 deg; EgoNN 0.09-0.41 m. The times of ours in these tables (about 2 ms) are engine
only, because the query landmarks came from the cache of section 2; the full time is in section 2.3 (95 ms).

#### 00

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1341 (679) | 646 / 0 / 0 | 646 | 0 of 1341 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.05, 0.20 | 2.4 |
| KISS-Matcher (C++) | 269 (137) | 9 / 0 / 0 | 9 | 0 of 269 | - | 0.103 / 0.045 / 2.2% | - | 0.103 / 0.045 / 2.2% | 0.13, 0.57 | 3530.2 |
| BEVPlace++ | 1341 (679) | 685 / 0 / 0 | 685 | 0 of 1341 | 100.0 / 100.0 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.07, 0.39 | 17.6 |
| EgoNN | 1341 (679) | 670 / 0 / 0 | 670 | 0 of 1341 | 98.8 / 99.3 | 0.996 / 0.991 / 99.1% | 98.8 | 0.996 / 0.991 / 99.1% | 0.10, 0.42 | 21.9 |
| Scan Context | 1341 (679) | 586 / 0 / 0 | 586 | 0 of 1341 | 98.7 / 99.1 | 0.975 / 0.983 / 92.3% | 98.7 | 0.975 / 0.983 / 92.3% | 0.27, 0.70 | 6.2 |
| STD | 1341 (679) | 366 / 0 / 0 | 366 | 1 of 1341 | 62.6 / - | 0.788 / 0.713 / 56.0% | 62.6 | 0.788 / 0.713 / 56.0% | 0.20, 1.01 | 42.1 |
| BTC | 1341 (679) | 404 / 1 / 0 | 404 | 1 of 1341 | 56.1 / - | 0.741 / 0.589 / 58.9% | 56.1 | 0.741 / 0.589 / 58.9% | 0.12, 0.51 | 28.3 |

#### 02

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1061 (309) | 190 / 0 / 0 | 190 | 0 of 1061 | - | 0.780 / 0.659 / 57.6% | - | 0.780 / 0.659 / 57.6% | 0.19, 0.97 | 2.1 |
| KISS-Matcher (C++) | 213 (62) | 0 / 0 / 0 | 0 | 0 of 213 | - | 0.000 / 0.000 / 0.0% | - | 0.000 / 0.000 / 0.0% | - | 4135.7 |
| BEVPlace++ | 1061 (309) | 273 / 13 / 0 | 273 | 0 of 1061 | 99.4 / 100.0 | 0.997 / 1.000 / 99.4% | 99.4 | 0.997 / 1.000 / 99.4% | 0.43, 0.99 | 17.7 |
| EgoNN | 1061 (309) | 273 / 14 / 18 | 273 | 0 of 1061 | 91.6 / 95.5 | 0.945 / 0.921 / 83.2% | 91.6 | 0.945 / 0.921 / 83.2% | 0.41, 0.99 | 25.2 |
| Scan Context | 1061 (309) | 196 / 33 / 0 | 196 | 0 of 1061 | 84.8 / 88.0 | 0.852 / 0.802 / 42.4% | 84.8 | 0.852 / 0.802 / 42.4% | 0.66, 1.04 | 6.3 |
| STD | 1061 (309) | 154 / 40 / 33 | 154 | 6 of 1061 | 48.5 / - | 0.616 / 0.536 / 13.3% | 48.5 | 0.616 / 0.536 / 13.3% | 0.31, 1.43 | 34.6 |
| BTC | 1061 (309) | 42 / 0 / 1 | 42 | 0 of 1061 | 12.3 / - | 0.234 / 0.133 / 13.3% | 12.3 | 0.234 / 0.133 / 13.3% | 0.12, 0.90 | 19.8 |

#### 05

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 1561 (445) | 700 / 0 / 0 | 700 | 0 of 1561 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.06, 0.21 | 2.1 |
| KISS-Matcher (C++) | 313 (89) | 8 / 0 / 0 | 8 | 0 of 313 | - | 0.171 / 0.099 / 5.6% | - | 0.171 / 0.099 / 5.6% | 0.06, 0.58 | 1403.7 |
| BEVPlace++ | 1561 (445) | 534 / 0 / 0 | 534 | 0 of 1561 | 98.2 / 98.7 | 0.993 / 0.987 / 98.7% | 98.2 | 0.993 / 0.987 / 98.7% | 0.10, 0.55 | 17.7 |
| EgoNN | 1561 (445) | 417 / 0 / 0 | 417 | 0 of 1561 | 95.3 / 98.0 | 0.983 / 0.966 / 96.6% | 95.3 | 0.983 / 0.966 / 96.6% | 0.10, 0.46 | 22.0 |
| Scan Context | 1561 (445) | 297 / 0 / 0 | 297 | 0 of 1561 | 94.8 / 95.3 | 0.917 / 0.923 / 82.5% | 94.8 | 0.917 / 0.923 / 82.5% | 0.37, 0.51 | 6.2 |
| STD | 1561 (445) | 232 / 0 / 0 | 232 | 0 of 1561 | 57.3 / - | 0.715 / 0.656 / 46.3% | 57.3 | 0.715 / 0.656 / 46.3% | 0.19, 1.00 | 29.6 |
| BTC | 1561 (445) | 178 / 0 / 0 | 178 | 0 of 1561 | 34.8 / - | 0.553 / 0.382 / 38.2% | 34.8 | 0.553 / 0.382 / 38.2% | 0.13, 0.50 | 19.1 |

#### 06

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 301 (270) | 197 / 0 / 0 | 197 | 0 of 301 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.05, 0.17 | 2.0 |
| KISS-Matcher (C++) | 61 (54) | 0 / 0 / 0 | 0 | 0 of 61 | - | 0.071 / 0.037 / 3.7% | - | 0.071 / 0.037 / 3.7% | - | 1249.4 |
| BEVPlace++ | 301 (270) | 273 / 0 / 0 | 273 | 0 of 301 | 100.0 / 100.0 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.09, 0.32 | 17.5 |
| EgoNN | 301 (270) | 268 / 0 / 0 | 268 | 0 of 301 | 100.0 / 100.0 | 1.000 / 1.000 / 100.0% | 100.0 | 1.000 / 1.000 / 100.0% | 0.09, 0.30 | 19.3 |
| Scan Context | 301 (270) | 205 / 0 / 0 | 205 | 0 of 301 | 99.6 / 99.6 | 0.993 / 0.996 / 98.5% | 99.6 | 0.993 / 0.996 / 98.5% | 0.28, 0.44 | 6.2 |
| STD | 301 (270) | 297 / 1 / 0 | 297 | 0 of 301 | 79.6 / - | 1.000 / 1.000 / 100.0% | 79.6 | 1.000 / 1.000 / 100.0% | 0.18, 0.69 | 30.1 |
| BTC | 301 (270) | 261 / 1 / 12 | 261 | 0 of 301 | 91.1 / - | 0.969 / 0.941 / 94.1% | 91.1 | 0.969 / 0.941 / 94.1% | 0.11, 0.45 | 31.3 |

#### 08

| method | queries (positives) | found / near / wrong, KITTI poses | found, SemanticKITTI poses (re-anchored) | control answers | recall@1 / @5 | max F1 / AP / recall at 100% precision | SemanticKITTI: recall@1 | SemanticKITTI: max F1 / AP / recall at 100% precision | found: median error (m, deg) | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours (objects, triples) | 2871 (337) | 491 / 0 / 0 | 491 | 1 of 2871 | - | 1.000 / 1.000 / 100.0% | - | 1.000 / 1.000 / 100.0% | 0.10, 0.43 | 2.1 |
| KISS-Matcher (C++) | 575 (67) | 0 / 0 / 0 | 0 | 0 of 575 | - | 0.000 / 0.000 / 0.0% | - | 0.000 / 0.000 / 0.0% | - | 3023.7 |
| BEVPlace++ | 2871 (337) | 337 / 0 / 0 | 337 | 0 of 2871 | 99.4 / 100.0 | 1.000 / 1.000 / 100.0% | 99.4 | 1.000 / 1.000 / 100.0% | 0.11, 2.03 | 17.5 |
| EgoNN | 2871 (337) | 203 / 0 / 0 | 203 | 0 of 2871 | 92.9 / 96.4 | 0.954 / 0.935 / 90.8% | 92.9 | 0.954 / 0.935 / 90.8% | 0.13, 1.89 | 22.2 |
| Scan Context | 2871 (337) | 59 / 0 / 0 | 59 | 0 of 2871 | 92.6 / 92.9 | 0.701 / 0.756 / 38.6% | 92.6 | 0.701 / 0.756 / 38.6% | 0.39, 1.86 | 6.1 |
| STD | 2871 (337) | 289 / 1 / 6 | 289 | 2 of 2871 | 61.7 / - | 0.871 / 0.887 / 69.7% | 61.7 | 0.871 / 0.887 / 69.7% | 0.19, 1.05 | 23.7 |
| BTC | 2871 (337) | 128 / 0 / 0 | 128 | 1 of 2871 | 25.2 / - | 0.528 / 0.359 / 35.9% | 25.2 | 0.528 / 0.359 / 35.9% | 0.18, 1.11 | 20.1 |


## 3. Reading

1. Over all five sequences ours finds the most (2,121) with 0 wrong places and 0 control answers; BEVPlace++ (KITTI
   weights, trained on the map range of 00) is close (2,102), also with 0 wrong.
2. Ours is weaker than the learned methods on 02 and 06 and stronger on 05 and 08. On 05 and 08 ours finds queries
   farther than 5 m from every map frame (693 found with 446 positives on 05), which a retrieval of the nearest map
   scan cannot answer within 2 m.
3. The cost of ours is the object detection (93 ms per HDL-64E scan on the processor); the engine needs 1.9 ms.
4. The pose file matters on 02 and 08: with the KITTI poses many right answers fall between 2 and 15 m (near), for
   every method alike.

## 4. Open decisions

1. The primary pose file: the SemanticKITTI poses agree at the revisits; the BEVPlace++ value for 08 matches them.
2. KISS-Matcher on the large maps: a higher memory limit than 10 GB (or leave the row out); it found little where it
   ran.
3. Our weaker sequences 02 and 06: a front-end study on the development data (the HDL-64E has 64 rings; the
   front-end kept its Boreas values).
4. STD and BTC with their own key frames of 10 accumulated scans; stage 2 (loop closure, MulRan, NCLT).

## Code

- `scripts/kitti_baselines/kitti.py` (scans, poses, splits), `run_kitti.py` (one method, one sequence; the adapters of
  `scripts/spires_baselines/run.py` and our method), `eval_kitti.py` (thresholds, tables), `kchain.sh` (runs one after
  the other). Options added to the Spires scripts, off by default: `job.sh` CORES (CPU cores of a job),
  `egonn_adapter.py` EGONN_GROUND (ground cut).
