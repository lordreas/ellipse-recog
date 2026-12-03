# Ours and the baselines on KITTI odometry (stage 1: map and queries inside one sequence)

Agent "spires-baselines", 2026-12-03, branch `kitti-baselines` (from `spires-baselines` at e300f3e). Task of the
lead: benchmark our method and the baselines of [spires_baselines.md](spires_baselines.md) on KITTI odometry, with
the map and the queries taken from one sequence. Code: `scripts/kitti_baselines/`; outputs
`data/work/demos/kitti_baselines/` (main checkout).

## Summary

(Written after the runs.)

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


## Code

- `scripts/kitti_baselines/kitti.py` (scans, poses, splits), `run_kitti.py` (one method, one sequence; the adapters of
  `scripts/spires_baselines/run.py` and our method), `eval_kitti.py` (thresholds, tables), `kchain.sh` (runs one after
  the other). Options added to the Spires scripts, off by default: `job.sh` CORES (CPU cores of a job),
  `egonn_adapter.py` EGONN_GROUND (ground cut).
