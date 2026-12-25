# SegMap as a baseline row on the six LiDAR test sets

Agent "segmap", 2026-12-15, branch `next/segmap` (from `devel` at ccb32df). Code: [scripts/segmap/](../scripts/segmap/).
Outputs: `data/work/demos/segmap/` and the stored layout of the baselines (method name `segmap_j10`). Protocol,
splits, count forms, threshold rule and tables: those of the UniLGL rows ([baseline_unilgl.md](baseline_unilgl.md)),
read by the same evaluation code.

**Summary.** SegMap ran with the released weights (`segmap64`, the user's zip) as a Python port of the
authors' CNN loop-closure configuration (geometric verification by the same PCL class), on the six test sets with the
protocol, count forms and threshold rule of the UniLGL rows, each test sequence once; the input-filter step and the
thresholds were frozen on development data before the first test run (commits 1798e8b, 76fd92e). Input: 10 joined
scans (query joined with the stored odometry, as UniLGL's second row). SegMap finds 382 / 98 / 410 / 49 / 0 / 14
queries (KITTI global localisation / KITTI loop closure / MulRan loop closure / MulRan across sessions / NCLT / MulRan
Sejong; all queries, within 2 m and 5 deg) with 0 / 2 / 2 / 2 / 0 / 6 false answers (12 in all): the fewest found of
every row on every set (form (b): 0-25% of UniLGL's 10-scan row, 0-15% of our single-scan row). 298 of its 382 KITTI
stage-1 answers are on 05 and 06, the training sequences of the released weights. On the other sensors the descriptor
does not retrieve the true map segment (NCLT, MulRan: among the 25 nearest for 2% of the segments that have one;
KITTI 11%). Full chain 167-196 ms per query on the processor (median); target map 0.6-1.0 MB per km. With the authors'
own local map (every scan within 50 m) instead of 10 scans SegMap finds three times more on the KITTI 13 development
queries (209 against 71 of 832, no wrong place; section 4.1); the published value (about 52% of the last 1,350 KITTI 00
scans) is for that form, the row here finds 5.4% of the same KITTI 00 queries.

SegMap (Dube et al., RSS 2018; IJRR 2020, arXiv 1909.12837): the local map (accumulated scans, ground removed, voxel
grid 0.1 m) is cut into segments by Euclidean region growing; a 3-D CNN turns each segment (a 32 x 32 x 16 occupancy
grid and its scale) into 64 values; every query segment retrieves its 25 nearest map segments in descriptor space;
geometric consistency grouping of the segment centroids keeps the largest consistent set (at least 6
correspondences); its RANSAC transform is the 6-DoF pose of the query in the map.

## 1. Set-up

### 1.1 Code

- `github.com/ethz-asl/segmap`, commit `7b9b2581cdf2de92e29df8c8ea7fcb6909acf617` (master, 2021-03-17), and its
  dependency `github.com/ethz-asl/laser_slam`, commit `4aabe54b7b1a6aeda5592ac78734ded59f5c50ce` (input filters,
  local-map queue); cloned in `data/work/envs/segmap/code/` and used read only, as the reference of the port. Licence:
  BSD (README).
- The ROS1 / catkin build was not made. The port (`scripts/segmap/segmap_core.py`) follows the C++ source step by
  step (section 3). The geometric verification is library code in the original: here it is the same library,
  `pcl::GeometricConsistencyGrouping` of the system PCL 1.14 (the release used PCL 1.7/1.8), called through
  `scripts/native/segmatch_native.cpp` (written for the SegMatch baseline, [lidar_baseline_seg.md](lidar_baseline_seg.md)),
  built into `data/work/envs/segmap/native/libsegmatch_native.so`.
- Values: the authors' CNN loop-closure configuration `segmapper/launch/kitti/cnn_kitti_loop_closure.yaml` and its
  input filters `input_filters_outdoor.yaml`, and the constants of `segmatch/include/segmatch/descriptors/cnn.hpp`.

### 1.2 Environment

`scripts/segmap/setup_env.sh`: `data/work/envs/segmap/venv`, Python 3.12, tensorflow-cpu 2.18.0 (the TF 1 checkpoint
runs in `tf.compat.v1`: `import_meta_graph` and `Saver.restore`), numpy 2.0.2, scipy 1.18.1, pandas, pyarrow (and numba, not used); 1.8 GB.
The repository environment is not changed. The network runs on the processor (the release ran TensorFlow 1.8 on a
GPU or a processor); every other step of SegMap runs on the processor in the original too.

### 1.3 Weights

The user put `segmap.zip` (MD5 `2e62c3f6a61584d095de3bef24e24eab`; folder `segmap/`, files of 2021-02-15/16) in
Downloads; unzipped (Downloads untouched) to `data/work/envs/segmap/weights/segmap/`:

| File | Bytes | MD5 |
|---|---|---|
| `graph.pb` | 589,412 | `5e6af4fe9c8d2d23d6163d009a125dfc` |
| `model.ckpt.data-00000-of-00001` | 110,389,224 | `b19f83546da843f7de1227cc17edbd0e` |
| `model.ckpt.index` | 2,584 | `f7c124b0fb988fcd17607c8e5c172239` |
| `model.ckpt.meta` | 338,428 | `9b60e64dfc2b91cd3e839a3a6e81fdb0` |
| `checkpoint` | 167 | `3725a8fc22e6387b5d5efa0d9966c3b8` (names `.../trained_models/segmap64/model.ckpt`) |

The checkpoint is `segmap64`, the model of the launch file. It loads in TF 2.18 without a change: inputs
`InputScope/input` (N, 32, 32, 16, 1) and `scales` (N, 3), output `OutputScope/descriptor_read` (N, 64), `training` a
placeholder with default False (batch normalisation and dropout in inference form); 9.2 million trainable values
(encoder, classifier and decoder). The descriptor is the same for a batch of one and a batch of many.

**Training data of the weights** (IJRR paper, section 5.2: "Sequences 05 and 06 are used for generating training
and testing data, whereas sequence 00 is solely used for validation"): KITTI 05 and 06 are training data, 00 the
authors' validation sequence. All three are test sequences here (KITTI global localisation and loop closure). MulRan
and NCLT are held out. The semantics network of the launch file (`segmap64_semantics`, cars) is not in the zip.

## 2. Input per sensor

The scans are those of the stored baselines (`data.py`, as UniLGL section 2: KITTI every point; MulRan points within
1 m removed; NCLT levelled, z up). SegMap's input filters (`input_filters_outdoor.yaml`, applied by laser_slam before
the local map) per scan in its own frame:

| Filter | Authors (KITTI) | KITTI here | MulRan here | NCLT here |
|---|---|---|---|---|
| FixStepSampling (every k-th point) | k = 9 | k = 1 (development choice) | k = 1 | k = 1 |
| BoundingBox, z >= | -1.0 m (ground 1.73 m below the sensor: 0.73 m above the road) | -1.0 m | -0.90 m (ground measured at -1.63 m) | +0.48 m (ground measured at -0.25 m) |
| MaxDist | 50 m | 50 m | 50 m | 50 m |

The ground level was measured as the mode of z at 4-15 m (KITTI, MulRan; 15 scans of each of 2-3 development and map
sequences: KITTI -1.73 / -1.78 m, MulRan -1.63 m on Riverside03, DCC01, Sejong01) and as the low percentiles at 3-10 m
(NCLT, -0.2 to -0.3 m; the NCLT frame is the levelled body frame, sensor 0.96 m above it). The KITTI rule (0.73 m
above the road) moves to the other sensors.

Choice of the step (development, `run_all.sh choice`, KITTI stage-1 queries of 07, 09, 13, 15, 16, 18; 3,019 queries;
top-1 within 2 m and 5 deg without a threshold; `data/work/demos/segmap/choice.json`):

| Step | Answers | Top-1 found, RANSAC pose | Top-1 found, least-squares pose on the RANSAC inliers | Wrong (> 15 m) | Frozen |
|---|---|---|---|---|---|
| 1 | 310 | 302 | 303 | 0 | **1** |
| 9 (authors'; MulRan 3, NCLT 4 for the same points per scan) | 155 | 153 | 153 | 0 | |

The step was frozen (commit 1798e8b) on a first count without the cluster rule of section 3, deviation 7 (step 1:
518 answers, 475 found; step 9: 183, 178); the rows were made again with the rule before the thresholds (table above,
11:50); the choice is the same.

Reason: the authors' local map holds every scan within 50 m (about 50-100 scans at KITTI speed), each thinned to a
ninth; 10 joined scans thinned to a ninth give a third of the voxels and a third of the segments (KITTI 07 frame 500:
33,593 against 103,584 voxels, 20 against 96 segments). Unthinned, 10 scans give about the point density the authors'
local map has. Step 1 is frozen for all three sensors (`configs/lidar_benchmarks/segmap_frozen.json`). The pose
stays the authors' (RANSAC model of the best sample, no refinement): the least-squares refit finds 1 more of 3,019
and is not used.

## 3. Method and deviations

Port `scripts/segmap/segmap_core.py`; runner `run_segmap.py` (task specification, row fields and plans of
`scripts/unilgl/run_unilgl.py`). Stages and values:

| Step | Original (file) | Here |
|---|---|---|
| input filters | libpointmatcher filters of laser_slam (`input_filters_outdoor.yaml`) | section 2 |
| local map | LocalMap: every scan within 50 m (x, y) of the robot, joined with the laser_slam trajectory; voxel grid 0.1 m, centroid per voxel, at least 1 point (`cnn_kitti_loop_closure.yaml`) | query: scan i and the 9 scans before it, joined in the frame of scan i with the stored scan-to-scan GICP odometry (the files of UniLGL section 13.1); map entry: scans i-9 .. i of the map drive joined with the map poses of the protocol; voxel grid 0.1 m (centroid); radius 50 m in x, y |
| segmentation | IncrementalEuclideanDistance, radius_for_growing 0.2 m, 100-15,000 points | connected components of the 0.2 m neighbour graph of the voxel centroids (SciPy k-d tree); 100-15,000 points |
| CNN input | `cnn.cpp`: alignment of the x-y main axis with x (2-D covariance), turned by pi if fewer than half the points lie below the middle in y; scale = extent of the aligned box; grid 32 x 32 x 16 with at least 0.1 m per cell; occupancy 1 / 0 around the centroid | the same formulas in single precision |
| descriptor | `OutputScope/descriptor_read`, 64 values, released `segmap64` | the same graph and weights (TF 2.18, `tf.compat.v1`, processor) |
| target map | segments transferred after every segmentation; `filterNearestSegmentsInCloud` (centroids within 2 m: the older segment stays and takes the features of the newer) | the segments of every map entry in entry order with the same rule; each descriptor version keeps its validity interval, so a loop-closure query (map entries before i - 100 frames, MulRan 90 s) sees the target as it was then |
| retrieval | libnabo k-d tree, 25 nearest (`n_nearest_neighbours`), the 64 CNN values (`knn_feature_dim` 64); no hard threshold, no second stage; target of at least 50 segments | exact 25 nearest by squared L2 distance over the valid versions |
| verification | `GeometricConsistencyRecognizer` (`recognizer_type: "Simple"`): `pcl::GeometricConsistencyGrouping`, resolution 0.6 m, threshold min_cluster_size - 1 = 5; clusters of at least 6 kept; transformations sorted by cluster size | the same PCL class (PCL 1.14) with the same values; clusters of at least 6 after PCL's RANSAC rejector |
| pose | the first (largest) candidate transformation: PCL's RANSAC model of the cluster (3 centroids, no refinement) | the same; T_map_query directly (the target is in map coordinates); no registration after it |
| decision | a loop closure for every cluster of at least 6 | score = size of the largest cluster; accept above the threshold of the task (stored rule, section 5) |

Row fields (stored layout of each task, method `segmap_j10`): `est` (4 x 4 map <- query), `cand` (one map entry: the
entry nearest to the mean target centroid of the cluster among the allowed entries, as `SegMatch::recognize` picks the
target pose of a loop closure; it is not a retrieval ranking), `score`, `second` (size of the second cluster),
`clusters`, `n_q` / `n_t` (query segments, valid target segments), `n_corr`, `inliers`, `ransac_failed`, `est_alt`
(least-squares pose on the RANSAC inliers, development diagnosis), `seg_s` (time of the query's local map and
segments in the bulk run), `wall_s`.

Deviations, in full:

1. **Local map: 10 scans** (the row form asked for, as UniLGL section 13) instead of every scan within 50 m; query
   side joined with the stored odometry, not laser_slam's ICP trajectory.
2. **Input-filter step 1** instead of 9 (section 2; development choice), and the ground limit moved to MulRan and NCLT
   by the KITTI rule (0.73 m above the road).
3. **Segmentation in one pass per local map** instead of the incremental segmenter (which keeps segment identities
   over time and re-describes a segment when it has grown by 10%). Segments that touch each other in the 10-scan map
   are the same; the authors' segments are views of a longer accumulation.
4. **Target map from map entries** (KITTI every frame; MulRan, NCLT one per 1 m) instead of every segmentation of the
   drive; duplicate rule as the original; the descriptor versions are kept for the loop-closure tasks.
5. **No car filter** (`do_not_use_cars: true` in the launch file): the semantics network is not in the released zip.
6. **Network on the processor** (TF 2.18 CPU build) instead of TF 1.8; the descriptor is the same function of the same
   weights.
7. **PCL 1.14** instead of the PCL of 2018 (1.7/1.8). In 1.14 the grouping returns each cluster after its RANSAC
   rejector; clusters of fewer than 6 then give no answer (the recognizer's rule). The order of equal-distance
   correspondences in PCL's sort is that of PCL 1.14.
8. **RANSAC failure**: when PCL's RANSAC finds no sample, it returns the identity; then the cluster is fitted
   (Kabsch) and answered, flagged `ransac_failed` (as the SegMatch baseline, deviation 6).
9. **Exact nearest neighbours** instead of libnabo's k-d tree (libnabo's search with epsilon 0 is exact too); the
   libnabo loop stops at index 0 (`if (indices[i] == 0) break;`), which drops matches to the first target segment:
   not copied.
10. **Decision threshold** on the cluster size per task by the stored rule (all baselines); the original answers every
    cluster of at least 6.
11. **Time filter of matches** (`min_time_between_segment_for_matches_s` 60 within one track) replaced by the
    protocol's exclusion of the map entries (loop closure: entries before i - 100 frames or 90 s).

## 4. Sanity check

Three checks (development data unless stated; `eval_segmap.py sanity`, `data/work/demos/segmap/sanity_07.json`):

**KITTI 07, stage-1 form** (map frames 0-844, 56 queries, all with a map frame within 5 m; SemanticKITTI poses):

| KITTI 07, 56 queries | Answers | Found (2 m, 5 deg) | Wrong | Median error of the found |
|---|---|---|---|---|
| SegMap, 10 joined scans (the row; query joined with the odometry) | 22 | 22 (39%) | 0 | 0.19 m, 0.55 deg |
| SegMap, ORACLE query (joined with the ground truth) | 31 | 31 (55%) | 0 | 0.21 m, 0.72 deg |
| UniLGL, 10 joined scans (stored row) | 56 | 46 (82%) | 1 | 0.53 m, 1.12 deg |
| UniLGL, single scan (stored row) | 56 | 37 (66%) | 0 | 0.48 m, 1.17 deg |

When it answers, the pose is within 0.2 m and 1 deg (median), and no answer on this sequence is wrong: the
descriptor and its input are right. The odometry costs 9 of 31 answers against the ORACLE query.

### 4.1 Published number and the authors' local map

The IJRR paper (section 5.7, Fig. 10) localises the last 1,350 scans of KITTI 00 against a map of the first 3,000
("SegMap retrieves poses for a larger number of scans ... The results saturate at about 52% as not all query
positions overlap with the target map, with only 65% of them being within a radius of 50 m from the map"), with its
own local map (every scan within 50 m) and on 00, the authors' validation sequence. The same task here is the stage-1
test sequence 00 (map frames 0-2999, 1,341 queries from frame 3200): **72 found (5.4%)**, 0 wrong.

To see how much of that gap comes from the 10-scan local map, a development diagnosis (`diag_localmap.py`, not a
row) ran the authors' local map: every earlier scan within 50 m (x, y), the authors' input filter (every 9th point),
a segmentation at every map scan; the query side uses only the scans after the map part, joined with the odometry:

| Development sequence, stage-1 queries | Queries | Row (10 joined scans): found / wrong | Authors' local map: answers, found / within 5 m / wrong |
|---|---|---|---|
| KITTI 07 (every 2nd query) | 28 | 11 / 0 | 14, 14 / 14 / 0 |
| KITTI 13 (every 2nd query) | 832 | 71 / 0 | 270, 209 / 269 / 0 |

With its own local map SegMap finds three times more on KITTI 13 (25% found, 32% within 5 m of 832, no wrong place);
the paper's 52% is within 5 m on a sequence with more overlap. The row asked for (10 joined scans, the input of
UniLGL's second row) is therefore not SegMap's best form; a row with the authors' local map would need a new
development and test pass (about 5-6 h of processor time for the six sets; not run, see the summary).

## 5. Development and frozen values

Procedure (`run_all.sh dev`, 2026-12-15 10:58-11:40, then the rows again at 11:44-11:48 after the cluster rule of
deviation 7 was added; 0 failed jobs): every development run of the stored protocol (as UniLGL section 5: stage 1
KITTI 07, 09, 13, 15, 16, 18 own and control, negatives 03, 04, 10; KITTI loop closure of the nine sequences and
controls; MulRan loop closure Riverside03 and control; MulRan Riverside01 -> 03 and control; NCLT 2012-05-26 and
2012-08-20 against 2012-01-15 and controls against KITTI 00). One score (the size of the largest cluster), so no score
choice. Threshold per task by the stored rule (the largest score of a wrong place beyond 15 m or of a control or
negative answer; accept above it); `eval_segmap.py devrule`, `thresholds` (written under `segmap_j10` into the five
`thresholds.json`, other keys untouched).

| Development set | Queries | Answers (cluster of at least 6) | Top-1 found / wrong, no threshold | Threshold | Found / near / wrong at it |
|---|---|---|---|---|---|
| Stage 1, KITTI 07-18 (+ control, negatives) | 3,019 (+ 3,476) | 310 (+ 0) | 302 / 0 | none (no wrong answer: every cluster of 6) | 302 / 8 / 0 |
| KITTI loop closure 07-18, 03, 04, 10 (+ control) | 13,679 (+ 1,146) | 257 (+ 0) | 196 / 58 | 7 | 50 / 0 / 0 |
| MulRan loop closure Riverside03 (+ control) | 5,301 (+ 531) | 140 (+ 0) | 132 / 1 | 6 | 40 / 1 / 0 |
| MulRan Riverside01 -> 03 (+ control), also Sejong | 5,301 (+ 531) | 4 (+ 0) | 2 / 0 | none | 2 / 2 / 0 |
| NCLT 2012-05-26, 2012-08-20 (+ control) | 11,012 (+ 1,103) | 7 (+ 2) | 0 / 7 | 7 | 0 / 0 / 0 |

0 control answers at every threshold. Frozen before the first test run: `configs/lidar_benchmarks/segmap_frozen.json`
(commit 76fd92e): step 1 for all sensors, RANSAC pose, thresholds stage 1 none (the cluster rule), KITTI loop
closure 7, MulRan loop closure 6, MulRan across sessions none (also Sejong), NCLT 7. The KITTI loop-closure wrong
places (58 of 257 answers, clusters of 6-7) are on 09, 03, 04, 10, 15 and 18, where the drive has few or no revisits.

**Why MulRan across sessions and NCLT give almost nothing** (segment funnel, development; for 40 queries per set the
query segments placed with the true pose; `n_t` = valid target segments):

| Set | Target segments | Query segments | with a target segment within 1 m | of them, the true one among the 25 nearest | rank of the true one, median |
|---|---|---|---|---|---|
| KITTI 13 (stage 1) | 3,921 | 3,211 | 972 (30%) | 104 (11%) | 615 (16% of the target) |
| MulRan Riverside03 -> 01 | 14,805 | 2,871 | 307 (11%) | 7 (2%) | 4,122 (28%) |
| NCLT 2012-05-26 -> 01-15 | 29,037 | 4,125 | 1,413 (34%) | 24 (2%) | 7,738 (27%) |

The segments are there (a third of the NCLT query segments has a map segment within 1 m), but the descriptor, trained
on KITTI HDL-64E segments, does not retrieve them on the OS1-64 and HDL-32E maps, which are also 4-7 times larger. With
the query placed by the ground truth (ORACLE) instead of the odometry, 72 NCLT queries with a map entry within 5 m
give no answer either (both forms: 0 of 72); the odometry is not the cause.

## 6. Stored map size

Per target segment SegMap needs its centroid (3 x float32) and its 64-value descriptor (float32): 268 bytes. The
final target (the last descriptor version of each segment) of the maps of the timing sets (`run_segmap.py size`,
`data/work/demos/segmap/map_size_j10.json`):

| Map | Entries | Target segments (per km) | MB per km, centroid and descriptor | MB per km with the segment points (voxel centroids, 3 x float32; SegMap keeps them for reconstruction, not needed to localise) |
|---|---|---|---|---|
| KITTI 13, frames 0-1416 (1.21 km) | 1,417 | 3,921 (3,236) | 0.87 | 34.5 |
| NCLT 2012-01-15, one per 1 m (7.54 km) | 6,749 | 29,037 (3,853) | 1.03 | 28.6 |
| MulRan Riverside01, one per 1 m (6.43 km) | 4,547 | 14,805 (2,303) | 0.62 | 19.7 |

For comparison: ours 1.2 MB per km, BEVPlace++ 96-103 MB per km, UniLGL 197-457 MB per km (single scan) in the
authors' forms ([baseline_unilgl.md](baseline_unilgl.md) section 6).

## 7. Commands

    scripts/segmap/run_all.sh setup      # venv, native PCL grouping, weights md5 (expected section 1.3)
    scripts/segmap/run_all.sh choice     # step 1 against 9; eval_segmap.py choice; freeze --step --pose; commit
    scripts/segmap/run_all.sh dev        # development runs, ORACLE query on KITTI 07, devrule, sanity;
                                         # then eval_segmap.py thresholds; freeze --with-thresholds; commit
    scripts/segmap/run_all.sh test       # each test sequence once
    scripts/segmap/run_all.sh time       # 400 queries per sensor, processor, nothing else running
    scripts/segmap/run_all.sh tables     # tables, per sequence, map size

`scripts/segmap/chain.sh` runs the stages of a phase (segments, merges, targets, query runs, merges) with 10
processes, each under `scripts/tools/mem_run.sh` (4 GB) with one thread; jobs whose output exists are skipped.

## 8. Results (test sets, each test sequence once, 2026-12-15 11:48-13:24)

`run_all.sh test` (`chain.sh test`): 233 jobs, 0 failed, no per-query error. Rows in the stored layout, method
`segmap_j10` (section 10). Tables: `eval_segmap.py tables` (the code of `eval_unilgl.py tables`;
`data/work/demos/segmap/tables_segmap_j10.md`, `.json`, `counts_b_segmap_j10.json`); per sequence:
`eval_segmap.py perseq` (`perseq_segmap_j10.json`). Test sets, R, count forms and the rows of ours, BEVPlace++ and
UniLGL as [baseline_unilgl.md](baseline_unilgl.md) sections 9 and 13.4 (the stored rows, read again by the same code;
equal to the values there).

**Form (a), papers' rule**: TP by place / by pose (answers on positives, of them beyond R); R100 (a) %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 1,958 / 1,944 (1,958, 0); 96.1 | 2,050 / 2,035 (2,050, 0); 94.2 | 7,325 / 7,276 (7,340, 15); 61.0 | 4,467 / 2,710 (5,353, 886); 0.0 | 21,889 / 20,488 (21,909, 20); 45.8 | 11,366 / 10,406 (11,473, 107); 5.2 |
| Ours, single scan (final design) | 1,963 / 1,963 (1,963, 0); 96.3 | 2,056 / 2,056 (2,056, 0); 94.7 | 7,379 / 7,352 (7,379, 0); 99.4 | 4,532 / 2,779 (5,403, 871); 0.0 | 19,812 / 19,565 (19,812, 0); 82.5 | 10,419 / 9,577 (10,544, 125); 1.8 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 | 10,418 / 9,561 (11,036, 618); 1.1 |
| UniLGL | 1,219 / 1,167 (1,224, 5); 46.1 | 1,051 / 1,016 (1,052, 1); 45.4 | 3,271 / 3,269 (3,272, 1); 42.5 | 2,068 / 961 (2,360, 292); 0.0 | 8,457 / 7,585 (8,563, 106); 1.3 | 1,911 / 1,500 (2,072, 161); 0.4 |
| UniLGL, 10 joined scans | 1,573 / 1,489 (1,581, 8); 41.9 | 1,497 / 1,430 (1,499, 2); 40.5 | 5,324 / 5,304 (5,326, 2); 68.1 | 2,424 / 1,238 (2,780, 356); 0.3 | 9,573 / 8,840 (9,604, 31); 19.5 | 2,397 / 1,894 (2,474, 77); 0.2 |
| SegMap, 10 joined scans | 372 / 366 (372, 0); 18.2 | 85 / 85 (86, 1); 2.1 | 410 / 392 (410, 0); 5.4 | 139 / 49 (200, 61); 0.0 | 0 / 0 (0, 0); 0.0 | 18 / 14 (20, 2); 0.0 |

Positives: 2,040 / 2,181 / 7,648 / 6,520 / 24,168 / 16,899.

**Form (b), all queries**: found / near / wrong, c = control answers; R100 (b) %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / 1, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | 10,413 / 2,107 / 0, c 0; 75.1 |
| Ours, single scan (final design) | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 9,579 / 1,942 / 0, c 0; 78.5 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 9,561 / 2,124 / 464, c 0; 11.9 |
| UniLGL | 1,175 / 57 / 1, c 0; 15.8 | 1,020 / 36 / 0, c 0; 6.9 | 3,278 / 3 / 0, c 0; 22.7 | 962 / 1,446 / 1, c 0; 11.2 | 7,692 / 990 / 22, c 4; 13.4 | 1,500 / 946 / 99, c 0; 1.3 |
| UniLGL, 10 joined scans | 1,520 / 92 / 2, c 0; 18.7 | 1,457 / 69 / 7, c 0; 6.8 | 5,409 / 23 / 0, c 0; 26.5 | 1,238 / 1,655 / 3, c 0; 14.7 | 9,002 / 810 / 9, c 0; 23.4 | 1,895 / 1,120 / 20, c 0; 6.2 |
| SegMap, 10 joined scans | 382 / 8 / 0, c 0; 5.4 | 98 / 0 / 2, c 0; 0.3 | 410 / 20 / 2, c 0; 0.8 | 49 / 175 / 2, c 0; 0.1 | 0 / 0 / 0, c 0; 0.0 | 14 / 16 / 5, c 1; 0.0 |

Queries: 7,135 / 17,135 / 21,421 / 8,140 / 27,970 / 18,235. False answers of SegMap (wrong places + control answers):
0 / 2 / 2 / 2 / 0 / 6 (12 in all; UniLGL 10 joined scans 41, single scan 127, BEVPlace++ 522, ours 1).

**Form (c), scan overlap of at least 20%**: found / near (2-15 m) / wrong among the counted queries; recall %; false
answers over all queries; R100 by the full sweep %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,609 / 4 / 0; 87.5; 0; 88.7 | 3,159 / 3 / 0; 72.4; 1; 69.5 | 9,952 / 120 / 0; 90.2; 0; 92.1 | 2,861 / 1,165 / 0; 53.6; 0; 60.5 | 22,084 / 298 / 0; 82.5; 0; 86.3 | 10,237 / 57 / 0; 66.1; 0; 87.1 |
| Ours, single scan (final design) | 2,460 / 0 / 0; 82.5; 0; 82.8 | 2,957 / 0 / 0; 67.8; 0; 69.6 | 9,889 / 27 / 0; 89.6; 1; 89.2 | 2,886 / 1,158 / 0; 54.0; 0; 58.3 | 20,858 / 20 / 0; 77.9; 0; 80.2 | 9,408 / 26 / 0; 60.7; 0; 91.0 |
| BEVPlace++ | 2,093 / 7 / 0; 70.2; 0; 70.6 | 2,233 / 7 / 2; 51.2; 2; 46.8 | 6,963 / 4 / 0; 63.1; 0; 65.3 | 2,823 / 1,082 / 47; 52.9; 47; 25.6 | 19,872 / 103 / 9; 74.2; 9; 64.3 | 9,429 / 233 / 410; 60.9; 464; 13.7 |
| UniLGL | 1,170 / 51 / 0; 39.2; 1; 37.6 | 1,015 / 32 / 0; 23.3; 0; 27.0 | 3,278 / 3 / 0; 29.7; 0; 44.0 | 962 / 766 / 1; 18.0; 1; 17.1 | 7,692 / 573 / 22; 28.7; 26; 14.0 | 1,455 / 122 / 69; 9.4; 99; 1.4 |
| UniLGL, 10 joined scans | 1,515 / 83 / 2; 50.8; 2; 44.5 | 1,453 / 64 / 1; 33.3; 7; 26.7 | 5,409 / 22 / 0; 49.0; 0; 51.4 | 1,238 / 920 / 3; 23.2; 3; 22.4 | 9,002 / 538 / 9; 33.6; 9; 24.5 | 1,842 / 106 / 16; 11.9; 20; 7.0 |
| SegMap, 10 joined scans | 382 / 3 / 0; 12.8; 0; 12.8 | 98 / 0 / 1; 2.2; 2; 1.1 | 410 / 5 / 0; 3.7; 2; 1.6 | 49 / 56 / 1; 0.9; 2; 0.2 | 0 / 0 / 0; 0.0; 0; 0.0 | 14 / 1 / 2; 0.1; 6; 0.0 |

**Per test sequence (form (b) at the frozen threshold; answers within 2 m and 5 deg without a threshold, i.e. every
cluster of at least 6):**

| Set | Sequence: queries, found / near / wrong, found without threshold |
|---|---|
| KITTI global loc. | 00: 1,341, 72 / 0 / 0, 72; 02: 1,061, 0 / 0 / 0, 0; **05** (training data of the weights): 1,561, 160 / 2 / 0, 160; **06** (training data): 301, 138 / 5 / 0, 138; 08: 2,871, 12 / 1 / 0, 12 |
| KITTI loop closure | 00: 4,541, 9 / 0 / 0, 71; 02: 4,661, 0 / 0 / 0, 0; **05**: 2,761, 39 / 0 / 0, 123; **06**: 1,101, 48 / 0 / 2, 134; 08: 4,071, 2 / 0 / 0, 11 |
| MulRan loop closure | KAIST01: 4,226, 59 / 2 / 0, 171; KAIST02: 4,216, 84 / 0 / 0, 187; KAIST03: 4,222, 141 / 10 / 0, 326; DCC03: 3,831, 102 / 7 / 0, 224; Riverside02: 4,926, 24 / 1 / 2, 74 |
| MulRan across sessions | DCC02: 3,214, 11 / 104 / 1, 11; Riverside02: 4,926, 38 / 71 / 1, 38 |
| NCLT | 2012-02-04, 03-17, 06-15, 09-28, 11-16, 2013-02-23: 0 found, 0 answers at the threshold, 0 without it on every session |
| MulRan Sejong | Sejong02: 18,235, 14 / 16 / 5, 14; control: 1 answer |

`cand` of SegMap is the map entry nearest to the matched map segments, not a retrieval ranking, so the recall@1 of
UniLGL's per-sequence table is not given.

**Run time** (full chain per query, `run_segmap.py time`, 2026-12-15 13:30-14:05; 400 evenly spread development queries
per sensor, the sets of docs/runtime_cuda.md section 10.5; 1 warm-up and 3 timed runs per query, the median per
query; median / 90% value over the queries, ms). All on the processor, one process, TensorFlow and NumPy with 4
threads. The time runs from the 10 raw scans in host memory and their odometry steps to the answer: input filter,
joining and voxel grid (local map), segmentation, CNN input, network, retrieval, geometric consistency grouping with
PCL's RANSAC. Not included: reading the scans, the odometry (an input, as for the accumulation rows), the target load.
Load average 4.5-12.4 during the runs (the offset of this machine is 7-8; other agents' jobs ran on part of the
processor), so the values are upper bounds.

| Set (target) | Total | Filter | Local map | Segmentation | CNN input | Network | Retrieval | Grouping and pose | Voxels / segments per query (median) |
|---|---|---|---|---|---|---|---|---|---|
| KITTI 13 (1,417 entries, 3,921 segments) | **168.5** / 195.4 | 7.1 | 37.5 | 52.5 | 11.7 | 38.3 | 1.2 | 17.9 | 91,842 / 79 |
| NCLT 2012-05-26 -> 2012-01-15 (6,749 entries, 29,037 segments) | **196.3** / 325.3 | 3.9 | 24.3 | 75.6 | 10.5 | 47.5 | 7.4 | 28.0 | 140,292 / 103 |
| MulRan Riverside03 -> Riverside01 (4,547 entries, 14,805 segments) | **166.5** / 223.3 | 2.8 | 17.1 | 75.4 | 9.5 | 37.8 | 3.4 | 16.5 | 140,936 / 78 |

Same sets: UniLGL 10 joined scans 77-92 ms (GPU), single scan 23-28 ms; BEVPlace++ 13-17 ms; ours single scan
6.6-7.5 ms (docs/runtime_cuda.md table 10.5a). The paper gives 0.8 ms per descriptor on a GPU and 245 ms on a processor (IJRR section 5.3, GTX 980 Ti and
i7-6700K); here a batch of about 80 segments takes 38-48 ms with TensorFlow 2.18 on 4 threads. A GPU would take the
network term to a few ms; segmentation and grouping (100-150 ms) are processor code in the original too. The bulk test runs took 0.3-0.4 s per
query with one thread per process (field `seg_s` + matching).

Reading:
- SegMap finds fewer queries than every other row on every set, in every count form (form (b): 0-25% of
  UniLGL's 10-scan row, 0-15% of our single-scan row). It localises on KITTI and on MulRan loop closure (inside one
  session); across MulRan sessions it finds 49 of 8,140, on Sejong 14 of 18,235, on NCLT none.
- Its false answers are few (12 over six sets), because it rarely answers at all.
- 298 of the 382 KITTI stage-1 found answers (78%) and 87 of the 98 KITTI loop-closure found answers are on 05 and 06,
  the training sequences of the released weights (section 1.3). On the held-out KITTI sequences 00, 02, 08 it finds
  84 of 5,273 stage-1 queries.


## 9. Reader lines added

`lc_eval.py`, `xs_eval.py`, `overlap.py`, `u_test_eval.py` (METHODS / BASE), `map_null.py` (`cmd_final` list),
`eval_kitti.py`, `sejong_eval.py` (METHODS, NAMES): the names `segmap_j10` and `segmap`. No figure and no Notion page
was changed (the user adds the row).

## 10. Files

- Per-query rows (method `segmap_j10`): `data/work/demos/kitti_baselines/sem/runs/segmap_j10/<seq>_<own|control|neg>.jsonl`
  (stage 1, development and test); `data/work/demos/lidar_benchmarks/kitti_lc/runs/segmap_j10/<seq>_<lc|control>_main.jsonl`;
  `.../mulran_lc/runs/segmap_j10/<seq>_lc_main.jsonl`; `.../mulran_xs/runs/segmap_j10/<seq>_<own|control>[_ctlSejong01].jsonl`;
  `.../nclt_xs/runs/segmap_j10/<session>_<own|control>.jsonl`; each with `.meta.json`.
- Frozen values: `configs/lidar_benchmarks/segmap_frozen.json`; thresholds also under `segmap_j10` in the five
  `thresholds.json` of the tasks.
- Segments of every local map: `data/work/demos/segmap/seg/j10_s<step>/<data>_<seq>_<map|qlc|qxs>.npz`; targets
  `target/j10_s1/<data>_<seq>.npz` (2.5 GB in all with the step-9 choice files); choice rows `choice_s1/`, `choice_s9/`;
  ORACLE rows `oracle/`; rows made before the cluster rule `dev_rows_before_min6/` (not used); run time `runtime/`;
  map size `map_size_j10.json`; local-map diagnosis `diag_localmap/`; logs `logs/`.

## 11. What did not work

- The first development rows accepted clusters that PCL 1.14's rejector had cut below 6 correspondences; the rule of
  the recognizer was added and every development row was made again before the thresholds (section 5; the step
  choice holds with the rule, section 2).
- The first start of the choice phase did not run: the log folder did not exist (no job ran).
- A single-scan row was not made: SegMap is defined on accumulated local maps, and already with 10 scans it finds 0
  NCLT and 49 MulRan across-sessions queries; with one scan the segments are fewer and more partial (the SegMatch
  baseline found 0-5 of 11,469 single scans on Boreas, [lidar_baseline_seg.md](lidar_baseline_seg.md)). It can be run
  with `--form single` after a small change of the plan (one window set per sequence); not done.

## 12. Rows against our accumulation: SegMap native and SegMap with the same data as ours (2026-12-15)

User request: compare SegMap with our accumulation row (ours_ua, [unified_method.md](unified_method.md) section B)
(1) in its native setting and (2) with the same point clouds that ours_ua reads ("same data in"). Same protocol,
splits, count forms, threshold rule and evaluation code as section 8. Each row: development pass, thresholds frozen
and committed before its test, each test set once.

### 12.1 Row "SegMap native" (`segmap_native`)

The authors' local map (cnn_kitti_loop_closure.yaml): the scans are streamed with their poses, filtered as in section 2,
voxelised at 0.1 m and cut to 50 m in x and y around the current scan; segments, descriptors and matching as in
section 3. Map side: ground-truth poses (as in section 8). Query side: our odometry chain (lc.odometry /
xs.odometry_at), no ground truth. Remaining deviations:

- Warm-up of 150 m of travel before the first frame of each piece of 1,500 windows, not the whole drive (the local
  map holds 50 m only, so the content of the window is the same).
- MulRan and NCLT: a scan is added to the local map after 1 m of travel (KITTI: every scan, as the authors); the
  authors' rule for these sensors is not published.
- Input step 9 / 3 / 4 (KITTI / MulRan / NCLT): the authors' 9 for KITTI, the same point count per scan for the
  other sensors (section 2).
- A missing odometry step resets the local map.
- One segmentation per window instead of the incremental segmenter (same radius, same size limits).
- No car filter (the semantics network is not in the weights); PCL 1.14 instead of 1.8 with the recognizer's
  cluster rule of at least 6 (section 3); threshold by the stored rule instead of the fixed 6.
- Frozen: `configs/lidar_benchmarks/segmap_native_frozen.json` (commit 4712775): thresholds stage 1 6, KITTI loop
  closure 11, MulRan loop closure 6, MulRan across sessions none above the cluster rule, NCLT 9. Development at these
  values: 600 / 78 / 71 / 0 / 0 found, 0 wrong.

### 12.2 Row "SegMap, same data as ours" (`segmap_same`)

- Query cloud: exactly the scans that ours_ua reads (lc.Accum rule): the query scan plus one earlier view every
  10 m of travel back to 60 m, moved into the query frame by the same odometry chain that ours uses (no ground
  truth). Full points of these scans (input step 1); then SegMap's own input filter (z, 50 m) and 0.1 m voxel grid.
- Map side: ours' map entries (keyframes every 2 m of the map drive, data.keyframes), each with the same 10 m / 60 m
  rule on the map poses. One accumulated map cloud per entry, segmented and added to the target with the
  dedup of section 3.
- Not reproduced: ours' cap of 2,000 landmarks per query (MAXQ); SegMap reads all points of the views.
- Module: `scripts/lidar_benchmarks/same_data_cloud.py`, class `SameData(data, seq, side)`; `query_cloud(i)` and
  `map_cloud(i)` return the (N, 3) cloud and its provenance (views, travel, points, transforms, pose source,
  missing odometry steps). It is the input for the same-data rows of the other baselines.
- Frozen: `configs/lidar_benchmarks/segmap_same_frozen.json` (commit f3ce404): thresholds stage 1 none above the
  cluster rule, KITTI loop closure 8, MulRan loop closure 6, MulRan across sessions 7, NCLT 6. Development at these
  values: 818 / 239 / 394 / 0 / 0 found, 16 / 5 / 9 / 0 / 0 near, 0 wrong.

### 12.3 Results (test sets, each once)

Same-data test 14:50-18:15 (cut by a reboot at 17:01, the unfinished jobs were run again with the frozen values;
no output file was truncated), native test 18:16-20:15; 233 jobs each, 0 failed, 0 error rows.

Form (b), all queries: found / near / wrong, c = control answers; R100 (b) %.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (ours_ua) | 2,753 / 6 / 1, c 0; 37.8 | 3,603 / 4 / 3, c 0; 20.4 | 10,401 / 144 / 0, c 2; 48.3 | 2,890 / 3,439 / 0, c 0; 38.5 | 23,140 / 1,174 / 3, c 0; 77.0 | - |
| SegMap native | 903 / 1 / 16, c 0 with the frozen KITTI stage-1 threshold (score > 6); without the threshold 1,174 / 8 / 38, c 0; 4.8 (corrected 2026-12-25, docs/proof/numbers.md item 1 and D1; was: 1,174 / 8 / 38 as the row) | 186 / 0 / 0, c 0; 1.5 | 993 / 55 / 0, c 0; 4.6 | 84 / 187 / 0, c 0; 1.0 | 0 / 0 / 0, c 0; 0.0 | 54 / 86 / 17, c 0; 0.0 |
| SegMap, same data as ours | 1,209 / 14 / 54, c 0; 2.8 | 522 / 1 / 10, c 0; 1.1 | 2,846 / 107 / 7, c 0; 5.9 | 19 / 95 / 0, c 0; 0.9 | 15 / 12 / 0, c 0; 0.1 | 33 / 29 / 10, c 0; 0.0 |
| SegMap, 10 joined scans | 382 / 8 / 0, c 0; 5.4 | 98 / 0 / 2, c 0; 0.3 | 410 / 20 / 2, c 0; 0.8 | 49 / 175 / 2, c 0; 0.1 | 0 / 0 / 0, c 0; 0.0 | 14 / 16 / 5, c 1; 0.0 |

The ours_ua values are those of unified_method.md, read by the same code. Ours with the vote rule (first variant),
form (b) from unified_method.md: 2,224 / 0 / 0 c 1; 29.4 | 2,582 / 0 / 1 c 1; 14.0 | 9,954 / 26 / 1 c 0; 43.2 |
2,930 / 2,673 / 0 c 0; 36.3 | 6,676 / 93 / 0 c 0; 23.9. Forms (a) and (c): `data/work/demos/segmap/tables_segmap_native.md`,
`tables_segmap_same.md`.

- False answers (wrong + control answers, all six sets): native 33 with the frozen KITTI stage-1 threshold
  (16 + 0 + 0 + 0 + 0 + 17: stage 1 16; Sejong 17) (corrected 2026-12-25, docs/proof/numbers.md item 1 and D2; was:
  native 55, read without the stage-1 threshold: stage 1 38: KITTI 06 32, KITTI 08 6; Sejong 17);
  same data 81 (stage 1 54: KITTI 06 49, KITTI 08 5; KITTI loop closure 10, all KITTI 06; MulRan loop closure 7;
  Sejong 10). ours_ua: 9 on five sets.
- KITTI 00, stage 1 (published value about 52 %): native 451 / 1,341 found (33.6 %), same data 375, 10 joined scans 72.
- Run time per query, median / 90th percentile, processor, 4 threads, full chain from the scans in memory (reading
  from disk not timed), 400 queries x 3: native 183 / 273 (KITTI), 263 / 344 (MulRan), 315 / 550 (NCLT) ms;
  same data 162 / 189, 142 / 187, 127 / 187 ms; 10 joined scans 168 / 195 / 196 ms median. ours_ua: 84.2 / 35.4 /
  34.8 / 74.5 / 256.4 ms median (unified_method.md). The native time includes the local-map update of the step.
- Map size (descriptors and centroids): native 0.49 / 0.39 / 0.43 MB per km (KITTI / MulRan / NCLT), same data
  0.50 / 0.28 / 0.51 MB per km (`map_size_native.json`, `map_size_same.json`).

**SegMap does not beat ours_ua on any set**: in its native setting and with the same data, it finds at most 44 % of
ours_ua's found queries (stage 1) and at most 28 % elsewhere, with more false answers, and it also stays below the
vote rule on every set. Sejong has no ours_ua row; there the final accumulation design finds 10,413 against 54.

Reading:
- The same data helps SegMap over 10 joined scans (KITTI loop closure 98 → 522, MulRan loop closure 410 → 2,846),
  but NCLT and MulRan across sessions stay near 0: the descriptors of the same place in another session do not
  match (section 8, segment funnel).
- The wrong answers come mostly from KITTI 06 (the drive passes the same straight road in both directions) and
  Sejong; the development thresholds of stage 1 were at the cluster rule because development had no wrong answer.

Files: rows under `runs/segmap_native/` and `runs/segmap_same/` of the task folders (layout of section 10); segments
`data/work/demos/segmap/seg/{native_s3,native_s4,native_s9,same_s1}/`; targets `target/{native_*,same_s1}/`; run time
`runtime/<set>_{native,same}.*`; per sequence `perseq_segmap_{native,same}.json`. Commands:
`scripts/segmap/run_all.sh dev_native|dev_same|test_native|test_same|time_native|time_same`, then
`eval_segmap.py thresholds|freeze|tables|perseq --method segmap_native|segmap_same`.
