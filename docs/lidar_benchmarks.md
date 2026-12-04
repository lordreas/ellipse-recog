# LiDAR benchmarks, stage 2: protocol (written 2026-12-03, before any run)

Protocol only; nothing of this document has run. Stage 1 (KITTI, map and queries inside one sequence) is in
[kitti_baselines.md](kitti_baselines.md). The papers' set-ups are from `docs/benchmark_datasets.md` (branch
`benchmark-datasets`). Common rules: ground truth only in the map builder and the evaluator; development data chosen
before any run (our values for a new scanner, baseline thresholds, any fine-tuning); each test sequence run once per
method variant with frozen values; labels found (2 m, 5 deg) / near / wrong place (beyond 15 m), no in-map label by
distance; control queries against the map of another sequence; one job at a time, at most 6 cores, 10 GB per job
(KISS-Matcher: 32 GB, alone).

## A. KITTI loop closure (Scan Context, STD, BTC, BEVPlace++ papers)

- **Task**: every scan queries the map of all earlier scans except the most recent ones (no map / query split).
  Exclusion and revisit distance as each paper: Scan Context 50 nodes, revisit 4 m; BEVPlace++ 100 frames, 5 m,
  SemanticKITTI poses; STD and BTC key frames of 10 accumulated scans, revisit 20 m (STD, outdoor). Main row: the
  BEVPlace++ rule (100 frames, 5 m), with SemanticKITTI poses (primary since 2026-12-03); each paper's own rule as a
  second row of its method.
- **STD and BTC with their own key frames**: 10 consecutive scans joined by scan-to-scan GICP odometry (the walk
  odometry of the Spires bench; no ground truth reaches the query), one descriptor set per key frame.
- **Test**: 00, 02, 05, 06, 08 (BEVPlace++; Scan Context and STD report 00, 02, 05, 08). **Development**: 07, 09, 13,
  15, 16, 18 and the negatives 03, 04, 10 (as stage 1); the stage-1 thresholds are not reused (other task); new
  thresholds at zero wrong places on development.
- **Metrics**: precision-recall over all queries with a revisit, maximum F1, average precision, recall at 100%
  precision (the papers'), plus found / near / wrong and time per query.
- **Ours**: the map grows with the walk; the engine has no incremental map. Proposal: block-causal map, rebuilt every
  100 frames from the keyframes (2 m) older than the exclusion window; the queries of a block use the latest map.
- **Missing adapters**: block-incremental maps for ours and the baselines (Scan Context, BEVPlace++, EgoNN: a growing
  descriptor table; STD / BTC: an "add key frame" command in `runner.cpp`; KISS-Matcher: map rebuilt per block, too
  slow: every 10th query only or no row).
- **Cost**: about 14,700 queries per method (five sequences); ours 150 map builds (10-150 s each) plus 95 ms per
  query: about 5 h; baselines 0.5-2 h each; KISS-Matcher about 12 h for every 10th query. Disk: caches under 5 GB.

### A.1 Decisions before the runs (2026-12-03, lead's release of parts A, B, C)

- **Ours**: block-causal map (lead's choice 1). Blocks of 100 frames; the queries of block b (frames 100b to 100b + 99)
  use the map of the 2 m keyframes of the frames [0, 100 (b - 1)), built with the map-builder poses; blocks 0 and 1
  have no map and no answer. The exclusion of ours is therefore 100 to 199 frames (the baselines: 100). Map: the
  processor landmark cache (`objects`); query front-end: `objects_cuda` (option `live_frontend` of branch
  `runtime-cuda`, merged at 16ef07a) if it gives the same answers as the processor front-end on development
  sequence 07, else the processor front-end. Detection and engine times are reported apart; the map builds per block
  are reported apart (not in the query time). Decision: its own (frozen); a threshold on its ratio count / count far
  only if development shows a wrong place or a control answer.
- **Scan Context, BEVPlace++, EgoNN**: every frame is a query and a map entry; the query sees the frames j < i - 100
  (the papers' growing table: the frame is answered, then added). Values of stage 1 (EgoNN on the GPU, ground cut
  -1.5 m).
- **STD, BTC**: key frame k = frames 10k to 10k + 9 joined in the frame of the last one by scan-to-scan GICP odometry
  (`small_gicp`: 0.25 m down-sampling, correspondences within 1 m, start from the previous relative pose; no ground
  truth); input voxels 0.25 m as stage 1; the upstream online loop in the new runner mode `online`
  (`scripts/native/runner.cpp`; describe, search the key frames with a frame-id difference above `skip_near_num`,
  answer, add). Main row `skip_near_num` 10 key frames (100 frames); the key frame pose is the pose of its last frame.
- **Second rows** (each paper's rule): Scan Context 50 frames excluded, revisit 4 m; STD and BTC 50 key frames
  (`skip_near_num` of STD `config_kitti.yaml`), revisit 20 m. BEVPlace++: the main row is its rule. EgoNN and ours:
  main row only. Thresholds of the second rows: those of the main rows.
- **KISS-Matcher**: no row in part A (a map per block costs about 12 h for every 10th query; stage 1 found 17 of 1,431).
- **Truth and labels**: SemanticKITTI poses for every sequence. Revisit (positive): an earlier frame outside the
  exclusion within 5 m (second rows: 4 m / 20 m). Precision-recall as stage 1 (answered = score at or above the sweep
  value; true positive = answered with a position within the revisit distance of the truth; a right answer to a query
  without a revisit is not counted). Found / near / wrong at the frozen threshold.
- **Control**: every 10th frame of each sequence against the whole map of `kitti.CONTROL[seq]` (baselines: all frames
  of the other sequence; STD / BTC: every key frame against all key frames of the other sequence, serve mode; ours:
  the last block map of the other sequence). Every answer is a control answer.
- **Thresholds**: per method at 0 wrong places over the loop-closure runs of 07, 09, 13, 15, 16, 18, 03, 04, 10 and 0
  control answers on their control runs; committed before the first test run.

### A.2 Development result and frozen values (2026-12-03, before the first test run)

- **GPU front-end check** (sequence 07, loop closure, main rule): `objects_cuda` and the processor front-end give the
  same status in 1,101 of 1,101 queries, the same count in 1,101, and the same pose in all 85 answers (largest
  difference 0.0). Our rows use the GPU front-end. Median per query: detection 0.88 ms (GPU) against 77.6 ms
  (processor), engine 1.36 ms.
- **Thresholds** (answer if the score is above the value; 0 wrong places in the loop closure of 07, 09, 13, 15, 16,
  18, 03, 04, 10 and 0 control answers on 07-18; found / near / wrong on development in brackets): ours its own
  decision, no threshold (1,529 / 0 / 0; 0 answers on 03, 04, 10); BEVPlace++ 66 inliers (1,318 / 0 / 0); EgoNN 87
  inliers (1,052 / 0 / 0); Scan Context similarity 0.8908 (883 / 0 / 0); STD score 0.5875 (29 / 0 / 0, key frames);
  BTC none: its own similarity rule gives no wrong answer (59 / 0 / 0). Stored in
  `data/work/demos/lidar_benchmarks/kitti_lc/thresholds.json`.

### A.3 Results (test 00, 02, 05, 06, 08; run 2026-12-03/04, each sequence once per method; exclusive GPU lock)

Ours: block-causal map, rebuilt every 100 frames from the 2 m keyframes older than the exclusion window (100 to 199
frames); the baselines: the papers' per-query exclusion (100 frames). Labels with SemanticKITTI poses. Found / near /
wrong at the frozen thresholds of A.2; control: every 10th frame (STD / BTC: every key frame) against the map of
another sequence. STD and BTC answer key frames of 10 scans (one query per 10 frames).

| Method | Found 00 / 02 / 05 / 06 / 08 | Found, sum | Near | Wrong place | Control answers | Max F1 00 / 02 / 05 / 06 / 08 |
|---|---|---|---|---|---|---|
| Ours (block-causal map) | 881 / 192 / 683 / 309 / 517 | **2,582** | 0 | 1 (00) | 1 of 1,718 (00 on map 02) | 0.998 / 0.751 / 0.997 / 1.000 / 1.000 |
| BEVPlace++ | 807 / 279 / 535 / 273 / 348 | 2,242 | 16 | 2 (06) | 0 | 0.999 / 0.992 / 0.993 / 1.000 / 0.999 |
| EgoNN | 756 / 269 / 392 / 244 / 94 | 1,755 | 15 | 20 (02) | 0 | 0.991 / 0.923 / 0.975 / 1.000 / 0.847 |
| Scan Context | 641 / 195 / 290 / 201 / 53 | 1,380 | 33 | 13 (02) | 0 | 0.928 / 0.823 / 0.916 / 0.993 / 0.618 |
| STD (key frames) | 26 / 6 / 13 / 47 / 20 | 112 | 4 | 21 | 0 of 1,713 | 0.629 / 0.378 / 0.595 / 0.962 / 0.694 |
| BTC (key frames) | 27 / 1 / 23 / 36 / 8 | 95 | 2 | 11 | 1 of 1,713 | 0.495 / 0.138 / 0.557 / 0.962 / 0.421 |

Queries (revisits within 5 m): 4,541 (804), 4,661 (314), 2,761 (446), 1,101 (270), 4,071 (347); key frames 454 (79),
466 (27), 276 (44), 110 (26), 407 (30). Found can exceed the revisits: an answer within 2 m needs no earlier frame
within 5 m. Average precision / recall at 100% precision, ours: 1.000 / 80.1%, 0.653 / 52.9%, 1.000 / 98.9%, 1.000 /
100%, 1.000 / 100%; BEVPlace++: 1.000 / 99.8%, 0.998 / 98.1%, 0.987 / 98.7%, 1.000 / 100%, 1.000 / 99.7% (paper
Table VI: AP 0.999 / 0.977 / 0.994 / 0.999 / 0.999, recall at 100% precision 98.4 / 70.0 / 96.2 / 100 / 76.4%). Full
tables (both rules, median errors): `data/work/demos/lidar_benchmarks/kitti_lc/tables.md`. Median error of the found
answers: ours 0.06-0.18 m, 0.19-0.98 deg; BEVPlace++ 0.07-0.43 m, 0.32-2.04 deg.

Second rows (each paper's rule; same thresholds): Scan Context (50 frames, 4 m) found 641 / 195 / 320 / 201 / 53, max
F1 0.935 / 0.823 / 0.920 / 0.994 / 0.610; STD (50 key frames, 20 m) found 26 / 6 / 14 / 31 / 22, max F1 0.629 / 0.333
/ 0.637 / 0.949 / 0.675; BTC (same) found 27 / 1 / 22 / 27 / 8, max F1 0.412 / 0.093 / 0.483 / 0.900 / 0.281.

Ours, the wrong place and the control answer: 00 frame 576 (block 5, map of frames 0-399): 157 m off, count 29, count
far 9, log10 NFA -2.6; control 00 frame 1,490 on map 02: count 21, count far 7, log10 NFA -2.2. Both are near the
NFA bound; development had neither (1,529 / 0 / 0).

Cost (median ms per query over the test answers; load average 1.1-2.6, STD / BTC 2.4-7.7 with other users' jobs):

| Method | Descriptor / detection | Retrieval | Pose / engine | Whole call |
|---|---|---|---|---|
| Ours | 0.9 (GPU front-end) | - | 1.6 | 2.7 |
| BEVPlace++ | 16.5 | 0.1 | 0.5 | 17.1 |
| EgoNN | 18.8 | 0.2 | 3.2 | 22.2 |
| Scan Context | 3.2 | 0.1 | 2.8 | 6.1 |
| STD | native 23.0 (descriptors and search) | | | 23.8 |
| BTC | native 15.1 | | | 16.1 |

Not in the query time: ours 164 map builds (median 5.6 s, at most 11.8 s; map load median 1.3 s, one per block);
STD / BTC the odometry (22.9 ms per scan, GICP on 4 threads) and the join of the key frame.

Reading: ours finds the most in total (2,582 against 2,242 for BEVPlace++), led by 05 and 08; BEVPlace++ finds more on
02 (279 against 192) and has the better curve on 02 (max F1 0.992 against 0.751). Ours has one wrong place and one
control answer, both near the NFA bound. Times: ours 2.7 ms per query with the GPU front-end (6x faster than BEVPlace++),
plus a map rebuild every 100 frames.

## B. MulRan (on the T9: DCC 01-03, KAIST 01-03, Riverside 01-03; Sejong not downloaded)

- **Test, as the papers**: loop closure inside KAIST 01, 02, 03, DCC 03, Riverside 02 (LoGG3D-Net: revisit 3 m, the
  last 90 s excluded; Scan Context++: KAIST 03, Riverside 02); cross-session DCC 01 -> 02 and Riverside 01 -> 02
  (HOTFLoc++: map session 01, queries 02, 5 m and 20 m, success 2 m / 5 deg). Sejong 01 -> 02 (EgoNN, BEVPlace++,
  Scan Context++) after its download (24 GB zipped).
- **Development**: Riverside 03 (loop closure) and Riverside 01 -> 03 (cross-session). Our front-end values for the
  Ouster OS1-64 (ring count, range) only there; thresholds of the baselines there.
- **Data notes** (README on the T9): the first stamp of KAIST01 has no scan; the last scans of DCC03 (0 bytes),
  KAIST01 and Riverside02 (partial) are dropped.
- **Missing**: a MulRan reader (Ouster `.bin` float32 x, y, z, intensity; `global_pose.csv` at the scan stamps by
  interpolation; the LiDAR-to-base extrinsic of the MulRan calibration page, not in the folders); EgoNN's MulRan
  loader settings (ground cut -0.9 m) exist.
- **Cost**: 70,500 scans (1 MB each, 107 GB on the T9); queries every 1 m of travel (about 20,000); per method 1-4 h,
  ours about 4 h, KISS-Matcher only cross-session with every 10th query.

### B.1 Decisions before the runs (2026-12-03)

- **Extrinsic** (lead's choice 3): T_base_ouster from the official calibration file of the MulRan download page
  (https://sites.google.com/view/mulran-pr/download, link "Base to Ouster OS1-64": Google Drive folder `calib`,
  `base2ouster/calib_base2outer.txt`): x 1.7042 m, y -0.021 m, z 1.8047 m, roll 0.0001 deg, pitch 0.0003 deg, yaw
  179.6654 deg (R = Rz Ry Rx). Ground truth T_world_ouster = T_world_base (`global_pose.csv`, translation linear,
  rotation slerp at the scan stamp) T_base_ouster; UTM shifted by a fixed offset per place.
- **Input**: the scan as recorded (sensor frame, upright), points of no return and within 1 m removed; scans of
  another size than 1,048,576 bytes and scans more than 50 ms outside the pose stamps dropped.
- **Loop closure** (LoGG3D-Net rule, main row): queries and map entries one per 1 m of travel; the entries older than
  90 s before the query; revisit 3 m. Ours: block-causal map (blocks of 100 frames = 10 s; the 2 m keyframes older
  than 90 s before the first frame of the block). STD / BTC: the key frame of 10 scans ending at each entry, online
  runner with the per-key-frame exclusion (new optional value of the online mode).
- **Multi-session** (HOTFLoc++): map session 01 (entries every 1 m; ours 2 m keyframes), queries of 02 every 1 m;
  recall@1 at 5 m and 20 m, success 2 m / 5 deg. KISS-Matcher: multi-session only, every 10th query, the joined map
  entries thinned to 0.1 m, 32 GB, alone.
- **Control**: every 10th query of each query sequence against the map of another place (KAIST -> DCC01, DCC ->
  Riverside01, Riverside -> DCC01).
- **Values**: ours with the values of `kernels_gs.toml` unless development shows a failure (OS1-64: 64 rings, 120 m);
  EgoNN with its MulRan loader (ground cut -0.9 m); others as part A. Thresholds per task (loop closure, multi-session)
  at 0 wrong places and 0 control answers on Riverside03 and Riverside01 -> 03; committed before the first test run.
- **Sejong 01 -> 02**: not downloaded; rows empty.

### B.2 Development result and frozen values (2026-12-04, before the first test run)

- **Ours, loop closure**: the first block maps of a sequence hold a few keyframes without a map tuple; such a block
  has no map and no answer (fixed in `lc.block_map` before the test runs).
- **Thresholds, loop closure** (Riverside03, 5,301 queries, 2,269 with a revisit; control 531 queries against
  DCC01): ours its own decision (1,932 / 0 / 0); BEVPlace++ 92 (1,868 / 3 / 0); EgoNN 74 (1,994 / 0 / 0); Scan Context
  0.9120 (1,357 / 0 / 0); STD 0.9173 (0 / 0 / 0); BTC 0.8732 (2 / 0 / 0).
- **Thresholds, multi-session** (Riverside01 -> 03, 5,301 queries): only 113 queries have a Riverside01 entry within
  5 m (the two drives share few lanes). Ours had wrong places with its own decision, so its ratio threshold is 3.0
  (1,296 / 608 / 0; the found answers have a median error of 1.56 m, so many land just beyond 2 m); every baseline has a
  wrong place at a high score and gets 0 / 0 / 0 at its threshold (BEVPlace++ 58, EgoNN 99, Scan Context 0.8398, STD
  0.8289, BTC 0.7778). The development pair is the protocol's; no value was changed.
- **KISS-Matcher**: the server was killed at 32 GB on both multi-session maps during development (DCC01, 70 M points
  joined at 0.1 m, the control map; Riverside01, the same size); the test maps are the same two maps, so it is not
  run on the test pairs (limit reported).
- Stored in `data/work/demos/lidar_benchmarks/mulran_lc/thresholds.json` and `.../mulran_xs/thresholds.json`.

### B.3 Results (run 2026-12-04, each sequence once per method; exclusive GPU lock; from 08:00 4 cores)

Loop closure (LoGG3D-Net rule: queries and entries every 1 m, the last 90 s excluded, revisit 3 m; ours block-causal
map). Queries (revisits) KAIST01 4,226 (1,326), KAIST02 4,216 (1,630), KAIST03 4,222 (2,000), DCC03 3,831 (989),
Riverside02 4,926 (1,703); control every 10th query against another place (2,145).

| Method | Found KAIST01 / 02 / 03 / DCC03 / Riverside02 | Found, sum (of 21,421) | Near | Wrong | Control | Max F1 |
|---|---|---|---|---|---|---|
| Ours (block-causal map) | 2,087 / 1,927 / 2,112 / 2,142 / 1,686 | **9,954** | 26 | 1 (DCC03) | 0 | 1.000 / 1.000 / 1.000 / 0.999 / 0.980 |
| BEVPlace++ | 1,261 / 1,368 / 1,979 / 930 / 1,425 | 6,963 | 4 | 0 | 0 | 0.987 / 0.970 / 0.999 / 0.947 / 0.915 |
| EgoNN | 1,252 / 1,357 / 1,952 / 850 / 1,562 | 6,973 | 0 | 0 | 0 | 0.985 / 0.972 / 0.999 / 0.957 / 0.989 |
| Scan Context | 777 / 568 / 1,430 / 302 / 911 | 3,988 | 3 | 0 | 0 | 0.982 / 0.936 / 0.986 / 0.869 / 0.832 |
| STD (key frames) | 1 / 0 / 2 / 0 / 0 | 3 | 0 | 0 | 0 | 0.751 / 0.642 / 0.808 / 0.542 / 0.365 |
| BTC (key frames) | 22 / 4 / 6 / 0 / 0 | 32 | 0 | 0 | 0 | 0.800 / 0.708 / 0.867 / 0.943 / 0.875 |

LoGG3D-Net (Table II, max F1 K1 / K2 / K3 / D3 / R2): 0.966 / 0.938 / 0.991 / 0.977 / 0.969. Median ms per query:
ours 2.4-2.6, BEVPlace++ 12.8-13.1, EgoNN 17-20, Scan Context 3.7-3.8, STD 75-100, BTC 36-77.

Multi-session (HOTFLoc++ pairs; queries every 1 m; control every 10th query against another place; Sejong 01 -> 02 not
downloaded, no row; KISS-Matcher not run, B.2):

| Method | DCC01 -> 02: found / near / wrong | Riverside01 -> 02: found / near / wrong | Recall@1 5 m / 20 m (DCC; Riverside) | Control |
|---|---|---|---|---|
| Ours | 614 / 1,634 / 0 | **2,316** / 1,039 / 0 | 63.4 / 71.3; 65.3 / 72.7 | 0 of 815 |
| BEVPlace++ | **652** / 1,589 / 0 | 2,171 / 997 / 47 | 71.0 / 84.0; 75.5 / 81.7 | 0 |
| EgoNN | 178 / 466 / 0 | 415 / 178 / 0 | 71.1 / 81.7; 85.3 / 83.4 | 0 |
| Scan Context | 442 / 1,413 / 0 | 1,015 / 456 / 137 | 71.8 / 81.8; 66.0 / 65.6 | 0 |
| STD | 0 / 1 / 0 | 41 / 17 / 21 | 17.4 / 20.7; 24.3 / 31.7 | 0 |
| BTC | 26 / 123 / 0 | 176 / 39 / 12 | 70.9 / 75.4; 60.6 / 72.1 | 0 |

Queries 3,214 (DCC02; 2,539 with a map entry within 5 m) and 4,926 (Riverside02; 3,981). Across sessions every method
has many "near" answers: the found answers have a median error of 0.6-1.25 m against 0.1-0.2 m in loop closure, so the
ground truth of two MulRan sessions disagrees by about 1-2 m and many right answers land just beyond 2 m (found +
near: ours 2,248 / 3,355, BEVPlace++ 2,241 / 3,168).

Reading: in loop closure ours finds the most (9,954 against about 7,000 for BEVPlace++ and EgoNN) with one wrong place
and the best curve on four of five sequences; across sessions ours and BEVPlace++ are level (2,930 against 2,823
found; ours 0 wrong places, BEVPlace++ 47).

## C. NCLT (BEVPlace++ global localisation)

- **Test**: map 2012-01-15; queries 2012-02-04, 2012-03-17, 2012-06-15, 2012-09-28, 2012-11-16, 2013-02-23 (BEVPlace++
  Table IV recall@1 at 5 m and success within 2 m / 5 deg). **Development**: queries 2012-05-26 and 2012-08-20
  against the 2012-01-15 map (sessions of Scan Context and STD, not of BEVPlace++); 2013-04-05 kept as a spare.
- **Missing**: an NCLT reader (`velodyne_sync` HDL-32E packets as stored, `ground_truth` per session, body-to-LiDAR
  extrinsic), a query sampling rule (BEVPlace++: nv; proposal every 1 m of travel).
- **Cost**: 10 sessions, 252 GB on the T9 (33,600 scans per session); queries about 6 x 3,000; per method 1-3 h.
  Indoor parts of the campus (useful for the hand-held question).

### C.1 Decisions before the runs (2026-12-03)

- **Input, all methods**: `velodyne_sync/<utime>.bin` (8 bytes per point). The NCLT paper (IJRR 2016, section 7.3, the
  PDF of the authors' bucket) states these points are "motion compensated ... and then recorded in the Segway body
  frame"; the devkit `project_vel_to_cam.py` uses them as body points, and the ground lies at about +0.3 m (body z
  down), not at +1.2 m (Velodyne frame), so no Velodyne-to-body transform is applied. Each scan is levelled with the
  roll and pitch of the MicroStrain IMU (`ms25_euler.csv`, sensor data; IMU axes = body axes, paper Table 4) and
  turned to z up; points of raw value (0, 0, 0) and within 1 m removed. Residual tilt against the ground truth on
  development session 2012-05-26: median 1.25 deg, p95 3.0 deg (without levelling the body tilt reaches 6.3 deg p95
  in pitch). Ground truth: the nearest row of `groundtruth_<s>.csv` (at most 50 ms; 148 Hz), turned to z up.
- **Map** 2012-01-15. Baselines: one entry per 1 m of travel; STD / BTC: the key frame of 10 scans ending at each
  entry (scan-to-scan GICP odometry as part A; 10 scans at 5 Hz = 2 s); ours: the 2 m keyframes (one map).
- **Queries**: one per 1 m of travel of each session (the protocol's proposal; selection by the ground truth, the
  method sees only the scan).
- **Metrics**: found / near / wrong (2 m, 5 deg; 15 m); recall@1 at 5 m over the queries with a map entry within 5 m
  (BEVPlace++ Table IV) for the methods with a ranked list (ours, STD / BTC: the answer's position).
- **Control**: every 10th query of each session against the part A map of KITTI 00 (another place and sensor).
- **Values**: ours with the values of `kernels_gs.toml` (objects front-end on the GPU, as part A) unless development
  shows a failure; EgoNN ground cut 0.2 m above the ground as its KITTI loader (-1.5 m with the sensor at 1.73 m):
  -0.1 m here (ground at about -0.3 m); others as part A. Thresholds at 0 wrong places and 0 control answers on
  2012-05-26 and 2012-08-20; committed before the first test run.

### C.2 Development result and frozen values (2026-12-04, before the first test run)

- **STD / BTC map, change before the test runs**: the 6,749 key frames at 1 m do not fit the 10 GB rule (STD: 4.1 GB
  for 3,549 key frames at READY, and the serve mode keeps about 0.6 MB per query); the map entries of STD and BTC are
  one per 2 m (3,549 key frames, the spacing of our keyframes), and the runner restarts with the same map (33 s) when
  it holds more than 7 GB. The other methods keep the 1 m entries.
- **Thresholds** (0 wrong places and 0 control answers on 2012-05-26 and 2012-08-20; found / near / wrong in
  brackets, 11,012 queries): ours its own decision, no threshold (2,458 / 9 / 0); BEVPlace++ 28 inliers
  (7,737 / 90 / 0); EgoNN 77 inliers (1,139 / 14 / 0); STD 0.8041 (44 / 0 / 0); BTC 0.6544 (90 / 4 / 0); Scan Context
  1.0, so no answer (0 / 0 / 0): 82 development answers have similarity exactly 1.0 and 40 of them are wrong places
  (the upstream similarity is the mean cosine over the columns both descriptors fill; the sparse upside-down HDL-32E
  fills few columns, and a few equal columns give 1.0). Stored in `data/work/demos/lidar_benchmarks/nclt_xs/thresholds.json`.
- **Ours on NCLT** finds 22% of the development queries (BEVPlace++ 70%) with the frozen car values; no value was
  changed (the lead's rule: our method stays as frozen).

### C.3 Results (test sessions against 2012-01-15; run 2026-12-04, each session once per method, exclusive GPU lock)

Queries one per 1 m: 4,976 / 5,228 / 3,635 / 5,000 / 4,392 / 4,739 (27,970) for 2012-02-04 / 03-17 / 06-15 / 09-28 /
11-16 / 2013-02-23. Found = within 2 m and 5 deg at the frozen thresholds of C.2; recall@1 at 5 m over the queries with
a map entry within 5 m (ranked methods: the first candidate; ours, STD, BTC: the accepted answer). Control: every 10th
query against the KITTI 00 map.

| Method | Found per session | Found, sum (of 27,970) | Near | Wrong place | Control answers | Recall@1 at 5 m per session |
|---|---|---|---|---|---|---|
| Ours | 1,706 / 1,728 / 725 / 770 / 688 / 1,059 | 6,676 | 93 | 0 | 0 of 2,799 | 34.9 / 34.2 / 23.5 / 17.7 / 21.1 / 26.1 |
| BEVPlace++ | 4,125 / 4,239 / 2,523 / 3,229 / 2,546 / 3,210 | **19,872** | 355 | 9 | 0 | 95.6 / 93.3 / 92.2 / 90.0 / 91.0 / 90.3 |
| EgoNN | 1,802 / 1,718 / 285 / 417 / 493 / 487 | 5,202 | 79 | 2 | 0 | 92.8 / 87.5 / 74.6 / 70.5 / 78.2 / 83.0 |
| Scan Context | 0 (threshold 1.0, C.2) | 0 | 0 | 0 | 0 | 72.4 / 59.1 / 58.0 / 55.2 / 49.1 / 72.7 |
| STD (key frames, 2 m map) | 10 / 38 / 9 / 6 / 1 / 0 | 64 | 2 | 0 | 0 | 16.3 / 16.2 / 5.8 / 5.4 / 7.2 / 7.5 |
| BTC (key frames, 2 m map) | 72 / 107 / 14 / 14 / 14 / 7 | 228 | 5 | 0 | 0 | 12.0 / 12.6 / 2.7 / 2.7 / 2.8 / 5.2 |

BEVPlace++ Table IV (recall@1): 95.3 / 94.2 / 90.2 / 88.9 / 91.3 / 87.8; our run reproduces it (within 2.5 points).
Median error of the found answers: ours 0.14-0.23 m, 1.4-2.3 deg; BEVPlace++ 0.20-0.27 m, 1.4-2.1 deg. Median ms per
query: ours 3.6-4.2 (GPU front-end and engine), BEVPlace++ 13.1-13.6, EgoNN 23.0-25.7, Scan Context 3.9-4.2, STD
80-104, BTC 28-43 (native call; the key frame odometry not counted). Full table:
`data/work/demos/lidar_benchmarks/nclt_xs/tables.md`.

Reading: on NCLT ours finds a third of what BEVPlace++ finds (6,676 against 19,872), with no wrong place and no control
answer (BEVPlace++ 9 wrong places). The HDL-32E mounted upside down at 1.2 m on a Segway, campus and indoor parts,
gives few of the objects our car values detect; the frozen values were not changed (C.2).

## D. Map-size study (proposal, not run)

- **Design** (as the 500 km distractor test of [cross_dataset.md](cross_dataset.md)): a fixed query sample (1,000
  queries each of KITTI 00, MulRan DCC 02, NCLT 2012-02-04) against its own map plus distractor maps of the other data
  sets on disk (KITTI 00-21, MulRan, NCLT, Boreas, Wild-Places, Spires TLS), each placed in a disjoint frame. Map size
  steps: own map only (3-6 km), 10, 30, 100, 300 km of map path (about 15,000 to 450,000 map scans). Per method and
  step: found / wrong place, control answers, time per query (stages), map memory, map build time; fit of found,
  time and memory against the map size (power law; log-log slope).
- **Which methods at which size** (10 GB host rule, GPU 32 GB shared): ours to every step up to 300 km (correction of
  2026-12-03: [scale_limits.md](scale_limits.md) of 2026-11-20/21 lifted the 23-bit object index to 27 bits, 134 M map
  objects, and the host-memory limit of the load: the 500.7 km distractor map loads with 2.6 GB of host memory; the
  limit left is the GPU memory, about 300 M triples or 640 km at the freeway density with 14 GB of GPU); Scan Context and BEVPlace++ global descriptors to 300 km (BEVPlace++ needs
  its local features only for the first candidate: 32 KB global descriptor per scan, 14 GB at 450,000 scans, so
  stored on disk and paged); EgoNN to about 100 km (70 KB per scan); STD / BTC to about 30 km (descriptor tables
  grow with every key frame); KISS-Matcher not beyond the own map (stage 1: over 10 GB at 3.4 km).
- **Cost**: descriptors of all map scans once per method (450,000 scans x 6-95 ms: 1-12 h per method), queries 3,000
  per step x 5 steps; total about 2-3 days of machine time at 6 cores; disk 50-150 GB of caches on the internal drive.
- **Open choices for the lead**: (1) the query data sets and the step sizes; (2) whether Wild-Places submaps (forest,
  already downsampled) and the Spires TLS views count as distractors of a car map; (3) the order: MulRan and NCLT
  first, then the map-size study on top of them.

### D.1 Prepared launcher (2026-12-04; design approved by the user; not run, dry run only)

**Start (one command, unattended, resumable):**

```
scripts/mapsize/run_all.sh
```

Code: [run_all.sh](../scripts/mapsize/run_all.sh), [mapsize.py](../scripts/mapsize/mapsize.py) (plan, run, report),
[parts.py](../scripts/mapsize/parts.py) (readers of Boreas, Wild-Places, Spires). Output under
`data/work/demos/mapsize/`: `plan.json`, `runs/<query set>_<row>/<step>/<method>.jsonl` (+ `.meta.json`),
`logs/<query set>_<row>_<step>_<method>.log`, `logs/run_all.log` (start and end of every job), and at the end
`report.md` (tables and fitted laws, written by `mapsize.py report` without an agent).

- **Queries**: 1,000 each (evenly spread, fixed): KITTI 00 frames 3,200-4,540 against frames 0-2,999 of 00 (BEVPlace++
  split), MulRan DCC02 against DCC01, NCLT 2012-02-04 against 2012-01-15. Inputs, values and thresholds as parts A, B
  and C (ours frozen, its own decision; the baselines' thresholds of `thresholds.json` of parts A, B multi-session, C).
- **Steps**: own map, then own map + 10, 30, 100, 300 km of distractors. **Rows**: `all` (every data set on disk except
  the query's place: MulRan, NCLT, KITTI, Boreas, Wild-Places, Spires development sites; KITTI queries take no KITTI
  part, DCC queries no DCC part, NCLT queries no NCLT part) and `car` (KITTI, MulRan, Boreas). Parts are taken
  round-robin over the data sets in a fixed order; the last part of a step is cut at the step's km; mirrored copies
  only if the sources run out (the plan needs none: 48-57 parts give 307-348 km in the `all` rows, 22-35 parts 304-329
  km in the `car` rows). Each part gets its own yaw (seed 20261205) and place (shelf packing, 5 km gaps).
- **Methods**: ours (each part's landmark map and engine cache once; the joint map of a step is their union, streamed as
  `cross/joint.union_caches`), Scan Context, BEVPlace++ (global descriptors on the GPU, local features read per
  candidate from memory maps), EgoNN (the same; ground cut of each entry's data set), STD and BTC (serve mode, key
  frames of 10 scans), KISS-Matcher (own map only, 32 GB). Map entries: own maps every 1 m (STD / BTC 2 m), distractors
  every 2 m; ours 2 m keyframes everywhere.
- **Per run**: found / near / wrong place / answers in a distractor part, median ms per query (stages in the rows), host
  peak memory (Python plus a native server), GPU peak, map build time. **Fits**: log-log slope of found, ms per query
  and host memory against the map km per method (`report.md`).
- **Limits**: a run that fails (10 GB rule, 32 GB for KISS-Matcher, or an error) writes `<method>.failed` with the exit
  code and marks the method's limit for that query set and row; the larger steps are not run, and the report prints
  the limit as a result. One job at a time, cores 0-5 (`CORES=0-3` for daytime), GPU jobs under the exclusive lock.
- **Dry run** (`scripts/mapsize/run_all.sh dry`: own map and a 1 km step, 20 queries per query set; 2026-12-04,
  10:35-11:08, 4 cores): every method ran end to end in both rows, except KISS-Matcher on the own maps of DCC01 and
  NCLT 2012-01-15 (server killed at 32 GB: the limit is reported, as in part B). The 1 km step gave the same 20 answers
  as the own map for ours (joint map 27,814 objects = 12,608 own + 15,206 of the part). A fault found by the dry run
  and fixed: the engine cache name holds the parent folder's name, so every step now has its own folder.
- **Expected run time**: about 15-20 h at 6 cores. The distractors hold about 440 km of unique path (220,000 entries
  at 2 m; Boreas about 240 km of it); per entry: ours' processor detection about 0.1 s (6 h), BEVPlace++ and EgoNN 15-25
  ms (1.5 h each), Scan Context 6 ms, plus reading the scans from the T9 once per method (about 1 h per method);
  queries 144,000 in all (6 rows x 4 steps x 6 methods x 1,000) at 3-30 ms; STD / BTC stop at their limit (expected
  10-30 km).
- **Disk** (internal drive, `data/work/demos/mapsize/`): about 100 GB (BEVPlace++ local features 160 KB per entry,
  about 40 GB; EgoNN 60 KB, about 15 GB; our union caches of the steps about 20 GB; key frames of STD / BTC about
  10 GB). The dry run used 7.7 GB.
