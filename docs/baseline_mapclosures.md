# MapClosures as a baseline on the six LiDAR test sets and the Boreas Road Trip

2026-12-23, branch `devel`. MapClosures: Gupta et al., IJRR 2026, github.com/PRBonn/MapClosures, release v2.2.0
(commit 95920fa5, = PyPI `map_closures` 2.2.0 with `kiss-icp` 1.3.0). Learning-free: density image of a local map, ORB
key points, a binary search tree (HBST) of the descriptors, 2-point RANSAC for a planar alignment.

Code: [scripts/mapclosures/](../scripts/mapclosures/). Rows in the stored layout of the baselines (methods
`mapclosures_native`, `mapclosures_same`), tables and logs in `data/work/demos/mapclosures/`, feature caches on the T9
(`/media/leonard/T9/ellipse-recog/mapclosures/`). Frozen thresholds:
`configs/lidar_benchmarks/mapclosures_{native,same}_frozen.json`.

## 1. Set-up

- Separate environment `data/work/mapclosures/venv` (Python 3.12, the released packages) and the authors' C++ library of
  v2.2.0 built with their CMake (OpenCV 4.11, Sophus, srrg_hbst as in their release): `scripts/mapclosures/setup_env.sh`.
  The repository environment is not changed.
- `scripts/mapclosures/native/mc_bench.cpp` (pybind11) calls the authors' functions: `AlignToLocalGround`,
  `GenerateDensityMap`, ORB with their values, self-similarity pruning, the HBST tree (`matchAndAdd` for the map,
  `match` without add for a query, as `MapClosuresInterSession` of their master branch), `ValidateClosure` per
  reference map. One change: their RANSAC builds a new `std::mt19937{std::random_device{}()}` in each of the 688 trials;
  on this machine that cost 80-300 ms per candidate map (more than 1 s per query). The copy seeds one generator per
  thread once; trials, inlier distance (3 px = 1.5 m) and the Kabsch step are the same. Checked against the authors'
  Python pipeline on KITTI 07: same closures and the same poses (difference 0.0).
- Released values: density-map resolution 0.5 m, density threshold 0.05, Hamming distance 50, voxel map 0.5 m with at
  most 20 points per voxel, range 100 m, a local map every 100 m of travel, 500 ORB features.
- Score of a query = RANSAC inliers of the best reference map. Answer pose:
  `T_world_query = T_world_ref inv(T_query<-ref)`, with `T_query<-ref = inv(Tg_query) P2d Tg_ref` of the authors
  (Tg = ground alignment of each local map).

## 2. Two rows per test set

| Row | Map | Query |
|---|---|---|
| Native | The authors' pipeline on the map sequence: voxel map of every scan, a new local map after 100 m (with their carry-over of the points within 100 m), placed with the truth poses (map builder). | A local map per query: every scan of the last 100 m of travel, chained by the stored scan-to-scan GICP odometry of our accumulated query (no truth on the query side), in the frame of the query scan. |
| Same data as ours | The map entries of our accumulation (2 m keyframes), each the same scans as `ours_ufa`. | The same scans as `ours_ufa`: the newest scan and one per 10 m back to 60 m, chained by the same odometry (`lc.Accum`). |

- KITTI global localisation and loop closure, MulRan loop closure: the map is the earlier part of the same drive; the
  local maps of the map are allowed only below the frame limit of each query (the protocol's exclusion).
- MulRan across sessions, NCLT, Sejong: the database is built from the map session, the query session only matches
  (no add). Controls (map of another place) and the KITTI negative runs as for every baseline.
- Planar pose and the 6-DoF check. MapClosures estimates x, y and yaw; roll, pitch and height come from the two ground
  fits. The main rows count the pose as the method gives it (2 m, 5 deg on the full rotation). A second reading
  ("planar", evaluator only) counts the horizontal distance and the yaw error (2 m, 5 deg); it changes mainly NCLT
  (Segway, pitching) and the same-data rows on MulRan loop closure.
- Place-only answer: the map scan nearest to the answer position (column "by place" of form (a), within 5 m).

## 3. Thresholds

- A: the published accept rule, more than 5 inliers (`inliers_threshold` of the pipeline).
- B: per data set the lowest inlier count with no false answer on the development sequences (the rule of every
  baseline: largest score of a wrong, control or negative answer). Frozen and committed before each test set ran:
  KITTI in `761a9341`, MulRan in `86a01357`, NCLT in `35609712`. Sejong uses the MulRan across-session value.

| | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT |
|---|---|---|---|---|---|
| B native (inliers >) | 5 | 5 | 4 | 5 | 4 |
| B same data (inliers >) | 4 | 6 | 4 | 4 | 3 |

- R100: recall at 100% precision by the full sweep of the score (oracle), as for every row.

## 4. Results on the six car test sets (rule B; test sets run once)

Form (b), all queries: found (2 m, 5 deg) / near (2-15 m) / wrong (beyond 15 m), c = answers on control queries;
R100 %. Ours: docs/map_null.md 13.1 and 15.1.

| Row | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT | Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (`ours_ufa`) | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / 1, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | 10,413 / 2,107 / 0, c 0; 75.1 |
| Ours, single scan (`ours_uf`) | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 9,579 / 1,942 / 0, c 0; 78.5 |
| MapClosures, native, B | 1,769 / 4 / 2, c 1; 23.3 | 2,439 / 11 / 1, c 0; 12.9 | 9,171 / 385 / 0, c 0; 42.8 | 2,747 / 3,653 / 0, c 0; 34.1 | 6,588 / 5,904 / 15, c 0; 6.6 | 3,438 / 976 / 0, c 0; 24.1 |
| MapClosures, native, A (> 5) | 1,769 / 4 / 2, c 1 | 2,439 / 11 / 1, c 0 | 8,915 / 311 / 0, c 0 | 2,747 / 3,653 / 0, c 0 | 5,073 / 4,673 / 8, c 0 | 3,438 / 976 / 0, c 0 |
| MapClosures, native, B, planar | 1,771 / 2 / 2, c 1 | 2,442 / 8 / 1, c 0 | 9,177 / 379 / 0, c 0 | 2,761 / 3,639 / 0, c 0 | 11,377 / 1,125 / 5, c 0; 32.1 | 3,445 / 969 / 0, c 0 |
| MapClosures, same data, B | 1,785 / 5 / 0, c 0; 25.0 | 1,725 / 2 / 0, c 0; 10.1 | 7,654 / 385 / 2, c 0; 33.0 | 2,559 / 2,613 / 1, c 0; 28.5 | 3,763 / 2,614 / 1, c 0; 8.6 | 986 / 265 / 0, c 0; 5.4 |
| MapClosures, same data, A (> 5) | 1,692 / 1 / 0, c 0 | 1,862 / 3 / 1, c 0 | 7,066 / 269 / 0, c 0 | 2,317 / 2,253 / 0, c 0 | 1,498 / 750 / 0, c 0 | 454 / 129 / 0, c 0 |
| MapClosures, same data, B, planar | 1,785 / 5 / 0, c 0 | 1,725 / 2 / 0, c 0 | 7,872 / 167 / 2, c 0 | 2,587 / 2,585 / 1, c 0 | 6,098 / 279 / 1, c 0; 13.2 | 1,025 / 226 / 0, c 0 |
| Queries | 7,135 | 17,135 | 21,421 | 8,140 | 27,970 | 18,235 |

Recall over the revisits (queries with a map entry within 5 m; form (a) positives), rule B:

| Row | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT | Sejong |
|---|---|---|---|---|---|---|
| Revisits | 2,040 | 2,181 | 7,648 | 6,520 | 24,168 | 16,899 |
| MapClosures, native | 66.6 | 65.7 | 90.4 | 41.6 | 24.6 | 20.3 |
| MapClosures, same data | 77.7 | 69.6 | 86.3 | 39.2 | 15.0 | 5.8 |

Form (c), scan overlap of at least 20% (found / near / wrong; recall %; R100 %):

| Row | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT | Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation | 2,609 / 4 / 0; 87.5; 88.7 | 3,159 / 3 / 0; 72.4; 69.5 | 9,952 / 120 / 0; 90.2; 92.1 | 2,861 / 1,165 / 0; 53.6; 60.5 | 22,084 / 298 / 0; 82.5; 86.3 | 10,237 / 57 / 0; 66.1; 87.1 |
| MapClosures, native | 1,637 / 0 / 2; 54.9; 52.4 | 2,022 / 5 / 1; 46.3; 43.5 | 9,066 / 370 / 0; 82.2; 82.2 | 2,715 / 1,289 / 0; 50.8; 51.3 | 6,580 / 2,083 / 15; 24.6; 6.9 | 3,342 / 29 / 0; 21.6; 27.7 |
| MapClosures, same data | 1,785 / 5 / 0; 59.8; 59.8 | 1,725 / 2 / 0; 39.5; 39.5 | 7,653 / 270 / 0; 69.4; 64.0 | 2,556 / 1,018 / 1; 47.9; 43.3 | 3,763 / 901 / 1; 14.1; 9.0 | 955 / 16 / 0; 6.2; 6.2 |

Full tables (forms a, b, c; all four readings): `data/work/demos/mapclosures/tables_mc.md`.

Cells where MapClosures is ahead of ours: MulRan across sessions, form (a) answers on the revisits within 5 m of the
place: native 4,570 (planar 4,581) against 4,467 (`ours_ufa`) and 4,532 (`ours_uf`); by pose 2,711 against 2,710
(`ours_ufa`, `ours_uf` 2,779). No other cell of the six test sets: MapClosures finds fewer queries on every set and has
the same or more false answers (KITTI global native: 2 wrong and 1 control answer at its frozen rule). Road Trip: section
5.3 (fewer wrong answers with the same data; native finds more far from the map drive on the short road, opposite
direction).

## 5. Boreas Road Trip

Same queries, classes (found 2 m / 5 deg, near 2-15 m, wrong beyond 15 m), map keyframes (2 m, truth poses) and
evaluator (`scripts/boreas/rt_baselines/rtb_eval.py`, imported unchanged) as the other Road Trip baselines, per
direction against the map drive (same / opposite). Thresholds, no new tuning: K = published (more than 5 inliers),
C = the frozen MulRan across-session value of the form (native > 5, same data > 4), B = oracle per route (the highest
score of a wrong answer of the route; a ceiling, not a result).

### 5.1 Rows with several scans per query (the comparison)

Code: `scripts/mapclosures/rt_acc.py`, chain `scripts/mapclosures/rt_acc_chain.sh`. Queries: the 5 m queries of our
accumulated Road Trip run (`ours_ufa`; rows of `rt_night.py` in the boreas-night worktree, read only; farm control
drives: the query list of the single-scan baselines). Odometry: the stored scan-to-scan GICP odometry of every scan of
the query drive (`rt_night.odo_file`), chained as `lc.Accum` does; no truth on the query side.

- Same data: query = the query scan and one earlier scan every 10 m back to 60 m (the scans of `ours_ufa`), moved into
  the query frame by the odometry, one 0.5 m voxel map. Map entry = per 2 m keyframe the keyframe scan and the earlier
  scans of the map drive every 10 m back to 60 m (same rule, truth poses: map builder).
- Native: map = the authors' pipeline over every scan of the map drive (truth poses), a local map per 100 m with their
  carry-over (19 to 564 local maps per route); query = a local map of every scan of the last 100 m of travel
  (odometry), in the frame of the query scan.
- Place answer: the map keyframe nearest to the answer position (a reference local map can lie up to 100 m away).
- Ours: the accumulated rows (`ours_ufa`); on the farm control drives the single-scan rows of ours (no accumulated run
  of ours there). Each table compares on the drives the row covers.

All routes, per direction (found / near / wrong; recall = found among the queries with the map within 5 m; place recall):

| Direction | Row | Queries | Found | Near | Wrong | Recall % | Place % |
|---|---|---|---|---|---|---|---|
| same | Ours, accumulation | 84,743 | 66,968 | 3,601 | 7 | 85.4 | 89.8 |
| same | MapClosures same data, K (> 5) | 84,743 | 45,994 | 3,553 | 3 | 58.9 | 63.3 |
| same | MapClosures same data, C (> 4) | 84,743 | 51,641 | 4,028 | 3 | 66.1 | 71.0 |
| same | MapClosures same data, B (oracle) | 84,743 | 52,203 | 4,251 | 0 | 66.8 | 72.0 |
| opposite | Ours, accumulation | 18,845 | 7,454 | 28 | 1 | 99.6 | 99.7 |
| opposite | MapClosures same data, K (> 5) | 18,845 | 1,909 | 6 | 0 | 38.2 | 38.1 |
| opposite | MapClosures same data, C (> 4) | 18,845 | 2,683 | 10 | 0 | 52.7 | 52.7 |
| opposite | MapClosures same data, B (oracle) | 18,845 | 2,328 | 10 | 0 | 49.1 | 49.2 |
| same | Ours, accumulation (native drives) | 54,974 | 44,643 | 2,387 | 1 | 82.2 | 86.6 |
| same | MapClosures native, K = C (> 5) | 54,974 | 31,613 | 4,452 | 13 | 58.3 | 66.3 |
| same | MapClosures native, B (oracle) | 54,974 | 30,461 | 4,218 | 0 | 56.1 | 63.6 |
| opposite | Ours, accumulation (native drives) | 14,662 | 6,268 | 23 | 0 | 99.7 | 99.7 |
| opposite | MapClosures native, K = C (> 5) | 14,662 | 3,699 | 54 | 1 | 73.1 | 73.1 |
| opposite | MapClosures native, B (oracle) | 14,662 | 3,879 | 69 | 0 | 78.1 | 78.3 |

Recall per route, same direction (same data K / native K; ours): loop 2025-07-18 79.5 / 73.5 (83.0), freeway 54.2 /
55.8 (93.8), farm 46.2 / 43.4 (75.3), short 55.5 / 51.8 (58.5), loop 2025-08-06 70.3 / - (88.3), loop 2024-12-04
37.6 / 45.0 (62.1), Glen Shields 56.1-65.1 / 42.2-87.3 (99.4-99.7). Opposite direction: short 68.4 / 90.1 (100),
freeway 35.9 / 50.0 (98.9), Glen Shields 29.9-34.7 / 4.1-77.7 (98-99.9). Full tables (per route and direction,
fall-off with the distance to the map drive, sets where the place is not in the map):
`data/work/demos/mapclosures/rt/acc_same/tables.md`, `acc_native/tables.md`; the same queries against the single-scan
map (the map entries of `ours_ufa`): `acc_samesm/tables.md` (recall 2.3-5.6%; MapClosures needs map entries built like
its queries).

Out-of-map queries: Glen Shields more than 200 m from the map route (10,066 queries; ours 6 wrong answers; MapClosures
same data 0 of 10,066, native 0 of 2,204: the native row ran on 2 of the 11 drives) (corrected 2026-12-25,
docs/proof/numbers.md item 12 and D7; was: "both MapClosures rows 0"); farm drives against the freeway map: no wrong answer of any row.

Native rows not run (budget of about 6 hours used, routes in the order loop 2025-07-18, freeway, farm, short, then
the others): loop 2025-08-06 (6 drives), loop 2024-12-04 drive 2024-12-04-11-56, Glen Shields 17 of 33 drives. Five
drives (freeway 2, farm 1, short 2) outgrew the 4 GB limit while the car stood (the sliding window keeps every point
for exact removal) and ran again under 7 GB with standing scans (moved less than 0.05 m from the last added scan) not
added.

### 5.2 Single scan per query (outside the method's design)

The first row: single scans on both sides (the single-scan map, the queries of the single-scan baselines; code
`scripts/mapclosures/rt_mc.py`). About 50 key points per scan; MapClosures is built for 100 m local maps. Kept for
the record; thresholds A = Glen Shields development drives (> 3), B, C (> 4), K (> 5).

| Direction | Row | Queries | Found | Near | Wrong | Recall % | Place % |
|---|---|---|---|---|---|---|---|
| same | Ours, single scan (frozen) | 84,743 | 66,183 | 2,563 | 8 | 84.5 | 87.7 |
| same | MapClosures A | 84,743 | 19,005 | 7,933 | 61 | 24.4 | 31.4 |
| same | MapClosures B (oracle) | 84,743 | 12,574 | 4,541 | 0 | 16.2 | 21.2 |
| same | MapClosures C | 84,743 | 14,711 | 5,526 | 8 | 18.9 | 24.6 |
| same | MapClosures K (> 5) | 84,743 | 11,432 | 4,030 | 0 | 14.7 | 19.2 |
| opposite | Ours, single scan (frozen) | 18,845 | 4,877 | 5 | 2 | 86.1 | 86.2 |
| opposite | MapClosures A | 18,845 | 477 | 227 | 0 | 10.5 | 11.9 |
| opposite | MapClosures B (oracle) | 18,845 | 174 | 65 | 0 | 3.9 | 4.2 |
| opposite | MapClosures K (> 5) | 18,845 | 162 | 58 | 0 | 3.7 | 4.0 |

Tables: `data/work/demos/mapclosures/rt/tables.md`.

### 5.3 Where MapClosures is ahead on the Road Trip

- False answers: fewer wrong answers than ours at K in the same direction with the same data (3 against 7) and in the
  opposite direction (0 against 1); none on the out-of-map Glen Shields queries (ours 6). Native at K has more (13
  same, 1 opposite, against 1 and 0).
- Far from the map drive, short road opposite direction (native, K): 65 of 75 queries found at 30-50 m (ours 0),
  122 of 740 at 15-30 m (ours 85; 1 wrong), 12 of 53 at 50-200 m (ours 0); freeway opposite at 50-200 m: 4 of 315
  (ours 1). Farm drives against the freeway map at 15-50 m (13 + 10 of 23 against 9 + 0), there against our
  single-scan rows.
- Ties: loop 2025-08-06 opposite (same data, oracle B: 91.7%) and loop 2024-12-04 opposite (1 query).
- Recall: no route and direction where MapClosures reaches ours at K or C.

## 6. Run time and map size

Shared machine (about eight other jobs), one thread per process; median per query of the stored rows (feature step,
which includes reading the scans from disk, plus the database query):

| | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT | Road Trip |
|---|---|---|---|---|---|---|
| Native, ms | 153 | 150 | 284 | 200 | 396 | 567 |
| Same data, ms | 70 | 71 | 52 | 216 | 44 | 304 (single scan: 40) |

The database query alone is 1-2 ms (KITTI 16, 13 local maps); the rest is the density image of a local map of about
1 million points (native) or 7 scans (same data). Map size (per local map the ground alignment, per kept key point its
image position and the 32-byte descriptor): native 0.08-0.15 MB per km (one local map per 100 m, 310-450 key points
each), same data 1.4-3.4 MB per km (one entry per 2 m). Road Trip maps of all seven routes: native 14 MB, same data 339 MB,
single scans 196 MB.

## 7. Limits

- Native query local maps use our stored GICP odometry, not KISS-ICP; their extent (100 m) and voxel rules are the
  authors'. No de-skewing (every method reads the scans as stored).
- MapClosures is built for loop closure inside one drive with 100 m local maps; single scans (Road Trip, about 50 key
  points per scan) and across-session maps are outside its design. Both are reported because the protocol requires the
  same data for every method.
- MulRan across sessions and Sejong: many "near" answers of every method come from a local offset of the session truths
  (docs/mulran_truth_check.md), not from MapClosures.
- The RANSAC draws are random (no fixed seed in the authors' code); a second run can change counts by a few queries.
- Sejong was copied one sequence at a time and deleted after its features; all scan copies are deleted.
