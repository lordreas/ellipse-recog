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
(`ours_ufa`, `ours_uf` 2,779). No other cell: MapClosures finds fewer queries on every set and has the same or more
false answers (KITTI global native: 2 wrong and 1 control answer at its frozen rule).

## 5. Boreas Road Trip

Same queries, scans, map keyframes, classes and evaluator as the other Road Trip baselines
(`scripts/boreas/rt_baselines/`, imported unchanged by `scripts/mapclosures/rt_mc.py`): 70 drives, 109,343 query rows,
maps of 2 m keyframes with truth poses. Our Road Trip run localises single scans, so the MapClosures row uses single
scans on both sides (one row; a native 100 m query needs odometry of every drive, not stored). Thresholds: A = Glen
Shields development drives (inliers > 3), B = oracle per route, C = MulRan across sessions (> 4), K = published (> 5).

All routes, per direction (found / near / wrong; recall over queries with the map within 5 m; place recall):

| Direction | Row | Queries | Found | Near | Wrong | Recall % | Place % |
|---|---|---|---|---|---|---|---|
| same | Ours (frozen) | 84,743 | 66,183 | 2,563 | 8 | 84.5 | 87.7 |
| same | MapClosures A | 84,743 | 19,005 | 7,933 | 61 | 24.4 | 31.4 |
| same | MapClosures B (oracle) | 84,743 | 12,574 | 4,541 | 0 | 16.2 | 21.2 |
| same | MapClosures C | 84,743 | 14,711 | 5,526 | 8 | 18.9 | 24.6 |
| same | MapClosures K (> 5) | 84,743 | 11,432 | 4,030 | 0 | 14.7 | 19.2 |
| opposite | Ours (frozen) | 18,845 | 4,877 | 5 | 2 | 86.1 | 86.2 |
| opposite | MapClosures A | 18,845 | 477 | 227 | 0 | 10.5 | 11.9 |
| opposite | MapClosures B (oracle) | 18,845 | 174 | 65 | 0 | 3.9 | 4.2 |
| opposite | MapClosures K (> 5) | 18,845 | 162 | 58 | 0 | 3.7 | 4.0 |

Per route and direction, fall-off with the distance to the map drive, and the sets where the place is not in the map:
`data/work/demos/mapclosures/rt/tables.md`. Recall per route (same direction, rule K): short 31.9, Glen Shields 4.3 /
5.2, loop 2025-08-06 9.3, loop 2024-12-04 7.2, farm 15.0, loop 2025-07-18 42.3, freeway 12.7 (ours 57.7 to 94.9).
MapClosures finds nothing beyond 15 m from the map drive (ours up to 95%). Where MapClosures is ahead: false answers
only. At K and B it gives 0 wrong answers on every route (ours 8 same, 2 opposite: Glen Shields far from the map route
and short road); at A and C it gives more (61 and 8).

## 6. Run time and map size

Shared machine (about eight other jobs), one thread per process; median per query of the stored rows (feature step,
which includes reading the scans from disk, plus the database query):

| | KITTI global | KITTI loop | MulRan loop | MulRan across | NCLT | Road Trip (single scan) |
|---|---|---|---|---|---|---|
| Native, ms | 153 | 150 | 284 | 200 | 396 | - |
| Same data, ms | 70 | 71 | 52 | 216 | 44 | 40 |

The database query alone is 1-2 ms (KITTI 16, 13 local maps); the rest is the density image of a local map of about
1 million points (native) or 7 scans (same data). Map size (per local map the ground alignment, per kept key point its
image position and the 32-byte descriptor): native 0.08-0.15 MB per km (one local map per 100 m, 310-450 key points
each), same data 1.4-3.4 MB per km (one entry per 2 m), Road Trip single scans 2-102 MB per route map.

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
