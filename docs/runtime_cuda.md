# Run time: front-end with CUDA kernels (Oxford Spires, KITTI)

Agent study of 2026-12-03 (request of the user: "Runtime is not great so far. If our front-end and engine still
include PyTorch, replace with native CUDA kernels."). Branch `runtime-cuda` (from `spires-tls-bench`). Code:
[frontend_cuda.py](../src/ellipse_recog/landmarks/frontend_cuda.py),
[frontend_kernels.py](../src/ellipse_recog/gpu/frontend_kernels.py),
[runtime_cuda.py](../scripts/spires/runtime_cuda.py), test
[test_frontend_cuda.py](../tests/test_frontend_cuda.py). Outputs: `data/work/demos/spires_tls/runtime/` (main
checkout): `profile_*`, `compare_*`, `extract_*`, `check_*`, `timing_*`, `engine_*`.

Abbreviations: GPU = graphics processing unit; CPU = central processing unit (the processor); GICP = generalised
iterative closest point; p90 = 90th percentile; IPP = Intel Integrated Performance Primitives.

## Summary

- **Front-end + engine is now below BEVPlace++ on every row** (median per query, exclusive GPU lock):

  | row | ours before (reports) | ours now (front-end + engine) | BEVPlace++ |
  |---|---|---|---|
  | Spires 1 s submap, objects | 195.6 | **2.5** (1.1 + 1.3) | 24.5 |
  | Spires 1 s submap, objects + top-view corners | 316.7 (313.5 + 3.2) | **6.5** (3.4 + 2.8) | 24.5 |
  | Spires single scan, objects | 23.1 | **1.8** (0.6 + 1.1) | 15.3 |
  | Spires single scan, objects + top-view corners | 38.4 (35.9 + 2.5) | **4.5** (2.3 + 2.1) | 15.3 |
  | KITTI scan, objects | 95 | **2.3** (0.6 + 1.6) | 17.9 |

  The submap build (odometry: GICP of the scans of the 1 s window) is outside both columns, as in the baseline
  report. In a stream it is one GICP registration per new scan: 18.7 ms on 3 threads (section 6).
- **Cause of the old numbers.** The front-end ran on the processor. A GPU object extractor (`objects_gpu`, CUDA
  kernels with PyTorch for sorts, prefix sums and compaction) existed since round R3 of the Boreas log, but the Spires
  bench (`tls_bench._objects`) and the KITTI method (`live_extraction = false`) call the processor detector
  `objects.Objects`. On the same clouds `objects_gpu` needs 0.5-1.0 ms with bit-identical positions (600 of 600
  clouds). The processor time is the Python k-d tree pair search and the sparse connected components (section 2).
- **New front-end without PyTorch** (`FrontendCuda`, extractor kinds `objects_cuda` and `topview_cuda`; off by
  default, nothing that existed changed): one upload of the scans, join and levelling on the GPU, objects with the
  kernels of `objects_gpu` and CuPy for sorts and prefix sums, top-view corners with new kernels up to the two band
  images; the OpenCV steps of the top-view corners (blur, Harris response, peaks, suppression: 1.6-2.0 ms) stay on
  the processor so that the corners are the processor's bit for bit.
- **Same landmarks, same result.** All 1,294 tuning queries, submaps and scans: the stored landmark arrays (positions,
  kind, score) are equal to the processor caches for both detectors (67,606 / 173,617 / 40,360 / 44,580 landmarks).
  End-to-end with the GPU landmarks: objects, list of 8: 440 found / 1 near / 0 wrong (reference 440 / 1 / 0);
  objects + top-view corners, list of 50: coverage of the first hypothesis 76.8% (reference 76.8%); every result row
  equal (pose errors, ranks, groups). KITTI: 130 of 130 answers equal to the stored processor run.
- **Still PyTorch: the engine** (1.1-2.8 ms). Its GPU kernel time is 0.6 ms (objects, submap), half of it in PyTorch
  kernels (sort, top-k, prefix sum); the rest is host time of 109 PyTorch calls and 11 waits per query. CuPy calls are
  not cheaper than PyTorch calls (sort 55 against 25 microseconds, prefix sum 9 against 6), so a port to CuPy calls
  gives nothing; a gain needs fused kernels. Not done (the engine is not the limit); listed in section 8.

## 1. Set-up

- Workstation: NVIDIA GeForce RTX 5090, AMD Ryzen 7 9800X3D (8 cores, 16 logical processors). CuPy 14.2, PyTorch
  2.15, OpenCV 5.0 (with IPP), NumPy 2.4 (OpenBLAS 0.3.31).
- Clouds: (a) Spires 1 s submaps and (b) Spires single scans of the tuning queries (200 spread over the 1,294 for the
  profile and the timing; all 1,294 for the equality check), (c) KITTI sequence 07 scans (200 frames spread over the
  sequence for the profile and the landmark comparison; the 130 stored queries of 07 and 09, own and control maps,
  for the timing and the answer check). No validation sequence and no locked site was run or opened.
- Detector values: objects of the bench and of `configs/boreas/kernels_gs.toml` (footprint 4 m, extent 0.25 m, 6
  voxels, range 100 m); top-view corners `topview@r03`. KITTI: objects only (no levelling, as the KITTI method).
  Engine `ours_gpu_tri_comb`, unchanged; list of 8 groups for the objects rows, 50 groups for objects + top-view
  corners (the coverage rows of [spires_candidates.md](spires_candidates.md)).
- Processor stages: one thread (`OMP_NUM_THREADS=1`, OpenCV one thread), as the reference timing. GICP: 3 threads.
- Timing: front-end and engine back to back in one process, per query one warm-up and 3 timed runs, median per query;
  the table gives the median and p90 over the queries. The front-end time starts with the de-skewed float32 scans in
  memory and ends with the landmarks on the host; it includes the upload, the join, the levelling and the
  download. Stage times come from CUDA events in an extra run. Exclusive GPU lock (main checkout's
  `gpu_lock.sh`); load average (1 minute) 1.4-5.1 of 16 (other agents' processor jobs; no other GPU job).

## 2. Profile before

Median ms per cloud (200 clouds each; processor one thread; load average 2.2-3.1). `obj_*` = `objects.Objects`
step by step, `tv_*` = `TopviewCorners.run` step by step (copies with timers; their outputs were checked against the
detectors on every cloud).

| stage | Spires submap | Spires scan | KITTI scan |
|---|---|---|---|
| points (median) | 645,171 | 58,451 | 122,590 |
| join of the window (host, float64) | 3.7 | - | - |
| levelling (host) | 1.8 | 0.2 | - |
| objects: range crop | 15.1 | 1.4 | 3.1 |
| objects: ground cells, 3 x 3 minimum (Python loop over cells) | 16.1 | 2.1 | 5.1 |
| objects: height filter | 2.7 | 0.3 | 0.7 |
| objects: voxels (np.unique, np.add.at) | 18.0 | 1.7 | 5.1 |
| objects: k-d tree pairs within 0.9 m | 31.7 | 5.6 | 20.7 |
| objects: link test and connected components (SciPy) | 156.2 | 9.2 | 58.4 |
| objects: cluster statistics | 5.3 | 3.2 | 6.6 |
| **objects, all (median of the sums)** | **249.5** | **23.5** | **104.9** |
| top-view: range crop | 8.1 | 0.8 | 1.6 |
| top-view: ground grid | 29.1 | 2.7 | 5.7 |
| top-view: height above the ground | 14.8 | 1.4 | 2.9 |
| top-view: band images | 27.4 | 2.6 | 5.6 |
| top-view: blur / Harris / peaks / suppression (OpenCV, SciPy) | 0.3 / 0.8 / 0.5 / 0.7 | 0.2 / 0.7 / 0.5 / 0.3 | 0.3 / 1.2 / 0.7 / 0.8 |
| **top-view, all** | **81.9** | **9.3** | **19.1** |
| existing `objects_gpu` (PyTorch glue), whole call | 0.95 | 0.48 | 0.56 |
| submap build: GICP of the 1 s window (11 scans, 3 threads) | 187.3 | - | - |

The objects time of this profile (249.5 ms) is above the 193.6 ms of the baseline report: other queries (200
against 40) and other load; the share of the stages is what matters. 97% of the processor time is host work; no GPU
was used. `objects_gpu` stages (wait after every stage): upload 0.39 ms, ground 0.15, voxel sort (PyTorch) 0.11,
voxel mean 0.07, grid (PyTorch sort, prefix sum) 0.06, links 0.08, components 0.01, grouping (PyTorch sort,
compaction) 0.07, statistics 0.07, features on the host 0.07 (submap).

Engine (`ours_gpu_tri_comb`, 100 queries, processor landmarks, torch profiler with CUDA activity; wall time from
runs without the profiler):

| row | wall ms | GPU kernels: ours / PyTorch ms | copies ms | PyTorch calls | kernel launches | copies and fills | waits |
|---|---|---|---|---|---|---|---|
| Spires submap, objects, 8 groups | 1.41 | 0.33 / 0.29 | 0.02 | 109 | 58 | 36 | 11 |
| Spires scan, objects, 8 groups | 1.35 | 0.31 / 0.24 | 0.02 | 109 | 58 | 36 | 11 |
| KITTI scan, objects, 8 groups | 1.70 | 0.33 / 0.64 | 0.03 | 109 | 76 | 52 | 11 |
| Spires submap, objects + top-view, 50 groups | 2.92 (p90 8.2) | 1.01 / 1.15 | 0.04 | 109 | 136 | 56 | 11 |

The GPU works 0.6-2.2 ms of each engine call; the rest is host time (calls, launches, waits).

## 3. New front-end

`FrontendCuda.run(scans, T, R)`: the de-skewed float32 scans of the window, their odometry poses and the levelling
rotation (IMU gravity) in, the landmarks of both detectors in the levelled frame out.

1. **Upload** once: the scans packed into one pinned host buffer, one copy (0.43 ms for 645,171 points; 0.07 ms for a
   scan).
2. **Join and levelling** (`fe_join_level`, one thread per point): the move of every scan and the levelling in float64,
   and the float32 copy that the object detector reads. NumPy's `p @ R.T` on this workstation is
   `fma(z, c, fma(y, b, x * a))` per row (OpenBLAS); the kernel uses that order with explicit fused multiply-add
   intrinsics and is bit-identical (measured on 599,919 points; the three other orders differ on 42-75% of the points).
3. **Objects**: the ten kernels of `objects_gpu` unchanged; the three stable sorts are `cupy.argsort` (Thrust stable
   sort by key), the prefix sum `cupy.cumsum`, the compaction `cupy.flatnonzero`. Features and filters on the host
   with the expressions of `objects_gpu`.
4. **Top-view corners**: new kernels `tv_select` (range crop with `hypot`, minimum and maximum of x and y),
   `tv_ground` (lowest z per 2 m cell), `tv_ground3` (3 x 3 minimum inside the grid shape, NaN where empty) and
   `tv_image` (height above the ground, the two binary band images). Every deciding operation is the NumPy expression
   in NumPy's order with round-to-nearest intrinsics. One download of the two images and the ground grid, then the
   unchanged OpenCV code of `TopviewCorners.run` on the host.

**Shared steps.** Upload, join and levelling are shared. The ground grids are not: the two detectors define them
differently (objects: range 2.5-100 m, 3 x 3 neighbours through the linear cell index, which wraps at the row ends;
top-view: range 1-40 m, 3 x 3 neighbours in the 2D grid with an empty border). One grid for both would change the
landmarks of one detector.

**Why OpenCV stays on the host.** OpenCV 5.0 here is built with IPP; its float32 Gaussian blur, Sobel and box filter
have an operation order that cannot be read from the source, and peaks are ties of equal responses (a 1-unit change
in the last place changes a peak). A GPU Harris would give other corners. The host part costs 1.6-2.0 ms (median).

## 4. Same landmarks

Landmarks of the GPU front-end against the processor detectors on the same clouds (`compare`, 200 clouds each):

| clouds | objects (processor / GPU) | positions equal | saliency, size | geometric feature, largest difference | top-view corners | positions, scores, bands equal |
|---|---|---|---|---|---|---|
| Spires submaps | 10,383 / 10,383 | 200 of 200 | equal | 0 | 26,642 / 26,642 | 200 of 200 |
| Spires scans | 6,181 / 6,181 | 200 of 200 | equal | 7.1e-15 | 6,828 / 6,828 | 200 of 200 |
| KITTI scans | 17,369 / 17,369 | 200 of 200 | equal | 0 | 33,121 / 33,121 | 200 of 200 |

The only difference is the geometric feature (`geom`) of one scan object, 7.1e-15: the covariance is summed in
another order on the GPU (known from `objects_gpu`, R3 of the Boreas log). The triple engine and the landmark caches
do not use this feature.

All 1,294 tuning queries (`extract`; landmarks written in the cache format of `tls_bench.run_detector`): the arrays
(positions, kind, score) are equal to the stored processor caches in 1,294 of 1,294 clouds for each of objects and
top-view corners, submaps and scans.

End-to-end (`check`: `cand_cover.py run` with the GPU caches; tuning set; result rows compared one by one):

| run | found / near / wrong (GPU; reference) | coverage@1 / @5 % (GPU; reference) | rows equal (pose errors, rank, groups) |
|---|---|---|---|
| objects, submaps, 8 groups | 440 / 1 / 0; 440 / 1 / 0 | 51.4 / 52.6; 51.4 / 52.6 | 1,294 of 1,294 |
| objects + top-view, submaps, 50 groups | 164 / 0 / 0; 164 / 0 / 0 | 76.8 / 79.4; 76.8 / 79.4 | 1,294 of 1,294 |
| objects, scans, 8 groups | 54 / 0 / 0; 54 / 0 / 0 | 36.6 / 38.1; 36.6 / 38.1 | 1,294 of 1,294 |
| objects + top-view, scans, 50 groups | 10 / 0 / 0; 10 / 0 / 0 | 69.6 / 73.3; 69.6 / 73.3 | 1,294 of 1,294 |

KITTI: the 130 stored queries (07 own and control, 09 own) with the GPU landmarks give the same answer as the stored
processor run in 130 of 130 (73 answered; poses within 1e-9).

## 5. Timing after

Median / p90 ms per query (`timing`; exclusive GPU lock; load average before / after in the last row).

| stage | Spires submap, objects | Spires submap, objects + top-view | Spires scan, objects | Spires scan, objects + top-view | KITTI scan, objects |
|---|---|---|---|---|---|
| pack on the host | 0.13 | 0.13 | 0.01 | 0.02 | 0.03 |
| upload | 0.44 | 0.43 | 0.07 | 0.07 | 0.12 |
| join and levelling | 0.04 | 0.04 | 0.03 | 0.03 | 0.01 |
| objects, GPU (ground, voxel sort, voxel mean, grid, links, components, statistics) | 0.53 | 0.52 | 0.41 | 0.42 | 0.41 |
| objects, host features | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| top-view, GPU kernels / wait / download | - | 0.29 / 0.05 / 0.09 | - | 0.12 / 0.06 / 0.08 | - |
| top-view, OpenCV on the host | - | 1.97 | - | 1.55 | - |
| **front-end (wall)** | **1.09 / 1.29** | **3.38 / 4.02** | **0.55 / 0.57** | **2.30 / 2.80** | **0.58 / 0.64** |
| **engine (wall)** | **1.25 / 1.37** | **2.75 / 7.79** | **1.14 / 1.38** | **2.14 / 2.34** | **1.56 / 1.72** |
| **total (wall)** | **2.49 / 2.72** | **6.49 / 11.23** | **1.82 / 2.09** | **4.52 / 5.17** | **2.31 / 2.44** |
| BEVPlace++ (baseline reports, total) | 24.5 | 24.5 | 15.3 | 15.3 | 17.9 |
| landmarks per query (median) | 46 | 170 | 26 | 59 | 100 |
| load average before / after | 5.1 / 3.9 | 1.6 / 1.4 | 1.9 / 1.9 | 2.6 / 2.4 | 4.6 / 4.6 |

The target is reached on every row, also at the 90th percentile. The p90 of the engine with objects + top-view on
submaps (7.8 ms) comes from queries with 0.4-0.7 million candidates (known from spires_candidates.md). The machine
was not idle (other agents' processor jobs, load 1.4-5.1); no other GPU job ran during the timing.

## 6. Submap build

Not ported. The GICP of the 1 s window (11 scans, 10 registrations) takes 187.3 ms (p90 232.4) on 3 threads; the
join and levelling of the window, 5.5 ms on the host, now take 0.04 ms on the GPU plus the upload. The window GICP is
odometry: in a stream each new scan is registered once, 18.7 ms (p90 23.2) per registration on 3 threads, and a
robot with its own odometry needs none. BEVPlace++ on submaps gets the same submaps; its 24.5 ms does not contain the
build either. The upload of the window (0.43 ms) also falls to one scan per query in a stream (0.07 ms).

## 7. Jetson

The front-end uses CuPy and NVRTC only (no new dependency; `pyproject.toml` and the lock file unchanged). The warp
reductions of the object kernels need compute capability 8.0 or newer (Orin: 8.7). The join and levelling are
bit-identical to NumPy only where NumPy's matrix product uses the same fused order; another BLAS (Jetson: ARM
OpenBLAS) may round differently in the last place. Not run on the Jetson.

## 8. What is still PyTorch, follow-ups (not started)

- **Engine** (`backend_tri.py`, `kernels_scale.py`, `kernels_tri.py`, `torch_ops.py`): tensor allocation,
  `torch.sort`, `torch.cumsum`, `torch.topk`, `torch.cat`, one copy to the host. 109 PyTorch calls and 11 waits per
  query; PyTorch kernels 0.24-0.64 ms (objects rows). Host cost per call (`callcost`, 4,096 elements): sort PyTorch
  25 / CuPy 55 microseconds, prefix sum 5.5 / 9.2, concatenate 3.4 / 8.3, zeros 2.7 / 2.4, a raw kernel launch 2.2.
  A gain needs fewer calls (fused kernels, a sort and top-k inside the vote kernels, one wait per query), not CuPy in
  place of PyTorch. Estimated upper bound: about half of the 1.1-1.6 ms engine time (the host share).
- `objects_gpu` (the existing extractor with PyTorch) is unchanged; `objects_cuda` is its PyTorch-free twin.
- Harris response, peaks and suppression on the GPU (1.6-2.0 ms on the host): other corners than OpenCV with IPP;
  needs its own coverage run.
- GICP odometry on the GPU or the robot's odometry for the submap build.
- Fewer waits in the front-end: 3 waits per object call (voxel count, cluster count, statistics) and 1 for the
  top-view.
- Wire `FrontendCuda` into `ours_gpu` (`live_extraction` uses `objects_gpu` today) and into the bench scripts as the
  default detector of the timing rows. (Done in part 2, section 9.)

## 9. Part 2 (coordinator's request of 2026-12-03, evening)

`spires-tls-bench` (rounds 11, 12 and the fair test; sections 20-22 of the bench report) was merged into
`runtime-cuda` without conflicts. Tuning set only; no validation sequence, no locked site, no Bodleian data read.
All new behaviour is an option that is off by default: `live_frontend`, `lmrule` and `member_cap` of `ours_gpu`
(stored in the parameters only when set).

### 9.1 GPU front-end in the method

- `ours_gpu` option `live_frontend` (for example `{kind = "frontend_cuda", objects = {...}, topview = {...},
  topview_cap = 64}`): the method builds the extractor at map load (new kind `frontend_cuda`: objects and / or top-view
  corners as one landmark set, tag 0 objects, 1 corners; `topview_cap` = the strongest N corners, the `#N` of the
  bench). `localize(frame)` extracts from the frame (a levelled cloud); the new `localize_scans(uid, scans, T, R)` joins
  and levels the scans of the window on the GPU and returns the pose of the levelled frame.
- Bench command `runtime_cuda.py chain`: from the de-skewed scans of each tuning query to the answer, no landmark cache.
  Growing horizon (D): the landmarks of the earlier views come from the same front-end (computed once per view).
- Check from the clouds (all 1,294 tuning queries): objects, list of 8: **440 / 1 / 0** (reference 440 / 1 / 0);
  objects + top-view corners, list of 50, round-11 rule (row 6): 960 / 0 / 1 (offline 960 / 0 / 1); growing horizon,
  round-11 rule (row 7): 1,110 / 8 / 0 (offline 1,110 / 8 / 0). The query positions reach the engine directly as
  float32 levelled positions (the cache route rotates them back and forth); no answer changed.

### 9.2 Landmark-map decision rules in the engine

- **Kernel** ([lmrule_kernels.py](../src/ellipse_recog/gpu/lmrule_kernels.py), CuPy): for the poses of the top 5
  groups (and, for test 2, the 8 moved copies of each: 45 poses), one thread per (pose, query landmark): the landmark
  moved by the pose (`x @ R.T + t` in NumPy's operation order), the nearest map landmark of the same type within 1.5 m
  in 3-D and in 2-D, and the map landmarks of the type within 3 m (ball and disc); then one block per pose for the
  one-to-one assignment (the closest query landmark keeps a map landmark; ties: the lower query index, as the offline
  stable sort). One wait per query. The map landmarks are kept once more in float64 with their type in cells of 1.5 m
  (the count grid of the engine holds float32 positions relative to the map centre; the rules compare offsets with
  0.3 m and 3 sigma in float64, as the offline k-d trees).
- **Rules** ([lmrules.py](../src/ellipse_recog/core/lmrules.py), `ours_gpu` option `lmrule`): `test2` (round 10),
  `llr` (round 11), `lookalike` (round 12) with the formulas of the offline scripts; every value from the
  configuration ([lmrules.toml](../configs/spires/lmrules.toml) holds frozen rows 2-10); defaults = the frozen values
  of variant C. The map-only look-alike statistics are stored with the map (`lookalike.json` in the map folder,
  written by `runtime_lmrules.py lookalike` from section 21.1). H = the larger of the fits and the map views, as the
  stored bound (`log_h`). The hash, the vote and the present decision are unchanged; the rule replaces the
  decision only when the option is set.
- **Offline reference with the frozen values** (`runtime_lmrules.py ref`: the stored offsets of rounds 10 and 11 with the
  frozen values, as `tls_fair.py` applies them): rows 2, 3, 5, 6, 7 give the numbers of sections 20.5 / 21.3; rows 4,
  8, 9, 10 differ from the printed tuning numbers because the printed numbers come from the unrounded calibrated values
  (theta 35.9 is a rounded value; rows 8-10 printed with the unrounded p_d, sigma, p_L, sigma_L), the frozen rows use
  the rounded values (as the fair test did).

Equality (tuning; forms B own site, Bc and Bc2 control on both other sites: 3,882 lists per row):

| row | variant, rule | engine option: found / near / wrong, control | offline, frozen values | printed in the bench report | same decision | top-5 list equal |
|---|---|---|---|---|---|---|
| 2 | B, test 2 | 891 / 0 / 0, 0 | 891 / 0 / 0, 0 | 891 / 0 / 0, 0 | 3,882 of 3,882 | 3,882 |
| 3 | C, test 2 | **953 / 1 / 0, 0** | 953 / 1 / 0, 0 | 953 / 1 / 0, 0 | 3,882 of 3,882 | 3,882 |
| 4 | D, test 2 | 1,085 / 4 / 0, 0 | 1,085 / 4 / 0, 0 | 1,086 / 4 / 0, 0 | 3,882 of 3,882 | 3,882 |
| 5 | B, round 11 | 847 / 0 / 0, 0 | 847 / 0 / 0, 0 | 847 / 0 / 0, 0 | 3,882 of 3,882 | 3,882 |
| 6 | C, round 11 | **960 / 0 / 1, 0** | 960 / 0 / 1, 0 | 960 / 0 / 1, 0 | 3,882 of 3,882 | 3,882 |
| 7 | D, round 11 | 1,110 / 8 / 0, 0 | 1,110 / 8 / 0, 0 | 1,110 / 8 / 0, 0 | 3,882 of 3,882 | 3,882 |
| 8 | B, round 12 | 908 / 0 / 1, 0 | 908 / 0 / 1, 0 | 907 / 0 / 1, 0 | 3,882 of 3,882 | 3,882 |
| 9 | C, round 12 | 943 / 1 / 4, 0 | 943 / 1 / 4, 0 | 939 / 1 / 4, 0 | 3,882 of 3,882 | 3,882 |
| 10 | D, round 12 | 867 / 4 / 0, 0 | 867 / 4 / 0, 0 | 857 / 4 / 0, 0 | 3,882 of 3,882 | 3,882 |

- No query differs between the engine option and the offline rule. The margins differ by at most 3e-5 (B, C, round
  11 and 12) and 0.36 (D): the engine reads float32 query positions (`Landmarks.xyz`), the offline scripts float64; in D
  a moved copy of test 2 changed its count by 1 in one query (0.125 = 1 / 8), never at a decision.
- Rule time on the GPU (45 or 5 poses, one wait, the rule on the host): 0.3-0.6 ms (B, C), 0.9-1.3 ms (D), against
  2.1-9.9 ms per query on the processor (bench report 20.3).

### 9.3 Repeated back-end runs (found in the profile of the whole chain)

The triple back-end has member tables for 2,048 members; a query whose groups have more members is run again with room
for all (the answer does not depend on the room). In the growing horizon (D) 31 of 40 queries ran twice: engine 20.6
ms instead of 8.1 ms. Option `member_cap` of `ours_gpu` (off by default): room for more members from the start. With
65,536: 0 of 200 queries repeated; same decisions in all 3 x 3,882 lists of rows 4, 6, 7. Cost: larger tables to
clear (engine, 200 queries: C median 3.4 to 4.0 ms, p90 8.9 to 4.5 ms; D median 21.0 to 8.7 ms).

### 9.4 The whole chain per query

Front-end (GPU) + engine + decision, median / p90 ms, 200 tuning queries (KITTI: the 130 stored queries), one warm-up
and 3 timed runs per query, exclusive GPU lock, `member_cap` 65,536. Load average (1 minute) 7.1-7.2 of 16 during all
rows (other agents' processor jobs; no quiet moment; the host OpenCV step of the top-view corners is the most
load-sensitive part: 1.6-2.0 ms at load 1.4-2.6 in section 5, more here).

| row | rule | front-end | engine | decision | total | BEVPlace++ |
|---|---|---|---|---|---|---|
| Spires submap, objects + top-view, single view (C) | round 11 (row 6) | 4.97 / 6.19 | 3.95 / 4.47 | 0.71 / 0.77 | **9.96 / 11.11** | 24.5 |
| Spires submap, growing horizon (D) | round 11 (row 7) | 4.56 / 6.11 | 8.71 / 12.22 | 1.20 / 1.54 | **15.07 / 18.79** | 24.5 |
| Spires scan, objects + top-view, single view | round 11 (row 6 values) | 2.82 / 3.37 | 2.65 / 3.15 | 0.48 / 0.51 | **6.07 / 6.86** | 15.3 |
| Spires submap, objects, single view | present vote rule | 1.35 / 1.55 | 1.51 / 1.74 | in the engine | **3.10 / 3.35** | 24.5 |
| KITTI scan, objects | present vote rule | 0.73 / 0.77 | 1.89 / 2.07 | in the engine | **2.83 / 3.01** | 17.9 |

- Every row is below BEVPlace++, also at p90. Without `member_cap` the growing horizon was 26.8 / 38.8 ms (above
  BEVPlace++, at the same load).
- D front-end = the newest submap only (the earlier views were detected when they were the newest).
- The scan row uses the frozen values of row 6 (tuned on submaps) for timing only; no rule was frozen for scans.
- Engine stages of D (CUDA events, median): lookup 3.65 ms, regroup 0.67, pools of up to 7 views 0.80, group fits 0.73,
  vote 0.53, fits 0.57.

### 9.5 What is still PyTorch, and why (measured)

The engine (`backend_tri.run_compact` and the wrappers of `kernels_tri.py`, `kernels_scale.py`) still uses PyTorch for
memory, `torch.sort` of the bin keys, `torch.cumsum`, `torch.topk` and one copy to the host; all its own work is in
CuPy kernels. Fused kernels were not written; the reasons, measured:

- Host share of the engine call: 0.6-0.8 ms of 1.4-2.9 ms (profile of section 2: GPU kernels 0.6-2.2 ms, 109 PyTorch
  calls, 11 waits). The repeated runs of 9.3 cost far more (12 ms in D) and are removed by the option.
- The PyTorch GPU work is real work: sort of the bin keys (0.3-1.2 ms of kernel time); CuPy's sort is not faster
  (20,000 / 100,000 / 500,000 keys: PyTorch 56 / 68 / 90 microseconds, CuPy 67 / 58 / 76).
- `torch.topk` defines the order of equal vote counts, and the first groups depend on it; a CuPy replacement
  (`argpartition` + sort) is 2 times slower (66-120 against 146-214 microseconds) and has another tie order, so the
  answers could change; an own top-k kernel would have to reproduce PyTorch's tie order first.
- Per call, CuPy is not cheaper than PyTorch (section 8), so a library swap without fusion gives no gain.
- Expected gain of a fused engine (one kernel chain without the per-view waits of D and with an own top-k): at most
  the host share, 0.6-0.8 ms per query; it was not started, as the request puts it after the items above.

Follow-ups (not started): fused engine with an own top-k in PyTorch's tie order; the pools of the views of D in one
launch without a wait per view (0.8 ms); an adaptive member room (the largest member count of the last queries)
instead of a fixed 65,536; Harris on the GPU; the rules on the Jetson.

## 10. All landmark extraction on the GPU, full-chain times (request of 2026-12-08)

Branch `work/runtime` (from `devel`). User: "all landmark extraction should run on the gpu. and runtimes should
always report the full chain. We will not beat all of the baselines but we should beat bevplace++." Development data
only; no test sequence, no Spires validation sequence, no locked site was read. Every new behaviour is an option, off
by default; with all options off every stored result is unchanged (tests pass). Code: `scripts/runtime/` (`chain.py`,
`timing.sh`, `fe_check.py`, `fe_check_forest.py`, `nclt_dev.sh`, `nclt_check.py`, `spires_check.sh`). Outputs:
`data/work/demos/runtime/` (main checkout).

### 10.1 Answer

- **Full chain, ours faster than BEVPlace++ on every development set**, single scan and with accumulation (table
  10.5). Single scan 5.7-6.4 ms against 13.0-16.6 ms for BEVPlace++ (2.1-2.7 times faster). With accumulation
  10.1-12.8 ms.
- **Two front-end variants.** (A) objects on the GPU, the corner step (blur, Harris, peaks, suppression) on the
  processor with OpenCV: the stored landmarks bit for bit on every data set, the stored answers unchanged. (B) all on
  the GPU (corner step `gpu_corners`): 0.5% of the corners move by one pixel; NCLT and KITTI pass the check, MulRan
  across sessions loses 1.3% of the found answers and Oxford Spires gets 1 new wrong place. B does not pass the
  check; A is the reference. A costs 1.3-1.7 ms more per query than B and stays below BEVPlace++.
- **Why NCLT ran on the processor:** its extractor was `objects_topview` (processor objects) because the GPU objects
  had the link slope and the ground cell as constants. They are now values of `FrontendCuda`; NCLT objects on the GPU
  are bit-identical (24,160 of 24,160 objects in 500 scans) and the NCLT answers are unchanged.

### 10.2 Changes (each off by default; with all off every stored result is unchanged)

| change | file | effect |
|---|---|---|
| object sensor values `link_slope`, `ground_cell`, `min_range` in `FrontendCuda` | `landmarks/frontend_cuda.py` | NCLT objects on the GPU (same kernels, values instead of constants; defaults of `Objects`; not in the parameters of `objects_cuda`, so no cache key changes) |
| `radius_nms_pairs`, option `fast_nms` of `frontend_cuda` | `landmarks/topview_corners.py`, `topview_gpu.py` | radius suppression of the corners with one pair search instead of one ball search per point: same indices (300 random sets with many equal scores, unit test), 15 times faster on the host (1.2 to 0.08 ms for 300 peaks) |
| option `lmrule_only` of `ours_gpu` | `methods/ours_gpu.py` | with `lmrule`, the decision of the vote (decide_nfa and its shift counts: 3 uploads, 1 kernel, 1 wait) is skipped; the rule decides alone, as before. Same answers; the debug values chance_p, log10_nfa, count_far are not written |
| option `lm_counts` of `ours_gpu` | `gpu/lmrule_kernels.py`, `core/lmrules.py` | test 2: the counts within 0.3 m per pose are taken on the GPU; 45 numbers go to the host instead of 2 x 45 x n offsets |
| option `regroup_f32` of `ours_gpu` | `gpu/cuda/scale.cu` (`s2_regroup_pf`), `gpu/kernels_scale.py`, `gpu/backend_tri.py` | regroup: a float32 test first; the float64 test runs only for points that the float32 bound does not exclude (bound from the largest coordinates, about 3 x 10 units in the last place). Same members |
| option `fit_once` of `ours_gpu` | `gpu/cuda/scale.cu` (`s2_bins2`), `gpu/kernels_scale.py`, `gpu/backend_tri.py` | the keys of both vote grids from one fit per candidate (the kernel fitted every candidate twice). Same keys |
| `nclt_diag.py lmrun --kinds` | `scripts/lidar_benchmarks/nclt_diag.py` | own map only (the control map is KITTI 00, a test sequence) |
| scripts | `scripts/runtime/` | checks and the full-chain timing |

No change to the tuple hash, the vote, the decision rule or a threshold. Tests: `test_frontend_cuda.py` (sensor values,
suppression), `test_lmrules.py` (counts on the GPU, same decision), `test_gpu_scale.py` (regroup_f32 and fit_once give
the same groups, members, poses and matches; map offset by kilometres).

### 10.3 Same landmarks (500 development scans per data set)

Scans evenly spread over the development query sessions (NCLT 2012-05-26, 2012-08-20; KITTI 07, 09, 13, 15, 16, 18;
MulRan Riverside03, Riverside01; DigiForests C1 2023-03, 2023-10). Reference: the processor detectors
(`objects.Objects`, `topview_corners.TopviewCorners`) with U's values (NCLT: the scanner values; DigiForests: the
frozen "trunks" values, each scan levelled from its own ground). `fe_check.py`, `fe_check_forest.py`.

| data set | scans | objects processor / GPU | scans with equal object positions | corners | corner step on the host: scans equal | corner step on the GPU: corners, within 0.05 m |
|---|---|---|---|---|---|---|
| NCLT | 500 | 24,160 / 24,160 | 500 | 85,794 | 500 | 85,794, 99.51% |
| KITTI | 499 | 45,824 / 45,824 | 499 | 130,184 | 499 | 130,184, 99.64% |
| MulRan | 500 | 49,958 / 49,958 | 500 | 89,361 | 500 | 89,361, 99.49% |
| DigiForests (objects only) | 300 | 14,018 / 14,018 | 300 | - | - | - |

Why the GPU corners differ: the count is equal in every scan; 0.5% of the corners sit one pixel away (0.15 m, or
0.21 m on the diagonal; 41 of 41 differing corners in 60 NCLT scans). At these peaks two neighbouring pixels have
responses within 2e-6 of each other; the float32 sums of the blur, the Sobel products and the box sums run in another
order than in OpenCV, and the other pixel wins the 3 x 3 maximum. OpenCV gives the same corners with and without IPP
(40 of 40 NCLT scans), so the order is that of OpenCV's own SIMD code; it was not reproduced.

### 10.4 Same answers (development, engine U as stored)

Map and queries with the same front-end (maps rebuilt with it). Found = within 2 m and 5 deg, near = within 15 m,
wrong = beyond 15 m; theta / delta of `unified_frozen.json`. `nclt_check.py`, `chain.py answers`, `spires_check.sh`.

| set | queries | stored | (A) GPU objects, corner step on the host | (B) all on the GPU | B: answers changed, new wrong |
|---|---|---|---|---|---|
| NCLT 2012-05-26 -> 2012-01-15 (27.75 / 2) | 5,631 | 4,501 / 4 / 0 | 4,501 / 4 / 0 (0 changed) | 4,493 / 0 / 0 (found -0.18%) | 153, 0 |
| KITTI 13, stage-1 form (41.75 / 25) | 1,000 | 441 / 0 / 0 | the stored extractor | 441 / 0 / 0 | 0, 0 |
| MulRan Riverside01 -> 03 (43.125 / 40) | 5,301 | 1,352 / 804 / 0 | 1,352 / 804 / 0 (0 changed) | 1,335 / 807 / 0 (found -1.26%) | 331, 0 |
| Oxford Spires tuning, 1 s submaps, rule r3_C | 1,294 (+ 2 x 1,294 control) | 953 / 1 / 0, control 0 | 953 / 1 / 0, control 0 (variant C) | 958 / 1 / **1**, control 0 (variant Cg) | -, **1** |

- KITTI and MulRan stored U already used `frontend_cuda` with the corner step on the host, so (A) is their stored
  extractor; the MulRan run of (A) reproduces the stored run (check of the harness).
- The NCLT oracle top 1 (true place first in the vote) is 90.06% stored and 90.00% with (B).
- Controls of NCLT and MulRan were not run again: their control maps are KITTI 00 and DCC01, test data.
- DigiForests: the objects are bit-identical; the levelling of each scan (RANSAC ground plane,
  `digiforests.level_transform`, 98 ms per scan) stays on the processor (not ported). The forest rows use stored
  per-frame landmarks; no answer run. Wild-Places uses the trees of TreeLoc++ (no extractor of ours).

### 10.5 Full-chain time per query (development, exclusive GPU lock)

Interim (rounds _t1 and _t4 of `data/work/demos/runtime/runs/`; the final round _final replaces this table):
median / p90 ms over 400 queries, all on the GPU (B), all options on.

| set | ours single scan | ours with accumulation | BEVPlace++ | Scan Context |
|---|---|---|---|---|
| KITTI 13 | 6.06 / 6.44 | 10.08 / 10.72 | 16.64 / 17.12 | 5.84 / 6.04 |
| NCLT 2012-05-26 | 6.39 / 7.42 | 12.83 / 14.11 | 13.53 / 14.22 | 4.12 / 4.49 |
| MulRan Riverside03 | 5.70 / 6.51 | 10.75 / 12.55 | 12.99 / 13.37 | 3.82 / 3.94 |

## Commands

    # main checkout lock and data roots; worktree sources
    export SPIRES_ROOT=<main checkout>/data/datasets/oxford_spires WORK_ROOT=<main checkout>/data/work
    R="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/spires/runtime_cuda.py"
    scripts/tools/gpu_lock.sh exclusive $R profile --cloud sub --limit 200 --gpu --check --gicp 3   # also scan, kitti
    scripts/tools/gpu_lock.sh shared $R compare --cloud sub --limit 200                            # also scan, kitti
    scripts/tools/gpu_lock.sh shared $R extract --cloud sub                                         # also scan
    scripts/tools/gpu_lock.sh exclusive $R check --cloud sub --spec objects --groups 8
    scripts/tools/gpu_lock.sh exclusive $R check --cloud sub --spec objects+topview@r03 --groups 50  # also scan
    scripts/tools/gpu_lock.sh exclusive $R timing --cloud kitti --spec objects --groups 8
    scripts/tools/gpu_lock.sh exclusive $R timing --cloud sub --spec objects+topview@r03 --groups 50  # and the others
    scripts/tools/gpu_lock.sh exclusive $R engine --cloud sub --spec objects --groups 8 --limit 100
    # part 2
    L="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/runtime_lmrules.py"
    $L lookalike; $L ref
    scripts/tools/gpu_lock.sh shared $L run --rows r2_B,r3_C,r4_D,r5_B,r6_C,r7_D,r8_B,r9_C,r10_D
    scripts/tools/gpu_lock.sh shared $L run --rows r7_D,r6_C,r4_D --member-cap 65536
    scripts/tools/gpu_lock.sh shared $R chain --cloud sub --variant objects --groups 8 --limit 0 --reps 0 --tag _eq
    scripts/tools/gpu_lock.sh shared $R chain --cloud sub --variant C --groups 50 --lmrule r6_C --limit 0 --reps 0 --tag _eq
    scripts/tools/gpu_lock.sh exclusive $R chain --member-cap 65536 --cloud sub --variant D --groups 50 --lmrule r7_D \
        --limit 200 --reps 3                                        # and the other rows of 9.4
