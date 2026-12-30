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

- **2026-12-09 (section 11):** full chain (scan in host memory to decision) of the final design with the GPU
  front-end and all speed options, on the test sets at 1,000 km: 10.0-10.5 ms with f32 descriptors (9.0-9.4 GB of GPU
  memory), 21.9-23.8 ms without stored descriptors (4.8-5.0 GB); answers equal to the stored runs.
- **2026-12-08 (section 10):** every data set's landmark extraction on the GPU (NCLT objects moved; the corner step
  on the GPU is not bit-identical and stays an option); full-chain times (scan to answer) of ours below BEVPlace++ on
  KITTI, NCLT and MulRan, single scan and with accumulation.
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
  moved by the pose (`x @ R.T + t` in NumPy's operation order), the nearest map landmark of the same type within the
  largest offset the rule reads (test 2: the count radius 0.3 m; llr, lookalike: 3 sigma; 1.5 m before 2026-12-30, the
  same results) in 3-D and in 2-D, and the map landmarks of the type within 3 m (ball and disc); then one block per pose for the
  one-to-one assignment (the closest query landmark keeps a map landmark; ties: the lower query index, as the offline
  stable sort). One wait per query. The map landmarks are kept once more in float64 with their type in cells of 1.5 m (half the density
  radius; a bucket size only)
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

- **Full chain, ours faster than BEVPlace++ on every development set**, single scan and with accumulation, at the
  median (table 10.5a). Single scan 6.6-7.5 ms with the reference front-end (A), 5.8-6.1 ms all on the GPU (B),
  against 12.9-16.5 ms for BEVPlace++ in the same lock window. With accumulation 10.3-13.6 ms (A) and 9.3-12.3 ms (B);
  NCLT with (A) is close (13.57 against 13.84 ms; 90% value 14.95 against 14.79 ms).
- **Two front-end variants.** (A) objects on the GPU, the corner step (blur, Harris, peaks, suppression) on the
  processor with OpenCV: the stored landmarks bit for bit on every data set, the stored answers unchanged. (B) all on
  the GPU (corner step `gpu_corners`): 0.5% of the corners move by one pixel; NCLT and KITTI pass the check, MulRan
  across sessions loses 1.3% of the found answers and Oxford Spires gets 1 new wrong place. B does not pass the
  check; A is the reference. A costs 0.8-1.4 ms more per query than B.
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
| option `views_one_wait` of `ours_gpu` | `gpu/backend_tri.py` (`_pool_views`) | accumulation: the triples of all views are formed, then their counts come to the host with one wait (was one wait per view). Same pools |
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

Workstation: RTX 5090, Ryzen 7 9800X3D. Sets (development): KITTI 13 in the stage-1 form (map: 2 m keyframes of frames
0-1416; queries over frames 1617-3280), NCLT 2012-05-26 against the 2012-01-15 map, MulRan Riverside03 against the
Riverside01 map; own maps only. 400 queries evenly spread per set; per query 1 warm-up run and 3 timed runs, the
median per query; the table gives the median / 90% value over the queries. All rows of table 10.5a except Scan Context
in one exclusive GPU lock (round `_final2`, 23:16-23:21): load average 2.0-4.1 of 16, GPU use 0-2% before each row;
the only other GPU processes were the user's desktop programs and one idle process (no foreign compute job). Scan
Context from round `_t1` (processor only; load average 2.1-3.1). Code: `chain.py`, `timing.sh`.

Ours: U (objects + top-view corners, triples, list of 50, test 2 at 0.3 m with the frozen pair) on the finer index
(sub-cells with 256 entries each, member room 65,536; docs/scale_lookup.md section 11), all options of 10.2 on
(fast_nms, lmrule_only, lm_counts, regroup_f32, fit_once, views_one_wait; with (A) also the existing option overlap).
The options give the same answers as the rows without them in 12 of 12 runs (400 of 400 queries each: pose, test-2
scores, pick and lead).

**What each number includes.**
- Ours, single scan: from the levelled float32 scan in host memory (as the data loader gives it; the loader is not
  counted) to the answer: upload of the scan, objects and top-view corners (front-end), the landmarks on the host,
  query triples, lookup, fits and vote, groups (members, pooled fit, regroup, group fit and matches), result copy,
  count check (test 2 on the GPU) and decision. Map load not counted.
- Ours with accumulation: the same plus the assembly of the earlier views (one per 10 m back to 60 m, moved into the
  query frame by the odometry). The landmarks of an earlier view are those the front-end gave when that scan was the
  newest; they are not extracted again. The odometry is an input (not counted; scan-to-scan GICP costs 18.7 ms on 3
  threads per scan, section 6, or comes from the robot).
- BEVPlace++ (released weights, first candidate checked, as the stored runs): top-view image of the scan (processor,
  NumPy) and FAST key points, network (GPU, with the wait), retrieval (dot products with all map descriptors, sort),
  check of the first candidate with its local features (2-point RANSAC, 1,000 hypotheses, GPU). Same input scan.
- Scan Context: descriptor, ring-key retrieval, alignment with the candidates (processor).
- EgoNN: not run (it needs its own environment); the stored whole-call medians of the test runs are 17.9-24.6 ms
  (docs/unified_method.md).

**Table 10.5a. Full chain, ms per query, median / 90% value.** (A) = GPU objects, OpenCV corner step on the host
(the stored landmarks; the reference). (B) = everything on the GPU (corner step `gpu_corners`; does not pass the check
of 10.4).

| set | ours single scan (A) | ours single scan (B) | ours with accumulation (A) | ours with accumulation (B) | BEVPlace++ | Scan Context |
|---|---|---|---|---|---|---|
| KITTI 13 | **6.57** / 7.15 | **5.79** / 6.16 | **10.31** / 11.38 | **9.32** / 9.85 | 16.51 / 16.99 | 5.84 / 6.04 |
| NCLT 2012-05-26 | **7.45** / 8.19 | **6.09** / 6.88 | **13.57** / 14.95 | **12.29** / 13.42 | 13.84 / 14.79 | 4.12 / 4.49 |
| MulRan Riverside03 | **6.65** / 7.39 | **5.77** / 6.61 | **11.75** / 13.29 | **10.82** / 12.62 | 12.94 / 13.29 | 3.82 / 3.94 |

Ours single scan is 1.9-2.5 times faster than BEVPlace++ with (A), 2.2-2.9 times with (B). With accumulation ours is
below BEVPlace++ on every set at the median; on NCLT with (A) the margin is small (13.57 against 13.84 ms) and the 90%
value is above it (14.95 against 14.79 ms). Scan Context is faster than ours on every set (and finds the least,
docs/unified_method.md).

**Table 10.5b. Stages of ours, median ms** (each stage its own median, so the stages do not add up to the total
exactly). Extraction = front-end wall time; the engine stages are CUDA-event intervals (GPU time line with the gaps
between kernels); host = engine time after the last event (result unpacking); count check = test-2 kernel and rule.

| set, row | extraction | triples | lookup | fits and vote | groups (members, pooled fit, regroup, group fit) | result copy | host | count check and decision | total |
|---|---|---|---|---|---|---|---|---|---|
| KITTI, single (A) | 2.98 | 0.14 | 0.48 | 0.76 | 1.28 | 0.05 | 0.13 | 0.60 | 6.57 |
| KITTI, single (B) | 2.16 | 0.14 | 0.48 | 0.77 | 1.27 | 0.05 | 0.12 | 0.60 | 5.79 |
| KITTI, accumulation (B) | 2.16 | 0.48 | 1.70 | 0.95 | 2.00 | 0.10 | 0.15 | 1.27 | 9.32 |
| NCLT, single (A) | 2.85 | 0.15 | 0.69 | 1.13 | 1.61 | 0.04 | 0.12 | 0.67 | 7.45 |
| NCLT, single (B) | 1.48 | 0.14 | 0.68 | 1.13 | 1.62 | 0.04 | 0.12 | 0.67 | 6.09 |
| NCLT, accumulation (B) | 1.48 | 0.48 | 2.29 | 2.79 | 3.72 | 0.07 | 0.14 | 0.91 | 12.29 |
| MulRan, single (A) | 2.52 | 0.15 | 0.62 | 0.96 | 1.42 | 0.05 | 0.13 | 0.60 | 6.65 |
| MulRan, single (B) | 1.68 | 0.14 | 0.61 | 0.94 | 1.43 | 0.05 | 0.12 | 0.59 | 5.77 |
| MulRan, accumulation (B) | 1.70 | 0.49 | 2.01 | 1.79 | 2.92 | 0.10 | 0.15 | 1.32 | 10.82 |

BEVPlace++ stages (median ms; image, network, retrieval, check): KITTI 5.75 / 10.09 / 0.08 / 0.50; NCLT 2.68 / 10.38 /
0.20 / 0.53; MulRan 2.16 / 10.14 / 0.15 / 0.50. Its network alone (10.1-10.4 ms) takes longer than our whole
single-scan chain.

**Effect of the options** (same answers; median total in ms, (B); rounds `_t1`, `_t1`, `_t3`, `_t4`, `_final2`; the
rounds ran at different times, so differences below about 0.3 ms are not meaningful):

| set, row | no option | + fast_nms, lmrule_only, lm_counts | + regroup_f32 | + fit_once | + views_one_wait, overlap |
|---|---|---|---|---|---|
| NCLT, single | 7.88 | 7.57 | 6.34 | 6.39 | 6.09 |
| NCLT, accumulation | 19.30 | 18.65 | 14.35 | 12.83 | 12.29 |
| MulRan, accumulation | 15.10 | 13.95 | 11.35 | 10.75 | 10.82 |
| KITTI, accumulation | 11.28 | 10.17 | 9.49 | 10.08 | 9.32 |

The largest stage of NCLT with accumulation was the regroup (6.7 ms in round `_t2`): every candidate tests up to 50
group poses in float64, and float64 is slow on this GPU. `regroup_f32` tests in float32 first (regroup 1.6-1.7 ms).
The fits of the vote ran twice per candidate (once per bin grid); `fit_once` fits once. A larger member room (option
`mcap4` of the script, 262,144) removes the repeated back-end runs of 32 of 400 NCLT queries but makes every query
slower (larger tables to clear and to scan): not used. `overlap` runs the OpenCV corner step of (A) in a host thread
while the objects run on the GPU (NCLT single (A): 8.22 ms in round `_final`, 7.45 ms in `_final2`).

**Copies between processor and GPU** (KITTI single scan, torch profiler with CUDA activity, 30 queries; `chain.py
copies`). Per query without the options: 10 uploads, 18 downloads, 2 device copies, 69 fills, 209 kernel launches,
21 stream waits; with fast_nms, lmrule_only and lm_counts: 7 uploads, 16 downloads, 17 waits. The copies move little
data (0.06 ms upload and 0.02 ms download of device time per query); their cost is the wait at each download. The
downloads left: the counts that size the next stage (voxels, clusters, corners, candidates, bins: 1 to 2 per stage),
the object statistics and the corner peaks (the host computes the object features and the radius suppression), the
result of the groups (one copy) and the 45 test-2 counts. The landmarks go up again once for the engine (n x 3 values)
and once for the count check.

**Answers of the timing runs** (400 queries, frozen pairs, found / near / wrong): the finer index is not the engine
of the stored runs, so these differ from 10.4. Single scan (B) / (A): KITTI 179 / 0 / 0 and 178 / 0 / 0; NCLT
312 / 0 / 0 and 316 / 0 / 0; MulRan 92 / 67 / 0 and 94 / 60 / 0. Accumulation: KITTI 199 / 0 / **1** (both
front-ends), NCLT 365 / 7 / 0 and 365 / 6 / 0, MulRan 125 / 86 / 0 and 127 / 82 / 0. The one wrong place on KITTI
with accumulation comes with the finer index and the frozen pair of U with accumulation (2.0 / 40); not analysed.

### 10.6 Not done

- The corner step on the GPU is not bit-identical to OpenCV (10.3); variant (B) fails the check on MulRan (found
  -1.3%) and on Oxford Spires (1 new wrong place). Reproducing the operation order of OpenCV's own SIMD filters (blur,
  Sobel, box sums; IPP does not change these corners) on the GPU would make (B) exact; not attempted.
- The radius suppression of the corners and the object features stay on the host (a few hundred values per scan,
  0.1-0.2 ms).
- DigiForests: the levelling of each scan (RANSAC ground plane, 98 ms on the processor) is not ported; the objects
  are.
- Oxford Spires was not timed again (its chain was below BEVPlace++ in section 9.4: 6-15 ms against 15.3-24.5 ms).
- EgoNN was not timed in this chain (own environment).
- The repeated back-end runs of NCLT with accumulation (32 of 400 queries exceed the member room of 65,536) remain;
  a repeat that redoes only the member stages would remove most of their cost.
- With (A) and accumulation, NCLT is only 2% below BEVPlace++ at the median and 1% above it at the 90% value.

## 11. Full chain of the final design at map size (branch `integrate`, 2026-12-09)

Branch `integrate` (from `devel` at 912a4bf): the commits of `work/baselines`, `work/scale`, `work/selectivity`,
`work/runtime` and `work/selector` in one linear history (cherry-picks, no merge commit). All new behaviour is behind
options that are off by default.

### 11.1 Same results after the join

Every check compares every row of a new run (new folder `data/work/demos/integrate/`) with the stored run: answer
pose, test-2 scores, pick, lead, top groups and, for the size bench, all counts.

| check | queries | equal |
|---|---|---|
| test suite (`pytest`) | 545 passed, 8 skipped | - |
| size bench k13, own map: finer index (256 per sub-cell), quota table f32, quota table without descriptors | 3 x 1,000 | 3 x 1,000 |
| size bench n0526, own map: the same three forms | 3 x 1,000 | 3 x 1,000 |
| speed options of section 10 on against off, (A), finer index: KITTI, NCLT, MulRan, single scan and accumulation | 6 x 400 | 6 x 400 (and equal to the stored rows `_final2`) |
| NCLT front-end (A), engine U, against the stored development run `ours_gpuh_U_dev` | 5,631 | 5,631 |
| NCLT landmarks, (A) against the processor detectors (`fe_check.py`) | 500 scans | 500 (24,160 objects, 85,794 corners) |
| option `order=stabmin` of `work/selectivity`, k13 own map (ordered layout built again in the new folder) | 1,000 | 1,000 |
| option `query_select` of `work/selector` (`sel=rare`, `sel=mlp_gr@0.5`), k13 own map | 2 x 1,000 | 2 x 1,000 |

### 11.2 Full chain at map size (test query sets, timing run)

Design: U of the set (NCLT: the scanner values); front-end (A) (`frontend_cuda` with the object sensor values, the
OpenCV corner step on the host) with `fast_nms` and `overlap`; finer index (edge 0.8 m, 32 sub-cells per cell), quota
table of 256 entries per sub-cell, member room 65,536; options `lmrule_only`, `lm_counts`, `regroup_f32`, `fit_once`,
`views_one_wait`; count check (test 2) and rule A (own-map tail model, level 1e-3 on count and lead). Two table forms:
"none" = no stored descriptors, "f32" = float32 descriptors stored on the GPU. Maps: the stored own maps and the
1,000 km joint maps of docs/scale_lookup.md section 13.3 (not built again).

**What the time includes.** From the levelled float32 scan in host memory to the decision: upload of the scan,
landmark extraction (objects on the GPU, corner step on the host), query triples, lookup, fits and vote, groups,
result copy, count check (test 2 on the GPU) and the rule-A decision. Not included: reading the scan from disk, the
map load. Per query 1 warm-up run and 3 timed runs, the median per query; the table gives median / 90% value over 400
queries (the queries of the stored timed runs). Front-end = wall time of the extraction; engine = total minus
front-end. One exclusive GPU lock request per set and step (2026-12-09, 05:00-05:38); before each run the only other
GPU processes were two idle desktop programs (0.4 and 0.2 GB), GPU use 0-1%, load average 1.6-2.6 of 16.
GPU GB = GPU memory allocated by the map load (table, map objects, object grid, engine and front-end buffers).

| set | step (km) | table form | front-end ms | engine ms | total ms | GPU GB |
|---|---|---|---|---|---|---|
| kitti00 | own (2.3) | none | 3.0 / 3.6 | 5.8 / 7.2 | **8.9** / 10.0 | 0.03 |
| kitti00 | own (2.3) | f32 | 2.9 / 3.5 | 4.0 / 4.6 | **7.0** / 7.6 | 0.06 |
| kitti00 | 1,000 (1,002) | none | 3.1 / 3.8 | 20.7 / 21.7 | **23.8** / 24.9 | 4.92 |
| kitti00 | 1,000 (1,002) | f32 | 3.0 / 3.6 | 7.5 / 7.9 | **10.5** / 11.2 | 9.26 |
| dcc02 | own (4.9) | none | 2.9 / 3.2 | 5.9 / 7.4 | **8.8** / 10.4 | 0.08 |
| dcc02 | own (4.9) | f32 | 2.8 / 3.1 | 4.3 / 4.9 | **7.1** / 7.9 | 0.16 |
| dcc02 | 1,000 (1,005) | none | 2.9 / 3.3 | 18.9 / 20.6 | **21.9** / 23.6 | 4.80 |
| dcc02 | 1,000 (1,005) | f32 | 2.9 / 3.2 | 7.1 / 7.6 | **10.0** / 10.5 | 9.03 |
| nclt0204 | own (7.6) | none | 2.7 / 3.2 | 7.7 / 10.3 | **10.5** / 12.6 | 0.08 |
| nclt0204 | own (7.6) | f32 | 2.6 / 3.1 | 4.9 / 6.1 | **7.6** / 8.4 | 0.15 |
| nclt0204 | 1,000 (1,008) | none | 2.8 / 3.4 | 20.7 / 22.1 | **23.5** / 25.0 | 4.97 |
| nclt0204 | 1,000 (1,008) | f32 | 2.7 / 3.2 | 7.5 / 8.0 | **10.1** / 10.9 | 9.38 |

Step 316 km: not run; the joint maps `ours_u_t_<set>_j316` and their quota tables are no longer on disk (only the
1,000 km maps are), and no map was built again.

Same answers: in all 12 runs the live landmarks equal the stored landmark cache of each query (400 of 400; positions
and types) and every answer, score, pick, lead and top group equals the stored run of docs/scale_lookup.md section 13
(`member=65536+ccap=256_fin`, 400 of 400). Rule A on these 400 queries, found / near / wrong / distractor, equal to the
stored rows: kitti00 own 224 / 0 / 0 / 0, 1,000 km 211 / 0 / 0 / 0; dcc02 own 85 / 262 / 0 / 0, 1,000 km
78 / 216 / 0 / 0; nclt0204 own 358 / 0 / 0 / 0, 1,000 km 295 / 0 / 0 / 0.

Against the earlier chain times of docs/scale_lookup.md section 13 (stored processor front-end for NCLT, no speed
options): NCLT at 1,000 km falls from 56.9 to 23.5 ms (none) and from 42.8 to 10.1 ms (f32), because the front-end
falls from 32 ms to 2.8 ms; KITTI and MulRan fall by 4.7 to 5.4 ms (from 28.5 / 27.3 to 23.8 / 21.9 ms, none), from
the front-end (3.9 to 3.0 ms) and the engine options (23.5-24.6 to 18.9-20.7 ms). With f32 descriptors the full chain
is 10.0-10.5 ms at 1,000 km on all three sets, at 9.0-9.4 GB of GPU memory (peak 9.43 GB); without stored descriptors
21.9-23.8 ms at 4.8-5.0 GB.

Code: `scripts/runtime/scale_chain.py` (one set, step and form), `scripts/runtime/scale_chain.sh` (exclusive lock per
set and step). Outputs: `data/work/demos/runtime/scale_chain/<set>/<step>/<form>_integ.jsonl` (main checkout).

## 12. Accumulation with the 8-bit table form (user request of 2026-12-11)

Branch `next/acc8` (from `devel` at 2b31575). User: "you can retime accumulation with the 8 bit table, too".
Development data only (KITTI 13, NCLT 2012-05-26, MulRan Riverside03 and Sejong02). Nothing in `src/` changed.

**Design and protocol.** The final design of section 11 (front-end (A) with `fast_nms` and `overlap`; finer index,
quota table of 256 per sub-cell, member room 65,536; `lmrule_only`, `lm_counts`, `regroup_f32`, `fit_once`,
`views_one_wait`; count check and rule A) with the table form x8 or f32; (B) = corner step on the GPU (timed only, as
in section 10). Accumulation as in section 10.5: one earlier view per 10 m back to 60 m, moved by the stored odometry;
the earlier views' landmarks are those the same front-end gave for them (exported, not extracted again in the clock).
Rule A: the map-only statistics of accumulated map views (`map_null/bg_final_accrw`, window exclusion) for the
accumulation rows and of single views for the single-scan rows; no such statistics exist for the stage-1 map of
KITTI 13 with accumulation, so these rows end with the count check (rule A costs 0.02-0.03 ms elsewhere). Time as
table 10.5a: from the levelled float32 scan in host memory to the decision; per query 1 warm-up and 3 timed runs, the
median per query; median / 90% value over 400 queries. Harness: `scripts/jetson/chain_bench.py` (the full-chain bench
of docs/jetson_chain.md) on the exported inputs (`chain_export.py`), 4 processor threads (as 10.5a). Each window of
rows in one `gpu_lock.sh exclusive` hold of at most 3 minutes (2026-12-11 14:40-15:55); x8 and f32 of the same set
in the same window. Before every row `vmstat 1 5` (idle share of the processor 80-92% in every row; the desktop and
VS Code took 1-1.5 cores); the GPU held only one idle desktop process (0.4 GB). The first KITTI window (14:40) was
disturbed: at 14:42 another agent started 9 processor workers (outside the GPU lock) and the processor idle share fell
to 25-35% before the BEVPlace++ row; the whole KITTI window was run again at 15:52 (idle 81-92% before and 81-84%
during the rows; the disturbed rows are kept in `acc8/disturbed_1442/`, not reported).

**Same answers.** Every row against the stored answers of the same queries (pose, test-2 scores, pick, lead, top pose;
map-size rows also the number of views): 27 of 27 rows give 400 of 400 equal answers. References: table 10.5a rows
(`runtime/runs/<set>/*_final2`, finer index with the read cap of 256: the same entries as the quota table), BEVPlace++
`bev_final2` (pose within 1e-6), Sejong `mulran_xs/runs/ours_ufa/Sejong02_own.jsonl` and its timing run
`Sejong02_own_time.jsonl` (both 400 of 400), single scan `ours_uf/Sejong02_own.jsonl`, map size
`selectivity/robust/acc_<step>.jsonl` (`accum_run.py`, form without stored descriptors). The live landmarks of (A)
equal the stored landmark cache in 400 of 400 queries of every set.

**Table 12.1. Own maps, ms per query, median / 90% value** (same window per set; stored = table 10.5a, f32 with the
read cap, measured 2026-12-08).

| set | ours accumulation (A) x8 | (A) f32 | (B) x8 | (B) f32 | ours single scan (A) x8 | BEVPlace++ |
|---|---|---|---|---|---|---|
| KITTI 13 | **11.3** / 12.3 | 10.0 / 10.9 | 10.2 / 11.0 | 9.0 / 9.6 | 6.8 / 7.4 | 16.7 / 17.4 |
| NCLT 2012-05-26 | **15.9** / 17.8 | 13.7 / 15.1 | 14.7 / 16.1 | 12.4 / 13.5 | 8.1 / 9.0 | 13.6 / 14.3 |
| MulRan Riverside03 | **14.6** / 17.0 | 11.9 / 13.6 | 12.7 / 15.0 | 11.0 / 12.8 | 7.2 / 8.0 | 13.2 / 13.7 |
| stored 10.5a (f32), KITTI / NCLT / MulRan | 10.3 / 13.6 / 11.8 (A) | | 9.3 / 12.3 / 10.8 (B) | | 6.6 / 7.5 / 6.6 | 16.5 / 13.8 / 12.9 |

- x8 costs 1.3 (KITTI), 2.2 (NCLT) and 2.7 ms (MulRan) more than f32 with accumulation, against 0.1-0.3 ms with a
  single scan (section 14.6 of docs/scale_lookup.md). The whole difference is the lookup stage (table 12.2: 2.9-4.4
  ms against 1.7-2.3 ms). The accumulated query has several times the landmarks of a single scan (Sejong: median 990
  against 218, docs/scale_robust.md 2c), so the lookup runs on several times the probes, and with x8 each probe pays
  the costs of section 14.6 of docs/scale_lookup.md (the corner of the sub-cell, about four times as many exact tests).
  Probe counts were not recorded in these rows.
- Against BEVPlace++ in the same window: accumulation (A) x8 is faster on KITTI (11.3 against 16.7 ms) and slower on
  NCLT (15.9 against 13.6) and MulRan (14.6 against 13.2); with f32 it is faster on KITTI and MulRan (11.9 against
  13.2) and equal on NCLT (13.7 against 13.6). (B) x8 is faster than BEVPlace++ on KITTI and MulRan, slower on NCLT.
  The single scan with x8 is 1.7-2.5 times faster than BEVPlace++ on every set.
- The f32 rows reproduce the stored values of 10.5a within 0.3 ms.

**Table 12.2. Stages, median ms** (each stage its own median; extraction = front-end wall time; assembly = earlier
views moved into the query frame; the engine stages are CUDA-event intervals).

| row | extraction | assembly | triples | lookup | fits and vote | groups | result copy | host | count check | total |
|---|---|---|---|---|---|---|---|---|---|---|
| KITTI, accumulation (A) x8 | 2.80 | 0.17 | 0.50 | **2.93** | 0.96 | 2.02 | 0.10 | 0.16 | 1.27 | 11.31 |
| KITTI, accumulation (A) f32 | 2.80 | 0.17 | 0.49 | 1.71 | 0.95 | 2.01 | 0.10 | 0.16 | 1.27 | 10.04 |
| NCLT, accumulation (A) x8 | 3.01 | 0.19 | 0.51 | **4.39** | 2.81 | 3.73 | 0.07 | 0.16 | 0.94 | 15.90 |
| NCLT, accumulation (A) f32 | 2.94 | 0.18 | 0.50 | 2.25 | 2.83 | 3.77 | 0.07 | 0.15 | 0.93 | 13.71 |
| MulRan, accumulation (A) x8 | 2.85 | 0.21 | 0.56 | **3.77** | 1.84 | 2.92 | 0.11 | 0.19 | 1.41 | 14.60 |
| MulRan, accumulation (A) f32 | 2.62 | 0.17 | 0.50 | 2.01 | 1.78 | 2.92 | 0.10 | 0.16 | 1.34 | 11.95 |
| Sejong, accumulation (A) x8 | 2.79 | 0.16 | 0.50 | **4.14** | 2.30 | 3.39 | 0.09 | 0.15 | 1.02 | 14.95 |
| Sejong, accumulation (A) f32 | 2.78 | 0.16 | 0.49 | 2.11 | 2.28 | 3.38 | 0.09 | 0.15 | 1.00 | 12.78 |
| n0526 1,000 km, accumulation x8 | 2.95 | 0.18 | 0.50 | **5.67** | 3.52 | 4.19 | 0.08 | 0.15 | 1.06 | 18.71 |
| n0526 1,000 km, accumulation f32 | 2.95 | 0.18 | 0.50 | 3.40 | 3.54 | 4.15 | 0.08 | 0.15 | 1.06 | 16.36 |

(B) rows: extraction 1.5-1.9 ms, the other stages as (A). NCLT with accumulation: 28 (A) and 32 (B) of 400 queries
exceed the member room and repeat the back-end (as 10.6).

**Table 12.3. MulRan Sejong** (map Sejong01, the 400 queries of Sejong02 of the stored timing run, docs/baseline_scale.md
section 5; one exclusive window).

| row | ms median / 90% | engine (total - front-end) | equal answers | map GPU GB (+ CuPy) |
|---|---|---|---|---|
| accumulation (A) x8 | **15.0** / 17.1 | 12.2 | 400 of 400 | 0.57 (+0.12) |
| accumulation (A) f32 | 12.8 / 14.5 | 10.0 | 400 of 400 | 0.71 (+0.12) |
| single scan (A) x8 | 7.4 / 8.3 | 4.7 | 400 of 400 | 0.57 (+0.12) |
| stored: accumulation, whole call of `xs.py` (2026-12-09) | 29.4 / 36.4 | back-end 16.9 | - | - |

The largest stage with x8 is the lookup (4.1 ms), then the groups (3.4 ms), the front-end (2.8 ms) and the fits and
vote (2.3 ms). The stored 29.4 ms was the whole call of the study runner: besides the back-end (16.9 ms; regroup in
float64 6.1 ms, no speed options) it read the scans and landmark caches of the six earlier views from disk inside the
clock (`lc.Accum.query`), and it used the cached landmarks of the query (no front-end). The stored note "16.9 ms for
lookup, vote and decision" is that back-end; the same stages take 12.2 ms now with x8 (10.0 ms with f32).

**Table 12.4. NCLT 2012-05-26 with accumulation at map size** (maps of `scripts/selectivity/accum_run.py`; own map,
100 km, 1,000 km = the joint map of nclt0204; the 400 timing queries = every 2.5th of its 1,000).

| step | x8: ms median / 90% | f32: ms median / 90% | map GPU GB x8 / f32 (CuPy beside) | map load s x8 / f32 | equal answers x8 / f32 | stored (accum_run, form none, whole call, shared lock) |
|---|---|---|---|---|---|---|
| own (7.5 km) | **16.1** / 17.6 | 13.9 / 15.5 | 0.10 / 0.15 (0.02) | 0.3 / 0.2 | 400 / 400 of 400 | 69.6 / 92.0 |
| 100 km | **18.0** / 18.9 | 15.9 / 16.8 | 1.14 / 1.83 (0.12) | 3.0 / 3.2 | 400 / 400 of 400 | 60.7 / 79.8 |
| 1,000 km | **18.7** / 19.9 | 16.4 / 17.7 | 6.07 / 9.38 (1.24) | 43.6 / 41.8 | 400 / 400 of 400 | 98.0 / 156.1 |

- Accumulation with x8 at 1,000 km: 18.7 ms full chain, 6.1 GB for the map. From the own map to 1,000 km the time
  grows by 2.6 ms (x8) and 2.5 ms (f32), all of it in the lookup (4.4 to 5.7 ms) and the groups.
- f32 at 1,000 km ran, but the process holds 10.6 GB of GPU memory after the load: 9.38 GB of map (torch; load peak
  10.23 GB) and 1.24 GB of CuPy arrays (present in every 1,000 km row, x8 too: 7.3 GB in all). So f32 at 1,000 km does
  not stay within 10 GB; x8 does.
- The stored times of `accum_run.py` (60-98 ms) are not comparable: whole call with disk reads of the earlier views,
  no speed options, the form without stored descriptors, shared lock beside other jobs.

Code: `scripts/jetson/chain_export.py` (sets `b4_sejong`, `b5_n0526a`, rule-A samples `--add-rule`),
`chain_bench.py` (rule A of accumulated views), `acc8_ws.sh` (windows, idle checks), `chain_compare.py --acc8`.
Outputs: `data/work/demos/jetson/chain/acc8/` (per row `.jsonl`, `.meta.json`, `.check.txt` (vmstat before),
`.vmstat.txt` (during, repeated KITTI window only)), `chain/acc8_summary.json`, `chain/tables_acc8.md`.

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
    # section 10 (scripts/runtime/run.sh sets WORK_ROOT to the main checkout's data and takes the GPU lock)
    scripts/runtime/run.sh shared fe_check_nclt scripts/runtime/fe_check.py --data nclt     # also kitti, mulran
    scripts/runtime/run.sh shared fe_check_forest scripts/runtime/fe_check_forest.py
    scripts/runtime/nclt_dev.sh; python scripts/runtime/nclt_check.py                     # NCLT, corner step on the GPU
    C=scripts/runtime/chain.py
    scripts/runtime/run.sh shared b scripts/runtime/chain.py build --set nclt --fe gpuh     # maps: kitti, mulran; gpu
    scripts/runtime/run.sh shared d scripts/runtime/chain.py ours --set mulran --fe gpuh --engine U --tag _dev
    python $C answers; python $C same --set nclt --runs <run A>,<run B>
    scripts/runtime/spires_check.sh                                                         # variants C and Cg
    OPTS=fast_nms,lmrule_only,lm_counts,regroup_f32,fit_once,overlap,views_one_wait \
        scripts/runtime/timing.sh _final2 "nclt mulran kitti" "ours+:gpuh ours_acc+:gpuh ours+ ours_acc+ bev"
    scripts/runtime/timing.sh _t1 "kitti nclt mulran" sc
    scripts/runtime/run.sh shared c scripts/runtime/chain.py copies --set kitti --n 30 [--opts ...]
    # section 11 (exclusive lock per set and step; both table forms)
    scripts/runtime/scale_chain.sh "t_kitti00 t_dcc02 t_nclt0204" "own j1000" _integ
    # section 12 (worktree of next/acc8; data of the main checkout)
    scripts/jetson/chain_ws.sh export chain_export.py --sets b1_nclt,b1_mulran --add-rule
    scripts/jetson/chain_ws.sh export chain_export.py --sets b4_sejong,b5_n0526a
    scripts/jetson/acc8_ws.sh --pre sejong n0526a nclt                  # shared lock, 20 queries: tables, kernels, check
    scripts/jetson/acc8_ws.sh kitti nclt mulran sejong n0526a n0526b    # exclusive windows, 400 queries
    WORK_ROOT=<main checkout>/data/work uv run python scripts/jetson/chain_compare.py --acc8
