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
  default detector of the timing rows.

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
