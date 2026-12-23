# Run time on an NVIDIA Jetson (Boreas, Boreas RT, Oxford Spires)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Request of the lead (2026-12-02): time the engine (lookup, vote, count verification, decision) and the front-end
(landmark detection, submap build) on a Jetson for the three LiDAR data sets. Copy only the maps and the query
landmarks, plus small scan samples for the front-end. Nothing was tuned; no setting of a method changed. Scripts:
[scripts/jetson/](../scripts/jetson/). Results: `data/work/demos/jetson/out/{jetson,ws}/`, tables
`summary.json` (`compare.py`) and `tables.py`.

## Summary

- **Same answers.** On every row (GPU and processor, all three data sets) the Jetson gives the workstation answers:
  0 queries with another accepted status, 0 with another candidate count, poses within 1.5e-11 m. The object
  landmarks of the front-end are equal (50 of 50 scans per data set, within 6e-8 m).
- **Engine on the Jetson graphics processor (GPU), median per query:** Glen Shields triples 39.5 ms, quads 68.0 ms;
  freeway triples 282 / 288 ms (same / opposite direction), quads 199 / 188 ms; Spires single view 17-22 ms,
  growing horizon 78-109 ms. That is 10-60 times the workstation (RTX 5090). The **lookup** takes 80-95% of it
  (random reads of the map; the Orin NX has about 1/18 of the memory bandwidth of the RTX 5090).
- **Engine on the Jetson processor (8 cores, plain C++):** at 8 threads it is as fast as the Jetson GPU or faster on
  the small maps (Spires 2.7-2.8 ms against 17-22 ms; Glen Shields triples 21.8 against 39.5 ms) and close on the
  freeway (triples 254-260 against 282-288 ms).
- **Front-end on the Jetson:** objects 452-524 ms per scan or submap (2.5-3 times the workstation); the Spires submap
  (GICP of the 1 s window) 286 ms, 30 ms per new scan pair. The selective scale space (`ss_tsdf@D030`, GPU) needs
  3,204 ms (90th percentile 5,931 ms) per submap on the Jetson against 101 ms on the workstation: the convolutions of the 400 x 400 x 133 voxel
  volume (peak 1.8 GB of GPU memory) take nearly all of it.
- **The whole chain per query on the Jetson** (front-end + engine, medians) is 0.5-0.8 s on Boreas and 0.8-3.6 s on
  Spires (table "Front-end + engine" below). The front-end dominates everywhere except on the freeway map.
- **Power:** the board takes 8.1-8.7 W idle (desktop on) and 9.6-14.9 W during the rows; energy per query of the GPU
  engine 0.16-3.8 J.

## 1. Set-up

**Jetson.** NVIDIA Jetson Orin NX 16 GB (Engineering Reference Developer Kit), 8 Arm Cortex-A78AE cores, 15 GB
memory shared by processor and GPU, Jetson Linux R36.4.7 (JetPack 6), CUDA 12.6, power mode MAXN (not changed).
Shared lab machine; everything inside `~/ellipse-recog-bench/` (7.8 GB at the end: work 4.2 GB, uv cache 3.6 GB,
venv, code, results).

**Software on the Jetson** (virtual environment made with a user-local uv 0.9.5, `setup_jetson.sh`): Python 3.10.12,
torch 2.8.0 (Jetson AI Lab index `jp6/cu126`), cupy-cuda12x 13.6.0, numpy 1.26.4, scipy 1.15.3, pandas 2.3.3,
small-gicp 1.0.1, cloth-simulation-filter 1.1.7, tomli 2.5.0, g++ 11.4 (CPU engine `-march=native`, no ISPC).
**Workstation:** AMD Ryzen 7 9800X3D (8 cores), NVIDIA RTX 5090, Python 3.11, torch 2.15.0+cu132, CuPy 14.2.0,
numpy 2.4.4; runs through `gpu_lock.sh` (exclusive for times) and `mem_run.sh 10`.

**Deviations and portability fixes** (none changes an answer or a landmark on the workstation):

1. **Python 3.10, not 3.11 or later.** The index of CUDA torch wheels for JetPack 6 has wheels for Python 3.10 only.
   The bench scripts give `tomllib` from `tomli` (`common.py`); the engine code runs unchanged. numpy stays below
   2 because the Jetson torch wheel is built against numpy 1.x.
2. **CPU engine without ISPC** (ISPC targets x86 only): the plain C++ path, on both machines.
3. **Eigen-decomposition of the scale space on the processor** (`landmarks/scale_space.py`, environment variable
   `ELLIPSE_EIGH_CPU=1`, off by default). The torch wheel calls `cusolverDnXsyevBatched`, which the cuSOLVER of
   JetPack 6 (11.6.4) lacks. A fix by the environment failed: the cuSOLVER wheel of PyPI (11.7.3, inside the venv)
   loads but fails at `cusolverDnCreate` on the Jetson GPU (removed again), and the Jetson torch has no MAGMA. With
   the option the 3 x 3 eigen-decompositions at the key points (about 2.7 ms per submap) run on the processor;
   every other stage of the scale space stays on the GPU. On the workstation the option gives the same landmarks in
   50 of 50 submaps (distance 0).
4. **No TF32 in the convolutions of the scale space on the Jetson** (`NVIDIA_TF32_OVERRIDE=0`, environment only).
   torch 2.8 on the Jetson lets cuDNN use TF32 for the 3D convolutions; the workstation does not (its landmarks are
   the same with and without TF32). With TF32 the Jetson found 3,767 scale space landmarks in the 50 submaps against
   2,976 on the workstation, none within 1 mm (first run of `fe_sp`, kept as `tf32_fe_sp*`, not reported). Without
   TF32 one test scan gives 18 landmarks on the Jetson GPU, the Jetson processor, the workstation GPU and the
   workstation processor. The positions still differ by mm to cm between devices (the sub-voxel refinement divides by
   small differences of responses); the table gives the count and distance check of all 50 submaps.

**Load.** At the start of the run the GPU load was 20% (desktop; quiet check passed, 15:50:59, load average 2.21 /
2.82 / 2.98). The other users' evaluation and browser were stopped by the lead at 15:50; a small container
(`teststand-standd-run`, about 4% of one core) ran until about 16:10, during the first two rows (gs_tri, gs_quad8).
VS Code and the desktop stayed open: the GPU load before every row was 20-46% (GR3D of tegrastats), so the GPU was
not idle. A first run at 15:20 under the other users' load (GPU 40-66%) was stopped and is kept as
`out/jetson_loaded_1520/` (not reported). The front-end row of Spires was repeated twice (items 3 and 4 above): the first run failed at the eigen-decomposition, the second ran with TF32; only the third is reported.
The link to the Jetson dropped at about 15:10 for a few minutes; no copy or timing run was cut.

**Protocol.** Each row: 20 s idle (board power and GPU load before), then three runs in one process; per run every map
is loaded (timed), the first 10 queries of each map run once untimed (warm-up), then every query is timed with the
GPU synchronised before and after the back-end and after the decision. Stage times are the back-end's own clocks
(CUDA events on the GPU, C++ timers on the processor). Reported: the run with the median total median. Front-end: 3
scans (Boreas) or 3 submaps (Spires) of warm-up, then 50, three runs, the median run. Power: tegrastats every 200 ms
(no sudo), `VDD_IN` (board input). Energy per query = mean board power during the row x median engine time.

## 2. What was copied

| What | Files | Size |
|---|---|---|
| Code (`src/ellipse_recog`, `configs/boreas`, `configs/spires`, `scripts/jetson`) | rsync | 10 MB |
| Glen Shields (Boreas) map: landmark map, engine caches (triples, 8-byte quads) and layout files, chance table | 6 | 409 MB |
| Freeway (Boreas RT) map: the same | 6 | 3,357 MB |
| Spires TLS virtual-scan maps (form B, 1 s submaps), 3 sites x 2 front-ends | 24 | 57 MB |
| Query landmarks (`export.py queries`) | 6 | 37 MB |
| Front-end samples (`export.py frontend`) | 3 | 296 MB |
| **Total** | 45 | **4.2 GB** (limit 20 GB) |

No raw point cloud of a query, no image, no TLS cloud, no ground truth (the split files were removed from the copy).
The engine caches hold arrays that the in-place lookup does not read (memory-mapped); no map is larger than the
Jetson memory (largest: freeway triples, 372 MB on the GPU). A wrong rsync call copied 108 other files of
`data/work` (bench logs and tables, 1.5 GB, no raw data); they were deleted at once (`prune_work.sh`).

**Front-end samples.** Glen Shields: 50 consecutive scans of the map drive from its first map keyframe (validation
region), 131 MB. Freeway: 50 scans of the map drive from its first map keyframe, 113 MB; **not consecutive** (the
drive is stored in part: the 50 scans span 37 s); Boreas rows use single scans, so no submap needs them in order.
Spires: 60 consecutive scans of `2024-03-18-christ-church-03` (tuning) from scan 1416, the last 50 as submap ends,
with the IMU rotation of each scan pair (initial guess of the GICP) and the IMU "up" of each scan, 52 MB. The scans are
de-skewed on the workstation (Boreas with the pose table, Spires with the gyro); the de-skew is not timed.

## 3. Query sets

- **Glen Shields** (Boreas, urban): the 523 queries of the validation region (`kernel_bench.py`); in the Boreas
  reports the validation region is the tuning set. The test set was not run.
- **Freeway** (Boreas RT): the 1,000 bench queries of `kernel_bench.py` (200 per set FA, FB, FC, FE, FN, evenly
  spaced), the timing set of docs/scale_kernels.md; the freeway has no development set. By direction
  (`fw-direction-perscan.csv`): 200 same, 600 opposite (the queries beyond 50 m take the direction of their drive),
  200 other drives (FN).
- **Spires:** the 1,294 tuning queries, 1 s submaps, TLS virtual-scan map (form B), triples `ours_gpu_tri_comb`;
  single view and the frozen growing horizon of section 16 (L_max 60 m, d 10 m, `query_views`). No validation query,
  no locked site.
- **Processor subsets** (fixed, every k-th query, so that a row takes at most about 25 minutes): freeway 1 thread every
  10th (100), freeway 8 threads every 5th (200), Glen Shields 1 thread every 5th (105); the others all queries.

Methods: triples `ours_gpu_tri_comb` (reference) and 8-byte quads `v3_quat_nb_q8` (quad reference); processor
`ours_cpu_tri_comb`, `ours_cpu_v3_8` (Boreas configs), and for Spires `ours_cpu` with the values of
`ours_gpu_tri_comb` (single view only: the processor engine has no `query_views`).

## 4-6. Tables (generated by `tables.py`)

Spires front-end: the run without TF32 (`ELLIPSE_EIGH_CPU=1 NVIDIA_TF32_OVERRIDE=0`, 18:20-18:33, GPU load before 28%). Scale space landmarks against the workstation: 2,976 against 2,976 in the 50 submaps; 4 submaps with another count; 61 landmarks (2.0%) more than 1 cm from every workstation landmark (largest 3.8 m: a key point found at another place). The first run with TF32 (kept as `tf32_fe_sp*`) is not reported.

**Front-end + engine per query on the Jetson** (medians; Spires: submap with the GICP of the whole 1 s window, accumulation and levelling, detector, engine; in a stream the window GICP is 30 ms instead of 286 ms):

| row | front-end ms | engine ms (GPU) | sum ms |
|---|---|---|---|
| Glen Shields triples | 472 | 40 | 512 |
| Glen Shields quads | 472 | 68 | 540 |
| freeway triples, same / opposite | 452 | 282 / 288 | 734 / 740 |
| freeway quads, same / opposite | 452 | 199 / 188 | 651 / 640 |
| Spires scale space, single view | 286 + 15 + 3,204 | 22 | 3,527 |
| Spires scale space, growing horizon | 286 + 15 + 3,204 | 109 | 3,614 |
| Spires objects, single view | 286 + 15 + 524 | 17 | 842 |
| Spires objects, growing horizon | 286 + 15 + 524 | 78 | 903 |

In the growing horizon every view is a submap of the same walk; its landmarks are computed once, so a new query costs one submap front-end and the engine call.

### gs: engine

| row | group | queries | differ (status / pose) | Jetson GPU med / p90 / p99 ms | Jetson stages lookup / vote / count+groups / decision ms | Jetson CPU 1 / 8 threads med ms (queries) | workstation GPU med / p90 ms (this script) | workstation CPU 1 / 8 threads med ms |
|---|---|---|---|---|---|---|---|---|
| gs_tri | all | 523 | 0 / 0 | 39.5 / 57.5 / 124.3 | 31.47 / 3.74 / 2.60 / 1.08 | 100.4 (105) / 21.8 (523) | 3.82 / 5.49 | 42.8 (523) / 7.2 (523) |
| gs_quad8 | all | 523 | 0 / 0 | 68.0 / 165.1 / 219.8 | 58.04 / 4.84 / 3.52 / 1.11 | 356.3 (105) / 53.3 (523) | 4.48 / 6.29 | 122.8 (523) / 17.8 (523) |

### gs: map and memory (Jetson; per map of the row)

| row | map | map on disk MB | load s (first run) | GPU map MB | GPU working peak MB | process peak RSS MB | idle / run board power W | GPU load before / during % | energy per query mJ |
|---|---|---|---|---|---|---|---|---|---|
| gs_tri | ours-681279b46ff1 | 256 | 1.82 | 68.8 | 5.4 | 644 | 8.4 / 10.8 | 23 / 88 | 426 |
| gs_quad8 | ours-681279b46ff1 | 160 | 2.42 | 47.1 | 32.0 | 660 | 8.3 / 11.0 | 24 / 92 | 748 |

### gs: front-end per scan (50 scans; median / p90 ms)

| stage | where | Jetson | workstation | landmarks differ (scans with another count / largest distance m) |
|---|---|---|---|---|
| objects | processor | 471.8 / 487.2 | 184.0 / 476.0 | 0 / 0.0e+00 (4522 against 4522 landmarks, 0 more than 1 cm from every workstation landmark) |

front-end gs: board power idle 8.1 W, run 9.9 W; GPU load before 23%, during 28%

### fw: engine

| row | group | queries | differ (status / pose) | Jetson GPU med / p90 / p99 ms | Jetson stages lookup / vote / count+groups / decision ms | Jetson CPU 1 / 8 threads med ms (queries) | workstation GPU med / p90 ms (this script) | workstation CPU 1 / 8 threads med ms |
|---|---|---|---|---|---|---|---|---|
| fw_tri | same | 200 | 0 / 0 | 282.3 / 641.6 / 1070.9 | 232.17 / 30.17 / 21.80 / 1.22 | 1440.3 (20) / 260.3 (40) | 11.38 / 17.07 | 417.8 (200) / 58.0 (200) |
| fw_tri | opposite | 600 | 0 / 0 | 287.6 / 596.6 / 1276.1 | 232.86 / 29.58 / 20.57 / 1.22 | 1340.6 (60) / 253.6 (120) | 10.74 / 16.77 | 395.3 (600) / 54.6 (600) |
| fw_tri | other drives | 200 | 0 / 0 | 196.3 / 418.6 / 784.8 | 167.13 / 15.43 / 10.81 / 1.20 | 1053.9 (20) / 166.2 (40) | 8.61 / 12.61 | 262.2 (200) / 38.1 (200) |
| fw_quad8 | same | 200 | 0 / 0 | 199.0 / 433.5 / 716.7 | 167.17 / 16.35 / 13.75 / 1.13 | 4990.7 (20) / 502.1 (40) | 4.66 / 6.79 | 506.3 (200) / 69.9 (200) |
| fw_quad8 | opposite | 600 | 0 / 0 | 187.9 / 396.3 / 808.8 | 157.12 / 14.08 / 12.19 / 1.14 | 3862.8 (60) / 553.2 (120) | 4.48 / 7.07 | 514.6 (600) / 72.8 (600) |
| fw_quad8 | other drives | 200 | 0 / 0 | 217.0 / 388.7 / 669.2 | 189.24 / 13.55 / 11.35 / 1.14 | 4794.8 (20) / 612.6 (40) | 4.71 / 7.17 | 541.6 (200) / 97.6 (200) |

### fw: map and memory (Jetson; per map of the row)

| row | map | map on disk MB | load s (first run) | GPU map MB | GPU working peak MB | process peak RSS MB | idle / run board power W | GPU load before / during % | energy per query mJ |
|---|---|---|---|---|---|---|---|---|---|
| fw_tri | ours-681279b46ff1 | 2103 | 4.50 | 372.2 | 159.8 | 805 | 8.4 / 14.6 | 24 / 97 | 3788 |
| fw_quad8 | ours-681279b46ff1 | 1322 | 5.15 | 159.1 | 31.6 | 854 | 8.4 / 14.9 | 23 / 97 | 2891 |

### fw: front-end per scan (50 scans; median / p90 ms)

| stage | where | Jetson | workstation | landmarks differ (scans with another count / largest distance m) |
|---|---|---|---|---|
| objects | processor | 452.2 / 638.8 | 154.2 / 229.7 | 0 / 0.0e+00 (11116 against 11116 landmarks, 0 more than 1 cm from every workstation landmark) |

front-end fw: board power idle 8.7 W, run 9.8 W; GPU load before 46%, during 28%

### sp: engine

| row | group | queries | differ (status / pose) | Jetson GPU med / p90 / p99 ms | Jetson stages lookup / vote / count+groups / decision ms | Jetson CPU 1 / 8 threads med ms (queries) | workstation GPU med / p90 ms (this script) | workstation CPU 1 / 8 threads med ms |
|---|---|---|---|---|---|---|---|---|
| sp_ss_single | all | 1294 | 0 / 0 | 21.9 / 43.3 / 63.9 | 16.17 / 2.03 / 2.41 / 0.92 | 10.3 (1294) / 2.7 (1294) | 1.30 / 1.42 | 4.4 (1294) / 1.0 (1294) |
| sp_ss_grow | all | 1294 | 0 / 0 | 109.1 / 255.6 / 327.3 | 102.46 / 2.62 / 2.45 / 1.32 | no CPU path | 3.28 / 3.87 | - |
| sp_obj_single | all | 1294 | 0 / 0 | 16.6 / 39.2 / 64.8 | 10.75 / 2.06 / 2.41 / 0.94 | 9.2 (1294) / 2.8 (1294) | 3.18 / 4.63 | 3.6 (1294) / 0.9 (1294) |
| sp_obj_grow | all | 1294 | 0 / 0 | 78.0 / 149.6 / 297.1 | 70.59 / 3.14 / 2.46 / 1.35 | no CPU path | 6.49 / 8.80 | - |

### sp: map and memory (Jetson; per map of the row)

| row | map | map on disk MB | load s (first run) | GPU map MB | GPU working peak MB | process peak RSS MB | idle / run board power W | GPU load before / during % | energy per query mJ |
|---|---|---|---|---|---|---|---|---|---|
| sp_ss_single | christ-church-ss_tsdf@D030-v5sub | 6 | 1.62 | 3.3 | 4.0 | 622 | 8.3 / 9.8 | 21 / 77 | 214 |
| sp_ss_single | keble-college-ss_tsdf@D030-v5sub | 6 | 0.04 | 1.2 | 4.0 | 625 | 8.3 / 9.8 | 21 / 77 | 214 |
| sp_ss_single | observatory-quarter-ss_tsdf@D030-v5sub | 6 | 0.11 | 1.4 | 4.0 | 625 | 8.3 / 9.8 | 21 / 77 | 214 |
| sp_ss_grow | christ-church-ss_tsdf@D030-v5sub | 6 | 1.47 | 3.3 | 28.1 | 641 | 8.2 / 9.6 | 23 / 92 | 1053 |
| sp_ss_grow | keble-college-ss_tsdf@D030-v5sub | 6 | 0.04 | 1.2 | 28.1 | 644 | 8.2 / 9.6 | 23 / 92 | 1053 |
| sp_ss_grow | observatory-quarter-ss_tsdf@D030-v5sub | 6 | 0.05 | 1.4 | 28.1 | 645 | 8.2 / 9.6 | 23 / 92 | 1053 |
| sp_obj_single | christ-church-objects-v5sub | 12 | 1.49 | 4.3 | 4.0 | 604 | 8.6 / 9.6 | 43 / 69 | 160 |
| sp_obj_single | keble-college-objects-v5sub | 12 | 0.11 | 3.0 | 4.0 | 608 | 8.6 / 9.6 | 43 / 69 | 160 |
| sp_obj_single | observatory-quarter-objects-v5sub | 12 | 0.05 | 2.6 | 4.0 | 610 | 8.6 / 9.6 | 43 / 69 | 160 |
| sp_obj_grow | christ-church-objects-v5sub | 12 | 1.53 | 4.3 | 28.0 | 623 | 8.2 / 9.7 | 24 / 89 | 760 |
| sp_obj_grow | keble-college-objects-v5sub | 12 | 0.11 | 3.0 | 28.1 | 627 | 8.2 / 9.7 | 24 / 89 | 760 |
| sp_obj_grow | observatory-quarter-objects-v5sub | 12 | 0.05 | 2.6 | 28.1 | 628 | 8.2 / 9.7 | 24 / 89 | 760 |

### sp: front-end per scan (50 scans; median / p90 ms)

| stage | where | Jetson | workstation | landmarks differ (scans with another count / largest distance m) |
|---|---|---|---|---|
| submap: GICP of the window | processor | 285.6 / 306.6 | 110.1 / 118.1 | - |
| submap: GICP of one new scan pair | processor | 29.9 / 31.3 | 12.1 / 12.6 | - |
| submap: accumulation and levelling | processor | 15.0 / 22.8 | 20.5 / 23.2 | - |
| objects (processor) | processor | 524.2 / 550.5 | 207.8 / 219.9 | 0 / 6.0e-08 (2018 against 2018 landmarks, 0 more than 1 cm from every workstation landmark) |
| scale space ss_tsdf@D030 (graphics processor) | graphics processor | 3203.9 / 5930.6 | 100.5 / 102.6 | 4 / 3.8e+00 (2976 against 2976 landmarks, 61 more than 1 cm from every workstation landmark) |

front-end sp: board power idle 8.1 W, run 14.1 W; GPU load before 24%, during 82%

### quiet check and loads

- gs_tri: load average before 2.21 2.82 2.98, row 83 s
- gs_quad8: load average before 1.54 2.43 2.82, row 129 s
- fw_tri: load average before 1.36 1.98 2.59, row 1002 s
- fw_quad8: load average before 0.17 0.50 1.20, row 716 s
- sp_ss_single: load average before 0.61 0.46 0.73, row 111 s
- sp_ss_grow: load average before 0.76 0.61 0.75, row 484 s
- sp_obj_single: load average before 0.68 0.69 0.74, row 92 s
- sp_obj_grow: load average before 1.17 0.86 0.79, row 364 s
- gs_tri_cpu_t1: load average before 0.61 0.82 0.81, row 42 s
- gs_tri_cpu_t8: load average before 1.30 0.97 0.86, row 43 s
- gs_quad8_cpu_t1: load average before 3.92 1.70 1.11, row 125 s
- gs_quad8_cpu_t8: load average before 1.83 1.66 1.18, row 91 s
- fw_tri_cpu_t1: load average before 6.02 3.14 1.76, row 543 s
- fw_tri_cpu_t8: load average before 1.82 1.99 1.75, row 217 s
- fw_quad8_cpu_t1: load average before 7.67 4.64 2.84, row 1581 s
- fw_quad8_cpu_t8: load average before 1.80 1.81 1.97, row 418 s
- sp_ss_single_cpu_t1: load average before 8.32 6.48 4.14, row 45 s
- sp_ss_single_cpu_t8: load average before 3.54 5.39 3.93, row 18 s
- sp_obj_single_cpu_t1: load average before 4.26 5.32 3.96, row 46 s
- sp_obj_single_cpu_t8: load average before 2.38 4.53 3.78, row 18 s
- fe_gs: load average before 3.37 4.46 3.78, row 77 s
- fe_fw: load average before 1.93 3.63 3.54, row 79 s
- fe_sp: load average before 0.93 1.17 1.22, row 777 s

## 7. Not done, limits

- The GPU of the Jetson was not idle: the desktop took 20-46% (GR3D) before every row.
- The first map load includes the run-time compile of the CUDA kernels (NVRTC): 59.6 s (triples) and 97.4 s (quads)
  with an empty kernel cache, measured once on the quiet machine; later loads read the cache (`cupy_cache/`) and
  take 1.5-5.2 s. The tables give the loads with the cache.
- CuPy wrote its kernel cache to `~/.cupy` (8.7 MB) during the set-up, before `CUPY_CACHE_DIR` pointed into the bench
  folder; it is outside the bench folder and left for the user to decide.
- Front-end: no de-skew time; the Spires submap is built as `spires_submap.chain` builds it (GICP of every pair of the
  1 s window for each submap); in a stream only the newest pair is new (30 ms on the Jetson).
- Workstation times of this script are higher than those of the reports (Glen Shields triples 3.8 against 1.8 ms):
  the script synchronises the GPU three times per query and includes the decision; both are given.

## Commands

    # workstation
    scripts/jetson/ws_run.sh shared export.py queries; scripts/jetson/ws_run.sh shared export.py frontend
    scripts/jetson/ws_all.sh                                  # reference runs (tag ws)
    WORK_ROOT=... python scripts/jetson/copy_list.py          # copy list; rsync --files-from to the Jetson
    # Jetson (detached)
    ssh jetson 'bash -s' < scripts/jetson/setup_jetson.sh
    ssh jetson 'cd ~/ellipse-recog-bench && (setsid nohup bash repo/scripts/jetson/jetson_all.sh > all.log 2>&1 &)'
    ssh jetson 'cd ~/ellipse-recog-bench && (ELLIPSE_EIGH_CPU=1 NVIDIA_TF32_OVERRIDE=0 setsid nohup bash \
        repo/scripts/jetson/jetson_all.sh fe_sp > all.log 2>&1 &)'
    # workstation, after rsync of out/jetson back
    scripts/jetson/ws_run.sh shared compare.py; WORK_ROOT=... python scripts/jetson/tables.py
