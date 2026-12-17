# LaMAria: placing a walk with Aria glasses in a city map by a vote over time

State of 2026-12-17. This document describes the working system end to end. The studies behind each part are in
[lamaria_colcfg.md](lamaria_colcfg.md) (odometry configuration), [lamaria_votetime.md](lamaria_votetime.md) (the
vote) and [lamaria_gnssokvis.md](lamaria_gnssokvis.md) (GNSS and vote positions in OKVIS2-X).

## Summary

A person walks through the old town of Zurich with Aria glasses. The system places the walk in a map made of
public data (cadastral building footprints, airborne LiDAR) and gives a metric position in the map frame every
second, without the truth:

1. **Odometry**: OKVIS2-X with configuration C1 gives the walk in its own frame.
2. **Query**: facade lines (from the OKVIS landmarks) and wall cells (from dense depth of the grey cameras) per
   piece of 25 m of walk.
3. **Vote over time**: one vote space over the correction of the odometry frame (heading and position). GNSS fixes,
   facade lines, free space and wall cells add votes as the walk goes on. The peak is the answer.
4. **Back into OKVIS2-X**: the vote positions are the GPS input of OKVIS2-X (row G4). The final trajectory after the
   final bundle adjustment is in the map frame.

Headline numbers (six runs; error = horizontal distance to the truth in the map frame, no alignment):

| Output | Development | Held out | Test |
|---|---|---|---|
| GNSS fixes of the glasses alone, median error / within 2 m | 5.39 m / 8% | 3.16 m / 18% | 3.63 m / 19% |
| Vote over time (version 2), median error / within 2 m | **2.36 m / 42%** | **1.93 m / 42%** | **2.08 m / 49%** |

| Output (mean of 3 repetitions) | Set A | Set B |
|---|---|---|
| OKVIS2-X with the GNSS fixes (G1), error after the final BA, horizontal RMS | 4.60 m | 2.30 m |
| OKVIS2-X with the vote positions (G4), error after the final BA, horizontal RMS | **3.61 m** | **1.87 m** |

## 1. Terms

- **Run**: one LaMAria training sequence (Aria glasses, two grey global-shutter cameras, IMU, GNSS receiver).
- **Truth**: the pseudo ground truth of LaMAria (control points, survey frame). Only the evaluation reads it.
- **Map frame G**: LV95 (Swiss national grid) minus the fixed offset (2,683,594.413 E, 1,247,727.747 N, 417.31 m).
  The truth is given in this frame. The offset is a datum shift, not a use of the truth.
- **Odometry frame W**: the world frame of one OKVIS2-X run (gravity-aligned, origin at the start).
- **Causal**: the answer at time t uses only data up to t.
- **Groups of the vote**: development (sequence_2_11, R_11_5cp; all parameters chosen here), held out
  (sequence_1_19, R_12_10cp; one run after the freeze), test (R_13_15cp, sequence_1_20; one run of all rows).
- **Sets of the OKVIS tables**: set A = sequence_2_11, R_11_5cp, R_12_10cp, sequence_1_19; set B = R_13_15cp,
  sequence_1_20.
- **No-alignment error**: horizontal RMS distance between the OKVIS position in G and the truth, without any fit.
- **ATE SE(3)**: RMS position error after the best rigid alignment to the truth.
- **Final BA**: the full bundle adjustment of OKVIS2-X at the end of the run (not causal).

## 2. Inputs

| Input | Source | Path |
|---|---|---|
| Images and IMU of the runs | LaMAria training sequences (ASL folders) | `data/datasets/lamaria/training/<seq>/` |
| GNSS fixes of the glasses (1 Hz) | raw VRS files of LaMAria (`https://cvg-data.inf.ethz.ch/lamaria/raw_data/training/<seq>.vrs`, CC BY 4.0); stream extracted, VRS file deleted | `data/work/demos/lamaria_gnss/<seq>/gps.csv` |
| Building footprints | Amtliche Vermessung, canton Zurich, layer LCSF (`Art = Gebaeude`), geodienste.ch WFS, downloaded 2026-12-15 | `data/datasets/av_zh_buildings/lcsf_raw.gml` (README there) |
| Airborne LiDAR | swissSURFACE3D (swisstopo, flight 2024-02-15), COPC LAZ tiles of 1 km, 2683-1246 to 2684-1248 | rasters in `data/work/demos/lamaria_aerial0b/lidar/` |
| Configuration of the colleague | OKVIS2-X configuration file for Aria (unchanged copy) | `data/work/demos/lamaria_colcfg/okvis_colleague_aria.yaml` |

Map area: LV95 box E 2,683,030-2,684,510, N 1,246,870-1,248,500 (2.41 km2). GNSS exists for six runs:
sequence_2_11, R_11_5cp, R_12_10cp, sequence_1_19, R_13_15cp, sequence_1_20.

## 3. Odometry: OKVIS2-X with configuration C1

C1 = the colleague's configuration file with these changes only (`scripts/lamaria/colcfg_config.py`):
`display_matches: false`; intrinsics and image size of the sequence's own calibration (the training runs use two
devices); his camera extrinsics T_SC on every sequence; four keys that the binary needs (`cam_model: pinhole`,
`s_a: [1.0, 1.0, 1.0]`, `display_topview: false`, `enable_submapping: false`). The main property of C1 is the
online calibration of the camera extrinsics: it removes the scale error of the odometry (path length of 60 s windows
within 2% of the truth, against 9% too long without it).

Binary: `external/okvis2-x/build/inject/okvis_app_export` (submodule branch `wip/lf/lc-inject`, commit fb02536f),
stock loop closures. The vote reads repetition r1 of C1: causal trajectory, final map (landmarks and observations),
final-BA keyframe poses and the times of the applied loop closures.

## 4. Map

All map rasters are in G at 0.25 m (`scripts/lamaria_aerial/vt_common.py`).

- **Cadastral walls**: the building footprints are rasterised at 0.1 m (union of all buildings, holes kept), the
  contours simplified at 0.15 m, edges of at least 1.5 m kept: 16,343 walls with their outward normal
  (`l0e_common.map_walls('merged')`; adjoining buildings form one wall).
- **Building mask for free space**: LiDAR class raster at 0.2 m (class of the highest point per cell;
  `scripts/lamaria_aerial/las_mask.py`), cells of class 6 (building), resampled to 0.25 m and eroded by 1 m in the
  vote.

## 5. Query: facade lines and wall cells

The walk is cut into **pieces** of 25 m of path, each ending at a 1 s step of the vote. All query geometry is in W.

- **Facade lines** (`vt_common.pieces`, rule of `l0e_common`): landmarks of the C1 final map observed by a keyframe of
  the piece and by at least 3 keyframes up to its end, placed with the causal pose of their last observing keyframe;
  a ground plane is fitted to the landmarks below the walk; landmarks 1-10 m above the ground and within 20 m of the
  walk are kept; lines are found top-down by sequential RANSAC (`facade0d.fit_lines`, at least 8 points per line).
- **Wall cells** (`scripts/lamaria_dense/`): plane-sweep depth of both grey cameras over 4 neighbour frames
  (128 planes, inverse depth in 1.5-40 m, 1 - ZNCC over 7 x 7 pixels; GPU; `depth_run.py`); a point is kept when at
  least one of the frames k-3..k+3 sees the same depth (`consist.py`); the points of a piece are placed with the C1
  final-BA keyframe poses and anchored in W at the causal pose of the last keyframe; cells of 0.1 m with at least
  2 points, 0.5-30 m above the ground plane and 1-25 m from the walk (`cells.py`). The vote keeps cells with at least
  2 frames, 2 height bins of 0.5 m, highest point at least 3 m and lowest at most 10 m above the ground, regridded at
  0.25 m.

## 6. The vote over time (version 2)

`scripts/lamaria_aerial/vt_run.py`, evidence letters `gfbc`. Reads no truth.

**Space.** V[k, i, j] (log score) over the heading correction theta_k (1 deg steps, 360 values; map = R(theta) W) and
the map position of the walker at the current time (cells of 0.5 m, +-40 m around a centre that follows the peak).

**Steps** (every 1 s):

1. **Motion**: each heading slice moves by R(theta_k) times the odometry increment of the step. An odometry jump (a
   loop closure applied, or a step faster than 3 m/s) takes the increment of the step before and adds a blur of
   0.5 m and 1 deg.
2. **Drift**: Gaussian blur of exp(V): position variance 0.015^2 x 100 m per m walked, heading variance 0.1^2 deg^2
   per m.
3. **Fade**: V <- (V - max V) x exp(-1 s / 120 s).
4. **Votes**:
   - **GNSS** (g): each kept fix adds -0.3 log(1 + d^2 / (2 sigma^2)), sigma = max(reported accuracy, 4 m), d =
     distance of the walker at the fix time. Fix filter (`gnss_prep.py`): reported accuracy at most 20 m and a jump
     test against the last accepted fix.
   - At the end of each piece:
     - **Facade lines** (f): + 1.0 x length of line within +-1 m of a cadastral wall of the same direction (within
       5 deg);
     - **Free space** (b): - 1.0 x metres of the piece walk inside the eroded LiDAR building mask;
     - **Wall cells** (c): + 0.3 x 0.25 m per cell within +-0.5 m of any cadastral wall.
   Map votes are computed only for heading slices within 30 of the global maximum.
5. **Output**: the peak (3 x 3 weighted refinement) gives the walker position in G and the heading correction;
   confidence = share of exp(V) within 2 m and 3 deg of the peak. One row per second (`t_ns, x, y, th, conf`); no
   answer before the first GNSS fix.

Parameters: chosen on the development runs only and frozen before the held-out and test runs
(`vt_params_v2.json`, commit 1ec32e34 on `lamaria-aerial`). Version 1 = the same without the wall cells
(`vt_params_v1.json`). Run time: 0.15 s of one CPU core per second of walk.

## 7. Vote positions as the GPS input of OKVIS2-X (row G4)

`scripts/lamaria/vote_prep.py` writes the vote answers of version 2 as the GPS file of OKVIS2-X ("cartesian" format:
t_ns, x, y, z, sigma_x, sigma_y, sigma_z): one position per second, horizontal sigma 2 m; height = the height of the
kept GNSS fixes interpolated at the vote time, vertical sigma 10 m. The raw fixes are not given a second time. These
settings (trial G4a) were chosen on the development runs by a rule fixed before the trials (`vote_select.py`,
`vote_choice.json`).

OKVIS2-X runs C1 plus the GPS back-end (`colcfg_config.py <seq> G4`: `data_type: cartesian`, antenna lever arm 0,
`yaw_error_threshold: 1.0`, `robust_gps_init: true`). The back-end adds each position as a factor with a Cauchy loss;
the robust initialisation fits T_GW (the transform from W to G) by RANSAC and uses fixes with sigma at most 6 m
horizontal and 10 m vertical; after it, fixes beyond 3 sigma are dropped. The OKVIS2-X source is not changed.

Binary: `external/okvis2-x/build/gnss/okvis_app_export`. The export app was changed to register the GPS callbacks of
the dataset reader and to write `causal_T_GW.csv`, `final_global_trajectory.csv` and
`final_ba_global_trajectory.csv`. This change lives on the local branch `wip/lf/gnss` of the submodule
`external/okvis2-x` (commit f1f37eec, not pushed). Without `gps_parameters` the binary does what `build/inject` does.

Outputs per run: the causal trajectory with the T_GW of each frame (online position in G) and the final trajectory in
G after the final BA.

## 8. Results

### 8.1 Vote over time

Median error / share of the walked time within 2 m (a step without answer counts as not within):

| Row | Development | Held out | Test |
|---|---|---|---|
| GNSS fixes alone | 5.39 m / 8% | 3.16 m / 18% | 3.63 m / 19% |
| Vote with GNSS only | 6.09 m / 2% | 3.35 m / 19% | 2.72 m / 29% |
| Version 1 (GNSS, lines, free space) | 2.80 m / 36% | 2.22 m / 35% | 1.85 m / 54% |
| **Version 2 (+ wall cells)** | **2.36 m / 42%** | **1.93 m / 42%** | **2.08 m / 49%** |
| Upper bound (odometry fitted to the truth of the last 60 s) | 0.98 m / 77% | 0.53 m / 78% | 0.32 m / 88% |

Per run, version 2: sequence_2_11 1.7 m / 56%, R_11_5cp 4.5 m / 8%, sequence_1_19 1.2 m / 47%, R_12_10cp 2.6 m / 37%,
R_13_15cp 2.3 m / 44%, sequence_1_20 1.7 m / 56%. Per scene (development and held out): lanes 0.8 m / 67%, squares
1.8 m / 56%, streets 3.2 m / 26%.

### 8.2 OKVIS2-X with the vote positions (G4, 3 repetitions)

Rows: C1 = OKVIS2-X without GNSS; G1 = C1 + GNSS fixes, sigma from the reported accuracy; G2 = C1 + GNSS fixes, fixed
sigma 6 m horizontal and 10 m vertical; G4 = C1 + vote positions of version 2. Per run: mean ± std over the
repetitions. Per set: mean of the per-run means. Left out: the diverged runs (C1 R_12_10cp r2, G4 sequence_2_11 r3)
and, in the no-alignment error, the runs without a global pose (GPS never initialised).

No-alignment error after the final BA, horizontal RMS [m]:

| Run | G1 | G2 | G4 |
|---|---|---|---|
| sequence_2_11 | 4.02 ± 0.52 | 6.54 ± 0.65 | 2.56 ± 0.35 (2 of 3) |
| R_11_5cp | 5.62 ± 0.65 | 5.69 ± 0.18 | 5.52 ± 1.37 |
| R_12_10cp | 4.17 ± 1.27 | 5.33 ± 1.25 | 3.06 ± 0.18 |
| sequence_1_19 | no global pose (3 of 3) | 8.98 ± 1.45 (2 of 3) | 3.29 ± 1.22 |
| R_13_15cp | 2.19 ± 0.15 | 2.41 ± 0.31 | 1.75 ± 0.21 |
| sequence_1_20 | 2.40 (1 of 3) | 2.32 ± 0.28 | 1.99 ± 0.15 |
| **Set A** | 4.60 | 6.63 | 3.61 |
| **Set A without sequence_1_19** | 4.60 | 5.85 | 3.71 |
| **Set B** | 2.30 | 2.37 | 1.87 |

Set means of the other metrics (set A / set B):

| Metric | C1 | G1 | G2 | G4 |
|---|---|---|---|---|
| Final ATE after final BA, SE(3) [m] | 4.65 / 4.83 | 3.35 / 1.96 | 4.02 / 1.93 | 2.64 / 1.62 |
| Causal ATE SE(3) [m] | 4.45 / 5.16 | 4.71 / 2.56 | 5.68 / 3.30 | 3.98 / 3.59 |
| No-alignment error, causal, horizontal RMS [m] | - | 7.72 / 4.75 | 8.10 / 6.50 | 4.40 / 5.07 |
| 60 s drift, median [m] | 3.16 / 1.46 | 3.18 / 1.67 | 3.85 / 1.91 | 3.62 / 1.82 |
| Share of 60 s windows with a jump | 0.28 / 0.07 | 0.37 / 0.15 | 0.36 / 0.25 | 0.35 / 0.24 |

60 s drift: the largest distance to the truth in a 60 s window of the causal trajectory after a rigid alignment at
the window centre. Jump: a frame-to-frame step of the causal position above 1 m.

G4 initialises the GPS back-end on every run that did not diverge (17 of 17, after 273-701 s); G1 has no global pose on
5 of 18 runs.

## 9. Limits

- **The inputs of the vote are not causal yet.** The vote uses the causal trajectory of an earlier C1 run, but the
  facade lines use landmarks of the C1 final map, and the wall cells use the C1 final-BA keyframe poses for their local
  shape. The whole chain needs two OKVIS2-X passes (C1, then G4).
- **One diverged run**: G4 sequence_2_11 r3 diverged at 170 s, before the GPS initialisation (no GPS residual was in
  the estimator then). C1 has one diverged run too (R_12_10cp r2).
- **Online not better than GNSS in OKVIS on set B.** The causal no-alignment error of G4 is 5.07 m against 4.75 m for
  G1 on set B (set A: 4.40 against 7.72 m). On R_13_15cp the vote positions have a heavy tail (horizontal RMS 10.1 m
  at a median near 2 m) and the causal pose follows part of it; the final BA removes it.
- **Late GPS initialisation**: the online position in G exists only after 273-701 s.
- **Where the vote fails**: R_11_5cp (river quay and park: few lines on walls, 4.5 m), wide streets (walls of one
  direction fix only the position across the street), no answer before the first GNSS fix (first 400 s of
  sequence_1_19).
- **Confidence**: separates right from wrong on development and held-out runs (AUC 0.92-0.93, version 1), not on the
  test runs (0.65-0.75); not usable as a guarantee.
- **Version 1 against version 2**: on the test runs version 1 is better (1.85 m / 54% against 2.08 m / 49%); version 2
  was chosen on the development runs.
- **Cached pieces of the development runs**: the stored answers of sequence_2_11 and R_11_5cp were made with 25 m
  pieces cached at 18:11 on 2026-12-16, before the freeze commit (21:04), and the committed code builds other piece
  boundaries on these two runs (single answers differ by up to 43 m). With the pieces rebuilt from the committed code
  the development row is 2.36 m / 43% for version 2 (stored 2.36 m / 42%) and 2.85 m / 35% for version 1 (stored
  2.80 m / 36%). The held-out and test answers are reproduced exactly from the committed code (check of 2026-12-17,
  `data/work/demos/lamaria_final_check/rebuild/`).
- Small data: six runs, one area of 2.41 km2.

## 10. Commands to reproduce

Python: `scripts/lamaria/py.sh` (main environment, `env -u PYTHONPATH`); scripts that need `pyproj`, `laspy` or
`projectaria_tools` run in the separate environment `data/work/envs/aria/bin/python` (with `env -u PYTHONPATH`).
Every OKVIS2-X run goes through `scripts/tools/mem_run.sh` (the chains do this).

```
# 1. GNSS stream of each run: download the raw VRS file, extract, delete the VRS file
curl -L -o /tmp/<seq>.vrs https://cvg-data.inf.ethz.ch/lamaria/raw_data/training/<seq>.vrs
data/work/envs/aria/bin/python scripts/lamaria/gnss_extract.py /tmp/<seq>.vrs data/work/demos/lamaria_gnss/<seq>
data/work/envs/aria/bin/python scripts/lamaria/gnss_prep.py <seq> ...      # -> lamaria_gnssokvis/gnss/<seq>/fixes.csv

# 2. C1 odometry (binary build/inject); jobs file lines "<seq> C1 <rep>"
scripts/lamaria/colcfg_chain.sh <jobs file>

# 3. Map: LiDAR class rasters (tiles 2683-1246 .. 2684-1248); the cadastral walls and masks are built on first use
data/work/envs/aria/bin/python scripts/lamaria_aerial/las_mask.py <tile.copc.laz> ...

# 4. Wall cells (GPU through scripts/tools/gpu_lock.sh inside run_depth.sh)
scripts/lamaria_dense/run_depth.sh <seq> ...
cd scripts/lamaria_dense && <python> consist.py --seq <seq> && <python> cells.py --seqs <seq> ...

# 5. Vote over time, version 2 (from scripts/lamaria_aerial/)
./run_vt.sh 8 vt_prep.py <seq> ...                                        # pieces and map caches
./run_vt.sh 5 vt_run.py --seq <seq> --tag V1_gfbc --ev gfbc               # -> lamaria_votetime/runs/V1_gfbc/<seq>.csv
./run_vt.sh 6 vt_base.py --seq <seq> ...                                  # baselines (GNSS fixes, fits, OKVIS G1/G2)
./run_vt.sh 8 vt_eval.py --seqs <seq> ... --upper --tags V1_gfbc B_fixes --out <name>   # truth; evaluation only
./run_vt.sh 6 vt_report.py --steps <name> --rows V1_gfbc=version2 B_fixes=gnss
#    complete chains: vt_chain_v1.sh, vt_chain_v2.sh

# 6. Vote positions as GPS input, then OKVIS2-X G4 (binary build/gnss); jobs file lines "<seq> G4 <rep>"
scripts/lamaria/py.sh scripts/lamaria/vote_prep.py G4 V1_gfbc <seq> ... --sigma 2.0 --every 1 --drop 0.0
scripts/lamaria/gnss_chain.sh <jobs file>                                  # runs the evaluation after each phase

# 7. Evaluation (reads the truth)
scripts/lamaria/py.sh scripts/lamaria/colcfg_eval.py runs --study gnss
scripts/lamaria/py.sh scripts/lamaria/colcfg_eval.py table --study gnss   # -> lamaria_gnssokvis/tables.md
scripts/lamaria/py.sh scripts/lamaria/g4_reps.py                          # -> lamaria_gnssokvis/g4_reps.md
```

Outputs: `data/work/demos/lamaria_colcfg/` (C1 runs), `lamaria_gnssokvis/` (GNSS input, G1-G4 runs, evaluation),
`lamaria_votetime/` (vote answers, evaluation), `lamaria_dense/cells/` (wall cells), `lamaria_aerial0e/`
(cadastral walls, C1 parse caches).

Code: `scripts/lamaria/` (`colcfg_*`, `gnss_*`, `vote_*`, `g4_reps.py`, `common.py`, `okvis_config.py`,
`slam_eval.py`, `py.sh`), `scripts/lamaria_aerial/` (`vt_*`, `run_vt.sh`; map and line code `l0e_common.py`,
`facade0d.py`, `las_mask.py` and the modules they import), `scripts/lamaria_dense/` (`depth_run.py`, `run_depth.sh`,
`consist.py`, `cells.py`, `dcommon.py`, `dstruct.py`, `handover.py`, `params_dense.json`).

## 11. Not in this version

| Approach | Branch |
|---|---|
| Tuple-hash loop closure with covariances (v2, v2b-d), temporal vote over checked groups (tvote) | `lamaria-slam` |
| Merge of our closures with the OKVIS2-X candidates | `lamaria-slam` (also `lamaria-merge`) |
| Injection of our closures into the OKVIS2-X SLAM (full-SLAM grid) | `lamaria-slam` |
| Study of missed closures | `lamaria-missed` |
| Aerial phases 0-0d: ground mosaics against the orthophoto, SAM masks, tuples, line-length hash | `lamaria-aerial` |
| Aerial phase 0e as a study (window vote of the facade lines, diagnosis) | `lamaria-aerial` |
| Dense facade lines as the query | `lamaria-dense` |
| Point-level vote of the wall cells (FFT correlation, `pvote.py`) | `lamaria-dense` |
| GNSS rows G2, G3, G5 and trials G4b-c as results (the code paths stay in the brought scripts) | `lamaria-slam` (docs/lamaria_gnssokvis.md) |
