# LaMAria: registration of the walk against the map by votes accumulated over time

Agent "lamaria_votetime", 2026-12-16 (overnight), branch `lamaria-aerial`. Follows `docs/lamaria_aerial0e.md` (branch `lamaria-aerial`):
one 60 s window holds too little to place the walk. Here, all evidence of the walk votes into one vote space over the
correction of the odometry frame, and old votes move with the odometry. No engine change.

## Answer

**Yes.** On all three groups of runs, the vote with map evidence is better than GNSS alone (median error and share of
the walked time within 2 m; error in the map frame without any alignment to the truth).

| Group (runs) | GNSS fixes | GNSS-only vote | Vote with map, version 1 (GNSS, lines, free space) | Vote with map, version 2 (+ wall cells) | Upper bound |
|---|---|---|---|---|---|
| development (sequence_2_11, R_11_5cp) | 5.39 m / 8% | 6.09 m / 2% | 2.80 m / 36% | **2.36 m / 42%** | 0.98 m / 77% |
| held out (sequence_1_19, R_12_10cp) | 3.16 m / 18% | 3.35 m / 19% | 2.22 m / 35% | **1.93 m / 42%** | 0.53 m / 78% |
| test (R_13_15cp, sequence_1_20) | 3.63 m / 19% | 2.72 m / 29% | **1.85 m / 54%** | 2.08 m / 49% | 0.32 m / 88% |

Values: median error / share of the walked time within 2 m. Version 2 was chosen on the development runs; on the test
runs version 1 is better than version 2 (both were frozen before the test run). The gain comes from the facade lines
and the wall cells; the free space alone adds little. The method fails on R_11_5cp (river quay and park: 4.5 m) and is
weak on streets (3.2 m); it is best in lanes (0.8 m, 67% within 2 m).

## 1. Method

**Frames.** G = truth frame = LV95 minus a fixed offset (2,683,594.413 E, 1,247,727.747 N; the GNSS-OKVIS study). It is
a datum shift, not a use of the truth. W = frame of the odometry (C1 run: colleague's OKVIS2-X configuration, online
extrinsics, repetition r1, causal trajectory, `lamaria_colcfg/r1/<seq>/C1`).

**Vote space.** V[k, i, j] (log score) over the heading correction theta_k (1 deg, 360 values; map = R(theta) W) and the
map position of the walker at the current time (cells of 0.5 m, +-40 m around a centre that follows the peak).

Each step (1 s):

1. **Motion**: each heading slice k moves by R(theta_k) dW (odometry increment of the step; the sub-cell rest is kept
   per slice). An odometry jump (loop closure applied, or a step faster than 3 m/s) takes the increment of the step
   before and adds a blur of 0.5 m and 1 deg.
2. **Drift**: Gaussian blur of exp(V): position variance 0.015^2 x 100 m per m walked (1.5% of 100 m), heading variance
   0.1^2 deg^2 per m.
3. **Fade**: V <- (V - max V) x exp(-1 s / 120 s); old votes count less.
4. **Votes**:
   - **(1) GNSS**: each kept fix (filter of `gnss_prep.py`, no truth) adds -0.3 log(1 + d^2 / (2 sigma^2)), sigma =
     max(reported accuracy, 4 m), d = distance of the walker at the fix time. The low weight and the fade stand for the
     correlated GNSS errors.
   - At the end of each piece of 25 m of walk:
     - **(2) facade lines**: the lines of phase 0e (landmarks 1-10 m above the ground plane, within 20 m of the walk,
       sequential RANSAC) add 1.0 x S, S = length of line within +-1 m of a cadastral wall whose direction is within
       5 deg (continuous score of the 0e diagnosis);
     - **(3) free space**: -1.0 x (m of the piece walk inside the LiDAR building mask, swissSURFACE3D class 6 raster of
       phase 0b, eroded by 1 m);
     - **(4) wall cells** (version 2): the dense wall cells of agent lamaria_dense (0.1 m cells of dense depth points,
       filter: >= 2 frames, >= 2 height bins, highest point >= 3 m, lowest <= 10 m; regridded at 0.25 m) add 0.3 x 0.25 m
       per cell within +-0.5 m of any cadastral wall.
     Map votes are computed only for the heading slices within 30 of the global maximum; the other slices get the
     smallest map vote.
5. **Answer**: the peak (3x3 weighted refinement) gives the walker position in G and the heading correction.
   **Confidence** = share of exp(V) within 2 m and 3 deg of the peak.

The trajectory is causal: the answer at time t uses only data up to t. Before the first GNSS fix there is no answer
(sequence_1_19 has no fix in its first 400 s; R_11_5cp in its first 80 s).

**Limits** (inherited from phase 0e): the landmarks are those of the C1 final map, placed with the causal pose of their
last observing keyframe in the piece (the run exports no causal landmarks); the wall cells come from the final-BA
keyframe poses (hand-over README). Both are thus not causal in their local shape; the piece walk and the position of
the piece follow the causal trajectory.

**Parameters** were chosen on sequence_2_11 and R_11_5cp only (sweeps s1-s5, 120 settings). Version 1 was frozen in
commit `43664058` (`vt_params_v1.json`) and run once on the held-out runs. Version 2 (version 1 plus the cells, w_c =
0.3) was chosen on the development runs and frozen in commit `1ec32e34` (`vt_params_v2.json`) before its held-out run
and before the single test run of all rows.

## 2. Evaluation

Error = horizontal distance of the answer to the truth IMU position in G (pseudo ground truth), no alignment. Shares
are of the walked time (1 s steps with truth); a step without answer counts as not within. Median and 90% over the
answered steps. Heading error = |answer heading correction - heading of a rigid 2D fit of the odometry to the truth
over +-15 s| (the instantaneous correction T_GS T_WS^-1 swings by about 15 deg with the head motion).

Baselines (same table): GNSS fixes (last kept fix, at most 2 s old); (a) odometry with one rigid 2D fit to all fixes up
to the time (Huber, 5 m); (b) the same fit over the last 60 s; (c) = row "1 GNSS vote"; (d) OKVIS2-X with GNSS in the
back-end (`lamaria_gnssokvis/r1`, rows G1 / G2): causal pose (T_GW applied to the causal pose, after GPS
initialisation) and final global trajectory after the final BA (not causal); (e) upper bound: odometry with a rigid fit
to the truth over the last 60 s.

### 2.1 Ablation and baselines

| Row | Group | Answered | Median (m) | 90% (m) | Within 1 m | Within 2 m | Within 5 m | Heading median (deg) |
|---|---|---|---|---|---|---|---|---|
| 1 GNSS vote | dev | 95% | 6.09 | 10.71 | 0% | 2% | 39% | 2.9 |
| 1+2 lines | dev | 95% | 2.80 | 7.96 | 12% | 37% | 73% | 1.8 |
| 1+3 free space | dev | 95% | 4.59 | 8.33 | 1% | 14% | 54% | 2.6 |
| 1+4 cells | dev | 95% | 3.15 | 9.09 | 13% | 34% | 67% | 1.5 |
| 1+2+3 (version 1) | dev | 95% | 2.80 | 7.73 | 14% | 36% | 75% | 1.9 |
| 1+2+3+4 (version 2) | dev | 95% | 2.36 | 6.62 | 20% | 42% | 76% | 1.7 |
| GNSS fixes | dev | 95% | 5.39 | 12.10 | 3% | 8% | 43% | - |
| (a) fit to all fixes | dev | 92% | 7.66 | 12.22 | 0% | 1% | 20% | 3.5 |
| (b) fit 60 s | dev | 91% | 5.83 | 10.16 | 1% | 3% | 34% | 4.9 |
| (d) OKVIS G1 causal | dev | 36% | 5.93 | 14.04 | 1% | 2% | 14% | 2.8 |
| (d) OKVIS G1 final | dev | 100% | 3.91 | 9.80 | 2% | 12% | 62% | - |
| (d) OKVIS G2 causal | dev | 58% | 10.01 | 13.56 | 0% | 0% | 5% | 1.8 |
| (d) OKVIS G2 final | dev | 100% | 6.04 | 10.08 | 0% | 1% | 31% | - |
| (e) upper bound | dev | 93% | 0.98 | 2.51 | 48% | 77% | 93% | 1.0 |
| 1 GNSS vote | **held** | 79% | 3.35 | 8.38 | 4% | 19% | 55% | 2.4 |
| 1+2 lines | **held** | 79% | 2.27 | 5.58 | 16% | 34% | 69% | 1.9 |
| 1+3 free space | **held** | 79% | 3.05 | 7.50 | 4% | 21% | 60% | 2.6 |
| 1+4 cells | **held** | 79% | 2.44 | 6.52 | 13% | 31% | 65% | 1.6 |
| 1+2+3 (version 1) | **held** | 79% | 2.22 | 5.58 | 16% | 35% | 69% | 1.9 |
| 1+2+3+4 (version 2) | **held** | 79% | 1.93 | 6.13 | 20% | 42% | 68% | 1.7 |
| GNSS fixes | **held** | 76% | 3.16 | 9.98 | 6% | 18% | 53% | - |
| (a) fit to all fixes | **held** | 75% | 4.41 | 10.33 | 1% | 10% | 40% | 2.7 |
| (b) fit 60 s | **held** | 72% | 3.86 | 11.24 | 3% | 15% | 48% | 6.0 |
| (d) OKVIS G1 causal | **held** | 36% | 7.20 | 13.03 | 0% | 4% | 11% | 2.7 |
| (d) OKVIS G1 final | **held** | 100% | 8.32 | 620 | 0% | 12% | 30% | - |
| (d) OKVIS G2 causal | **held** | 37% | 11.20 | 14.83 | 0% | 0% | 7% | 2.8 |
| (d) OKVIS G2 final | **held** | 100% | 4.32 | 12.90 | 0% | 1% | 61% | - |
| (e) upper bound | **held** | 93% | 0.53 | 3.04 | 62% | 78% | 91% | 0.6 |
| 1 GNSS vote | **test** | 100% | 2.72 | 5.85 | 8% | 29% | 83% | 1.7 |
| 1+2 lines | **test** | 100% | 1.77 | 5.66 | 25% | 56% | 88% | 1.6 |
| 1+3 free space | **test** | 100% | 3.06 | 6.48 | 4% | 21% | 78% | 1.7 |
| 1+4 cells | **test** | 100% | 2.16 | 6.11 | 25% | 46% | 84% | 1.3 |
| 1+2+3 (version 1) | **test** | 100% | 1.85 | 5.69 | 22% | 54% | 86% | 1.6 |
| 1+2+3+4 (version 2) | **test** | 100% | 2.08 | 7.26 | 30% | 49% | 82% | 1.8 |
| GNSS fixes | **test** | 97% | 3.63 | 8.78 | 5% | 19% | 70% | - |
| (a) fit to all fixes | **test** | 95% | 5.15 | 8.46 | 3% | 9% | 46% | 1.5 |
| (b) fit 60 s | **test** | 92% | 3.17 | 7.20 | 5% | 21% | 69% | 4.9 |
| (d) OKVIS G1 causal | **test** | 47% | 3.21 | 9.05 | 5% | 17% | 37% | 2.8 |
| (d) OKVIS G1 final | **test** | 100% | 2.23 | 3.10 | 11% | 43% | 97% | - |
| (d) OKVIS G2 causal | **test** | 73% | 4.98 | 9.81 | 0% | 11% | 38% | 1.4 |
| (d) OKVIS G2 final | **test** | 100% | 2.38 | 4.95 | 13% | 42% | 91% | - |
| (e) upper bound | **test** | 92% | 0.32 | 1.16 | 80% | 88% | 92% | 0.5 |

- "Answered" below 100%: no GNSS fix yet (start of sequence_1_19 and R_11_5cp).
- Free space alone (1+3) helps on the development and held-out runs (dev 6.1 -> 4.6 m) but not on the test runs
  (2.7 -> 3.1 m); with the lines it adds almost nothing.
- OKVIS G1 final diverged on sequence_1_19 (519 m median); G1 / G2 final are not causal.

### 2.2 Per run (median m / within 2 m)

| Row | sequence_2_11 (dev) | R_11_5cp (dev) | sequence_1_19 (held) | R_12_10cp (held) | R_13_15cp (test) | sequence_1_20 (test) |
|---|---|---|---|---|---|---|
| 1 GNSS vote | 6.3 / 2% | 5.9 / 1% | 4.3 / 12% | 3.1 / 25% | 2.6 / 33% | 3.0 / 24% |
| 1+2 lines | 1.9 / 50% | 4.7 / 2% | 1.1 / 39% | 2.5 / 30% | 1.9 / 52% | 1.5 / 62% |
| 1+3 free space | 4.4 / 19% | 5.8 / 1% | 2.9 / 16% | 3.1 / 26% | 2.5 / 31% | 4.4 / 8% |
| 1+4 cells | 2.3 / 44% | 5.8 / 8% | 1.8 / 33% | 2.9 / 30% | 2.1 / 47% | 2.2 / 45% |
| 1+2+3 (version 1) | 2.0 / 50% | 4.7 / 3% | 1.1 / 39% | 2.5 / 32% | 1.9 / 52% | 1.7 / 57% |
| 1+2+3+4 (version 2) | 1.7 / 56% | 4.5 / 8% | 1.2 / 47% | 2.6 / 37% | 2.3 / 44% | 1.7 / 56% |
| GNSS fixes | 5.4 / 8% | 5.3 / 5% | 4.6 / 10% | 2.8 / 25% | 3.3 / 25% | 4.2 / 12% |
| (e) upper bound | 0.9 / 79% | 1.0 / 71% | 0.3 / 95% | 1.3 / 61% | 0.4 / 82% | 0.3 / 96% |

### 2.3 Per scene (scene labels of phase 0; development and held-out runs; median m / within 2 m / minutes)

| Row | lane | square | street | park | covered |
|---|---|---|---|---|---|
| 1 GNSS vote | 8.5 / 1% / 13 | 3.6 / 13% / 15 | 4.4 / 12% / 25 | 4.1 / 15% / 3 | - / 0% / 1 |
| 1+2+3 (version 1) | 1.2 / 50% / 13 | 1.7 / 58% / 15 | 3.7 / 18% / 25 | 3.9 / 18% / 3 | - / 0% / 1 |
| 1+2+3+4 (version 2) | 0.8 / 67% / 13 | 1.8 / 56% / 15 | 3.2 / 26% / 25 | 3.2 / 15% / 3 | - / 0% / 1 |
| GNSS fixes | 9.4 / 1% / 13 | 3.7 / 22% / 15 | 4.3 / 12% / 25 | 3.8 / 14% / 3 | - / 0% / 1 |

The "covered" minute lies in the first 400 s of sequence_1_19 (no GNSS fix, no answer). The test runs have no scene
labels.

### 2.4 Confidence

Threshold = lowest confidence on the development steps that keeps less than 1% of the accepted time beyond 5 m
(searched on the development runs, then applied unchanged). AUC = probability that a step within 2 m has a higher
confidence than a step beyond 5 m.

| Row | Threshold | Group | Accepted share of walked time | Accepted beyond 5 m | Accepted within 2 m | AUC |
|---|---|---|---|---|---|---|
| version 1 | 0.80 | dev | 29% | 1% | 78% | 0.93 |
| version 1 | 0.80 | held | 24% | 0% | 75% | 0.93 |
| version 1 | 0.80 | test | 26% | **4%** | 79% | 0.75 |
| version 2 | 0.99 | dev | 15% | 2% | 88% | 0.81 |
| version 2 | 0.99 | held | 8% | 0% | 82% | 0.92 |
| version 2 | 0.99 | test | 6% | **18%** | 78% | 0.65 |
| GNSS vote | 0.65 | all | 0% | - | - | 0.46-0.88 |

The confidence separates right from wrong on the development and held-out runs (AUC 0.92-0.93 for version 1) but
less on the test runs (0.65-0.75): the threshold lets 4% (version 1) and 18% (version 2) of the accepted time beyond 5 m
through. Version 2 at the threshold shows 2% beyond 5 m on dev: the search rule takes the lowest threshold whose
running share is below 1%, and ties at high confidence move it. The confidence is not yet usable as a guarantee.

### 2.5 Where it fails

- **R_11_5cp** (development): river quay and park; few lines fall on cadastral walls (most pieces have none at the
  truth), so the vote stays near GNSS (4.5 m).
- **Streets** (3.2 m, 26% within 2 m): wide streets, facades far away or hidden by parked cars and trees; walls of one
  direction fix only the position across the street.
- **R_13_15cp** (test): version 2 is worse than version 1 (2.3 against 1.9 m); the hand-over notes that R_13_15cp's dense
  lines are mostly clutter, which likely holds for its cells too.
- **No GNSS fix**: the vote needs one fix to start; nothing is answered before (first 400 s of sequence_1_19).
- **Confidence** on the test runs (section 2.4).

### 2.6 Run time

One CPU process per run (4 in parallel on a shared, loaded workstation), all six runs (6,012 s of walk):

| Row | Wall time per second of walk | Of which map votes |
|---|---|---|
| 1 GNSS vote | 0.20 s | - |
| 1+2+3 (version 1) | 0.16 s | 0.005 s |
| 1+2+3+4 (version 2) | 0.15 s | 0.007 s |

Most of the time is the motion step, the blur and the GNSS vote over the full grid of 360 x 161 x 161 cells (numpy). The
differences between rows are load noise. Query building (lines per piece) is not included (about 1 s per piece, cached);
the wall cells come precomputed from lamaria_dense.

## 2.7 LiDAR-only map (added after the test run)

The user asked for a map from "lidar or rgb orthophoto"; the rows above use the cadastral walls. Here the lines and the
cells vote against the **outline of the LiDAR building mask** (swissSURFACE3D class 6 raster of phase 0b, 0.25 m;
contours simplified at 0.3 m, components below 10 m2 dropped, edges >= 1.5 m: 34,347 edges, 92 km) instead of the
cadastral walls; free space as before. The frozen parameters of versions 1 and 2 were **not re-tuned** for this map;
each row was run once on all six runs (tags `L_gfb`, `L_gfbc`).

Expected bias: the LiDAR outline is the roof edge, not the facade. 87% of the cadastral wall points lie inside the LiDAR
mask, and the outline is a median 0.8 m (quartiles 0.4-1.4 m) from the cadastral wall: the roof overhang. Facade lines
therefore match the outline about 0.8 m too far from the walk, which pulls the answer towards the buildings in narrow
lanes, and part of the lines fall outside the +-1 m band.

| Row | dev | held | test |
|---|---|---|---|
| 1 GNSS vote | 6.09 m / 2% | 3.35 m / 19% | 2.72 m / 29% |
| version 1, cadastral walls | 2.80 m / 36% | 2.22 m / 35% | 1.85 m / 54% |
| version 1, LiDAR outline | 4.14 m / 16% | 2.37 m / 34% | 2.49 m / 38% |
| version 2, cadastral walls | 2.36 m / 42% | 1.93 m / 42% | 2.08 m / 49% |
| version 2, LiDAR outline | 3.21 m / 27% | 2.40 m / 33% | 2.30 m / 42% |

Median error / share of the walked time within 2 m. With the LiDAR outline alone the vote still beats GNSS alone in
every group (version 2: 27-42% within 2 m against 2-29%), but it loses about a third of the gain of the cadastral walls;
the loss is largest in lanes (version 2: 1.7 m / 43% against 0.8 m / 67%). The confidence does not transfer: at the
thresholds chosen on the development runs, 13-26% of the accepted test time is beyond 5 m (AUC 0.55-0.57 on the test
runs). Full tables: `data/work/demos/lamaria_votetime/report_all.md` (last section).

## 3. Figures

`data/work/demos/lamaria_votetime/fig/` (version 2 against the GNSS-only vote; truth only for drawing; grey =
cadastral buildings):

- `lane_sequence_2_11.png` (development, 301-361 s): the map vote follows the lane; the GNSS-only vote runs through the
  buildings 5-8 m north.
- `square_sequence_2_11.png` (development, 541-601 s).
- `street_R_12_10cp.png` (held out, 362-422 s).

## 4. Deviations from the brief

- **Version 2 (wall cells)** was added on the coordinator's order: the cells of lamaria_dense as evidence 4, chosen
  against version 1 on the development runs only, frozen, then run on the held-out runs (after version 1's held-out run)
  and with all rows once on the test runs. The dense line files of lamaria_dense were not used (coordinator: worse than
  the landmark lines).
- **Odometry jumps**: the frame rotation of a jump is not estimated (a prediction from the head rotation over 1 s was
  worse than none: the first sweep had heading errors of 50-100 deg and was discarded); the blur grows instead.
- **Vote space** is a grid filter in log space (blur through exp / log, fade by tempering). It is still a vote: evidence
  is added in a pose grid and the answer is the peak. No least-squares polish was done.
- **Free space** uses the LiDAR building class only; the river is not in it (the class raster of phase 0b drops the
  water class 9). The cadastral mask was tried on the development runs (no difference within noise).
- **Evidence 4 of the brief** (ground segments against the orthophoto, height against the terrain) was not done.
- **Heading of the truth**: from a local rigid fit (section 2); the instantaneous truth correction swings with the head
  motion.
- **Upper bound (e)**: the rigid fit uses the truth of the last 60 s (causal window).
- **Baseline (d)**: both the causal and the final (non-causal) OKVIS trajectories are given.
- **Code after the version 1 freeze**: the cell vote was added to `vt_run.py`; it runs only with the cell evidence and
  does not change the version 1 rows.
- **LiDAR-only rows** (section 2.7) were added after the test run on the coordinator's order, with the frozen
  parameters; the existing rows and output files were not changed.
- **Pieces**: the piece walk comes from the causal trajectory (with its jumps); pieces are cut every 25 m of path at a
  1 s step.

## 5. Files

- Code (`scripts/lamaria_aerial/`): `vt_common.py` (odometry, steps, pieces, GNSS, map rasters, cells), `vt_run.py`
  (the vote; no truth), `vt_base.py` (baselines without truth), `vt_eval.py` (truth; upper bound), `vt_report.py`
  (tables), `vt_figs.py`, `vt_prep.py`, `run_vt.sh`, `vt_sweep.sh`, `vt_chain_v1.sh`, `vt_chain_v2.sh`,
  `vt_params_v1.json`, `vt_params_v2.json`.
- Outputs `data/work/demos/lamaria_votetime/` (93 MB): `runs/<tag>/<seq>.csv` (t_ns, x, y, heading, confidence per
  1 s; `.json` run info), `eval_*.csv`, `steps_*.csv.gz` (per-step errors), `report_all.md`, `pieces/`, `map/`, `fig/`,
  `jobs_s*.txt` (development sweeps), `logs/`.
- Commands: `./run_vt.sh <GB> vt_run.py --seq <seq> --tag <tag> --ev gfbc` (letters: g GNSS, f lines, b free space,
  c cells); `./run_vt.sh 6 vt_eval.py --seqs ... --tags ... --out <name>`; `./run_vt.sh 6 vt_report.py --steps <name>
  --rows tag=label ...`.
