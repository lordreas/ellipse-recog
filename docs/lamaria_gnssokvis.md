# LaMAria: OKVIS2-X with the GNSS of the Aria glasses (baseline)

Agent "lamaria_gnssokvis", 2026-12-16/17, branch `lamaria-slam`. Briefs: `data/work/demos/_status/brief_lamaria_gnssokvis.md`,
`brief_lamaria_votegps.md` (G4, G5). Scripts `scripts/lamaria/gnss_prep.py`, `gnss_okvis.sh`, `gnss_chain.sh`,
`vote_prep.py`, `vote_select.py`, `vote_chain.sh`; `colcfg_config.py` (rows G0-G5) and
`colcfg_eval.py` (`--study gnss`) extended. Outputs `data/work/demos/lamaria_gnssokvis/` (r1-r3, gnss/, eval/,
tables.md, eval_runs.csv).

## Verdict

Rows: C1 = OKVIS2-X without GNSS; G1, G2 = C1 + the GNSS fixes of the glasses in the GPS back-end of OKVIS (3
repetitions); G3 = G2 without the robust initialisation, G4 / G5 = C1 + the map-vote positions of the vote-over-time
study in place of the fixes (1 repetition each). "No-alignment error" = horizontal distance of OKVIS's position in the
GNSS frame to the truth, without any fit.

- **GNSS in the back-end improves the global consistency, but not beyond the level of the fixes during the run.**
  After the final BA the metric ATE (SE(3)) falls from 4.3 / 4.8 m (C1, set A / B) to 3.4 / 2.0 m (G1), and the
  trajectory is placed in the map frame with 4.6 / 2.2 m (G1) horizontal error, against 6.6 / 5.9 m of the fixes
  alone. The causal (online) position in the map frame is not better than the fixes (G1 7.7 / 5.0 m, G2 8.6 / 6.5 m,
  against 6.6 / 5.9 m), and it exists only after the GPS initialisation, which comes late (85-960 s after the start).
- **G1 (sigma from the accuracy column) is the better GNSS row** on set A (no-alignment error after final BA 4.6 against
  6.4 m; final ATE SE(3) 3.4 against 4.0 m); on set B G1 and G2 are equal. G1 fails to initialise where the receiver
  reports accuracies above 6 m: sequence_1_19 in 3 of 3 repetitions, sequence_1_20 in 2 of 3 (then the run equals C1
  without a global pose).
- **Local cost: small, but the causal pose jumps.** 60 s drift median G1 3.2 / 1.7 m against C1 3.1 / 1.5 m; G2 3.9 /
  1.9 m. In the windows without a jump G1 is as good as or better than C1 (2.3 / 1.1 against 2.3 / 1.3 m); the cost is
  the jumps: 37% / 15% of the 60 s windows hold a step above 1 m (C1: 29% / 7%, from loop closures). Without the 3-sigma
  gate (G3) 68% of the windows jump, and its 60 s drift doubles or worse (5.6 / 6.7 m).
- **The map-vote positions (G4, version 2) give the best global trajectory after the final BA** (3 repetitions,
  section "G4 with 3 repetitions"): no-alignment error after the final BA 3.6 / 1.9 m (G1 4.6 / 2.3 m), final ATE
  SE(3) 2.6 / 1.6 m (G1 3.4 / 2.0 m). Per run the gain over G1 is beyond the repetition spread on sequence_2_11 and
  R_13_15cp, within the spread of G1 on R_12_10cp (3.1 against 4.2 ± 1.3 m) and absent on R_11_5cp (5.5 against 5.6 m); sequence_1_19 has a global pose in 3 of 3 repetitions only with G4
  (3.3 m). Online (causal) the picture is mixed: the no-alignment error is 4.4 m against 7.7 m on set A, but
  5.1 against 4.8 m on set B (R_13_15cp: 7.3 against 5.1 m), and the causal ATE SE(3) on set B is worse than G1
  (3.6 against 2.6 m). 1 of 18 G4 runs diverged (sequence_2_11 r3). Version 1 (G5, 1 repetition) is between G4
  and G1. The 60 s drift of G4 / G5 is like G2 (3.6 / 1.8 m).
- **Where it fails:** the late and fragile initialisation of the GPS back-end (robust mode: fixes with sigma > 6 m are
  not used before it; correlated errors break the 3-sigma gate, gaps cause re-initialisations, 1-3 per run); fix gaps
  (sequence_1_19 has no fix in its first 400 s); the river quay and park run R_11_5cp (GNSS error 6.4 m; T_GW only on
  9-28% of the frames); thinned inputs (one position per 5 s) never initialise.
- 1 diverged run among the 73 runs of this study (G4 sequence_2_11 r3, before the GPS initialisation); largest causal
  ATE SE(3) of the others 11.3 m; 1 wrong loop closure in 18 G1 runs, 0 in the other rows (the diverged run aside).

## Rows

| Name | What |
|---|---|
| C1 | the colleague's configuration (`docs/lamaria_colcfg.md`); stored runs, 3 repetitions, no GNSS |
| G0 | C1 run with the GNSS build, GPS off: check that the new build reproduces C1 (1 run) |
| G1 | C1 + GNSS; sigma per fix from the `accuracy` column |
| G2 | C1 + GNSS; fixed sigma 6 m horizontal, 10 m vertical |
| G3 | G2 with `robust_gps_init: false` (added after the smoke run: see below); **1 repetition** |
| G4 | C1 + map-vote positions, version 2 (vote over time with GNSS, facade lines, free space, wall cells), in place of the fixes; **1 repetition** |
| G5 | as G4 with version 1 of the vote (no wall cells); **1 repetition** |
| GNSS | the filtered fixes alone against the truth (reference) |

Runs: the 6 of the 9 SLAM runs with GNSS files (`data/work/demos/lamaria_gnss/<seq>/gps.csv`): set A sequence_2_11,
R_11_5cp, R_12_10cp, sequence_1_19 (device 2); set B R_13_15cp, sequence_1_20 (device 2). Left out: R_01_easy,
R_05_medium, R_10_hard: their raw VRS files are not on disk (no GNSS stream; no new downloads).

## GNSS input

- Source: GNSS fixes of the glasses, 1 Hz, device clock (the clock of the images and the IMU).
- Frame: WGS84 -> LV95 (pyproj, EPSG 4979 -> 2056) minus the fixed offset of the LaMAria truth frame
  (2683594.413, 1247727.747, 417.31). This is a datum conversion; no truth is read. OKVIS's GPS extrinsics T_GW then
  map its world frame W into the truth frame, so its poses can be compared with the truth without any fit.
  Heights stay WGS84-ellipsoidal (no geoid model installed); the truth heights are not. So the no-alignment error is
  given horizontally; the vertical offset contains the height-datum difference.
- Antenna lever arm r_SA = 0 (antenna position on the glasses not known; the error is centimetres against metres).
- Barometer: the GPS back-end has no height or pressure input; not used. A barometer factor would need a new error term
  (height of the IMU in G against the pressure height, with a bias state for the weather drift) and reader support.

### Filter (no truth; `gnss_prep.py`)

In this order, the first failed test is the reason:
1. non-finite: lat, lon, alt or accuracy not finite, or lat = 0;
2. accuracy: reported horizontal accuracy above 20 m (or not positive);
3. jump: horizontal step to the last accepted fix above (v + 2 m/s) dt + 2 (acc_prev + acc), v = larger reported speed
   of the two fixes (3 m/s if not finite); or vertical step above 1 m/s dt + 3 (acc_prev + acc). After 5 rejections
   in a row the fix is accepted (the test restarts from it).

| Run | Fixes | Kept | Non-finite | Accuracy > 20 m | Jump | Removed |
|---|---|---|---|---|---|---|
| sequence_2_11 | 1187 | 1182 | 0 | 5 | 0 | 0.4% |
| R_11_5cp | 480 | 398 | 79 | 3 | 0 | 17.1% |
| R_12_10cp | 1014 | 1014 | 0 | 0 | 0 | 0.0% |
| sequence_1_19 | 919 | 460 | 304 | 155 | 0 | 49.9% (no kept fix before 397 s) |
| R_13_15cp | 1407 | 1406 | 0 | 1 | 0 | 0.1% |
| sequence_1_20 | 1013 | 940 | 0 | 73 | 0 | 7.2% |

The jump test removed nothing: the gross outliers (up to 3 km) carry large reported accuracies.

### Sigma and robust options of the back-end

- OKVIS2-X GPS back-end (`ViGraph`): each fix is a position factor on the state before it (IMU-propagated to the fix
  time), with a Cauchy loss of scale 3 (whitened units: fixes beyond about 3 sigma lose weight). With
  `robust_gps_init: true` (the low-grade receiver option, as in OKVIS2-X `config/gvins/okvis2.yaml`): RANSAC
  initialisation of T_GW (4 m inlier threshold), fixes with sigma above 6 m horizontally or 10 m vertically are not
  used before the initialisation, and after it fixes with a residual above 3 sigma on any axis are not used.
  `yaw_error_threshold: 1.0` deg (GVINS example): T_GW is accepted when the yaw sigma of the fit is below 1 deg.
- G1: sigma_h = accuracy, sigma_v = 1.5 x accuracy (the vertical accuracy column is 0 in every file).
- G2: sigma_h = 6 m, sigma_v = 10 m for every fix. Choice: the published error figures (median 2.7-6.7 m per run, 90%
  value 6-14 m, correlated: 60 s mean still 2-6 m) ask for a sigma near the upper median; 6 m / 10 m are also the
  largest values the robust initialisation accepts.

## OKVIS2-X change

Branch `wip/lf/gnss` (local, off `wip/lf/lc-inject` fb02536f), commit f1f37eec, build `external/okvis2-x/build/gnss`
(same CMake options as `build/inject`). Only `okvis_apps/src/okvis_app_export.cpp`:
- registers the GPS callbacks of the dataset reader when the configuration has `gps_parameters` (copied from
  `okvis_app_synchronous.cpp`; without it the reader stops on an assertion);
- writes `causal_T_GW.csv` (T_GW as published with each frame) and `final_global_trajectory.csv`,
  `final_ba_global_trajectory.csv` (OKVIS's own positions in the GNSS frame, before and after the final BA).
Without `gps_parameters` the binary does what the `build/inject` binary does (check: row G0: on R_11_5cp causal ATE
SE(3) / Sim(3) 4.67 / 2.64 m, C1 repetitions 1.81-4.94 / 1.44-2.78 m: within the spread).
After the last run (2026-12-17 05:24) the submodule was switched back to `wip/lf/lc-inject`; the branch `wip/lf/gnss`
and `build/gnss` stay.
Reader: GPS file `<data>/gps0/data.csv` ("cartesian": t_ns, x, y, z, sigma_x, sigma_y, sigma_z). The reader stops the
run when the GPS file ends; the file therefore ends with one copy of the last fix at +1e6 s, which the estimator never
uses (a fix is used only once a newer frame exists). The data folder of a run is a folder of links (cam0, cam1,
imu0 of the sequence) plus gps0/.

## Analysis of repetition 1

### Late initialisation and re-initialisations of the GPS back-end

The back-end moves through the states Off, Idle (fixes collected, not in the optimisation), Initialising, Initialised
and ReInitialising (after a gap: the newest state with a fix has left the optimisation window). With
`robust_gps_init: true` (G1, G2) fixes with sigma above 6 m (horizontal) or 10 m (vertical) are not used before the
initialisation, and after it a fix whose residual exceeds 3 sigma on any axis is dropped. The correlated GNSS errors
make many fixes fail this test; the gaps then start a re-initialisation. Most fixes are therefore added in the state
ReInitialising, few in Initialised.

The table holds all repetitions (G1, G2: 3; G3-G5: 1).

| Run (first kept fix [s]) | G1 | G2 | G3 | G4 | G5 |
|---|---|---|---|---|---|
| sequence_2_11 (0) | 631 s / 0.47 / 1.3 | 301 s / 0.75 / 3.0 | 117 s / 0.90 / 2.0 | 360 s / 0.70 / 2.0 | 353 s / 0.70 / 2.0 |
| R_11_5cp (80) | 434 s / 0.09 / 1.0 | 395 s / 0.17 / 0.7 | 182 s / 0.62 / 1.0 | 344 s / 0.28 / 1.0 | 293 s / 0.39 / 1.0 |
| R_12_10cp (0) | 271 s / 0.73 / 1.7 | 341 s / 0.66 / 1.3 | 85 s / 0.92 / 1.0 | 287 s / 0.72 / 2.0 | 259 s / 0.74 / 1.0 |
| sequence_1_19 (397) | never (3 of 3 never) | 783 s / 0.15 / 1.0 (1 of 3 never) | 466 s / 0.49 / 1.0 | 686 s / 0.25 / 1.0 | 730 s / 0.20 / 1.0 |
| R_13_15cp (1) | 370 s / 0.74 / 2.7 | 283 s / 0.80 / 2.0 | 157 s / 0.89 / 3.0 | 286 s / 0.80 / 1.0 | 430 s / 0.69 / 1.0 |
| sequence_1_20 (0) | 963 s / 0.05 / 1.0 (2 of 3 never) | 370 s / 0.63 / 1.3 | 135 s / 0.87 / 1.0 | 332 s / 0.67 / 2.0 | 332 s / 0.67 / 1.0 |

Cells: time of the GPS initialisation after the first frame / share of the causal frames with a global pose (T_GW
initialised) / number of re-initialisations (from the GPS state stored with each fix in the final trajectory); mean
over the repetitions with an initialisation. "never": T_GW stayed the identity to the end (no global pose).

### G1 sequence_1_19: no global pose (the 132 m of the first table)

G1 never initialised the GPS on sequence_1_19: of the 460 kept fixes (none before 400 s), only 139 have sigma within the
limits of the robust initialisation (G1: sigma_h = accuracy <= 6 m and sigma_v = 1.5 accuracy <= 10 m), 65 between 400
and 500 s and 49 after 800 s; the RANSAC / yaw test never passed. T_GW stayed the identity, so the "global" trajectory
was the odometry frame W, 514 m from the truth. The evaluation now marks such a run as "no global pose" and leaves it
out of the no-alignment mean (it is listed below). G2 (fixed 6 m) initialised at 887 s, G3 at 466 s.

### G3: why its 60 s windows are worse

The drift of 60 s windows is computed on the causal trajectory in the odometry frame W of OKVIS for every row (also
for G1-G5). With GPS, W is not a pure odometry frame: once the fixes are in the optimisation they pull the newest poses,
and the causal pose jumps. The global frame is no way out: T_GW changes only 1-3 times per run (at the
initialisation and the alignments), so the poses in the global frame have the same jumps. No jump-free frame exists in
the output; the tables therefore also give the drift of the windows without a jump (no frame-to-frame step above
1 m, that is above 10 m/s) and the share of windows with a jump. Note: the windows without a jump are the easier ones,
so this value is optimistic for every row.

G3 (no 3-sigma gate) feeds every fix into the optimisation: 157-307 jumps above 1 m per run (sum 1,300-2,100 m on the
long runs, largest 15-37 m) against 4-35 for G1 / G2; 68-69% of its windows hold a jump. In the windows without a jump
its drift is as small as the others' (2.11 / 0.77 m against C1 2.52 / 1.28 m). So the large 60 s drift and path ratio
of G3 come from the jumps of the causal pose (each fix error of several metres moves the newest pose), not from worse
odometry. C1 itself has jumps too (loop closures: 28% / 7% of the windows).

## Metrics

As in `docs/lamaria_colcfg.md` (`colcfg_eval.py`). Added: no-alignment error (horizontal RMS of the distance between
OKVIS's position in the GNSS frame and the truth, no fit): causal with the T_GW of each frame (frames before the GPS
initialisation left out; their share and the time to the initialisation are given), final from
`final_ba_global_trajectory.csv`. GNSS row: the kept fixes against the truth at the fix times (same ATE functions).

## Results

### Summary

Per set: for each repetition the mean over the runs of the set, then mean ± std over the 3 repetitions (G3-G5: 1
repetition, no std). C1: without its diverged run R_12_10cp r2 (`docs/lamaria_colcfg.md`); with it the set A means are
meaningless (163 m). (*) No-alignment error: runs without a global pose are left out (G1: sequence_1_19 r1-r3,
sequence_1_20 r2-r3; G2: sequence_1_19 r3), so the set A mean of G1 holds 3 runs and the others 4.
Full per-run tables (mean ± std): `data/work/demos/lamaria_gnssokvis/tables.md`.

| Metric | Set | C1 | G1 | G2 | G3 (1 rep.) | G4 (1 rep.) | G5 (1 rep.) | GNSS only |
|---|---|---|---|---|---|---|---|---|
| Causal ATE SE(3) [m] | A | 4.14 ± 0.51 | 4.71 ± 0.44 | 5.68 ± 0.72 | 4.69 | 3.66 | 4.46 | 7.58 |
| Causal ATE SE(3) [m] | B | 5.16 ± 1.27 | 2.56 ± 0.38 | 3.30 ± 0.44 | 3.03 | 3.22 | 3.08 | 7.42 |
| Causal ATE Sim(3) [m] | A | 2.92 ± 0.20 | 3.80 ± 0.24 | 4.13 ± 0.28 | 3.55 | 3.23 | 3.42 | 7.48 |
| Causal ATE Sim(3) [m] | B | 4.98 ± 1.25 | 2.36 ± 0.32 | 3.04 ± 0.22 | 2.82 | 2.79 | 2.92 | 7.31 |
| Final ATE after final BA, SE(3) [m] | A | 4.33 ± 0.37 | 3.35 ± 0.57 | 4.02 ± 0.30 | 3.74 | 2.44 | 3.06 | 7.58 |
| Final ATE after final BA, SE(3) [m] | B | 4.83 ± 1.12 | 1.96 ± 0.33 | 1.93 ± 0.26 | 1.80 | 1.48 | 1.54 | 7.42 |
| Final ATE after final BA, Sim(3) [m] | A | 2.82 ± 0.25 | 2.55 ± 0.29 | 2.88 ± 0.05 | 2.63 | 2.00 | 2.28 | 7.48 |
| Final ATE after final BA, Sim(3) [m] | B | 4.65 ± 0.95 | 1.42 ± 0.28 | 1.39 ± 0.15 | 1.40 | 1.38 | 1.47 | 7.31 |
| No-alignment error, causal, horiz. RMS [m] (*) | A | - | 7.72 ± 0.50 | 8.59 ± 1.00 | 5.65 | 4.24 | 3.94 | 6.58 |
| No-alignment error, causal, horiz. RMS [m] (*) | B | - | 5.01 ± 0.46 | 6.50 ± 0.61 | 5.14 | 5.02 | 3.91 | 5.93 |
| No-alignment error after final BA, horiz. RMS [m] (*) | A | - | 4.60 ± 0.47 | 6.36 ± 0.69 | 6.57 | 3.16 | 4.58 | 6.58 |
| No-alignment error after final BA, horiz. RMS [m] (*) | B | - | 2.21 ± 0.17 | 2.37 ± 0.29 | 2.26 | 1.70 | 1.82 | 5.93 |
| 60 s drift, median [m] | A | 3.12 ± 0.15 | 3.18 ± 0.23 | 3.85 ± 0.36 | 5.62 | 3.76 | 3.44 | - |
| 60 s drift, median [m] | B | 1.46 ± 0.19 | 1.67 ± 0.18 | 1.91 ± 0.09 | 6.74 | 1.83 | 1.84 | - |
| 60 s drift, median, windows without a jump [m] | A | 2.30 ± 0.31 | 2.26 ± 0.11 | 2.53 ± 0.38 | 2.11 | 2.39 | 1.96 | - |
| 60 s drift, median, windows without a jump [m] | B | 1.31 ± 0.17 | 1.13 ± 0.02 | 1.33 ± 0.07 | 0.77 | 1.16 | 0.96 | - |
| Share of 60 s windows with a jump | A | 0.29 ± 0.07 | 0.37 ± 0.01 | 0.36 ± 0.04 | 0.68 | 0.36 | 0.40 | 0.00 |
| Share of 60 s windows with a jump | B | 0.07 ± 0.00 | 0.15 ± 0.01 | 0.25 ± 0.02 | 0.69 | 0.25 | 0.27 | 0.00 |
| Path ratio est./truth, 60 s windows | A | 1.01 ± 0.00 | 1.02 ± 0.00 | 1.02 ± 0.01 | 1.25 | 1.02 | 1.02 | - |
| Path ratio est./truth, 60 s windows | B | 1.01 ± 0.01 | 1.01 ± 0.00 | 1.02 ± 0.00 | 1.67 | 1.02 | 1.02 | - |

### Per run: final ATE after final BA, SE(3) [m]

| Run | C1 | G1 | G2 | G3 (1 rep.) | G4 (1 rep.) | G5 (1 rep.) | GNSS only |
|---|---|---|---|---|---|---|---|
| sequence_2_11 | 4.64 ± 0.28 | 2.78 ± 0.78 | 4.45 ± 1.15 | 3.20 | 2.67 | 2.52 | 8.77 |
| R_11_5cp | 3.09 ± 1.71 | 3.25 ± 0.71 | 3.03 ± 0.37 | 4.05 | 1.99 | 4.12 | 7.78 |
| R_12_10cp | 642.88 ± 1099.46 (r2 diverged) | 3.91 ± 1.28 | 5.20 ± 1.30 | 3.66 | 3.27 | 3.46 | 6.74 |
| sequence_1_19 (dev. 2) | 2.77 ± 0.78 | 3.48 ± 0.37 | 3.41 ± 0.74 | 4.06 | 1.82 | 2.14 | 7.04 |
| R_13_15cp | 6.99 ± 1.94 | 1.91 ± 0.16 | 2.14 ± 0.27 | 2.05 | 1.46 | 1.37 | 5.62 |
| sequence_1_20 (dev. 2) | 2.67 ± 0.30 | 2.01 ± 0.59 | 1.72 ± 0.26 | 1.55 | 1.50 | 1.71 | 9.21 |

### Per run: no-alignment error after the final BA, horizontal RMS [m]

| Run | G1 | G2 | G3 (1 rep.) | G4 (1 rep.) | G5 (1 rep.) | GNSS only |
|---|---|---|---|---|---|---|
| sequence_2_11 | 4.02 ± 0.52 | 6.54 ± 0.65 | 5.67 | 2.81 | 2.75 | 7.71 |
| R_11_5cp | 5.62 ± 0.65 | 5.69 ± 0.18 | 6.30 | 4.48 | 7.27 | 6.37 |
| R_12_10cp | 4.17 ± 1.27 | 5.33 ± 1.25 | 3.88 | 3.26 | 4.00 | 4.82 |
| sequence_1_19 (dev. 2) | no global pose (3 of 3) | 8.98 ± 1.45 (2 reps) | 10.44 | 2.09 | 4.28 | 7.41 |
| R_13_15cp | 2.19 ± 0.15 | 2.41 ± 0.31 | 2.40 | 1.57 | 1.66 | 4.27 |
| sequence_1_20 (dev. 2) | 2.40 (1 rep.) | 2.32 ± 0.28 | 2.13 | 1.83 | 1.98 | 7.60 |

### Failures

- 1 diverged run in the GNSS study (73 OKVIS runs: G0 1, G1 18, G2 18, G3 6, G4a-c 6, G4 18, G5 6): G4
  sequence_2_11 r3 (section "G4 with 3 repetitions"). Largest causal ATE SE(3) of the others 11.3 m (G2 R_12_10cp r2).
- No global pose (GPS never initialised): G1 sequence_1_19 r1-r3, G1 sequence_1_20 r2-r3, G2 sequence_1_19 r3,
  trials G4b and G4c on both development runs.
- Wrong loop closures: 1 (G1 sequence_2_11 r1), no wrong place.
- Wall time: like C1 (G1 2,073 / 3,682 s per run on set A / B under machine load).

## Map-vote positions as the GPS input (G4, G5)

Brief `data/work/demos/_status/brief_lamaria_votegps.md`. Input: the causal answers of the vote over time
([lamaria_votetime.md](lamaria_votetime.md)): `data/work/demos/lamaria_votetime/runs/V1_gfbc/` =
version 2 (GNSS, facade lines, free space, wall cells; G4), `V1_gfb/` = version 1 (no wall cells; G5). One position
per second in the truth frame (checked on sequence_2_11: the first answer lies within 0.3 m of the first GNSS fix; no
truth read). Height: the height of the kept GNSS fixes, interpolated, vertical sigma 10 m. Back-end options as G1
(robust initialisation, Cauchy loss). The raw fixes are not fed a second time (`vote_prep.py`).

Settings chosen on the development runs only (sequence_2_11, R_11_5cp), rule fixed before the trials
(`vote_select.py`: lowest mean no-alignment error after the final BA, ties within 0.3 m by the causal one):

| Trial | Horizontal sigma | Rate | First answers dropped | No-alignment error after final BA, mean of the 2 runs [m] |
|---|---|---|---|---|
| G4a | 2 m | 1 Hz | no | 4.18 |
| G4b | 2 m | one per 5 s | no | no global pose (never initialised on both runs) |
| G4c | 2 m, 5 m where conf < 0.5 | one per 5 s | first 30 s | no global pose (never initialised on both runs) |

Choice: G4a (frozen in commit e7f62ba7, `scripts/lamaria/vote_choice.json`), then G4 and G5 on all six runs. One
position per 5 s gives too few points to the robust initialisation of the back-end (it fits the last 100 states with
a fix; the yaw test never passes), so the thinning against the correlated vote errors cannot be used with this
back-end. Results: in the tables above.

Caveats:
- Two passes, not strictly causal: the vote uses the C1 causal odometry of an earlier OKVIS run (lamaria_colcfg r1),
  and its facade lines and wall cells use final-map landmarks and final-BA poses of that run.
- One repetition for G4 / G5 (and the trials); the spread of G1 over 3 repetitions is 0.2-1.3 m in the no-alignment
  error after the final BA; G4 against its twin G4a (same settings, other run) 0.3-0.8 m.
- The vote already used the GNSS fixes; G4 / G5 do not feed the raw fixes a second time.
- Development runs: sequence_2_11, R_11_5cp; held out: sequence_1_19, R_12_10cp; test: R_13_15cp, sequence_1_20
  (the groups of the vote study). On the held-out and test runs G4 is better than G1 and G2 in every cell of the no-alignment error after the final
  BA; in the causal no-alignment error it is not (R_13_15cp: G4 6.99 m, G1 5.11 m).

## G4 with 3 repetitions

Repetitions 2 and 3 of G4 on all six runs (2026-12-17, `jobs_p5_g4_r23.txt`; settings and input unchanged, frozen in
e7f62ba7; binary `build/gnss`). The tables of "Results" and the caveat "one repetition" above hold the state after
repetition 1 (copies: `tables_1rep_2026-12-17.md`, `eval_runs_1rep_2026-12-17.csv`); G5 and G3 stay at 1 repetition.
Tables: `scripts/lamaria/g4_reps.py` -> `data/work/demos/lamaria_gnssokvis/g4_reps.md`. Per run: mean ± std over the
repetitions. Per set: mean of the per-run means (so the set A value of C1 differs from the summary above, which takes
the mean over the runs per repetition). Left out: the diverged runs (C1 R_12_10cp r2, G4 sequence_2_11 r3) and, in
the no-alignment error, the runs without a global pose.

**Diverged run: G4 sequence_2_11 r3.** The causal speed exceeds 10 m/s at 170 s and the position leaves the area at
223 s (1,799 tracking failures; 41 loop closures to wrong places follow). The GPS back-end was not initialised at
that time (in r1 and r2 of this run it initialises at 345-360 s, in r3 never), so no GPS residual was in the
estimator when it diverged. This is the second diverged run of configuration C1 in these studies (C1 R_12_10cp r2).
Whether the pending GPS input played a part is not known.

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

Reading:
- After the final BA, G4 is better than G1 beyond the repetition spread on sequence_2_11 and R_13_15cp, better in
  the mean on R_12_10cp and sequence_1_20 (G1: 1 repetition with a global pose), equal on R_11_5cp, and the only one
  of the two with a global pose on sequence_1_19. The first repetition (3.2 /
  1.7 m) was at the good end of the spread; the mean of 3 repetitions is 3.6 / 1.9 m. R_11_5cp r3 has 7.1 m and
  sequence_1_19 r2 4.5 m.
- G4 initialises on every run that did not diverge (17 of 17, after 273-701 s); G1 has no global pose on 5 of 18.
- Online, G4 is not better than G1 on set B. On R_13_15cp the vote positions of version 2 have a heavy tail
  (horizontal RMS 10.1 m at a median near 2 m; `data/work/demos/lamaria_votetime/steps_all.csv.gz`), and the causal
  pose follows part of it (7.3 m against 5.1 m for G1); the final BA removes it (1.75 m).
- The vote positions themselves have a horizontal RMS of 4.9 / 6.8 m over the answered steps (version 2). OKVIS with
  the final BA is below that on every run. The time steps of the two numbers differ (vote: every answered second;
  OKVIS: every frame), so this is a rough comparison.

## Commands

```
data/work/envs/aria/bin/python scripts/lamaria/gnss_prep.py <seq> ...        # pyproj; env -u PYTHONPATH
scripts/lamaria/gnss_chain.sh <jobs file> ...                                 # lines "<seq> <G0|G1|G2> <rep>"
scripts/lamaria/colcfg_eval.py runs --study gnss && scripts/lamaria/colcfg_eval.py table --study gnss
```
