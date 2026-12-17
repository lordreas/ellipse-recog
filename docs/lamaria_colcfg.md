# LaMAria: the colleague's OKVIS2-X configuration against ours (scale, local drift, ATE)

Agent "lamaria_colcfg", 2026-12-15/16, branch `lamaria-slam`. Scripts `scripts/lamaria/colcfg_config.py`,
`colcfg_okvis.sh`, `colcfg_chain.sh`, `colcfg_eval.py`; outputs `data/work/demos/lamaria_colcfg/` (r1-r3, eval/,
tables.md, eval_runs.csv). Brief: `data/work/demos/_status/brief_lamaria_colcfg.md`.

## Verdict

- **The online extrinsic calibration removes the scale error of our odometry.** With it (C1, C2) the estimate is
  within about 2% of the true length (path ratio of 60 s windows 0.996-1.016 per set, Sim(3) scale 0.98-1.03); without
  it (C0 ours, C3 his file with calibration off, C4 ours with his IMU values) the estimate is 5-13% too long.
- **His shorter baseline (133.0 against 137.7 mm) is not the cause.** C2 (our extrinsics, calibration on) is as good as
  C1. From both starts OKVIS ends at the same baseline for a run (129-137 mm, spread below 1 mm over the
  repetitions), but this value differs between runs (129.5 mm on R_05_medium, 136.7 mm on sequence_2_11).
- **His IMU values alone do not help.** C4 is as long as C0 or longer (path ratio 1.11 / 1.13 against 1.09 / 1.09) and
  has more drift on set B. His other values without the calibration (C3) help a little (1.06 / 1.05).
- **For our use (aerial work: scale and 60 s drift): C1 or C2.** 60 s drift median 3.2 / 1.5 m (C1) against 4.6 /
  3.2 m (C0); 95% 7.9 / 4.9 m against 11.5 / 8.7 m (set A / set B).
- **For the colleague's SLAM (final ATE):** after his final BA, SE(3) ATE 4.4 / 5.0 m (C1) against 14.8 / 13.7 m
  (C0): the metric trajectory is three times better because the scale is right. With a Sim(3) alignment (scale
  removed) there is no clear winner: C1 2.8 / 3.8 m, C0 3.1 / 2.6 m; C0 stays best on R_05_medium (0.40 m) and, with C4, on R_13_15cp (2.3 m).
- **Recommendation for our LaMAria work from now on: C1** (his file; sequence intrinsics; the three keys the binary
  needs), or the same values with our per-sequence calibration as start (C2) where a calibrated start is wanted.
  C1 is a little better in ATE; C2 had no diverged run (C1: 1 of 27). Both have far fewer wrong closures than C0
  (1 and 2 against 53; his drift budget 1.35% against our 5%).
- **Failures:** C1 R_12_10cp r2 diverged near minute 13 of 16 (no wrong closure before); C3 sequence_2_11 r1 diverged
  after 2 min (then 41 wrong-place closures). The plain means of these cells are not usable; the summary uses the
  median over the repetitions.

## Configurations

| Name | What | Runs |
|---|---|---|
| VIO | ours, loop closures off (row log of `docs/lamaria_slam.md` (branch `lamaria-slam`)) | 5 reps, stored |
| C0 | ours (`okvis_config.py`, mode lc; row lc of `docs/lamaria_slam.md` (branch `lamaria-slam`)) | 5 reps, stored: same binary and mode, reused |
| C1 | the colleague's file (`okvis_colleague_aria.yaml`, unchanged copy) | 3 reps |
| C2 | C1 with our extrinsics (T_b_s of the sequence calibration; on device 1 his commented-out values) | 3 reps |
| C3 | C1 with online calibration off (also in the final BA) | 3 reps |
| C4 | ours with only his IMU values (all imu_parameters of his file, a0 = 0) | 3 reps |

C4 was run because C1-C3 did not fully explain the result: C3 was better than C0 on the 20 Hz runs.

Changes to his file in C1-C3 (`colcfg_config.py`):
- `display_matches: false`.
- Keys the binary needs (it stops without them): `cam_model: pinhole` per camera, `s_a: [1.0, 1.0, 1.0]`,
  `display_topview: false`, `enable_submapping: false`. Not added: `mapping`, `mapping_rectification`,
  `deep_stereo_indices`, `fov_scale` (optional; no stereo rectification is computed, no depth network in the build).
- Intrinsics and image size from the sequence. The training runs use two devices: device 1 (sequence_2_11, R_05_medium,
  R_11_5cp, R_12_10cp, R_01_easy, R_13_15cp) has his values exactly; device 2 (sequence_1_19, R_10_hard,
  sequence_1_20) has other intrinsics and image sizes (780 x 584), so his values cannot be used there. His active
  T_SC are used on both devices (on device 2 they are 2.2-2.5 deg and 3-4 mm from the device's calibration).
- Our differences to his file, as found by the lead and confirmed: extrinsics (0.78 / 0.73 deg, 2.5 / 2.9 mm),
  online calibration, IMU noise values, a0 (ours estimated from quiet windows on 4 of 9 runs, up to 0.57 m/s2),
  front-end thresholds, final BA, iterations, threads, timestamp tolerance, drift budget (1.35% his, 5.0% ours).

Binary: `external/okvis2-x/build/inject/okvis_app_export` (OKVIS commit fb02536f, the binary of `docs/lamaria_slam.md` (branch `lamaria-slam`)),
stock loop closures, no injection. At most 3 runs in parallel. To read the online extrinsics the map is saved
(`final_map.g2o`, FRAME lines -> `extrinsics.txt`, then deleted); values after the final BA where the
configuration has one.

## Metrics

As in `docs/lamaria_slam.md` (branch `lamaria-slam`) (`slam_eval.py`): causal ATE (`causal_trajectory.csv`), final ATE before the final BA
(`final_trajectory.csv`) and after it (`final_ba_trajectory.csv`; equal to final without final BA), SE(3) and
Sim(3) alignment; Sim(3) scale s with truth = s R est + t (s < 1: the estimate is too long). Closure wrong: position
error above 0.5 m (20 Hz runs: also rotation above 2 deg); wrong place: position error above 5 m.
60 s windows (definition of `docs/lamaria_aerial0.md` (branch `lamaria-aerial`)): non-overlapping windows of the causal trajectory, the
estimate aligned by the rigid pose at the window centre, drift = largest distance to the truth in the window. Path
ratio: path length of the estimate / of the truth in the window, both sampled once per second (at frame rate the
jitter of the causal positions adds 5-40%).

## Results

### Summary

Per set, mean over the runs of the median over the repetitions (robust to a diverged run).

| Metric | Set | VIO | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|---|
| Causal ATE Sim(3) [m] | A | 3.98 | 3.50 | 3.38 | 3.88 | 5.33 | 3.30 |
| Causal ATE Sim(3) [m] | B | 4.22 | 3.55 | 3.73 | 4.85 | 5.66 | 4.43 |
| Causal ATE SE(3) [m] | A | 15.43 | 15.19 | 4.52 | 5.15 | 13.61 | 16.83 |
| Causal ATE SE(3) [m] | B | 14.63 | 13.62 | 5.69 | 7.36 | 7.50 | 20.50 |
| Final ATE after final BA, Sim(3) [m] | A | 3.95 | 3.05 | 2.79 | 3.14 | 3.79 | 2.99 |
| Final ATE after final BA, Sim(3) [m] | B | 4.22 | 2.64 | 3.78 | 5.21 | 4.40 | 3.54 |
| Final ATE after final BA, SE(3) [m] | A | 15.42 | 14.81 | 4.39 | 4.53 | 11.92 | 16.61 |
| Final ATE after final BA, SE(3) [m] | B | 14.62 | 13.71 | 4.96 | 7.13 | 7.06 | 21.18 |
| Sim(3) scale, causal | A | 0.900 | 0.897 | 0.980 | 0.978 | 0.934 | 0.896 |
| Sim(3) scale, causal | B | 0.894 | 0.899 | 1.018 | 1.029 | 0.966 | 0.858 |
| Path ratio est./truth, 60 s windows | A | 1.096 | 1.093 | 1.016 | 1.011 | 1.059 | 1.109 |
| Path ratio est./truth, 60 s windows | B | 1.095 | 1.093 | 0.996 | 0.998 | 1.046 | 1.127 |
| 60 s drift, median [m] | A | 4.34 | 4.56 | 3.23 | 3.43 | 5.23 | 5.04 |
| 60 s drift, median [m] | B | 3.33 | 3.19 | 1.52 | 1.52 | 3.04 | 4.86 |
| 60 s drift, 95% [m] | A | 11.15 | 11.50 | 7.95 | 7.26 | 10.66 | 10.24 |
| 60 s drift, 95% [m] | B | 8.34 | 8.67 | 4.88 | 5.47 | 6.95 | 12.44 |
| Wall time [s] | A | 2142 | 2290 | 1628 | 1632 | 917 | 1420 |
| Wall time [s] | B | 3008 | 3105 | 2065 | 2072 | 1301 | 2008 |

#### Path length ratio estimate / truth in 60 s windows (1 s samples), median per run

| Run | VIO | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|
| sequence_2_11 | 1.019 ± 0.003 | 1.020 ± 0.003 | 0.991 ± 0.003 | 0.995 ± 0.006 | 642.802 ± 1111.731 | 0.987 ± 0.002 |
| R_05_medium | 1.063 ± 0.015 | 1.049 ± 0.007 | 1.015 ± 0.001 | 1.007 ± 0.004 | 1.026 ± 0.013 | 1.039 ± 0.005 |
| R_11_5cp | 1.144 ± 0.010 | 1.146 ± 0.008 | 1.026 ± 0.010 | 1.012 ± 0.005 | 1.126 ± 0.020 | 1.179 ± 0.006 |
| R_12_10cp | 1.126 ± 0.008 | 1.121 ± 0.009 | 1.037 ± 0.010 | 1.026 ± 0.008 | 1.107 ± 0.015 | 1.137 ± 0.001 |
| sequence_1_19 (dev. 2) | 1.131 ± 0.002 | 1.137 ± 0.004 | 1.009 ± 0.002 | 1.018 ± 0.001 | 1.105 ± 0.008 | 1.200 ± 0.007 |
| **set A, mean of the run means** | 1.097 | 1.095 | 1.015 | 1.012 | 129.433 | 1.109 |
| R_01_easy | 1.048 ± 0.002 | 1.046 ± 0.002 | 0.988 ± 0.003 | 0.996 ± 0.003 | 0.988 ± 0.000 | 1.055 ± 0.001 |
| R_10_hard (dev. 2) | 1.095 ± 0.016 | 1.085 ± 0.014 | 0.980 ± 0.006 | 0.986 ± 0.010 | 1.016 ± 0.005 | 1.127 ± 0.011 |
| R_13_15cp | 1.100 ± 0.002 | 1.102 ± 0.004 | 1.011 ± 0.010 | 0.995 ± 0.005 | 1.079 ± 0.002 | 1.135 ± 0.010 |
| sequence_1_20 (dev. 2) | 1.136 ± 0.004 | 1.140 ± 0.003 | 1.006 ± 0.003 | 1.011 ± 0.001 | 1.099 ± 0.002 | 1.202 ± 0.002 |
| **set B, mean of the run means** | 1.094 | 1.093 | 0.996 | 0.997 | 1.046 | 1.130 |

#### Drift of 60 s windows, median per run [m]

| Run | VIO | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|
| sequence_2_11 | 1.80 ± 0.22 | 2.68 ± 0.15 | 3.40 ± 0.35 | 3.40 ± 0.39 | 23203.34 ± 40182.64 | 2.53 ± 0.12 |
| R_05_medium | 3.58 ± 0.19 | 2.85 ± 0.23 | 3.52 ± 0.07 | 3.77 ± 1.03 | 3.97 ± 0.52 | 2.76 ± 0.26 |
| R_11_5cp | 4.16 ± 0.63 | 4.95 ± 1.08 | 3.20 ± 0.39 | 3.79 ± 0.74 | 5.55 ± 0.54 | 4.22 ± 0.57 |
| R_12_10cp | 6.03 ± 0.73 | 5.42 ± 0.53 | 4.31 ± 0.83 | 3.86 ± 0.06 | 6.54 ± 0.47 | 6.62 ± 0.92 |
| sequence_1_19 (dev. 2) | 6.61 ± 0.12 | 6.68 ± 0.28 | 2.21 ± 0.31 | 2.48 ± 0.03 | 5.71 ± 0.28 | 9.22 ± 0.41 |
| **set A, mean of the run means** | 4.43 | 4.51 | 3.33 | 3.46 | 4645.02 | 5.07 |
| R_01_easy | 1.27 ± 0.11 | 1.24 ± 0.10 | 0.78 ± 0.07 | 0.72 ± 0.11 | 0.80 ± 0.09 | 1.46 ± 0.08 |
| R_10_hard (dev. 2) | 4.29 ± 0.89 | 3.62 ± 0.54 | 2.51 ± 0.20 | 2.31 ± 0.48 | 3.81 ± 0.25 | 5.86 ± 0.74 |
| R_13_15cp | 2.86 ± 0.10 | 2.97 ± 0.14 | 1.47 ± 0.24 | 1.50 ± 0.29 | 3.00 ± 0.06 | 3.92 ± 0.03 |
| sequence_1_20 (dev. 2) | 4.94 ± 0.05 | 5.03 ± 0.11 | 1.44 ± 0.17 | 1.44 ± 0.14 | 4.51 ± 0.04 | 8.05 ± 0.50 |
| **set B, mean of the run means** | 3.34 | 3.22 | 1.55 | 1.49 | 3.03 | 4.82 |

#### Final ATE after final BA, Sim(3) [m]

| Run | VIO | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|
| sequence_2_11 | 7.22 ± 1.68 | 5.48 ± 0.74 | 4.35 ± 0.36 | 5.48 ± 0.28 | 21.04 ± 27.15 | 6.34 ± 0.70 |
| R_05_medium | 4.07 ± 0.43 | 0.40 ± 0.10 | 1.65 ± 0.40 | 1.62 ± 0.89 | 1.77 ± 0.48 | 0.56 ± 0.11 |
| R_11_5cp | 2.61 ± 0.82 | 2.11 ± 1.00 | 1.13 ± 0.45 | 1.02 ± 0.25 | 1.75 ± 0.51 | 1.77 ± 0.41 |
| R_12_10cp | 4.34 ± 0.58 | 4.82 ± 0.89 | 58.40 ± 93.25 | 4.61 ± 1.24 | 6.71 ± 2.23 | 4.05 ± 0.32 |
| sequence_1_19 (dev. 2) | 1.86 ± 0.36 | 1.97 ± 0.20 | 1.92 ± 0.89 | 3.02 ± 0.75 | 3.19 ± 0.89 | 1.91 ± 0.38 |
| **set A, mean of the run means** | 4.02 | 2.96 | 13.49 | 3.15 | 6.89 | 2.93 |
| R_01_easy | 0.23 ± 0.04 | 0.08 ± 0.00 | 0.02 ± 0.00 | 0.03 ± 0.00 | 0.02 ± 0.00 | 0.10 ± 0.02 |
| R_10_hard (dev. 2) | 5.78 ± 0.93 | 6.46 ± 1.45 | 6.92 ± 0.94 | 8.43 ± 0.73 | 4.72 ± 2.21 | 8.18 ± 0.44 |
| R_13_15cp | 8.41 ± 0.90 | 2.32 ± 0.32 | 6.94 ± 1.97 | 8.29 ± 1.01 | 8.97 ± 0.77 | 2.25 ± 0.30 |
| sequence_1_20 (dev. 2) | 3.01 ± 1.53 | 2.68 ± 1.30 | 2.37 ± 0.13 | 3.41 ± 1.64 | 5.14 ± 0.70 | 3.67 ± 0.54 |
| **set B, mean of the run means** | 4.36 | 2.89 | 4.06 | 5.04 | 4.71 | 3.55 |

Wall time: C1 and C2 are faster than C0 on most runs (cause not measured; fewer closures and other front-end thresholds);
R_13_15cp and sequence_1_19 vary strongly with the machine load (C1: 6,562 +- 3,570 s on R_13_15cp).

### Closures (mean applied per repetition / wrong / wrong place, totals over the repetitions)

Drift budget: C0 and C4 5.0%, C1-C3 1.35% (his value, kept as the brief says). Totals: C0 3,725 applied in 45 runs,
53 wrong, 0 wrong place; C1 1,422 in 27, 1, 0; C2 1,452, 2, 0; C3 1,096, 44, 41 (all in the diverged run); C4 2,045, 31, 0.

| Run | VIO | C0 | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|---|
| sequence_2_11 | 0.0 / 0 / 0 | 165.8 / 6 / 0 | 57.0 / 0 / 0 | 59.3 / 0 / 0 | 49.3 / 42 / 41 | 133.7 / 8 / 0 |
| R_05_medium | 0.0 / 0 / 0 | 61.6 / 4 / 0 | 35.7 / 0 / 0 | 32.0 / 1 / 0 | 31.7 / 0 / 0 | 57.0 / 4 / 0 |
| R_11_5cp | 0.0 / 0 / 0 | 81.8 / 1 / 0 | 66.7 / 0 / 0 | 73.3 / 0 / 0 | 69.7 / 0 / 0 | 76.3 / 0 / 0 |
| R_12_10cp | 0.0 / 0 / 0 | 73.6 / 3 / 0 | 44.7 / 0 / 0 | 45.7 / 0 / 0 | 44.7 / 0 / 0 | 69.3 / 0 / 0 |
| sequence_1_19 | 0.0 / 0 / 0 | 80.6 / 10 / 0 | 58.0 / 1 / 0 | 64.3 / 0 / 0 | 20.3 / 0 / 0 | 80.0 / 4 / 0 |
| R_01_easy | 0.0 / 0 / 0 | 24.0 / 0 / 0 | 24.0 / 0 / 0 | 22.0 / 0 / 0 | 22.3 / 2 / 0 | 22.7 / 2 / 0 |
| R_10_hard | 0.0 / 0 / 0 | 17.4 / 4 / 0 | 8.7 / 0 / 0 | 7.0 / 0 / 0 | 1.3 / 0 / 0 | 23.3 / 2 / 0 |
| R_13_15cp | 0.0 / 0 / 0 | 150.0 / 2 / 0 | 105.0 / 0 / 0 | 111.7 / 0 / 0 | 100.3 / 0 / 0 | 139.0 / 1 / 0 |
| sequence_1_20 | 0.0 / 0 / 0 | 90.2 / 23 / 0 | 74.3 / 0 / 0 | 68.7 / 1 / 0 | 25.7 / 0 / 0 | 80.3 / 10 / 0 |

### Online extrinsics (C1, C2; end of the run, after the final BA)

| Run | Cfg | Baseline est. [mm] (configured) | cam0 rot. change [deg] | cam1 rot. change [deg] | cam0 transl. change [mm] | cam1 transl. change [mm] | rel. rotation change [deg] |
|---|---|---|---|---|---|---|---|
| sequence_2_11 | C1 | 136.6 ± 0.2 (133.0) | 0.38 ± 0.00 | 0.37 ± 0.01 | 8.9 ± 0.9 | 8.3 ± 1.0 | 0.16 ± 0.00 |
| sequence_2_11 | C2 | 136.7 ± 0.2 (137.7) | 0.48 ± 0.00 | 0.56 ± 0.01 | 6.5 ± 0.8 | 8.0 ± 0.9 | 0.10 ± 0.00 |
| R_05_medium | C1 | 129.5 ± 0.4 (133.0) | 0.28 ± 0.01 | 0.25 ± 0.01 | 16.7 ± 2.7 | 15.5 ± 3.2 | 0.05 ± 0.00 |
| R_05_medium | C2 | 129.6 ± 0.2 (137.7) | 0.65 ± 0.01 | 0.65 ± 0.01 | 16.4 ± 1.6 | 15.5 ± 1.0 | 0.04 ± 0.00 |
| R_11_5cp | C1 | 134.6 ± 0.1 (133.0) | 0.12 ± 0.01 | 0.33 ± 0.01 | 4.3 ± 0.3 | 5.3 ± 0.4 | 0.28 ± 0.00 |
| R_11_5cp | C2 | 134.6 ± 0.1 (137.7) | 0.71 ± 0.01 | 0.41 ± 0.01 | 4.4 ± 0.5 | 5.6 ± 0.4 | 0.34 ± 0.01 |
| R_12_10cp | C1 | 133.8 ± 0.2 (133.0) | 0.10 ± 0.01 | 0.30 ± 0.01 | 8.0 ± 1.5 | 8.5 ± 1.4 | 0.22 ± 0.01 |
| R_12_10cp | C2 | 134.1 ± 0.1 (137.7) | 0.70 ± 0.00 | 0.44 ± 0.01 | 7.2 ± 0.4 | 8.3 ± 0.2 | 0.30 ± 0.01 |
| sequence_1_19 | C1 | 135.8 ± 0.3 (133.0) | 2.19 ± 0.00 | 2.16 ± 0.00 | 2.2 ± 0.3 | 5.5 ± 0.9 | 0.30 ± 0.00 |
| sequence_1_19 | C2 | 135.9 ± 0.0 (137.6) | 0.92 ± 0.00 | 0.28 ± 0.00 | 4.4 ± 0.6 | 3.7 ± 0.3 | 0.66 ± 0.00 |
| R_01_easy | C1 | 132.0 ± 0.5 (133.0) | 0.08 ± 0.01 | 0.07 ± 0.01 | 8.7 ± 4.0 | 8.2 ± 3.8 | 0.03 ± 0.01 |
| R_01_easy | C2 | 132.5 ± 1.0 (137.7) | 0.71 ± 0.05 | 0.67 ± 0.05 | 10.5 ± 1.2 | 8.3 ± 1.6 | 0.07 ± 0.01 |
| R_10_hard | C1 | 134.4 ± 0.5 (133.0) | 2.22 ± 0.00 | 2.22 ± 0.01 | 7.5 ± 0.6 | 3.2 ± 0.5 | 0.12 ± 0.00 |
| R_10_hard | C2 | 134.5 ± 0.2 (137.6) | 0.59 ± 0.00 | 0.27 ± 0.01 | 4.6 ± 0.2 | 4.5 ± 0.2 | 0.54 ± 0.00 |
| R_13_15cp | C1 | 134.6 ± 0.1 (133.0) | 0.11 ± 0.01 | 0.31 ± 0.01 | 5.8 ± 0.2 | 6.4 ± 0.2 | 0.26 ± 0.01 |
| R_13_15cp | C2 | 134.7 ± 0.1 (137.7) | 0.72 ± 0.00 | 0.44 ± 0.00 | 5.2 ± 0.2 | 5.7 ± 0.2 | 0.33 ± 0.00 |
| sequence_1_20 | C1 | 135.9 ± 0.1 (133.0) | 2.19 ± 0.00 | 2.15 ± 0.01 | 1.9 ± 0.6 | 6.3 ± 0.7 | 0.31 ± 0.00 |
| sequence_1_20 | C2 | 136.2 ± 0.2 (137.6) | 0.92 ± 0.00 | 0.29 ± 0.00 | 4.1 ± 0.3 | 4.1 ± 0.1 | 0.64 ± 0.00 |

- The baseline converges to the same value from both starts (C1 133.0 mm, C2 137.7 mm), per run within 1 mm; the
  value depends on the run (129.5-136.7 mm). Rotation of cam0 / cam1: on device 1 about 0.1-0.4 deg from his values
  and 0.5-0.7 deg from ours; on device 2 OKVIS moves his values by 2.2 deg (towards the device calibration).
  Translation of each camera moves 2-17 mm (prior sigma 1 mm), the largest on the short runs R_05_medium and
  R_01_easy; the relative rotation of the two cameras changes by 0.03-0.66 deg.
- Over the repetitions the estimates agree (std 0.0-0.05 deg, 0.1-1.0 mm in the baseline).

## Deviations from the brief

- Device 2: his intrinsics and image sizes do not fit (other device); the sequence values are used, his T_SC kept.
- C0 and VIO: the 5 stored repetitions of `docs/lamaria_slam.md` (branch `lamaria-slam`) (same binary, same mode), not 3 new ones.
- Order of the runs changed on the lead's request (rep 1 of C1, C2 first). A reboot at 17:01 killed 3 runs (rerun).
  A transient PNG read error killed C4 r3 sequence_1_19 after 96 s (file reads fine; rerun).
- Summary values are the mean over the runs of the median over the repetitions, because of the two diverged runs;
  the full tables with mean +- std are in `data/work/demos/lamaria_colcfg/tables.md`.
- C4 was run (C1-C3 did not separate the IMU values from the rest).

## Commands

```
scripts/lamaria/colcfg_config.py <seq> <C1|C2|C3|C4> --out okvis.yaml
scripts/lamaria/colcfg_chain.sh <jobs file> ...              # lines "<seq> <cfg> <rep>", 3 in parallel, then evaluation
scripts/lamaria/colcfg_eval.py runs && scripts/lamaria/colcfg_eval.py table
```
