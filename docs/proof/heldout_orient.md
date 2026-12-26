# Held-out test on HeLiPR: rotation of the truth against the Ouster scan frame (2026-12-26)

Protocol: [heldout_protocol.md](heldout_protocol.md), version 1, commit 35916a04 (not changed here). Loader:
[heldout_loader.md](heldout_loader.md), commit e97efef4, section 5 item 1. Data: the sample `sample_Roundabout01`
only (601 scans, 60 s, 490 m). No Town file was read. No method of the benchmark ran. No answer was scored.

Measured: every number below comes from `scripts/proof/heldout_orient.py` on the sample (JSON:
`docs/proof/heldout_orient/sample_Roundabout01.json` and `sample_Roundabout01_check.json`). Taken from documents or
from general knowledge, and marked so: the calibration values (files of the sample) and the sign convention of the
INS attitude.

## 1. Convention

- Truth: T_w_b, the rows of `LiDAR_GT/Ouster_gt.txt` as the loader reads them. Scan frame: s.
- C = R_b_s. With C, T_w_s = T_w_b [C 0; 0 1]: every truth rotation is right-multiplied by C, positions stay.
- Angles: C = Rz(yaw) Ry(pitch) Rx(roll). A positive pitch about y turns x towards -z (nose down).

## 2. How it was measured

Hand-eye from relative motions (`estimate`):

- Odometry in the scan frame: scan-to-scan GICP (small_gicp, voxel 0.25 m, correspondence 1.0 m) for every step
  (i - 1, i), start at identity. Then pairs (i, i + 5) for every even i (0.5 s, about 4 m), started at the composed
  steps and refined by the same GICP. 298 pairs, all kept (converged, angle and step agree with the truth within
  0.5 deg and 0.2 m).
- Straight pairs (truth rotation < 1 deg, step > 2 m; 114 pairs): the unit translation in the scan frame against the
  unit translation in the truth body frame. Gives pitch and yaw. Assumption: no rotation between the two scans, so
  the lever arm does not enter.
- Turn pairs (truth rotation > 4 deg; 15 pairs, all in the block 10-20 s): rotation axis against rotation axis.
  Gives roll and pitch. Assumption: a rigid mount only.
- C: one Kabsch fit of all straight directions and turn axes. Spread: bootstrap (500 draws) and medians per 10 s.

Ground plane (independent second estimate of roll and pitch):

- Every 5th scan (121 scans): a plane fitted in the scan frame (RANSAC on 3-25 m, 0.1 m band, least squares on the
  band) gives the ground normal n_s. The truth gives world up in the body frame, n_b = R_w_b^T e_z.
- Assumption: the road is level around the car, along and across the lane. Variant `ground_grade`: the along-track
  grade of the truth path over +-10 m taken out; this still assumes no cross slope.

Rotation rates: per pair, each component of the truth rotation vector regressed on the GICP component. A rigid
mount gives slope +1 on every axis.

## 3. Results

### 3.1 One constant C (the model asked for)

| Estimate | roll (deg) | pitch (deg) | yaw (deg) |
|---|---|---|---|
| Hand-eye Kabsch, all pairs | -0.80 (sd 8.9) | -4.12 (sd 0.17) | +0.02 (sd 0.19) |
| Straight pairs only, median (p10 / p90) | - | -4.29 (-5.62 / -3.13) | -0.02 (-0.12 / +0.19) |
| Turn axes only, median (p10 / p90) | +4.4 (-41 / +41) | +2.1 (+1.1 / +4.3) | - |
| Ground, level road, median (p10 / p90) | +0.88 (0.13 / 1.94) | -3.85 (-4.91 / -2.99) | - |
| Ground, along-track grade removed | +0.88 (0.12 / 1.95) | -4.04 (-5.89 / -2.95) | - |

sd: bootstrap standard deviation. The pitch agrees between hand-eye and ground (-4.1 and -3.9 / -4.0 deg). Yaw is
zero within 0.2 deg. Roll is not determined by the constant model: the turn axes scatter by +-40 deg.

Per 10 s block (straight pairs: pitch; ground: roll, pitch):

| Block (s) | 0-10 | 10-20 | 20-30 | 30-40 | 40-50 | 50-60 |
|---|---|---|---|---|---|---|
| Hand-eye pitch | -4.16 | -4.18 | -3.85 | -5.37 | -4.51 (3 pairs) | -3.12 |
| Ground pitch (level) | -4.32 | -3.82 | -3.31 | -3.85 | -4.81 | -3.40 |
| Ground roll (level) | 0.38 | 0.78 | 1.82 | 1.70 | 1.34 | 0.23 |

The offset is not constant: the block medians of the pitch range over 2.3 deg, more than the bootstrap spread.

### 3.2 Why it is not constant: the truth pitch moves the wrong way

| Rate slope, truth on GICP (correlation) | x (roll) | y (pitch) | z (yaw) |
|---|---|---|---|
| Stored truth, pairs i, i + 5 | +0.94 (0.90) | **-0.98 (-0.95)** | +1.00 (1.00) |
| Stored truth, steps i - 1, i | +0.87 (0.83) | -0.95 (-0.91) | +1.00 (1.00) |
| Truth with its ZYX pitch negated | +1.04 (0.92) | +0.98 (0.94) | +1.00 (1.00) |

When the scanner pitches up, the truth pitches down by the same amount. Roll and yaw follow the scanner. No rotation,
constant or slowly varying, on the body side or on the world side, turns a rate into its negative on one axis. So
the truth rotation is not a rigid rotation of the scan frame. A constant C removes the mean on the sample; the
difference 2 x (change of the true pitch) stays.

Model "pitch negated" (information only; not an option in `data.py`): replace the truth rotation
Rz(yaw) Ry(pitch) Rx(roll) by Rz(yaw) Ry(-pitch) Rx(roll), then fit a constant C_flip by the same procedure.

| | Constant C | Pitch negated, then C_flip |
|---|---|---|
| roll / pitch / yaw (deg), bootstrap sd | -0.80 / -4.12 / +0.02 (8.9 / 0.17 / 0.19) | +1.72 / +1.64 / +0.01 (1.21 / 0.06 / 0.03) |
| Elevation of straight pairs, sd (deg) | 0.91 | 0.45 |
| Residual after the fit, straight / turns (deg, median) | 0.64 / 19.0 | 0.22 / 3.8 |

### 3.3 Heading

The sample covers headings from 114 deg through 180 deg to -144 deg (3 of 8 bins of 45 deg). A body-side and a
world-side tilt cannot be separated over this range. The rate test of 3.2 does not need a heading range.

### 3.4 Calibration

From the files (doc): `IMU_Ouster_extrinsic.txt` roll / pitch / yaw +0.75 / -0.46 / -1.29 deg, translation
(-0.417, -0.003, 0.300) m; `INS_IMU_extrinsic.txt` a 90 deg yaw swap with +0.41 / +1.08 deg roll / pitch. Measured
against C: the IMU-Ouster rotation is 4.2 deg from C (inverse 4.8 deg). No product of the two files, in either order
and with either inverse, comes closer than 3.8 deg to C once yaw is set aside. The calibration does not explain the
offset, and no constant rotation can explain the mirrored pitch rate.

### 3.5 INS attitude (`Inertial_data/inspva.csv`)

- Truth pitch (ZYX, positive = nose down) = 0.81 x INS pitch + 1.55 deg (correlation 0.80; best at time lag 0).
  Truth roll = 0.93 x INS roll - 0.69 deg (correlation 0.77).
- The scans give the true sign: the travel direction lies 1.05 deg below the scan x axis on a path that climbs
  0.26 deg (truth positions), so the Ouster x axis points 1.3 deg up. The INS pitch is +1.57 deg (median). The truth
  says 2.75 deg nose down.
- Explanation that fits these numbers, not proven: the INS pitch is positive nose up (NovAtel convention, general
  knowledge, not checked in a HeLiPR document here), and the truth carries it as a ZYX pitch, which is positive nose
  down. The offset of 1.55 deg is not explained.

### 3.6 Position (lever arm)

- (R_A - I) t = C t_B - t_A on the 15 turn pairs (only x, y observable). Constant C: t = (-0.26, -0.09) m, but the
  misfit grows (0.083 -> 0.099 m): not usable. Pitch-negated model: t = (-0.02, -0.05) m, misfit 0.057 -> 0.052 m.
- The truth position belongs to the Ouster origin within about 0.1 m horizontally, as far as 15 turn pairs tell. The
  IMU lies 0.42 m from the Ouster in x, so the truth is not the IMU position. Height: not observable.
- The loader check found step lengths of GICP and truth equal within 7 mm (median).

## 4. The sensitive check (`check`)

Fixed procedure (the same for Town01 and Town02; written in the script header):

- Queries: one scan per 10 m of truth path, at most 300 spread evenly. Targets: the scans of the 2 m keyframe list
  whose path position lies 20-60 m before or after the query.
- Points: voxel 0.2 m; query range 3-60 m, targets up to 80 m; all placed with the truth pose of the variant.
- Share: query points within 0.3 m of the joined targets.
- Ground: points within 0.15 m of the scan's own plane (fit on 3-40 m). For each query ground point, the target ground
  points of one target scan within 0.3 m in xy; dz = query z - median target z. Per (query, target) pair the median
  dz. Reported: median |dz| per baseline bin and per range bin of the query point, and the tilt seen by the check
  (slope of the pair dz against the baseline forward and left in the query heading; 0 if the rotation is right).

Results on the sample (47 queries, 1,376 query-target pairs):

| | Stored truth | Truth times C | Pitch negated, times C_flip |
|---|---|---|---|
| Share within 0.3 m, median (p10) | 0.393 (0.309) | 0.816 (0.622) | 0.919 (0.654) |
| median abs dz (m), baseline 20-30 / 30-45 / 45-60 m | 1.77 / 2.68 / 3.76 | 0.24 / 0.33 / 0.47 | 0.10 / 0.15 / 0.22 |
| median abs dz (m), query range 3-10 / 20-30 / 45-60 m | 2.44 / 2.81 / 2.89 | 0.40 / 0.36 / 0.53 | 0.21 / 0.17 / 0.26 |
| Tilt seen, forward / left (deg) | 4.30 / -0.37 | 0.11 / -0.40 | 0.18 / -0.21 |

The height error depends on the baseline between the scans, not on the range of the point: both scans are placed with
the same wrong rotation, so what remains is the baseline turned by the error.
Figure: [heldout_orient_sample_dz.png](../figures/proof/heldout_orient_sample_dz.png) (pair dz against the forward
baseline). C and C_flip are estimated from the same sequence that the check uses; the check uses other data (ground
and scans 20-60 m apart) than the estimate (directions and axes of 0.5 s pairs).

## 5. Ways forward (the author decides; nothing is changed)

A. Protocol as written. The stored rotation goes into maps and labels. On the sample this is a pitch error of 3-5.6
   deg per 10 s block (mean 4.1 deg): ground 3.8 m apart at 45-60 m baseline; at the 2 m keyframe spacing the error
   enters the map as a height error of about 0.07 x range. The session check (5.3) corrects position and heading
   only. The other methods and the baselines see the same truth.

B. One constant rotation C per sequence, estimated by the fixed procedure of section 2 from that sequence's scans and
   truth, logged as a CHOICE before the first Town read; optionally both runs reported (stored truth and truth times
   C). On the sample: share 0.39 -> 0.82, abs dz at 45-60 m 3.76 -> 0.47 m. It leaves the part that changes with the
   true pitch (2 x the change; block medians 3.1-5.4 deg on the sample). On Town routes with more grade change this
   part grows. Code: `HELIPR_ORIENT=1` or `Helipr(orient=True)` in `scripts/lidar_benchmarks/data.py`; off by
   default.

Observation for either choice: the pitch-negated model fits the rates (slopes +1.04 / +0.98 / +1.00) and the check
better (share 0.92, abs dz 0.22 m). It rests on a convention hypothesis (3.5) and has no option in the code. Using it
would be a separate CHOICE.

## 6. Text for a log entry in protocol section 10 (way B; not written into the protocol)

"<date>: CHOICE changed before any Town file was read (section 5, truth). Each truth rotation of Town01 and Town02
is right-multiplied by one constant rotation C per sequence: T_w_s = T_w_b [C 0; 0 1]; positions unchanged. C is
estimated from that sequence's scans and truth only, by `scripts/proof/heldout_orient.py estimate --seq <seq>` at
commit <id>: scan-to-scan GICP (small_gicp, voxel 0.25 m, correspondence 1.0 m, start at identity) for every step,
pairs (i, i + 5) for every even i started at the composed steps and refined by the same GICP; pairs kept if converged
and within 0.5 deg and 0.2 m of the truth relative motion; straight pairs (truth rotation < 1 deg, step > 2 m): unit
translations; turn pairs (truth rotation > 4 deg): rotation axes; C = Kabsch fit of all, equal weights. C is written
to `docs/proof/heldout_orient/<seq>.json` and committed before any method runs; the loader applies it with
`HELIPR_ORIENT=1`. `heldout_orient.py check --seq <seq>` is run with the stored truth and with C and reported in
full. [Headline: truth times C; the stored truth is reported beside it in every table.] or [Both runs reported in
full; headline: the stored truth.] Reason: on the sample the stored rotation differs from the Ouster scan frame by
4.1 deg in pitch (heldout_orient.md). Nothing else changes."

## 7. Code and test

- `scripts/proof/heldout_orient.py`: `estimate`, `check`, `figure`. It refuses Town sequences unless
  `HELDOUT_ORIENT_TOWN_OK=1`. The GICP odometry is cached under
  `data/work/demos/lidar_benchmarks/helipr_orient/<seq>_odo.npz`. Run time on the sample: estimate 5 min, check 5 min.
- `scripts/lidar_benchmarks/data.py`, class `Helipr`: constructor argument `orient` (default from `HELIPR_ORIENT`,
  default off), `orient_C`, and `poses()` applies C only when on. Nothing else changed. `frames()` and its cache stay
  the stored truth.
- `tests/test_helipr_orient.py`: off -> `poses()` bytes equal to `frames()['T']` (the old return value); on -> rotation
  times C, positions and `sampled` unchanged. On the real sample, the new loader with the option off gives the same
  bytes as the loader at e97efef4 (both with fresh caches; 601 poses).

## 8. Open points

- Roll of C on Town: the sample has 15 turn pairs, and the mirrored pitch rate corrupts the turn axes. Town has more
  turns, but the constant-model roll will still mix in the pitch error.
- Whether Town has the same error: unknown until a Town file is read. The rate test of 3.2 settles it per sequence
  from scans and truth alone.
- The INS pitch convention in the HeLiPR documents and toolbox was not checked here.
- The offset of 1.55 deg between truth and INS pitch is not explained.
