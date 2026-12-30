# Truth check by scan registration: NCLT and the Road Trip summer loops (2026-12-29)

**Status.** Evaluation of the ground truth only. No method ran; no stored answer, threshold or row changed; nothing
under `src/` changed. Branch `exp/truth-check` (from `devel` a638cd42). Commands:

    env -u PYTHONPATH uv run python scripts/proof/truth_check.py plan   # seeded query lists (and plan --only mulran)
    NP=4 TH=2 scripts/proof/truth_check_chain.sh nclt rt_l0718 rt_l0806                    # samples
    NP=8 TH=1 scripts/proof/truth_check_chain.sh mulran_DCC02 mulran_Riverside02 mulran_Sejong02 full_rt_l0806 full_rt_l0718
    env -u PYTHONPATH uv run python scripts/proof/truth_check_report.py   # tables, figures (--export: truth files)

    scripts/proof/truth_full_chain.sh    # full corrections: both Road Trip loops, then the six NCLT sessions (2026-12-30)

The full corrections of both Road Trip loops and of the six NCLT test sessions are done (section 6, 2026-12-30). The stored rows scored with the full corrected truth: [final_rescored.md](final_rescored.md).

Code: [truth_check.py](../../scripts/proof/truth_check.py)
(sample, registration), [truth_check_report.py](../../scripts/proof/truth_check_report.py) (tables, figures, export),
[truth_check_chain.sh](../../scripts/proof/truth_check_chain.sh). Registrations, scan cache, tables
(`report/tables.md`, `report/summary.json`): `/media/leonard/T9/ellipse-recog/truth_check_20261229/`.

**Why this check.** The paper must say how the truth was corrected and why this is legitimate. The argument: register
the query scan to the map scans, starting from the stored truth only, and compare how well the scans fit at three
poses: the stored truth, the registered pose, and our answer. Our answer is never an input of the registration.

## Answer

- **NCLT** (sample of 1,521 queries, 1,281 corrected). The stored truth is off in rotation, not our pose. On the 247
  corrected answers of ours outside tolerance the fitness is 0.77 at the stored truth, 0.97 at the registered pose
  and 0.97 at our answer. The stored truth is 4.1 deg in tilt and 3.7 deg in yaw (medians) from the registered pose;
  our answer is 0.89 deg from it. The offset is not smooth along the path (ratio 0.93): it changes from scan to scan
  and grows with the turn rate. On drive 2012-11-16 (205 of the 247) the sample fits a time offset of 0.31 s between
  scan and stored pose (correlation 0.70; other drives 0.03-0.05 s); on all corrected queries of the drive the full
  correction gives 0.157 s (section 6.3). **233 of the 268** answers of ours outside tolerance are
  inside tolerance of the registered pose (with F: 223 of 250); 21 have no corrected truth, 14 stay outside.
  BEVPlace++: 188 of its 364 move inside.
- **Road Trip summer loops** (samples of 900 per loop, 99.3% corrected). The stored truth is off by about 2 m in
  height (either sign) and about 1 m horizontally on stretches of single drives; the rotation agrees (0.03 deg).
  Fitness on the answers of ours outside tolerance: 0.46 / 0.95 / 0.95 (loop 2025-07-18) and 0.25 / 0.85 / 0.85
  (loop 2025-08-06) at stored truth / registered pose / our answer. The offset is smooth along the path
  (ratio 0.01-0.02). **All 1,196 corrected sampled answers outside tolerance** are inside tolerance of the
  registered pose; none of the answers inside tolerance leaves it. With several query drives per map drive the
  evidence also shows which drive is off: mostly single query drives, on 4 stretches the map drive.
- **Full correction of the two loops** (every own query, 20,747; 2026-12-29/30): coverage 99.6% (loop 2025-07-18)
  and 99.1% (loop 2025-08-06). Fitness (median, corrected queries) at the stored truth / corrected truth: 0.823 /
  0.944 and 0.816 / 0.857. Of the answers of ours (two tests) outside tolerance of the stored truth, 1,390 of 1,390
  and 1,155 of 1,156 corrected ones are inside tolerance of the registered pose; of those inside, 0 of 9,075 and 1 of
  8,272 leave. Truth files: `truth_fix/truth/rt_l0718.parquet`, `rt_l0806.parquet`.
- **Full correction of NCLT** (every own query of the six test sessions, 27,970): coverage 87.0% (79.6-91.5% per
  session). Fitness (median, corrected queries) at the stored truth / corrected truth: 0.930-0.980 / 0.947-0.992 per
  session; drive 2012-11-16 0.942 / 0.977 (10% quantile 0.785 / 0.923). The sample result holds on every query: 233
  of the 268 answers of ours outside tolerance move inside; of the 19,452 corrected answers inside tolerance, 17
  leave. Time offset of 2012-11-16 on all its queries: 0.157 s (correlation 0.48; other drives 0.031-0.038 s).
- **MulRan control**: the same code on 900 answers of ours reproduces the existing corrected truth to 0.000 m
  (median; maximum 0.041 m). Paper table: section 8.

## 1. Terms

- **Stored truth**: the truth of every stored row (NCLT: `data.Nclt.poses`, the pose of the IMU-levelled z-up scan
  frame; Road Trip: Applanix `gt_T_map_lidar` of each scan).
- **Registered pose**: the pose of the query scan found by the registration of section 2. **Corrected truth**: the
  registered pose where the quality test passes; else the query has no corrected truth.
- **Inside tolerance**: within 2 m (3-D position) and 5 deg (full 3-D angle) of a reference pose. **Outside
  tolerance**: every other answer (near: up to 15 m; wrong: beyond 15 m). The stored rows label against the stored
  truth; this document also tests every answer against the registered pose.
- **Fitness**: share of the query points (0.25 m voxels) with a map point within 0.5 m. **Inlier RMSE**: root mean
  square distance of those points (m).
- **Offset**: registered pose minus stored truth. Translation in the world frame (horizontal, height). Rotation
  R = R_stored^T R_registered, split into **yaw** (about the vertical axis of the stored frame), **roll**, **pitch**
  and **tilt** (angle between the two vertical axes).
- **Smoothness ratio**: median change of the offset between neighbouring corrected queries of one drive (at most
  L m apart along the path; L = 10 m for the samples, 5 m where every query was registered) divided by the median
  change between random pairs of corrected queries of the same drive. Translation: length of the change of the
  offset vector; rotation: angle between the two offset rotations. Near 0: the offset is a smooth field along the
  path (an error of a truth that drifts slowly). Near 1: the offset has no relation to the place (noise of the
  registration, or an error of single scans).
- **Map session**: NCLT 2012-01-15; Road Trip loop 2025-07-18: drive 2025-07-18-10-00; loop 2025-08-06: drive
  2025-08-06-06-33. The same map sessions as in the stored rows.

## 2. Procedure

The procedure of [truth_corrected.md](truth_corrected.md) section 2 (MulRan), with the changes listed below.

- **Local map**: map-session keyframes (one per 2 m of path) within 30 m (horizontal) of the stored query truth,
  each placed with the map session's stored truth, merged, cut to 80 m around the stored truth, 0.25 m voxels.
  Query: the scan as the methods read it (NCLT: levelled z-up frame; Road Trip: deskewed lidar frame; points within
  1 m removed), 0.25 m voxels.
- **Start (a)**: the stored truth. **Start (b)**: grid search around the stored truth: query shifted on a 0.5 m
  grid within +-12 m, heading -2 / 0 / +2 deg, score = share of the query points (0.5 m voxels, ground left out) in
  an occupied 0.5 m map voxel (grown by one voxel in x and y).
- **GICP** (small_gicp), three stages: voxels 1.0 / 0.5 / 0.25 m, correspondences within 5 / 2 / 1 m, 40 / 30 / 30
  iterations, from both starts. Registered pose = the end pose with the higher fitness.
- **Quality test** (all must hold): both starts end within 0.5 m and 1 deg; fitness >= 0.5; a map keyframe within
  15 m of the registered position. Thresholds of the MulRan correction, not changed.
- **No method's answer is used.** Both starts come from the stored truth. The answers of ours and of BEVPlace++ only
  give two more poses at which the fitness is measured, and they are compared with the registered pose afterwards.

**Changes against truth_corrected.md** (all of them):

1. Ground left out in the grid score: points more than 0.7 m above the ground height of the scan (5 % quantile of
   the heights of the points 3-20 m away), instead of "points above 1.2 m below the sensor". Reason: the sensor
   height differs (NCLT: the body frame lies near the ground; Road Trip: roof, about 2.2 m). For a 1.9 m sensor
   (MulRan) both rules keep the same points. The grid search only gives start (b).
2. Fitness and inlier RMSE also at our answer and at the BEVPlace++ answer (NCLT); inlier RMSE added.
3. Samples instead of every query (NCLT, Road Trip samples), seeded (seed 20261229). The full Road Trip correction
   (section 6) registers every own query of both loops.
4. Rotation offset split into yaw, roll, pitch and tilt.
5. Road Trip map keyframes: the 2 m keyframes of the stored map (`landmarks.npz`, poses checked equal, 0.0 m);
   NCLT: `Nclt.sampled(2012-01-15, 2 m)`.
6. Threads: 4 processes x 2 GICP threads (samples), 8 x 1 (MulRan control, full Road Trip). Same results up to
   floating-point order.

**MulRan control.** To fill the column "fitness at our answer" of the paper table for MulRan, the same code
registered a seeded sample of 300 answers of ours (single scan, two tests, any label) per MulRan sequence (seed
20261230). Its registered poses are compared with the existing corrected truth in section 7.

## 3. Samples

| Set | Queries | Selection |
|---|---|---|
| NCLT, six test sessions against 2012-01-15 | 1,521 | all 268 answers of ours outside tolerance (single scan, two tests, `ours_uf`); 500 answers of ours inside tolerance; 500 queries without answer of ours; all 364 answers of BEVPlace++ outside tolerance (overlaps) |
| Road Trip loop 2025-07-18 | 900 | 600 of the 1,404 answers of ours outside tolerance; 300 of the 9,108 inside |
| Road Trip loop 2025-08-06 | 900 | 600 of the 1,157 answers of ours outside tolerance (1,153 same direction, 4 opposite); 300 of the 8,355 inside |

The NCLT row with F (`ours_uf3`) has 250 of the 268 answers outside tolerance; they are counted apart in section 4.

## 4. NCLT

### 4.1 Quality test

| Queries | n | Corrected | Starts disagree | Low fitness | No map keyframe within 15 m of the registration | No map keyframe within 30 m of the stored truth |
|---|---|---|---|---|---|---|
| all of the sample | 1,521 | 1,281 (84.2%) | 109 | 7 | 40 | 84 |
| answers of ours outside tolerance | 268 | 247 (92.2%) | 20 | 0 | 1 | 0 |
| answers of ours inside tolerance | 500 | 454 (90.8%) | 45 | 0 | 1 | 0 |
| queries without answer of ours | 500 | 346 (69.2%) | 25 | 7 | 38 | 84 |
| answers of BEVPlace++ outside tolerance | 364 | 340 (93.4%) | 24 | 0 | 0 | 0 |

- Most rejections where the starts disagree differ in rotation only (1.1-1.9 deg, position within 0.5 m). The
  NCLT scans (Velodyne HDL-32) constrain the rotation less than the MulRan and Road Trip scans.
- The 124 queries without a map keyframe near them are parts of the campus the map session did not drive; ours
  answered 2 of them.

### 4.2 Fitness at the three poses (corrected queries)

| Queries | Answer of | n | Fitness: stored truth / registered pose / answer | Inlier RMSE (m): stored truth / registered pose / answer |
|---|---|---|---|---|
| answers of ours outside tolerance | ours | 247 | 0.766 / 0.973 / 0.969 | 0.225 / 0.161 / 0.164 |
| answers of ours inside tolerance | ours | 454 | 0.966 / 0.982 / 0.981 | 0.174 / 0.158 / 0.160 |
| queries without answer of ours | - | 346 | 0.937 / 0.959 / - | 0.190 / 0.172 / - |
| answers of BEVPlace++ outside tolerance | BEVPlace++ | 340 | 0.886 / 0.967 / 0.857 | 0.207 / 0.172 / 0.211 |
| answers of BEVPlace++ outside tolerance | ours (where ours answered) | 262 | 0.884 / 0.970 / 0.967 | 0.208 / 0.168 / 0.170 |
| answers of ours outside tolerance | BEVPlace++ (where it answered) | 181 | 0.777 / 0.977 / 0.914 | 0.221 / 0.158 / 0.195 |

- On the 247 answers of ours outside tolerance the scans fit badly at the stored truth (0.77) and well at the
  registered pose (0.97) and at our answer (0.97). Our answer fits as well as the registered pose.
- BEVPlace++ fits less well at its own answer (0.86-0.91) than at the registered pose. Its pose takes height,
  roll and pitch from the map keyframe and x, y, yaw from a BEV image, so it is coarser.

### 4.3 Offset registered minus stored truth

| Queries | n | Horizontal median / 90% (m) | abs(height) median / 90% (m) | abs(yaw) median (deg) | Tilt median / 90% (deg) | Roll median (deg) | Pitch median (deg) |
|---|---|---|---|---|---|---|---|
| all corrected | 1,281 | 0.13 / 0.42 | 0.06 / 0.17 | 0.90 | 1.37 / 4.36 | 0.34 | 0.65 |
| answers of ours outside tolerance | 247 | 0.26 / 1.04 | 0.09 / 0.31 | 3.74 | 4.07 / 7.07 | 0.48 | 1.27 |
| answers of ours inside tolerance | 454 | 0.12 / 0.26 | 0.04 / 0.12 | 0.68 | 1.15 / 2.39 | 0.32 | 0.66 |
| drive 2012-02-04 | 161 | 0.11 / 0.26 | 0.04 / 0.12 | 0.73 | 1.22 / 2.68 | 0.49 | 0.63 |
| drive 2012-03-17 | 171 | 0.10 / 0.24 | 0.05 / 0.15 | 0.90 | 1.40 / 3.15 | 0.27 | 0.65 |
| drive 2012-06-15 | 129 | 0.13 / 0.28 | 0.05 / 0.12 | 0.61 | 1.04 / 2.06 | 0.27 | 0.61 |
| drive 2012-09-28 | 216 | 0.11 / 0.25 | 0.06 / 0.13 | 0.65 | 1.15 / 2.31 | 0.33 | 0.63 |
| drive 2012-11-16 | 409 | 0.20 / 0.65 | 0.08 / 0.27 | 2.69 | 2.48 / 6.50 | 0.25 | 0.64 |
| drive 2013-02-23 | 195 | 0.13 / 0.69 | 0.05 / 0.13 | 0.57 | 1.15 / 2.56 | 0.51 | 0.74 |

- The NCLT truth is good in position (horizontal offset 0.13 m median) and off in rotation. The rotation offset is
  large on one drive: 2012-11-16 (abs(yaw) 2.69 deg, tilt 2.48 deg median). 205 of the 247 corrected answers of ours
  outside tolerance are on this drive.
- A pitch offset of 0.6-0.7 deg is the same in all six drives (also for the answers inside tolerance). It is common
  to every query session against the one map session, so it belongs to the map session or to the procedure, not to
  one query drive. It is far below the 5 deg limit.

**Error parts of the 247 answers of ours outside tolerance:**

| Against | Position error median / 90% (m) | 3-D angle median / 90% (deg) | Tilt part median / 90% (deg) | abs(yaw) part median / 90% (deg) |
|---|---|---|---|---|
| stored truth | 0.32 / 1.54 | 5.96 / 8.65 | 4.05 / 6.77 | 4.20 / 7.12 |
| registered pose | 0.20 / 0.57 | 0.89 / 2.10 | 0.61 / 1.70 | 0.37 / 1.35 |

The question was: is the stored truth tilted, or our pose? Answer: the stored truth. Our pose is within 0.89 deg
(median) of the registered pose; the stored truth is 5.96 deg from our pose and about 4 deg in tilt and 4 deg in
yaw from the registered pose. Our pose is not tilted against the scan geometry.

### 4.4 Smooth or random? A time offset on drive 2012-11-16

Sample of section 3 (1,521 queries; full set: section 6.3). Smoothness ratio of the NCLT offsets (pairs of neighbours within 10 m, 590 pairs): translation 0.74, rotation 0.93.
The rotation offset is not a smooth field along the path; it changes from scan to scan. It is not registration noise
either: it depends on the motion. The yaw offset grows with the turn rate of the stored truth:

| Drive | Corrected queries | Fit of yaw offset on turn rate: slope (s) | Correlation |
|---|---|---|---|
| 2012-02-04 | 161 | 0.042 | 0.21 |
| 2012-03-17 | 171 | 0.045 | 0.21 |
| 2012-06-15 | 129 | 0.029 | 0.22 |
| 2012-09-28 | 216 | 0.054 | 0.26 |
| **2012-11-16** | 409 | **0.313** | **0.70** |
| 2013-02-23 | 195 | 0.036 | 0.12 |

| Turn rate (deg/s) | Corrected queries, all drives | abs(yaw) offset median (deg) | Tilt offset median (deg) | Of them on 2012-11-16 | abs(yaw) offset median (deg) | Tilt offset median (deg) |
|---|---|---|---|---|---|---|
| 0-2 | 390 | 0.75 | 1.25 | 100 | 1.38 | 2.25 |
| 2-5 | 416 | 0.82 | 1.31 | 114 | 2.15 | 2.48 |
| 5-10 | 314 | 1.14 | 1.49 | 105 | 3.63 | 2.42 |
| 10-20 | 146 | 2.31 | 1.93 | 83 | 4.54 | 2.75 |
| 20-50 | 15 | 2.97 | 1.00 | 7 | 8.12 | 1.88 |

![NCLT yaw offset against turn rate](figs/truth_check_nclt_yaw.png)

- Slope = time offset: the registered heading equals the stored heading 0.31 s later. These values hold for the
  sample of section 3 (409 corrected queries of 2012-11-16, biased to answers outside tolerance): there the stored
  pose and the scan of 2012-11-16 are about 0.3 s apart (correlation 0.70); on the other five drives 0.03-0.05 s
  (correlation 0.12-0.26). On all corrected queries (section 6.3) the time offset of 2012-11-16 is 0.157 s
  (correlation 0.48), on the other drives 0.031-0.038 s. The nearest truth row is at most 50 ms from the scan stamp in the loader (median 1.5 ms), so the offset
  lies in the data of this drive (scan stamps or truth), not in the matching of rows.
- The tilt offset of 2012-11-16 is larger at every turn rate (2.3-2.8 deg against 1.0-1.9 deg) and does not grow with
  the turn rate. Its cause is not found here.
- **Which session is off.** Here the evidence goes beyond "the two sessions disagree": the map session is the same
  for all six drives, and only 2012-11-16 shows the time offset. So the stored truth of the query drive 2012-11-16
  (or its scan time stamps) is off. The 0.6-0.7 deg pitch offset common to all drives is the opposite case (map
  session or procedure).

### 4.5 Answers inside tolerance of the registered pose

| Method | Answers in the sample | Of them corrected | Inside tolerance of the registered pose | Still outside |
|---|---|---|---|---|
| Ours, outside tolerance of the stored truth (all 268) | 268 | 247 | **233** | 14 |
| Ours with F (`ours_uf3`), outside tolerance (all 250) | 250 | 231 | 223 | 8 |
| Ours, inside tolerance of the stored truth | 674 | 617 | 617 | 0 |
| BEVPlace++, outside tolerance of the stored truth (all 364) | 364 | 340 | 188 | 152 |
| BEVPlace++, inside tolerance of the stored truth | 653 | 597 | 577 | 20 |

- Ours: 233 of the 268 answers outside tolerance are inside tolerance of the registered pose; 21 have no corrected
  truth (20 starts disagree, 1 no map keyframe within 15 m); 14 stay outside. Of the 243 within 2 m of the stored
  truth: 223 move inside, 19 have no corrected truth, 1 stays outside (3-D angle 5.24 deg against the registered
  pose, fitness 1.00 at the registered pose). Of the 25 at 2-15 m: 10 move inside, 2 have no corrected truth, 13 stay
  outside: 12 on two stretches of 2013-02-23 (2.8-3.2 m from the registered pose; fitness at the registered pose only
  0.62-0.70, a changed scene) and 1 on 2012-06-15 (2.05 m, 7.05 deg).
- No answer of ours inside tolerance of the stored truth leaves tolerance of the registered pose.
- BEVPlace++: 188 of 364 move inside; 152 stay outside (9 of them beyond 15 m); 20 of its answers inside tolerance of
  the stored truth leave tolerance of the registered pose (its rotation is coarser, section 4.2).

## 5. Road Trip summer loops: samples

### 5.1 Quality test and fitness

| Loop | Queries | Corrected | Starts disagree | Low fitness |
|---|---|---|---|---|
| 2025-07-18 | 900 | 894 (99.3%) | 1 | 5 |
| 2025-08-06 | 900 | 894 (99.3%) | 1 | 5 |

| Loop | Answers of ours | n | Fitness: stored truth / registered pose / our answer | Inlier RMSE (m): stored truth / registered pose / our answer |
|---|---|---|---|---|
| 2025-07-18 | outside tolerance | 597 | 0.460 / 0.954 / 0.953 | 0.271 / 0.115 / 0.119 |
| 2025-07-18 | inside tolerance | 297 | 0.871 / 0.947 / 0.947 | 0.223 / 0.114 / 0.118 |
| 2025-08-06 | outside tolerance | 599 | 0.250 / 0.851 / 0.850 | 0.304 / 0.123 / 0.127 |
| 2025-08-06 | inside tolerance | 295 | 0.832 / 0.856 / 0.857 | 0.139 / 0.116 / 0.119 |

Our answer is 0.03-0.04 m (median; 90%: 0.06-0.12 m) and 0.08-0.10 deg from the registered pose on the answers
outside tolerance.

### 5.2 Offset registered minus stored truth

| Loop | Queries | n | Horizontal median / 90% (m) | Height median (m) | abs(height) median / 90% (m) | abs(yaw) median (deg) | Tilt median (deg) |
|---|---|---|---|---|---|---|---|
| 2025-07-18 | answers of ours outside tolerance | 597 | 0.97 / 1.28 | 1.82 | 2.19 / 2.67 | 0.02 | 0.03 |
| 2025-07-18 | answers of ours inside tolerance | 297 | 0.25 / 0.76 | -0.03 | 0.26 / 1.25 | 0.02 | 0.03 |
| 2025-08-06 | answers of ours outside tolerance | 599 | 1.22 / 3.48 | -1.92 | 2.19 / 2.98 | 0.03 | 0.02 |
| 2025-08-06 | answers of ours inside tolerance | 295 | 0.08 / 0.94 | -0.01 | 0.10 / 0.66 | 0.02 | 0.02 |

Height offset per drive (median, answers of ours outside tolerance): loop 2025-07-18: 10-33 +2.22 m, 11-00 +2.20 m,
11-25 -1.99 m, 11-53 +2.49 m; loop 2025-08-06: 07-05 -1.78 m, 07-41 -1.98 m, 08-35 -2.58 m, 11-32 +2.43 m (drives
10-48 and 12-20 have no answer of ours outside tolerance in the sample).

- The Road Trip truth is off in height by about 2 m (either sign, per drive and stretch) and by about 1 m
  horizontally on the same stretches; the rotation agrees (0.02-0.03 deg). kb 16 section 5 read the height error
  from the rows (2.2 m); the registration confirms it from the scans and adds the 1 m horizontal part.
- The height offset equals the height error of our answer against the stored truth (correlation 0.999 and 0.992):
  our answer sits at the registered height.
- Smoothness ratio (pairs of neighbours within 10 m): translation 0.01 (2025-07-18) and 0.02 (2025-08-06): the offset
  is a smooth field along the path, a truth error of whole stretches. Rotation 0.62 and 0.38, on offsets of only
  0.02-0.04 deg (noise).

### 5.3 Answers inside tolerance of the registered pose

| Loop | Answers of ours | In the sample | Corrected | Inside tolerance of the registered pose |
|---|---|---|---|---|
| 2025-07-18 | outside tolerance of the stored truth | 600 | 597 | **597** |
| 2025-07-18 | inside tolerance of the stored truth | 300 | 297 | 297 |
| 2025-08-06 | outside tolerance of the stored truth | 600 | 599 | **599** |
| 2025-08-06 | inside tolerance of the stored truth | 300 | 295 | 295 |

### 5.4 Which drive is off: the query drives as witnesses

![Road Trip loop 2025-07-18, height offset](figs/truth_check_rt_l0718_height.png)
![Road Trip loop 2025-08-06, height offset](figs/truth_check_rt_l0806_height.png)

Each loop has several query drives against one map drive. Where only some query drives are off, the others agree
with the map drive, so those query drives are off. Where every query drive is off in the same way, the map drive is
off. Count per 250 m stretch of the map drive (stretches with corrected queries of at least 3 drives; median height
offset per drive; off = more than 1 m):

| Loop | Stretches | All drives agree with the map drive | Some query drives off | Every query drive off the same way (map drive off) | Stretches off per query drive |
|---|---|---|---|---|---|
| 2025-07-18 | 49 | 18 | 27 | 4 | 10-33: 2, 11-00: 5, 11-25: 14, 11-53: 20 |
| 2025-08-06 | 35 | 20 | 15 | 0 | 07-05: 5, 07-41: 11, 08-35: 10, 10-48: 1, 11-32: 8 |

- The height error sits mostly in single query drives (2025-07-18-11-53 and -11-25; 2025-08-06-07-41, -08-35,
  -11-32). On 4 stretches of loop 2025-07-18 (km 1-2 in the figure) all four query drives agree with each other at
  +2 m, so there the map drive 2025-07-18-10-00 is off.
- Limit: the samples hold two thirds answers outside tolerance, so stretches with an error are over-represented; the
  counts show where errors are, not their share of the loop.

## 6. Full corrections (every own query)

**Run.** `scripts/proof/truth_full_chain.sh` (2026-12-29 22:22 to 2026-12-30): every own query of loop 2025-08-06
(9,558; 6 query drives), then loop 2025-07-18 (11,189; 4 query drives), then the six NCLT test sessions; 8 processes
x 1 GICP thread, nice 10, scan cache on the main disk (deleted at the end). Same procedure, thresholds and quality
test as the samples (section 2). Loop 2025-08-06 took 1 h 41 min, loop 2025-07-18 1 h 21 min. Each set is exported
when every query is registered (`truth_check.py export`): `/media/leonard/T9/ellipse-recog/truth_fix/truth/`
`rt_l0718.parquet`, `rt_l0806.parquet`, `nclt_<session>.parquet` (columns of that folder's README plus `stamp` for the
Road Trip, `direction`, `rmse*`, `off_roll`, `off_pitch`, `off_tilt`). Tables: `truth_check_report.py` on the full
sets (`truth_check_20261229/report/tables.md`).

Coverage = share of the queries that pass the quality test. Fitness = median over the corrected queries.

| Set | Queries | Coverage | Starts disagree | Low fitness | Fitness at stored truth / corrected truth | Fitness at stored truth, 10% quantile / corrected truth, 10% quantile | 3-D offset median / 90% (m) | Rotation offset median / 90% (deg) | Smoothness ratio, translation / rotation (neighbours within 5 m) |
|---|---|---|---|---|---|---|---|---|---|
| Road Trip loop 2025-07-18 | 11,189 | 99.6% (11,142) | 4 | 43 | 0.823 / 0.944 | 0.444 / 0.829 | 0.60 / 2.31 | 0.04 / 0.09 | 0.01 / 0.60 |
| Road Trip loop 2025-08-06 | 9,558 | 99.1% (9,474) | 13 | 71 | 0.816 / 0.857 | 0.298 / 0.787 | 0.19 / 2.14 | 0.04 / 0.09 | 0.02 / 0.36 |

### 6.1 Road Trip loop 2025-07-18

| Drive | Queries | Corrected | Horizontal offset median / 90% (m) | Height offset median (m) | abs(height) 90% (m) | Rotation offset median / 90% (deg) | Offset above 2 m | Not corrected |
|---|---|---|---|---|---|---|---|---|
| 2025-07-18-10-33 | 2,813 | 2,802 (99.6%) | 0.17 / 0.48 | 0.01 | 1.36 | 0.04 / 0.09 | 4.5% | low fitness 11 |
| 2025-07-18-11-00 | 2,756 | 2,746 (99.6%) | 0.17 / 0.78 | -0.01 | 1.44 | 0.04 / 0.09 | 4.1% | low fitness 10 |
| 2025-07-18-11-25 | 2,817 | 2,806 (99.6%) | 0.20 / 1.05 | -0.03 | 2.05 | 0.04 / 0.08 | 18.4% | low fitness 11 |
| 2025-07-18-11-53 | 2,803 | 2,788 (99.5%) | 0.68 / 1.22 | -0.20 | 2.54 | 0.05 / 0.09 | 33.0% | low fitness 11, starts disagree 4 |

- Answers of ours (single scan, two tests, `ours_uf`) outside tolerance of the stored truth: 1,404; 1,390 have a
  corrected truth, and all 1,390 are inside tolerance of the registered pose. Inside tolerance of the stored truth:
  9,108; 9,075 corrected, 0 leave. Fitness at stored truth / registered pose / our answer: all answers 0.83 / 0.94 /
  0.94 (10,465); answers outside tolerance 0.45 / 0.95 / 0.95 (1,390).
- Witnesses (section 5.4, now on every query): 65 stretches of 250 m with at least 3 query drives; 26 all agree with
  the map drive, 33 have some query drives off, 6 have every query drive off the same way (map drive off). Stretches
  off per query drive: 10-33: 5, 11-00: 6, 11-25: 16, 11-53: 23.

### 6.2 Road Trip loop 2025-08-06

| Drive | Queries | Corrected | Horizontal offset median / 90% (m) | Height offset median (m) | abs(height) 90% (m) | Rotation offset median / 90% (deg) | Offset above 2 m | Not corrected |
|---|---|---|---|---|---|---|---|---|
| 2025-08-06-07-05 | 1,556 | 1,544 (99.2%) | 0.11 / 1.48 | -0.03 | 1.22 | 0.04 / 0.12 | 7.8% | low fitness 11, starts disagree 1 |
| 2025-08-06-07-41 | 1,586 | 1,572 (99.1%) | 0.17 / 1.24 | -0.24 | 1.97 | 0.03 / 0.08 | 17.2% | low fitness 12, starts disagree 2 |
| 2025-08-06-08-35 | 1,598 | 1,586 (99.2%) | 0.12 / 2.24 | -0.10 | 2.68 | 0.03 / 0.09 | 21.8% | low fitness 12 |
| 2025-08-06-10-48 | 1,598 | 1,585 (99.2%) | 0.08 / 0.97 | 0.01 | 0.36 | 0.03 / 0.07 | 0.0% | low fitness 10, starts disagree 3 |
| 2025-08-06-11-32 | 1,602 | 1,589 (99.2%) | 0.39 / 1.61 | 0.04 | 2.61 | 0.04 / 0.08 | 23.7% | low fitness 13 |
| 2025-08-06-12-20 | 1,618 | 1,598 (98.8%) | 0.08 / 0.88 | 0.05 | 0.31 | 0.05 / 0.10 | 0.0% | low fitness 13, starts disagree 7 |

- Answers of ours (single scan, two tests) outside tolerance of the stored truth: 1,157; 1,156 corrected, 1,155 move
  inside tolerance of the registered pose, 1 stays outside. Inside tolerance: 8,355; 8,272 corrected, 1 leaves.
  Fitness at stored truth / registered pose / our answer: all answers 0.82 / 0.86 / 0.86 (9,428); outside tolerance
  0.25 / 0.85 / 0.85 (1,156).
- Witnesses: 35 stretches; 19 all agree with the map drive, 16 have some query drives off, 0 have every query drive
  off. Stretches off per query drive: 07-05: 5, 07-41: 12, 08-35: 10, 11-32: 8.
- The registered part of the first, stopped run (2,150 queries, 2026-12-29) is contained in this run.

### 6.3 NCLT, six test sessions

Runs: 2012-11-16 01:24-01:45, then 2012-02-04, -03-17, -06-15, -09-28, 2013-02-23 (end 03:56). Map session
2012-01-15 (2 m keyframes).

| Session | Queries | Coverage | Starts disagree | No map keyframe within 15 m / 30 m | Low fitness | Fitness at stored truth / corrected truth (median) | 10% quantile, stored / corrected | Horizontal offset median / 90% (m) | Rotation offset median / 90% (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 2012-02-04 | 4,976 | 91.5% (4,552) | 379 | 21 / 17 | 7 | 0.978 / 0.989 | 0.929 / 0.967 | 0.11 / 0.26 | 1.48 / 2.58 |
| 2012-03-17 | 5,228 | 90.6% (4,739) | 454 | 35 / 0 | 0 | 0.980 / 0.992 | 0.925 / 0.968 | 0.12 / 0.27 | 1.62 / 3.00 |
| 2012-06-15 | 3,635 | 86.0% (3,127) | 170 | 74 / 214 | 50 | 0.957 / 0.972 | 0.874 / 0.906 | 0.12 / 0.29 | 1.33 / 2.30 |
| 2012-09-28 | 5,000 | 85.7% (4,283) | 303 | 88 / 314 | 12 | 0.956 / 0.971 | 0.889 / 0.921 | 0.12 / 0.27 | 1.51 / 2.59 |
| 2012-11-16 | 4,392 | 79.6% (3,494) | 381 | 158 / 347 | 12 | 0.942 / 0.977 | 0.785 / 0.923 | 0.15 / 0.43 | 2.22 / 5.12 |
| 2013-02-23 | 4,739 | 87.6% (4,152) | 112 | 136 / 324 | 15 | 0.930 / 0.947 | 0.824 / 0.868 | 0.11 / 0.24 | 1.39 / 2.32 |
| all six | 27,970 | 87.0% (24,347) | 1,799 | 512 / 1,216 | 96 | - | - | 0.12 / 0.29 | 1.53 / 2.92 |

- Answers of ours (single scan, two tests) outside tolerance of the stored truth: 268; 247 corrected, 233 move
  inside tolerance of the registered pose, 14 stay outside (as in the sample, which held all of them; 1 within 2 m
  of the stored truth, 13 at 2-15 m). With the final decision (S, G, Fc >= 3): 264, 243 corrected, 231 move inside,
  12 stay outside (final_rescored.md). Inside
  tolerance: 20,858; 19,452 corrected, 19,435 stay inside, 17 leave. BEVPlace++: 188 of 340 corrected answers outside
  tolerance move inside; 100 of 18,496 inside leave.
- Fitness at stored truth / registered pose / our answer, all corrected answers of ours: 0.97 / 0.98 / 0.98 (19,699);
  answers outside tolerance 0.77 / 0.97 / 0.97 (247).
- Yaw offset against the turn rate (time offset) on every corrected query: 2012-11-16 slope 0.157 s, correlation
  0.48; the other drives 0.031-0.038 s, correlation 0.20-0.29. The sample (section 4.4, 0.313 s on 409 queries)
  over-weighted the answers outside tolerance; the full set confirms that only 2012-11-16 has the offset, smaller.
- Common pitch offset on every drive: 0.62-0.71 deg (fixed part of the fit), as in the sample.
- Smoothness ratio (neighbours within 5 m, 24,296 pairs): translation 0.59, rotation 0.80: not a smooth field, as in
  the sample.

## 7. MulRan control: the same code reproduces the existing correction

| Sequence | Answers sampled | Corrected here | Same quality-test outcome as truth_fix.py | Corrected in both | Registered pose here minus corrected truth of truth_fix.py: median / 90% / max (m) | Outside tolerance (stored) -> inside of the registered pose | Inside (stored) -> inside of the registered pose |
|---|---|---|---|---|---|---|---|
| DCC02 | 300 | 277 | 299 | 276 | 0.000 / 0.000 / 0.041 | 205 of 205 | 72 of 72 |
| Riverside02 | 300 | 300 | 300 | 300 | 0.000 / 0.000 / 0.001 | 121 of 121 | 179 of 179 |
| Sejong02 | 300 | 295 | 300 | 295 | 0.000 / 0.000 / 0.006 | 39 of 39 | 256 of 256 |

- The changed ground rule of the grid search (section 2, change 1) gives the same corrected truth on MulRan.
- Fitness on the sampled answers (corrected queries), stored truth / registered pose / our answer: DCC02 0.58 / 0.97
  / 0.97, Riverside02 0.68 / 0.98 / 0.98, Sejong02 0.92 / 0.96 / 0.96; on the answers outside tolerance of the stored
  truth 0.52 / 0.98 / 0.98, 0.36 / 0.98 / 0.98, 0.32 / 0.94 / 0.94.

## 8. Table for the paper

Fitness = median share of query points with a map point within 0.5 m, on corrected queries with an answer of ours,
at the stored truth / the corrected truth / our answer. Coverage = share of the queries that pass the quality test.
Offset = corrected minus stored truth over the corrected queries. Smoothness ratio: section 1.

| Set | Queries | Fitness, all answers (n) | Fitness, answers outside tolerance of the stored truth (n) | Coverage | 3-D offset median / 90% (m) | Rotation offset median / 90% (deg) | Smoothness ratio, translation / rotation | What the evidence shows |
|---|---|---|---|---|---|---|---|---|
| MulRan DCC02 | 3,214 (all) | 0.58 / 0.97 / 0.97 (277) | 0.52 / 0.98 / 0.98 (205) | 92.6% | 4.18 / 6.52 | 0.80 / 1.98 | 0.01 / 0.22 | the two sessions disagree (smooth position offset); not which one |
| MulRan Riverside02 | 4,926 (all) | 0.68 / 0.98 / 0.98 (300) | 0.36 / 0.98 / 0.98 (121) | 94.5% | 0.86 / 6.27 | 1.35 / 2.34 | 0.03 / 0.13 | the two sessions disagree; not which one |
| MulRan Sejong02 | 18,235 (all) | 0.92 / 0.96 / 0.96 (295) | 0.32 / 0.94 / 0.94 (39) | 98.7% | 0.22 / 2.94 | 1.20 / 1.76 | 0.10 / 0.15 | the two sessions disagree; not which one |
| NCLT, six test sessions, full correction | 27,970 (all) | 0.97 / 0.98 / 0.98 (19,699) | 0.77 / 0.97 / 0.97 (247) | 87.0% | 0.14 / 0.31 | 1.53 / 2.92 | 0.59 / 0.80 | as the sample row; time offset of 2012-11-16 0.157 s on all its queries |
| NCLT | 1,521 (sample) | 0.94 / 0.98 / 0.98 (864) | 0.77 / 0.97 / 0.97 (247) | 84.2% | 0.16 / 0.45 | 1.90 / 6.11 | 0.75 / 0.93 | rotation errors of single scans, not smooth; time offset on drive 2012-11-16 only (0.31 s in this sample, 0.157 s on all its queries): the query drive 2012-11-16 is off |
| Road Trip loop 2025-07-18 | 900 (sample) | 0.53 / 0.95 / 0.95 (894) | 0.46 / 0.95 / 0.95 (597) | 99.3% | 2.27 / 2.77 | 0.04 / 0.09 | 0.01 / 0.63 | smooth height (and 1 m horizontal) offset of stretches; mostly single query drives off, on 4 stretches the map drive |
| Road Trip loop 2025-08-06 | 900 (sample) | 0.34 / 0.85 / 0.85 (894) | 0.25 / 0.85 / 0.85 (599) | 99.3% | 2.25 / 3.69 | 0.04 / 0.11 | 0.02 / 0.38 | smooth height offset of stretches of single query drives; the map drive agrees with the other drives |
| Road Trip loop 2025-07-18, full correction | 11,189 (all) | 0.83 / 0.94 / 0.94 (10,465) | 0.45 / 0.95 / 0.95 (1,390) | 99.6% | 0.60 / 2.31 | 0.04 / 0.09 | 0.01 / 0.60 | as the sample row, without its label bias; 6 of 65 stretches: map drive off |
| Road Trip loop 2025-08-06, full correction | 9,558 (all) | 0.82 / 0.86 / 0.86 (9,428) | 0.25 / 0.85 / 0.85 (1,156) | 99.1% | 0.19 / 2.14 | 0.04 / 0.09 | 0.02 / 0.36 | as the sample row, without its label bias; 0 of 35 stretches: map drive off |

Notes:

- MulRan coverage, offsets and smoothness are over every query (corrected truth of truth_corrected.md); MulRan
  fitness from the control sample of section 7. The Road Trip sample offsets are larger than those of the loop as a
  whole because two thirds of the sample are answers outside tolerance; the full-correction rows are the unbiased
  ones (smoothness on neighbours within 5 m).
- The rotation offsets of MulRan (median 0.8-1.35 deg) and Road Trip (0.03-0.04 deg) are small; their smoothness
  ratio is that of registration noise.
- In every set our answer fits the map as well as the corrected truth (equal medians to 0.01) and much better than
  the stored truth on the answers outside tolerance. Our answer never enters the registration.
- **Which session is off.** With one query session against one map session (MulRan) the registration shows only
  that the two disagree. It shows more where one map session faces several query sessions: NCLT (the time offset
  belongs to one query drive) and the Road Trip loops (the other query drives act as witnesses).

## 9. How the paper can state it

1. The query scan is registered to the map scans (GICP, coarse to fine) from two starts that both come from the
   stored truth: the stored pose itself and the best shift of an occupancy search around it. No method's answer is
   used.
2. The registered pose replaces the stored truth only where both starts converge to the same pose (0.5 m, 1 deg),
   the scans overlap (fitness >= 0.5) and the map covers the place. Thresholds fixed before any scoring.
3. Evidence that this is legitimate: at the stored truth the query scan and the map scans overlap poorly where
   answers fall outside tolerance (fitness 0.25-0.77); at the corrected truth they overlap as well as anywhere else
   (0.85-0.98). The offset is a smooth field along the path on MulRan and Road Trip (smoothness ratio 0.01-0.10),
   which a truth error produces and registration noise does not. On NCLT it follows the turn rate of one drive (a
   time offset of 0.157 s on all queries of drive 2012-11-16; the sample of section 3 gave 0.31 s).
4. Our answer is a third, independent pose: it fits as well as the corrected truth, and it is within 0.03-0.2 m
   (median) of it.

## 10. Limits and open points

- Samples: sections 3-5 use seeded samples; the Road Trip loops and NCLT are now corrected in full (section 6). MulRan coverage comes from the full correction of truth_corrected.md.
- GICP can reach the same wrong pose from both starts in a repeated scene. The fitness at the corrected truth
  (median 0.85-0.98) and the agreement with our answer, an independent estimate, make this rare.
- NCLT: the tilt part of the 2012-11-16 offset (2.3-2.8 deg) does not follow the turn rate; its cause is open. 21
  of the 268 answers of ours outside tolerance have no corrected truth (20 starts disagree in rotation, a weakness
  of the sparse HDL-32 scans under the 1 deg rule). 14 stay outside tolerance of the registered pose (section 4.5,
  checked again on the full truth files 2026-12-30): 1 within 2 m of the stored truth (2012-03-17, 5.24 deg) and 13
  at 2-15 m (12 on a changed scene of 2013-02-23 with fitness 0.62-0.70, 1 on 2012-06-15). These counts are for the
  single scan with two tests (268 answers outside tolerance of the stored truth). With the final decision
  (S, G, Fc >= 3; 264 answers outside tolerance, final_rescored.md) 12 stay outside: the same 1 and 11 at 2-15 m
  (10 on 2013-02-23).
- The stored rows are scored with the full corrected truth in [final_rescored.md](final_rescored.md).
- Road Trip: the witness counts of section 5.4 rest on samples biased to answers outside tolerance; section 6 gives
  them on every query.
- The 0.6-0.7 deg pitch offset common to all NCLT drives is not explained.
