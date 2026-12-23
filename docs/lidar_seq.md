# Agreement of two scans on Boreas: the multi-view decision of the satellite demo for LiDAR (agent "lseq", 2026-11-25)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Question of the user (2026-11-25): does the geometry-only decision with two views ([sat_seq.md](sat_seq.md)) help
the LiDAR reference on Boreas? Method: triples, `ours_gpu_tri_comb` ("reference") and the same with the object check
`engine.extra.levels = {mode = "objcheck", rule = "compact3", key_tol = 0.8}` ("object check",
`ours_gpu_tri_comb_lv2o3`). Splits: Glen Shields test and the freeway (Boreas Road Trip, "RT"); both are held-out
data: nothing was tuned on them, the settings of section 3 were declared before the first M1 run. Found = within 2 m
and 5 deg; near = other answers within 15 m; wrong place = beyond 15 m; no in-map label by distance. Run ids and
files: `ls-`. Progress file: `data/work/demos/_status/lseq.md`. No engine file was changed; no engine was run.

## Summary

- **Glen Shields test: not applicable.** Of the 620 queries the object check does not find, 1 has a first
  hypothesis at the true place (ORACLE; reference: 6 of 625). No decision on first hypotheses can gain more.
- **Freeway: applicable, a gain of about 1% with 0 wrong place.** Upper bound (ORACLE) 344 of 16,647 queries (2.07%)
  with the object check, 490 (2.94%) with the reference. With the wheel odometry of the vehicle (no truth) and the
  declared setting (partner 200 m back, agreement within 2 m + 2% of the distance and 5 deg): object check 8,500 ->
  **8,687 found** (+187, 1.12%), near 6 -> 17, **wrong place 0**, lost 0; reference 8,354 -> 8,620 (+266, 1.60%),
  near 2 -> 17, wrong place 0. With the ORACLE motion and odometry-like noise (M1): +179 and +255. Most gains are in
  FC (northbound scans on the other carriageway, 15-50 m from the southbound map drive): 2,349 -> 2,492.
- **Neighbouring scans are unsafe, as on the satellite map.** Scans 10 m apart share about 30% of their landmarks
  (median); their first hypotheses agree on a wrong place in 11-12 of 16,600 pairs, at 20 m in 2-3, at 50 m in 1. From
  100 m on (median 3.5% shared; none from 200 m) no pair agrees on a wrong place: 0 in every setting of M1 and M2 (16,000-16,500
  pairs per setting, among them about 4,800 queries of not-in-map drives).
- **Motion source without the truth:** the wheel pulse counter (`dmi.csv`) and the gyro yaw rate that every Boreas
  drive ships, calibrated on the map drive. Its error at 200 m: median 0.36 m, 99% 1.5 m, heading 0.01 deg median.
  The gyro of the 2025 freeway drives may be corrected by the post-processing; a worse vehicle (2% scale error,
  0.1 deg/s gyro bias) still gives 0 wrong place at the declared gap (+169 found with the object check).
- **Cost:** about 3 us of odometry and one agreement test (24 us in the Python prototype) per query; the first
  hypotheses of the last 300 m of scans in memory. Causal: no delay once the vehicle has driven 200 m.

## 1. Setting

- Stored runs `data/work/runs/lv-ho-gs-test` and `lv-ho-fw` ([sat_levels.md](sat_levels.md) section 5c): both methods
  in one process, every query of the split. Present result: Glen Shields test reference 3,817 / 0 / 0 (found / near
  / wrong place) of 4,442, object check 3,822 / 0 / 0; freeway reference 8,354 / 2 / 0 of 16,647, object check
  8,500 / 6 / 0.
- A **hypothesis** is a group of the vote: the pose of the scan origin in the map. The decision of the engine takes
  the group with the highest count (ties: votes); it accepts it or refuses the query. The answer of an accepted query
  is this group's pose; there is no final fit after the decision (`methods/ours_gpu.py`, `_localize_vote`).
- The **two-view decision**: a query that the present rule refuses is answered with its first hypothesis if the
  first hypothesis of a partner scan of the same drive, moved by the relative motion of the two scans, agrees with it
  (`src/ellipse_recog/limits/scanpair.py`; the agreement test is `aerial/seqcheck.agreeing` of the satellite demo,
  planar pose x, y, yaw). Accepted queries keep their present answer, so the rule cannot lose a found query.

## 2. M0: applicability from the stored data

Script `scripts/limits/ls_m0.py`, output `data/work/demos/limits/ls/ls-m0.md`, pair table `ls-m0-shared-{gs,fw}.csv`.

**What is stored for a refused query.** The result file holds `est = null`, `score = null`. The debug file
`debug/<method>/<uid>.npz` holds the vote's group list for every query, accepted or refused: up to 8 groups in
decision order (position `group_t_cm` in cm, `group_yaw`, `group_count`, `group_votes`), plus `count_far` and
`log10_nfa`. The tilt of a group is not stored. The two methods hold the same group lists in all queries. Check: the
class of the first group from its position (3D) and yaw equals the class of the stored answer in every accepted query
(Glen Shields test 3,817 / 3,822, freeway 8,356 / 8,506; position difference at most 0.008 m, the cm rounding); the
full rotation error of an answer exceeds its yaw error by a median of 0.03-0.06 deg (99%: 0.6-0.8 deg, largest 4.6
deg). So the first hypothesis of every refused query is known; no list dump and no engine run is needed.

**ORACLE upper bound** (truth for evaluation only): not-found queries whose first hypothesis is within 2 m and 5 deg
of the truth. No decision on first hypotheses can find more.

| Split | Set | queries | found, reference / object check | bound, reference | bound, object check | true place among the 8 groups, object check |
|---|---|---|---|---|---|---|
| Glen Shields test | A, B, B2 | 1,018 | 1,018 / 1,018 | 0 | 0 | 0 |
| Glen Shields test | C | 1,529 | 1,522 / 1,526 | 5 | 1 | 1 |
| Glen Shields test | D | 1,280 | 1,277 / 1,278 | 1 | 0 | 0 |
| Glen Shields test | E (not in map) | 615 | 0 / 0 | 0 | 0 | 0 |
| **Glen Shields test** | all | 4,442 | 3,817 / 3,822 | **6 (0.14%)** | **1 (0.02%)** | 1 |
| Freeway | FA | 5,679 | 5,497 / 5,520 | 56 | 33 | 33 |
| Freeway | FB | 588 | 557 / 559 | 11 | 9 | 9 |
| Freeway | FC | 4,955 | 2,251 / 2,349 | 381 | 283 | 292 |
| Freeway | FE | 247 | 26 / 30 | 15 | 11 | 13 |
| Freeway | FN | 5,178 | 23 / 42 | 27 | 8 | 9 |
| **Freeway** | all | 16,647 | 8,354 / 8,500 | **490 (2.94%)** | **344 (2.07%)** | 356 |

By distance to the map drive (`near_map_m`), object check, not-found queries / bound: Glen Shields test 0-5 m 4 / 1,
5-15 m 1 / 0, beyond 50 m 615 / 0; freeway 0-5 m 182 / 40, 5-15 m 6 / 2, 15-30 m 192 / 21, 30-50 m 2,414 / 262,
beyond 50 m 5,353 / 19. Of the not-found queries, the first hypothesis is a wrong place in 617 of 620 (Glen Shields
test) and 7,770 of 8,147 (freeway, object check): these are the risk.

- **Glen Shields test: not applicable.** The bound is 1 query of 4,442 with the object check (6 with the reference):
  the present rule already answers every query whose first hypothesis is right. M1 skips this split.
- **Freeway: applicable.** The bound is 344 of 16,647 (2.07%) with the object check, 490 (2.94%) with the reference,
  most in FC (northbound scans on the other carriageway, 15-50 m from the map drive; 262 of the 344 at 30-50 m).
- The group list adds little: the true place is among the 8 groups but not first in 12 more freeway queries. The
  decision uses the first hypothesis only (as the satellite result of [sat_seq.md](sat_seq.md) section 10).

**Spacing of the query scans** (truth arc length; description): one query every 10 m (median 9.7-10.0 m) in every
sequence; 0.4 s apart on the 2025 freeway drives (27-28 m/s), 0.8-1.1 s on the 2020-2021 drives (9-12 m/s), 0.4 s on
2022-08-05 (24 m/s). Queries of different sets interleave in one drive (C and D; FB, FC and FE).

**Range of the landmarks of a scan** (horizontal distance to the sensor): median 48 m (Glen Shields test) and 56 m
(freeway), 99% within 99 m, none beyond 100 m (the extractor's range); 182 and 162 landmarks per scan (median).

**ORACLE: landmarks two scans share** (both scans put into the map frame with the truth; a landmark of the later scan
is shared if a landmark of the earlier scan lies within 1 m; every 3rd query with the next 40 queries of its drive):

| Distance between the scans, m | Glen Shields test: share median / 99% / largest | freeway: share median / 99% / largest | freeway: shared landmarks, largest | freeway: pairs with >= 3 shared |
|---|---|---|---|---|
| 0-10 | 0.29 / 0.48 / 0.65 | 0.32 / 0.49 / 0.66 | 166 | 3,176 of 3,176 |
| 10-20 | 0.23 / 0.42 / 0.55 | 0.25 / 0.44 / 0.56 | 193 | 5,376 of 5,381 |
| 40-60 | 0.085 / 0.25 / 0.47 | 0.095 / 0.23 / 0.49 | 120 | 11,070 of 11,286 |
| 80-100 | 0.042 / 0.15 / 0.39 | 0.047 / 0.14 / 0.39 | 60 | 9,982 of 11,442 |
| 120-150 | 0.020 / 0.093 / 0.21 | 0.023 / 0.091 / 0.26 | 28 | 11,394 of 17,242 |
| 150-200 | 0 / 0.050 / 0.10 | 0.004 / 0.052 / 0.14 | 16 | 5,443 of 28,238 |
| 200-300 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 of 55,047 |

Two scans share no landmark from 200 m apart (twice the landmark range). On the freeway this is about 7 s of driving
(20 query steps); on the 2021 Glen Shields drives about 18 s.

**Sources of relative motion without the truth.** The Applanix poses (`lidar_poses.csv`, `gps_post_process.csv`) are
the truth; ICP between scans is forbidden by the rules. Every sequence of both splits ships `applanix/dmi.csv`
(the wheel encoder: a pulse count at 200 Hz) and covers all query stamps. The 2020-2022 sequences also ship
`imu_raw.csv` (raw gyro and accelerometer of the IMU, 200 Hz). The 2025 freeway drives (FA, FB, FC, FE) ship only
`imu.csv` (the Applanix's processed IMU output in the vehicle frame; whether its gyro biases come from the
post-processing is not stated in the folder). A road vehicle has wheel odometry with a yaw-rate gyro: about 1-2% of
the distance in position. M1 uses this as the tolerance model. Other candidates: alignment of the scans' landmarks with
the engine's own geometry (chained); only a bound on the speed (no direction: not enough for a pose agreement).

## 3. M1: agreement with the ORACLE motion (upper bound), freeway

Declared before the first run (no setting is chosen afterwards; the table reports these values):

- Split: freeway, all 16,647 queries; present rule: reference and object check.
- Hypotheses: the first group of each query (of the partner too, whether the partner was accepted or not).
- Partner: a query scan of the same drive at a straight-line distance of at least D. **D = 200 m declared** (no
  shared landmarks, section 2); D = 5 m (the neighbouring query), 20, 50, 100, 150 and 300 m for comparison. A
  candidate farther than D + 100 m (a gap in the query list) is not taken. Causal: the latest earlier such scan.
  Delayed: the earlier or the later such scan, whichever is nearer in time (the answer waits for the later scan).
  The partner is chosen on the truth positions (part of the ORACLE motion source).
- ORACLE motion: the planar relative pose of the two scans from the truth, **corrupted** with Gaussian errors of 1%
  of the distance per axis and 1 deg per 100 m in heading (1 sigma; the noise of a pair comes from a seed of the two
  uids and is the same in every setting). The noise-free ORACLE motion is reported in one column for comparison.
- Agreement: within **tol + 2% of the distance** and **5 deg**; **tol = 2 m declared**; 1 m and 4 m also reported.
- Classes of a new answer: its first group's position error (3D) and yaw error (the tilt is not stored; section 2).
- Counted: found, near, wrong place, none, new found / near / wrong, lost, per set; false agreements (pairs that
  agree while the query's first hypothesis is a wrong place) at each D.

Script `scripts/limits/ls_m1.py`; per-query files `data/work/demos/limits/tables/ls-fw-<ref|obj>-<causal|delayed>-D<D>.csv`
(columns: uid, set, sequence, lidar_stamp, near_map_m, partner_uid, gap_m, gap_s (> 0: partner earlier), cls_first and
cls_partner_first (ORACLE class of the two first hypotheses), te, re, te_xy (of the answer: the stored one if the
present rule accepts, else the first group; re = yaw error then), class_before, and per tolerance 1 / 2 / 4 m:
agree_t*, accepted_t* (new answer), class_after_t*; agree_exact_t2 = noise-free ORACLE motion). Summary
`data/work/demos/limits/ls/ls-m1-summary.csv`, tables `ls-m1.md`; recount from a per-query file:
`scripts/limits/ls_table.py <file name>`.

### M1 results (ORACLE motion, declared setting: D = 200 m, tol 2 m + 2%, 5 deg)

Freeway, found / near / wrong place; "new" = answers of the two-view rule (found / near / wrong place); lost = found
before, not after (0 by construction):

| Present rule | Set | queries | refused, with a partner | present | causal: after | causal: new | delayed: after | delayed: new |
|---|---|---|---|---|---|---|---|---|
| object check | FA | 5,679 | 157 | 5,520 / 1 / 0 | 5,550 / 2 / 0 | 30 / 1 / 0 | 5,550 / 2 / 0 | 30 / 1 / 0 |
| object check | FB | 588 | 28 | 559 / 1 / 0 | 568 / 2 / 0 | 9 / 1 / 0 | 568 / 2 / 0 | 9 / 1 / 0 |
| object check | FC | 4,955 | 2,597 | 2,349 / 4 / 0 | 2,485 / 12 / 0 | 136 / 8 / 0 | 2,483 / 9 / 0 | 134 / 5 / 0 |
| object check | FE | 247 | 217 | 30 / 0 / 0 | 34 / 0 / 0 | 4 / 0 / 0 | 31 / 0 / 0 | 1 / 0 / 0 |
| object check | FN | 5,178 | 4,745 | 42 / 0 / 0 | 42 / 0 / 0 | 0 / 0 / 0 | 42 / 0 / 0 | 0 / 0 / 0 |
| **object check** | **all** | 16,647 | 7,744 | 8,500 / 6 / 0 | **8,679 / 16 / 0** | **179 / 10 / 0** | 8,674 / 13 / 0 | 174 / 7 / 0 |
| reference | FA | 5,679 | 181 | 5,497 / 0 / 0 | 5,547 / 2 / 0 | 50 / 2 / 0 | 5,548 / 2 / 0 | 51 / 2 / 0 |
| reference | FB | 588 | 30 | 557 / 1 / 0 | 567 / 2 / 0 | 10 / 1 / 0 | 567 / 2 / 0 | 10 / 1 / 0 |
| reference | FC | 4,955 | 2,698 | 2,251 / 1 / 0 | 2,441 / 12 / 0 | 190 / 11 / 0 | 2,434 / 8 / 0 | 183 / 7 / 0 |
| reference | FE | 247 | 221 | 26 / 0 / 0 | 31 / 0 / 0 | 5 / 0 / 0 | 28 / 0 / 0 | 2 / 0 / 0 |
| reference | FN | 5,178 | 4,753 | 23 / 0 / 0 | 23 / 0 / 0 | 0 / 0 / 0 | 23 / 0 / 0 | 0 / 0 / 0 |
| **reference** | **all** | 16,647 | 7,883 | 8,354 / 2 / 0 | **8,609 / 16 / 0** | **255 / 14 / 0** | 8,600 / 12 / 0 | 246 / 10 / 0 |

Queries with a partner at 200-300 m: 16,160 of 16,647 (causal), 16,439 (delayed; median wait for a later partner
7.2 s). The gain is 1.08% of the split with the object check (52% of the ORACLE bound of 344) and 1.53% with the
reference (52% of 490).

**False agreements per gap** (all queries with a partner; a false agreement = the two first hypotheses agree and the
query's is a wrong place, beyond 15 m; every false agreement of these runs fell on a query the present rule refused,
so it is also a new wrong answer for both present rules):

| D m | direction | queries with a partner | median gap m | agreements, tol 1 / 2 / 4 m | false agreements, tol 1 / 2 / 4 m | new found, object check, tol 1 / 2 / 4 m | noise-free ORACLE, tol 2 m: false / new found (object check) |
|---|---|---|---|---|---|---|---|
| 5 (neighbour) | causal | 16,625 | 10 | 8,242 / 8,249 / 8,252 | **11 / 11 / 12** | 217 / 219 / 219 | 11 / 219 |
| 5 (neighbour) | delayed | 16,647 | 9 | 8,262 / 8,267 / 8,269 | **12 / 12 / 12** | 222 / 222 / 222 | 12 / 222 |
| 20 | causal | 16,592 | 28 | 8,146 / 8,149 / 8,151 | 2 / 2 / 3 | 194 / 194 / 194 | 3 / 194 |
| 20 | delayed | 16,646 | 21 | 8,164 / 8,168 / 8,169 | 1 / 2 / 2 | 209 / 209 / 209 | 2 / 209 |
| 50 | causal | 16,523 | 57 | 7,991 / 8,001 / 8,003 | 1 / 1 / 1 | 195 / 195 / 195 | 1 / 195 |
| 50 | delayed | 16,644 | 51 | 7,980 / 7,989 / 7,991 | 1 / 1 / 1 | 185 / 185 / 185 | 1 / 185 |
| 100 | causal | 16,328 | 107 | 7,717 / 7,823 / 7,829 | 0 / 0 / 0 | 184 / 189 / 189 | 0 / 189 |
| 100 | delayed | 16,493 | 101 | 7,708 / 7,822 / 7,834 | 0 / 0 / 0 | 172 / 176 / 176 | 0 / 176 |
| 150 | causal | 16,227 | 157 | 7,468 / 7,670 / 7,717 | 0 / 0 / 0 | 171 / 176 / 179 | 0 / 179 |
| 150 | delayed | 16,439 | 152 | 7,501 / 7,709 / 7,744 | 0 / 0 / 0 | 174 / 180 / 183 | 0 / 183 |
| **200** | **causal** | 16,160 | 207 | 7,227 / 7,492 / 7,575 | **0 / 0 / 0** | 173 / **179** / 184 | 0 / 186 |
| 200 | delayed | 16,439 | 202 | 7,269 / 7,531 / 7,622 | 0 / 0 / 0 | 169 / 174 / 178 | 0 / 182 |
| 300 | causal | 16,028 | 307 | 6,369 / 6,645 / 6,851 | 0 / 0 / 0 | 152 / 158 / 162 | 0 / 178 |
| 300 | delayed | 16,439 | 303 | 6,464 / 6,729 / 6,923 | 0 / 0 / 0 | 166 / 171 / 171 | 0 / 185 |

- **Neighbouring scans share their chance places, as on the satellite map.** At 10 m (neighbouring queries, 25-35%
  of the landmarks shared) 11-12 pairs agree on a wrong place; at 20-60 m 1-3; from 100 m (median share 3.5%) none in
  16,000-16,500 pairs per row. The not-in-map drives FN (4,745 refused queries with a partner, first hypotheses all
  false but 8) give 0 false agreements from 100 m.
- The tolerance changes little at 200 m (179 new found at 2 m; 173 at 1 m; 184 at 4 m). The motion noise costs 7
  (186 with the noise-free ORACLE motion).
- Delayed answers do not help on the freeway: nearly every query has an earlier partner (16,160 of 16,647), and the
  rule takes one partner, the nearer in time.
- The false agreements at 10-50 m lie in FN (8 of 11 at 10 m) and FC; the partner's first hypothesis is a wrong place
  too in every case (the same chance place seen from two neighbouring scans).

## 4. M2: wheel odometry in place of the ORACLE motion, freeway

M1 gains more than 1% of the split with 0 wrong place (object check 1.08%, reference 1.53%), so M2 replaces the
ORACLE motion with the motion a road vehicle has.

**Motion source** (`src/ellipse_recog/limits/odometry.py`, `scripts/limits/ls_odo.py`; output
`data/work/demos/limits/ls/ls-odo.md`, poses `ls-odo-fw.csv`, calibration `ls-odo-calib.json`):
- Distance: the wheel pulse counter `dmi.csv` (24 bits, it wraps at 2^24; unwrapped). 1,909.7 pulses per metre,
  calibrated on the freeway map drive `boreas-2025-07-18-16-24` (median of odometry step / truth step over 1,360 steps
  of 200 m; the map drive's truth is map-building data). One value for all drives; no query drive was used.
- Heading: the integrated yaw rate of the gyro: `imu_raw.csv` (raw, z axis down) on the 2020-2022 drives (FN);
  `imu.csv` on the 2025 drives (FA, FB, FC, FE), the only gyro file there. Sign checked on the map drive.
- Mounting from `calib/`: the lidar is turned by 42.7 deg in the Applanix frame and 0.13 m above its origin; the pulse
  wheel (`T_applanix_wheel.txt` of the 2025 calibration, used for all drives) is 0.81 m left of and 0.46 m behind it,
  and its rolling direction is turned by 1.7 deg. (A first version without the 1.7 deg had a constant position error
  of 3% of the distance on the map drive and on the query drives; the value comes from the calibration file.)
- The pose is taken at the frame time (the paired camera stamp: the scan is de-skewed to it, the truth is given at it).
- The partner is chosen on the odometry positions; the motion of the pair is the odometry's; no noise is added. The
  decision reads no truth.

**ORACLE diagnosis of the odometry** (error of the odometry motion against the truth motion; freeway query pairs,
partner chosen on the odometry, causal; map drive at 200 m: median 0.33 m, 99% 0.63 m):

| Gap D m | pairs | median gap m | position error m: median / 90% / 99% / largest | share of the distance: median / 99% | heading error deg: median / 99% / largest |
|---|---|---|---|---|---|
| 20 | 16,592 | 26 | 0.05 / 0.13 / 0.21 / 0.45 | 0.0019 / 0.0081 | 0.003 / 0.069 / 0.35 |
| 50 | 16,525 | 53 | 0.10 / 0.28 / 0.42 / 0.70 | 0.0018 / 0.0077 | 0.005 / 0.094 / 0.39 |
| 100 | 16,331 | 103 | 0.19 / 0.53 / 0.77 / 1.25 | 0.0018 / 0.0074 | 0.007 / 0.118 / 0.65 |
| 200 | 16,161 | 205 | 0.36 / 0.99 / 1.47 / 2.55 | 0.0017 / 0.0073 | 0.011 / 0.207 / 0.96 |
| 300 | 16,029 | 305 | 0.52 / 1.45 / 2.21 / 3.98 | 0.0017 / 0.0073 | 0.014 / 0.326 / 0.96 |
| 200, `imu.csv` drives (2025) | 11,400 | 207 | 0.31 / 0.48 / 0.70 / 2.55 | 0.0015 / 0.0035 | 0.006 / 0.096 / 0.96 |
| 200, `imu_raw.csv` drives (2020-2022) | 4,761 | 204 | 0.82 / 1.26 / 1.67 / 2.10 | 0.0040 / 0.0082 | 0.057 / 0.297 / 0.71 |

The odometry is 3-10 times better than the tolerance model of M1 (2 m + 2% = 6 m at 200 m; 5 deg). The heading of
the 2025 drives is 10 times better than that of the raw gyro (median 0.006 against 0.057 deg at 200 m). `imu.csv`
holds gravity-free accelerations, which need the attitude of the Applanix solution; so its yaw rate may come from
the post-processing (the truth system). Section 5 tests a worse vehicle.

**M2 results, declared setting** (D = 200 m, tol 2 m + 2%, 5 deg; found / near / wrong place):

| Present rule | Set | refused, with a partner | present | causal: after | causal: new | delayed: after | delayed: new |
|---|---|---|---|---|---|---|---|
| object check | FA | 157 | 5,520 / 1 / 0 | 5,550 / 2 / 0 | 30 / 1 / 0 | 5,551 / 2 / 0 | 31 / 1 / 0 |
| object check | FB | 28 | 559 / 1 / 0 | 568 / 2 / 0 | 9 / 1 / 0 | 568 / 2 / 0 | 9 / 1 / 0 |
| object check | FC | 2,597 | 2,349 / 4 / 0 | 2,492 / 13 / 0 | 143 / 9 / 0 | 2,491 / 10 / 0 | 142 / 6 / 0 |
| object check | FE | 217 | 30 / 0 / 0 | 35 / 0 / 0 | 5 / 0 / 0 | 31 / 0 / 0 | 1 / 0 / 0 |
| object check | FN | 4,746 | 42 / 0 / 0 | 42 / 0 / 0 | 0 / 0 / 0 | 42 / 0 / 0 | 0 / 0 / 0 |
| **object check** | **all (16,647)** | 7,745 | 8,500 / 6 / 0 | **8,687 / 17 / 0** | **187 / 11 / 0** | 8,683 / 14 / 0 | 183 / 8 / 0 |
| reference | FA | 181 | 5,497 / 0 / 0 | 5,547 / 2 / 0 | 50 / 2 / 0 | 5,549 / 2 / 0 | 52 / 2 / 0 |
| reference | FB | 30 | 557 / 1 / 0 | 568 / 2 / 0 | 11 / 1 / 0 | 568 / 2 / 0 | 11 / 1 / 0 |
| reference | FC | 2,698 | 2,251 / 1 / 0 | 2,450 / 13 / 0 | 199 / 12 / 0 | 2,448 / 9 / 0 | 197 / 8 / 0 |
| reference | FE | 221 | 26 / 0 / 0 | 32 / 0 / 0 | 6 / 0 / 0 | 28 / 0 / 0 | 2 / 0 / 0 |
| reference | FN | 4,754 | 23 / 0 / 0 | 23 / 0 / 0 | 0 / 0 / 0 | 23 / 0 / 0 | 0 / 0 / 0 |
| **reference** | **all (16,647)** | 7,884 | 8,354 / 2 / 0 | **8,620 / 17 / 0** | **266 / 15 / 0** | 8,616 / 13 / 0 | 262 / 11 / 0 |

Lost: 0 in every row. Queries with a partner: 16,161 (causal), 16,439 (delayed, median wait 7.2 s).

**False agreements per gap with the odometry** (tol 1 / 2 / 4 m; all queries with a partner; each is a new wrong
answer for both present rules): D = 5 m (neighbour) 11 / 11 / 12 causal, 12 / 12 / 12 delayed; 20 m 2 / 3 / 3 and
1 / 2 / 2; 50 m 1 / 1 / 1 and 1 / 1 / 1; 100, 150, 200 and 300 m: 0 in every cell (16,000-16,500 queries per row;
among them 4,659-5,025 FN queries, refused in all but 23-42, as a not-in-map control). New found with the object
check at 200 m: 186 / 187 / 187 (causal), 182 / 183 / 183 (delayed); at 100 m 190 (causal).

**Fall-off with the distance to the map drive** (object check, causal, odometry, declared setting; found before ->
after; no new answer at a wrong place in any band):

| Distance m | queries | found before | found after | new found / near |
|---|---|---|---|---|
| 0-5 | 5,902 | 5,720 (96.9%) | 5,757 (97.5%) | 37 / 2 |
| 5-15 | 365 | 359 (98.4%) | 361 (98.9%) | 2 / 0 |
| 15-20 | 466 | 366 (78.5%) | 377 (80.9%) | 11 / 2 |
| 20-25 | 427 | 335 (78.5%) | 339 (79.4%) | 4 / 2 |
| 25-30 | 61 | 61 | 61 | 0 / 0 |
| 30-35 | 710 | 478 (67.3%) | 518 (73.0%) | 40 / 2 |
| 35-40 | 1,023 | 408 (39.9%) | 450 (44.0%) | 42 / 1 |
| 40-45 | 1,693 | 591 (34.9%) | 615 (36.3%) | 24 / 1 |
| 45-50 | 575 | 110 (19.1%) | 132 (23.0%) | 22 / 1 |
| 50-60 | 88 | 23 | 23 | 0 / 0 |
| 60-100 | 326 | 38 | 41 | 3 / 0 |
| 100-150 | 332 | 11 (3.3%) | 13 (3.9%) | 2 / 0 |
| > 150 | 4,679 | 0 | 0 | 0 / 0 |

**The new near answers** (11, object check, causal, odometry): every partner's first hypothesis is found; the query's
first hypothesis is 0.04-2.4 m off in the plane and 2.0-6.0 m in 3D (mostly height; the agreement is planar), yaw
error 0.08-2.5 deg. The list with uid and errors is in `ls-tables-D200.md` (`scripts/limits/ls_table.py`).

**Two rules together.** On the freeway the object check alone gains 146 found over the reference, the two-view rule
alone 266, both 333 (8,687 against 8,354): the two rules overlap in 79 queries and add the rest.

## 5. Stress test: a worse vehicle

Because the yaw rate of the 2025 drives may come from the post-processing (section 4), the odometry was degraded on
purpose (declared before the run as a stress test, not as a choice): pulses per metre off by 2% and a constant gyro
bias of 0.1 deg/s (360 deg/h, an automotive gyro without bias calibration), on every drive
(`ls_odo.py fw --scale-err 0.02 --gyro-bias-dps 0.1`; files with the tag `-s0.02-b0.1`).

ORACLE diagnosis of the degraded odometry at 200 m: position error median 4.6 m (2.2% of the distance), 99% 16.9 m,
largest 53 m; heading error median 0.9 deg, 99% 9.6 deg, largest 26 deg (the bias adds up while the vehicle is slow or
stopped). This is worse than the tolerance (6 m and 5 deg at 200 m) in about 5% of the pairs.

| Present rule | direction | after: found / near / wrong place | new: found / near / wrong place | lost |
|---|---|---|---|---|
| object check | causal | 8,669 / 14 / 0 | 169 / 8 / 0 | 0 |
| object check | delayed | 8,678 / 15 / 0 | 178 / 9 / 0 | 0 |
| reference | causal | 8,590 / 13 / 0 | 236 / 11 / 0 | 0 |
| reference | delayed | 8,606 / 13 / 0 | 252 / 11 / 0 | 0 |

False agreements with the degraded odometry (tol 1 / 2 / 4 m): 10 m 11 / 11 / 12 (causal); 20 m 2 / 3 / 3 and 2 / 4 /
4; 50 m 1 / 1 / 1; **100 m 0 / 0 / 1** (causal); 150, 200 and 300 m: 0 in every cell. A bad odometry costs found
queries (169 against 187 at 200 m), not wrong places, at the declared gap.

## 6. Cost

- Odometry: one pass over the 200 Hz pulse and gyro samples, 32 ns per sample (vectorised, one thread, under load):
  2.6 us per 0.4 s between query scans on the freeway.
- Agreement test: 24 us per pair in the Python prototype (`aerial/seqcheck.agreeing` builds a k-d tree of one point;
  the test itself is a rotation, a distance and an angle). One test per refused query.
- Memory: the first hypothesis (x, y, yaw) and the odometry pose of the scans of the last 300 m (at 10 Hz on the
  freeway about 110 scans, under 5 KB).
- Time to an answer: causal, none beyond the query scan once the vehicle has driven 200 m since the start (7 s at
  28 m/s); delayed, a median wait of 7.2 s for a later partner.
- The engine itself (back-end median 13 ms per freeway query, [sat_levels.md](sat_levels.md) section 5c) is unchanged.

## 7. Not done, open

- Glen Shields test was not evaluated in M1 and M2 (the ORACLE bound is 1 query of 4,442). The risk side (false
  agreements on its 615 not-in-map queries of set E) was not measured there.
- The yaw rate of the 2025 drives comes from `imu.csv`, the only gyro file of these drives; whether the post-processing
  corrected it is not documented in the folder. Section 5 bounds the effect: with a 0.1 deg/s bias and a 2% scale
  error the rule keeps 0 wrong place at 150 m and more.
- The pulse wheel's mounting of the 2025 calibration was used for the 2020-2022 drives (their `calib/` has no wheel
  file); the pulses per metre of the map drive were used for all drives (the 2020-2022 drives would need 0.5-0.8%
  more, an ORACLE fit that was not used).
- The partner is a query scan (one every 10 m); a vehicle would have every scan (10 Hz). Not tested: the first
  hypotheses of the scans between the queries are not stored.
- Only one partner per query; two or more partners (the satellite's three-view rule) were not tested: the two-view
  rule already gave 0 wrong place from 100 m.
- The tolerance and the gap were declared, not tuned. The numbers at other gaps and tolerances are reported for the
  safety question, not to choose; 100 m with the odometry gives 190 found (0 wrong) but 1 false agreement in the
  stress test at 4 m.
- New answers carry the first group's pose; its tilt is not stored. The class of a new answer uses the yaw error
  (section 2: the same class as with the full rotation error in every accepted query: Glen Shields test 3,817 and
  3,822, freeway 8,356 and 8,506).

## 8. Files and commands

- Code (no engine file changed): `src/ellipse_recog/limits/scanpair.py` (partner choice, agreement, motion noise; uses
  `aerial/seqcheck.agreeing`), `src/ellipse_recog/limits/odometry.py` (wheel odometry); tests
  `tests/test_scanpair.py`, `tests/test_odometry.py`. Scripts `scripts/limits/ls_lib.py` (loader of the stored runs),
  `ls_m0.py`, `ls_m1.py` (M1, and M2 with `--motion odo`), `ls_odo.py`, `ls_table.py` (recount from a per-query file).
- Outputs in `data/work/demos/limits/ls/`: `ls-m0.md`, `ls-m0-shared-{gs,fw}.csv`, `ls-m0-summary.json`, `ls-m1.md`,
  `ls-m1-summary.csv`, `ls-odo.md`, `ls-odo-calib.json`, `ls-odo-fw.csv`, `ls-m2.md`, `ls-m2-summary.csv`,
  `ls-tables-D200.md`, and the stress test `ls-odo-s0.02-b0.1.md`, `ls-odo-fw-s0.02-b0.1.csv`, `ls-m2-s0.02-b0.1.md`,
  `ls-m2-s0.02-b0.1-summary.csv`.
- Per-query files in `data/work/demos/limits/tables/`: `ls-fw-<ref|obj>-<causal|delayed>-D<D>.csv` (M1),
  `...-odo.csv` (M2), `...-odo-s0.02-b0.1.csv` (stress test); 84 files.
- Reproduce (from the repository root, data under `data/`):

      env -u PYTHONPATH uv run python scripts/limits/ls_m0.py gs fw
      env -u PYTHONPATH uv run python scripts/limits/ls_m1.py
      env -u PYTHONPATH uv run python scripts/limits/ls_odo.py fw
      env -u PYTHONPATH uv run python scripts/limits/ls_m1.py --motion odo
      env -u PYTHONPATH uv run python scripts/limits/ls_odo.py fw --scale-err 0.02 --gyro-bias-dps 0.1
      env -u PYTHONPATH uv run python scripts/limits/ls_m1.py --motion odo --odo-tag=-s0.02-b0.1
      env -u PYTHONPATH uv run python scripts/limits/ls_table.py ls-fw-obj-causal-D200-odo
