# Agreement of two scans on Boreas: the multi-view decision of the satellite demo for LiDAR (agent "lseq", 2026-11-25)

Question of the user (2026-11-25): does the geometry-only decision with two views ([sat_seq.md](sat_seq.md)) help
the LiDAR reference on Boreas? Method: triples, `ours_gpu_tri_comb` ("reference") and the same with the object check
`engine.extra.levels = {mode = "objcheck", rule = "compact3", key_tol = 0.8}` ("object check",
`ours_gpu_tri_comb_lv2o3`). Splits: Glen Shields test and the freeway (Boreas Road Trip, "RT"); both are held-out
data: nothing was tuned on them, the settings of section 3 were declared before the first M1 run. Found = within 2 m
and 5 deg; near = other answers within 15 m; wrong place = beyond 15 m; no in-map label by distance. Run ids and
files: `ls-`. Progress file: `data/work/demos/_status/lseq.md`. No engine file was changed; no engine was run.

## Summary

(Filled in after M1.)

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
  most in FC (the other carriageway, 30-50 m from the map drive).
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
