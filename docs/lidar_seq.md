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

Script `scripts/limits/ls_m1.py`; per-query files `data/work/demos/limits/tables/ls-fw-<ref|obj>-<causal|delayed>-D<D>.csv`.
