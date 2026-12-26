# Dense check of the stored false answers (planned experiment M29, 2026-12-25)

**Question.** Does a dense (point-cloud) check at the answered pose separate the 20 stored false answers of the
two-test design ([fp_audit.md](../fp_audit.md) section 2) from the found answers of the same sets?

**This is an audit after the fact.** The method does no dense registration and stores no point cloud. Nothing here
changes the method, a threshold or a result row. The ground truth is read only for the stored labels and the choice
of the sample.

Code: `scripts/proof/dense_check.py` (`run --part car`, `run --part rt`, `table`; second run of 2026-12-26:
`window`, `heldout`, `odo`, `hard`, `table2`, chained by `scripts/proof/dense_check2.sh`). Work files (not in git):
`/media/leonard/T9/ellipse-recog/dense_check/` (`car.jsonl`, `rt.jsonl`, `summary.json`; second run:
`window_{car,rt}.jsonl`, `held_{car,rt}.jsonl`, `held_false_odo.jsonl`, `held_false_hard.jsonl`, `summary2.json`,
`table2.txt`).

## 1. Terms

- **Found / near / false answer.** Found: within 2 m and 5 deg of the truth. Near: within 15 m but not found. False
  answer: more than 15 m from the truth.
- **Map scan.** The map keyframe (2 m keyframes of the map) nearest in the horizontal plane to the answered position.
  Loop closure (KITTI, MulRan): keyframes of the frames of the map block (`lc.block_limit`). Road Trip: keyframes of
  the map drive.
- **Fitness (fit).** The query scan (0.25 m voxels) is put at the answered pose. Fitness is the share of its points
  that have a point of the map scan (0.25 m voxels) within 0.5 m. This is the definition of the DCC03 check
  (`scripts/fp_audit/dcc03_check.py`) and of [mulran_truth_check.md](../mulran_truth_check.md).
- **fit_u.** The same against the union of the 3 nearest map keyframes.
- **fit_reg, shift.** Fitness after GICP (small_gicp, 3-stage schedule of `truth_check.py`: 1.0 / 0.5 / 0.25 m voxels)
  started at the answered pose, and the distance (m, deg) that the registration moves the pose. Reported apart.
- **Accumulated rows** (`ours_ufa`): the query cloud is the current scan only, not the 60 m window (the answered pose
  is the pose of the current scan). Section 8 scores the same answers with the whole window.
- **Threshold A.** 1 % value of the fitness of all 1,200 found answers of the sample.
- **Threshold B.** 1 % value of the fitness of the 1,123 found answers that have a map keyframe within 15 m of the
  answered position. This distance is known without the truth. Answers with no map keyframe within 15 m are not
  checked (kept) under B.
- **F.** Combined evidence of the count and the object count ([final_design_f.md](../final_design_f.md) section 7);
  values from [critique_checks.md](critique_checks.md) table 1.5.

## 2. Sample

| Set | Row | False answers | Found (sample) | Near (sample) |
|---|---|---|---|---|
| MulRan loop closure (mlc) | single scan | 1 | 200 | 27 (all) |
| KITTI loop closure (klc) | accumulated | 1 | 200 | 15 (all) |
| Road Trip city route (rt_glen) | single scan | 9 | 200 | 6 (all) |
| Road Trip city route (rt_glen) | accumulated | 6 | 200 | 9 (all) |
| Road Trip short road (rt_short) | single scan | 1 | 200 | 1 (all) |
| Road Trip loop of 2024-12-04 (rt_l1204) | accumulated | 2 | 200 | 30 of 328 |

Random sample with fixed seed 20261225 (`numpy.random.default_rng`). 1,308 checks, all scans read: **20 of 20 false
answers checked**, none "not checked".

## 3. Result per set (fitness at the answered pose)

| Set | Row | Kind | n | fit median (1 % / 5 % / min) | fit_u median | fit_reg median |
|---|---|---|---|---|---|---|
| klc | accumulated | found | 200 | 0.852 (0.048 / 0.138 / 0.010) | 0.924 | 0.872 |
| klc | accumulated | near | 15 | 0.403 (0.337 / 0.348 / 0.334) | 0.499 | 0.788 |
| klc | accumulated | false | 1 | 0.523 | 0.615 | 0.524 |
| mlc | single | found | 200 | 0.843 (0.409 / 0.481 / 0.372) | 0.934 | 0.855 |
| mlc | single | near | 27 | 0.611 (0.567 / 0.573 / 0.566) | 0.730 | 0.634 |
| mlc | single | false | 1 | 0.266 | 0.335 | 0.382 |
| rt_glen | single | found | 200 | 0.730 (0.499 / 0.590 / 0.400) | 0.815 | 0.736 |
| rt_glen | single | near | 6 | 0.346 (0.232 / 0.249 / 0.228) | 0.410 | 0.679 |
| rt_glen | single | false | 9 | 0.351 (0.214 / 0.233 / 0.209) | 0.394 | 0.369 |
| rt_glen | accumulated | found | 200 | 0.745 (0.541 / 0.593 / 0.449) | 0.825 | 0.747 |
| rt_glen | accumulated | near | 9 | 0.365 (0.322 / 0.327 / 0.321) | 0.446 | 0.681 |
| rt_glen | accumulated | false | 6 | 0.318 (0.182 / 0.201 / 0.177) | 0.367 | 0.341 |
| rt_l1204 | accumulated | found | 200 | 0.786 (0.480 / 0.552 / 0.323) | 0.899 | 0.791 |
| rt_l1204 | accumulated | near | 30 | 0.460 (0.245 / 0.275 / 0.235) | 0.561 | 0.777 |
| rt_l1204 | accumulated | false | 2 | 0.293 (0.287 / 0.288 / 0.287) | 0.359 | 0.672 |
| rt_short | single | found | 200 | 0.841 (0.622 / 0.699 / 0.554) | 0.932 | 0.842 |
| rt_short | single | near | 1 | 0.411 | 0.474 | 0.624 |
| rt_short | single | false | 1 | 0.594 | 0.677 | 0.778 |

The low tail of the KITTI found answers (12 of 200 below 0.174) are accumulated answers 30-72 m from the nearest map
keyframe: the 60 m window reaches the map, the current scan does not. 54 of the 200 KITTI found answers have no map
keyframe within 15 m. This is the reason for threshold B.

DCC03 / 2795 gives 0.266 at the answered pose and 0.382 after GICP (fp_audit.md 10.2: 0.26 and 0.40 with map scan
976; here map scan 975), so the numbers compare.

## 4. Every false answer

"Map scan": map frame (car sets) or scan time stamp (Road Trip), with its distance to the answered position.

| # | Set | Row | Query | Answer to truth (m) | F | Map scan (dist m) | fit | fit_u | fit_reg | shift (m / deg) | below A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mlc | single | DCC03 / 2795 | 197.4 | 3.73 | 975 (0.9) | 0.266 | 0.335 | 0.382 | 1.44 / 8.2 | no / yes |
| 2 | klc | accumulated | 08 / 913 | 68.2 | 3.18 | 603 (1.2) | 0.523 | 0.615 | 0.524 | 2.60 / 0.4 | no / no |
| 3 | rt_glen | single | 2024-12-03-13-13 / 861 | 2855.9 | 3.41 | 1606417961256165 (8.1) | 0.394 | 0.446 | 0.397 | 2.32 / 0.4 | no / yes |
| 4 | rt_glen | single | 2024-12-03-13-13 / 863 | 2871.5 | 3.35 | 1606417961463471 (9.1) | 0.379 | 0.429 | 0.382 | 1.09 / 2.8 | no / yes |
| 5 | rt_glen | single | 2024-12-10-12-07 / 831 | 2733.9 | 2.54 | 1606417962915283 (9.2) | 0.351 | 0.394 | 0.369 | 2.22 / 1.3 | no / yes |
| 6 | rt_glen | single | 2024-12-10-12-07 / 851 | 2856.5 | 2.43 | 1606417962500122 (6.3) | 0.365 | 0.407 | 0.400 | 1.58 / 5.4 | no / yes |
| 7 | rt_glen | single | 2024-12-10-12-07 / 1113 | 3737.6 | 2.40 | 1606417358629219 (2.1) | 0.209 | 0.275 | 0.256 | 3.34 / 5.4 | no / yes |
| 8 | rt_glen | single | 2024-12-10-12-38 / 814 | 2723.0 | 2.58 | 1606417350955399 (4.1) | 0.317 | 0.362 | 0.353 | 2.27 / 3.2 | no / yes |
| 9 | rt_glen | single | 2024-12-10-12-56 / 1 | 5540.3 | 2.78 | 1606417732172821 (1.1) | 0.317 | 0.366 | 0.317 | 4.57 / 2.7 | no / yes |
| 10 | rt_glen | single | 2024-12-10-12-56 / 704 | 2824.8 | 2.93 | 1606417962085297 (4.9) | 0.396 | 0.449 | 0.434 | 3.05 / 5.9 | no / yes |
| 11 | rt_glen | single | 2024-12-10-12-56 / 897 | 811.8 | 2.34 | 1606417693076569 (14.6) | 0.270 | 0.338 | 0.305 | 1.34 / 1.6 | no / yes |
| 12 | rt_short | single | 2024-12-04-15-10 / 85 | 16.4 | 2.62 | 1733340635140747 (11.2) | 0.594 | 0.677 | 0.778 | 16.47 / 1.3 | no / no |
| 13 | rt_glen | accumulated | 2024-12-03-13-13 / 6756 | 2856.0 | 3.16 | 1606417961256165 (8.1) | 0.388 | 0.440 | 0.397 | 2.30 / 0.4 | no / yes |
| 14 | rt_glen | accumulated | 2024-12-10-12-07 / 6941 | 3984.7 | 2.14 | 1606417345147766 (1.5) | 0.177 | 0.213 | 0.254 | 1.49 / 2.3 | no / yes |
| 15 | rt_glen | accumulated | 2024-12-10-12-07 / 7354 | 3998.2 | 2.67 | 1606417694735565 (10.6) | 0.274 | 0.356 | 0.282 | 5.59 / 5.0 | no / yes |
| 16 | rt_glen | accumulated | 2024-12-10-12-38 / 3960 | 1841.6 | 2.69 | 1606417961878021 (11.5) | 0.302 | 0.351 | 0.320 | 8.53 / 3.4 | no / yes |
| 17 | rt_glen | accumulated | 2024-12-10-12-38 / 5156 | 2726.5 | 2.44 | 1606417350747955 (4.0) | 0.342 | 0.388 | 0.363 | 6.30 / 1.0 | no / yes |
| 18 | rt_glen | accumulated | 2024-12-10-12-38 / 5180 | 2777.5 | 2.46 | 1606417350747955 (4.1) | 0.333 | 0.378 | 0.367 | 11.37 / 4.2 | no / yes |
| 19 | rt_l1204 | accumulated | 2024-12-04-11-56 / 3752 | 16.2 | 19.98 | 1733331099799805 (0.2) | 0.287 | 0.350 | 0.686 | 16.24 / 0.5 | no / yes |
| 20 | rt_l1204 | accumulated | 2024-12-04-12-08 / 3381 | 15.6 | 23.59 | 1733331098237182 (1.5) | 0.299 | 0.369 | 0.657 | 15.61 / 0.4 | no / yes |

All 20 answered positions have a map keyframe within 15 m, so all 20 are checked under B.

## 5. Rejection at the fixed thresholds

Thresholds fixed on the found sample only; the false answers did not enter them.

| Score | Threshold A | False answers rejected (of 20) | Found answers lost (of 1,200) | Threshold B | False answers rejected (of 20) | Found answers lost (of 1,123 checked) | Near rejected (of 88) |
|---|---|---|---|---|---|---|---|
| fit (at the answered pose) | 0.174 | 0 | 12 | 0.475 | **18** | **12** | 45 |
| fit_u (3 map scans) | 0.246 | 1 | 12 | 0.561 | 18 | 12 | 43 |
| fit_reg (after GICP) | 0.191 | 0 | 12 | 0.512 | 16 | 12 | 2 |

Readings:
- **Threshold A rejects nothing.** It is set by the KITTI accumulated found answers far from the map (section 3).
- **Threshold B (fit) rejects 18 of 20** at a cost of 12 of 1,123 checked found answers (1 %, by construction of the
  threshold); 77 found answers with no map keyframe within 15 m stay unchecked. The 2 that pass: row 2 (KITTI 08 /
  913, the same road driven in the opposite direction, fit 0.523) and row 12 (short road, 16.4 m along the same road,
  fit 0.594).
- Rows 12, 19 and 20 are along-road shifts of about 16 m: GICP from the answered pose moves 15.6-16.5 m to the true
  place (shift equals the answer error) and the fitness rises to 0.66-0.78. A dense refinement would turn them into
  found answers; after refinement they pass the check, so fit_reg rejects fewer (16).
- With a threshold per set (1 % of that set's found sample), 19 of 20 fall below their own set's level; this is not a
  single fixed rule (the KITTI level is 0.048) and is given only as a reading.
- The false answers lie in the range of the near answers (0.18-0.59 against near medians 0.35-0.61): a dense check
  separates "in the right place" from "near or wrong", not "near" from "wrong".

## 6. Time per check

Median over the 1,308 checks, processor, 2 threads:

| Step | Car sets (KITTI, MulRan; NAS) | Road Trip (T9 disk) |
|---|---|---|
| Read query scan and 3 map scans | 5.7 s | 0.10 s |
| Fitness at the answered pose (voxel filter, k-d tree, query) | 0.016 s | 0.058 s |
| GICP from the answered pose (3 stages) | 0.07 s | 0.24 s |

Road Trip query scans have about 78,000 points after the 0.25 m voxel filter, car scans about 22,000. The check
itself costs 0.02-0.06 s; the read of the map scans dominates. It needs the map scans, which the method does not
store.

![dense check](../figures/proof/dense_check.png)

## 7. Not done

- Accumulated rows use the current scan only, not the 60 m window moved by the odometry. Done in section 8.
- No refused out-of-map queries as a reference (the plan of critique_checks.md check 4 named them); the found and
  near samples are the reference here.
- Sets without false answers (KITTI global localisation, MulRan across sessions, NCLT, Sejong, other Road Trip routes)
  are not sampled.

## 8. Accumulated answers scored with the whole window (second run, 2026-12-26)

**Window cloud.** The query cloud of an accumulated answer is the window of the method
(`scripts/lidar_benchmarks/lc.py`, `Accum.views` and `Accum.query`): the query scan plus one earlier scan of the same
drive at every 10 m of odometry path, back to 60 m, moved into the query frame by the chained odometry. The method
drops the oldest scans when its landmark room is full; the stored row gives the number of views it used (`views`), so
the first `views - 1` earlier scans are taken. Odometry: the one of the stored rows (the stored odometry, before repair
A: KITTI `kitti_lc/kf/<seq>/rel.npy`, Road Trip `boreas_rt_full/odo/rel_<drive>.npy`). Same answered pose, same map
scans (nearest map keyframe; 3 nearest for fit_u), same fitness definition, same 0.25 m voxels. "Newest" is the value
of the current scan alone (sections 3-5; computed again in this run: 663 of 663 equal to the stored values).

Cases: every accumulated answer of the sample of section 2 (KITTI 216, city route 215, loop of 2024-12-04 232; 663,
none "not checked"). Views used: 6 in 567 answers, 1-5 in 96.

| Set | Kind | n | fit newest, median (min / max) | fit window, median (min / max) | fit_u newest, median | fit_u window, median |
|---|---|---|---|---|---|---|
| klc | false | 1 | 0.523 | 0.272 | 0.615 | 0.351 |
| klc | found | 200 | 0.852 (0.010 / 0.984) | 0.453 (0.170 / 0.616) | 0.924 | 0.544 |
| klc | near | 15 | 0.403 (0.334 / 0.576) | 0.248 (0.196 / 0.320) | 0.499 | 0.332 |
| rt_glen | false | 6 | 0.318 (0.177 / 0.388) | 0.211 (0.121 / 0.251) | 0.367 | 0.272 |
| rt_glen | found | 200 | 0.745 (0.449 / 0.859) | 0.516 (0.296 / 0.710) | 0.825 | 0.629 |
| rt_glen | near | 9 | 0.365 (0.321 / 0.459) | 0.409 (0.345 / 0.482) | 0.446 | 0.508 |
| rt_l1204 | false | 2 | 0.293 (0.287 / 0.299) | 0.364 (0.362 / 0.367) | 0.359 | 0.472 |
| rt_l1204 | found | 200 | 0.786 (0.323 / 0.941) | 0.560 (0.307 / 0.770) | 0.899 | 0.695 |
| rt_l1204 | near | 30 | 0.460 (0.235 / 0.567) | 0.474 (0.311 / 0.540) | 0.561 | 0.611 |
| all | false | 9 | 0.302 (0.177 / 0.523) | 0.235 (0.121 / 0.367) | 0.369 | 0.293 |
| all | found | 600 | 0.774 (0.010 / 0.984) | 0.506 (0.170 / 0.770) | 0.877 | 0.629 |
| all | near | 54 | 0.423 (0.235 / 0.576) | 0.421 (0.196 / 0.540) | 0.516 | 0.544 |

Rejections of the accumulated answers at the thresholds of section 5 (unchanged; set on the newest-scan values).
Under B only answers with a map keyframe within 15 m are counted.

| Score | Threshold | Kind | n | Rejected, newest | Rejected, window |
|---|---|---|---|---|---|
| fit | A 0.174 | false | 9 | 0 | 1 |
| fit | A 0.174 | found | 600 | 12 | 1 |
| fit | A 0.174 | near | 54 | 0 | 0 |
| fit | B 0.475 | false | 9 | 8 | 9 |
| fit | B 0.475 | found | 542 | 4 | 165 |
| fit | B 0.475 | near | 54 | 38 | 38 |
| fit_u | A 0.246 | false | 9 | 1 | 2 |
| fit_u | A 0.246 | found | 600 | 12 | 1 |
| fit_u | B 0.561 | false | 9 | 8 | 9 |
| fit_u | B 0.561 | found | 542 | 4 | 117 |
| fit_u | B 0.561 | near | 54 | 36 | 29 |

Readings:
- With the window, the found answers of all three sets move down (pooled median 0.774 to 0.506) and their spread
  narrows (KITTI minimum 0.010 to 0.170). The window holds 3.4-3.6 times the voxels of one scan (median KITTI 21,600
  against 76,800; Road Trip 75,700 against 255,800); the map side stays 1 or 3 map scans.
- KITTI 08 / 913 (row 2 of section 4): 0.523 newest, 0.272 window. It is the only accumulated false answer above 0.475
  with the newest scan.
- The thresholds A and B were set on newest-scan values; at B, the window value rejects 165 of 542 found answers. The
  1 % value of the window fit among the 542 found answers with a map keyframe within 15 m is 0.299 (among all 600:
  0.277); it is given as a value only, no threshold is set from it.

## 9. Held-out test of the frozen rule (second run, 2026-12-26)

**Frozen rule.** Threshold B of section 5 on fit, not changed: an answer whose answered position has a map keyframe
within 15 m (horizontal) is rejected when fit < 0.475; other answers are not checked (kept). Newest scan only, as in
sections 3-5.

**New sample.** Same sets, rows and strata as section 2. Before the draw, every query of the first sample (any kind,
either row of the set; Road Trip by drive and scan time stamp, car sets by sequence and frame) is removed from the
pools. Then `numpy.random.default_rng(20261226)` draws, per set and row in the order of section 2, 200 found answers
without replacement; near answers: all that are left. The first sample used every near answer except 298 of the loop
of 2024-12-04, so the new near answers are those 298. 1,498 checks, none "not checked"; no query is in both samples.

| Sample | Found: drawn | Found: checked under B | Found: rejected (%, 95 % interval) | Near: drawn | Near: checked | Near: rejected (%, 95 % interval) |
|---|---|---|---|---|---|---|
| First (sections 2-5, seed 20261225) | 1,200 | 1,123 | 12 (1.07 %, [0.55, 1.86]) | 88 | 87 | 44 (50.6 %, [39.6, 61.5]) |
| Held out (seed 20261226) | 1,200 | 1,128 | **15 (1.33 %, [0.75, 2.18])** | 298 | 298 | 175 (58.7 %, [52.9, 64.4]) |

Interval: exact binomial (Clopper-Pearson), 95 %. In the first sample the threshold is the 1 % value of these same
1,123 answers, so 12 is fixed by construction; in the held-out sample it is not. Section 5 gives 45 of 88 near answers
rejected: that count includes the one near answer with no map keyframe within 15 m (rt_short); with the gate it is
44 of 87.

Per set (found answers checked under B / rejected; near answers in the last column):

| Set | Row | First: found | Held out: found | First: near | Held out: near |
|---|---|---|---|---|---|
| klc | accumulated | 146 / 0 | 148 / 0 | 15 / 12 | - |
| mlc | single | 198 / 7 | 198 / 13 | 27 / 0 | - |
| rt_glen | single | 197 / 1 | 196 / 1 | 6 / 6 | - |
| rt_glen | accumulated | 196 / 2 | 197 / 0 | 9 / 9 | - |
| rt_l1204 | accumulated | 200 / 2 | 200 / 1 | 30 / 17 | 298 / 175 |
| rt_short | single | 186 / 0 | 189 / 0 | 0 / 0 | - |

### 9.1 False answers outside the 20

The 20 false answers of section 4 are all the false answers of the two-test design on the stored rows; they cannot be
held out. Two other documents list false answers that are not among the 20. They were scored with the frozen rule.

**Loop closure with maps from odometry poses** ([lc_odometry_maps.md](lc_odometry_maps.md)): every answer more than
15 m from the truth with two tests, 20 (KITTI single scan 1, KITTI accumulated 9, MulRan accumulated 10). Map side:
the odometry block map as the method had it (keyframes and poses from the chained odometry: KITTI repair A
`rel_a.npy`, MulRan the stored `rel.npy`); answered pose from the stored query rows (`lc_odo/odo/q`). Gate distance:
horizontal distance from the answered position to the nearest odometry-map keyframe.

| Set | Row | Query | Answer to truth (m) | F | Map keyframe (m) | fit | fit window | Frozen rule |
|---|---|---|---|---|---|---|---|---|
| klc | single | 02 / 296 | 225.5 | 2.58 | 19.7 | 0.141 | - | not checked |
| klc | accumulated | 02 / 4336 | 155.7 | 2.99 | 6.5 | 0.588 | 0.390 | kept |
| klc | accumulated | 08 / 864 | 101.6 | 2.79 | 0.4 | 0.556 | 0.252 | kept |
| klc | accumulated | 08 / 888 | 76.1 | 2.95 | 0.4 | 0.488 | 0.254 | kept |
| klc | accumulated | 08 / 894 | 66.5 | 3.70 | 1.4 | 0.512 | 0.253 | kept |
| klc | accumulated | **08 / 933** | 89.7 | **4.21** | 0.8 | 0.449 | 0.252 | rejected |
| klc | accumulated | 08 / 948 | 107.8 | 3.55 | 0.4 | 0.484 | 0.274 | kept |
| klc | accumulated | 08 / 951 | 79.8 | 3.42 | 0.9 | 0.495 | 0.266 | kept |
| klc | accumulated | 08 / 958 | 92.2 | 2.83 | 1.4 | 0.482 | 0.271 | kept |
| klc | accumulated | 08 / 3302 | 148.2 | 2.54 | 0.9 | 0.504 | 0.264 | kept |
| mlc | accumulated | DCC03 / 5624-5662 (10 answers) | 23.7-27.4 | 11.0-20.2 (all) | 9.1-11.5 | 0.000 (all) | 0.000 (all) | rejected (10) |

Bold: passes the third test F (>= 3.7). The MulRan answers: the nearest map keyframes in the horizontal plane
(frames 3524-3536) lie about 20 m above the answered position in the odometry map (z 21.6 m against 1.6 m); no query
point has a map point within 0.5 m.

**Hard out-of-map queries of the city route** ([hard_city_route.md](hard_city_route.md)): every two-test false answer
of the run on all queries, 21 (single scan 10, accumulated 11). The stored rows hold the 50 hypotheses with position
and heading only, not the full pose. The answered pose is rebuilt from the picked hypothesis (position, heading) and
the tilt (roll and pitch) of the method's deployed answer of the same query. The truth enters only through the 30 m
removal of the hard construction (evaluator). The deployed answer of the same query is scored beside it (its
complete stored pose). Accumulated window: odometry repair A (`odo_fix/A`), as the rows used.

| Row | n | Map keyframe within 15 m | fit of the false answer: median (min / max) | Rejected by the frozen rule | Pass F | Of them rejected | fit of the deployed answer, same queries: min |
|---|---|---|---|---|---|---|---|
| single | 10 | 10 | 0.261 (0.123 / 0.438) | 10 | 3 | 3 | 0.699 |
| accumulated | 11 | 11 | 0.244 (0.166 / 0.438) | 11 | 6 | 6 | 0.521 |

Window values of the 11 accumulated false answers: 0.118-0.277; of their deployed answers: 0.449-0.567.

Totals of the held-out false answers under the frozen rule:

| Source | False answers | Checked (map keyframe within 15 m) | Rejected | Pass F | Pass F and rejected |
|---|---|---|---|---|---|
| Odometry maps | 20 | 19 | 11 | 11 | 11 |
| Hard city route | 21 | 21 | 21 | 9 | 9 |
| All | 41 | 40 | 32 | 20 | 20 |

## 10. The two cautions after the second run

- **Threshold chosen after the fact.** The 15 m gate and the threshold 0.475 were set after threshold A failed, on the
  same answers. Section 9 applies them unchanged to answers that did not enter them: on 1,128 new found answers the
  rule rejects 15 (1.33 %, interval 0.75-2.18 %), on 298 new near answers 175. The false answers that set the choice
  (section 4) cannot be held out; on 41 other false answers it rejects 32 of 41, and 20 of the 20 that also pass F.
  The hard-route poses are rebuilt with the tilt of another answer (section 9.1).
- **Window.** Section 8 scores the 663 accumulated answers with the whole window. At the existing thresholds, which
  were set on newest-scan values, the window rejects 9 of 9 accumulated false answers and 165 of 542 found answers
  (newest scan: 8 of 9 and 4 of 542). The map side was not changed (1 or 3 map scans).
