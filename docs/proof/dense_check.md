# Dense check of the stored false answers (planned experiment M29, 2026-12-25)

**Question.** Does a dense (point-cloud) check at the answered pose separate the 20 stored false answers of the
two-test design ([fp_audit.md](../fp_audit.md) section 2) from the found answers of the same sets?

**This is an audit after the fact.** The method does no dense registration and stores no point cloud. Nothing here
changes the method, a threshold or a result row. The ground truth is read only for the stored labels and the choice
of the sample.

Code: `scripts/proof/dense_check.py` (`run --part car`, `run --part rt`, `table`). Work files (not in git):
`/media/leonard/T9/ellipse-recog/dense_check/` (`car.jsonl`, `rt.jsonl`, `summary.json`).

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
  is the pose of the current scan).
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

- Accumulated rows use the current scan only, not the 60 m window moved by the odometry. A window check would remove
  the far-from-map tail of the KITTI found answers and might change row 2.
- No refused out-of-map queries as a reference (the plan of critique_checks.md check 4 named them); the found and
  near samples are the reference here.
- Sets without false answers (KITTI global localisation, MulRan across sessions, NCLT, Sejong, other Road Trip routes)
  are not sampled.
