# Stored rows scored with the corrected truth of the full registration (2026-12-30)

Question: how do the numbers of [final_calibrated.md](final_calibrated.md) change when the corrected truth of the full
registration chain ([truth_check_nclt_rt.md](truth_check_nclt_rt.md)) replaces the stored truth on the Road Trip
summer loops and on the six NCLT test sessions?

Status: Road Trip done; NCLT follows when the chain has written its truth files. Only stored rows are scored, except
the Road Trip rows with earlier scans: they were run again unchanged to obtain their answer poses, and equal the
stored rows on every query (section 3.3). Design (answer iff S >= 3, G >= 3, Fc >= 3), rows and thresholds are those
of final_calibrated.md; nothing under `src/` or `configs/` changed. Branch `exp/rescore-truth`.

Commands (processor only, a few minutes each; the first line uses the GPU lock, about 10 minutes):

```
scripts/final_f/chain_rt_pose.sh
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/final_rescored.py rt
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/final_rescored.py nclt
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/final_rescored.py tables
```

Code: [final_rescored.py](../../scripts/proof/final_rescored.py) (imports final_calibrated.py; the numbers that
final_calibrated.py prints are not changed). Outputs: `/media/leonard/T9/ellipse-recog/final_rescored/` (`rt.json`,
`nclt.json`, `tables.md`, `rows/`, `logs/`).

## 1. Road Trip loops: results

Recall = TP / queries. Precision = TP / (TP + FP). "FP -> TP / TP -> FP": answers whose label changes between the
two truths. The rows with earlier scans carry the answer pose of the run of section 3.3.

### 1.1 Road Trip loop 2025-07-18, same direction

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 11,189 | 9,105 | 1,403 | 0 | 86.65 | 81.37 | 10,494 | 14 | 0 | 99.87 | 93.79 | 1,389 / 0 |
| Ours, with earlier scans (repair A) | 11,189 | 9,347 | 1,506 | 0 | 86.12 | 83.54 | 10,839 | 14 | 0 | 99.87 | 96.87 | 1,492 / 0 |
| Ours, union (single scan first) | 11,189 | 9,355 | 1,527 | 0 | 85.97 | 83.61 | 10,868 | 14 | 0 | 99.87 | 97.13 | 1,513 / 0 |
| BEVPlace++ (development threshold, row A) | 11,189 | 9,448 | 1,705 | 0 | 84.71 | 84.44 | 11,100 | 53 | 0 | 99.52 | 99.20 | 1,653 / 1 |
| EgoNN (development threshold, row A) | 11,189 | 9,458 | 1,699 | 0 | 84.77 | 84.53 | 11,113 | 44 | 0 | 99.61 | 99.32 | 1,656 / 1 |
| Scan Context (development threshold, row A) | 11,189 | 8,453 | 2,644 | 115 | 76.17 | 75.55 | 10,478 | 619 | 114 | 94.42 | 93.65 | 2,069 / 44 |
| BTC (development threshold, row A) | 11,189 | 2,404 | 248 | 5 | 90.65 | 21.49 | 2,638 | 14 | 5 | 99.47 | 23.58 | 234 / 0 |

### 1.2 Road Trip loop 2025-07-18, opposite direction

No queries in this direction.

### 1.3 Road Trip loop 2025-08-06, same direction

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 9,510 | 8,311 | 1,153 | 0 | 87.82 | 87.39 | 9,461 | 3 | 0 | 99.97 | 99.48 | 1,151 / 1 |
| Ours, with earlier scans (repair A) | 9,510 | 8,302 | 1,201 | 0 | 87.36 | 87.30 | 9,473 | 30 | 0 | 99.68 | 99.61 | 1,175 / 4 |
| Ours, union (single scan first) | 9,510 | 8,347 | 1,161 | 0 | 87.79 | 87.77 | 9,501 | 7 | 0 | 99.93 | 99.91 | 1,158 / 4 |
| BEVPlace++ (development threshold, row A) | 9,510 | 7,717 | 1,049 | 0 | 88.03 | 81.15 | 8,752 | 14 | 0 | 99.84 | 92.03 | 1,036 / 1 |
| EgoNN (development threshold, row A) | 9,510 | 8,299 | 1,150 | 0 | 87.83 | 87.27 | 9,446 | 3 | 0 | 99.97 | 99.33 | 1,148 / 1 |
| Scan Context (development threshold, row A) | 9,510 | 6,308 | 1,362 | 4 | 82.24 | 66.33 | 7,077 | 593 | 4 | 92.27 | 74.42 | 812 / 43 |
| BTC (development threshold, row A) | 9,510 | 5,452 | 638 | 11 | 89.52 | 57.33 | 6,043 | 47 | 11 | 99.23 | 63.54 | 592 / 1 |

### 1.4 Road Trip loop 2025-08-06, opposite direction

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 48 | 44 | 4 | 0 | 91.67 | 91.67 | 48 | 0 | 0 | 100.00 | 100.00 | 4 / 0 |
| Ours, with earlier scans (repair A) | 48 | 44 | 4 | 0 | 91.67 | 91.67 | 48 | 0 | 0 | 100.00 | 100.00 | 4 / 0 |
| Ours, union (single scan first) | 48 | 44 | 4 | 0 | 91.67 | 91.67 | 48 | 0 | 0 | 100.00 | 100.00 | 4 / 0 |
| BEVPlace++ (development threshold, row A) | 48 | 44 | 4 | 0 | 91.67 | 91.67 | 48 | 0 | 0 | 100.00 | 100.00 | 4 / 0 |
| EgoNN (development threshold, row A) | 48 | 43 | 5 | 0 | 89.58 | 89.58 | 47 | 1 | 0 | 97.92 | 97.92 | 4 / 0 |
| Scan Context (development threshold, row A) | 48 | 34 | 8 | 0 | 80.95 | 70.83 | 36 | 6 | 0 | 85.71 | 75.00 | 2 / 0 |
| BTC (development threshold, row A) | 48 | 29 | 3 | 0 | 90.62 | 60.42 | 32 | 0 | 0 | 100.00 | 66.67 | 3 / 0 |

### 1.5 Road Trip truth per loop and direction (queries with a corrected truth)

| Loop | Direction | queries | corrected truth | stored truth (quality test failed) | unmatched |
|---|---|---|---|---|---|
| loop 2025-07-18 | same | 11,189 | 11,142 | 47 | 0 |
| loop 2025-08-06 | same | 9,510 | 9,426 | 84 | 0 |
| loop 2025-08-06 | opposite | 48 | 48 | 0 | 0 |

## 2. What the Road Trip numbers show

- **Ours, single scan.** With the corrected truth almost every false positive becomes a true positive: 1,389 of
  1,403 (loop 2025-07-18) and 1,151 + 4 of 1,157 (loop 2025-08-06). The 14 false positives left on loop 2025-07-18
  all lie on queries without a corrected truth (quality test failed; stored truth). On loop 2025-08-06, 3 are left
  (2 on corrected truth, 2.8 m median error). 1 true positive becomes a false positive (loop 2025-08-06). Precision
  99.87% and 99.97% (same direction), 0 at a wrong place.
- **Recall of ours against the baselines.** On loop 2025-07-18 ours gives no answer to 681 of 11,189 queries; recall
  93.79% against 99.20% (BEVPlace++) and 99.32% (EgoNN) with the corrected truth. With the stored truth the three
  were close (81.4%, 84.4%, 84.5%), because the truth error hid the true positives of all of them. On loop
  2025-08-06 ours single scan has 99.48%, EgoNN 99.33%, BEVPlace++ 92.03%.
- **Union of ours** (single scan first): 10,868 TP, 14 FP (loop 2025-07-18; recall 97.13%) and 9,501 TP, 7 FP (loop
  2025-08-06 same direction; recall 99.91%), 0 at a wrong place. 1,513 and 1,158 answers move from FP to TP, 0 and 4
  from TP to FP.
- **Ours with earlier scans alone**: 10,839 TP / 14 FP (loop 2025-07-18) and 9,473 TP / 30 FP (loop 2025-08-06 same
  direction); 4 answers move from TP to FP on loop 2025-08-06.
- **Baselines.** Every baseline gains true positives; no TP count falls. BEVPlace++ and EgoNN keep 53 and 44 false
  positives on loop 2025-07-18 (on the 39 and 30 with a corrected truth the median position error is 0.27 m and
  0.21 m: the angle fails), Scan
  Context keeps about 600 per loop (2.5-2.8 m median error) and 114 and 4 at a wrong place, BTC keeps 5 and 11 at a
  wrong place. Scan Context also loses 44 and 43 true positives (TP -> FP).
- The truth error was a property of the stored truth, not of a method: every method gains, and in about the same
  number (1,389 ours, 1,653 BEVPlace++, 1,656 EgoNN on loop 2025-07-18).

## 3. How the numbers were made

### 3.1 Terms

- **True positive (TP)**: an answer within 2 m (3-D position) and 5 deg (full 3-D angle) of the truth. **False
  positive (FP)**: every other answer. **Wrong place**: an FP more than 15 m from the truth (counted inside FP).
- **Stored truth**: the truth of the stored rows (Road Trip: Applanix `gt_T_map_lidar`; NCLT: `data.Nclt.poses`).
- **Corrected truth**: the registered pose of truth_check.py where the quality test passed (`status == ok`): both
  starts end within 0.5 m and 1 deg, fitness >= 0.5, a map keyframe within 15 m. Where it failed, the stored truth
  is used, for every method (the rule used on MulRan in final_calibrated.md). No query is removed.
- **Rows**: ours single scan (`ours_uf3`, decided again as final_calibrated.py does), ours with earlier scans (repair
  A, `ours_ufa3_odoA` on the car sets, `rt_ours_ufa3` on the Road Trip), union (single scan first, earlier scans where
  the single scan gives no answer). Road Trip baselines: `rtb_eval.load`, development threshold (row A); BEVPlace++,
  EgoNN, Scan Context, BTC. Car baselines: every row of final_calibrated.md (`baseline_frame`).

### 3.2 Join of truth file and stored rows

| Set | Truth file | Key of the truth file | Key of the stored rows | Truth rows | Status ok | Unmatched queries |
|---|---|---|---|---|---|---|
| Road Trip loop 2025-07-18 | `rt_l0718.parquet` | drive, time stamp (us) | drive, time stamp (ours single scan: `fp_audit/frames.pkl`; earlier scans: `rt_ours_ufa3.parquet`; baselines: run files) | 11,189 | 11,142 | 0 for every row (ours 3, baselines 4) |
| Road Trip loop 2025-08-06 | `rt_l0806.parquet` | drive, time stamp (us) | as above | 9,558 | 9,474 | 0 for every row |

Checks: the frame number of the truth file equals the frame number of the single-scan rows on all 11,189 and 9,558
queries; the direction (same / opposite) agrees on every query; no truth row lacks a stored row. The position errors
recomputed from the baseline run files equal those of `rtb_eval.load` (largest difference 0.0). With the stored truth,
every Road Trip count equals final_calibrated.md section 4 (ours single scan, earlier scans, union; the four
baselines).

### 3.3 Answer poses of ours with earlier scans (Road Trip): run again

`rt_ours_ufa3.parquet` (repair A) holds the position error te and the angle error re against the stored truth, but
not the answer pose. These rows were therefore run again on both loops (all 10 query drives, 20,747 queries) with the
same producer (`scripts/final_f/ff_rt.py acc`, which now also writes the answer pose `est`), the same map files, map
statistics (`rt_stats/<map>_f3_accrw.npz`) and A odometry, the design of devel (nothing under `src/` or `configs/`
changed), one processor thread as the stored run, GPU lock shared: `scripts/final_f/chain_rt_pose.sh`, output
`/media/leonard/T9/ellipse-recog/final_rescored/rt_acc_pose/`. About 10 minutes.

Check before use, every query: two-test answer, the design's answer (S >= 3, G >= 3, Fc >= 3), S, G, F, Fc, te and re
equal to the stored rows. Differing rows: **0 of 20,747** (largest difference 0.0 in every column); 0 unmatched; every
answer has a pose. The scoring uses these poses only when this check passes (`final_rescored.py`, `rt_acc_poses`).

Before the run, these answers were scored with bounds from the triangle inequality (commit 558b326e); the exact
counts equal the upper bounds on loop 2025-07-18 and lie inside the ranges on loop 2025-08-06.

### 3.4 The corrected truth uses no method's answer

From [truth_check_nclt_rt.md](truth_check_nclt_rt.md) section 2 and [truth_check.py](../../scripts/proof/truth_check.py)
(`register`): both GICP starts come from the stored truth (the stored pose itself, and the best shift of an occupancy
grid search around it). The answer poses of ours and of BEVPlace++ are in the query list only to measure the fitness
at the answer; they are read after the registered pose and the quality-test outcome are fixed, and the status does not
depend on them. The thresholds of the quality test are those of the MulRan correction (truth_corrected.md), fixed
before any scoring. The export (`truth_check.py export`) writes the pose, the status and the registration measures
only. The same code reproduces the MulRan corrected truth to 0.000 m (median).

## 4. Row files (for precision-recall curves)

`/media/leonard/T9/ellipse-recog/final_rescored/rows/<set>__<row>.parquet`; set = `rt_l0718`, `rt_l0806`, `nclt`;
row = `ours_single`, `ours_accA`, `ours_union`, or the baseline key. One row per query: `seq`, `frame`, `stamp`
(Road Trip), `direction`, `own`, `acc` (answer at the operating threshold), `score` (ours: min(S, G, Fc) where the
two tests were computed; baselines: their stored score), `te`, `re` (stored truth), `te_c`, `re_c` (corrected truth
where it exists, else the stored truth; NaN for bounded answers), `has_c`, `status_c`, `bound`, `te_c_lo`, `te_c_hi`,
`re_c_lo`, `re_c_hi`, `lab_s`, `lab_c` (`TP`, `FP`, `FPW` = FP at a wrong place, `UND` = undetermined, `CTRL` =
answer to a control query, `none`). Size: 14 MB after the Road Trip part.

## 5. NCLT

Follows when the truth files of the six sessions exist.

## 6. Limits

- Ours with earlier scans on the Road Trip: answer poses from a run again of the stored rows (section 3.3), equal to
  the stored rows on every query.
- Queries whose registration failed the quality test keep the stored truth (47 and 84 Road Trip queries); the false
  positives of ours on loop 2025-07-18 are all on such queries.
