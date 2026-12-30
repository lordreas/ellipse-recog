# Stored rows scored with the corrected truth of the full registration (2026-12-30)

Question: how do the numbers of [final_calibrated.md](final_calibrated.md) change when the corrected truth of the full
registration chain ([truth_check_nclt_rt.md](truth_check_nclt_rt.md)) replaces the stored truth on the Road Trip
summer loops and on the six NCLT test sessions?

Status: done (Road Trip loops and the six NCLT sessions; precision-recall curves of all car sets, section 7; pose error of the true positives, section 8). Only stored rows are scored, except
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
| NCLT, six test sessions | `nclt_<session>.parquet` (6 files) | session, frame (index of `data.Nclt`) | session, frame (ours: `final_f/rows/nclt_ours_uf3`, `nclt_ours_ufa3_odoA`; poses from `paper_tables/rows/nclt_ours_uf` and `final_f/q/nclt_ours_ufa_all_odoA*.jsonl`; baselines: `baseline_frame`) | 27,970 | 24,347 | 0 for every row (ours 3, baselines 16) |

NCLT: every answer of every row has a stored pose (0 without); no truth row lacks a stored row; with the stored
truth every NCLT count equals final_calibrated.md (all 19 rows).

Checks (Road Trip): the frame number of the truth file equals the frame number of the single-scan rows on all 11,189 and 9,558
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
answer to a control query, `none`). Size: 88 MB (with the run of section 3.3).

## 5. NCLT and the six car sets

All six NCLT truth files exist (chain ended 2026-12-30 03:56). Corrected truth on 24,347 of 27,970 queries (87.0%).
The car-set totals are those of final_calibrated.md with the NCLT rows replaced; the other five sets are unchanged
(corrected truth on MulRan across sessions and Sejong as there).

### 5.1 Six car sets, total: old total (final_calibrated.md) and new total (NCLT corrected truth)

| Row | queries | old total: TP | FP | of which wrong place | precision (%) | recall (%) | new: TP | FP | of which wrong place | precision (%) | recall (%) | NCLT check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 100,036 | 53,473 | 594 | 0 | 98.90 | 53.45 | 53,688 | 379 | 0 | 99.30 | 53.67 | equal |
| Ours, with earlier scans (repair A) | 100,036 | 58,323 | 1,649 | 0 | 97.25 | 58.30 | 58,763 | 1,209 | 0 | 97.98 | 58.74 | equal |
| Ours, union (single scan first) | 100,036 | 61,141 | 1,031 | 0 | 98.34 | 61.12 | 61,463 | 709 | 0 | 98.86 | 61.44 | equal |
| BEVPlace++ | 100,036 | 47,740 | 1,443 | 522 | 97.07 | 47.72 | 47,828 | 1,355 | 522 | 97.24 | 47.81 | equal |
| EgoNN | 100,036 | 19,542 | 277 | 44 | 98.60 | 19.53 | 19,566 | 253 | 44 | 98.72 | 19.56 | equal |
| ImLPR | 100,036 | 19,174 | 2,375 | 366 | 88.98 | 19.17 | 19,146 | 2,403 | 366 | 88.85 | 19.14 | equal |
| UniLGL | 100,036 | 17,641 | 1,587 | 121 | 91.75 | 17.63 | 17,770 | 1,458 | 121 | 92.42 | 17.76 | equal |
| UniLGL, 10 scans | 100,036 | 22,922 | 1,409 | 41 | 94.21 | 22.91 | 23,016 | 1,315 | 41 | 94.60 | 23.01 | equal |
| Scan Context | 100,036 | 18,270 | 766 | 307 | 95.98 | 18.26 | 18,270 | 766 | 307 | 95.98 | 18.26 | equal |
| STD | 84,614 | 2,838 | 594 | 372 | 82.69 | 3.35 | 2,839 | 593 | 372 | 82.72 | 3.36 | equal |
| BTC | 84,614 | 4,405 | 153 | 67 | 96.64 | 5.21 | 4,408 | 150 | 67 | 96.71 | 5.21 | equal |
| SegMap native | 100,036 | 2,378 | 204 | 33 | 92.10 | 2.38 | 2,378 | 204 | 33 | 92.10 | 2.38 | equal |
| SegMap, same scans | 100,036 | 4,735 | 248 | 81 | 95.02 | 4.73 | 4,734 | 249 | 81 | 95.00 | 4.73 | equal |
| SegMap, 10 scans | 100,036 | 1,106 | 77 | 10 | 93.49 | 1.11 | 1,106 | 77 | 10 | 93.49 | 1.11 | equal |
| MapClosures native | 100,036 | 30,303 | 6,800 | 18 | 81.67 | 30.29 | 30,849 | 6,254 | 18 | 83.14 | 30.84 | equal |
| MapClosures, same scans | 100,036 | 20,913 | 3,447 | 4 | 85.85 | 20.91 | 21,165 | 3,195 | 4 | 86.88 | 21.16 | equal |
| BEVPlace++, same scans | 100,036 | 47,915 | 1,217 | 100 | 97.52 | 47.90 | 48,038 | 1,094 | 100 | 97.77 | 48.02 | equal |
| EgoNN, same scans | 100,036 | 8,262 | 173 | 83 | 97.95 | 8.26 | 8,269 | 166 | 83 | 98.03 | 8.27 | equal |
| Scan Context, same scans | 100,036 | 20,273 | 2,154 | 765 | 90.40 | 20.27 | 20,310 | 2,117 | 765 | 90.56 | 20.30 | equal |

NCLT check: the NCLT rows scored here with the stored truth equal the NCLT rows of final_calibrated.md (TP, FP, wrong place).

### 5.2 NCLT, six test sessions

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 27,970 | 20,689 | 264 | 0 | 98.74 | 73.97 | 20,904 | 49 | 0 | 99.77 | 74.74 | 231 / 16 |
| Ours, with earlier scans (repair A) | 27,970 | 23,550 | 1,148 | 0 | 95.35 | 84.20 | 23,990 | 708 | 0 | 97.13 | 85.77 | 560 / 120 |
| Ours, union (single scan first) | 27,970 | 24,428 | 653 | 0 | 97.40 | 87.34 | 24,750 | 331 | 0 | 98.68 | 88.49 | 376 / 54 |
| BEVPlace++ | 27,970 | 19,872 | 364 | 9 | 98.20 | 71.05 | 19,960 | 276 | 9 | 98.64 | 71.36 | 188 / 100 |
| EgoNN | 27,970 | 5,202 | 81 | 2 | 98.47 | 18.60 | 5,226 | 57 | 2 | 98.92 | 18.68 | 39 / 15 |
| ImLPR | 27,970 | 913 | 494 | 5 | 64.89 | 3.26 | 885 | 522 | 5 | 62.90 | 3.16 | 31 / 59 |
| UniLGL | 27,970 | 7,692 | 1,012 | 22 | 88.37 | 27.50 | 7,821 | 883 | 22 | 89.86 | 27.96 | 203 / 74 |
| UniLGL, 10 scans | 27,970 | 9,002 | 819 | 9 | 91.66 | 32.18 | 9,096 | 725 | 9 | 92.62 | 32.52 | 165 / 71 |
| Scan Context | 27,970 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 27,970 | 64 | 2 | 0 | 96.97 | 0.23 | 65 | 1 | 0 | 98.48 | 0.23 | 1 / 0 |
| BTC | 27,970 | 228 | 5 | 0 | 97.85 | 0.82 | 231 | 2 | 0 | 99.14 | 0.83 | 3 / 0 |
| SegMap native | 27,970 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 27,970 | 15 | 12 | 0 | 55.56 | 0.05 | 14 | 13 | 0 | 51.85 | 0.05 | 1 / 2 |
| SegMap, 10 scans | 27,970 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 27,970 | 6,588 | 5,919 | 15 | 52.67 | 23.55 | 7,134 | 5,373 | 15 | 57.04 | 25.51 | 925 / 379 |
| MapClosures, same scans | 27,970 | 3,763 | 2,615 | 1 | 59.00 | 13.45 | 4,015 | 2,363 | 1 | 62.95 | 14.35 | 431 / 179 |
| BEVPlace++, same scans | 27,970 | 20,511 | 655 | 2 | 96.91 | 73.33 | 20,634 | 532 | 2 | 97.49 | 73.77 | 267 / 144 |
| EgoNN, same scans | 27,970 | 2,517 | 42 | 0 | 98.36 | 9.00 | 2,524 | 35 | 0 | 98.63 | 9.02 | 15 / 8 |
| Scan Context, same scans | 27,970 | 2,303 | 191 | 16 | 92.34 | 8.23 | 2,340 | 154 | 16 | 93.83 | 8.37 | 65 / 28 |

### 5.3 NCLT session 2012-02-04

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 4,976 | 4,363 | 6 | 0 | 99.86 | 87.68 | 4,368 | 1 | 0 | 99.98 | 87.78 | 6 / 1 |
| Ours, with earlier scans (repair A) | 4,976 | 4,634 | 153 | 0 | 96.80 | 93.13 | 4,678 | 109 | 0 | 97.72 | 94.01 | 61 / 17 |
| Ours, union (single scan first) | 4,976 | 4,794 | 27 | 0 | 99.44 | 96.34 | 4,808 | 13 | 0 | 99.73 | 96.62 | 18 / 4 |
| BEVPlace++ | 4,976 | 4,125 | 21 | 2 | 99.49 | 82.90 | 4,125 | 21 | 2 | 99.49 | 82.90 | 6 / 6 |
| EgoNN | 4,976 | 1,802 | 14 | 0 | 99.23 | 36.21 | 1,806 | 10 | 0 | 99.45 | 36.29 | 8 / 4 |
| ImLPR | 4,976 | 561 | 306 | 1 | 64.71 | 11.27 | 541 | 326 | 1 | 62.40 | 10.87 | 12 / 32 |
| UniLGL | 4,976 | 2,099 | 145 | 0 | 93.54 | 42.18 | 2,109 | 135 | 0 | 93.98 | 42.38 | 24 / 14 |
| UniLGL, 10 scans | 4,976 | 2,207 | 123 | 0 | 94.72 | 44.35 | 2,211 | 119 | 0 | 94.89 | 44.43 | 17 / 13 |
| Scan Context | 4,976 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 4,976 | 10 | 0 | 0 | 100.00 | 0.20 | 10 | 0 | 0 | 100.00 | 0.20 | 0 / 0 |
| BTC | 4,976 | 72 | 1 | 0 | 98.63 | 1.45 | 73 | 0 | 0 | 100.00 | 1.47 | 1 / 0 |
| SegMap native | 4,976 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 4,976 | 5 | 5 | 0 | 50.00 | 0.10 | 5 | 5 | 0 | 50.00 | 0.10 | 0 / 0 |
| SegMap, 10 scans | 4,976 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 4,976 | 1,823 | 1,288 | 0 | 58.60 | 36.64 | 1,964 | 1,147 | 0 | 63.13 | 39.47 | 228 / 87 |
| MapClosures, same scans | 4,976 | 1,057 | 774 | 0 | 57.73 | 21.24 | 1,125 | 706 | 0 | 61.44 | 22.61 | 117 / 49 |
| BEVPlace++, same scans | 4,976 | 4,036 | 109 | 2 | 97.37 | 81.11 | 4,050 | 95 | 2 | 97.71 | 81.39 | 27 / 13 |
| EgoNN, same scans | 4,976 | 786 | 6 | 0 | 99.24 | 15.80 | 785 | 7 | 0 | 99.12 | 15.78 | 1 / 2 |
| Scan Context, same scans | 4,976 | 677 | 34 | 5 | 95.22 | 13.61 | 680 | 31 | 5 | 95.64 | 13.67 | 10 / 7 |

### 5.4 NCLT session 2012-03-17

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 5,228 | 4,500 | 15 | 0 | 99.67 | 86.07 | 4,513 | 2 | 0 | 99.96 | 86.32 | 13 / 0 |
| Ours, with earlier scans (repair A) | 5,228 | 4,799 | 191 | 0 | 96.17 | 91.79 | 4,866 | 124 | 0 | 97.52 | 93.08 | 85 / 18 |
| Ours, union (single scan first) | 5,228 | 4,981 | 46 | 0 | 99.08 | 95.28 | 4,997 | 30 | 0 | 99.40 | 95.58 | 23 / 7 |
| BEVPlace++ | 5,228 | 4,239 | 24 | 0 | 99.44 | 81.08 | 4,237 | 26 | 0 | 99.39 | 81.04 | 10 / 12 |
| EgoNN | 5,228 | 1,718 | 17 | 1 | 99.02 | 32.86 | 1,720 | 15 | 1 | 99.14 | 32.90 | 8 / 6 |
| ImLPR | 5,228 | 279 | 127 | 0 | 68.72 | 5.34 | 270 | 136 | 0 | 66.50 | 5.16 | 13 / 22 |
| UniLGL | 5,228 | 2,105 | 235 | 11 | 89.96 | 40.26 | 2,138 | 202 | 11 | 91.37 | 40.90 | 45 / 12 |
| UniLGL, 10 scans | 5,228 | 2,426 | 175 | 5 | 93.27 | 46.40 | 2,436 | 165 | 5 | 93.66 | 46.60 | 30 / 20 |
| Scan Context | 5,228 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 5,228 | 38 | 2 | 0 | 95.00 | 0.73 | 39 | 1 | 0 | 97.50 | 0.75 | 1 / 0 |
| BTC | 5,228 | 107 | 3 | 0 | 97.27 | 2.05 | 108 | 2 | 0 | 98.18 | 2.07 | 1 / 0 |
| SegMap native | 5,228 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 5,228 | 8 | 5 | 0 | 61.54 | 0.15 | 6 | 7 | 0 | 46.15 | 0.11 | 0 / 2 |
| SegMap, 10 scans | 5,228 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 5,228 | 1,629 | 1,366 | 0 | 54.39 | 31.16 | 1,762 | 1,233 | 0 | 58.83 | 33.70 | 212 / 79 |
| MapClosures, same scans | 5,228 | 1,338 | 744 | 0 | 64.27 | 25.59 | 1,378 | 704 | 0 | 66.19 | 26.36 | 118 / 78 |
| BEVPlace++, same scans | 5,228 | 4,450 | 80 | 0 | 98.23 | 85.12 | 4,456 | 74 | 0 | 98.37 | 85.23 | 19 / 13 |
| EgoNN, same scans | 5,228 | 827 | 7 | 0 | 99.16 | 15.82 | 829 | 5 | 0 | 99.40 | 15.86 | 2 / 0 |
| Scan Context, same scans | 5,228 | 655 | 36 | 0 | 94.79 | 12.53 | 663 | 28 | 0 | 95.95 | 12.68 | 12 / 4 |

### 5.5 NCLT session 2012-06-15

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 3,635 | 2,634 | 3 | 0 | 99.89 | 72.46 | 2,636 | 1 | 0 | 99.96 | 72.52 | 2 / 0 |
| Ours, with earlier scans (repair A) | 3,635 | 2,973 | 64 | 0 | 97.89 | 81.79 | 2,980 | 57 | 0 | 98.12 | 81.98 | 15 / 8 |
| Ours, union (single scan first) | 3,635 | 3,100 | 28 | 0 | 99.10 | 85.28 | 3,107 | 21 | 0 | 99.33 | 85.47 | 7 / 0 |
| BEVPlace++ | 3,635 | 2,523 | 30 | 0 | 98.82 | 69.41 | 2,525 | 28 | 0 | 98.90 | 69.46 | 8 / 6 |
| EgoNN | 3,635 | 285 | 1 | 0 | 99.65 | 7.84 | 285 | 1 | 0 | 99.65 | 7.84 | 0 / 0 |
| ImLPR | 3,635 | 23 | 11 | 0 | 67.65 | 0.63 | 23 | 11 | 0 | 67.65 | 0.63 | 1 / 1 |
| UniLGL | 3,635 | 681 | 116 | 1 | 85.45 | 18.73 | 688 | 109 | 1 | 86.32 | 18.93 | 13 / 6 |
| UniLGL, 10 scans | 3,635 | 1,001 | 92 | 0 | 91.58 | 27.54 | 1,001 | 92 | 0 | 91.58 | 27.54 | 6 / 6 |
| Scan Context | 3,635 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 3,635 | 9 | 0 | 0 | 100.00 | 0.25 | 9 | 0 | 0 | 100.00 | 0.25 | 0 / 0 |
| BTC | 3,635 | 14 | 0 | 0 | 100.00 | 0.39 | 14 | 0 | 0 | 100.00 | 0.39 | 0 / 0 |
| SegMap native | 3,635 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 3,635 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, 10 scans | 3,635 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 3,635 | 683 | 416 | 2 | 62.15 | 18.79 | 703 | 396 | 2 | 63.97 | 19.34 | 50 / 30 |
| MapClosures, same scans | 3,635 | 372 | 185 | 0 | 66.79 | 10.23 | 388 | 169 | 0 | 69.66 | 10.67 | 27 / 11 |
| BEVPlace++, same scans | 3,635 | 2,736 | 64 | 0 | 97.71 | 75.27 | 2,736 | 64 | 0 | 97.71 | 75.27 | 11 / 11 |
| EgoNN, same scans | 3,635 | 188 | 1 | 0 | 99.47 | 5.17 | 188 | 1 | 0 | 99.47 | 5.17 | 0 / 0 |
| Scan Context, same scans | 3,635 | 192 | 16 | 0 | 92.31 | 5.28 | 193 | 15 | 0 | 92.79 | 5.31 | 3 / 2 |

### 5.6 NCLT session 2012-09-28

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 5,000 | 3,340 | 1 | 0 | 99.97 | 66.80 | 3,339 | 2 | 0 | 99.94 | 66.78 | 1 / 2 |
| Ours, with earlier scans (repair A) | 5,000 | 4,097 | 105 | 0 | 97.50 | 81.94 | 4,106 | 96 | 0 | 97.72 | 82.12 | 29 / 20 |
| Ours, union (single scan first) | 5,000 | 4,247 | 46 | 0 | 98.93 | 84.94 | 4,242 | 51 | 0 | 98.81 | 84.84 | 10 / 15 |
| BEVPlace++ | 5,000 | 3,229 | 82 | 6 | 97.52 | 64.58 | 3,240 | 71 | 6 | 97.86 | 64.80 | 18 / 7 |
| EgoNN | 5,000 | 417 | 15 | 0 | 96.53 | 8.34 | 418 | 14 | 0 | 96.76 | 8.36 | 2 / 1 |
| ImLPR | 5,000 | 5 | 14 | 1 | 26.32 | 0.10 | 6 | 13 | 1 | 31.58 | 0.12 | 1 / 0 |
| UniLGL | 5,000 | 930 | 177 | 2 | 84.01 | 18.60 | 942 | 165 | 2 | 85.09 | 18.84 | 26 / 14 |
| UniLGL, 10 scans | 5,000 | 1,224 | 156 | 0 | 88.70 | 24.48 | 1,231 | 149 | 0 | 89.20 | 24.62 | 17 / 10 |
| Scan Context | 5,000 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 5,000 | 6 | 0 | 0 | 100.00 | 0.12 | 6 | 0 | 0 | 100.00 | 0.12 | 0 / 0 |
| BTC | 5,000 | 14 | 0 | 0 | 100.00 | 0.28 | 14 | 0 | 0 | 100.00 | 0.28 | 0 / 0 |
| SegMap native | 5,000 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 5,000 | 2 | 0 | 0 | 100.00 | 0.04 | 2 | 0 | 0 | 100.00 | 0.04 | 0 / 0 |
| SegMap, 10 scans | 5,000 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 5,000 | 582 | 514 | 3 | 53.10 | 11.64 | 577 | 519 | 3 | 52.65 | 11.54 | 38 / 43 |
| MapClosures, same scans | 5,000 | 350 | 252 | 0 | 58.14 | 7.00 | 377 | 225 | 0 | 62.62 | 7.54 | 41 / 14 |
| BEVPlace++, same scans | 5,000 | 3,629 | 46 | 0 | 98.75 | 72.58 | 3,627 | 48 | 0 | 98.69 | 72.54 | 12 / 14 |
| EgoNN, same scans | 5,000 | 250 | 5 | 0 | 98.04 | 5.00 | 247 | 8 | 0 | 96.86 | 4.94 | 0 / 3 |
| Scan Context, same scans | 5,000 | 321 | 24 | 0 | 93.04 | 6.42 | 324 | 21 | 0 | 93.91 | 6.48 | 10 / 7 |

### 5.7 NCLT session 2012-11-16

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 4,392 | 2,586 | 221 | 0 | 92.13 | 58.88 | 2,783 | 24 | 0 | 99.14 | 63.37 | 203 / 6 |
| Ours, with earlier scans (repair A) | 4,392 | 3,076 | 482 | 0 | 86.45 | 70.04 | 3,381 | 177 | 0 | 95.03 | 76.98 | 338 / 33 |
| Ours, union (single scan first) | 4,392 | 3,264 | 397 | 0 | 89.16 | 74.32 | 3,553 | 108 | 0 | 97.05 | 80.90 | 305 / 16 |
| BEVPlace++ | 4,392 | 2,546 | 184 | 0 | 93.26 | 57.97 | 2,618 | 112 | 0 | 95.90 | 59.61 | 135 / 63 |
| EgoNN | 4,392 | 493 | 29 | 0 | 94.44 | 11.22 | 510 | 12 | 0 | 97.70 | 11.61 | 21 / 4 |
| ImLPR | 4,392 | 45 | 36 | 3 | 55.56 | 1.02 | 45 | 36 | 3 | 55.56 | 1.02 | 4 / 4 |
| UniLGL | 4,392 | 877 | 219 | 0 | 80.02 | 19.97 | 939 | 157 | 0 | 85.68 | 21.38 | 80 / 18 |
| UniLGL, 10 scans | 4,392 | 1,027 | 188 | 1 | 84.53 | 23.38 | 1,095 | 120 | 1 | 90.12 | 24.93 | 83 / 15 |
| Scan Context | 4,392 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 4,392 | 1 | 0 | 0 | 100.00 | 0.02 | 1 | 0 | 0 | 100.00 | 0.02 | 0 / 0 |
| BTC | 4,392 | 14 | 1 | 0 | 93.33 | 0.32 | 15 | 0 | 0 | 100.00 | 0.34 | 1 / 0 |
| SegMap native | 4,392 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 4,392 | 0 | 2 | 0 | 0.00 | 0.00 | 1 | 1 | 0 | 50.00 | 0.02 | 1 / 0 |
| SegMap, 10 scans | 4,392 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 4,392 | 779 | 895 | 0 | 46.54 | 17.74 | 928 | 746 | 0 | 55.44 | 21.13 | 200 / 51 |
| MapClosures, same scans | 4,392 | 360 | 320 | 0 | 52.94 | 8.20 | 439 | 241 | 0 | 64.56 | 10.00 | 94 / 15 |
| BEVPlace++, same scans | 4,392 | 2,809 | 284 | 0 | 90.82 | 63.96 | 2,901 | 192 | 0 | 93.79 | 66.05 | 177 / 85 |
| EgoNN, same scans | 4,392 | 305 | 20 | 0 | 93.85 | 6.94 | 314 | 11 | 0 | 96.62 | 7.15 | 12 / 3 |
| Scan Context, same scans | 4,392 | 175 | 57 | 1 | 75.43 | 3.98 | 193 | 39 | 1 | 83.19 | 4.39 | 25 / 7 |

### 5.8 NCLT session 2013-02-23

| Row | queries | stored truth: TP | FP | of which wrong place | precision (%) | recall (%) | corrected truth: TP | FP | of which wrong place | precision (%) | recall (%) | FP -> TP / TP -> FP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 4,739 | 3,266 | 18 | 0 | 99.45 | 68.92 | 3,265 | 19 | 0 | 99.42 | 68.90 | 6 / 7 |
| Ours, with earlier scans (repair A) | 4,739 | 3,971 | 153 | 0 | 96.29 | 83.79 | 3,979 | 145 | 0 | 96.48 | 83.96 | 32 / 24 |
| Ours, union (single scan first) | 4,739 | 4,042 | 109 | 0 | 97.37 | 85.29 | 4,043 | 108 | 0 | 97.40 | 85.31 | 13 / 12 |
| BEVPlace++ | 4,739 | 3,210 | 23 | 1 | 99.29 | 67.74 | 3,215 | 18 | 1 | 99.44 | 67.84 | 11 / 6 |
| EgoNN | 4,739 | 487 | 5 | 1 | 98.98 | 10.28 | 487 | 5 | 1 | 98.98 | 10.28 | 0 / 0 |
| ImLPR | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| UniLGL | 4,739 | 1,000 | 120 | 8 | 89.29 | 21.10 | 1,005 | 115 | 8 | 89.73 | 21.21 | 15 / 10 |
| UniLGL, 10 scans | 4,739 | 1,117 | 85 | 3 | 92.93 | 23.57 | 1,122 | 80 | 3 | 93.34 | 23.68 | 12 / 7 |
| Scan Context | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| STD | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| BTC | 4,739 | 7 | 0 | 0 | 100.00 | 0.15 | 7 | 0 | 0 | 100.00 | 0.15 | 0 / 0 |
| SegMap native | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, same scans | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| SegMap, 10 scans | 4,739 | 0 | 0 | 0 | - | 0.00 | 0 | 0 | 0 | - | 0.00 | 0 / 0 |
| MapClosures native | 4,739 | 1,092 | 1,440 | 10 | 43.13 | 23.04 | 1,200 | 1,332 | 10 | 47.39 | 25.32 | 197 / 89 |
| MapClosures, same scans | 4,739 | 286 | 340 | 1 | 45.69 | 6.04 | 308 | 318 | 1 | 49.20 | 6.50 | 34 / 12 |
| BEVPlace++, same scans | 4,739 | 2,851 | 72 | 0 | 97.54 | 60.16 | 2,864 | 59 | 0 | 97.98 | 60.43 | 21 / 8 |
| EgoNN, same scans | 4,739 | 161 | 3 | 0 | 98.17 | 3.40 | 161 | 3 | 0 | 98.17 | 3.40 | 0 / 0 |
| Scan Context, same scans | 4,739 | 283 | 24 | 10 | 92.18 | 5.97 | 287 | 20 | 10 | 93.49 | 6.06 | 5 / 1 |

### 5.9 NCLT truth per session

| Session | queries | corrected truth | stored truth (quality test failed) | answers of ours (single scan) on corrected / stored truth |
|---|---|---|---|---|
| 2012-02-04 | 4,976 | 4,552 | 424 | 4,041 / 328 |
| 2012-03-17 | 5,228 | 4,739 | 489 | 4,122 / 393 |
| 2012-06-15 | 3,635 | 3,127 | 508 | 2,499 / 138 |
| 2012-09-28 | 5,000 | 4,283 | 717 | 3,114 / 227 |
| 2012-11-16 | 4,392 | 3,494 | 898 | 2,549 / 258 |
| 2013-02-23 | 4,739 | 4,152 | 587 | 3,216 / 68 |

### 5.10 What the NCLT numbers show

- **Ours, single scan**: 20,689 / 264 -> 20,904 / 49 (TP / FP), 0 at a wrong place. 231 answers move from FP to TP,
  16 from TP to FP. 203 of the 231 are on drive 2012-11-16 (the drive with the time offset of truth_check_nclt_rt.md
  section 4.4). Of the 49 false positives left, 21 lie on queries without a corrected truth.
- **Union of ours**: 24,428 / 653 -> 24,750 / 331; earlier scans alone 23,550 / 1,148 -> 23,990 / 708.
- **Answers that move from TP to FP** (ours earlier scans 120, union 54, BEVPlace++ 100, ImLPR 59): mostly answers
  near the 5 deg limit. Of the 120 of ours with earlier scans, 98 fail the angle against the corrected truth (median
  angle error 4.06 deg against the stored truth, 5.28 deg against the corrected truth; median position error 0.89 m).
  The corrected NCLT rotation differs from the stored one by 1.53 deg (median; 90%: 2.92 deg), so answers close to
  the limit cross it in both directions.
- **TP counts that fall**: ImLPR (913 -> 885) and SegMap with the same scans (15 -> 14). Every other row gains or keeps
  its TP count. Scan Context and the native SegMap rows have no answer on NCLT.
- **Six car sets**: ours single scan 53,473 / 594 -> 53,688 / 379, earlier scans 58,323 / 1,649 -> 58,763 / 1,209,
  union 61,141 / 1,031 -> 61,463 / 709; 0 at a wrong place in all three. BEVPlace++ 47,740 / 1,443 -> 47,828 / 1,355
  (522 at a wrong place, unchanged); BEVPlace++ with the same scans 47,915 -> 48,038 TP. No wrong-place count
  changes in any row.

## 6. Limits

- NCLT: 3,623 queries (13.0%) keep the stored truth (starts disagree 1,799, no map keyframe within 15 m 512 or 30 m
  1,216, low fitness 96); 21 of the 49 false positives of ours (single scan) lie there.
- NCLT: the corrected rotation has its own spread (two starts may differ by up to 1 deg and pass); answers near the
  5 deg limit move both ways.

- Ours with earlier scans on the Road Trip: answer poses from a run again of the stored rows (section 3.3), equal to
  the stored rows on every query.
- Queries whose registration failed the quality test keep the stored truth (47 and 84 Road Trip queries); the false
  positives of ours on loop 2025-07-18 are all on such queries.

## 7. Precision-recall curves

Command (processor only, under a minute; no method runs):

```
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/final_rescored.py car
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/pr_curves.py
```

`final_rescored.py car` writes the row files of section 4 for the other five car sets (KITTI global localisation,
KITTI loop closure, MulRan loop closure, MulRan across sessions, MulRan Sejong) from the stored rows of
final_calibrated.md, with its truth rule (corrected truth on MulRan across sessions and Sejong only). Check: TP, FP,
wrong place and control answers at each fixed threshold equal `final_calibrated/ours.json` and `base.json`
(corrected cells) for all 95 rows (3 of ours and every stored baseline, 5 sets); 0 differ
(`final_rescored/car_rows.json`).

[pr_curves.py](../../scripts/proof/pr_curves.py) reads the row files and writes into
`/home/leonard/latex/hough_pr_draft/fig/`: `pr_car_sets.pdf` (both axes 0 to 1), `pr_car_sets_zoom.pdf` (precision
0.9 to 1), `pr_recall_at_precision.tex`, `pr_figures.tex`; numbers in `final_rescored/pr_curves.json`.

- Labels: corrected truth where it exists (`lab_c`); TP within 2 m and 5 deg, every other answer FP. Own queries only
  (control answers stay apart, as in the count tables). Road Trip loops: queries in the same direction as the map drive.
- Curve: answers = score >= t for every distinct score t; recall = TP / queries of the set, precision = TP / (TP + FP).
  Ours: score min(S, G, Fc), defined where the two tests were computed, so the curve ends a little below the
  operating threshold 3. Baselines: their stored score; below the fixed threshold most of them answer every query.
- A score is used only if the answers at the fixed threshold equal score >= t for one t (the operating point is then a
  point of the curve; asserted). Every row shown passes this check. Scan Context gives no answer on NCLT at its
  fixed threshold: curve without a marker.
- Methods per panel: ours (single scan solid, with earlier scans dashed), BEVPlace++, EgoNN, ImLPR, UniLGL, Scan
  Context, MapClosures (native rows), and of STD, BTC and SegMap (native) the one with the highest recall at its fixed
  threshold. Road Trip: only BEVPlace++, EgoNN, Scan Context and BTC are stored.
- Recall at precision p: the largest recall of the curve with precision >= p (0 if none).

### 7.1 Recall (%) at fixed precision

| Set | Method | TP / FP at the fixed threshold | recall at precision 100 % | 99.9 % | 99 % |
|---|---|---|---|---|---|
| KITTI global localisation | HoughPR, single scan | 2,466 / 0 | 34.6 | 34.6 | 34.6 |
| KITTI global localisation | HoughPR, with earlier scans | 2,710 / 10 | 20.8 | 33.0 | 38.0 |
| KITTI global localisation | BEVPlace++ | 2,102 / 13 | 22.1 | 23.1 | 29.5 |
| KITTI global localisation | EgoNN | 1,831 / 32 | 0.1 | 0.1 | 22.3 |
| KITTI global localisation | ImLPR | 1,367 / 194 | 0.8 | 0.8 | 0.8 |
| KITTI global localisation | UniLGL | 1,175 / 58 | 1.2 | 1.2 | 4.2 |
| KITTI global localisation | Scan Context | 1,343 / 33 | 0.1 | 0.1 | 0.1 |
| KITTI global localisation | MapClosures | 1,769 / 6 | 22.0 | 23.3 | 24.8 |
| KITTI global localisation | STD | 1,338 / 81 | 2.1 | 2.1 | 4.7 |
| KITTI loop closure | HoughPR, single scan | 2,954 / 0 | 17.2 | 17.2 | 17.2 |
| KITTI loop closure | HoughPR, with earlier scans | 3,265 / 15 | 6.6 | 17.4 | 20.2 |
| KITTI loop closure | BEVPlace++ | 2,242 / 18 | 9.7 | 10.2 | 13.1 |
| KITTI loop closure | EgoNN | 1,755 / 35 | 0.0 | 0.0 | 0.0 |
| KITTI loop closure | ImLPR | 1,420 / 202 | 0.3 | 0.3 | 0.3 |
| KITTI loop closure | UniLGL | 1,020 / 36 | 0.5 | 0.5 | 1.8 |
| KITTI loop closure | Scan Context | 1,380 / 46 | 0.0 | 0.0 | 0.0 |
| KITTI loop closure | MapClosures | 2,439 / 12 | 3.5 | 3.5 | 14.2 |
| KITTI loop closure | STD | 112 / 25 | 0.1 | 0.1 | 0.1 |
| MulRan loop closure | HoughPR, single scan | 9,874 / 27 | 26.0 | 32.4 | 46.1 |
| MulRan loop closure | HoughPR, with earlier scans | 10,053 / 117 | 26.8 | 28.1 | 51.7 |
| MulRan loop closure | BEVPlace++ | 6,963 / 4 | 31.3 | 32.5 | 32.5 |
| MulRan loop closure | EgoNN | 6,973 / 0 | 32.6 | 32.6 | 32.6 |
| MulRan loop closure | ImLPR | 4,908 / 23 | 9.8 | 13.1 | 22.9 |
| MulRan loop closure | UniLGL | 3,278 / 3 | 11.3 | 15.3 | 15.3 |
| MulRan loop closure | Scan Context | 3,988 / 3 | 17.4 | 18.6 | 18.6 |
| MulRan loop closure | MapClosures | 9,171 / 385 | 13.4 | 20.1 | 30.1 |
| MulRan loop closure | SegMap | 993 / 55 | 0.3 | 0.3 | 0.3 |
| MulRan across sessions | HoughPR, single scan | 6,141 / 151 | 0.3 | 0.3 | 0.3 |
| MulRan across sessions | HoughPR, with earlier scans | 6,151 / 194 | 0.9 | 0.9 | 1.2 |
| MulRan across sessions | BEVPlace++ | 5,261 / 195 | 0.0 | 0.0 | 0.0 |
| MulRan across sessions | EgoNN | 1,214 / 23 | 0.7 | 0.7 | 0.7 |
| MulRan across sessions | ImLPR | 2,986 / 527 | 1.7 | 1.7 | 2.6 |
| MulRan across sessions | UniLGL | 2,261 / 148 | 0.4 | 0.4 | 0.4 |
| MulRan across sessions | Scan Context | 3,146 / 317 | 1.3 | 1.3 | 1.8 |
| MulRan across sessions | MapClosures | 6,028 / 372 | 0.2 | 0.2 | 0.2 |
| MulRan across sessions | BTC | 360 / 16 | 0.4 | 0.4 | 0.4 |
| MulRan Sejong | HoughPR, single scan | 11,349 / 152 | 0.5 | 0.5 | 1.3 |
| MulRan Sejong | HoughPR, with earlier scans | 12,594 / 165 | 0.6 | 0.6 | 2.6 |
| MulRan Sejong | BEVPlace++ | 11,300 / 849 | 0.4 | 0.4 | 0.4 |
| MulRan Sejong | EgoNN | 2,567 / 106 | 0.0 | 0.0 | 0.0 |
| MulRan Sejong | ImLPR | 7,580 / 935 | 0.0 | 0.0 | 0.0 |
| MulRan Sejong | UniLGL | 2,215 / 330 | 0.3 | 0.3 | 0.3 |
| MulRan Sejong | Scan Context | 8,413 / 367 | 0.0 | 0.0 | 0.0 |
| MulRan Sejong | MapClosures | 4,308 / 106 | 2.5 | 2.5 | 7.7 |
| MulRan Sejong | BTC | 2,677 / 104 | 0.0 | 0.0 | 0.0 |
| NCLT | HoughPR, single scan | 20,904 / 49 | 1.7 | 39.8 | 74.7 |
| NCLT | HoughPR, with earlier scans | 23,990 / 708 | 8.1 | 9.2 | 37.9 |
| NCLT | BEVPlace++ | 19,960 / 276 | 0.4 | 0.4 | 63.8 |
| NCLT | EgoNN | 5,226 / 57 | 0.0 | 0.0 | 12.3 |
| NCLT | ImLPR | 885 / 522 | 0.1 | 0.1 | 0.1 |
| NCLT | UniLGL | 7,821 / 883 | 0.1 | 0.1 | 0.1 |
| NCLT | Scan Context | 0 / 0 | 0.0 | 0.0 | 0.0 |
| NCLT | MapClosures | 7,134 / 5,373 | 0.0 | 0.0 | 0.0 |
| NCLT | BTC | 231 / 2 | 0.3 | 0.3 | 0.8 |
| Road Trip loop 2025-07-18 | HoughPR, single scan | 10,494 / 14 | 27.8 | 34.5 | 93.8 |
| Road Trip loop 2025-07-18 | HoughPR, with earlier scans | 10,839 / 14 | 1.6 | 1.6 | 96.9 |
| Road Trip loop 2025-07-18 | BEVPlace++ | 11,100 / 53 | 14.9 | 16.0 | 99.2 |
| Road Trip loop 2025-07-18 | EgoNN | 11,113 / 44 | 11.0 | 98.4 | 99.3 |
| Road Trip loop 2025-07-18 | Scan Context | 10,478 / 619 | 15.4 | 16.6 | 59.1 |
| Road Trip loop 2025-07-18 | BTC | 2,638 / 14 | 0.8 | 0.8 | 23.6 |
| Road Trip loop 2025-08-06 | HoughPR, single scan | 9,461 / 3 | 63.7 | 99.5 | 99.5 |
| Road Trip loop 2025-08-06 | HoughPR, with earlier scans | 9,473 / 30 | 37.4 | 96.5 | 99.6 |
| Road Trip loop 2025-08-06 | BEVPlace++ | 8,752 / 14 | 61.7 | 88.6 | 92.0 |
| Road Trip loop 2025-08-06 | EgoNN | 9,446 / 3 | 31.8 | 99.3 | 99.3 |
| Road Trip loop 2025-08-06 | Scan Context | 7,077 / 593 | 29.4 | 46.9 | 67.7 |
| Road Trip loop 2025-08-06 | BTC | 6,043 / 47 | 9.7 | 9.7 | 63.5 |


## 8. Pose error of the true positives

Command (processor only, under a minute; no method runs):

```
env -u PYTHONPATH uv run --project /home/leonard/git/ellipse-recog python scripts/proof/final_rescored.py pose
```

`final_rescored.py pose` reads the row files of section 4 (the error columns `te_c`, `re_c` were already there; no
new column) and writes `final_rescored/pose_error.json` and `pose_error.md`.

- Truth: the headline truth of each set (`te_c`, `re_c`: corrected truth where it exists, else the stored truth;
  corrected truth on MulRan across sessions, Sejong, NCLT and the two Road Trip loops).
- Population: the true positives (`lab_c` = TP) of the own queries at the operating threshold; Road Trip loops: same
  direction as the map drive. Every TP has an answer pose (no bounded answer among them).
- Position error: 3-D distance (m). Rotation error: full 3-D angle of the relative rotation (deg). Median and 90 %
  value: numpy linear percentile.
- Check: the TP count of every row equals `car_rows.json` (five car sets, itself equal to final_calibrated),
  `nclt.json` and `rt.json`; 0 differ. Six car sets, total TP: ours single scan 53,688, with earlier scans 58,763,
  union 61,463, BEVPlace++ 47,828 (section 5.1).

| Set | Row | TP | position median (m) | position 90 % (m) | rotation median (deg) | rotation 90 % (deg) |
|---|---|---|---|---|---|---|
| KITTI global localisation | Ours, single scan | 2,466 | 0.05 | 0.15 | 0.20 | 0.73 |
| KITTI global localisation | Ours, with earlier scans (repair A) | 2,710 | 0.09 | 0.39 | 0.28 | 0.79 |
| KITTI global localisation | Ours, union (single scan first) | 2,791 | 0.06 | 0.34 | 0.22 | 0.78 |
| KITTI global localisation | BEVPlace++ | 2,102 | 0.10 | 0.28 | 0.59 | 2.16 |
| KITTI global localisation | EgoNN | 1,831 | 0.11 | 0.29 | 0.54 | 1.90 |
| KITTI global localisation | ImLPR | 1,367 | 0.34 | 1.04 | 0.73 | 2.21 |
| KITTI global localisation | UniLGL | 1,175 | 0.20 | 0.80 | 0.36 | 1.06 |
| KITTI global localisation | UniLGL, 10 scans | 1,520 | 0.19 | 0.75 | 0.34 | 1.05 |
| KITTI global localisation | Scan Context | 1,343 | 0.32 | 0.66 | 0.72 | 1.65 |
| KITTI global localisation | STD | 1,338 | 0.20 | 0.39 | 0.98 | 1.90 |
| KITTI global localisation | BTC | 1,013 | 0.12 | 0.27 | 0.56 | 1.48 |
| KITTI global localisation | SegMap native | 903 | 0.28 | 0.58 | 0.82 | 1.91 |
| KITTI global localisation | SegMap, same scans | 1,209 | 0.26 | 0.61 | 0.88 | 2.05 |
| KITTI global localisation | SegMap, 10 scans | 382 | 0.29 | 0.75 | 1.00 | 2.45 |
| KITTI global localisation | MapClosures native | 1,769 | 0.39 | 0.96 | 0.61 | 1.23 |
| KITTI global localisation | MapClosures, same scans | 1,785 | 0.18 | 0.77 | 0.37 | 0.87 |
| KITTI global localisation | BEVPlace++, same scans | 1,663 | 0.11 | 0.32 | 0.49 | 1.60 |
| KITTI global localisation | EgoNN, same scans | 1,399 | 0.13 | 0.37 | 0.49 | 1.13 |
| KITTI global localisation | Scan Context, same scans | 986 | 0.64 | 1.20 | 0.68 | 1.54 |
| KITTI loop closure | Ours, single scan | 2,954 | 0.05 | 0.13 | 0.21 | 0.64 |
| KITTI loop closure | Ours, with earlier scans (repair A) | 3,265 | 0.09 | 0.30 | 0.27 | 0.71 |
| KITTI loop closure | Ours, union (single scan first) | 3,465 | 0.06 | 0.25 | 0.23 | 0.73 |
| KITTI loop closure | BEVPlace++ | 2,242 | 0.10 | 0.27 | 0.60 | 2.15 |
| KITTI loop closure | EgoNN | 1,755 | 0.11 | 0.29 | 0.50 | 1.52 |
| KITTI loop closure | ImLPR | 1,420 | 0.34 | 0.96 | 0.76 | 2.32 |
| KITTI loop closure | UniLGL | 1,020 | 0.19 | 0.73 | 0.34 | 1.01 |
| KITTI loop closure | UniLGL, 10 scans | 1,457 | 0.18 | 0.71 | 0.34 | 0.99 |
| KITTI loop closure | Scan Context | 1,380 | 0.31 | 0.64 | 0.73 | 1.69 |
| KITTI loop closure | STD | 112 | 0.29 | 0.70 | 1.04 | 1.84 |
| KITTI loop closure | BTC | 95 | 0.25 | 0.73 | 0.72 | 1.97 |
| KITTI loop closure | SegMap native | 186 | 0.23 | 0.49 | 0.66 | 1.22 |
| KITTI loop closure | SegMap, same scans | 522 | 0.24 | 0.48 | 0.75 | 1.54 |
| KITTI loop closure | SegMap, 10 scans | 98 | 0.22 | 0.59 | 0.73 | 1.86 |
| KITTI loop closure | MapClosures native | 2,439 | 0.46 | 0.98 | 0.62 | 1.28 |
| KITTI loop closure | MapClosures, same scans | 1,725 | 0.17 | 0.74 | 0.36 | 0.82 |
| KITTI loop closure | BEVPlace++, same scans | 1,819 | 0.12 | 0.31 | 0.51 | 1.75 |
| KITTI loop closure | EgoNN, same scans | 1,394 | 0.13 | 0.36 | 0.49 | 1.10 |
| KITTI loop closure | Scan Context, same scans | 1,007 | 0.63 | 1.20 | 0.69 | 1.58 |
| MulRan loop closure | Ours, single scan | 9,874 | 0.12 | 1.14 | 0.43 | 1.90 |
| MulRan loop closure | Ours, with earlier scans (repair A) | 10,053 | 0.47 | 1.02 | 0.90 | 1.75 |
| MulRan loop closure | Ours, union (single scan first) | 10,335 | 0.12 | 1.15 | 0.45 | 1.93 |
| MulRan loop closure | BEVPlace++ | 6,963 | 0.12 | 0.29 | 0.26 | 0.75 |
| MulRan loop closure | EgoNN | 6,973 | 0.12 | 0.25 | 0.30 | 0.69 |
| MulRan loop closure | ImLPR | 4,908 | 0.41 | 0.82 | 0.47 | 1.37 |
| MulRan loop closure | UniLGL | 3,278 | 0.15 | 0.34 | 0.26 | 0.58 |
| MulRan loop closure | UniLGL, 10 scans | 5,409 | 0.18 | 0.37 | 0.28 | 0.64 |
| MulRan loop closure | Scan Context | 3,988 | 0.36 | 0.70 | 0.40 | 0.98 |
| MulRan loop closure | STD | 3 | 0.16 | 0.22 | 0.34 | 0.67 |
| MulRan loop closure | BTC | 32 | 0.15 | 0.47 | 0.35 | 0.70 |
| MulRan loop closure | SegMap native | 993 | 0.53 | 1.18 | 1.77 | 3.52 |
| MulRan loop closure | SegMap, same scans | 2,846 | 0.44 | 1.01 | 1.69 | 3.09 |
| MulRan loop closure | SegMap, 10 scans | 410 | 0.48 | 1.01 | 1.37 | 2.90 |
| MulRan loop closure | MapClosures native | 9,171 | 0.57 | 1.34 | 1.34 | 2.29 |
| MulRan loop closure | MapClosures, same scans | 7,654 | 0.30 | 1.20 | 1.41 | 2.07 |
| MulRan loop closure | BEVPlace++, same scans | 7,254 | 0.21 | 0.42 | 0.36 | 0.99 |
| MulRan loop closure | EgoNN, same scans | 2,942 | 0.19 | 0.34 | 0.33 | 0.67 |
| MulRan loop closure | Scan Context, same scans | 5,442 | 0.65 | 1.26 | 0.50 | 1.40 |
| MulRan across sessions | Ours, single scan | 6,141 | 0.09 | 0.22 | 0.54 | 0.89 |
| MulRan across sessions | Ours, with earlier scans (repair A) | 6,151 | 0.46 | 0.86 | 0.54 | 0.94 |
| MulRan across sessions | Ours, union (single scan first) | 6,523 | 0.09 | 0.29 | 0.55 | 0.91 |
| MulRan across sessions | BEVPlace++ | 5,261 | 0.16 | 0.38 | 0.90 | 1.48 |
| MulRan across sessions | EgoNN | 1,214 | 0.13 | 0.27 | 0.69 | 1.19 |
| MulRan across sessions | ImLPR | 2,986 | 0.47 | 1.16 | 0.95 | 2.14 |
| MulRan across sessions | UniLGL | 2,261 | 0.22 | 0.57 | 0.81 | 1.45 |
| MulRan across sessions | UniLGL, 10 scans | 2,732 | 0.25 | 0.60 | 0.76 | 1.29 |
| MulRan across sessions | Scan Context | 3,146 | 0.42 | 0.95 | 0.91 | 1.73 |
| MulRan across sessions | STD | 54 | 0.22 | 0.46 | 1.14 | 1.63 |
| MulRan across sessions | BTC | 360 | 0.21 | 0.42 | 0.88 | 1.35 |
| MulRan across sessions | SegMap native | 229 | 0.81 | 1.47 | 1.60 | 3.16 |
| MulRan across sessions | SegMap, same scans | 99 | 0.75 | 1.33 | 1.77 | 3.39 |
| MulRan across sessions | SegMap, 10 scans | 198 | 0.58 | 1.23 | 1.63 | 3.25 |
| MulRan across sessions | MapClosures native | 6,028 | 0.73 | 1.47 | 0.96 | 1.91 |
| MulRan across sessions | MapClosures, same scans | 4,807 | 0.42 | 0.99 | 0.95 | 1.92 |
| MulRan across sessions | BEVPlace++, same scans | 5,278 | 0.32 | 0.68 | 0.94 | 1.53 |
| MulRan across sessions | EgoNN, same scans | 3 | 0.09 | 0.30 | 0.76 | 0.98 |
| MulRan across sessions | Scan Context, same scans | 3,316 | 0.73 | 1.51 | 0.96 | 1.92 |
| NCLT | Ours, single scan | 20,904 | 0.14 | 0.28 | 0.69 | 1.48 |
| NCLT | Ours, with earlier scans (repair A) | 23,990 | 0.24 | 0.59 | 1.30 | 2.81 |
| NCLT | Ours, union (single scan first) | 24,750 | 0.15 | 0.36 | 0.76 | 1.90 |
| NCLT | BEVPlace++ | 19,960 | 0.25 | 0.56 | 1.64 | 2.90 |
| NCLT | EgoNN | 5,226 | 0.19 | 0.36 | 1.55 | 2.76 |
| NCLT | ImLPR | 885 | 0.70 | 1.48 | 2.46 | 4.26 |
| NCLT | UniLGL | 7,821 | 0.40 | 1.10 | 1.76 | 3.31 |
| NCLT | UniLGL, 10 scans | 9,096 | 0.45 | 1.17 | 1.53 | 2.87 |
| NCLT | Scan Context | 0 | no TP | no TP | no TP | no TP |
| NCLT | STD | 65 | 0.30 | 0.51 | 1.80 | 2.91 |
| NCLT | BTC | 231 | 0.22 | 0.43 | 1.83 | 2.88 |
| NCLT | SegMap native | 0 | no TP | no TP | no TP | no TP |
| NCLT | SegMap, same scans | 14 | 0.44 | 1.05 | 2.55 | 4.55 |
| NCLT | SegMap, 10 scans | 0 | no TP | no TP | no TP | no TP |
| NCLT | MapClosures native | 7,134 | 0.87 | 1.54 | 2.92 | 4.48 |
| NCLT | MapClosures, same scans | 4,015 | 0.65 | 1.25 | 2.85 | 4.44 |
| NCLT | BEVPlace++, same scans | 20,634 | 0.40 | 0.92 | 1.55 | 2.85 |
| NCLT | EgoNN, same scans | 2,524 | 0.26 | 0.48 | 1.37 | 2.51 |
| NCLT | Scan Context, same scans | 2,340 | 0.74 | 1.39 | 1.96 | 3.43 |
| MulRan Sejong | Ours, single scan | 11,349 | 0.09 | 0.16 | 0.45 | 0.78 |
| MulRan Sejong | Ours, with earlier scans (repair A) | 12,594 | 0.35 | 0.52 | 0.47 | 0.81 |
| MulRan Sejong | Ours, union (single scan first) | 13,599 | 0.10 | 0.30 | 0.45 | 0.80 |
| MulRan Sejong | BEVPlace++ | 11,300 | 0.18 | 0.46 | 0.97 | 1.38 |
| MulRan Sejong | EgoNN | 2,567 | 0.12 | 0.25 | 0.91 | 1.30 |
| MulRan Sejong | ImLPR | 7,580 | 0.45 | 0.99 | 1.01 | 1.46 |
| MulRan Sejong | UniLGL | 2,215 | 0.22 | 0.73 | 0.80 | 1.37 |
| MulRan Sejong | UniLGL, 10 scans | 2,802 | 0.23 | 0.68 | 0.65 | 1.10 |
| MulRan Sejong | Scan Context | 8,413 | 0.39 | 0.78 | 0.99 | 1.40 |
| MulRan Sejong | STD | 1,267 | 0.21 | 0.40 | 0.93 | 1.48 |
| MulRan Sejong | BTC | 2,677 | 0.15 | 0.29 | 0.71 | 1.19 |
| MulRan Sejong | SegMap native | 67 | 0.65 | 1.36 | 1.80 | 4.13 |
| MulRan Sejong | SegMap, same scans | 44 | 0.54 | 0.92 | 1.14 | 3.12 |
| MulRan Sejong | SegMap, 10 scans | 18 | 0.74 | 1.15 | 1.92 | 3.20 |
| MulRan Sejong | MapClosures native | 4,308 | 0.44 | 0.84 | 0.76 | 1.53 |
| MulRan Sejong | MapClosures, same scans | 1,179 | 0.33 | 0.72 | 0.89 | 2.28 |
| MulRan Sejong | BEVPlace++, same scans | 11,390 | 0.26 | 0.57 | 0.99 | 1.39 |
| MulRan Sejong | EgoNN, same scans | 7 | 0.22 | 0.27 | 0.95 | 1.06 |
| MulRan Sejong | Scan Context, same scans | 7,219 | 0.68 | 1.38 | 0.98 | 1.42 |
| Road Trip loop 2025-07-18, same direction | Ours, single scan | 10,494 | 0.03 | 0.05 | 0.08 | 0.23 |
| Road Trip loop 2025-07-18, same direction | Ours, with earlier scans (repair A) | 10,839 | 0.05 | 0.11 | 0.09 | 0.27 |
| Road Trip loop 2025-07-18, same direction | Ours, union (single scan first) | 10,868 | 0.03 | 0.06 | 0.08 | 0.24 |
| Road Trip loop 2025-07-18, same direction | BEVPlace++ | 11,100 | 0.11 | 0.26 | 0.30 | 0.71 |
| Road Trip loop 2025-07-18, same direction | EgoNN | 11,113 | 0.10 | 0.19 | 0.32 | 0.77 |
| Road Trip loop 2025-07-18, same direction | Scan Context | 10,478 | 0.75 | 1.48 | 0.47 | 1.33 |
| Road Trip loop 2025-07-18, same direction | BTC | 2,638 | 0.18 | 0.45 | 0.44 | 1.03 |
| Road Trip loop 2025-08-06, same direction | Ours, single scan | 9,461 | 0.03 | 0.09 | 0.07 | 0.21 |
| Road Trip loop 2025-08-06, same direction | Ours, with earlier scans (repair A) | 9,473 | 0.07 | 0.30 | 0.14 | 0.37 |
| Road Trip loop 2025-08-06, same direction | Ours, union (single scan first) | 9,501 | 0.03 | 0.09 | 0.07 | 0.21 |
| Road Trip loop 2025-08-06, same direction | BEVPlace++ | 8,752 | 0.11 | 0.27 | 0.38 | 1.38 |
| Road Trip loop 2025-08-06, same direction | EgoNN | 9,446 | 0.10 | 0.20 | 0.37 | 1.36 |
| Road Trip loop 2025-08-06, same direction | Scan Context | 7,077 | 0.73 | 1.39 | 0.57 | 1.93 |
| Road Trip loop 2025-08-06, same direction | BTC | 6,043 | 0.15 | 0.49 | 0.41 | 1.23 |

Reading:

- Ours, single scan, has the lowest median and the lowest 90 % value of position and rotation error of all rows on
  every set except MulRan loop closure (ties at the median position: MulRan loop closure 0.12 m with BEVPlace++ and
  EgoNN; MulRan across sessions 0.09 m with EgoNN, same scans, 3 TPs).
- MulRan loop closure: baselines are more accurate. 90 % position value of ours 1.14 m against 0.22 to 0.47 m for
  BEVPlace++, EgoNN, UniLGL, STD and BTC; median rotation 0.43 deg against 0.26 (BEVPlace++, UniLGL), 0.30 (EgoNN),
  0.34 (STD), 0.35 (BTC), 0.40 deg (Scan Context); 90 % rotation 1.90 deg against 0.58 to 0.98 deg for the same rows.
- Ours with earlier scans: larger median position error than the single scan on every set (KITTI 0.05 -> 0.09 m,
  MulRan across sessions 0.09 -> 0.46 m, Sejong 0.09 -> 0.35 m).
- With the corrected truth the medians of ours on MulRan across sessions fall from 0.67 m (stored truth, earlier
  two-test decision, kb/results/10 section 12) to 0.09 m (the stored truth there has an offset of 4.18 m median on
  DCC02, truth_check_nclt_rt.md section 8).
