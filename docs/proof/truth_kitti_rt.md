# Truth check by scan registration: KITTI and the Road Trip test routes (2026-12-30)

**Status.** Evaluation of the ground truth only. No method ran; no stored answer, threshold or row changed; nothing
under `src/` changed. Branch `exp/truth-kitti-rt` (from `exp/rescore-truth` 5ce76c58). Reviewer request: apply the
truth check of [truth_check_nclt_rt.md](truth_check_nclt_rt.md) also to the sets that were not corrected.

**Done: the seeded samples (2,000 queries per set, sections 3-4) and the full sets (every own query, section 6).**
The stored rows reproduce the counts of final_calibrated.md with the stored truth (e.g. KITTI global localisation ours
2,466 / 0, farm 13,686 / 0 / 0, freeway same 8,932 / 0 / 0, BEVPlace++ loop 2024-12-04 3,324 / 1,545 / 1,001).

Commands:

    env -u PYTHONPATH uv run python scripts/proof/truth_kitti_rt.py plan     # query lists, seeded samples, map keyframes
    scripts/proof/truth_kitti_rt_chain.sh                                    # samples, score; then the rest, score
    env -u PYTHONPATH uv run python scripts/proof/truth_kitti_rt.py score --phase sample|full

Code: [truth_kitti_rt.py](../../scripts/proof/truth_kitti_rt.py) (plan, registration, merge),
[truth_kitti_rt_score.py](../../scripts/proof/truth_kitti_rt_score.py) (scoring of the stored rows, tables),
[truth_kitti_rt_chain.sh](../../scripts/proof/truth_kitti_rt_chain.sh). Outputs (main disk):
`/home/leonard/git/ellipse-recog/data/work/truth_kitti_rt/` (`res/<set>_{sample,full}.parquet` registrations,
`score_<phase>.json`, `tables_<phase>.md`, `rows_<phase>/<set>__<row>.parquet` row files with both labels).

## Answer (full sets)

- **Why these sets were left out before.** No reason is written down as a decision. The record shows only the trigger:
  the check was run "on these data" where many answers of ours and of the baselines were FPs close to the true place
  (draft `sec/05a_setup_main.tex`, subsection Ground truth, first paragraph; `truth_check_nclt_rt.md` "Why this
  check"). KITTI and the three routes had few such FPs, so they were not checked. The scripts could not run on them
  as they were: `truth_check.py` has readers for NCLT, MulRan and the two summer loops only, and KITTI needs a map of
  scans from the same sequence (section 2).
- **The stored truth agrees with the registration on all five sets.** On every corrected query: median offset
  0.03-0.06 m, 90 % value 0.07-0.19 m; rotation 0.02-0.13 deg median. Offset above 2 m: 0 (KITTI, both sets), 2 of
  6,399 (loop 2024-12-04), 12 of 16,822 (farm), 1 of 10,313 (freeway); above 5 deg: none. Compare the corrected sets:
  MulRan DCC02 4.15 m median, NCLT 1.53 deg median, Road Trip summer loops about 2 m in height on stretches.
  Coverage (quality test passed) of the queries with a map keyframe within 30 m: KITTI global localisation 88.5 %,
  loop closure 75.4 %, loop 2024-12-04 83.9 %, farm 97.3 %, freeway 86.5 % (same direction 98.2 %).
- **Ours on KITTI: no change with a single scan** (global localisation 2,466 / 0 / 0, loop closure 2,954 / 0 / 0,
  TP / FP / wrong place, both truths). With earlier scans the FPs fall (10 -> 2, 15 -> 5); 50 and 21 answers become
  undetermined (no answer pose stored, bounds only); union 2,791 / 1 -> 2,778 / 0 and 3,465 / 4 -> 3,460 / 1.
- **Ours on the Road Trip: 10 TPs become FPs, all from doubtful registrations.** Single scan farm 13,686 / 0 ->
  13,677 / 9, freeway same direction 8,932 / 0 -> 8,931 / 1, loop 2024-12-04 unchanged; union farm 14,838 / 0 ->
  14,828 / 10, freeway 9,412 / 0 -> 9,411 / 1. Each of these registrations moved the pose 2.7-5.2 m and fits the map
  worse than the stored truth (section 6.3). No wrong-place FP appears for ours anywhere.
- **Baselines:** on KITTI 9-20 FPs per row become TPs (BEVPlace++ global localisation 13 -> 2 FP, EgoNN 32 -> 18,
  Scan Context 33 -> 19); on the Road Trip at most 9 answers per row move, in both directions.
- **Consequence for the paper.** The check finds the stored truth of these sets correct to a few centimetres. The
  corrected truth would change our counts only through registrations that fit worse than the stored truth. Keeping
  the stored truth as the reference there is supported; the alternative (corrected truth everywhere) costs ours 10 TPs
  on the Road Trip and is a decision for the author (section 6.4).

## Answer (samples, kept)

- Same picture on the 2,000-query samples (sections 3-4): offsets 0.03-0.06 m median; ours single scan unchanged on
  KITTI, one farm TP -> FP.

## 1. Sets and queries

| Set | Map | Queries (own) | With a map keyframe within 30 m of the stored truth | Sample |
|---|---|---|---|---|
| KITTI global localisation | frames [0, s) of the same sequence (00, 02, 05, 06, 08; s = 3000 / 3400 / 1000 / 600 / 1000) | 7,135 | 2,730 | 2,000 |
| KITTI loop closure | frames j < i - 100 of the same sequence | 17,135 | 3,598 | 2,000 |
| Road Trip loop 2024-12-04 | drive 2024-12-04-11-45 | 7,627 (7,626 same, 1 opposite) | 7,627 | 2,000 |
| Road Trip farm loop | drive 2025-08-13-10-12 | 17,285 (17,261 same, 24 opposite) | 17,285 | 2,000 |
| Road Trip freeway | drive 2025-07-18-16-24 | 18,896 (9,466 same, 9,430 opposite) | 11,925 | 2,000 |

- Queries: the own queries of the stored rows (KITTI: `final_rescored/rows/<set>__ours_single.parquet`, seq and frame
  only; Road Trip: `fp_audit/frames.pkl`, row `ours_uf`, the stored truth of each scan). Control queries are not
  registered (their label does not depend on the truth).
- Sample: per set 2,000 queries drawn uniformly (numpy default_rng, seed 20261230 + set index 0-4) from the queries with
  a map keyframe within 30 m of the stored truth, at plan time, before any registration. That condition uses the
  stored truth only; a query without such a keyframe fails the quality test in any case ("no map keyframe within 30 m").
  The sample is therefore not uniform over all queries: on KITTI loop closure it holds only queries on a revisit.
- Truth of the stored rows: KITTI the SemanticKITTI poses (`data.Kitti.poses`); Road Trip Applanix `gt_T_map_lidar`.

## 2. Procedure

The procedure of [truth_check_nclt_rt.md](truth_check_nclt_rt.md) section 2: `truth_check.register()` is imported and
called unchanged (local map of map keyframes within 30 m of the stored truth, cut to 80 m, 0.25 m voxels; start (a)
the stored truth, start (b) the grid search of +-12 m, 0.5 m, heading -2 / 0 / +2 deg with the NCLT / Road Trip ground
rule; GICP 1.0 / 0.5 / 0.25 m, 5 / 2 / 1 m, 40 / 30 / 30 iterations from both starts; quality test: both ends within
0.5 m and 1 deg, fitness >= 0.5, a map keyframe within 15 m). No value was changed and nothing was chosen from a result.
No answer of any method is read by the plan or the registration; the scoring reads the stored rows afterwards.

New (all of it):

1. **KITTI reader**: the scan as the methods read it (`kitti.scan`), points within 1 m removed (as the Road Trip
   reader). KITTI sensor height 1.73 m.
2. **KITTI map keyframes**: one frame per 2 m of path (`data.keyframes`, the rule of the other sets), placed with the
   stored truth. Global localisation: only frames of the map range [0, s). Loop closure: only frames j < i - 100 for
   query i (the main exclusion rule of `lc.py`: the scans a query may match). Without this limit the query would be
   registered to its own neighbours, which says nothing about the truth of a revisit.
3. **Road Trip test routes**: map keyframes of the map drive (`rt_night.routes()`, `RT.selection(KF_STEP)`), as
   `truth_check.RtSrc` for the summer loops.
4. Scan cache: map keyframes only (queries are reduced the same way, not stored); deleted after each set.
5. Threads: 8 processes x 1 GICP thread, nice 10 (as the full corrections of NCLT and the summer loops).

Scoring: rule of `final_rescored.py` (functions imported unchanged): the registered pose where the quality test passed,
the stored truth elsewhere. Rows with an answer pose are labelled with the error to the corrected truth. Rows without a
stored answer pose (ours with earlier scans, repair A, on all five sets) are bounded with the triangle inequality: TP
if te + dt <= 2 and re + dr <= 5, FP if |te - dt| > 2 or |re - dr| > 5, else "undetermined". Ours single scan: the
calibrated design (S >= 3, G >= 3, Fc >= 3), answer poses from `paper_tables/rows/<set>_ours_uf.parquet` (KITTI; stored
te equal, checked) and `frames.pkl` (Road Trip). Baselines: every stored row of `final_calibrated.py` at its fixed
threshold (KITTI) and row A of the Road Trip baselines (te recomputed from the answer pose equals `rtb_eval`, 0.0 m).
Sample phase: counts over the 2,000 sampled queries of each set, with both truths on the same queries.

## 3. Offsets (samples)

| Set | Direction | queries | corrected (quality test passed) | offset median / 90 % (m) | rotation offset median / 90 % (deg) | above 2 m | above 5 deg | fitness at stored / registered pose (median) | not corrected |
|---|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | - | 2,000 | 1,781 (89.0 %) | 0.04 / 0.21 | 0.13 / 0.81 | 0.0 % | 0.0 % | 0.987 / 0.992 | no map keyframe within 15 m 201, low fitness 13, starts disagree 5 |
| KITTI loop closure | - | 2,000 | 1,510 (75.5 %) | 0.04 / 0.16 | 0.12 / 0.70 | 0.0 % | 0.0 % | 0.988 / 0.991 | no map keyframe within 15 m 431, low fitness 51, starts disagree 8 |
| Road Trip loop 2024-12-04 | same | 1,999 | 1,676 (83.8 %) | 0.03 / 0.07 | 0.02 / 0.05 | 0.1 % | 0.0 % | 0.695 / 0.695 | low fitness 287, starts disagree 36 |
| Road Trip loop 2024-12-04 | opposite | 1 | 1 | 0.03 | 0.04 | 0 | 0 | 0.877 / 0.877 | - |
| Road Trip farm loop | same | 1,999 | 1,938 (96.9 %) | 0.05 / 0.11 | 0.04 / 0.14 | 0.1 % | 0.0 % | 0.809 / 0.812 | starts disagree 34, low fitness 27 |
| Road Trip farm loop | opposite | 1 | 1 | 0.02 | 0.04 | 0 | 0 | 0.809 / 0.809 | - |
| Road Trip freeway | same | 1,589 | 1,554 (97.8 %) | 0.06 / 0.13 | 0.04 / 0.08 | 0.0 % | 0.0 % | 0.766 / 0.770 | starts disagree 18, low fitness 16, no map keyframe within 15 m 1 |
| Road Trip freeway | opposite | 411 | 165 (40.1 %) | 0.05 / 0.14 | 0.05 / 0.36 | 0.0 % | 0.0 % | 0.808 / 0.820 | no map keyframe within 15 m 236, low fitness 10 |

- "No map keyframe within 15 m" on KITTI: queries whose stored truth has a map keyframe within 30 m but not within
  15 m of the registered pose (parallel roads, the edge of a revisit). Freeway opposite direction: the query drives
  pass the map drive on the other carriageway; the map keyframes are often 15-30 m away.
- Loop 2024-12-04: low fitness on 14 % of the queries (fitness median 0.695 also at the stored truth); the loop was
  driven in December, the map drive and the query drives are minutes apart.

## 4. Counts of the stored rows (samples)

TP / FP / FP at a wrong place (beyond 15 m), stored truth -> corrected truth, on the 2,000 sampled queries of each set.
"Undetermined": answers without a stored pose whose bounds do not decide (section 2).

### 4.1 KITTI

| Row | global localisation: stored | corrected | undetermined | loop closure: stored | corrected | undetermined |
|---|---|---|---|---|---|---|
| Ours, single scan | 1,800 / 0 / 0 | 1,800 / 0 / 0 | 0 | 1,633 / 0 / 0 | 1,633 / 0 / 0 | 0 |
| Ours, with earlier scans (repair A) | 1,818 / 8 / 0 | 1,786 / 1 / 0 | 39 | 1,647 / 6 / 0 | 1,641 / 3 / 0 | 9 |
| Ours, union (single scan first) | 1,883 / 0 / 0 | 1,872 / 0 / 0 | 11 | 1,746 / 1 / 0 | 1,743 / 0 / 0 | 4 |
| BEVPlace++ | 1,527 / 12 / 0 | 1,537 / 2 / 0 | 0 | 1,253 / 5 / 1 | 1,255 / 3 / 1 | 0 |
| EgoNN | 1,330 / 15 / 2 | 1,343 / 2 / 2 | 0 | 987 / 7 / 1 | 993 / 1 / 1 | 0 |
| ImLPR | 989 / 99 / 2 | 996 / 92 / 2 | 0 | 777 / 89 / 2 | 784 / 82 / 2 | 0 |
| UniLGL | 842 / 47 / 0 | 851 / 38 / 0 | 0 | 553 / 13 / 0 | 559 / 7 / 0 | 0 |
| UniLGL, 10 scans | 1,096 / 73 / 1 | 1,105 / 64 / 1 | 0 | 825 / 29 / 1 | 828 / 26 / 1 | 0 |
| Scan Context | 970 / 27 / 0 | 984 / 13 / 0 | 0 | 754 / 19 / 0 | 761 / 12 / 1 | 0 |
| STD (loop closure: 206 key-frame queries) | 969 / 55 / 25 | 972 / 52 / 26 | 0 | 63 / 5 / 4 | 63 / 5 / 4 | 0 |
| BTC (loop closure: 206 key-frame queries) | 731 / 12 / 10 | 731 / 12 / 10 | 0 | 50 / 8 / 7 | 51 / 7 / 7 | 0 |
| SegMap native | 648 / 16 / 15 | 649 / 15 / 15 | 0 | 95 / 0 / 0 | 95 / 0 / 0 | 0 |
| SegMap, same scans | 879 / 48 / 38 | 879 / 48 / 38 | 0 | 283 / 7 / 6 | 283 / 7 / 6 | 0 |
| SegMap, 10 scans | 268 / 7 / 0 | 268 / 7 / 0 | 0 | 47 / 1 / 1 | 47 / 1 / 1 | 0 |
| MapClosures native | 1,117 / 2 / 2 | 1,116 / 3 / 2 | 0 | 1,035 / 3 / 0 | 1,034 / 4 / 0 | 0 |
| MapClosures, same scans | 1,272 / 1 / 0 | 1,272 / 1 / 0 | 0 | 954 / 0 / 0 | 954 / 0 / 0 | 0 |
| BEVPlace++, same scans | 1,212 / 4 / 0 | 1,216 / 0 / 0 | 0 | 1,036 / 4 / 0 | 1,036 / 4 / 0 | 0 |
| EgoNN, same scans | 1,006 / 25 / 7 | 1,023 / 8 / 7 | 0 | 775 / 13 / 2 | 784 / 4 / 2 | 0 |
| Scan Context, same scans | 705 / 52 / 16 | 721 / 36 / 16 | 0 | 541 / 30 / 5 | 548 / 23 / 5 | 0 |

- The FPs of the baselines that become TPs are answers just outside tolerance of the stored truth (at most 3.4 m and
  5.4 deg from it). The earlier-scans row of ours loses TPs only to "undetermined" (bounds), never to FP.

### 4.2 Road Trip test routes

| Route | Direction | Row | stored | corrected | undetermined |
|---|---|---|---|---|---|
| loop 2024-12-04 | same (1,999) | Ours, single scan | 1,275 / 0 / 0 | 1,275 / 0 / 0 | 0 |
| loop 2024-12-04 | same | Ours, with earlier scans (repair A) | 1,348 / 9 / 0 | 1,347 / 9 / 0 | 1 |
| loop 2024-12-04 | same | Ours, union | 1,357 / 0 / 0 | 1,357 / 0 / 0 | 0 |
| loop 2024-12-04 | same | BEVPlace++ | 873 / 384 / 244 | 873 / 384 / 244 | 0 |
| loop 2024-12-04 | same | EgoNN | 1,663 / 323 / 310 | 1,663 / 323 / 310 | 0 |
| loop 2024-12-04 | same | Scan Context | 843 / 370 / 345 | 842 / 371 / 345 | 0 |
| loop 2024-12-04 | same | BTC | 352 / 1 / 0 | 352 / 1 / 0 | 0 |
| farm | same (1,999) | Ours, single scan | 1,590 / 0 / 0 | 1,589 / 1 / 0 | 0 |
| farm | same | Ours, with earlier scans (repair A) | 1,619 / 3 / 0 | 1,618 / 4 / 0 | 0 |
| farm | same | Ours, union | 1,721 / 0 / 0 | 1,720 / 1 / 0 | 0 |
| farm | same | BEVPlace++ | 1,578 / 168 / 62 | 1,576 / 170 / 62 | 0 |
| farm | same | EgoNN | 1,630 / 23 / 17 | 1,630 / 23 / 17 | 0 |
| farm | same | Scan Context | 1,242 / 265 / 166 | 1,242 / 265 / 166 | 0 |
| farm | same | BTC | 342 / 2 / 1 | 342 / 2 / 1 | 0 |
| freeway | same (1,589) | Ours, single scan | 1,518 / 0 / 0 | 1,518 / 0 / 0 | 0 |
| freeway | same | Ours, with earlier scans (repair A) | 1,575 / 7 / 0 | 1,575 / 7 / 0 | 0 |
| freeway | same | Ours, union | 1,588 / 0 / 0 | 1,588 / 0 / 0 | 0 |
| freeway | same | BEVPlace++ | 1,085 / 64 / 12 | 1,086 / 63 / 12 | 0 |
| freeway | same | EgoNN | 1,561 / 0 / 0 | 1,561 / 0 / 0 | 0 |
| freeway | same | Scan Context | 742 / 36 / 2 | 742 / 36 / 2 | 0 |
| freeway | opposite (411) | Ours, single scan | 232 / 0 / 0 | 232 / 0 / 0 | 0 |
| freeway | opposite | Ours, with earlier scans (repair A) | 377 / 0 / 0 | 377 / 0 / 0 | 0 |
| freeway | opposite | Ours, union | 377 / 0 / 0 | 377 / 0 / 0 | 0 |
| freeway | opposite | BEVPlace++ | 71 / 1 / 1 | 71 / 1 / 1 | 0 |
| freeway | opposite | EgoNN | 49 / 4 / 3 | 49 / 4 / 3 | 0 |
| freeway | opposite | Scan Context | 0 / 11 / 1 | 0 / 11 / 1 | 0 |

The opposite-direction queries of the loop and of the farm loop (1 each in the samples) are TPs of every row with an
answer under both truths. BTC has no freeway row (as in final_calibrated.md).

### 4.3 The farm query that becomes an FP

Drive 2025-07-18-14-55, stamp 1752865189253540: our answer is 0.14 m from the stored truth and 5.18 m from the
registered pose. The registration moved 5.19 m (height -0.13 m, rotation 0.04 deg); both starts end 0.05 m apart and
the fitness is 0.566 at the registered pose against 0.589 at the stored truth. The quality test passes, so by the rule
the registered pose is the corrected truth; the lower fitness points to a slide along a road with little structure, not
to an error of the stored truth. In the samples, corrected queries whose fitness at the registered pose is more than
0.01 below that at the stored truth: 0 (KITTI global localisation), 0 (KITTI loop closure), 3 (loop 2024-12-04),
5 (farm), 0 (freeway). The quality test of the paper does not compare these two fitness values; it was not changed here.

## 5. Run time and state

- Samples (10,000 registrations): 15:06-16:05 on 2026-12-30, 8 processes, with three other evaluation chains running.
  KITTI 5-7 min per set; Road Trip 12-17 min per set (most of it reading and de-skewing the map keyframe scans from
  the T9 and the NAS). Scoring of the stored rows: about 8 min.
- Full sets (the remaining 33,165 registrations): 16:12-20:12 (KITTI 5 and 8 min, loop 2024-12-04 27 min, farm
  80 min, freeway 120 min); scoring 5 min. Total about 5 h 10 min of 8 processes.
- Disk: output folder at most about 3 GB (scan cache deleted after each set); the chain stops if the main disk falls
  below 30 GB free or the folder grows above 18 GB.

## 6. Full sets

Queries without a map keyframe within 30 m of the stored truth are not registered (status in the last column) and keep
the stored truth. Generated by `truth_kitti_rt.py score --phase full` (copy of `tables_full.md`).

### 6.1 Offsets (every own query)

| Set | Direction | queries | registered | corrected (quality test passed) | offset median / 90 % (m) | rotation offset median / 90 % (deg) | share above 2 m | share above 5 deg | fitness stored / registered (median) | not corrected (status: count) |
|---|---|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | all | 7,135 | 7,135 | 2,416 (33.9 %) | 0.04 / 0.19 | 0.13 / 0.79 | 0.0 % | 0.0 % | 0.988 / 0.992 | no map keyframe within 30 m: 4405, no map keyframe within 15 m: 291, low fitness: 17, starts disagree: 6 |
| KITTI loop closure | all | 17,135 | 17,135 | 2,713 (15.8 %) | 0.04 / 0.17 | 0.12 / 0.75 | 0.0 % | 0.0 % | 0.988 / 0.992 | no map keyframe within 30 m: 13537, no map keyframe within 15 m: 776, low fitness: 95, starts disagree: 14 |
| Road Trip loop 2024-12-04 | all | 7,627 | 7,627 | 6,399 (83.9 %) | 0.03 / 0.07 | 0.02 / 0.04 | 0.0 % | 0.0 % | 0.690 / 0.690 | low fitness: 1072, starts disagree: 156 |
| Road Trip loop 2024-12-04 | same | 7,626 | 7,626 | 6,398 (83.9 %) | 0.03 / 0.07 | 0.02 / 0.04 | 0.0 % | 0.0 % | 0.690 / 0.690 | low fitness: 1072, starts disagree: 156 |
| Road Trip loop 2024-12-04 | opposite | 1 | 1 | 1 (100.0 %) | 0.03 / 0.03 | 0.04 / 0.04 | 0.0 % | 0.0 % | 0.877 / 0.877 |  |
| Road Trip farm loop | all | 17,285 | 17,285 | 16,822 (97.3 %) | 0.05 / 0.11 | 0.04 / 0.13 | 0.1 % | 0.0 % | 0.807 / 0.810 | starts disagree: 293, low fitness: 170 |
| Road Trip farm loop | same | 17,261 | 17,261 | 16,798 (97.3 %) | 0.05 / 0.11 | 0.04 / 0.13 | 0.1 % | 0.0 % | 0.807 / 0.810 | starts disagree: 293, low fitness: 170 |
| Road Trip farm loop | opposite | 24 | 24 | 24 (100.0 %) | 0.06 / 0.13 | 0.03 / 0.07 | 0.0 % | 0.0 % | 0.813 / 0.813 |  |
| Road Trip freeway | all | 18,896 | 18,896 | 10,313 (54.6 %) | 0.06 / 0.12 | 0.04 / 0.09 | 0.0 % | 0.0 % | 0.768 / 0.772 | no map keyframe within 30 m: 6971, no map keyframe within 15 m: 1412, low fitness: 158, starts disagree: 42 |
| Road Trip freeway | same | 9,466 | 9,466 | 9,292 (98.2 %) | 0.06 / 0.12 | 0.04 / 0.08 | 0.0 % | 0.0 % | 0.765 / 0.768 | low fitness: 88, starts disagree: 42, no map keyframe within 30 m: 40, no map keyframe within 15 m: 4 |
| Road Trip freeway | opposite | 9,430 | 9,430 | 1,021 (10.8 %) | 0.06 / 0.15 | 0.05 / 0.36 | 0.0 % | 0.0 % | 0.796 / 0.810 | no map keyframe within 30 m: 6931, no map keyframe within 15 m: 1408, low fitness: 70 |

### 6.2 Counts of the stored rows (every own query): TP / FP / FP at a wrong place, stored truth -> corrected truth

| Set | Direction | Row | queries | stored truth | corrected truth | undetermined (bounds) | FP -> TP | TP -> FP |
|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | all | Ours, single scan | 7,135 | 2,466 / 0 / 0 | 2,466 / 0 / 0 | 0 | 0 | 0 |
| KITTI global localisation | all | Ours, with earlier scans (repair A) | 7,135 | 2,710 / 10 / 0 | 2,668 / 2 / 0 | 50 | 0 | 0 |
| KITTI global localisation | all | Ours, union (single scan first) | 7,135 | 2,791 / 1 / 0 | 2,778 / 0 / 0 | 14 | 0 | 0 |
| KITTI global localisation | all | BEVPlace++ | 7,135 | 2,102 / 13 / 0 | 2,113 / 2 / 0 | 0 | 12 | 1 |
| KITTI global localisation | all | EgoNN | 7,135 | 1,831 / 32 / 18 | 1,845 / 18 / 18 | 0 | 14 | 0 |
| KITTI global localisation | all | ImLPR | 7,135 | 1,367 / 194 / 55 | 1,375 / 186 / 55 | 0 | 9 | 1 |
| KITTI global localisation | all | UniLGL | 7,135 | 1,175 / 58 / 1 | 1,187 / 46 / 1 | 0 | 13 | 1 |
| KITTI global localisation | all | UniLGL, 10 scans | 7,135 | 1,520 / 94 / 2 | 1,530 / 84 / 2 | 0 | 11 | 1 |
| KITTI global localisation | all | Scan Context | 7,135 | 1,343 / 33 / 0 | 1,357 / 19 / 1 | 0 | 14 | 0 |
| KITTI global localisation | all | STD | 7,135 | 1,338 / 81 / 39 | 1,343 / 76 / 40 | 0 | 6 | 1 |
| KITTI global localisation | all | BTC | 7,135 | 1,013 / 15 / 13 | 1,013 / 15 / 13 | 0 | 0 | 0 |
| KITTI global localisation | all | SegMap native | 7,135 | 903 / 17 / 16 | 904 / 16 / 16 | 0 | 1 | 0 |
| KITTI global localisation | all | SegMap, same scans | 7,135 | 1,209 / 68 / 54 | 1,209 / 68 / 54 | 0 | 0 | 0 |
| KITTI global localisation | all | SegMap, 10 scans | 7,135 | 382 / 8 / 0 | 382 / 8 / 0 | 0 | 0 | 0 |
| KITTI global localisation | all | MapClosures native | 7,135 | 1,769 / 6 / 2 | 1,767 / 8 / 2 | 0 | 0 | 2 |
| KITTI global localisation | all | MapClosures, same scans | 7,135 | 1,785 / 5 / 0 | 1,785 / 5 / 0 | 0 | 0 | 0 |
| KITTI global localisation | all | BEVPlace++, same scans | 7,135 | 1,663 / 4 / 0 | 1,667 / 0 / 0 | 0 | 4 | 0 |
| KITTI global localisation | all | EgoNN, same scans | 7,135 | 1,399 / 52 / 29 | 1,419 / 32 / 29 | 0 | 20 | 0 |
| KITTI global localisation | all | Scan Context, same scans | 7,135 | 986 / 66 / 19 | 1,005 / 47 / 20 | 0 | 19 | 0 |
| KITTI loop closure | all | Ours, single scan | 17,135 | 2,954 / 0 / 0 | 2,954 / 0 / 0 | 0 | 0 | 0 |
| KITTI loop closure | all | Ours, with earlier scans (repair A) | 16,135 | 3,265 / 15 / 0 | 3,254 / 5 / 0 | 21 | 0 | 0 |
| KITTI loop closure | all | Ours, union (single scan first) | 17,135 | 3,465 / 4 / 0 | 3,460 / 1 / 0 | 8 | 0 | 0 |
| KITTI loop closure | all | BEVPlace++ | 17,135 | 2,242 / 18 / 2 | 2,253 / 7 / 2 | 0 | 12 | 1 |
| KITTI loop closure | all | EgoNN | 17,135 | 1,755 / 35 / 20 | 1,769 / 21 / 20 | 0 | 14 | 0 |
| KITTI loop closure | all | ImLPR | 17,135 | 1,420 / 202 / 56 | 1,429 / 193 / 56 | 0 | 10 | 1 |
| KITTI loop closure | all | UniLGL | 17,135 | 1,020 / 36 / 0 | 1,029 / 27 / 0 | 0 | 10 | 1 |
| KITTI loop closure | all | UniLGL, 10 scans | 17,135 | 1,457 / 76 / 7 | 1,466 / 67 / 7 | 0 | 10 | 1 |
| KITTI loop closure | all | Scan Context | 17,135 | 1,380 / 46 / 13 | 1,394 / 32 / 14 | 0 | 14 | 0 |
| KITTI loop closure | all | STD | 1,713 | 112 / 25 / 21 | 112 / 25 / 21 | 0 | 0 | 0 |
| KITTI loop closure | all | BTC | 1,713 | 95 / 13 / 11 | 96 / 12 / 11 | 0 | 1 | 0 |
| KITTI loop closure | all | SegMap native | 17,135 | 186 / 0 / 0 | 186 / 0 / 0 | 0 | 0 | 0 |
| KITTI loop closure | all | SegMap, same scans | 17,135 | 522 / 11 / 10 | 522 / 11 / 10 | 0 | 0 | 0 |
| KITTI loop closure | all | SegMap, 10 scans | 17,135 | 98 / 2 / 2 | 98 / 2 / 2 | 0 | 0 | 0 |
| KITTI loop closure | all | MapClosures native | 17,135 | 2,439 / 12 / 1 | 2,438 / 13 / 1 | 0 | 1 | 2 |
| KITTI loop closure | all | MapClosures, same scans | 17,135 | 1,725 / 2 / 0 | 1,725 / 2 / 0 | 0 | 0 | 0 |
| KITTI loop closure | all | BEVPlace++, same scans | 17,135 | 1,819 / 11 / 0 | 1,823 / 7 / 0 | 0 | 4 | 0 |
| KITTI loop closure | all | EgoNN, same scans | 17,135 | 1,394 / 76 / 53 | 1,414 / 56 / 53 | 0 | 20 | 0 |
| KITTI loop closure | all | Scan Context, same scans | 17,135 | 1,007 / 92 / 45 | 1,026 / 73 / 46 | 0 | 19 | 0 |
| Road Trip loop 2024-12-04 | same | Ours, single scan | 7,626 | 4,849 / 0 / 0 | 4,849 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | opposite | Ours, single scan | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | Ours, with earlier scans (repair A) | 7,626 | 5,141 / 26 / 0 | 5,140 / 26 / 0 | 1 | 0 | 0 |
| Road Trip loop 2024-12-04 | opposite | Ours, with earlier scans (repair A) | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | Ours, union (single scan first) | 7,626 | 5,170 / 0 / 0 | 5,170 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | opposite | Ours, union (single scan first) | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | BEVPlace++ | 7,626 | 3,324 / 1,545 / 1,001 | 3,326 / 1,543 / 1,001 | 0 | 2 | 0 |
| Road Trip loop 2024-12-04 | opposite | BEVPlace++ | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | EgoNN | 7,626 | 6,380 / 1,192 / 1,133 | 6,378 / 1,194 / 1,133 | 0 | 0 | 2 |
| Road Trip loop 2024-12-04 | opposite | EgoNN | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | Scan Context | 7,626 | 3,205 / 1,460 / 1,356 | 3,203 / 1,462 / 1,356 | 0 | 2 | 4 |
| Road Trip loop 2024-12-04 | opposite | Scan Context | 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | same | BTC | 7,626 | 1,353 / 6 / 0 | 1,353 / 6 / 0 | 0 | 0 | 0 |
| Road Trip loop 2024-12-04 | opposite | BTC | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | Ours, single scan | 17,261 | 13,686 / 0 / 0 | 13,677 / 9 / 0 | 0 | 0 | 9 |
| Road Trip farm loop | opposite | Ours, single scan | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | Ours, with earlier scans (repair A) | 17,261 | 13,916 / 28 / 0 | 13,906 / 28 / 0 | 10 | 0 | 3 |
| Road Trip farm loop | opposite | Ours, with earlier scans (repair A) | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | Ours, union (single scan first) | 17,261 | 14,838 / 0 / 0 | 14,828 / 10 / 0 | 0 | 0 | 10 |
| Road Trip farm loop | opposite | Ours, union (single scan first) | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | BEVPlace++ | 17,261 | 13,535 / 1,644 / 557 | 13,532 / 1,647 / 558 | 0 | 6 | 9 |
| Road Trip farm loop | opposite | BEVPlace++ | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | EgoNN | 17,261 | 13,961 / 188 / 142 | 13,957 / 192 / 142 | 0 | 1 | 5 |
| Road Trip farm loop | opposite | EgoNN | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | Scan Context | 17,261 | 10,504 / 2,422 / 1,560 | 10,503 / 2,423 / 1,560 | 0 | 5 | 6 |
| Road Trip farm loop | opposite | Scan Context | 24 | 22 / 2 / 0 | 22 / 2 / 0 | 0 | 0 | 0 |
| Road Trip farm loop | same | BTC | 17,261 | 2,881 / 11 / 4 | 2,881 / 11 / 4 | 0 | 0 | 0 |
| Road Trip farm loop | opposite | BTC | 24 | 9 / 0 / 0 | 9 / 0 / 0 | 0 | 0 | 0 |
| Road Trip freeway | same | Ours, single scan | 9,466 | 8,932 / 0 / 0 | 8,931 / 1 / 0 | 0 | 0 | 1 |
| Road Trip freeway | opposite | Ours, single scan | 9,430 | 1,564 / 0 / 0 | 1,564 / 0 / 0 | 0 | 0 | 0 |
| Road Trip freeway | same | Ours, with earlier scans (repair A) | 9,466 | 9,353 / 34 / 0 | 9,352 / 34 / 0 | 1 | 0 | 1 |
| Road Trip freeway | opposite | Ours, with earlier scans (repair A) | 9,430 | 3,940 / 4 / 0 | 3,940 / 4 / 0 | 0 | 0 | 0 |
| Road Trip freeway | same | Ours, union (single scan first) | 9,466 | 9,412 / 0 / 0 | 9,411 / 1 / 0 | 0 | 0 | 1 |
| Road Trip freeway | opposite | Ours, union (single scan first) | 9,430 | 3,944 / 4 / 0 | 3,944 / 4 / 0 | 0 | 0 | 0 |
| Road Trip freeway | same | BEVPlace++ | 9,466 | 6,258 / 359 / 99 | 6,258 / 359 / 99 | 0 | 4 | 4 |
| Road Trip freeway | opposite | BEVPlace++ | 9,430 | 408 / 151 / 148 | 408 / 151 / 148 | 0 | 0 | 0 |
| Road Trip freeway | same | EgoNN | 9,466 | 9,297 / 2 / 0 | 9,296 / 3 / 0 | 0 | 0 | 1 |
| Road Trip freeway | opposite | EgoNN | 9,430 | 301 / 68 / 64 | 301 / 68 / 64 | 0 | 0 | 0 |
| Road Trip freeway | same | Scan Context | 9,466 | 4,486 / 213 / 9 | 4,481 / 218 / 9 | 0 | 2 | 7 |
| Road Trip freeway | opposite | Scan Context | 9,430 | 12 / 149 / 104 | 12 / 149 / 104 | 0 | 0 | 0 |

### 6.3 The TPs of ours that become FPs

| Route | Row | TP -> FP | registered pose fits worse than the stored truth | offset of the registration (median) |
|---|---|---|---|---|
| farm | single scan | 9 | 9 of 9 | 3.46 m |
| farm | with earlier scans (repair A) | 3 | 3 of 3 | 5.16 m |
| farm | union | 10 | 10 of 10 | 3.51 m |
| freeway (same) | single scan, union | 1 | 1 of 1 | 2.70 m |

For comparison, the baselines' TP -> FP on the Road Trip come mostly from registrations with a small offset (median
0.07-0.10 m for BEVPlace++ and Scan Context: answers just inside 2 m of the stored truth). Corrected queries whose
fitness at the registered pose is more than 0.01 below that at the stored truth: 7 of 6,399 (loop 2024-12-04), 35 of
16,822 (farm), 2 of 10,313 (freeway). The quality test of the paper does not compare the two fitness values; it was not
changed (no tuning after results).

### 6.4 Open point for the author

Whether the paper applies the corrected truth on these five sets too (rule unchanged; ours loses 10 TPs on the Road
Trip, gains nothing; baselines gain 9-20 TPs per row on KITTI) or reports this check as a validation and keeps the
stored truth there (the check shows centimetre agreement). A fitness rule (registered pose must fit at least as well as
the stored truth) would remove all 10, but it would be a change of the quality test made after seeing results.
