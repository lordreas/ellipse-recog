# Proof of the headline numbers: recount from the stored result rows (2026-12-25)

Question: do the numbers of the result documents (and of the paper knowledge base `kb/results/` in
`/home/leonard/latex/hough_pr`) follow from the stored per-query rows? No method was run. Script:
[scripts/proof/recount.py](../../scripts/proof/recount.py) (one part per table; outputs
`data/work/demos/proof/<part>.json`). It counts with its own code; it does not call the report script of a
document.

## Definitions used by the recount

The definition of the evaluators (`u_test_eval.table`, `rtb_eval.load`, `rt.py`, `outram_protocol/evaluate.py`):

- **Answer**: the method gives an estimate and accepts it at its frozen setting. Ours: S >= 3 and G >= 3 (count and
  lead statistic of the map rule). A baseline: score above its threshold (strictly greater).
- te = |t_est - t_truth| (3-D, m); re = arccos((trace(R_truth^T R_est) - 1) / 2) (full 3-D angle, deg).
- **Found**: answer with te <= 2 and re <= 5. **Wrong**: answer with te > 15. **Near**: every other answer.
  **Refused**: no answer. **Control answer**: any answer to a query run against the map of another place.
- **Recall** (Road Trip): found among the queries with a map keyframe within 5 m (d_map <= 5).
- **Outram success**: te < 5 and re < 10, every query answered (forced).

Where te and re were computed again from the stored estimate and the stored truth: all Road Trip rows (ours single
scan and accumulation, the four baselines, MapClosures, odometry A rows), KITTI global localisation (ours, through
the SemanticKITTI pose file), the Outram rows and the key-ablation rows (MulRan, KITTI and NCLT truth readers). On the
other car sets the recount uses te and re as the evaluator stored them in the per-query rows
(`data/work/demos/paper_tables/rows/*.parquet`, written by `scripts/paper_tables/rows.py`), and recounts the classes,
counts, thresholds and sweeps itself. The decision of ours was recomputed from the stored S and G on every row
(0 rows where the stored accept differs from S >= 3 and G >= 3).

Verdict words: **equal** (every cell equal; percentages equal at the printed precision), **differs**, **rows not
found**, **cannot recompute**.

## 1. Tables checked

### 1.1 docs/paper_tables.md (six car test sets)

| Section | Cells | Row source | Verdict |
|---|---|---|---|
| 1-2 main table (13 methods x 6 sets, STD on Sejong empty): queries, found / near / wrong, control answers of control queries, false, false with near, overlap and revisit counts (77 filled rows) | 924 | `paper_tables/rows/<set>_<method>.parquet` | equal |
| 4a recall at 100 % precision (first value), all rows | 77 | same, own sweep (ties one step, false = wrong or control answer) | equal |
| 5 pose error of found answers (median / 90 %, translation and rotation; 74 cells of 4 values) | 74 | same | equal |
| 6 count alone / lead alone / both (ours) | 36 | same, S and G of the rows | equal |
| 3 upper 95 % bounds (Clopper-Pearson) | 7 spot cells | counts of section 1-2 | equal (0.21, 24.56, 4.12, 0.20, 0.05, 390.7, 55.3) |
| "Missing rows": STD on MulRan Sejong "not run" | 1 | `mulran_xs/runs/std/Sejong02_own.jsonl` | differs: rows exist (section 2, item 2) |
| 12 "NCLT near answers are within 2 m, angle just above 5 deg" | 1 | `nclt_ours_uf.parquet` | differs: 243 of 268 within 2 m (item 10) |
| KITTI global, ours: te / re again from the pose file | 2,466 + 2,723 answers | `kgl_ours_uf/ufa.parquet` + SemanticKITTI poses | equal (0 te differ by more than 1 cm; 2,466 / 0 / 0 and 2,709 / 14 / 0) |

Totals derived from these rows (paper_tables.md, baselines_same_and_mapthreshold.md "Summary", kb 10 "Totals"):
false answers over five sets BEVPlace++ 58, EgoNN 40, Scan Context 150, STD 90, BTC 39, ours 1; over six sets
BEVPlace++ 522, ImLPR 365, UniLGL 127 (per set 1 / 0 / 0 / 1 / 26 / 99), UniLGL 10 scans 2 / 7 / 0 / 3 / 9 / 20, SegMap 10 scans 12, SegMap same data 81: all equal; **SegMap native over six sets: 33 with the
frozen KITTI threshold, not 55** (item 1).

### 1.2 Road Trip, ours (docs/boreas_rt.md; `boreas_rt_full/summary.md`; kb 11 sections 2-3)

Rows: single scan `data/work/demos/boreas_rt/runs/*.jsonl` (68 drives) and `/media/leonard/T9/ellipse-recog/work/
boreas_rt_full/runs/` (freeway, farm control on the full freeway map); accumulation `.../boreas_rt_full/runs_acc/`
(67 drives). te / re computed again from `truth` and `est` of each row; the recomputed label equals the stored label in
every row (0 mismatches).

| Route | Direction | Single: queries / found / near / wrong / refused, recall | Accumulation: found / near / wrong / refused, recall | Verdict |
|---|---|---|---|---|
| Farm loop | same | 17,261 / 13,688 / 0 / 0 / 3,573, 79.3 % of 17,254 | 12,996 / 70 / 0 / 4,195, 75.3 % | equal |
| Farm loop | opposite | 24 / 24 / 0 / 0 / 0, 100.0 % | 24 / 0 / 0 / 0, 100.0 % | equal |
| Short road | same | 1,343 / 775 / 0 / 0 / 568, 57.7 % | 785 / 5 / 0 / 553, 58.5 % | equal |
| Short road | opposite | 1,545 / 628 / 1 / 1 / 915, 100.0 % of 253 | 647 / 0 / 0 / 898, 100.0 % | equal |
| Glen Shields | same | 28,348 / 20,520 / 6 / 8 / 7,814, 93.3 % of 21,659 | 21,984 / 8 / 5 / 6,351, 99.6 % | equal |
| Glen Shields | opposite | 7,797 / 2,612 / 0 / 1 / 5,184, 84.1 % of 2,652 | 3,107 / 1 / 1 / 4,688, 99.8 % | equal |
| Loop 2025-08-06 | same | 9,510 / 8,311 / 1,153 / 0 / 46, 88.0 % of 9,426 | 8,338 / 1,156 / 0 / 16, 88.3 % | equal |
| Loop 2025-08-06 | opposite | 48 / 44 / 4 / 0 / 0, 91.7 % | 44 / 4 / 0 / 0, 91.7 % | equal |
| Loop 2024-12-04 | same | 7,626 / 4,849 / 0 / 0 / 2,777, 63.6 % | 4,732 / 328 / 2 / 2,564, 62.1 % | equal |
| Loop 2024-12-04 | opposite | 1 / 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | equal |
| Loop 2025-07-18 | same | 11,189 / 9,108 / 1,404 / 0 / 677, 81.4 % of 11,188 | 9,290 / 1,516 / 0 / 383, 83.0 % | equal |
| Freeway | same | 9,466 / 8,932 / 0 / 0 / 534, 94.9 % of 9,334 | 8,843 / 518 / 0 / 105, 93.8 % | equal |
| Freeway | opposite | 9,430 / 1,568 / 0 / 0 / 7,862, 88.9 % of 370 | 3,631 / 23 / 0 / 5,776, 98.9 % | equal |
| Farm control, old freeway map | same / opposite | 1,977 / 90 / 0 / 0; 3,778 / 29 / 0 / 0 | not run | equal |
| Farm control, full freeway map | same / opposite | 1,925 / 88 / 0 / 0; 3,830 / 33 / 0 / 0 | not run | equal |
| All routes, no control | same | 84,743 / 66,183 / 2,563 / 8, 84.5 % of 77,830 | 66,968 / 3,601 / 7, 85.4 % | equal |
| All routes, no control | opposite | 18,845 / 4,877 / 5 / 2, 86.1 % of 3,348 | 7,454 / 28 / 1, 99.6 % | equal |
| Glen Shields, 4 development drives | same / opposite | 4,167 / 2 / 3 of 5,312, 94.8 %; 212 / 0 / 0 of 602, 90.6 % | - | equal |
| Glen Shields, other 29 drives | same / opposite | 16,353 / 4 / 5 of 23,036, 92.9 %; 2,400 / 0 / 1 of 7,195, 83.5 % | - | equal |
| Glen Shields more than 200 m from the map route | same / opposite | 8 of 5,938; 1 of 4,128 (9 of 10,066) | 5 of 5,938; 1 of 4,128 | equal |

Also equal: 10 false answers in 90,447 non-freeway queries, 109,343 queries with freeway and full control, 10 wrong in
109,343; fall-off tables of boreas_rt.md and summary.md (128 band rows: queries, found, wrong); per-drive totals are
in the per-route sums above (drive lists not compared cell by cell).

### 1.3 Road Trip baselines (docs/boreas_rt_baselines.md 2-3, 7; kb 11 section 5)

Rows: `/media/leonard/T9/ellipse-recog/rt_baselines/runs{,_egonn,_btc}/` joined with the truth of our rows by drive
and stamp (0 rows without truth; 109,343 rows each for BEVPlace++, EgoNN, Scan Context; 84,692 for BTC).

| Item | Cells | Verdict |
|---|---|---|
| Thresholds A (recomputed: highest score of a wrong answer on the 4 Glen development drives): 55, 20, 0.7162, 0.2982 | 4 | equal |
| Thresholds B per route (recomputed oracle) | 27 | equal |
| Main table, recall / wrong per route and direction, every method and row (section 3 and the compact table of 7) | 418 | equal |
| Per direction over all routes (found / wrong, recall), 13 rows x 2 | 26 | equal |
| False answers on out-of-map sets (Glen > 200 m, farm control on the full freeway map), every cell | 4 rows | equal |
| kb 11 section 5.2 (same parser) | 209 | equal |

### 1.4 MapClosures (docs/baseline_mapclosures.md 4, 5.1)

| Item | Row source | Verdict |
|---|---|---|
| Six car sets, native and same data, rules B and A: found / near / wrong, c (24 cells of 4 numbers) | stored layout `mapclosures_native/same`, read with `rows.load`; thresholds of `configs/lidar_benchmarks/mapclosures_*_frozen.json` applied here | equal |
| Recall over the revisits (12 cells; MulRan loop closure at 3 m: 6,913 / 7,648 = 90.4 %, 6,601 / 7,648 = 86.3 %) | same | equal |
| Road Trip several scans, all routes per direction, same data K / C / B and native K = C / B, ours on the same drives | `/media/leonard/T9/ellipse-recog/mapclosures/rt/runs_{same,native}/`, truth of our accumulated rows | equal |
| "Out-of-map ... 10,066 queries; ours 6 wrong, both MapClosures rows 0" | same | differs in scope: the native row covers 2,204 of the 10,066 queries (2 drives) |
| Single-scan Road Trip rows (5.2), planar reading, form (c), R100 | - | not recomputed |

### 1.5 Same scans as ours (docs/baselines_same_and_mapthreshold.md 1.2 and "Summary")

Rows `bevplace_same`, `egonn_same`, `sc_same` (read with `rows.load`), thresholds of
`scripts/baselines_same/frozen.json` applied here; R100 by a sweep over all rows with a score.

| Item | Cells | Verdict |
|---|---|---|
| found / near / wrong, c; R100 (18 cells) | 90 | equal |
| Summary sums: ours 51,427 / 1; BEVPlace++ 43,504 / 101 (native 43,563 / 522); EgoNN 8,262 / 84 (native 18,368 / 44); Scan Context 17,374 / 767 (native 15,253 / 307) | 12 | equal |
| Experiment 2 (map rule on the baselines' scores) | - | not recomputed |

### 1.6 Outram protocol (docs/outram_protocol.md 3)

Rows `/media/leonard/T9/ellipse-recog/outram_protocol/runs/ours_uf{,a}/*.jsonl`, MulRan truth reader, decision from
the stored map-only statistics (`map_null.file_rule`, `tail_model`, `tail_p`). Each query frame once (5,407 / 7,477 /
8,138 / 8,563).

| Item | Verdict |
|---|---|
| Forced success % (61.25 / 97.30 / 97.36 / 99.96; accumulation 58.59 / 99.32 / 99.99 / 100.00), pooled ATE / ARE (1.03 / 0.84; 1.15 / 1.26) | equal |
| Per drive: ATE, ARE, median te, found %, wrong (> 15 m): 202 / 215 (single DCC02 / KAIST01) | equal (KAIST01 accumulation ARE 1.185, printed 1.19) |
| Decision: answered %, success % of answers and of queries, found / near / wrong (868 / 4,388 / 0 ... 8,460 / 100 / 0) | equal (DCC01 accumulation 58.15 % printed 58.1) |
| Section 4 (500-query sample, corrected truth) | DCC01 offset median 4.45 m, 90 % 6.57 m: equal; the success rates against the corrected truth were not recomputed |

### 1.7 Key ablation (docs/key_ablation.md 3, 4.1-4.4)

Rows `/media/leonard/T9/ellipse-recog/key_ablation/runs/<set>/<map>/<variant>.jsonl`; truth matched by frame (not by
row order; the row order equals the query list in every file); decision with the map-only statistics of the
variant's own map (rule A).

| Item | Cells | Verdict |
|---|---|---|
| Tables 4.1-4.4: found / near / wrong (own, 100 km) and answers (x100), 95 rows | 95 | equal |
| Section 3 check table (row 3 on this path) | 7 | equal |

### 1.8 Calibration (docs/calibration.md 1, 2, "Answer")

| Item | Row source | Verdict |
|---|---|---|
| Single scan, false answers at the 7 eps: car control per set (6 lines), car outside the map per set (5 lines), sums 16,758 / 26,916 | `paper_tables/rows` (S, G, dmin; outside = dmin > 50 m) | equal |
| Accumulation line: control 63 / 2 / 0 ...; outside (> 120 m) 110 / 16 / 1 of 13,645 | same | equal |
| Road Trip city route > 200 m: 531 / 137 / 42 / 16 / 9 / 1 / 1 of 10,066 (11 drives) | Road Trip rows (S, G) | equal |
| Farm on the freeway map > 200 m: 0 of 5,448 (old freeway map; the full map gives 5,447) | same | equal |
| Joint maps: development 185 / 50 / 13 / 3 / 0 of 6,000; test 139 / 35 / 12 / 3 / 0 of 15,000 | `calibration/rows/joint.parquet` (stored S, G) | equal |
| Hard out-of-map queries, statistics A and B, 11 sets x 7 eps | `calibration/hard/scores_*.npz` (stored S, G) | equal |
| Pooled: 17 of 97,188 at 1e-3; 8 of 87,122 without the city route | sums of the lines | equal |
| Places (single linkage 50 m): 9 city false answers = 5 places in 4 drives | true positions of the rows | equal |

The hard-query S and G themselves (hypotheses within 30 m dropped, statistics B) were not computed again: the recount
uses the stored per-query values.

### 1.9 The stored false answers (docs/fp_audit.md 2, kb 12 section 8)

| Item | Verdict |
|---|---|
| 20 false answers of the final design: car sets 2 (MulRan DCC03 / 2795 single, te 197.37 m, re 5.13, S 3.40, G 3.25; KITTI 08 / 913 accumulated, te 68.19 m, re 179.46, S 3.61, G 3.95), Road Trip 18 (10 single, 8 accumulated) | equal: the rows give exactly these 20, with the te, re, S, G and distance to the map of the table |
| Section 7, column "Final rule" (11 rows; e.g. MulRan DCC03 4,215 queries = 3,831 own + 384 control, 2,203 / 0 / 1) | equal |
| Section 7, column "With F >= 3.7" | cannot recompute (needs the object statistic o of every query; only aggregate tables stored) |

### 1.10 Odometry repair A (docs/odo_fix.md 5)

Rows `/media/leonard/T9/ellipse-recog/odo_fix/eval/acc_{l1204,short}_A.pkl`, truth of our accumulated rows.

| Item | Verdict |
|---|---|
| Loop 2024-12-04 with A: 5,142 / 26 / 0 / 2,459 of 7,627 (stored 4,733 / 328 / 2) | equal |
| Short road with A: found 1,465 (stored 1,432) | equal |
| Farm and freeway with A (bad-window parts, estimates) | not recomputed |

### 1.11 Run time rows

| Item | Row source | Verdict |
|---|---|---|
| NCLT single scan, test sets: 37.2 ms, front-end 31.2 ms (402 queries, 6 sessions) | `nclt_xs/runs/ours_uf/*_own_time.jsonl` | equal |
| KITTI 00 loop closure 5.0 ms, MulRan KAIST01 4.5 ms (400 queries each) | `kitti_lc/runs/ours_uf_time/`, `mulran_lc/runs/ours_uf_time/` | equal |
| MulRan across sessions + Sejong: 6.3 ms over 800 queries of the three sessions together | `mulran_xs/runs/ours_uf/*_own_time.jsonl` | consistent with 6.0 and 6.4 per set (not split here) |
| Road Trip single scan, median per route and direction 9.6-28.1 ms; per route without the freeway 13.8-17.0 ms | Road Trip rows (`wall_s`) | equal (summary.md and boreas_rt.md group differently; both reproduced) |

## 2. Protocol checks from the rows

| Check | Result |
|---|---|
| found + near + wrong + refused = queries | holds for every route, direction and row of the Road Trip and every car-set row |
| Duplicate queries | none (Road Trip rows by drive and stamp; Outram and key-ablation rows by frame) |
| A map drive among its query drives (Road Trip) | none |
| Query sequence equal to its map sequence in the across-session sets (MulRan across sessions, NCLT, Sejong) | 0 own queries |
| Accumulated and single-scan Road Trip rows on the same queries | yes: 0 queries in one row and not in the other (control drives excepted: no accumulated run) |
| Query sequences of the car test sets | KITTI 00, 02, 05, 06, 08; MulRan loop closure DCC03, KAIST01-03, Riverside02; across sessions DCC02, Riverside02; NCLT 2012-02-04, 03-17, 06-15, 09-28, 11-16, 2013-02-23; Sejong02. No development sequence (KITTI 13, Riverside03, NCLT 2012-05-26 / 08-20) among them |
| Development data used for choices | key ablation on k13, n0526, r03 only; baseline threshold A from the 4 Glen Shields development drives only (recomputed) |
| KAIST01-03 | test sequences of MulRan loop closure (docs/lidar_benchmarks.md B, rows); the Outram protocol run uses KAIST01 and KAIST03 as queries again. kb 21 item 12 calls them "development sequences of ours"; the rules of the night list "MulRan Riverside / KAIST development pairs". By lidar_benchmarks.md B the MulRan development data are Riverside03 and Riverside01 -> 03 only |
| One code state per table | the rows record no code state (no commit in the rows or in the `.meta.json` files). Write times of the row files: car sets ours single 2026-12-08 19:18 to 12-09 22:14, accumulation 12-09 02:48 to 22:14; Road Trip single 12-16 19:12 to 12-17 02:33 (freeway and full control 12-20 to 12-22); Road Trip accumulation 12-20 18:14 to 12-22 14:18; Road Trip baselines 12-23 11:53 to 12-24 13:50; key ablation 12-23 13:52 to 12-24 01:51; Outram 12-23 17:53 to 20:29. The commit times on `devel` before 2026-12-08 were rewritten (linear history), so file times cannot be matched to commits |
| NCLT development rows of ours (2012-05-26, 08-20) | written 2026-12-09 04:02-04:04, after the NCLT test rows (12-08 20:55-21:18) |

## 3. Disagreements settled from the rows

Numbered as referred to above. "kb" = `/home/leonard/latex/hough_pr/kb/results/`.

1. **SegMap native, KITTI global localisation** (kb 10 section 17; kb 21). The rows give 1,174 / 8 / 38 without a
   threshold and **903 / 1 / 16** with the frozen KITTI stage-1 threshold (6 clusters, score > 6). paper_tables.md is
   right; docs/baseline_segmap.md 12.3 is the unthresholded reading. Consequence: SegMap native false answers over the
   six sets are 16 + 0 + 0 + 0 + 0 + 17 = **33**, not 55 (kb 10 "Totals", baseline_segmap.md Summary).
2. **STD on MulRan Sejong** (kb 10 section 17, kb 21 M18). Rows exist (sharded map, 5 shards,
   docs/baselines_extra.md 2): **967 / 468 / 292, c 0 of 2,146**, form (a) by pose 967. paper_tables.md "not run" and
   kb 21 M18 "STD on Sejong not run (memory)" are stale; the row is not a full-map run.
3. **R100 (b) on Sejong**. With both control sets false and ties as one step the rows give 78.5 (ours single), 11.9
   (BEVPlace++), 2.3 (EgoNN): paper_tables.md is right; baseline_scale.md 5 (78.6 / 12.1 / 2.5) used another
   convention.
4. **Single-scan loop-closure times 9.5 / 6.5 ms against 5.0 / 4.5 ms**. The stored time rows (exclusive lock, 400
   queries each) give **5.0 ms (KITTI 00) and 4.5 ms (MulRan KAIST01)**. No rows of the 9.5 / 6.5 ms run are in the
   stored layout.
5. **NCLT run time 37.2 ms against 7.45-7.6 ms**. The test-set time rows give **37.2 ms with a 31.2 ms front-end**
   (processor front-end of that run). The 7.45 ms (NCLT 2012-05-26, development) and 7.6 ms (nclt0204 own map) are
   other runs with the graphics-processor front-end; no test-set time rows with that front-end exist. Both numbers
   are right for their runs; the paper may not put 37.2 ms beside a claim about the current front-end, nor 7.6 ms in
   the test-set table without saying it is another run.
6. **Farm control 1,977 / 90 + 3,778 / 29 against 1,925 / 88 + 3,830 / 33**: two control maps (old freeway map with
   the scans on disk then; full freeway map). Both reproduced from their rows; 0 false in both. Beyond 200 m: 5,448
   (old map, used by calibration.md) and 5,447 (full map).
7. **Short road false answer 16.5 m against 16.4 m**: te = 16.448 m, so **16.4 m** (boreas_rt.md "16.5" is a rounding
   error); truth 11.57 m from the map route (boreas_rt.md 11.6 right; fp_audit.md "12" coarse).
8. **Short road opposite at 5-15 m, text 62.7 % against table 65.8 %**: the rows give **279 / 424 = 65.8 %**; the text
   of boreas_rt.md is wrong.
9. **Places of the 9 city-route false answers** (kb 12): single linkage on the true positions gives **5 places at
   50 m** (calibration.md right) and **6 places at 30 m**. The "7 query places (30 m linkage)" of facts_round2.md is
   not reproduced with this linkage on the true positions (the rule used there is not stated).
10. **NCLT near answers** (kb 01, kb 16): **243 of 268 within 2 m** (median angle 5.98 deg); 25 are 2-15 m off.
    paper_tables.md 12 ("within 2 m, 3-D angle just above 5 deg") holds for 243 of 268.
11. **DCC01 "only 63 % of the sampled queries have an offset below 5 m"** (HANDOVER.md 9): the sample gives **313 of
    499 counted queries = 62.7 %**, median 4.45 m, 90 % value 6.57 m. True; not in outram_protocol.md.
12. **MapClosures on the out-of-map city queries**: same data covers all 10,066 queries (0 wrong); native covers
    2,204 of them (2 drives; 0 wrong). "Both MapClosures rows 0 of 10,066" holds for the same-data row only.
13. **Odometry loss, estimate against measurement** (kb 11): the measured values of odo_fix.md (loop 2024-12-04
    4,733 -> 5,142, short road 1,432 -> 1,465) are reproduced; the estimates of fp_audit.md 10.1 have no rows.
14. **Single-scan time per query on the Road Trip, 13.8-17.0 ms against 9.6-28.1 ms**: both reproduced; the first is
    per route without the freeway, the second per route and direction with the freeway and control.

Not decidable from rows: cause of rows 19-20 (a diagnosis, not a count; odo_fix.md is the later measurement);
fitness values of mulran_truth_check.md (registration not repeated); KITTI loop-closure development control count
1,376 against 1,146 (development rows not recounted); SegMap map size per km (no per-query rows); fp_audit.md 4
"which two rates" (wording).

## 4. Every difference found, with its size, and the proposed correction

The result documents and kb/results are not edited here.

| # | Document, cell | Now | From the rows | Size | Proposed correction |
|---|---|---|---|---|---|
| D1 | docs/baseline_segmap.md 12.3, SegMap native KITTI global localisation | 1,174 / 8 / 38 | 903 / 1 / 16 (frozen threshold > 6) | -271 found, -7 near, -22 wrong | use 903 / 1 / 16 or label the row "no threshold" |
| D2 | docs/baseline_segmap.md Summary; kb 10 "Totals of false answers" | SegMap native 55 false over six sets | 33 | -22 | 33 |
| D3 | docs/paper_tables.md "Missing rows", tables 1-7; kb 21 M18 | STD on MulRan Sejong "not run" | 967 / 468 / 292, c 0 of 2,146 (5 map shards) | row missing | add the row, marked "map in 5 shards" |
| D4 | docs/paper_tables.md 12 (and kb 01 / 16 wording) | NCLT near answers "within 2 m, angle just above 5 deg" | 243 of 268 within 2 m; 25 at 2-15 m | 25 answers | "243 of 268 within 2 m, angle just above 5 deg" |
| D5 | docs/boreas_rt.md, text on the short road, opposite, 5-15 m | 62.7 % | 65.8 % (279 / 424) | +3.1 points | 65.8 % |
| D6 | docs/boreas_rt.md, false answer of the short road | 16.5 m | 16.45 m (16.448) | 0.05 m (rounding) | 16.4 m |
| D7 | docs/baseline_mapclosures.md 5.1, out-of-map queries | "both MapClosures rows 0" of 10,066 | native row: 0 of 2,204 (2 drives) | scope | "same data 0 of 10,066; native 0 of 2,204 (drives run)" |
| D8 | facts_round2.md Q1 (cited in kb 12) | 7 query places (30 m linkage) | 6 places at 30 m, 5 at 50 m (true positions) | 1 place | state the rule used or use 5 places (50 m) |
| D9 | kb 21 item 12 / rules of the night | KAIST01-03 "development sequences of ours" | KAIST01-03 are test queries of MulRan loop closure (docs/lidar_benchmarks.md B) | wording | "KAIST01 and KAIST03 are test sequences of our MulRan loop-closure set" |
| D10 | docs/outram_protocol.md 3, rounding | KAIST01 accumulation ARE 1.19; DCC01 accumulation 58.1 % | 1.185; 58.15 % | rounding only | none needed |

Stale but not a number of the rows: boreas_rt.md "Accumulation: Not run" (an accumulated run exists:
`boreas_rt_full/summary.md`); paper_tables.md 10 and kb 14 NCLT 37.2 ms (item 5, needs a label, not a new value).

## 5. What could not be recomputed

- Column "With F >= 3.7" of fp_audit.md 7 and every F number (the object statistic of each query is not stored per
  row in a readable form; only aggregate tables).
- Place recall columns (Road Trip), planar readings and form (c) tables of MapClosures, recall at 99.9 / 99 %
  precision (paper_tables.md 4a second and third values, 4b), verdict tables 7a-7b and the cell count "238 of 390".
- Experiment 2 of baselines_same_and_mapthreshold.md, EgoNN + SpectralGV rows, ImLPR / UniLGL / SegMap form (a) and
  (c) tables.
- Forest rows, joint maps to 1,000 km, map memory, Jetson times and every run time other than the rows of 1.11.
- Truth of the car sets other than KITTI global localisation: the recount uses te / re as stored by the evaluator.
- Hard out-of-map S and G: recounted from the stored per-query values, not rebuilt from the 50 hypotheses.
- The drive count "70 drives on 6 routes" of boreas_rt.md (the rows have 65 query drives plus 3 control drives that
  are also farm query drives).

## Commands

```
env -u PYTHONPATH OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python scripts/proof/recount.py    # every part, in order
```

`rt` must run first (it writes `data/work/demos/proof/rt_rows.parquet`, read by `rtb`, `mc_rt`, `calib`,
`disagree`); `car` before the `cmp_*` parts. Run time about 15 minutes on 1-2 threads.
