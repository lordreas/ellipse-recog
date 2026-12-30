# Final design with the calibrated third test: numbers on every set (2026-12-29)

Question: what are the numbers of the final design (S >= 3, G >= 3, Fc >= 3; user decision of 2026-12-29,
[final_design_f.md](../final_design_f.md) section 10) on the test sets, scored as the user decided on 2026-12-29, beside
every stored baseline row?

Status: done from stored rows. No query, no method and no map-only step ran: every map has a stored view file with the
object count. The test sets were computed once with the decided variant; nothing was tuned or changed after the counts.

Command (processor only; about 25 min, most of it for the block maps of the loop-closure sets):

```
env -u PYTHONPATH PYTHONPATH=src /home/leonard/git/ellipse-recog/.venv/bin/python scripts/proof/final_calibrated.py ours
env -u PYTHONPATH PYTHONPATH=src /home/leonard/git/ellipse-recog/.venv/bin/python scripts/proof/final_calibrated.py base
env -u PYTHONPATH PYTHONPATH=src /home/leonard/git/ellipse-recog/.venv/bin/python scripts/proof/final_calibrated.py rtbase
env -u PYTHONPATH PYTHONPATH=src /home/leonard/git/ellipse-recog/.venv/bin/python scripts/proof/final_calibrated.py tables
```

Outputs: `/media/leonard/T9/ellipse-recog/final_calibrated/` (`ours.json`, `base.json`, `rtbase.json`, `tables.md`,
logs; caches of the view statistics in `map_null_cache/`).

## 1. Terms

- **S, G**: -log10 of the tail probability of the count and of the lead under the map's views (map_null.md sections
  13, 15). **F**: Fisher combination of S and the object evidence O. **Fc**: -log10 P_F(F), P_F = the tail model
  fitted to F of the map's own views. New design: answer iff S >= 3, G >= 3 and Fc >= 3. **Old design**: S >= 3,
  G >= 3 and F >= 3.7 (2026-12-24 to 2026-12-29), given beside for the record.
- **True positive (TP)**: an answer whose pose is within 2 m and 5 deg (full 3-D angle) of the truth. **False
  positive (FP)**: every other answer. **Wrong place**: an FP with a position error above 15 m (counted inside FP).
  **No answer**: the method gives no pose. Answers within 2-15 m (the former "near" answers) are FP.
- **Control query**: a query against the map of another place; every answer is an FP at a wrong place. Control
  answers are listed in their own column and are not in the FP column of the own queries. **Out-of-map query**: Road
  Trip city route, more than 200 m from the map drive; every answer is an FP at a wrong place.
- **Truth**: the stored truth, except MulRan DCC02, Riverside02 and Sejong02, where the corrected truth of
  [truth_corrected.md](truth_corrected.md) is used for every method. A query whose registration failed the quality
  test (DCC02 239, Riverside02 273, Sejong02 230 of the queries) has no corrected truth and is scored with the stored
  truth, for every method; such answers are not removed. The corrected truth applies to the sets MulRan across
  sessions and MulRan Sejong only: Riverside02 is also a sequence of MulRan loop closure, whose map is the earlier part
  of the same drive; there the stored truth is used (correction of 2026-12-29, section 7). The totals with the stored truth everywhere are the second table of section 4 (for the appendix).
- **Rows of ours**: single scan (`ours_uf3`, main row); accumulated query with repair A (`ours_ufa3_odoA`, secondary);
  union: the single-scan answer where there is one, else the accumulated answer.
- **Development data**: Road Trip short road and city route (marked "dev"); the six car sets and the other routes are
  test data. Forest development pairs are listed apart.

## 2. How the numbers were made

- Ours, car sets: the stored rows hold s, g, the object count o (answered queries), S, G, F, the two-test answer and
  the map key. Per map key the view statistics come from the map-only files of mode `f3` (single scan) and `f3_accr`
  with the window exclusion (accumulated), pooled over the block maps as `map_null.bg` does; `object_tail` fits the
  tail of F; Fc follows from the stored F. Single scan: `decide_f` run again on s, g, o of every answered query.
- Ours, Road Trip: single scan with the audit's view files `fp_audit/obj/<map>_views.npz` (`ff_table.rt_single`);
  accumulated with `final_f/rt_stats/<map>_f3_accrw.npz` (window exclusion). The union pairs the two rows query by
  query (same queries; the distance to the map drive agrees on every row).
- Forests: the rows and map-only files of [f_forests_scale.md](f_forests_scale.md) (object count stored).
- Answer poses for the corrected truth: the paper-table rows of `ours_uf` (position error equal to the stored rows on
  every answer), the repair-A run files `final_f/q/*_ours_ufa_all_odoA*.jsonl`, the paper-table rows of the
  baselines, and for the Sejong rows of MapClosures and of the same-scans baselines `paper_tables/rows.py:load`
  (`sejong_eval.frame` drops the pose).
- Baselines: the stored rows at their stored operating thresholds: `paper_tables/rows/<set>_<method>.parquet`; STD on
  Sejong with its shard threshold 0.8289; MapClosures (native, same scans) and BEVPlace++, EgoNN, Scan Context with
  the same scans as ours through the readers of their tables (`eval_unilgl.frame` with the method in the stage-1
  list). Road Trip baselines (single scan): `rtb_eval.load`, development threshold (row A).
- Accumulated rows of KITTI loop closure and MulRan loop closure: 1,000 and 2,202 queries were not run with repair A
  (frames before the first block map: no map, no answer; final_design_f.md section 8). They count as "no answer".

## 3. Checks (all passed)

- Old design reproduces the stored rows exactly: on every car set, the decision with F >= 3.7 equals the stored
  three-test answer row by row (single scan `acc3`, accumulated repair A `acc`), and the Road Trip rows (single
  scan, 103,588 rows; accumulated, 103,588 rows). Old-design counts equal final_design_f.md section 3 (single scan),
  section 8 (repair A) and section 5 (Road Trip), and truth_corrected.md for MulRan across sessions and Sejong (e.g.
  6,138 and 11,337 found answers of the single scan with F).
- S recomputed from the view files equals the stored S on every answered query (largest difference 0.0); F
  recomputed from o equals the stored F (0.0). No answered query lacks an object count or a map statistic (car sets,
  Road Trip). The two-test Road Trip answers equal the stored ones.
- Forests: the two-test answers give the stored counts (Venman 5,567 / 16 / 0, DigiForests 784 / 9 / 0).
- Baselines, stored truth: the found / near / wrong / control counts equal docs/paper_tables.md (e.g. KITTI global
  BEVPlace++ 2,102 / 13 / 0, STD on Sejong 967 / 468 / 292), baseline_mapclosures.md (Sejong native 3,438 / 976 / 0),
  and corrected-truth counts equal truth_corrected.md (BEVPlace++ across sessions 5,261, Sejong 11,300). The Road
  Trip baselines equal `boreas_rt_baselines/tables.md` row A (e.g. EgoNN short road opposite 341 / 16 / 553 / 635).

## 4. Results

### Six car sets, total (corrected truth)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 100,036 | 53,473 | 594 | 0 | 45,969 | 0 of 16,758 |
| Ours, accumulated query (repair A) | 100,036 | 58,323 | 1,649 | 0 | 40,064 | 0 of 16,758 |
| Ours, union (single scan first) | 100,036 | 61,141 | 1,031 | 0 | 37,864 | 0 of 16,758 |
| Old design (F >= 3.7), single scan | 100,036 | 53,161 | 581 | 1 | 46,294 | 0 of 16,758 |
| Old design, accumulated query (repair A) | 100,036 | 58,417 | 1,636 | 0 | 39,983 | 0 of 16,758 |
| Old design, union | 100,036 | 61,131 | 1,028 | 1 | 37,877 | 0 of 16,758 |
| BEVPlace++ | 100,036 | 47,740 | 1,443 | 522 | 50,853 | 0 of 16,758 |
| EgoNN | 100,036 | 19,542 | 277 | 44 | 80,217 | 0 of 16,758 |
| ImLPR | 100,036 | 19,174 | 2,375 | 366 | 78,487 | 0 of 16,758 |
| UniLGL | 100,036 | 17,641 | 1,587 | 121 | 80,808 | 4 of 16,758 |
| UniLGL, 10 scans | 100,036 | 22,922 | 1,409 | 41 | 75,705 | 0 of 16,758 |
| Scan Context | 100,036 | 18,270 | 766 | 307 | 81,000 | 0 of 16,758 |
| STD | 84,614 | 2,838 | 594 | 372 | 81,182 | 9 of 16,753 |
| BTC | 84,614 | 4,405 | 153 | 67 | 80,056 | 3 of 16,753 |
| SegMap native | 100,036 | 2,378 | 204 | 33 | 97,454 | 0 of 16,758 |
| SegMap, same scans | 100,036 | 4,735 | 248 | 81 | 95,053 | 0 of 16,758 |
| SegMap, 10 scans | 100,036 | 1,106 | 77 | 10 | 98,853 | 1 of 16,758 |
| MapClosures native | 100,036 | 30,303 | 6,800 | 18 | 62,933 | 1 of 16,758 |
| MapClosures, same scans | 100,036 | 20,913 | 3,447 | 4 | 75,676 | 0 of 16,758 |
| BEVPlace++, same scans | 100,036 | 47,915 | 1,217 | 100 | 50,904 | 0 of 16,758 |
| EgoNN, same scans | 100,036 | 8,262 | 173 | 83 | 91,601 | 1 of 16,758 |
| Scan Context, same scans | 100,036 | 20,273 | 2,154 | 765 | 77,609 | 0 of 16,758 |

### Six car sets, total (stored truth)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 100,036 | 48,433 | 5,634 | 0 | 45,969 | 0 of 16,758 |
| Ours, accumulated query (repair A) | 100,036 | 53,086 | 6,886 | 0 | 40,064 | 0 of 16,758 |
| Ours, union (single scan first) | 100,036 | 55,639 | 6,533 | 0 | 37,864 | 0 of 16,758 |
| Old design (F >= 3.7), single scan | 100,036 | 48,122 | 5,620 | 1 | 46,294 | 0 of 16,758 |
| Old design, accumulated query (repair A) | 100,036 | 53,120 | 6,933 | 0 | 39,983 | 0 of 16,758 |
| Old design, union | 100,036 | 55,609 | 6,550 | 1 | 37,877 | 0 of 16,758 |
| BEVPlace++ | 100,036 | 43,563 | 5,620 | 522 | 50,853 | 0 of 16,758 |
| EgoNN | 100,036 | 18,368 | 1,451 | 44 | 80,217 | 0 of 16,758 |
| ImLPR | 100,036 | 16,537 | 5,012 | 365 | 78,487 | 0 of 16,758 |
| UniLGL | 100,036 | 15,627 | 3,601 | 123 | 80,808 | 4 of 16,758 |
| UniLGL, 10 scans | 100,036 | 20,521 | 3,810 | 41 | 75,705 | 0 of 16,758 |
| Scan Context | 100,036 | 15,253 | 3,783 | 307 | 81,000 | 0 of 16,758 |
| STD | 84,614 | 2,525 | 907 | 373 | 81,182 | 9 of 16,753 |
| BTC | 84,614 | 3,499 | 1,059 | 67 | 80,056 | 3 of 16,753 |
| SegMap native | 100,036 | 2,220 | 362 | 33 | 97,454 | 0 of 16,758 |
| SegMap, same scans | 100,036 | 4,644 | 339 | 81 | 95,053 | 0 of 16,758 |
| SegMap, 10 scans | 100,036 | 953 | 230 | 11 | 98,853 | 1 of 16,758 |
| MapClosures native | 100,036 | 26,152 | 10,951 | 18 | 62,933 | 1 of 16,758 |
| MapClosures, same scans | 100,036 | 18,472 | 5,888 | 4 | 75,676 | 0 of 16,758 |
| BEVPlace++, same scans | 100,036 | 43,504 | 5,628 | 101 | 50,904 | 0 of 16,758 |
| EgoNN, same scans | 100,036 | 8,262 | 173 | 83 | 91,601 | 1 of 16,758 |
| Scan Context, same scans | 100,036 | 17,374 | 5,053 | 767 | 77,609 | 0 of 16,758 |

### KITTI global localisation (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 7,135 | 2,466 | 0 | 0 | 4,669 | 0 of 7,135 |
| Ours, accumulated query (repair A) | 7,135 | 2,710 | 10 | 0 | 4,415 | 0 of 7,135 |
| Ours, union (single scan first) | 7,135 | 2,791 | 1 | 0 | 4,343 | 0 of 7,135 |
| Old design (F >= 3.7), single scan | 7,135 | 2,465 | 0 | 0 | 4,670 | 0 of 7,135 |
| Old design, accumulated query (repair A) | 7,135 | 2,708 | 10 | 0 | 4,417 | 0 of 7,135 |
| Old design, union | 7,135 | 2,791 | 1 | 0 | 4,343 | 0 of 7,135 |
| BEVPlace++ | 7,135 | 2,102 | 13 | 0 | 5,020 | 0 of 7,135 |
| EgoNN | 7,135 | 1,831 | 32 | 18 | 5,272 | 0 of 7,135 |
| ImLPR | 7,135 | 1,367 | 194 | 55 | 5,574 | 0 of 7,135 |
| UniLGL | 7,135 | 1,175 | 58 | 1 | 5,902 | 0 of 7,135 |
| UniLGL, 10 scans | 7,135 | 1,520 | 94 | 2 | 5,521 | 0 of 7,135 |
| Scan Context | 7,135 | 1,343 | 33 | 0 | 5,759 | 0 of 7,135 |
| STD | 7,135 | 1,338 | 81 | 39 | 5,716 | 9 of 7,135 |
| BTC | 7,135 | 1,013 | 15 | 13 | 6,107 | 2 of 7,135 |
| SegMap native | 7,135 | 903 | 17 | 16 | 6,215 | 0 of 7,135 |
| SegMap, same scans | 7,135 | 1,209 | 68 | 54 | 5,858 | 0 of 7,135 |
| SegMap, 10 scans | 7,135 | 382 | 8 | 0 | 6,745 | 0 of 7,135 |
| MapClosures native | 7,135 | 1,769 | 6 | 2 | 5,360 | 1 of 7,135 |
| MapClosures, same scans | 7,135 | 1,785 | 5 | 0 | 5,345 | 0 of 7,135 |
| BEVPlace++, same scans | 7,135 | 1,663 | 4 | 0 | 5,468 | 0 of 7,135 |
| EgoNN, same scans | 7,135 | 1,399 | 52 | 29 | 5,684 | 1 of 7,135 |
| Scan Context, same scans | 7,135 | 986 | 66 | 19 | 6,083 | 0 of 7,135 |

### KITTI loop closure (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 17,135 | 2,954 | 0 | 0 | 14,181 | 0 of 1,718 |
| Ours, accumulated query (repair A) | 17,135 | 3,265 | 15 | 0 | 13,855 | 0 of 1,718 |
| Ours, union (single scan first) | 17,135 | 3,465 | 4 | 0 | 13,666 | 0 of 1,718 |
| Old design (F >= 3.7), single scan | 17,135 | 2,956 | 0 | 0 | 14,179 | 0 of 1,718 |
| Old design, accumulated query (repair A) | 17,135 | 3,269 | 15 | 0 | 13,851 | 0 of 1,718 |
| Old design, union | 17,135 | 3,467 | 4 | 0 | 13,664 | 0 of 1,718 |
| BEVPlace++ | 17,135 | 2,242 | 18 | 2 | 14,875 | 0 of 1,718 |
| EgoNN | 17,135 | 1,755 | 35 | 20 | 15,345 | 0 of 1,718 |
| ImLPR | 17,135 | 1,420 | 202 | 56 | 15,513 | 0 of 1,718 |
| UniLGL | 17,135 | 1,020 | 36 | 0 | 16,079 | 0 of 1,718 |
| UniLGL, 10 scans | 17,135 | 1,457 | 76 | 7 | 15,602 | 0 of 1,718 |
| Scan Context | 17,135 | 1,380 | 46 | 13 | 15,709 | 0 of 1,718 |
| STD | 1,713 | 112 | 25 | 21 | 1,576 | 0 of 1,713 |
| BTC | 1,713 | 95 | 13 | 11 | 1,605 | 1 of 1,713 |
| SegMap native | 17,135 | 186 | 0 | 0 | 16,949 | 0 of 1,718 |
| SegMap, same scans | 17,135 | 522 | 11 | 10 | 16,602 | 0 of 1,718 |
| SegMap, 10 scans | 17,135 | 98 | 2 | 2 | 17,035 | 0 of 1,718 |
| MapClosures native | 17,135 | 2,439 | 12 | 1 | 14,684 | 0 of 1,718 |
| MapClosures, same scans | 17,135 | 1,725 | 2 | 0 | 15,408 | 0 of 1,718 |
| BEVPlace++, same scans | 17,135 | 1,819 | 11 | 0 | 15,305 | 0 of 1,718 |
| EgoNN, same scans | 17,135 | 1,394 | 76 | 53 | 15,665 | 0 of 1,718 |
| Scan Context, same scans | 17,135 | 1,007 | 92 | 45 | 16,036 | 0 of 1,718 |

### MulRan loop closure (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 21,421 | 9,874 | 27 | 0 | 11,520 | 0 of 2,145 |
| Ours, accumulated query (repair A) | 21,421 | 10,053 | 117 | 0 | 11,251 | 0 of 2,145 |
| Ours, union (single scan first) | 21,421 | 10,335 | 39 | 0 | 11,047 | 0 of 2,145 |
| Old design (F >= 3.7), single scan | 21,421 | 9,882 | 28 | 1 | 11,511 | 0 of 2,145 |
| Old design, accumulated query (repair A) | 21,421 | 10,081 | 120 | 0 | 11,220 | 0 of 2,145 |
| Old design, union | 21,421 | 10,347 | 42 | 1 | 11,032 | 0 of 2,145 |
| BEVPlace++ | 21,421 | 6,963 | 4 | 0 | 14,454 | 0 of 2,145 |
| EgoNN | 21,421 | 6,973 | 0 | 0 | 14,448 | 0 of 2,145 |
| ImLPR | 21,421 | 4,908 | 23 | 0 | 16,490 | 0 of 2,145 |
| UniLGL | 21,421 | 3,278 | 3 | 0 | 18,140 | 0 of 2,145 |
| UniLGL, 10 scans | 21,421 | 5,409 | 23 | 0 | 15,989 | 0 of 2,145 |
| Scan Context | 21,421 | 3,988 | 3 | 0 | 17,430 | 0 of 2,145 |
| STD | 21,421 | 3 | 0 | 0 | 21,418 | 0 of 2,145 |
| BTC | 21,421 | 32 | 0 | 0 | 21,389 | 0 of 2,145 |
| SegMap native | 21,421 | 993 | 55 | 0 | 20,373 | 0 of 2,145 |
| SegMap, same scans | 21,421 | 2,846 | 114 | 7 | 18,461 | 0 of 2,145 |
| SegMap, 10 scans | 21,421 | 410 | 22 | 2 | 20,989 | 0 of 2,145 |
| MapClosures native | 21,421 | 9,171 | 385 | 0 | 11,865 | 0 of 2,145 |
| MapClosures, same scans | 21,421 | 7,654 | 387 | 2 | 13,380 | 0 of 2,145 |
| BEVPlace++, same scans | 21,421 | 7,254 | 11 | 0 | 14,156 | 0 of 2,145 |
| EgoNN, same scans | 21,421 | 2,942 | 3 | 1 | 18,476 | 0 of 2,145 |
| Scan Context, same scans | 21,421 | 5,442 | 30 | 0 | 15,949 | 0 of 2,145 |

### MulRan across sessions (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 8,140 | 6,141 | 151 | 0 | 1,848 | 0 of 815 |
| Ours, accumulated query (repair A) | 8,140 | 6,151 | 194 | 0 | 1,795 | 0 of 815 |
| Ours, union (single scan first) | 8,140 | 6,523 | 171 | 0 | 1,446 | 0 of 815 |
| Old design (F >= 3.7), single scan | 8,140 | 6,138 | 151 | 0 | 1,851 | 0 of 815 |
| Old design, accumulated query (repair A) | 8,140 | 6,235 | 194 | 0 | 1,711 | 0 of 815 |
| Old design, union | 8,140 | 6,541 | 171 | 0 | 1,428 | 0 of 815 |
| BEVPlace++ | 8,140 | 5,261 | 195 | 47 | 2,684 | 0 of 815 |
| EgoNN | 8,140 | 1,214 | 23 | 0 | 6,903 | 0 of 815 |
| ImLPR | 8,140 | 2,986 | 527 | 60 | 4,627 | 0 of 815 |
| UniLGL | 8,140 | 2,261 | 148 | 1 | 5,731 | 0 of 815 |
| UniLGL, 10 scans | 8,140 | 2,732 | 164 | 3 | 5,244 | 0 of 815 |
| Scan Context | 8,140 | 3,146 | 317 | 137 | 4,677 | 0 of 815 |
| STD | 8,140 | 54 | 26 | 21 | 8,060 | 0 of 815 |
| BTC | 8,140 | 360 | 16 | 12 | 7,764 | 0 of 815 |
| SegMap native | 8,140 | 229 | 42 | 0 | 7,869 | 0 of 815 |
| SegMap, same scans | 8,140 | 99 | 15 | 0 | 8,026 | 0 of 815 |
| SegMap, 10 scans | 8,140 | 198 | 28 | 2 | 7,914 | 0 of 815 |
| MapClosures native | 8,140 | 6,028 | 372 | 0 | 1,740 | 0 of 815 |
| MapClosures, same scans | 8,140 | 4,807 | 366 | 1 | 2,967 | 0 of 815 |
| BEVPlace++, same scans | 8,140 | 5,278 | 150 | 2 | 2,712 | 0 of 815 |
| EgoNN, same scans | 8,140 | 3 | 0 | 0 | 8,137 | 0 of 815 |
| Scan Context, same scans | 8,140 | 3,316 | 936 | 277 | 3,888 | 0 of 815 |

### NCLT (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 27,970 | 20,689 | 264 | 0 | 7,017 | 0 of 2,799 |
| Ours, accumulated query (repair A) | 27,970 | 23,550 | 1,148 | 0 | 3,272 | 0 of 2,799 |
| Ours, union (single scan first) | 27,970 | 24,428 | 653 | 0 | 2,889 | 0 of 2,799 |
| Old design (F >= 3.7), single scan | 27,970 | 20,383 | 250 | 0 | 7,337 | 0 of 2,799 |
| Old design, accumulated query (repair A) | 27,970 | 23,443 | 1,132 | 0 | 3,395 | 0 of 2,799 |
| Old design, union | 27,970 | 24,324 | 647 | 0 | 2,999 | 0 of 2,799 |
| BEVPlace++ | 27,970 | 19,872 | 364 | 9 | 7,734 | 0 of 2,799 |
| EgoNN | 27,970 | 5,202 | 81 | 2 | 22,687 | 0 of 2,799 |
| ImLPR | 27,970 | 913 | 494 | 5 | 26,563 | 0 of 2,799 |
| UniLGL | 27,970 | 7,692 | 1,012 | 22 | 19,266 | 4 of 2,799 |
| UniLGL, 10 scans | 27,970 | 9,002 | 819 | 9 | 18,149 | 0 of 2,799 |
| Scan Context | 27,970 | 0 | 0 | 0 | 27,970 | 0 of 2,799 |
| STD | 27,970 | 64 | 2 | 0 | 27,904 | 0 of 2,799 |
| BTC | 27,970 | 228 | 5 | 0 | 27,737 | 0 of 2,799 |
| SegMap native | 27,970 | 0 | 0 | 0 | 27,970 | 0 of 2,799 |
| SegMap, same scans | 27,970 | 15 | 12 | 0 | 27,943 | 0 of 2,799 |
| SegMap, 10 scans | 27,970 | 0 | 0 | 0 | 27,970 | 0 of 2,799 |
| MapClosures native | 27,970 | 6,588 | 5,919 | 15 | 15,463 | 0 of 2,799 |
| MapClosures, same scans | 27,970 | 3,763 | 2,615 | 1 | 21,592 | 0 of 2,799 |
| BEVPlace++, same scans | 27,970 | 20,511 | 655 | 2 | 6,804 | 0 of 2,799 |
| EgoNN, same scans | 27,970 | 2,517 | 42 | 0 | 25,411 | 0 of 2,799 |
| Scan Context, same scans | 27,970 | 2,303 | 191 | 16 | 25,476 | 0 of 2,799 |

### MulRan Sejong (corrected truth where it exists)

| Row | queries | TP | FP | of which wrong place | no answer | control answers |
|---|---|---|---|---|---|---|
| Ours, single scan | 18,235 | 11,349 | 152 | 0 | 6,734 | 0 of 2,146 |
| Ours, accumulated query (repair A) | 18,235 | 12,594 | 165 | 0 | 5,476 | 0 of 2,146 |
| Ours, union (single scan first) | 18,235 | 13,599 | 163 | 0 | 4,473 | 0 of 2,146 |
| Old design (F >= 3.7), single scan | 18,235 | 11,337 | 152 | 0 | 6,746 | 0 of 2,146 |
| Old design, accumulated query (repair A) | 18,235 | 12,681 | 165 | 0 | 5,389 | 0 of 2,146 |
| Old design, union | 18,235 | 13,661 | 163 | 0 | 4,411 | 0 of 2,146 |
| BEVPlace++ | 18,235 | 11,300 | 849 | 464 | 6,086 | 0 of 2,146 |
| EgoNN | 18,235 | 2,567 | 106 | 4 | 15,562 | 0 of 2,146 |
| ImLPR | 18,235 | 7,580 | 935 | 190 | 9,720 | 0 of 2,146 |
| UniLGL | 18,235 | 2,215 | 330 | 97 | 15,690 | 0 of 2,146 |
| UniLGL, 10 scans | 18,235 | 2,802 | 233 | 20 | 15,200 | 0 of 2,146 |
| Scan Context | 18,235 | 8,413 | 367 | 157 | 9,455 | 0 of 2,146 |
| STD | 18,235 | 1,267 | 460 | 291 | 16,508 | 0 of 2,146 |
| BTC | 18,235 | 2,677 | 104 | 31 | 15,454 | 0 of 2,146 |
| SegMap native | 18,235 | 67 | 90 | 17 | 18,078 | 0 of 2,146 |
| SegMap, same scans | 18,235 | 44 | 28 | 10 | 18,163 | 0 of 2,146 |
| SegMap, 10 scans | 18,235 | 18 | 17 | 4 | 18,200 | 1 of 2,146 |
| MapClosures native | 18,235 | 4,308 | 106 | 0 | 13,821 | 0 of 2,146 |
| MapClosures, same scans | 18,235 | 1,179 | 72 | 0 | 16,984 | 0 of 2,146 |
| BEVPlace++, same scans | 18,235 | 11,390 | 386 | 96 | 6,459 | 0 of 2,146 |
| EgoNN, same scans | 18,235 | 7 | 0 | 0 | 18,228 | 0 of 2,146 |
| Scan Context, same scans | 18,235 | 7,219 | 839 | 408 | 10,177 | 0 of 2,146 |

### Road Trip, per route and direction

| Route | Direction | queries | single scan: TP / FP / wrong place | accumulated (A) | union | old design single | old accumulated | old union |
|---|---|---|---|---|---|---|---|---|
| short road (dev) | same | 1,343 | 775 / 0 / 0 | 800 / 5 / 0 | 817 / 0 / 0 | 775 / 0 / 0 | 800 / 5 / 0 | 817 / 0 / 0 |
| short road (dev) | opposite | 1,545 | 628 / 0 / 0 | 665 / 0 / 0 | 693 / 0 / 0 | 626 / 0 / 0 | 665 / 0 / 0 | 691 / 0 / 0 |
| city route (dev) | same | 28,348 | 20,515 / 7 / 2 | 21,982 / 5 / 0 | 21,991 / 7 / 2 | 20,510 / 3 / 0 | 21,982 / 5 / 0 | 21,993 / 3 / 0 |
| city route (dev) | opposite | 7,797 | 2,612 / 0 / 0 | 3,109 / 2 / 0 | 3,112 / 1 / 0 | 2,611 / 0 / 0 | 3,109 / 2 / 0 | 3,112 / 1 / 0 |
| loop 2024-12-04 | same | 7,626 | 4,849 / 0 / 0 | 5,141 / 26 / 0 | 5,170 / 0 / 0 | 4,849 / 0 / 0 | 5,141 / 26 / 0 | 5,170 / 0 / 0 |
| loop 2024-12-04 | opposite | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| farm | same | 17,261 | 13,686 / 0 / 0 | 13,916 / 28 / 0 | 14,838 / 0 / 0 | 13,685 / 0 / 0 | 13,925 / 28 / 0 | 14,838 / 0 / 0 |
| farm | opposite | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| freeway | same | 9,466 | 8,932 / 0 / 0 | 9,353 / 34 / 0 | 9,412 / 0 / 0 | 8,932 / 0 / 0 | 9,354 / 34 / 0 | 9,412 / 0 / 0 |
| freeway | opposite | 9,430 | 1,564 / 0 / 0 | 3,940 / 4 / 0 | 3,944 / 4 / 0 | 1,564 / 0 / 0 | 3,941 / 4 / 0 | 3,945 / 4 / 0 |
| loop 2025-07-18 | same | 11,189 | 9,105 / 1,403 / 0 | 9,347 / 1,506 / 0 | 9,355 / 1,527 / 0 | 9,107 / 1,404 / 0 | 9,348 / 1,506 / 0 | 9,356 / 1,528 / 0 |
| loop 2025-08-06 | same | 9,510 | 8,311 / 1,153 / 0 | 8,302 / 1,201 / 0 | 8,347 / 1,161 / 0 | 8,311 / 1,153 / 0 | 8,302 / 1,201 / 0 | 8,347 / 1,161 / 0 |
| loop 2025-08-06 | opposite | 48 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 |

### Forests

| Set | queries | new: TP / FP / wrong place / no answer | old (F >= 3.7) | two tests |
|---|---|---|---|---|
| Wild-Places Venman, 11 test pairs | 5,583 | 5,567 / 16 / 0 / 0 | 5,567 / 16 / 0 / 0 | 5,567 / 16 / 0 / 0 |
| DigiForests, 5 test sessions | 1,441 | 784 / 9 / 0 / 648 | 784 / 9 / 0 / 648 | 784 / 9 / 0 / 648 |
| Venman development q04_m03 | 537 | 537 / 0 / 0 / 0 | 537 / 0 / 0 / 0 | 537 / 0 / 0 / 0 |
| DigiForests development C1 2023-10 | 545 | 325 / 3 / 0 / 217 | 325 / 3 / 0 / 217 | 325 / 3 / 0 / 217 |

### Road Trip baselines, single scan, development threshold (row A)

| Method | Route | Direction | queries | TP | FP | of which wrong place | no answer |
|---|---|---|---|---|---|---|---|
| BEVPlace++ | farm drives on the freeway map (control and shared road) | same | 1,925 | 55 | 0 | 0 | 1,870 |
| BEVPlace++ | farm drives on the freeway map (control and shared road) | opposite | 3,830 | 10 | 0 | 0 | 3,820 |
| BEVPlace++ | farm | same | 17,261 | 13,535 | 1,644 | 557 | 2,082 |
| BEVPlace++ | farm | opposite | 24 | 24 | 0 | 0 | 0 |
| BEVPlace++ | freeway | same | 9,466 | 6,258 | 359 | 99 | 2,849 |
| BEVPlace++ | freeway | opposite | 9,430 | 408 | 151 | 148 | 8,871 |
| BEVPlace++ | city route | same | 28,348 | 17,750 | 16 | 0 | 10,582 |
| BEVPlace++ | city route | opposite | 7,797 | 1,958 | 5 | 3 | 5,834 |
| BEVPlace++ | loop 2025-07-18 | same | 11,189 | 9,448 | 1,705 | 0 | 36 |
| BEVPlace++ | loop 2025-08-06 | same | 9,510 | 7,717 | 1,049 | 0 | 744 |
| BEVPlace++ | loop 2025-08-06 | opposite | 48 | 44 | 4 | 0 | 0 |
| BEVPlace++ | loop 2024-12-04 | same | 7,626 | 3,324 | 1,545 | 1,001 | 2,757 |
| BEVPlace++ | loop 2024-12-04 | opposite | 1 | 1 | 0 | 0 | 0 |
| BEVPlace++ | short road | same | 1,343 | 859 | 393 | 317 | 91 |
| BEVPlace++ | short road | opposite | 1,545 | 387 | 25 | 25 | 1,133 |
| EgoNN | farm drives on the freeway map (control and shared road) | same | 1,925 | 63 | 54 | 54 | 1,808 |
| EgoNN | farm drives on the freeway map (control and shared road) | opposite | 3,830 | 13 | 40 | 40 | 3,777 |
| EgoNN | farm | same | 17,261 | 13,961 | 188 | 142 | 3,112 |
| EgoNN | farm | opposite | 24 | 24 | 0 | 0 | 0 |
| EgoNN | freeway | same | 9,466 | 9,297 | 2 | 0 | 167 |
| EgoNN | freeway | opposite | 9,430 | 301 | 68 | 64 | 9,061 |
| EgoNN | city route | same | 28,348 | 21,261 | 3 | 2 | 7,084 |
| EgoNN | city route | opposite | 7,797 | 2,622 | 1 | 1 | 5,174 |
| EgoNN | loop 2025-07-18 | same | 11,189 | 9,458 | 1,699 | 0 | 32 |
| EgoNN | loop 2025-08-06 | same | 9,510 | 8,299 | 1,150 | 0 | 61 |
| EgoNN | loop 2025-08-06 | opposite | 48 | 43 | 5 | 0 | 0 |
| EgoNN | loop 2024-12-04 | same | 7,626 | 6,380 | 1,192 | 1,133 | 54 |
| EgoNN | loop 2024-12-04 | opposite | 1 | 1 | 0 | 0 | 0 |
| EgoNN | short road | same | 1,343 | 1,029 | 314 | 216 | 0 |
| EgoNN | short road | opposite | 1,545 | 341 | 569 | 553 | 635 |
| Scan Context | farm drives on the freeway map (control and shared road) | same | 1,925 | 40 | 12 | 4 | 1,873 |
| Scan Context | farm drives on the freeway map (control and shared road) | opposite | 3,830 | 4 | 5 | 3 | 3,821 |
| Scan Context | farm | same | 17,261 | 10,504 | 2,422 | 1,560 | 4,335 |
| Scan Context | farm | opposite | 24 | 22 | 2 | 0 | 0 |
| Scan Context | freeway | same | 9,466 | 4,486 | 213 | 9 | 4,767 |
| Scan Context | freeway | opposite | 9,430 | 12 | 149 | 104 | 9,269 |
| Scan Context | city route | same | 28,348 | 15,740 | 910 | 19 | 11,698 |
| Scan Context | city route | opposite | 7,797 | 1,627 | 148 | 7 | 6,022 |
| Scan Context | loop 2025-07-18 | same | 11,189 | 8,453 | 2,644 | 115 | 92 |
| Scan Context | loop 2025-08-06 | same | 9,510 | 6,308 | 1,362 | 4 | 1,840 |
| Scan Context | loop 2025-08-06 | opposite | 48 | 34 | 8 | 0 | 6 |
| Scan Context | loop 2024-12-04 | same | 7,626 | 3,205 | 1,460 | 1,356 | 2,961 |
| Scan Context | loop 2024-12-04 | opposite | 1 | 0 | 0 | 0 | 1 |
| Scan Context | short road | same | 1,343 | 909 | 428 | 342 | 6 |
| Scan Context | short road | opposite | 1,545 | 4 | 640 | 611 | 901 |
| BTC | farm | same | 17,261 | 2,881 | 11 | 4 | 14,369 |
| BTC | farm | opposite | 24 | 9 | 0 | 0 | 15 |
| BTC | city route | same | 28,348 | 6,299 | 7 | 3 | 22,042 |
| BTC | city route | opposite | 7,797 | 222 | 1 | 0 | 7,574 |
| BTC | loop 2025-07-18 | same | 11,189 | 2,404 | 248 | 5 | 8,537 |
| BTC | loop 2025-08-06 | same | 9,510 | 5,452 | 638 | 11 | 3,420 |
| BTC | loop 2025-08-06 | opposite | 48 | 29 | 3 | 0 | 16 |
| BTC | loop 2024-12-04 | same | 7,626 | 1,353 | 6 | 0 | 6,267 |
| BTC | loop 2024-12-04 | opposite | 1 | 1 | 0 | 0 | 0 |
| BTC | short road | same | 1,343 | 361 | 0 | 0 | 982 |
| BTC | short road | opposite | 1,545 | 124 | 1 | 0 | 1,420 |

## 5. What the numbers show

- **Wrong places.** The new design gives 0 answers at a wrong place and 0 control answers in every row of ours on
  the six car sets (single scan, accumulated, union) and on every locked Road Trip route. The one wrong-place answer
  of the old design on the car sets (MulRan loop closure, single scan, DCC03 / 2795, F 3.73) is refused by Fc. On the
  development city route the new design keeps the two false answers that the study already showed (2024-12-03-13-13 /
  861 and 863, f_from_map.md section 4.4): single scan 2 at a wrong place, union 2.
- **True positives against the old design** (six car sets, corrected truth): single scan 53,473 against 53,161
  (+312; NCLT +306); accumulated 58,323 against 58,417 (-94; MulRan across sessions -84, Sejong -87, NCLT +107);
  union 61,141 against 61,131 (+10). Road Trip locked routes: equal within 9 per row.
- **False positives of ours are answers at 2-15 m**, none at a wrong place. With the corrected truth the MulRan
  across-session and Sejong FP of ours (151 and 152, single scan) are all on queries without a corrected truth. The
  loops 2025-07-18 and 2025-08-06 keep 1,403 and 1,153 such answers (single scan), as the near answers of the earlier
  tables.
- **Baselines.** At their stored thresholds every car baseline row has answers at a wrong place (4 to 765 in total
  over the six sets). The baseline with the most TP, BEVPlace++ (single scan 47,740; same scans 47,915), has 522 and
  100 at a wrong place. On the Road Trip, every baseline row at the development threshold has
  answers at a wrong place on at least one route and direction.
- **Forests**: no change; Fc >= 3 holds on every two-test answer.

## 6. Rows that could not be computed

- Road Trip farm drives on the freeway map, single scan: the stored rows hold no object count (no audit query file
  for these drives), so neither third test can be decided. With two tests the answers more than 200 m from the
  freeway map are 0 (calibration line, 5,448 queries); a third test only removes answers, so that line stays 0. The
  other farm-control rows lie on the shared road (119 two-test answers) and are not a control.
- Road Trip farm on the freeway map, accumulated query: not part of the stored rows.
- Road Trip baselines with the same scans as ours, and MapClosures on the Road Trip: stored, not recounted here.
- Car accumulated rows: every row with repair A has its object count stored (F of every two-test answer); none is
  missing. The car accumulated rows with the stored odometry (`ours_ufa3`) are not the design and are not shown.

## 7. Correction (2026-12-29, same day)

The first version of this document (commit c1d02c25) applied the corrected truth of Riverside02 also to the
Riverside02 queries of MulRan loop closure. That truth registers the query scans to the map session Riverside01; in
loop closure the map is the earlier part of Riverside02 itself, so the stored truth is the right one there. Our rows
were not affected (their loop-closure rows carried no answer pose, so the stored truth was used), but every baseline
lost true positives on MulRan loop closure (BEVPlace++ 533, EgoNN 471, ImLPR 220, Scan Context 270, MapClosures native
612). Found by comparing with [classes_and_scoring.md](classes_and_scoring.md) section 5; after the fix every
baseline total with the corrected truth equals that document (BEVPlace++ 47,740 / 1,443, EgoNN 19,542 / 277, ImLPR
19,174 / 2,375, Scan Context 18,270 / 766; FP there = near + wrong). Rows of ours unchanged.

## 8. Correction (2026-12-30): baselines on the farm drives against the freeway map

Section 4 (table "Road Trip baselines, single scan, development threshold (row A)") counted every answer of the
three farm drives on the freeway map as an FP at a wrong place, as if all 5,755 queries were control queries. Only
the queries more than 200 m from the freeway map are control queries: 5,447 of 5,755 by the distance of the stored
baseline rows (section 6 gives 5,448 from our rows). The other queries lie on the road that the farm and freeway
routes share, and an answer there can be a TP. The script (`final_calibrated.py rtbase`) now scores these drives as
the city route: TP = within 2 m and 5 deg and not a control query; every answer to a control query is an FP at a
wrong place. Recomputed from the stored rows (CPU only, no method run); only the six rows of these drives change.
Totals of both directions, before -> after (TP / FP / of which wrong place):

| Method | before | after |
|---|---|---|
| BEVPlace++ | 0 / 65 / 65 | 65 / 0 / 0 |
| EgoNN | 0 / 170 / 170 | 76 / 94 / 94 |
| Scan Context | 0 / 61 / 61 | 44 / 17 / 7 |

The new numbers equal [boreas_rt_baselines.md](../boreas_rt_baselines.md) section 7, rows "Farm control (freeway
map)" (found / near / wrong: BEVPlace++ 65 / 0 / 0, EgoNN 76 / 0 / 94, Scan Context 44 / 10 / 7). Every FP at a
wrong place of EgoNN and Scan Context here is on a control query. The statement of section 5 (every baseline row at
the development threshold has answers at a wrong place on at least one route and direction) still holds. The stored
output `/media/leonard/T9/ellipse-recog/final_calibrated/rtbase.json` and `tables.md` are from before this
correction; run `final_calibrated.py rtbase` and `tables` again to renew them.
