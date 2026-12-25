> Record of the two-test design (S >= 3 and G >= 3). The design with the third test F >= 3.7 (adopted 2026-12-24): [final_design_f.md](final_design_f.md).

# Paper tables: ours against every baseline on the six car test sets (2026-12-23)

All numbers come from the stored per-query rows of the final test runs; no method was run again. Code:
[rows.py](../scripts/paper_tables/rows.py) (reads the rows with the readers of the stored tables: `map_null.rule_frame`
for ours, `u_test_eval.frames` for the baselines, `overlap.generic_rows` and the second control set of
`sejong_eval.frame` for Sejong) and [tables.py](../scripts/paper_tables/tables.py) (every table below). Outputs:
`data/work/demos/paper_tables/` (`rows/<set>_<method>.parquet`, `tables.md`, `tables.json`). Forests, joint maps, run
time and map memory come from the documents named in their sections (rows not on disk in this form).

## Terms

- **Answer**: the pose a method gives for a query at its frozen setting. **Found**: within 2 m and 5 deg of the truth
  (rotation = full 3-D angle between the two rotations). **Wrong**: more than 15 m from the truth. **Near**: every
  other answer (2-15 m, or within 2 m with more than 5 deg). **Refused**: no answer.
- **Control query**: a query run against the map of another place; every answer to it is false. **False answers** =
  wrong + control answers; "with near" adds the near answers.
- **Counts** (the queries a recall is taken over): **all** = every query of the set; **overlap** = queries whose scan
  overlaps the map by at least 20% (docs/eval_overlap.md, true poses, the same for every method); **revisit** =
  queries with a map entry within 5 m (true positions; on MulRan loop closure 9,100 queries, the papers use 3 m there
  and count 7,648).
- **Ours, single scan** = the final design (`ours_uf`, docs/map_null.md section 13); **ours, accumulation** = the
  scan plus earlier scans every 10 m back to 60 m (`ours_ufa`, section 15). One setting for all sets; thresholds
  from the map (count statistic S and lead statistic G, both at least 3, that is a chance level of at most 1e-3 each).
- **Baselines**: one threshold per data set, chosen on development data (`thresholds.json` of each task). Rows:
  BEVPlace++, EgoNN, ImLPR, UniLGL (single scan; 10 joined scans), Scan Context, STD and BTC (key frames of 10 scans;
  on KITTI loop closure 1,713 queries), SegMap (native local map; the same scans as our accumulation; 10 joined scans).
- **Score of a sweep**: ours min(S, G); each baseline its own score (inliers, similarity). Every row with a finite
  score takes part, ties form one step.
- **Sets**: KITTI global localisation (KITTI 00, 02, 05, 06, 08 against their own first part, SemanticKITTI poses),
  KITTI loop closure (same drives, earlier frames as map), MulRan loop closure (KAIST01-03, DCC03, Riverside02),
  MulRan across sessions (DCC01 -> 02, Riverside01 -> 02), NCLT (six sessions against 2012-01-15), MulRan Sejong
  (Sejong01 -> 02).

## Missing rows and one correction

- **STD on MulRan Sejong: rows exist, with the map in 5 shards** (corrected 2026-12-25, docs/proof/numbers.md
  item 2 and D3; was: "not run"). The whole Sejong01 map does not fit the 10 GB memory rule (docs/baseline_scale.md 5),
  so the map is split into 5 shards and each shard answers every query (docs/baselines_extra.md 2): 967 / 468 / 292,
  c 0 of 2,146. It is not a full-map run. Its control run against DCC01 ran (0 answers). Every other baseline has rows
  on all six sets.
- STD and BTC answer on key frames in KITTI loop closure (1,713 queries and 1,713 control queries, not 17,135); the
  verdicts compare ours on the same 1,713 queries.
- EgoNN's released weights were trained on Sejong (all of it except the test region): its Sejong row is not a
  held-out test.
- **Correction: SegMap native, KITTI global localisation.** docs/baseline_segmap.md 12.3 gives 1,174 / 8 / 38. That
  row was read without its frozen threshold (6 clusters; the reader `u_test_eval.frames` applies a KITTI stage-1
  threshold only to the methods of its list `BASE`, and `segmap_native` is not in it). With the frozen threshold the
  row is **903 / 1 / 16** (used here). The other SegMap native sets and every other row reproduce the documents.
- Forests: only TreeLoc++ (Wild-Places Venman only), BEVPlace++ (public weights, retrained on other forest places,
  trained on the map session) and Scan Context ran. EgoNN, ImLPR, UniLGL, SegMap, STD, BTC: not run in forests.
- Joint maps to 1,000 km: BEVPlace++ and Scan Context to 1,000 km, EgoNN to 316 km; ImLPR, UniLGL, SegMap, STD, BTC
  not run.
- Run time of ImLPR, UniLGL and SegMap: measured on development sets (KITTI 13, NCLT 2012-05-26, MulRan Riverside03),
  not on the test sets.

## Tables

### 1-2. Main table (near not false / near false)

Per row: found / near / wrong among all own queries; control answers of control queries; False = wrong + control answers; False with near = near + wrong + control answers; recall % with found / counted for all queries, overlap >= 20%, map entry within 5 m. Near counted as false changes only the two False columns (found and recall stay).

**KITTI global loc.**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 7,135 | 2,466 / 0 / 0 | 0 of 7,135 | 0 | 0 | 34.6 (2,466 / 7,135) | 82.5 (2,460 / 2,983) | 96.2 (1,963 / 2,040) |
| Ours, accumulation | 7,135 | 2,709 / 14 / 0 | 0 of 7,135 | 0 | 14 | 38.0 (2,709 / 7,135) | 87.5 (2,609 / 2,983) | 95.3 (1,944 / 2,040) |
| BEVPlace++ | 7,135 | 2,102 / 13 / 0 | 0 of 7,135 | 0 | 13 | 29.5 (2,102 / 7,135) | 70.2 (2,093 / 2,983) | 97.2 (1,983 / 2,040) |
| EgoNN | 7,135 | 1,831 / 14 / 18 | 0 of 7,135 | 18 | 32 | 25.7 (1,831 / 7,135) | 61.1 (1,822 / 2,983) | 89.4 (1,824 / 2,040) |
| ImLPR | 7,135 | 1,367 / 139 / 55 | 0 of 7,135 | 55 | 194 | 19.2 (1,367 / 7,135) | 45.3 (1,352 / 2,983) | 67.0 (1,367 / 2,040) |
| UniLGL | 7,135 | 1,175 / 57 / 1 | 0 of 7,135 | 1 | 58 | 16.5 (1,175 / 7,135) | 39.2 (1,170 / 2,983) | 57.2 (1,167 / 2,040) |
| UniLGL, 10 scans | 7,135 | 1,520 / 92 / 2 | 0 of 7,135 | 2 | 94 | 21.3 (1,520 / 7,135) | 50.8 (1,515 / 2,983) | 73.0 (1,489 / 2,040) |
| Scan Context | 7,135 | 1,343 / 33 / 0 | 0 of 7,135 | 0 | 33 | 18.8 (1,343 / 7,135) | 44.6 (1,330 / 2,983) | 65.8 (1,343 / 2,040) |
| STD | 7,135 | 1,338 / 42 / 39 | 9 of 7,135 | 48 | 90 | 18.8 (1,338 / 7,135) | 44.8 (1,335 / 2,983) | 57.9 (1,182 / 2,040) |
| BTC | 7,135 | 1,013 / 2 / 13 | 2 of 7,135 | 15 | 17 | 14.2 (1,013 / 7,135) | 34.0 (1,013 / 2,983) | 48.3 (985 / 2,040) |
| SegMap native | 7,135 | 903 / 1 / 16 | 0 of 7,135 | 16 | 17 | 12.7 (903 / 7,135) | 30.3 (903 / 2,983) | 42.0 (857 / 2,040) |
| SegMap, same data | 7,135 | 1,209 / 14 / 54 | 0 of 7,135 | 54 | 68 | 16.9 (1,209 / 7,135) | 40.5 (1,209 / 2,983) | 53.4 (1,090 / 2,040) |
| SegMap, 10 scans | 7,135 | 382 / 8 / 0 | 0 of 7,135 | 0 | 8 | 5.4 (382 / 7,135) | 12.8 (382 / 2,983) | 17.9 (366 / 2,040) |

**KITTI loop closure**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 17,135 | 2,958 / 0 / 0 | 0 of 1,718 | 0 | 0 | 17.3 (2,958 / 17,135) | 67.8 (2,957 / 4,363) | 94.3 (2,056 / 2,181) |
| Ours, accumulation | 17,135 | 3,282 / 15 / 1 | 0 of 1,718 | 1 | 16 | 19.2 (3,282 / 17,135) | 72.4 (3,159 / 4,363) | 93.3 (2,035 / 2,181) |
| BEVPlace++ | 17,135 | 2,242 / 16 / 2 | 0 of 1,718 | 2 | 18 | 13.1 (2,242 / 17,135) | 51.2 (2,233 / 4,363) | 97.2 (2,119 / 2,181) |
| EgoNN | 17,135 | 1,755 / 15 / 20 | 0 of 1,718 | 20 | 35 | 10.2 (1,755 / 17,135) | 40.0 (1,746 / 4,363) | 80.5 (1,755 / 2,181) |
| ImLPR | 17,135 | 1,420 / 146 / 56 | 0 of 1,718 | 56 | 202 | 8.3 (1,420 / 17,135) | 32.2 (1,405 / 4,363) | 65.1 (1,420 / 2,181) |
| UniLGL | 17,135 | 1,020 / 36 / 0 | 0 of 1,718 | 0 | 36 | 6.0 (1,020 / 17,135) | 23.3 (1,015 / 4,363) | 46.6 (1,016 / 2,181) |
| UniLGL, 10 scans | 17,135 | 1,457 / 69 / 7 | 0 of 1,718 | 7 | 76 | 8.5 (1,457 / 17,135) | 33.3 (1,453 / 4,363) | 65.6 (1,430 / 2,181) |
| Scan Context | 17,135 | 1,380 / 33 / 13 | 0 of 1,718 | 13 | 46 | 8.1 (1,380 / 17,135) | 31.3 (1,367 / 4,363) | 63.3 (1,380 / 2,181) |
| STD | 1,713 | 112 / 4 / 21 | 0 of 1,713 | 21 | 25 | 6.5 (112 / 1,713) | 25.6 (112 / 437) | 37.6 (83 / 221) |
| BTC | 1,713 | 95 / 2 / 11 | 1 of 1,713 | 12 | 14 | 5.5 (95 / 1,713) | 21.7 (95 / 437) | 35.7 (79 / 221) |
| SegMap native | 17,135 | 186 / 0 / 0 | 0 of 1,718 | 0 | 0 | 1.1 (186 / 17,135) | 4.3 (186 / 4,363) | 7.4 (161 / 2,181) |
| SegMap, same data | 17,135 | 522 / 1 / 10 | 0 of 1,718 | 10 | 11 | 3.0 (522 / 17,135) | 12.0 (522 / 4,363) | 21.5 (468 / 2,181) |
| SegMap, 10 scans | 17,135 | 98 / 0 / 2 | 0 of 1,718 | 2 | 2 | 0.6 (98 / 17,135) | 2.2 (98 / 4,363) | 3.9 (85 / 2,181) |

**MulRan loop closure**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 21,421 | 9,890 / 27 / 1 | 0 of 2,145 | 1 | 28 | 46.2 (9,890 / 21,421) | 89.6 (9,889 / 11,033) | 95.0 (8,647 / 9,100) |
| Ours, accumulation | 21,421 | 10,057 / 121 / 0 | 0 of 2,145 | 0 | 121 | 46.9 (10,057 / 21,421) | 90.2 (9,952 / 11,033) | 94.5 (8,597 / 9,100) |
| BEVPlace++ | 21,421 | 6,963 / 4 / 0 | 0 of 2,145 | 0 | 4 | 32.5 (6,963 / 21,421) | 63.1 (6,963 / 11,033) | 76.4 (6,953 / 9,100) |
| EgoNN | 21,421 | 6,973 / 0 / 0 | 0 of 2,145 | 0 | 0 | 32.6 (6,973 / 21,421) | 63.2 (6,973 / 11,033) | 76.6 (6,970 / 9,100) |
| ImLPR | 21,421 | 4,908 / 23 / 0 | 0 of 2,145 | 0 | 23 | 22.9 (4,908 / 21,421) | 44.5 (4,908 / 11,033) | 53.9 (4,908 / 9,100) |
| UniLGL | 21,421 | 3,278 / 3 / 0 | 0 of 2,145 | 0 | 3 | 15.3 (3,278 / 21,421) | 29.7 (3,278 / 11,033) | 36.0 (3,278 / 9,100) |
| UniLGL, 10 scans | 21,421 | 5,409 / 23 / 0 | 0 of 2,145 | 0 | 23 | 25.3 (5,409 / 21,421) | 49.0 (5,409 / 11,033) | 59.4 (5,401 / 9,100) |
| Scan Context | 21,421 | 3,988 / 3 / 0 | 0 of 2,145 | 0 | 3 | 18.6 (3,988 / 21,421) | 36.1 (3,988 / 11,033) | 43.8 (3,988 / 9,100) |
| STD | 21,421 | 3 / 0 / 0 | 0 of 2,145 | 0 | 0 | 0.0 (3 / 21,421) | 0.0 (3 / 11,033) | 0.0 (3 / 9,100) |
| BTC | 21,421 | 32 / 0 / 0 | 0 of 2,145 | 0 | 0 | 0.1 (32 / 21,421) | 0.3 (32 / 11,033) | 0.4 (32 / 9,100) |
| SegMap native | 21,421 | 993 / 55 / 0 | 0 of 2,145 | 0 | 55 | 4.6 (993 / 21,421) | 9.0 (991 / 11,033) | 10.5 (960 / 9,100) |
| SegMap, same data | 21,421 | 2,846 / 107 / 7 | 0 of 2,145 | 7 | 114 | 13.3 (2,846 / 21,421) | 25.8 (2,845 / 11,033) | 30.5 (2,776 / 9,100) |
| SegMap, 10 scans | 21,421 | 410 / 20 / 2 | 0 of 2,145 | 2 | 22 | 1.9 (410 / 21,421) | 3.7 (410 / 11,033) | 4.5 (406 / 9,100) |

**MulRan across sessions**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 8,140 | 2,886 / 3,422 / 0 | 0 of 815 | 0 | 3,422 | 35.5 (2,886 / 8,140) | 54.0 (2,886 / 5,341) | 42.6 (2,779 / 6,520) |
| Ours, accumulation | 8,140 | 2,861 / 3,488 / 0 | 0 of 815 | 0 | 3,488 | 35.1 (2,861 / 8,140) | 53.6 (2,861 / 5,341) | 41.6 (2,710 / 6,520) |
| BEVPlace++ | 8,140 | 2,823 / 2,586 / 47 | 0 of 815 | 47 | 2,633 | 34.7 (2,823 / 8,140) | 52.9 (2,823 / 5,341) | 43.3 (2,821 / 6,520) |
| EgoNN | 8,140 | 593 / 644 / 0 | 0 of 815 | 0 | 644 | 7.3 (593 / 8,140) | 11.1 (593 / 5,341) | 9.1 (593 / 6,520) |
| ImLPR | 8,140 | 1,458 / 1,995 / 60 | 0 of 815 | 60 | 2,055 | 17.9 (1,458 / 8,140) | 27.3 (1,457 / 5,341) | 22.4 (1,458 / 6,520) |
| UniLGL | 8,140 | 962 / 1,446 / 1 | 0 of 815 | 1 | 1,447 | 11.8 (962 / 8,140) | 18.0 (962 / 5,341) | 14.7 (961 / 6,520) |
| UniLGL, 10 scans | 8,140 | 1,238 / 1,655 / 3 | 0 of 815 | 3 | 1,658 | 15.2 (1,238 / 8,140) | 23.2 (1,238 / 5,341) | 19.0 (1,238 / 6,520) |
| Scan Context | 8,140 | 1,457 / 1,869 / 137 | 0 of 815 | 137 | 2,006 | 17.9 (1,457 / 8,140) | 27.3 (1,457 / 5,341) | 22.3 (1,457 / 6,520) |
| STD | 8,140 | 41 / 18 / 21 | 0 of 815 | 21 | 39 | 0.5 (41 / 8,140) | 0.8 (41 / 5,341) | 0.6 (40 / 6,520) |
| BTC | 8,140 | 202 / 162 / 12 | 0 of 815 | 12 | 174 | 2.5 (202 / 8,140) | 3.8 (202 / 5,341) | 3.1 (200 / 6,520) |
| SegMap native | 8,140 | 84 / 187 / 0 | 0 of 815 | 0 | 187 | 1.0 (84 / 8,140) | 1.6 (84 / 5,341) | 1.3 (84 / 6,520) |
| SegMap, same data | 8,140 | 19 / 95 / 0 | 0 of 815 | 0 | 95 | 0.2 (19 / 8,140) | 0.4 (19 / 5,341) | 0.3 (19 / 6,520) |
| SegMap, 10 scans | 8,140 | 49 / 175 / 2 | 0 of 815 | 2 | 177 | 0.6 (49 / 8,140) | 0.9 (49 / 5,341) | 0.8 (49 / 6,520) |

**NCLT**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 27,970 | 20,858 / 268 / 0 | 0 of 2,799 | 0 | 268 | 74.6 (20,858 / 27,970) | 77.9 (20,858 / 26,768) | 81.0 (19,565 / 24,168) |
| Ours, accumulation | 27,970 | 22,105 / 1,567 / 0 | 0 of 2,799 | 0 | 1,567 | 79.0 (22,105 / 27,970) | 82.5 (22,084 / 26,768) | 84.8 (20,488 / 24,168) |
| BEVPlace++ | 27,970 | 19,872 / 355 / 9 | 0 of 2,799 | 9 | 364 | 71.0 (19,872 / 27,970) | 74.2 (19,872 / 26,768) | 80.3 (19,405 / 24,168) |
| EgoNN | 27,970 | 5,202 / 79 / 2 | 0 of 2,799 | 2 | 81 | 18.6 (5,202 / 27,970) | 19.4 (5,202 / 26,768) | 21.5 (5,202 / 24,168) |
| ImLPR | 27,970 | 913 / 489 / 5 | 0 of 2,799 | 5 | 494 | 3.3 (913 / 27,970) | 3.4 (913 / 26,768) | 3.8 (913 / 24,168) |
| UniLGL | 27,970 | 7,692 / 990 / 22 | 4 of 2,799 | 26 | 1,016 | 27.5 (7,692 / 27,970) | 28.7 (7,692 / 26,768) | 31.4 (7,585 / 24,168) |
| UniLGL, 10 scans | 27,970 | 9,002 / 810 / 9 | 0 of 2,799 | 9 | 819 | 32.2 (9,002 / 27,970) | 33.6 (9,002 / 26,768) | 36.6 (8,840 / 24,168) |
| Scan Context | 27,970 | 0 / 0 / 0 | 0 of 2,799 | 0 | 0 | 0.0 (0 / 27,970) | 0.0 (0 / 26,768) | 0.0 (0 / 24,168) |
| STD | 27,970 | 64 / 2 / 0 | 0 of 2,799 | 0 | 2 | 0.2 (64 / 27,970) | 0.2 (64 / 26,768) | 0.3 (64 / 24,168) |
| BTC | 27,970 | 228 / 5 / 0 | 0 of 2,799 | 0 | 5 | 0.8 (228 / 27,970) | 0.9 (228 / 26,768) | 0.9 (226 / 24,168) |
| SegMap native | 27,970 | 0 / 0 / 0 | 0 of 2,799 | 0 | 0 | 0.0 (0 / 27,970) | 0.0 (0 / 26,768) | 0.0 (0 / 24,168) |
| SegMap, same data | 27,970 | 15 / 12 / 0 | 0 of 2,799 | 0 | 12 | 0.1 (15 / 27,970) | 0.1 (15 / 26,768) | 0.1 (15 / 24,168) |
| SegMap, 10 scans | 27,970 | 0 / 0 / 0 | 0 of 2,799 | 0 | 0 | 0.0 (0 / 27,970) | 0.0 (0 / 26,768) | 0.0 (0 / 24,168) |

**MulRan Sejong**

| Method | Queries | Found / near / wrong | Control answers | False | False with near | Recall all | Recall overlap | Recall revisit |
|---|---|---|---|---|---|---|---|---|
| Ours, single scan | 18,235 | 9,579 / 1,942 / 0 | 0 of 2,146 | 0 | 1,942 | 52.5 (9,579 / 18,235) | 60.7 (9,408 / 15,493) | 56.7 (9,577 / 16,899) |
| Ours, accumulation | 18,235 | 10,413 / 2,107 / 0 | 0 of 2,146 | 0 | 2,107 | 57.1 (10,413 / 18,235) | 66.1 (10,237 / 15,493) | 61.6 (10,406 / 16,899) |
| BEVPlace++ | 18,235 | 9,561 / 2,124 / 464 | 0 of 2,146 | 464 | 2,588 | 52.4 (9,561 / 18,235) | 60.9 (9,429 / 15,493) | 56.6 (9,561 / 16,899) |
| EgoNN | 18,235 | 2,014 / 655 / 4 | 0 of 2,146 | 4 | 659 | 11.0 (2,014 / 18,235) | 12.7 (1,969 / 15,493) | 11.9 (2,014 / 16,899) |
| ImLPR | 18,235 | 6,471 / 1,855 / 189 | 0 of 2,146 | 189 | 2,044 | 35.5 (6,471 / 18,235) | 41.2 (6,385 / 15,493) | 38.3 (6,471 / 16,899) |
| UniLGL | 18,235 | 1,500 / 946 / 99 | 0 of 2,146 | 99 | 1,045 | 8.2 (1,500 / 18,235) | 9.4 (1,455 / 15,493) | 8.9 (1,500 / 16,899) |
| UniLGL, 10 scans | 18,235 | 1,895 / 1,120 / 20 | 0 of 2,146 | 20 | 1,140 | 10.4 (1,895 / 18,235) | 11.9 (1,842 / 15,493) | 11.2 (1,894 / 16,899) |
| Scan Context | 18,235 | 7,085 / 1,538 / 157 | 0 of 2,146 | 157 | 1,695 | 38.9 (7,085 / 18,235) | 45.0 (6,978 / 15,493) | 41.9 (7,085 / 16,899) |
| STD, map in 5 shards (corrected 2026-12-25, docs/proof/numbers.md D3; was: "not run") | 18,235 | 967 / 468 / 292 | 0 of 2,146 | 292 | 760 | 5.3 (967 / 18,235) | not computed | 5.7 (967 / 16,899) |
| BTC | 18,235 | 1,929 / 821 / 31 | 0 of 2,146 | 31 | 852 | 10.6 (1,929 / 18,235) | 12.2 (1,893 / 15,493) | 11.4 (1,929 / 16,899) |
| SegMap native | 18,235 | 54 / 86 / 17 | 0 of 2,146 | 17 | 103 | 0.3 (54 / 18,235) | 0.3 (53 / 15,493) | 0.3 (54 / 16,899) |
| SegMap, same data | 18,235 | 33 / 29 / 10 | 0 of 2,146 | 10 | 39 | 0.2 (33 / 18,235) | 0.2 (32 / 15,493) | 0.2 (33 / 16,899) |
| SegMap, 10 scans | 18,235 | 14 / 16 / 5 | 1 of 2,146 | 6 | 22 | 0.1 (14 / 18,235) | 0.1 (14 / 15,493) | 0.1 (14 / 16,899) |

### 3. Upper 95% bound of the false-answer rates (exact, one-sided, Clopper-Pearson)

Per cell: false answers k; bound of k / (queries + control queries) in per mille; bound of k / answers (1 - precision) in %. Left: false = wrong + control; right: near also false.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, single scan | 0: 0.21‰, 0.12% · 0: 0.2‰, 0.1% | 0: 0.16‰, 0.10% · 0: 0.2‰, 0.1% | 1: 0.20‰, 0.05% · 28: 1.6‰, 0.4% | 0: 0.33‰, 0.05% · 3,422: 390.7‰, 55.3% | 0: 0.10‰, 0.01% · 268: 9.6‰, 1.4% | 0: 0.15‰, 0.03% · 1,942: 98.7‰, 17.4% |
| Ours, accumulation | 0: 0.21‰, 0.11% · 14: 1.5‰, 0.8% | 1: 0.25‰, 0.14% · 16: 1.3‰, 0.7% | 0: 0.13‰, 0.03% · 121: 6.0‰, 1.4% | 0: 0.33‰, 0.05% · 3,488: 398.1‰, 56.0% | 0: 0.10‰, 0.01% · 1,567: 53.0‰, 6.9% | 0: 0.15‰, 0.02% · 2,107: 107.0‰, 17.4% |
| BEVPlace++ | 0: 0.21‰, 0.14% · 13: 1.4‰, 1.0% | 2: 0.33‰, 0.28% · 18: 1.4‰, 1.2% | 0: 0.13‰, 0.04% · 4: 0.4‰, 0.1% | 47: 6.69‰, 1.10% · 2,633: 302.0‰, 49.4% | 9: 0.51‰, 0.08% · 364: 12.9‰, 2.0% | 464: 24.56‰, 4.12% · 2,588: 130.9‰, 21.9% |
| EgoNN | 18: 1.87‰, 1.43% · 32: 3.0‰, 2.3% | 20: 1.54‰, 1.62% · 35: 2.5‰, 2.6% | 0: 0.13‰, 0.04% · 0: 0.1‰, 0.0% | 0: 0.33‰, 0.24% · 644: 76.6‰, 54.4% | 2: 0.20‰, 0.12% · 81: 3.2‰, 1.8% | 4: 0.45‰, 0.34% · 659: 34.4‰, 26.1% |
| ImLPR | 55: 4.82‰, 4.39% · 194: 15.3‰, 13.9% | 56: 3.71‰, 4.29% · 202: 12.0‰, 13.9% | 0: 0.13‰, 0.06% · 23: 1.4‰, 0.7% | 60: 8.30‰, 2.11% · 2,055: 236.9‰, 59.9% | 5: 0.34‰, 0.75% · 494: 17.3‰, 37.3% | 189: 10.46‰, 2.50% · 2,044: 103.8‰, 24.8% |
| UniLGL | 1: 0.33‰, 0.38% · 58: 5.1‰, 5.8% | 0: 0.16‰, 0.28% · 36: 2.5‰, 4.5% | 0: 0.13‰, 0.09% · 3: 0.3‰, 0.2% | 1: 0.53‰, 0.20% · 1,447: 168.1‰, 61.7% | 26: 1.17‰, 0.41% · 1,016: 34.7‰, 12.2% | 99: 5.74‰, 4.58% · 1,045: 53.9‰, 42.7% |
| UniLGL, 10 scans | 2: 0.44‰, 0.39% · 94: 7.8‰, 6.9% | 7: 0.70‰, 0.86% · 76: 4.9‰, 6.0% | 0: 0.13‰, 0.06% · 23: 1.4‰, 0.6% | 3: 0.87‰, 0.27% · 1,658: 192.0‰, 58.8% | 9: 0.51‰, 0.16% · 819: 28.2‰, 8.8% | 20: 1.43‰, 0.96% · 1,140: 58.7‰, 39.0% |
| Scan Context | 0: 0.21‰, 0.22% · 33: 3.1‰, 3.2% | 13: 1.10‰, 1.45% · 46: 3.1‰, 4.1% | 0: 0.13‰, 0.08% · 3: 0.3‰, 0.2% | 137: 17.61‰, 4.55% · 2,006: 231.4‰, 59.3% | 0: 0.10‰, -% · 0: 0.1‰, -% | 157: 8.79‰, 2.04% · 1,695: 86.4‰, 20.0% |
| STD | 48: 4.28‰, 4.26% · 90: 7.5‰, 7.5% | 21: 8.81‰, 21.32% · 25: 10.2‰, 24.5% | 0: 0.13‰, 63.16% · 0: 0.1‰, 63.2% | 21: 3.38‰, 35.56% · 39: 5.7‰, 58.5% | 0: 0.10‰, 4.44% · 2: 0.2‰, 9.2% | 292: 15.77‰, 18.46% · 760: 39.5‰, 46.0%; map in 5 shards (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | 15: 1.62‰, 2.23% · 17: 1.8‰, 2.5% | 12: 5.67‰, 17.23% · 14: 6.4‰, 19.3% | 0: 0.13‰, 8.94% · 0: 0.1‰, 8.9% | 12: 2.17‰, 5.12% · 174: 22.0‰, 50.6% | 0: 0.10‰, 1.28% · 5: 0.3‰, 4.5% | 31: 2.05‰, 1.50% · 852: 44.2‰, 32.1% |
| SegMap native | 16: 1.70‰, 2.63% · 17: 1.8‰, 2.8% | 0: 0.16‰, 1.60% · 0: 0.2‰, 1.6% | 0: 0.13‰, 0.29% · 55: 2.9‰, 6.5% | 0: 0.33‰, 1.10% · 187: 23.5‰, 73.6% | 0: 0.10‰, -% · 0: 0.1‰, -% | 17: 1.25‰, 15.80% · 103: 6.0‰, 71.9% |
| SegMap, same data | 54: 4.74‰, 5.28% · 68: 5.8‰, 6.5% | 10: 0.90‰, 3.16% · 11: 1.0‰, 3.4% | 7: 0.56‰, 0.44% · 114: 5.6‰, 4.5% | 0: 0.33‰, 2.59% · 95: 12.6‰, 88.8% | 0: 0.10‰, 10.50% · 12: 0.6‰, 61.8% | 10: 0.83‰, 22.42% · 39: 2.5‰, 64.2% |
| SegMap, 10 scans | 0: 0.21‰, 0.77% · 8: 1.0‰, 3.7% | 2: 0.33‰, 6.16% · 2: 0.3‰, 6.2% | 2: 0.27‰, 1.45% · 22: 1.3‰, 7.2% | 2: 0.70‰, 2.76% · 177: 22.4‰, 82.8% | 0: 0.10‰, -% · 0: 0.1‰, -% | 6: 0.58‰, 30.27% · 22: 1.5‰, 74.7% |

### 4a. Recall (all queries) at 100 / 99.9 / 99% precision

Precision = found / (found + false) over the answers above the swept threshold; false = wrong + control answers; near answers count as neither.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, single scan | 34.7 / 35.2 / 35.7 | 17.7 / 17.8 / 18.0 | 45.9 / 47.2 / 47.8 | 38.3 / 40.4 / 43.4 | 76.8 / 82.4 / 84.9 | 78.5 / 80.5 / 82.0 |
| Ours, accumulation | 38.7 / 39.0 / 39.6 | 18.3 / 19.5 / 20.7 | 48.1 / 48.7 / 49.2 | 39.9 / 41.0 / 42.7 | 82.7 / 85.3 / 86.2 | 75.1 / 78.0 / 81.9 |
| BEVPlace++ | 29.7 / 30.2 / 31.1 | 12.0 / 13.1 / 13.5 | 33.6 / 34.6 / 36.1 | 16.8 / 26.9 / 33.5 | 61.5 / 76.1 / 80.6 | 11.9 / 14.4 / 26.1 |
| EgoNN | 20.3 / 21.2 / 25.7 | 4.2 / 6.2 / 10.1 | 34.2 / 35.2 / 38.8 | 8.1 / 8.1 / 21.4 | 9.2 / 22.9 / 65.6 | 2.3 / 6.0 / 82.5 |
| ImLPR | 18.9 / 18.9 / 19.0 | 8.2 / 8.2 / 8.2 | 29.6 / 29.7 / 30.1 | 4.2 / 4.2 / 10.5 | 0.8 / 0.8 / 10.1 | 0.1 / 0.1 / 0.1 |
| UniLGL | 15.8 / 17.4 / 19.8 | 6.9 / 7.0 / 8.7 | 22.7 / 24.4 / 27.3 | 11.2 / 12.3 / 13.9 | 13.4 / 19.8 / 37.6 | 1.3 / 1.3 / 2.8 |
| UniLGL, 10 scans | 18.7 / 20.4 / 23.7 | 6.8 / 7.1 / 9.9 | 26.5 / 28.1 / 30.4 | 14.7 / 15.1 / 20.0 | 23.4 / 32.6 / 46.2 | 6.2 / 6.4 / 10.2 |
| Scan Context | 19.4 / 19.8 / 21.1 | 7.1 / 7.2 / 8.1 | 24.6 / 25.9 / 29.5 | 11.4 / 13.0 / 15.1 | 0.0 / 0.0 / 0.0 | 0.3 / 0.3 / 0.3 |
| STD | 9.9 / 9.9 / 15.3 | 4.6 / 4.6 / 4.6 | 1.4 / 1.4 / 5.8 | 0.0 / 0.0 / 0.0 | 0.6 / 0.6 / 0.6 | 0.0 / not computed / not computed; map in 5 shards (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | 13.1 / 13.1 / 14.2 | 3.6 / 3.6 / 3.6 | 3.3 / 24.2 / 31.1 | 0.4 / 0.4 / 0.4 | 1.8 / 1.8 / 3.3 | 0.1 / 0.1 / 48.5 |
| SegMap native | 4.8 / 4.8 / 7.1 | 1.5 / 1.5 / 1.5 | 4.6 / 4.6 / 4.6 | 1.0 / 1.0 / 1.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| SegMap, same data | 2.8 / 2.8 / 7.8 | 1.1 / 1.1 / 1.5 | 5.9 / 5.9 / 13.3 | 0.9 / 0.9 / 2.7 | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 |
| SegMap, 10 scans | 5.4 / 5.4 / 5.4 | 0.3 / 0.3 / 0.3 | 0.8 / 0.8 / 1.9 | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

### 4b. Recall (all queries) at 100 / 99.9 / 99% precision, near counted as false

Precision = found / (found + false) over the answers above the swept threshold; false = wrong + control answers + near.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, single scan | 34.7 / 35.2 / 35.7 | 17.7 / 17.8 / 18.0 | 23.6 / 31.9 / 47.8 | 0.0 / 0.0 / 0.0 | 0.7 / 0.7 / 59.9 | 0.2 / 0.2 / 0.2 |
| Ours, accumulation | 23.3 / 25.2 / 39.5 | 6.6 / 16.5 / 20.3 | 19.2 / 23.8 / 46.2 | 0.0 / 0.0 / 0.0 | 0.6 / 0.6 / 4.2 | 0.4 / 0.4 / 0.4 |
| BEVPlace++ | 22.1 / 23.1 / 30.7 | 9.7 / 10.2 / 13.2 | 31.3 / 32.8 / 35.7 | 0.0 / 0.0 / 0.0 | 1.8 / 1.8 / 44.9 | 0.0 / 0.0 / 0.0 |
| EgoNN | 0.1 / 0.1 / 22.3 | 0.0 / 0.0 / 0.0 | 33.2 / 35.0 / 38.1 | 0.0 / 0.0 / 0.0 | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 |
| ImLPR | 0.8 / 0.8 / 0.8 | 0.3 / 0.3 / 0.3 | 9.8 / 13.1 / 26.3 | 0.0 / 0.0 / 0.0 | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 |
| UniLGL | 1.2 / 1.2 / 4.2 | 0.5 / 0.5 / 1.8 | 11.3 / 15.5 / 25.0 | 0.0 / 0.0 / 0.0 | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 |
| UniLGL, 10 scans | 7.7 / 7.7 / 11.5 | 3.3 / 3.3 / 4.9 | 10.5 / 15.1 / 28.4 | 0.0 / 0.0 / 0.0 | 0.1 / 0.1 / 0.6 | 0.0 / 0.0 / 0.0 |
| Scan Context | 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 | 17.4 / 21.4 / 28.6 | 0.2 / 0.2 / 0.2 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| STD | 2.1 / 2.1 / 4.7 | 0.1 / 0.1 / 0.1 | 1.4 / 1.4 / 3.7 | 0.0 / 0.0 / 0.0 | 0.1 / 0.1 / 0.1 | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | 13.1 / 13.1 / 13.9 | 3.6 / 3.6 / 3.6 | 3.3 / 24.2 / 31.1 | 0.2 / 0.2 / 0.2 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| SegMap native | 4.8 / 4.8 / 7.1 | 1.1 / 1.1 / 1.5 | 0.3 / 0.3 / 0.3 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| SegMap, same data | 2.8 / 2.8 / 7.8 | 1.1 / 1.1 / 1.5 | 0.8 / 0.8 / 3.8 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| SegMap, 10 scans | 1.0 / 1.0 / 1.8 | 0.3 / 0.3 / 0.3 | 0.3 / 0.3 / 0.3 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

### 5. Pose error of the found answers

Per cell: translation median / 90% value (m); rotation median / 90% value (deg, full 3-D angle).

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, single scan | 0.05 / 0.15; 0.20 / 0.73 | 0.05 / 0.13; 0.21 / 0.64 | 0.12 / 1.14; 0.43 / 1.90 | 0.67 / 1.55; 0.83 / 1.59 | 0.13 / 0.26; 1.51 / 2.75 | 0.17 / 0.49; 0.78 / 1.31 |
| Ours, accumulation | 0.08 / 0.38; 0.31 / 0.82 | 0.08 / 0.28; 0.30 / 0.77 | 0.46 / 1.03; 1.03 / 1.92 | 0.92 / 1.62; 1.04 / 1.74 | 0.26 / 0.65; 2.02 / 3.63 | 0.44 / 0.69; 1.08 / 1.59 |
| BEVPlace++ | 0.10 / 0.28; 0.59 / 2.16 | 0.10 / 0.27; 0.60 / 2.15 | 0.12 / 0.29; 0.26 / 0.75 | 0.70 / 1.53; 0.99 / 2.10 | 0.23 / 0.54; 1.69 / 3.10 | 0.26 / 0.83; 0.51 / 1.03 |
| EgoNN | 0.11 / 0.29; 0.54 / 1.90 | 0.11 / 0.29; 0.50 / 1.52 | 0.12 / 0.25; 0.30 / 0.69 | 0.82 / 1.50; 0.57 / 1.67 | 0.17 / 0.33; 1.63 / 3.04 | 0.19 / 0.52; 0.46 / 1.26 |
| ImLPR | 0.34 / 1.04; 0.73 / 2.21 | 0.34 / 0.96; 0.76 / 2.32 | 0.41 / 0.82; 0.47 / 1.37 | 0.96 / 1.76; 0.99 / 2.64 | 0.68 / 1.49; 2.42 / 4.24 | 0.48 / 1.18; 0.54 / 1.08 |
| UniLGL | 0.20 / 0.80; 0.36 / 1.06 | 0.19 / 0.73; 0.34 / 1.01 | 0.15 / 0.34; 0.26 / 0.58 | 0.99 / 1.63; 0.92 / 2.03 | 0.39 / 1.07; 1.91 / 3.57 | 0.35 / 1.41; 0.66 / 2.50 |
| UniLGL, 10 scans | 0.19 / 0.75; 0.34 / 1.05 | 0.18 / 0.71; 0.34 / 0.99 | 0.18 / 0.37; 0.28 / 0.64 | 1.04 / 1.74; 0.91 / 1.88 | 0.44 / 1.17; 1.70 / 3.29 | 0.32 / 1.29; 0.64 / 1.86 |
| Scan Context | 0.32 / 0.66; 0.72 / 1.65 | 0.31 / 0.64; 0.73 / 1.69 | 0.36 / 0.70; 0.40 / 0.98 | 0.90 / 1.65; 0.94 / 2.35 | no found answer | 0.43 / 0.97; 0.52 / 1.01 |
| STD | 0.20 / 0.39; 0.98 / 1.90 | 0.29 / 0.70; 1.04 / 1.84 | 0.16 / 0.22; 0.34 / 0.67 | 0.61 / 1.62; 0.76 / 2.84 | 0.29 / 0.52; 2.07 / 3.51 | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | 0.12 / 0.27; 0.56 / 1.48 | 0.25 / 0.73; 0.72 / 1.97 | 0.15 / 0.47; 0.35 / 0.70 | 0.57 / 1.21; 0.52 / 2.37 | 0.19 / 0.43; 1.99 / 3.43 | 0.20 / 0.56; 0.61 / 1.19 |
| SegMap native | 0.28 / 0.58; 0.82 / 1.91 | 0.23 / 0.49; 0.66 / 1.22 | 0.53 / 1.18; 1.77 / 3.52 | 1.34 / 1.79; 2.42 / 4.23 | no found answer | 0.65 / 1.24; 2.52 / 4.16 |
| SegMap, same data | 0.26 / 0.61; 0.88 / 2.05 | 0.24 / 0.48; 0.75 / 1.54 | 0.44 / 1.01; 1.69 / 3.09 | 1.45 / 1.80; 1.77 / 2.52 | 0.39 / 0.77; 3.09 / 4.11 | 0.50 / 0.98; 1.58 / 3.31 |
| SegMap, 10 scans | 0.29 / 0.75; 1.00 / 2.45 | 0.22 / 0.59; 0.73 / 1.86 | 0.48 / 1.01; 1.37 / 2.90 | 1.23 / 1.59; 2.10 / 3.88 | no found answer | 0.94 / 1.54; 2.06 / 4.14 |

### 6. Count alone and lead alone as the decision (ours)

Per cell: found / near / wrong, c = control answers. Both = the frozen rule (S >= 3 and G >= 3); count alone = S >= 3; lead alone = G >= 3 (same map statistics, same minimum of views).

| Row | Decision | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|---|
| Ours, single scan | both | 2,466 / 0 / 0, c 0 | 2,958 / 0 / 0, c 0 | 9,890 / 27 / 1, c 0 | 2,886 / 3,422 / 0, c 0 | 20,858 / 268 / 0, c 0 | 9,579 / 1,942 / 0, c 0 |
| Ours, single scan | count alone | 2,466 / 0 / 0, c 0 | 2,970 / 0 / 6, c 0 | 9,908 / 27 / 1, c 0 | 2,949 / 3,427 / 0, c 0 | 21,238 / 287 / 3, c 0 | 9,582 / 1,942 / 0, c 0 |
| Ours, single scan | lead alone | 2,531 / 0 / 1, c 0 | 3,053 / 0 / 4, c 0 | 10,085 / 29 / 3, c 0 | 3,030 / 3,576 / 0, c 0 | 21,572 / 288 / 0, c 0 | 13,211 / 2,337 / 0, c 0 |
| Ours, accumulation | both | 2,709 / 14 / 0, c 0 | 3,282 / 15 / 1, c 0 | 10,057 / 121 / 0, c 0 | 2,861 / 3,488 / 0, c 0 | 22,105 / 1,567 / 0, c 0 | 10,413 / 2,107 / 0, c 0 |
| Ours, accumulation | count alone | 2,709 / 14 / 5, c 0 | 3,298 / 15 / 13, c 0 | 10,077 / 121 / 0, c 0 | 2,911 / 3,490 / 0, c 0 | 22,363 / 1,589 / 1, c 0 | 10,418 / 2,107 / 0, c 0 |
| Ours, accumulation | lead alone | 2,807 / 15 / 0, c 0 | 3,505 / 16 / 2, c 1 | 10,295 / 142 / 0, c 0 | 3,118 / 3,737 / 0, c 0 | 22,741 / 1,767 / 0, c 0 | 13,747 / 2,555 / 2, c 0 |

### 7a1. Verdict, Ours, single scan against each baseline

Per cell: found for the counts all / overlap / revisit, then false answers (strict) for the same counts; + ours ahead, = on par, - ours behind.

| Baseline | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| BEVPlace++ | F ++= X === | F ++- X ++= | F +++ X -== | F === X +++ | F ++= X +++ | F === X +++ |
| EgoNN | F +++ X ++= | F +++ X ++= | F +++ X -== | F +++ X === | F +++ X +++ | F +++ X +++ |
| ImLPR | F +++ X ++= | F +++ X ++= | F +++ X -== | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| UniLGL | F +++ X +== | F +++ X === | F +++ X -== | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| UniLGL, 10 scans | F +++ X ++= | F +++ X ++= | F +++ X -== | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| Scan Context | F +++ X === | F +++ X +== | F +++ X -== | F +++ X +++ | F +++ X === | F +++ X +++ |
| STD | F +++ X +++ | F +++ X +++ | F +++ X -== | F +++ X +++ | F +++ X === | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | F +++ X +++ | F +++ X +++ | F +++ X -== | F +++ X +++ | F +++ X === | F +++ X +++ |
| SegMap native | F +++ X +++ | F +++ X === | F +++ X -== | F +++ X === | F +++ X === | F +++ X +++ |
| SegMap, same data | F +++ X +++ | F +++ X +++ | F +++ X +++ | F +++ X === | F +++ X === | F +++ X +== |
| SegMap, 10 scans | F +++ X === | F +++ X +++ | F +++ X +== | F +++ X +++ | F +++ X === | F +++ X +++ |

### 7a2. Verdict, Ours, accumulation against each baseline

Per cell: found for the counts all / overlap / revisit, then false answers (strict) for the same counts; + ours ahead, = on par, - ours behind.

| Baseline | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| BEVPlace++ | F ++= X === | F ++- X ++= | F +++ X === | F === X +++ | F +++ X +++ | F +++ X +++ |
| EgoNN | F +++ X ++= | F +++ X ++= | F +++ X === | F +++ X === | F +++ X +++ | F +++ X +++ |
| ImLPR | F +++ X ++= | F +++ X ++= | F +++ X === | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| UniLGL | F +++ X +== | F +++ X -== | F +++ X === | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| UniLGL, 10 scans | F +++ X ++= | F +++ X ++= | F +++ X === | F +++ X +++ | F +++ X +++ | F +++ X +++ |
| Scan Context | F +++ X === | F +++ X +== | F +++ X === | F +++ X +++ | F +++ X === | F +++ X +++ |
| STD | F +++ X +++ | F +++ X +++ | F +++ X === | F +++ X +++ | F +++ X === | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | F +++ X +++ | F +++ X +++ | F +++ X === | F +++ X +++ | F +++ X === | F +++ X +++ |
| SegMap native | F +++ X +++ | F +++ X -== | F +++ X === | F +++ X === | F +++ X === | F +++ X +++ |
| SegMap, same data | F +++ X +++ | F +++ X +++ | F +++ X +++ | F +++ X === | F +++ X === | F +++ X +== |
| SegMap, 10 scans | F +++ X === | F +++ X +++ | F +++ X +== | F +++ X +++ | F +++ X === | F +++ X +++ |

### 7b1. Verdict, Ours, single scan against each baseline (near counted as false)

Per cell: found for the counts all / overlap / revisit, then false answers (strict) for the same counts; + ours ahead, = on par, - ours behind.

| Baseline | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| BEVPlace++ | F ++= X +++ | F ++- X +++ | F +++ X --- | F === X --- | F ++= X +++ | F === X +++ |
| EgoNN | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |
| ImLPR | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X +++ | F +++ X +++ |
| UniLGL | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X +++ | F +++ X -+- |
| UniLGL, 10 scans | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X +++ | F +++ X -+- |
| Scan Context | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -+- |
| STD | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -+- |
| SegMap native | F +++ X +++ | F +++ X === | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X -+- |
| SegMap, same data | F +++ X +++ | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- |
| SegMap, 10 scans | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |

### 7b2. Verdict, Ours, accumulation against each baseline (near counted as false)

Per cell: found for the counts all / overlap / revisit, then false answers (strict) for the same counts; + ours ahead, = on par, - ours behind.

| Baseline | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| BEVPlace++ | F ++= X --- | F ++- X +-+ | F +++ X --- | F === X --- | F +++ X --- | F +++ X +++ |
| EgoNN | F +++ X ++= | F +++ X +-= | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |
| ImLPR | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -++ |
| UniLGL | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -+- |
| UniLGL, 10 scans | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -+- |
| Scan Context | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X -+- |
| STD | F +++ X +++ | F +++ X +++ | F +++ X --- | F +++ X --- | F +++ X --- | not computed (row in 1-2, map in 5 shards) (corrected 2026-12-25, proof/numbers.md D3; was: not run) |
| BTC | F +++ X ++- | F +++ X ++= | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |
| SegMap native | F +++ X ++= | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |
| SegMap, same data | F +++ X +++ | F +++ X --- | F +++ X --+ | F +++ X --- | F +++ X --- | F +++ X --- |
| SegMap, 10 scans | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- | F +++ X --- |

### Readings of sections 3-6

- **False-answer rate (3).** Ours, single scan: upper 95% bound 0.10-0.33 per mille of all queries on every set (0 or
  1 false answer); accumulation the same range. BEVPlace++ reaches 6.7 per mille on MulRan across sessions and 24.6
  on Sejong, ImLPR up to 10.5, Scan Context 17.6 on MulRan across sessions. With near as false the bound of ours is
  high where its near answers are (MulRan across sessions 391 per mille, Sejong 99); section 12 and
  docs/mulran_truth_check.md.
- **Pose error (5).** Single scan, median translation: ours smaller than or equal to BEVPlace++ on every set (KITTI
  0.05 against 0.10 m, NCLT 0.13 against 0.23 m, Sejong 0.17 against 0.26 m, MulRan loop closure 0.12 both). Behind:
  **MulRan loop closure 90% value 1.14 m against 0.22-0.47 m for BEVPlace++, EgoNN, UniLGL, STD, BTC; rotation
  median on MulRan loop closure 0.43 deg against 0.26-0.40 deg (BEVPlace++, EgoNN, UniLGL both rows, Scan Context,
  STD, BTC) and on Sejong 0.78 deg against 0.46-0.66 deg (BEVPlace++, EgoNN, ImLPR, UniLGL, Scan Context, BTC)**. The accumulation has larger errors than the
  single scan on every set (median 0.08-0.92 m). On MulRan across sessions every method has a median of 0.6-1.5 m: the
  truth offset of docs/mulran_truth_check.md.
- **Count alone and lead alone (6).** Neither alone keeps zero false answers: count alone adds 6 wrong places on KITTI
  loop closure and 3 on NCLT (single scan), 5 / 13 on KITTI (accumulation); lead alone adds 1-4 wrong places on both KITTI
  sets and MulRan loop closure (single scan) and 1 control answer on KITTI loop closure and 2 wrong places on Sejong
  (accumulation). Lead alone finds more (Sejong 13,211 against 9,579 with the single scan, 0 false there): on Sejong
  the count statistic is the one that refuses.

## 8. Forests (docs/map_null.md 13.1, docs/baseline_forest_retrain.md 5, 6, 8a)

Found / near / wrong over all queries; R100 = recall at 100% precision by a full sweep, all queries.

| Method | Wild-Places Venman, 11 pairs (5,583 queries) | R100 % | DigiForests, 5 sessions (1,441 queries) | R100 % |
|---|---|---|---|---|
| **Ours, final design** | 5,567 / 16 / 0 | 99.7 | 784 / 9 / 0 | 74.0 |
| TreeLoc++ first answer | 5,290 / 35 / **258** | 92.7 | not run | |
| BEVPlace++, public KITTI weights | 41 / 0 / 0 | 14.4 | 227 / 26 / 0 | 27.6 |
| BEVPlace++, retrained on other forest places (3-D check) | 311 / 17 / 0 | 60.1 | 315 / 28 / 0 | 55.0 |
| BEVPlace++, retrained, checked on x, y, yaw only | 1,218 / 0 / 0 | 93.5 | 343 / 0 / 0 | 61.7 |
| BEVPlace++, trained on the map session | 100 / 0 / 0 | 56.2 | 248 / 26 / 0 | 45.7 |
| Scan Context | 80 / 19 / 25 | 0.3 | 2 / 0 / 0 | 1.0 |

Verdict: ours ahead of every forest row in found answers (by more than 2% of the queries), in false answers (0
against TreeLoc++ 258 and Scan Context 25; equal 0 against BEVPlace++) and in R100, also against the retrained
BEVPlace++ checked on x, y and yaw only (93.5% against 99.7% on Venman, 61.7% against 74.0% on DigiForests).

## 9. Joint maps to 1,000 km (docs/scale_lookup.md 13.2-13.3, docs/baseline_scale.md 4.4-4.5)

1,000 queries per set (kitti00: KITTI 00 frames 3200-4540; dcc02: DCC02 against DCC01; nclt0204: 2012-02-04 against
2012-01-15), the own map plus distractor parts to about 1,000 km (real unique roads, Argoverse 2, mirrored copies).
Found / near / wrong; no method gave an answer in a distractor part or an out-of-map answer at any step.

| Method | kitti00: own -> 1,000 km | dcc02: own -> 1,000 km | nclt0204: own -> 1,000 km |
|---|---|---|---|
| **Ours, final design, map rule** | 560 / 0 / 0 -> 529 / 0 / 0 | 208 / 668 / 0 -> 188 / 556 / 0 | 874 / 1 / 0 -> **721** / 2 / 0 |
| BEVPlace++ | 510 / 0 / 0 -> 510 / 0 / 0 | 202 / 492 / 0 -> 202 / 492 / 0 | 824 / 5 / 0 -> **823** / 5 / 0 |
| Scan Context | 361 / 0 / 0 -> 361 / 0 / 0 | 140 / 437 / 0 -> 130 / 434 / 0 | 0 -> 0 (threshold 1.0) |
| EgoNN (to 316 km only) | 501 / 0 / 0 -> 501 / 0 / 0 | 57 / 149 / 0 -> 57 / 149 / 0 | 358 / 5 / 0 -> 358 / 5 / 0 |

Verdict at 1,000 km (2% of 1,000 queries = 20): kitti00 ours on par with BEVPlace++ (529 against 510), ahead of Scan
Context; dcc02 on par with BEVPlace++ (188 against 202), ahead of Scan Context; **nclt0204 behind BEVPlace++ (721
against 823)**, ahead of Scan Context and EgoNN. Ours loses 6% (kitti00), 10% (dcc02) and 18% (nclt0204) of its found
answers from the own map to 1,000 km; BEVPlace++ stays flat. False answers: 0 for all.

## 10. Run time (median ms per query, full chain from the scan in memory to the answer)

Sources: docs/map_null.md 13.1 and 15.1 (ours, BEVPlace++, EgoNN, Scan Context, STD, BTC; exclusive GPU lock, about
400 test queries per set), docs/baseline_scale.md 5 (Sejong), docs/baseline_imlpr.md 7, docs/baseline_unilgl.md 9 and
13.5, docs/baseline_segmap.md 12.3 (development sets: KITTI 13 / NCLT / MulRan Riverside03).

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| **Ours, single scan** | 5.1 | 5.0 | 4.5 | 6.0 | 37.2 (31 of it the landmark extraction) | 6.4 |
| **Ours, accumulation** | 23.9 | 14.1 | 25.3 | 28.0 | 34.6 | 29.4 |
| BEVPlace++ | 17.6 | 17.1 | 12.9 | 13.0 | 13.4 | 13.5 |
| EgoNN | 22.2 | 22.2 | 18.3 | 17.9 | 24.6 | 50.9 |
| Scan Context | 6.2 | 6.1 | 3.8 | 3.9 | 4.1 | 4.8 |
| STD | 28.9 | 23.8 | 82.0 | 173.2 | 89.2 | not run |
| BTC | 21.1 | 16.1 | 43.8 | 125.4 | 33.8 | 211 |
| ImLPR (development sets) | 136.2 | | 50.2 | | 60.3 | |
| UniLGL (development sets) | 27.5 | | 24.3 | | 23.0 | |
| UniLGL, 10 scans (development sets) | 91.8 | | 77.4 | | 76.5 | |
| SegMap native / same data / 10 scans (processor, development sets) | 183 / 162 / 168 | | 263 / 142 / 195 | | 315 / 127 / 196 | |

Verdict, single scan: ours faster than every baseline on KITTI (both sets); **Scan Context faster on MulRan loop
closure (3.8 against 4.5), MulRan across sessions (3.9 against 6.0), NCLT (4.1 against 37.2) and Sejong (4.8 against
6.4)**; **on NCLT also BEVPlace++ (13.4), UniLGL (23.0, development set), EgoNN (24.6) and BTC (33.8) are faster**
(our NCLT front-end takes 31 ms). Accumulation: **slower than BEVPlace++ on every set except KITTI loop closure**,
slower than Scan Context everywhere, faster than the multi-scan baselines (UniLGL 10 scans, SegMap). On the Jetson Orin
NX ours is slower than BEVPlace++ in every row (single scan 115-188 against 98-108 ms; docs/jetson_chain.md).

## 11. Map memory

| Method | Stored per km of map path | At 1,000 km (dcc02 plan, docs/baseline_scale.md 4.6) |
|---|---|---|
| **Ours** | landmark map 1.6-2.7 MB (what the robot needs; docs/map_null.md 13.1); engine cache and index layout built at load | 1.24 GB stored; GPU table 4.6-5.0 GB |
| BEVPlace++ | 96-103 MB in full (global 33 KB + local features about 260-300 KB per entry) | 12.8 GB global descriptors, 102 GB local features; GPU table 6.4 GB |
| EgoNN | global 0.4 MB + local 26 MB | 0.40 + 26.2 GB (not built) |
| Scan Context | about 1.9 MB | 1.87 GB (3.81 GB in memory) |
| ImLPR | 23-47 MB | - |
| UniLGL | 197-457 MB (authors' form; global descriptors alone 1.1-1.8 MB); 10 scans 1,075-1,427 MB | - |
| SegMap | **0.28-0.51 MB** | - |

Verdict: ours needs less than BEVPlace++, EgoNN (with the local features it needs for a pose), ImLPR, UniLGL and
Scan Context; **SegMap stores less than ours (0.3-0.5 against 1.2-2.7 MB per km)**.

## 12. Verdict list: every cell where a baseline is ahead of ours

Rule: found ahead / on par / behind with on par = the difference within 2% of the counted queries; false answers
strict (fewer / equal / more). With the 2% rule also for false answers, every false-answer cell below would read
"on par" (1 against 0 is within 2% of every set); the strict form is used.

**Near not counted as false (sections 7a):**

| Ours | Baseline | Set, count | Ours | Baseline |
|---|---|---|---|---|
| single scan | BEVPlace++ | KITTI loop closure, revisit: found | 2,056 of 2,181 | **2,119** |
| accumulation | BEVPlace++ | KITTI loop closure, revisit: found | 2,035 of 2,181 | **2,119** |
| single scan | BEVPlace++, EgoNN, ImLPR, UniLGL, UniLGL 10 scans, Scan Context, STD, BTC, SegMap native | MulRan loop closure, all queries: false answers | 1 (DCC03 frame 2,795, 197 m) | **0** |
| accumulation | UniLGL, SegMap native | KITTI loop closure, all queries: false answers | 1 (KITTI 08 frame 913, 68 m) | **0** |

Found answers on par (within 2%), not ahead: single scan against BEVPlace++ on KITTI global localisation revisit
(1,963 against 1,983 of 2,040), MulRan across sessions all three counts (2,886 against 2,823; overlap 2,886 against
2,823 of 5,341; revisit 2,779 against 2,821 of 6,520), NCLT revisit (19,565 against 19,405 of 24,168), Sejong all
three counts (9,579 against 9,561; 9,408 against 9,429; 9,577 against 9,561). Accumulation against BEVPlace++: KITTI
global localisation revisit (1,944 against 1,983) and MulRan across sessions all three counts (2,861 against 2,823;
2,861 against 2,823; 2,710 against 2,821). Every other found cell: ours ahead.

Recall at a fixed precision (section 4a): ours is ahead of every baseline at 100% and 99.9%; at 99% precision EgoNN
(trained on Sejong) reaches 82.5% on Sejong against 82.0% (single scan) and 81.9% (accumulation).

**Near counted as false (sections 7b, 4b):** ours is behind in false answers in 238 of the 390 cells (both rows, all
counts), all on the sets where ours answers more: MulRan loop closure (near 27 single scan, 121 accumulation, against
0-107 for the baselines), MulRan across sessions (3,422 / 3,488 near), NCLT (268 / 1,567 near; of the 268 single-scan NCLT near
answers, 243 are near by rotation: within 2 m, 3-D angle just above 5 deg (median 5.98 deg); 25 are 2-15 m off
(corrected 2026-12-25, docs/proof/numbers.md item 10 and D4; was: "NCLT near answers are near by rotation: within
2 m, 3-D angle just above 5 deg")), Sejong (1,942 / 2,107 near), and with the accumulation
also KITTI (14 and 15 near). Recall at 100% precision with near as false: BEVPlace++ is ahead on MulRan loop closure
(31.3% against 23.6% / 19.2%), on KITTI loop closure against the accumulation (9.7 against 6.6%) and on NCLT (1.8 against
0.7 / 0.6%); EgoNN on MulRan loop closure (33.2%). On MulRan across sessions and Sejong every method is at 0-0.4%: their
near answers are mostly an error of the ground truth (docs/mulran_truth_check.md).

**Other verdicts:** forests ahead everywhere (section 8). Joint map at 1,000 km: **behind BEVPlace++ on nclt0204**
(721 against 823), on par on kitti00 and dcc02 (section 9). Run time: behind Scan Context on four sets, behind
BEVPlace++, EgoNN, UniLGL and BTC on NCLT (single scan), accumulation behind BEVPlace++ on five sets (section 10).
Memory: behind SegMap (section 11).
