# Fall-off of recall with the distance to the map drive and recall form (a), with F and repair A (2026-12-26)

Question: how does recall fall with the distance of the query to the map drive, and what is recall form (a), for the
final design with the third test F and for the accumulated query with repair A? Stored rows only: no method run, no
engine change, no row changed.

Command:

```
env -u PYTHONPATH uv run python scripts/proof/falloff_f.py
```

Outputs: `data/work/demos/proof/falloff_f.json` (every cell and every check), `falloff_f_tables.md` (the tables below).

## 1. Terms

- **Two tests**: the final design of [map_null.md](../map_null.md) sections 13 and 15: answer if S >= 3 and G >= 3
  (S: evidence of the excess count of the pick; G: evidence of its lead over the best other place).
- **+ F (three tests)**: in addition F >= 3.7 (Fisher combination of the count evidence and the object-only count;
  [final_design_f.md](../final_design_f.md) section 1). F can only remove answers.
- **Single scan** (`ours_uf`); **accumulated query** (`ours_ufa`: the scan plus earlier scans every 10 m back to 60 m,
  placed by scan-to-scan odometry).
- **Stored odometry**: the odometry of the stored accumulated rows. **Repair A**: the odometry with the first guess of
  each GICP step scaled by the ratio of the reference-time steps ([odo_fix.md](../odo_fix.md)).
- **Row kinds** (six): single scan two tests; single scan + F; accumulated, stored odometry, two tests; accumulated,
  stored odometry, + F; accumulated, repair A, two tests; accumulated, repair A, + F.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth (full 3-D angle) / every other answer
  within 15 m / answer more than 15 m from the truth / no answer.
- **Distance to the map drive**: Road Trip: true position of the query to the nearest map keyframe (`d_map` of the
  rows). Car sets: true distance to the nearest map entry (`dmin` of the rows of [paper_tables.md](../paper_tables.md);
  loop closure: the map at query time). **No map**: a loop-closure query before the first block map (distance
  infinite).
- **Band**: 0-5, 5-15, 15-30, 30-50, 50-200, > 200 m (lower limit included, upper limit excluded), the bands of the
  stored fall-off tables ([boreas_rt.md](../boreas_rt.md) "Fall-off"; `boreas_rt_full/summary.md` "Fall-off").
  **Recall in a band** = found / queries of the band.
- **Form (a)**: found among the positives; positive = own query with a map entry within 5 m of its true position
  ([paper_tables.md](../paper_tables.md) "Terms", column "Recall revisit"). MulRan loop closure also with 3 m (the
  papers' positive, column `pos` of the rows). On the Road Trip, form (a) is the 0-5 m band.
- **Direction** (Road Trip): same / opposite: heading of the query against the nearest map keyframe, less / more than
  90 deg. Road Trip numbers are per direction only.
- **Own query**: a query of a set against its own map. Control queries are not part of the fall-off or of form (a).

## 2. Method

Sources of each row kind (all stored; the evaluation reads the truth through the stored pose errors):

| Row kind | Road Trip | Car sets |
|---|---|---|
| single, two tests | `final_f/rows/rt_ours_uf3.parquet` column `lab` | `paper_tables/rows/<set>_ours_uf.parquet` |
| single, + F | `rt_ours_uf3.parquet` column `lab3` | `final_f/rows/<set>_ours_uf3.parquet` column `lab3` |
| accumulated, stored odometry, two tests | `proof/rt_rows.parquet`, row `accumulation` (the stored `runs_acc` rows, recount of [numbers.md](numbers.md)) | `paper_tables/rows/<set>_ours_ufa.parquet` |
| accumulated, stored odometry, + F | not available (section 8) | `final_f/rows/<set>_ours_ufa3.parquet` column `lab3` |
| accumulated, repair A, two tests | `final_f/rt_acc/*.jsonl` column `label2` (67 drives) | `final_f/rows/<set>_ours_ufa3_odoA.parquet`: S >= 3 and G >= 3 |
| accumulated, repair A, + F | `rt_acc/*.jsonl` column `label3` | `<set>_ours_ufa3_odoA.parquet` column `acc` |

- The `odoA` parquet holds the three-test decision only. The two-test decision with repair A is S >= 3 and G >= 3 on
  the stored S and G of that row (the decision of `map_null.decide_rows`). It gives the counts of
  `final_f/tables/odoa.json` on all six sets, and no three-test answer is outside the two-test answers.
- Rows are joined per query: Road Trip on route, drive and stamp (single scan on route, drive and frame); car sets on
  sequence and frame of the own queries.
- Labels: found / near / wrong from the stored pose errors te, re (te <= 2 m and re <= 5 deg; te > 15 m), refused if
  the row does not answer.
- **Queries not run again with repair A** ([final_design_f.md](../final_design_f.md) section 8): KITTI loop closure
  1,000 own queries (frames 0-199 of each sequence), MulRan loop closure 2,202 own queries (frames 0-999 of each
  sequence). They are counted as **refused** in both repair-A row kinds: none of them has an answer in the stored row,
  and none is a positive. Their bands: KITTI loop closure 505 no map, 76 at 30-50 m, 419 at 50-200 m (nearest map entry
  at least 36.6 m); MulRan loop closure 1,894 no map, 308 beyond 200 m (at least 243.6 m). So they change no found
  count and no form (a) value; they add to the refused counts of those bands only. The control queries not run again
  (KITTI loop closure 1,718, MulRan loop closure 2,145, Sejong 2,146) are not part of either table.

## 3. Check

| Check | Result |
|---|---|
| Stored fall-off tables (boreas_rt.md: single scan, non-freeway routes; summary.md: single scan and accumulated query, every route and the farm control), cells of queries / found / wrong | 128 cells compared, 0 differ |
| Stored form (a) of paper_tables.md tables 1-2 (ours, single scan and accumulation, six sets: found and positives) | 12 values compared, 0 differ |
| Totals of the six row kinds against [final_design_f.md](../final_design_f.md) sections 3, 5 and 8 (found / near / wrong / refused) | equal on every car set and every route and direction (section 7 below) |
| `lab2` of the F rows against the labels of the paper_tables rows (own queries, single and accumulated) | 0 differ on the six sets |
| Single-scan F row against the recount rows: distance, direction, two-test label | 0 differ (103,588 queries) |
| Repair-A Road Trip rows: one per stored accumulated query, distance and direction equal | 103,588 rows, 67 drives, 0 missing, 0 duplicates, 0 differ |
| Car `ours_uf3` / `ours_ufa3` rows without a map statistic | 0 |

## 4. Fall-off, Boreas Road Trip

Per cell: found / near / wrong / refused (found % of the queries of the band). "-": not available (section 8).

| Route | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| Farm loop | same | 0-5 | 17,254 | 13,681 / 0 / 0 / 3,573 (79.3 %) | 13,678 / 0 / 0 / 3,576 (79.3 %) | 12,989 / 70 / 0 / 4,195 (75.3 %) | - | 13,921 / 28 / 0 / 3,305 (80.7 %) | 13,918 / 28 / 0 / 3,308 (80.7 %) |
| Farm loop | same | 5-15 | 7 | 7 / 0 / 0 / 0 (100.0 %) | 7 / 0 / 0 / 0 (100.0 %) | 7 / 0 / 0 / 0 (100.0 %) | - | 7 / 0 / 0 / 0 (100.0 %) | 7 / 0 / 0 / 0 (100.0 %) |
| Farm loop | opposite | 0-5 | 24 | 24 / 0 / 0 / 0 (100.0 %) | 24 / 0 / 0 / 0 (100.0 %) | 24 / 0 / 0 / 0 (100.0 %) | - | 24 / 0 / 0 / 0 (100.0 %) | 24 / 0 / 0 / 0 (100.0 %) |
| Short road | same | 0-5 | 1,343 | 775 / 0 / 0 / 568 (57.7 %) | 775 / 0 / 0 / 568 (57.7 %) | 785 / 5 / 0 / 553 (58.5 %) | - | 800 / 5 / 0 / 538 (59.6 %) | 800 / 5 / 0 / 538 (59.6 %) |
| Short road | opposite | 0-5 | 253 | 253 / 0 / 0 / 0 (100.0 %) | 253 / 0 / 0 / 0 (100.0 %) | 253 / 0 / 0 / 0 (100.0 %) | - | 253 / 0 / 0 / 0 (100.0 %) | 253 / 0 / 0 / 0 (100.0 %) |
| Short road | opposite | 5-15 | 424 | 279 / 0 / 1 / 144 (65.8 %) | 279 / 0 / 0 / 145 (65.8 %) | 309 / 0 / 0 / 115 (72.9 %) | - | 316 / 0 / 0 / 108 (74.5 %) | 316 / 0 / 0 / 108 (74.5 %) |
| Short road | opposite | 15-30 | 740 | 90 / 1 / 0 / 649 (12.2 %) | 88 / 0 / 0 / 652 (11.9 %) | 85 / 0 / 0 / 655 (11.5 %) | - | 95 / 0 / 0 / 645 (12.8 %) | 95 / 0 / 0 / 645 (12.8 %) |
| Short road | opposite | 30-50 | 75 | 5 / 0 / 0 / 70 (6.7 %) | 5 / 0 / 0 / 70 (6.7 %) | 0 / 0 / 0 / 75 (0.0 %) | - | 1 / 0 / 0 / 74 (1.3 %) | 1 / 0 / 0 / 74 (1.3 %) |
| Short road | opposite | 50-200 | 53 | 1 / 0 / 0 / 52 (1.9 %) | 1 / 0 / 0 / 52 (1.9 %) | 0 / 0 / 0 / 53 (0.0 %) | - | 0 / 0 / 0 / 53 (0.0 %) | 0 / 0 / 0 / 53 (0.0 %) |
| Glen Shields | same | 0-5 | 21,659 | 20,208 / 5 / 0 / 1,446 (93.3 %) | 20,199 / 3 / 0 / 1,457 (93.3 %) | 21,568 / 8 / 0 / 83 (99.6 %) | - | 21,568 / 5 / 0 / 86 (99.6 %) | 21,567 / 5 / 0 / 87 (99.6 %) |
| Glen Shields | same | 5-15 | 194 | 116 / 1 / 0 / 77 (59.8 %) | 115 / 0 / 0 / 79 (59.3 %) | 180 / 0 / 0 / 14 (92.8 %) | - | 180 / 0 / 0 / 14 (92.8 %) | 180 / 0 / 0 / 14 (92.8 %) |
| Glen Shields | same | 15-30 | 62 | 57 / 0 / 0 / 5 (91.9 %) | 57 / 0 / 0 / 5 (91.9 %) | 62 / 0 / 0 / 0 (100.0 %) | - | 62 / 0 / 0 / 0 (100.0 %) | 62 / 0 / 0 / 0 (100.0 %) |
| Glen Shields | same | 30-50 | 169 | 139 / 0 / 0 / 30 (82.2 %) | 139 / 0 / 0 / 30 (82.2 %) | 169 / 0 / 0 / 0 (100.0 %) | - | 169 / 0 / 0 / 0 (100.0 %) | 169 / 0 / 0 / 0 (100.0 %) |
| Glen Shields | same | 50-200 | 326 | 0 / 0 / 0 / 326 (0.0 %) | 0 / 0 / 0 / 326 (0.0 %) | 5 / 0 / 0 / 321 (1.5 %) | - | 4 / 0 / 0 / 322 (1.2 %) | 4 / 0 / 0 / 322 (1.2 %) |
| Glen Shields | same | >200 | 5,938 | 0 / 0 / 8 / 5,930 (0.0 %) | 0 / 0 / 0 / 5,938 (0.0 %) | 0 / 0 / 5 / 5,933 (0.0 %) | - | 0 / 0 / 5 / 5,933 (0.0 %) | 0 / 0 / 0 / 5,938 (0.0 %) |
| Glen Shields | opposite | 0-5 | 2,652 | 2,231 / 0 / 0 / 421 (84.1 %) | 2,230 / 0 / 0 / 422 (84.1 %) | 2,646 / 1 / 0 / 5 (99.8 %) | - | 2,643 / 2 / 0 / 7 (99.7 %) | 2,643 / 2 / 0 / 7 (99.7 %) |
| Glen Shields | opposite | 5-15 | 84 | 83 / 0 / 0 / 1 (98.8 %) | 83 / 0 / 0 / 1 (98.8 %) | 84 / 0 / 0 / 0 (100.0 %) | - | 84 / 0 / 0 / 0 (100.0 %) | 84 / 0 / 0 / 0 (100.0 %) |
| Glen Shields | opposite | 15-30 | 238 | 227 / 0 / 0 / 11 (95.4 %) | 227 / 0 / 0 / 11 (95.4 %) | 238 / 0 / 0 / 0 (100.0 %) | - | 238 / 0 / 0 / 0 (100.0 %) | 238 / 0 / 0 / 0 (100.0 %) |
| Glen Shields | opposite | 30-50 | 67 | 48 / 0 / 0 / 19 (71.6 %) | 48 / 0 / 0 / 19 (71.6 %) | 64 / 0 / 0 / 3 (95.5 %) | - | 64 / 0 / 0 / 3 (95.5 %) | 64 / 0 / 0 / 3 (95.5 %) |
| Glen Shields | opposite | 50-200 | 628 | 23 / 0 / 0 / 605 (3.7 %) | 23 / 0 / 0 / 605 (3.7 %) | 75 / 0 / 0 / 553 (11.9 %) | - | 80 / 0 / 0 / 548 (12.7 %) | 80 / 0 / 0 / 548 (12.7 %) |
| Glen Shields | opposite | >200 | 4,128 | 0 / 0 / 1 / 4,127 (0.0 %) | 0 / 0 / 0 / 4,128 (0.0 %) | 0 / 0 / 1 / 4,127 (0.0 %) | - | 0 / 0 / 0 / 4,128 (0.0 %) | 0 / 0 / 0 / 4,128 (0.0 %) |
| Loop of 2025-08-06 | same | 0-5 | 9,426 | 8,293 / 1,087 / 0 / 46 (88.0 %) | 8,293 / 1,087 / 0 / 46 (88.0 %) | 8,320 / 1,090 / 0 / 16 (88.3 %) | - | 8,284 / 1,135 / 0 / 7 (87.9 %) | 8,284 / 1,135 / 0 / 7 (87.9 %) |
| Loop of 2025-08-06 | same | 5-15 | 84 | 18 / 66 / 0 / 0 (21.4 %) | 18 / 66 / 0 / 0 (21.4 %) | 18 / 66 / 0 / 0 (21.4 %) | - | 18 / 66 / 0 / 0 (21.4 %) | 18 / 66 / 0 / 0 (21.4 %) |
| Loop of 2025-08-06 | opposite | 0-5 | 48 | 44 / 4 / 0 / 0 (91.7 %) | 44 / 4 / 0 / 0 (91.7 %) | 44 / 4 / 0 / 0 (91.7 %) | - | 44 / 4 / 0 / 0 (91.7 %) | 44 / 4 / 0 / 0 (91.7 %) |
| Loop of 2024-12-04 | same | 0-5 | 7,626 | 4,849 / 0 / 0 / 2,777 (63.6 %) | 4,849 / 0 / 0 / 2,777 (63.6 %) | 4,732 / 328 / 2 / 2,564 (62.1 %) | - | 5,141 / 26 / 0 / 2,459 (67.4 %) | 5,141 / 26 / 0 / 2,459 (67.4 %) |
| Loop of 2024-12-04 | opposite | 0-5 | 1 | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) | - | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) |
| Loop of 2025-07-18 | same | 0-5 | 11,188 | 9,107 / 1,404 / 0 / 677 (81.4 %) | 9,106 / 1,404 / 0 / 678 (81.4 %) | 9,289 / 1,516 / 0 / 383 (83.0 %) | - | 9,347 / 1,506 / 0 / 335 (83.5 %) | 9,347 / 1,506 / 0 / 335 (83.5 %) |
| Loop of 2025-07-18 | same | 5-15 | 1 | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) | - | 1 / 0 / 0 / 0 (100.0 %) | 1 / 0 / 0 / 0 (100.0 %) |
| Freeway | same | 0-5 | 9,334 | 8,857 / 0 / 0 / 477 (94.9 %) | 8,857 / 0 / 0 / 477 (94.9 %) | 8,752 / 517 / 0 / 65 (93.8 %) | - | 9,262 / 34 / 0 / 38 (99.2 %) | 9,262 / 34 / 0 / 38 (99.2 %) |
| Freeway | same | 5-15 | 88 | 71 / 0 / 0 / 17 (80.7 %) | 71 / 0 / 0 / 17 (80.7 %) | 87 / 1 / 0 / 0 (98.9 %) | - | 88 / 0 / 0 / 0 (100.0 %) | 88 / 0 / 0 / 0 (100.0 %) |
| Freeway | same | 15-30 | 4 | 4 / 0 / 0 / 0 (100.0 %) | 4 / 0 / 0 / 0 (100.0 %) | 4 / 0 / 0 / 0 (100.0 %) | - | 4 / 0 / 0 / 0 (100.0 %) | 4 / 0 / 0 / 0 (100.0 %) |
| Freeway | same | >200 | 40 | 0 / 0 / 0 / 40 (0.0 %) | 0 / 0 / 0 / 40 (0.0 %) | 0 / 0 / 0 / 40 (0.0 %) | - | 0 / 0 / 0 / 40 (0.0 %) | 0 / 0 / 0 / 40 (0.0 %) |
| Freeway | opposite | 0-5 | 370 | 329 / 0 / 0 / 41 (88.9 %) | 329 / 0 / 0 / 41 (88.9 %) | 366 / 0 / 0 / 4 (98.9 %) | - | 365 / 0 / 0 / 5 (98.6 %) | 365 / 0 / 0 / 5 (98.6 %) |
| Freeway | opposite | 5-15 | 652 | 602 / 0 / 0 / 50 (92.3 %) | 601 / 0 / 0 / 51 (92.2 %) | 649 / 0 / 0 / 3 (99.5 %) | - | 651 / 0 / 0 / 1 (99.8 %) | 651 / 0 / 0 / 1 (99.8 %) |
| Freeway | opposite | 15-30 | 1,477 | 483 / 0 / 0 / 994 (32.7 %) | 480 / 0 / 0 / 997 (32.5 %) | 1,233 / 3 / 0 / 241 (83.5 %) | - | 1,248 / 1 / 0 / 228 (84.5 %) | 1,246 / 1 / 0 / 230 (84.4 %) |
| Freeway | opposite | 30-50 | 6,546 | 154 / 0 / 0 / 6,392 (2.4 %) | 154 / 0 / 0 / 6,392 (2.4 %) | 1,382 / 20 / 0 / 5,144 (21.1 %) | - | 1,678 / 3 / 0 / 4,865 (25.6 %) | 1,678 / 3 / 0 / 4,865 (25.6 %) |
| Freeway | opposite | 50-200 | 315 | 0 / 0 / 0 / 315 (0.0 %) | 0 / 0 / 0 / 315 (0.0 %) | 1 / 0 / 0 / 314 (0.3 %) | - | 1 / 0 / 0 / 314 (0.3 %) | 1 / 0 / 0 / 314 (0.3 %) |
| Freeway | opposite | >200 | 70 | 0 / 0 / 0 / 70 (0.0 %) | 0 / 0 / 0 / 70 (0.0 %) | 0 / 0 / 0 / 70 (0.0 %) | - | 0 / 0 / 0 / 70 (0.0 %) | 0 / 0 / 0 / 70 (0.0 %) |

**Farm control on the freeway map (single scan; two tests only, section 8)**

| Route | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| Farm loop, control (full freeway map) | same | 0-5 | 53 | 53 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | same | 5-15 | 15 | 15 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | same | 15-30 | 22 | 20 / 0 / 0 / 2 (90.9 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | same | 30-50 | 13 | 0 / 0 / 0 / 13 (0.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | same | 50-200 | 93 | 0 / 0 / 0 / 93 (0.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | same | >200 | 1,729 | 0 / 0 / 0 / 1,729 (0.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | 0-5 | 9 | 9 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | 5-15 | 15 | 15 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | 15-30 | 13 | 9 / 0 / 0 / 4 (69.2 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | 30-50 | 10 | 0 / 0 / 0 / 10 (0.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | 50-200 | 65 | 0 / 0 / 0 / 65 (0.0 %) | - | - | - | - | - |
| Farm loop, control (full freeway map) | opposite | >200 | 3,718 | 0 / 0 / 0 / 3,718 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | 0-5 | 53 | 53 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | 5-15 | 18 | 18 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | 15-30 | 22 | 19 / 0 / 0 / 3 (86.4 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | 30-50 | 12 | 0 / 0 / 0 / 12 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | 50-200 | 81 | 0 / 0 / 0 / 81 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | same | >200 | 1,791 | 0 / 0 / 0 / 1,791 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | 0-5 | 9 | 9 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | 5-15 | 12 | 12 / 0 / 0 / 0 (100.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | 15-30 | 13 | 8 / 0 / 0 / 5 (61.5 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | 30-50 | 11 | 0 / 0 / 0 / 11 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | 50-200 | 76 | 0 / 0 / 0 / 76 (0.0 %) | - | - | - | - | - |
| Farm loop, control (freeway map, scans on disk then) | opposite | >200 | 3,657 | 0 / 0 / 0 / 3,657 (0.0 %) | - | - | - | - | - |

Readings (facts of the table):

- F removes every wrong answer of the Road Trip bands (single: 8 + 1 beyond 200 m on Glen Shields, 1 at 5-15 m on the
  short road; repair A: 5 beyond 200 m on Glen Shields). The largest loss of found answers to F in one band is 9
  (Glen Shields same, 0-5 m, single scan: 20,208 to 20,199).
- Repair A against the stored odometry (two tests), found: freeway opposite 30-50 m 1,382 to 1,678 (21.1 to 25.6 %);
  loop 2024-12-04 0-5 m 4,732 to 5,141; farm same 0-5 m 12,989 to 13,921; freeway same 0-5 m 8,752 to 9,262; loop
  2025-08-06 same 0-5 m 8,320 to 8,284 (near 1,090 to 1,135).
- No Road Trip row has a wrong answer within 200 m of the map drive except two stored rows: single scan, short road opposite 5-15
  m (1) and accumulated with the stored odometry, loop 2024-12-04 same 0-5 m (2).

## 5. Form (a), car sets

Found among the positives, % (numerator in brackets). The numerator is the count of found answers among the positives;
the denominator is the column "Positives".

| Set | Positives | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|
| KITTI global localisation (5 m) | 2,040 | 96.2 (1,963) | 96.2 (1,962) | 95.3 (1,944) | 95.3 (1,944) | 95.5 (1,948) | 95.5 (1,948) |
| KITTI loop closure (5 m) | 2,181 | 94.3 (2,056) | 94.3 (2,056) | 93.3 (2,035) | 93.3 (2,035) | 93.3 (2,034) | 93.3 (2,034) |
| MulRan loop closure (5 m) | 9,100 | 95.0 (8,647) | 95.0 (8,643) | 94.5 (8,597) | 94.3 (8,579) | 94.9 (8,638) | 94.7 (8,619) |
| MulRan loop closure (3 m (papers)) | 7,648 | 96.1 (7,352) | 96.1 (7,348) | 95.1 (7,276) | 95.1 (7,271) | 95.7 (7,316) | 95.6 (7,308) |
| MulRan across sessions (5 m) | 6,520 | 42.6 (2,779) | 42.6 (2,778) | 41.6 (2,710) | 41.4 (2,698) | 42.4 (2,763) | 42.2 (2,752) |
| NCLT (5 m) | 24,168 | 81.0 (19,565) | 79.1 (19,128) | 84.8 (20,488) | 83.7 (20,221) | 90.2 (21,795) | 89.5 (21,619) |
| MulRan Sejong (5 m) | 16,899 | 56.7 (9,577) | 56.5 (9,553) | 61.6 (10,406) | 61.5 (10,395) | 63.3 (10,703) | 63.3 (10,691) |

- The not-run own queries of KITTI loop closure (1,000) and MulRan loop closure (2,202) are not positives (section 2):
  the repair-A values are over the same positives as the other row kinds.
- The MulRan loop closure 3 m line has no stored value of the final design to compare with.

## 6. Fall-off, car sets

Per cell: found / near / wrong / refused (found % of the queries of the band). No direction split (the car sets have
none in the stored tables). The 0-5 m band is the form (a) count of section 5.

**KITTI global localisation**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | all | 0-5 | 2,040 | 1,963 / 0 / 0 / 77 (96.2 %) | 1,962 / 0 / 0 / 78 (96.2 %) | 1,944 / 14 / 0 / 82 (95.3 %) | 1,944 / 13 / 0 / 83 (95.3 %) | 1,948 / 11 / 0 / 81 (95.5 %) | 1,948 / 10 / 0 / 82 (95.5 %) |
| KITTI global localisation | all | 5-15 | 383 | 353 / 0 / 0 / 30 (92.2 %) | 353 / 0 / 0 / 30 (92.2 %) | 339 / 0 / 0 / 44 (88.5 %) | 339 / 0 / 0 / 44 (88.5 %) | 339 / 0 / 0 / 44 (88.5 %) | 339 / 0 / 0 / 44 (88.5 %) |
| KITTI global localisation | all | 15-30 | 307 | 136 / 0 / 0 / 171 (44.3 %) | 136 / 0 / 0 / 171 (44.3 %) | 199 / 0 / 0 / 108 (64.8 %) | 198 / 0 / 0 / 109 (64.5 %) | 199 / 0 / 0 / 108 (64.8 %) | 197 / 0 / 0 / 110 (64.2 %) |
| KITTI global localisation | all | 30-50 | 285 | 14 / 0 / 0 / 271 (4.9 %) | 14 / 0 / 0 / 271 (4.9 %) | 127 / 0 / 0 / 158 (44.6 %) | 127 / 0 / 0 / 158 (44.6 %) | 127 / 0 / 0 / 158 (44.6 %) | 127 / 0 / 0 / 158 (44.6 %) |
| KITTI global localisation | all | 50-200 | 1,837 | 0 / 0 / 0 / 1,837 (0.0 %) | 0 / 0 / 0 / 1,837 (0.0 %) | 100 / 0 / 0 / 1,737 (5.4 %) | 100 / 0 / 0 / 1,737 (5.4 %) | 97 / 0 / 0 / 1,740 (5.3 %) | 97 / 0 / 0 / 1,740 (5.3 %) |
| KITTI global localisation | all | >200 | 2,283 | 0 / 0 / 0 / 2,283 (0.0 %) | 0 / 0 / 0 / 2,283 (0.0 %) | 0 / 0 / 0 / 2,283 (0.0 %) | 0 / 0 / 0 / 2,283 (0.0 %) | 0 / 0 / 0 / 2,283 (0.0 %) | 0 / 0 / 0 / 2,283 (0.0 %) |

**KITTI loop closure**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| KITTI loop closure | all | 0-5 | 2,181 | 2,056 / 0 / 0 / 125 (94.3 %) | 2,056 / 0 / 0 / 125 (94.3 %) | 2,035 / 15 / 0 / 131 (93.3 %) | 2,035 / 15 / 0 / 131 (93.3 %) | 2,034 / 15 / 0 / 132 (93.3 %) | 2,034 / 15 / 0 / 132 (93.3 %) |
| KITTI loop closure | all | 5-15 | 541 | 495 / 0 / 0 / 46 (91.5 %) | 494 / 0 / 0 / 47 (91.3 %) | 431 / 0 / 0 / 110 (79.7 %) | 431 / 0 / 0 / 110 (79.7 %) | 427 / 0 / 0 / 114 (78.9 %) | 427 / 0 / 0 / 114 (78.9 %) |
| KITTI loop closure | all | 15-30 | 881 | 388 / 0 / 0 / 493 (44.0 %) | 387 / 0 / 0 / 494 (43.9 %) | 473 / 0 / 0 / 408 (53.7 %) | 473 / 0 / 0 / 408 (53.7 %) | 473 / 0 / 0 / 408 (53.7 %) | 473 / 0 / 0 / 408 (53.7 %) |
| KITTI loop closure | all | 30-50 | 1,368 | 19 / 0 / 0 / 1,349 (1.4 %) | 19 / 0 / 0 / 1,349 (1.4 %) | 243 / 0 / 0 / 1,125 (17.8 %) | 243 / 0 / 0 / 1,125 (17.8 %) | 242 / 0 / 0 / 1,126 (17.7 %) | 242 / 0 / 0 / 1,126 (17.7 %) |
| KITTI loop closure | all | 50-200 | 11,659 | 0 / 0 / 0 / 11,659 (0.0 %) | 0 / 0 / 0 / 11,659 (0.0 %) | 100 / 0 / 1 / 11,558 (0.9 %) | 100 / 0 / 0 / 11,559 (0.9 %) | 93 / 0 / 1 / 11,565 (0.8 %) | 93 / 0 / 0 / 11,566 (0.8 %) |
| KITTI loop closure | all | no map | 505 | 0 / 0 / 0 / 505 (0.0 %) | 0 / 0 / 0 / 505 (0.0 %) | 0 / 0 / 0 / 505 (0.0 %) | 0 / 0 / 0 / 505 (0.0 %) | 0 / 0 / 0 / 505 (0.0 %) | 0 / 0 / 0 / 505 (0.0 %) |

**MulRan loop closure**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| MulRan loop closure | all | 0-5 | 9,100 | 8,647 / 27 / 0 / 426 (95.0 %) | 8,643 / 27 / 0 / 430 (95.0 %) | 8,597 / 71 / 0 / 432 (94.5 %) | 8,579 / 71 / 0 / 450 (94.3 %) | 8,638 / 77 / 0 / 385 (94.9 %) | 8,619 / 77 / 0 / 404 (94.7 %) |
| MulRan loop closure | all | 5-15 | 1,398 | 1,151 / 0 / 0 / 247 (82.3 %) | 1,151 / 0 / 0 / 247 (82.3 %) | 1,139 / 47 / 0 / 212 (81.5 %) | 1,135 / 47 / 0 / 216 (81.2 %) | 1,149 / 42 / 0 / 207 (82.2 %) | 1,144 / 42 / 0 / 212 (81.8 %) |
| MulRan loop closure | all | 15-30 | 310 | 90 / 0 / 0 / 220 (29.0 %) | 86 / 0 / 0 / 224 (27.7 %) | 142 / 2 / 0 / 166 (45.8 %) | 142 / 2 / 0 / 166 (45.8 %) | 139 / 1 / 0 / 170 (44.8 %) | 139 / 1 / 0 / 170 (44.8 %) |
| MulRan loop closure | all | 30-50 | 417 | 2 / 0 / 0 / 415 (0.5 %) | 2 / 0 / 0 / 415 (0.5 %) | 151 / 1 / 0 / 265 (36.2 %) | 151 / 1 / 0 / 265 (36.2 %) | 150 / 0 / 0 / 267 (36.0 %) | 150 / 0 / 0 / 267 (36.0 %) |
| MulRan loop closure | all | 50-200 | 2,334 | 0 / 0 / 1 / 2,333 (0.0 %) | 0 / 0 / 1 / 2,333 (0.0 %) | 28 / 0 / 0 / 2,306 (1.2 %) | 28 / 0 / 0 / 2,306 (1.2 %) | 29 / 0 / 0 / 2,305 (1.2 %) | 29 / 0 / 0 / 2,305 (1.2 %) |
| MulRan loop closure | all | >200 | 5,968 | 0 / 0 / 0 / 5,968 (0.0 %) | 0 / 0 / 0 / 5,968 (0.0 %) | 0 / 0 / 0 / 5,968 (0.0 %) | 0 / 0 / 0 / 5,968 (0.0 %) | 0 / 0 / 0 / 5,968 (0.0 %) | 0 / 0 / 0 / 5,968 (0.0 %) |
| MulRan loop closure | all | no map | 1,894 | 0 / 0 / 0 / 1,894 (0.0 %) | 0 / 0 / 0 / 1,894 (0.0 %) | 0 / 0 / 0 / 1,894 (0.0 %) | 0 / 0 / 0 / 1,894 (0.0 %) | 0 / 0 / 0 / 1,894 (0.0 %) | 0 / 0 / 0 / 1,894 (0.0 %) |

**MulRan across sessions**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| MulRan across sessions | all | 0-5 | 6,520 | 2,779 / 2,624 / 0 / 1,117 (42.6 %) | 2,778 / 2,611 / 0 / 1,131 (42.6 %) | 2,710 / 2,643 / 0 / 1,167 (41.6 %) | 2,698 / 2,635 / 0 / 1,187 (41.4 %) | 2,763 / 2,661 / 0 / 1,096 (42.4 %) | 2,752 / 2,654 / 0 / 1,114 (42.2 %) |
| MulRan across sessions | all | 5-15 | 1,306 | 107 / 798 / 0 / 401 (8.2 %) | 103 / 797 / 0 / 406 (7.9 %) | 140 / 845 / 0 / 321 (10.7 %) | 139 / 845 / 0 / 322 (10.6 %) | 159 / 854 / 0 / 293 (12.2 %) | 157 / 854 / 0 / 295 (12.0 %) |
| MulRan across sessions | all | 15-30 | 48 | 0 / 0 / 0 / 48 (0.0 %) | 0 / 0 / 0 / 48 (0.0 %) | 11 / 0 / 0 / 37 (22.9 %) | 11 / 0 / 0 / 37 (22.9 %) | 12 / 0 / 0 / 36 (25.0 %) | 12 / 0 / 0 / 36 (25.0 %) |
| MulRan across sessions | all | 30-50 | 33 | 0 / 0 / 0 / 33 (0.0 %) | 0 / 0 / 0 / 33 (0.0 %) | 0 / 0 / 0 / 33 (0.0 %) | 0 / 0 / 0 / 33 (0.0 %) | 0 / 0 / 0 / 33 (0.0 %) | 0 / 0 / 0 / 33 (0.0 %) |
| MulRan across sessions | all | 50-200 | 145 | 0 / 0 / 0 / 145 (0.0 %) | 0 / 0 / 0 / 145 (0.0 %) | 0 / 0 / 0 / 145 (0.0 %) | 0 / 0 / 0 / 145 (0.0 %) | 0 / 0 / 0 / 145 (0.0 %) | 0 / 0 / 0 / 145 (0.0 %) |
| MulRan across sessions | all | >200 | 88 | 0 / 0 / 0 / 88 (0.0 %) | 0 / 0 / 0 / 88 (0.0 %) | 0 / 0 / 0 / 88 (0.0 %) | 0 / 0 / 0 / 88 (0.0 %) | 0 / 0 / 0 / 88 (0.0 %) | 0 / 0 / 0 / 88 (0.0 %) |

**NCLT**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| NCLT | all | 0-5 | 24,168 | 19,565 / 247 / 0 / 4,356 (81.0 %) | 19,128 / 230 / 0 / 4,810 (79.1 %) | 20,488 / 1,421 / 0 / 2,259 (84.8 %) | 20,221 / 1,381 / 0 / 2,566 (83.7 %) | 21,795 / 1,024 / 0 / 1,349 (90.2 %) | 21,619 / 1,004 / 0 / 1,545 (89.5 %) |
| NCLT | all | 5-15 | 1,961 | 1,270 / 20 / 0 / 671 (64.8 %) | 1,235 / 19 / 0 / 707 (63.0 %) | 1,407 / 85 / 0 / 469 (71.7 %) | 1,386 / 85 / 0 / 490 (70.7 %) | 1,537 / 77 / 0 / 347 (78.4 %) | 1,526 / 75 / 0 / 360 (77.8 %) |
| NCLT | all | 15-30 | 625 | 23 / 1 / 0 / 601 (3.7 %) | 20 / 1 / 0 / 604 (3.2 %) | 164 / 42 / 0 / 419 (26.2 %) | 161 / 41 / 0 / 423 (25.8 %) | 255 / 24 / 0 / 346 (40.8 %) | 247 / 23 / 0 / 355 (39.5 %) |
| NCLT | all | 30-50 | 1,013 | 0 / 0 / 0 / 1,013 (0.0 %) | 0 / 0 / 0 / 1,013 (0.0 %) | 46 / 17 / 0 / 950 (4.5 %) | 46 / 17 / 0 / 950 (4.5 %) | 51 / 31 / 0 / 931 (5.0 %) | 51 / 30 / 0 / 932 (5.0 %) |
| NCLT | all | 50-200 | 203 | 0 / 0 / 0 / 203 (0.0 %) | 0 / 0 / 0 / 203 (0.0 %) | 0 / 2 / 0 / 201 (0.0 %) | 0 / 2 / 0 / 201 (0.0 %) | 0 / 0 / 0 / 203 (0.0 %) | 0 / 0 / 0 / 203 (0.0 %) |

**MulRan Sejong**

| Set | Direction | Distance (m) | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|---|
| MulRan Sejong | all | 0-5 | 16,899 | 9,577 / 967 / 0 / 6,355 (56.7 %) | 9,553 / 966 / 0 / 6,380 (56.5 %) | 10,406 / 1,067 / 0 / 5,426 (61.6 %) | 10,395 / 1,067 / 0 / 5,437 (61.5 %) | 10,703 / 1,060 / 0 / 5,136 (63.3 %) | 10,691 / 1,060 / 0 / 5,148 (63.3 %) |
| MulRan Sejong | all | 5-15 | 1,336 | 2 / 975 / 0 / 359 (0.1 %) | 2 / 968 / 0 / 366 (0.1 %) | 7 / 1,040 / 0 / 289 (0.5 %) | 7 / 1,036 / 0 / 293 (0.5 %) | 7 / 1,095 / 0 / 234 (0.5 %) | 7 / 1,088 / 0 / 241 (0.5 %) |

- The one wrong answer in a car-set F row is MulRan loop closure, single scan, DCC03 / 2795 (query 50-200 m from the
  map at query time; [final_design_f.md](../final_design_f.md) section 6).
- MulRan across sessions and Sejong: most near answers at 0-15 m come from the session offsets of the MulRan truth
  ([mulran_truth_check.md](../mulran_truth_check.md)); the rows are scored against the stored truth.

## 7. Totals (check against final_design_f.md)

| Set | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|
| KITTI global localisation | 2,466 / 0 / 0 / 4,669 | 2,465 / 0 / 0 / 4,670 | 2,709 / 14 / 0 / 4,412 | 2,708 / 13 / 0 / 4,414 | 2,710 / 11 / 0 / 4,414 | 2,708 / 10 / 0 / 4,417 |
| KITTI loop closure | 2,958 / 0 / 0 / 14,177 | 2,956 / 0 / 0 / 14,179 | 3,282 / 15 / 1 / 13,837 | 3,282 / 15 / 0 / 13,838 | 3,269 / 15 / 1 / 13,850 | 3,269 / 15 / 0 / 13,851 |
| MulRan loop closure | 9,890 / 27 / 1 / 11,503 | 9,882 / 27 / 1 / 11,511 | 10,057 / 121 / 0 / 11,243 | 10,035 / 121 / 0 / 11,265 | 10,105 / 120 / 0 / 11,196 | 10,081 / 120 / 0 / 11,220 |
| MulRan across sessions | 2,886 / 3,422 / 0 / 1,832 | 2,881 / 3,408 / 0 / 1,851 | 2,861 / 3,488 / 0 / 1,791 | 2,848 / 3,480 / 0 / 1,812 | 2,934 / 3,515 / 0 / 1,691 | 2,921 / 3,508 / 0 / 1,711 |
| NCLT | 20,858 / 268 / 0 / 6,844 | 20,383 / 250 / 0 / 7,337 | 22,105 / 1,567 / 0 / 4,298 | 21,814 / 1,526 / 0 / 4,630 | 23,638 / 1,156 / 0 / 3,176 | 23,443 / 1,132 / 0 / 3,395 |
| MulRan Sejong | 9,579 / 1,942 / 0 / 6,714 | 9,555 / 1,934 / 0 / 6,746 | 10,413 / 2,107 / 0 / 5,715 | 10,402 / 2,103 / 0 / 5,730 | 10,710 / 2,155 / 0 / 5,370 | 10,698 / 2,148 / 0 / 5,389 |

| Route | Direction | Queries | single, two tests | single, + F | accumulated, stored odometry, two tests | accumulated, stored odometry, + F | accumulated, repair A, two tests | accumulated, repair A, + F |
|---|---|---|---|---|---|---|---|---|
| Farm loop | same | 17,261 | 13,688 / 0 / 0 / 3,573 | 13,685 / 0 / 0 / 3,576 | 12,996 / 70 / 0 / 4,195 | - | 13,928 / 28 / 0 / 3,305 | 13,925 / 28 / 0 / 3,308 |
| Farm loop | opposite | 24 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | - | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 |
| Short road | same | 1,343 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 785 / 5 / 0 / 553 | - | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 |
| Short road | opposite | 1,545 | 628 / 1 / 1 / 915 | 626 / 0 / 0 / 919 | 647 / 0 / 0 / 898 | - | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 |
| Glen Shields | same | 28,348 | 20,520 / 6 / 8 / 7,814 | 20,510 / 3 / 0 / 7,835 | 21,984 / 8 / 5 / 6,351 | - | 21,983 / 5 / 5 / 6,355 | 21,982 / 5 / 0 / 6,361 |
| Glen Shields | opposite | 7,797 | 2,612 / 0 / 1 / 5,184 | 2,611 / 0 / 0 / 5,186 | 3,107 / 1 / 1 / 4,688 | - | 3,109 / 2 / 0 / 4,686 | 3,109 / 2 / 0 / 4,686 |
| Loop of 2025-08-06 | same | 9,510 | 8,311 / 1,153 / 0 / 46 | 8,311 / 1,153 / 0 / 46 | 8,338 / 1,156 / 0 / 16 | - | 8,302 / 1,201 / 0 / 7 | 8,302 / 1,201 / 0 / 7 |
| Loop of 2025-08-06 | opposite | 48 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | - | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 |
| Loop of 2024-12-04 | same | 7,626 | 4,849 / 0 / 0 / 2,777 | 4,849 / 0 / 0 / 2,777 | 4,732 / 328 / 2 / 2,564 | - | 5,141 / 26 / 0 / 2,459 | 5,141 / 26 / 0 / 2,459 |
| Loop of 2024-12-04 | opposite | 1 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | - | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 |
| Loop of 2025-07-18 | same | 11,189 | 9,108 / 1,404 / 0 / 677 | 9,107 / 1,404 / 0 / 678 | 9,290 / 1,516 / 0 / 383 | - | 9,348 / 1,506 / 0 / 335 | 9,348 / 1,506 / 0 / 335 |
| Freeway | same | 9,466 | 8,932 / 0 / 0 / 534 | 8,932 / 0 / 0 / 534 | 8,843 / 518 / 0 / 105 | - | 9,354 / 34 / 0 / 78 | 9,354 / 34 / 0 / 78 |
| Freeway | opposite | 9,430 | 1,568 / 0 / 0 / 7,862 | 1,564 / 0 / 0 / 7,866 | 3,631 / 23 / 0 / 5,776 | - | 3,943 / 4 / 0 / 5,483 | 3,941 / 4 / 0 / 5,485 |

## 8. Not available

| Row or cell | Reason | What is known without a run |
|---|---|---|
| Road Trip, accumulated, stored odometry, + F (every route) | The Road Trip accumulated query ran with F only with the repair-A odometry. The stored-odometry rows hold no object count; the audit's accumulated object counts (`fp_audit/obj/*_accq.npy`) cover the false answers and a sample of three routes only. A method run (stored odometry, with object counts) is needed. | F only removes answers: each found and wrong cell is at most the two-test cell of the same band. |
| Road Trip farm control on the freeway map, single scan + F | No object counts of the farm queries against the freeway map are stored (the audit re-ran the freeway's own drives only). A method run is needed. | Two tests: 0 wrong in every band, so 0 wrong with F; found at most the two-test cell. |
| Road Trip farm control, accumulated (any odometry, either decision) | Not in the stored rows ([final_design_f.md](../final_design_f.md) section 9). | - |
| Car control queries with repair A (KITTI loop closure, MulRan loop closure, Sejong) | Not run again (section 8 of final_design_f.md). | Not part of the fall-off or of form (a). |

## 9. Limits

- The car-set distance is that of the paper_tables rows (`dmin` from `eval_overlap`, true poses). The stored car tables
  give no fall-off, so only the 0-5 m band (form (a)) has a stored value to compare with.
- MulRan across sessions, MulRan loop closure and Sejong are scored against the stored truth (corrected truth:
  [truth_corrected.md](truth_corrected.md)).
- Road Trip loop 2025-08-06: repair A on 6 of 6 drives (the stored accumulated row also holds 6). The near answers of
  the 2025 summer loops are height errors of the truth ([boreas_rt.md](../boreas_rt.md) "Truth heights"); labels as
  stored.
- Repair A was chosen on the short road, four city drives, KITTI 09 and NCLT 2012-05-26; F on the development data of
  final_design_f.md section 1. Loop 2024-12-04 is not held out for repair A.
- The Road Trip direction of a query far from the map drive is the direction of the nearest keyframe; it has no
  meaning there.
