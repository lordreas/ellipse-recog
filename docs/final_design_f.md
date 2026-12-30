# Final design with the third test F: numbers on every set (2026-12-25)

Question: what does the third test F (adopted by the user on 2026-12-24) change on each data set, and which false
answers remain?

Status: car test sets (single scan and accumulated query, with controls), out-of-map and control lines of
[calibration.md](calibration.md), Road Trip single scan and accumulated query with repair A (loop 2025-08-06: 6 of 6
drives since 2026-12-26) and the accumulated car rows with repair A on the six car sets (section 8): done. Not done:
forests and the 1,000 km map. Stored rows of the two-test design are not overwritten: the new rows
are `ours_uf3` and `ours_ufa3` in `data/work/demos/final_f/rows/`. [paper_tables.md](paper_tables.md) stays the
record of the two-test design.

## 1. Terms

- **Frozen design (two tests)**: the final design of [map_null.md](map_null.md) sections 13 and 15: answer if
  S >= 3 and G >= 3. S = -log10 P_b(s): evidence of the excess count s of the picked hypothesis against the map's
  wrong-place counts; G = -log10 P_l(g): the same for the lead g over the best other place more than 5 m away.
- **+ F (three tests)**: in addition F >= 3.7, F = -log10[q (1 - ln q)], q = P_b(s) P_o(o): the Fisher combination of
  the count evidence and the object evidence. o = the count of the pick over the query objects only; P_o = tail model
  of the map views' object count at their wrong pick. Definition of every term: [map_null.md](map_null.md) section 17.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer
  more than 15 m from the truth (a false answer) / no answer. **Control query**: a query against the map of another
  place; every answer is false. **Out-of-map query**: no map entry near the truth (lines of calibration.md).
- **Direction** (Road Trip only): same or opposite heading to the map drive at the nearest map keyframe.
- **Repair A**: the odometry of the accumulated query with the first guess of each scan-to-scan GICP step scaled by
  the ratio of the reference-time steps ([odo_fix.md](odo_fix.md)). Road Trip accumulated rows below use it; the car
  accumulated rows below use the stored odometry (section 8 for repair A on the car sets).
- **Development data**: KITTI and MulRan development drives, NCLT 2012-05-26 and 2012-08-20, Road Trip short road and
  city route. All other sets are locked; each ran once with F.

## 2. How the numbers were made

- F can only remove answers. So only the queries that the frozen design answered ran again: the same map, the same
  engine (which now also returns the object count of every candidate), the same stored scan or landmark file. The
  map-only step ran again on every map that gave an answer (loop closure: every block map rebuilt), now with the
  object count of every view's hypotheses (modes `f3`, `f3_accr`).
- Checks: on all 113,037 answered car queries the re-run gives the stored count s and lead g exactly; S and G from the
  new map files equal the stored S and G (largest difference 0.0 after one block file of MulRan KAIST01 was run again:
  its first view had been left out by the chunked run; no answer changed by it). Road Trip map files: scores equal
  to the stored statistics (difference 0.0).
- Road Trip single scan: the object counts of the audit's re-run of every stored query
  ([fp_audit.md](fp_audit.md) section 7; the engine's object count equals the audit's on every compared query, see
  map_null.md section 17). Road Trip accumulated: every query run again with the A odometry, with both decisions.
- Code: `scripts/final_f/` (`ff.py` car sets, `ff_rt.py` Road Trip, `ff_hard.py` hard queries, `ff_table.py`
  tables, `check_audit.py`). Tables: `data/work/demos/final_f/tables/`.
- The decision with F is the decision of the methods themselves (`map_null.decide_rows` / `rule_frame` with the map
  files of modes `f3*` for `ours_uf` and `ours_ufa` on the car sets; `farm_run.decide3` on the Road Trip). Compared
  with the tables of the first pass: 233,588 car rows (12 rows of section 3) and 100,368 Road Trip accumulated rows,
  0 decisions differ (`tables/method_equality_car.json`, `method_equality_rtacc.json`).
- Regenerated after the review (design_changes_review.md finding 1): the row `kgl_ours_uf3` and the entry
  `kgl/ours_uf` of `tables/car.json` had been made with the object counts of the accumulated row (the single-scan
  re-run file was missing at that time; 2,409 found, wrong). Both were made again from the single-scan re-run
  (2,465 found; section 3 has always shown the corrected row). Then every row and table of `data/work/demos/final_f`
  was made again with a check that stops on a re-run file that does not cover every answered query with the stored
  count and lead (`ff_table.check_rerun`): all 12 car rows and both Road Trip tables pass (answered = re-run = equal s
  = equal g, 0 queries without an object count, 0 without a map statistic). The Road Trip tables are per direction
  only (the line "all" of the first pass is gone).
- Run times are not reported: about ten agents shared the GPU and the processor while these rows ran, so the run
  times of these rows are not clean.

## 3. Car test sets

Entries: found / near / wrong / refused among the own queries; control answers of the control queries.

| Set | Row | own queries | control queries | frozen design | control answers | + F | control answers | found lost to F |
|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | single | 7,135 | 7,135 | 2,466 / 0 / 0 / 4,669 | 0 | 2,465 / 0 / 0 / 4,670 | 0 | 1 (0.04 %) |
| KITTI global localisation | accumulated | 7,135 | 7,135 | 2,709 / 14 / 0 / 4,412 | 0 | 2,708 / 13 / 0 / 4,414 | 0 | 1 (0.04 %) |
| KITTI loop closure | single | 17,135 | 1,718 | 2,958 / 0 / 0 / 14,177 | 0 | 2,956 / 0 / 0 / 14,179 | 0 | 2 (0.07 %) |
| KITTI loop closure | accumulated | 17,135 | 1,718 | 3,282 / 15 / 1 / 13,837 | 0 | 3,282 / 15 / 0 / 13,838 | 0 | 0 |
| MulRan loop closure | single | 21,421 | 2,145 | 9,890 / 27 / 1 / 11,503 | 0 | 9,882 / 27 / 1 / 11,511 | 0 | 8 (0.08 %) |
| MulRan loop closure | accumulated | 21,421 | 2,145 | 10,057 / 121 / 0 / 11,243 | 0 | 10,035 / 121 / 0 / 11,265 | 0 | 22 (0.22 %) |
| MulRan across sessions | single | 8,140 | 815 | 2,886 / 3,422 / 0 / 1,832 | 0 | 2,881 / 3,408 / 0 / 1,851 | 0 | 5 (0.17 %) |
| MulRan across sessions | accumulated | 8,140 | 815 | 2,861 / 3,488 / 0 / 1,791 | 0 | 2,848 / 3,480 / 0 / 1,812 | 0 | 13 (0.45 %) |
| NCLT | single | 27,970 | 2,799 | 20,858 / 268 / 0 / 6,844 | 0 | 20,383 / 250 / 0 / 7,337 | 0 | 475 (2.28 %) |
| NCLT | accumulated | 27,970 | 2,799 | 22,105 / 1,567 / 0 / 4,298 | 0 | 21,814 / 1,526 / 0 / 4,630 | 0 | 291 (1.32 %) |
| MulRan Sejong | single | 18,235 | 2,146 | 9,579 / 1,942 / 0 / 6,714 | 0 | 9,555 / 1,934 / 0 / 6,746 | 0 | 24 (0.25 %) |
| MulRan Sejong | accumulated | 18,235 | 2,146 | 10,413 / 2,107 / 0 / 5,715 | 0 | 10,402 / 2,103 / 0 / 5,730 | 0 | 11 (0.11 %) |

The frozen-design columns reproduce [paper_tables.md](paper_tables.md). The single-scan rows of KITTI loop closure,
MulRan across sessions, NCLT and the Road Trip equal the audit's offline result (fp_audit.md section 7).

- F removes the false answer of KITTI loop closure, accumulated (08 / 913, 68 m, the same road driven in the opposite
  direction; S 3.61, G 3.95, O 0.61, F 3.18).
- F does not remove the false answer of MulRan loop closure, single scan (DCC03 / 2795, 197 m; F 3.73).
- Price: 0-0.45 % of the found answers on five sets; NCLT 2.3 % (single) and 1.3 % (accumulated). NCLT scans hold few
  objects, so right answers there rest on corners more often.

## 4. Out-of-map and control lines of calibration.md (rate 1e-3)

False answers k of n queries. "Before": calibration.md section 1 and 2 (frozen design, stored odometry).

| Line | n | before | + F | which remain |
|---|---|---|---|---|
| Car control (six sets), single | 16,758 | 0 | 0 | - |
| Car outside the map (six sets), single | 26,916 | 1 | 1 | MulRan DCC03 / 2795 |
| Road Trip city route, more than 200 m from the map, single | 10,066 | 9 | **0** | - |
| Road Trip city route, more than 200 m, accumulated (stored odometry / A odometry) | 10,066 | 6 / 5 (A, two tests) | **0** (A) | - |
| Road Trip farm on the freeway map, more than 200 m | 5,448 | 0 | 0 | - |
| Joint maps without the own map, development / test | 6,000 / 15,000 | 0 / 0 | 0 / 0 | - |
| Car control and car outside the map, accumulated | 16,758 / 13,645 | 0 / 0 | 0 / 0 | - |
| Hard out-of-map queries, six car sets (statistics A) | 12,000 | 6 | **5** | NCLT 3, MulRan KAIST03 2 |
| Hard out-of-map queries, Road Trip, five routes | 5,000 | 1 | 1 | loop 2025-08-06 |

Lines with 0 before stay 0: F only removes answers. The hard queries (calibration.md section 2: a query with its place
in the map, the hypotheses within 30 m of the truth dropped) ran again with the object count (`ff_hard.py`; the 50
hypotheses equal the stored ones):

| Set | Query | Answer to truth (m) | S | G | O | F | + F |
|---|---|---|---|---|---|---|---|
| MulRan loop closure | KAIST03 / 5958 | 40.8 | 3.28 | 4.17 | 2.08 | 4.24 | answered |
| MulRan loop closure | KAIST03 / 8319 | 40.5 | 3.08 | 4.22 | 1.76 | 3.76 | answered |
| NCLT | 2012-02-04 / 17827 | 30.8 | 3.13 | 3.70 | 0.10 | 2.30 | refused |
| NCLT | 2012-03-17 / 17136 | 40.9 | 5.65 | 6.29 | 1.72 | 6.12 | answered |
| NCLT | 2012-03-17 / 17181 | 36.4 | 4.20 | 3.54 | 0.95 | 4.04 | answered |
| NCLT | 2012-09-28 / 16310 | 45.3 | 4.22 | 5.18 | 1.24 | 4.33 | answered |
| Road Trip loop 2025-08-06 | 2025-08-06-10-48 / 458 | 34.8 | 3.59 | 6.22 | 4.22 | 6.53 | answered |

These are poses 31-45 m along the same road, just past the 30 m hole; objects agree there as well, so F does not see
them (calibration.md: on rebuilt maps 6 of the 7 fall below the levels anyway).

## 5. Boreas Road Trip

Per route and direction; never one total. Development routes marked "dev".

**Single scan** (found / near / wrong / refused):

| Route | Direction | queries | frozen design | + F | found lost to F |
|---|---|---|---|---|---|
| short road (dev) | same | 1,343 | 775 / 0 / 0 / 568 | 775 / 0 / 0 / 568 | 0 |
| short road (dev) | opposite | 1,545 | 628 / 1 / 1 / 915 | 626 / 0 / 0 / 919 | 2 |
| city route (dev) | same | 28,348 | 20,520 / 6 / 8 / 7,814 | 20,510 / 3 / 0 / 7,835 | 10 |
| city route (dev) | opposite | 7,797 | 2,612 / 0 / 1 / 5,184 | 2,611 / 0 / 0 / 5,186 | 1 |
| loop 2024-12-04 | same | 7,626 | 4,849 / 0 / 0 / 2,777 | 4,849 / 0 / 0 / 2,777 | 0 |
| loop 2024-12-04 | opposite | 1 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 0 |
| farm | same | 17,261 | 13,688 / 0 / 0 / 3,573 | 13,685 / 0 / 0 / 3,576 | 3 |
| farm | opposite | 24 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 0 |
| freeway | same | 9,466 | 8,932 / 0 / 0 / 534 | 8,932 / 0 / 0 / 534 | 0 |
| freeway | opposite | 9,430 | 1,568 / 0 / 0 / 7,862 | 1,564 / 0 / 0 / 7,866 | 4 |
| loop 2025-07-18 | same | 11,189 | 9,108 / 1,404 / 0 / 677 | 9,107 / 1,404 / 0 / 678 | 1 |
| loop 2025-08-06 | same | 9,510 | 8,311 / 1,153 / 0 / 46 | 8,311 / 1,153 / 0 / 46 | 0 |
| loop 2025-08-06 | opposite | 48 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 0 |

**Accumulated query** (found / near / wrong / refused). Frozen design = stored row (stored odometry); then the A
odometry with two tests (the effect of repair A alone) and with three tests (the effect of F on top). Loop 2025-08-06:
6 of 6 drives (2026-12-26: drives 2025-08-06-11-32 and 2025-08-06-12-20 added when their A odometry was complete,
`scripts/final_f/chain_rt0806.sh`; the four earlier drives run again give their stored rows exactly, 0 of 6,338 rows
differ in s, g, o, S, G, F or label). On 4 of 6 drives the row was same 5,581 / 729 / 0 / 3, 5,551 / 762 / 0 / 0,
5,551 / 762 / 0 / 0 and opposite 21 / 4 / 0 / 0 in all three columns (25 queries).

| Route | Direction | queries | frozen design | A odometry, two tests | A odometry + F | found lost to F |
|---|---|---|---|---|---|---|
| short road (dev) | same | 1,343 | 785 / 5 / 0 / 553 | 800 / 5 / 0 / 538 | 800 / 5 / 0 / 538 | 0 |
| short road (dev) | opposite | 1,545 | 647 / 0 / 0 / 898 | 665 / 0 / 0 / 880 | 665 / 0 / 0 / 880 | 0 |
| city route (dev) | same | 28,348 | 21,984 / 8 / 5 / 6,351 | 21,983 / 5 / 5 / 6,355 | 21,982 / 5 / 0 / 6,361 | 1 |
| city route (dev) | opposite | 7,797 | 3,107 / 1 / 1 / 4,688 | 3,109 / 2 / 0 / 4,686 | 3,109 / 2 / 0 / 4,686 | 0 |
| loop 2024-12-04 | same | 7,626 | 4,732 / 328 / 2 / 2,564 | 5,141 / 26 / 0 / 2,459 | 5,141 / 26 / 0 / 2,459 | 0 |
| loop 2024-12-04 | opposite | 1 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 0 |
| farm | same | 17,261 | 12,996 / 70 / 0 / 4,195 | 13,928 / 28 / 0 / 3,305 | 13,925 / 28 / 0 / 3,308 | 3 |
| farm | opposite | 24 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 24 / 0 / 0 / 0 | 0 |
| freeway | same | 9,466 | 8,843 / 518 / 0 / 105 | 9,354 / 34 / 0 / 78 | 9,354 / 34 / 0 / 78 | 0 |
| freeway | opposite | 9,430 | 3,631 / 23 / 0 / 5,776 | 3,943 / 4 / 0 / 5,483 | 3,941 / 4 / 0 / 5,485 | 2 |
| loop 2025-07-18 | same | 11,189 | 9,290 / 1,516 / 0 / 383 | 9,348 / 1,506 / 0 / 335 | 9,348 / 1,506 / 0 / 335 | 0 |
| loop 2025-08-06 | same | 9,510 | 8,338 / 1,156 / 0 / 16 | 8,302 / 1,201 / 0 / 7 | 8,302 / 1,201 / 0 / 7 | 0 |
| loop 2025-08-06 | opposite | 48 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 44 / 4 / 0 / 0 | 0 |

- Single scan: F removes all 10 false answers of the table (9 city route, out of the map: 8 same and 1 opposite
  direction; 1 short road, opposite direction), at the price of 13 found answers on the city route and the short road
  (city route 10 + 1, short road 2) and 8 on the locked routes (farm 3, freeway opposite 4, loop 2025-07-18 1)
  (corrected 2026-12-25, wrong and found columns of the table above; was: "all 11 false answers"; the split and the
  price were right).
- Accumulated: repair A removes the 2 false answers of loop 2024-12-04 (they become found) and most near answers
  (freeway 541 to 38, loop 2024-12-04 328 to 26, farm 70 to 28); it adds found answers (farm +932, freeway +823, loop
  2024-12-04 +409). With A, 5 false answers remain on the city route (all more than 580 m from the map); F removes all
  5 at a price of 1 found answer. On the locked routes F costs 5 of about 50,000 found answers (was "about 47,000"
  with 4 of 6 drives of loop 2025-08-06).
- Loop 2025-08-06 with A, 6 of 6 drives: found 8,382 to 8,346 and near 1,160 to 1,205 (repair A moves about 40
  answers from found to near there, and 9 refused queries get an answer; F changes nothing). The two added drives,
  same direction: 2025-08-06-11-32 1,155 / 424 / 0 / 5 (stored) to 1,151 / 430 / 0 / 3 (A, both rules), 2025-08-06-12-20
  1,602 / 3 / 0 / 8 to 1,600 / 9 / 0 / 4; opposite 18 and 5 queries, all found in every column. Was (4 drives): found
  5,602 to 5,572, near 733 to 766.

## 6. Every false answer that remains

| Set | Row | Query | Answer to truth (m) | S | G | F | Cause (audit) |
|---|---|---|---|---|---|---|---|
| MulRan loop closure | single scan | DCC03 / 2795 | 197.4 | 3.40 | 3.25 | 3.73 | first visit, no right answer in the map; two roadside lines of trees and buildings fit another road, objects (trees) agree too (fp_audit.md 10.2) |
| Hard out-of-map queries (calibration line, not a test-set row) | single scan | 5 car + 1 Road Trip, table of section 4 | 31-45 | 3.08-5.65 | 3.54-6.29 | 3.76-6.53 | pose just past the 30 m hole on the same road (calibration.md section 2) |

No other false answer remains in any row of sections 3 and 5. Of the 20 stored false answers of the frozen design
(fp_audit.md section 2), two readings (corrected 2026-12-25, docs/proof/critique_checks.md check 1, table 1.5
and "Counts that differ"; was: only reading 2, written as "F removes 14"):
1. **Stored odometry for every row: F removes 17 of 20** (rows 2-18; F of rows 2-18 is 2.14-3.41, below 3.7);
   3 remain: row 1 (F 3.73) and rows 19-20 (F 20.0 and 23.6, no level of F removes them).
2. **A odometry for the accumulated Road Trip rows 13-20: F removes 14** (rows 2-12 and the city-route rows 14, 17,
   18, which stay false answers with the A odometry and two tests); rows 13, 15, 16 are refused by the two tests
   already with the A odometry (removed by repair A, not counted for F) and rows 19-20 become found answers; 1
   remains (row 1).

Both counts hold; they differ only in the odometry of rows 13-18. The A odometry gives 2 new false answers with two tests (city route 2024-12-03-13-34 / 4132 at 600 m from the map, F 3.59; 2024-12-10-12-07 / 6029 at 1,584 m, F 2.38); F removes both.

## 7. What F is: a fixed third threshold

- **F is a fixed third threshold**, chosen on development data as the largest development false answer plus 0.3:
  the largest F of a development false answer that passes S and G is 3.41 (city route 2024-12-03-13-13 / 861); the
  level is 3.41 + 0.3, rounded to 3.7 (fp_audit.md section 6; `data/work/demos/fp_audit/choice.json`, 2026-12-23
  12:51; data of the choice: KITTI, MulRan across sessions and NCLT development sequences, city route, short road).
  It was not moved here. The Fisher form would give a rate only if the count and the object count were independent
  at wrong places; they are not (next point), so no rate is claimed.
- Measured share of map views that pass: on the map views of 11 car maps (23,525 views) F >= 3 is reached by 59 views,
  against 23.5 at the nominal level and 16.6 with the object count permuted between the views of a map (independence
  with the same marginals): the dependence raises the count about 3.5 times
  ([proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md) statement 7a; Spearman of count and object
  count up to 0.68, above 0.2 on 6 of 11 maps, [tail_diagnostics.md](tail_diagnostics.md) 7.5). F >= 3.7 alone: 17
  views (7.2e-4). All three tests: 8 views (NCLT 7 of 3,549 views, 2.0e-3).
- On the development data F removes 16 of 16 false answers of the two-test rule. This holds by construction (level
  and form of the test were chosen on these answers; 15 of them are on the city route). The 0 of 10,066 out-of-map
  city-route queries are development data as well.
- **On data not used for the choice** the two-test rule has 4 false answers (stored odometry):

| False answer of the two-test rule | F | with F |
|---|---|---|
| KITTI loop closure, accumulated, 08 / 913 | 3.18 | removed |
| MulRan loop closure, single scan, DCC03 / 2795 | 3.73 | stays (0.03 above the level) |
| Road Trip loop 2024-12-04, accumulated, 2 answers | 20, 24 | stay with the stored odometry; with repair A both become found answers (removed by repair A, not by F) |

  F removes 1 of 4. Its cost on these data, in found answers: single scan 0.04 % (KITTI global), 0.07 % (KITTI loop
  closure), 0.08 % (MulRan loop closure), 0.17 % (MulRan across sessions), 2.28 % (NCLT), 0.25 % (Sejong);
  accumulated 0.04 %, 0 %, 0.22 %, 0.45 %, 1.32 %, 0.11 % in the same order; locked Road Trip routes 5 of about
  50,000 (accumulated; about 47,000 before the last 2 drives of loop 2025-08-06) and 8 (single scan). (The car test sets of section 3 hold no development drive. The development
  numbers come from the separate development drives of the audit (MulRan Riverside03 against Riverside01; NCLT
  2012-05-26 and 2012-08-20), single scan: MulRan across sessions 1,530 to 1,391, 9.1 %; NCLT 8,127 to 7,892,
  2.9 %. Corrected 2026-12-25, docs/proof/critique_checks.md check 1, "Counts that differ", and
  docs/proof/numbers.md section 2; was: "The car sets mix development and locked sequences: section 3 counts all
  their test queries; on the development part alone ...".)
- In the forests every landmark is an object, so o = s and F >= 3.7 holds whenever S >= 2.4: F has no effect there.

## 7a. Sensitivity of the level of F

(Added 2026-12-25, from docs/proof/critique_checks.md check 1, tables 1.2-1.7 and "Reading". Sweep of the level
from 3.0 to 4.5 with S and G fixed at 3, on the stored rows.)

- **F of each false answer on locked data.** Test-set rows: KITTI loop closure 08 / 913 (accumulated) F 3.18, 0.52
  below the level (removed); MulRan DCC03 / 2795 (single scan) F 3.73, 0.03 above the level (remains). Hard
  out-of-map queries: car 2.30 (removed), 3.76, 4.04, 4.24, 4.33, 6.12 (remain); Road Trip 6.53 (remains).
- **Cost of a level of 3.8.** It removes DCC03 / 2795 (and the hard car query with F 3.76). Its price against 3.7, in
  found answers on locked data: NCLT 104 single scan (475 to 579 lost) and 58 accumulated; Sejong 17 single scan and
  13 accumulated; 8 on the other car rows; 3 on the locked Road Trip routes.
- **Margin with the A odometry.** The level is the largest development false answer plus 0.3 (3.41 + 0.3, section 7).
  With the A odometry, which came after the choice, the largest development false answer has F 3.59 (city route
  2024-12-03-13-34 / 4132, 600 m from the map). So the margin to the level 3.7 is 0.11, not 0.3. The level was fixed
  before the A rows existed and is not moved.

## 8. Accumulated car rows with repair A (+ F + repair A)

State (2026-12-26): all six car sets done. MulRan loop closure and Sejong: chain `scripts/final_f/chain_odoA_mulran.sh`
(ended 2026-12-26 06:47).

KITTI rows (found / near / wrong / refused among the own queries; control answers of the control queries). Stored
odometry: section 3. Repair A: `ff_table.py odoa --sets kgl,klc` (`data/work/demos/final_f/tables/odoa.json`, rows
`rows/<set>_ours_ufa3_odoA.parquet`); refused = own queries - found - near - wrong.

| Set | own queries | control queries | stored odometry, two tests | stored odometry + F | repair A, two tests | repair A + F | control answers (A, both rules) |
|---|---|---|---|---|---|---|---|
| KITTI global localisation | 7,135 | 7,135 | 2,709 / 14 / 0 / 4,412 | 2,708 / 13 / 0 / 4,414 | 2,710 / 11 / 0 / 4,414 | 2,708 / 10 / 0 / 4,417 | 0 of 7,135 |
| KITTI loop closure | 16,135 run again (of 17,135) | 1,718 | 3,282 / 15 / 1 / 13,837 (of 17,135) | 3,282 / 15 / 0 / 13,838 (of 17,135) | 3,269 / 15 / 1 / 12,850 | 3,269 / 15 / 0 / 12,851 | 0 of 1,718 |
| NCLT | 27,970 | 2,799 | 22,105 / 1,567 / 0 / 4,298 | 21,814 / 1,526 / 0 / 4,630 | 23,638 / 1,156 / 0 / 3,176 | 23,443 / 1,132 / 0 / 3,395 | 0 of 2,799 |
| MulRan across sessions | 8,140 | 815 | 2,861 / 3,488 / 0 / 1,791 | 2,848 / 3,480 / 0 / 1,812 | 2,934 / 3,515 / 0 / 1,691 | 2,921 / 3,508 / 0 / 1,711 | 0 of 815 |
| MulRan loop closure | 19,219 run again (of 21,421) | 2,145 | 10,057 / 121 / 0 / 11,243 (of 21,421) | 10,035 / 121 / 0 / 11,265 (of 21,421) | 10,105 / 120 / 0 / 8,994 | 10,081 / 120 / 0 / 9,018 | 0 of 2,145 |
| MulRan Sejong | 18,235 | 2,146 | 10,413 / 2,107 / 0 / 5,715 | 10,402 / 2,103 / 0 / 5,730 | 10,710 / 2,155 / 0 / 5,370 | 10,698 / 2,148 / 0 / 5,389 | 0 of 2,146 |

- KITTI loop closure: `not_run` = 1,000 own queries (frames 0-199 of each of the 5 sequences, 200 each); the 1,718
  control queries are run again (see the control-query bullets below). These 1,000 have no answer in the stored row (S = 0, label `none` with two and three tests),
  so on all 17,135 own queries the repair-A refused counts are 13,850 (two tests) and 13,851 (+ F).
- The one wrong answer of KITTI loop closure with repair A and two tests is the stored one, 08 / 913 (68.2 m). With
  repair A its scores are S 3.70, G 3.88, F 3.51 (stored odometry: S 3.61, G 3.95, F 3.18); F removes it (0.19 below
  the level 3.7).
- Repair A against the stored odometry, two tests: KITTI global +1 found, -3 near; KITTI loop closure -13 found, same
  near and wrong. With F: KITTI global equal found (2,708), 3 fewer near.
- NCLT and MulRan across sessions (`ff_table.py odoa --sets nclt` and `--sets mxs`; every stored query run again,
  not_run 0): repair A against the stored odometry, two tests: NCLT +1,533 found (22,105 to 23,638), -411 near;
  MulRan across sessions +73 found, +27 near. With F: NCLT +1,629 found, MulRan across sessions +73. No wrong answer
  and no control answer in any column. NCLT per session, found with two tests, stored to A: 2012-02-04 4,483 to 4,640;
  2012-03-17 4,622 to 4,813; 2012-06-15 2,732 to 2,981; 2012-09-28 3,863 to 4,129; 2012-11-16 2,919 to 3,094;
  2013-02-23 3,486 to 3,981. MulRan across sessions is scored against the stored truth (corrected truth:
  proof/truth_corrected.md).
- NCLT control map (KITTI 00): there is no map-only file of the third test for it (`src_f3_accr/nclt` holds the own
  map only). The two tests refuse all 2,799 control queries; F only removes answers, so they stay refused with three
  tests. `ff_table.py odoa` keeps such rows refused and raises if one of them is answered by the two tests.
- Time ratio of the NCLT and MulRan odometry steps (`odo_ratio/nclt_all.json`, `mxs_all.json`): 135,911 steps over the
  6 NCLT sessions and 15,570 over DCC02 and Riverside02, none above 3 or below 1/3.
- MulRan loop closure and Sejong (`ff_table.py odoa --sets mlc` and `--sets sejong`): repair A against the stored
  odometry, two tests: MulRan loop closure +48 found (10,057 to 10,105), -1 near; Sejong +297 found (10,413 to
  10,710), +48 near. With F: MulRan loop closure +46 found (10,035 to 10,081), -1 near; Sejong +296 found (10,402 to
  10,698), +45 near. No wrong answer in any column. Both sets are scored against the stored truth (corrected truth:
  proof/truth_corrected.md).
- MulRan loop closure: `not_run` = 2,202 own queries (frames 0-999 of each of the 5 sequences: DCC03 481, KAIST01 503,
  KAIST02 489, KAIST03 487, Riverside02 242); the 2,145 control queries are run again. These 2,202 have no map and no answer
  in the stored row (no estimate, label `none` with two and three tests), so on all 21,421 own queries the repair-A
  refused counts are 11,196 (two tests) and 11,220 (+ F). Until 2026-12-26 `ff_table.py odoa` counted the 2,145
  control queries twice (kept + not_run = 25,711): `u_test_eval.frames` reads the frame of `lc_eval.control_run` for
  MulRan loop closure but does not use it (the controls come from `xs_eval.load`). That frame is no longer counted;
  now kept + not_run = 21,364 + 2,202 = 23,566 = the stored row.
- Sejong: the A run holds the 18,235 own queries and the 2,146 control queries (1,824 of Sejong02 on the map DCC01,
  322 of DCC02 on the map Sejong01); `not_run` 0. The frame of the row is that of
  `rows.ours_sejong` (`sejong_eval.rows`, pose errors by `xs_eval.score_rows`, decision `map_null.decide_rows` with the
  map-only file of the part's map, modes `final_accrw` and `f3_accrw`; `ff_table.odoa_sejong`). Both control maps
  have a map-only file of the third test. Check of the code: fed with the stored engine outputs (`ff_table.py odoa
  --stored --sets sejong`; object counts of the answered queries from `q/sejong_ours_ufa.jsonl`) it gives the stored
  row of section 3: 10,413 / 2,107 / 0 / 5,715 (two tests), 10,402 / 2,103 / 0 / 5,730 (+ F), control answers 0 of
  2,146.
- Time ratio of the MulRan loop closure and Sejong odometry steps (`odo_ratio/mlc_all.json`, `sejong_all.json`):
  7,407 + 8,136 + 8,863 + 8,561 + 8,095 = 41,062 steps over DCC03, KAIST01, KAIST02, KAIST03, Riverside02 and 27,409
  over Sejong02, none above 3 or below 1/3.
- Control queries of KITTI loop closure, MulRan loop closure and Sejong (`ff.py queries --bench klc|mlc|sejong
  --method ours_ufa --all --controls --odo A`, chain `scripts/final_f/chain_ctl.sh`; `ff_table.py ctlcheck`,
  `tables/ctlcheck.json`): every stored control query on the map of the stored control run. KITTI loop closure: every
  10th frame against the last block map of the control sequence (built again, as `lc.py --kind control`), odometry of
  the whole drive (`kitti_lc/kf`). MulRan loop closure and Sejong: the fixed maps of `mulran_xs`, odometry
  `xs.odometry_at` (`mulran_xs/kf`). DCC03, KAIST01, KAIST02 and KAIST03 have no repair-A file there; their control
  queries read the whole-drive file of the loop-closure run (`mulran_lc/kf/<seq>/rel_a.npy`). The steps needed form
  one chain from step 1, so both forms give the same steps (Riverside02: the two repair-A files are equal to the
  last bit).
- Check of the path (before the run with A): with the stored odometry the 6,009 control queries (1,718 + 2,145 +
  2,146) give the stored pick, count s, lead g and answer pose on every query (0 different, largest pose difference
  0), and 0 control answers with two and with three tests.
- Control answers with repair A: 0 of 1,718, 0 of 2,145 and 0 of 2,146, with two tests and with F. Largest values
  among the control queries, stored odometry against repair A: KITTI loop closure S 1.58 / 1.54, G 3.33 / 2.54, F
  2.20 / 2.05; MulRan loop closure S 1.66 / 1.70, G 2.35 / 2.21, F 1.32 / 1.57; Sejong S 1.06 / 0.87, G 1.79 / 2.82,
  F 1.14 / 1.11. No control query has S >= 3.
- Time ratio of the KITTI odometry steps (`data/work/demos/final_f/odo_ratio/kgl_all.json`): 4,539 + 4,659 + 2,759 +
  1,099 + 4,069 = 17,125 steps over sequences 00, 02, 05, 06, 08, none above 3 or below 1/3.

Method of the run (written before the results): The accumulated row runs again on every stored query (not only on the
answered ones: repair A can add answers) with repair A in its frozen form (`lc.odo_chain`, 20 neighbours, the form of
the 65 stored Road Trip A files; odo_fix.md 9.5), decided by the methods' rule with two and with three tests
(`ff.py odo/queries/lc --all --odo A`, `ff_table.py odoa`, chain `scripts/final_f/chain_odoA.sh`). Order: KITTI global
localisation and KITTI loop closure (same odometry files), then NCLT. The scans are read from the NAS at about 3 MB/s
(measured): the KITTI odometry (about 17,000 scans) takes about 3 h, the NCLT odometry (136,000 scans of 6 sessions)
about 6-10 h. Each odometry file records the steps with a time ratio above 3 or below 1/3 (`time_ratio`;
`tables/../odo_ratio.json`). The first run of KITTI loop closure, MulRan loop closure and Sejong covered the own queries only; their control
queries were run with repair A afterwards (`ff.py queries --controls`, bullets above). The table code was checked on the stored rows: fed with the stored engine outputs it gives the stored KITTI
global row (2,709 / 14 / 0 / 0). Run times of these rows will not be clean (other agents use the GPU).

## 9. Not run

- Road Trip farm on the freeway map, accumulated: not part of the stored rows.
- Forests and the 1,000 km map with F.

## 10. Calibrated third test (2026-12-29)

User decision of 2026-12-29, after the study [proof/f_from_map.md](proof/f_from_map.md) (variant V3): the third
test no longer compares F with the hand-set level 3.7. The sections above describe the design with the level 3.7
and stay as the record of that design.

**Decision.** Answer only if **S >= 3, G >= 3 and Fc >= 3**.

- F = -log10[q (1 - ln q)], q = P_b(s) P_o(o), as before (section 1).
- Fc = -log10 P_F(F). P_F is the tail model of `map_statistics` (empirical share below the 90 % value u, Lomax tail
  above u) fitted per map to F_v of the map's own views at their wrong pick: F_v = fisher(S_v, O_v), with
  S_v = -log10 P_b(b) and O_v = -log10 P_o(o_view) under the map's tail models of the views' count b and object count
  o_view. The same views give P_b, P_l, P_o and P_F.
- One value eps = 1e-3 for all three tests. There is no hand-set level. The level of F that a map implies is
  `level(P_F, eps)`; on the development maps it lies between 2.54 and 4.07 (f_from_map.md section 5).
- Score of a row for precision-recall sweeps: min(S, G, Fc) (`map_statistics.row_score`; column `sc` of
  `map_null.decide_rows` with the third test).

**Code** (`src/ellipse_recog/core/map_statistics.py`; engine change: decision only):

- `object_tail(views)` returns the tail model of o_view as before, and in addition the key `f`: the tail model of
  F_v over the views (`f_tail(views)`; 12 more bytes per map: u, sigma, m). `views` must carry `best` and `obj`, as
  the arrays of `view_statistics` / `map_null.bg` do.
- `decide_f(s, g, o, tail_best, tail_lead, tail_obj)` returns S, G, O, F, Fc and the answer (was: S, G, O, F and the
  answer). The constant `LEVEL_F` is removed. Scripts that reproduce rows of the old design use their own constant
  `LEVEL_F_HANDSET = 3.7` (`scripts/proof/f_from_map.py`, `hard_city.py`, `scripts/final_f/check_audit.py`,
  `ff_hard.py`).
- The rows of `map_null.decide_rows`, `ff_rt.py`, `ff_table.py` and `farm_check/farm_run.decide3` carry F and Fc.
- Unchanged: S, G, O, F, the count check, the lookup, the vote, the map-only step and the files it writes.

**In the engine (2026-12-30).** `map_statistics.MapStatistics` holds the statistics of one map and query mode
(files `map_statistics.npz`, `map_statistics_earlier.npz` in the map folder) and decides with `decide_f`;
`ours_gpu.localize` returns the answer (pose, score min(S, G, Fc)) or a refusal (no pose; S, G, Fc and the hypothesis
pose in `debug`), `localize_earlier` the query with earlier scans and `localize_union` the union rule (single scan
first). Equal to the scripts' decision on every development row (docs/boreas_log.md, 2026-12-30).

**Rules at the edges** (unchanged in spirit from section 1 and map_null.md section 17):

- A map with fewer views than `MIN_VIEWS` (accumulated query: `MIN_VIEWS_ACC`) gives no answer, as before.
- No object count: a map whose views carry no object count, or no view with both a count and an object count, has no
  tail of F. A query that passes S and G against such a map, or that passes S and G without its own object count,
  makes `decide_f` raise (class "no statistic"); it is never counted as refused by the third test.
- Forests (every landmark an object, o = s and o_view = b): no special case. F_v = fisher(S_v, S_v) and the rule is
  the same.

**Stored map statistics stay usable.** The tail of F is fitted at load time from the stored per-view values (`best`
and `obj` of the map-only files of modes `f3` and `f3_accr`, and the audit's view files). No map-only step and no
query has to run again.

**Checks.**

- The engine's decision equals variant V3 of the study row by row on every development row of the study
  (`scripts/proof/f_calibrated_check.py`): 116,900 rows, 0 differ; single scan 37,730 found / 2 false answers,
  accumulated Road Trip query (repair A) 26,556 / 0, as f_from_map.md section 4.1. S and Fc of the engine equal the
  study's values (largest difference 0.0).
- Regression (`data/work/cleanup/regress.py`, tag `fcal29_feat` against `mr29_mr`, the source of `devel` a638cd42):
  1,382 rows, 0 differ, largest numeric difference 0. The regression rows hold no object count and decide with two
  tests, so no answer flag changes there.
- Tests: `tests/test_third_test.py` and `tests/test_map_statistics.py` (no hand-set level; tail of F equals the tail
  model of F_v; Fc from that tail; decision just below and just above the map's level of F; S and G still needed; a
  missing tail of F raises; forest case).
