# Final design with the third test F: numbers on every set (2026-12-25)

Question: what does the third test F (adopted by the user on 2026-12-24) change on each data set, and which false
answers remain?

Status: car test sets (single scan and accumulated query, with controls), out-of-map and control lines of
[calibration.md](calibration.md), Road Trip single scan and accumulated query with repair A: done. Not done: Road
Trip loop 2025-08-06 accumulated on 2 of 6 drives (their A odometry was not ready), forests, the 1,000 km map, and the
accumulated car rows with repair A (section 8). Stored rows of the two-test design are not overwritten: the new rows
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
4 of 6 drives (07-05, 07-41, 08-35, 10-48); drives 2025-08-06-11-32 and 2025-08-06-12-20 are **pending** (no A
odometry when the runs were made); all three columns are on the same 4 drives.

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
| loop 2025-08-06 (4 of 6 drives) | same | 6,313 | 5,581 / 729 / 0 / 3 | 5,551 / 762 / 0 / 0 | 5,551 / 762 / 0 / 0 | 0 |
| loop 2025-08-06 (4 of 6 drives) | opposite | 25 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 21 / 4 / 0 / 0 | 0 |

- Single scan: F removes all 11 false answers (9 city route, out of the map; 1 short road; at the price of 13 found
  answers on the city route and the short road and 8 on the locked routes).
- Accumulated: repair A removes the 2 false answers of loop 2024-12-04 (they become found) and most near answers
  (freeway 541 to 38, loop 2024-12-04 328 to 26, farm 70 to 28); it adds found answers (farm +932, freeway +823, loop
  2024-12-04 +409). With A, 5 false answers remain on the city route (all more than 580 m from the map); F removes all
  5 at a price of 1 found answer. On the locked routes F costs 5 of about 47,000 found answers.
- Loop 2025-08-06 with A: found 5,602 to 5,572 and near 733 to 766 on the 4 drives (repair A moves 30 answers from
  found to near there; F changes nothing).

## 6. Every false answer that remains

| Set | Row | Query | Answer to truth (m) | S | G | F | Cause (audit) |
|---|---|---|---|---|---|---|---|
| MulRan loop closure | single scan | DCC03 / 2795 | 197.4 | 3.40 | 3.25 | 3.73 | first visit, no right answer in the map; two roadside lines of trees and buildings fit another road, objects (trees) agree too (fp_audit.md 10.2) |
| Hard out-of-map queries (calibration line, not a test-set row) | single scan | 5 car + 1 Road Trip, table of section 4 | 31-45 | 3.08-5.65 | 3.54-6.29 | 3.76-6.53 | pose just past the 30 m hole on the same road (calibration.md section 2) |

No other false answer remains in any row of sections 3 and 5. Of the 20 stored false answers of the frozen design
(fp_audit.md section 2): F removes 14 (rows 2-12 and the city-route rows 14, 17, 18, which stay false answers with the A odometry and two tests); with the A odometry rows 13, 15, 16 are refused by the two tests already and rows 19-20 become found answers; 1 remains (row 1). The A odometry gives 2 new false answers with two tests (city route 2024-12-03-13-34 / 4132 at 600 m from the map, F 3.59; 2024-12-10-12-07 / 6029 at 1,584 m, F 2.38); F removes both.

## 7. The level of F and its measured rate

- The level 3.7 was chosen on development data only (fp_audit.md section 6; `data/work/demos/fp_audit/choice.json`,
  2026-12-23 12:51): the largest F of a development false answer that passes S and G (3.41, city route) plus the frozen
  margin 0.3. It was not moved here.
- The level is not a rate. F assumes the count and the object count to be independent at wrong places. On the car
  maps they are positively correlated (Spearman up to 0.68; [tail_diagnostics.md](tail_diagnostics.md) section 7.5):
  on the map views of 11 maps (23,525 views), F >= 3 is reached by 59 views against 23.5 expected at the nominal level
  and 16.6 expected with the object count permuted between the views of a map (independence with the same marginals):
  dependence raises the count about 3.5 times ([proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md),
  statement 7a). F >= 3.7 alone: 17 views (7.2e-4 of the views; nominal 2e-4). On NCLT 7 of 3,549 views pass all three
  tests (2.0e-3).
- Because F is a third test after S and G, this does not raise the false-answer rate of the rule; it means the nominal
  level of F alone overstates its strength. On the out-of-map city-route queries the three tests together pass 0 of
  10,066 (single) and 0 of 10,066 (accumulated, A odometry).

## 8. Accumulated car rows with repair A (+ F + repair A)

Not run in this document. Repair A became the default of the accumulated query on every data set after these rows
ran (devel 14447c72). The car accumulated rows of section 3 use the stored odometry; the column "+ F + repair A" will
be added when that run is done.

## 9. Not run

- Road Trip loop 2025-08-06, accumulated: drives 2025-08-06-11-32 and 2025-08-06-12-20 (pending A odometry).
- Road Trip farm on the freeway map, accumulated: not part of the stored rows.
- Forests and the 1,000 km map with F.
- Accumulated car rows with repair A (section 8).
