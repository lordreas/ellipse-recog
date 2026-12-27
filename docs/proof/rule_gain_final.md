# What the map rule buys over one fixed pair of thresholds, on the final design (2026-12-26)

**Question** (simulated review, findings F11 and F2, analysis A1): the final design answers when the count and the
lead pass thresholds that each map gives from its own views. Does this rule do better than one fixed pair of raw
thresholds for all maps? And does the result hold with the rank form and with a tail fit on views that are farther
apart?

**Answer.** On the locked data the map rule gives fewer false answers than every fixed pair: 1 (single scan) and 3
(accumulated query), against 3 and 10 with the common pair and 10 and 11 with the family pairs. In found answers the result depends on the query type:

- Single scan: the map rule finds more. One common pair loses 23 % of the found answers on the six car sets
  (48,637 to 37,618) and on NCLT 47 %. A pair chosen on car development data alone loses 8 %.
- Accumulated query: the map rule finds 5 % fewer than the common fixed pair on the car sets (51,427 against 54,241; the car pair finds 54,503)
  and fewer on two locked Road Trip routes (farm, freeway opposite). That pair uses the lead only.
- Forests: one common pair answers no DigiForests query. A pair chosen on forest development data gives 5 wrong
  answers on the DigiForests test sessions; the map rule gives 0.

The count thresholds that the maps give spread by a factor of 1.8 to 4.6 inside one data set. No single pair fits them all.

This is an analysis of stored rows. Nothing of the method changed. No method ran again.

Code: `scripts/proof/rule_gain_final.py run`. Output (not in git): `data/work/demos/rule_gain_final/result.json`
and `tables.md`.

## 1. Terms

- **s, g.** The count of the picked hypothesis and its lead over the best other place more than 5 m away (raw
  engine outputs, stored per query).
- **Views.** The map-only step: every map keyframe runs as a query against its own map; hypotheses within 30 m are
  dropped; the best count b and the lead l of the first 5 remaining hypotheses are kept. Loop closure: the views of
  the block map and of the earlier block maps of the drive ([map_null.md](../map_null.md) sections 3, 13, 15).
- **Tail model.** Per statistic: u = 90 % value of the views, sigma = mean excess above u, m = views above u;
  P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u, rank share below u (`map_statistics.tail_model`, `tail_p`).
- **Rules.**
  - **(a) map rule** (as stored, two-test design): S = -log10 P_b(s) >= 3 and G = -log10 P_l(g) >= 3; a map with fewer
    than 20 views (single scan) or 100 views (accumulated query) gives no answer.
  - **(b) common pair**: answer if s > a and g > b, the same (a, b) on all maps. One pair for the single scan, one
    for the accumulated query. Chosen on the development data of all families (car, Road Trip, forest).
  - **(b') family pair**: the same, with one pair per family (car, Road Trip, forest), each chosen on the development
    data of that family. Joint maps use the car pair.
  - **(c) rank form**: p = (1 + views at or above x) / (V + 1) for s and for g, answer if both are <= 1e-3. A map with
    fewer than 999 views cannot answer ([calibration.md](../calibration.md) section 3).
  - **(d) thinned tail fit**: the tail model of (a) fitted on one view per 30 m of route. The views are taken in map
    order. A view is kept when the path from the last kept view is at least 30 m. The maps that may answer are the
    same as under (a).
- **Found / near / wrong.** Answer within 2 m and 5 deg of the truth / other answer within 15 m / answer more than
  15 m from the truth. **Control answer**: any answer to a query against the map of another place. Wrong and
  control answers are **false answers**.
- **Development data** ([final_design_f.md](../final_design_f.md) section 1, [map_null.md](../map_null.md)
  sections 14-15): KITTI loop closure development drives with control, MulRan loop closure Riverside03 with control,
  MulRan Riverside01 to Riverside03 with control, NCLT 2012-05-26 and 2012-08-20 with control, Road Trip short road
  and city route, Venman q04_m03, DigiForests C1 2023-10. Everything else is **locked**.
- **Direction** (Road Trip only): same or opposite heading to the map drive.

## 2. Method

- **Rows.** These are the stored rows of the two-test design, with the stored odometry for the accumulated query:
  - car test sets: `data/work/demos/final_f/rows/<set>_ours_uf3.parquet` and `_ours_ufa3.parquet` (columns s, g,
    acc, lab2), with the map key of every query from `fp_audit/frames.pkl`;
  - car development rows: `fp_audit/dev.pkl` (s, g, S, G and the label at the pick for every query);
  - Road Trip, single scan and accumulated query: `fp_audit/frames.pkl`;
  - forests: `f_forests_scale/forest/*.jsonl`, with the stored answers of `baseline_scale/forest_final`;
  - joint maps without the own map: `calibration/rows/joint.parquet` on the T9 disk.
- **Views.**
  - Car: the map-only files of modes `final` (single scan) and `final_accrw` (accumulated query), gathered as
    `map_null.bg` gathers them. The view positions come from the same files. Each map's views equal those of `bg`;
    the script checks this on every map.
  - Road Trip single scan: `fp_audit/obj/<map>_views.npz`.
  - Road Trip accumulated query: `final_f/rt_stats/<map>_f3_accrw.npz`, with the window exclusion.
  - Forests: `f_forests_scale/forest/mapstep`.
  - Joint maps: `scale_lookup/null/<set>_q256.npz`.
- **Choice of the pairs (b), (b').** The pool is every development query with an estimate. A query counts as found or
  false by its label at the pick (for car development rows, the stored label of `dev.pkl`). The script takes the pair
  with the most found answers and 0 false answers. The search is exact: for each lead threshold b (minus infinity, or
  the lead of a false row), a is set to the largest count of a false row with g > b. Ties go to the larger b. Nothing
  is chosen on locked data.
- **Car outside the map.** Own queries more than 50 m (single scan) or 120 m (accumulated query) from every map entry
  (`dmin` of the calibration rows). Answers more than 15 m from the truth count as false ([calibration.md](../calibration.md)
  section 1).
- The rules only change the decision. Every rule uses the same pick and pose for each query.

## 3. Check of rule (a)

Rule (a), computed again from the views, gives the stored decision on every row. It also gives the stored S and G
(largest difference 0.0) on every set except one control line:

- car test sets, single scan and accumulated query: 116,794 rows each (stored answers 54,297 and 58,740). Equal on
  all rows.
- car development rows: 38,834 rows per query type. Equal on all rows.
- Road Trip, 7 routes, both query types; forests (4 groups); joint maps: equal answers on all rows.
- Road Trip farm drives on the freeway map (control line): equal answers on all 5,755 rows. The S and G of the stored
  row differ by up to 0.06 and 0.36. The stored row of this line was scored with other views of the freeway map, which
  are not on disk. No answer changes.

## 4. The pairs

| Rule | Query | chosen on | pair (answer if s > a and g > b) | development: found at 0 false (answered rows, of them false) |
|---|---|---|---|---|
| (b) | single scan | car + Road Trip + forest development | a = 49.0, b = 42.0 | 33,071 (76,654, 32,410) |
| (b') | single scan | car development | a = 41.75, b = 28.5 | 11,126 (36,554, 18,603) |
| (b') | single scan | Road Trip development | a = 49.0, b = 42.0 | 24,043 (39,033, 13,758) |
| (b') | single scan | forest development | a = 6.5, b = 1.125 | 994 (1,067, 49) |
| (b) | accumulated | car + Road Trip development | no count threshold, b = 45.375 | 41,222 (75,587, 29,348) |
| (b') | accumulated | car development | no count threshold, b = 44.25 | 14,762 (36,554, 17,098) |
| (b') | accumulated | Road Trip development | no count threshold, b = 45.375 | 26,542 (39,033, 12,250) |

The common pair of the single scan is the Road Trip pair: the city route holds the false answers with the largest
counts. For the accumulated query the best pair has no count threshold; it is a test of the lead alone. On the
development data the map rule finds 13,331 (single scan, car) and 14,168 (accumulated, car).

## 5. Car test sets

Found / near / wrong / control answers; own queries and control queries as in [final_design_f.md](../final_design_f.md)
section 3.

**Single scan**

| Set | (a) map rule | (b) common pair | (b') car pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|
| KITTI global localisation | 2,466 / 0 / 0 / 0 | 2,458 / 0 / 0 / 0 | 2,511 / 0 / **1** / 0 | 263 / 0 / 0 / 0 | 2,449 / 0 / 0 / 0 |
| KITTI loop closure | 2,958 / 0 / 0 / 0 | 2,973 / 0 / 0 / 0 | 3,045 / 0 / **1** / 0 | 994 / 0 / 0 / 0 | 2,665 / 0 / 0 / 0 |
| MulRan loop closure | 9,890 / 27 / **1** / 0 | 9,662 / 27 / 0 / 0 | 9,867 / 27 / 0 / 0 | 7,713 / 27 / 0 / 0 | 9,831 / 27 / 0 / 0 |
| MulRan across sessions | 2,886 / 3,422 / 0 / 0 | 2,848 / 3,404 / 0 / 0 | 2,983 / 3,528 / 0 / 0 | 2,937 / 3,498 / 0 / 0 | 2,797 / 3,401 / 0 / 0 |
| NCLT | 20,858 / 268 / 0 / 0 | 11,053 / 100 / 0 / 0 | 15,349 / 148 / 0 / 0 | 17,939 / 197 / 0 / 0 | 21,172 / 277 / **1** / 0 |
| MulRan Sejong | 9,579 / 1,942 / 0 / 0 | 8,624 / 1,906 / 0 / 0 | 11,138 / 2,167 / 0 / 0 | 10,466 / 2,083 / 0 / 0 | 8,943 / 1,820 / 0 / 0 |
| **found, six sets** | **48,637** | 37,618 (-22.7 %) | 44,893 (-7.7 %) | 40,312 (-17.1 %) | 47,857 (-1.6 %) |
| **false answers** | 1 | 0 | 2 | 0 | 1 |

**Accumulated query (stored odometry)**

| Set | (a) map rule | (b) common pair | (b') car pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|
| KITTI global localisation | 2,709 / 14 / 0 / 0 | 2,795 / 15 / 0 / 0 | 2,798 / 15 / 0 / 0 | 300 / 11 / 0 / 0 | 2,441 / 12 / **1** / 0 |
| KITTI loop closure | 3,282 / 15 / **1** / 0 | 3,623 / 16 / 0 / 0 | 3,630 / 16 / **1** / 0 | 1,047 / 13 / 0 / 0 | 2,940 / 13 / 0 / 0 |
| MulRan loop closure | 10,057 / 121 / 0 / 0 | 10,295 / 155 / 0 / 0 | 10,308 / 156 / 0 / 0 | 7,872 / 123 / 0 / 0 | 10,013 / 112 / 0 / 0 |
| MulRan across sessions | 2,861 / 3,488 / 0 / 0 | 3,282 / 3,786 / 0 / 0 | 3,291 / 3,787 / 0 / 0 | 2,987 / 3,578 / 0 / 0 | 2,857 / 3,454 / 0 / 0 |
| NCLT | 22,105 / 1,567 / 0 / 0 | 20,546 / 1,426 / 0 / 0 | 20,729 / 1,448 / 0 / 0 | 21,732 / 1,516 / 0 / 0 | 21,975 / 1,548 / 0 / 0 |
| MulRan Sejong | 10,413 / 2,107 / 0 / 0 | 13,700 / 2,541 / **2** / 0 | 13,747 / 2,555 / **2** / 0 | 11,139 / 2,250 / 0 / 0 | 10,107 / 2,029 / 0 / 0 |
| **found, six sets** | **51,427** | 54,241 (+5.5 %) | 54,503 (+6.0 %) | 45,077 (-12.3 %) | 50,333 (-2.1 %) |
| **false answers** | 1 | 2 | 3 | 0 | 1 |

- Single scan: the common pair loses most on NCLT (-47 %). There, the own map's count threshold is 27.0 and the lead
  threshold 16.1 (section 8), far below the pair 49 / 42. The car pair loses less (-8 %), but it gives 2 wrong answers
  on KITTI.
- Accumulated query: the lead-only pair finds 2,814 more (5.5 %), most of them on Sejong (+3,287) and MulRan across
  sessions (+421). It loses 1,559 on NCLT and gives 2 wrong answers on Sejong.
- The rank form loses most on KITTI: 4 of the 5 KITTI global-localisation maps and most block maps have fewer than
  999 views (section 7). It has no false answer on the car sets.
- The thinned fit changes the found answers by -1.6 % and -2.1 %. It adds a wrong answer on NCLT (single scan) and on
  KITTI global localisation (accumulated query). It removes those of MulRan loop closure (single scan) and KITTI loop
  closure (accumulated query).

## 6. Road Trip, per route and direction

Found / near / wrong. (b') equals (b) on the Road Trip: the Road Trip pair is the common pair. "dev" marks the
development routes: there the pairs have 0 false answers by construction.

**Single scan**

| Route | Direction | queries | (a) map rule | (b) common pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|---|
| short road (dev) | same | 1,343 | 775 / 0 / 0 | 774 / 0 / 0 | 0 / 0 / 0 | 775 / 0 / 0 |
| short road (dev) | opposite | 1,545 | 628 / 1 / 1 | 619 / 2 / 0 | 0 / 0 / 0 | 628 / 1 / 1 |
| city route (dev) | same | 28,348 | 20,520 / 6 / 8 | 20,133 / 0 / 0 | 20,469 / 5 / 3 | 20,565 / 10 / 8 |
| city route (dev) | opposite | 7,797 | 2,612 / 0 / 1 | 2,517 / 0 / 0 | 2,591 / 0 / 1 | 2,622 / 0 / 5 |
| loop 2024-12-04 | same | 7,626 | 4,849 / 0 / 0 | 4,832 / 0 / 0 | 4,893 / 0 / 0 | 4,870 / 0 / 0 |
| loop 2024-12-04 | opposite | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| farm | same | 17,261 | 13,688 / 0 / 0 | 15,777 / 0 / 0 | 14,494 / 0 / 0 | 13,771 / 0 / 0 |
| farm | opposite | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| freeway | same | 9,466 | 8,932 / 0 / 0 | 9,224 / 0 / **2** | 8,906 / 0 / 0 | 8,993 / 0 / 0 |
| freeway | opposite | 9,430 | 1,568 / 0 / 0 | 2,891 / 0 / **1** | 1,534 / 0 / 0 | 1,659 / 0 / 0 |
| loop 2025-07-18 | same | 11,189 | 9,108 / 1,404 / 0 | 9,148 / 1,431 / 0 | 9,131 / 1,415 / 0 | 9,106 / 1,404 / 0 |
| loop 2025-08-06 | same | 9,510 | 8,311 / 1,153 / 0 | 8,319 / 1,155 / 0 | 8,299 / 1,149 / 0 | 8,316 / 1,153 / 0 |
| loop 2025-08-06 | opposite | 48 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 |

**Accumulated query (stored odometry)**

| Route | Direction | queries | (a) map rule | (b) common pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|---|
| short road (dev) | same | 1,343 | 785 / 5 / 0 | 791 / 5 / 0 | 0 / 0 / 0 | 780 / 5 / 0 |
| short road (dev) | opposite | 1,545 | 647 / 0 / 0 | 709 / 3 / 0 | 0 / 0 / 0 | 645 / 0 / 0 |
| city route (dev) | same | 28,348 | 21,984 / 8 / 5 | 21,963 / 8 / 0 | 21,984 / 8 / 4 | 21,985 / 8 / 11 |
| city route (dev) | opposite | 7,797 | 3,107 / 1 / 1 | 3,079 / 1 / 0 | 3,107 / 1 / 1 | 3,111 / 1 / 1 |
| loop 2024-12-04 | same | 7,626 | 4,732 / 328 / **2** | 4,852 / 335 / **6** | 4,721 / 329 / **2** | 4,712 / 327 / **2** |
| loop 2024-12-04 | opposite | 1 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| farm | same | 17,261 | 12,996 / 70 / 0 | 15,826 / 375 / 0 | 14,061 / 146 / 0 | 12,553 / 54 / 0 |
| farm | opposite | 24 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 | 24 / 0 / 0 |
| freeway | same | 9,466 | 8,843 / 518 / 0 | 8,877 / 523 / 0 | 8,844 / 517 / 0 | 8,838 / 516 / 0 |
| freeway | opposite | 9,430 | 3,631 / 23 / 0 | 6,245 / 317 / **2** | 3,968 / 42 / 0 | 3,389 / 18 / 0 |
| loop 2025-07-18 | same | 11,189 | 9,290 / 1,516 / 0 | 9,334 / 1,558 / 0 | 9,304 / 1,526 / 0 | 9,293 / 1,517 / 0 |
| loop 2025-08-06 | same | 9,510 | 8,338 / 1,156 / 0 | 8,343 / 1,161 / 0 | 8,318 / 1,154 / 0 | 8,332 / 1,156 / 0 |
| loop 2025-08-06 | opposite | 48 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 | 44 / 4 / 0 |

- Locked routes, single scan: the common pair finds more on the farm (+2,089) and on the freeway in the opposite
  direction (+1,323). It gives 3 wrong answers on the freeway (2 same direction, 1 opposite); the map rule gives 0.
- Locked routes, accumulated query: the pair finds more on the farm (+2,830) and on the freeway opposite (+2,614).
  It gives 2 wrong answers on the freeway opposite and 6 instead of 2 on loop 2024-12-04. The 2 wrong answers of the
  map rule on loop 2024-12-04 are those of the stored odometry: repair A makes them found
  ([final_design_f.md](../final_design_f.md) section 5).
- The short road map has 800 views: the rank form cannot answer there.

## 7. Forests, out-of-map and control lines

**Forests** (found / near / wrong, all queries; single-scan pairs):

| Set | queries | (a) map rule | (b) common pair | (b') forest pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|---|
| Venman, 11 test pairs | 5,583 | 5,567 / 16 / 0 | 3,246 / 13 / 0 | 5,567 / 16 / 0 | 5,567 / 16 / 0 | 5,566 / 16 / 0 |
| DigiForests, 5 test sessions | 1,441 | 784 / 9 / 0 | 0 / 0 / 0 | 1,101 / 31 / **5** | 0 / 0 / 0 | 109 / 0 / 0 |

The forest pair (s > 6.5, g > 1.125) comes from 49 false answers of the development data. It finds 317 more on
DigiForests and gives 5 wrong answers. The DigiForests maps have 255-782 views: the rank form cannot answer there.
Thinned to one view per 30 m, they keep 12-35 views. The fit then gives count thresholds up to 103 and answers 109
queries.

**Out-of-map and control lines** (false answers of n queries):

| Line | query | n | (a) map rule | (b) common pair | (b') family pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|---|---|
| Car control, six sets | single | 16,758 | 0 | 0 | 0 | 0 | 0 |
| Car outside the map (> 50 m), six sets | single | 26,916 | 1 | 0 | 1 | 0 | 0 |
| Road Trip farm on the freeway map, > 200 m | single | 5,448 | 0 | 0 | 0 | 0 | 0 |
| Joint maps without the own map, test | single | 15,000 | 0 | 0 | 0 | 0 | 2 |
| Joint maps without the own map, development | single | 6,000 | 0 | 0 | 0 | 0 | 1 |
| Road Trip city route, > 200 m (development) | single | 10,066 | 9 | 0 | 0 | 4 | 11 |
| Car control, six sets | accumulated | 16,758 | 0 | 0 | 0 | 0 | 0 |
| Car outside the map (> 120 m), six sets | accumulated | 13,645 | 0 | 0 | 0 | 0 | 0 |
| Road Trip city route, > 200 m (development) | accumulated | 10,066 | 6 | 0 | 0 | 5 | 12 |

The city-route line is development data: the pairs were chosen on it, so their 0 holds by construction. The one false
answer of the map rule outside the car maps is a query of MulRan loop closure, single scan (it is also the wrong answer
in the table of section 5).

**False answers on the locked data, all rows of sections 5-7 together** (stored odometry, two tests):

| Query | (a) map rule | (b) common pair | (b') family pair | (c) rank form | (d) thinned fit |
|---|---|---|---|---|---|
| single scan | 1 | 3 | 5 (car 2, Road Trip 3) + 5 forest | 0 | 3 (1 car, 2 joint maps) |
| accumulated | 3 | 10 | 11 | 2 | 3 |

**Maps where the rank form cannot be formed** (fewer than 999 views; of the maps that may answer under (a)):
KITTI global localisation 4 of 5 maps, KITTI loop closure 120 of 164 block maps (single scan) and 108 of 152
(accumulated), MulRan loop closure 149 of 343 and 135 of 329, Road Trip short road 1 of 1, DigiForests 3 of 3. All
other maps have at least 999 views. Car control queries: 6 of 14 maps.

## 8. Thresholds that the maps give (raw units)

The level of each map under (a) is the count (lead) where the tail probability reaches 1e-3 (`map_statistics.level`).
The table lists the maps behind the queries of a data set, own and control maps together, as minimum / median /
maximum.

| Data set | query | maps | views V | count level (a) | lead level (a) | count level (d) | lead level (d) | views after thinning |
|---|---|---|---|---|---|---|---|---|
| KITTI global localisation | single | 5 | 262 / 357 / 1,482 | 46.7 / 60.5 / 85.1 | 22.9 / 26.6 / 28.5 | 57.8 / 65.9 / 86.3 | 17.9 / 36.0 / 56.9 | 22 / 28 / 117 |
| KITTI loop closure | single | 164 | 21 / 635 / 1,973 | 26.8 / 54.0 / 97.1 | 17.7 / 26.4 / 237.7 | 31.5 / 77.7 / 739.4 | 18.7 / 36.3 / 1,058 | 2 / 50 / 156 |
| MulRan loop closure | single | 343 | 24 / 1,139 / 2,342 | 14.2 / 32.1 / 64.7 | 9.4 / 17.4 / 47.0 | 21.8 / 36.7 / 792.7 | 7.5 / 19.6 / 439.7 | 2 / 89 / 205 |
| MulRan across sessions | single | 2 | 2,044 / 2,191 / 2,338 | 48.7 / 50.6 / 52.5 | 28.1 / 29.3 / 30.6 | 53.7 / 54.5 / 55.3 | 27.5 / 34.3 / 41.2 | 158 / 182 / 205 |
| NCLT (own map, KITTI 00 control map) | single | 2 | 1,542 / 2,546 / 3,549 | 27.0 / 54.1 / 81.2 | 16.1 / 22.1 / 28.1 | 26.3 / 68.7 / 111.1 | 14.0 / 23.3 / 32.6 | 119 / 180 / 241 |
| MulRan Sejong | single | 2 | 2,044 / 5,520 / 8,997 | 51.2 / 51.9 / 52.5 | 20.5 / 24.3 / 28.1 | 53.7 / 54.0 / 54.2 | 23.6 / 25.5 / 27.5 | 158 / 450 / 743 |
| Road Trip, 7 maps | single | 7 | 800 / 4,042 / 20,011 | 35.3 / 61.7 / 106.3 | 21.6 / 28.5 / 48.9 | 30.6 / 59.1 / 109.6 | 22.7 / 31.5 / 51.5 | 64 / 344 / 1,833 |
| Venman | single | 4 | 1,375 / 1,552 / 2,409 | 14.7 / 15.0 / 15.3 | 7.4 / 7.9 / 8.3 | 15.3 / 16.5 / 17.3 | 9.1 / 9.3 / 9.5 | 85 / 88 / 147 |
| DigiForests | single | 3 | 255 / 373 / 782 | 6.2 / 10.1 / 13.2 | 4.9 / 6.9 / 11.1 | 9.4 / 31.9 / 103.0 | 6.4 / 7.9 / 15.7 | 12 / 20 / 35 |
| KITTI global localisation | accumulated | 5 | 262 / 357 / 1,482 | 77.9 / 102.1 / 143.3 | 32.2 / 41.9 / 45.2 | 117.7 / 177.1 / 204.3 | 21.7 / 38.7 / 77.0 | 22 / 28 / 117 |
| KITTI loop closure | accumulated | 152 | 116 / 680 / 1,971 | 49.8 / 95.9 / 176.7 | 26.4 / 40.6 / 114.5 | 56.5 / 128.2 / 1,262 | 27.3 / 55.3 / 1,708 | 9 / 54 / 156 |
| MulRan loop closure | accumulated | 329 | 101 / 1,187 / 2,342 | 38.3 / 80.6 / 144.6 | 17.9 / 36.3 / 70.6 | 45.2 / 94.6 / 818.0 | 10.4 / 35.6 / 907.6 | 8 / 94 / 205 |
| MulRan across sessions | accumulated | 2 | 2,043 / 2,190 / 2,338 | 101.4 / 118.1 / 134.7 | 43.5 / 57.1 / 70.6 | 111.2 / 121.0 / 130.9 | 51.5 / 67.1 / 82.7 | 158 / 182 / 205 |
| NCLT (own map, KITTI 00 control map) | accumulated | 2 | 1,542 / 2,546 / 3,549 | 47.5 / 97.0 / 146.5 | 28.7 / 35.8 / 42.9 | 47.8 / 103.2 / 158.6 | 30.9 / 45.0 / 59.1 | 119 / 180 / 241 |
| MulRan Sejong | accumulated | 2 | 2,043 / 5,520 / 8,997 | 101.4 / 112.9 / 124.3 | 43.5 / 43.9 / 44.3 | 111.2 / 119.7 / 128.1 | 47.6 / 49.5 / 51.5 | 158 / 450 / 743 |
| Road Trip, 7 maps | accumulated | 7 | 800 / 4,042 / 20,011 | 42.1 / 142.3 / 170.2 | 25.5 / 59.8 / 79.5 | 39.4 / 140.9 / 187.3 | 23.8 / 60.5 / 74.8 | 64 / 344 / 1,833 |

Fixed pairs beside them: single scan, common s > 49.0, g > 42.0; car s > 41.75, g > 28.5; forest s > 6.5, g > 1.125.
Accumulated query: g > 45.375 (common), g > 44.25 (car), no count threshold.

- On the data sets with more than two maps the count level spreads by a factor of 1.8 (KITTI global localisation,
  single scan: 46.7-85.1) to 4.6 (MulRan loop closure, single scan: 14.2-64.7); Road Trip 3.0 (single scan) and 4.0
  (accumulated query). The lead level spreads by a factor of up to 13 on the KITTI loop-closure block maps
  (17.7-237.7; small early block maps). On the sets with two maps the two maps are the own map and the control map
  (NCLT own map 27.0 / 16.1, KITTI 00 control map 81.2 / 28.1, single scan).
- The common single-scan lead threshold 42 is above the median lead level of every car data set (17.4-29.3). This is
  why it loses on NCLT and Sejong.
- With one view per 30 m, the median map keeps 1/12 of its views. The large maps give about the same level (Sejong
  54.0 against 51.9). The block maps keep 2-9 views at the start of a drive, and the fit then gives levels up to
  several hundred.

## 9. Reading

- **In found answers the map rule wins on the single scan and loses on the accumulated query.** Single scan: +29 % found answers against the common pair on the car sets (+8 % against the car pair). Most of
  the gain is on NCLT. Accumulated query: -5 % against the lead-only pair. On the locked Road Trip routes the pairs
  find more (farm, freeway opposite).
- **The gain that holds on every family is in the false answers.** On locked data the map rule has 1 (single scan) and
  3 (accumulated query) false answers. The common pair has 3 and 10; the family pairs have 10 and 11. The pairs give
  their false answers on maps that the development data did not contain: the freeway, loop 2024-12-04, Sejong, KITTI,
  DigiForests. The map rule needs no labelled false answers of the family; a fixed pair needs them, and the
  development data of one family do not fix its pair for another map.
- **Rank form.** No false answer on the locked car and Road Trip rows apart from the 2 of loop 2024-12-04 (stored
  odometry). It is silent on maps with fewer than 999 views: KITTI global localisation 263 found against 2,466,
  DigiForests 0 against 784. It answers on the large maps and finds more there (Sejong +887, farm +806).
- **Views that are not independent (thinned fit).** One view per 30 m changes the found answers on the car sets by
  -1.6 % (single scan) and -2.1 % (accumulated query). On the city route outside the map it gives more false answers
  (11 against 9, 12 against 6) and on the joint maps 3 against 0. The thinned fit is less stable, not more
  conservative: few views give a scale from few exceedances. Thinning does not make the rule safer on these data.
- **Wording that the result allows** (C2): "thresholds from the map's own views, with no labelled false answers of
  the data set; a single fixed pair loses 23 % of the single-scan answers or gives false answers on data it was not
  set on". A statement that the map rule finds more answers than any fixed pair does not hold for the accumulated
  query.

## 10. Limits

- The pairs are chosen with the stored labels of the development data. A different pool (for example car
  development data only, for the car sets) gives a different pair. Section 5 shows two pools; section 4 lists them.
- Exact optimum on development data, then applied once: the pairs are the best fixed pairs a user with these labels
  could set. A pair set with a margin (like the third test F) would lose more found answers.
- The fixed pairs answer on maps with fewer than 20 / 100 views, where the map rule refuses. This favours the pairs
  on small block maps.
- The Road Trip accumulated rows use the stored odometry (as the car rows). With repair A the map rule has 0 false
  answers on loop 2024-12-04 ([final_design_f.md](../final_design_f.md) section 5); the pairs were not scored with
  the A odometry.
- Only the two-test design. The third test F is not applied here; it only removes answers.
- Not computed:
  - Hard out-of-map queries ([calibration.md](../calibration.md) section 2): their stored rows hold the 50
    hypotheses of each query, not s and g of the deployed rule; s and g would have to be made again with the hole.
  - The 1,000 km map-size steps: these rows are a separate design (lookup quota 256).
  - The KITTI loop-closure queries without a map (frames 0-199): they have no map and no estimate, so no rule
    answers them.
- The Road Trip farm-on-freeway control line was scored with other views of the freeway map than those on disk
  (S, G differ by up to 0.06 and 0.36). The answers are equal; the line has 0 false answers under every rule.
- Thinning by path length keeps both passes of a road driven twice in one map. A spatial thinning (one view per
  30 m cell) was not tried.
