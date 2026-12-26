# Uncertainty of the found counts and the table of negatives (analyses A3 and A5, 2026-12-26)

**Questions** (simulated review, `hough_pr/kb/critique/review_sim_2026-12-26.md`, findings F14 and F6):

- A3. The differences in found answers between ours and a baseline carry no uncertainty, and the rule "ahead if the
  gap is above 2 % of the counted queries" ([paper_tables.md](../paper_tables.md) section 12) has no statistical
  basis. Do the verdicts hold with a block bootstrap of the paired difference?
- A5. The false-answer rate rests on easy and repeated negatives. For each line that enters the false-answer
  statements: how many rows, distinct scans and sites, how hard are its queries, how many false answers?

**Answer.**

- A3, car sets: with the interval rule (95 % interval of the paired difference by places of 50 m excludes 0), 2 of
  195 found cells per row of ours change against the 2 % rule: KITTI loop closure revisit against BEVPlace++
  (behind -> on par) and KITTI global localisation revisit against EgoNN (ahead -> on par). Every on-par cell stays on
  par. No found cell of a baseline stays ahead of ours. With F the 2 % rule itself turns NCLT single scan against
  BEVPlace++ to on par (+511 of 27,970); the interval agrees.
- A3, Road Trip: of 18 cells where a baseline has the higher recall, 14 stay ahead with the interval rule, 4 turn on
  par; of 163 cells where ours is higher, 119 stay ahead, 10 turn on par, 34 have too few places for an interval.
- A5: the pool of 70,122 rows has 41,588 distinct scans (not 54,122): the control scans are own-query scans of the
  car sets, and the KITTI sets share their drives. 62 % of its rows are control, farm or joint rows, whose counts lie
  above the 99 % view value in 0 to 0.17 % of the rows (1 % expected for queries like the views). The lines with
  false answers have shares of 0.3 to 1.5 %.

Evaluation only, on stored rows. No method was run. The truth is read (positions of the queries, labels).

Code: `scripts/proof/intervals_and_negatives.py` (`a3car`, `a3rt`, `a5`, `tables`). Work files (not in git):
`data/work/demos/proof/intervals_neg/` (`a3car.json`, `a3rt.json`, `a5.json`, `rt_frame.parquet`).

## 1. Terms

- **Found**: answer within 2 m and 5 deg of the truth (full 3-D angle). **False answer**: answer more than 15 m from
  the truth, or any answer to a control or out-of-map query.
- **Rows of ours.** Single scan: two tests (S >= 3 and G >= 3, `ours_uf`) and with the third test F >= 3.7
  (`ours_uf3`). Accumulated query: two tests with the stored odometry (`ours_ufa`), with F (`ours_ufa3`), and with
  repair A + F (`ours_ufa3_odoA`; the queries that were not run with repair A count as refused, as in
  [final_design_f.md](../final_design_f.md) section 8).
- **Counts** (the queries a found count is taken over, [paper_tables.md](../paper_tables.md) "Terms"): all; overlap
  (scan overlap with the map at least 20 %); revisit (a map entry within 5 m). Road Trip: **positives** = queries
  within 5 m of the map drive (the recall of [boreas_rt_baselines.md](../boreas_rt_baselines.md)).
- **Paired difference**: found by ours minus found by the baseline, both on the queries of the baseline (STD and BTC
  on KITTI loop closure: 1,713 key frames).
- **Blocks.** Drive = one query sequence. Place = one cell of 50 m x 50 m of the true position, in the world frame
  shared by all drives of one area (KITTI: one area per sequence; NCLT: one area; MulRan: one area per place, as the
  stored truth; Boreas: one frame). All visits of one place in all drives fall in one block. True positions: the
  calibration rows (car sets, equal to the truth of the data loaders, difference 0.0 m checked on 7 drives) and the
  truth of our stored Road Trip rows.
- **Block bootstrap**: blocks drawn with replacement, as many as the set has; the found count or the paired
  difference summed over the drawn blocks; 95 % percentile interval. **4,000 resamples, seed 20261226** (one generator
  per set and block kind, the same draws for every method of a set).
- **2 % rule**: on par if |difference| <= 2 % of the counted queries, else ahead / behind
  ([paper_tables.md](../paper_tables.md) section 12, `scripts/paper_tables/tables.py verdict`). **Interval rule**:
  ahead if the interval of the paired difference lies above 0, behind if below 0, else on par. **Strict rule** (Road
  Trip, [boreas_rt_baselines.md](../boreas_rt_baselines.md) 4, `kb/results/11` section 14): a baseline with a higher
  recall is ahead, at any margin.
- **Row** (A5): one decision (one scan against one map). **Distinct scans**: rows with the same drive and frame
  counted once. **Site**: two definitions are given. (a) linked: single-linkage groups of the true positions with
  links shorter than 50 m (the definition of a place in [calibration.md](../calibration.md) and
  [tail_diagnostics_proof.md](tail_diagnostics_proof.md); on queries every 5 m along a drive it joins a whole road
  into one site); (b) cells: distinct cells of 50 m x 50 m. Places of the false answers: definition (a).
- **Hardness**: share of the rows whose raw count (best count at a wrong place, `s`; for the hard queries the best
  count beyond 30 m, `b`) lies above the 99 % value of the views of the row's map (views of the map statistics:
  `calibration/views/<stat>/<data>/<map>.npz`). A row without a count is not above. If the queries were like the map
  views, the share would be 1 %.
- **Interval by places** (A5): exact interval with k / deff events in n / deff rows, deff = sum of squared place sizes
  over k ([tail_diagnostics_proof.md](tail_diagnostics_proof.md) Terms, `tail_proof.cluster_ci`); with k = 0 the exact
  upper end. Second upper end: the same with n = distinct scans.

## 2. Check

- Car sets: found counts of all, overlap and revisit for 77 rows (ours two tests and every baseline on six sets)
  equal `data/work/demos/paper_tables/tables.json` (0 of 77 differ). Rows with F and repair A + F give the numbers of
  [final_design_f.md](../final_design_f.md) 3 and 8 (for example NCLT single with F 20,383, Sejong single with F
  9,555; repair A + F: KITTI global 2,708, KITTI loop closure 3,269, MulRan loop closure 10,081, MulRan across
  sessions 2,921, NCLT 23,443, Sejong 10,698).
- Road Trip: the reader of `rtb_eval.load` written again with the true position kept; thresholds and labels with
  `rtb_eval.thresholds` and `rtb_eval.labels`. Recall, wrong count and query count of all 221 cells of
  `boreas_rt_baselines/eval.json` reproduced (0 differ). The frozen label equals the label of
  `final_f/rows/rt_ours_uf3.parquet` on all 103,588 joined rows.
- Lines of A5: false answers with two tests and with F equal [final_design_f.md](../final_design_f.md) 4 and
  [hard_city_route.md](hard_city_route.md) (car control 0, car outside 1, city route 9 / 0, farm 0, joint 0 / 0, hard
  car 6 / 5, hard Road Trip 1 / 1, hard city route 10 / 3, city route accumulated with repair A 5 / 0); places 5 on
  the city route and 3 for the hard car queries as there. The share of rows at rank share <= 0.01 of the count
  reproduces [calibration.md](../calibration.md) 6 on every line (0.0001, 0.0043, 0.0091, 0, 0.0016, 0.0055).
- **The pool of 70,122 rows** (all single-scan out-of-map lines but the city route): 16,758 car control + 26,916 car
  outside the map + 5,448 farm on the freeway map + 6,000 joint development + 15,000 joint test = 70,122 rows,
  1 false answer with two tests and with F (MulRan DCC03 / 2795). Confirmed. **Its distinct scans are 41,588, not
  54,122.** The 54,122 of `review_sim_appendix_A_numbers.md` (N1, X4) and of `tail_diagnostics_proof.md` (64,188 with
  the city route; here 51,654) remove only the repeats of the joint lines (16,000). Further repeats:
  - every one of the 16,758 car control rows is a scan that is also an own query of a car set (same drive and frame,
    true positions equal);
  - 6,020 scans are in both the car control line and the car outside line;
  - KITTI global localisation and KITTI loop closure use the same drives: 3,546 scans are in both outside lines and
    718 in both control lines; car control has 15,225 distinct scans, car outside 23,137;
  - 1,202 of the 3,000 joint test scans (KITTI 00, DCC02, NCLT 2012-02-04 queries) are also in the car lines.
  With 1 false answer: 0.0143 per 1,000 rows [0.00036, 0.079] (exact, n = 70,122); with n = 41,588 distinct scans the
  upper end is 0.134 per 1,000.

## 3. A3: uncertainty of the found counts, car sets

Number of blocks: KITTI global localisation 5 drives / 148 places, KITTI loop closure 5 / 300, MulRan loop closure
5 / 237, MulRan across sessions 2 / 149, NCLT 6 / 94, MulRan Sejong 1 / 572. With 1 or 2 drives a bootstrap over
drives gives no interval (Sejong: one drive) or a two-point one (across sessions); these drive intervals are not
given ("-"). The verdicts use the places.

### 3.1 Found answers, all queries, 95 % interval

| Set | drives / places | Row | found | by drives | by places |
|---|---|---|---|---|---|
| KITTI global loc. | 5 / 148 | ours single, two tests | 2,466 | 1,582 to 3,350 | 1,811 to 3,162 |
| KITTI global loc. | 5 / 148 | ours single, with F | 2,465 | 1,580 to 3,350 | 1,809 to 3,160 |
| KITTI global loc. | 5 / 148 | ours accumulated, two tests | 2,709 | 1,776 to 3,642 | 2,024 to 3,441 |
| KITTI global loc. | 5 / 148 | ours accumulated, with F | 2,708 | 1,775 to 3,641 | 2,023 to 3,440 |
| KITTI global loc. | 5 / 148 | ours accumulated, repair A + F | 2,708 | 1,779 to 3,637 | 2,026 to 3,434 |
| KITTI global loc. | 5 / 148 | BEVPlace++ | 2,102 | 1,429 to 2,862 | 1,541 to 2,701 |
| KITTI global loc. | 5 / 148 | EgoNN | 1,831 | 1,220 to 2,630 | 1,338 to 2,350 |
| KITTI global loc. | 5 / 148 | ImLPR | 1,367 | 560 to 2,290 | 945 to 1,844 |
| KITTI global loc. | 5 / 148 | UniLGL | 1,175 | 731 to 1,745 | 835 to 1,573 |
| KITTI global loc. | 5 / 148 | UniLGL, 10 scans | 1,520 | 933 to 2,214 | 1,090 to 1,986 |
| KITTI global loc. | 5 / 148 | Scan Context | 1,343 | 679 to 2,168 | 924 to 1,810 |
| KITTI global loc. | 5 / 148 | STD | 1,338 | 1,004 to 1,623 | 928 to 1,794 |
| KITTI global loc. | 5 / 148 | BTC | 1,013 | 515 to 1,591 | 706 to 1,371 |
| KITTI global loc. | 5 / 148 | SegMap native | 903 | 356 to 1,390 | 591 to 1,267 |
| KITTI global loc. | 5 / 148 | SegMap, same data | 1,209 | 587 to 1,747 | 818 to 1,650 |
| KITTI global loc. | 5 / 148 | SegMap, 10 scans | 382 | 108 to 668 | 242 to 534 |
| KITTI loop closure | 5 / 300 | ours single, two tests | 2,958 | 1,907 to 4,081 | 2,160 to 3,858 |
| KITTI loop closure | 5 / 300 | ours single, with F | 2,956 | 1,904 to 4,079 | 2,160 to 3,856 |
| KITTI loop closure | 5 / 300 | ours accumulated, two tests | 3,282 | 1,971 to 4,450 | 2,465 to 4,204 |
| KITTI loop closure | 5 / 300 | ours accumulated, with F | 3,282 | 1,971 to 4,450 | 2,465 to 4,204 |
| KITTI loop closure | 5 / 300 | ours accumulated, repair A + F | 3,269 | 1,963 to 4,428 | 2,454 to 4,188 |
| KITTI loop closure | 5 / 300 | BEVPlace++ | 2,242 | 1,452 to 3,229 | 1,615 to 2,982 |
| KITTI loop closure | 5 / 300 | EgoNN | 1,755 | 920 to 2,781 | 1,226 to 2,374 |
| KITTI loop closure | 5 / 300 | ImLPR | 1,420 | 553 to 2,429 | 958 to 1,958 |
| KITTI loop closure | 5 / 300 | UniLGL | 1,020 | 573 to 1,619 | 685 to 1,433 |
| KITTI loop closure | 5 / 300 | UniLGL, 10 scans | 1,457 | 799 to 2,257 | 1,007 to 1,996 |
| KITTI loop closure | 5 / 300 | Scan Context | 1,380 | 650 to 2,319 | 933 to 1,894 |
| KITTI loop closure | 5 / 300 | STD | 112 | 57 to 180 | 72 to 156 |
| KITTI loop closure | 5 / 300 | BTC | 95 | 34 to 149 | 62 to 132 |
| KITTI loop closure | 5 / 300 | SegMap native | 186 | 69 to 326 | 69 to 338 |
| KITTI loop closure | 5 / 300 | SegMap, same data | 522 | 184 to 923 | 306 to 772 |
| KITTI loop closure | 5 / 300 | SegMap, 10 scans | 98 | 13 to 185 | 45 to 160 |
| MulRan loop closure | 5 / 237 | ours single, two tests | 9,890 | 9,083 to 10,617 | 8,220 to 11,684 |
| MulRan loop closure | 5 / 237 | ours single, with F | 9,882 | 9,075 to 10,614 | 8,214 to 11,674 |
| MulRan loop closure | 5 / 237 | ours accumulated, two tests | 10,057 | 9,019 to 11,046 | 8,379 to 11,853 |
| MulRan loop closure | 5 / 237 | ours accumulated, with F | 10,035 | 8,964 to 11,042 | 8,354 to 11,829 |
| MulRan loop closure | 5 / 237 | ours accumulated, repair A + F | 10,081 | 9,076 to 11,033 | 8,404 to 11,876 |
| MulRan loop closure | 5 / 237 | BEVPlace++ | 6,963 | 5,583 to 8,566 | 5,634 to 8,421 |
| MulRan loop closure | 5 / 237 | EgoNN | 6,973 | 5,456 to 8,570 | 5,668 to 8,426 |
| MulRan loop closure | 5 / 237 | ImLPR | 4,908 | 3,479 to 6,769 | 3,881 to 6,066 |
| MulRan loop closure | 5 / 237 | UniLGL | 3,278 | 2,464 to 4,407 | 2,527 to 4,103 |
| MulRan loop closure | 5 / 237 | UniLGL, 10 scans | 5,409 | 4,329 to 6,941 | 4,288 to 6,645 |
| MulRan loop closure | 5 / 237 | Scan Context | 3,988 | 2,460 to 5,635 | 3,135 to 4,946 |
| MulRan loop closure | 5 / 237 | STD | 3 | 0 to 7 | 0 to 8 |
| MulRan loop closure | 5 / 237 | BTC | 32 | 4 to 72 | 13 to 56 |
| MulRan loop closure | 5 / 237 | SegMap native | 993 | 509 to 1,551 | 683 to 1,354 |
| MulRan loop closure | 5 / 237 | SegMap, same data | 2,846 | 1,909 to 3,870 | 2,153 to 3,620 |
| MulRan loop closure | 5 / 237 | SegMap, 10 scans | 410 | 233 to 584 | 273 to 577 |
| MulRan across sessions | 2 / 149 | ours single, two tests | 2,886 | - | 2,206 to 3,588 |
| MulRan across sessions | 2 / 149 | ours single, with F | 2,881 | - | 2,200 to 3,580 |
| MulRan across sessions | 2 / 149 | ours accumulated, two tests | 2,861 | - | 2,203 to 3,573 |
| MulRan across sessions | 2 / 149 | ours accumulated, with F | 2,848 | - | 2,190 to 3,556 |
| MulRan across sessions | 2 / 149 | ours accumulated, repair A + F | 2,921 | - | 2,254 to 3,638 |
| MulRan across sessions | 2 / 149 | BEVPlace++ | 2,823 | - | 2,149 to 3,526 |
| MulRan across sessions | 2 / 149 | EgoNN | 593 | - | 363 to 874 |
| MulRan across sessions | 2 / 149 | ImLPR | 1,458 | - | 1,016 to 1,951 |
| MulRan across sessions | 2 / 149 | UniLGL | 962 | - | 621 to 1,354 |
| MulRan across sessions | 2 / 149 | UniLGL, 10 scans | 1,238 | - | 847 to 1,649 |
| MulRan across sessions | 2 / 149 | Scan Context | 1,457 | - | 1,011 to 1,958 |
| MulRan across sessions | 2 / 149 | STD | 41 | - | 6 to 99 |
| MulRan across sessions | 2 / 149 | BTC | 202 | - | 103 to 337 |
| MulRan across sessions | 2 / 149 | SegMap native | 84 | - | 32 to 153 |
| MulRan across sessions | 2 / 149 | SegMap, same data | 19 | - | 5 to 38 |
| MulRan across sessions | 2 / 149 | SegMap, 10 scans | 49 | - | 19 to 89 |
| NCLT | 6 / 94 | ours single, two tests | 20,858 | 17,363 to 24,468 | 17,583 to 24,461 |
| NCLT | 6 / 94 | ours single, with F | 20,383 | 16,816 to 24,065 | 17,140 to 23,948 |
| NCLT | 6 / 94 | ours accumulated, two tests | 22,105 | 18,838 to 25,455 | 18,951 to 25,416 |
| NCLT | 6 / 94 | ours accumulated, with F | 21,814 | 18,449 to 25,285 | 18,673 to 25,116 |
| NCLT | 6 / 94 | ours accumulated, repair A + F | 23,443 | 20,109 to 26,688 | 20,218 to 26,873 |
| NCLT | 6 / 94 | BEVPlace++ | 19,872 | 16,642 to 23,167 | 16,590 to 23,350 |
| NCLT | 6 / 94 | EgoNN | 5,202 | 2,448 to 8,034 | 3,992 to 6,600 |
| NCLT | 6 / 94 | ImLPR | 913 | 79 to 2,007 | 645 to 1,194 |
| NCLT | 6 / 94 | UniLGL | 7,692 | 5,116 to 10,338 | 6,007 to 9,584 |
| NCLT | 6 / 94 | UniLGL, 10 scans | 9,002 | 6,487 to 11,736 | 7,048 to 11,222 |
| NCLT | 6 / 94 | Scan Context | 0 | 0 to 0 | 0 to 0 |
| NCLT | 6 / 94 | STD | 64 | 16 to 133 | 29 to 106 |
| NCLT | 6 / 94 | BTC | 228 | 70 to 421 | 140 to 338 |
| NCLT | 6 / 94 | SegMap native | 0 | 0 to 0 | 0 to 0 |
| NCLT | 6 / 94 | SegMap, same data | 15 | 2 to 31 | 4 to 31 |
| NCLT | 6 / 94 | SegMap, 10 scans | 0 | 0 to 0 | 0 to 0 |
| MulRan Sejong | 1 / 572 | ours single, two tests | 9,579 | - | 8,777 to 10,368 |
| MulRan Sejong | 1 / 572 | ours single, with F | 9,555 | - | 8,748 to 10,340 |
| MulRan Sejong | 1 / 572 | ours accumulated, two tests | 10,413 | - | 9,565 to 11,226 |
| MulRan Sejong | 1 / 572 | ours accumulated, with F | 10,402 | - | 9,555 to 11,215 |
| MulRan Sejong | 1 / 572 | ours accumulated, repair A + F | 10,698 | - | 9,836 to 11,515 |
| MulRan Sejong | 1 / 572 | BEVPlace++ | 9,561 | - | 8,780 to 10,323 |
| MulRan Sejong | 1 / 572 | EgoNN | 2,014 | - | 1,692 to 2,337 |
| MulRan Sejong | 1 / 572 | ImLPR | 6,471 | - | 5,770 to 7,168 |
| MulRan Sejong | 1 / 572 | UniLGL | 1,500 | - | 1,222 to 1,798 |
| MulRan Sejong | 1 / 572 | UniLGL, 10 scans | 1,895 | - | 1,550 to 2,261 |
| MulRan Sejong | 1 / 572 | Scan Context | 7,085 | - | 6,327 to 7,810 |
| MulRan Sejong | 1 / 572 | BTC | 1,929 | - | 1,605 to 2,269 |
| MulRan Sejong | 1 / 572 | SegMap native | 54 | - | 25 to 88 |
| MulRan Sejong | 1 / 572 | SegMap, same data | 33 | - | 14 to 58 |
| MulRan Sejong | 1 / 572 | SegMap, 10 scans | 14 | - | 7 to 23 |

### 3.2 Paired difference ours minus baseline, all queries of the baseline

Interval by places; in brackets the interval by drives where the set has 5 or more drives. STD on Sejong: not
computed (map in 5 shards, as the verdict grid of [paper_tables.md](../paper_tables.md) 7a1).

| Set | Baseline | n | single, two tests | single, with F | accumulated, two tests | accumulated, repair A + F |
|---|---|---|---|---|---|---|
| KITTI global loc. | BEVPlace++ | 7,135 | +364 [165 to 593] (109 to 634) | +363 [164 to 591] (107 to 634) | +607 [324 to 931] (169 to 1,040) | +606 [327 to 928] (178 to 1,028) |
| KITTI global loc. | EgoNN | 7,135 | +635 [295 to 1,083] (134 to 1,136) | +634 [293 to 1,082] (132 to 1,136) | +878 [466 to 1,369] (194 to 1,562) | +877 [466 to 1,362] (203 to 1,551) |
| KITTI global loc. | ImLPR | 7,135 | +1,099 [629 to 1,671] (358 to 1,840) | +1,098 [629 to 1,670] (356 to 1,840) | +1,342 [835 to 1,931] (418 to 2,309) | +1,341 [836 to 1,929] (427 to 2,299) |
| KITTI global loc. | UniLGL | 7,135 | +1,291 [853 to 1,810] (741 to 1,841) | +1,290 [853 to 1,808] (739 to 1,841) | +1,534 [1,057 to 2,088] (801 to 2,236) | +1,533 [1,058 to 2,084] (810 to 2,226) |
| KITTI global loc. | UniLGL, 10 scans | 7,135 | +946 [582 to 1,403] (509 to 1,383) | +945 [581 to 1,403] (507 to 1,383) | +1,189 [771 to 1,699] (569 to 1,788) | +1,188 [771 to 1,697] (578 to 1,776) |
| KITTI global loc. | Scan Context | 7,135 | +1,123 [673 to 1,673] (498 to 1,735) | +1,122 [672 to 1,672] (496 to 1,735) | +1,366 [873 to 1,956] (558 to 2,174) | +1,365 [874 to 1,955] (567 to 2,163) |
| KITTI global loc. | STD | 7,135 | +1,128 [774 to 1,521] (391 to 1,899) | +1,127 [773 to 1,519] (389 to 1,898) | +1,371 [965 to 1,806] (544 to 2,157) | +1,370 [963 to 1,804] (550 to 2,152) |
| KITTI global loc. | BTC | 7,135 | +1,453 [1,006 to 1,975] (752 to 2,124) | +1,452 [1,006 to 1,973] (749 to 2,124) | +1,696 [1,204 to 2,252] (832 to 2,476) | +1,695 [1,202 to 2,247] (838 to 2,464) |
| KITTI global loc. | SegMap native | 7,135 | +1,563 [1,106 to 2,101] (975 to 2,058) | +1,562 [1,106 to 2,099] (975 to 2,058) | +1,806 [1,306 to 2,371] (1,070 to 2,386) | +1,805 [1,308 to 2,366] (1,079 to 2,377) |
| KITTI global loc. | SegMap, same data | 7,135 | +1,257 [860 to 1,735] (792 to 1,668) | +1,256 [860 to 1,734] (792 to 1,667) | +1,500 [1,063 to 1,996] (950 to 1,895) | +1,499 [1,062 to 1,996] (949 to 1,890) |
| KITTI global loc. | SegMap, 10 scans | 7,135 | +2,084 [1,511 to 2,713] (1,294 to 2,874) | +2,083 [1,509 to 2,712] (1,292 to 2,874) | +2,327 [1,714 to 2,978] (1,387 to 3,166) | +2,326 [1,717 to 2,973] (1,386 to 3,161) |
| KITTI loop closure | BEVPlace++ | 17,135 | +716 [416 to 1,051] (223 to 1,069) | +714 [414 to 1,050] (219 to 1,069) | +1,040 [624 to 1,484] (319 to 1,572) | +1,027 [612 to 1,469] (308 to 1,562) |
| KITTI loop closure | EgoNN | 17,135 | +1,203 [728 to 1,748] (464 to 1,752) | +1,201 [726 to 1,746] (461 to 1,751) | +1,527 [970 to 2,130] (495 to 2,459) | +1,514 [955 to 2,109] (483 to 2,445) |
| KITTI loop closure | ImLPR | 17,135 | +1,538 [993 to 2,157] (766 to 2,173) | +1,536 [990 to 2,154] (761 to 2,173) | +1,862 [1,245 to 2,523] (783 to 2,871) | +1,849 [1,230 to 2,508] (775 to 2,861) |
| KITTI loop closure | UniLGL | 17,135 | +1,938 [1,382 to 2,581] (1,169 to 2,525) | +1,936 [1,379 to 2,579] (1,166 to 2,522) | +2,262 [1,641 to 2,941] (1,254 to 3,096) | +2,249 [1,629 to 2,929] (1,243 to 3,078) |
| KITTI loop closure | UniLGL, 10 scans | 17,135 | +1,501 [1,031 to 2,052] (1,010 to 1,871) | +1,499 [1,029 to 2,050] (1,006 to 1,869) | +1,825 [1,286 to 2,424] (1,023 to 2,514) | +1,812 [1,273 to 2,411] (1,012 to 2,496) |
| KITTI loop closure | Scan Context | 17,135 | +1,578 [1,040 to 2,193] (852 to 2,070) | +1,576 [1,039 to 2,191] (849 to 2,068) | +1,902 [1,287 to 2,559] (947 to 2,740) | +1,889 [1,276 to 2,547] (932 to 2,727) |
| KITTI loop closure | STD | 1,713 | +181 [125 to 245] (74 to 294) | +181 [125 to 245] (74 to 294) | +213 [152 to 282] (80 to 336) | +213 [152 to 282] (80 to 336) |
| KITTI loop closure | BTC | 1,713 | +198 [140 to 265] (112 to 283) | +198 [140 to 265] (112 to 283) | +230 [167 to 299] (125 to 335) | +230 [167 to 299] (125 to 335) |
| KITTI loop closure | SegMap native | 17,135 | +2,772 [2,038 to 3,589] (1,802 to 3,825) | +2,770 [2,037 to 3,584] (1,799 to 3,822) | +3,096 [2,329 to 3,930] (1,884 to 4,219) | +3,083 [2,319 to 3,926] (1,876 to 4,197) |
| KITTI loop closure | SegMap, same data | 17,135 | +2,436 [1,780 to 3,181] (1,567 to 3,615) | +2,434 [1,778 to 3,179] (1,564 to 3,612) | +2,760 [2,062 to 3,508] (1,689 to 3,918) | +2,747 [2,052 to 3,492] (1,682 to 3,896) |
| KITTI loop closure | SegMap, 10 scans | 17,135 | +2,860 [2,085 to 3,735] (1,841 to 3,953) | +2,858 [2,083 to 3,732] (1,838 to 3,950) | +3,184 [2,386 to 4,072] (1,846 to 4,373) | +3,171 [2,375 to 4,053] (1,839 to 4,351) |
| MulRan loop closure | BEVPlace++ | 21,421 | +2,927 [2,368 to 3,504] (1,247 to 4,811) | +2,919 [2,363 to 3,494] (1,233 to 4,807) | +3,094 [2,490 to 3,735] (1,267 to 5,195) | +3,118 [2,515 to 3,756] (1,347 to 5,205) |
| MulRan loop closure | EgoNN | 21,421 | +2,917 [2,303 to 3,536] (1,074 to 4,960) | +2,909 [2,295 to 3,530] (1,061 to 4,956) | +3,084 [2,418 to 3,770] (1,014 to 5,423) | +3,108 [2,444 to 3,797] (1,124 to 5,411) |
| MulRan loop closure | ImLPR | 21,421 | +4,982 [4,143 to 5,854] (3,269 to 6,758) | +4,974 [4,137 to 5,846] (3,257 to 6,753) | +5,149 [4,281 to 6,054] (3,419 to 7,141) | +5,173 [4,310 to 6,081] (3,471 to 7,158) |
| MulRan loop closure | UniLGL | 21,421 | +6,612 [5,517 to 7,771] (5,678 to 7,591) | +6,604 [5,511 to 7,760] (5,662 to 7,586) | +6,779 [5,672 to 7,934] (5,791 to 7,970) | +6,803 [5,700 to 7,962] (5,818 to 7,986) |
| MulRan loop closure | UniLGL, 10 scans | 21,421 | +4,481 [3,696 to 5,309] (3,099 to 5,896) | +4,473 [3,690 to 5,303] (3,089 to 5,892) | +4,648 [3,842 to 5,523] (3,182 to 6,245) | +4,672 [3,864 to 5,529] (3,244 to 6,261) |
| MulRan loop closure | Scan Context | 21,421 | +5,902 [4,825 to 7,016] (4,061 to 7,806) | +5,894 [4,817 to 7,008] (4,046 to 7,802) | +6,069 [4,969 to 7,207] (4,067 to 8,149) | +6,093 [4,995 to 7,230] (4,119 to 8,144) |
| MulRan loop closure | STD | 21,421 | +9,887 [8,217 to 11,682] (9,083 to 10,615) | +9,879 [8,214 to 11,671] (9,075 to 10,612) | +10,054 [8,376 to 11,849] (9,017 to 11,044) | +10,078 [8,401 to 11,869] (9,076 to 11,031) |
| MulRan loop closure | BTC | 21,421 | +9,858 [8,195 to 11,645] (9,066 to 10,607) | +9,850 [8,188 to 11,633] (9,050 to 10,604) | +10,025 [8,345 to 11,815] (8,992 to 11,036) | +10,049 [8,372 to 11,835] (9,064 to 11,023) |
| MulRan loop closure | SegMap native | 21,421 | +8,897 [7,417 to 10,500] (8,229 to 9,656) | +8,889 [7,410 to 10,496] (8,218 to 9,655) | +9,064 [7,574 to 10,668] (8,183 to 10,101) | +9,088 [7,588 to 10,695] (8,237 to 10,092) |
| MulRan loop closure | SegMap, same data | 21,421 | +7,044 [5,909 to 8,265] (6,197 to 7,997) | +7,036 [5,903 to 8,260] (6,187 to 7,996) | +7,211 [6,050 to 8,466] (6,304 to 8,396) | +7,235 [6,072 to 8,486] (6,329 to 8,433) |
| MulRan loop closure | SegMap, 10 scans | 21,421 | +9,480 [7,874 to 11,198] (8,813 to 10,095) | +9,472 [7,867 to 11,189] (8,795 to 10,094) | +9,647 [8,041 to 11,358] (8,723 to 10,540) | +9,671 [8,070 to 11,388] (8,800 to 10,531) |
| MulRan across sessions | BEVPlace++ | 8,140 | +63 [-109 to 223] | +58 [-111 to 214] | +38 [-182 to 265] | +98 [-136 to 343] |
| MulRan across sessions | EgoNN | 8,140 | +2,293 [1,703 to 2,916] | +2,288 [1,699 to 2,910] | +2,268 [1,688 to 2,885] | +2,328 [1,750 to 2,941] |
| MulRan across sessions | ImLPR | 8,140 | +1,428 [810 to 2,041] | +1,423 [805 to 2,039] | +1,403 [784 to 2,026] | +1,463 [854 to 2,092] |
| MulRan across sessions | UniLGL | 8,140 | +1,924 [1,404 to 2,467] | +1,919 [1,400 to 2,461] | +1,899 [1,394 to 2,434] | +1,959 [1,456 to 2,506] |
| MulRan across sessions | UniLGL, 10 scans | 8,140 | +1,648 [1,155 to 2,167] | +1,643 [1,152 to 2,158] | +1,623 [1,147 to 2,135] | +1,683 [1,201 to 2,205] |
| MulRan across sessions | Scan Context | 8,140 | +1,429 [893 to 1,998] | +1,424 [891 to 1,992] | +1,404 [860 to 1,968] | +1,464 [925 to 2,030] |
| MulRan across sessions | STD | 8,140 | +2,845 [2,163 to 3,546] | +2,840 [2,158 to 3,540] | +2,820 [2,147 to 3,534] | +2,880 [2,210 to 3,596] |
| MulRan across sessions | BTC | 8,140 | +2,684 [2,007 to 3,373] | +2,679 [2,004 to 3,370] | +2,659 [1,977 to 3,365] | +2,719 [2,043 to 3,427] |
| MulRan across sessions | SegMap native | 8,140 | +2,802 [2,137 to 3,487] | +2,797 [2,129 to 3,483] | +2,777 [2,127 to 3,466] | +2,837 [2,185 to 3,535] |
| MulRan across sessions | SegMap, same data | 8,140 | +2,867 [2,195 to 3,564] | +2,862 [2,187 to 3,555] | +2,842 [2,179 to 3,548] | +2,902 [2,238 to 3,611] |
| MulRan across sessions | SegMap, 10 scans | 8,140 | +2,837 [2,174 to 3,525] | +2,832 [2,167 to 3,521] | +2,812 [2,160 to 3,517] | +2,872 [2,214 to 3,576] |
| NCLT | BEVPlace++ | 27,970 | +986 [197 to 1,814] (637 to 1,355) | +511 [-273 to 1,348] (54 to 986) | +2,233 [1,329 to 3,269] (1,686 to 2,934) | +3,571 [2,657 to 4,557] (2,924 to 4,300) |
| NCLT | EgoNN | 27,970 | +15,656 [12,984 to 18,421] (14,337 to 16,941) | +15,181 [12,533 to 17,961] (13,765 to 16,440) | +16,903 [14,410 to 19,406] (15,331 to 18,688) | +18,241 [15,640 to 20,905] (16,411 to 20,165) |
| NCLT | ImLPR | 27,970 | +19,945 [16,731 to 23,387] (17,140 to 22,783) | +19,470 [16,279 to 22,915] (16,588 to 22,352) | +21,192 [18,108 to 24,407] (18,509 to 23,825) | +22,530 [19,331 to 25,848] (19,878 to 25,155) |
| NCLT | UniLGL | 27,970 | +13,166 [11,007 to 15,386] (11,926 to 14,304) | +12,691 [10,543 to 14,900] (11,402 to 13,785) | +14,413 [12,336 to 16,447] (13,065 to 15,853) | +15,751 [13,622 to 17,875] (14,147 to 17,396) |
| NCLT | UniLGL, 10 scans | 27,970 | +11,856 [9,926 to 13,971] (10,731 to 12,949) | +11,381 [9,481 to 13,451] (10,222 to 12,514) | +13,103 [11,273 to 14,982] (11,650 to 14,488) | +14,441 [12,528 to 16,426] (12,761 to 16,145) |
| NCLT | Scan Context | 27,970 | +20,858 [17,583 to 24,461] (17,363 to 24,468) | +20,383 [17,140 to 23,948] (16,816 to 24,065) | +22,105 [18,951 to 25,416] (18,838 to 25,455) | +23,443 [20,218 to 26,873] (20,109 to 26,688) |
| NCLT | STD | 27,970 | +20,794 [17,518 to 24,409] (17,323 to 24,366) | +20,319 [17,067 to 23,885] (16,780 to 23,963) | +22,041 [18,874 to 25,352] (18,820 to 25,346) | +23,379 [20,148 to 26,808] (20,104 to 26,540) |
| NCLT | BTC | 27,970 | +20,630 [17,371 to 24,186] (17,279 to 24,089) | +20,155 [16,925 to 23,693] (16,745 to 23,686) | +21,877 [18,734 to 25,168] (18,757 to 25,076) | +23,215 [20,029 to 26,606] (20,039 to 26,239) |
| NCLT | SegMap native | 27,970 | +20,858 [17,583 to 24,461] (17,363 to 24,468) | +20,383 [17,140 to 23,948] (16,816 to 24,065) | +22,105 [18,951 to 25,416] (18,838 to 25,455) | +23,443 [20,218 to 26,873] (20,109 to 26,688) |
| NCLT | SegMap, same data | 27,970 | +20,843 [17,571 to 24,438] (17,359 to 24,440) | +20,368 [17,124 to 23,933] (16,816 to 24,037) | +22,090 [18,929 to 25,398] (18,836 to 25,425) | +23,428 [20,205 to 26,855] (20,109 to 26,663) |
| NCLT | SegMap, 10 scans | 27,970 | +20,858 [17,583 to 24,461] (17,363 to 24,468) | +20,383 [17,140 to 23,948] (16,816 to 24,065) | +22,105 [18,951 to 25,416] (18,838 to 25,455) | +23,443 [20,218 to 26,873] (20,109 to 26,688) |
| MulRan Sejong | BEVPlace++ | 18,235 | +18 [-554 to 616] | -6 [-574 to 595] | +852 [206 to 1,524] | +1,137 [488 to 1,820] |
| MulRan Sejong | EgoNN | 18,235 | +7,565 [6,838 to 8,295] | +7,541 [6,815 to 8,268] | +8,399 [7,638 to 9,176] | +8,684 [7,889 to 9,471] |
| MulRan Sejong | ImLPR | 18,235 | +3,108 [2,340 to 3,907] | +3,084 [2,323 to 3,878] | +3,942 [3,161 to 4,750] | +4,227 [3,425 to 5,050] |
| MulRan Sejong | UniLGL | 18,235 | +8,079 [7,318 to 8,853] | +8,055 [7,296 to 8,825] | +8,913 [8,112 to 9,713] | +9,198 [8,390 to 10,007] |
| MulRan Sejong | UniLGL, 10 scans | 18,235 | +7,684 [6,953 to 8,444] | +7,660 [6,925 to 8,419] | +8,518 [7,754 to 9,302] | +8,803 [8,015 to 9,585] |
| MulRan Sejong | Scan Context | 18,235 | +2,494 [1,747 to 3,309] | +2,470 [1,723 to 3,279] | +3,328 [2,510 to 4,169] | +3,613 [2,765 to 4,456] |
| MulRan Sejong | BTC | 18,235 | +7,650 [6,889 to 8,424] | +7,626 [6,869 to 8,396] | +8,484 [7,678 to 9,298] | +8,769 [7,966 to 9,582] |
| MulRan Sejong | SegMap native | 18,235 | +9,525 [8,735 to 10,313] | +9,501 [8,711 to 10,286] | +10,359 [9,525 to 11,172] | +10,644 [9,787 to 11,456] |
| MulRan Sejong | SegMap, same data | 18,235 | +9,546 [8,750 to 10,334] | +9,522 [8,725 to 10,308] | +10,380 [9,537 to 11,186] | +10,665 [9,805 to 11,484] |
| MulRan Sejong | SegMap, 10 scans | 18,235 | +9,565 [8,767 to 10,353] | +9,541 [8,741 to 10,328] | +10,399 [9,551 to 11,213] | +10,684 [9,819 to 11,500] |

Cells where the two rules differ (all rows of ours; counts all / overlap / revisit):

| Set | Ours | Baseline | count | ours / baseline of n | difference [by places] | 2 % rule | interval rule (places) | by drives |
|---|---|---|---|---|---|---|---|---|
| KITTI global loc. | ours single, two tests | EgoNN | rev | 1,963 / 1,824 of 2,040 | +139 [-8 to 336] | ahead | par | par |
| KITTI global loc. | ours single, with F | EgoNN | rev | 1,962 / 1,824 of 2,040 | +138 [-8 to 335] | ahead | par | par |
| KITTI global loc. | ours accumulated, two tests | EgoNN | rev | 1,944 / 1,824 of 2,040 | +120 [-28 to 315] | ahead | par | par |
| KITTI global loc. | ours accumulated, with F | EgoNN | rev | 1,944 / 1,824 of 2,040 | +120 [-28 to 315] | ahead | par | par |
| KITTI global loc. | ours accumulated, repair A + F | EgoNN | rev | 1,948 / 1,824 of 2,040 | +124 [-24 to 319] | ahead | par | par |
| KITTI loop closure | ours single, two tests | BEVPlace++ | rev | 2,056 / 2,119 of 2,181 | -63 [-173 to 21] | behind | par | par |
| KITTI loop closure | ours single, with F | BEVPlace++ | rev | 2,056 / 2,119 of 2,181 | -63 [-173 to 21] | behind | par | par |
| KITTI loop closure | ours accumulated, two tests | BEVPlace++ | rev | 2,035 / 2,119 of 2,181 | -84 [-203 to 11] | behind | par | par |
| KITTI loop closure | ours accumulated, with F | BEVPlace++ | rev | 2,035 / 2,119 of 2,181 | -84 [-203 to 11] | behind | par | par |
| KITTI loop closure | ours accumulated, repair A + F | BEVPlace++ | rev | 2,034 / 2,119 of 2,181 | -85 [-205 to 11] | behind | par | par |
| KITTI loop closure | ours single, two tests | EgoNN | rev | 2,056 / 1,755 of 2,181 | +301 [74 to 566] | ahead | ahead | par |
| KITTI loop closure | ours single, with F | EgoNN | rev | 2,056 / 1,755 of 2,181 | +301 [74 to 566] | ahead | ahead | par |
| KITTI loop closure | ours accumulated, two tests | EgoNN | rev | 2,035 / 1,755 of 2,181 | +280 [54 to 546] | ahead | ahead | par |
| KITTI loop closure | ours accumulated, with F | EgoNN | rev | 2,035 / 1,755 of 2,181 | +280 [54 to 546] | ahead | ahead | par |
| KITTI loop closure | ours accumulated, repair A + F | EgoNN | rev | 2,034 / 1,755 of 2,181 | +279 [53 to 546] | ahead | ahead | par |
| NCLT | ours single, with F | BEVPlace++ | all | 20,383 / 19,872 of 27,970 | +511 [-273 to 1,348] | par | par | ahead |
| NCLT | ours single, with F | BEVPlace++ | ov | 20,383 / 19,872 of 26,768 | +511 [-273 to 1,348] | par | par | ahead |

### 3.3 Verdicts: 2 % rule against the interval rule

Cells: 11 baselines on 6 sets (STD not on Sejong) = 65 pairs, 3 counts each = 195 found cells per row of ours. The
grids 7a1 / 7a2 of [paper_tables.md](../paper_tables.md) use the two-test rows.

| Row of ours | 2 % rule ahead / on par / behind | same verdict with the interval by places | changed |
|---|---|---|---|
| single, two tests (grid 7a1) | 186 / 8 / 1 | 193 | 2 |
| single, with F | 184 / 10 / 1 | 193 | 2 |
| accumulated, two tests (grid 7a2) | 190 / 4 / 1 | 193 | 2 |
| accumulated, with F | 190 / 4 / 1 | 193 | 2 |
| accumulated, repair A + F | 190 / 4 / 1 | 193 | 2 |

**Verdicts that change** (every row of ours):

- KITTI loop closure, revisit, against BEVPlace++: **behind -> on par**. Single scan 2,056 against 2,119 of 2,181
  (difference -63, interval -173 to 21); accumulated -84 (-203 to 11). This is the only "-" found cell of the grids
  7a1 / 7a2; with the interval rule no found cell of a baseline is ahead of ours.
- KITTI global localisation, revisit, against EgoNN: **ahead -> on par**. Single scan +139 of 2,040 (interval -8 to
  336); accumulated +120 (-28 to 315).

Every "on par" cell of the 2 % rule (MulRan across sessions against BEVPlace++, all three counts; Sejong single scan
against BEVPlace++, all three counts; KITTI global localisation revisit against BEVPlace++; NCLT revisit single scan
against BEVPlace++) stays on par: no interval excludes 0. Every other "ahead" cell stays ahead.

Drives as blocks (sets with 5 or more drives) agree with the places except: KITTI loop closure revisit against EgoNN
(ahead by the places and by the 2 % rule; on par by drives: +301, drives interval includes 0) and NCLT with F against
BEVPlace++, all and overlap (on par by the places and the 2 % rule, ahead by drives). Five or six drives give a coarse
interval; the places are used.

**The 2 % rule itself changes one cell with F** that [paper_tables.md](../paper_tables.md) and `kb/results/10`
section 16.0 do not mark: NCLT, single scan with F against BEVPlace++, all queries: +511 of 27,970 (1.83 %, below
the 2 % margin of 559): ahead -> on par (16.0 says "margin halves"). The interval by places (-273 to 1,348) also says
on par.

Paired difference ours minus BEVPlace++, single scan, two tests, all queries (interval by places; by drives):

| Set | difference | by places | by drives | 2 % rule | interval rule |
|---|---|---|---|---|---|
| KITTI global loc. | +364 | 165 to 593 | 109 to 634 | ahead | ahead |
| KITTI loop closure | +716 | 416 to 1,051 | 223 to 1,069 | ahead | ahead |
| MulRan loop closure | +2,927 | 2,368 to 3,504 | 1,247 to 4,811 | ahead | ahead |
| MulRan across sessions | +63 | -109 to 223 | - (2 drives) | on par | on par |
| NCLT | +986 | 197 to 1,814 | 637 to 1,355 | ahead | ahead |
| MulRan Sejong | +18 | -554 to 616 | - (1 drive) | on par | on par |

The intervals are wide: on NCLT 94 places carry 27,970 queries, so one place weighs about 300 queries. The
interval of the found count of one row is about 8 % (Sejong, 572 places) to 28 % (KITTI global localisation, 148
places) of the count on each side (section 3.1).

## 4. A3: Road Trip, per route and direction

Groups and positives as [boreas_rt_baselines.md](../boreas_rt_baselines.md) 3; baselines: rows A (development
threshold), B (oracle per route), C (frozen MulRan threshold). Ours: single scan with F (frozen two-test row where no
F row exists: farm control). Cells with fewer than 5 places have no usable interval (n/a).

### 4.1 Found among the positives, interval by places

| Route | Direction | positives | drives / places | ours single, two tests | ours single, with F | ours accumulated, repair A + F |
|---|---|---|---|---|---|---|
| Short road | opposite | 253 | 5 / 9 | 253 [162 to 336] | 253 [162 to 336] | 253 [162 to 336] |
| Short road | same | 1,343 | 4 / 41 | 775 [561 to 977] | 775 [561 to 977] | 800 [587 to 998] |
| Glen Shields, dev (4 drives) | same | 4,375 | 4 / 113 | 4,146 [3,719 to 4,551] | 4,144 [3,717 to 4,550] | 4,365 [3,931 to 4,781] |
| Glen Shields, dev (4 drives) | opposite | 234 | 4 / 17 | 212 [126 to 305] | 212 [126 to 305] | 232 [136 to 338] |
| Glen Shields, other (29 drives) | same | 17,284 | 29 / 114 | 16,062 [13,967 to 18,278] | 16,055 [13,961 to 18,274] | 17,202 [14,815 to 19,703] |
| Glen Shields, other (29 drives) | opposite | 2,418 | 29 / 20 | 2,019 [1,193 to 2,929] | 2,018 [1,193 to 2,925] | 2,411 [1,408 to 3,495] |
| Loop of 2025-08-06 | same | 9,426 | 6 / 174 | 8,293 [7,535 to 9,045] | 8,293 [7,535 to 9,045] | 8,284 [7,530 to 9,035] |
| Loop of 2025-08-06 | opposite | 48 | 6 / 5 | 44 [24 to 66] | 44 [24 to 66] | 44 [24 to 66] |
| Loop of 2024-12-04 | same | 7,626 | 4 / 191 | 4,849 [4,237 to 5,453] | 4,849 [4,237 to 5,453] | 5,141 [4,531 to 5,738] |
| Loop of 2024-12-04 | opposite | 1 | 1 / 1 | 1 [1 to 1] | 1 [1 to 1] | 1 [1 to 1] |
| Farm loop | same | 17,254 | 9 / 229 | 13,681 [12,462 to 14,940] | 13,678 [12,460 to 14,937] | 13,918 [12,700 to 15,205] |
| Farm loop | opposite | 24 | 9 / 4 | 24 [13 to 31] | 24 [13 to 31] | 24 [13 to 31] |
| Loop of 2025-07-18 | same | 11,188 | 4 / 382 | 9,107 [8,639 to 9,607] | 9,106 [8,639 to 9,606] | 9,347 [8,885 to 9,841] |
| Freeway | opposite | 370 | 1 / 58 | 329 [287 to 372] | 329 [287 to 372] | 365 [322 to 406] |
| Freeway | same | 9,334 | 2 / 1318 | 8,857 [8,671 to 9,044] | 8,857 [8,671 to 9,044] | 9,262 [9,084 to 9,432] |
| Farm control (freeway map) | same | 53 | 3 / 3 | 53 [27 to 69] | - | - |
| Farm control (freeway map) | opposite | 9 | 3 / 1 | 9 [9 to 9] | - | - |

### 4.2 Paired difference ours (single scan, with F) minus each baseline row

Interval by places; + / = / - by the interval rule; * = the strict rule (any higher recall) gives another verdict.

| Route | Direction | BEVPlace++ A | BEVPlace++ B | BEVPlace++ C | EgoNN A | EgoNN B | EgoNN C | Scan Context A | Scan Context B | Scan Context C | BTC A | BTC B | BTC C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Short road | opposite | +21 [4, 50] + | +43 [16, 81] + | +21 [4, 50] + | +96 [39, 160] + | +253 [162, 336] + | +253 [162, 336] + | +249 [159, 332] + | +253 [162, 336] + | +253 [162, 336] + | +197 [113, 282] + | +168 [99, 239] + | +249 [159, 332] + |
| Short road | same | -84 [-161, -18] - | -27 [-91, 32] =* | -81 [-159, -14] - | -254 [-371, -150] - | +763 [544, 970] + | +658 [393, 901] + | -134 [-234, -46] - | +775 [561, 977] + | +3 [-129, 132] =* | +414 [277, 559] + | +404 [271, 547] + | +525 [366, 687] + |
| Glen Shields, dev (4 drives) | same | +674 [435, 938] + | +873 [611, 1,150] + | +731 [484, 1,000] + | +14 [-75, 103] =* | +180 [64, 308] + | +4,144 [3,717, 4,550] + | +1,677 [1,436, 1,927] + | +1,687 [1,445, 1,936] + | +2,824 [2,494, 3,156] + | +2,810 [2,521, 3,112] + | +3,056 [2,754, 3,357] + | +3,879 [3,490, 4,266] + |
| Glen Shields, dev (4 drives) | opposite | +27 [3, 60] + | +51 [18, 93] + | +36 [9, 73] + | -14 [-36, 5] =* | +13 [-5, 38] =* | +212 [126, 305] + | +83 [46, 122] + | +86 [49, 125] + | +162 [91, 240] + | +196 [112, 288] + | +197 [112, 289] + | +209 [124, 301] + |
| Glen Shields, other (29 drives) | same | +1,873 [963, 2,819] + | +2,662 [1,691, 3,678] + | +2,114 [1,185, 3,079] + | -999 [-1,742, -402] - | -712 [-1,376, -184] - | +16,055 [13,961, 18,274] + | +2,782 [2,008, 3,588] + | +2,813 [2,037, 3,614] + | +7,402 [6,118, 8,741] + | +11,135 [9,283, 13,179] + | +12,020 [10,136, 14,071] + | +15,108 [13,079, 17,263] + |
| Glen Shields, other (29 drives) | opposite | +252 [-60, 622] =* | +474 [131, 925] + | +326 [15, 729] + | -347 [-786, -72] - | -160 [-497, 51] =* | +2,018 [1,193, 2,925] + | +520 [42, 962] + | +540 [68, 980] + | +1,276 [716, 1,946] + | +1,870 [1,080, 2,758] + | +1,891 [1,106, 2,776] + | +1,984 [1,172, 2,880] + |
| Loop of 2025-08-06 | same | +590 [422, 782] + | +398 [267, 549] + | +627 [452, 830] + | +12 [-28, 53] =* | +11 [-29, 52] =* | +8,233 [7,483, 8,976] + | +1,985 [1,682, 2,296] + | +2,039 [1,735, 2,352] + | +3,033 [2,643, 3,434] + | +2,850 [2,539, 3,172] + | +3,867 [3,498, 4,245] + | +7,244 [6,584, 7,916] + |
| Loop of 2025-08-06 | opposite | +0 [0, 0] = | +0 [0, 0] = | +0 [0, 0] = | +1 [0, 3] =* | +1 [0, 3] =* | +44 [24, 66] + | +10 [2, 18] + | +10 [2, 18] + | +12 [4, 20] + | +15 [3, 28] + | +24 [6, 44] + | +43 [24, 63] + |
| Loop of 2024-12-04 | same | +1,525 [1,193, 1,878] + | +2,466 [2,021, 2,924] + | +1,545 [1,213, 1,898] + | -1,531 [-1,968, -1,142] - | +4,662 [4,044, 5,262] + | +4,826 [4,210, 5,428] + | +1,644 [1,185, 2,104] + | +4,107 [3,515, 4,678] + | +3,769 [3,188, 4,349] + | +3,496 [2,975, 4,008] + | +3,469 [2,953, 3,980] + | +4,083 [3,532, 4,629] + |
| Loop of 2024-12-04 | opposite | +0 [0, 0] n/a | +1 [1, 1] n/a | +0 [0, 0] n/a | +0 [0, 0] n/a | +1 [1, 1] n/a | +1 [1, 1] n/a | +1 [1, 1] n/a | +1 [1, 1] n/a | +1 [1, 1] n/a | +0 [0, 0] n/a | +0 [0, 0] n/a | +1 [1, 1] n/a |
| Farm loop | same | +149 [-354, 615] =* | +5,370 [4,768, 5,991] + | +179 [-326, 646] =* | -277 [-833, 277] =* | +3,729 [3,070, 4,340] + | +13,384 [12,208, 14,590] + | +3,174 [2,528, 3,799] + | +13,678 [12,460, 14,937] + | +5,533 [4,863, 6,193] + | +10,801 [9,943, 11,645] + | +12,018 [11,022, 13,058] + | +11,535 [10,604, 12,502] + |
| Farm loop | opposite | +0 [0, 0] n/a | +18 [11, 23] n/a | +0 [0, 0] n/a | +0 [0, 0] n/a | +2 [0, 4] n/a | +24 [13, 31] n/a | +2 [0, 4] n/a | +24 [13, 31] n/a | +12 [6, 18] n/a | +15 [6, 24] n/a | +20 [12, 28] n/a | +20 [12, 28] n/a |
| Loop of 2025-07-18 | same | -342 [-503, -192] - | -343 [-503, -194] - | -341 [-502, -191] - | -352 [-511, -208] - | -353 [-512, -209] - | +8,764 [8,306, 9,249] + | +653 [436, 868] + | +5,109 [4,707, 5,518] + | +1,278 [1,025, 1,539] + | +6,702 [6,290, 7,136] + | +7,201 [6,762, 7,669] + | +7,773 [7,326, 8,245] + |
| Freeway | opposite | +79 [37, 122] + | +217 [166, 269] + | +82 [40, 126] + | +189 [146, 234] + | +284 [241, 327] + | +329 [287, 372] + | +317 [274, 361] + | +322 [279, 366] + | +324 [282, 367] + | not run | not run | not run |
| Freeway | same | +2,623 [2,432, 2,824] + | +4,743 [4,513, 4,976] + | +2,677 [2,482, 2,876] + | -379 [-466, -297] - | +1,605 [1,435, 1,765] + | +8,829 [8,644, 9,018] + | +4,371 [4,122, 4,618] + | +7,016 [6,797, 7,241] + | +7,701 [7,495, 7,913] + | not run | not run | not run |
| Farm control (freeway map) (frozen row; no F row) | same | +4 [0, 9] n/a | +19 [6, 33] n/a | +4 [0, 9] n/a | +2 [0, 3] n/a | +26 [6, 39] n/a | +53 [27, 69] n/a | +13 [9, 15] n/a | +17 [15, 18] n/a | +22 [21, 24] n/a | not run | not run | not run |
| Farm control (freeway map) (frozen row; no F row) | opposite | +3 [3, 3] n/a | +8 [8, 8] n/a | +3 [3, 3] n/a | +1 [1, 1] n/a | +4 [4, 4] n/a | +9 [9, 9] n/a | +5 [5, 5] n/a | +5 [5, 5] n/a | +6 [6, 6] n/a | not run | not run | not run |

### 4.3 Verdicts: strict rule against the interval rule (192 cells: 17 route-direction groups with positives, each against the baseline rows that ran there)

| strict rule | interval rule: ahead | on par | behind | n/a (fewer than 5 places) |
|---|---|---|---|---|
| ahead (163) | 119 | 10 | 0 | 34 |
| on par (11) | 0 | 3 | 0 | 8 |
| behind (18) | 0 | 4 | 14 | 0 |

The n/a cells are those of loop 2024-12-04 opposite (1 positive), farm loop opposite (4 places) and the farm control
(3 and 1 places).

**Cells where a baseline is ahead by the strict rule and the interval includes 0** (behind -> on par): short road same
against BEVPlace++ B (-27; -91 to 32); Glen Shields development opposite against EgoNN A (-14; -36 to 5); Glen Shields
other opposite against EgoNN B (-160; -497 to 51); farm loop same against EgoNN A (-277; -833 to 277).

**Baseline cells that stay ahead** (interval below 0): short road same against BEVPlace++ A and C, EgoNN A, Scan
Context A; Glen Shields other same against EgoNN A (-999) and B (-712); Glen Shields other opposite against EgoNN A
(-347); loop 2024-12-04 same against EgoNN A (-1,531); loop 2025-07-18 same against BEVPlace++ A / B / C and EgoNN
A / B (-341 to -353); freeway same against EgoNN A (-379). These are the cells of `kb/results/11` section 14.1 and
14.4 minus the four above.

**Cells where ours is ahead by the strict rule and the interval includes 0** (ahead -> on par): short road same
against Scan Context C (+3); Glen Shields development same against EgoNN A (+14); Glen Shields development
opposite against EgoNN B (+13); Glen Shields other opposite against BEVPlace++ A (+252); loop 2025-08-06 same against
EgoNN A and B (+12, +11); loop 2025-08-06 opposite against EgoNN A and B (+1, +1); farm loop same against BEVPlace++ A
and C (+149, +179).

The row of ours with two tests (frozen) gives the same changes (it differs from the F row by 0 to 10 found answers
per cell).

## 5. A5: table of negatives

Single-scan lines first, then the accumulated lines. "data": development data or test data. The city route is a
development area, and the level of F was fixed on development data that include it: its 0 with F holds by
construction ([final_design_f.md](../final_design_f.md) 7). The joint development line is development data. The
hard Road Trip line holds 1,000 queries of the short road (a development route) and 4,000 of four locked routes.
Rates per 1,000 rows.

| Line | data | rows | distinct scans | sites: linked / cells | count above the 99 % view value | false, two tests (places) | rate per 1,000 [interval by places] (upper end with n = distinct scans) | false with F (places) | rate with F per 1,000 [interval] |
|---|---|---|---|---|---|---|---|---|---|
| Car control (six sets) | test | 16,758 | 15,225 | 23 / 1,771 | 0.02 % (4) | 0 (0) | 0 [0, 0.22] / 0.242 | 0 (0) | 0 [0, 0.22] |
| Car control, KITTI global loc. | test | 7,135 | 7,135 | 5 / 148 | 0.01 % (1) | 0 (0) | 0 [0, 0.517] | 0 (0) | 0 [0, 0.517] |
| Car control, KITTI loop closure | test | 1,718 | 1,718 | 5 / 295 | 0.06 % (1) | 0 (0) | 0 [0, 2.14] | 0 (0) | 0 [0, 2.14] |
| Car control, MulRan loop closure | test | 2,145 | 2,145 | 5 / 367 | 0.05 % (1) | 0 (0) | 0 [0, 1.72] | 0 (0) | 0 [0, 1.72] |
| Car control, MulRan across sessions | test | 815 | 815 | 2 / 141 | 0.12 % (1) | 0 (0) | 0 [0, 4.52] | 0 (0) | 0 [0, 4.52] |
| Car control, NCLT | test | 2,799 | 2,799 | 6 / 461 | 0.00 % (0) | 0 (0) | 0 [0, 1.32] | 0 (0) | 0 [0, 1.32] |
| Car control, MulRan Sejong | test | 2,146 | 2,146 | 2 / 593 | 0.00 % (0) | 0 (0) | 0 [0, 1.72] | 0 (0) | 0 [0, 1.72] |
| Car outside the map (six sets), > 50 m | test | 26,916 | 23,137 | 39 / 673 | 0.65 % (174) | 1 (1) | 0.0372 [0.000941, 0.207] / 0.241 | 1 (1) | 0.0372 [0.000941, 0.207] |
| Road Trip city route, > 200 m | development area | 10,066 | 10,066 | 3 / 306 | 0.91 % (92) | 9 (5) | 0.894 [0.217, 2.42] | 0 (0) | 0 [0, 0.366] |
| Road Trip farm on the freeway map, > 200 m | test | 5,448 | 5,448 | 1 / 221 | 0.00 % (0) | 0 (0) | 0 [0, 0.677] | 0 (0) | 0 [0, 0.677] |
| Joint maps without the own map, development | development | 6,000 | 2,000 | 2 / 111 | 0.63 % (38) | 0 (0) | 0 [0, 0.615] / 1.84 | 0 (0) | 0 [0, 0.615] |
| Joint maps without the own map, test | test | 15,000 | 3,000 | 3 / 160 | 0.17 % (25) | 0 (0) | 0 [0, 0.246] / 1.23 | 0 (0) | 0 [0, 0.246] |
| Hard queries, six car sets (place taken out) | test | 12,000 | 10,045 | 42 / 914 | 1.47 % (176) | 6 (3) | 0.5 [0.0861, 1.58] / 1.88 | 5 (2) | 0.417 [0.0474, 1.54] |
| Hard queries, Road Trip five routes (place taken out) | short road: development route; four locked routes | 5,000 | 5,000 | 48 / 928 | 0.30 % (15) | 1 (1) | 0.2 [0.00506, 1.11] | 1 (1) | 0.2 [0.00506, 1.11] |
| Hard queries, Road Trip city route, all (place taken out) | development area | 24,311 | 24,311 | 1 / 114 | 0.42 % (101) | 10 (5) | 0.411 [0.101, 1.11] | 3 (1) | 0.123 [0.00312, 0.687] |
| Car control (six sets), accumulated | test | 16,758 | 15,225 | 23 / 1,771 | 0.00 % (0) | 0 (0) | 0 [0, 0.22] / 0.242 | 0 (0) | 0 [0, 0.22] |
| Car outside the map (six sets), > 120 m, accumulated | test | 13,645 | 13,285 | 30 / 440 | 1.18 % (161) | 0 (0) | 0 [0, 0.27] / 0.278 | 0 (0) | 0 [0, 0.27] |
| Road Trip city route, > 200 m, accumulated, repair A | development area | 10,066 | 10,066 | - | not computed | 5 (5) | 0.497 [0.161, 1.16] | 0 (0) | 0 [0, 0.366] |

How hard the lines are (count above the 99 % view value; 1 % if the queries were like the map views):

- **Easy lines**: car control 0.02 % (4 of 16,758; per set 0 to 1 row), farm on the freeway map 0 %, joint test
  0.17 %. Their map is another city or place, another kind of road, or a distractor part of a joint map. Control, farm and
  joint rows are 43,206 of the 70,122 rows of the pool (62 %; 16,758 + 5,448 + 15,000 + 6,000).
- **Lines at about the level of the views**: car outside the map 0.65 % (174 of 26,916), city route 0.91 % (92 of
  10,066), joint development 0.63 %, accumulated car outside 1.18 %.
- **Hard lines**: hard car queries 1.47 % (176 of 12,000), the highest share of all lines. Hard Road Trip queries 0.30 % and
  hard city-route queries 0.42 %: the construction (own place taken out) does not make the count of the best other
  place larger than the view values more often than the real out-of-map lines do.
- The false answers sit on the lines that are not easy: 1 of the pool's 70,122 rows (on car outside the map), 9 of
  10,066 on the city route, 6 + 1 + 10 on the hard lines (single scan, two tests). With F: 1, 0 and 5 + 1 + 3.
- Sites by cells: the 70,122 rows of the pool cover 1,771 + 673 + 221 + 111 + 160 cells of 50 m (control, outside,
  farm, joint development, joint test; cells counted per line). The linked sites (definition a) are few (23, 39, 1,
  2, 3) because queries every 5 m join a whole drive into one site; they are not a count of independent places.
- Accumulated city route with repair A: hardness not computed (the accumulated map views of the Road Trip are stored
  as hypothesis lists, `final_f/rt_stats/*_f3_accrw.npz`, not as the best count per view); sites not computed (the
  rows come from `crit_rate.acc_lines`, which keeps only the counts).

## 6. Limits

- The place blocks are cells of a fixed grid: two queries 10 m apart can fall in two cells, and a long straight road
  is many cells. Blocks of 50 m are shorter than the reach of a scan (about 80 m), so neighbouring cells are not
  independent; the intervals by places are therefore still too narrow, not too wide. A longer cell was not tried.
- With 1 or 2 drives (Sejong, MulRan across sessions, freeway) no interval by drives exists. With 4 to 6 drives the
  drive interval is coarse; it is given for KITTI, MulRan loop closure and NCLT.
- The bootstrap holds the queries fixed in each place and the method rows fixed: it does not cover the choice of the
  baseline thresholds (one per set, chosen on development data) or a new test set.
- The interval rule replaces a fixed margin by a margin that depends on the set; it is not a test at a stated level
  over all 195 cells (no correction for many cells). With 195 cells, about 5 cells would exclude 0 by chance if all
  true differences were 0; every cell that excludes 0 here has a difference of at least 124 found answers.
- A3 covers found answers only. False answers stay compared strictly in the grids (counts 0 to 137, in few
  places, section 5); no bootstrap of the false counts was made.
- Road Trip: the comparison is on the positives (within 5 m of the map drive), as the recall of the source. Ours
  accumulated with repair A + F is given in 4.1 but not compared: the baselines run single scans; the joined-scan
  baseline rows ([boreas_rt_baselines_same.md](../boreas_rt_baselines_same.md)) were not read here.
- A5 hardness uses the count only (not the lead) and the views of the deployed statistics. For the hard queries the
  view value is that of the full map (statistics A), as in [calibration.md](../calibration.md) 2.
- Distinct scans across lines are joined on drive and frame. The joint lines and the car lines use the same frame
  index (true positions equal on the 3,000 joint test scans).
