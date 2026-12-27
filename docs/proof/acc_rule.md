# Why the map rule of the accumulated query finds fewer answers than one fixed lead threshold (2026-12-27)

Experiment on branch `exp/acc-rule`. Nothing here enters `devel`. Development data only.

**Question.** On the six car test sets the map rule of the accumulated query finds 5 % fewer answers than one fixed
lead threshold (51,427 against 54,241; [rule_gain_final.md](rule_gain_final.md) section 5, test numbers, quoted only).
For the single scan the map rule finds more. Why does the accumulated query differ, and does a better-founded rule close
the gap without more false answers?

**Answer in short.**

1. The gap comes from the count test S, not from the lead test G. Of the found answers that the fixed lead threshold
   accepts and the map rule refuses, 907 of 1,283 are refused by S alone, 326 by S and G, 2 by G alone (car
   development, accumulated query).
2. The count tail of the accumulated map views is set by the view's own place: in the top 1 % of the views' best
   counts, the picked wrong place lies on the map's own path just ahead of the view (outside the exclusion) in 69-100 %
   of the views (MulRan Riverside01 100 %, NCLT 69 %, short road 62 %). A real query outside the map has no own place in
   the map. The window of the accumulated view (60 m behind, plus the sensor range) makes this overlap larger than for a
   single view.
3. Most of the loss is on one map: MulRan Riverside01 (Riverside03 across sessions), 879 of 1,283. There the true
   counts of the other session are low (median 140) against a count level of 134.7.
4. No change of the statistic gave more found answers at zero false answers on every development set. The exclusion
   extended ahead along the map path (candidate X) finds 6 % more on the car development sets (15,049 against 14,168),
   but adds 1 wrong answer on KITTI and 1 on NCLT (two tests). The joint fit of S and G (candidate J) adds 7 wrong
   answers on KITTI. The lead test alone adds a control answer and 18 out-of-map answers.
5. The union form (single scan first, the accumulated query only where the single scan refuses) finds 15,289 on the
   car development sets (+8 % over the map rule, +4 % over the fixed pair, which was chosen on these same rows) with 0
   wrong and 0 control answers, and 0 false answers on the Road Trip development routes with F. It is the only form that
   improves both. It is the "second look" of [recall_review.md](recall_review.md) (2a); it needs no new value.
6. With one statistic per map and two separate tails, the gap is the price of the zero false answers: every looser
   statistic that we tried gives false answers on development data.

## 1. Terms

- **Single scan** (row `ours_uf`), **accumulated query** (row `ours_ufa`): the scan plus one earlier scan every 10 m of
  path back to 60 m, moved by the scan-to-scan odometry; objects and the 64 strongest corners of each earlier scan; at
  most 2,000 landmarks ([map_null.md](../map_null.md) section 15).
- **Stored odometry / repair A**: the odometry of the stored development rows (first guess of each GICP step = the
  previous step) / the first guess scaled by the ratio of the reference-time steps ([odo_fix.md](../odo_fix.md)).
- **s, g**: excess count of the picked hypothesis and its lead over the best other place more than 5 m away.
- **Views**: the map-only step. Every map keyframe runs as a query against its own map. Accumulated views are built
  like a real query from the map keyframe and its earlier keyframes at 10-60 m of path (map poses). Hypotheses within
  30 m of any keyframe of the view's window are dropped (window exclusion). Per view: best count b and lead l of the
  first 5 remaining hypotheses.
- **Tail model**: per statistic, u = 90 % value of the views, sigma = mean excess above u, m = views above u;
  P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u. **S** = -log10 P_b(s), **G** = -log10 P_l(g). **Level**: the raw
  value where P = 1e-3.
- **(a) map rule** (stored, two tests): answer if S >= 3 and G >= 3; an accumulated map with fewer than 100 views
  never answers. **F**: the third test of the final design (F >= 3.7); it only removes answers.
- **(b) fixed pair**: answer if g > 45.375 (no count threshold). It is the best fixed pair of the accumulated query,
  chosen on these development rows with 0 false answers ([rule_gain_final.md](rule_gain_final.md) section 4). On
  development data its 0 false answers hold by construction.
- **Found / near / wrong / refused**: answer within 2 m and 5 deg / other answer within 15 m / answer more than 15 m
  from the truth / no answer. **False answers**: wrong answers, control answers (a query against the map of another
  place) and out-of-map answers (Road Trip city route, query more than 200 m from the map drive). Tables show
  found / near / wrong / refused / false (control + out-of-map).
- **Development data** ([kb/results/01_protocol.md](/home/leonard/latex/hough_pr/kb/results/01_protocol.md) section
  4-5): KITTI development drives (07, 09, 13, 15, 16, 18, negatives 03, 04, 10, with control), MulRan loop closure
  Riverside03 (with control), MulRan Riverside01 -> Riverside03 (with control), NCLT 2012-05-26 and 2012-08-20 (with
  control), Road Trip city route and short road. Nothing else was read.

## 2. Data and code

- Car development rows: `fp_audit/dev.pkl` (s, g, label at the pick; stored odometry). Car views: the map-only files
  of modes `final` and `final_accrw` (as `rule_gain_final.py`). Rule (a) computed again gives the stored decision on
  every row (14,168 found, as [map_null.md](../map_null.md) section 15).
- Road Trip: single scan and accumulated query with the stored odometry from `fp_audit/frames.pkl`; accumulated query
  with repair A from `final_f/rt_acc` (with S, G, F); views `fp_audit/obj`, `final_f/rt_stats`.
- Car rows with repair A do not exist for the development drives, and the NAS gave about 0.5 scans per second
  today, so they were not made. The car rows below use the stored odometry; the Road Trip rows have both.
- Code: `scripts/acc_rule/` (`ana.py mech|cand|ahead`, `rt_union.py`, `acc_sens.py`, `odo_k.py`, `rt_k.py`,
  `rt_k_table.py`, chains `sens_chain.sh`, `odo_chain.sh`, `rtk_chain.sh`). Outputs: `/media/leonard/T9/ellipse-recog/acc_rule/`.
- Two tests unless F is named: `dev.pkl` holds no object count. F only removes answers.

## 3. Mechanism

### 3.1 Which test refuses the answers that the fixed pair accepts

Found answers (accumulated query, stored odometry):

| Set | fixed pair | map rule | pair, not map | map, not pair | refused by S only | by G only | by both |
|---|---|---|---|---|---|---|---|
| KITTI | 1,939 | 1,852 | 95 | 8 | 87 | 2 | 6 |
| MulRan loop closure | 2,192 | 1,982 | 210 | 0 | 128 | 0 | 82 |
| MulRan across sessions | 2,266 | 1,387 | 879 | 0 | 641 | 0 | 238 |
| NCLT | 8,283 | 8,947 | 31 | 695 | 31 | 0 | 0 |
| city route | 25,042 | 25,091 | 0 | 49 | 0 | 0 | 0 |
| short road (repair A) | 1,517 | 1,465 | 52 | 0 | 52 | 0 | 0 |

- The count test S refuses almost all of them. The fixed pair has no count threshold.
- Maps: Riverside01 holds 879 of 1,283 car losses; three KITTI block maps (13 b015, 07 b010, 13 b006) 89 of 95; four
  Riverside03 block maps 129 of 210. On NCLT and the city route the map rule finds more than the pair.
- Distance to the map drive (short road, repair A, the 52 lost): 1 at 0-5 m, 17 at 5-15 m, 10 at 15-30 m, 24 at
  30-60 m. The lost answers are queries beside or off the map drive, with partial overlap and a low count.

### 3.2 Calibration of the tails on real negatives

Real negatives: queries whose pick is a wrong place, control and out-of-map queries. Share with S >= 2 and G >= 2
(nominal 0.01 if views and negatives had one distribution):

| Set | single: S >= 2 | single: G >= 2 | accumulated: S >= 2 | accumulated: G >= 2 | accumulated: largest min(S, G) |
|---|---|---|---|---|---|
| KITTI | 0.011 | 0.004 | **0.032** | 0.004 | 2.65 |
| MulRan loop closure | 0.001 | 0.000 | 0.002 | 0.001 | 1.41 |
| MulRan across sessions | 0.034 | 0.018 | **0.030** | 0.002 | 1.76 |
| NCLT | 0.007 | 0.004 | 0.001 | 0.002 | 2.71 |
| city route | 0.009 | 0.008 | 0.015 | 0.013 | 3.95 |
| short road (repair A) | 0.003 | 0.017 | 0.015 | 0.025 | 1.99 |

- The count tail is not too strict on the negatives: on KITTI and MulRan across sessions the accumulated negatives
  reach S >= 2 three times as often as nominal. A wrong place of an accumulated query can have a high count.
- The lead tail is strict on the car sets (0.002-0.004 at G >= 2). The lead separates right from wrong; the count
  does not separate them as well. This is why one lead threshold alone works on these data.
- The fit form is not the cause: the plug-in exponential tail gives levels within 1 % of the Lomax levels on the large
  maps (Riverside01 count 134.1 against 134.7), and the tail start 0.8 or 0.95 moves the found sum by +108 / -52
  (table 4).

### 3.3 Why the count level of the accumulated views is high

Riverside01, single against accumulated: count level 48.7 -> 134.7 (x 2.8), lead level 30.6 -> 70.6 (x 2.3); median
count of the found answers 62.1 -> 140.0 (x 2.3). The count level grows faster than the true count.

Where the views' wrong picks lie (share of views whose pick is within 15 m of the map path 0-100 m ahead of the view):

| Map | all views | top 10 % of b | top 1 % of b | top 1 % of l |
|---|---|---|---|---|
| Riverside01, accumulated | 0.30 | 0.64 | **1.00** | 0.71 |
| Riverside01, single | 0.19 | 0.22 | 0.29 | 0.46 |
| NCLT 2012-01-15, accumulated | 0.06 | 0.18 | 0.69 | 0.61 |
| NCLT, single | 0.06 | 0.14 | 0.49 | 0.35 |
| short road, accumulated | 0.15 | 0.48 | 0.62 | 0.25 |
| city route, accumulated | 0.05 | 0.15 | 0.30 | 0.31 |

- The window exclusion covers 30 m around the keyframes 0-60 m *behind* the view. The accumulated view sees the map
  along its window and beyond (sensor range). A pose moved along the road ahead of the view, past 30 m, still lays
  much of the window on the view's own map content. This "own place ahead" sets the top of the count tail.
- A real query outside the map has no own place in the map, so it cannot reach these counts that way. A real query in
  the map meets the same moved poses only as competitors near its true place.
- On Riverside01 (a long road with repetitive riverside structure) all top-1 % views are of this kind. On the city
  route only 30 %: there the map rule loses nothing against the pair.
- The views of a map and its real accumulated queries have similar landmark counts (raw views; [map_null.md](../map_null.md)
  section 14). The window length and the corner cap change the levels and the found answers in both directions
  (section 6), but they do not remove the effect.

## 4. Candidates (development data, accumulated query)

Car development sets, stored odometry, two tests. Entries: found / near / wrong / refused / false.

| Rule | KITTI | MulRan loop closure | MulRan across sessions | NCLT | found, sum | false |
|---|---|---|---|---|---|---|
| (a) map rule (stored) | 1,852 / 0 / 0 / 11,827 / 0 | 1,982 / 7 / 0 / 3,312 / 0 | 1,387 / 884 / 0 / 3,030 / 0 | 8,947 / 362 / 0 / 1,703 / 0 | 14,168 | 0 |
| (b) fixed pair g > 45.375 (chosen here) | 1,939 / 0 / 0 / 11,740 / 0 | 2,192 / 20 / 0 / 3,089 / 0 | 2,266 / 1,604 / 0 / 1,431 / 0 | 8,283 / 315 / 0 / 2,414 / 0 | 14,680 | 0 |
| **U union: single scan, then (a)** | 1,935 / 0 / 0 / 11,744 / 0 | 2,088 / 0 / 0 / 3,213 / 0 | 1,703 / 1,222 / 0 / 2,376 / 0 | 9,563 / 109 / 0 / 1,340 / 0 | **15,289** | **0** |
| X exclusion 60 m ahead | 1,891 / 0 / **1** / 11,787 / 0 | 2,094 / 13 / 0 / 3,194 / 0 | 1,817 / 1,226 / 0 / 2,258 / 0 | 9,247 / 390 / **1** / 1,374 / 0 | 15,049 | 2 |
| X exclusion 30 m ahead | 1,865 / 0 / **1** / 11,813 / 0 | 2,084 / 13 / 0 / 3,204 / 0 | 1,634 / 1,110 / 0 / 2,557 / 0 | 9,255 / 390 / **1** / 1,366 / 0 | 14,838 | 2 |
| X exclusion 100 m ahead | 1,890 / 0 / **1** / 11,788 / 0 | 2,098 / 13 / 0 / 3,190 / 0 | 1,870 / 1,223 / 0 / 2,208 / 0 | 9,255 / 390 / **1** / 1,366 / 0 | 15,113 | 2 |
| J joint tail of min(S, G) | 1,921 / 0 / **7** / 11,751 / 0 | 2,072 / 11 / 0 / 3,218 / 0 | 1,916 / 1,328 / 0 / 2,057 / 0 | 9,127 / 376 / 0 / 1,509 / 0 | 15,036 | 7 |
| G lead test alone | 1,945 / 0 / 0 / 11,734 / **1** | 2,110 / 12 / 0 / 3,179 / 0 | 2,028 / 1,309 / 0 / 1,964 / 0 | 9,187 / 397 / 0 / 1,428 / 0 | 15,270 | 1 |
| T tail start 0.8 | 1,838 / 0 / 0 / 11,841 / 0 | 2,020 / 10 / 0 / 3,271 / 0 | 1,387 / 882 / 0 / 3,032 / 0 | 9,031 / 365 / 0 / 1,616 / 0 | 14,276 | 0 |
| T tail start 0.95 | 1,892 / 0 / 0 / 11,787 / 0 | 1,925 / 6 / 0 / 3,370 / 0 | 1,368 / 857 / 0 / 3,076 / 0 | 8,931 / 359 / 0 / 1,722 / 0 | 14,116 | 0 |
| E plug-in exponential tail | 1,864 / 0 / 0 / 11,815 / 0 | 1,986 / 9 / 0 / 3,306 / 0 | 1,399 / 893 / 0 / 3,009 / 0 | 8,958 / 362 / 0 / 1,692 / 0 | 14,207 | 0 |

Road Trip development routes, accumulated query (two tests; stored odometry / repair A). The false column holds the
out-of-map answers of the city route; the map rule's 6 / 5 are those that F removes ([final_design_f.md](../final_design_f.md) section 5).

| Rule | city route, stored | city route, A | short road, stored | short road, A |
|---|---|---|---|---|
| (a) map rule | 25,091 / 9 / 0 / 979 / 6 | 25,092 / 7 / 0 / 980 / 5 | 1,432 / 5 / 0 / 1,451 / 0 | 1,465 / 5 / 0 / 1,418 / 0 |
| (b) fixed pair | 25,042 / 9 / 0 / 1,028 / 0 | 25,042 / 6 / 0 / 1,031 / 0 | 1,500 / 8 / 0 / 1,380 / 0 | 1,517 / 9 / **1** / 1,361 / 0 |
| U union | 25,103 / 6 / 0 / 970 / 13 | 25,102 / 7 / 0 / 970 / 12 | 1,494 / 1 / 1 / 1,392 / 0 | 1,508 / 1 / 1 / 1,378 / 0 |
| X 60 m ahead | 25,094 / 9 / 0 / 976 / 11 | 25,095 / 7 / 0 / 977 / 9 | 1,432 / 5 / 0 / 1,451 / 0 | 1,464 / 5 / 0 / 1,419 / 0 |
| J joint | 25,094 / 9 / 0 / 976 / 12 | 25,095 / 8 / 0 / 976 / 9 | 1,443 / 5 / 0 / 1,440 / 0 | 1,477 / 5 / 1 / 1,405 / 0 |
| G alone | 25,104 / 11 / 0 / 964 / 18 | 25,107 / 10 / 0 / 962 / 18 | 1,503 / 9 / 3 / 1,373 / 0 | 1,517 / 9 / 5 / 1,357 / 0 |

The union rows of the Road Trip inherit the two-test false answers of the single scan (9 out-of-map, 1 short road).
With F on both looks and repair A (`rt_union.py`), per direction, found / near / wrong / refused / out-of-map:

| Route, direction | single scan + F | accumulated A + F | union + F |
|---|---|---|---|
| city route, same | 20,510 / 3 / 0 / 1,897 / 0 | 21,982 / 5 / 0 / 423 / 0 | 21,993 / 3 / 0 / 414 / 0 |
| city route, opposite | 2,611 / 0 / 0 / 1,058 / 0 | 3,109 / 2 / 0 / 558 / 0 | 3,112 / 1 / 0 / 556 / 0 |
| short road, same | 775 / 0 / 0 / 568 / 0 | 800 / 5 / 0 / 538 / 0 | 817 / 0 / 0 / 526 / 0 |
| short road, opposite | 626 / 0 / 0 / 919 / 0 | 665 / 0 / 0 / 880 / 0 | 691 / 0 / 0 / 854 / 0 |

(Out-of-map queries: city route same 5,938, opposite 4,128; refused counts exclude them.)

Reasons and reading per candidate:

- **U union.** Reason: the single scan and the accumulated query fail on different queries (the accumulated query
  loses answers beside the map drive, where the window overlaps the map only partly and its count stays low). Each
  look keeps its own map rule, so each keeps its rate. Result: the most found answers at 0 false answers on every
  development set with F. Against the fixed pair it finds less on MulRan across sessions (1,703 against 2,266) and on
  KITTI (1,935 against 1,939), more on NCLT and MulRan loop closure. The combined rate of two looks is at most twice
  the rate of one (both at 1e-3); no false answer appeared. Cost: a second query on the refused scans only.
- **X exclusion ahead.** Reason: section 3.3; the own place of an accumulated view extends ahead along the map path.
  It lowers the levels (60 m ahead: Riverside01 count level 134.7 -> 105.8, lead 70.6 -> 63.4; NCLT 47.5 -> 41.8) and finds +881 on the car sets, but the
  two wrong answers (KITTI, min(S, G) 3.18; NCLT, 3.36) pass. Their F was not computed (`dev.pkl` holds no object
  count), so F could remove them; not checked. Without that check X fails the zero rule.
- **J joint tail.** Reason: S >= 3 and G >= 3 bounds the joint rate by 1e-3 from above; with S and G dependent but not
  equal (Spearman 0.44-0.61 over the views) the joint rate is lower, so the rule is stricter than its stated rate. A
  tail of min(S, G) over the views sets the joint rate. It adds 7 wrong answers on KITTI: the views' joint tail is too
  light for the KITTI negatives.
- **G alone.** The analogue of the fixed pair inside the map rule. It gives a control answer on KITTI, 18 out-of-map
  answers on the city route and 3-5 wrong answers on the short road. The fixed pair avoids these only because its
  threshold was set above the largest development false lead.
- **T, E (fit form).** Within -0.4 % to +0.8 % of the found sum; 0 false answers on the car sets. Not the cause.

## 5. Single scan, same candidates (for the contrast)

Two tests, car development found sum (KITTI + MulRan lc + MulRan xs + NCLT): map rule 13,331; fixed pair (the
accumulated pair applied to the single scan, g > 45.375) 8,342; G alone 13,898 with 3 wrong (MulRan xs); J 13,874 with
20 wrong (MulRan xs). The map rule wins here: the single-scan leads of right answers are low on NCLT (median 37.9),
so a lead threshold high enough for the city route false answers refuses most NCLT answers (test sets: -47 %,
rule_gain_final.md section 5). For the accumulated query the lead of right answers is high on every
car set (median 79-302), so one lead threshold costs little there.

## 6. Sensitivity of the accumulated query to its own values

### 6.1 Window length, corner cap, landmark cap (car, stored odometry)

Sample of the tilt test (1,000 own queries; all control queries: NCLT 564, MulRan 531), as
[sensitivity.md](sensitivity.md). Each value is set for the query and for the accumulated map views; the map-only
step runs again on the own map and on the control map. Default run checked: every pick, count and lead equals the
stored rows of the tilt test; every view equals the stored map-only file (largest difference 0.0). Entries:
found / near / wrong / refused with three tests (S, G, F); control answers 0 in every cell unless noted; the fixed pair
in brackets (found; it is not re-chosen); levels theta / delta of the own map.

| Value (default) | Step | NCLT | MulRan | landmarks per query, median (NCLT / MulRan) |
|---|---|---|---|---|
| default | - | 832 / 40 / 0 / 128 (788); 47.5 / 28.7 | 249 / 163 / 0 / 588 (434); 134.7 / 70.6 | 778 / 1255 |
| window length, m (60) | 30 | 839 / 7 / 0 / 154 (680); 36.5 / 21.4 | 293 / 200 / 0 / 507 (388); 78.5 / 50.5 | 445 / 718 |
| window length, m (60) | 45 | 853 / 28 / 0 / 119 (768); 43.9 / 25.2 | 263 / 183 / 0 / 554 (432); 114.8 / 62.1 | 670 / 1076 |
| window length, m (60) | 90 | 838 / 68 / 0 / 94 (812); 48.6 / 30.8 | 175 / 49 / 0 / 776 (446, pair false **1**); 190.8 / 88.1 | 1110 / 1773 |
| window length, m (60) | 120 | 832 / 77 / 0 / 91 (817); 51.2 / 31.7 | 49 / 1 / 0 / 950 (438, pair false **2**); 250.1 / 99.0 | 1448 / 1875 |
| corners per earlier scan (64) | 32 | 852 / 25 / 0 / 123 (715); 36.0 / 21.6 | 167 / 87 / 0 / 746 (431); 132.3 / 54.5 | 618 / 1095 |
| corners per earlier scan (64) | 48 | 862 / 29 / 0 / 109 (768); 40.0 / 24.4 | 195 / 112 / 0 / 693 (430); 137.2 / 58.6 | 698 / 1175 |
| corners per earlier scan (64) | 96 | 828 / 44 / 0 / 128 (825); 56.3 / 34.6 | 323 / 208 / 0 / 469 (435, pair false **1**); 131.4 / 77.9 | 931 / 1415 |
| corners per earlier scan (64) | 128 | 833 / 45 / 0 / 122 (834); 58.4 / 38.2 | 330 / 211 / 0 / 459 (430, pair false **1**); 140.7 / 88.2 | 1085 / 1574 |
| landmarks per query at most (2,000) | 1000 | 834 / 41 / 0 / 125 (786); 46.9 / 28.2 | 83 / 17 / 0 / 900 (424); 143.2 / 59.3 | 778 / 884 |
| landmarks per query at most (2,000) | 1500 | 832 / 40 / 0 / 128 (788); 47.5 / 28.7 | 246 / 143 / 0 / 611 (432); 134.7 / 70.6 | 778 / 1252 |

- **No false answer of the map rule in any cell** (two and three tests; 1,095 control queries per cell). The fixed pair
  g > 45.375 gives a wrong answer on MulRan at window 90 and 120 m and a control answer at window 120 m and corner
  caps 96 and 128.
- **NCLT is not sensitive**: found 828-869 in every cell (default 832; within 5 %), the window 30 m loses near answers
  only.
- **MulRan (Riverside03 against Riverside01) is sensitive**: corner cap 96 finds +30 % (323 against 249), cap 48
  -22 %; window 30 m +18 %, window 90 m -30 %, window 120 m -80 % (49). A longer window raises the count level of the
  views faster than the count of the other session's true answers (theta 134.7 -> 190.8 -> 250.1), and the 2,000-landmark
  cap drops the oldest scans (median 1,773-1,875 landmarks). The landmark cap 1,000 loses 67 % on MulRan and nothing on
  NCLT; 1,500 changes little (the cap rarely binds at 60 m).
- Against the fixed pair the map rule loses on MulRan in every cell (pair 388-446 found); the size of the gap moves
  with the window and the corner cap, so the gap is not a fixed property of the rule. This is a measurement, not a
  choice: no value here is proposed as a new default, and the sample is the development data on which any such choice
  would be made.


### 6.2 First guess of repair A (short road, repair A)

The first guess of each GICP step is scaled by k on top of repair A; the odometry of the nine short-road drives was
made again for each k (`odo_k.py`; k = 1 equals the stored repair-A files within 1.4e-14 and the queries equal the
stored rows on every query); map statistics unchanged (they do not use the query odometry). Found / near / wrong /
refused, three tests (two tests give the same numbers in every cell):

| k (1 = repair A) | odometry steps that differ from repair A by more than 5 cm | same direction (1,343) | opposite direction (1,545) |
|---|---|---|---|
| 0.5 | 2,176 of 17,410 (12.5 %) | 800 / 5 / 0 / 538 | 665 / 0 / 0 / 880 |
| 0.75 | 1,673 (9.6 %) | 800 / 5 / 0 / 538 | 665 / 0 / 0 / 880 |
| 1 | 0 | 800 / 5 / 0 / 538 | 665 / 0 / 0 / 880 |
| 1.5 | not finished (GICP slow: 38 min per drive; 3 of 9 drives at the time of writing) | - | - |
| 2 | 10,688 (61 %); the chain diverges on 8 of 9 drives (1,659 steps not finite) | 745 / 0 / 0 / 598 | 625 / 0 / 0 / 920 |

- A smaller first guess (0.5, 0.75) changes 10-13 % of the steps but no answer: GICP converges to the same pose
  within the accumulated window wherever it matters.
- A guess twice too large makes the odometry run away (each step starts from a doubled step). The accumulated query
  then loses 7 % (same direction) and 6 % (opposite) of the found answers and **gives no false answer**: the windows
  with a broken odometry do not reach the count and lead levels.
- k = 1.5: `scripts/acc_rule/rtk_chain.sh` continues; `rt_k_table.py` writes the row to `rt_k_table.json` when it ends.

## 7. Recommendation

- Keep the map rule of the accumulated query as it is. The 5 % gap against one fixed lead is the price of zero false
  answers with statistics from the map alone: every looser statistic tried here (exclusion ahead, joint tail, lead
  alone) gives false answers on development data, and the fixed lead was set on the same development false answers
  and gives 10 false answers on locked data ([rule_gain_final.md](rule_gain_final.md)).
- If more found answers are wanted, adopt the **union** (single scan first, accumulated query where it refuses): +8 %
  over the accumulated map rule on the car development sets, 0 false answers on every development set with F, no new
  value. Write it as two looks, each with its own map rule; state that the combined rate bound is twice 1e-3.
- The exclusion ahead (X) is the best-founded change of the statistic itself. It needs the object count of the two
  development queries it gets wrong before it can be judged (F may remove them); this needs the dev rows run again
  with the engine's object count (NCLT 2012-05-26 / 08-20, KITTI development), about 1 h of GPU.
- To run again if the union were adopted: the union rows of every locked set (no engine run: the single-scan and
  accumulated rows with F and repair A exist for all car sets and the Road Trip; one join per set), the out-of-map
  and control lines of calibration.md for the union, the run-time tables (second query on refused scans), and the
  paper tables of the accumulated row. If X were adopted: the map-only step is not needed again (offline from the
  stored map files), but S, G and the decision of every accumulated row, all control and out-of-map lines, and the
  hard out-of-map queries.

## 8. Limits

- Car rows with the stored odometry only (repair A not on disk for the development drives; NAS too slow today). On
  NCLT test data repair A added 7 % found answers ([final_design_f.md](../final_design_f.md) section 8), so the car
  numbers here are below those of the design with A.
- Two tests on the car rows (no object count in `dev.pkl`); F only removes answers.
- The fixed pair is optimal in-sample on these rows; its 0 false answers here hold by construction.
- One development set dominates the gap (Riverside03 across sessions, 879 of 1,283), with an offset truth
  ([truth_corrected.md](truth_corrected.md)); many of its answers are near, not found.
- Section 6 uses a 1,000-query sample per set; on MulRan 5 % of the found answers is about 13 queries.
