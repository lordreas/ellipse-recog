# Calibration of the decision rule: set false-answer rate against measured rate (2026-12-23)

Question (reviewer pass on the paper outline, reviewer1.md E.2 and G2): the claim "the false-answer rate that is set
is the rate that is measured" rested on one number, 9 false answers in 10,066 out-of-map queries of the Road Trip city
route (a development area). This document measures it on every stored data set with out-of-map queries, on new hard
out-of-map queries, and tests the parts of the rule. Nothing of the method was changed or tuned: the frozen final
design (docs/map_null.md section 13; accumulation row section 15) is measured as it is.

## Terms

- **The rule** (map-null rule, docs/map_null.md "Freeze"): every view of a map (the map landmarks one map keyframe
  observed, in its frame) runs as a query against the same map; hypotheses within 30 m of the view are dropped; on the
  first 5 remaining hypotheses the best count b and its lead l (b minus the best other place more than 5 m away) are
  recorded. Per statistic: u = 90% value of the views, sigma = mean excess above u, m = number of views above u. The
  **tail probability** of a value x is P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u (a Lomax tail, the predictive
  form of an exponential tail), and the rank share (1 + views at or above x) / (V + 1) below u (V = views). A query is
  answered if P(s) <= eps for its count s and P(g) <= eps for its lead g. S = -log10 P(s), G = -log10 P(g).
- **Set rate eps**: the level of each of the two tests. The frozen value is 1e-3. Here eps = 1e-1, 3e-2, 1e-2, 3e-3,
  1e-3, 3e-4, 1e-4 are applied to the stored S and G (answer if min(S, G) >= -log10 eps). Both tests must pass, so
  the set rate of the whole decision is at most eps.
- **Out-of-map query**: no map entry near the query; every answer is false. **Control query**: a query run against
  the map of another place. **Measured rate**: false answers / out-of-map queries.
- **Intervals**: exact = Clopper-Pearson 95% interval (scans taken as independent); by drive = 95% percentile
  interval of a bootstrap over drives (blocks = query drives, 4,000 draws; scans 5 m apart on one drive are
  dependent). **Places**: distinct true places of the false answers (single-linkage groups, links shorter than 50 m).
- **Found**: answer within 2 m and 5 deg of the truth. **Wrong**: more than 15 m from the truth.
- **Six car sets**: KITTI global localisation (kgl), KITTI loop closure (klc), MulRan loop closure (mlc), MulRan
  across sessions (mxs), NCLT, MulRan Sejong (docs/paper_tables.md). Single scan = `ours_uf`; accumulation =
  `ours_ufa`.

Code: `scripts/calibration/` (`common.py` rule in vector form and intervals, `rows.py` stored rows, `hard.py`
experiment 2 runs, `analyze.py` tables and figure, `chain.sh` and `chain2.sh` GPU chains; order: `rows.py all`, `hard.py plan`,
`chain.sh`, `analyze.py e1 ... e7`, `analyze.py sel`, `chain2.sh`, `analyze.py e8 red fig`). Rows (any rule can be applied later):
`/media/leonard/T9/ellipse-recog/calibration/` (`rows/*.parquet`: s, g, S, G, stored counts of the first 5
hypotheses, truth position, distance to the map; `views/<stat>/<data>/<map>.npz`: b and l of every map view;
`hard/rows/*.jsonl`: all 50 hypotheses of every experiment-2 query with count, position, yaw, votes;
`hard/views/*.npz`: 1,000 map views per map with votes; `hard/rows/reduced.jsonl`: the rebuilt-map check). Tables: `data/work/demos/calibration/e*.json`, check figure
`data/work/demos/calibration/calibration_check.png`.

## 1. Set rate against measured rate (stored rows; `analyze.py e1`)

**How run.** The stored test rows of the final design (no method run again) with the stored S and G; the decision
applied at every eps. Out-of-map lines:

- **Car control**: the control queries of the six car sets (another place's map; 16,758 queries, 18 drives).
- **Car outside the map**: own queries of the six car sets more than 50 m from every map entry at query time
  (true positions; docs/eval_overlap.md distance; for loop closure the map at query time). These are the first
  visits of the loop-closure sets and the parts of the drive that the map does not cover. 26,916 queries, 14 drives.
  No answer of these rows lies within 15 m of the truth at any eps >= 1e-2; at 1e-1 six (4 KITTI global
  localisation, 2 KITTI loop closure, all 53-55 m from the map) are within 15 m and are not counted as false.
- **Road Trip city route** (Glen Shields 2020 map; development area): queries more than 200 m from the map route,
  10,066 queries, 11 query drives (docs/boreas_rt.md).
- **Road Trip farm on the freeway map**: farm drives against the freeway map, queries more than 200 m from it;
  5,448 queries, 3 drives.
- **Joint maps without the own map** (docs/scale_lookup.md 13, steps x and xj): 1,000 queries of one set against
  distractor parts only (10 to 1,000 km); statistics of the own map (rule A, as deployed). Development (k13, n0526;
  6,000 rows) and test (kitti00, dcc02, nclt0204; 15,000 rows). The same 1,000 scans run at every step: one block
  per query set.

False answers k (in brackets the distinct places) of n out-of-map queries, single scan:

| Line | n | 0.1 | 0.03 | 0.01 | 0.003 | 0.001 | 0.0003 | 0.0001 |
|---|---|---|---|---|---|---|---|---|
| Car control, KITTI global loc. | 7,135 | 19 (6) | 2 (1) | 1 (1) | 0 | 0 | 0 | 0 |
| Car control, KITTI loop closure | 1,718 | 12 (9) | 1 (1) | 0 | 0 | 0 | 0 | 0 |
| Car control, MulRan loop closure | 2,145 | 4 (3) | 1 (1) | 0 | 0 | 0 | 0 | 0 |
| Car control, MulRan across sessions | 815 | 4 (3) | 1 (1) | 0 | 0 | 0 | 0 | 0 |
| Car control, NCLT | 2,799 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Car control, MulRan Sejong | 2,146 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Car outside the map, KITTI global loc. | 4,120 | 23 (6) | 3 (2) | 0 | 0 | 0 | 0 | 0 |
| Car outside the map, KITTI loop closure | 12,164 | 307 (45) | 40 (21) | 6 (6) | 0 | 0 | 0 | 0 |
| Car outside the map, MulRan loop closure | 10,196 | 92 (29) | 23 (9) | 7 (3) | 1 (1) | 1 (1) | 0 | 0 |
| Car outside the map, MulRan across sessions | 233 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Car outside the map, NCLT | 203 | 10 (3) | 3 (3) | 0 | 0 | 0 | 0 | 0 |
| **All car control** | 16,758 | 39 (21) | 5 (4) | 1 (1) | 0 | 0 | 0 | 0 |
| **All car outside the map** | 26,916 | 432 (83) | 69 (35) | 13 (9) | 1 (1) | 1 (1) | 0 | 0 |
| **Road Trip city route, > 200 m** | 10,066 | 531 (57) | 137 (40) | 42 (19) | 16 (9) | 9 (5) | 1 (1) | 1 (1) |
| Road Trip farm on the freeway map, > 200 m | 5,448 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Joint maps, development | 6,000 | 185 (10) | 50 (12) | 13 (7) | 3 (3) | 0 | 0 | 0 |
| Joint maps, test | 15,000 | 139 (12) | 35 (11) | 12 (9) | 3 (3) | 0 | 0 | 0 |

(Proof 2026-12-25: the places of the two KITTI lines "outside the map" are corrected to 6, 45 and 21; before 8, 46
and 22. The pooled row was right.)

Measured rate per 1,000 with the exact interval and the interval by drive (the calibration figure; numbers in
`figure_rows.json`):

| Line | eps 0.1 | 0.03 | 0.01 | 0.003 | 0.001 |
|---|---|---|---|---|---|
| All car control | 2.33 [1.66, 3.18; 0, 5.88] | 0.30 [0.10, 0.70; 0, 0.73] | 0.06 [0, 0.33; 0, 0.19] | 0 [0, 0.22] | 0 [0, 0.22] |
| All car outside the map | 16.1 [14.6, 17.6; 8.1, 23.1] | 2.56 [2.00, 3.24; 1.44, 3.98] | 0.48 [0.26, 0.83; 0.15, 1.00] | 0.04 [0, 0.21; 0, 0.14] | 0.04 [0, 0.21; 0, 0.14] |
| Road Trip city route | 52.8 [48.5, 57.3; 45.1, 58.5] | 13.6 [11.4, 16.1; 8.8, 17.9] | 4.17 [3.01, 5.64; 1.86, 6.58] | 1.59 [0.91, 2.58; 0.53, 2.67] | 0.89 [0.41, 1.70; 0.22, 1.58] |
| Road Trip farm on freeway map | 0 [0, 0.68] | 0 | 0 | 0 | 0 |
| Joint maps, test | 9.27 [7.80, 10.9; 0, 27.6] | 2.33 [1.63, 3.24; 0, 7.00] | 0.80 [0.41, 1.40; 0, 2.40] | 0.20 [0.04, 0.58; 0, 0.60] | 0 [0, 0.25] |
| Joint maps, development | 30.8 [26.6, 35.5; 0, 61.7] | 8.33 [6.19, 11.0; 0, 16.7] | 2.17 [1.15, 3.70; 0, 4.33] | 0.50 [0.10, 1.46; 0, 1.00] | 0 [0, 0.61] |

![Set rate against measured rate](figures/calibration/calibration_check.png)

Figure: measured rate with the exact interval per line (open triangles: upper bound where no false answer was
measured); the dashed line is measured = set.

City route at 1e-3: 9 false answers from 5 places in 4 of the 11 drives (four of them two reversed answers on one
road in two drives); at 3e-4 and 1e-4 one (drive 2024-12-03-13-13, scan 861: S 4.39, G 6.70).

Accumulation row (`ours_ufa`, statistics of section 15; out of the map = more than 120 m from every map entry,
because its window reaches 60 m back and right answers were seen up to 73 m from the map): all car control 63 / 2 /
0 / 0 / 0 / 0 / 0 false answers of 16,758 at eps 0.1 ... 1e-4; all car outside the map 110 / 16 / 1 / 0 / 0 / 0 / 0
of 13,645. (The one accumulation false answer of the test runs, KITTI 08 frame 913, is 66 m from the map and is not
in this line.) These accumulated lines hold the car queries only. The Road Trip city route, more than 200 m from
the map, with the accumulated query at eps 1e-3: 6 of 10,066 (stored odometry, two tests), 5 of 10,066 (A odometry,
two tests), 0 of 10,066 (A odometry, with F) (added 2026-12-25, docs/final_design_f.md section 4).

**What it shows.** On every line the measured rate is at or below the set rate at every eps. The city route is the
hardest line and sits at about half the set rate at every level (0.53 at 0.1, 0.45 at 0.03, 0.42 at 0.01, 0.53 at
3e-3, 0.89 at 1e-3); the other lines are 3 to 100 times below it. Control queries against another city are easy
negatives: they reach the set rate nowhere. The rate is not one number: it depends on how much the out-of-map place
looks like the map (experiment 6).

## 2. Hard out-of-map queries (`hard.py`, `analyze.py e2`)

**How run.** Queries that do have a place in the map are made out-of-map by taking that place away. Sample (fixed
seed 0): 2,000 own queries per car set with a map entry within 5 m of the truth (12,000), and 1,000 per Road Trip
route other than the city route with the map route within 5 m (5,000: farm loop, short road, loops of 2025-08-06,
2024-12-04, 2025-07-18). Maps: the deployed map of each set; for the loop-closure sets the last block map of each
drive (the map at its end, rebuilt from the cached landmarks), so the statistics are those of that block map.

The method runs once per query on the full map and returns its 50 best hypotheses (the deployed run keeps 5; the
first 5 of the 50 equal the stored deployed run exactly, checked on 150 queries). The evaluator then drops every
hypothesis within 30 m of the true position and applies the deployed rule (best count and lead on the first 5
remaining hypotheses). This is the same construction as the map views of the rule, so the query is judged as the
rule assumes a view is. It is harder than a map rebuilt without the place: the map landmarks near the truth stay in
the map and still support poses just beyond 30 m. A check on 115 rebuilt maps follows below.

Two statistics: **A**, the statistics of the full map as deployed; **B**, the statistics measured again on the map
without the hole (views within 30 m of the true position dropped; hypotheses within 30 m of the true position dropped
from every remaining view; then u, sigma, m again). Third number: rank form (experiment 3) with A.

False answers A / B / rank:

| Set | queries | 0.1 | 0.03 | 0.01 | 0.003 | 0.001 | 0.0003 | 0.0001 |
|---|---|---|---|---|---|---|---|---|
| KITTI global loc. | 2,000 | 68 / 70 / 68 | 17 / 18 / 17 | 3 / 3 / 3 | 2 / 1 / 2 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| KITTI loop closure | 2,000 | 108 / 111 / 107 | 36 / 39 / 36 | 10 / 14 / 10 | 1 / 5 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| MulRan loop closure | 2,000 | 140 / 146 / 139 | 48 / 53 / 49 | 16 / 23 / 16 | 6 / 11 / 5 | 2 / 5 / 0 | 0 / 3 / 0 | 0 / 1 / 0 |
| MulRan across sessions | 2,000 | 63 / 72 / 62 | 11 / 13 / 11 | 1 / 3 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| NCLT | 2,000 | 108 / 109 / 108 | 23 / 23 / 30 | 12 / 12 / 14 | 4 / 6 / 3 | 4 / 4 / 1 | 3 / 3 / 0 | 2 / 3 / 0 |
| MulRan Sejong | 2,000 | 51 / 52 / 51 | 7 / 7 / 8 | 1 / 2 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Road Trip farm loop | 1,000 | 9 / 9 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Road Trip short road | 1,000 | 10 / 9 / 9 | 2 / 2 / 2 | 2 / 2 / 2 | 2 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Road Trip loop 2025-08-06 | 1,000 | 49 / 49 / 49 | 3 / 3 / 8 | 2 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 0 | 0 / 1 / 0 |
| Road Trip loop 2024-12-04 | 1,000 | 16 / 16 / 16 | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Road Trip loop 2025-07-18 | 1,000 | 31 / 31 / 31 | 7 / 7 / 7 | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Pooled, statistics A (rate per 1,000, exact interval, places; B in the last column):

| eps | six car sets (n 12,000) | B | Road Trip, five routes (n 5,000) | B |
|---|---|---|---|---|
| 0.1 | 538: 44.8 [41.2, 48.7], 171 places | 560 | 115: 23.0 [19.0, 27.5], 68 places | 114 |
| 0.03 | 142: 11.8 [10.0, 13.9], 63 | 153 | 14: 2.8 [1.5, 4.7], 11 | 14 |
| 0.01 | 43: 3.6 [2.6, 4.8], 26 | 57 | 6: 1.2 [0.4, 2.6], 5 | 5 |
| 0.003 | 13: 1.08 [0.58, 1.85], 8 | 23 | 3: 0.60 [0.12, 1.75], 3 | 3 |
| **0.001** | **6: 0.50 [0.18, 1.09], 4** | 10 | **1: 0.20 [0.01, 1.11], 1** | 1 |
| 0.0003 | 3: 0.25 [0.05, 0.73], 2 | 6 | 1: 0.20 [0.01, 1.11], 1 | 1 |
| 0.0001 | 2: 0.17 [0.02, 0.60], 2 | 4 | 0: 0 [0, 0.74] | 1 |

The 7 false answers at 1e-3 (6 car, 1 Road Trip) all lie 31 to 45 m from the truth, on the same road just beyond the
30 m hole (NCLT 3 of 4 with the heading reversed; MulRan KAIST03 two scans of one place). Of the 49 hard queries
with min(S, G) >= 2, 37 answer within 60 m of the truth.

**What it shows.** On hard out-of-map queries the measured rate is at or below the set rate at every eps from 0.1 to
1e-3 (0.45, 0.39, 0.36, 0.36, 0.50 times eps for the car sets; 0.09 to 0.23 times eps for Road Trip). Below 1e-3 the car sets
reach 0.8 eps at 3e-4 and 1.7 eps at 1e-4 (2 false answers; interval [0.02, 0.60] per 1,000 includes 0.1): the far
tail is not resolved by 12,000 queries. Statistics measured again without the place (B) give 1.7 to 2 times more false
answers than A at 3e-3 and below (1e-3: 10 against 6, still 0.83 eps; 1e-4: 4, 3.3 eps): the views near the hole carry part of the
tail. NCLT is the hardest set (4 at 1e-3, 2e-3 = 2 eps on its 2,000 queries; 3 places): its map has few views per
road (one drive along a campus grid) and the answers at 31-45 m are partly the same road in the other direction.
False answers here are places just past the hole: the risk of the rule on a query without its place in the map is a
pose some tens of metres off, not a pose in another part of the map.

**Check on rebuilt maps (`hard.py reduced`, `analyze.py sel`, `analyze.py red`).** For 95 of the hard queries the map
was built again from the cached landmarks without the keyframes within 30 m of the true position (86-99% of the
keyframes kept) and the query run once on it; statistics A. The 95: all 49 hard queries with min(S, G) >= 2 and 46
others (up to 6 per set at random, fixed seed; fewer for Road Trip to stay within the time).

| min(S, G) at least | hard construction: passes | rebuilt map: passes | of them within 15 m of the truth (right) | false |
|---|---|---|---|---|
| 2 (eps 1e-2) | 49 | 22 | 12 | 10 |
| 3 (eps 1e-3) | 7 | 7 | 6 | **1** |

Of the 7 hard false answers at 1e-3, 6 fall below the level on the rebuilt map (their count drops by 2 to 26, the lead
more); one stays (NCLT 2012-03-17 scan 17136, answer 41 m from the truth on the same road). The other 6 passes on
rebuilt maps are right answers: map landmarks seen from keyframes 30-60 m away still cover the place. The hard
construction of experiment 2 is therefore the harder test: it leaves the landmarks of the place in the map but forbids
the right answer.

## 3. Rank-based p-value as a control (`analyze.py e3`)

**How run.** The same decision with the plain rank form p = (1 + views at or above x) / (V + 1) for both statistics
(no tail fit; the smallest possible value is 1 / (V + 1), so a map with V views cannot answer below that level). Same
views, same rows.

False answers, tail fit / rank form, and in brackets the share of rows whose map has enough views to reach eps with
ranks:

| Line | n | 0.01 | 0.003 | 0.001 | 3e-4 | 1e-4 |
|---|---|---|---|---|---|---|
| All car control | 16,758 | 1 / 1 (100%) | 0 / 0 (84%) | 0 / 0 (61%) | 0 / 0 (2%) | 0 / 0 (0%) |
| All car outside the map | 26,916 | 13 / 9 (81%) | 1 / 1 (61%) | 1 / 0 (19%) | 0 / 0 (1%) | 0 / 0 (0%) |
| Road Trip city route | 10,066 | 42 / 36 (100%) | 16 / 15 (100%) | **9 / 4** (100%) | 1 / 0 (0%) | 1 / 0 (0%) |
| Joint maps, test | 15,000 | 12 / 14 (100%) | 3 / 0 (100%) | 0 / 0 (67%) | 0 / 0 (33%) | 0 / 0 (0%) |
| Joint maps, development | 6,000 | 13 / 17 (100%) | 3 / 0 (100%) | 0 / 0 (50%) | 0 / 0 (50%) | 0 / 0 (0%) |

Found / false (wrong + control) answers on all queries of the six car sets:

| Set | form | 0.01 | 0.003 | 0.001 | 3e-4 |
|---|---|---|---|---|---|
| KITTI global loc. | tail / rank | 2,515 / 3; 2,516 / 3 | 2,494 / 2; 1,502 / 2 | 2,466 / 0; **263** / 0 | 2,442 / 0; 0 / 0 |
| KITTI loop closure | tail / rank | 3,057 / 7; 3,022 / 3 | 3,016 / 0; 2,676 / 0 | 2,958 / 0; **994** / 0 | 2,900 / 0; 0 / 0 |
| MulRan loop closure | tail / rank | 10,089 / 9; 10,093 / 8 | 9,998 / 1; 9,892 / 1 | 9,890 / 1; 7,713 / 0 | 9,792 / 0; 0 / 0 |
| MulRan across sessions | tail / rank | 3,104 / 0; 3,105 / 0 | 2,978 / 0; 2,998 / 0 | 2,886 / 0; 2,937 / 0 | 2,787 / 0; 0 / 0 |
| NCLT | tail / rank | 22,495 / 5; 22,645 / 8 | 21,682 / 1; 19,479 / 0 | 20,858 / 0; 17,939 / 0 | 19,826 / 0; 14,365 / 0 |
| MulRan Sejong | tail / rank | 12,270 / 0; 12,107 / 0 | 10,921 / 0; 11,093 / 0 | 9,579 / 0; 10,466 / 0 | 8,031 / 0; 9,568 / 0 |

**What it shows.** Where the rank form can answer (maps with V + 1 >= 1 / eps), the two forms give about the same
found answers at 0.01 and the rank form gives the same or fewer false answers. At 1e-3 the rank form is silent on
most KITTI maps (263 against 2,466 found on KITTI global localisation; 994 against 2,958 on KITTI loop closure; the
block maps have fewer than 999 views) and on NCLT it loses 2,919 found answers; on the large maps (MulRan across
sessions, Sejong: 2,044-8,997 views) it finds 51 and 887 more, because there the empirical tail is lighter than the
fit. On the city route at 1e-3 the rank form has 4 false answers against 9: the tail fit there is lighter than the
empirical tail of the lead (experiment 5). The tail fit is what lets small maps answer at 1e-3; its price is a
dependence on the tail shape.

## 4. Joint rate and dependence of the two tests (`analyze.py e4`)

Out-of-map rows that pass the count test alone / the lead test alone / both:

| Line | n | 0.1 | 0.01 | 0.003 | 0.001 |
|---|---|---|---|---|---|
| All car control | 16,758 | 81 / 437 / 39 | 2 / 15 / 1 | 0 / 2 / 0 | 0 / 0 / 0 |
| All car outside the map | 26,916 | 1,241 / 1,559 / 438 | 120 / 64 / 13 | 26 / 16 / 1 | 6 / 7 / 1 |
| Road Trip city route | 10,066 | 944 / 890 / 531 | 94 / 82 / 42 | 40 / 26 / 16 | 19 / 15 / 9 |
| Road Trip farm on freeway map | 5,448 | 0 / 60 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Joint maps, test | 15,000 | 275 / 615 / 139 | 20 / 26 / 12 | 4 / 6 / 3 | 1 / 2 / 0 |
| Joint maps, development | 6,000 | 361 / 417 / 185 | 25 / 35 / 13 | 6 / 12 / 3 | 1 / 1 / 0 |

Proof 2026-12-25: this table does not leave out the own rows with an answer within 15 m of the truth (experiment 1
does). With that mask the car line has 432 at 0.1 and, at 1e-3, 6 / 6 / 1 (the seventh lead pass is KITTI 08 frame
1898, a right answer 0.63 m from the truth).

**What it shows.** The two tests are strongly dependent on out-of-map queries: on the city route about half of the
rows that pass one test pass the other too (at 1e-3: 19 and 15 alone, 9 both; independence would give 0.03). The
joint rate is therefore close to the rate of the stricter single test, not to its square: the set rate of the whole
decision is eps (not eps^2), and the measured joint rate is 0.4-0.9 eps on the city route. Each test alone also
stays near or below eps on the city route (count 1.9e-3 and lead 1.5e-3 at 1e-3, 9.3e-3 and 8.1e-3 at 1e-2): the
count test alone is up to 1.9 times the set rate there, so the lead test is needed to stay within it.

## 5. Fit quality per map and the threshold against the number of views (`analyze.py e5`)

**How run.** Every map behind the rows (527 maps or block maps). Per map and statistic: KS test of the excesses
above u against the exponential of the fit (maps with m >= 10); shape xi of a free generalised Pareto fit to the same
excesses (xi = 0 is the fitted family, xi > 0 a heavier tail: the fit is then too optimistic); ratio of the fitted to
the empirical share of views at or above the empirical 99% value (> 1: the fit is conservative there); expected
number of views at or above the largest view under the fit (about 1 if the far tail fits).

| Statistic | maps | KS p < 0.05 | xi 10 / 50 / 90% | maps with xi > 0 | ratio at 99%: 10 / 50 / 90% | ratio < 1 |
|---|---|---|---|---|---|---|
| Count | 527 | 32 of 506 | -0.50 / -0.21 / 0.07 | 17% | 0.86 / 1.11 / 1.36 | 30% |
| Lead | 527 | 53 of 505 | -0.19 / 0.02 / 0.20 | 51% | 0.82 / 1.06 / 1.40 | 32% |

Road Trip maps (one per route; V, m; count: KS p, xi, ratio at 99%; lead: the same):

| Map | V | count: p / xi / ratio | lead: p / xi / ratio |
|---|---|---|---|
| City route (Glen Shields) | 3,196 | 0.81 / 0.03 / 0.94 | 0.08 / 0.10 / **0.63** |
| Farm loop | 4,178 | 0.03 / -0.26 / 1.18 | 0.36 / 0.02 / 0.90 |
| Loop 2025-08-06 | 3,523 | 0.00 / **0.65** / **0.18** | 0.11 / 0.10 / 0.96 |
| Loop 2024-12-04 | 4,042 | 0.85 / -0.07 / 0.89 | 0.07 / 0.09 / 0.82 |
| Loop 2025-07-18 | 5,927 | 0.00 / -0.39 / 1.07 | 0.31 / 0.06 / 0.97 |
| Short road | 800 | 0.63 / -0.16 / 1.55 | 0.03 / 0.28 / 0.93 |
| Freeway (farm control) | 19,390 | 0.49 / 0.01 / 1.06 | 0.00 / 0.12 / 0.98 |

Worst maps by KS distance: MulRan block maps of Riverside02 and KAIST02-03 (V 94-189, m 10-19, D 0.25-0.32, p
0.09-0.45: not rejected) with xi -0.4 to -1.4 (light tails: the fit is conservative there).

Threshold of the count at 1e-3 when the statistics come from n views of a large map (median and 5-95% of 200
sub-samples; first number random views, second one contiguous run of views along the route):

| Map | V | all views | n = 20 | n = 50 | n = 100 | n = 300 | n = 1,000 |
|---|---|---|---|---|---|---|---|
| City route | 3,196 | 35.3 | 74.1 (25.0-227); 59.6 | 44.6 (24.9-78.4); 38.5 | 40.1 (28.4-57.4); 36.7 | 36.7 (31.2-43.8); 36.2 | 35.8 (32.7-38.7); 36.4 |
| NCLT 2012-01-15 | 3,549 | 27.0 | 51.4 (21.7-215); 38.4 | 30.7 (21.3-66.1); 27.2 | 28.0 (21.5-43.2); 27.2 | 27.9 (23.2-34.4); 25.5 | 27.1 (24.7-30.0); 25.5 |
| MulRan DCC01 | 2,044 | 52.5 | 117 (49.4-243); 81.3 | 65.1 (50.0-92.0); 48.7 | 57.9 (47.6-71.0); 48.0 | 52.6 (47.0-57.8); 51.4 | 52.7 (50.6-54.8); 52.7 |
| MulRan Sejong01 | 8,997 | 51.2 | 108 (43.1-307); 48.4 | 67.8 (41.0-109); 34.2 | 58.1 (43.7-74.6); 33.8 | 53.2 (45.3-61.4); 41.1 | 51.9 (47.6-56.2); 42.2 |
| Farm loop | 4,178 | 99.6 | 245 (98.5-482); 108 | 126 (93.1-184); 74.3 | 107 (86.9-139); 71.2 | 102 (91.6-113); 82.1 | 100 (94.1-106); 95.2 |
| Loop 2025-08-06 | 3,523 | 61.7 | 87.4 (26.0-538); 57.8 | 85.5 (30.3-191); 36.2 | 69.4 (32.2-128); 33.7 | 64.1 (43.5-88.4); 38.2 | 62.7 (50.8-73.6); 42.0 |

False answers on the 10,066 city-route out-of-map queries at 1e-3 when the map statistics come from n random views
(100 sub-samples; mean, 5 / 50 / 95%): n = 20: 0.5 (0 / 0 / 1); 50: 4.7 (0 / 1 / 21); 100: 5.8 (0 / 3 / 25); 300:
7.1 (1 / 6 / 18); 1,000: 8.5 (4 / 8 / 13); all 3,196: 9.

**What it shows.**

- The fitted family is not rejected on 94% (count) and 90% (lead) of the maps. (Proof 2026-12-25: too favourable. The
  test takes the scale as known although it is fitted on the same excesses. With the 5% point for an estimated scale
  the exponential is rejected on 27% (count) and 25% (lead) of the maps; runs of the views raise this number, so the
  true share lies between. Most count rejections are tails lighter than exponential.) The count tail is mostly lighter than
  exponential (median xi -0.21): the fit is conservative for the count. The lead tail is close to exponential (median
  xi 0.02) and heavier on half of the maps: here the fit can be optimistic. The city route's lead (ratio 0.63 at the
  99% value) and the count of the loop of 2025-08-06 (xi 0.65, ratio 0.18) are the two clear cases of a tail heavier
  than the fit.
- The predictive form does what the derivation says: with few views the threshold rises (median 74 counts from 20
  city-route views against 35 from all) and the mean number of false answers stays below that of the full map (0.5
  to 8.5 against 9), but the spread over maps is large (one sample of 50 views gave 21 false answers, 2.1e-3).
- Views along the route are dependent: a contiguous run of n views gives a lower threshold than n random views (KITTI,
  MulRan, Sejong, farm, loop 2025-08-06 by 10 to 35 counts at n = 100-300). The effective number of independent
  views is smaller than V; with all views of a map the effect is small (V >= 2,000: thresholds within 1-2 counts).

## 6. Do the map views stand for out-of-map queries? (`analyze.py e6`)

**How run.** For every out-of-map row, the rank share of its best wrong-place count s and lead g among the views of
its map. If views and queries come from one distribution, the share of rows at or below 0.5 / 0.1 / 0.01 is 0.5 /
0.1 / 0.01.

| Line | n | count: <= 0.5 / 0.1 / 0.01, above the largest view | lead: same | count 50 / 90 / 99% of queries (median of the maps' views) |
|---|---|---|---|---|
| All car control | 16,758 | 0.142 / 0.005 / 0.0001, 0 | 0.330 / 0.026 / 0.0008, 0 | 10.1 / 18.1 / 26.8 (17.5 / 30.1 / 43.8) |
| All car outside the map | 23,790 | 0.403 / 0.049 / 0.0043, 73 | 0.433 / 0.062 / 0.0023, 34 | 11.2 / 22.8 / 35.5 (12.6 / 23.5 / 34.9) |
| KITTI loop closure, outside the map | 11,240 | 0.504 / 0.078 / 0.0060, 63 | 0.460 / 0.074 / 0.0024, 9 | 14.8 / 25.9 / 38.2 (16.4 / 28.4 / 40.0) |
| NCLT, outside the map | 203 | 0.517 / 0.133 / 0.0049, 0 | 0.537 / 0.133 / 0.0099, 0 | 9.9 / 14.8 / 19.4 (9.8 / 14.1 / 19.8) |
| Road Trip city route | 10,066 | 0.487 / 0.094 / 0.0091, 6 | 0.475 / 0.088 / 0.0058, 1 | 10.0 / 15.8 / 25.2 (10.0 / 16.0 / 25.8) |
| Road Trip farm on freeway map | 5,448 | 0.040 / 0.000 / 0.0000, 0 | 0.303 / 0.011 / 0.0000, 0 | 10.4 / 16.8 / 24.2 (19.6 / 40.8 / 68.2) |
| Joint maps, test | 15,000 | 0.167 / 0.018 / 0.0016, 0 | 0.378 / 0.041 / 0.0021, 0 | 8.5 / 13.4 / 19.2 (11.2 / 28.0 / 39.4) |
| Joint maps, development | 6,000 | 0.244 / 0.060 / 0.0055, 0 | 0.425 / 0.069 / 0.0068, 0 | 9.2 / 14.0 / 19.8 (14.9 / 24.6 / 31.2) |

**What it shows.** Out-of-map queries in the same city as the map (city route, NCLT, KITTI loop-closure first visits)
match the map views in bulk and tail (shares 0.49 / 0.09 / 0.009 on the city route). Queries from another city or
another kind of road (control, farm on the freeway map, distractor parts of joint maps) lie far below the views: the
views of a map are harder than those queries, so the rule is conservative for them. Above the largest view the
query values are more frequent than the views predict in two places: the KITTI loop-closure first visits (63 of
11,240 above the largest view, mostly in the small first block maps) and the city route (6 of 10,066).

## 7. Measured rule against an analytic chance model (`analyze.py e7`)

**How run.** The uniform-matching model of Lowe (2001) and Gehrig et al. (2017): a query landmark meets a map
landmark within r = 0.3 m by chance with p = 1 - exp(-rho pi r^2), rho = map landmarks per m^2 (2-D) within 30 m of
the hypothesis; the raw matches of the n query landmarks are Binomial(n, p). The count check subtracts the matches of
shifted copies (about n p), so a count x is taken as n p + x raw matches. Threshold at eps: the smallest x with
5 P(Binomial >= n p + x) <= eps (5 candidates). Count only (the model has no lead). Rows of experiment 2: found at the
deployed answer / false answers on the hard out-of-map query (in brackets the median threshold in counts; the
measured rule's map thresholds at 1e-3 are 27-106 counts).

| Set | queries | landmarks per m^2 | 0.01 | 0.001 | 1e-4 |
|---|---|---|---|---|---|
| KITTI global loc. | 2,000 | 0.40 | 1,928 / 977 (19.0) | 1,928 / 763 (23.4) | 1,928 / 586 (27.3) |
| KITTI loop closure | 2,000 | 0.52 | 1,927 / 945 (20.8) | 1,927 / 732 (25.6) | 1,927 / 571 (29.8) |
| MulRan loop closure | 2,000 | 0.72 | 1,997 / 251 (22.3) | 1,997 / 141 (27.4) | 1,997 / 102 (31.9) |
| MulRan across sessions | 2,000 | 0.71 | 1,155 / 518 (21.8) | 1,154 / 329 (26.9) | 1,152 / 244 (31.3) |
| NCLT | 2,000 | 0.96 | 1,859 / 104 (18.2) | 1,848 / 42 (22.3) | 1,831 / 21 (25.8) |
| MulRan Sejong | 2,000 | 0.26 | 1,811 / 883 (12.8) | 1,811 / 584 (15.8) | 1,809 / 400 (18.5) |
| Road Trip farm loop | 1,000 | 0.54 | 976 / 356 (24.5) | 976 / 248 (30.2) | 974 / 167 (35.2) |
| Road Trip short road | 1,000 | 0.25 | 692 / 377 (19.5) | 692 / 337 (23.9) | 692 / 318 (27.8) |
| Road Trip loop 2025-08-06 | 1,000 | 0.75 | 958 / 14 (31.6) | 957 / 12 (38.9) | 957 / 11 (45.3) |
| Road Trip loop 2024-12-04 | 1,000 | 0.22 | 705 / 675 (11.6) | 705 / 578 (14.4) | 705 / 518 (16.8) |

**What it shows.** The analytic model finds almost every right answer but lets 1-49% of the hard out-of-map queries
pass at 1e-3 (12 to 763 of 1,000-2,000), 100 to 1,000 times its set rate. Chance matches in a street are not
uniform: landmarks lie on lines and repeat, so a wrong place collects far more matches than a uniform density
predicts. The measured rule takes this from the map itself; this is the reason for measuring the chance counts.

## 8. Raw vote peak beside the count check (`hard.py views`, `analyze.py e8`)

**How run.** 1,000 map views per map (all views if fewer; fixed seed), run again with the list of 50 hypotheses and
their raw vote counts (`group_votes`: the votes of the tuple-hash lookup before the count check). Two forms of the same
rule, each with its statistics from the same views: **count** (the deployed statistic: test2 count and its lead) and
**votes** (vote count of the hypothesis and its lead over the best other place more than 5 m away). Both forms take the
first 5 hypotheses, drop hypotheses within 30 m, and use the same tail model. Rows of experiment 2: found at the
deployed answer on the full map / false on the hard out-of-map query.

| Set | queries | form | 0.1 | 0.01 | 0.001 | 0.0001 |
|---|---|---|---|---|---|---|
| KITTI global loc. | 2,000 | count | 1,928 / 70 | 1,928 / 4 | 1,924 / 0 | 1,909 / 0 |
| | | votes | 1,873 / 103 | 1,739 / 5 | 1,563 / 0 | 1,404 / 0 |
| KITTI loop closure | 2,000 | count | 1,927 / 84 | 1,923 / 6 | 1,906 / 0 | 1,880 / 0 |
| | | votes | 1,910 / 94 | 1,821 / 5 | 1,707 / 0 | 1,630 / 0 |
| MulRan loop closure | 2,000 | count | 1,975 / 101 | 1,949 / 13 | 1,927 / 1 | 1,910 / 0 |
| | | votes | 1,954 / 104 | 1,403 / 11 | 871 / 2 | 588 / 1 |
| MulRan across sessions | 2,000 | count | 1,013 / 63 | 947 / 1 | 876 / 0 | 812 / 0 |
| | | votes | 560 / 65 | 204 / 3 | 149 / 0 | 129 / 0 |
| NCLT | 2,000 | count | 1,841 / 116 | 1,782 / 16 | 1,697 / 5 | 1,606 / 3 |
| | | votes | 1,480 / 119 | 517 / 9 | 205 / 3 | 83 / 1 |
| MulRan Sejong | 2,000 | count | 1,663 / 47 | 1,463 / 1 | 1,146 / 0 | 796 / 0 |
| | | votes | 1,457 / 37 | 881 / 2 | 385 / 0 | 144 / 0 |
| **Six car sets** | 12,000 | count | 10,347 / 481 | 9,992 / 41 | **9,476 / 6** | 8,913 / 3 |
| | | votes | 9,234 / 522 | 6,565 / 35 | **4,880 / 5** | 3,978 / 2 |
| **Road Trip, five routes** | 5,000 | count | 4,169 / 113 | 4,081 / 7 | **3,981 / 1** | 3,838 / 0 |
| | | votes | 3,321 / 178 | 1,853 / 18 | **1,082 / 2** | 652 / 0 |

Road Trip per route at 1e-3 (count / votes, found): farm 885 / 511, short road 649 / 0, loop 2025-08-06 956 / 673,
loop 2024-12-04 643 / 555, loop 2025-07-18 948 / 114.

**What it shows.** With statistics measured on the map views, both forms stay within the set rate (on Road Trip the
vote peak has 1.6 to 2.6 times the false answers of the count check, still below eps): the calibration comes from the
measured statistics, not from the statistic chosen. The count check separates right from wrong places far better: at
1e-3 it finds 9,476 against 4,880 answers of the raw vote peak on the car sets (1.9 times; NCLT 8 times, MulRan across
sessions 6 times) and 3,981 against 1,082 on Road Trip (short road: 649 against 0). A likely reason: the raw votes of a wrong place grow with the number of landmarks in the map near it;
the count check removes the chance matches (shifted copies) and keeps only the matches that fit one pose.

## 9. Statistics of the joint 100 km map against own-map statistics (not run for the final design)

The final design has statistics of the own map only (`scale_lookup/null/<set>_q256.npz`); no map-only step was run on
a joint map with the final engine (cell cap 256), and the bench of branch `scale-lookup` does not load at present (it
lists a Spires folder that is no longer on the T9 drive). docs/map_null.md section 10 has this comparison for the two
earlier engines: the level fitted on the 100 km joint map is lower than the own-map level (KITTI 13: 54.4 to 32.5
counts without cell cap, to 49.0 with cap 4,096; NCLT 2012-05-26: 28.8 to 24.0 and 27.1), and the joint-map level
gave false answers on distractor-only queries where the own-map level gave none. The deployed rule (own-map
statistics, rule A) is measured on the joint maps of the final design in experiment 1 (lines "joint maps"): at or
below eps at every level, 0 false answers of 21,000 at 1e-3.

## Answer

**Where the measured rate stays within the set rate.** From eps = 0.1 down to eps = 1e-3 on every data set measured:
car control queries (16,758), car queries outside the map (26,916), the Road Trip city route (10,066), the farm drives
on the freeway map (5,448), joint maps without the own map (21,000), and the hard out-of-map queries (12,000 car,
5,000 Road Trip). The measured rate is 0 to 0.9 times eps; the largest ratios are the city route (0.42-0.89) and
the hard car queries (0.36-0.50). At the frozen eps = 1e-3: 0 of 16,758 control, 1 of 26,916 car outside the map, 9 of
10,066 city route, 0 of 21,000 joint, 6 of 12,000 hard car (exact upper bound 1.09e-3), 1 of 5,000 hard Road Trip.
Pooled over all out-of-map lines without the city route (development area): 8 of 87,122 = 0.09e-3 (exact interval
[0.04, 0.18] per 1,000); with it 17 of 97,188 = 0.17e-3 ([0.10, 0.28]).

Proof 2026-12-25 ([proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md) section 3): the exact intervals take the scans as
independent. False answers come in places. With the design effect by places (sum of size^2 / sum of size) the
intervals per 1,000 are: city route at 1e-3 [0.22, 2.42] (exact [0.41, 1.70]); hard car queries [0.09, 1.58] (exact
[0.18, 1.09]); 8 of 87,122: [0.03, 0.24]; 17 of 97,188: [0.07, 0.35]; city route at 0.1 [32, 81] (exact [48.5, 57.3]).
The 21,000 joint rows are 5,000 scans at 3 or 5 map sizes: their upper bounds at 1e-3 are 1.23 (test) and 1.84
(development) per 1,000, not 0.25 and 0.61. The point values do not change. The upper end is above eps on the city
route (2.4 eps) and on the hard car queries (1.6 eps).

**Where not, or not shown.**

- Below 1e-3 the data cannot show it. The hard car queries give 3 at 3e-4 (0.8 eps) and 2 at 1e-4 (1.7 eps; exact
  interval [0.2, 6] eps); the city route 1 at 1e-4 (1 eps). With statistics measured again without the place (B) the
  hard car queries give 4 at 1e-4 (3.3 eps). The far tail of the fit is not checked by these query counts.
- Single sets can exceed eps: NCLT hard queries 4 of 2,000 at 1e-3 (2 eps; 3 places, all 31-45 m from the truth).
  The guarantee is an average over maps, not per map.
- The two tests are not independent (experiment 4): the set rate of the decision is eps, not eps^2.
- The views stand for queries in the same city; for queries of another kind (another city, distractor parts) the rule
  is conservative (experiment 6). The rate depends on how similar the out-of-map place is to the map.
- The tail of the lead is heavier than the fit on half of the maps (experiment 5); the rank form (experiment 3) gives
  fewer false answers on the city route (4 against 9 at 1e-3), but it cannot answer at 1e-3 on maps with fewer than
  999 views (most KITTI maps).

**What the paper can claim.** "The level eps bounds the measured false-answer rate on out-of-map queries: from 0.1 to
1e-3, on 97,188 out-of-map queries of four kinds (control queries against another place, queries outside the map,
distractor-only joint maps up to 1,000 km, and queries whose place was taken out of the map, on six car sets and seven
Road Trip routes or maps), the measured rate is at most 0.9 eps. At the deployed eps = 1e-3: 17 false answers in 97,188
(0.17e-3, exact interval [0.10, 0.28] per 1,000); 8 in the 87,122 queries outside the development area. Below 1e-3 the
rate is not resolved by the available queries." The paper should not claim that the measured rate equals
the set rate (it is mostly lower), nor an exact rate per map, nor calibration below 1e-3.

Also supported: on a map rebuilt without the place, 6 of the 7 hard false answers at 1e-3 disappear (experiment 2,
check), so the hard-query rate is an upper estimate for a query whose place is not in the map. The false answers that
remain are poses 31-45 m from the truth on the same road, not other parts of the map.

## What was not done or done differently

- Experiment 2 uses the hypothesis-drop construction on the full map instead of a map rebuilt per query (12,000 +
  5,000 rebuilds were too costly); the rebuilt-map check covers 95 queries (random Road Trip queries cut to 2-4 per route). Hard queries of the city route were not run (development area; the task names the other routes).
- Experiment 2, loop-closure sets: one map per drive (the last block map), not the block map of each query time.
- Experiment 5 sub-samples only maps with at least 1,500 views (not block maps).
- Experiment 8 uses 1,000 sampled views per map for both forms, so its count row differs slightly from experiment 2.
- Experiment 9 not run for the final design (see section 9).
- No value of the method was changed. Rows, views and the 50-hypothesis lists are stored for any later rule.
