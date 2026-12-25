# Audit of the false answers of the final LiDAR design (2026-12-23)

Question: why does the final design still give false answers, and which smallest principled change removes them?

Status: analysis done; recommended change (section 6) fixed on development data only, then applied once to the
locked sets (section 7): 1 of 4 locked false answers removed, 3 stay. Nothing in `src/` changed: every number here is an offline re-decision or a re-run with extra output.
Code: `scripts/fp_audit/`. Work files: `data/work/demos/fp_audit/` (not in git).

## 1. Terms

- **Final design.** Rows `ours_uf` (one scan as query) and `ours_ufa` (the scan plus the earlier scans of the last
  60 m by odometry), described in [map_null.md](map_null.md) sections 13 and 15.
- **Hypothesis.** A map pose proposed by the vote. The engine keeps five hypotheses per query.
- **Count s.** For a hypothesis: the number of query landmarks that have a map landmark of the same type within
  0.3 m after the hypothesis pose is applied, minus the mean of the same number over 8 copies of the query moved by
  a few metres (`test2`). The answer is the hypothesis with the largest s ("the pick").
- **Lead g.** s of the pick minus the largest s of a hypothesis more than 5 m from the pick.
- **Map-only statistics.** Every map keyframe (a "view") runs as a query against the map; hypotheses within 30 m
  of the view (the "leave-out radius") are removed, so the remaining best count b and lead l are counts at a wrong
  place. A tail model (Lomax, fitted above the 90 % value) gives P_b(s), the chance that a wrong place reaches s.
- **S, G.** S = -log10 P_b(s), G = -log10 P_l(g). The final design answers if S >= 3 and G >= 3 ("rate 1e-3").
- **Landmark types.** Tag 0: objects (clusters of points above ground, as an ellipsoid centre). Tag 1: corners of
  the top-view image of the scan.
- **o, O.** The count s restricted to object matches (same moved-copy correction), and its evidence
  O = -log10 P_o(o), with P_o fitted in the same way on the object count of the map views at their wrong pick.
- **F.** Combined evidence of S and O by the Fisher rule: q = 10^-S * 10^-O, F = -log10[q (1 - ln q)]. F is the
  evidence of two independent tests in one number (F = 3 means: chance 1e-3 that both are this large at a wrong
  place).
- **Found / near / wrong.** Found: within 2 m and 5 deg of the truth. Near: within 15 m but not found. Wrong (a
  false answer): more than 15 m from the truth.
- **Development data.** KITTI loop closure 03, 04, 07, 09, 10, 13, 15, 16, 18; MulRan Riverside03 loop closure and
  Riverside03 against Riverside01; NCLT 2012-05-26 and 2012-08-20 against 2012-01-15; Road Trip city route (Glen
  Shields) and short road. **Locked data** (not looked at before the choice): the six car test sets, Road Trip
  freeway, farm and the three loops, forests.

## 2. All false answers in the stored rows

20 false answers over all stored rows of the final design. Car test sets and forests together: 2. Forests: 0
(the one false answer of the forest study is in row B, a different extractor, not the final design). Sejong: 0.

| # | Set | Row | Query | Truth to map (m) | Answer error (m / deg) | Answer to map (m) | s / g | S / G | map level theta / delta | rank of pick (count order) / votes | matched objects / corners (0.3 m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MulRan loop closure | single | DCC03 / 2795 | 80 | 197.4 / 5 | 0.9 | 34.25 / 20.12 | 3.40 / 3.25 | 31.1 / 18.4 | 1 / 35 | 14 / 40 |
| 2 | KITTI loop closure | accumulated | 08 / 913 | 66 | 68.2 / 179 | 1.2 | 64.75 / 44.75 | 3.61 / 3.95 | 55.8 / 32.9 | 1 / 73 | 27 / 91 |
| 3 | Road Trip city route | single | 2024-12-03-13-13 / 861 | 1,605 | 2,855.9 / 164 | 8.1 | 49.00 / 49.00 | 4.39 / 6.70 | 35.3 / 21.6 | 2 / 40 | 5 / 69 |
| 4 | Road Trip city route | single | 2024-12-03-13-13 / 863 | 1,615 | 2,871.5 / 164 | 9.1 | 47.25 / 25.00 | 4.22 / 3.46 | 35.3 / 21.6 | 1 / 16 | 3 / 71 |
| 5 | Road Trip city route | single | 2024-12-10-12-07 / 831 | 1,456 | 2,733.9 / 163 | 9.2 | 39.75 / 22.38 | 3.45 / 3.10 | 35.3 / 21.6 | 1 / 60 | 4 / 52 |
| 6 | Road Trip city route | single | 2024-12-10-12-07 / 851 | 1,584 | 2,856.5 / 164 | 6.3 | 38.62 / 23.00 | 3.34 / 3.19 | 35.3 / 21.6 | 1 / 35 | 5 / 62 |
| 7 | Road Trip city route | single | 2024-12-10-12-07 / 1113 | 2,749 | 3,737.6 / 106 | 2.1 | 38.25 / 29.62 | 3.30 / 4.09 | 35.3 / 21.6 | 1 / 17 | 1 / 50 |
| 8 | Road Trip city route | single | 2024-12-10-12-38 / 814 | 1,456 | 2,723.0 / 18 | 4.1 | 39.75 / 28.88 | 3.45 / 3.99 | 35.3 / 21.6 | 1 / 17 | 3 / 54 |
| 9 | Road Trip city route | single | 2024-12-10-12-56 / 1 | 4,755 | 5,540.3 / 13 | 1.1 | 35.88 / 23.50 | 3.05 / 3.26 | 35.3 / 21.6 | 1 / 11 | 11 / 53 |
| 10 | Road Trip city route | single | 2024-12-10-12-56 / 704 | 1,558 | 2,824.8 / 16 | 4.9 | 44.25 / 23.00 | 3.91 / 3.19 | 35.3 / 21.6 | 1 / 20 | 1 / 63 |
| 11 | Road Trip city route | single | 2024-12-10-12-56 / 897 | 602 | 811.8 / 96 | 14.6 | 36.75 / 26.25 | 3.14 / 3.63 | 35.3 / 21.6 | 1 / 27 | 4 / 60 |
| 12 | Road Trip short road | single | 2024-12-04-15-10 / 85 | 12 | 16.4 / 1 | 11.2 | 65.38 / 34.38 | 3.58 / 3.53 | 61.1 / 28.5 | 1 / 39 | 2 / 79 |
| 13 | Road Trip city route | accumulated | 2024-12-03-13-13 / 6756 | 1,605 | 2,856.0 / 164 | 8.1 | 54.25 / 33.75 | 4.00 / 3.95 | 42.1 / 25.5 | 1 / 40 | 25 / 78 |
| 14 | Road Trip city route | accumulated | 2024-12-10-12-07 / 6941 | 2,787 | 3,984.7 / 73 | 1.5 | 42.50 / 29.25 | 3.03 / 3.44 | 42.1 / 25.5 | 1 / 21 | 8 / 69 |
| 15 | Road Trip city route | accumulated | 2024-12-10-12-07 / 7354 | 3,566 | 3,998.2 / 134 | 10.6 | 47.38 / 28.12 | 3.43 / 3.31 | 42.1 / 25.5 | 1 / 199 | 13 / 93 |
| 16 | Road Trip city route | accumulated | 2024-12-10-12-38 / 3960 | 587 | 1,841.6 / 113 | 11.5 | 49.75 / 37.88 | 3.63 / 4.43 | 42.1 / 25.5 | 1 / 28 | 11 / 86 |
| 17 | Road Trip city route | accumulated | 2024-12-10-12-38 / 5156 | 1,456 | 2,726.5 / 21 | 4.0 | 46.50 / 39.00 | 3.36 / 4.55 | 42.1 / 25.5 | 1 / 23 | 22 / 71 |
| 18 | Road Trip city route | accumulated | 2024-12-10-12-38 / 5180 | 1,508 | 2,777.5 / 18 | 4.1 | 45.00 / 39.25 | 3.24 / 4.58 | 42.1 / 25.5 | 1 / 21 | 7 / 68 |
| 19 | Road Trip loop of 2024-12-04 | accumulated | 2024-12-04-11-56 / 3752 | 1 | 16.2 / 0 | 0.2 | 247.62 / 77.50 | 6.78 / 3.67 | 142.3 / 61.8 | - | - |
| 20 | Road Trip loop of 2024-12-04 | accumulated | 2024-12-04-12-08 / 3381 | 1 | 15.6 / 0 | 1.5 | 244.12 / 95.12 | 6.66 / 4.42 | 142.3 / 61.8 | - | - |

"Truth to map": distance of the true pose to the nearest map keyframe. "Answer to map": distance of the answered
pose to the nearest map keyframe. "Map level theta / delta": the count and lead at which the map-only tail reaches
1e-3. Rows 19-20 are on a locked set; their split counts are in section 7. Table: `fp_report.py list`.

## 3. Causes

Re-run with the debug output of the engine (`rt_diag.py run`, `objcount.py`); every re-run gives the stored s and
g exactly. Top views (map landmarks near the answer, query landmarks put at the answered pose):
`docs/figures/fp_audit/rt_<route>_<row>_<drive>_<frame>.png`.

### 3.1 The city route: one road place takes 6 of the 9 single-scan false answers

- 15 of the 16 city-route false answers come from queries 600-4,800 m away from the map drive. There is no right
  answer for them; any answer is wrong.
- 6 single-scan answers (rows 3, 4, 5, 6, 10, 11 nearby) and 3 accumulated answers land near one map place, near
  (-390, 925) in the map frame. They come from 3 nearby out-of-map query places on one road, on 4 drives.
- The map place: a wide straight road with two lines of corners along both sides (curbs, vegetation, about 45 m
  apart). The pattern repeats along the road. The landmark density at the place is ordinary (percentile 6-64 of the
  map), so it is not a "hub" of many landmarks.
- Matched landmarks of the single-scan false answers: objects 1-11, corners 50-71. Right answers on the same
  route have about as many object matches as corner matches. The false answers are lines of corners that fit
  another line of corners. Figure `rt_glen_ours_uf_2024-12-03-13-13_861.png` shows it: the query corners at the
  answered pose lie on the two roadside lines; almost no query object has a map object within 0.3 m.
- Why the map-only statistics did not cover it: map views at this place (views 620, 623, 2711) already have some of
  the largest wrong counts of the map (b 30-38.9, theta 35.3). Their picks are 33-42 m along the same road, just
  outside the 30 m leave-out. So the tail does contain this road type; the out-of-map queries reach s 36-49
  because they are another road of the same kind, not a copy of this map place.
- Only 2-12 map views pick at this place (largest b 21). A hub statistic per map place from the map views therefore
  cannot mark it.
- Neighbouring queries of the same out-of-map places pick within 5-20 m of the same map place with S 2.4-3.4: the
  place is a consistent "attractor", so a check of two successive queries does not remove all of them (section 5).

### 3.2 The other false answers

- **Row 12, short road (slide).** The truth is 12 m from the map drive (a lane further). The answer is 16.4 m along
  the road between two lines of barriers: the right road, the wrong place along it. 2 object and 79 corner matches.
  No hypothesis lies within 5 m of the true pose (nearest 6.2 m), so the lead is not a test against the right place.
- **Rows 13-18, city route, accumulated.** Same out-of-map places and the same failure: 7-25 object matches against
  68-93 corner matches. 43-72 % of the matches come from the current scan.
- **Row 1, MulRan DCC03 (single).** 197 m error. 14 object and 40 corner matches; S 3.40 and G 3.25, just above the
  levels. Treated in section 7 (locked set).
- **Row 2, KITTI 08 (accumulated).** The query drives the map road in the opposite direction (179 deg); the answer is
  68 m away along the road. Section 7.
- **Rows 19-20, Road Trip loop 2024-12-04 (accumulated).** The truth is 1 m from the map drive; the answer is 16 m
  along the road at the right heading. Section 3.3.

### 3.3 Rows 19 and 20 (found after the choice)

In both drives the answer error grows by about 5 m per accumulated query (frames 3748, 3750, 3752 of drive 11-56:
5.4, 10.8, 16.2 m; drive 12-08: 4.7, 10.2, 15.6, 20.6 m), at the right heading. The answered pose moves about
twice as far as the vehicle per query: the accumulated query follows the earlier scans of its 60 m window, which
are placed too far back. The single-scan queries at the same time are found (error below 0.12 m). Cause
(verified in section 10.1): after a missing scan the odometry keeps a doubled step for 7-10 scans on a road
without structure across it, so the earlier scans are put too far back.

## 4. Why the rule let them pass

- **The rule works as designed.** On 10,066 out-of-map city-route queries (single scan, no right answer possible):
  S >= 3 in 1.9e-3 of them, G >= 3 in 1.5e-3, both in 8.9e-4. At level 3.5: 5e-4 and 3.2e-4; at 4: 2e-4 and 1e-4.
  The tail is at most 2 times heavier than fitted. S and G are strongly dependent, so "both" has about the rate of
  one test: 1e-3 per query.
- 9 false answers of 10,066 out-of-map queries is therefore the rate the rule promises. Over 36,000 city-route
  queries a rate of 1e-3 cannot give zero. Zero needs a lower rate or evidence that is independent of s and g.
- **Position.** The false answers have S 3.0-4.4 and G 3.1-6.7. Right answers on the same route have a median S
  above 10; but 0.4-1 % of the right answers lie in the same S, G range, so no level on S and G separates them without
  a price (section 5, "rate").
- **Rank-based p** (the share of map views with b >= s, no tail model): it refuses nothing new on the city route
  (4 wrong left) and it cannot reach 1e-3 with fewer than 1,000 map views (KITTI: found 1,660 to 153; short road:
  1,403 to 0).
- **Tail heavier than fitted?** Only slightly (factor up to 2, see above). A changed tail start (80 % or 95 %
  instead of 90 %) moves the false answers by 1 up or down.

## 5. Candidate changes and their price

Re-decision of the stored rows on the development data (`fp_rules.py table`, `fp_table.py dev`). Entries:
found / false answers (wrong plus control answers). City route and short road: all queries of all development
drives. "acc (sample)": accumulated row, all false answers plus a random sample of the other queries (4,005 on the
city route, 2,888 on the short road), because the object count needs a re-run per query.

### 5.1 Changes of the existing rule

| Rule | KITTI single | KITTI acc | MulRan lc single | MulRan lc acc | MulRan xs single | MulRan xs acc | NCLT single | NCLT acc | city single | city acc | short single | short acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final (1e-3) | 1660 / 0 | 1852 / 0 | 2014 / 0 | 1982 / 0 | 1530 / 0 | 1387 / 0 | 8127 / 0 | 8947 / 0 | 23132 / 9 | 25091 / 6 | 1403 / 1 | 1432 / 0 |
| rate 1e-3.5 | 1644 / 0 | 1809 / 0 | 1981 / 0 | 1865 / 0 | 1367 / 0 | 1139 / 0 | 7703 / 0 | 8561 / 0 | 23025 / 1 | 25077 / 2 | 1398 / 1 | 1428 / 0 |
| rate 1e-4 | 1626 / 0 | 1774 / 0 | 1943 / 0 | 1640 / 0 | 1185 / 0 | 846 / 0 | 7181 / 0 | 8077 / 0 | 22910 / 1 | 25056 / 0 | 1390 / 0 | 1426 / 0 |
| rate 1e-4.5 | 1606 / 0 | 1726 / 0 | 1900 / 0 | 1390 / 0 | 965 / 0 | 524 / 0 | 6625 / 0 | 7463 / 0 | 22754 / 0 | 25038 / 0 | 1381 / 0 | 1422 / 0 |
| rate 1e-5 | 1578 / 0 | 1689 / 0 | 1850 / 0 | 1171 / 0 | 749 / 0 | 291 / 0 | 6001 / 0 | 6779 / 0 | 22585 / 0 | 25013 / 0 | 1377 / 0 | 1415 / 0 |
| rank-based p, 1e-3 | 153 / 0 | 150 / 0 | 1973 / 0 | 2014 / 0 | 1585 / 0 | 1648 / 0 | 6810 / 0 | 8805 / 0 | 23060 / 4 | 25091 / 5 | 0 / 0 | 0 / 0 |
| tail start 80 % | 1652 / 0 | 1838 / 0 | 1996 / 0 | 2020 / 0 | 1456 / 0 | 1387 / 0 | 8209 / 0 | 9031 / 0 | 23151 / 10 | 25094 / 10 | 1401 / 1 | 1419 / 0 |
| tail start 95 % | 1667 / 0 | 1892 / 0 | 2018 / 0 | 1925 / 0 | 1531 / 0 | 1368 / 0 | 7923 / 0 | 8931 / 0 | 23124 / 8 | 25085 / 4 | 1400 / 1 | 1435 / 0 |
| leave-out 15 m | 1656 / 0 | 1838 / 0 | 1981 / 0 | 1920 / 0 | 1469 / 0 | 1421 / 0 | 7232 / 0 | 8120 / 0 | 22725 / 0 | 25025 / 0 | 1378 / 0 | 1432 / 0 |
| leave-out 50 m | 1662 / 2 | 1853 / 2 | 2069 / 0 | 2102 / 0 | 1572 / 4 | 1678 / 0 | 8533 / 0 | 9259 / 1 | 23170 / 11 | 25092 / 8 | 1404 / 1 | 1432 / 0 |
| leave-out 100 m | 1691 / 3 | 1808 / 5 | 2101 / 0 | 2149 / 0 | 1535 / 7 | 1959 / 0 | 8633 / 0 | 9247 / 1 | 23188 / 14 | 25102 / 17 | 1408 / 1 | 1430 / 0 |

- **Smaller rate.** Zero on the development data needs 1e-4.5 (single) and 1e-4 (accumulated). Price at 1e-4.5:
  MulRan xs single -37 %, accumulated -62 %; NCLT -18 %; MulRan lc accumulated -30 %. Too expensive.
- **Leave-out radius 15 m** (the wrong-place limit itself, so the map-only sample also holds wrong places 15-30 m
  along the same road). Zero on all development data. Price: NCLT single -11 %, acc -9 %; MulRan lc acc -3 %;
  KITTI -0.2 to -0.8 %; city route -1.8 %. Its margin is small: the largest development false answer under it has
  min(S, G) 2.89 (city route single), 0.11 under the level. Kept as the alternative.
- **Larger leave-out (50, 100 m).** More false answers, as expected: the sample loses the near-road places.
- **Rank-based p, tail start.** No gain (section 4).

### 5.2 Added tests

| Rule (in addition to S >= 3 and G >= 3) | KITTI single | MulRan lc single | MulRan xs single | NCLT single | city single | city acc (sample) | short single | short acc (sample) |
|---|---|---|---|---|---|---|---|---|
| none (final) | 1660 / 0 | 2014 / 0 | 1530 / 0 | 8127 / 0 | 23132 / 9 | 2784 / 6 | 1403 / 1 | 1432 / 0 |
| objects O >= 1 | 1660 / 0 | 2014 / 0 | 1101 / 0 | 7560 / 0 | 23102 / 0 | 2784 / 0 | 1393 / 0 | 1432 / 0 |
| combined F >= 3 | 1660 / 0 | 2014 / 0 | 1504 / 0 | 8067 / 0 | 23129 / 2 | 2784 / 1 | 1403 / 0 | 1432 / 0 |
| combined F >= 3.5 | 1660 / 0 | 2014 / 0 | 1434 / 0 | 7960 / 0 | 23123 / 0 | 2784 / 0 | 1402 / 0 | 1432 / 0 |
| **combined F >= 3.7** | **1660 / 0** | **2014 / 0** | **1391 / 0** | **7892 / 0** | **23121 / 0** | **2784 / 0** | **1401 / 0** | **1432 / 0** |
| combined F >= 4 | 1660 / 0 | 2014 / 0 | 1333 / 0 | 7745 / 0 | 23112 / 0 | 2784 / 0 | 1399 / 0 | 1432 / 0 |
| consistency of two successive queries (2 m, 5 deg) | - | - | - | - | 22222 / 2 | 24986 / 0 (all queries) | 1335 / 0 | - |

- **Second landmark type (objects).** The count of object matches is nearly independent of the total count on wrong
  places (Spearman -0.04 over the city-route map views), and its tail fit holds on the out-of-map queries
  (O >= 1 in 9.6e-2 of them, O >= 2 in 4e-3). The false answers have O 0.01-0.71: they match corners only. Right
  answers have O above 3 in most cases (figure `glen_S_O.png`).
- O >= 1 alone as a third test removes all development false answers but costs 28 % on MulRan xs: MulRan has few
  objects per scan, and many right answers there rest on corners.
- **Combined F.** S and O together by the Fisher rule: a place with a very high corner count passes with few
  objects, a place with a moderate count needs some objects. Level by the frozen margin policy of
  [map_null.md](map_null.md) (largest development negative plus 0.3): largest F of a development false answer that
  passes S and G is 3.41 (city route, row 3) -> level 3.7.
- **Consistency of two successive queries** (the earlier query's answer, moved by the odometry, must lie within 2 m
  and 5 deg of the current answer): 2 single-scan false answers remain (rows 5 and 6 agree with their predecessor to
  1.0 and 1.5 m, because the same attractor takes both); price 4 %. Not zero.
- **Hub statistic per map place.** Not possible from the map views: only 2-12 views pick at the attractor place
  (section 3.1).

## 6. Recommendation

Add one test to the frozen rule: **answer only if S >= 3, G >= 3 and F >= 3.7**, F the Fisher combination of the
count evidence S and the object evidence O. O comes from the same map-only statistics (the views' object count at
their wrong pick, the same tail model); the count step already has the per-landmark matches, so the cost at query
time is one more `assign` call on five hypotheses.

- Principle: a false answer here is a line of corners that fits another line of corners. An independent second
  landmark type must agree. The level follows the frozen margin policy, not a search for zero.
- Development price (found lost): KITTI 0; MulRan lc 0; MulRan xs -9.1 % (1,530 to 1,391); NCLT -2.9 %
  (8,127 to 7,892); city route -0.05 % single (23,132 to 23,121), 0 accumulated (sample); short road -0.1 % single,
  0 accumulated. False answers removed: 10 of 10 single, 6 of 6 accumulated.
- Alternative with zero development false answers: leave-out radius 15 m. Larger price on NCLT (-11 %) and a margin
  of only 0.11.
- On the locked sets (section 7) the change removes 1 of 4 false answers at a price of 0-0.3 % (NCLT 2.3 %). It
  does not give zero: one MulRan answer passes by 0.03, and two accumulated slides on the 2024-12-04 loop come from
  the accumulation, not from the decision rule. The change is worth its price for the failure it targets (corner-only
  fits on out-of-map roads: 16 of 16 on development data, 1 of 1 on locked data); zero false answers needs, in
  addition, a fix of the accumulated window (section 3.3).
- The choice was fixed at 2026-12-23 12:51 (`data/work/demos/fp_audit/choice.json`) before any locked-set split
  count was read.

## 7. Result on the locked sets (computed once, after the choice)

Computed after the choice, once (`scripts/fp_audit/locked_chain.sh`, `fp_table.py locked`). Every re-run gives the
stored counts exactly. Entries: found / near / wrong. "Sample": the accumulated row of the 2024-12-04 loop, its two
false answers plus a random sample of 2,000 queries.

| Set | Row | Queries | Final rule | With F >= 3.7 | Found lost |
|---|---|---|---|---|---|
| KITTI loop closure (00, 02, 05, 06, 08) | single | 18,853 | 2,958 / 0 / 0 | 2,956 / 0 / 0 | 0.1 % |
| MulRan loop closure (DCC03 only) | single | 4,215 | 2,203 / 0 / 1 | 2,203 / 0 / 1 | 0 % |
| MulRan cross-sequence (DCC02, Riverside02) | single | 8,140 | 2,886 / 3,422 / 0 | 2,881 / 3,408 / 0 | 0.2 % |
| NCLT (six test sessions) | single | 27,970 | 20,858 / 268 / 0 | 20,383 / 250 / 0 | 2.3 % |
| Road Trip loop 2024-12-04 | single | 7,627 | 4,850 / 0 / 0 | 4,850 / 0 / 0 | 0 % |
| Road Trip loop 2024-12-04 | accumulated (sample) | 2,002 | 1,237 / 88 / 2 | 1,237 / 88 / 2 | 0 % |
| Road Trip loop 2025-08-06 | single | 9,558 | 8,355 / 1,157 / 0 | 8,355 / 1,157 / 0 | 0 % |
| Road Trip loop 2025-07-18 | single | 11,189 | 9,108 / 1,404 / 0 | 9,107 / 1,404 / 0 | 0.01 % |
| Road Trip farm | single | 17,285 | 13,712 / 0 / 0 | 13,709 / 0 / 0 | 0.02 % |
| Road Trip freeway, same direction as the map drive | single | 9,466 | 8,932 / 0 / 0 | 8,932 / 0 / 0 | 0 % |
| Road Trip freeway, opposite direction | single | 9,430 | 1,568 / 0 / 0 | 1,564 / 0 / 0 | 0.3 % |
| KITTI 08 / 913 (false answer 2 only) | accumulated | 1 | wrong | refused (S 3.61, G 3.95, O 0.61, F 3.18) | - |

Not computed: the accumulated row of the car test sets and of the other Road Trip routes (the object count needs a
re-run of every query), MulRan loop closure other than DCC03, KITTI global and Sejong (no false answer in the final
rule; price not measured), forests (0 false answers).

Result:
- **False answers removed: 1 of the 4 on locked sets** (KITTI 08 accumulated). Three stay:
  - **MulRan DCC03 / 2795 (single):** 14 object matches, o 6.12, O 1.42, F **3.73**, 0.03 above the level. The
    objects agree as well, so this is not a corner-only fit. Refused at F >= 3.75; no level was chosen on it.
  - **Road Trip loop 2024-12-04, rows 19 and 20 (accumulated):** O 14.9 and 18.7; F 20 and 24. The added test cannot
    see them. Cause (section 3.3): not a place confusion.
- Price on the locked sets: 0-0.3 % of the found queries, except NCLT (2.3 %).

## 8. What stays unexplained

- **Why the attractor place (section 3.1) attracts.** It is an ordinary road place by density and by its own map
  views. The out-of-map roads that land there share the corner layout (two roadside lines about 45 m apart); a
  measure of this "line-likeness" was not made.
- **MulRan DCC03 / 2795.** Corners and objects both agree at a place 197 m away. The figure and the cause per
  landmark were not made for this case (locked set, read after the choice).
- **Rows 19 and 20.** Verified in section 10.1 (odometry keeps a doubled step after a missing scan).
- **Dependence of S and O on right answers.** F assumes S and O independent at wrong places. This holds on the map
  views (Spearman -0.04) and on the out-of-map queries; the joint rate of S >= 3, G >= 3, F >= 3.7 on the
  out-of-map city-route queries is 0 of 10,066, so the actual rate below 1e-4 is not measured.
- **Price of the accumulated row** on the car sets (development and locked) is not measured.

## 9. Commands

```bash
env -u PYTHONPATH uv run python scripts/fp_audit/fp_frames.py build      # stored rows -> frames.pkl, fp_list.json
env -u PYTHONPATH uv run python scripts/fp_audit/fp_frames.py dev        # development rows -> dev.pkl
env -u PYTHONPATH uv run python scripts/fp_audit/fp_report.py list       # table of section 2
scripts/fp_audit/dev_chain.sh; scripts/fp_audit/lc_chain.sh; scripts/fp_audit/acc_chain.sh   # split counts (GPU)
env -u PYTHONPATH uv run python scripts/fp_audit/rt_diag.py run && ... rt_diag.py figures      # top views
env -u PYTHONPATH uv run python scripts/fp_audit/fp_rules.py table       # section 5.1
env -u PYTHONPATH uv run python scripts/fp_audit/fp_table.py dev         # section 5.2
scripts/fp_audit/locked_chain.sh                                         # section 7 (locked sets)
```

## 10. The three false answers that stay under F >= 3.7 (diagnosis only)

Follow-up of 2026-12-23. Diagnosis only: no rule chosen, no level moved, nothing in `src/` changed. Ground truth is
used here on the evaluator side only. Code: `scripts/fp_audit/odo_check.py`, `odo_table.py`, `odo_figure.py`,
`dcc03_check.py`.

### 10.1 Rows 19 and 20 (Road Trip loop 2024-12-04, accumulated): the odometry keeps a doubled step

Terms. **Window**: the scans of an accumulated query: the query scan and one earlier scan every 10 m of odometry
path back to 60 m. **View offset**: for an earlier scan of the window, the distance between its position relative
to the query scan by the stored GICP odometry and by the ground truth. **Bad window**: a window with a view offset
above 2 m.

The stored scan-to-scan GICP odometry against the truth, per scan step (drive 11-56; the vehicle drives at about
30 m/s, 3.07 m per scan):

| Scan | 3741-3746 | 3747 | 3748 | 3749 | 3750 | 3751 | 3752 | 3753 | 3754-3756 |
|---|---|---|---|---|---|---|---|---|---|
| odometry step (m) | 3.08 | 6.14 | 5.71 | 5.82 | 5.75 | 5.88 | 5.83 | 5.72 | 3.07 |
| truth step (m) | 3.08 | 6.14 | 3.07 | 3.07 | 3.07 | 3.07 | 3.07 | 3.07 | 3.06 |

- At scan 3747 the scan is 6.14 m from the previous one although its time stamp is one scan period (0.104 s) later:
  one scan is missing from the data while the time stamps stay regular. The odometry measures the 6.14 m step
  right.
- The next step starts from the previous step (the initial guess of the odometry). For 7 scans the GICP stays near
  this doubled step (5.7-5.9 m instead of 3.07 m); then it returns to 3.07 m.
- In the windows of queries 3748, 3750, 3752 the odometry path is 51.6, 50.9, 50.1 m against 46.1, 40.0, 33.8 m
  of truth path (ratio 1.12, 1.27, 1.48). Every earlier scan is placed 5.4, 10.9, 16.3 m too far back. The answer
  error grows the same way (5.4, 10.8, 16.2 m). Drive 12-08 is the same: a doubled step at scan 3376, then 10
  steps of 5.3-5.8 m for 2.98 m of truth; view offsets 4.8, 10.3, 15.7 m; answer errors 4.7, 10.2, 15.6 m.
- The place: both drives, 40 m apart on the same multi-lane road at about 107 km/h. The scan shows only the road
  surface and lines parallel to the road (barriers, curbs); nothing across the road (figure `odo_l1204_scans.png`,
  left; right: a scan of the same drive where the odometry holds). The GICP has no constraint along the road, so
  it returns its initial guess. The GICP fitness was not stored by the odometry run.
- The single-scan answers of the same scans are found (errors below 0.12 m), so the map holds the place; the
  accumulated answer is shifted by the view offset.

Over all 103,588 accumulated Road Trip queries (`odo_check.py all`, `odo_table.py`):

- 12,178 bad windows (11.8 %). In 11,145 of them the odometry path is too short (a long step missed: the guess of
  3 m is kept where the truth step is 6 m); in 1,033 it is too long (the case of rows 19-20). Median view offset of a
  bad window: 2.9 m. An odometry path below 70 % of the truth path: 449 windows, all bad, none with a near or wrong
  answer (the short form gives offsets of a few metres, which the answer mostly survives or turns into no answer).
- **Near answers.** Of the 3,629 near answers of the accumulated row, 1,076 have a bad window. Per route: loop
  2024-12-04 325 of 328, freeway 536 of 541, farm 70 of 70, city route 9 of 9, short road 5 of 5; loop 2025-08-06
  110 of 1,160 (both directions; same direction 110 of 1,156, opposite 0 of 4) (corrected 2026-12-25,
  docs/proof/critique_checks.md check 3, "Count that differs" and table 3.6; was: "110 of 1,160" without the
  direction) and loop 2025-07-18 21 of 1,516. So the odometry is the source of almost all near answers on five
  routes; the near answers of the two 2025 loops have good windows and another cause (not studied here). Of the 8
  accumulated false answers, 2 have a bad window (rows 19-20).
- **Losses.** In-map queries (truth within 5 m of the map drive), found share with a good against a bad window:
  loop 2024-12-04 81.1 % against 16.4 % (2,248 bad windows), farm 84.6 % against 43.4 % (3,884), freeway 99.7 %
  against 73.4 % (2,129), short road 90.6 % against 2.2 % (461), city route 99.6 % against 91.8 % (110). Without
  the bad windows, about 1,450 (loop 2024-12-04), 1,600 (farm), 560 (freeway) and 410 (short road) more queries
  would be found (estimate: the difference of the two shares times the bad windows).

Checks that use no ground truth, not tuned, with their count on the development routes (city route, short road;
answered accumulated queries):

| Check | Bad windows caught (answered, of 5,420) | False answers caught (of 8) | Near caught (of 3,629) | City route: found refused | Short road: found refused |
|---|---|---|---|---|---|
| D: two successive steps both faster than 1.5 times the step before them (a doubled step that persists; both faster than 2 m/s) | 214 | 2 (rows 19-20) | 231 | 2,561 of 25,091 | 198 of 1,432 |
| B: the accumulated answer is more than 2 m or 5 deg from the single-scan pick of the newest scan | 1,076 | 5 | 1,049 | 1,565 of 25,091 | 86 of 1,432 |
| A: any change of odometry speed by more than a factor 1.5 between two steps | 2,906 | 6 | 2,850 | 25,042 of 25,091 | 1,412 of 1,432 |
| C: a time gap in the window (above 1.5 times the median scan period) | 110 | 0 | 250 | 2,289 of 25,091 | 194 of 1,432 |

- A single long step is normal in these drives (one missing scan every 25-30 scans), so check A fires on almost every
  window. Check C cannot see the failure: the time stamps stay regular where a scan is missing.
- Check D catches rows 19-20 but only a small part of the bad windows, at a price of 10 % (city route) and 14 %
  (short road) of the found answers. Check B catches 5 of the 8 accumulated false answers at 6 % of the found
  answers. None of the four is cheap. The fitting place for the fix is the odometry itself (no constant-step guess
  across a missing scan, or a guess from the scan content), not a check after the vote; not tested here.

### 10.2 MulRan DCC03 frame 2795 (single scan, loop closure)

- True place (345, 285) is 80 m from any earlier part of the drive (nearest earlier frame 1190): no right answer
  exists in the map. The truth is locally consistent: GICP of the query scan to its neighbour scan 2794 from the
  truth gives fitness 0.92 (share of query points with a map point within 0.5 m, as in
  [mulran_truth_check.md](mulran_truth_check.md)), and the truth steps around the frame are smooth (1.09-1.16 m).
- Answered place (178, 390), 197 m away: the map drive passed it twice (frames 974-978 and 2606-2610).
- GICP of the query scan to map scans 976 and 2608, started at the answer: fitness 0.26 at the start, 0.40 and 0.40
  after registration (the registration moves 1.2 m and 6 deg). For comparison: found answers across MulRan sessions
  have 0.80-0.87, and scans that do not fit 0.16-0.18 (mulran_truth_check.md). So the scan fits the answered place
  partly; it is not a second visit with a wrong ground-truth pose.
- What the places are: both are a road between two dense lines of trees and building fronts at nearly the same
  heading, with a curve of the same kind (figure `mlc_DCC03_2795_places.png`: the query scan at its true pose and the
  map scan 976 moved onto it). At the answered pose (figure `mlc_DCC03_2795.png`) the query objects (trees) and
  corners lie along the same two roadside lines as the map objects and corners: 14 objects and 40 corners match
  within 0.3 m (o 6.12 after the moved-copy correction). This is the city-route failure (two roadside lines that fit
  another road) with trees as objects, so the object test agrees as well (O 1.42, F 3.73).

### 10.3 KITTI 08 frame 913 (accumulated): why the single scan at the same frame is not a false answer

The single scan picks the same wrong place (68.9 m, 177 deg: the same road in the opposite direction) but with
s 26.6 and g 8.5, S 1.48 and G 1.16, so it is refused; the accumulated window adds earlier scans of the same road,
which fit the reversed road as well, and raises s to 64.8 and g to 44.8 (S 3.61, G 3.95).
