# Map null for the count rule (2026-12-06, development sets only)

Question: can the map give the threshold of the count rule (`lmrule` test2 of docs/unified_method.md), so that one
setting holds on KITTI, MulRan, NCLT and Oxford Spires? Answer on the development sets: yes. A tail model of the
wrong-place counts of each map, fitted on the map's own views, with one allowed rate eps = 1e-3 for the count and
for the lead, gives 0 wrong places and 0 control answers on all four sets. It finds 1-15% fewer answers than the
per-data-set pairs and many more than one common pair on NCLT and Spires. Leave-one-data-set-out passes in every fold
when the tail form is fixed (30 m, tail above the 90% value, predictive form) and only the level is set on the other
three sets. When the exclusion radius and the tail quantile are also chosen on the other three sets, the Spires fold
gets 1 control answer with a margin of a factor 2, and 0 with a factor 3.2 (section 4). No test sequence, no Spires
validation sequence and no locked site was used. The lead decides on a test run.

## 1. Setup

- **Development sets** (as docs/unified_method.md): KITTI loop closure 07, 09, 13, 15, 16, 18, negatives 03, 04, 10,
  with controls; MulRan loop closure Riverside03 with its control (DCC01 map); NCLT 2012-05-26 and 2012-08-20 with
  control (KITTI 00 map); Spires tuning with both control sites. MulRan across sessions (Riverside01 -> 03) is not part
  of the set; one extra line in section 6.
- **Scores**: the stored test2 score s (pick b among the first 5 hypotheses) and lead g of every query of U.
- **Map-only input**: the files of the map-only step of docs/place_background.md (`place_bg/bg/<set>/<map>.npz`):
  every view of a map (the map landmarks of one keyframe, in the keyframe frame) ran as a query against the same map,
  list of 50 with test2 scores. The step was not run again. The block maps of KITTI and MulRan loop closure
  (`kitti_lc/maps`, `mulran_lc/maps`) are no longer on disk (removed on 2026-12-06 at 20:17, not by this work); the
  files of the map-only step are complete and were used as they are.
- **Reference**: the frozen per-data-set pairs (theta, delta): KITTI (41.75, 25), MulRan (43.375, 1), NCLT
  (27.75, 2), Spires (18.8, 5). The MulRan pair was set without the control queries; with them it gives 3 control
  answers. The pair set on loop closure and control together is (47.5, 3). **Common pair** = largest theta and
  largest delta of the four: (43.375, 25).
- Code: `scripts/lidar_benchmarks/map_null.py` (`frames`, `diag`, `report`, `levels`). Outputs:
  `data/work/demos/lidar_benchmarks/map_null/` (`diag.json`, `eval.json`, `levels.json`, `bg/` = the rule simulated
  on the views, per map). No change to the hash, the vote, the matching or the engine.

## 2. Why the first attempt failed (task 1)

Simulated rule on each view: the first 5 hypotheses farther than 30 m from the view; best count b and lead l (best
minus the best other place more than 5 m away). Real negatives = queries with a wrong place (beyond 15 m) or a control
answer, at the pick of U.

| Value | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| Maps / views | 125 / 4,285 | 50 / 6,852 | 2 / 5,091 | 3 / 710 |
| Landmarks per view / per query (median) | 304 / 334 | 289 / 346 | 202 / 220 | 121 / 175 |
| Spearman (count, landmarks): views / real negatives | -0.36 / -0.38 | 0.17 / 0.20 | 0.45 / 0.11 | -0.23 / 0.00 |
| Real negatives: count at 50 / 90 / 99% / max | 13.6 / 23.2 / 33.5 / 51.6 | 8.9 / 19.8 / 33.9 / 46.0 | 10.1 / 14.8 / 19.7 / 25.8 | 7.8 / 11.2 / 14.8 / 34.5 |
| Map views: b at 50 / 90 / 99% / max B (median over the maps of the negatives) | 16.2 / 25.6 / 33.0 / 40.4 | 12.8 / 29.4 / 40.2 / 45.0 | 10.0 / 14.8 / 20.8 / 41.0 | 7.5 / 11.5 / 13.8 / 15.8 |
| Real negatives above B (expected if views and queries had one distribution) | 164 (81) | 3 (9.5) | 0 (1.1) | 17 (14.4) |
| of these in maps with fewer than 100 views | 151 (46) | 0 (3.4) | - | - |
| Real negatives 15-30 m from the truth (largest count) | 26 (23.5) | 28 (20.4) | 7 (25.2) | 0 |
| Count at the view's own place / landmarks (views) | 0.98 | 0.97 | 0.97 | 0.99 |
| Count / landmarks of true answers (queries) | 0.50 | 0.38 | 0.23 | 0.31 |
| Slope of the 90% value of b per ln (map keyframes) | 1.89 | 1.25 | - | - |

Findings:

1. **The bulk is right, the maximum is not.** The 99% value of the views is close to the 99% value of the real
   negatives on all four sets (33.0 / 33.5, 40.2 / 33.9, 20.8 / 19.7, 13.8 / 14.8). The maximum B is one view. On
   NCLT, B = 41.0 against 25.8 for the largest real negative: one look-alike view made the M forms strict (NCLT 4,134
   found in the first attempt). On KITTI, B comes from few views and is too low.
2. **Small maps (KITTI loop closure).** The first block maps of a drive hold 24-56 views, and these views ran against
   a map of the same small size. With 30 m dropped, few wrong places are left in a 50-110 m map. In maps with fewer
   than 100 views, 151 real negatives exceed B, against 46 expected. Variant M add of the first attempt, recomputed on
   these rows: leave-one-data-set-out gives 13 wrong places on KITTI, all in the first block maps of 03 (25 and 56
   views) and 18 (34 views), 99-219 m from the truth (not look-alikes nearer than 30 m).
3. **Look-alikes nearer than the exclusion radius.** Not a cause on these development rows: the negatives at 15-30 m
   reach counts of 20-25 only. In the first report, MulRan included the across-session part: there, two of the three
   P z failures were answers 17.5 m and 19.8 m from the truth (inside the 30 m exclusion) and one at 37.6 m.
4. **View against query.** (a) Landmark count: queries have 4-44% more landmarks than views. The count at a wrong
   place does not grow with the landmark count (Spearman -0.38 to 0.20, sign changes between sets), so the share forms
   (c / n) had to fail. (b) Noise and session: a view finds 97-99% of its landmarks at its own place, a true query
   23-50%; the gap differs per set. (c) Another scanner (Spires: hand-held 1 s submaps against TLS virtual scans): 20.7%
   of the Spires negatives lie above the 90% value of the views (10% expected). The bulk of the real negatives is heavier
   there; the far tail is not (section 3).
5. **Lead.** The largest lead L is also one view (NCLT L = 30.4 against 18.0 for the largest real negative lead).

## 3. The rule (task 2)

- **Null per map, from the map only.** For each map, the samples b and l of its views (loop closure: the views of the
  map and of the earlier block maps of the drive, each run once). For each statistic: u = 90% value, sigma = mean
  excess above u, m = number of views above u. Probability that the best wrong place of the map reaches x:
  P0(x) = 0.1 (1 + (x - u) / (m sigma))^-m for x > u. This is the predictive form of an exponential tail whose scale
  comes from m values (Lomax). It is heavier when the map has few views; for large m it is the exponential tail.
- **H wrong places.** b is the best of the 5 candidates of the vote, so the H of the rule is inside the measured
  distribution. The growth with the map size is measured separately (slope per ln K, section 2, used in section 5).
- **Decision.** S = -log10 P0_b(s), G = -log10 P0_l(g). Accept when S >= 3 and G >= 3 (eps = 1e-3 for both).
- **Dependence on the landmark count.** Measured, not used: weak and of changing sign (table above).
- **Alternative hypothesis from the map.** Not usable: a view is made of map landmarks, so its count at its own place
  is 0.97-0.99 n, against 0.23-0.50 n for true queries. A likelihood ratio needs a second view that did not build the
  map (raw keyframe landmarks against a map without that pass). This needs map builds per pass; not done.
- **Calibration on the real negatives** (share of negatives with S >= 1, 2, 2.5; nominal 0.1, 0.01, 0.003): KITTI
  0.077 / 0.012 / 0.004, MulRan 0.029 / 0.002 / 0.001, NCLT 0.064 / 0.002 / 0.0004, Spires 0.207 / 0.026 / 0.003.
  The largest min(S, G) of the negatives: KITTI 2.65, MulRan 2.44, NCLT 2.23, Spires 2.46. The rule at 3 has a margin
  of a factor 2.2 (KITTI) to 5.9 (NCLT) in probability.
- **Both statistics are needed.** Count alone at 1e-3: KITTI 8 wrong, Spires 2 control answers. Lead alone: KITTI 1
  wrong, NCLT 1 wrong.
- **Fixed choices** (one value for all sets): 30 m exclusion (from the first attempt), 5 candidates, tail above the
  90% value, eps = 1e-3. eps was not fixed before the data: the pooled policy (largest negative of the four sets plus
  a factor 2) gives a = 2.95.

Thresholds that the maps give (eps = 1e-3, median over the queries' maps; range over the maps):

| Data set | Own pair (theta, delta) | Map theta | Map delta | Views per map (median) |
|---|---|---|---|---|
| KITTI | 41.75, 25 | 47.2 (19.4 - 73.6) | 28.1 (12.4 - 74.9) | 271 |
| MulRan | 43.375, 1 | 61.8 (47.7 - 71.0) | 37.6 (33.0 - 63.3) | 1,380 |
| NCLT | 27.75, 2 | 28.8 | 17.1 | 3,549 |
| Spires | 18.8, 5 | 17.5 (15.3 - 39.9) | 11.0 (11.0 - 20.5) | 217 |

The map levels follow the order of the own pairs (car sets high, NCLT and Spires low). The Christ Church map gives
39.9: its views reach high wrong counts (u 22.9, sigma 3.45 against u 11.5 at Keble). 141 of the 143 Spires answers
lost against the own pair are at Christ Church.

## 4. Results (task 3)

Form (1) "place / pose of positives (W)"; form (2) "found / near / wrong, c = control answers". Positives: KITTI
1,332, MulRan 2,269, NCLT 9,802, Spires 1,294.

| Rule | Values | KITTI | MulRan loop closure | NCLT | Spires tuning |
|---|---|---|---|---|---|
| Own pair (reference) | per set | 1,326 / 1,326 (0); 1,677 / 0 / 0, c 0 | 1,917 / 1,916 (0); 2,156 / 1 / 0, c **3** | 8,061 / 8,056 (4); 8,325 / 9 / 0, c 0 | 953 (0); 953 / 1 / 0, c 0 |
| Own pair, MulRan with control | (47.5, 3) | - | 1,895 / 1,894 (0); 2,128 / 1 / 0, c 0 | - | - |
| Common pair | (43.375, 25) | 1,326 / 1,326 (0); 1,676 / 0 / 0, c 0 | 1,885 / 1,885 (0); 2,124 / 0 / 0, c 0 | 5,301 / 5,301 (0); 5,465 / 0 / 0, c 0 | 722 (0); 722 / 0 / 0, c 0 |
| **Map null, eps 1e-3** | a = b = 3 | 1,326 / 1,326 (0); 1,660 / 0 / 0, c 0 | 1,793 / 1,793 (0); 2,014 / 0 / 0, c 0 | 7,663 / 7,659 (2); 7,918 / 6 / 0, c 0 | 812 (0); 812 / 1 / 0, c 0 |
| Map null, plug-in exponential tail | a = b = 3 | 1,666 / 0 / **7**, c 0 | 2,016 / 0 / 0, c 0 | 7,933 / 6 / 0, c 0 | 815 / 1 / 0, c 0 |

Map null against the own pairs (form 2, found): KITTI -17 (-1%), MulRan -142 (-7%; -114 against the pair with
control), NCLT -407 (-5%), Spires -141 (-15%). Against the common pair: KITTI -16, MulRan -110, NCLT +2,453, Spires
+90.

Recall at 100% precision (score swept; (a) positives, (b) all own queries, as docs/unified_method.md):

| Score | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| Own pair: s with g >= delta | 99.5 / 12.3 | 89.1 / 40.3 | 43.0 / 77.7 | 74.4 / 74.1 |
| Map null: min(S, G) | 99.5 / 12.2 | 88.9 / 38.8 | 67.3 / 78.1 | 68.5 / 65.6 |

### Leave-one-data-set-out (value set on three sets, applied to the fourth; wrong places, control answers)

| Rule | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| Raw count pair, frozen policy | (43.375, 25): 1,676 / 0 / 0, c 0 | (41.75, 25): 2,133 / 0 / 0, c 0 | (43.375, 25): 5,465 / 0 / 0, c 0 | (43.375, 25): 722 / 0 / 0, c 0 |
| **Map null, one value a** (largest negative + 0.3) | a 2.76: 1,672 / 0 / 0, c 0 | a 2.95: 2,019 / 0 / 0, c 0 | a 2.95: 7,963 / 6 / 0, c 0 | a 2.95: 813 / 1 / 0, c 0 |
| Map null, one value a, no margin | a 2.46: 1,679 / 0 / **4** | 2,042 / 0 / 0 | 8,270 / 6 / 0 | 831 / 1 / 0 |
| Map null, two values (a, b), frozen policy | (2.72, 2.5): 1,674 / 0 / **3** | (2.53, 3): 2,047 / 0 / 0 | (1.85, 3): 8,235 / 6 / **1** | (2.53, 3): 819 / 1 / 0 |
| Map null, every free value chosen on three sets (radius 15/30/50 m, tail form, tail quantile 0.5-0.95, a) | (50 m, Lomax, 0.95, 3.23): 1,659 / 0 / 0, c 0 | (30 m, Lomax, 0.9, 2.95): 2,019 / 0 / 0, c 0 | (50 m, Lomax, 0.95, 3.46): 7,965 / 6 / 0, c 0 | (30 m, Lomax, **0.5**, 2.69): 761 / 1 / 0, c **1** |
| First attempt M add (c - B, g - L) | (4.375, 0): 1,664 / 0 / **13** | (8.75, 5): 1,968 / 0 / 0 | (10.75, 0): 3,855 / 0 / 0 | (8.75, 5): 798 / 1 / 0 |

Every free value chosen on three sets, other grids (fold results KITTI / MulRan / NCLT / Spires, found / near / wrong, c):

| Choice on three sets | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| Tail quantile 0.8-0.95 only | 1,659 / 0 / 0, c 0 | 2,019 / 0 / 0, c 0 | 7,965 / 6 / 0, c 0 | (50 m, 0.8, 3.18): 799 / 1 / 0, c **1** |
| 30 m only | 1,672 / 0 / 0, c 0 | 2,019 / 0 / 0, c 0 | 7,963 / 6 / 0, c 0 | (0.5, 2.69): 761 / 1 / 0, c **1** |
| All, margin 0.5 (factor 3.2) | (50 m, 0.95, 3.43): 1,653 / 0 / 0, c 0 | (50 m, 0.95, 3.66): 2,045 / 0 / 0, c 0 | (50 m, 0.95, 3.66): 7,809 / 5 / 0, c 0 | (50 m, 0.8, 3.38): 786 / 1 / 0, c 0 |

Reading:
- With the tail form fixed (Lomax, 90% value, 30 m), one value a passes every fold. The margin of 0.3 (a factor 2 in
  the rate) is needed: without it KITTI gets 4 wrong places.
- The raw count pair also passes leave-one-data-set-out on these rows. The failure of docs/unified_method.md section 3
  (22 wrong places on MulRan) was with the across-session part in the MulRan set and the delta grid 0-12. The raw pair costs NCLT 34%
  and Spires 24% of the answers; the map null costs 5% and 15%.
- The plug-in exponential tail fails on KITTI (7 wrong): the small first block maps need the predictive form.

## 5. The rule in ten lines (task 4)

1. Map-only step, once per map, offline: every keyframe view (its map landmarks in the keyframe frame) runs as a
   query against the map (engine, vote and test2 of U, list of 50).
2. Per view: drop the hypotheses within 30 m; on the first 5 others, b = best count, l = b minus the best other place
   more than 5 m away.
3. Per statistic: u = 90% value, sigma = mean excess above u, m = number of views above u.
4. The map stores (u, sigma, m) for b and for l: 24 bytes (float32, float32, uint32 twice).
5. Query: test2 count s of the pick and lead g, as in U.
6. P_s = 0.1 (1 + (s - u_b) / (m_b sigma_b))^-m_b if s > u_b, else at least 0.1; P_g the same with (u_l, sigma_l, m_l).
7. Answer if P_s <= 1e-3 and P_g <= 1e-3; otherwise no answer.
8. Equivalent: theta_map = u_b + m_b sigma_b ((1e-3 / 0.1)^(-1/m_b) - 1), delta_map the same with l.
9. One setting for all data sets: 30 m, 5 candidates, 90% value, eps = 1e-3; the sensor values of U stay.
10. The map-only step reads no query and no ground truth.

- **Bytes**: 24 per map (loop closure: per block map). The views themselves are not kept.
- **Time of the map-only step** (shared GPU, 3 processor threads, place_background.md): KITTI 27 ms per view, MulRan
  47 ms, NCLT 89 ms (3,549 views of the NCLT map in 315 s), Spires 12 ms. The tail fit takes less than 1 ms per map.
  In loop closure each view runs once, against the first block map that holds it.
- **Growth with distractor maps** (docs/lidar_benchmarks.md part D; not measured beyond the development maps). The
  90% value of b rises by 1.25-1.89 counts per ln K (K = map keyframes; measured for K = 24 to 2,470). From an own map of
  3 km (about 1,500 keyframes) to 300 km (about 150,000), ln K grows by 4.6: u rises by about 6-9 counts, and theta_map
  by the same if sigma stays. Two consequences: (1) the stored values of the own map are too low for the joint map; the
  map-only step must run again after distractors are added, or u must be moved by the measured slope; (2) the
  background depends on the sensor (90% value 25.6 on KITTI maps, 11.5 on Spires), so a joint map needs (u, sigma, m)
  per part, from the views of that part against the joint map (24 bytes per part). A sample of 1,000 views per part
  gives m = 100; at about 100 ms per view on a 300 km map this is about 2 minutes per part (estimate).

## Freeze: the map-null rule (2026-12-06, before any test run; no change after it)

One setting for all data sets. The sensor values, the engine, the vote, test2 and the 5 candidates of U stay.

| Item | Frozen value |
|---|---|
| View | the map landmarks that one map keyframe observed (stored observations), in the keyframe frame; views with fewer than 10 landmarks are skipped |
| Map-only query | engine, vote and test2 of U, list of 50 hypotheses; no query, no ground truth |
| Exclusion radius | hypotheses within 30 m of the view are dropped |
| Simulated rule | first 5 remaining hypotheses: b = best count; l = b minus the best other place more than 5 m from the pick (0 if none) |
| Views of a map | own maps: all views. Loop closure: the views of the block map and of the earlier block maps of the drive, each view run once against the first block map that holds it. Joint maps (map-size study): a random sample of 1,000 views of the query data set's own part, run against the joint map (two samples of 500, seeds 1 and 2, pooled) |
| Tail model | per statistic (b and l): u = 90% value, sigma = mean excess above u (at least 0.25), m = number of views above u (at least 1) |
| Probability | P(x) = 0.1 (1 + (x - u) / (m sigma))^-m for x > u; for x <= u, P >= 0.1 (no answer) |
| Decision | answer if P_b(s) <= 1e-3 and P_l(g) <= 1e-3 (a = b = 3 in -log10) |
| Margin | 1e-3 lies a factor 2.2 below the largest development negative (KITTI, 10^-2.65). Leave-one-data-set-out needed a factor 2 above the largest negative of the other three sets |
| Small maps | no extra rule: the predictive form raises the level when m is small. A map with fewer than 20 views gives no answer (no development map had fewer than 24) |
| Stored per map | (u, sigma, m) for b and for l: 24 bytes; per part of a joint map |
| Label | "map-null rule", third decision variant of ours on the test sets (first: vote rule; second: U with the per-data-set pairs) |

## 6. Limits

- Development data only. The frozen pairs of U had 2-4 false answers on the test sets; this rule may also have some.
- MulRan across sessions (Riverside01 -> 03, not part of the set): map null 1,468 / 880 / **1**, c 0, against 1,352 /
  804 / 0 for its own pair (43.125, 40). The wrong place is 37.6 m from the truth (s 69.4, g 30.1, G = 3.02), the
  same along-road look-alike as in the first attempt. The views of one session do not show the look-alikes that another
  session meets just beyond 30 m.
- The tail form matters on Spires: when the exclusion radius and the tail quantile are chosen on the other three sets
  (50 m and 0.8, or 30 m and 0.5), Spires gets 1 control answer at a margin of a factor 2.
- The rule needs at least a few tens of views per map; the first block maps of a drive (24-56 views) give high levels,
  so the first 100-200 m of a drive give few answers.
- H1 (likelihood ratio) was not built; see section 3.
