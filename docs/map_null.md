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

Test sets (section 7, after the freeze): 1 false answer over five test sets (MulRan loop closure), against 8 for
the per-data-set pairs. Map size (section 8): 0 false answers up to 30 km; 3 out-of-map answers on NCLT at 100 km,
because the fitted level falls when distractor parts enter the map.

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
4. **View against query.** (a) Landmark count: queries have 9-45% more landmarks than views (medians of the table above;
   corrected 2026-12-29 from "4-44%", [disagreements_20261229.md](proof/disagreements_20261229.md) item 9). The count at a wrong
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
- **Growth with distractor maps** (docs/lidar_benchmarks.md part D; estimate made before section 8, which measured the
  opposite for distractors of other data sets: the level falls). The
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

## 7. Test sets (2026-12-07; frozen map-null rule of commit bf94e5d; each test set evaluated once)

The map-null rule is the third decision variant of ours on these test sets (first: vote rule; second: U with the
per-data-set pairs). It runs offline on the stored test runs of U (count and lead of every query; result folders of
docs/unified_method.md). New: the map-only statistics of the test maps.

- KITTI loop closure and MulRan loop closure: every block map rebuilt (the build of the test runs, `lc.block_map`),
  the map-only step run on its new views, the block map and its engine cache deleted again; the statistics files stay
  (`map_null/src/<set>/`). Time (shared GPU, 3 threads): KITTI 00, 02, 05, 08 in 73 min (06 before, a few minutes),
  MulRan KAIST01-03, DCC03, Riverside02 in 111 min; most of it is the map build.
- KITTI global localisation: the five SemanticKITTI maps of the new runs (`kitti_baselines/sem/maps/ours_u`), all
  views (944, 1,482, 299, 262, 357 views; 5-149 s each).
- NCLT: the map 2012-01-15 and the control map are the development maps (same landmark files); MulRan across
  sessions: maps DCC01 and Riverside01 (development statistics).
- Oxford Spires was not run (lead decision); no locked site was opened.

Form (a): papers' positives, TP by place / by pose (answers, wrong); form (b): all queries, found / near / wrong,
c = control answers. Recall at 100% precision (a / b) %. U rows and BEVPlace++: the stored rows, computed again with
the same code.

| Rule | KITTI global loc. (2,040 pos.) | KITTI loop closure (2,181) | MulRan loop closure (7,648) | MulRan across sessions (6,520) | NCLT (24,168) |
|---|---|---|---|---|---|
| **Ours, map-null rule (third variant)** | 1,924 / 1,924 (1,924, 0); 2,436 / 0 / 0, c 0; 94.4 / 34.2 | 2,027 / 2,027 (2,027, 0); 2,933 / 0 / 0, c 0; 93.2 / 17.4 | 7,372 / 7,346 (7,372, 0); 9,884 / 26 / **1**, c 0; 99.2 / 46.0 | 4,525 / 2,763 (5,404, 879); 2,858 / 3,451 / 0, c 0; 0.0 / 37.1 | 19,326 / 19,093 (19,326, 0); 20,306 / 249 / 0, c 0; 82.8 / 75.4 |
| Ours, U with per-data-set pairs (second variant) | 1,925 / 1,925 (1,925, 0); 2,477 / 0 / 0, c 0; 94.4 / 35.0 | 2,031 / 2,031 (2,031, 0); 3,025 / 0 / **2**, c 0; 93.1 / 17.2 | 7,432 / 7,406 (7,432, 0); 9,872 / 26 / 0, c **2**; 99.1 / 45.8 | 4,510 / 2,765 (5,390, 880); 2,865 / 3,438 / 0, c 0; 0.0 / 35.2 | 20,014 / 19,759 (20,023, 9); 21,053 / 279 / **3**, c **1**; 45.9 / 65.0 |
| Ours, U with the common pair (43.375, 40) | 1,920 / 1,920 (1,920, 0); 2,436 / 0 / 0, c 0; 94.1 / 34.1 | 2,024 / 2,024 (2,024, 0); 2,950 / 0 / 0, c 0; 92.8 / 17.2 | 7,376 / 7,350 (7,376, 0); 9,716 / 26 / 0, c 0; 96.5 / 45.4 | 4,510 / 2,765 (5,390, 880); 2,865 / 3,438 / 0, c 0; 0.0 / 35.2 | 11,903 / 11,792 (11,903, 0); 12,360 / 112 / 0, c 0; 50.2 / 45.0 |
| BEVPlace++ (own thresholds) | 1,996 / 1,983 (1,996, 0); 2,102 / 13 / 0, c 0; 99.7 / 29.7 | 2,135 / 2,119 (2,135, 0); 2,242 / 16 / **2**, c 0; 99.7 / 12.0 | 6,736 / 6,732 (6,736, 0); 6,963 / 4 / 0, c 0; 90.4 / 33.6 | 4,265 / 2,821 (4,992, 727); 2,823 / 2,586 / **47**, c 0; 0.0 / 16.8 | 19,742 / 19,405 (19,760, 18); 19,872 / 355 / **9**, c 0; 64.6 / 61.5 |

Reading:
- False answers (form b, wrong + control) over the five test sets: map-null rule 1, U with per-data-set pairs 8,
  common pair 0, BEVPlace++ 58.
- The one wrong place of the map-null rule: MulRan DCC03, frame 2,795, 197 m from the truth, against block map b027
  (535 views; u 16.1, sigma 2.95, m 54). s = 34.25 (S = 3.53), g = 18.9 (G = 3.16, just above 3). The next negative
  of MulRan loop closure has min(S, G) = 2.60.
- Found against the common pair: NCLT +7,946 (20,306 against 12,360), MulRan loop closure +168, KITTI loop closure
  -17, KITTI global localisation and MulRan across sessions equal within 7.
- Found against the per-data-set pairs: NCLT -747 (-3.5%), KITTI loop closure -92 (-3.0%), KITTI global localisation
  -41, MulRan loop closure +12, MulRan across sessions -7.
- Form (a), the papers' rule: answers on positives outside the radius are 0 on every set except MulRan across sessions
  (879; every method has hundreds there, docs/unified_method.md).
- Recall at 100% precision on min(S, G): NCLT 82.8% in form (a) against 45.9% for the per-data-set pair score.

## 8. Map size (size study, docs/lidar_benchmarks.md part D; no retuning)

Joint maps of the `all` rows (own map plus distractor parts of other data sets) at 10, 30 and 100 km; the stored runs
of `ours_u` (1,000 queries per set, count and lead of every query) and the out-of-map runs `x<km>` (same queries,
distractor parts only: every answer is false). Map-only statistics of each joint map: two random samples of 500 views
of the own part (seeds 1 and 2; KITTI 00 has 944 own views, so its second sample has 444), run against the joint map,
pooled. Own step: all views of the own map (DCC01 and NCLT 2012-01-15: the development files, same landmark maps).
An out-of-map run is judged with the statistics of the joint map of its step. Time per view at 100 km: KITTI 1.1-1.4
s, DCC 0.8-1.0 s, NCLT 1.4-1.9 s (shared GPU); 1,000 views per map took 4-30 minutes.

| Query set | Map | Views | u / sigma (count) | Map theta (seed 1 / seed 2) | Map delta (seed 1 / seed 2) | In map: found / near / wrong / in a distractor part | Out-of-map answers |
|---|---|---|---|---|---|---|---|
| KITTI 00 | own | 944 | 40.6 / 9.88 | 87.2 | 25.7 | 560 / 0 / 0 / 0 | - |
| KITTI 00 | 10 km | 944 | 37.3 / 11.73 | 92.7 (100.1 / 88.1) | 30.1 (29.0 / 32.1) | 555 / 0 / 0 / 0 | 0 |
| KITTI 00 | 30 km | 944 | 31.4 / 13.60 | 95.6 (94.2 / 100.8) | 32.8 (31.5 / 34.4) | 551 / 0 / 0 / 0 | 0 |
| KITTI 00 | 100 km | 944 | 15.1 / 6.87 | 47.5 (43.9 / 50.2) | 27.9 (25.5 / 32.7) | 539 / 0 / 0 / 0 | 0 |
| DCC02 | own | 2,044 | 28.4 / 4.55 | 49.6 | 28.1 | 213 / 677 / 0 / 0 | - |
| DCC02 | 10 km | 1,000 | 27.3 / 4.74 | 49.6 (48.2 / 48.9) | 28.2 (29.2 / 28.1) | 210 / 670 / 0 / 0 | 0 |
| DCC02 | 30 km | 1,000 | 25.6 / 5.56 | 51.9 (52.8 / 49.9) | 27.5 (27.7 / 27.7) | 207 / 655 / 0 / 0 | 0 |
| DCC02 | 100 km | 1,000 | 22.2 / 6.97 | 55.1 (56.4 / 55.5) | 26.3 (23.4 / 30.0) | 194 / 616 / 0 / 0 | 0 |
| NCLT 2012-02-04 | own | 3,549 | 14.8 / 3.03 | 28.8 | 17.1 | 858 / 1 / 0 / 0 | - |
| NCLT 2012-02-04 | 10 km | 1,000 | 14.2 / 2.99 | 28.3 (28.9 / 28.7) | 16.0 (15.9 / 17.1) | 848 / 1 / 0 / 0 | 0 |
| NCLT 2012-02-04 | 30 km | 1,000 | 13.6 / 2.35 | 24.7 (26.0 / 24.0) | 12.5 (13.3 / 12.5) | 844 / 1 / 0 / 0 | 0 |
| NCLT 2012-02-04 | 100 km | 1,000 | 13.0 / 2.33 | 24.0 (25.7 / 23.0) | 14.9 (15.0 / 15.7) | 758 / 1 / 0 / 0 | **3** |

The per-data-set pairs on the same runs give 0 out-of-map answers except NCLT 10 km (1) and NCLT 100 km (1).

Reading:
- Up to 30 km the rule keeps zero false answers on all three query sets, without retuning. At 100 km NCLT gets 3
  out-of-map answers (counts 26.1-27.5, leads 16.9-19.5; S 3.4-3.6, G 3.4-3.9).
- **The fitted threshold does not grow with the map.** It falls for KITTI 00 (87 to 47.5 at 100 km) and NCLT (28.8 to
  24.0); it rises for DCC02 (49.6 to 55.1). Cause: the simulated rule takes the first 5 hypotheses of the vote. In a
  joint map, hypotheses in the distractor parts take places in that list; their test2 counts for a view of the own
  part are low, and they push out the own-map look-alikes that set the tail on the own map. The 90% value u falls
  (KITTI 40.6 to 15.1). The slope per ln K measured on block maps of one drive (section 2) does not hold for
  distractors of other data sets.
- With the statistics of the own map (no update after the distractors were added), the three NCLT out-of-map
  queries are refused (0 answers at every step). A rule that never lowers the level when the map grows (the larger of
  the own-map level and the joint-map level) would keep 0 here; it is not part of the frozen rule and was not tested
  further.
- Spread of the fitted level over the two samples of 500 views: DCC02 and NCLT at most 2.9 counts on theta and 6.6 on
  delta; KITTI 00 up to 12.0 on theta (the two samples cover different halves of a 944-view map).

## 9. Note for the lead: the accumulation row under the same rule (not built)

The accumulation query (docs/unified_method.md section B) is the scan plus earlier views at every 10 m back to 60 m,
moved by the scan-to-scan odometry, objects plus the 64 strongest corners of each earlier view, at most 2,000
landmarks, voted together (`query_views`). Its counts are larger (own pairs KITTI (2.0, 40), MulRan (56.1, 25), NCLT
(31.25, 20)), so the single-view statistics do not apply. What the same rule needs:

1. **Accumulated views in the map-only step.** For keyframe j of the map: its landmarks plus those of the map
   keyframes at 10, 20, ..., 60 m of path before j (the map drive is in the map: keyframe poses and observations),
   with the same cap (64 corners per earlier view, 2,000 landmarks), in the frame of j, voted with `query_views`.
   Then the same exclusion (30 m), 5 candidates, tail fit and eps. 24 more bytes per map.
2. **A drive order of the map keyframes.** True for the car maps (KITTI, MulRan, NCLT). Not for the Spires TLS grid
   (no drive): there the row stays as it is, or uses a synthetic path through the grid.
3. **Odometry noise.** Map views use the optimised map poses; real accumulated queries use odometry with drift.
   The effect of the drift on the wrong-place counts is not measured. It must be checked on the development runs of
   `ours_ua` (stored count and lead) before a freeze, with leave-one-data-set-out as here.
4. **Cost.** About 7 times the landmarks per view: the map-only step costs about the time of an accumulation query
   per keyframe (35-256 ms on the development sets), for example 15 minutes for the NCLT map of 3,549 keyframes.

## 10. Joint maps on development data: own-map statistics (rule A) against the joint-map level (2026-12-07)

Question of the lead: section 8 showed, on test query sets, that the level fitted on a joint map falls when distractor
parts fill the 5 candidates. Does this hold on development joint maps, and which rule keeps zero false answers there,
also for the bounded lookup of the scaling work?

- **Data** (not run again): the size bench of branch `scale-lookup` (`data/work/demos/scale_lookup/runs/<qset>/<step>/`),
  query sets k13 (KITTI 13, map frames 0-1416, 1,000 queries from frames 1617-3280) and n0526 (NCLT 2012-05-26
  against 2012-01-15), steps own, 10, 30, 100 km, m300 (n0526, bounded lookup only), x100 (distractor parts only:
  every answer is false). Variants: `member=65536` (U as it was), `member=65536+ccap=4096` (bounded lookup, cell
  cap), `member=65536+r=0.5` (radius 0.5 m). Each query line stores the test2 counts of the first 5 hypotheses
  (`lm_score`), the pick (`lm_pick`) and the lead (`lm_margin`), computed by the engine as in U; this is enough for the
  rule (`g_t`, `g_votes`, `g_count` are not needed).
- **New map-only statistics** (frozen step: all views, 30 m), merge of scale-lookup head 132609f for the engine option
  `cell_cap`: k13 own map with U (509 views, 11 s) and with the bounded lookup (10 s); n0526 own map with the bounded
  lookup (3,549 views, 129 s; with U: the development file). Joint 100 km maps (own-part views): k13 509 views (the
  own map has 509 keyframes: samples of 500 and 9) for both variants, 20-84 s per 250 views; n0526 with the bounded
  lookup 2 x 500 views (80 ms per view); n0526 with U: the files of section 8 (the same joint map and own part).
- **Rule A**: the frozen tail model and level (1e-3 on count and on lead) with the statistics of the own map, not
  updated when distractor parts are added. **Rule B**: the larger of the own-map level and the level fitted on the
  100 km joint map (for 100 and x100). **Joint-map rule**: the frozen form of section 8 (the joint-map level alone).
  The r = 0.5 variant uses the U statistics (no map-only step with r = 0.5).

Levels (theta / delta in counts):

| Map | k13, U | k13, bounded | n0526, U | n0526, bounded |
|---|---|---|---|---|
| Own map | 54.4 / 33.9 | 55.4 / 33.2 | 28.8 / 17.1 | 28.9 / 16.7 |
| 100 km joint map | 32.5 / 20.8 | 49.0 / 33.3 | 24.0 / 14.9 | 27.1 / 14.5 |

The joint-map level falls on the development maps too, most with U (k13 54.4 to 32.5). The bounded lookup lowers the
fall (k13 to 49.0, n0526 to 27.1). Rule B therefore equals rule A at 100 km in every case.

Found / near / wrong / in a distractor part (answers); rule A against the frozen pair of U (k13: KITTI pair
(41.75, 25); n0526: NCLT pair (27.75, 2)):

| Query set, variant | own | 10 km | 30 km | 100 km | m300 | x100 answers (A / pair / joint-map rule) |
|---|---|---|---|---|---|---|
| k13, U: rule A | 441/0/0/0 | 430/0/0/0 | 424/0/0/0 | 407/0/0/0 | - | 0 / 0 / 0 |
| k13, U: pair | 441/0/0/0 | 430/0/0/0 | 424/0/0/0 | 407/0/0/0 | - | |
| k13, bounded: rule A | 443/0/0/0 | 426/0/0/0 | 427/0/0/0 | 416/0/0/0 | - | 0 / 0 / 0 |
| k13, bounded: pair | 443/0/0/0 | 429/0/0/0 | 428/0/0/0 | 418/0/**1**/0 | - | |
| k13, r 0.5: rule A | 434/0/0/0 | 431/0/0/0 | 424/0/0/0 | 415/0/0/0 | - | 0 / 0 / 0 |
| k13, r 0.5: pair | 435/0/0/0 | 431/0/0/0 | 424/0/0/0 | 415/0/0/0 | - | |
| n0526, U: rule A | 763/0/0/0 | 745/0/0/0 | 683/0/0/0 | 591/0/0/0 | - | 0 / **1** / **1** |
| n0526, U: pair | 796/0/0/0 | 770/0/0/0 | 709/0/0/0 | 602/0/0/0 | - | |
| n0526, bounded: rule A | 762/0/0/0 | 749/1/0/0 | 712/2/0/0 | 639/0/0/0 | 549/0/0/0 | 0 / 0 / 0 |
| n0526, bounded: pair | 793/2/0/0 | 778/2/0/0 | 738/2/0/0 | 663/0/0/0 | 569/0/0/0 | |
| n0526, r 0.5: rule A | 746/1/0/0 | 736/0/0/0 | 716/0/0/0 | 669/0/0/0 | - | 0 / **3** / **3** |
| n0526, r 0.5: pair | 778/2/0/0 | 769/0/0/**1** | 750/0/0/0 | 695/0/0/0 | - | |

Out-of-map answers that pass the pair: n0526 U one at count 28.4, lead 19.4; n0526 r 0.5 three at counts 28.5-29.4,
leads 3.8-12.0. Rule A refuses all of them (the own-map level 28.8 / 17.1). Rule B gives the same answers as rule A
at 100 km and x100 on all six runs.

Rule A on the test size-study runs of section 8 (**rule chosen after the look at the test table of section 8**;
found / near / wrong / distractor, answers):

| Query set | Rule | own | 10 km | 30 km | 100 km | x10 / x30 / x100 answers |
|---|---|---|---|---|---|---|
| KITTI 00 | rule A | 560/0/0/0 | 558/0/0/0 | 553/0/0/0 | 535/0/0/0 | 0 / 0 / 0 |
| KITTI 00 | frozen pair | 575/0/0/0 | 570/0/0/0 | 560/0/0/0 | 539/0/0/0 | 0 / 0 / 0 |
| DCC02 | rule A | 213/677/0/0 | 210/670/0/0 | 208/658/0/0 | 198/637/0/0 | 0 / 0 / 0 |
| DCC02 | frozen pair | 211/670/0/0 | 209/667/0/0 | 208/656/0/0 | 199/633/0/0 | 0 / 0 / 0 |
| NCLT 2012-02-04 | rule A | 858/1/0/0 | 839/1/0/0 | 809/1/0/0 | 729/1/0/0 | 0 / 0 / 0 |
| NCLT 2012-02-04 | frozen pair | 875/1/0/0 | 857/1/**1**/0 | 824/1/0/0 | 736/1/0/**1** | **1** / 0 / **1** |

**Recommendation for joint maps: rule A** (the own-map statistics, computed once when the own map is built, never
lowered when distractor parts are added). Reasons: (1) on the development joint maps the joint-map level falls with
every variant, and the joint-map rule gives out-of-map answers on n0526 at 100 km (1 with U, 3 with r 0.5), as on the
test sets; (2) rule A gives 0 wrong, 0 distractor and 0 out-of-map answers on all six development runs at every step,
and on the test runs; (3) rule B adds a map-only step on every joint map and changed no answer here, because the
joint-map level was always lower. Cost at 100 km against the frozen pairs: development k13 0 (U), -2 (bounded; the
pair has 1 wrong place there), 0 (r 0.5); n0526 -11 (U, -1.8%), -24 (bounded, -3.6%), -26 (r 0.5, -3.7%); test
KITTI 00 -4, DCC02 -1 found (+4 near), NCLT -7 (the pair has 1 distractor answer there). A case rule A does not
cover: distractor parts of the same kind as the own map (the block maps of section 2 showed the level rising with
the size of a map of one drive); there the own-map level can be too low, and rule B would be the safe form.

## 11. Accumulation row under the map-null rule (2026-12-07; development only, stopped before the test sets)

Step 1, map-only step with accumulated views (as section 9, no new free value): for map keyframe j, its map landmarks
plus those of the map keyframes at 10, 20, ..., 60 m of path before j (`lc.Accum` rules on the map keyframes: objects
and the 64 strongest corners of each earlier view, at most 2,000 landmarks, nearer views first), in the frame of j,
voted with `query_views` (engine option of U). Then the frozen form unchanged: 30 m, first 5 hypotheses, tail model,
1e-3 on count and on lead, fewer than 20 views = no answer. The same landmark of the map seen from two keyframes enters
twice (as the same object detected in two scans of a real accumulated query). Code: `map_null.py accstep` (maps on
disk), `mapstep --acc` (block maps rebuilt and deleted again), `accdev` (evaluation). Files: `map_null/src_acc/`.

- Development maps: KITTI loop-closure block maps of 07, 09, 13, 15, 16, 18, 03, 04, 10 (rebuilt); MulRan Riverside03
  block maps (rebuilt; block map b009 has no map tuples: no answer, as in the run); Riverside01 and DCC01; NCLT
  2012-01-15 and the control map. Time (shared GPU): about 0.2-0.3 s per view (Riverside01 2,338 views in 661 s,
  NCLT 3,549 views in 849 s); KITTI and Riverside03 block maps 66 minutes with the builds.
- Oxford Spires is left out: its TLS map has no drive order, so the earlier views of a keyframe are not defined.
- Judged on the stored development runs of `ours_ua` (count and lead of every query). Own pairs of the accumulation
  row (frozen 2026-12-04): KITTI (2.0, 40), MulRan loop closure (56.125, 25), MulRan across sessions (118.25, 60),
  NCLT (31.25, 20). MulRan sets include the Riverside03 control queries (DCC01 map).

Form (1) "place / pose of positives (W)"; form (2) "found / near / wrong, c = control answers"; recall at 100%
precision (a / b) %.

| Rule | KITTI | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|
| Accumulation, map-null rule (1e-3) | 1,331 / 1,331 (0); 1,931 / 0 / **1**, c 0; 99.9 / 14.0 | 1,662 / 1,659 (1); 1,861 / 4 / 0, c 0; 72.9 / 39.4 | 0 / 0 (46); 1,081 / 491 / 0, c 0; 0.0 / 31.5 | 8,332 / 8,176 (1); 8,512 / 167 / 0, c 0; 83.6 / 83.8 |
| Accumulation, own pair | 1,331 / 1,331 (0); 1,949 / 0 / 0, c 0; 99.9 / 14.2 | 1,902 / 1,892 (11); 2,228 / 21 / 0, c **3**; 74.4 / 41.4 | 3 / 3 (72); 1,645 / 1,121 / 0, c 0; 0.0 / 31.5 | 9,044 / 8,830 (1); 9,297 / 234 / 0, c 0; 84.4 / 84.5 |
| Largest min(S, G) of the negatives | 3.31 | 1.99 | 2.06 | 2.05 |

**The case that stops the step.** KITTI 10 (a negative sequence: no revisit), block map b004, answer 294 m from the
truth: count s = 52.1, lead g = 23.0, S = 3.57, G = 3.31 (level of that map: theta 46.0, delta 20.8; 95 views, m = 10).
The level was not changed; no freeze commit was made for the accumulation row, and no test set was judged. The
map-only steps of the test maps that had started were stopped (no test query was read).

Leave-one-data-set-out of the level (margin 0.3, as section 4; MulRan = loop closure and across sessions together):

| Fold | a from the other two | Result (form 2) |
|---|---|---|
| KITTI | 2.36 | 1,966 / 0 / **13**, c 0 (fail; 30 wrong without the margin) |
| MulRan | 3.61 | 2,085 / 196 / 0, c 0 |
| NCLT | 3.61 | 7,734 / 125 / 0, c 0 |

Reading:
- As for the single view (section 2), the KITTI negatives that come close to the level are in the small first block
  maps: in maps with fewer than 100 views, 21 negatives have min(S, G) > 2 (of 2,216), against 4 of 4,805 in maps with
  more than 300 views. The accumulated views of a small map give a lower lead level than the single views of the same
  map (KITTI 10 b004: delta 20.8 against 27.8); the views have fewer landmarks than the queries (median 735 against
  1,029), because a map view carries the merged map landmarks and a real accumulated query carries the detections of
  every scan.
- On MulRan and NCLT the map-null rule is safe at 1e-3 with a margin (largest negative 1.99-2.06), but finds fewer
  than the own pairs: MulRan loop closure 1,861 against 2,228 (the pair has 3 control answers), across sessions 1,081
  against 1,645, NCLT 8,512 against 9,297.
- What would let the row pass is not decided here: a stricter level for all sets (KITTI needs a >= 3.31 on both, eps
  about 5e-4), a minimum number of views per map higher than 20 for the accumulated statistics, or the single-view
  statistics for the first block maps. Each of these is a new free value or a change of the frozen form; the lead
  decides.

## 12. Effective bits of our answers, single scan and accumulation (2026-12-08; processor only, stored runs)

Code: [bits_ours.py](../scripts/lidar_benchmarks/bits_ours.py) (`table`, `pairs`, `size`). Output: `map_null/bits_ours.json`.
Definition as for the baselines (branch `baseline-scale`, docs/baseline_scale.md section 3): bits of a right answer =
-log2 (share of chance pairs at or above its value). The value is the count of the count check (the number the decision
uses) or the vote count of the pose. Chance values: the queries whose answer is a wrong place (beyond 15 m) and the
control queries. One chance query against a map of L km counts as 349 L pairs (349 entries per km as in the baseline
maps), with one pair at or above the value at most. Tail: exponential fit on the top 1%, 2% and 5% of the chance
queries (range given). Development sets only (KITTI block maps, median 0.6 km; MulRan loop closure, 2.2 km; NCLT
2012-01-15 map 7.5 km and the control map 3.7 km). Right answers = label found (2 m, 5 deg), also below the threshold.

Count check, bits: median / weakest 10% / weakest 1% of the right answers.

| Data set | Mode | Right answers | Count 50 / 10 / 1% | Chance count 50 / 99% / max | Bits 50% | Bits 10% | Bits 1% | Above every chance value | Right with 18.4 bits or more |
|---|---|---|---|---|---|---|---|---|---|
| KITTI | single scan | 1,814 | 168.2 / 57.0 / 15.4 | 13.6 / 33.5 / 51.6 | 61-66 | 22.7-23.7 | 9.4 | 1,653 | 1,684 |
| KITTI | accumulation | 2,033 | 314.4 / 102.5 / 28.6 | 24.5 / 65.8 / 89.9 | 56-79 | 20.9-24.1 | 9.4 | 1,868 | 1,897 |
| MulRan loop closure | single scan | 2,462 | 140.0 / 34.9 / 13.8 | 8.9 / 33.9 / 46.0 | 45-51 | 16.6-16.8 | 12.0 | 2,140 | 2,178 |
| MulRan loop closure | accumulation | 2,478 | 244.2 / 72.7 / 40.3 | 16.5 / 58.8 / 105.0 | 33-46 | 17.7-18.3 | 13.3 | 2,115 | 2,208 |
| NCLT | single scan | 9,564 | 47.1 / 25.3 / 14.1 | 10.1 / 19.7 / 25.8 | 37-42 | 21.5-22.5 | 14.0 | 8,557 | 9,071 |
| NCLT | accumulation | 9,766 | 83.0 / 47.2 / 25.6 | 14.2 / 28.6 / 38.0 | 42-46 | 25.8-27.2 | 16.0-16.1 | 9,272 | 9,540 |

Vote count of the pose (NCLT single scan: not stored), bits 50 / 10 / 1%: KITTI single 27-31 / 13.0 / 8.6,
accumulation 27-36 / 10.5 / 8.1; MulRan single 21-24 / 10.9 / 10.2, accumulation 24-27 / 11.3 / 10.4; NCLT
accumulation 28-30 / 16.4 / 11.0.

- Chance pairs 2.5-5.1 million: values up to 21.3-22.3 bits are counted; above this the bits come from the tail fit.
  85-95% of the right answers lie above every chance value, so the median is an extrapolation (range 10 bits and more).
- The same queries in both modes (`pairs`): KITTI right in both 1,694, single scan only 120, accumulation only 339;
  MulRan loop closure 2,351 / 111 / 127. In both: count x 2.11 (KITTI) and x 1.86 (MulRan) with 3.3 and 3.6 times the
  landmarks. Accumulation only: count of the single scan 15.9 and 13.9 (median, chance level), accumulated 134.0 and
  55.1.
- Reading: accumulation doubles the count of the right place and the chance count (99% value x 2.0 KITTI, x 1.7
  MulRan, x 1.45 NCLT). Per answer the bits stay (KITTI, MulRan) or rise by 2-5 (NCLT). The gain is in the number of
  answers.
- Chance against the map size (`size`; single scan; query sets of the branch scale-lookup; other parts of the joint
  map are other drives and data sets): the best count of a wrong pose among the 5 candidates of the count check does
  not rise. NCLT 2012-05-26, finer index with 256 per sub-cell, 99% value at own map / 10 / 30 / 100 / 300 km: 21.1 /
  21.6 / 20.4 / 21.6 / 22.1 (out-of-map at 100 km 20.5); KITTI 13: 41.2 / 38.5 / 37.8 / 29.4 (out-of-map 19.6). The
  largest vote count of a wrong pose, 50% / 99%: NCLT 70 / 148 at the own map, 72 / 170 at 300 km; KITTI 13 117 / 191
  and 120 / 219 at 100 km. The right pose among the 5 candidates: NCLT 909 / 888 / 866 / 817 / 741, KITTI 13 455 /
  438 / 432 / 428. So the bits per map entry above hold for maps of the development size; on larger joint maps the
  chance count stays and the loss is in the right poses that do not reach the candidates.
- Not measured: accumulation on a large map (no stored run); the same-data-set chance of the baselines; test sets.

## 13. Final design, one test run (freeze of 2026-12-08, before any query of this design on a test set)

**Design (one setting for all data sets).** The unified method U (landmarks = objects + top-view corners; in the
forests objects only, the tree detections of docs/forest_map_rule.md; triples, gravity vote, list of 50, count check
test2 at 0.3 m, pick among 5 candidates) with the finer index of the lookup (docs/scale_lookup.md section 11: entries
of every lookup cell in sub-cell order, stored float32 descriptors, at most 256 entries read per sub-cell; member room
65,536; engine variant "member=65536+ccap=256_subf"), and the thresholds from the map: the frozen map-null rule
(section "Freeze") with the own-map statistics of this same engine (map-only step: all views of the map, list of 50,
hypotheses within 30 m dropped, first 5, tail above the 90% value, predictive tail; answer if the probability is at
most 1e-3 for the count and for the lead; fewer than 20 views = no answer; 24 bytes per map; never refitted on a joint
map). Nothing else changes: maps, map builder, landmark values per sensor (car, NCLT scanner, forest trees), hash,
vote and count check are those of U.

- Configs: `configs/lidar_benchmarks/unified.toml` `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car` (forest) = `ours_u_car`,
  `ours_u_nclt`, `ours_uo_car` with `gpu.lookup = "inplace:fmt=f32,sub=1"`, `engine.extra.cell_cap = 256`,
  `member_cap = 65536`. Runners: method `ours_uf` in `lc.py`, `xs.py`, `kitti_baselines/run_kitti.py` (U's map
  folders); forest: `forest_mapnull.py --config ours_ufo_car --out forest_final` (row A's maps).
- Map-only statistics: `map_null.py accstep --mode final` (maps on disk: KITTI global-localisation maps, DCC01,
  Riverside01, NCLT 2012-01-15 and its control map) and `map_null.py mapstep --mode final --lcroot` (the block maps
  that the loop-closure query runs build; deleted after the step). Files `map_null/src_final/`.

**Runs (each once; test sets of docs/unified_method.md and docs/forest_map_rule.md):**

| Set | Queries and maps | Runner |
|---|---|---|
| KITTI global localisation | 00, 02, 05, 06, 08: own map and control map (SemanticKITTI poses) | `run_kitti.py --method ours_uf --kind own|control` |
| KITTI loop closure | 00, 02, 05, 06, 08 and their control runs (block maps) | `lc.py run --data kitti --method ours_uf [--kind control]` |
| MulRan loop closure | KAIST01-03, DCC03, Riverside02 (block maps); control: `xs.py --control` of the query sequences | `lc.py run --data mulran --method ours_uf`, `xs.py run --control` |
| MulRan across sessions | DCC01 -> DCC02, Riverside01 -> Riverside02; control: DCC02, Riverside02 | `xs.py run --data mulran --method ours_uf --map ... [--control]` |
| NCLT | 2012-02-04, 03-17, 06-15, 09-28, 11-16, 2013-02-23 against 2012-01-15; control against KITTI 00 | `xs.py run --data nclt --method ours_uf [--control]` |
| Wild-Places Venman | the 11 test pairs of docs/forest_map_rule.md (development pair q04_m03 first, pipeline check) | `forest_mapnull.py run --config ours_ufo_car --out forest_final` |
| DigiForests | C1 2024-07, D2 2023-10, D2 2024-07, M2 2023-10, M2 2024-07 against 2023-03 (development C1 2023-10 first) | as above |

Evaluation as section 7 (both count forms, control answers, recall at 100% precision with the score min(S, G)),
against the stored baseline rows. Time per query: a second pass of 400 evenly spread queries per set under the
exclusive GPU lock where the map is on disk (KITTI global localisation, MulRan across sessions, NCLT), whole call =
landmark extraction + engine + decision; loop closure: the times of the shared-lock run, marked as such. Bytes of the
map: landmark map, engine cache with the layout of the finer index, and the 24 bytes of the statistics.

### 13.1 Test results of the final design (2026-12-09; each test set run once)

All runs of the list above ran once with the frozen design (commit b07e34c; code fixes after it only in the runners'
options, no change of a value). Map-only statistics: 1,542-3,549 views per map on disk, every block map of the
loop-closure runs (KITTI 00, 02, 05, 06, 08; MulRan KAIST01-03, DCC03, Riverside02), forests every map. Development
check before the test runs: the joined engine of branch `devel` gave the stored answers of U on all 3,281 queries of
KITTI 13 loop closure (every pose, count, pick and lead equal). Forest pipeline check on the development pairs: Venman
q04_m03 537 / 0 / 0, DigiForests C1 2023-10 325 / 3 / 0 (as row A).

Form (a), the papers' rule: TP by place / by pose (answers on positives, of them beyond the radius); form (b), all
queries: found / near / wrong, c = control answers; R100 = recall at 100% precision (a) / (b) %. Our score for R100:
min(S, G) of the map rule. Baselines: the stored rows of docs/unified_method.md (their development thresholds).

**Form (a)**

| Method | KITTI global loc. (2,040 pos.) | KITTI loop closure (2,181) | MulRan loop closure (7,648) | MulRan across sessions (6,520) | NCLT (24,168) |
|---|---|---|---|---|---|
| **Ours, final design** | 1,963 / 1,963 (1,963, 0); 96.3 | 2,056 / 2,056 (2,056, 0); 94.7 | 7,379 / 7,352 (7,379, 0); 99.4 | 4,532 / 2,779 (5,403, 871); 0.0 | 19,812 / 19,565 (19,812, 0); 82.5 |
| Ours, U + map rule (section 7) | 1,924 / 1,924 (1,924, 0); 94.4 | 2,027 / 2,027 (2,027, 0); 93.2 | 7,372 / 7,346 (7,372, 0); 99.2 | 4,525 / 2,763 (5,404, 879); 0.0 | 19,326 / 19,093 (19,326, 0); 82.8 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 |
| EgoNN | 1,838 / 1,824 (1,838, 0); 95.0 | 1,770 / 1,755 (1,770, 0); 94.0 | 6,880 / 6,880 (6,880, 0); 93.7 | 1,148 / 593 (1,210, 62); 0.6 | 5,274 / 5,202 (5,283, 9); 10.8 |
| Scan Context | 1,373 / 1,343 (1,376, 3); 21.0 | 1,410 / 1,380 (1,413, 3); 19.8 | 3,991 / 3,988 (3,991, 0); 78.5 | 2,819 / 1,457 (3,339, 520); 0.3 | 0 / 0 (0, 0); 0.0 |
| STD | 1,204 / 1,182 (1,253, 49); 8.1 | 80 / 79 (82, 2); 38.8 | 3 / 3 (3, 0); 7.2 | 55 / 40 (72, 17); 0.0 | 66 / 64 (66, 0); 0.7 |
| BTC | 986 / 985 (987, 1); 45.5 | 78 / 77 (78, 0); 37.9 | 32 / 32 (32, 0); 70.9 | 361 / 200 (371, 10); 0.5 | 230 / 226 (231, 1); 0.3 |

**Form (b)**

| Method | KITTI global loc. (7,135 queries) | KITTI loop closure (17,135) | MulRan loop closure (21,421) | MulRan across sessions (8,140) | NCLT (27,970) | False answers, all five |
|---|---|---|---|---|---|---|
| **Ours, final design** | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / **1**, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | **1** |
| Ours, U + map rule (section 7) | 2,436 / 0 / 0, c 0; 34.2 | 2,933 / 0 / 0, c 0; 17.4 | 9,884 / 26 / 1, c 0; 46.0 | 2,858 / 3,451 / 0, c 0; 37.1 | 20,306 / 249 / 0, c 0; 75.4 | 1 |
| Ours, U + per-data-set pairs | 2,477 / 0 / 0, c 0; 35.0 | 3,025 / 0 / 2, c 0; 17.2 | 9,872 / 26 / 0, c 2; 45.8 | 2,865 / 3,438 / 0, c 0; 35.2 | 21,053 / 279 / 3, c 1; 65.0 | 8 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 58 |
| EgoNN | 1,831 / 14 / 18, c 0; 20.3 | 1,755 / 15 / 20, c 0; 4.2 | 6,973 / 0 / 0, c 0; 34.2 | 593 / 644 / 0, c 0; 8.1 | 5,202 / 79 / 2, c 0; 9.2 | 40 |
| Scan Context | 1,343 / 33 / 0, c 0; 19.4 | 1,380 / 33 / 13, c 0; 7.1 | 3,988 / 3 / 0, c 0; 24.6 | 1,457 / 1,869 / 137, c 0; 11.4 | 0 / 0 / 0, c 0; 0.0 | 150 |
| STD | 1,338 / 42 / 39, c 9; 9.9 | 112 / 4 / 21, c 0; 4.6 | 3 / 0 / 0, c 0; 1.4 | 41 / 18 / 21, c 0; 0.0 | 64 / 2 / 0, c 0; 0.6 | 90 |
| BTC | 1,013 / 2 / 13, c 2; 13.1 | 95 / 2 / 11, c 1; 3.6 | 32 / 0 / 0, c 0; 3.3 | 202 / 162 / 12, c 0; 0.4 | 228 / 5 / 0, c 0; 1.8 | 39 |

Correction of 2026-12-09: R100 (b) of the final design on MulRan across sessions is 38.3 (the first value, 41.7, was
computed before the control rows of Riverside02 were complete; recomputed from the stored rows with `rule_frame` and
`test_table`, all counts unchanged; highest control score: Riverside02 frame 252 on the DCC01 map, min(S, G) = 1.95).

**Forests** (form (a) place / pose (answers, beyond 5 m); form (b) found / near / wrong; R100 (a) / (b) %; the stored
rows and the split of docs/forest_map_rule.md):

| Method | Wild-Places Venman, 11 test pairs (5,583 queries, 5,520 pos.) | DigiForests, 5 test sessions (1,441 queries, 1,243 pos.) |
|---|---|---|
| **Ours, final design** | 5,520 / 5,504 (5,520, 0); 5,567 / 16 / 0; 100.0 / 99.7 | 708 / 699 (708, 0); 784 / 9 / 0; 79.7 / 74.0 |
| Ours, U + map rule (row A of docs/forest_map_rule.md) | 5,519 / 5,503 (5,519, 0); 5,566 / 16 / 0; 100.0 / 99.7 | 708 / 699 (708, 0); 784 / 9 / 0; 79.7 / 74.0 |
| TreeLoc++ first answer | 5,263 / 5,237 (5,517, 254); 5,290 / 35 / **258**; 93.8 / 92.7 | - |
| BEVPlace++ | 41 / 41 (41, 0); 41 / 0 / 0; 20.8 / 14.4 | 253 / 227 (253, 0); 227 / 26 / 0; 38.1 / 27.6 |
| Scan Context | 98 / 80 (124, 26); 80 / 19 / **25**; 0.4 / 0.3 | 2 / 2 (2, 0); 2 / 0 / 0; 1.3 / 1.0 |

**Against the earlier test run of U with full table reads (section 7, the same map rule), per query (found = 2 m and
5 deg):** KITTI global localisation +44 / -14 (2,436 -> 2,466), KITTI loop closure +48 / -23 (2,933 -> 2,958),
MulRan loop closure +34 / -28 (9,884 -> 9,890), MulRan across sessions +51 / -23 (2,858 -> 2,886), NCLT +889 / -337
(20,306 -> 20,858); Venman +1 (5,566 -> 5,567), DigiForests equal (784). The one false answer is the same query as in
section 7: MulRan DCC03 frame 2,795, 197 m from the truth, block map b027 (535 views): count 34.25 against the map
level 31.1 (S = 3.40), lead 20.1 against 18.4 (G = 3.25). The next negatives of that set have min(S, G) 2.39-2.52.

**Bytes of the map** (disk, maps on disk; the robot needs the landmark map and the 24 bytes; the engine cache and the
layout of the finer index are built from it at the load): NCLT 2012-01-15 (7.5 km) landmarks 12.1 MB, engine cache
299.5 MB, layout 84.3 MB; MulRan DCC01 (4.9 km) 13.1 / 310.4 / 88.5 MB; Riverside01 (6.4 km) 9.6 / 214.6 / 63.3 MB;
KITTI global-localisation maps (0.7-3.6 km) 1.5-7.6 / 35.6-151.8 / 11.2-42.2 MB. Landmark map 1.6-2.7 MB per km; all
three together 45-87 MB per km. GPU memory as loaded: 36 bytes per map triple (docs/scale_lookup.md section 11).

**Time per query** (median ms: whole call; front-end (landmark extraction) / engine and decision, each a separate
median as in docs/unified_method.md). Final design: about 400 evenly spread test queries per set under the exclusive
GPU lock (answers of these timing runs not used); loop closure and forests: the shared-lock runs, marked (not valid
as times: other agents' GPU jobs ran). Baselines and U: the stored exclusive-lock times of docs/unified_method.md.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|---|
| **Ours, final design** | 5.1 (5.9 / 4.5) | 9.5 (6.4 / 5.3), shared lock | 6.5 (4.0 / 4.1), shared lock | 6.0 (4.5 / 4.8) | 37.2 (31.2 / 6.1) |
| Ours, U (section 7 rows) | 9.4 (4.7 / 8.8) | 15.7 (4.6 / 14.5) | 12.3 (4.1 / 7.2) | 22.5 (3.7 / 20.1) | 63.2 (31.1 / 62.3) |
| BEVPlace++ | 17.6 (16.5 / 0.5) | 17.1 (16.5 / 0.5) | 12.9 (12.3 / 0.5) | 13.0 (12.3 / 0.5) | 13.4 (12.6 / 0.5) |
| EgoNN | 22.2 (18.5 / 3.2) | 22.2 (18.8 / 3.2) | 18.3 (15.8 / 3.3) | 17.9 (15.8 / 0.9) | 24.6 (17.1 / 3.7) |
| Scan Context | 6.2 (2.9 / 2.9) | 6.1 (3.2 / 2.8) | 3.8 (0.9 / 2.8) | 3.9 (0.9 / 2.8) | 4.1 (1.1 / 2.8) |
| STD | 28.9 | 23.8 | 82.0 | 173.2 | 89.2 |
| BTC | 21.1 | 16.1 | 43.8 | 125.4 | 33.8 |

Forests (engine and decision only; the tree detections are given, their time is not included; shared lock): final
design 6.4 ms (Venman) and 2.2 ms (DigiForests) median, U (row A) 38.5 and 11.1 ms. The NCLT front-end (31 ms, the
processor extractor with the scanner values) dominates the NCLT time; the engine and decision take 6.1 ms.

Reading:
- The final design keeps the false answers at 1 over the five car test sets (the same MulRan DCC03 query as U with the
  map rule) and 0 in both forests; the per-data-set pairs of U had 8, BEVPlace++ 58, EgoNN 40.
- It finds more than U with the map rule on every set (+6 to +552 per set) and more than BEVPlace++ in form (b) on
  every set (KITTI global localisation 2,466 against 2,102; NCLT 20,858 against 19,872); in form (a) BEVPlace++ finds
  more on KITTI (1,996 against 1,963 and 2,135 against 2,056).
- Time: 5.1-9.5 ms per KITTI and MulRan query, below BEVPlace++, EgoNN, STD and BTC on these sets; Scan Context is
  faster on KITTI loop closure and MulRan (3.8-6.1 ms; our loop-closure times are shared-lock times). NCLT 37.2 ms,
  of which 31 ms are the landmark extraction.

## 14. Thresholds from the map for the accumulation row (2026-12-08; development only, not frozen, no test run)

Goal of the user: accumulation as the best row, zero false answers, no value per data set. Development sets as
section 11 (KITTI loop closure with controls; MulRan loop closure Riverside03 and across sessions Riverside01 -> 03,
with the control; NCLT 2012-05-26 and 2012-08-20 with the control), judged on the stored runs of the accumulation
row of U (count and lead of every query). Oxford Spires is left out (no drive order in its map). The map-only
statistics are those of U's engine (the final design of section 13 was not run on these development rows).
Code: `map_null.py` (`mapstep`, `accstep` with the modes below; `raw_query`, `file_rule(window=...)`).

Forms of the accumulated map view (all with the frozen tail model, 1e-3 on count and lead):

- **Map views** (section 11): the map landmarks that each keyframe of the window observed.
- **Every map landmark once**: the same, each map landmark only once per view.
- **Raw views**: built like a real query: for map keyframe j the landmarks the extractor gave for that keyframe (all)
  and for its earlier keyframes at 10-60 m of path (objects and the 64 strongest corners each, at most 2,000), every
  keyframe's detections kept apart, moved into the frame of j with the map poses, voted with the query views. The
  landmark counts are now those of real queries (median 1,267 / 1,078 / 757 on KITTI 13, Riverside01, NCLT against
  735-955 for the map views).
- **Window exclusion**: the place of an accumulated view is its whole window, so the hypotheses within 30 m of any
  keyframe of the window are dropped (single view: of the view). Reason, measured: with the 30 m rule of the single
  view, 72-84% of the top 10% of the accumulated map views on MulRan and KITTI 09 picked a place 30-60 m back along
  the view's own path (Riverside01: 90% value 96.1 for these picks, 59.6 for picks beyond 100 m). A real query outside
  the map has no map along its own window.
- **Minimum of views**: no answer from a map with fewer than 100 views (the tail is then fitted on 10 views or more).

Found / near / wrong, c = control answers (development):

| Form | KITTI | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|
| Map views (section 11) | 1,931 / 0 / **1**, c 0 | 1,861 / 4 / 0, c 0 | 1,081 / 491 / 0, c 0 | 8,512 / 167 / 0, c 0 |
| Every map landmark once | 1,933 / 0 / **4**, c 0 | 1,890 / 6 / 0, c 0 | 1,085 / 493 / 0, c 0 | 8,405 / 160 / 0, c 0 |
| Map views, window exclusion | 1,941 / 0 / **6**, c 0 | 2,036 / 11 / 0, c 0 | 1,256 / 708 / 0, c 0 | 8,855 / 187 / 0, c 0 |
| Raw views | 1,873 / 0 / **3**, c 0 | 1,728 / 2 / 0, c 0 | 1,332 / 795 / 0, c 0 | 8,439 / 160 / 0, c 0 |
| Raw views, window exclusion | 1,874 / 0 / **6**, c 0 | 2,001 / 6 / 0, c 0 | 1,475 / 959 / 0, c 0 | 8,619 / 177 / 0, c 0 |
| **Raw views, window exclusion, at least 100 views** | 1,867 / 0 / 0, c 0 | 2,001 / 6 / 0, c 0 | 1,475 / 959 / 0, c 0 | 8,619 / 177 / 0, c 0 |
| Same, at least 75 views | 1,867 / 0 / 0, c 0 | 2,001 / 6 / 0, c 0 | 1,475 / 959 / 0, c 0 | 8,619 / 177 / 0, c 0 |
| Map views, at least 100 views | 1,927 / 0 / 0, c 0 | 1,861 / 4 / 0, c 0 | 1,081 / 491 / 0, c 0 | 8,512 / 167 / 0, c 0 |
| Accumulation, own pairs (frozen 2026-12-04) | 1,949 / 0 / 0, c 0 | 2,228 / 21 / 0, c **3** | 1,645 / 1,121 / 0, c 0 | 9,297 / 234 / 0, c 0 |
| Single scan, map rule (same queries) | 1,660 / 0 / 0, c 0 | 2,014 / 0 / 0, c 0 | 1,468 / 880 / **1**, c 0 | 7,918 / 6 / 0, c 0 |

- The false answers of the raw views with window exclusion are all in the first block maps of KITTI 03 and 18 (25 and
  56 views). With at least 100 views (or 75) they go; 7 right KITTI answers in these maps go too.
- Leave-one-data-set-out of the level (largest negative of the other sets + 0.3; maps with at least 100 views): the
  largest negatives are KITTI 2.49, MulRan loop closure 1.64, MulRan across sessions 2.50, NCLT 2.03; the levels 2.80
  (KITTI fold), 2.79 (MulRan), 2.80 (NCLT) give 0 wrong and 0 control answers in every fold (KITTI 1,879, MulRan
  2,044 + 1,561, NCLT 8,787 found).
- **Against the single-scan row:** more found on KITTI (+207), MulRan across sessions (+7, and the single-scan row has
  1 wrong place there), NCLT (+701); **13 fewer on MulRan loop closure** (2,001 against 2,014).
- Taking the accumulated answer and else the single-scan answer of the same query gives KITTI 1,948 and MulRan loop
  closure 2,086, but adds the single-scan wrong place on MulRan across sessions; it is not a zero-false form.

**Result: no form met all three conditions** (zero false answers on every development set, more found than the
single-scan row on every set). The best form, raw views + window exclusion + at least 100 views, has zero false
answers and passes leave-one-data-set-out, but finds 13 fewer than the single-scan row on MulRan loop closure. It was
not frozen and the test sets were not opened for it. New values in it against the frozen single-view rule: the window
exclusion (a consequence of the window, no number) and the minimum of 100 views (instead of 20).

## 15. Accumulation row with the final design: development check and freeze (2026-12-09, before its test run)

Lead's condition for the freeze (2026-12-09): zero wrong places and zero control answers on every development set,
leave-one-data-set-out passes, and more found than the single-scan row in the sum over the development sets.

**Form (frozen here).** The accumulation query of docs/unified_method.md section B (the scan plus earlier scans at
every 10 m of path back to 60 m, moved by the scan-to-scan odometry; objects and the 64 strongest corners of each
earlier scan; at most 2,000 landmarks; voted with the query views) with the engine of the final design (section 13:
finer index, 256 entries per sub-cell, stored descriptors, member room 65,536; method `ours_ufa`). Decision: the
frozen map rule (tail above the 90% value, predictive tail, 1e-3 on count and lead) with the map-only statistics of
accumulated map views of this same engine:

1. **Map view built like a real query:** for map keyframe j the landmarks the extractor gave for that keyframe and
   for its earlier keyframes at 10-60 m of path (same caps), every keyframe's landmarks kept apart, moved into the
   frame of j with the map poses (`map_null.raw_query`).
2. **Window exclusion:** hypotheses within 30 m of any keyframe of the view's window are dropped (the 30 m of the
   single-view rule, applied to every keyframe of the window). No new number: the window is that of the query.
3. **At least 100 views** per map, else no answer (single view: 20). Not a per-data-set value: one number for all
   maps, so that the tail is fitted on at least 10 views above the 90% value.
- Statistics per map: 24 bytes (as single view); mode `final_accrw` of `map_null.py`; map-only step `--mode
  final_accr` (`accstep` for maps on disk, `mapstep --lcroot` for the block maps of the loop-closure runs).

**Development check with the final engine** (queries `ours_ufa` and `ours_uf` run on the development sets of
section 14 with this engine; statistics of this engine; found / near / wrong, c = control answers; R100 (a) / (b) %):

| Row | KITTI | MulRan loop closure | MulRan across sessions | NCLT | Sum found |
|---|---|---|---|---|---|
| **Accumulation, map rule (form above)** | 1,852 / 0 / 0, c 0; 100.0 / 13.8 | 1,982 / 7 / 0, c 0; 73.1 / 41.0 | 1,387 / 884 / 0, c 0; 0.0 / 36.8 | 8,947 / 362 / 0, c 0; 92.2 / 82.9 | **14,168** |
| Single scan, final design | 1,660 / 0 / 0, c 0; 99.5 / 12.2 | 2,014 / 0 / 0, c 0; 89.3 / 39.7 | 1,530 / 969 / 0, c 0; 0.0 / 29.5 | 8,127 / 7 / 0, c 0; 79.6 / 79.3 | 13,331 |
| Largest negative min(S, G), accumulation | 2.65 | 1.41 | 1.76 | 2.71 | |

- Zero wrong places and zero control answers on every development set.
- Leave-one-data-set-out (largest negative of the other sets + 0.3): levels 3.01 (KITTI fold), 3.01 (MulRan), 2.95
  (NCLT); 0 wrong and 0 control answers in every fold (KITTI 1,851, MulRan 1,982 + 1,387, NCLT 8,998 found).
- Sum of found 14,168 against 13,331 (+837). Per set: KITTI +192, NCLT +820; **MulRan loop closure -32 and MulRan
  across sessions -143** (with U's engine in section 14: -13 and +7). Reported as they are.
- The condition holds; the form is frozen with this commit. **Test runs (each once):** `ours_ufa` on KITTI global
  localisation (own and control), KITTI loop closure (and control), MulRan loop closure (and control), MulRan across
  sessions, NCLT (own and control); map-only step `final_accr` on every test map. Times: exclusive lock, about 400
  evenly spread queries per set (loop closure: KITTI 00 and MulRan KAIST01, maps built before the timed run), for the
  accumulation row and for the single-scan final design on the two loop-closure sets.

### 15.1 Test results of the accumulation row (2026-12-09; frozen form of commit e09f162; each test set run once)

The map-only step of the KITTI global-localisation maps failed in the first pass (the SemanticKITTI pose file was not
selected for its keyframe check) and was run again with it; no value changed. Form (a): TP by place / by pose (answers
on positives, of them beyond the radius); R100 = recall at 100% precision (a) / (b) %.

**Form (a)**

| Row | KITTI global loc. (2,040 pos.) | KITTI loop closure (2,181) | MulRan loop closure (7,648) | MulRan across sessions (6,520) | NCLT (24,168) |
|---|---|---|---|---|---|
| **Ours, accumulation, final design + map rule** | 1,958 / 1,944 (1,958, 0); 96.1 | 2,050 / 2,035 (2,050, 0); 94.2 | 7,325 / 7,276 (7,340, 15); 61.0 | 4,467 / 2,710 (5,353, 886); 0.0 | 21,889 / 20,488 (21,909, 20); 45.8 |
| Ours, single scan, final design (section 13.1) | 1,963 / 1,963 (1,963, 0); 96.3 | 2,056 / 2,056 (2,056, 0); 94.7 | 7,379 / 7,352 (7,379, 0); 99.4 | 4,532 / 2,779 (5,403, 871); 0.0 | 19,812 / 19,565 (19,812, 0); 82.5 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 |

**Form (b)** (found / near / wrong, c = control answers; R100 %)

| Row | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | False answers |
|---|---|---|---|---|---|---|
| **Ours, accumulation, final design + map rule** | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / **1**, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | **1** |
| Ours, single scan, final design | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 1 |
| Ours, accumulation of U, own pairs (docs/unified_method.md) | 2,753 / 6 / 1, c 0 | 3,603 / 4 / 3, c 0 | 10,401 / 144 / 0, c 2 | 2,890 / 3,439 / 0, c 0 | 23,140 / 1,174 / 3, c 0 | 9 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 58 |

**Time per query** (exclusive GPU lock, about 400 evenly spread test queries per set; whole call = landmark
extraction of the scan and of the earlier scans (cached, as on the robot) + engine + decision; median / 90% ms):
accumulation KITTI global localisation 23.9 / 35.6, KITTI loop closure (sequence 00) 14.1 / 18.7, MulRan loop
closure (KAIST01) 25.3 / 29.5, MulRan across sessions 28.0 / 34.6, NCLT 34.6 / 40.4; engine and decision alone
9.5-18.9. Single scan, final design, the two loop-closure sets (missing in section 13.1): KITTI 00 5.0 / 6.6
(front-end 4.9, engine 4.6), MulRan KAIST01 4.5 / 5.5 (5.2 / 4.1). For comparison: BEVPlace++ 12.9-17.6 ms, U's
accumulation row 35-256 ms (docs/unified_method.md).

Reading:
- One false answer over the five test sets: KITTI 08 loop closure, frame 913, 68 m from the truth, block map b009
  (289 views): count 64.75 against the map level 55.8 (S = 3.61), lead 44.75 against 32.9 (G = 3.95). The next
  negatives of that set have min(S, G) 2.77-2.95. KITTI 08 drives the earlier roads in the opposite direction.
- Against the single-scan final design, per query: KITTI global localisation +330 / -87 (2,466 -> 2,709), KITTI loop
  closure +518 / -194 (2,958 -> 3,282), MulRan loop closure +451 / -284 (9,890 -> 10,057), MulRan across sessions
  +277 / -302 (2,886 -> 2,861), NCLT +2,999 / -1,752 (20,858 -> 22,105). More near answers (5-15 m): NCLT 1,567
  against 268; in form (a) 15 (MulRan) and 20 (NCLT) answers on positives lie beyond the radius (none beyond 15 m).
- Against U's accumulation row with its own pairs: fewer found on every set (KITTI loop closure 3,282 against 3,603,
  NCLT 22,105 against 23,140) and 1 false answer against 9.
- Against BEVPlace++: more found in form (b) on every set; in form (a) BEVPlace++ is ahead on KITTI.

**Odometry guess (2026-12-25).** The scan-to-scan odometry that places the earlier scans now starts each GICP step
from the last step scaled by the ratio of the reference-time steps (repair A, docs/odo_fix.md; `lc.StepGuess`,
default of `lc.odometry`, `xs.odometry_at`, `farm_run.odometry`, `rt_night.py odo`; new files `rel_a.*`, the old
files stay and are read with `repair=False`). It repairs the 200 ms steps of the Road Trip reference times. On KITTI
and NCLT the scan times are close to regular and the odometry changes little (docs/odo_fix.md section 9.4); the
stored rows of this section were made with the old guess and are not run again.

## 16. Failure modes of the two false answers of the test runs (2026-12-09; oracle diagnosis, reads the ground truth)

No rule and no value of any method was changed. The block map of each query was built again with U's builder, the
query was run again with the final design (the stored answer was reproduced: the same five counts, pick and lead),
and the query landmarks were moved into the map with the answer pose and with the true pose; a query landmark is
"matched" if a map landmark lies within 0.3 m (the radius of the count check; the count check itself subtracts the
matches of shifted copies, so its value is lower). Code: `scripts/lidar_benchmarks/fail_diag.py`; outputs and
figures: `data/work/demos/lidar_benchmarks/map_null/fail_diag/`.

| | Case 1: single scan, MulRan DCC03 frame 2,795 | Case 2: accumulation, KITTI 08 frame 913 |
|---|---|---|
| Map at query time | block map b027, 535 keyframes | block map b009, 289 keyframes |
| Query to the nearest map keyframe | **80.2 m: the place is not in the map** (a first visit) | **66.1 m: the place is not in the map** |
| True place among the 50 pose groups / 5 candidates | no (no group within 5 m) | no |
| Answer | 197 m from the truth, 0.9 m from a map keyframe, heading 5 deg from the query's | 68 m from the truth, 1.2 m from a map keyframe, heading **179.5 deg** from the query's |
| Kind of place | a road with dense roadside vegetation and clutter on both sides; the map is dense there | a straight street with two regular building fronts 15 m apart, driven by the map in the opposite direction |
| Query landmarks | 599 (269 objects, 330 top-view corners) | 1,084 in 6 views (459 objects, 625 corners) |
| Matched at the answer (0.3 m) | 54: 14 objects, 40 corners; 53 distinct map landmarks | 118: 27 objects, 91 corners; 107 distinct map landmarks; per view 51 / 17 / 12 / 12 / 15 / 11 |
| Spread of the matched landmarks (sd along / across the main axis) | 16.5 / 12.6 m: two clusters on both road sides | 25.5 / 6.5 m: two lines along the street |
| Count check / lead (stored) | 34.25 / 20.1 | 64.75 / 44.75 |
| Map statistics (views; 90% value u, sigma, m; level theta / delta) | 535 views; u 16.0, sigma 3.13, m 53; 31.1 / 18.4 | 289 views; u 29.4, sigma 5.30, m 29; 55.8 / 32.9 |
| Largest count / lead of any map view | 27.4 / 19.9 (99% value 23.0) | 44.4 / 25.5 (99% value 41.3) |
| S / G of the case | 3.40 / 3.25 | 3.61 / 3.95 |
| 10 queries before and after, same row | none answered; S 0.7-2.7, G 0.0-2.5; picks 174-343 m away (no common place) | none answered; 15 of 20 pick the same look-alike (66-72 m), S 1.4-3.2, G 0.1-1.7 |
| Same frame, other row | accumulation: no answer (pick 191 m, S 0.7, G 0.1) | single scan: no answer (pick 69 m, the same look-alike; S 1.5, G 1.2) |
| Same frame and neighbours, BEVPlace++ | no answer (its first candidate 177-199 m away) | no answer (its first candidate 69-89 m away: the same street) |

Figures (top view, map landmarks grey, query landmarks in colour, matched ones outlined; objects and top-view corners
apart): case 1 `fail_diag/dcc03_wrong.png` (answer) and `fail_diag/dcc03_true.png` (true pose); case 2
`fail_diag/kitti08_wrong.png` and `fail_diag/kitti08_true.png`.

Development sets, the highest-scoring negatives of the final design (min(S, G); none above 3):

| Row | KITTI | MulRan loop closure | MulRan across sessions | NCLT |
|---|---|---|---|---|
| Single scan | 2.65 (KITTI 03, 109 m, heading 31 deg, map of 56 views) | 1.98 (a control query, Riverside03 against DCC01) | 2.81 (Riverside03, 38 m, **heading 180 deg**: S 4.22, G 2.81) | 2.21 (426 m, heading 176 deg) |
| Accumulation | 2.65 (KITTI 15, 237 m, heading 90 deg: S 4.29, G 2.65) | 1.41 (a control query) | 1.76 (Riverside03, 38 m, **heading 180 deg**) | 2.71 (20.8 m, S 4.56, G 2.71) |

**Case 1, failure mode.** The query is a first visit: the map at that time has no keyframe within 80 m. In a dense
roadside environment (vegetation edges, many top-view corners) one single scan found 54 chance matches at a place
197 m away, mostly corners in two clusters on both road sides. The count (34.25) lies above every one of the 535 map
views (largest 27.4) and the lead (20.1) just above the largest view lead (19.9). It is one frame: the 10 queries
before and after pick unrelated places with S below 2.7, the accumulation row and BEVPlace++ do not answer. The
development sets hold this kind (a query with no true place, chance in a dense map) only far below the level (control
queries of MulRan at 1.98). Evidence that would have ruled it out: the frames around it (a second look at the same
place does not confirm it: no neighbour picks the same place); the composition of the matches (74% corners, few
objects); a test of the answer against the next frames' answers. None of these is part of the rule.

**Case 2, failure mode.** Also a first visit (66 m to the map). The query drives a straight street with two regular
building fronts; the map holds a street of the same kind 68 m away, driven in the opposite direction. Turned by 180 deg, the accumulated window (60 m of path) lies on the two facade lines of that street: 118
matches in two long lines along it (sd 25.5 m along, 6.5 m across), in every view of the window. This is a
streak: 15 of the 20 neighbour queries and the single-scan row pick the same look-alike, but only frame 913 passes
both levels (S 3.61, G 3.95); BEVPlace++ also ranks the same street first. The development sets hold the same kind:
on MulRan across sessions the highest negatives of both rows are opposite-direction answers 38-77 m away on the same
road (S up to 4.95), refused only by the lead (G 2.76-2.81). So this mode is present in development but sat just
below the level there. Evidence that would have ruled it out: the heading (the answer drives the mapped street against
the direction of every map keyframe there); the shape of the matches (two lines
along one direction leave the pose free to slide along the street; a spread test would flag it); the number of
look-alikes in the list (several candidates on the same street within a few metres). None of these is part of the
rule; the user decides.

## 17. Third test F (adopted 2026-12-24)

Decision of the user of 2026-12-24: the third test of the false-answer audit ([fp_audit.md](fp_audit.md) sections
5.2, 6 and 7) is part of the final design. (Section 16 above was taken; this is the section the decision calls
"section 16".) Nothing else changed: the engine, the map, the count check, the map-only step, S, G, their levels and
the window of the accumulated query stay as in sections 13 and 15. Code: `src/ellipse_recog/core/map_statistics.py`
(`decide_f`, `fisher`, `object_tail`, `LEVEL_F`), `src/ellipse_recog/core/lmrules.py` (`object_excess`), engine
output `lm_obj` (`src/ellipse_recog/methods/ours_gpu.py`). The decision of the methods `ours_uf` and `ours_ufa` uses F
whenever the map statistics carry the object count: `map_null.decide_rows` / `rule_frame` with the map files of modes
`f3`, `f3_accr`, `f3_accrw` (car sets), `farm_run.tails(..., third=True)` / `decide3` (Road Trip; `rt_night.py acc`
with `RT_NIGHT_RULE=three`, the default). The old modes reproduce the stored two-test rows. Numbers of the design with F: [final_design_f.md](final_design_f.md).

**Terms.**

- **Count s** (as before): for a hypothesis, the number of query landmarks with an assigned map landmark of the same
  type within 0.3 m at the hypothesis pose (one-to-one assignment), minus the mean of that number over the 8 moved
  copies of the pose (`test2`). The pick is the hypothesis with the largest s; the lead g is s of the pick minus the
  largest s of a hypothesis more than 5 m away.
- **Object count o**: the same number over the query objects only (landmark type 0: clusters above the ground, as an
  ellipsoid centre), from the same assignment and the same 8 moved copies. It is taken at the pick. The engine gives
  it for every candidate (`debug['lm_obj']`); it costs no extra GPU call (the count step already returns the
  per-landmark distances; on the counts-only path `LmGrid.assign` returns `c3_obj`).
- **Map-only step** (as before): every map view runs as a query against the map; hypotheses within 30 m of the view
  (accumulated views: of any keyframe of the window) are dropped; on the first 5 remaining hypotheses the pick, its
  count b and lead l. New: the object count of the view's pick, o_view. The map file now also holds `obj`, the
  object count of each of the 50 stored hypotheses of each view (`map_null.run_views`).
- **Tail model** (as before, `tail_model`, `tail_p`): u = 90 % value of the views' values, sigma = mean excess above
  u (at least 0.25), m = number of views above u; P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u, the rank share
  (1 + views at or above x) / (V + 1) below u.
- **P_b(s)**: tail probability of the count s under the views' b. **P_l(g)**: of the lead g under the views' l.
  **P_o(o)**: of the object count o under the views' o_view (same model). S = -log10 P_b(s), G = -log10 P_l(g),
  O = -log10 P_o(o). A query that passes S and G without an object count, or a map whose statistics have no object
  count, is an error (`decide_f` raises; review finding 2), never a refusal.
- **F**: Fisher combination of the count evidence and the object evidence: q = P_b(s) P_o(o),
  **F = -log10[q (1 - ln q)]**. q (1 - ln q) is the chance that the product of two independent uniform p values is at
  most q. The two tests are not independent at wrong places of the car maps (Spearman of b and o_view above 0.2 on 6
  of 11 maps, up to 0.68; [tail_diagnostics.md](tail_diagnostics.md) 7.5), so F is not a probability: **F is a fixed
  third threshold**, chosen on development data as the largest development false answer plus 0.3. No rate is
  claimed for it.

**Decision.** Answer only if **S >= 3, G >= 3 and F >= 3.7**. The first two tests are the frozen rule of sections
13 and 15 (rate 1e-3 each); `decide` keeps this two-test decision under its old name, so that the stored rows can be
reproduced; `decide_f` is the three-test decision.

**Level 3.7 and where it comes from.** Fixed in the audit on development data only, before any locked count was read
(`data/work/demos/fp_audit/choice.json`, 2026-12-23 12:51): the largest F of a development false answer that passes S
and G is 3.41 (city route, 2024-12-03-13-13 scan 861), plus the frozen margin 0.3 of this document's margin policy.
The level is fixed; it is not moved here.

**Why.** On the city route the false answers of the two-test rule are lines of roadside corners that fit another
road (1-11 object matches against 50-93 corner matches, O 0.01-0.71). F asks that a second landmark type (objects)
agrees as well. A place with a very high count passes with few objects; a place with a moderate count needs some. On
the city-route map views the object count and the total count are uncorrelated (Spearman -0.04), but on most car maps
they are not (see Terms), so the Fisher form gives no rate.

**What F removes on data not used for the choice.** On the development data F removes 16 of 16 false answers of the
two-test rule; this holds by construction (the level is the largest of them plus 0.3, and the form of the test was
chosen on them). On the data not used for the choice the two-test rule has 4 false answers; F removes 1 (KITTI loop
closure, accumulated, 08 frame 913, F 3.18). MulRan DCC03 frame 2795 (single scan, F 3.73) stays; the 2 accumulated
answers of loop 2024-12-04 (F 20, 24) stay as well and are removed by repair A, not by F. Cost per set:
[final_design_f.md](final_design_f.md) section 3. In the forests every landmark is an object, so o = s and F holds
whenever S >= 2.4: F has no effect there.

**Stored per map.** Besides u, sigma, m of b and l (24 bytes): u, sigma, m of the views' object count o_view, 12 bytes
more (36 bytes per map and row; single-scan and accumulated row each). The map-only step itself is unchanged except
that it keeps o for every hypothesis.

**Check against the audit** (`scripts/final_f/check_audit.py`, output `data/work/demos/final_f/check_audit.json`).
On every development row of the audit (KITTI, MulRan loop closure and across sessions, NCLT, city route and short road,
single scan and the accumulated samples; 84,760 rows) the functions of `src` give the same O and F as the audit's
offline code: largest difference 0.0. They remove the same 16 of 16 development false answers (10 single scan, 6
accumulated) at the same price (found lost: MulRan across sessions 139, NCLT 235, city route 11, short road 2; KITTI
and MulRan loop closure 0). The engine's `lm_obj` equals the audit's object count (its hook on the same engine) on
all 5,631 NCLT 2012-05-26 queries and on all 3,549 views of the NCLT map (largest difference 0.0;
`data/work/demos/final_f/devcheck.json`). The check is independent for the object count of the views' pick only: the
tail model (`map_null.tail_model` is the function of `src`) and `fisher` are the same code in both
(design_changes_review.md finding 13). The rows with F of final_design_f.md are the decision of the methods
themselves (`decide_rows`, `decide3`): on 233,588 car rows and 100,368 Road Trip accumulated rows they give the same
answers as the tables (0 differ; `data/work/demos/final_f/tables/method_equality_*.json`).

Tests: `tests/test_map_statistics.py` (Fisher formula; object count of the pick in the view statistics; a query that
passes S and G and fails F, and is answered by the two-test rule; no silent refusal), `tests/test_third_test.py` (F
from S and O, not G; the answer needs S and G; decision at the level 3.7; object count of the pick, not of the first
candidate; `object_excess`), `tests/test_lmrules.py` (`c3_obj` of the GPU against the count from the distances).

Measured share of map views that pass: F >= 3 on 59 of 23,525 map views (11 car maps), against 23.5 at the nominal
level and 16.6 with the object count permuted between the views of a map (dependence raises the count about 3.5
times; [proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md) statement 7a); F >= 3.7 on 17 views
(7.2e-4); all three tests on 8 views (NCLT 7 of 3,549, 2.0e-3). Numbers of the design with F on every set: [final_design_f.md](final_design_f.md).
