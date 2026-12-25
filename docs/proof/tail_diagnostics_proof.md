# Proof of docs/tail_diagnostics.md and docs/calibration.md (2026-12-25)

Task: prove or refute the headline statements of [tail_diagnostics.md](../tail_diagnostics.md) (commit 0c487861, not
checked before) and of the headline table of [calibration.md](../calibration.md). Measurement on stored rows only; no
query and no map-only step was run; `src/` not changed.

How checked:
- Code read line by line: `scripts/tail_diag/diag.py`, `scripts/calibration/common.py`, `analyze.py` (lines, e1, e3,
  e4, e5, e6, views), `src/ellipse_recog/core/map_statistics.py`.
- Numbers computed again by `scripts/proof/tail_proof.py`. It imports nothing from `scripts/tail_diag`,
  `scripts/calibration` or `src/`: the rule (tail model, level, rank share, first 5 hypotheses beyond 30 m, lead), the
  generalised Pareto fit (two-parameter maximum likelihood, profile interval by root finding), the Simes sequence and
  the Fisher combination are written again. Inputs: `/media/leonard/T9/ellipse-recog/calibration/` (rows, views, hard
  queries), `map_null/bg_final`, `map_null/src_f3` (only the files that existed at 01:50 on 2026-12-25),
  `map_null/src_final/nclt/lm_test2.npz`. Work files: `data/work/demos/proof/tail_diag/` (not in git).
- Formulas read in the papers (`/home/leonard/latex/hough_pr/literature/`): bates2023testing (Propositions 1-3,
  Eq. 12, p. 5), barber2023conformal (Theorem 6, Eq. 35-36), balkema1974residual (PDF pp. 798-804: Lemma 3, Theorem 5,
  Corollary), scarrott2012review (p. 41), hitz2024discrete (p. 525). The proof of the statistics papers
  (`/home/leonard/latex/hough_pr/kb/proof/core_stats.md`, same day, another reader) was compared; where it bears on a
  verdict the paper was read again here.

## Terms

- **eps**: set rate of each test (frozen 1e-3). **View**: one map keyframe run against its own map. **In-sample**:
  the views judged with the fit of the same views.
- **Row**: one decision (one scan against one map). **Place**: false answers whose true positions are linked by
  less than 50 m (single linkage).
- **Design effect (deff)**: variance of a count of events over the variance of independent events. Estimator used
  here: deff = sum(size^2) / sum(size) over the places (a count of events that arrive in places of random size has
  this variance ratio if the places arrive independently). **Interval by places**: exact (Clopper-Pearson) interval
  with k / deff events in n / deff rows. It assumes independent places; it ignores a difference of the rate between
  drives.
- **Extremal index**: 1 if the views above u are spread independently along the drive; below 1 they come in runs of
  mean length 1 / index (intervals estimator of Ferro and Segers, views in keyframe order).
- **Block bootstrap**: the views of a map are drawn again in blocks of 100 consecutive keyframes (300 draws), u and
  the fit are computed again; 95 % percentile interval. It keeps the runs of the views.
- **xi**: shape of the generalised Pareto law (0 = exponential, above 0 heavier).

## 1. Headline statements of tail_diagnostics.md

| # | Statement | Where | Verdict | Corrected value | How checked |
|---|---|---|---|---|---|
| 1a | Count tail: median xi -0.21, conservative on most maps | Summary 1d, section 1 | confirmed | car test -0.21, accumulated -0.26, development -0.25, Road Trip -0.07 (7 maps; 3 of 7 with GPD / fit above 1). Interval counts of the document reproduced on all maps (above 0: 11 / 9 / 0 / 1; below 0: 211 / 230 / 60 / 2) | own fit and own profile interval on all 1,224 maps; GPD / fit above 1 on 74 of 495 (test), 68 of 489 (accumulated): same counts |
| 1b | Lead tail: xi about 0.01, heavier than the fit on 30-50 % of the maps | Section 1 reading | imprecise | median 0.01 (test), -0.02 (accumulated), 0.02 (development), 0.10 (Road Trip). Heavier by the point estimate on 45-54 % (GPD / fit above 1: 230 of 494, 221 of 489, 72 of 152, 7 of 7); with the profile interval above 0 on 15 % (test, 76 of 494), 35 % (accumulated, 169 of 489), 11 % (development) | own fit; the two shares bracket "30-50 %" but neither equals it |
| 1c | Lead test alone 1.18-1.77 eps, both tests 0.0-0.31 eps, pooled over main maps | Summary 1e | confirmed | same numbers (car test 54 and 12 of 39,062; accumulated 69 and 4 of 38,999; development 8 and 0 of 6,755; Road Trip 69 and 8 of 41,056). With the view left out of its own fit: lead 1.33-1.85 eps, both 0.00-0.31 eps (accumulated 0.13) | own main-map list and own rule; leave-one-out fit added. The 12 of the car test group are 8 NCLT, 3 KAIST03, 1 KITTI 06; without NCLT 4 of 35,513 (0.11 eps). The 20 car test maps are 5 KITTI drives (11 maps), 4 MulRan routes (8 maps) and NCLT |
| 2a | NCLT: xi 0.23 [0.13, 0.36] | Section 1 | confirmed as computed; not significant | 0.23 [0.13, 0.36] reproduced; lattice form 0.26. The profile interval takes the excesses as independent. Block bootstrap: [-0.18, 0.50] (count), [-0.10, 0.40] (lead). The level 27.0 has the 95 % range [23.4, 33.1] | own fit, own profile interval, block bootstrap |
| 2b | NCLT: both tests 2.3 eps on map views, 2.0 eps on hard queries [0.55, 5.1] | Summary, plain reading | imprecise (numbers right, evidence overstated) | 8 of 3,549 and 4 of 2,000 are right. 7 of the 8 views are keyframes 3087-3096, a 20 m stretch of one road (x -79, y 388-408; picks 32-46 m away); 3 of the 4 hard false answers have their truth within 1 m of the same stretch. So both numbers measure one place, not two tests. Views: 2 runs, exact interval if independent [0.97, 4.4] eps. Hard: 2 places, interval by places [0.16, 8.2] eps | view positions from `src_final/nclt/lm_test2.npz` (views equal the stored ones), truth of the hard rows |
| 2c | KAIST03 and Road Trip loop 2025-08-06 borderline | Plain reading | confirmed | KAIST03: 3 of 2,342 views (1.3 eps), hard 2 of 452 (one place; by places [0.11, 24] eps). Loop 2025-08-06: count alone 26 views = one run of keyframes 982-1010; this run gives xi 0.65 (block bootstrap [-0.69, 0.84]; level 61.7, range [33, 126]); both 2 views; hard 5 count, 1 both | own rule; runs of view indices; block bootstrap |
| 3 | Tail start 80 / 90 / 95 %: 12 / 10 / 9 false answers of 80,188 | Summary 2, section 2 | confirmed | 12 / 10 / 9 (1e-2: 85 / 81 / 80; 1e-4: 1 / 1 / 1; accumulated 0 / 0 / 0 of 30,403; hard 7 / 7 / 4). The 80,188 rows are 64,188 distinct scans: the joint lines run 5,000 scans against 3 or 5 map sizes | refit from the views with own tail model; stored S and G reproduced with difference 0 on every line |
| 4 | A distribution-free certificate of 1e-3 needs 4,605 views; count certified on two maps, lead on none | Summary 3a, section 3 | number imprecise; "certified" wrong | Smallest V with b_1 <= 1e-3 at delta 0.1: 4,604 with k = floor(V / 2) as `simes_b` has it, 4,603 with k rounded up (core_stats.md); 4,605.2 is the approximation 2 ln 10 / eps. The number follows from the paper's choice k = V / 2: with k = V (only the largest view used) 2,302; with delta 0.05: 5,990 and 2,995. Proposition 3 needs "n i.i.d. samples" (p. 17; p. 5: "our high-probability bounds require the independence of the data points") and a continuous score. The views are not independent: extremal index of the count 0.07 (Sejong) and 0.15 (loop 2025-07-18). No map is certified, count or lead. The summary said 3 maps, section 3 said 2 | Eq. 12 written again; Monte Carlo coverage of the sequence 0.899 at n 400 (set 0.9); runs of tail views; paper text |
| 5 | Design effect 4.5-18: the exact intervals of calibration.md are 2-4 times too narrow | Section 6 point 4 | imprecise | The 4.5-18 is reproduced (4.4-16.8) but it is the design effect of count-test passes at 1e-2, from a bootstrap over 4-11 drives. It is unstable (MulRan loop closure: 0.7 to 21 when one drive is left out) and it is not the design effect of the false answers. False answers, by places: 2.4-2.6 at 1e-3 (interval 1.6 times wider), 1.7-7.4 at 1e-2 (1.3-2.7 times), 2.8-108 at 0.1 (1.7-10 times; city route 28, 5.3 times). "2-4 times" holds near 1e-2 only | own bootstrap, leave-one-drive-out, linearised variance over drives, deff by places (section 3 below) |
| 6 | Multiplicity: 80.2 expected, 10 measured; count alone 27, lead alone 24, P(lead given count) 0.37 | Summary 6, section 6 | confirmed | same; 0.37 has the exact interval [0.19, 0.58]. With distinct scans the expected number is 64.2 | own lines from the parquet rows |
| 7a | Views with F >= 3: 59 against 23.5 expected; Spearman up to 0.68; the Fisher level is optimistic | Section 7.5 | confirmed; one count wrong | 59 of 23,525. Spearman above 0.2 on 6 of 11 maps (not 7); 0.68 is KITTI 06 (262 views). With the object evidence permuted between the views of a map (independence, same marginals) 16.6 are expected, so dependence raises the count 3.5 times. NCLT (Spearman 0.00): 18 against 10.3 permuted; there the excess comes from the count tail itself | own view statistics from `src_f3`, own Fisher formula, 400 permutations per map |
| 7b | F does not fix NCLT | Section 7.5 | confirmed | 7 of the 8 views of 2b also pass F >= 3.7 (2.0 eps) | same |

## 2. Other statements checked

| Statement | Where | Verdict | Corrected value | How checked |
|---|---|---|---|---|
| The diagnostic fits the tail as the engine does | diag.py | confirmed | `diag.py` calls `map_statistics.tail_model`, `tail_p`, `level`; my copy of the rule gives the stored S and G with difference 0 on all 80,188 + 30,403 rows and the stored b of all 17,000 hard rows | own rule |
| Scores are multiples of 1/8; the lattice shifts Var/mean^2 by less than 2 % | Section 1 | imprecise | 100 % of the values on the 1/8 lattice, 12 % integers; u is a lattice value on 69 % of the main maps. Then the lattice lowers Var/mean^2 by 2 % at a mean excess of 6 counts and by 4-5 % at 2.3-3 counts (most lead tails). Shape: the lattice form of the likelihood (P(y) = S(y - 1/8) - S(y)) moves xi by 0.01 (median), 0.05 (largest), always towards heavier | simulation; own lattice fit on the 114 main-map statistics |
| Var/mean^2 -> 1 iff exponential limit (balkema Corollary p. 804); geometric limit iff R(n+1)/R(n) -> constant (Theorem 5) | Section 1 | imprecise | Corollary and Theorem 5 read as cited. Lemma 3 (p. 798): a law in the domain of a continuous limit has R(x - 0) / R(x + 0) -> 1, so a lattice law is in none; the corollary is not a test for lattice scores. With the 1/8 lattice the effect is the 2-5 % above, small against the measured 0.73 and 1.9. Theorem 5 needs the ratio to tend to a value in (0, 1) | PDF pp. 798-804; core_stats.md agrees |
| Profile intervals of xi; "interval above 0 on 11 of 495", "below 0 on 211" | Terms, Summary 1d | wrong as intervals | Counts reproduced. Valid for ties (see above), not for dependence. Extremal index 10 / 50 / 90 % over the main maps: count 0.05 / 0.15 / 0.42, lead 0.37 / 0.61 / 0.91. Block bootstrap on the main maps: on the main maps with at least 1,000 views (22 single scan, 14 accumulated): count, interval above 0 on 0 maps (profile 2: NCLT, loop 2025-08-06), below 0 on 11 of 22 (profile 13) and 6 of 14 accumulated (profile 9); lead, above 0 on 1 of 22 (freeway; profile 8) and 4 of 14 accumulated (KAIST01-03, NCLT; profile 5). Width against the profile interval, 10 / 50 / 90 %: count 1.0 / 1.6 / 2.9, lead 0.8 / 1.1 / 1.4 | intervals estimator; block bootstrap |
| Lomax level: realised rate 0.4-2.0 eps at m = 95; rank form Beta law (Proposition 1) | Summary 3b | imprecise | The formula is right (mean eps for every m: E exp(-G c) = (1 + c)^-m). Both take independent tail points and a continuous score. KITTI 00 count: m 95 in 15 runs; block bootstrap range of its level 85.1: [55, 106]. Median half width of the level over the main maps: 15 % of the level (count), 13 % (lead); 10-90 % over the maps 8-25 % | formula by hand; runs; block bootstrap |
| Lowest Proposition 3 bound of the lead 2.21e-3 | Section 3 reading | imprecise | 2.25e-3 on the single-scan maps (MulRan DCC01); 2.21e-3 is an accumulated map | own bound |
| In-sample rates are "slightly conservative for the views" | Not run | wrong wording | They are slightly too low: a view in its own fit raises its level. Leave-one-out: lead 60 / 72 / 9 / 72 instead of 54 / 69 / 8 / 69; both 12 / 5 / 0 / 8 instead of 12 / 4 / 0 / 8 | leave-one-out fit |
| Theorem 6 of Barber et al. bounds the single-test rate on the city route by 1.4e-3, "consistent with the measured 1.5-1.9e-3" | Section 5 | wrong use | The theorem needs independent data ("the multiplicative bounds require independent data", p. 42) and is for rank p-values. d from bins is a lower bound of d_mix, so eps / (1 - d) is not an upper bound; the measured 1.9e-3 is above 1.4e-3 | paper text Eq. 35-36, Theorem 6; `tail_compare` |
| Found answers change by -9 % to +2.8 % with the tail start | Summary 2 | imprecise | Single scan: yes. Accumulated Sejong: +3.8 % at 95 % (10,804 against 10,413) | table of section 2 of the document |
| Hard queries: count alone 13, lead alone 30, both 7 of 17,000 | Section 6 | confirmed | same; 4 places by position (deff 2.1) | own rule on the 50 stored hypotheses |
| False share among answers (7.1), gain of the lead (7.2) | Section 7 | confirmed | every cell reproduced (23 sets and directions) | own masks on the parquet rows |
| No map's exact lower bound at 1e-3 above eps (0 of 333) | Summary 3b | confirmed | 0 of 333 (309 line-map pairs, 24 hard-query maps) | own count |
| Proposition 1, Eq. 12, b_(k+1) as the bound with k views above; Fisher combination q (1 - ln q) | Section 3; map_statistics.fisher | confirmed | - | paper text; formula |
| hitz2024discrete | not used for a number in the document | - | The paper gives no bias number for a fixed exponential shape (core_stats.md); the lattice effect here is measured, not cited | - |
| Not recomputed | | cannot decide | r_near / r_far, mean residual life table, per-line tables of section 5 other than the pooled passes, density table 7.3, weights by landmark count, found answers at 80 / 95 % | not headline |

## 3. calibration.md: headline table

Counts: every k of the table "False answers k of n" is reproduced at all seven eps on all lines, and the accumulation
line. Rank form (experiment 3): false answers on the out-of-map rows reproduced (1 / 1, 13 / 9, 42 / 36, 12 / 14,
13 / 17 at 1e-2; 0 / 0, 1 / 0, 9 / 4, 0 / 0, 0 / 0 at 1e-3), found / false on all queries of the six car sets
reproduced at 1e-2, 3e-3, 1e-3 (for example 263 against 2,466 on KITTI global localisation). Hard queries at 1e-2,
1e-3, 1e-4: 43 / 6 / 2 (car), 6 / 1 / 0 (Road Trip) reproduced. Experiment 6, city route: 0.487 / 0.094 / 0.0091 and
0.475 / 0.088 / 0.0058 reproduced. Not recomputed: statistics B, sub-sample thresholds of experiment 5, experiments
7 and 8.

Intervals that must be widened (rate per 1,000; exact = as in the document; by places = see Terms):

| Line | eps | k (places) | exact | by places | deff |
|---|---|---|---|---|---|
| All car control | 0.1 | 39 (21) | [1.66, 3.18] | [1.26, 3.92] | 2.8 |
| All car control | 0.03 | 5 (4) | [0.10, 0.70] | [0.07, 0.80] | 1.4 |
| All car outside the map | 0.1 | 432 (83) | [14.6, 17.6] | [11.1, 22.5] | 13.0 |
| All car outside the map | 0.03 | 69 (35) | [2.00, 3.24] | [1.42, 4.25] | 4.7 |
| All car outside the map | 0.01 | 13 (9) | [0.26, 0.83] | [0.16, 1.12] | 2.5 |
| Road Trip city route | 0.1 | 531 (57) | [48.5, 57.3] | [32.0, 81.2] | 28.0 |
| Road Trip city route | 0.03 | 137 (40) | [11.4, 16.1] | [6.5, 25.0] | 13.9 |
| Road Trip city route | 0.01 | 42 (19) | [3.01, 5.64] | [1.48, 9.24] | 7.4 |
| Road Trip city route | 0.003 | 16 (9) | [0.91, 2.58] | [0.53, 3.67] | 3.1 |
| Road Trip city route | 0.001 | 9 (5; sizes 4, 2, 1, 1, 1) | [0.41, 1.70] | [0.22, 2.42] | 2.6 |
| Joint maps, test | 0.1 | 139 (12) | [7.80, 10.9] | [2.4, 24.3] | 37 |
| Joint maps, test | 0.03 | 35 (11) | [1.63, 3.24] | [0.75, 5.47] | 7.1 |
| Joint maps, test | 0.01 | 12 (9) | [0.41, 1.40] | [0.33, 1.63] | 1.7 |
| Joint maps, test | 0.001 | 0 | [0, 0.25] | [0, 1.23] (3,000 distinct scans, not 15,000) | - |
| Joint maps, development | 0.1 | 185 (10) | [26.6, 35.5] | [2.9, 116] | 108 |
| Joint maps, development | 0.03 | 50 (12) | [6.19, 11.0] | [3.4, 16.9] | 6.9 |
| Joint maps, development | 0.01 | 13 (7) | [1.15, 3.70] | [0.56, 5.69] | 3.5 |
| Joint maps, development | 0.001 | 0 | [0, 0.61] | [0, 1.84] (2,000 distinct scans) | - |
| Hard queries, six car sets | 0.1 | 538 (101 by position) | [41.2, 48.7] | [30.2, 63.7] | 18.5 |
| Hard queries, six car sets | 0.03 | 142 (48) | [10.0, 13.9] | [6.8, 19.1] | 8.9 |
| Hard queries, six car sets | 0.01 | 43 (19) | [2.6, 4.8] | [1.6, 6.9] | 5.0 |
| Hard queries, six car sets | 0.003 | 13 (7) | [0.58, 1.85] | [0.36, 2.50] | 2.5 |
| Hard queries, six car sets | 0.001 | 6 (3) | [0.18, 1.09] | [0.09, 1.58] | 2.3 |
| Hard queries, six car sets | 0.0001 | 2 (1) | [0.02, 0.60] | [0.00, 0.93] | 2.0 |
| Hard queries, Road Trip | 0.1 | 115 (68) | [19.0, 27.5] | [16.4, 31.3] | 2.9 |
| All 17 hard and stored false answers ("17 of 97,188") | 0.001 | 17 (10) | [0.10, 0.28] | [0.07, 0.35] | 2.3 |
| Without the city route ("8 of 87,122") | 0.001 | 8 (5) | [0.04, 0.18] | [0.03, 0.24] | 2.0 |

Places of the hard queries are counted by position over all drives of a set (calibration.md counts them per drive: 4
places at 1e-3 instead of 3). Lines with k = 1 or with distinct places only keep their exact interval. Lines with 0
false answers (control, farm on the freeway map) have no measured design effect; with the 2.4-2.6 measured at 1e-3
where events exist, their upper bounds 0.22 and 0.68 per 1,000 become about 0.5 and 1.7 (indication, not a
measurement). The interval "by drive" of calibration.md is not wider than the exact one on the city route (11
drives pass the same places, so a bootstrap over drives does not see the dependence between drives); the interval by
places is the one to use.

Readings of calibration.md against these intervals:
- "On every line the measured rate is at or below the set rate at every eps": confirmed for the point values. With
  the upper end by places it holds from 0.1 to 1e-2 on every line and on the hard queries, except the joint
  development line at 0.1 (upper end 1.16 eps). At 3e-3 and 1e-3 the upper end on the city route is 1.2 and 2.4 eps,
  on the hard car queries 0.8 and 1.6 eps.
- "The city route sits at about half the set rate at every level": imprecise; at 1e-3 it is 0.89 eps.
- "97,188 out-of-map queries": 97,188 rows; the 21,000 joint rows are 5,000 scans at 3 or 5 map sizes.
- Experiment 5, "the fitted family is not rejected on 94 % (count) and 90 % (lead) of the maps": too favourable. The
  KS test is run with the scale fitted on the same excesses and the p-value of a known scale (reproduced: 33 of 507
  and 53 of 506 rejected). With the 5 % point for an estimated scale (Stephens 1974: (D - 0.2 / m)(sqrt m + 0.26 +
  0.5 / sqrt m) > 1.094) the exponential is rejected on 139 of 507 (27 %) and 129 of 506 (25 %). Runs of the views
  raise this number, so the true share lies between; most count rejections are tails lighter than exponential.

## 4. Errors in the code

1. `scripts/tail_diag/diag.py` `cmd_mult`: the design effect is computed for count-test passes at 1e-2 only
   (`deff2`), by a bootstrap over 3-11 drives, and the document applies its square root to the intervals of the false
   answers at every eps. For the joint lines `block` is the query set (3 blocks), so the value 13.5 says only that
   all 20 passes come from one of three sets.
2. `diag.py` `gpd_profile`, `lomax_spread`, `simes_b` as used: all take the views as independent. The views above u
   come in runs. The intervals of xi, the spread of the realised rate and the Proposition 3 bounds are therefore
   not valid as printed (section 2).
3. `diag.py` `cmd_fviews`, `obj_views`: every file under `map_null/src_f3` is read. Files of 8 more drives were
   written there after the run (03:02-05:20 on 2026-12-25), so the command no longer gives the 11 maps of the
   document.
4. `diag.py` `tail_compare`: d_mix is the minimum over 5 tail bins (or 10 deciles) of p_view / p_query. This is a
   lower bound of d_mix; eps / (1 - d) from it is not the bound of Theorem 6.
5. `scripts/calibration/analyze.py` `cmd_e4`: the mask `~right(d)` of experiment 1 is missing. "All car outside the
   map" at 1e-3, lead alone: 7 includes KITTI 08 frame 1898 (answer 0.63 m from the truth); with the mask 6.
6. `analyze.py` `cmd_e5`: `kstest(ex, 'expon', args=(0, sigma))` with sigma from the same excesses; the p-value is
   that of a known scale (too large).
7. calibration.md, table of experiment 1, places in brackets: 23 (8), 307 (46), 40 (22) are not what `rate_table`
   gives now on the stored rows: 23 (6), 307 (45), 40 (21). The pooled row (83, 35) is the sum of the corrected values.
8. `analyze.lines`: the joint lines count each of 5,000 scans 3 or 5 times in n. Stated in calibration.md section 1;
   not stated where tail_diagnostics.md gives "80,188 out-of-map queries" and "80.2 expected".

No error found in: the lines and their masks (no duplicated row; no in-map row in an out-of-map line: 59 of 26,480
car rows "outside the map" have an answer within 15 m of the truth (10-90 %: 51-72 m from the map), none passes at 1e-2;
rows of `ours_uf` and `ours_ufa` kept apart), `rescore`, the Simes sequence itself, `cmd_views`, `cmd_sens`,
`cmd_extra` (7.1, 7.2), the hard-row scores.

## 5. Lines corrected in the documents (each marked "proof 2026-12-25" in place)

tail_diagnostics.md (and the same text in `scripts/tail_diag/doc_template.md`):
- Status: link to this proof.
- Terms, Intervals: condition of independent values, extremal index, block bootstrap.
- Summary 3a: 4,605 to 4,604 with its conditions; "3 maps" to "no map is certified".
- Summary 5: "contamination bound" to "value, not a bound". Summary 6: rows and distinct scans.
- Plain reading: NCLT is one 20 m stretch seen by the views and by the hard queries.
- Section 1 reading: "30-50 %" replaced by the two shares.
- Section 2 reading: accumulated Sejong +3.8 %.
- Section 3 reading: 4,604; certificates withdrawn; lowest lead bound 2.25e-3.
- Section 5 reading: Theorem 6 sentence.
- Section 6 point 4: factor of the intervals by eps.
- Section 7.5: 6 of 11; permuted expectation 16.6.
- Not run: leave-one-out item replaced by its result.

calibration.md:
- Table of experiment 1: places (6), (45), (21).
- Section 4: note on the missing mask (lead alone 6, not 7).
- Section 5: note on the KS test.
- Answer: note with the intervals by places and the number of distinct scans.

## 6. What the paper can state on the false-answer rate

1. Two-test rule at eps = 1e-3, single scan: 10 false answers in 80,188 out-of-map decisions (64,188 scans, 6
   places): 0.12e-3, 95 % interval by places [0.04, 0.31]e-3. Accumulated query: 0 in 30,403.
2. Hardest real line (city route, same city as the map, development area): 9 of 10,066 in 5 places, 0.89 eps,
   interval [0.22, 2.4] eps. It is not shown to be below eps.
3. Queries with their place taken out: 7 of 17,000 in 4 places, 0.41 eps [0.09, 1.15]; car sets 6 of 12,000 [0.09, 1.58] eps.
4. From eps 0.1 to 1e-2 the rate with its upper end by places is below eps on every line and on the hard queries,
   with one exception (joint development at 0.1: 1.16 eps).
5. Each test alone is not below eps: lead alone 1.2-1.8 eps of the map views (1.3-1.9 leave-one-out) and 1.8 eps on
   hard queries; count alone 1.9 eps on the city route. The pair holds because P(lead passes | count passes) = 0.37
   [0.19, 0.58], not 1.
6. The level is a model level. No theorem of the cited papers covers it: they need independent calibration values
   and a continuous score; the views come in runs (extremal index of the count, median 0.15) on a 1/8 lattice.
   Bates et al. Proposition 3 would need 4,604 independent views (delta 0.1, k = V / 2).
7. The rate is an average over maps. NCLT: 2.0 eps on hard queries (4 of 2,000, 2 places, [0.16, 8.2] eps) and
   2.3 eps on its views, both from one 20 m stretch of road. No map has a shown rate above eps.
8. Tail start 80 / 90 / 95 %: 12 / 10 / 9 false answers on the same rows; hard queries 7 / 7 / 4.
9. Third test F: its level is not a rate (59 views with F >= 3; 23.5 nominal, 16.6 if count and object count were
   independent). It only removes answers. Hard queries with F: not measured.
10. Below 1e-3 nothing is resolved (1 false answer at 1e-4 in 80,188; 2, one place, in 12,000 hard car queries).

## 7. Not checked

- The statements listed as "not recomputed" in sections 2 and 3.
- pickands1975statistical, johnston2025bayesian, sier2027safevpr, scheirer2011meta, moisan2004probabilistic,
  desolneux2000meaningful: formulas not compared here (core_stats.md covers the first two and the a-contrario papers).
- The effective number of out-of-map queries on lines with 0 false answers.
- The block length of the bootstrap (100 keyframes) was not varied.
