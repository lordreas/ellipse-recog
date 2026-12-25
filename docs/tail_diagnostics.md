# Tail diagnostics of the decision rule (2026-12-25)

Question: a literature pass ([ATTENTION.md](../../latex/hough_pr/kb/ATTENTION.md) section 7, outside this repository at
`/home/leonard/latex/hough_pr/kb/`) lists the checks that a reviewer versed in extreme-value statistics and conformal
testing would ask of the decision rule. This document runs them on the stored rows. Measurement only: no value of the
design changed, no new query and no new map-only run (processor only). Where a check shows the rule to be
anti-conservative, the maps and the size of the effect are given.

Status: all checks of the brief run on the stored rows; the checks that need new runs are listed at the end.
Proof: [proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md) (2026-12-25, independent recomputation); corrected lines are marked "proof 2026-12-25".
Code: `scripts/tail_diag/diag.py` (`all`, then `tables`; `doc_template.md` and `make_doc.py` write this file).
Work files (tables per map, json): `data/work/demos/tail_diag/` (not in git).

## Terms

- **Map view, map-only step.** Every map keyframe ("view") runs as a query against its own map; hypotheses within
  30 m of the view are dropped; on the first 5 remaining hypotheses: best count **b** and lead **l** (b minus the best
  count more than 5 m from the pick). These are scores at a wrong place.
- **Tail model (the rule).** Per map and statistic: **u** = 90 % value of the views, **sigma** = mean excess above u,
  **m** = number of views above u (the "tail points"), **V** = number of views. Tail probability
  P(x) = 0.1 (1 + (x - u) / (m sigma))^-m above u (Lomax form: the predictive form of an exponential tail; it is a
  generalised Pareto law with shape 1/m). Below u the rank share. **Level theta**: the value where P = 1e-3.
- **Decision.** S = -log10 P_b(s), G = -log10 P_l(g) for the count s and lead g of a query. Two-test rule: answer iff
  S >= 3 and G >= 3 ("eps = 1e-3"). Since 2026-12-24 a third test F >= 3.7 ([map_null.md](map_null.md) section 17;
  F = Fisher combination of S and the object evidence O). The stored calibration rows hold s and g, not the object
  count: every check below is of the two-test rule; the third test can only remove answers. Section 7.5 checks the
  tail of the object count on the 11 maps that store it.
- **Excess**: x - u for x > u. **Generalised Pareto law (GPD)**: P(excess > y) = (1 + xi y / sigma)^(-1/xi);
  **shape xi** = 0 is the exponential law, xi > 0 a heavier tail (then an exponential-type fit is too optimistic,
  "anti-conservative"), xi < 0 a lighter tail with an end point.
- **GPD / fit at theta**: the tail probability at the level theta under the GPD fitted to the same excesses (maximum
  likelihood), divided by 1e-3. Above 1: the fitted GPD says the rule's level is passed more often than 1e-3.
- **In-sample rate**: share of the map's own views whose b (l, both) passes at eps under the fit of the same views.
- **Out-of-map query**: a query with no map entry near its true place; every answer is false. Lines as in
  [calibration.md](calibration.md) section 1 (car control queries, car queries more than 50 m from the map, Road Trip
  city route more than 200 m, farm drives on the freeway map more than 200 m, joint maps without the own map).
  **Hard query**: a query with its place taken out (hypotheses within 30 m of the truth dropped; calibration.md
  section 2).
- **Found**: answer within 2 m and 5 deg of the truth. **False**: more than 15 m from the truth, or any answer of a
  control or out-of-map query.
- **Maps.** 1,224 maps with stored map-only scores: car test single scan 517 (6 car sets; loop-closure sets have one
  block map per 50 m of drive, nested), car accumulated 516, car development 174 (KITTI 03, 04, 07, 09, 10, 13, 15,
  16, 18 and MulRan Riverside03 block maps), Road Trip 7 (one per route; city route and short road are development
  maps), joint maps 5 (own-map statistics of the joint engine; 4 of them equal an own map). "Main maps": own maps,
  the last block map of each loop-closure drive, Road Trip and joint maps (62). Block maps of one drive share views,
  so counts over all maps are not counts of independent maps.
- **Intervals**: exact = Clopper-Pearson 95 %. Profile interval of xi: likelihood-ratio 95 % (chi^2_1).
  Both take the values as independent. They are not (proof 2026-12-25): the views above u come in runs along the
  drive (extremal index, median over the main maps: count 0.15, lead 0.61). A bootstrap of the views in blocks of
  100 keyframes gives xi intervals 1.6 times wider for the count (median; up to 2.9) and 1.1 times for the lead.
  With it no count interval of a main map lies above 0 (NCLT [-0.18, 0.50], loop 2025-08-06 [-0.69, 0.84]) and the
  lead interval lies above 0 on the freeway map and on 4 accumulated maps (KAIST01-03, NCLT) only. The counts
  "interval above 0" and "interval below 0" in this document are counts with the profile interval.

## Summary

Claim under test: "the set rate eps bounds the measured false-answer rate down to 1e-3".

| Check (paper) | Result | Claim |
|---|---|---|
| 1a Var/mean^2 of the excesses (balkema1974residual) | count: median 0.73 (car test), 0.90 (Road Trip): lighter than exponential on most maps. lead: median 1.04 (car test), 1.24 (Road Trip): about exponential, heavier on Road Trip. Above 1 with its interval: NCLT count 1.93 and lead 1.68, Road Trip loop 2025-08-06 count 2.31, MulRan KAIST leads 1.3-1.8 | supports for the count; weakens for the lead |
| 1b Ratio of successive tail values R(n+1)/R(n) (balkema1974residual Th. 5) | count: the ratio falls or stays in the far tail on 340 of 478 car test maps (geometric or lighter). lead: rises on 280 of 477 car test maps and on 7 of 7 Road Trip maps (slightly heavier than geometric) | supports for the count; weakens slightly for the lead |
| 1c Mean residual life, threshold stability (scarrott2012review) | count: mean excess falls with the threshold (xi < 0) except NCLT, KAIST03, city route, loop 2025-08-06 (rises: xi > 0). lead: flat to rising | as 1a |
| 1d GPD shape xi with profile interval (pasche2026extreme) | count: interval above 0 on 11 of 495 car test maps, 1 of 7 Road Trip (loop 2025-08-06, xi 0.65 [0.49, 0.84]); median xi -0.21. lead: interval above 0 on 76 of 494 car test maps, 169 of 489 accumulated, 3 of 7 Road Trip; median 0.01. GPD/fit at theta above 1 on 230 of 494 car test lead maps (above 2 on 55) | weakens for the lead and for named maps |
| 1e In-sample rate of the views (direct) | pooled over main maps: count alone 0.15-1.32 eps, lead alone 1.18-1.77 eps, both 0.0-0.31 eps. NCLT map: count 3.1 eps, lead 2.9 eps, both 2.3 eps | joint rate supported on pooled maps; **anti-conservative on the NCLT map (factor 2-3)** |
| 2 Tail start 80 / 90 / 95 % (scarrott2012review) | false answers on all out-of-map lines at 1e-3: 12 / 10 / 9 (single scan, 80,188 queries); hard queries 7 / 7 / 4 (17,000); found answers change by -9 % (Road Trip farm at 80 %) to +2.8 % (farm at 95 %) | supports (the false-answer rate hardly depends on the start) |
| 3a Rank p-value, Prop. 3 uniform bound (bates2023testing) | a distribution-free bound at confidence 0.9 can certify 1e-3 only with V >= 4,604 independent views and none above theta (k = V / 2; 2,302 with k = V). The bound is below 1e-3 for the count on 2 maps (Sejong 0.51e-3, Road Trip loop 2025-07-18 0.78e-3; farm 1.10e-3 is just above) and for the lead on none; the views are not independent, so no map is certified (proof 2026-12-25) | weakens: no distribution-free guarantee at 1e-3 on any map |
| 3b Spread of the realised rate per map (bates2023testing Prop. 1, johnston2025bayesian) | with exact exponential excesses the realised rate of the Lomax level has mean eps for every m; 5-95 % range 0.4-2.0 eps at m = 95, 0.5-1.6 eps at m = 200, 0.8-1.2 eps at m = 1,900; P(realised > 2 eps) 5 % at m = 95, 10-13 % at m = 20-30. Measured per map: no map's exact lower bound at 1e-3 lies above eps (0 of 333) | supports as an average over maps; per map not controlled |
| 4 Smallest m, tail size against map size (scheirer2011meta) | m = 0.1 V by construction (Spearman 1.00). Smallest m: 2 (car test block map, V 21), 3 (development), 10 (accumulated, minimum 100 views), 79 (Road Trip). 21 car test and 22 development block maps have m < 10 | neutral: the tail grows with the map; small maps rely on the predictive form |
| 5 Views against out-of-map queries (sier2027safevpr Eq. 1, barber2023conformal Th. 6) | same-city queries (city route) match the views above u (share 0.094 against 0.10; excess tests p 0.25-0.86); single tests pass 1.9 eps (count) and 1.5 eps (lead) at 1e-3; lead at the views' 99.9 % value 1.43 [0.85, 2.26] times the views. Other kinds of query lie below the views (control, farm, joint distractors: count 0-7 %, lead 1-13 % above u; mostly 0-0.4 times the views at the 99 % value). Contamination value eps / (1 - d) = 1.4e-3 on the city route (not a bound, see section 5) | weakens slightly for single tests on same-city queries; supports for queries of another kind |
| 6 Effective multiplicity (moisan2004probabilistic, desolneux2000meaningful) | 80,188 out-of-map rows (64,188 distinct scans: the joint lines run 5,000 scans against 3 or 5 map sizes; proof 2026-12-25), 80.2 expected at eps, 10 measured: count alone 27 (0.34 eps), lead alone 24, both 10; P(lead passes given count passes) 0.37. Most lines are queries of another kind (rate 0 to 0.4 eps); the same-city line is at 1.9 eps per single test and 0.89 eps joint | explains the low count; the per-test rate is not below eps on the hard line |
| 7 Other items | FDR at most 0.4e-3 per set (short road opposite direction 1.6e-3, 1 of 630); lead removes 19 of 29 count-only false answers (single scan, car sets and city route); density weights move the level by up to 2.9 counts (loop 2025-08-06: +8.6); weights by landmark count change nothing (9 to 10); object count tail lighter than exponential but S and O correlate on car maps (Spearman up to 0.68), so the Fisher level of F is optimistic (views with F >= 3: 59 against 23.5 expected) | mixed (see 7) |

Plain reading: **the count test is conservative on most maps and the lead test is mildly anti-conservative on many
(in-sample 1.2-1.8 eps pooled, up to 3-4 eps on single maps); the joint rule stays below eps when pooled (0.0-0.31
eps in-sample, 0.41 eps on hard queries, 0.12 eps on out-of-map queries), because the two tests are strongly
dependent but not identical. One map is anti-conservative for the joint rule as well: NCLT (in-sample both tests
2.3 eps, hard queries 2.0 eps [0.55, 5.1]); MulRan KAIST03 (in-sample 1.3 eps, hard 4.4 eps [0.5, 15.9]) and Road
Trip loop 2025-08-06 (count alone 7.4 eps in-sample, 5 eps on hard queries; joint 0.6 and 1.0 eps) are borderline.
The guarantee is an average over maps, not per map, and it is not distribution-free.**

Proof 2026-12-25 ([proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md)): the two NCLT numbers are one place. 7 of the 8 views are
keyframes 3087-3096, a 20 m stretch of one road, and 3 of the 4 hard false answers have their truth within 1 m of
the same stretch. Counted by places the hard-query interval is [0.16, 8.2] eps: NCLT above eps is a point value,
not a shown fact. The 26 count passes of loop 2025-08-06 are one run of keyframes (982-1010).

## 1. Shape of the tail

**What the papers ask.** balkema1974residual: excesses over a high level have an exponential limit iff
Var/mean^2 of the excesses tends to 1 (Corollary, p. 804); integer scores have a geometric limit iff R(n+1)/R(n)
tends to a constant (Theorem 5, p. 800; R = survival). scarrott2012review: mean residual life (mean excess against the
threshold; slope xi / (1 - xi), flat for xi = 0) and threshold stability (xi and the modified scale sigma - xi u
constant above a valid threshold), pp. 38-40. pasche2026extreme: fit the GPD with a free shape and take a profile
likelihood interval; a clearly positive xi makes an exponential form anti-conservative (pp. 5-6).

**What was computed** (`diag.py shape`). Per map and statistic, excesses above u (as the rule uses them): Var/mean^2
with a bootstrap 95 % interval (400 draws); R(n) = number of excesses above n counts; r_near = (R(n2) / R(0))^(1/n2)
up to the step n2 where half the tail points remain; r_far = the same rate from n2 to the step where 10 % (at least 5)
remain; r_fit = exp(-1 / sigma), the rate of the fitted exponential. GPD by maximum likelihood (shape grid -0.95 to
2, step 0.025, refined); profile interval of xi. GPD / fit at theta. Views at or above theta (expected V x 1e-3).
Counts and leads are multiples of 1/8 (the moved-copy correction); the lattice shifts Var/mean^2 by less than 2 %.
xi at the grid end -0.95 means "an end point close to the largest view"; an interval end of -inf means the same.

Over all maps that answer with m >= 10 (10 / 50 / 90 % over the maps; block maps of one drive overlap):

| Group | statistic | maps | Var/mean^2 | maps with CI of Var/mean^2 above 1 | r_near | r_far | maps r_far > r_near | xi (MLE) | maps xi CI above 0 | maps xi CI below 0 | GPD/fit at theta | maps ratio > 1 | maps ratio > 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| car test | count | 495 | 0.52 / 0.73 / 1.13 | 2 | 0.68 / 0.78 / 0.87 | 0.63 / 0.76 / 0.84 | 138 of 478 | -0.50 / -0.21 / 0.07 | 11 | 211 | 0.00 / 0.02 / 1.34 | 74 | 3 |
| car test | lead | 494 | 0.75 / 1.04 / 1.62 | 67 | 0.56 / 0.68 / 0.78 | 0.62 / 0.70 / 0.78 | 280 of 477 | -0.19 / 0.01 / 0.20 | 76 | 24 | 0.03 / 0.89 / 2.07 | 230 | 55 |
| car accumulated | count | 489 | 0.43 / 0.73 / 1.14 | 13 | 0.86 / 0.91 / 0.94 | 0.81 / 0.88 / 0.94 | 107 of 482 | -0.86 / -0.26 / 0.09 | 9 | 230 | 0.00 / 0.00 / 1.40 | 68 | 17 |
| car accumulated | lead | 489 | 0.73 / 0.98 / 2.19 | 133 | 0.76 / 0.82 / 0.89 | 0.73 / 0.84 / 0.91 | 296 of 481 | -0.27 / -0.02 / 0.46 | 169 | 9 | 0.00 / 0.74 / 3.36 | 221 | 163 |
| joint (own-map statistics) | count | 5 | 0.52 / 0.77 / 1.93 | 2 | 0.64 / 0.77 / 0.89 | 0.69 / 0.73 / 0.83 | 2 of 5 | -0.35 / -0.15 / 0.23 | 2 | 2 | 0.00 / 0.13 / 2.24 | 2 | 2 |
| joint (own-map statistics) | lead | 5 | 0.88 / 0.96 / 1.68 | 2 | 0.60 / 0.76 / 0.78 | 0.64 / 0.64 / 0.77 | 3 of 5 | -0.06 / -0.03 / 0.19 | 2 | 0 | 0.55 / 0.70 / 2.07 | 2 | 2 |
| Road Trip | count | 7 | 0.62 / 0.90 / 1.56 | 1 | 0.76 / 0.85 / 0.93 | 0.72 / 0.88 / 0.93 | 4 of 7 | -0.31 / -0.07 / 0.28 | 1 | 2 | 0.00 / 0.58 / 2.41 | 3 | 1 |
| Road Trip | lead | 7 | 1.10 / 1.24 / 1.34 | 1 | 0.71 / 0.77 / 0.87 | 0.77 / 0.83 / 0.88 | 7 of 7 | 0.04 / 0.10 / 0.18 | 3 | 0 | 1.24 / 1.56 / 2.04 | 7 | 1 |
| car development | count | 152 | 0.52 / 0.68 / 0.91 | 0 | 0.75 / 0.84 / 0.89 | 0.66 / 0.79 / 0.85 | 13 of 140 | -0.53 / -0.25 / -0.07 | 0 | 60 | 0.00 / 0.00 / 0.50 | 3 | 1 |
| car development | lead | 152 | 0.52 / 1.06 / 1.47 | 5 | 0.71 / 0.78 / 0.86 | 0.62 / 0.79 / 0.86 | 69 of 143 | -0.79 / 0.02 / 0.19 | 16 | 22 | 0.00 / 0.93 / 1.94 | 72 | 13 |
| object count (third test) | object | 11 | 0.61 / 0.83 / 1.01 | 0 | 0.26 / 0.55 / 0.65 | 0.18 / 0.52 / 0.62 | 2 of 11 | -0.31 / -0.20 / 0.00 | 0 | 5 | 0.00 / 0.03 / 0.96 | 1 | 0 |

Main maps (single scan, Road Trip, development; accumulated main maps in `tables.md`; the joint maps equal own maps
except KITTI 13, which is listed):

| Map | V | m | Var/mean^2 count / lead | r_fit / r_near / r_far, count | lead | xi count [95 %] | xi lead [95 %] | GPD / fit at theta, count / lead | views >= theta count / lead (expected) |
|---|---|---|---|---|---|---|---|---|---|
| KITTI global loc. 00 (car test) | 944 | 95 | 0.47 / 0.96 | 0.90 / 0.92 / 0.85 | 0.75 / 0.76 / 0.74 | -0.36 [-0.48, -0.21] | -0.03 [-0.23, 0.25] | 0.00 / 0.70 | 0 / 0 (0.9) |
| KITTI global loc. 02 (car test) | 1,482 | 148 | 0.86 / 0.84 | 0.83 / 0.83 / 0.83 | 0.74 / 0.73 / 0.69 | -0.09 [-0.21, 0.09] | -0.10 [-0.22, 0.08] | 0.46 / 0.40 | 2 / 1 (1.5) |
| KITTI global loc. 05 (car test) | 299 | 28 | 0.50 / 1.06 | 0.77 / 0.79 / 0.77 | 0.73 / 0.65 / 0.84 | -0.95 [-inf, -0.37] | 0.03 [-0.48, 0.76] | 0.00 / 0.83 | 0 / 0 (0.3) |
| KITTI global loc. 06 (car test) | 262 | 27 | 1.41 / 1.66 | 0.79 / 0.76 / 0.67 | 0.74 / 0.69 / 0.76 | 0.12 [-0.16, 0.69] | 0.30 [-0.09, 1.18] | 1.30 / 2.31 | 1 / 1 (0.3) |
| KITTI global loc. 08 (car test) | 357 | 34 | 0.67 / 0.82 | 0.85 / 0.87 / 0.86 | 0.75 / 0.78 / 0.74 | -0.40 [-0.72, 0.07] | -0.19 [-0.50, 0.32] | 0.00 / 0.04 | 0 / 0 (0.4) |
| KITTI loop closure 00 (car test) | 1,493 | 148 | 0.58 / 0.78 | 0.87 / 0.88 / 0.84 | 0.76 / 0.77 / 0.73 | -0.35 [-0.48, -0.20] | -0.15 [-0.27, 0.02] | 0.00 / 0.19 | 0 / 0 (1.5) |
| KITTI loop closure 02 (car test) | 1,973 | 197 | 0.75 / 1.01 | 0.87 / 0.88 / 0.85 | 0.75 / 0.75 / 0.74 | -0.19 [-0.31, -0.04] | 0.00 [-0.09, 0.14] | 0.07 / 0.96 | 0 / 2 (2.0) |
| KITTI loop closure 05 (car test) | 865 | 85 | 0.63 / 0.84 | 0.85 / 0.85 / 0.83 | 0.81 / 0.83 / 0.75 | -0.27 [-0.44, -0.05] | -0.10 [-0.25, 0.15] | 0.00 / 0.37 | 0 / 1 (0.9) |
| KITTI loop closure 06 (car test) | 446 | 45 | 0.53 / 0.78 | 0.85 / 0.87 / 0.79 | 0.79 / 0.80 / 0.70 | -0.46 [-0.72, -0.15] | -0.10 [-0.29, 0.21] | 0.00 / 0.28 | 0 / 0 (0.4) |
| KITTI loop closure 08 (car test) | 1,297 | 128 | 0.65 / 0.80 | 0.84 / 0.86 / 0.81 | 0.77 / 0.77 / 0.76 | -0.27 [-0.42, -0.09] | -0.14 [-0.27, 0.06] | 0.00 / 0.24 | 0 / 0 (1.3) |
| MulRan across sessions (car test) | 2,044 | 203 | 0.60 / 0.93 | 0.83 / 0.84 / 0.79 | 0.78 / 0.77 / 0.79 | -0.34 [-0.45, -0.20] | -0.05 [-0.18, 0.12] | 0.00 / 0.66 | 0 / 0 (2.0) |
| MulRan loop closure DCC03 (car test) | 1,956 | 195 | 0.63 / 0.99 | 0.82 / 0.84 / 0.77 | 0.73 / 0.72 / 0.70 | -0.22 [-0.31, -0.10] | -0.01 [-0.12, 0.16] | 0.02 / 0.91 | 0 / 2 (2.0) |
| MulRan loop closure KAIST01 (car test) | 2,301 | 223 | 0.84 / 1.58 | 0.81 / 0.81 / 0.81 | 0.72 / 0.67 / 0.73 | -0.12 [-0.25, 0.04] | 0.19 [0.06, 0.35] | 0.30 / 2.06 | 0 / 8 (2.3) |
| MulRan loop closure KAIST02 (car test) | 2,268 | 227 | 0.77 / 1.32 | 0.77 / 0.79 / 0.75 | 0.64 / 0.59 / 0.68 | -0.20 [-0.32, -0.05] | 0.14 [0.00, 0.31] | 0.06 / 1.76 | 0 / 5 (2.3) |
| MulRan loop closure KAIST03 (car test) | 2,342 | 234 | 1.30 / 1.81 | 0.78 / 0.76 / 0.79 | 0.72 / 0.64 / 0.76 | 0.13 [-0.00, 0.30] | 0.25 [0.11, 0.43] | 1.73 / 2.36 | 3 / 6 (2.3) |
| MulRan across sessions (car test) | 2,338 | 233 | 0.75 / 0.91 | 0.79 / 0.80 / 0.76 | 0.81 / 0.81 / 0.81 | -0.19 [-0.30, -0.05] | -0.06 [-0.18, 0.10] | 0.08 / 0.61 | 0 / 1 (2.3) |
| MulRan loop closure Riverside02 (car test) | 2,307 | 227 | 0.73 / 1.24 | 0.81 / 0.83 / 0.76 | 0.79 / 0.77 / 0.80 | -0.16 [-0.26, -0.04] | 0.14 [-0.01, 0.32] | 0.15 / 1.79 | 0 / 4 (2.3) |
| MulRan Sejong (car test) | 8,997 | 885 | 0.85 / 1.15 | 0.85 / 0.84 / 0.85 | 0.73 / 0.70 / 0.74 | -0.12 [-0.18, -0.04] | 0.07 [0.00, 0.15] | 0.35 / 1.40 | 0 / 13 (9.0) |
| NCLT control map (KITTI 00) (car test) | 1,542 | 153 | 0.63 / 0.76 | 0.88 / 0.88 / 0.84 | 0.78 / 0.79 / 0.74 | -0.30 [-0.41, -0.15] | -0.15 [-0.26, 0.02] | 0.00 / 0.20 | 0 / 0 (1.5) |
| NCLT (car test) | 3,549 | 351 | 1.93 / 1.68 | 0.70 / 0.64 / 0.69 | 0.66 / 0.60 / 0.64 | 0.23 [0.13, 0.36] | 0.19 [0.09, 0.32] | 2.24 / 2.07 | 11 / 10 (3.5) |
| joint own-map k13 (joint (own-map statistics)) | 509 | 51 | 0.77 / 0.85 | 0.77 / 0.77 / 0.73 | 0.77 / 0.78 / 0.64 | -0.15 [-0.39, 0.17] | -0.06 [-0.22, 0.24] | 0.13 / 0.47 | 0 / 1 (0.5) |
| RT freeway (farm control) (Road Trip) | 19,390 | 1911 | 1.02 / 1.25 | 0.92 / 0.92 / 0.92 | 0.88 / 0.86 / 0.88 | 0.01 [-0.03, 0.06] | 0.12 [0.07, 0.17] | 1.06 / 1.70 | 20 / 39 (19.4) |
| RT farm (Road Trip) | 4,178 | 412 | 0.65 / 1.05 | 0.90 / 0.92 / 0.88 | 0.87 / 0.87 / 0.88 | -0.26 [-0.32, -0.17] | 0.02 [-0.07, 0.14] | 0.00 / 1.12 | 0 / 6 (4.2) |
| RT city route (dev) (Road Trip) | 3,196 | 314 | 1.07 / 1.24 | 0.79 / 0.78 / 0.78 | 0.73 / 0.68 / 0.76 | 0.03 [-0.07, 0.16] | 0.10 [-0.01, 0.23] | 1.16 / 1.56 | 7 / 3 (3.2) |
| RT l0718 (Road Trip) | 5,927 | 589 | 0.58 / 1.13 | 0.94 / 0.94 / 0.92 | 0.88 / 0.87 / 0.88 | -0.39 [-0.44, -0.33] | 0.06 [-0.02, 0.15] | 0.00 / 1.32 | 0 / 10 (5.9) |
| RT l0806 (Road Trip) | 3,523 | 353 | 2.31 / 1.26 | 0.90 / 0.83 / 0.96 | 0.75 / 0.73 / 0.78 | 0.65 [0.49, 0.84] | 0.10 [0.00, 0.23] | 4.30 / 1.59 | 26 / 4 (3.5) |
| RT l1204 (Road Trip) | 4,042 | 402 | 0.90 / 1.17 | 0.85 / 0.85 / 0.86 | 0.77 / 0.74 / 0.80 | -0.07 [-0.16, 0.04] | 0.09 [-0.01, 0.22] | 0.58 / 1.52 | 1 / 5 (4.0) |
| RT short road (dev) (Road Trip) | 800 | 80 | 0.74 / 1.46 | 0.72 / 0.74 / 0.62 | 0.80 / 0.77 / 0.83 | -0.16 [-0.32, 0.07] | 0.28 [0.00, 0.69] | 0.12 / 2.54 | 0 / 2 (0.8) |
| KITTI lc dev 03 (car development) | 215 | 22 | 0.64 / 2.20 | 0.74 / 0.75 / 0.76 | 0.74 / 0.69 / 0.55 | -0.58 [-inf, 0.07] | 0.31 [-0.05, 1.09] | 0.00 / 2.07 | 0 / 1 (0.2) |
| KITTI lc dev 07 (car development) | 280 | 28 | 0.50 / 0.89 | 0.82 / 0.87 / 0.73 | 0.67 / 0.68 / 0.62 | -0.70 [-inf, -0.26] | -0.10 [-0.45, 0.45] | 0.00 / 0.22 | 0 / 0 (0.3) |
| KITTI lc dev 09 (car development) | 602 | 61 | 0.67 / 0.61 | 0.85 / 0.87 / 0.84 | 0.75 / 0.78 / 0.67 | -0.33 [-0.53, -0.04] | -0.59 [-0.83, -0.30] | 0.00 / 0.00 | 0 / 0 (0.6) |
| KITTI lc dev 10 (car development) | 361 | 34 | 0.75 / 0.71 | 0.76 / 0.75 / 0.77 | 0.71 / 0.72 / 0.62 | -0.24 [-0.56, 0.23] | -0.17 [-0.39, 0.21] | 0.00 / 0.06 | 0 / 0 (0.4) |
| KITTI lc dev 13 (car development) | 1,119 | 112 | 0.59 / 1.13 | 0.82 / 0.84 / 0.79 | 0.81 / 0.78 / 0.86 | -0.25 [-0.36, -0.08] | 0.10 [-0.13, 0.41] | 0.00 / 1.51 | 0 / 1 (1.1) |
| KITTI lc dev 15 (car development) | 517 | 52 | 0.79 / 0.92 | 0.78 / 0.79 / 0.76 | 0.77 / 0.76 / 0.78 | -0.14 [-0.35, 0.18] | -0.09 [-0.37, 0.35] | 0.18 / 0.38 | 0 / 0 (0.5) |
| KITTI lc dev 16 (car development) | 612 | 61 | 0.81 / 1.06 | 0.77 / 0.77 / 0.73 | 0.76 / 0.75 / 0.79 | -0.09 [-0.25, 0.18] | 0.03 [-0.21, 0.37] | 0.39 / 1.00 | 1 / 0 (0.6) |
| KITTI lc dev 18 (car development) | 529 | 52 | 0.68 / 0.83 | 0.77 / 0.78 / 0.69 | 0.73 / 0.75 / 0.74 | -0.21 [-0.38, 0.09] | -0.13 [-0.38, 0.22] | 0.02 / 0.20 | 0 / 0 (0.5) |
| MulRan lc dev Riverside03 (car development) | 2,470 | 246 | 0.82 / 1.43 | 0.88 / 0.89 / 0.88 | 0.86 / 0.85 / 0.86 | -0.14 [-0.26, 0.00] | 0.14 [0.03, 0.30] | 0.23 / 1.80 | 0 / 6 (2.5) |

Mean excess above the q value of the views (mean residual life) and threshold stability, main maps:

| Map | stat. | mean excess above the 80 / 90 / 95 / 97.5 / 99 % value | xi with start 80 / 90 / 95 % | level at 1e-3 with start 80 / 90 / 95 % |
|---|---|---|---|---|
| KITTI global loc. 00 | count | 14.9 / 9.3 / 5.7 / 5.8 / 3.7 | -0.45 / -0.36 / -0.19 | 107.1 / 85.1 / 73.1 |
| KITTI global loc. 00 | lead | 3.5 / 3.4 / 3.6 / 3.5 / 3.8 | -0.04 / -0.03 / -0.15 | 24.8 / 24.7 / 25.2 |
| KITTI global loc. 02 | count | 5.3 / 5.5 / 5.4 / 4.9 / 4.5 | -0.02 / -0.09 / -0.11 | 52.7 / 53.7 / 53.4 |
| KITTI global loc. 02 | lead | 3.2 / 3.3 / 3.3 / 2.8 / 2.6 | -0.04 / -0.10 / -0.16 | 22.4 / 22.9 / 23.2 |
| KITTI global loc. 05 | count | 3.8 / 3.9 / 3.0 / 1.8 / 0.8 | -0.30 / -0.95 / -0.95 | 45.5 / 46.7 / 43.8 |
| KITTI global loc. 05 | lead | 3.7 / 3.2 / 4.0 / 3.4 / 1.4 | -0.16 / 0.03 / -0.69 | 28.4 / 26.6 / 29.9 |
| KITTI global loc. 06 | count | 5.6 / 4.2 / 3.6 / 5.0 / 8.6 | -0.05 / 0.12 / 0.56 | 74.8 / 70.1 / 68.4 |
| KITTI global loc. 06 | lead | 4.4 / 3.3 / 3.3 / 5.1 / 4.7 | -0.08 / 0.30 / 0.79 | 33.0 / 28.5 / 29.2 |
| KITTI global loc. 08 | count | 8.7 / 6.2 / 5.9 / 5.2 / 1.3 | -0.43 / -0.40 / -0.63 | 70.2 / 60.5 / 59.9 |
| KITTI global loc. 08 | lead | 3.9 / 3.5 / 3.3 / 3.0 / 2.6 | -0.19 / -0.19 / -0.34 | 28.0 / 26.6 / 26.4 |
| KITTI loop closure 00 | count | 11.3 / 7.5 / 6.2 / 4.2 / 3.7 | -0.44 / -0.35 / -0.39 | 91.9 / 76.4 / 71.9 |
| KITTI loop closure 00 | lead | 4.0 / 3.6 / 3.2 / 3.4 / 2.5 | -0.16 / -0.15 / -0.14 | 28.1 / 26.5 / 25.3 |
| KITTI loop closure 02 | count | 7.0 / 7.2 / 6.2 / 5.4 / 5.2 | -0.08 / -0.19 / -0.19 | 64.4 / 65.1 / 62.1 |
| KITTI loop closure 02 | lead | 3.3 / 3.5 / 3.4 / 3.6 / 4.6 | 0.02 / 0.00 / 0.08 | 23.9 / 24.6 / 24.0 |
| KITTI loop closure 05 | count | 6.8 / 6.0 / 4.8 / 4.4 / 3.2 | -0.24 / -0.27 / -0.17 | 61.5 / 58.4 / 54.1 |
| KITTI loop closure 05 | lead | 4.2 / 4.8 / 4.8 / 3.9 / 5.1 | 0.04 / -0.10 / -0.15 | 29.7 / 32.3 / 32.3 |
| KITTI loop closure 06 | count | 8.1 / 6.1 / 3.9 / 3.3 / 2.5 | -0.45 / -0.46 / -0.32 | 99.1 / 91.0 / 83.6 |
| KITTI loop closure 06 | lead | 4.7 / 4.3 / 3.6 / 3.8 / 4.1 | -0.13 / -0.10 / 0.08 | 34.6 / 32.9 / 30.7 |
| KITTI loop closure 08 | count | 5.9 / 5.7 / 4.9 / 4.3 / 3.7 | -0.17 / -0.27 / -0.30 | 52.3 / 51.5 / 48.9 |
| KITTI loop closure 08 | lead | 3.7 / 3.9 / 3.7 / 3.4 / 3.2 | -0.03 / -0.14 / -0.18 | 26.1 / 26.8 / 26.3 |
| MulRan across sessions | count | 6.4 / 5.3 / 4.0 / 3.8 / 2.6 | -0.33 / -0.34 / -0.29 | 57.3 / 52.5 / 48.4 |
| MulRan across sessions | lead | 4.1 / 4.1 / 4.4 / 4.1 / 3.4 | -0.01 / -0.05 / -0.18 | 27.7 / 28.1 / 28.9 |
| MulRan loop closure DCC03 | count | 6.0 / 5.0 / 3.8 / 3.6 / 2.9 | -0.25 / -0.22 / -0.12 | 47.3 / 43.1 / 39.2 |
| MulRan loop closure DCC03 | lead | 3.2 / 3.2 / 3.2 / 3.0 / 3.0 | 0.00 / -0.01 / 0.00 | 21.4 / 21.7 / 21.6 |
| MulRan loop closure KAIST01 | count | 4.5 / 4.7 / 4.6 / 4.7 / 3.4 | -0.03 / -0.12 / -0.24 | 35.7 / 36.6 / 36.3 |
| MulRan loop closure KAIST01 | lead | 2.7 / 3.0 / 3.5 / 4.5 / 5.5 | 0.16 / 0.19 / 0.31 | 17.9 / 19.1 / 20.8 |
| MulRan loop closure KAIST02 | count | 3.8 / 3.8 / 3.4 / 3.0 / 2.3 | -0.08 / -0.20 / -0.28 | 31.6 / 31.7 / 30.7 |
| MulRan loop closure KAIST02 | lead | 2.1 / 2.3 / 2.6 / 3.0 / 3.3 | 0.09 / 0.14 / 0.10 | 15.0 / 15.6 / 16.5 |
| MulRan loop closure KAIST03 | count | 4.1 / 4.1 / 4.5 / 5.1 / 5.3 | 0.05 / 0.13 / 0.10 | 33.6 / 33.6 / 35.2 |
| MulRan loop closure KAIST03 | lead | 2.7 / 3.0 / 3.6 / 4.2 / 4.8 | 0.18 / 0.25 / 0.22 | 17.8 / 19.0 / 21.2 |
| MulRan across sessions | count | 5.3 / 4.2 / 3.9 / 3.5 / 2.7 | -0.25 / -0.19 / -0.25 | 52.8 / 48.7 / 47.6 |
| MulRan across sessions | lead | 4.5 / 4.7 / 4.9 / 4.6 / 3.7 | 0.00 / -0.06 / -0.16 | 29.7 / 30.6 / 31.0 |
| MulRan loop closure Riverside02 | count | 5.9 / 4.6 / 4.1 / 3.6 / 3.5 | -0.23 / -0.16 / -0.15 | 56.4 / 51.3 / 49.7 |
| MulRan loop closure Riverside02 | lead | 4.2 / 4.2 / 4.9 / 5.2 / 4.9 | 0.07 / 0.14 / -0.01 | 27.9 / 28.0 / 30.3 |
| MulRan Sejong | count | 6.7 / 5.9 / 5.9 / 5.8 / 4.0 | -0.15 / -0.12 / -0.23 | 54.4 / 51.2 / 51.0 |
| MulRan Sejong | lead | 2.9 / 3.2 / 3.4 / 3.6 / 3.8 | 0.08 / 0.07 / 0.03 | 19.5 / 20.5 / 21.4 |
| NCLT control map (KITTI 00) | count | 10.5 / 7.8 / 6.8 / 4.1 / 3.8 | -0.34 / -0.30 / -0.35 | 91.9 / 81.2 / 77.9 |
| NCLT control map (KITTI 00) | lead | 3.9 / 4.0 / 3.5 / 3.2 / 2.6 | -0.08 / -0.15 / -0.09 | 27.7 / 28.1 / 26.2 |
| NCLT | count | 2.6 / 2.8 / 3.3 / 4.1 / 6.1 | 0.13 / 0.23 / 0.34 | 26.4 / 27.0 / 28.7 |
| NCLT | lead | 2.2 / 2.4 / 2.7 / 3.0 / 4.7 | 0.12 / 0.19 / 0.23 | 15.4 / 16.1 / 17.2 |
| RT freeway (farm control) | count | 12.7 / 12.3 / 12.5 / 12.4 / 13.6 | -0.02 / 0.01 / 0.01 | 98.8 / 97.3 / 97.8 |
| RT freeway (farm control) | lead | 6.9 / 7.6 / 8.4 / 8.7 / 10.2 | 0.13 / 0.12 / 0.08 | 45.0 / 47.9 / 50.5 |
| RT farm | count | 13.8 / 9.8 / 8.2 / 7.3 / 5.8 | -0.33 / -0.26 / -0.24 | 115.9 / 99.6 / 94.1 |
| RT farm | lead | 6.8 / 7.3 / 7.5 / 8.6 / 7.6 | 0.08 / 0.02 / 0.06 | 45.1 / 47.3 / 47.7 |
| RT city route (dev) | count | 3.9 / 4.2 / 4.3 / 4.5 / 4.5 | 0.06 / 0.03 / 0.03 | 34.1 / 35.3 / 35.7 |
| RT city route (dev) | lead | 3.1 / 3.1 / 3.4 / 3.9 / 3.1 | 0.03 / 0.10 / 0.14 | 21.8 / 21.6 / 22.5 |
| RT l0718 | count | 14.7 / 14.9 / 12.0 / 8.3 / 4.5 | -0.20 / -0.39 / -0.42 | 105.4 / 106.3 / 96.8 |
| RT l0718 | lead | 6.9 / 7.6 / 7.9 / 8.2 / 8.6 | 0.09 / 0.06 / 0.08 | 45.4 / 48.2 / 49.4 |
| RT l0806 | count | 7.3 / 9.9 / 14.6 / 21.3 / 10.6 | 0.52 / 0.65 / 0.62 | 51.1 / 61.7 / 77.1 |
| RT l0806 | lead | 3.2 / 3.5 / 4.0 / 4.3 / 4.2 | 0.12 / 0.10 / 0.06 | 21.5 / 23.0 / 24.4 |
| RT l1204 | count | 6.0 / 6.1 / 6.1 / 5.9 / 4.8 | -0.02 / -0.07 / -0.13 | 56.9 / 57.2 / 57.1 |
| RT l1204 | lead | 3.5 / 3.8 / 4.4 / 4.5 / 4.0 | 0.10 / 0.09 / -0.03 | 23.3 / 24.5 / 26.5 |
| RT short road (dev) | count | 4.0 / 3.0 / 2.9 / 2.3 / 3.0 | -0.26 / -0.16 / -0.21 | 65.0 / 61.1 / 60.8 |
| RT short road (dev) | lead | 3.9 / 4.5 / 6.2 / 6.6 / 7.0 | 0.18 / 0.28 / -0.10 | 26.2 / 28.5 / 34.3 |

**In-sample rate of the views.** Views whose own b (l, both) passes at 1e-3 under the fit of all views of the map
(`diag.py views`; duplicates removed):

| Map | V | expected V eps | count alone | lead alone | both | count / lead / both at 1e-2 (expected V / 100) | Spearman(b, l) |
|---|---|---|---|---|---|---|---|
| KITTI global loc. 00 (car test) | 944 | 0.9 | 0 | 0 | 0 | 4 / 9 / 2 (9) | 0.45 |
| KITTI global loc. 02 (car test) | 1,482 | 1.5 | 2 | 1 | 0 | 15 / 13 / 0 (15) | 0.46 |
| KITTI global loc. 05 (car test) | 299 | 0.3 | 0 | 0 | 0 | 0 / 4 / 0 (3) | 0.56 |
| KITTI global loc. 06 (car test) | 262 | 0.3 | 1 | 1 | 1 | 2 / 3 / 1 (3) | 0.37 |
| KITTI global loc. 08 (car test) | 357 | 0.4 | 0 | 0 | 0 | 1 / 3 / 0 (4) | 0.60 |
| KITTI loop closure 00 (car test) | 1,493 | 1.5 | 0 | 0 | 0 | 10 / 14 / 2 (15) | 0.45 |
| KITTI loop closure 02 (car test) | 1,973 | 2.0 | 0 | 2 | 0 | 14 / 17 / 5 (20) | 0.47 |
| KITTI loop closure 05 (car test) | 865 | 0.9 | 0 | 1 | 0 | 7 / 7 / 1 (9) | 0.53 |
| KITTI loop closure 06 (car test) | 446 | 0.4 | 0 | 0 | 0 | 3 / 2 / 0 (4) | 0.22 |
| KITTI loop closure 08 (car test) | 1,297 | 1.3 | 0 | 0 | 0 | 11 / 11 / 3 (13) | 0.57 |
| MulRan across sessions (car test) | 2,044 | 2.0 | 0 | 0 | 0 | 16 / 23 / 2 (20) | 0.61 |
| MulRan loop closure DCC03 (car test) | 1,956 | 2.0 | 0 | 2 | 0 | 13 / 18 / 4 (20) | 0.59 |
| MulRan loop closure KAIST01 (car test) | 2,301 | 2.3 | 0 | 8 | 0 | 24 / 23 / 13 (23) | 0.56 |
| MulRan loop closure KAIST02 (car test) | 2,268 | 2.3 | 0 | 5 | 0 | 22 / 23 / 12 (23) | 0.54 |
| MulRan loop closure KAIST03 (car test) | 2,342 | 2.3 | 3 | 6 | 3 | 25 / 25 / 15 (23) | 0.52 |
| MulRan across sessions (car test) | 2,338 | 2.3 | 0 | 1 | 0 | 19 / 27 / 5 (23) | 0.42 |
| MulRan loop closure Riverside02 (car test) | 2,307 | 2.3 | 0 | 4 | 0 | 16 / 28 / 4 (23) | 0.45 |
| MulRan Sejong (car test) | 8,997 | 9.0 | 0 | 13 | 0 | 105 / 89 / 28 (90) | 0.50 |
| NCLT control map (KITTI 00) (car test) | 1,542 | 1.5 | 0 | 0 | 0 | 9 / 12 / 1 (15) | 0.41 |
| NCLT (car test) | 3,549 | 3.5 | 11 | 10 | 8 | 26 / 30 / 16 (35) | 0.55 |
| KITTI global loc. 00 (car accumulated) | 944 | 0.9 | 0 | 1 | 0 | 1 / 8 / 0 (9) | 0.39 |
| KITTI global loc. 02 (car accumulated) | 1,482 | 1.5 | 0 | 2 | 0 | 14 / 14 / 5 (15) | 0.41 |
| KITTI global loc. 05 (car accumulated) | 299 | 0.3 | 0 | 0 | 0 | 3 / 5 / 2 (3) | 0.50 |
| KITTI global loc. 06 (car accumulated) | 262 | 0.3 | 0 | 0 | 0 | 0 / 3 / 0 (3) | 0.43 |
| KITTI global loc. 08 (car accumulated) | 357 | 0.4 | 0 | 0 | 0 | 4 / 3 / 0 (4) | 0.64 |
| KITTI loop closure 00 (car accumulated) | 1,492 | 1.5 | 0 | 3 | 0 | 5 / 18 / 0 (15) | 0.47 |
| KITTI loop closure 02 (car accumulated) | 1,971 | 2.0 | 0 | 1 | 0 | 14 / 18 / 2 (20) | 0.40 |
| KITTI loop closure 05 (car accumulated) | 863 | 0.9 | 0 | 1 | 0 | 7 / 11 / 3 (9) | 0.47 |
| KITTI loop closure 06 (car accumulated) | 446 | 0.4 | 0 | 0 | 0 | 4 / 4 / 1 (4) | 0.27 |
| KITTI loop closure 08 (car accumulated) | 1,297 | 1.3 | 1 | 2 | 1 | 15 / 10 / 7 (13) | 0.57 |
| MulRan across sessions (car accumulated) | 2,043 | 2.0 | 0 | 2 | 0 | 23 / 21 / 3 (20) | 0.51 |
| MulRan loop closure DCC03 (car accumulated) | 1,906 | 1.9 | 1 | 1 | 0 | 11 / 20 / 5 (19) | 0.58 |
| MulRan loop closure KAIST01 (car accumulated) | 2,296 | 2.3 | 1 | 7 | 0 | 32 / 24 / 10 (23) | 0.53 |
| MulRan loop closure KAIST02 (car accumulated) | 2,266 | 2.3 | 2 | 10 | 2 | 18 / 23 / 11 (23) | 0.50 |
| MulRan loop closure KAIST03 (car accumulated) | 2,342 | 2.3 | 2 | 6 | 0 | 25 / 22 / 8 (23) | 0.52 |
| MulRan across sessions (car accumulated) | 2,338 | 2.3 | 0 | 4 | 0 | 35 / 21 / 0 (23) | 0.44 |
| MulRan loop closure Riverside02 (car accumulated) | 2,307 | 2.3 | 0 | 3 | 0 | 21 / 21 / 5 (23) | 0.39 |
| MulRan Sejong (car accumulated) | 8,997 | 9.0 | 1 | 11 | 0 | 84 / 90 / 21 (90) | 0.48 |
| NCLT control map (KITTI 00) (car accumulated) | 1,542 | 1.5 | 0 | 2 | 0 | 4 / 15 / 1 (15) | 0.37 |
| NCLT (car accumulated) | 3,549 | 3.5 | 5 | 13 | 1 | 32 / 38 / 19 (35) | 0.52 |
| joint own-map k13 (joint (own-map statistics)) | 509 | 0.5 | 0 | 1 | 0 | 4 / 2 / 1 (5) | 0.58 |
| RT freeway (farm control) (Road Trip) | 19,390 | 19.4 | 20 | 39 | 4 | 182 / 195 / 51 (194) | 0.57 |
| RT farm (Road Trip) | 4,178 | 4.2 | 0 | 6 | 0 | 33 / 47 / 5 (42) | 0.48 |
| RT city route (dev) (Road Trip) | 3,196 | 3.2 | 7 | 3 | 2 | 33 / 41 / 19 (32) | 0.62 |
| RT l0718 (Road Trip) | 5,927 | 5.9 | 0 | 10 | 0 | 43 / 61 / 12 (59) | 0.61 |
| RT l0806 (Road Trip) | 3,523 | 3.5 | 26 | 4 | 2 | 48 / 36 / 10 (35) | 0.62 |
| RT l1204 (Road Trip) | 4,042 | 4.0 | 1 | 5 | 0 | 43 / 49 / 11 (40) | 0.39 |
| RT short road (dev) (Road Trip) | 800 | 0.8 | 0 | 2 | 0 | 5 / 9 / 2 (8) | 0.36 |
| KITTI lc dev 03 (car development) | 215 | 0.2 | 0 | 1 | 0 | 2 / 2 / 1 (2) | 0.57 |
| KITTI lc dev 04 (car development) | 50 | 0.1 | 0 | 0 | 0 | 0 / 0 / 0 (0) | 0.62 |
| KITTI lc dev 07 (car development) | 280 | 0.3 | 0 | 0 | 0 | 1 / 3 / 0 (3) | 0.36 |
| KITTI lc dev 09 (car development) | 602 | 0.6 | 0 | 0 | 0 | 4 / 2 / 0 (6) | 0.58 |
| KITTI lc dev 10 (car development) | 361 | 0.4 | 0 | 0 | 0 | 3 / 1 / 1 (4) | 0.44 |
| KITTI lc dev 13 (car development) | 1,119 | 1.1 | 0 | 1 | 0 | 9 / 13 / 3 (11) | 0.48 |
| KITTI lc dev 15 (car development) | 517 | 0.5 | 0 | 0 | 0 | 4 / 7 / 1 (5) | 0.46 |
| KITTI lc dev 16 (car development) | 612 | 0.6 | 1 | 0 | 0 | 4 / 7 / 2 (6) | 0.55 |
| KITTI lc dev 18 (car development) | 529 | 0.5 | 0 | 0 | 0 | 2 / 6 / 0 (5) | 0.50 |
| MulRan lc dev Riverside03 (car development) | 2,470 | 2.5 | 0 | 6 | 0 | 24 / 25 / 6 (25) | 0.57 |
| **car test, pooled** | 39,062 | 39.1 | 17 (0.44 eps) | 54 (1.38 eps) | 12 (0.31 eps) | 342 / 381 / 114 (391) | |
| **car accumulated, pooled** | 38,999 | 39.0 | 13 (0.33 eps) | 69 (1.77 eps) | 4 (0.10 eps) | 352 / 389 / 103 (390) | |
| **car development, pooled** | 6,755 | 6.8 | 1 (0.15 eps) | 8 (1.18 eps) | 0 (0.00 eps) | 53 / 66 / 14 (68) | |
| **Road Trip, pooled** | 41,056 | 41.1 | 54 (1.32 eps) | 69 (1.68 eps) | 8 (0.19 eps) | 387 / 438 / 110 (411) | |

**Reading.**
- Count: lighter than exponential on most maps (median xi -0.21 car test, -0.25 development; mean excess falls with
  the threshold), so the Lomax level is conservative there (GPD / fit at theta median 0.02). Exceptions with a
  heavier tail: NCLT (xi 0.23 [0.13, 0.36]; 11 views above theta against 3.5), Road Trip loop 2025-08-06 (xi 0.65
  [0.49, 0.84]; 26 against 3.5, the count alone 7.4 times its rate), MulRan KAIST03 (0.13), the city route (0.03;
  7 against 3.2).
- Lead: close to exponential (median xi 0.01) but heavier on about half of the maps by the point value (GPD / fit
  above 1 on 45-47 %; xi interval above 0 on 15 % of the car test maps and 35 % of the accumulated maps; proof
  2026-12-25); the lead test alone passes 1.2 to
  1.8 eps of the views when pooled, and 2-4 eps on single maps (MulRan KAIST01-02, NCLT, freeway 2.0, accumulated
  KAIST02 4.3). **The lead test alone is anti-conservative on these maps.**
- Joint: both tests pass on 0.0-0.31 eps of the views when pooled. Per map the NCLT map is the one clear exception:
  8 of 3,549 views (2.3 eps). KAIST03 3 of 2,342 (1.3 eps), KAIST02 accumulated 2 (0.9 eps), the city route 2 of 3,196
  (0.6 eps), loop 2025-08-06 2 of 3,523 (0.6 eps).

## 2. Sensitivity to the tail start (80 / 90 / 95 %)

**What the paper asks.** scarrott2012review pp. 36-41: a fixed upper-10 % threshold is "inappropriate from a
theoretical viewpoint, though frequently used in practice" (p. 41); a fixed threshold needs a sensitivity study.

**What was computed** (`diag.py sens`). The stored rows hold s and g of every query, so the tail model is refitted
from the same views at q = 0.8, 0.9, 0.95 (u = q value, P = (1 - q)(1 + (x - u) / (m sigma))^-m) and the decision
applied again; no query is run. Reproduction at q = 0.9: largest difference to the stored S and G 0 on every line and
every hard set. Not possible: the third test F (no object count in the rows).

False answers, start 80 / 90 / 95 %:

| Row | Line | n | eps 1e-2 | eps 1e-3 | eps 1e-4 |
|---|---|---|---|---|---|
| ours_uf | car control: KITTI global loc. | 7,135 | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car outside the map: KITTI global loc. | 4,120 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car control: KITTI loop closure | 1,718 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car outside the map: KITTI loop closure | 12,164 | 6 / 6 / 6 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car control: MulRan loop closure | 2,145 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car outside the map: MulRan loop closure | 10,196 | 5 / 7 / 7 | 1 / 1 / 1 | 0 / 0 / 0 |
| ours_uf | car control: MulRan across sessions | 815 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car outside the map: MulRan across sessions | 233 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car control: NCLT | 2,799 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car outside the map: NCLT | 203 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | car control: MulRan Sejong | 2,146 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | Road Trip city route (Glen Shields), > 200 m | 10,066 | 47 / 42 / 41 | 10 / 9 / 8 | 1 / 1 / 1 |
| ours_uf | Road Trip farm drives on the freeway map, > 200 m | 5,448 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | joint maps without the own map, development (k13, n0526) | 6,000 | 14 / 13 / 13 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | joint maps without the own map, test (kitti00, dcc02, nclt0204) | 15,000 | 12 / 12 / 10 | 1 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: KITTI global loc. | 7,135 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car outside the map: KITTI global loc. | 2,970 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: KITTI loop closure | 1,718 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car outside the map: KITTI loop closure | 1,315 | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: MulRan loop closure | 2,145 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car outside the map: MulRan loop closure | 9,178 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: MulRan across sessions | 815 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car outside the map: MulRan across sessions | 182 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: NCLT | 2,799 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_ufa | car control: MulRan Sejong | 2,146 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| ours_uf | **all lines** | 80,188 | 85 / 81 / 80 | 12 / 10 / 9 | 1 / 1 / 1 |
| ours_ufa | **all lines** | 30,403 | 0 / 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 |

The `ours_ufa` pool of 30,403 holds the car lines only (16,758 control + 13,645 outside the map). The Road Trip city
route, more than 200 m from the map, with the accumulated query at eps 1e-3: 6 of 10,066 (stored odometry, two
tests), 5 of 10,066 (A odometry, two tests), 0 of 10,066 (A odometry, with F) (added 2026-12-25,
docs/final_design_f.md section 4).

Hard out-of-map queries:

| Set | n | false 1e-2 | false 1e-3 | false 1e-4 | found 1e-3 | check |
|---|---|---|---|---|---|---|
| kgl | 2,000 | 3 / 3 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 1,926 / 1,925 / 1,925 | 0 |
| klc | 2,000 | 10 / 10 / 10 | 0 / 0 / 0 | 0 / 0 / 0 | 1,914 / 1,914 / 1,916 | 0 |
| mlc | 2,000 | 17 / 16 / 16 | 2 / 2 / 1 | 0 / 0 / 0 | 1,928 / 1,935 / 1,933 | 0 |
| mxs | 2,000 | 1 / 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 860 / 884 / 892 | 0 |
| nclt | 2,000 | 12 / 12 / 10 | 4 / 4 / 3 | 2 / 2 / 1 | 1,653 / 1,641 / 1,611 | 0 |
| sejong | 2,000 | 1 / 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 1,076 / 1,154 / 1,154 | 0 |
| rt_farm | 1,000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 704 / 798 / 817 | 0 |
| rt_short | 1,000 | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 648 / 648 / 648 | 0 |
| rt_l0806 | 1,000 | 2 / 2 / 1 | 1 / 1 / 0 | 1 / 0 / 0 | 955 / 955 / 952 | 0 |
| rt_l1204 | 1,000 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 621 / 621 / 621 | 0 |
| rt_l0718 | 1,000 | 2 / 2 / 2 | 0 / 0 / 0 | 0 / 0 / 0 | 947 / 947 / 948 | 0 |
| **all** | 17,000 | 50 / 49 / 48 | 7 / 7 / 4 | 3 / 2 / 1 | | |

Found / false answers on all queries at 1e-3 and 1e-4 (the farm control rows within 200 m of the freeway are not
judged and are left out):

| Set | row | queries | found 80 / 90 / 95 % | false 80 / 90 / 95 % | found 1e-4: 80 / 90 / 95 % | false 1e-4 |
|---|---|---|---|---|---|---|
| KITTI global loc. | ours_uf | 7,135 | 2,444 / 2,466 / 2,476 | 0 / 0 / 0 | 2,300 / 2,403 / 2,421 | 0 / 0 / 0 |
| KITTI loop closure | ours_uf | 17,135 | 2,907 / 2,958 / 2,996 | 0 / 0 / 0 | 2,734 / 2,844 / 2,884 | 0 / 0 / 0 |
| MulRan loop closure | ours_uf | 21,421 | 9,846 / 9,890 / 9,905 | 1 / 1 / 1 | 9,622 / 9,685 / 9,739 | 0 / 0 / 0 |
| MulRan across sessions | ours_uf | 8,140 | 2,824 / 2,886 / 2,905 | 0 / 0 / 0 | 2,596 / 2,705 / 2,753 | 0 / 0 / 0 |
| NCLT | ours_uf | 27,970 | 21,044 / 20,858 / 20,397 | 0 / 0 / 0 | 19,129 / 18,712 / 17,669 | 0 / 0 / 0 |
| MulRan Sejong | ours_uf | 18,235 | 8,903 / 9,579 / 9,592 | 0 / 0 / 0 | 6,001 / 6,766 / 6,816 | 0 / 0 / 0 |
| KITTI global loc. | ours_ufa | 7,135 | 2,663 / 2,709 / 2,724 | 0 / 0 / 0 | 2,514 / 2,574 / 2,580 | 0 / 0 / 0 |
| KITTI loop closure | ours_ufa | 17,135 | 3,243 / 3,282 / 3,332 | 1 / 1 / 1 | 2,975 / 3,077 / 3,134 | 0 / 0 / 0 |
| MulRan loop closure | ours_ufa | 21,421 | 10,009 / 10,057 / 10,057 | 0 / 0 / 0 | 9,707 / 9,774 / 9,732 | 0 / 0 / 0 |
| MulRan across sessions | ours_ufa | 8,140 | 2,839 / 2,861 / 2,848 | 0 / 0 / 0 | 2,405 / 2,448 / 2,416 | 0 / 0 / 0 |
| NCLT | ours_ufa | 27,970 | 22,305 / 22,105 / 22,074 | 0 / 0 / 0 | 20,667 / 20,250 / 20,114 | 0 / 0 / 0 |
| MulRan Sejong | ours_ufa | 18,235 | 9,551 / 10,413 / 10,804 | 0 / 0 / 0 | 6,393 / 7,829 / 8,509 | 0 / 0 / 0 |
| rt_farm_map | ours_uf | 17,285 | 12,428 / 13,712 / 14,093 | 0 / 0 / 0 | 10,396 / 11,901 / 12,592 | 0 / 0 / 0 |
| rt_glen_map | ours_uf | 36,145 | 23,151 / 23,132 / 23,124 | 10 / 9 / 8 | 22,953 / 22,910 / 22,890 | 1 / 1 / 1 |
| rt_l0718_map | ours_uf | 11,189 | 9,110 / 9,108 / 9,117 | 0 / 0 / 0 | 9,096 / 9,094 / 9,101 | 0 / 0 / 0 |
| rt_l0806_map | ours_uf | 9,558 | 8,365 / 8,355 / 8,342 | 0 / 0 / 0 | 8,351 / 8,329 / 8,270 | 0 / 0 / 0 |
| rt_l1204_map | ours_uf | 7,627 | 4,853 / 4,850 / 4,853 | 0 / 0 / 0 | 4,698 / 4,694 / 4,694 | 0 / 0 / 0 |
| rt_short_map | ours_uf | 2,888 | 1,401 / 1,403 / 1,400 | 1 / 1 / 1 | 1,385 / 1,390 / 1,380 | 0 / 0 / 0 |

**Reading.** The false answers barely move with the tail start (1e-3: 12 / 10 / 9 on 80,188 out-of-map queries,
7 / 7 / 4 on 17,000 hard queries; accumulated 0 / 0 / 0). The start changes the level by up to 22 counts on maps
with a light count tail (KITTI 00: 107 / 85 / 73), which costs found answers on some sets at 80 % (Sejong -7 %,
Road Trip farm -9 %) and gains 0.1-2.8 % at 95 % (single scan; accumulated Sejong +3.8 %; proof 2026-12-25), except NCLT (-2.2 % at 95 %, its tail is heavier). The 90 % start
is not where the false answers come from.

## 3. Rank-based p-value, finite-sample bound, spread of the realised rate

**What the papers ask.** bates2023testing: the rank (conformal) p-value (Eq. 3, p. 3) cannot be below 1/(V + 1)
(p. 24); its realised false rate given one calibration set is Beta(l, V + 1 - l), l = floor((V + 1) eps)
(Proposition 1, p. 8); Proposition 3 (pp. 17-18) gives a uniform upper bound on the false rate of any score threshold
from the generalised Simes sequence (Eq. 12, k = V / 2, confidence 1 - delta). angelopoulos2023conformal p. 51: the
rank form as a control. johnston2025bayesian: the Lomax (predictive) tail has zero coverage error on average for every
m, but not per calibration set.

**What was computed** (`diag.py rank`). Per main map: views at or above theta (k); the Simes bound b_(k+1) at
delta = 0.1 on P(b >= theta) and P(l >= theta), per 1e-3; the smallest possible bound b_1 (no view above theta);
the Beta range of the rank form (where V + 1 >= 1,000); the realised rate of the Lomax level if the excesses were
exactly exponential: R = p_u exp(-G c), G ~ Gamma(m, 1), c = (0.01)^(-1/m) - 1, p_u ~ Beta(m, V + 1 - m) (40,000
draws). The rank form itself is in calibration.md section 3 (city route 4 against 9 false answers at 1e-3; it cannot
answer at 1e-3 below 999 views).

| Map | V | m count / lead | views >= theta, count / lead | Prop. 3 bound (delta 0.1) on P(b >= theta) / P(l >= theta), per 1e-3 | smallest bound b_1 per 1e-3 | rank form at 1e-3: realised rate 5 / 50 / 95 % per eps (Prop. 1) | Lomax level: realised rate 5 / 50 / 95 % per eps, count (lead) | P(realised > 2 eps), count |
|---|---|---|---|---|---|---|---|---|
| KITTI global loc. 00 (car test) | 944 | 95 / 92 | 0 / 0 | 4.87 / 4.87 | 4.87 | cannot reach 1e-3 | 0.39 / 0.91 / 1.96 (0.37 / 0.87 / 1.92) | 0.046 |
| KITTI global loc. 02 (car test) | 1,482 | 148 / 145 | 2 / 1 | 4.97 / 4.03 | 3.10 | 0.03 / 0.47 / 2.02 | 0.48 / 0.93 / 1.73 (0.46 / 0.91 / 1.71) | 0.020 |
| KITTI global loc. 05 (car test) | 299 | 28 / 28 | 0 / 0 | 15.33 / 15.33 | 15.33 | cannot reach 1e-3 | 0.11 / 0.65 / 2.69 (0.11 / 0.65 / 2.69) | 0.103 |
| KITTI global loc. 06 (car test) | 262 | 27 / 27 | 1 / 1 | 22.61 / 22.61 | 17.42 | cannot reach 1e-3 | 0.12 / 0.70 / 3.01 (0.12 / 0.70 / 3.01) | 0.126 |
| KITTI global loc. 08 (car test) | 357 | 34 / 36 | 0 / 0 | 12.85 / 12.85 | 12.85 | cannot reach 1e-3 | 0.15 / 0.71 / 2.56 (0.17 / 0.76 / 2.66) | 0.097 |
| KITTI loop closure 00 (car test) | 1,493 | 148 / 149 | 0 / 0 | 3.08 / 3.08 | 3.08 | 0.03 / 0.46 / 2.00 | 0.47 / 0.93 / 1.72 (0.48 / 0.93 / 1.73) | 0.019 |
| KITTI loop closure 02 (car test) | 1,973 | 197 / 193 | 0 / 2 | 2.33 / 3.73 | 2.33 | 0.03 / 0.35 / 1.52 | 0.53 / 0.95 / 1.62 (0.52 / 0.93 / 1.60) | 0.010 |
| KITTI loop closure 05 (car test) | 865 | 85 / 83 | 0 / 1 | 5.32 / 6.91 | 5.32 | cannot reach 1e-3 | 0.35 / 0.88 / 1.97 (0.34 / 0.85 / 1.94) | 0.047 |
| KITTI loop closure 06 (car test) | 446 | 45 / 45 | 0 / 0 | 10.27 / 10.27 | 10.27 | cannot reach 1e-3 | 0.22 / 0.81 / 2.45 (0.22 / 0.81 / 2.45) | 0.093 |
| KITTI loop closure 08 (car test) | 1,297 | 128 / 127 | 0 / 0 | 3.55 / 3.55 | 3.55 | 0.04 / 0.53 / 2.31 | 0.44 / 0.91 / 1.78 (0.44 / 0.91 / 1.77) | 0.025 |
| MulRan across sessions (car test) | 2,044 | 203 / 204 | 0 / 0 | 2.25 / 2.25 | 2.25 | 0.17 / 0.82 / 2.32 | 0.54 / 0.94 / 1.60 (0.54 / 0.95 / 1.61) | 0.009 |
| MulRan loop closure DCC03 (car test) | 1,956 | 195 / 190 | 0 / 2 | 2.35 / 3.77 | 2.35 | 0.03 / 0.35 / 1.53 | 0.53 / 0.95 / 1.62 (0.51 / 0.92 / 1.59) | 0.011 |
| MulRan loop closure KAIST01 (car test) | 2,301 | 223 / 229 | 0 / 8 | 2.00 / 6.81 | 2.00 | 0.15 / 0.73 / 2.06 | 0.54 / 0.93 / 1.54 (0.56 / 0.95 / 1.57) | 0.006 |
| MulRan loop closure KAIST02 (car test) | 2,268 | 227 / 217 | 0 / 5 | 2.03 / 5.08 | 2.03 | 0.16 / 0.74 / 2.09 | 0.56 / 0.96 / 1.58 (0.53 / 0.91 / 1.52) | 0.007 |
| MulRan loop closure KAIST03 (car test) | 2,342 | 234 / 229 | 3 / 6 | 3.74 / 5.51 | 1.96 | 0.15 / 0.72 / 2.02 | 0.57 / 0.96 / 1.57 (0.55 / 0.94 / 1.54) | 0.006 |
| MulRan across sessions (car test) | 2,338 | 233 / 230 | 0 / 1 | 1.97 / 2.56 | 1.97 | 0.15 / 0.72 / 2.03 | 0.56 / 0.96 / 1.57 (0.55 / 0.94 / 1.55) | 0.006 |
| MulRan loop closure Riverside02 (car test) | 2,307 | 227 / 231 | 0 / 4 | 2.00 / 4.39 | 2.00 | 0.15 / 0.73 / 2.05 | 0.55 / 0.94 / 1.55 (0.56 / 0.96 / 1.58) | 0.006 |
| MulRan Sejong (car test) | 8,997 | 885 / 872 | 0 / 13 | 0.51 / 2.51 | 0.51 | 0.44 / 0.85 / 1.46 | 0.75 / 0.97 / 1.25 (0.73 / 0.96 / 1.24) | 0.000 |
| NCLT control map (KITTI 00) (car test) | 1,542 | 153 / 149 | 0 / 0 | 2.98 / 2.98 | 2.98 | 0.03 / 0.45 / 1.94 | 0.48 / 0.93 / 1.71 (0.46 / 0.90 / 1.68) | 0.018 |
| NCLT (car test) | 3,549 | 351 / 331 | 11 / 10 | 5.59 / 5.20 | 1.30 | 0.23 / 0.75 / 1.77 | 0.63 / 0.96 / 1.44 (0.58 / 0.90 / 1.37) | 0.001 |
| joint own-map k13 (joint (own-map statistics)) | 509 | 51 / 51 | 0 / 1 | 9.02 / 11.72 | 9.02 | cannot reach 1e-3 | 0.25 / 0.82 / 2.34 (0.25 / 0.82 / 2.34) | 0.085 |
| RT freeway (farm control) (Road Trip) | 19,390 | 1911 / 1929 | 20 / 39 | 1.67 / 3.03 | 0.24 | 0.64 / 0.96 / 1.38 | 0.82 / 0.98 / 1.17 (0.83 / 0.99 / 1.18) | 0.000 |
| RT farm (Road Trip) | 4,178 | 412 / 415 | 0 / 6 | 1.10 / 3.09 | 1.10 | 0.33 / 0.88 / 1.85 | 0.65 / 0.96 / 1.40 (0.66 / 0.97 / 1.41) | 0.001 |
| RT city route (dev) (Road Trip) | 3,196 | 314 / 317 | 7 / 3 | 4.47 / 2.74 | 1.44 | 0.26 / 0.84 / 1.97 | 0.61 / 0.95 / 1.46 (0.62 / 0.96 / 1.47) | 0.002 |
| RT l0718 (Road Trip) | 5,927 | 589 / 586 | 0 / 10 | 0.78 / 3.11 | 0.78 | 0.33 / 0.79 / 1.54 | 0.71 / 0.98 / 1.34 (0.70 / 0.97 / 1.33) | 0.000 |
| RT l0806 (Road Trip) | 3,523 | 353 / 344 | 26 / 4 | 11.52 / 2.88 | 1.31 | 0.23 / 0.76 / 1.79 | 0.64 / 0.97 / 1.46 (0.62 / 0.95 / 1.43) | 0.002 |
| RT l1204 (Road Trip) | 4,042 | 402 / 403 | 1 / 5 | 1.48 / 2.85 | 1.14 | 0.34 / 0.91 / 1.92 | 0.65 / 0.97 / 1.42 (0.66 / 0.97 / 1.42) | 0.001 |
| RT short road (dev) (Road Trip) | 800 | 80 / 79 | 0 / 2 | 5.74 / 9.18 | 5.74 | cannot reach 1e-3 | 0.34 / 0.88 / 2.04 (0.34 / 0.87 / 2.02) | 0.054 |
| KITTI lc dev 03 (car development) | 215 | 22 / 21 | 0 / 1 | 21.29 / 27.57 | 21.29 | cannot reach 1e-3 | 0.09 / 0.64 / 3.22 (0.08 / 0.60 / 3.13) | 0.132 |
| KITTI lc dev 04 (car development) | 50 | 5 / 4 | 0 / 0 | 87.99 / 87.99 | 87.99 | cannot reach 1e-3 | 0.00 / 0.08 / 4.87 (0.00 / 0.02 / 3.85) | 0.113 |
| KITTI lc dev 07 (car development) | 280 | 28 / 28 | 0 / 0 | 16.31 / 16.31 | 16.31 | cannot reach 1e-3 | 0.12 / 0.69 / 2.87 (0.12 / 0.69 / 2.87) | 0.117 |
| KITTI lc dev 09 (car development) | 602 | 61 / 61 | 0 / 0 | 7.62 / 7.62 | 7.62 | cannot reach 1e-3 | 0.29 / 0.86 / 2.25 (0.29 / 0.86 / 2.25) | 0.076 |
| KITTI lc dev 10 (car development) | 361 | 34 / 35 | 0 / 0 | 12.71 / 12.71 | 12.71 | cannot reach 1e-3 | 0.15 / 0.70 / 2.53 (0.16 / 0.73 / 2.58) | 0.094 |
| KITTI lc dev 13 (car development) | 1,119 | 112 / 110 | 0 / 1 | 4.11 / 5.34 | 4.11 | 0.05 / 0.62 / 2.67 | 0.42 / 0.92 / 1.86 (0.41 / 0.90 / 1.84) | 0.034 |
| KITTI lc dev 15 (car development) | 517 | 52 / 52 | 0 / 0 | 8.89 / 8.89 | 8.89 | cannot reach 1e-3 | 0.25 / 0.83 / 2.34 (0.25 / 0.83 / 2.34) | 0.085 |
| KITTI lc dev 16 (car development) | 612 | 61 / 62 | 1 / 0 | 9.74 / 7.50 | 7.50 | cannot reach 1e-3 | 0.28 / 0.85 / 2.21 (0.29 / 0.86 / 2.23) | 0.072 |
| KITTI lc dev 18 (car development) | 529 | 52 / 53 | 0 / 0 | 8.68 / 8.68 | 8.68 | cannot reach 1e-3 | 0.25 / 0.81 / 2.29 (0.25 / 0.83 / 2.32) | 0.079 |
| MulRan lc dev Riverside03 (car development) | 2,470 | 246 / 246 | 0 / 6 | 1.86 / 5.22 | 1.86 | 0.14 / 0.68 / 1.92 | 0.57 / 0.96 / 1.55 (0.57 / 0.96 / 1.55) | 0.005 |

Measured false rate per map (single scan; maps with at least 500 out-of-map queries, and every hard-query map):

| Kind | Line | Map | n | false at 1e-2 | false at 1e-3 | rate at 1e-3 per eps [exact 95 %] |
|---|---|---|---|---|---|---|
| out-of-map | car control: KITTI global loc. | kgl_u_00 | 2,871 | 0 | 0 | 0.00 [0.00, 1.28] |
| out-of-map | car control: KITTI global loc. | kgl_u_02 | 1,341 | 1 | 0 | 0.00 [0.00, 2.75] |
| out-of-map | car control: KITTI global loc. | kgl_u_05 | 1,061 | 0 | 0 | 0.00 [0.00, 3.47] |
| out-of-map | car control: KITTI global loc. | kgl_u_06 | 1,561 | 0 | 0 | 0.00 [0.00, 2.36] |
| out-of-map | car outside the map: KITTI global loc. | kgl_u_02 | 587 | 0 | 0 | 0.00 [0.00, 6.26] |
| out-of-map | car outside the map: KITTI global loc. | kgl_u_05 | 752 | 0 | 0 | 0.00 [0.00, 4.89] |
| out-of-map | car outside the map: KITTI global loc. | kgl_u_08 | 2,318 | 0 | 0 | 0.00 [0.00, 1.59] |
| out-of-map | car control: MulRan loop closure | ours_u_DCC01 | 1,761 | 0 | 0 | 0.00 [0.00, 2.09] |
| out-of-map | car control: NCLT | control_kitti00_lm_test2 | 2,799 | 0 | 0 | 0.00 [0.00, 1.32] |
| out-of-map | car control: MulRan Sejong | ours_u_DCC01 | 1,824 | 0 | 0 | 0.00 [0.00, 2.02] |
| out-of-map | Road Trip city route (Glen Shields), > 200 m | rt_glen_map | 10,066 | 42 | 9 | 0.89 [0.41, 1.70] |
| out-of-map | Road Trip farm drives on the freeway map, > 200 m | rt_farm_control | 5,448 | 0 | 0 | 0.00 [0.00, 0.68] |
| out-of-map | joint maps without the own map, development (k13, n0526) | k13 | 3,000 | 0 | 0 | 0.00 [0.00, 1.23] |
| out-of-map | joint maps without the own map, development (k13, n0526) | n0526 | 3,000 | 13 | 0 | 0.00 [0.00, 1.23] |
| out-of-map | joint maps without the own map, test (kitti00, dcc02, nclt0204) | t_dcc02 | 5,000 | 0 | 0 | 0.00 [0.00, 0.74] |
| out-of-map | joint maps without the own map, test (kitti00, dcc02, nclt0204) | t_kitti00 | 5,000 | 0 | 0 | 0.00 [0.00, 0.74] |
| out-of-map | joint maps without the own map, test (kitti00, dcc02, nclt0204) | t_nclt0204 | 5,000 | 12 | 0 | 0.00 [0.00, 0.74] |
| hard | kgl | kgl_u_00 | 666 | 0 | 0 | 0.00 [0.00, 5.52] |
| hard | kgl | kgl_u_02 | 302 | 3 | 0 | 0.00 [0.00, 12.14] |
| hard | kgl | kgl_u_05 | 435 | 0 | 0 | 0.00 [0.00, 8.44] |
| hard | kgl | kgl_u_06 | 264 | 0 | 0 | 0.00 [0.00, 13.88] |
| hard | kgl | kgl_u_08 | 333 | 0 | 0 | 0.00 [0.00, 11.02] |
| hard | klc | ours_u_00_b045 | 745 | 0 | 0 | 0.00 [0.00, 4.94] |
| hard | klc | ours_u_02_b046 | 280 | 8 | 0 | 0.00 [0.00, 13.09] |
| hard | klc | ours_u_05_b027 | 419 | 2 | 0 | 0.00 [0.00, 8.77] |
| hard | klc | ours_u_06_b011 | 240 | 0 | 0 | 0.00 [0.00, 15.25] |
| hard | klc | ours_u_08_b040 | 316 | 0 | 0 | 0.00 [0.00, 11.61] |
| hard | mlc | ours_u_DCC03_b074 | 399 | 3 | 0 | 0.00 [0.00, 9.20] |
| hard | mlc | ours_u_KAIST01_b081 | 286 | 1 | 0 | 0.00 [0.00, 12.82] |
| hard | mlc | ours_u_KAIST02_b088 | 403 | 3 | 0 | 0.00 [0.00, 9.11] |
| hard | mlc | ours_u_KAIST03_b085 | 452 | 7 | 2 | 4.42 [0.54, 15.89] |
| hard | mlc | ours_u_Riverside02_b080 | 460 | 2 | 0 | 0.00 [0.00, 7.99] |
| hard | mxs | ours_u_DCC01 | 765 | 0 | 0 | 0.00 [0.00, 4.81] |
| hard | mxs | ours_u_Riverside01 | 1,235 | 1 | 0 | 0.00 [0.00, 2.98] |
| hard | nclt | lm_test2 | 2,000 | 12 | 4 | 2.00 [0.55, 5.11] |
| hard | sejong | ours_u_Sejong01 | 2,000 | 1 | 0 | 0.00 [0.00, 1.84] |
| hard | rt_farm | rt_farm_map | 1,000 | 0 | 0 | 0.00 [0.00, 3.68] |
| hard | rt_short | rt_short_map | 1,000 | 2 | 0 | 0.00 [0.00, 3.68] |
| hard | rt_l0806 | rt_l0806_map | 1,000 | 2 | 1 | 1.00 [0.03, 5.56] |
| hard | rt_l1204 | rt_l1204_map | 1,000 | 0 | 0 | 0.00 [0.00, 3.68] |
| hard | rt_l0718 | rt_l0718_map | 1,000 | 2 | 0 | 0.00 [0.00, 3.68] |

**Reading.**
- No map can be certified distribution-free at 1e-3: b_1 = 4.61 / V needs V >= 4,604 independent views (delta 0.1,
  k = V / 2). The bound is below 1e-3 for the count on Sejong (0.51e-3) and Road Trip loop 2025-07-18 (0.78e-3) and
  for the lead nowhere (lowest 2.25e-3 single scan, 2.21e-3 accumulated). Proposition 3 needs independent views; the
  tail views of the count come in runs (extremal index 0.07 on Sejong, 0.15 on the loop), so these two are not
  certificates either (proof 2026-12-25). The rule's level 1e-3 rests on the tail model, not on ranks.
- The realised rate of the Lomax level varies between maps even if the model is right: 5-95 % range 0.4-2.0 eps at
  m = 95 (KITTI global localisation), 0.1-3.0 eps at m = 27 (KITTI 06). This is the price of small maps, on top of
  the shape effects of section 1.
- Measured per map: no exact lower bound above eps. The point estimates above eps are NCLT hard 2.0 eps [0.55, 5.1],
  KAIST03 hard 4.4 eps [0.54, 15.9], loop 2025-08-06 hard 1.0 eps [0.03, 5.6]: the maps flagged in section 1.

## 4. Tail points and map size

**What the papers ask.** scheirer2011meta p. 7: the tail size must grow with the gallery. bates2023testing,
johnston2025bayesian: the smallest number of tail points m among the maps.

**What was computed** (`diag.py size`).

| Group | statistic | maps | maps that never answer (V below minimum) | smallest m | m 10 / 50 / 90 % | maps m < 10 | m < 20 | m < 50 | m / V 10 / 50 / 90 % | smallest-m map (V) |
|---|---|---|---|---|---|---|---|---|---|---|
| car test | count | 516 | 1 | 2 | 19 / 92 / 191 | 21 | 55 | 146 | 0.097 / 0.100 / 0.101 | ours_u_08_b002 (21) |
| car test | lead | 516 | 1 | 1 | 19 / 90 / 190 | 22 | 55 | 146 | 0.095 / 0.099 / 0.101 | ours_u_08_b002 (21) |
| car accumulated | count | 489 | 27 | 10 | 27 / 98 / 195 | 0 | 28 | 120 | 0.099 / 0.100 / 0.101 | ours_u_Riverside02_b012 (101) |
| car accumulated | lead | 489 | 27 | 10 | 27 / 97 / 192 | 0 | 28 | 119 | 0.097 / 0.100 / 0.101 | ours_u_Riverside02_b012 (101) |
| joint (own-map statistics) | count | 5 | 0 | 51 | 69 / 203 / 351 | 0 | 0 | 0 | 0.099 / 0.099 / 0.100 | k13 (509) |
| joint (own-map statistics) | lead | 5 | 0 | 51 | 67 / 204 / 331 | 0 | 0 | 0 | 0.093 / 0.097 / 0.100 | k13 (509) |
| Road Trip | count | 7 | 0 | 80 | 220 / 402 / 1118 | 0 | 0 | 0 | 0.098 / 0.099 / 0.100 | rt_short_map (800) |
| Road Trip | lead | 7 | 0 | 79 | 222 / 403 / 1123 | 0 | 0 | 0 | 0.098 / 0.099 / 0.100 | rt_short_map (800) |
| car development | count | 174 | 0 | 3 | 8 / 35 / 139 | 22 | 53 | 112 | 0.097 / 0.100 / 0.104 | ours_u_03_b002 (25) |
| car development | lead | 174 | 0 | 3 | 8 / 34 / 140 | 22 | 51 | 112 | 0.097 / 0.100 / 0.104 | ours_u_03_b002 (25) |

| m | maps | level - u in units of sigma: 10 / 50 / 90 % | xi 10 / 50 / 90 % | xi CI width 50 % |
|---|---|---|---|---|
| 0-10 | 43 | - | - | nan |
| 10-20 | 93 | 5.21 / 5.45 / 5.85 | -0.95 / -0.36 / -0.04 | inf |
| 20-50 | 242 | 4.84 / 4.93 / 5.12 | -0.79 / -0.36 / -0.02 | 0.83 |
| 50-100 | 296 | 4.72 / 4.75 / 4.80 | -0.69 / -0.27 / -0.07 | 0.48 |
| 100-300 | 505 | 4.66 / 4.67 / 4.70 | -0.34 / -0.15 / 0.12 | 0.31 |
| 300-1e+09 | 12 | 4.62 / 4.63 / 4.64 | -0.25 / 0.02 / 0.23 | 0.22 |

Spearman correlation of m and V over these maps: 1.000.

**Reading.** m is 10 % of the views on every map (Spearman 1.00 with V): the tail grows with the map. The smallest m
are early block maps of loop-closure drives (2-9 tail points, 43 maps with m < 10 over all groups); there the shape
cannot be estimated (median xi interval width 0.83 at m 20-50, unbounded below 20) and the predictive form raises the level (level - u 5.2-5.9
sigma at m 10-20 against 4.6 sigma at m >= 300). Accumulated maps never answer below 100 views (m >= 10).

## 5. Map views against real out-of-map queries

**What the papers ask.** sier2027safevpr Eq. 1 (p. 3): q_dep = q_cal + epsilon, the drift of the error rate on the
accept region between calibration and deployment. barber2023conformal Theorem 6 (pp. 41-42): if the calibration law
is a mixture (1 - d) Q + d D'' of the deployment law Q and anything else (d = d_mix, a Huber contamination distance),
the miss rate is at most eps / (1 - d). ATTENTION section 7 also proposes weighting or thinning map views by landmark
count.

**What was computed** (`diag.py shift`). Per map and line where views and out-of-map queries of the same map exist:
share of queries above the views' u (0.10 if one law); two-sample KS and Anderson-Darling tests of the excesses
above u; survival ratio S_query / S_view at the views' 99 % and 99.9 % values; single-test pass rate of the queries at
the fitted levels for 1e-2 and 1e-3 (the drift epsilon of Sier et al. is query rate minus eps); d_mix restricted to
the tail above u, d = 1 - min over bins (edges at the views' 90, 95, 98, 99, 99.5 % values) of p_view / p_query, and
over the whole range (deciles). Lines with at least 1,000 queries (all lines: `shift.md`):

| Line | stat. | V / n | share of queries above the views' 90 % value [95 %] | excesses: KS p / AD p, mean excess query / view | S_query / S_view at view 99 % [95 %] (k) | at 99.9 % | single test passes at 1e-2: query rate (views) | at 1e-3: query k, rate | d_mix tail / all | bound eps / (1 - d_mix tail) |
|---|---|---|---|---|---|---|---|---|---|---|
| RT city route, > 200 m from the map | count | 3,196 / 10,066 | 0.094 [0.088, 0.100] | 0.61 / 0.25, 4.2 / 4.2 | 0.90 [0.73, 1.11] (94) | 0.71 [0.33, 1.36] (9) | 0.0093 (0.0103) | 19, 0.0019 | 0.27 / 0.06 | 0.0014 |
| RT city route, > 200 m from the map | lead | 3,196 / 10,066 | 0.088 [0.083, 0.094] | 0.86 / 0.25, 3.1 / 3.1 | 0.58 [0.45, 0.74] (64) | 1.43 [0.85, 2.26] (18) | 0.0081 (0.0128) | 15, 0.0015 | 0.31 / 0.07 | 0.0014 |
| RT farm drives on the freeway map, > 200 m | count | 19,390 / 5,448 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.07] (0) | 0.00 [0.00, 0.66] (0) | 0.0000 (0.0094) | 0, 0.0000 | 0.00 / 0.67 | 0.001 |
| RT farm drives on the freeway map, > 200 m | lead | 19,390 / 5,448 | 0.011 [0.008, 0.014] | 2.3e-07 / 0.001, 2.8 / 7.6 | 0.00 [0.00, 0.07] (0) | 0.00 [0.00, 0.66] (0) | 0.0000 (0.0101) | 0, 0.0000 | 0.00 / 0.37 | 0.001 |
| car control, KITTI global loc., map kgl_u_00 | count | 944 / 2,871 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.12] (0) | - | 0.0000 (0.0042) | 0, 0.0000 | 0.00 / 0.70 | 0.001 |
| car control, KITTI global loc., map kgl_u_00 | lead | 944 / 2,871 | 0.038 [0.031, 0.045] | 0.077 / 0.042, 2.4 / 3.4 | 0.06 [0.01, 0.22] (2) | - | 0.0000 (0.0095) | 0, 0.0000 | 0.00 / 0.25 | 0.001 |
| car control, KITTI global loc., map kgl_u_02 | count | 1,482 / 1,341 | 0.028 [0.019, 0.038] | 0.0032 / 0.001, 2.9 / 5.5 | 0.07 [0.00, 0.41] (1) | - | 0.0007 (0.0101) | 0, 0.0000 | 0.00 / 0.47 | 0.001 |
| car control, KITTI global loc., map kgl_u_02 | lead | 1,482 / 1,341 | 0.089 [0.075, 0.106] | 0.032 / 0.0086, 2.3 / 3.3 | 0.37 [0.12, 0.86] (5) | - | 0.0030 (0.0088) | 0, 0.0000 | 0.13 / 0.22 | 0.0011 |
| car control, KITTI global loc., map kgl_u_05 | count | 299 / 1,061 | 0.004 [0.001, 0.010] | nan / nan, nan / nan | - | - | 0.0000 (0.0000) | 0, 0.0000 | 0.00 / 0.40 | 0.001 |
| car control, KITTI global loc., map kgl_u_05 | lead | 299 / 1,061 | 0.013 [0.007, 0.022] | 0.77 / 0.25, 2.1 / 3.2 | - | - | 0.0000 (0.0134) | 0, 0.0000 | 0.00 / 0.30 | 0.001 |
| car control, KITTI global loc., map kgl_u_06 | count | 262 / 1,561 | 0.000 [0.000, 0.002] | nan / nan, nan / nan | - | - | 0.0000 (0.0076) | 0, 0.0000 | 0.00 / 0.90 | 0.001 |
| car control, KITTI global loc., map kgl_u_06 | lead | 262 / 1,561 | 0.002 [0.000, 0.006] | nan / nan, nan / nan | - | - | 0.0000 (0.0115) | 0, 0.0000 | 0.00 / 0.48 | 0.001 |
| car outside the map, KITTI global loc., map kgl_u_08 | count | 357 / 2,318 | 0.001 [0.000, 0.003] | nan / nan, nan / nan | 0.00 [0.00, 0.14] (0) | - | 0.0000 (0.0028) | 0, 0.0000 | 0.00 / 0.44 | 0.001 |
| car outside the map, KITTI global loc., map kgl_u_08 | lead | 357 / 2,318 | 0.023 [0.018, 0.030] | 0.0016 / 0.0055, 2.2 / 3.5 | 0.15 [0.04, 0.39] (4) | - | 0.0013 (0.0084) | 1, 0.0004 | 0.00 / 0.25 | 0.001 |
| car control, MulRan loop closure, map ours_u_DCC01 | count | 2,044 / 1,761 | 0.003 [0.001, 0.007] | 0.73 / 0.25, 5.9 / 5.3 | 0.06 [0.00, 0.31] (1) | - | 0.0000 (0.0078) | 0, 0.0000 | 0.00 / 0.47 | 0.001 |
| car control, MulRan loop closure, map ours_u_DCC01 | lead | 2,044 / 1,761 | 0.024 [0.017, 0.032] | 0.18 / 0.07, 3.0 / 4.1 | 0.11 [0.01, 0.40] (2) | - | 0.0017 (0.0113) | 0, 0.0000 | 0.00 / 0.43 | 0.001 |
| car control, NCLT, map control_kitti00_lm_test2 | count | 1,542 / 2,799 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.13] (0) | - | 0.0000 (0.0058) | 0, 0.0000 | 0.00 / 0.86 | 0.001 |
| car control, NCLT, map control_kitti00_lm_test2 | lead | 1,542 / 2,799 | 0.008 [0.005, 0.011] | 0.0088 / 0.0083, 2.2 / 4.0 | 0.07 [0.01, 0.25] (2) | - | 0.0004 (0.0078) | 0, 0.0000 | 0.00 / 0.43 | 0.001 |
| car control, MulRan Sejong, map ours_u_DCC01 | count | 2,044 / 1,824 | 0.000 [0.000, 0.002] | nan / nan, nan / nan | 0.00 [0.00, 0.20] (0) | - | 0.0000 (0.0078) | 0, 0.0000 | 0.00 / 0.59 | 0.001 |
| car control, MulRan Sejong, map ours_u_DCC01 | lead | 2,044 / 1,824 | 0.007 [0.004, 0.012] | 0.0027 / 0.012, 1.5 / 4.1 | 0.00 [0.00, 0.20] (0) | - | 0.0000 (0.0113) | 0, 0.0000 | 0.00 / 0.45 | 0.001 |
| joint map without the own map, k13 | count | 509 / 3,000 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.10] (0) | - | 0.0000 (0.0079) | 0, 0.0000 | 0.00 / 0.69 | 0.001 |
| joint map without the own map, k13 | lead | 509 / 3,000 | 0.013 [0.010, 0.018] | 0.18 / 0.12, 3.0 / 3.9 | 0.06 [0.01, 0.20] (2) | - | 0.0007 (0.0039) | 0, 0.0000 | 0.00 / 0.41 | 0.001 |
| joint map without the own map, n0526 | count | 3,549 / 3,000 | 0.120 [0.109, 0.133] | 0.055 / 0.022, 2.7 / 2.8 | 1.25 [0.89, 1.70] (39) | 0.00 [0.00, 1.09] (0) | 0.0083 (0.0073) | 1, 0.0003 | 0.44 / 0.17 | 0.0018 |
| joint map without the own map, n0526 | lead | 3,549 / 3,000 | 0.126 [0.114, 0.138] | 0.56 / 0.25, 2.1 / 2.4 | 1.31 [0.94, 1.77] (41) | 0.00 [0.00, 1.09] (0) | 0.0110 (0.0085) | 1, 0.0003 | 0.31 / 0.25 | 0.0014 |
| joint map without the own map, t_dcc02 | count | 2,044 / 5,000 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.07] (0) | - | 0.0000 (0.0078) | 0, 0.0000 | 0.00 / 0.49 | 0.001 |
| joint map without the own map, t_dcc02 | lead | 2,044 / 5,000 | 0.015 [0.012, 0.019] | 0.0025 / 0.001, 2.2 / 4.1 | 0.02 [0.00, 0.11] (1) | - | 0.0002 (0.0113) | 0, 0.0000 | 0.00 / 0.45 | 0.001 |
| joint map without the own map, t_kitti00 | count | 944 / 5,000 | 0.000 [0.000, 0.001] | nan / nan, nan / nan | 0.00 [0.00, 0.07] (0) | - | 0.0000 (0.0042) | 0, 0.0000 | 0.00 / 0.80 | 0.001 |
| joint map without the own map, t_kitti00 | lead | 944 / 5,000 | 0.032 [0.027, 0.037] | 0.0085 / 0.001, 2.1 / 3.4 | 0.05 [0.01, 0.15] (3) | - | 0.0006 (0.0095) | 0, 0.0000 | 0.00 / 0.31 | 0.001 |
| joint map without the own map, t_nclt0204 | count | 3,549 / 5,000 | 0.055 [0.049, 0.061] | 0.98 / 0.25, 2.3 / 2.8 | 0.48 [0.31, 0.71] (25) | 0.00 [0.00, 0.65] (0) | 0.0040 (0.0073) | 1, 0.0002 | 0.00 / 0.53 | 0.001 |
| joint map without the own map, t_nclt0204 | lead | 3,549 / 5,000 | 0.076 [0.069, 0.083] | 0.14 / 0.19, 1.9 / 2.4 | 0.56 [0.37, 0.80] (29) | 0.00 [0.00, 0.65] (0) | 0.0044 (0.0085) | 2, 0.0004 | 0.00 / 0.18 | 0.001 |

Pooled over maps (single test passes; expected n x eps if views stood for queries):

| Line | n | S >= 2 (expected) | S >= 3 (expected) | G >= 2 | G >= 3 |
|---|---|---|---|---|---|
| car control: KITTI global loc. | 7,135 | 1 (71) | 0 (7.1) | 4 | 0 |
| car outside the map: KITTI global loc. | 4,120 | 10 (41) | 0 (4.1) | 6 | 1 |
| car control: KITTI loop closure | 1,718 | 1 (17) | 0 (1.7) | 4 | 0 |
| car outside the map: KITTI loop closure | 12,164 | 85 (122) | 5 (12.2) | 32 | 3 |
| car control: MulRan loop closure | 2,145 | 0 (21) | 0 (2.1) | 3 | 0 |
| car outside the map: MulRan loop closure | 10,196 | 24 (102) | 1 (10.2) | 24 | 3 |
| car control: MulRan across sessions | 815 | 0 (8) | 0 (0.8) | 3 | 0 |
| car outside the map: MulRan across sessions | 233 | 0 (2) | 0 (0.2) | 0 | 0 |
| car control: NCLT | 2,799 | 0 (28) | 0 (2.8) | 1 | 0 |
| car outside the map: NCLT | 203 | 1 (2) | 0 (0.2) | 2 | 0 |
| car control: MulRan Sejong | 2,146 | 0 (21) | 0 (2.1) | 0 | 0 |
| Road Trip city route (Glen Shields), > 200 m | 10,066 | 94 (101) | 19 (10.1) | 82 | 15 |
| Road Trip farm drives on the freeway map, > 200 m | 5,448 | 0 (54) | 0 (5.4) | 0 | 0 |
| joint maps without the own map, development (k13, n0526) | 6,000 | 25 (60) | 1 (6.0) | 35 | 1 |
| joint maps without the own map, test (kitti00, dcc02, nclt0204) | 15,000 | 20 (150) | 1 (15.0) | 26 | 2 |

Weights by landmark count (city route; weights = query share / view share in 20 bins of the landmark count; only the
landmark count enters, no score):

Landmarks per view 10 / 50 / 90 %: 454 / 595 / 820; per query: 414 / 632 / 816; effective number of weighted views 2617 of 3196.

| Statistics | level count / lead | m count / lead (weighted: effective) | false at 1e-2 / 1e-3 / 1e-4 |
|---|---|---|---|
| unweighted | 35.3 / 21.6 | 314 / 317 | 42 / 9 / 1 |
| weighted | 34.9 / 21.1 | 259 / 253 | 46 / 10 / 1 |

**Reading.** On the one line where queries come from the same city as the map (city route, development area), views
and queries agree above u in share and excess law (p 0.25-0.86). In the far tail the single tests pass more often
on queries than on views (count 1.9 eps, lead 1.5 eps at 1e-3; lead 1.43 times at the 99.9 % value, interval
[0.85, 2.26]). The tail contamination distance is 0.27-0.31 (bins of 9-94 queries; noisy), which gives eps / (1 - d) = 1.4e-3.
This is not a bound (proof 2026-12-25): d from bins is a lower bound of d_mix, the theorem is for rank p-values of
independent data, and the measured 1.5-1.9e-3 lie above it. Queries of another kind (another city, control,
farm on the freeway, distractor parts of joint maps) lie below the views (count 0-7 % above u, lead 1-13 %; at the
views' 99 % value mostly 0-0.4 times the views; d_mix tail 0 on most): there the rule is conservative. Exception
among them: KITTI loop-closure control queries on the 02 block map, lead 1.24 [0.46, 2.68] times at 99 % (6 queries). Two sets lie between: KITTI 02 queries outside the map (count 1.35 times the views at
99 %) and the NCLT joint queries (1.25-1.31 times at 99 %). Weights by landmark count move nothing (the counts of
views and queries match: median 595 against 632).

## 6. Effective multiplicity

**What the papers ask.** desolneux2000meaningful Def. 3 (p. 13): number of false alarms = number of tests x tail
probability; with many dependent tests, the expectation is what is bounded (p. 12). moisan2004probabilistic p. 12: a
null that ignores how the candidates were made is not valid.

**What was computed** (`diag.py mult`). How many hypotheses one query tests: the vote ranks the poses of the whole
map, 50 are kept and 5 are count-checked. The map views run through the same vote, the same 50 and the same 5, so P
is the tail of the best of the 5 at a wrong place: the search over the map is inside the null and no factor for the
number of hypotheses is needed. The tests that remain are one per query. Per line: expected n x eps; count test alone,
lead alone, both; P(lead | count); places (distinct true places, links < 50 m) and the design effect of the count
passes at 1e-2 (block-bootstrap variance over drives / binomial variance).

| Line | n | drives | expected n eps | count test alone k (rate / eps) | lead alone k | both k | P(lead passes | count passes) | count passes at 1e-2: k, places, design effect |
|---|---|---|---|---|---|---|---|---|
| car control: KITTI global loc. | 7,135 | 5 | 7.1 | 0 (0.00) | 0 | 0 | nan | 1, 1, nan |
| car outside the map: KITTI global loc. | 4,120 | 4 | 4.1 | 0 (0.00) | 0 | 0 | nan | 10, 2, 9.4 |
| car control: KITTI loop closure | 1,718 | 5 | 1.7 | 0 (0.00) | 0 | 0 | nan | 1, 1, nan |
| car outside the map: KITTI loop closure | 12,164 | 5 | 12.2 | 5 (0.41) | 3 | 0 | 0.00 | 85, 13, 4.5 |
| car control: MulRan loop closure | 2,145 | 5 | 2.1 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| car outside the map: MulRan loop closure | 10,196 | 5 | 10.2 | 1 (0.10) | 3 | 1 | 1.00 | 24, 5, 17.6 |
| car control: MulRan across sessions | 815 | 2 | 0.8 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| car outside the map: MulRan across sessions | 233 | 1 | 0.2 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| car control: NCLT | 2,799 | 6 | 2.8 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| car outside the map: NCLT | 203 | 4 | 0.2 | 0 (0.00) | 0 | 0 | nan | 1, 1, nan |
| car control: MulRan Sejong | 2,146 | 2 | 2.1 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| Road Trip city route (Glen Shields), > 200 m | 10,066 | 11 | 10.1 | 19 (1.89) | 15 | 9 | 0.47 | 94, 21, 6.5 |
| Road Trip farm drives on the freeway map, > 200 m | 5,448 | 3 | 5.4 | 0 (0.00) | 0 | 0 | nan | 0, 0, nan |
| joint maps without the own map, development (k13, n0526) | 6,000 | 2 | 6.0 | 1 (0.17) | 1 | 0 | 0.00 | 25, 13, nan |
| joint maps without the own map, test (kitti00, dcc02, nclt0204) | 15,000 | 3 | 15.0 | 1 (0.07) | 2 | 0 | 0.00 | 20, 10, 13.5 |
| **all** | 80,188 | | 80.2 | 27 (0.34) | 24 | 10 | 0.37 | |

Hard out-of-map queries (statistics A) at 1e-3:

| Set | n | count alone | lead alone | both |
|---|---|---|---|---|
| kgl | 2,000 | 0 | 2 | 0 |
| klc | 2,000 | 1 | 6 | 0 |
| mlc | 2,000 | 2 | 11 | 2 |
| mxs | 2,000 | 0 | 1 | 0 |
| nclt | 2,000 | 5 | 6 | 4 |
| sejong | 2,000 | 0 | 0 | 0 |
| rt_farm | 1,000 | 0 | 0 | 0 |
| rt_short | 1,000 | 0 | 1 | 0 |
| rt_l0806 | 1,000 | 5 | 1 | 1 |
| rt_l1204 | 1,000 | 0 | 1 | 0 |
| rt_l0718 | 1,000 | 0 | 1 | 0 |
| **all** | 17,000 | 13 (0.76 eps) | 30 (1.76 eps) | 7 (0.41 eps) |

**Why 80,188 out-of-map queries at 1e-3 give 10 false answers and not 80.**
1. Most of the queries are of another kind than the map views (control queries, farm drives, joint distractors):
   for them a single test passes at 0-0.4 eps (section 5). The views stand for wrong places of the same map, which
   look more like the map than other cities do.
2. The two tests are dependent but not equal: P(lead passes | count passes) = 0.37 pooled (0.47 on the city route),
   so the joint rate is 0.4-0.5 times the single-test rate, not its square and not equal to it.
3. The single tests are not below eps everywhere: on the city route the count test alone is at 1.9 eps, on the hard
   queries the lead alone at 1.76 eps (MulRan loop closure 5.5 eps). The joint rule holds because of point 2.
4. Dependence between queries does not change the expected count, only its spread: false answers come in places
   (city route: 94 count passes at 1e-2 in 21 places; design effect 6.5), so the effective number of independent
   out-of-map queries is several times smaller than n, and the intervals of calibration.md that treat scans as
   independent are too narrow. Proof 2026-12-25: the 6.5 is for count passes at 1e-2 over drives. For the false
   answers, with the design effect by places (sum of size^2 / sum of size), the factor on the city route is 1.6 at
   1e-3 (design effect 2.6), 2.7 at 1e-2 (7.4) and 5.3 at 0.1 (28); per line: [proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md)
   section 3.

## 7. Other items of ATTENTION section 7

### 7.1 False share among answers (sier2027safevpr)

| Set | row | queries | answers | found | false | FDR [exact 95 %] |
|---|---|---|---|---|---|---|
| KITTI global loc. | ours_uf | 7,135 | 2,466 | 2,466 | 0 | 0.00e-3 [0.00, 1.49] |
| KITTI loop closure | ours_uf | 17,135 | 2,958 | 2,958 | 0 | 0.00e-3 [0.00, 1.25] |
| MulRan loop closure | ours_uf | 21,421 | 9,918 | 9,890 | 1 | 0.10e-3 [0.00, 0.56] |
| MulRan across sessions | ours_uf | 8,140 | 6,308 | 2,886 | 0 | 0.00e-3 [0.00, 0.58] |
| NCLT | ours_uf | 27,970 | 21,126 | 20,858 | 0 | 0.00e-3 [0.00, 0.17] |
| MulRan Sejong | ours_uf | 18,235 | 11,521 | 9,579 | 0 | 0.00e-3 [0.00, 0.32] |
| KITTI global loc. | ours_ufa | 7,135 | 2,723 | 2,709 | 0 | 0.00e-3 [0.00, 1.35] |
| KITTI loop closure | ours_ufa | 17,135 | 3,298 | 3,282 | 1 | 0.30e-3 [0.01, 1.69] |
| MulRan loop closure | ours_ufa | 21,421 | 10,178 | 10,057 | 0 | 0.00e-3 [0.00, 0.36] |
| MulRan across sessions | ours_ufa | 8,140 | 6,349 | 2,861 | 0 | 0.00e-3 [0.00, 0.58] |
| NCLT | ours_ufa | 27,970 | 23,672 | 22,105 | 0 | 0.00e-3 [0.00, 0.16] |
| MulRan Sejong | ours_ufa | 18,235 | 12,520 | 10,413 | 0 | 0.00e-3 [0.00, 0.29] |
| rt_farm_map (opposite) | ours_uf | 24 | 24 | 24 | 0 | 0.00e-3 [0.00, 142.47] |
| rt_farm_map (same) | ours_uf | 17,261 | 13,688 | 13,688 | 0 | 0.00e-3 [0.00, 0.27] |
| rt_glen_map (opposite) | ours_uf | 7,797 | 2,613 | 2,612 | 1 | 0.38e-3 [0.01, 2.13] |
| rt_glen_map (same) | ours_uf | 28,348 | 20,534 | 20,520 | 8 | 0.39e-3 [0.17, 0.77] |
| rt_l0718_map (same) | ours_uf | 11,189 | 10,512 | 9,108 | 0 | 0.00e-3 [0.00, 0.35] |
| rt_l0806_map (opposite) | ours_uf | 48 | 48 | 44 | 0 | 0.00e-3 [0.00, 73.97] |
| rt_l0806_map (same) | ours_uf | 9,510 | 9,464 | 8,311 | 0 | 0.00e-3 [0.00, 0.39] |
| rt_l1204_map (opposite) | ours_uf | 1 | 1 | 1 | 0 | 0.00e-3 [0.00, 975.00] |
| rt_l1204_map (same) | ours_uf | 7,626 | 4,849 | 4,849 | 0 | 0.00e-3 [0.00, 0.76] |
| rt_short_map (opposite) | ours_uf | 1,545 | 630 | 628 | 1 | 1.59e-3 [0.04, 8.81] |
| rt_short_map (same) | ours_uf | 1,343 | 775 | 775 | 0 | 0.00e-3 [0.00, 4.75] |

The false share among answers is at most 0.39e-3 per set and direction, except the short road against the map
direction (1 of 630, 1.6e-3 [0.04, 8.8]). (Road Trip numbers per direction as required; farm control rows not
judged.)

### 7.2 Gain of the lead over the count alone (sattler2016large p. 1584)

| Set | row | count only | lead only | count and lead |
|---|---|---|---|---|
| KITTI global loc. | ours_uf | 2,466 / 0 | 2,531 / 1 | 2,466 / 0 |
| KITTI loop closure | ours_uf | 2,970 / 6 | 3,053 / 4 | 2,958 / 0 |
| MulRan loop closure | ours_uf | 9,908 / 1 | 10,085 / 3 | 9,890 / 1 |
| MulRan across sessions | ours_uf | 2,949 / 0 | 3,030 / 0 | 2,886 / 0 |
| NCLT | ours_uf | 21,238 / 3 | 21,572 / 0 | 20,858 / 0 |
| MulRan Sejong | ours_uf | 9,582 / 0 | 13,211 / 0 | 9,579 / 0 |
| KITTI global loc. | ours_ufa | 2,709 / 5 | 2,807 / 0 | 2,709 / 0 |
| KITTI loop closure | ours_ufa | 3,298 / 13 | 3,505 / 3 | 3,282 / 1 |
| MulRan loop closure | ours_ufa | 10,077 / 0 | 10,295 / 0 | 10,057 / 0 |
| MulRan across sessions | ours_ufa | 2,911 / 0 | 3,118 / 0 | 2,861 / 0 |
| NCLT | ours_ufa | 22,363 / 1 | 22,741 / 0 | 22,105 / 0 |
| MulRan Sejong | ours_ufa | 10,418 / 0 | 13,747 / 2 | 10,413 / 0 |
| rt_farm_map (opposite) | ours_uf | 24 / 0 | 24 / 0 | 24 / 0 |
| rt_farm_map (same) | ours_uf | 13,698 / 0 | 15,496 / 0 | 13,688 / 0 |
| rt_glen_map (opposite) | ours_uf | 2,618 / 4 | 2,635 / 6 | 2,612 / 1 |
| rt_glen_map (same) | ours_uf | 20,530 / 15 | 20,592 / 12 | 20,520 / 8 |
| rt_l0718_map (same) | ours_uf | 9,108 / 0 | 9,146 / 0 | 9,108 / 0 |
| rt_l0806_map (opposite) | ours_uf | 44 / 0 | 44 / 0 | 44 / 0 |
| rt_l0806_map (same) | ours_uf | 8,311 / 0 | 8,329 / 0 | 8,311 / 0 |
| rt_l1204_map (opposite) | ours_uf | 1 / 0 | 1 / 0 | 1 / 0 |
| rt_l1204_map (same) | ours_uf | 4,849 / 0 | 4,992 / 0 | 4,849 / 0 |
| rt_short_map (opposite) | ours_uf | 633 / 1 | 637 / 7 | 628 / 1 |
| rt_short_map (same) | ours_uf | 775 / 0 | 776 / 1 | 775 / 0 |

Single scan: the lead removes 6 of 6 count-only false answers on KITTI loop closure, 3 of 3 on NCLT, 10 of 19 on the
city route, at a price of 0-0.5 % of the found answers (MulRan across sessions -2.1 %, NCLT -1.8 %). Accumulated: 5 of
5 on KITTI global localisation, 12 of 13 on KITTI loop closure. The lead test alone would give more answers and more
false ones (city route 18, short road 8).

### 7.3 Density bias of the map null (zaffar2024estimation)

Views per 30 m disc around each view; share of the views above u per third of the density; level with weights
1 / density (each map place counts once; weighted 90 % value, weighted mean excess, Kish effective m):

| Map | V | views per 30 m disc 10 / 50 / 90 % | share above u by density third (low / mid / high), count | lead | Spearman(density, count) | level count: plain / weighted 1/density | level lead: plain / weighted |
|---|---|---|---|---|---|---|---|
| rt_glen_map | 3,196 | 37 / 49 / 53 | 0.120 / 0.099 / 0.079 | 0.105 / 0.095 / 0.098 | -0.06 | 35.3 / 36.7 | 21.6 / 22.0 |
| rt_farm_map | 4,178 | 21 / 26 / 39 | 0.068 / 0.128 / 0.078 | 0.051 / 0.118 / 0.103 | -0.06 | 99.6 / 99.9 | 47.3 / 46.9 |
| rt_l0718_map | 5,927 | 17 / 23 / 28 | 0.107 / 0.115 / 0.076 | 0.116 / 0.097 / 0.089 | -0.15 | 106.3 / 105.6 | 48.2 / 47.3 |
| rt_l0806_map | 3,523 | 24 / 35 / 49 | 0.140 / 0.102 / 0.069 | 0.115 / 0.094 / 0.089 | -0.07 | 61.7 / 70.3 | 23.0 / 23.3 |
| rt_l1204_map | 4,042 | 22 / 36 / 42 | 0.107 / 0.110 / 0.084 | 0.108 / 0.123 / 0.074 | 0.15 | 57.2 / 57.4 | 24.5 / 24.6 |
| rt_short_map | 800 | 21 / 25 / 28 | 0.119 / 0.152 / 0.055 | 0.139 / 0.095 / 0.072 | -0.11 | 61.1 / 61.5 | 28.5 / 30.9 |
| rt_farm_control | 19,390 | 17 / 20 / 26 | 0.013 / 0.133 / 0.073 | 0.055 / 0.114 / 0.091 | -0.04 | 97.3 / 97.4 | 47.9 / 47.9 |
| kgl_u_00 | 944 | 23 / 26 / 48 | 0.082 / 0.057 / 0.139 | 0.067 / 0.115 / 0.106 | 0.11 | 85.1 / 88.0 | 24.7 / 24.5 |
| kgl_u_02 | 1,482 | 23 / 25 / 28 | 0.124 / 0.107 / 0.077 | 0.106 / 0.114 / 0.076 | -0.14 | 53.7 / 54.6 | 22.9 / 22.9 |
| ours_u_DCC01 | 2,044 | 27 / 73 / 103 | 0.060 / 0.028 / 0.205 | 0.061 / 0.085 / 0.150 | 0.31 | 52.5 / 51.8 | 28.1 / 27.4 |
| ours_u_Riverside01 | 2,338 | 38 / 43 / 53 | 0.091 / 0.152 / 0.048 | 0.124 / 0.097 / 0.079 | -0.13 | 48.7 / 49.3 | 30.6 / 30.4 |
| ours_u_Sejong01 | 8,997 | 21 / 23 / 26 | 0.074 / 0.144 / 0.061 | 0.085 / 0.127 / 0.071 | -0.17 | 51.2 / 51.5 | 20.5 / 20.5 |
| lm_test2 | 3,549 | 31 / 61 / 106 | 0.121 / 0.099 / 0.078 | 0.110 / 0.086 / 0.085 | -0.10 | 27.0 / 28.4 | 16.1 / 16.6 |

The tail is not concentrated in dense regions (Spearman of density and count -0.17 to 0.31); weighting by
1 / density moves the level by at most 2.9 counts (count; KITTI 00 map) and 2.4 counts (lead), except loop 2025-08-06 (count
61.7 to 70.3: its heavy tail comes from sparse parts of the map).

### 7.4 Reliability plot (cai2022stun)

Set rate against measured rate: calibration.md figure `figures/calibration/calibration_check.png` (exists; not
repeated).

### 7.5 Tail of the object count (third test F)

Views of the 11 maps with stored object counts (`map_null/src_f3`; own maps and all blocks of KITTI 08 and MulRan
DCC03). Shape of o_view: Var/mean^2 0.61 / 0.83 / 1.01, xi -0.31 / -0.20 / 0.00 (10 / 50 / 90 % over the maps), no
xi interval above 0 (table rows "object" in `shape.md`): the object tail is light. But F assumes S and O independent at
wrong places:

| Map | V | Spearman(b, o) | views F >= 3.7 | views S, G >= 3 | views S, G >= 3 and F >= 3.7 | views F >= 3 (expected V eps) |
|---|---|---|---|---|---|---|
| kgl_u_00 | 944 | 0.38 | 0 | 0 | 0 | 1 (0.9) |
| kgl_u_02 | 1,482 | -0.09 | 0 | 0 | 0 | 0 (1.5) |
| kgl_u_05 | 299 | 0.09 | 1 | 0 | 0 | 1 (0.3) |
| kgl_u_06 | 262 | 0.68 | 1 | 1 | 1 | 1 (0.3) |
| kgl_u_08 | 357 | 0.02 | 0 | 0 | 0 | 0 (0.4) |
| ours_u_08 | 1,297 | -0.05 | 0 | 0 | 0 | 1 (1.3) |
| ours_u_DCC01 | 2,044 | 0.34 | 1 | 0 | 0 | 4 (2.0) |
| ours_u_DCC03 | 1,956 | 0.32 | 0 | 0 | 0 | 9 (2.0) |
| ours_u_Riverside01 | 2,338 | 0.22 | 0 | 0 | 0 | 1 (2.3) |
| ours_u_Sejong01 | 8,997 | 0.37 | 3 | 0 | 0 | 23 (9.0) |
| lm_test2 | 3,549 | 0.00 | 11 | 8 | 7 | 18 (3.5) |
| **all** | 23,525 | | 17 | 9 | 8 | 59 (23.5) |

S and O are positively correlated on the car maps (Spearman up to 0.68, 6 of 11 above 0.2 (proof 2026-12-25); fp_audit.md measured
-0.04 on the city route). In-sample, F >= 3 passes 59 views against 23.5 expected (2.5 times; Sejong 23 against 9,
DCC03 9 against 2; 16.6 expected when the object evidence is permuted between the views of a map, so 3.5 times,
proof 2026-12-25): **the Fisher level of F alone is anti-conservative.** F is a third test after S and G, so this does
not raise the false-answer rate of the rule; it means the level 3.7 is not a rate. On NCLT 7 of 3,549 views pass all
three tests (2.0 eps): F does not repair the NCLT map.

## Not run (need new runs)

- McNemar paired test against each baseline (ferrarini2020exploring): needs the per-query rows of every baseline on
  the same queries; not loaded here.
- Pasche et al. interval construction (upper end of a confidence interval for the extrapolated quantile) as an
  alternative level: a design change, not a measurement; only its input (xi interval per map) is here.
- Leave-one-view-out statistics with the 30 m neighbours of the view removed as well: needs the raw map-only files
  per view. With the own view alone left out (proof 2026-12-25) the pooled rates rise slightly: lead alone 1.33-1.85
  eps (in-sample 1.18-1.77), both tests 0.00-0.31 eps (accumulated 0.13 against 0.10). The in-sample rates are
  slightly too low, not conservative.
- Hard queries with the third test F: needs the object count of the 17,000 hard queries (a GPU re-run of each query).
- Tail checks of the accumulated Road Trip maps and of joint maps of the final engine: no stored map-only run.
- Key and vote ablations, baselines, truth checks and run-time items of ATTENTION section 7: outside the decision
  rule; not part of this brief.
- Number of hypotheses scored by the vote per query (cells voted): not stored in the rows; the argument of section 6
  does not need it.
