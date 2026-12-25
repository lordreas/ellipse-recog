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

@@T_GROUP@@

Main maps (single scan, Road Trip, development; accumulated main maps in `tables.md`; the joint maps equal own maps
except KITTI 13, which is listed):

@@T_MAIN@@

Mean excess above the q value of the views (mean residual life) and threshold stability, main maps:

@@T_MRL@@

**In-sample rate of the views.** Views whose own b (l, both) passes at 1e-3 under the fit of all views of the map
(`diag.py views`; duplicates removed):

@@T_VIEWS@@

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

@@T_SENS_LINES@@

Hard out-of-map queries:

@@T_SENS_HARD@@

Found / false answers on all queries at 1e-3 and 1e-4 (the farm control rows within 200 m of the freeway are not
judged and are left out):

@@T_SENS_FOUND@@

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

@@T_RANK@@

Measured false rate per map (single scan; maps with at least 500 out-of-map queries, and every hard-query map):

@@T_MEAS@@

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

@@T_SIZE@@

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

@@T_SHIFT@@

Pooled over maps (single test passes; expected n x eps if views stood for queries):

@@T_POOLED@@

Weights by landmark count (city route; weights = query share / view share in 20 bins of the landmark count; only the
landmark count enters, no score):

@@T_WEIGHTS@@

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

@@T_MULT@@

@@T_MULT_HARD@@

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

@@T_FDR@@

The false share among answers is at most 0.39e-3 per set and direction, except the short road against the map
direction (1 of 630, 1.6e-3 [0.04, 8.8]). (Road Trip numbers per direction as required; farm control rows not
judged.)

### 7.2 Gain of the lead over the count alone (sattler2016large p. 1584)

@@T_LEAD@@

Single scan: the lead removes 6 of 6 count-only false answers on KITTI loop closure, 3 of 3 on NCLT, 10 of 19 on the
city route, at a price of 0-0.5 % of the found answers (MulRan across sessions -2.1 %, NCLT -1.8 %). Accumulated: 5 of
5 on KITTI global localisation, 12 of 13 on KITTI loop closure. The lead test alone would give more answers and more
false ones (city route 18, short road 8).

### 7.3 Density bias of the map null (zaffar2024estimation)

Views per 30 m disc around each view; share of the views above u per third of the density; level with weights
1 / density (each map place counts once; weighted 90 % value, weighted mean excess, Kish effective m):

@@T_DENS@@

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

@@T_F@@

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
