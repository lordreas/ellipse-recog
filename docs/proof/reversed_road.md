# Reversed-road answers: why they pass, and a test that refuses them (2026-12-27)

Branch `exp/reversed-road`. Experiment only: no change under `src/`, no threshold changed, nothing enters `devel`.
Development data only (`kb/results/01_protocol.md` tables 4, 5): MulRan Riverside01 -> 03, NCLT 2012-05-26 -> 2012-01-15
and the Road Trip city route. No test set was run or read. Nothing under `/mnt/ugnas/Datasets/helipr/` was read.

Commands (outputs in `/media/leonard/T9/ellipse-recog/reversed_road/`):

```
scripts/proof/reversed_road.py probe --set S --kind own|ctl [--var V --val X] [--tilt AXIS:DEG --form lm|scan] --tag T
scripts/proof/reversed_road.py views --set S --kind own|ctl [--var V --val X] --tag T   # map-only step with the hook
scripts/proof/reversed_road.py views --wd <Road Trip map folder> --tag default
scripts/proof/reversed_road.py table                                                   # -> table.json (reads truth)
```

`rt_city(mode)` in the same script evaluates the stored 50-hypothesis rows of the hard city-route test
(`hard_city/{single,acc}_all`, docs/proof/hard_city_route.md) offline.

## 1. Terms

- **Final design**: single scan `ours_uf`; answer if S >= 3, G >= 3 and F >= 3.7 with the map's own view statistics
  (`kb/results/00_method.md` 7).
- **s, S**: excess count of the count check (query landmarks with a map landmark within 0.3 m at the pose, minus the
  mean of the 8 moved copies) and S = -log10 of its tail probability among the map's views. **G**: the same for the
  lead over the best other place more than 5 m away. **u_b**: the start of the count tail (90 % value of the views'
  best wrong-place excess).
- **Map views, map-only step**: every map keyframe runs as a query against its own map; hypotheses within 30 m of
  the keyframe are dropped.
- **Reversed-road answer**: an answer more than 15 m from the truth whose heading differs from the true heading by
  more than 150 deg.
- **Turned twin** of a pose P: an engine hypothesis (one of the 50) whose heading differs from P by 180 +- 20 deg,
  that lies within 6 m of P's heading line and more than 5 m from P. If the answer is a reversed road, the true place
  is a turned twin of it. 6 m is the shift of the moved copies, 5 m the other-place distance of the design; 20 deg
  is two heading bins of the vote (new, hand-set).
- **Direction**: same / opposite: the query heading against the nearest map keyframe, less / more than 90 deg.
- **Found / near / wrong / refused / control**: as in docs/proof/sensitivity.md section 1.
- **Sample**: the 1,000 own queries (seed 20261226) and all control queries of the tilt test (531 MulRan against
  DCC01, 564 NCLT against KITTI 00).

## 2. The cases

### 2.1 MulRan Riverside03 against Riverside01 (in-map)

Measured with the probe (the query runs unchanged; a hook keeps the 5 candidates and computes the tests). The default
run equals the stored rows: found / near / wrong / refused 264 / 162 / 0 / 574, 0 control answers (MulRan) and
789 / 0 / 0 / 211, 0 (NCLT), as docs/proof/sensitivity.md section 5.

- **Riverside03 drives the route in the opposite direction to the map drive**: 988 of the 1,000 sampled queries are
  "opposite"; the heading of the nearest Riverside01 pose differs by more than 90 deg for 97.7 % of all 5,451
  Riverside03 poses. Every found answer of this development pair is an opposite-direction answer.
- The pick is a reversed road for 150 of the 1,000 queries (NCLT: 16, all with S < 1.3). 8 of the 150 reach S >= 3;
  none passes G at the default.
- The 5 known queries (5747, 5750, 5757, 5760, 978) and 5754, 973, 5769 have the same form. The answer lies
  38-65 m behind the query on the same road (1.5-5 m to the side), heading turned by 180 deg, i.e. in the heading
  of the map drive. The place: a straight road with two long rows of closely spaced landmarks (railings, walls),
  mostly top-view corners (5760: 105 of 130 landmarks).
- **The reversed pose fits the query better than the true pose.** The true place is always a candidate (2nd or 3rd)
  and always a turned twin of the pick. Count within 0.3 m, reversed against true candidate: 5760 70 / 41, 5747
  51 / 28, 5750 56 / 37, 5757 59 / 35, 978 58 / 35. After a local re-fit of both poses on the landmarks (nearest
  neighbours, 10 rounds, gates 1.5 -> 0.3 m): 67 / 45, 51 / 30, 56 / 40, 59 / 36, 54 / 43. So the advantage is not
  a poor pose of the true candidate. Excess s, reversed / true: 68.3 / 40.4, 50.9 / 27.3, 55.5 / 36.3, 57.5 / 34.6,
  57.1 / 33.9.
- The 8 moved copies do not remove this support: the copies shift along the map axes and turn in place; none is
  the 180 deg turn plus a shift of 40-60 m along the road.
- The supporting landmarks of the reversed answers lie behind the query (share ahead 0.04-0.16). This is not a
  sign of a wrong answer: the MulRan scan sees mostly behind (found answers: median share ahead 0.39) and the map
  views at these places are as one-sided (views' share ahead: 1 % value 0.08, smallest 0.03).
- **Why S and G accept it in the perturbed runs.** At the default G is 1.6-2.8 because the true place is the
  competitor. In the 31 wrong answers of the 27 perturbed MulRan cells (section 4), the reversed pick passes G (3.0-5.4) in
  two ways: (a) the true place stays strong (twin s 27-41) but the lead creeps just above the lead level (5760 in 25
  cells, G 3.0-3.5); (b) the perturbation weakens the true place (twin s 15-23, or no twin among the 50: 5747 under
  tilt, 5750 at pitch 10 deg), so the lead grows to 3.3-5.4.
- **Why the map's view statistics do not cover it.** A view is a set of map landmarks seen from the map drive. It
  fits its own place with 97-99 % of its landmarks (`docs/map_null.md` 2); its own place is excluded, and its turned
  twin is a wrong place that only the map's own symmetry supports. Measured on Riverside01: the own-place twin of the
  views has s <= 23.4 (median 6.0, present among the 50 hypotheses for 18 % of the views); the views' twin s is at
  most 0.32 of their own-place s. Only 10 % of the map landmarks within 40 m of the centre of the 5760 reversal have a
  map landmark within 0.3 m of their point reflection (46 % within 0.6 m; 1-2 % for centres moved 10 or 20 m). A real
  query driven the other way fits its true place with only 23-50 % of its landmarks and the reversed pose with as
  many or more. So the views never produce "a wrong place that beats a true place", which is what G is asked to judge
  for these queries. The cause of the better fit of the reversed pose was not found: no radial offset of the matched
  pairs (map minus query, along the sensor ray: mean -0.01 to +0.02 m at the picks of found and reversed answers).

### 2.2 Road Trip city route (out of map)

- Hard test (30 m hole around the truth, docs/proof/hard_city_route.md): 5 of the 6 accumulated false answers kept by
  F are reversed roads, 76-154 m along the road, all same-direction queries. Re-evaluated here from the stored rows:
  the same 3 single and 6 accumulated false answers. **None of them has a turned twin among the 50 hypotheses outside
  the hole**: the twin is the true place, which the construction removes.
- Cut map (docs/proof/cut_map.md): RT 200 m, 2025-01-08-10-59 / 1736352543813782, accumulated, 179 m, 180 deg, F 6.38;
  the true place is cut from the map. Not re-run here (Road Trip accumulated path); by construction it has no twin in
  the map either. The other kept answer (516 m, 105 deg) is not a reversed road.
- So on the Road Trip the reversed road is an out-of-map look-alike: the accumulated 60 m window, turned by 180 deg,
  fits the same road elsewhere, and nothing in the map competes with it.

## 3. Candidate tests

Each test runs after the final design: an answer that passes S, G, F is refused if the test fires.

- **A(L): twin above the count tail.** Refuse if the best turned twin among the 50 hypotheses has
  S_twin = -log10 P_b(s_twin) >= L, P_b the map's count tail. Reason: if the answer is right, its twin is a wrong
  place and should look like the map's wrong places. L = 1 is the tail start u_b (existing value); L = 2, 3 for
  comparison. **A5(L)**: the same with the twins among the first 5 candidates only (no extra count check).
- **B: twin above the map's own twin tail.** In the map-only step, record for every view the excess s of the turned
  twin of its own place (0 if there is none among its 50 hypotheses) and fit the same tail model (90 % start, Lomax
  form). Refuse if the answer's twin has -log10 P_tw(s_twin) >= 3 (eps 1e-3 of the design). Reason: a right answer's
  twin is the map's own reversal symmetry, which the views measure; a reversed answer's twin is the true place. No new
  level. **B5**: the same with first-5 twins on both sides.
- **C: one-sided support.** Share of supporting landmarks ahead of the query. Not usable (section 2.1: the views are
  as one-sided as the wrong answers; a level from the views at 1e-3 is 0.045 and refuses only 1 of the 8 default
  reversed picks with S >= 3, against 1 MulRan and 2 NCLT found answers at 0.10). Not measured further.
- **Turned-twin search on new poses** (turn by 180 deg, shift along the heading by -80..80 m, small grid): not needed.
  In all MulRan cases with a strong twin the twin is already among the 50 hypotheses; where the twin is missing
  (Road Trip, tilted 5750) the true place is not supported, so no pose search can find it. First probes also gave
  weaker twins than the engine's hypotheses (grid too coarse for the 0.3 m count radius).
- **(b) of the brief, turned and shifted views in the map statistics for S and G**: a view turned by 180 deg in place
  is the same point set (the engine is invariant to the heading), and a shifted view is another view. Views cannot
  produce the viewpoint of a query driven the other way. B is the form of (b) that works: a separate statistic of
  the map's own twins, not a change of the S and G tails.

## 4. Results

Entries: found / near / wrong / control answers. Sources: `table.json` (MulRan, NCLT) and `rt_city` (Road Trip);
all measured here. Perturbed cells: the 15 query-side and decision cells of docs/proof/sensitivity.md that gave a
wrong answer, with views and statistics of the changed engine (thresholds and twin tail from the changed map's own
views), and the 11 tilt configurations of docs/proof/tilt_test.md with a wrong answer (same map statistics).
Not run: the map-side cells (`take` 16, `min_span` 3 and 8, `max_span` 60 and 80, `stop_drop` 0.1, 0.15, 0.4), which
need rebuilt map triples in the sensitivity folder; `hash_radius` 0.4 and 0.6 (new lookup layouts there).

### 4.1 Default runs

| Set | final | A1 | A2 | A3 | A5(1) | B | B5 |
|---|---|---|---|---|---|---|---|
| MulRan own (1,000) / ctl (531) | 264 / 162 / 0 / 0 | 262 / 162 / 0 / 0 | 264 / 162 / 0 / 0 | 264 / 162 / 0 / 0 | 264 / 162 / 0 / 0 | 261 / 162 / 0 / 0 | 264 / 162 / 0 / 0 |
| NCLT own (1,000) / ctl (564) | 789 / 0 / 0 / 0 | 779 / 0 / 0 / 0 | 784 / 0 / 0 / 0 | 787 / 0 / 0 / 0 | 782 / 0 / 0 / 0 | 788 / 0 / 0 / 0 | 789 / 0 / 0 / 0 |

Road Trip city route, deployed (no hole), found / near / wrong, same direction (21,659) and opposite (2,652):

| Row | final | A1 | A2 | A3 | A5(1) | B |
|---|---|---|---|---|---|---|
| single, same | 20,201 / 1 / 0 | 20,189 / 1 / 0 | 20,201 / 1 / 0 | 20,201 / 1 / 0 | 20,191 / 1 / 0 | 20,199 / 1 / 0 |
| single, opposite | 2,230 / 0 / 0 | 2,229 / 0 / 0 | 2,230 / 0 / 0 | 2,230 / 0 / 0 | 2,230 / 0 / 0 | 2,229 / 0 / 0 |
| accumulated, same | 21,568 / 4 / 0 | 21,542 / 4 / 0 | 21,567 / 4 / 0 | 21,568 / 4 / 0 | 21,558 / 4 / 0 | not measured |
| accumulated, opposite | 2,644 / 1 / 0 | 2,642 / 1 / 0 | 2,644 / 1 / 0 | 2,644 / 1 / 0 | 2,642 / 1 / 0 | not measured |

B on the accumulated row needs accumulated map views with headings (window form); the stored ones have no heading.
Hard test (hole): every test keeps all 3 single and 6 accumulated false answers (no twin outside the hole).

### 4.2 Perturbed MulRan runs (where reversed roads get through)

Sum over the 27 perturbed cells (each 1,000 own and 531 control queries):

| | final | A1 | A2 | A3 | A5(1) | B | B5 |
|---|---|---|---|---|---|---|---|
| wrong (all reversed roads) | 31 | 8 | 20 | 31 | 8 | **6** | 30 |
| found | 5,172 | 5,153 | 5,171 | 5,172 | 5,167 | 5,137 | 5,172 |
| near | 3,998 | 3,993 | 3,998 | 3,998 | 3,994 | 3,990 | 3,998 |
| control answers | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Per group (final -> B, wrong; found lost by B): 16 sensitivity cells 18 -> 0 (found lost 0-3 per cell, 24 in all;
lm_radius 0.225 alone 3 -> 0); 11 tilt cells 13 -> 6 (found lost 0-4 per cell, 11 in all). The 6 kept by B: 5747 (landmark
tilt roll 2, roll 10, rand 10; twin s 15.5-18.5, B_twin 2.0-2.3), 978 (roll 3; twin 22.6, 2.7), 5757 (rand 10; twin
25.6, 2.98), 5750 (pitch 10; no twin). All are case (b) of section 2.1: the tilt has weakened the true place.

### 4.3 Run time

The engine's count check of the 5 candidates: median 5.8 ms (NCLT), 7.5 ms (MulRan) in these runs (shared GPU). A
and B need the count check of the twins outside the first 5: one more call of 9 poses per twin. Most queries have no
twin (median added time 0); 95 % value 12.3 ms (NCLT) and 16.5 ms (MulRan) in this unoptimised script path (separate
call, Python loops; shared GPU, other agents running). A5 and B5 add nothing (the first 5 already have s). The
map-only step needs the heading of the 50 hypotheses and one extra count call per twin; MulRan 2,338 views in 134-178 s
here, as the stored step. The map stores 12 bytes more (u, sigma, m of the twin tail).

## 5. Answer

- **Mechanism.** (1) In-map, MulRan: the query drives the map road the other way; on a straight road with long rows
  of landmarks on both sides the pose turned to the map drive's heading and moved 38-65 m along the road fits more
  query landmarks within 0.3 m than the true pose. The true place stays a turned twin among the candidates, so G
  refuses at the default and accepts when a perturbation moves the lead over 3 or weakens the true place. The map
  views cannot show this: they are exact copies of the map seen from the map drive, and their twins are weak.
  (2) Out-of-map, Road Trip accumulated: the true place is absent (hole or cut) and the turned 60 m window fits the
  same road elsewhere; no competitor exists.
- **Candidates.** B (twin tail from the map's own views, eps 1e-3, no new level) refuses 25 of the 31 perturbed
  wrong answers on MulRan, at a cost of 35 of 5,172 found answers (0.7 %) there, 3 of 264 (1.1 %) MulRan default,
  1 of 789 (0.1 %) NCLT default, 3 of 22,431 single-scan city-route found answers; control answers stay 0. A1 refuses
  23 of 31 and loses 19 / 2 / 10 / 13 (and 28 accumulated city-route). A2, A3, A5, B5 refuse few or none. C does not
  separate.
- **Limits, plainly.** No candidate refuses an out-of-map reversed road (the Road Trip cases): a twin test needs the
  true place in the map. B does not refuse the in-map case when the true place has become weak (6 of 31). The
  default runs have no reversed wrong answer, so the gain is only visible in perturbed runs; all 31 come from 6
  queries of one road (frames 973-978 and 5747-5769 of Riverside03), one place. The count of 25 refused is 25 runs of
  essentially one place, not 25 independent events. B's twin definition has one new hand-set value (180 +- 20 deg).
- **Recommendation.** Do not adopt now. If a fix for the in-map reversed road is wanted, B is the principled one (it
  only adds a map statistic of the same kind as S and G and uses the design's eps). Cost of adoption: the map-only
  step must run again for every map (stored map-only files have no hypothesis headings; single-scan and accumulated
  views), every stored query row must be decided again with the twin count of the hypotheses outside the first 5
  (the stored rows keep 5 hypotheses only, so every query must run again), and the accumulated city-route row was not
  measured. It does not touch the out-of-map reversed answers, which are the ones the Road Trip shows.

## 6. What was measured and what was taken from documents

- Measured here: all numbers of sections 2.1, 3 (C), 4 and the Road Trip re-evaluation of 2.2 (from the stored
  hard-test rows, re-decided; counts equal to docs/proof/hard_city_route.md).
- Taken from documents: the sensitivity and tilt cells with wrong answers (docs/proof/sensitivity.md 5.3,
  docs/proof/tilt_test.md 5.7; reproduced here: 18 + 13 wrong answers, the same queries); the cut-map case
  (docs/proof/cut_map.md); view fit 97-99 % and query fit 23-50 % (`docs/map_null.md` 2).
- Not run: KITTI development sequence (block maps need a rebuild), NCLT 2012-08-20, the map-side sensitivity cells,
  the Road Trip short road, the accumulated query on MulRan and NCLT.
