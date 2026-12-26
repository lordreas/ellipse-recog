# Map-size study with statistics a robot can have (2026-12-26; open item M23)

Question: the accept thresholds of the final design come from the view statistics of a map. In the map-size study
(own map joined with distractor parts up to 1,000 km, [f_forests_scale.md](f_forests_scale.md)) the stored rows use
the statistics of the query's home map. A robot does not know which part of a joint map is home. What happens with
statistics that a robot can compute?

Answer:
- **Rule 1, statistics of the whole joint map: unusable as built.** No false answer, but the found answers fall to
  0-6 at 316 km and 0 at 1,000 km on all three test sets (0-1 from 30 km on NCLT). At 316 and 1,000 km its count thresholds are
  168-723 (home map 27-85). Cause: the joint maps hold the same physical places several times at coordinates tens of km apart
  (Boreas drives of one route, Argoverse 2 logs of one area, mirrored copies of them). The map-only step counts these
  true revisits as wrong places beyond 30 m. A real map would hold a revisit at one place.
- **Rule 2, statistics of the part that holds the answer: 1 false answer with two tests, 0 with three tests.** The
  one wrong answer (NCLT 2012-02-04 at 1,000 km, 40.2 m from the truth, in the home part) is removed by F. Found
  answers stay within -10 / +53 of the stored rule at every size; on NCLT rule 2 finds more (770 against 721 at
  1,000 km, two tests), because the home part's thresholds fall when the joint map grows.
- **Rule 3, the stored rule (home-map statistics): reproduced row for row** (27 of 27 in-map rows, two and three
  tests; out-of-map rows 0 as stored).
- Out-of-map answers (maps without the own map): 0 with every rule at every size (two tests; see section 2 for
  three tests).
- No rule gives a distractor answer. Every answer of rule 2 lies in the home part.

## 1. Terms

- **Two tests, three tests (+ F), map-only step, found / near / wrong / distractor / out-of-map, development /
  test, joint map at step j<km>**: as in [f_forests_scale.md](f_forests_scale.md) section 1. Test sets: KITTI 00,
  MulRan DCC02, NCLT 2012-02-04 (1,000 queries each). Development: k13 (KITTI 13), n0526 (NCLT 2012-05-26).
- **Part**: one block of the joint map: the own map, or one distractor part of the plan (a mirrored copy is a part
  of its own).
- **theta / delta / o-level**: the count, the lead and the object count at which the tail model reaches 1e-3
  (`map_statistics.level`); raw units (counts). theta and delta are the two tests; F combines the count and object
  evidence, so the o-level is only a guide.
- **Rule 1 (joint map)**: thresholds from a uniform random sample of the views of the whole joint map:
  n1 = min(all views, max(home views, 2,000)) views (KITTI 00 2,000, DCC02 2,044, NCLT 3,549; k13 2,000, n0526
  3,549), seed 20261226.
- **Rule 2 (answered part)**: thresholds of each part from a random sample of min(views of the part, 300) of its
  views (seed [20261226, part index]). A query is decided with the thresholds of the part that holds the map
  keyframe nearest (horizontal) to the answered pose. The robot knows this after the vote, without the truth. A
  part with fewer than 20 views gives no answer (`MIN_VIEWS`; no part had fewer than 24).
- **Rule 3 (home map)**: the stored rule; statistics of the own map alone (map-only files of f_forests_scale.md).
- Rules 1 and 2 were fixed in the brief before any result was seen. Nothing was tuned.

## 2. Method

- **Views run against the whole joint map.** Every sampled view of every part runs as a query against the joint
  map of its step, with the lookup of the stored runs (`inplace:fmt=none,sub=1,quota=256`, cell cap 256, member
  room 65,536, list of 50, the method of the query set's data set) and the unchanged `map_null.run_views` (30 m
  exclusion, first 5 hypotheses, object count). Views with fewer than 10 landmarks are not sampled (run_views skips
  them). Union of the two samples: 2,755 (KITTI 00, 10 km) to 50,004 views per map (NCLT, 1,000 km); 13-44 ms per view on the shared
  GPU.
- **Re-scoring.** The engine output per query (count, lead, pick, pose, object count) is stored for every in-map
  step (runs of f_forests_scale.md), so no query ran again. The three rules decide the same rows.
- **Out-of-map steps** (xj10 ... xj1,000 of the test sets; x10, x30, x100 of the development sets): the stored runs
  of the final design (`_fin`; distractor parts only). They hold no object count, so only the two tests are decided;
  F can only remove answers, so the three-test count is at most the two-test count (0). Rule 1 uses the sample of the
  joint map of the same size without the own part's views; rule 2 the part of the answer. These views ran against
  the joint map with the own part, not against the out-of-map map (the out-of-map maps are not on disk); a stated
  approximation.
- **Part boundaries.** Read from the parts' landmark files in the order of the union; per map the keyframe count
  equals the joint map's and the first keyframe of every part lies at its placed position (error below 1e-3 m).
- **Joint maps**: the maps of f_forests_scale.md (T9 copies for KITTI 00 and DCC02 at all sizes and NCLT up to
  316 km, the stored map for NCLT at 1,000 km). Development: the study's 10 / 30 / 100 km maps; n0526 at 1,000 km
  uses the NCLT test set's 1,000 km map (same own map, same statistics).

## 3. Checks

- **Map-only step through the new code path**: the own map of KITTI 00 run with the lookup above and the sampled
  views loader (all 944 views): per view the 50 counts, b, l and o equal the stored file of f_forests_scale.md
  exactly.
- **Rule 3**: two-test and three-test entries equal `scale_f.json` of f_forests_scale.md on all 27 in-map rows
  (15 test, 12 development). Out-of-map: 0 answers on every step, as stored (scale_lookup.md 13.2, 13.3).
- No answered query lacks an object count.

## 4. Test sets

Entries: found / near / wrong / distractor of 1,000 queries; km = distractor road added to the own map. At the own
map (0 km) the three rules are the same (one part).

Two tests:

| Set | km | home map (rule 3) | joint map (rule 1) | answered part (rule 2) |
|---|---|---|---|---|
| KITTI 00 | 0 | 560 / 0 / 0 / 0 | = | = |
| KITTI 00 | 10 | 556 / 0 / 0 / 0 | 562 / 0 / 0 / 0 | 550 / 0 / 0 / 0 |
| KITTI 00 | 30 | 553 / 0 / 0 / 0 | 97 / 0 / 0 / 0 | 543 / 0 / 0 / 0 |
| KITTI 00 | 100 | 548 / 0 / 0 / 0 | 504 / 0 / 0 / 0 | 546 / 0 / 0 / 0 |
| KITTI 00 | 316 | 542 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 545 / 0 / 0 / 0 |
| KITTI 00 | 1,000 | 529 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 536 / 0 / 0 / 0 |
| MulRan DCC02 | 0 | 208 / 668 / 0 / 0 | = | = |
| MulRan DCC02 | 10 | 211 / 663 / 0 / 0 | 173 / 582 / 0 / 0 | 205 / 645 / 0 / 0 |
| MulRan DCC02 | 30 | 209 / 654 / 0 / 0 | 170 / 579 / 0 / 0 | 209 / 660 / 0 / 0 |
| MulRan DCC02 | 100 | 208 / 643 / 0 / 0 | 9 / 280 / 0 / 0 | 210 / 646 / 0 / 0 |
| MulRan DCC02 | 316 | 206 / 618 / 0 / 0 | 6 / 189 / 0 / 0 | 209 / 627 / 0 / 0 |
| MulRan DCC02 | 1,000 | 188 / 556 / 0 / 0 | 0 / 0 / 0 / 0 | 188 / 557 / 0 / 0 |
| NCLT 2012-02-04 | 0 | 874 / 1 / 0 / 0 | = | = |
| NCLT 2012-02-04 | 10 | 873 / 1 / 0 / 0 | 426 / 0 / 0 / 0 | 889 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 30 | 863 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 880 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 100 | 851 / 1 / 0 / 0 | 1 / 0 / 0 / 0 | 874 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 316 | 816 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 853 / 2 / 0 / 0 |
| NCLT 2012-02-04 | 1,000 | 721 / 2 / 0 / 0 | 0 / 0 / 0 / 0 | 770 / 4 / **1** / 0 |

Three tests (+ F):

| Set | km | home map (rule 3) | joint map (rule 1) | answered part (rule 2) |
|---|---|---|---|---|
| KITTI 00 | 0 | 560 / 0 / 0 / 0 | = | = |
| KITTI 00 | 10 | 556 / 0 / 0 / 0 | 562 / 0 / 0 / 0 | 550 / 0 / 0 / 0 |
| KITTI 00 | 30 | 553 / 0 / 0 / 0 | 97 / 0 / 0 / 0 | 543 / 0 / 0 / 0 |
| KITTI 00 | 100 | 548 / 0 / 0 / 0 | 504 / 0 / 0 / 0 | 546 / 0 / 0 / 0 |
| KITTI 00 | 316 | 542 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 545 / 0 / 0 / 0 |
| KITTI 00 | 1,000 | 529 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 536 / 0 / 0 / 0 |
| MulRan DCC02 | 0 | 208 / 662 / 0 / 0 | = | = |
| MulRan DCC02 | 10 | 211 / 659 / 0 / 0 | 173 / 582 / 0 / 0 | 205 / 640 / 0 / 0 |
| MulRan DCC02 | 30 | 208 / 649 / 0 / 0 | 170 / 579 / 0 / 0 | 208 / 654 / 0 / 0 |
| MulRan DCC02 | 100 | 208 / 640 / 0 / 0 | 9 / 280 / 0 / 0 | 210 / 645 / 0 / 0 |
| MulRan DCC02 | 316 | 206 / 618 / 0 / 0 | 6 / 189 / 0 / 0 | 209 / 624 / 0 / 0 |
| MulRan DCC02 | 1,000 | 188 / 556 / 0 / 0 | 0 / 0 / 0 / 0 | 188 / 557 / 0 / 0 |
| NCLT 2012-02-04 | 0 | 863 / 1 / 0 / 0 | = | = |
| NCLT 2012-02-04 | 10 | 861 / 1 / 0 / 0 | 408 / 0 / 0 / 0 | 876 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 30 | 851 / 1 / 0 / 0 | 0 / 0 / 0 / 0 | 878 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 100 | 839 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 870 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 316 | 804 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 851 / 1 / 0 / 0 |
| NCLT 2012-02-04 | 1,000 | 713 / 2 / 0 / 0 | 0 / 0 / 0 / 0 | 766 / 4 / 0 / 0 |

Out-of-map answers (1,000 queries per step, two tests): 0 with rules 1, 2 and 3 at 10, 30, 100, 316 and 1,000 km on
all three test sets.

- **The false answer of rule 2**: NCLT 2012-02-04 at 1,000 km, frame 17714 (0.3 m from the map drive), answer 40.2 m
  from the truth, in the home part. s = 21.50, g = 15.75, S = 3.49, G = 3.77; object count -0.375, F = 2.53 < 3.7:
  refused with three tests. The home part's thresholds in the joint map (theta 19.2, delta 12.3) lie below the home
  map's (27.0, 16.1); the stored rule refuses this query. Rate: 1 wrong of 15,000 two-test queries over the 15 test
  steps with rule 2; 0 with three tests.
- **Rule 2 against rule 3**: KITTI 00 -10 to +7 found; DCC02 -6 to +3 found; NCLT +16 to +49 found (two tests), +15 to
  +53 (three tests). Queries refused by rule 2 that rule 3 answers: at most 24 per step (DCC02 at 10 km; 25 with
  three tests), 0 on NCLT.
- **Rule 1**: no false answer. Found answers: KITTI 00 562 / 97 / 504 at 10 / 30 / 100 km; DCC02 173 / 170 /
  9; NCLT 426 / 0 / 1; 0 at 316 km and 1,000 km on every test set except DCC02 at 316 km (6).

## 5. Development sets

Same entries; development data. Two tests, then three tests (rule 3 / rule 1 / rule 2):

| Set | km | two tests: rule 3 / rule 1 / rule 2 | three tests: rule 3 / rule 1 / rule 2 |
|---|---|---|---|
| k13 | 0 | 444 / 0 / 0 / 0 (all rules) | 444 / 0 / 0 / 0 (all rules) |
| k13 | 10 | 429 / 0 / 0 / 0; 429 / 0 / 0 / 0; 429 / 0 / 0 / 0 | 429; 429; 429 (0 / 0 / 0 each) |
| k13 | 30 | 425 / 0 / 0 / 0; 0 / 0 / 0 / 0; 424 / 0 / 0 / 0 | 425; 0; 424 (0 / 0 / 0 each) |
| k13 | 100 | 418 / 0 / 0 / 0; 0 / 0 / 0 / 0; 418 / 0 / 0 / 0 | 418; 0; 418 (0 / 0 / 0 each) |
| n0526 | 0 | 778 / 0 / 0 / 0 (all rules) | 759 / 0 / 0 / 0 (all rules) |
| n0526 | 10 | 758 / 0 / 0 / 0; 89 / 0 / 0 / 0; 770 / 0 / 0 / 0 | 738; 86; 752 (0 / 0 / 0 each) |
| n0526 | 30 | 736 / 0 / 0 / 0; 0 / 0 / 0 / 0; 745 / 0 / 0 / 0 | 716; 0; 741 (0 / 0 / 0 each) |
| n0526 | 100 | 691 / 0 / 0 / 0; 0 / 0 / 0 / 0; 713 / 0 / 0 / 0 | 671; 0; 694 (0 / 0 / 0 each) |
| n0526 | 1,000 (test set's map) | 525 / 0 / 0 / 0; 0 / 0 / 0 / 0; 587 / 0 / 0 / 0 | 510; 0; 578 (0 / 0 / 0 each) |

Out-of-map steps x10, x30, x100 of k13 and n0526: 0 answers with every rule (two tests).

## 6. Thresholds (raw units, counts)

theta / delta / o-level. Rule 3 is the same at every size (home map: KITTI 00 85.1 / 24.7 / 13.6; DCC02 52.5 / 28.1 /
16.4; NCLT 27.0 / 16.1 / 10.3; k13 53.9 / 29.0 / 11.5; n0526 = NCLT map).

| Set | km | rule 1 (joint map) | rule 2, home part | rule 2, all parts: theta min / median / max (parts) |
|---|---|---|---|---|
| KITTI 00 | 10 | 71.8 / 21.8 / 12.2 | 100.5 / 31.6 / 13.6 | 24.8 / 39.7 / 100.5 (4) |
| KITTI 00 | 30 | 210.5 / 185.7 / 66.5 | 104.3 / 34.7 / 12.9 | 9.6 / 34.6 / 341.5 (23) |
| KITTI 00 | 100 | 133.6 / 95.7 / 30.1 | 91.0 / 32.9 / 7.7 | 8.2 / 43.8 / 317.7 (36) |
| KITTI 00 | 316 | 299.8 / 308.3 / 89.2 | 53.1 / 33.4 / 7.6 | 8.4 / 53.3 / 379.1 (88) |
| KITTI 00 | 1,000 | 423.6 / 414.4 / 141.3 | 36.9 / 23.1 / 7.7 | 7.5 / 149.4 / 946.4 (163) |
| MulRan DCC02 | 10 | 71.5 / 21.8 / 14.4 | 56.6 / 34.1 / 19.8 | 28.0 / 42.5 / 97.5 (4) |
| MulRan DCC02 | 30 | 72.1 / 37.2 / 15.6 | 51.6 / 26.3 / 16.3 | 8.5 / 48.2 / 128.4 (18) |
| MulRan DCC02 | 100 | 155.2 / 126.3 / 39.5 | 50.4 / 28.9 / 15.3 | 9.6 / 50.4 / 397.2 (35) |
| MulRan DCC02 | 316 | 173.5 / 129.1 / 41.5 | 48.9 / 26.7 / 17.9 | 8.0 / 49.6 / 638.7 (103) |
| MulRan DCC02 | 1,000 | 722.8 / 714.1 / 184.0 | 52.0 / 33.1 / 16.2 | 8.7 / 102.8 / 935.6 (194) |
| NCLT 2012-02-04 | 10 | 62.3 / 21.8 / 10.3 | 25.7 / 11.1 / 8.8 | 10.5 / 33.8 / 86.6 (5) |
| NCLT 2012-02-04 | 30 | 196.4 / 177.7 / 65.3 | 23.6 / 16.8 / 9.2 | 10.1 / 34.3 / 319.2 (22) |
| NCLT 2012-02-04 | 100 | 136.4 / 96.5 / 28.8 | 22.5 / 15.2 / 11.2 | 11.5 / 41.6 / 335.9 (34) |
| NCLT 2012-02-04 | 316 | 168.6 / 128.7 / 37.3 | 20.8 / 14.1 / 7.3 | 11.9 / 53.4 / 438.6 (95) |
| NCLT 2012-02-04 | 1,000 | 422.6 / 420.9 / 157.4 | 19.2 / 12.3 / 7.4 | 10.6 / 121.0 / 915.1 (189) |
| k13 | 10 | 55.7 / 25.3 / 14.9 | 54.7 / 30.2 / 13.0 | 26.4 / 54.7 / 61.3 (3) |
| k13 | 30 | 370.2 / 333.1 / 137.2 | 55.0 / 32.9 / 10.7 | 11.5 / 41.2 / 318.4 (7) |
| k13 | 100 | 628.8 / 193.8 / 157.9 | 57.9 / 36.0 / 12.4 | 57.9 / 192.5 / 819.4 (22) |
| n0526 | 10 | 78.8 / 26.5 / 14.7 | 25.6 / 16.1 / 9.3 | 25.6 / 46.0 / 88.6 (4) |
| n0526 | 30 | 457.5 / 472.4 / 130.7 | 21.9 / 17.2 / 11.1 | 12.4 / 91.6 / 619.9 (9) |
| n0526 | 100 | 657.6 / 280.8 / 187.3 | 24.2 / 13.8 / 9.4 | 24.2 / 209.1 / 767.4 (24) |
| n0526 | 1,000 | 422.6 / 420.9 / 157.4 | 19.2 / 12.3 / 7.4 | 10.6 / 121.0 / 915.1 (189) |

- The home part's thresholds in the joint map fall with size on KITTI 00 (theta 100.5 to 36.9) and NCLT (25.7 to
  19.2); on DCC02 they stay at 49-57. The direction is the one of map_null.md section 8: distractor hypotheses fill
  the 5 candidates of a home view and push out the home look-alikes.
- **Why rule 1 rises** (diagnosis, no rule change): at 1,000 km, of the rule-1 views whose wrong-place count lies
  above the home theta, 80 of 126 (KITTI 00), 162 of 242 (DCC02) and 320 of 560 (NCLT) pick a place in another part
  of the same source data set, within 15 m of one of its keyframes. Examples: views of Boreas 2021-08-05 pick
  Boreas 2020-11-26 at counts 185-204, 64 km away in the joint map (KITTI 00, 30 km); views of Argoverse 2 PAO-001
  pick PAO-003 (and the mirrored copies each other) at counts 429-508 (KITTI 00, 1,000 km). These are the same
  streets driven twice, placed far apart. Without the views of such picks the 90 % value of b at 1,000 km falls from
  44.3 to 28.1 (KITTI 00), 68.6 to 25.8 (DCC02), 43.8 to 26.0 (NCLT).

## 7. Limits

- Rule 1 is not tested on a joint map in which every place appears once. The joint maps of the study repeat places
  across parts (section 6); in a real map a revisit lies at its own coordinates and the 30 m exclusion would drop it.
  So rule 1's loss of answers here is mostly an effect of the map construction, not of the statistic. Rule 1 with a
  deduplicated sample was not run (it would be a rule chosen after the results).
- Rule 2 inherits the same effect in the distractor parts (their thresholds reach 900); it does not affect the home
  part, where all answers lie.
- 15,000 test queries cannot resolve a false-answer rate of 1e-4: rule 2 with two tests gives 1 of 15,000 (95 %
  upper bound about 3.7e-4); with three tests 0 of 15,000. The queries of the steps are the same 1,000 per set.
- Samples: 300 views per part for rule 2 (fewer for parts with fewer views; smallest 24), n1 views for rule 1. The
  sampling spread of the thresholds was not measured (one seed).
- Out-of-map steps: two tests only, and with statistics of views run against the joint map with the own part
  (section 2).
- Not run: the side rows listed in f_forests_scale.md section 6 (n0526 at 300 km, other quotas, accumulated rows);
  run times (shared machine).

## 8. Files

- Scripts: `scripts/proof/scale_stats.py` (plan, null, table), chain `scripts/proof/scale_stats_chain.sh`.
- Outputs: `data/work/demos/scale_stats/scale_stats.json` (rows and thresholds), logs in
  `data/work/demos/scale_stats/logs/`. Samples and map-only files (1.5 GB):
  `/media/leonard/T9/ellipse-recog/scale_stats/`.
