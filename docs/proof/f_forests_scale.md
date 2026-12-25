# Forests and the map-size study with the third test F (2026-12-25)

Question: which forest rows and which rows of the map-size study (own map to 1,000 km) change when the final design
answers with three tests instead of two?

Answer: the forest rows do not change. In the map-size study F removes no false answer (there is none to remove: 0
wrong, 0 distractor and 0 out-of-map answers with two tests at every map size) and costs found or near answers on
the MulRan and NCLT sets: at most 12 found answers of 1,000 queries on the test set NCLT 2012-02-04, 0-1 found and
0-6 near answers on MulRan DCC02, none on KITTI 00. The fall-off of the found answers with map size has the same form
with and without F.

## 1. Terms

- **Two tests (frozen design until 2026-12-24)**: answer if S >= 3 and G >= 3. S = -log10 P_b(s): evidence of the
  count s of the picked hypothesis against the counts b of the map's views at wrong places; G = -log10 P_l(g): the
  same for the lead g over the best other place more than 5 m away. Tail models from the map-only step of the own
  map ([map_null.md](../map_null.md) sections 13 and 17).
- **Three tests (+ F)**: in addition F >= 3.7, F = -log10[q (1 - ln q)], q = P_b(s) P_o(o). o = object count: the
  count of the pick over the query objects only; P_o = tail model of the map views' object count at their wrong pick.
  Code: `map_statistics.decide` (two tests) and `decide_f` (three tests) in `src/ellipse_recog/core/`, unchanged.
- **Map-only step**: every view of the map runs as a query against the map; hypotheses within 30 m of the view are
  dropped; the pick of the first 5 remaining gives b, l and (new) the object count o_view.
- **Found / near / wrong**: answer within 2 m and 5 deg of the truth / other answer within 15 m / answer more than
  15 m from the truth (a false answer). **Refused**: no answer. **Distractor answer**: an answer outside the own-map
  box plus 500 m (in an added part); a false answer. **Out-of-map answer**: an answer on a map without the own map
  (steps x10 ... x1,000); every such answer is false.
- **Development / test**: forests: Venman q04_m03 and DigiForests C1 2023-10 are development; the 11 other Venman
  pairs and 5 DigiForests sessions are test. Map-size study: KITTI 13 (k13) and NCLT 2012-05-26 (n0526) are
  development; KITTI 00, MulRan DCC02 and NCLT 2012-02-04 (1,000 queries each) are test.
- **Joint map at step j<km>**: the own map plus distractor parts of about <km> km (real roads seen once, Argoverse 2
  roads, mirror images y -> -y of parts, 15 km repeated drives for KITTI), plan `baseline_scale/plan_1000.json`
  ([scale_lookup.md](../scale_lookup.md) sections 13.2, 13.3).

## 2. How the rows were made

No row could be decided offline: the stored query rows hold s, the pick and g, but no object count, and the stored
map-only files hold no object count. So every row ran again, with the original scripts and the unchanged design
(config, maps, landmarks, thresholds). Nothing under `src/` was changed.

- **Forests** (`scripts/proof/f_forest.py`): every pair again with `forest_mapnull.py`'s functions, config
  `ours_ufo_car`, the stored maps of U's map builder and the stored per-frame landmarks; the map-only step again
  (now with the object count); every query again (all 5,583 + 1,441 test queries and both development pairs).
- **Map-size study** (`scripts/proof/f_scale.py`, chain `scripts/proof/f_scale_chain.sh`): the map-only step of
  each own map again (`bench.py nullstat --design q256`); every one of the 1,000 queries of each step again
  (`bench.py run`, variant `member=65536+ccap=256`, lookup `inplace:fmt=none,sub=1,quota=256`, as `final_run.sh`);
  the engine's object count of every query is kept beside the run file.
- **Joint maps built again.** Of the joint maps of the test sets only NCLT 2012-02-04 at 1,000 km was still on disk.
  The others (KITTI 00 and MulRan DCC02: 10, 30, 100, 316, 1,000 km; NCLT 2012-02-04: 10, 30, 100, 316 km) were built
  again with `bench.py joint` from the same parts and plan, on the T9 disk (`/media/leonard/T9/ellipse-recog/
  f_forests_scale/`; the root disk has no room). The parts' engine caches were built there again by the call that
  `bench.py joint` makes (deterministic map tuple selection) and deleted after use.
- **Checks, all passed.** Forests: per view, b and l of the new map-only files equal the stored files; per query, s
  and g equal the stored rows; the two-test answers equal the stored answers on every query; o = s on every query and
  o_view = b on every view. Map-size study: b and l of the new map-only files equal the stored ones on every view;
  on every step s, g and the presence of an estimate equal the stored run on all 1,000 queries; the two-test table
  equals the stored table of scale_lookup.md 13.1-13.3 on every row. So the rebuilt joint maps give the stored
  answers. No query that passes S and G lacks an object count.
- **Not run again**: the out-of-map steps (x10 ... x1,000) and the stored distractor and wrong columns. They are 0
  with two tests at every step, and F can only remove answers, so they are 0 with three tests.
- **Run times were not measured**: the machine was shared with other agents (GPU and processor loaded); the runs
  used the shared GPU lock.

## 3. Forests

Entries: found / near / wrong / refused, all queries (form (b) of [forest_map_rule.md](../forest_map_rule.md)).

| Set | queries | two tests | three tests (+ F) | difference |
|---|---|---|---|---|
| Wild-Places Venman, 11 test pairs | 5,583 | 5,567 / 16 / 0 / 0 | 5,567 / 16 / 0 / 0 | none |
| DigiForests, 5 test sessions | 1,441 | 784 / 9 / 0 / 648 | 784 / 9 / 0 / 648 | none |
| Venman development q04_m03 | 537 | 537 / 0 / 0 / 0 | 537 / 0 / 0 / 0 | none |
| DigiForests development C1 2023-10 | 545 | 325 / 3 / 0 / 217 | 325 / 3 / 0 / 217 | none |

- Form (a) (positives within 5 m) and recall at 100 % precision are the same as before as well (same answers, same
  score min(S, G)): Venman 5,519 / 5,503 (5,519, 0), R100 100.0 / 99.7 %; DigiForests 708 / 699 (708, 0), R100
  79.7 / 74.0 % (map_null.md 13.1).
- Why: every forest landmark is an object, so the object count equals the count (o = s on all answered queries) and
  the views' object count equals their count (o_view = b on every view). Then P_o(o) = P_b(s) and F >= 3.7 holds
  whenever S >= 2.4. The smallest F of an answer is 5.5 (DigiForests M2), the smallest S 3.36. This confirms the
  derived statement of final_design_f.md section 7 by a run.
- Control queries and out-of-map lines: the forest study has none.

## 4. Map-size study, test sets

Entries: found / near / wrong / distractor of 1,000 queries; km = distractor road added to the own map.

| Set | step | km | two tests | three tests (+ F) | found lost | near lost |
|---|---|---|---|---|---|---|
| KITTI 00 | own | 0 | 560 / 0 / 0 / 0 | 560 / 0 / 0 / 0 | 0 | 0 |
| KITTI 00 | j10 | 10 | 556 / 0 / 0 / 0 | 556 / 0 / 0 / 0 | 0 | 0 |
| KITTI 00 | j30 | 30 | 553 / 0 / 0 / 0 | 553 / 0 / 0 / 0 | 0 | 0 |
| KITTI 00 | j100 | 100 | 548 / 0 / 0 / 0 | 548 / 0 / 0 / 0 | 0 | 0 |
| KITTI 00 | j316 | 316 | 542 / 0 / 0 / 0 | 542 / 0 / 0 / 0 | 0 | 0 |
| KITTI 00 | j1000 | 1,000 | 529 / 0 / 0 / 0 | 529 / 0 / 0 / 0 | 0 | 0 |
| MulRan DCC02 | own | 0 | 208 / 668 / 0 / 0 | 208 / 662 / 0 / 0 | 0 | 6 |
| MulRan DCC02 | j10 | 10 | 211 / 663 / 0 / 0 | 211 / 659 / 0 / 0 | 0 | 4 |
| MulRan DCC02 | j30 | 30 | 209 / 654 / 0 / 0 | 208 / 649 / 0 / 0 | 1 | 5 |
| MulRan DCC02 | j100 | 100 | 208 / 643 / 0 / 0 | 208 / 640 / 0 / 0 | 0 | 3 |
| MulRan DCC02 | j316 | 316 | 206 / 618 / 0 / 0 | 206 / 618 / 0 / 0 | 0 | 0 |
| MulRan DCC02 | j1000 | 1,000 | 188 / 556 / 0 / 0 | 188 / 556 / 0 / 0 | 0 | 0 |
| NCLT 2012-02-04 | own | 0 | 874 / 1 / 0 / 0 | 863 / 1 / 0 / 0 | 11 | 0 |
| NCLT 2012-02-04 | j10 | 10 | 873 / 1 / 0 / 0 | 861 / 1 / 0 / 0 | 12 | 0 |
| NCLT 2012-02-04 | j30 | 30 | 863 / 1 / 0 / 0 | 851 / 1 / 0 / 0 | 12 | 0 |
| NCLT 2012-02-04 | j100 | 100 | 851 / 1 / 0 / 0 | 839 / 0 / 0 / 0 | 12 | 1 |
| NCLT 2012-02-04 | j316 | 316 | 816 / 1 / 0 / 0 | 804 / 0 / 0 / 0 | 12 | 1 |
| NCLT 2012-02-04 | j1000 | 1,000 | 721 / 2 / 0 / 0 | 713 / 2 / 0 / 0 | 8 | 0 |

Out-of-map answers (maps without the own map, x10, x30, x100, x316, x1,000; 1,000 queries each): 0 with two tests
on every step of every set (scale_lookup.md 13.2, 13.3), so 0 with three tests.

![Found answers against map size, with and without F](figs/f_scale.png)

Figure: found answers of the three test sets against the distractor road added (logarithmic axis; the own map at
1 km), two tests (full line) and three tests (dashed). The y axis starts at 0.

- False answers: 0 wrong, 0 distractor and 0 out-of-map answers at every map size, with and without F. F has nothing
  to remove here.
- Price of F: KITTI 00 none. MulRan DCC02 at most 1 found and 6 near answers per step (none at 316 and 1,000 km).
  NCLT 2012-02-04 8-12 found answers per step (1.0-1.5 % of its found answers), as on the NCLT car rows of
  final_design_f.md section 3 (NCLT scans hold few objects). The removed answers have F 2.5-3.7 and S 3.0-4.5.
- Fall-off from the own map to 1,000 km: KITTI 00 560 -> 529 (two tests) and 560 -> 529 (three tests); MulRan DCC02
  208 -> 188 and 208 -> 188; NCLT 2012-02-04 874 -> 721 (-17.5 %) and 863 -> 713 (-17.4 %). F does not change the
  form of the curve.
- Against BEVPlace++ at 1,000 km (scale_lookup.md 13.3, paper_tables.md 9; 2 % of 1,000 queries = on-par band):
  KITTI 00 529 against 510 (on par), DCC02 188 against 202 (on par), NCLT 713 against 823 (behind, as with two
  tests).

## 5. Map-size study, development sets

Same entries; development data (used for design choices; not a test).

| Set | step | km | two tests | three tests (+ F) | found lost |
|---|---|---|---|---|---|
| k13 (KITTI 13) | own | 0 | 444 / 0 / 0 / 0 | 444 / 0 / 0 / 0 | 0 |
| k13 | 10 | 10 | 429 / 0 / 0 / 0 | 429 / 0 / 0 / 0 | 0 |
| k13 | 30 | 30 | 425 / 0 / 0 / 0 | 425 / 0 / 0 / 0 | 0 |
| k13 | 100 | 100 | 418 / 0 / 0 / 0 | 418 / 0 / 0 / 0 | 0 |
| n0526 (NCLT 2012-05-26) | own | 0 | 778 / 0 / 0 / 0 | 759 / 0 / 0 / 0 | 19 |
| n0526 | 10 | 10 | 758 / 0 / 0 / 0 | 738 / 0 / 0 / 0 | 20 |
| n0526 | 30 | 30 | 736 / 0 / 0 / 0 | 716 / 0 / 0 / 0 | 20 |
| n0526 | 100 | 100 | 691 / 0 / 0 / 0 | 671 / 0 / 0 / 0 | 20 |
| n0526 | 1,000 (test set's joint map) | 1,000 | 525 / 0 / 0 / 0 | 510 / 0 / 0 / 0 | 15 |

Out-of-map steps x10, x30, x100 of k13 and n0526: 0 answers with two tests (scale_lookup.md 13.1), so 0 with three.

## 6. Not done

- n0526 at 300 km (step m300, 616 found with two tests): its quota table is no longer on disk; not built again.
- The side rows of the map-size study that are not the final design or not its stored rows: quota 128 / 512, the
  deeper second pass, the accumulated n0526 query at map size (docs/scale_robust.md 2c), the frozen pair column,
  the 441 km repeated-route map (baselines only).
- Forest row B (U's extractor on raw Wild-Places submaps; earlier design) and the earlier forest rows.
- Run times (machine loaded, section 2).

## 7. Files

- Scripts: `scripts/proof/f_forest.py`, `scripts/proof/f_scale.py`, `scripts/proof/f_scale_chain.sh`.
- Outputs: `data/work/demos/f_forests_scale/forest/` (per-query rows, map-only files, `forest_f.json`),
  `data/work/demos/f_forests_scale/scale/` (map-only files, runs with `obj_f3.json`, `scale_f.json`, `scale_f.png`),
  logs in `data/work/demos/f_forests_scale/logs/`. Rebuilt joint maps (26 GB) and copies of the parts' landmark maps
  (5 GB): `/media/leonard/T9/ellipse-recog/f_forests_scale/` (may be deleted; rebuild with `f_scale_chain.sh b`).
- Figure: `docs/proof/figs/f_scale.png`.
