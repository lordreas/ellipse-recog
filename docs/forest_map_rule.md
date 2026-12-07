# Forest rows under the frozen map-null rule (2026-12-07)

Question of the lead: does the frozen map-null rule (docs/map_null.md, "Freeze"), with the engine and count rule of
the unified method U, remove the wrong answers of our forest rows, and how many found answers stay? Branch
`baseline-scale` with `map-null` (ee3a1ef) merged. Code: [forest_mapnull.py](../scripts/baseline_scale/forest_mapnull.py)
(map build, map-only step, queries), [forest_mapnull_table.py](../scripts/baseline_scale/forest_mapnull_table.py)
(tables, all rows copied by code from the stored per-query files), [forest_mapnull_all.sh](../scripts/baseline_scale/forest_mapnull_all.sh).
Outputs: `data/work/demos/baseline_scale/forest_mapnull/` (per-query jsonl, map statistics, `forest_map_rule.md`).

**Answer.** Yes. Row A has 0 wrong places (beyond 15 m) and 0 answers beyond 5 m on every pair, and it finds more
than the stored rows: Wild-Places Venman 5,566 found (2 m, 5 deg) of 5,583 test queries against 5,552; DigiForests
784 of 1,441 against 451. No value of the rule or of the count rule was changed (the 0.3 m count radius works in the
forest). Under the 1 m limit of the stored rows, row A has 18 (Wild-Places) and 34 (DigiForests) answers outside the
limit; all of them are at the right place (horizontal error at most 0.39 m and 0.50 m), the error is the height.
Row B (U's own object extractor on the raw Wild-Places submaps instead of the TreeLoc++ trees) finds 487 and has 1
wrong place at the edge of the rule: in this forest the tree observations are the landmark that works.

## 1. How the stored forest rows were made

- **Wild-Places Venman** (`forest/results/rel_tuned_<pair>.csv`, docs/demo_status.md D3): landmarks = the tree
  observations of TreeLoc++ (stem positions of each frame in its levelled frame; levelling from the stem axes, no
  ground truth; export `frames/rel`). Map = the trees of all frames of the map session in the world, merged (0.4 m,
  at least 2 frames). Engine = the forest stand-in `scripts/forest/vote_engine.py` (VoteFirst of `ours_vote`, planar
  vote) with `configs/forest/d3_tuned.toml`: count radius 0.3 m, acceptance line count >= 18 (slope 0), both set on
  the tune pair q04_m03; the pose by the 3-D fit. Limit: 1 m and 5 deg in 3D against the truth plus the constant
  session offset; "wrong" = answered and outside that limit.
- **DigiForests** (`forest/results/dfa_<plot>_x_frozen.csv`, D2): landmarks = the generic object extractor of the
  Boreas pipeline with the "trunks" values on each scan, levelled from its own ground and then from thin vertical
  clusters (no ground truth). Engine = `core.Engine` with the gravity vote; decision = the line count >= 6.5 + 0.5 N,
  frozen on plot M1. Limit 1 m and 5 deg in 3D; "wrong" = answered and outside the limit.
- So the 34 and 14 "wrong" of the stored rows are answers outside the 1 m limit. None of them is beyond 15 m; in
  form (b) below the stored rows have 0 wrong places and 16 / 2 near answers.

## 2. Row A

- Landmarks: the same per-frame landmarks as the stored rows (TreeLoc++ trees; DigiForests generic objects), one tree
  or object = one landmark of type "objects" (no top-view corners).
- Engine and count rule: U with objects only (`ours_uo_car` of `configs/lidar_benchmarks/unified.toml`: triples with
  the gravity vote, list of 50 hypotheses, test2 at 0.3 m, pick b among 5 candidates). The map is built by U's own map
  builder (its frozen merge values) from the per-frame landmarks and the levelled-frame poses (ground truth, map
  builder only), handed over through its landmark cache.
- Decision: the frozen map-null rule. Map-only step on each map (every keyframe view as a query, list of 50,
  hypotheses within 30 m dropped, first 5, tail above the 90% value, predictive tail, eps = 1e-3 for count and lead,
  fewer than 20 views = no answer). Code of `scripts/lidar_benchmarks/map_null.py` (`run_views`, `file_rule`,
  `tail_model`, `tail_p`), not changed.
- Split, named before any result: development Wild-Places q04_m03 and DigiForests C1 2023-10 -> 2023-03 (the
  development pairs of the baselines); test: the other 11 Venman pairs and C1 2024-07, D2 2023-10, D2 2024-07,
  M2 2023-10, M2 2024-07 (all against 2023-03). The development pairs ran first (pipeline check: 537 / 537 and
  325 / 328 found, 0 wrong); the test pairs ran once.
- No sensor-level value was needed: the frozen 0.3 m count radius gives levels of theta 14.0-15.2 / delta 7.4-8.5
  on the Venman maps and 6.2-13.2 / 4.9-11.1 on the DigiForests maps.

## 3. Results

Form (a), the papers' rule: positives = queries with a map frame within 5 m (the in-map flag of our rows); true by
place (within 5 m horizontally) / by pose (2 m, 5 deg) (answers on positives A, answers beyond 5 m W). Form (b), all
queries: found (2 m, 5 deg) / near / wrong (beyond 15 m); "found 1 m" = the limit of the stored rows. R100 = recall at
100% precision with the row's score (row A: min(S, G); stored rows: count or score; baselines: inliers or similarity)
in form (a) / (b). Baselines: the thresholds of their development pairs (docs/baseline_scale.md section 2).

Wild-Places Venman, 11 test pairs (5,583 queries, 5,520 positives):

| Row | (a) place / pose (A, W) | (b) found / near / wrong | found 1 m | R100 (a) / (b) % |
|---|---|---|---|---|
| Ours, stored row | 5,507 / 5,491 (5,507, 0) | 5,552 / 16 / 0 | 5,534 | 99.8 / 99.4 |
| **Ours, row A: U + map-null rule** | 5,519 / 5,503 (5,519, 0) | 5,566 / 16 / 0 | 5,564 | 100.0 / 99.7 |
| Ours, row B: U extractor on raw submaps + map-null rule (section 4) | 488 / 487 (489, 1) | 487 / 1 / 1 | 467 | 8.8 / 8.7 |
| BEVPlace++ | 41 / 41 (41, 0) | 41 / 0 / 0 | 41 | 20.8 / 14.4 |
| Scan Context | 98 / 80 (124, 26) | 80 / 19 / 25 | 53 | 0.4 / 0.3 |
| TreeLoc++ first answer | 5,263 / 5,237 (5,517, 254) | 5,290 / 35 / 258 | 5,278 | 93.8 / 92.7 |

DigiForests across sessions, 5 test sessions (1,441 queries, 1,243 positives):

| Row | (a) place / pose (A, W) | (b) found / near / wrong | found 1 m | R100 (a) / (b) % |
|---|---|---|---|---|
| Ours, stored row | 427 / 425 (427, 0) | 451 / 2 / 0 | 437 | 24.9 / 26.0 |
| **Ours, row A: U + map-null rule** | 708 / 699 (708, 0) | 784 / 9 / 0 | 759 | 79.7 / 74.0 |
| BEVPlace++ | 253 / 227 (253, 0) | 227 / 26 / 0 | 227 | 38.1 / 27.6 |
| Scan Context | 2 / 2 (2, 0) | 2 / 0 / 0 | 0 | 1.3 / 1.0 |

Development pairs (not in the totals): Venman q04_m03 stored 537 / 0 / 0, row A 537 / 0 / 0; DigiForests C1 2023-10
stored 325 / 2 / 0, row A 325 / 3 / 0 (found / near / wrong).

Per test pair, row A (found / near / wrong): Venman 475 / 5 / 0, 475 / 5 / 0, 474 / 6 / 0 (queries of V-01 against
V-02, V-03, V-04), every other pair all found (465, 465, 465, 558, 558, 558, 537, 536 of 537). DigiForests C1 2024-07
53 / 0 / 0 (of 294 queries), D2 2023-10 377 / 1 / 0 (404), D2 2024-07 225 / 8 / 0 (302), M2 2023-10 79 / 0 / 0
(249), M2 2024-07 50 / 0 / 0 (192).

- Wrong places: row A 0 on every pair, both data sets (form b and W of form a). The stored rows also have 0 beyond
  15 m; TreeLoc++ has 258 and Scan Context 25.
- Outside the 1 m limit of the stored rows: row A 18 of 5,582 answers on Venman (horizontal error 0.03-0.36 m,
  height error 1.9-4.5 m; the V-01 queries) and 34 of 793 on DigiForests (horizontal at most 0.31 m; 7 with a
  rotation error of 5.2-8.6 deg). Under that limit the stored rows had 34 and 16 (14 in map).
- DigiForests: row A finds 1.7 times the stored row (784 against 451) and 3.5 times BEVPlace++. The levels the maps
  give are low on D2 (theta 6.2) and higher on C1 (13.2), so C1 2024-07 keeps few answers (53 of 294).
- Time: median 39 ms per Venman query and 11 ms per DigiForests query (engine and test2; shared GPU); the map-only
  step took 130 s for the 2,409 views of V-03 and 9 s for C1 2023-03.

## 4. Row B: U's own extractor on the raw Wild-Places submaps

- Input: the raw submap of each TreeLoc++ frame (`Clouds_downsampled`, the frames of row A), levelled from its own
  ground (`forest/digiforests.level_transform`, no pose), then U's object extractor (`landmarks/objects.py`). Map
  keyframe pose = Wild-Places submap pose times the inverse levelling (map builder). Engine, count rule and map-null
  rule as row A. Only Wild-Places: on DigiForests row A already uses this extractor (with the "trunks" values).
- Extractor values, development pair q04_m03 only (labelled; no test pair was read before the choice):

| Values | Objects per submap (median) | Pick within 5 m before the rule | Answers | Found / wrong |
|---|---|---|---|---|
| U car values (frozen: max_footprint 4.0, min_extent_z 0.25, min_points 6, max_range 100) | 65 | 113 of 537 | 60 | 60 / 0 |
| "trunks" values of our DigiForests row (sensor level) | 2 | 0 | 0 (map below 20 views) | 0 / 0 |
| "stems" (sensor level: max_footprint 1.5, min_extent_z 0.5, max_range 40) | 52 | 73 | 24 | 24 / 0 |

  The frozen car values gave the most; the test pairs ran once with them.
- Test, 11 pairs (5,583 queries, 5,520 positives): form (a) 488 / 487 (489, 1); form (b) 487 / 1 / **1**; found 1 m
  467; R100 8.8 / 8.7%. Per pair 8-91 answers. The one wrong place: pair q03_m04, query 1169, 399 m from the truth,
  count s = 9.25 against the map level theta = 9.24 (S = 3.004, G = 3.35): at the edge of the rule.
- Reading: on raw submaps U's generic objects are a weak landmark (the first candidate is right for 21% of the
  development queries against 100% with the tree observations), and the map-null rule then keeps few answers, with one
  false answer at the boundary. The tree observations of TreeLoc++ (row A) are the landmark that works in this forest.
