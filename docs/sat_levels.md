# Hash levels ("hash of hashes"): level 2 on the satellite map and on LiDAR (night 2026-11-24 to 2026-11-25)

Agent "levels" (brief `data/work/demos/_status/brief_levels.md`, rules `agent_rules_v5.md`). Branch `levels` (worktree
`.claude/worktrees/agent-ae1f3edfca87ad959`, from `satellite-recog` at 255b4c9). Tune part only (204 queries, single
images); no run on the report part. ORACLE = a number that uses the ground truth (diagnosis only; it never enters a
step of the method). All times were measured while other agents used the GPU ("under load").

## 1. Method

**Objects (level 1 -> object).** An object is a level-1 triple of the engine's rule (an anchor with a pair of its
`take` nearest points within the neighbourhood radius, span limits). Object rules (repeatable between query and map,
bounded per km2):

- `compact<n>`: per anchor point, the first n valid pairs in the order of the neighbour ranks (0,1), (0,2), (1,2),
  (0,3), ... (the most compact triangles); at most n objects per point;
- `all`: every level-1 triple of the pool (76,000 per km2 on the satellite map);
- `span<lo>-<hi>`: the level-1 triples whose longest side lies in [lo, hi] m.

Attributes of an object (no dependence on the pose): centroid; the three side lengths sorted (shape); the line of the
longest side (orientation modulo 180 deg); the full orientation A to B of the canonical order of `core/triples.py`
(period 360 deg) with a flag when A and B lie within 1.8 m of a swap.

**Level 2, triples of objects.** The engine's triple rule on the object centroids (each object with every pair of its
`take` nearest objects within `radius`, span limits); key = the 5-number descriptor of `core/triples.py` of the three
centroids, looked up with the engine's in-place lookup; after the lookup the three object pairs must agree in
orientation (the direction test `s2_dir` of the features work, period 180 deg, 15 deg) and shape (2.5 m aerial, 1.2 m
LiDAR). The candidates are fitted and voted on the centroids (the stages of `gpu/backend_tri.run_compact`); a group
is counted with the level-1 points at its pooled pose (aerial: the dense corner count set with directions; LiDAR: the
map objects of the reference count). Level 3 would be the same rule on level-2 objects (not built, section 7).

**Level 2, pairs of objects** (lead's request). Two objects that are neighbours (each object with each of its `take`
nearest objects at `min_dist` or more within `radius`); numbers: centroid distance, both full orientations relative to
the connecting line (period 360 deg; flip variants for flagged objects), both shapes; key (5 numbers, float32,
in-place lookup): distance, both orientations scaled to metres, both longest sides; exact tests after the lookup. A
candidate enters the engine as the triple (a, b, b) of the two centroids.

**On LiDAR** (`ours_gpu`, option `engine.extra.levels`, off when absent): objects and level-2 triples are built inside
each map keyframe view (the rule of the level-1 map tuples) and joined; the query takes its scan's objects. Modes:
`alone` (level 2 only) and `fallback` (level 2 first; if the decision refuses, the level-1 vote; the level-2 fits are
added to the tests of the level-1 decision).

Code: `src/ellipse_recog/core/levels.py` (rules, attributes, view-wise map build, LiDAR back-end, shape test),
`src/ellipse_recog/aerial/levels.py` (aerial engine of one piece, triples and pairs), `methods/ours_gpu.py` (the
option: 20 added lines), scripts `scripts/aerial/lv_*`, `scripts/limits/lv_*`.

## 2. ORACLE: how many queries have a true level-2 tuple (satellite map, 100 km2, tune, single images)

`scripts/aerial/lv_oracle.py` (triples) and `lv_oracle_pairs.py` (pairs); the map around the flight area (3.1 km2 of
inner map, counts per km2 from it), all 204 tune queries, a query corner is found again if a map corner lies within 2 m
at the true pose (the nearest, every map corner once). A level-2 tuple is TRUE if all its query objects are true (all
three corners found again and the map built the same object) and the map built the same level-2 tuple; then the tests
of the method in turn: the key within its tolerance, the attributes (orientation 15 deg, shape 2.5 m), the corner
directions (10 deg modulo 90, under the true heading). Level-1 reference: 76,000 map triples per km2; with the same
2 m rule a winning query has a median of 46 query triples with all corners found and 35 that the map also built
(`ft_funnel` of the features agent: 16 after the stop list, the tolerance and the direction test).

| Level-2 form | object rule | neighbours | map objects / km2 | map level-2 / km2 | level-2 per query | queries with >= 1 true | after key | after attributes | after directions |
|---|---|---|---|---|---|---|---|---|---|
| triples | compact1 | 8 | 4,084 | 57,089 | 852 | 9 | 9 | 9 | 4 |
| triples | compact2 | 8 | 7,678 | 68,194 | 1,002 | 24 | 24 | 18 | 13 |
| triples | compact3 | 8 | 11,051 | 65,294 | 930 | 19 | 19 | 18 | 14 |
| triples | compact2 | 16 | 7,678 | 423,827 | 6,274 | 43 | 43 | 36 | 26 |
| triples | compact3 | 16 | 11,051 | 492,203 | 7,251 | 53 | 53 | 46 | 36 |
| triples | all | 8 at >= 10 m | 75,899 | 2,069,643 | 30,880 | 91 | 91 | 77 | 69 |
| triples | span10-30 | 8 at >= 10 m | 63,186 | 1,726,353 | 25,648 | 95 | 95 | 83 | 74 |
| pairs | compact3 | 32 | 11,051 | 138,416 | 2,173 | 83 | 83 | 70 | 56 |
| pairs | compact3 | 64 | 11,051 | 342,063 | 5,259 | 95 | 95 | 87 | 77 |
| pairs | all | 8 at >= 10 m | 75,899 | 377,677 | 5,660 | 138 | 138 | 126 | 119 |
| pairs | all | 16 at >= 10 m | 75,899 | (not printed) | 11,090 | 159 | 159 | 142 | 132 |
| pairs | all | 32 at >= 10 m | 75,899 | 1,449,143 | 21,821 | 167 | 167 | 151 | 135 |

(204 queries in every row; level-2 neighbourhood radius 100 m, span 10-150 m. Without a minimum distance the 8 nearest
centroids of the dense rule `all` lie within 10 m and almost no level-2 tuple meets the span limit.) The reference
(level 1) at 100 km2 has its true group among the verified groups for 175 of 204 and found 106 (8 bins).

Reading:
- **Triples of objects need 7-9 corners found again**: with sparse objects (compact rules, 4,000-11,000 per km2) at most
  36 of 204 queries have a true level-2 triple after all tests, at 6.5 times the level-1 map size; with all level-1
  triples as objects 69-74, at 23-27 times the level-1 map size.
- **Pairs of objects need 5-6 corners**: 119 of 204 with all level-1 triples as objects and 8 neighbours at 10 m or
  more (5 times the level-1 map size), 135 with 32 neighbours (19 times). The pair form has the higher ceiling; it is
  still below the level-1 vote's 175 true groups.
- The repeatability of an object is the limit: the compact rules depend on the anchor's nearest corners, and a corner is
  found again within 2 m with 0.2-0.4 (frame dependent; 0.35-0.65 within 3 m), so a compact object is true for 1-3 of
  60-160 query objects. A level-1 triple selected by its own shape (span rule) is as repeatable as the triple itself.
- At a found radius of 3 m (the dims agent's choice) the all-triples rule gives 141 / 108 / 92 (true / attributes /
  directions) instead of 91 / 77 / 69.

## 3. The level-2 engine on the satellite map (100 km2 and 25 km2, tune)

Runs with `scripts/aerial/lv_run.py`, evaluated with `pc_eval.evaluate` (`lv_eval.py`); per-query files
`data/work/demos/aerial/results/lv-*.csv`, lists `pc-hyp[1000]-lv-*.npz`. Count: the dense corner set with the
direction test (as the reference); decision: today's rule (ratio 1.5 and the bound) with the level-2 fits as tests.
Found = 10 m and 5 deg; wrong place beyond 50 m.

| Run | map | queries | lookup candidates (median) | after the tests (= fits) | time per query (median, ms) | true group verified | found (8 / 512 bins) | wrong place | control answers |
|---|---|---|---|---|---|---|---|---|---|
| level 1 reference `pc-tune-B5km-single-dircd12k_h25` | 100 km2 | 204 | 68.2 M | 1.90 M | 325 | 175 (512 bins) | 106 / 76 | 0 | - |
| level 2 triples compact3, 8 nb., key_z 1 `lv-tune-B5km-single-c3t8z` | 100 km2 | 204 | 9.46 M | 50,241 | 561 | 8 | 0 / 1 | 0 | 0 (`-nim-c3t8z`) |
| level 1, the same 21 queries (`ft-tune-B2.5km-c64_f10n10_cd12k`, 2 m) | 25 km2 | 21 | 9.06 M | 332,542 | 58 | 9 | 8 | 0 | - |
| level 2 triples compact3, 8 nb. `lv-q-B2.5km-single-c3t8` | 25 km2 | 21 | 64.2 M | 27,150 | 1,758 | 1 | 0 | 0 | - |
| the same, key_z 1 `lv-q-B2.5km-single-c3t8z` | 25 km2 | 21 | 2.30 M | 11,269 | 848 | 2 | 0 / 2 | 0 | - |
| level 2 triples compact3, 16 nb., key_z 1 `lv-q-B2.5km-single-c3t16z` | 25 km2 | 21 | 71.6 M | 139,474 | 5,803 | 4 | 1 / 2 | 0 | - |
| level 2 pairs, all triples, 8 nb. >= 10 m `lv-q-B2.5km-single-pall8` | 25 km2 | 21 | 75.0 M | 3.00 M | 758 | 9 | 5 / 7 | 0 | - |

(key_z 1: the longest side of an object is the height of its point in the lookup, so the 5-number key of three
centroids holds two differences of that attribute; it cuts the lookup candidates 28 times at the same voting
candidates' order. The 21 queries are every 10th tune image. All times under load.)

Reading:
- **Level 2 alone with triples finds almost nothing on the satellite map**: 1 of 204 at 100 km2 (0 wrong place, 0
  control answers), as the oracle predicts (14 of 204 with a true level-2 triple after all tests).
- **The centroid key is crowded**: the centroids of compact objects of one anchor lie within metres, so the
  5-number key of three centroids is not selective. The lookup enumerates as many candidates as level 1 or more; the
  shape and orientation tests after it keep 0.5-2%. Time per query is above level 1 in every row.
- **Pairs of all level-1 triples reach the level-1 count on the 21 queries** (true group 9 / 9, found 7 / 8), but
  enumerate 75 M candidates per query at 25 km2 (8 times level 1), keep 3.0 M after the tests (9 times the level-1
  fits) and take 13 times the time. Their map holds 9.8 M pairs at 25 km2 (393,000 per km2, 5 times the level-1
  map), 0.6 GB of keys on the GPU; scaled to 2,460 km2: 970 M pairs (about 60 GB at 48 bytes per pair).

## 5. LiDAR, Glen Shields validation (523 queries; reference `ref2-gpu-gs-val`, `ours_gpu_tri_comb`)

**Identity with the option off** (rule 4): `lv-id-gs-val` (this branch, `configs/limits/limits_gs.toml`) against
`ref2-gpu-gs-val` with `scripts/limits/compare.py`: `ours_gpu_tri_comb` 523 of 523 same status and class, no group
count changed, pose difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference
8.5e-14 m. (Recomputed by the lead from the result files.)

**Map objects per keyframe view.** The LiDAR map tuples are built inside each keyframe view; objects built on the
whole map are not those a scan sees (the 8 nearest map objects of an anchor include objects the scan does not see):
on the whole map 2 of 105 sampled queries have a true level-2 triple (compact3), per view 70 of 105. So objects and
level-2 tuples are built per view and joined (`core/levels.view_levels`).

**ORACLE (LiDAR):** true level-2 tuples per query (found again within 0.8 m at the true pose; the map built the same
objects and the same tuple; then the key 0.8 m, shape 1.2 m, orientation 15 deg). Every 5th query (105) unless said:

| Level-2 form, object rule, neighbours | map objects | map level-2 tuples | queries with >= 1 true | after key, shape, orientation |
|---|---|---|---|---|
| triples, compact1, 8 | 202,297 | 3,623,080 | 48 | 48 |
| triples, compact2, 8 | 381,190 | 6,081,054 | 62 | 62 |
| triples, compact3, 8 | 556,749 | 7,931,429 | 70 | 70 |
| triples, compact3, 8, min span 10 m | 556,749 | 3,345,346 | 43 | 41 |
| triples, compact3, 8, neighbours at >= 3 m | 556,749 | 13,398,225 | 69 | 69 |
| triples, compact3, 8, all 523 queries, uncapped / first 1,024 by span / first 4,096 | 556,749 | 7,931,429 | 337 / 217 / 337 | 335 / 215 / 335 |
| pairs, compact1, 16 at >= 3 m | 202,297 | 2,050,524 | 66 | 66 |
| pairs, compact3, 16 at >= 3 m | 556,749 | 5,926,230 | 76 | 76 |
| pairs, all level-1 triples, 16 at >= 3 m | 4,181,876 | 21,774,064 | 81 | 81 |

(The level-1 map: 68,699 objects, 3,346,806 triples after the stop list; the reference finds 391 of 523.)

## 6. Levels 3 and 4 (brief step 5: not built in the engine)

Level 2 gains nowhere in found queries (sections 3-5); it gains in voting candidates on LiDAR only. So level 3 was not
built in the engine; one small ORACLE run shows what it would get (`scripts/limits/lv_oracle_l3.py`, Glen Shields
validation, every 5th query, 105 queries, per keyframe view as section 5). Level-2 objects = the level-2 triples of the
rule `compact<n>` on the level-1 object centroids; level 3 = the triple rule (8 neighbours, 4-60 m) on their
centroids; a level-3 triple is true if its three level-2 objects are true and the map built the same triple (no key
or attribute test: an upper bound).

| Level-1 objects | level-2 objects | map level-2 objects | map level-3 triples | queries with >= 1 true: level 2 | level-2 object | level 3 |
|---|---|---|---|---|---|---|
| compact3 | compact1 | 473,850 | 5,712,651 | 70 | 51 | 12 |
| compact3 | compact3 | 1,284,223 | 6,847,168 | 70 | 62 | 18 |

A level-3 triple holds 9 level-1 objects (up to 27 points); its ceiling falls from 70 to 12-18 of 105 queries. Level 4
was not counted: it needs 27 level-1 objects found again in one scan. This agrees with the user's expectation (no
gain above level 2). Files: `data/work/demos/limits/tables/lv-oracle-l3-*.csv`.
