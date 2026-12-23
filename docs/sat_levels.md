# Hash levels ("hash of hashes"): level 2 on the satellite map and on LiDAR (night 2026-11-24 to 2026-11-25)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "levels" (brief `data/work/demos/_status/brief_levels.md`, rules `agent_rules_v5.md`). Branch `levels` (worktree
`.claude/worktrees/agent-ae1f3edfca87ad959`, from `satellite-recog` at 255b4c9). Tune part only (204 queries, single
images); no run on the report part. ORACLE = a number that uses the ground truth (diagnosis only; it never enters a
step of the method). All times were measured while other agents used the GPU ("under load").

## 0. Summary

- **Level 2 = tuples of triangle objects** (an object is a level-1 triple: centroid, shape, orientation), built on
  the object centroids with the engine's own tuple rule; key on the centroid geometry, the object attributes tested
  after the lookup; the engine's fit, vote and count unchanged (`core/levels.py`, `aerial/levels.py`, option
  `engine.extra.levels` of `ours_gpu`, off by default; LiDAR identity 523 of 523 for both reference methods).
- **Satellite map (tune, 204 single images): level 2 does not help.** ORACLE ceiling of level-2 triples 14-74 queries
  (level-1 vote: 175 true groups at 100 km2); level-2 alone finds 1 / 2 / 1 at 100 / 625 / 2,460 km2 (0 wrong place,
  0 control answers) with 7 times fewer lookup and 38-52 times fewer voting candidates than level 1; with the level-1
  fallback the found count is level 1's (106 / 73 / 54) and every query pays the level-2 time on top (0.9 / 13 / 47 s
  against 0.3 / 2.3 / 7.1 s per query, prototype under load). Pairs of objects have the higher ceiling (119-135 with all level-1 triples as objects); alone
  at 100 km2 (4 pieces, all 204) they find 85 (512 bins; 88 at 128) against level 1's 106 (8 bins) / 76 (512 bins),
  0 wrong place, with 4.4 times the lookup candidates, 6 times the voting candidates, a map 5 times the level-1 map
  and 11 times the time.
- **LiDAR (Glen Shields validation, 523): level 2 finds most of the reference alone and adds 3 with the fallback.**
  Level-2 triples alone 274-325 of the reference's 391 (0 wrong place) with 14-5,900 voting candidates against
  30,000; level-2 pairs alone 333-339; pairs first with the level-1 fallback **394 found (+3, 0 lost, 0 wrong)**. The
  lookup of the centroid key scans 19-370 times the level-1 map entries (crowded keys); key 0.5 m cuts it 7 times.
  The prototype takes 140-220 ms per query against 2.8 ms.
- **Cross-dataset joint map (65 km, 1,343 sampled queries; reference 779 found / 1 near / 0 wrong / 0 false):**
  level 2 first with the level-1 fallback finds 793-796 (triples; pairs: 796), 0 wrong, 0 false, but 4-10 near
  answers (level-2 poses 2-15 m off) and 0.14-1.6 s per query against 11-31 ms (section 5b).
- **Why it gains:** in 20 of 21 gained queries the level-1 vote already has the true place as its top group; the
  decision's ratio test refuses it (a chance group elsewhere has a third of its count). Level 2 has fewer chance
  groups, so the ratio passes. The **object check** (level 1 unchanged; a group refused only by the ratio test is
  accepted if its count of triangle objects passes the ratio; no level-2 lookup) gives +3 / 0 lost on Glen Shields
  validation and +12 / 0 lost on the cross sample, 0 wrong place, 25 negatives examined and none accepted in 7,116
  queries (incl. the leave-one-out maps), at level-1 cost plus a count of objects. Its values were frozen at 01:30;
  the mode was designed after reading cross-sample records, so its numbers are **not held out**.
- **Held-out run of the object check** (frozen values, one run per split, section 5c): Glen Shields test 3,817 ->
  **3,822 found (+5 / -0)**, freeway 8,354 -> **8,500 found (+146 / -0)**; 0 wrong place on both; 4 new near answers
  on the freeway (at the true place horizontally, 2-4 m off in height); 18 examined groups not at the true place, none
  accepted (largest object ratio 2.0 against 3). Level 1 and the reference unchanged query by query.
- **Levels 3 and 4:** ORACLE ceiling of level 3 12-18 of 105 LiDAR queries (level 2: 70); not built.
- The lead's expectation (no more found, far fewer candidates, faster where a true level-2 tuple exists): the found
  count does grow a little on LiDAR (through the decision, see above); the candidates fall with level-2 triples on
  LiDAR (14-5,900 against 30,000) but not with pairs or on the satellite map; the time does not fall anywhere (the
  lookup scan of the crowded centroid key, not the vote, is the cost).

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

## 4. The satellite map in pieces (625 and 2,460 km2, tune, single images, M2)

Level-2 triples (compact3 objects, 8 neighbours, key_z 1) in the pieces of the pieces work (5 km, 400 m margin; at
2,460 km2 200 m overlap; a piece owns the level-2 triples whose first object lies in its core), 512 bins per piece,
all 204 tune queries (`scripts/aerial/lv_m2.sh`). Level 2 first with the level-1 fallback is combined offline from the
level-2 run and the level-1 run of the pieces work on the same queries and pieces (`lv_fallback.py`: a query that the
decision answers at level 2 stops there; every other query adds the level-1 time). Control = the flight pieces left
out (`-nim`). Times are sums over the pieces, medians, under load (level 1 was timed last night under other load).

| Map | run | lookup candidates | voting candidates | true group verified | found (8 / 512 bins) | wrong place | control answers | time per query (s) |
|---|---|---|---|---|---|---|---|---|
| 100 km2 | level 1 `pc-tune-B5km-single-dircd12k_h25` | 68.2 M | 1.90 M | 175 | 106 / 76 | 0 | - | 0.33 |
| 100 km2 | level 2 `lv-tune-B5km-single-c3t8z` | 9.46 M | 50,241 | 8 | 0 / 1 | 0 | 0 | 0.56 |
| 100 km2 | level 2 first, fallback to level 1 (8 bins) `lv-tune-B5km-single-c3t8z-fb8` | | | | 106 (1 stops at level 2) | 0 | | 0.91 |
| 625 km2 | level 1 `pc-tune-B12.5km-P5-dircd12k-h25` | 409 M | 12.6 M | 179 | 73 / 24 | 0 | 0 | 2.30 |
| 625 km2 | level 2 `lv-tune-B12.5km-P5-c3t8z` | 57.7 M | 293,755 | 12 | 0 / 2 | 0 | 0 | 11.07 |
| 625 km2 | level 2 first, fallback (8 bins) `lv-tune-B12.5km-P5-c3t8z-fb8` | | | | 73 (2 stop at level 2) | 0 | | 13.29 |
| 2,460 km2 | level 1 `pc-tune-B24.8km-P5o200-dircd12k-h25` | 1.86 G | 70.7 M | 178 | 54 / 18 | 0 | 0 | 7.07 |
| 2,460 km2 | level 2 `lv-tune-B24.8km-P5o200-c3t8z` | 252 M | 1.36 M | 11 | 0 / 1 | 0 | 0 | 39.8 |
| 2,460 km2 | level 2 first, fallback (8 bins) `lv-tune-B24.8km-P5o200-c3t8z-fb8` | | | | 54 (1 stops at level 2) | 0 | | 46.9 |

| 100 km2 (4 pieces of 5 km) | level-2 PAIRS of all level-1 triples, 8 nb. at >= 10 m `lv-tune-B5km-P5-pall8` | 299 M | 11.6 M | 113 | 64 / 85 (128 bins: 88) | 0 | not run | 3.77 |
| 100 km2 (4 pieces of 5 km) | level 1, the same pieces, 2 m, without the dense count `pc-tune-B5km-P5-dir` | 35.7 M | 1.01 M | 126 (8 bins) | 75 / - | 0 | - | 0.41 |

(The pair map of the 100 km2 box: 39.6 M pairs in 4 pieces, about 9.9 M per piece, built in 2.3 minutes per piece on
one core with a host peak of 3.4 GB; 1.6 GB of GPU per piece. The not-in-map control of the pairs was not run: every
piece of the 100 km2 box touches the flight area.)

The level-2 map at 2,460 km2: 100 pieces, about 2.2 M level-2 triples per piece (built in 7-11 s per piece on one
core, host peak 1.4 GB), 0.2-1 GB of GPU per piece job. Plots: `data/work/demos/aerial/fig/night2/levels_candidates.png`
(lookup and voting candidates per query against the map area, level 1 and level 2) and `levels_time.png` (time per
query: level 1, level 2 alone, level 2 first with the fallback); `scripts/aerial/lv_plots.py`.

(The level-2 time per query is above level 1 although it enumerates 7 times fewer lookup candidates: 25 piece loads
are shared by all queries, but per piece and query the prototype spends 0.2-0.5 s in host work and in 8 verification
batches of 64 bins. The structural numbers are the candidates.)

## 5. LiDAR, Glen Shields validation (523 queries; reference `ref2-gpu-gs-val`, `ours_gpu_tri_comb`)

**Identity with the option off** (rule 4): `lv-id-gs-val`, `lv-id2-gs-val` and, with the final code (commit bb85a85),
`lv-id3-gs-val` (this branch, `configs/limits/limits_gs.toml`) against `ref2-gpu-gs-val` with
`scripts/limits/compare.py`: `ours_gpu_tri_comb` 523 of 523 same status and class, no group count changed, pose
difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference 5.9e-14 to 8.5e-14 m.
(The first recomputed by the lead from the result files.)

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

**Glen Shields validation, all 523 queries** (`scripts/limits/lv_table.py`; runs `lv-gs-val`, `lv2-gs-val`,
`lv3-gs-val`; configs `configs/limits/lv_gs.toml` written by `scripts/limits/lv_make_config.py`; level-2 triples of
compact3 objects, 8 neighbours within 40 m, span 4-60 m, key 0.8 m unless said; found = 2 m and 5 deg, near within 15
m, wrong place beyond; back-end times are medians under load, the prototype's host work included):

| Method | found | near | wrong | none | found gained / lost | answered at level 2 | lookup candidates | voting candidates | lookup ms | rest ms | back-end ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| level 1, reference `ref2-gpu-gs-val` | 391 | 0 | 0 | 132 | - | - | 30,332 | 30,332 | 0.8 | 1.9 | 2.8 |
| level 2 alone, cap 1,024 largest span first (`lv-gs-val` lv2a3, no final fit) | 272 | 4 | 0 | 247 | 3 / 122 | 276 | 818,007 | 54 | 197 | 126 | 333 |
| level 2 alone, cap 1,024 largest span first (`lv2-gs-val` lv2a3) | 274 | 2 | 0 | 247 | 3 / 120 | 276 | 818,007 | 54 | 46.5 | 88.3 | 141.7 |
| level 2 alone, cap 1,024 smallest span first (lv2a3asc) | 267 | 6 | 0 | 250 | 0 / 124 | 273 | 15.9 M | 5,289 | 306 | 90 | 395 |
| level 2 alone, cap 1,024 random (lv2a3rnd) | 304 | 3 | 0 | 216 | 1 / 88 | 307 | 7.7 M | 2,203 | 200 | 90 | 287 |
| level 2 alone, cap 4,096 largest span first, f32 keys (lv2a3c4f) | 325 | 1 | 0 | 197 | 0 / 66 | 326 | 21.4 M | 5,851 | 103 | 91 | 196 |
| level 2 first, level-1 fallback, cap 1,024 (`lv-gs-val` lv2f3, no final fit) | 390 | 4 | 0 | 129 | 3 / 4 | 276 | 818,007 | 410 | 197 | 137 | 339 |
| level 2 first, level-1 fallback, cap 4,096, f32 (lv2f3c4f) | 390 | 1 | 0 | 132 | 0 / 1 | 326 | 21.4 M | 12,681 | 103 | 100 | 207 |
| level 2 alone, cap 4,096, key 0.5 m (`lv3-gs-val` lv2a3c4k) | 325 | 3 | 0 | 195 | 1 / 67 | 328 | 2.40 M | 1,371 | 126 | 88 | 217 |
| level 2 first, level-1 fallback, cap 4,096, key 0.5 m (lv2f3c4k) | 389 | 3 | 0 | 131 | 1 / 3 | 328 | 2.40 M | 3,232 | 122 | 89 | 216 |
| level-2 PAIRS alone, compact3, 16 nb. at >= 3 m (lv2ap3) | 333 | 0 | 0 | 190 | 3 / 61 | 333 | 1.50 M | 155,520 | 47 | 93 | 143 |
| level-2 pairs alone, key 0.5 m (lv2ap3k) | 339 | 1 | 0 | 183 | 2 / 54 | 340 | 626,302 | 68,952 | 44 | 94 | 139 |
| level-2 pairs first, level-1 fallback (lv2fp3) | **394** | 0 | 0 | 129 | **3 / 0** | 333 | 1.50 M | 166,728 | 52 | 100 | 154 |
| *from here the final fit made upright first (refit 'yaw'); run `lv4-gs-val`* | | | | | | | | | | | |
| level-2 triples first, fallback, cap 4,096, key 0.5 m (lv2f3c4ky) | 390 | 2 | 0 | 131 | 1 / 2 | 328 | 2.40 M | 3,232 | 187 | 144 | 335 |
| MERGED: level 2 and level 1, one decision over all groups, triples (lv2m3c4k) | 388 | 0 | 0 | 135 | 1 / 4 | 66 | 2.40 M | 32,130 | 188 | 149 | 336 |
| level-2 pairs, 8 nb. at >= 3 m, first, fallback (lv2fp3t8y) | **394** | 0 | 0 | 129 | **3 / 0** | 330 | 797,097 | 91,963 | 54 | 152 | 207 |
| MERGED pairs, 8 nb. (lv2mp3t8y) | 389 | 0 | 0 | 134 | 1 / 3 | 112 | 797,097 | 111,985 | 58 | 157 | 219 |
| OBJECT CHECK: level 1; a group refused only by the ratio test is accepted if its count of OBJECTS passes the ratio (lv2o3; no level-2 lookup) | **394** | 0 | 0 | 129 | **3 / 0** | 3 | - | 30,332 | 8.0 | 22.0 | 30.4 |

(The first two runs differ in load and in the final fit: `lv-gs-val` ran with the lookup in 8 pieces of 128 query
triples and without the final fit on the level-1 objects; its 4 near answers were 2.1-5.9 m off.)

Reference-found queries that level 2 alone loses, with the ORACLE reason (`lv-oracle-lidar-all-*.csv`, the same cap):
cap 1,024: 120 lost = 106 without a true level-2 triple that passes key and tests + 14 with one that the vote or the
decision loses; cap 4,096: 66 lost = 43 + 23. The per-query list is printed by `lv_table.py --oracle`.

**Structure of the lookup** (`scripts/limits/lv_lookup_bench.py`, every 5th query, 105 queries; scanned = map entries in
the cells the in-place lookup visits, enumerated = pairs within the key radius, after tests = voting candidates; the
kernel time is the synchronised lookup call, the tests are the torch tests of the prototype; ORACLE true group = a
level-2 group within 2 m and 5 deg of the truth, true top = the group with the highest count):

| Variant | map level-2 tuples | query probes | scanned | enumerated | after tests | lookup kernel ms | tests ms | total ms | true group / true top (of 105) |
|---|---|---|---|---|---|---|---|---|---|
| level 1 (the reference map, 3,346,806 triples) | - | 1,330 | 2.84 M | 30,482 | 30,482 | 9.5 | - | 45.6 | - |
| triples, cap 1,024 | 7,931,429 | 1,406 | 53.8 M | 821,584 | 49 | 39.8 | 14.7 | 182 | 63 / 61 |
| triples, cap 1,024, f32 keys | 7,931,429 | 1,406 | 53.8 M | 821,584 | 49 | (61 ms lookup in all) | | 101 | 63 / 61 |
| triples, cap 1,024, key 0.5 m | 7,931,429 | 1,406 | 7.56 M | 89,669 | 14 | 11.8 | 12.2 | 108 | 61 / 60 |
| triples, cap 1,024, min span 10 m | 3,345,346 | 1,337 | 33.1 M | 580,330 | 22 | 22.0 | 10.7 | 120 | 61 / 58 |
| triples, cap 1,024, neighbours at >= 3 m | 13,398,225 | 1,337 | 29.0 M | 402,964 | 8 | (75 ms lookup in all) | | 107 | 56 / 54 |
| triples of compact1 objects, cap 1,024 | 3,623,080 | 1,305 | 6.41 M | 82,198 | 17 | 8.4 | 9.1 | 84 | 57 / 57 |
| triples, cap 1,024 smallest span first | 7,931,429 | 1,967 | 653 M | 16.3 M | 5,637 | 303 | 19.7 | 423 | 59 / 59 |
| triples, cap 1,024 random order | 7,931,429 | 1,662 | 352 M | 7.34 M | 2,164 | 193 | 13.7 | 303 | 66 / 65 |
| triples, cap 4,096 | 7,931,429 | 5,168 | 1,047 M | 21.3 M | 5,941 | 469 | 41.3 | 614 | 69 / 69 |
| triples, cap 4,096, f32 keys | 7,931,429 | 5,168 | 1,047 M | 21.3 M | 5,941 | 59.1 | 41.9 | 198 | 69 / 69 |
| triples, cap 4,096, key 0.5 m, f32 keys | 7,931,429 | 5,168 | 167 M | 2.46 M | 1,423 | 40.0 | 42.5 | 197 | 72 / 72 |
| pairs, compact3, 16 nb. at >= 3 m (6-number f32 key) | 5,926,230 | 21,844 | 158 M | 1.56 M | 171,230 | 18.4 | 15.1 | 129 | 71 / 71 |
| pairs, the same, key 0.5 m | 5,926,230 | 21,844 | 76.9 M | 657,086 | 75,686 | 19.3 | 15.7 | 123 | 74 / 74 |

Reading:
- **Level 2 needs far fewer voting candidates** (14-5,900 against 30,000) and finds 274-325 of the reference's 391 alone,
  0 wrong place. The vote of level 1 is not the bottleneck on LiDAR, so fewer candidates do not make it faster.
- **The lookup on the centroid key scans more than level 1**: 19 times the entries at cap 1,024 (54 M against 2.8 M),
  370 times at cap 4,096. The level-1 objects of one anchor lie within metres, so the three centroids of a level-2
  triple form small, similar triangles: the key cells are crowded. A key tolerance of 0.5 m (the centroid key's
  deviation has a median of 0.19-0.23 m on true tuples) cuts the scan 7 times without a loss.
- **The cap of the query decides the found count** (largest span first keeps the triples the map does not repeat as
  often; the dims agent saw the same for 4-point tuples): 274 found at 1,024, 304 at 1,024 in random order, 325 at 4,096.
  The small-span triples are the crowded ones, so every larger or other cap scans much more.
- **Level 2 first with the level-1 fallback keeps the reference's found count** (390 of 391, 0 wrong) but pays the
  level-2 time on every query: 196-207 ms against 2.8 ms in this prototype. The structural cost of a kernel version is
  the scan (167 M entries at cap 4,096 with key 0.5 m, 59 times level 1) plus level 1 for the queries that fall back.
- **Pairs of objects are the better level 2 on LiDAR**: alone 333-339 found (triples: 274-325), 0 wrong place; first
  with the level-1 fallback **394 found, 3 more than the reference, 0 lost, 0 wrong place**. They need 5-6 objects
  found again instead of 7-9. But they are not selective: 69,000-156,000 voting candidates (level 1: 30,000), because
  a pair's numbers (distance, height difference, two orientations, two shapes) are less distinctive than a level-1
  triple of points with the stop list; the scan is 77-158 M entries (27-56 times level 1).
- **How the option is used for LiDAR** (`engine.extra.levels` in a method's config, off when absent): `{mode =
  "fallback", rule = "compact3", form = "pairs", take = 16, min_dist = 3.0}` adds the pair level in front of the
  unchanged level-1 vote; `mode = "alone"` replaces it. The map is built at map load from the map objects and keyframe
  views of the method (20 s for Glen Shields, 0.4-2 GB on the GPU); queries need nothing new.

## 5b. Cross-dataset joint map (all5bu: Glen Shields, freeway, Christ Church, Venman, D2; 65 km, 741,642 objects)

A sample of every pack (`gs-val@2 gs-test@20 fw@80 cc venman@5 d2@4`, 1,343 queries; `scripts/limits/lv_m4.sh`),
run `lv-cross-all5bu`, method `ours_gpu_tri_comb_lv2f3c4k` (level-2 triples of compact3 objects, cap 4,096, key 0.5
m, first; the level-1 vote as the fallback); reference = `ref2-cross-all5bu`, `ours_gpu_tri_comb`, on the same
queries (`scripts/limits/lv_cross_table.py`). False = an answer for a query whose dataset is not in the map (none
here: every sampled dataset is in the joint map).

| Pack | queries | reference found / near / wrong / false | level 2 first + fallback found / near / wrong / false | found gained / lost | answered at level 2 | level-2 lookup cand. | after tests | back-end ms (ref / level 2) |
|---|---|---|---|---|---|---|---|---|
| gs-val | 262 | 178 / 0 / 0 / 0 | 186 / 0 / 0 / 0 | 8 / 0 | 159 | 33.6 M | 21,412 | 16 / 1,158 |
| gs-test | 223 | 186 / 0 / 0 / 0 | 186 / 0 / 0 / 0 | 0 / 0 | 122 | 26.5 M | 8,865 | 13 / 1,048 |
| fw | 209 | 167 / 0 / 0 / 0 | 167 / 1 / 0 / 0 | 1 / 1 | 93 | 34.4 M | 12,843 | 11 / 1,224 |
| cc | 252 | 0 / 0 / 0 / 0 | 10 / 0 / 0 / 0 | 10 / 0 | 10 | 5.6 M | 4,387 | 23 / 441 |
| venman | 220 | 84 / 0 / 0 / 0 | 85 / 2 / 0 / 0 | 2 / 1 | 28 | 19.0 M | 37,855 | 31 / 917 |
| d2 | 177 | 164 / 1 / 0 / 0 | 159 / 7 / 0 / 0 | 0 / 5 | 110 | 34.8 M | 27,335 | 13 / 1,562 |
| all | 1,343 | 779 / 1 / 0 / 0 | 793 / 10 / 0 / 0 | 21 / 7 | 522 | | | |

Reading: on the joint map level 2 first with the fallback finds 14 more of 1,343 (21 gained, 7 lost), 0 wrong place,
0 false answers; the losses are level-2 answers 2-15 m off ("near"; 5 on D2), the gains are mostly Glen Shields
validation and Christ Church (where the reference finds none of the 252 sampled). The level-2 map of the joint map
holds about 85 M level-2 triples (5.1 GB on the GPU, 7 minutes to build per keyframe view on one core); the lookup
enumerates 6-35 M candidates per query, and the back-end takes 0.4-1.6 s per query against 11-31 ms.

**Why level 2 gains** (`scripts/limits/lv_cross_why.py`; per-query records; ORACLE = a group within 2 m of the
truth). In 20 of the 21 gained queries the reference's top group IS the true place (count 17-100) and its bound
holds (log10 NFA -3.6 to -58 against -2); the reference refuses it by the ratio rule (top count at least 3 times the
best count of a group more than 5 m away; LiDAR default `nfa_ratio` 3.0): for example top 70 against 25, 50 against
28, 36 against 19. At level 2 the same place has about the same count (the count is of level-1 objects at its pose:
62, 50, 35), but its best rival is 2-3 times lower (12, 12, 9), because level 2 makes few chance groups. The number of
tests (26,183 map views at level 2 against 0.17-2.7 M fits) changes log10 NFA little. In the 21st query the
reference's top group was 60 m off (count 31) and level 2 verified the true place (47). **The gain is the decision's
rival set, not new geometry.**

**The near answers and the losses**: all 7 lost and 9 of the 10 near answers are level-2 answers accepted before the
fallback could run (the 10th: the reference answers it 2.1 m off as well). The final fit on the level-1 objects ran
(3D fits at 0.8 m and 0.4 m), but their errors stayed 0.35-4.3 m and 1.6-14.6 deg, mostly the heading and tilt (5-8
deg on D2 and Venman): the pose of a level-2 group comes from centroids, and a local fit does not recover a tilt of
degrees. The fit was then made upright first (heading and translation at 2 m and 0.8 m, then 3D; option refit
'yaw', the default from 01:00).

**The lead's rule and a check at level-1 cost** (run `lv-cross2-all5bu`, the same 1,343 queries):

| Method | found | near | wrong | false | found gained / lost | answered by the new rule | back-end ms (median per pack) |
|---|---|---|---|---|---|---|---|
| reference (level 1) | 779 | 1 | 0 | 0 | - | - | 11-31 |
| level-2 triples first, level-1 fallback (`lv-cross-all5bu`, 3D final fit) | 793 | 10 | 0 | 0 | 21 / 7 | 522 at level 2 | 441-1,562 |
| level-2 triples first, level-1 fallback, final fit upright first (lv2f3c4ky) | 796 | 7 | 0 | 0 | 22 / 5 | 522 at level 2 | 406-1,459 |
| level-2 PAIRS (compact3, 8 nb. at >= 3 m) first, level-1 fallback (`lv-cross5-all5bu` lv2fp3t8y) | 796 | 4 | 0 | 0 | 21 / 4 | 545 at level 2 | 138-252 |
| MERGED: level 2 and level 1, one decision over all groups (lv2m3c4k) | 774 | 1 | 0 | 0 | 2 / 7 | 110 groups of level 2 | 408-1,707 |
| OBJECT CHECK: level 1; a group refused only by the ratio test is accepted if its count of objects passes the ratio (lv2o3) | **791** | 2 | 0 | 0 | **12 / 0** | 13 | 46-102 |

Per pack, object check against the reference: gs-val 180 / 178, gs-test 186 / 186, fw 168 / 167, cc 4 / 0, venman 88 /
84, d2 165 / 164. Pairs on the joint map: 33.3 M level-1 triples and the pair map loaded in 90 s (2.5 GB on the GPU,
host peak 7.8 GB); the lookup enumerates 2.5-20 M candidates per query and keeps 0.35-2.6 M voting candidates (the
level-1 reference 0.17-2.7 M fits in the records read); a first run with a 5 GB allocator limit (`lv-cross4-all5bu`) ran out of GPU
memory in 63 of 1,343 queries (counted there as unanswered), the run with 6.5 GB had none; of its 21 gains, 20 are
again true top groups that the reference refused by the ratio test. Reading:
- The lead's rule (a level-2 answer must pass the level-1 decision) removes the near answers and also the gains: in one
  decision over all groups the level-1 rivals return, the tests add up, and 7 reference-found queries are lost.
- The object check keeps 12 of the 21 gains with no loss and no level-2 lookup. Its extra near answer (gs-val
  e54a1a3c, 2.6 m and 2.2 deg) is a level-1 group whose final pose is that far off. The prototype counts objects on the
  processor (Python loops, +20-70 ms per query); the count itself is a few hundred kd-tree probes.

**Risk side of the object check** (`scripts/limits/lv_objcheck.sh`, `lv_objcheck2.sh`, `lv_objcheck_risk.py`;
examined = a top group that the decision refused only by the ratio test, its bound holding; NEGATIVE = examined and
not the true place by the ORACLE, or the query's dataset is not in the map):

| Run (map) | queries | without a true place in the map | examined | accepted | negatives examined | negatives accepted | object ratio of the negatives (top / best far) |
|---|---|---|---|---|---|---|---|
| `lv-cross3-all5bu` (joint map, the 1,343 sample) | 1,343 | 86 not-in-map set-E queries, 154 queries > 50 m from any map view | 266 | 13 | 7 | 0 | 41/36, 27/26, 30/34, 22/24, 8/3 (2.7), 33/13 (2.5), 62/54 |
| `lv-loo-cc` (joint map without Christ Church) | 252 | all 252 | 13 | 0 | 13 | 0 | 0.0-1.2 |
| `lv-loo-venman` (without Venman) | 1,100 | all 1,100 | 3 | 0 | 3 | 0 | below 1.3 |
| `lv-loo-d2` (without D2) | 706 | all 706 | 0 | 0 | 0 | 0 | - |
| `lv-lofgs` (without Glen Shields; gs-val, gs-test every 4th) | 1,634 | the frames the freeway map does not cover | 19 | 7 (all at the true place through the freeway map) | 0 | 0 | - |
| `lv-loffw` (without the freeway; fw every 8th) | 2,081 | the frames the Glen Shields map does not cover | 18 | 4 (true place) | 2 | 0 | 52/52, 2/3 |

"False" (an answer for a query whose dataset is not in the map) cannot occur in the joint-map sample: all five
datasets are in it; an answer at a wrong place counts as wrong (0 in every run). In 7,116 queries the object check
examined 25 negatives and accepted none; their object ratio was at most 2.7 (Christ Church e4c1b58c: 8 objects against
3) against the threshold 3, so the margin is thin when few objects match. Most examined groups are true places (259 of
266 in the sample); the object ratio accepts 13 of them and refuses 246. Fewer than 50 negatives exist because a wrong place rarely passes
the bound; the leave-one-out maps are the not-in-map configurations of the reference set (docs/cross_dataset.md
section 4). A minimum number of matched objects (for example 10) would remove the thin case; not tested.

**On the satellite map** the image check plays the role of the object check (an independent test of the best
hypotheses); an object count of corner triangles there would be weak (1-3 of 60-160 compact objects are true per
query), so it was not run.

**Provenance of the object check's values (frozen at 01:30 on 2026-11-25):**
- object rule `compact3`: chosen from the LiDAR ORACLE on Glen Shields validation (every 5th query, 105; compact1 /
  2 / 3: 48 / 62 / 70 queries with a true level-2 triple), before any cross-dataset run;
- position 0.8 m: the level-1 hash radius of `ours_gpu_tri_comb` (`LIDAR_DEFAULTS`, set by analogy before any LiDAR
  run); shape 1.2 m and orientation 15 deg: `LIDAR_DEFAULTS`, set by analogy before any LiDAR run (1.5 times the hash
  radius; the 15 deg of the satellite tests); the Glen Shields oracle afterwards showed deviations of 0.2-0.35 m and
  0.6-1.8 deg (medians) on true tuples, and nothing was changed;
- ratio 3: the engine's default `nfa_ratio` for LiDAR, unchanged; the bound unchanged;
- **the mode itself** (the ratio on object counts where only the ratio fails) was designed after reading the
  per-query records of the 21 gained cross-sample queries (packs gs-val, fw, cc, venman; gs-test had none). The cross
  sample contains hold-out data (gs-test, fw and the whole packs of cc, venman, d2), so **the object check's
  cross-dataset numbers are not held out**. Its Glen Shields validation run contains the gs-val queries whose
  records were read (8 of the 21 gained queries were gs-val queries), so it is not held out either; a held-out check is the Glen
  Shields test split on its own map or a new sample of the other packs.

## 5c. Held-out run of the object check (2026-11-25, user's approval; lead's task)

Declared before the run (docs/scale_plan.md section 10.21): the object check exactly as frozen at 01:30
(`engine.extra.levels = {mode = "objcheck", rule = "compact3", key_tol = 0.8}`; shape 1.2 m and orientation 15 deg
from `LIDAR_DEFAULTS`; ratio = the decision's `nfa_ratio` 3; no minimum number of matched objects) next to the
reference `ours_gpu_tri_comb` in the same process, on Glen Shields test (map `outbound`) and on the freeway (its own
map), all queries, one run per split. Nothing was chosen or changed on these splits. Lead's expectation, written
before the run: 0-2 gained per split, none lost.

Set-up: branch `levels` at 5b92af8 (satellite-recog 6aadf30 merged, a fast-forward); `scripts/limits/runs.sh`;
configs `configs/limits/lv_ho_gs.toml`, `lv_ho_fw.toml` written by `scripts/limits/lv_ho_config.py`, which checks
that the reference block equals the block of `limits_gs.toml` / `limits_fw.toml` and that the object-check block is
the reference block plus `engine.extra.levels` (the GS block also equals the frozen `lv2o3` of `lv_gs.toml`). One
change: on the freeway the GPU allocator cap is 6 GB instead of 8 for both methods (the lead's GPU limit; the cap is
read only by `set_per_process_memory_fraction`; the process used 2.1 GB). Runs `lv-ho-gs-test` (7 min) and `lv-ho-fw`
(13 min), 0 errors; tables by `scripts/limits/lv_ho_table.py`. Found = 2 m and 5 deg; near = other answers within 15
m; wrong place = beyond 15 m; no in-map label (an answer counts by its error at every distance to the map).

Checks:
- The new references equal the stored references of the current code, `ref2-gpu-gs-test` and `ref2-gpu-fw`
  (`scripts/limits/compare.py`): 4,442 of 4,442 and 16,647 of 16,647 queries with the same status and class, no group
  count changed, pose difference 0. (Against the older runs of 2026-11-18/20, `scale-k-*` and `corner-*`: Glen
  Shields test the same status in all queries, 2 queries with other group counts; freeway 1 status of 16,647 differs,
  8,355 against 8,354 found; the change of 2026-11-21 between them, as `ref2` shows.)
- Level 1 inside the object check equals the reference: the same top count and the same best count of a group more
  than 5 m away in every query (4,442 and 16,647); every query that the object check did not accept has the reference's
  class and pose.

| Split | Method | queries | found | near | wrong place | none | found gained / lost |
|---|---|---|---|---|---|---|---|
| Glen Shields test | reference `ours_gpu_tri_comb` | 4,442 | 3,817 | 0 | 0 | 625 | - |
| Glen Shields test | object check `ours_gpu_tri_comb_lv2o3` | 4,442 | **3,822** | 0 | 0 | 620 | **+5 / -0** |
| Freeway | reference | 16,647 | 8,354 | 2 | 0 | 8,291 | - |
| Freeway | object check | 16,647 | **8,500** | 6 | 0 | 8,141 | **+146 / -0** |

Per set (found / near / wrong / none, reference -> object check): Glen Shields test A 382 -> 382, B 318 -> 318, B2
318 -> 318, C 1,522/0/0/7 -> 1,526/0/0/3, D 1,277/0/0/3 -> 1,278/0/0/2, E (615, not in map) 0 answers in both.
Freeway FA 5,497/0/0/182 -> 5,520/1/0/158, FB 557/1/0/30 -> 559/1/0/28, FC 2,251/1/0/2,703 -> 2,349/4/0/2,602, FE
26/0/0/221 -> 30/0/0/217, FN 23/0/0/5,155 -> 42/0/0/5,136.

**The groups the object check examined** (refused by the ratio test only, the bound held) **and accepted** (ORACLE: the
class of the answer; for a refused group the distance of its position to the truth):

| Split | examined | accepted | accepted: found / near / wrong place | examined, not at the true place (> 15 m) | of them accepted | their largest object ratio |
|---|---|---|---|---|---|---|
| Glen Shields test | 8 | 5 | 5 / 0 / 0 | 2 (E, not in map) | 0 | 0.82 |
| Freeway | 445 | 150 | 146 / 4 / 0 | 16 | 0 | 2.00 (FC 9a248f65, 8 / 4 objects) |

The 4 new near answers (freeway FA a7cae537, FC 05dff897, 585fd04c, a51be114) are at the true place horizontally
(0.06-0.28 m) but 2.1-4.0 m off in height (rotation 1.7-3.1 deg); their level-1 ratios are 1.10-2.50. Of the
examined groups at the true place the object ratio refuses 279 of 429 on the freeway (median object ratio of the
refused 1.57) and 1 of 6 on Glen Shields test.

Gained queries (every one with frame, both counts and both ratios: `lv_ho_table.py` output and
`data/work/demos/limits/tables/lv-ho-*-perquery.csv`):
- Glen Shields test, 5 (C 4, D 1; 0.1-4.8 m from the map drive): level-1 top / far 48-106 / 18-37, ratio 2.54-2.86;
  objects 29-81 against 2-13, ratio 3.62-40.5; errors 0.06-0.31 m, 0.02-1.09 deg.

  | Set | frame | level-1 top / far (ratio) | objects top / far (ratio) |
  |---|---|---|---|
  | C | boreas-2021-01-26-11-22 1611678366716858 | 106 / 37 (2.86) | 81 / 2 (40.5) |
  | C | boreas-2021-01-26-11-22 1611678897374024 | 94 / 37 (2.54) | 75 / 7 (10.7) |
  | C | boreas-2021-07-20-17-33 1626817401281165 | 85 / 33 (2.58) | 64 / 13 (4.92) |
  | C | boreas-2021-09-14-20-00 1631664459876251 | 95 / 36 (2.64) | 55 / 4 (13.8) |
  | D | boreas-2021-01-26-11-22 1611679152488037 | 48 / 18 (2.67) | 29 / 8 (3.62) |

- Freeway, 146 (FC 98, FA 23, FN 19, FE 4, FB 2): level-1 ratio 1.29-2.97 (median 2.54); objects at the top group
  6-83 (median 20), object ratio 3.00-16.0 (median 4.25); errors median 0.23 m / 0.29 deg, largest 1.87 m / 3.21 deg.
- Lost: 0 on both splits.

**Fall-off with the distance to the map drive** (nearest map keyframe; found, reference -> object check; no answer at a
wrong place in any band):

| Distance, m | Glen Shields test queries | found | Freeway queries | found | gained / lost |
|---|---|---|---|---|---|
| 0-5 | 2,929 | 2,920 -> 2,925 | 5,902 | 5,695 (96.5%) -> 5,720 (96.9%) | 25 / 0 |
| 5-15 | 898 | 897 -> 897 | 365 | 359 -> 359 | 0 / 0 |
| 15-20 | | | 466 | 365 (78.3%) -> 366 (78.5%) | 1 / 0 |
| 20-25 | | | 427 | 331 (77.5%) -> 335 (78.5%) | 4 / 0 |
| 25-30 | | | 61 | 60 -> 61 | 1 / 0 |
| 30-35 | | | 710 | 452 (63.7%) -> 478 (67.3%) | 26 / 0 |
| 35-40 | | | 1,023 | 385 (37.6%) -> 408 (39.9%) | 23 / 0 |
| 40-45 | | | 1,693 | 564 (33.3%) -> 591 (34.9%) | 27 / 0 |
| 45-50 | | | 575 | 94 (16.3%) -> 110 (19.1%) | 16 / 0 |
| 50-60 | | | 88 | 21 -> 23 | 2 / 0 |
| 60-70 | | | 120 | 8 -> 8 | 0 / 0 |
| 70-80 | | | 72 | 9 -> 10 | 1 / 0 |
| 80-100 | | | 134 | 9 (6.7%) -> 20 (14.9%) | 11 / 0 |
| 100-150 | | | 332 | 2 (0.6%) -> 11 (3.3%) | 9 / 0 |
| > 150 | 615 | 0 -> 0 | 4,679 | 0 -> 0 | 0 / 0 |

(Glen Shields test: the 5 gains are in the band 0-5 m. The freeway reference column equals the "Combined" column of
docs/scale_plan.md section 10.4 within 1 query per band.)

**Time per query** (median / 95th percentile, back-end, both methods in one process, machine load 1-10 from other
agents): Glen Shields test reference 2.4 / 5.2 ms, object check 2.0 / 4.4 ms; freeway 13.5 / 23.2 ms and 13.0 /
22.9 ms (the object check runs second on each query, on warm caches). The object count adds work only to the
examined queries: their back-end median 9.0 ms (largest 12.4) on Glen Shields test and 23.5 ms (largest 39.7) on
the freeway, prototype count on the processor.

**ANALYSIS FROM THE SAME RUN OUTPUT (no new run): a minimum number of matched objects at the top group.** An accepted
group with fewer objects would have been refused:

| Minimum | Glen Shields test: accepted refused | Freeway: accepted refused | examined negatives below the minimum (GS / freeway) |
|---|---|---|---|
| 5 | 0 of 5 | 0 of 150 | 1 of 2 / 2 of 16 |
| 8 | 0 of 5 | 2 of 150 (both found) | 1 of 2 / 4 of 16 |
| 10 | 0 of 5 | 7 of 150 (all found) | 2 of 2 / 8 of 16 |

No examined negative passed the object ratio on these splits (largest 2.0), so a minimum would have removed only
found answers here; the thin case of the cross sample (8 against 3) was the reason to look at it.

Reading: on held-out data the object check found 5 more of 3,827 in-map Glen Shields test queries and 146 more of
16,647 freeway queries, lost none and answered no query at a wrong place; it added 4 near answers on the freeway (at
the true place horizontally, 2-4 m off in height). The freeway gain is far above the lead's expectation (0-2): on
the freeway the ratio test refuses many true top groups because a group of the same road more than 5 m away reaches a
third of the count (level-1 ratio of the gains 1.3-3.0); the objects at that rival are few (object ratio 3-16). The
gains are spread over all distances to the map drive, most at 30-50 m and beyond 80 m.

## 6. Levels 3 and 4 (brief step 5: not built in the engine)

Level 2 gains no found query on the satellite map and few on LiDAR (+3 on Glen Shields validation, through the
decision's rival set, section 5b); it gains in voting candidates on LiDAR only. So level 3 was not built in the engine; one small ORACLE run shows what it would get (`scripts/limits/lv_oracle_l3.py`, Glen Shields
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

## 7. What does not work, what was not done, open decisions

What does not work (measured):
- **Level-2 answers before the fallback on the joint map**: 4-10 near answers (2-15 m, mostly a heading or tilt error
  of 5-8 deg from the centroid pose; the upright final fit lowers them from 10 to 7) and 4-7 reference-found queries
  lost; one decision over the groups of both levels (the lead's rule, "merged") removes the near answers but also
  the gains (774 found, 2 gained, 7 lost).
- **Pairs on the joint map with a 5 GB allocator**: 63 of 1,343 queries ran out of GPU memory (their voting candidates
  reach 2.6 M); 6.5 GB was enough.
- **Level-2 triples on the satellite map**: 1 of 204 found at 100 km2 (level 1: 106); the oracle ceiling is 14-74 of
  204 depending on the object rule, and the dense rules cost 23-27 times the level-1 map. A Harris corner is found
  again with 0.2-0.4 within 2 m; a triple of objects needs 7-9 of them.
- **Sparse objects by the neighbour rule** (`compact<n>`): an object is reproduced only if the anchor's nearest corners
  are the same in query and map; 1-3 of 60-160 query objects are true on the satellite map, 23 of 349 on LiDAR.
- **Objects built on the whole LiDAR map** (not per keyframe view): 2 of 105 queries with a true level-2 triple
  (per view: 70).
- **The centroid key**: it is crowded (small triangles of the centroids of overlapping objects); the lookup scans
  19-370 times the level-1 entries on LiDAR and enumerates 8 times the level-1 candidates on the satellite map.
- **More query level-2 tuples by order** (smallest span first, random): the small-span tuples are the crowded ones;
  smallest-first finds fewer (267 against 274) and scans 12 times more; random finds more (304) and scans 6.5 times
  more; a larger cap (4,096) finds most (325) and scans 19 times more (3 times with key 0.5 m).
- **Minimum span 10 m or neighbours at 3 m or more for level-2 triples** (remedy (a) of the lead): they scan less (33 M,
  29 M against 54 M) but find fewer true groups (61, 56 against 63 of 105).
- **Sub-cells of the in-place lookup**: no gain on the level-2 key (70 against 62 ms).
- **Level 3**: its ceiling falls to 12-18 of 105 LiDAR queries (level 2: 70), section 6.

Not done:
- The key agent's attribute key (the level-1 shapes and orientations in the level-2 key, remedy (b)): not merged;
  the agent reported the same candidates as a test after the lookup and no lower lookup time yet, and my own key
  remedies (key 0.5 m, key_z, f32) were measured instead. Its structural effect would be the fall from "enumerated" to
  "after tests" in the tables above; the scan stays until its sorted layout exists.
- Strips of 7 images at any map size; level-2 pairs at 625 and 2,460 km2 (map of 970 M pairs at 2,460 km2, 60 GB, about
  4 hours of GPU at the measured 0.76 s per 25 km2 piece and query).
- A corner-direction test for the aerial pairs (it would cut their 3 M voting candidates; written as an idea only).
- Level-2 pairs on LiDAR with a stop list of the map pairs (their voting candidates exceed level 1).
- The not-in-map control of the aerial pairs at 100 km2 (every piece touches the flight area; a separate map without
  the flight area would be needed).
- A held-out run of the object check: done on 2026-11-25 after the user's approval (section 5c).
- A minimum number of matched objects in the object check (would remove the thin 8 / 3 negative): not run; only
  analysed from the held-out run output (section 5c).
- A kernel version of the object count (the prototype counts on the processor in Python loops).
- Times without load: every time of this night was measured while other agents used the GPU.

Open decisions for the user:
- **The LiDAR gain is a decision effect.** The level-1 vote already verifies the true place in 20 of the 21 gained
  cross-dataset queries; its ratio rule refuses it because a chance group elsewhere reaches a third of its count.
  The object check (`mode = "objcheck"`: the ratio of such a group taken on counts of objects at the group poses, no
  level-2 lookup) recovers 3 of 3 on Glen Shields validation and 12 of the 21 on the cross-dataset sample without a
  loss, at level-1 cost plus a count of objects (prototype on the processor: +20-70 ms; a kernel would cost about a
  count). Whether to adopt it (as an option of the decision, after a check on more data) is the user's decision.
  The held-out run (section 5c) gives +5 / -0 on Glen Shields test and +146 / -0 on the freeway, 0 wrong place, 4
  new near answers (height); a decision on a minimum of matched objects is open (on these splits it would only remove
  found answers: 0 / 2 / 7 at a minimum of 5 / 8 / 10).
- Whether level-2 pairs with the fallback (Glen Shields validation +3, 0 lost) are worth a second lookup per query
  (structurally 27-56 times the level-1 scan; 150-210 ms per query in this prototype against 2.8 ms). The object check
  gives the same +3 there.
- Whether the attribute key (the key agent's work, with a sorted layout) should be built for level 2 before any further
  level-2 test; without it level 2 is slower than level 1 on both data sets.

## 8. Commands

From the worktree root; `M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"`; every GPU job through
`/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared`; `WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`.

    bash scripts/aerial/lv_oracle.sh; bash scripts/aerial/lv_oracle_pairs.sh          # ORACLE tables (section 2)
    $M scripts/aerial/lv_tables.py                                                    # the oracle tables printed
    bash scripts/aerial/lv_m1_quick.sh                                                # 25 km2, 21 queries
    bash scripts/aerial/lv_m1.sh                                                      # 100 km2 (c3t8z, control)
    $M scripts/aerial/lv_run.py --tag lvq_h2500_pall8 --half 2500 --single --form pairs --rule all --take2 8 \
        --min-dist2 10 --every 10                                                     # pairs at 25 km2
    $M scripts/aerial/lv_eval.py --tag <tag> --run <lv-run id> [--drop-flight] [--nhyp 100 1000]
    $M scripts/aerial/lv_fallback.py --l2 <level-2 run> --l1 <level-1 run> --out <lv-... id>
    bash scripts/aerial/lv_m2.sh 625; bash scripts/aerial/lv_m2.sh 2460               # pieces (section 4)
    $M scripts/aerial/lv_plots.py                                                     # fig/night2/levels_*.png
    scripts/limits/runs.sh gs-validation:lv-id-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8
    $M scripts/limits/compare.py lv-id-gs-val:ours_gpu_tri_comb ref2-gpu-gs-val:ours_gpu_tri_comb   # identity
    $M scripts/limits/lv_make_config.py                                               # configs/limits/lv_gs.toml
    scripts/limits/runs.sh gs-validation:lv-gs-val:limits/lv_gs.toml:ours_gpu_tri_comb_lv2a3,ours_gpu_tri_comb_lv2f3
    $M scripts/limits/lv_oracle_lidar.py --every 1 --rules compact3 --out lv-oracle-lidar-all [--cap 1024]
    $M scripts/limits/lv_table.py lv-gs-val:ours_gpu_tri_comb_lv2a3 lv-gs-val:ours_gpu_tri_comb_lv2f3 \
        --ref ref2-gpu-gs-val:ours_gpu_tri_comb --oracle <oracle csv> --rule compact3       # section 5 tables
    $M scripts/limits/lv_lookup_bench.py --every 5 --level1 --variants ...           # structural numbers
    $M scripts/limits/lv_oracle_l3.py --every 5 [--rule2 compact3]                    # level 3 (section 6)
    bash scripts/limits/lv_m4.sh; $M scripts/limits/lv_cross_table.py lv-cross-all5bu <methods>   # section 5b
    $M scripts/limits/lv_ho_config.py                                                 # section 5c configs
    scripts/limits/runs.sh gs-test:lv-ho-gs-test:limits/lv_ho_gs.toml:ours_gpu_tri_comb,ours_gpu_tri_comb_lv2o3 \
        fw:lv-ho-fw:limits/lv_ho_fw.toml:ours_gpu_tri_comb,ours_gpu_tri_comb_lv2o3   # held-out run
    $M scripts/limits/lv_ho_table.py lv-ho-gs-test outbound; $M scripts/limits/lv_ho_table.py lv-ho-fw freeway
    $M scripts/limits/compare.py lv-ho-fw:ours_gpu_tri_comb ref2-gpu-fw:ours_gpu_tri_comb   # reference = ref2
