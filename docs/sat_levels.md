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
