# Coverage of the hypothesis list against the TLS map (Oxford Spires, tuning set)

Agent study, night of 2026-12-02 to 2026-12-03. Question: how do we get the true place into the first K hypotheses
of the vote more often, above all indoors and far from a virtual-scan viewpoint. The decision rule is not part of
this study; another agent builds a check with the scan points that decides between the first hypotheses.
Code: [cand_cover.py](../scripts/spires/cand_cover.py). Outputs: `data/work/demos/spires_tls/cand/` (main checkout;
result files `runs/*.jsonl`, tables `tables.md`, `cost.md`, `indoor_*.md`).

**ORACLE diagnosis.** Every coverage number below reads the true pose, on the evaluation side only. No method reads
it. The map builder reads only the TLS cloud (viewpoints, virtual scans).

## Summary of part 4 (neighbour count `take` of the triples; section 8)

- `engine.take` (existing value; map and query) was set on the map side only (query 8) and on both sides, 12, 16
  and 24; objects + top-view corners, submaps, single view, 50 groups, 5 m grid. The GPU pool kernel holds at most 8
  neighbours, so a query take above 8 runs the same rule on the processor (`core.tuples` rule) and hands the triples
  to the unchanged GPU pipeline; engine ms of those rows include about 3.7 ms of processor pool. Reference check:
  take 8 through the processor pool gives 76.8 / 79.4% (994 / 1,028 queries), the same as the GPU kernel.
- **No gain beyond 1 point.** Coverage@5 (all): map side only 79.6 / 79.6 / 79.3% (take 12 / 16 / 24); both sides
  76.4 / 74.3 / 70.6% with the default query cap of 1,024 triples (the cap binds: it keeps the largest spans), and
  80.4 / 79.8% (take 12 / 16) with a query cap that does not bind (4,096 / 8,192). The query cap alone (take 8, cap
  4,096) gives 80.1%. Christ Church upper floor stays at 2.5-4.4% at K = 5 in every row. Best row: take 12 on both
  sides, cap 4,096: 78.1 / 80.4% (K = 1 / 5), indoor 28.0%, outdoor 97.6%, > 5 m from a viewpoint 39.8%, but 47 ms
  (processor pool included) and 1.9 million map triples (0.78 million at take 8).
- **The true triples do reach the table, the coverage does not follow.** Upper floor, true triples in the engine's
  table per query (median): 0 (take 8), 6 (12 / 12), 16 (16 / 16), 61 (24 / 24); outdoors 18 -> 95 -> 272 -> 960. The
  map triples grow as fast (x 2.5, x 4.5, x 9.8), so the false votes grow with the true ones. The neighbour rule is
  not what limits the coverage; the upper floor stays lost to places on other floors.
- With the 2.5 m grid (take 12 map side): 82.1% (2.5 m, take 8: 82.2%). With joined views (r = 7.1 m, take 12 map
  side): 80.3% against 78.7% with take 8 (the joined views pay off a little with more neighbours) and 79.4% without
  joined views.
- Tuple selection: with take 12 (map side) and no selection 79.5% against 79.6% with the 20% selection; the selection
  does not need to change.

## Summary of part 3 (map triples across neighbouring viewpoints; section 7)

- Map-builder option `@nb<r>` (off by default; engine matching unchanged): the view of a viewpoint also holds the
  landmarks of the viewpoints within r m (horizontal) whose height differs by less than 1.5 m. On a regular grid
  r = 3 m adds nothing on the 5 m grid (the nearest neighbours are 5 m away), so r = 5 m (4 neighbours) and 7.1 m
  (8 neighbours) were run on the 5 m grid and r = 2.5 m and 3.6 m on the 2.5 m grid. Objects + top-view corners,
  submaps, single view, 50 groups.
- **No useful gain.** Coverage@5, all / indoor / outdoor / Christ Church upper floor: 5 m grid 79.4 / 27.7 / 96.5 / 3.8%
  -> r = 5: 78.9 / 27.1 / 96.0 / 2.5%, r = 7.1: 78.7 / 27.4 / 95.6 / 3.1%; 2.5 m grid 82.2 / 34.9 / 97.8 / 8.2% ->
  r = 2.5: 82.5 / 37.4 / 97.4 / 8.8%, r = 3.6: 82.8 / 39.6 / 97.0 / 9.4%. Beyond 5 m from a viewpoint: 35.8 -> 36.4 /
  34.7% (5 m grid), 42.6 -> 45.5 / 47.7% (2.5 m grid). Outdoor falls by 0.5-0.9 points. Engine 3.2 -> 3.9-4.5 ms (5 m)
  and 14.9 -> 17.7-19.1 ms (2.5 m).
- **The cause is not removed.** The true triples seen together in one view rise upstairs (2.5 m grid: 5 -> 12 per
  query, median), but the engine's map table holds no more of them (median 1 per query before and after; outdoor
  21 -> 9). Reason: the engine forms a map triple from each landmark and 2 of its 8 nearest landmarks in the view; in a
  joined view these nearest landmarks are other landmarks, so the triples change rather than add. The tuple
  selection (`cap_random`, drop 0.2: a cap on the triples per descriptor cell, not per view) removes 20% in every
  map; it binds by construction. No growing-horizon run (the option did not help).

## Summary of part 2 (lead's request of 2026-12-03; section 6)

- **Detector time** (one thread, 40 tuning queries, load average 7.5-8.9 of 16 logical processors from other jobs):
  top-view corners 10.6 ms per scan and 100 ms per 1 s submap (median); objects 25.8 and 198 ms; both 35.9 and
  314 ms. The top-view detector costs half of the objects per submap.
- **Fewer corners per query** (the strongest N by response, query side only; 5 m map, 50 groups): coverage@5 48.6 /
  68.5 / 73.5 / 76.0 / 78.1 / 78.4% for N = 16 / 32 / 48 / 64 / 96 / all (median 128). The strongest 96 keep the
  coverage; 64 lose 2.4 points. Objects + strongest 64 corners: 77.2% (all corners: 79.4%). The cap does not save
  detector time (the corners are found first, then cut); it saves engine time only on single views.
- **Single scans** (5 m map of virtual single scans, 50 groups): coverage@5 objects 45.8%, top-view corners 63.8%,
  objects + top-view corners **73.3%** (indoor 16.8%, outdoor 91.9%). The decision-rule reference (objects, 8
  groups) is reproduced: 54 found of 1,294.
- **Growing horizon** (round-7 values: views every 10 m over at most 60 m; submaps; 50 groups): objects 81.0%, top-view
  corners 87.1%, **objects + strongest 64 corners per view 87.5% (indoor 49.5%, outdoor 100.0%, > 5 m from a
  viewpoint 63.1%)**, engine 25-33 ms. Reference check: objects, 8 groups, unchanged decision 764 / 6 / 0 found (round 7:
  764). Without a per-view cap, objects + all corners exceed the count kernel (more than about 2,150 query landmarks;
  66 queries refused).
- **Upper floor of Christ Church** (159 queries): (a) a group within 2 m is in the list of 50 for only 5.7% (5 m map)
  and 12.6% (2.5 m); (b) the first group lies on another floor in 95% (median |dz| 4.7 m) and 50 m away (median);
  (c) a z test of the pose against the viewpoint heights removes true groups too (outdoor coverage@5 96.5 to 91.8%)
  and helps nothing upstairs; the corner height is already in the 3D triple; (d) the wrong groups are not along the
  long axis of a room (angle uniform, rooms not elongated). **Cause: the true triples are missing in the map.** Per
  upper-floor query only 6 query triples (median) have all three landmarks found again on the 5 m map and 1 of them
  lies in one map view (ground floor: 80 and 18); on the 2.5 m map 66 and 5. Other places, mostly on another floor,
  win with more votes.
- **3 m grid** for objects + top-view corners (from part 1): 81.1% at K = 5, indoor 31.5%, 11.2 ms, 37,236 map
  landmarks and 2.2 million map triples (5 m: 79.4%, 3.2 ms, 18,749 and 0.78 million; 2.5 m: 82.2%, 14.9 ms, 46,776 and
  3.2 million).

## Summary

- **Reference reproduced.** Objects, triples `ours_gpu_tri_comb`, TLS virtual 1 s submaps on the 5 m grid, list of
  8 hypotheses (unchanged engine): 440 found / 1 near / 0 wrong place, as in the bench report. Coverage@1 51.4%,
  coverage@5 52.6% (all 1,294 tuning queries), indoor 6.2% at K = 5.
- **The list was short.** The triples return `groups = 8` hypotheses (an existing engine value; the kernels allow
  at most 64). With `engine.groups = 50` the coverage of the objects rises to 58.1 / 60.4 / 61.4 / 61.7% at
  K = 1 / 5 / 20 / 50. The longer list also changes the vote (more vote bins enter the pooled fits), so even K = 1
  rises. It costs 0.4 ms (1.39 to 1.81 ms). No code change was needed.
- **Best landmark for ranking: top-view corners (`topview@r03`).** Alone (5 m map, 50 groups): 78.4% at K = 5
  (indoor 24.3%, outdoor 96.3%). With the objects in one set (two tags): 79.4% at K = 5, engine 3.2 ms, 174
  landmarks per query. The decision rule (count ratio) cannot use these lists (14 to 197 found), but the scan-point
  check does not need it.
- **Map density helps every landmark.** Objects, 5 m / 3 m / 2.5 m grid: 60.4 / 69.6 / 71.9% at K = 5. Objects with
  top-view corners on the 2.5 m grid: **82.2% at K = 5, indoor 34.9%, outdoor 97.8%, > 5 m from a viewpoint 42.6%**,
  but engine 14.9 ms and 3.2 million map triples (three sites).
- **Indoors, the limit is the upper floor of Christ Church (the hall and the rooms at z > 5.3 m), not the number of
  landmarks.** On the ground floor of Christ Church the best variant covers 73.5% of the indoor queries (K = 5);
  on the upper floor 8.2%, although 67% of the query objects are found again within 1 m there (median 23 per query).
  A group within 10 m of the truth is in the list of 50 for 67.9% of the upper-floor queries: the vote finds the
  area but not the pose within 2 m. Keble College indoor: 40.0% within 2 m, 58.3% within 10 m (K = 5).
- **The map builder rule "seen in at least 2 views" removes half of the indoor landmarks** on the 5 m grid: found
  again within 1 m indoors 27.6% (objects) with the rule, 58.5% without it (`@o1`). For the vote this gives less:
  objects 60.4 to 62.1%, objects with top-view corners 79.4 to 80.8% (indoor 27.7 to 31.5%) at K = 5.
- **No gain or small gain:** quads (26.9% objects, 64.7% top-view corners at K = 5), ellipsoids (63.4%), unions
  with ellipsoids (64.5%), lower object thresholds (62.7%), hash radius 1.0 / 1.2 (+3.4 / +4.4 points for the
  objects, +0.8 points with top-view corners), fit radius 0.7 (no change), minimum span 2 m, query cap 2,048,
  no map tuple selection (all within 1 point).

**Recommendation.** Combine the scan-point check with (1) **objects + top-view corners, 5 m grid, 50 groups**
(79.4% at K = 5, 3.2 ms, map 18,749 landmarks) and, where map size and 15 ms are acceptable, (2) **the same on the
2.5 m grid** (82.2% at K = 5, indoor 34.9%). Five hypotheses are enough: K = 20 adds at most 0.6 points to K = 5.
Both are measured on the tuning set only.

## 1. Set-up

- Queries: the 1,294 tuning queries of the bench (1 s submaps; 321 indoor, 973 outdoor). No validation sequence
  and no locked site was run or opened.
- Engine and methods unchanged: `configs/spires/e2e.toml` through `tls_e2e.py` (triples `ours_gpu_tri_comb`, quads
  `v3_quat_nb_q`). The query landmarks are levelled with the IMU gravity (as tls_e2e.py). New behaviour only through
  existing configuration values given as a patch: `engine.groups` (triples) and `vote.groups` (quads), the list
  length, 8 by default; `engine.hash_radius`, `engine.fit_radius`, `engine.min_span`, `engine.query_cap`,
  `map_select.drop`. With no patch the reference result is unchanged (440 / 1 / 0, 150 / 2 / 0 for the quads).
- Maps: TLS virtual 1 s submaps (5 virtual scans of the QT64 pattern on a 1 m line), viewpoints on a grid (5 m and
  3 m stored, 2.5 m built here) 1.6 m above every floor; the detectors with their hand-held values; landmarks merged
  by the map builder (0.6 m, seen in at least 2 views; `@o1`: at least 1 view).
- Landmark unions (`a+b`): one landmark set, each detector with its own tag, merged per tag by the map builder (as
  the round-5 combined front-end); the engine treats the tags alike (tag weight 1).
- New detector variants (tuning only, both sides): `objects@lo` (min_points 3, min_extent_z 0.15, min_height 0.2)
  and `objects@fp8` (max_footprint 8 m instead of 4 m).
- **Coverage@K** (ORACLE): share of the queries with a hypothesis group within 2 m (horizontal) and 5 deg (heading
  of the levelled query frame) of the truth among the first K groups in decision order (highest count, ties by
  votes, an accepted group first). K = 20 and 50 only for lists of 50.
- Distance to the viewpoint: 3D distance of the true position to the nearest viewpoint of the stored 5 m grid, the
  same bins for every variant (0-2 m: 440 queries, 2-5 m: 678, > 5 m: 176).
- Engine ms: median `backend_s` per query, exclusive GPU lock. Rows of the dense maps (3 m, 2.5 m, hash 1.2) have
  0.3-0.7 million candidates per query and vary more; some of them ran while a processor-only diagnosis job ran.

## 2. Coverage@K (ORACLE diagnosis; % of 1,294 tuning queries)

Variant names: `<landmarks>_<map>_<method>_g<list length>[_<patch>]`; map `v5sub` = 5 m grid, `v3sub`, `v2.5sub`;
`@o1` = map builder keeps landmarks seen in 1 view; `h10`, `h12` = hash radius 1.0, 1.2 m (default 0.8);
`f07` = fit radius 0.7 m (default 0.5); `s2` = min span 2 m (default 4); `c2048` = query cap 2,048 (default 1,024);
`sel0` = no map tuple selection (default drops 20%). Map tuples: sum of the three sites.

### 2.1 Baseline and list length (step 1)

| variant | K=1 | K=5 | K=20 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 m | K=5 vp 2-5 m | K=5 vp > 5 m | landmarks per query (median) | engine ms (median) | map landmarks / map tuples (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| objects_v5sub_tri_g8 (reference) | 51.4 | 52.6 | - | - | 6.2 | 67.8 | 65.7 | 53.1 | 17.6 | 46 | 1.39 | 10,488 / 446,543 |
| objects_v5sub_tri_g50 | 58.1 | 60.4 | 61.4 | 61.7 | 9.3 | 77.3 | 73.9 | 62.1 | 20.5 | 46 | 1.81 | 10,488 / 446,543 |
| objects_v5sub_quad_g8 | 19.6 | 20.5 | - | - | 1.6 | 26.7 | 26.4 | 20.5 | 5.7 | 46 | 1.71 | 10,488 / 212,770 |
| objects_v5sub_quad_g50 | 24.7 | 26.9 | 27.8 | 28.1 | 2.2 | 35.0 | 35.5 | 26.4 | 7.4 | 46 | 2.91 | 10,488 / 212,770 |
| ell_v5sub_tri_g50 | 61.7 | 63.4 | 65.1 | 65.6 | 7.2 | 81.9 | 79.1 | 65.0 | 17.6 | 96 | 2.04 | 24,465 / 1,292,882 |
| ell_v5sub_quad_g50 | 8.2 | 9.0 | 9.4 | 9.6 | 0.6 | 11.7 | 8.9 | 10.3 | 4.0 | 96 | 3.31 | 24,465 / 600,933 |
| topview@r03_v5sub_tri_g8 | 73.7 | 75.7 | - | - | 22.4 | 93.3 | 90.7 | 78.2 | 29.0 | 128 | 2.37 | 8,261 / 357,383 |
| topview@r03_v5sub_tri_g50 | 75.4 | 78.4 | 79.1 | 79.2 | 24.3 | 96.3 | 92.3 | 80.8 | 34.7 | 128 | 5.94 | 8,261 / 357,383 |
| topview@r03_v5sub_quad_g50 | 63.3 | 64.7 | 65.0 | 65.0 | 10.9 | 82.4 | 81.8 | 66.2 | 15.9 | 128 | 4.01 | 8,261 / 167,477 |

Check of the decision (the reference row only; found / near / wrong place): objects, triples, 8 groups 440 / 1 / 0;
quads, 8 groups 150 / 2 / 0 (as the bench report). With 50 groups the unchanged decision finds less (triples 319 /
1 / 0), because the ratio rule sees more rivals. Side note, not a result of this study: objects + top-view corners
with 8 groups give 456 / 1 / 0 with the unchanged decision (`objects@fp8+topview@r03`: 481 / 0 / 0; tuning only).

The miss counts of the bench report (13.1: true place first in 863 of 1,294, lower in 17, not in the list in 414)
are not comparable one to one: that count uses 2 m only (no heading) and the scale-space front-end, which was
not run here.

### 2.2 Map density (step 2)

| variant | K=1 | K=5 | K=20 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 m | K=5 vp 2-5 m | K=5 vp > 5 m | landmarks per query (median) | engine ms (median) | map landmarks / map tuples (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| objects_v3sub_tri_g50 | 67.7 | 69.6 | 70.5 | 70.9 | 12.1 | 88.6 | 83.2 | 73.0 | 22.7 | 46 | 1.95 | 21,657 / 1,365,693 |
| objects_v2.5sub_tri_g50 | 70.6 | 71.9 | 72.4 | 72.8 | 14.0 | 91.0 | 85.9 | 74.2 | 27.8 | 46 | 2.03 | 27,305 / 1,987,230 |
| objects_v5sub@o1_tri_g50 | 60.4 | 62.1 | 63.0 | 63.3 | 10.9 | 79.0 | 75.7 | 64.0 | 21.0 | 46 | 1.83 | 21,979 / 597,985 |
| objects_v3sub@o1_tri_g50 | 68.5 | 70.0 | 70.3 | 70.5 | 15.0 | 88.2 | 84.1 | 72.6 | 25.0 | 46 | 1.99 | 35,178 / 1,547,467 |
| ell_v5sub@o1_tri_g50 | 61.4 | 63.1 | 64.2 | 64.9 | 9.3 | 80.8 | 77.3 | 64.7 | 21.0 | 96 | 2.03 | 47,938 / 1,630,405 |
| topview@r03_v3sub_tri_g50 | 78.3 | 80.8 | 81.2 | 81.3 | 27.7 | 98.3 | 93.2 | 83.2 | 40.3 | 128 | 14.23 | 15,579 / 962,228 |
| topview@r03_v2.5sub_tri_g50 | 78.9 | 81.7 | 81.8 | 81.8 | 32.4 | 97.9 | 93.9 | 83.5 | 44.3 | 128 | 17.70 | 19,471 / 1,388,487 |
| topview@r03_v5sub@o1_tri_g50 | 77.3 | 79.9 | 80.3 | 80.3 | 29.6 | 96.5 | 92.7 | 81.9 | 40.3 | 128 | 7.43 | 16,630 / 441,695 |

Viewpoints (true positions against the grid; 3D distance): on the 5 m grid 33% of the Christ Church indoor
queries and 60% of the Keble College indoor queries are more than 5 m from a viewpoint (outdoor 3-12%); on the 3 m
grid 13% and 0%. Christ Church keeps 8% of the outdoor queries beyond 5 m on the 3 m grid: there the floor test
finds no viewpoint. A second viewpoint height was not tried (the sensor is 0.2-0.4 m above the viewpoints, median).

Build of the 2.5 m map (objects and top-view corners together; virtual submaps on the graphics processor,
detectors in 3 processes): Christ Church 1,442 viewpoints in 66 s, Keble College 879 in 39 s, Observatory Quarter
550 in 28 s (the 5 m grid: 359 / 217 / 134). Stored landmark files 11 MB (objects) and 8.9 MB (top-view corners) for
the three sites. First map load with the triple build: 9.3 s for the three sites (5 m: 2.4 s).

### 2.3 More landmarks per query (step 3)

| variant | K=1 | K=5 | K=20 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 m | K=5 vp 2-5 m | K=5 vp > 5 m | landmarks per query (median) | engine ms (median) | map landmarks / map tuples (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| objects@lo_v5sub_tri_g50 | 60.6 | 62.7 | 63.7 | 64.1 | 10.3 | 80.0 | 76.4 | 65.8 | 16.5 | 64 | 1.91 | 16,208 / 735,082 |
| objects@fp8_v5sub_tri_g50 | 65.2 | 67.5 | 68.2 | 68.5 | 11.5 | 85.9 | 81.4 | 69.9 | 23.3 | 51 | 1.85 | 12,206 / 547,967 |
| objects+ell_v5sub_tri_g50 | 63.5 | 64.5 | 65.5 | 65.5 | 11.8 | 81.8 | 78.0 | 67.4 | 19.3 | 141 | 2.36 | 34,953 / 1,764,825 |
| objects+edges:curv_v5sub_tri_g50 | 68.2 | 69.9 | 70.9 | 73.0 | 10.3 | 89.6 | 85.5 | 72.1 | 22.7 | 92 | 5.17 | 14,869 / 682,762 |
| objects+edges:vert_v5sub_tri_g50 | 74.3 | 76.2 | 78.1 | 79.6 | 24.0 | 93.4 | 90.7 | 78.6 | 30.7 | 115 | 5.87 | 16,779 / 724,177 |
| objects+topview@r03_v5sub_tri_g8 | 74.3 | 75.7 | - | - | 23.4 | 93.0 | 90.2 | 78.6 | 28.4 | 174 | 2.37 | 18,749 / 779,441 |
| **objects+topview@r03_v5sub_tri_g50** | 76.8 | 79.4 | 80.0 | 80.1 | 27.7 | 96.5 | 93.2 | 81.9 | 35.8 | 174 | 3.15 | 18,749 / 779,441 |
| objects+topview@r03+edges:vert_v5sub_tri_g50 | 76.6 | 79.4 | 79.6 | 81.0 | 29.9 | 95.7 | 93.0 | 81.6 | 36.9 | 243 | 4.87 | 25,040 / 963,880 |
| objects@fp8+topview@r03_v5sub_tri_g50 | 77.0 | 79.3 | 79.6 | 79.7 | 27.7 | 96.3 | 93.0 | 81.3 | 37.5 | 180 | 3.15 | 20,467 / 861,972 |
| objects+topview@r03_v5sub@o1_tri_g50 | 77.7 | 80.8 | 81.1 | 81.1 | 31.5 | 97.0 | 93.6 | 83.2 | 39.2 | 174 | 3.84 | 38,609 / 963,799 |
| objects+topview@r03_v3sub_tri_g50 | 78.4 | 81.1 | 81.4 | 81.4 | 31.5 | 97.5 | 93.0 | 83.9 | 40.9 | 174 | 11.20 | 37,236 / 2,216,089 |
| objects+topview@r03_v2.5sub_tri_g8 | 77.0 | 78.4 | - | - | 27.1 | 95.4 | 92.0 | 81.1 | 34.1 | 174 | 4.97 | 46,776 / 3,217,419 |
| **objects+topview@r03_v2.5sub_tri_g50** | 79.7 | 82.2 | 82.5 | 82.5 | 34.9 | 97.8 | 93.9 | 85.0 | 42.6 | 174 | 14.86 | 46,776 / 3,217,419 |

Query extraction of the two new object variants: 1,294 submaps in 229 s (3 processes, both variants, cloud
loading included). The front-end time of the top-view corners is in the bench report (82 ms per submap).

### 2.4 Tolerance and tuple limits (step 4; existing engine values)

| variant | K=1 | K=5 | K=20 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 m | K=5 vp 2-5 m | K=5 vp > 5 m | landmarks per query (median) | engine ms (median) | map landmarks / map tuples (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| objects_v5sub_tri_g50_h10 | 61.6 | 63.8 | 64.5 | 64.7 | 10.6 | 81.4 | 77.5 | 66.1 | 21.0 | 46 | 1.92 | 10,488 / 446,543 |
| objects_v5sub_tri_g50_h12 | 62.8 | 64.8 | 65.7 | 65.7 | 12.1 | 82.2 | 78.0 | 67.3 | 22.7 | 46 | 2.10 | 10,488 / 446,543 |
| objects_v5sub_tri_g50_f07 | 58.1 | 60.4 | 61.4 | 61.7 | 9.3 | 77.3 | 73.9 | 62.1 | 20.5 | 46 | 1.73 | 10,488 / 446,543 |
| objects_v5sub_tri_g50_h10f07 | 61.7 | 64.3 | 64.9 | 65.0 | 11.5 | 81.7 | 78.0 | 66.5 | 21.6 | 46 | 1.94 | 10,488 / 446,543 |
| objects+topview@r03_v5sub_tri_g50_h12 | 77.7 | 80.2 | 80.4 | 80.6 | 29.6 | 96.9 | 93.9 | 82.2 | 38.6 | 174 | 17.62 | 18,749 / 779,441 |
| topview@r03_v5sub_tri_g50_h12 | 75.5 | 78.1 | 78.8 | 78.9 | 24.0 | 96.0 | 92.0 | 80.7 | 33.5 | 128 | 20.45 | 8,261 / 357,383 |
| objects_v5sub_tri_g50_s2 | 58.8 | 60.6 | 61.8 | 62.1 | 9.7 | 77.4 | 73.9 | 62.2 | 21.0 | 46 | 1.75 | 10,488 / 463,076 |
| objects_v2.5sub_tri_g50_s2 | 70.4 | 71.8 | 72.3 | 72.4 | 14.3 | 90.8 | 86.1 | 74.0 | 27.3 | 46 | 2.12 | 27,305 / 2,073,319 |
| objects+topview@r03_v5sub_tri_g50_s2 | 76.7 | 79.1 | 79.4 | 79.4 | 26.5 | 96.4 | 92.0 | 81.7 | 36.4 | 174 | 4.87 | 18,749 / 919,448 |
| objects+topview@r03_v5sub_tri_g50_c2048 | 77.8 | 80.1 | 80.4 | 80.4 | 27.7 | 97.4 | 93.4 | 82.9 | 36.4 | 174 | 9.29 | 18,749 / 779,441 |
| objects_v5sub_tri_g50_sel0 | 59.2 | 61.0 | 61.7 | 62.1 | 10.0 | 77.8 | 74.8 | 62.2 | 21.6 | 46 | 1.85 | 10,488 / 557,125 |
| objects+topview@r03_v2.5sub_tri_g50_sel0 | 78.4 | 81.3 | 81.5 | 81.5 | 31.2 | 97.8 | 93.6 | 83.8 | 40.9 | 174 | 28.85 | 46,776 / 4,021,597 |

The hash radius helps the objects (+3.4 points at 1.0 m, +4.4 at 1.2 m, K = 5) and almost not the set with
top-view corners (+0.8). The fit radius does nothing alone: at a hash radius of 0.8 m the residual gate of 0.5 m does
not bind. The neighbour-bin option of the hash does not exist for the triples; the hash was not changed.

## 3. What limits the indoor queries (step 5)

ORACLE, tuning, 1 s submaps (`indoor_*.md`). Found again = query landmark with a merged map landmark within 1 m at
the true pose. Median per query (25th, 75th percentile).

5 m grid, map builder unchanged:

| detector | env | query landmarks | found again (count) | found again % (pooled) | queries with >= 4 found | map landmarks within 20 m |
|---|---|---|---|---|---|---|
| objects | indoor | 28 (18, 38) | 7 (3, 11) | 27.6 | 74.1% | 301 |
| objects | outdoor | 52 (41, 75) | 34 (26, 49) | 64.0 | 100% | 277 |
| ellipsoids | indoor | 49 (37, 65) | 12 (9, 18) | 30.0 | 97.8% | 862 |
| top-view corners | indoor | 101 (83, 110) | 29 (21, 38) | 36.3 | 94.1% | 309 |
| top-view corners | outdoor | 144 (117, 174) | 111 (92, 130) | 75.0 | 100% | 297 |
| edges:vert | indoor | 73 (48, 92) | 25 (17, 33) | 37.8 | 95.6% | 237 |
| edges:curv | indoor | 45 (31, 61) | 14 (8, 21) | 32.8 | 91.9% | 163 |

Found again % indoors by map form (objects / top-view corners): 5 m 27.6 / 36.3; 5 m `@o1` 58.5 / 63.3; 3 m 49.6 /
55.7; 2.5 m 62.8 / 67.3 (2.5 m: 18 and 67 found per query). On the 5 m grid the share falls with the distance to
the viewpoint (objects indoor 35.5 / 27.8 / 23.0% at 0-2 / 2-5 / > 5 m); with `@o1` it hardly does (60.2 / 59.1 /
56.6%). Indoors the rule "seen in at least 2 views" removes the landmarks that only one virtual submap sees.

But on the 2.5 m map the indoor coverage stays low although enough landmarks are found again. By place (objects +
top-view corners, 2.5 m, 50 groups; ORACLE):

| queries | number | K=5, 2 m and 5 deg | K=5, 2 m | K=5, 10 m | K=50, 2 m | K=50, 10 m |
|---|---|---|---|---|---|---|
| Christ Church indoor, ground floor (z <= 5.3 m) | 102 | 73.5 | 73.5 | 74.5 | 74.5 | 77.5 |
| Christ Church indoor, upper floor (z > 5.3 m: hall, rooms) | 159 | 8.2 | 8.8 | 32.1 | 12.6 | 67.9 |
| Keble College indoor | 60 | 40.0 | 40.0 | 58.3 | 46.7 | 95.0 |
| outdoor | 973 | 97.8 | 97.8 | 97.8 | 97.9 | 98.3 |

On the Christ Church upper floor the query objects are found again at 67% (23 per query) and the top-view corners
at 64% (68 per query), and 26% of these queries have no viewpoint within 3 m (horizontal) and 1 m (height). The
heading is not the problem (2 m with and without the heading test agree). The vote puts a group 2-10 m from the
truth into the list (67.9% within 10 m at K = 50), not within 2 m. Likely cause (not measured): a repetitive room
(long rows of tables and benches in the hall) gives several poses with similar counts, and the pooled fit of a
small room is weak. The minimum span (2 m instead of 4 m), the query cap and the hash radius do not change it.

**Most promising landmark indoors: top-view corners** (101 per query indoors, 36% found again on the 5 m map and 67%
on the 2.5 m map; coverage indoors at K = 5: 24.3% alone and 27.7% with the objects on the 5 m map, 32.4% / 34.9% on
the 2.5 m map, against 9.3% for the objects alone). The near-vertical edges come second (objects + edges:vert 24.0%).
For the upper floor of Christ Church a check that can move a hypothesis by up to 10 m (local search around the first
hypotheses) would reach more than a better landmark.

## 4. What failed or gave little

- Quads (`v3_quat_nb_q`): 26.9% (objects), 9.0% (ellipsoids), 64.7% (top-view corners) at K = 5, all below the
  triples.
- Ellipsoids in the union with the objects: 64.5% (the objects alone with 50 groups: 60.4%; with top-view corners
  79.4%).
- Lower object thresholds (`objects@lo`): +2.3 points; larger footprints (`objects@fp8`): +7.1 points alone, +0
  with the top-view corners.
- Fit radius, minimum span, query cap, no map tuple selection: within 1 point.
- Engine time of the dense maps: 11-18 ms on the 3 m and 2.5 m grids with top-view corners (0.4-0.7 million
  candidates per query), 29 ms without the map tuple selection.

## 5. Caveats

- Tuning set only; the coverage numbers were not checked on validation.
- Coverage counts groups in the list; it says nothing about how the scan-point check will separate them.
- The bins by viewpoint distance use the 5 m grid for every map; on a denser grid the queries are nearer to a
  viewpoint than the bin says.
- Engine times are medians of one run each; the dense-map rows vary (see 1).

## 6. Part 2 (lead's request of 2026-12-03)

Same rules: tuning set, engine unchanged, ORACLE coverage. New code: `cand_cover.py` (`run --variant v5scan`,
`--grow L,d`, query cap `detector#N`, group records, command `timing`), [cand_floor.py](../scripts/spires/cand_floor.py),
[cand_triples.py](../scripts/spires/cand_triples.py). Tables in `cand/`: `tables.md`, `timing.md`, `floor.md`,
`triples_*.md`.

### 6.1 Lean front-end

**What the top-view detector does.** It levels the cloud with the IMU, takes the height above the local ground
(lowest point of the 3 x 3 cells of 2 m) and draws one binary occupancy image (0.15 m pixels) for each of two height
bands (0.5-2 m and 2-5 m above the ground). It finds corners in each image with the Harris response, keeps local
maxima above 0.3 times the response of an ideal wall corner and suppresses weaker ones within 1 m. Each corner is a
landmark at the pixel centre, at the ground height plus the middle of its band.

**Values that depend on the scanner:** `min_range` 1 m and `max_range` 40 m (horizontal crop around the sensor; none
for the TLS), `blur` 0.15 m (closes the gaps between the rings of a 64-beam scanner at range), `pixel` 0.15 m (point
spacing), and the 2 m ground cell (the ground must be seen near the sensor; the field of view of the scanner). The
image is binary, so the point density does not enter; `min_response` is relative to an ideal corner of the same
pixel and blur, so it does not depend on the scanner.

Detector time (`cand/timing.md`): one process, `OMP_NUM_THREADS=1`, OpenCV one thread, 40 tuning queries spread over
the set, median of 3 runs per cloud after a warm-up, the cloud loaded and levelled outside the clock. The machine was
not idle: load average 7.5 before and 8.9 after (16 logical processors; other agents' jobs).

| detector | cloud | points (median) | ms median | ms p90 | landmarks (median) |
|---|---|---|---|---|---|
| top-view corners | scan | 60,248 | 10.6 | 13.0 | 36 |
| top-view corners | 1 s submap | 663,494 | 100.3 | 131.8 | 124 |
| objects | scan | 60,248 | 25.8 | 37.1 | 31 |
| objects | 1 s submap | 663,494 | 197.5 | 329.5 | 46 |
| both, one after the other | scan | 60,248 | 35.9 | 49.5 | 68 |
| both, one after the other | 1 s submap | 663,494 | 313.5 | 438.3 | 172 |

Landmarks per query against coverage (submaps, 5 m map, 50 groups; `#N` = the strongest N top-view corners of the
query by response; the map is unchanged):

| variant | landmarks per query (median) | K=1 | K=5 | K=5 indoor | K=5 outdoor | engine ms (median) |
|---|---|---|---|---|---|---|
| top-view corners #16 | 16 | 41.0 | 48.6 | 10.3 | 61.3 | 1.95 |
| top-view corners #32 | 32 | 63.4 | 68.5 | 19.6 | 84.6 | 2.38 |
| top-view corners #48 | 48 | 70.4 | 73.5 | 21.8 | 90.5 | 2.95 |
| top-view corners #64 | 64 | 73.3 | 76.0 | 23.4 | 93.3 | 5.54 |
| top-view corners #96 | 96 | 75.0 | 78.1 | 23.4 | 96.1 | 6.32 |
| top-view corners, all | 128 | 75.4 | 78.4 | 24.3 | 96.3 | 5.94 |
| objects + top-view corners #32 | 78 | 71.3 | 73.6 | 23.4 | 90.2 | 2.68 |
| objects + top-view corners #64 | 110 | 74.3 | 77.2 | 26.2 | 94.0 | 2.93 |
| objects + top-view corners, all | 174 | 76.8 | 79.4 | 27.7 | 96.5 | 3.15 |

The strongest 96 corners keep the coverage (78.1 against 78.4%). The engine times do not fall in step with the
landmarks (5.5-6.3 ms from 64 corners up; the corner-only rows have 0.4-0.7 million candidates per query, the rows
with objects fewer); they are single runs. A cheaper detector setting was not found: the cap acts after the
detector, and the detector time is the ground grid and the two images, not the number of corners.

### 6.2 Single scans

Map of virtual single scans (5 m grid, form B of the bench), 50 groups unless noted:

| variant | landmarks per query (median) | K=1 | K=5 | K=20 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 / 2-5 / > 5 m | engine ms |
|---|---|---|---|---|---|---|---|---|---|
| objects, 8 groups (decision: 54 / 0 / 0 found) | 28 | 36.6 | 38.1 | - | - | 5.0 | 49.0 | 43.2 / 41.6 / 11.9 | 1.29 |
| objects | 28 | 42.5 | 45.8 | 47.4 | 48.4 | 5.0 | 59.3 | 54.1 / 49.1 / 12.5 | 1.68 |
| top-view corners | 32 | 55.6 | 63.8 | 66.8 | 67.2 | 12.1 | 80.8 | 81.4 / 65.5 / 13.1 | 2.13 |
| objects + top-view corners | 61 | 69.6 | 73.3 | 74.7 | 74.8 | 16.8 | 91.9 | 88.2 / 77.1 / 21.0 | 2.48 |

On single scans the hypothesis list is far better than the decision suggests: the true place is in the first 5 for
73.3% of the queries with objects + top-view corners (decision with objects: 4.2% found).

### 6.3 Growing horizon (rolling-window vote)

Round-7 values: views every d = 10 m of walk odometry behind the query, at most 60 m; the view landmarks moved into
the query frame by the odometry; triples inside each view, one vote (`query_views`, unchanged). A query at the start of a
walk is the single view. View landmarks of the top-view corners extracted for the 4,856 tuning views (252 s, 3
processes). Submaps, 5 m map:

| variant | landmarks per query (median) | K=1 | K=5 | K=50 | K=5 indoor | K=5 outdoor | K=5 vp 0-2 / 2-5 / > 5 m | engine ms |
|---|---|---|---|---|---|---|---|---|
| objects, 8 groups (decision: 764 / 6 / 0; round 7: 764) | 292 | 76.9 | 77.4 | - | 41.7 | 89.2 | 86.8 / 77.4 / 54.0 | 3.17 |
| objects | 292 | 80.0 | 81.0 | 81.5 | 43.0 | 93.5 | 89.3 / 81.9 / 56.8 | 3.66 |
| top-view corners | 849 | 84.2 | 87.1 | 87.2 | 48.3 | 99.9 | 95.0 / 88.5 / 61.9 | 33.34 |
| top-view corners #64 per view | 448 | 84.2 | 86.9 | 86.9 | 47.0 | 100.0 | 95.0 / 88.1 / 61.9 | 28.14 |
| **objects + top-view corners #64 per view** | 734 | 85.1 | 87.5 | 87.5 | 49.5 | 100.0 | 95.0 / 88.9 / 63.1 | 24.60 |
| objects + all top-view corners (66 queries refused) | 1122 | 80.9 | 84.2 | 84.4 | 57.0 | 93.1 | 92.0 / 85.3 / 60.2 | 30.06 |

The last row is not valid: 66 queries have more than about 2,150 landmarks, which the count kernel (`group_solve3`,
shared memory) refuses; they count as missed. A cap per view (`#64`) keeps the queries below the limit.

### 6.4 Upper floor of Christ Church

Objects + top-view corners, 50 groups (`cand/floor.md`, `cand/triples_*.md`; ORACLE). Upper floor = indoor queries
of Christ Church with the true sensor above z = 5.3 m (the hall and the rooms above the ground floor).

| map | queries | number | K=5 | K=50 | K=50, 2 m (no heading) | K=50, 10 m | K=5 after z test | first group: horizontal m (median) | first group: abs dz m (median) | first group on another floor (abs dz > 2 m) |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 m | CC ground floor | 102 | 63.7 | 64.7 | 65.7 | 72.5 | 52.9 | 0.2 | 0.14 | 14.7% |
| 5 m | CC upper floor | 159 | 3.8 | 4.4 | 5.7 | 32.7 | 0.0 | 50.2 | 4.65 | 95.0% |
| 5 m | Keble indoor | 60 | 30.0 | 33.3 | 46.7 | 81.7 | 11.7 | 19.8 | 0.89 | 30.0% |
| 5 m | outdoor | 973 | 96.5 | 96.9 | 96.9 | 98.0 | 91.8 | 0.1 | 0.14 | 0.1% |
| 2.5 m | CC ground floor | 102 | 73.5 | 74.5 | 74.5 | 77.5 | 59.8 | 0.1 | 0.12 | 17.6% |
| 2.5 m | CC upper floor | 159 | 8.2 | 8.2 | 12.6 | 67.9 | 2.5 | 42.0 | 4.56 | 90.6% |
| 2.5 m | outdoor | 973 | 97.8 | 97.9 | 97.9 | 98.3 | 93.2 | 0.1 | 0.13 | 0.0% |

- **(a)** A group within 2 m is in the list of 50 for 5.7% (5 m map) and 12.6% (2.5 m map) of the upper-floor
  queries. A longer list does not help.
- **(b)** The first group lies on another floor in 95% (5 m) and 91% (2.5 m) of them, median 42-50 m away. Map
  landmarks within 20 m (horizontal) of the truth: 254 of 455 (5 m map) lie more than 3 m above or below the truth's
  height. The map views are virtual 1 s submaps from one viewpoint, so a map triple seldom mixes floors; the mixing is
  in the vote, where the query matches places of another floor.
- **(c)** Z test of the pose (no ground truth): a hypothesis stays if a viewpoint of the 5 m grid lies within 5 m
  (horizontal) at a height within 1 m of the hypothesis. It removes the wrong first groups upstairs, but also true
  groups (54 of the outdoor queries lose their true group; coverage@5 outdoor 96.5 to 91.8%, ground floor 63.7 to
  52.9%) and leaves upstairs 0.0-2.5%. It is not useful as it is. The corner height (band) is already in the 3D
  positions of the triple.
- **(d)** Wrong first groups 2-15 m from the truth are rare upstairs (1 on the 5 m map, 27 on the 2.5 m map); their
  angle to the principal axis of the room is uniform (median 57 deg, 22% below 20 deg; uniform: 45 deg, 22%) and the
  rooms are not elongated (square root of the eigenvalue ratio 1.3). No repetition along a hall axis.
- **Cause: the true triples are missing in the map.** Query triples (approximation of the engine rule: each landmark
  with 2 of its 8 nearest within 25 m, sides 4-40 m), median per query:

| map | queries | landmarks | found again (1 m) | query triples | triples with 3 found | of them in one map view | queries with >= 3 such triples |
|---|---|---|---|---|---|---|---|
| 5 m | CC ground floor | 116 | 70 | 186 | 80 | 18 | 78% |
| 5 m | CC upper floor | 141 | 47 | 137 | 6 | 1 | 33% |
| 5 m | Keble indoor | 54 | 20 | 88 | 4 | 0 | 35% |
| 5 m | outdoor | 197 | 161 | 593 | 323 | 65 | 100% |
| 2.5 m | CC ground floor | 116 | 100 | 186 | 122 | 17 | 84% |
| 2.5 m | CC upper floor | 141 | 114 | 137 | 66 | 5 | 69% |
| 2.5 m | Keble indoor | 54 | 38 | 88 | 22 | 2 | 43% |
| 2.5 m | outdoor | 197 | 180 | 593 | 435 | 77 | 100% |

Upstairs the landmarks are found again on the 2.5 m map (114 of 141), but the three landmarks of a query triple
are seldom seen together from one viewpoint (5 per query against 17 on the ground floor and 77 outdoors): the rooms
are small, and a virtual submap from a viewpoint sees few of them. Map tuples are formed inside a view, so the true
votes are few and a place on another floor wins. Options to try next (not done): map triples from landmarks seen
together from nearby viewpoints (union of the views of neighbouring viewpoints on the same floor), or the growing
horizon (indoor 49.5% at K = 5, section 6.3).

## 7. Part 3: map triples across neighbouring viewpoints

Option `@nb<r>` of the map builder in `cand_cover.py` (`neighbour_views`, off by default): every observation (view n,
merged landmark) is also recorded for each neighbour view of n (viewpoints within r m horizontally, height difference
below 1.5 m). The landmarks are the merged landmarks of the map builder (0.6 m), so a joined view holds no
duplicates. The engine reads the views from these records and forms its triples inside them with its own rule
(each landmark with 2 of its 8 nearest in the view, spans 4-40 m) and its tuple selection. Nothing else changes.

ORACLE coverage, objects + top-view corners, submaps, single view, 50 groups (all 1,294 tuning queries):

| map | K=1 | K=5 | K=50 | K=5 indoor | K=5 outdoor | K=1 / K=5 CC upper floor (159) | K=5 vp 0-2 / 2-5 / > 5 m | engine ms | map landmarks / map triples (3 sites) | views: neighbours / landmarks per view (median, Christ Church) | build: views s / first load with triples s (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 m grid | 76.8 | 79.4 | 80.1 | 27.7 | 96.5 | 3.8 / 3.8 | 93.2 / 81.9 / 35.8 | 3.15 | 18,749 / 779,441 | 0 / 71 | - / 2.4 |
| 5 m, r = 5 m | 76.1 | 78.9 | 79.5 | 27.1 | 96.0 | 1.9 / 2.5 | 93.2 / 80.7 / 36.4 | 4.51 | 18,749 / 918,976 | 3 / 160 | 0.6 / 5.3 |
| 5 m, r = 7.1 m | 75.7 | 78.7 | 79.2 | 27.4 | 95.6 | 3.1 / 3.1 | 92.3 / 81.3 / 34.7 | 3.90 | 18,749 / 857,387 | 6 / 236 | 0.8 / 6.5 |
| 2.5 m grid | 79.7 | 82.2 | 82.5 | 34.9 | 97.8 | 8.2 / 8.2 | 93.9 / 85.0 / 42.6 | 14.86 | 46,776 / 3,217,419 | 0 / 87 | - / 9.3 |
| 2.5 m, r = 2.5 m | 79.8 | 82.5 | 82.9 | 37.4 | 97.4 | 8.8 / 8.8 | 93.9 / 84.8 / 45.5 | 19.14 | 46,776 / 3,476,612 | 3 / 204 | 2.6 / 22.6 |
| 2.5 m, r = 3.6 m | 80.0 | 82.8 | 83.1 | 39.6 | 97.0 | 9.4 / 9.4 | 94.3 / 84.4 / 47.7 | 17.72 | 46,776 / 3,005,071 | 6 / 288 | 3.4 / 24.9 |

Map triples are after the tuple selection. "build: views s" = merge and view join of the three sites (one process);
the first load builds the engine triples. The engine caches of the new maps were written to
`data/work/demos/spires_tls/demos/boreas/engine/` (the engine's path rule for a map folder under `cand/maps/`).

**Tuple selection.** `map_select = cap_random, drop 0.2`: a cap per descriptor cell of 1.6 (not per view), set so
that 20% of the map triples are removed. It binds in every map by construction (removed share 0.200 in all six
maps). With the joined views the cap per cell rises (Christ Church: 362 at r = 5 m, 1,718 at r = 2.5 m on the 2.5 m
grid).

**Is the cause removed?** ORACLE, median per query (mean in brackets): query triples with all three landmarks found
again within 1 m, of them seen together in one map view, of them in the engine's map table (`cand_triples.py`):

| map | CC upper floor: 3 found / one view / in the table | CC ground floor | outdoor |
|---|---|---|---|
| 5 m grid | 6 / 1 / 0 (0.8) | 80 / 18 / 4 (5.6) | 323 / 65 / 16 (19.5) |
| 5 m, r = 7.1 m | 6 / 3 / 1 (1.1) | 80 / 51 / 2 (4.7) | 323 / 210 / 10 (15.0) |
| 2.5 m grid | 66 / 5 / 1 (1.6) | 122 / 17 / 3 (5.8) | 435 / 77 / 21 (25.8) |
| 2.5 m, r = 3.6 m | 66 / 12 / 1 (1.9) | 122 / 48 / 1 (3.3) | 435 / 224 / 9 (15.8) |

The joined views put more true triples into one view (upstairs 5 -> 12 on the 2.5 m grid; outdoors 77 -> 224), but the
engine's map table does not hold more of them: upstairs 1 per query before and after, outdoors fewer (21 -> 9). The
engine forms a triple from a landmark and 2 of its 8 nearest landmarks in the view; in a joined view with 2-4 times
the landmarks the 8 nearest are other landmarks, so the triples change rather than add. Most true triples are
missing because of this neighbour rule (and the 20% selection), not because of the co-visibility alone. The upper
floor of Christ Church stays at 2.5-9.4% (K = 5). The outdoor coverage falls by 0.4-0.9 points (more chance
votes). The option does not help as specified; a test of it with a larger `take` was not run (that changes the
engine's map and query rule, outside this experiment). No growing-horizon run.

## 8. Part 4: neighbour count of the triples (`take`)

`engine.take` sets the map triples (each landmark with every 2 of its `take` nearest in a view; built by
`core/tuples.py`, any value) and the query triples (GPU kernel `kernels_tri.pool`, at most 8). Option of
`cand_cover.py run`: `--query-take` (part 4): with a value above 8 (or negative, for the check) the query triples
are formed by the same rule on the processor (`methods/ours.wide_pool`, largest span first, at most `query_cap`)
and handed to the unchanged GPU pipeline (lookup, fits, vote, groups). The map key of the engine includes `take`,
so every take has its own engine file. Objects + top-view corners, submaps, single view, 50 groups, 5 m grid unless
noted; ORACLE coverage. Engine ms of the rows with a processor pool (query take > 8, and the check) include about
3.7 ms for it (check row: 6.9 ms against 3.2 ms on the GPU kernel).

| take: map / query (query cap) | K=1 | K=5 | K=50 | K=5 indoor | K=5 outdoor | K=1 / K=5 CC upper floor | K=5 vp 0-2 / 2-5 / > 5 m | engine ms | map triples (3 sites) | engine file, Christ Church | first map load s (3 sites) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 / 8 GPU (reference, part 1) | 76.8 | 79.4 | 80.1 | 27.7 | 96.5 | 3.8 / 3.8 | 93.2 / 81.9 / 35.8 | 3.15 | 779,441 | 18 MB | 2.4 |
| 8 / 8 processor pool (check) | 76.8 | 79.4 | 80.1 | 27.7 | 96.5 | 3.8 / 3.8 | 93.2 / 81.9 / 35.8 | 6.89 | 779,441 | 18 MB | - |
| 12 / 8 | 77.3 | 79.6 | 79.9 | 27.4 | 96.8 | 3.1 / 3.8 | 93.2 / 81.9 / 36.9 | 6.52 | 1,917,841 | 43 MB | about 7.6 |
| 16 / 8 | 77.0 | 79.6 | 80.1 | 26.8 | 97.0 | 3.1 / 3.8 | 93.2 / 81.9 / 36.9 | 8.35 | 3,476,300 | 75 MB | 14.7 |
| 24 / 8 | 76.8 | 79.3 | 79.6 | 25.2 | 97.1 | 2.5 / 3.1 | 92.5 / 81.4 / 38.1 | 11.02 | 7,647,988 | 162 MB | 36.3 |
| 12 / 12 (1,024) | 73.6 | 76.4 | 76.9 | 27.7 | 92.4 | 3.8 / 4.4 | 90.7 / 78.3 / 33.0 | 12.66 | 1,917,841 | 43 MB | - |
| 16 / 16 (1,024) | 71.3 | 74.3 | 74.9 | 24.0 | 91.0 | 2.5 / 3.1 | 88.4 / 76.3 / 31.8 | 21.43 | 3,476,300 | 75 MB | - |
| 24 / 24 (1,024) | 68.2 | 70.6 | 71.3 | 16.8 | 88.4 | 2.5 / 2.5 | 85.0 / 73.2 / 25.0 | 45.97 | 7,647,988 | 162 MB | - |
| 8 / 8 GPU (4,096) | 77.7 | 80.1 | 80.4 | 27.7 | 97.3 | 3.8 / 3.8 | 93.4 / 83.0 / 35.2 | 12.54 | 779,441 | 18 MB | - |
| **12 / 12 (4,096)** | 78.1 | 80.4 | 80.8 | 28.0 | 97.6 | 2.5 / 3.1 | 93.9 / 82.2 / 39.8 | 47.09 | 1,917,841 | 43 MB | - |
| 16 / 16 (8,192) | 77.4 | 79.8 | 80.1 | 25.2 | 97.8 | 1.9 / 2.5 | 93.0 / 82.2 / 38.1 | 93.64 | 3,476,300 | 75 MB | - |
| 12 / 8, no tuple selection | 77.6 | 79.5 | 79.7 | 27.4 | 96.7 | 3.8 / 3.8 | 92.7 / 82.0 / 36.9 | 16.70 | 2,396,314 | - | 7.6 |
| 2.5 m grid, 12 / 8 | 79.3 | 82.1 | 82.4 | 33.3 | 98.3 | 7.5 / 10.1 | 93.4 / 85.3 / 42.0 | 21.68 | 7,986,042 | - | 37.0 |
| 5 m, joined views r = 7.1 m, 12 / 8 | 77.8 | 80.3 | 80.9 | 29.6 | 97.0 | 4.4 / 4.4 | 93.6 / 82.6 / 38.1 | 13.31 | 2,335,023 | - | 16.9 |

Reference rows for comparison: 2.5 m grid, take 8: 82.2% at K = 5 (14.9 ms); joined views r = 7.1 m, take 8: 78.7%.
The first map load builds the engine triples (one process); "-": the engine file was already built by another row.

**Query cap.** At take 8 the query of objects + top-view corners already fills the cap of 1,024 triples (median of the
query triples: 1,024, indoor and outdoor). With a larger take on the query side the cap keeps the 1,024 triples of largest span, so the rows
"both sides, 1,024" lose 3-9 points. With a cap that does not bind the gain is 0.4-1.0 point, and most of it comes
from the cap alone (take 8, cap 4,096: 80.1%).

**True triples in the engine's table** (ORACLE, `cand_triples.py --mtake --qtake`, `cand/triples_take.md`; median per
query, mean in brackets; query triples by the approximate rule without the query cap): with all three landmarks
found again / of them in one map view / of them in the engine's map table (after the tuple selection):

| take: map / query | CC upper floor | CC ground floor | outdoor |
|---|---|---|---|
| 8 / 8 | 6 / 1 / 0 (0.8) | 80 / 18 / 4 (6.2) | 323 / 65 / 18 (21.7) |
| 12 / 8 | 6 / 1 / 1 (1.5) | 80 / 18 / 7 (8.8) | 323 / 65 / 26 (31.3) |
| 16 / 8 | 6 / 1 / 1 (1.5) | 80 / 18 / 9 (10.1) | 323 / 65 / 33 (37.5) |
| 24 / 8 | 6 / 1 / 1 (1.6) | 80 / 18 / 9 (10.0) | 323 / 65 / 35 (39.7) |
| 12 / 12 | 43 / 10 / 6 (6.5) | 320 / 70 / 20 (27.1) | 1,138 / 247 / 95 (100.5) |
| 16 / 16 | 138 / 31 / 16 (18.0) | 836 / 170 / 56 (77.4) | 2,665 / 607 / 272 (284.6) |
| 24 / 24 | 508 / 125 / 61 (65.2) | 2,561 / 516 / 199 (318.0) | 8,042 / 1,891 / 960 (989.3) |

(The take-8 row differs slightly from section 7 (18 against 16 outdoors): the random part of the tuple selection
differs between the two engine files of take 8.)

**Reading.** A larger take on both sides puts many more true triples into the table (upstairs 0 -> 6 -> 16 -> 61 per
query), as the diagnosis of part 3 predicted, but the map triples and the query triples grow at the same rate, and
with them the votes for false places. The coverage does not follow (80.4% at best, upper floor unchanged at 2.5-4.4%).
The nearest-neighbour rule is a cause of the missing true triples, but removing it does not change the ranking: the
upper floor of Christ Church loses to places on other floors also with 60 true triples per query in the table. The
tuple selection does not need to change (no selection: 79.5% against 79.6%). Recommendation: keep take 8; the query
cap 4,096 (+0.7 points, 12.5 ms) is the only cheap gain of this round.

## Commands

    # main checkout environment, worktree sources; WORK_ROOT and SPIRES_ROOT of the main checkout
    R="scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/cand_cover.py"
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/spires/cand_cover.py \
        extract --dets objects@lo,objects@fp8 --workers 3
    $R vmap --dets objects,topview@r03 --spacing 2.5 --workers 3
    $R vmap --dets objects@lo,objects@fp8 --spacing 5 --workers 3
    $R run --spec objects --groups 8                       # reference: 440 / 1 / 0
    $R run --spec objects+topview@r03 --variant v2.5sub --groups 50
    $R run --spec objects --groups 50 --patch '{"engine": {"hash_radius": 1.2}}' --tag _h12
    $R run --spec topview@r03 --variant v5sub@o1 --groups 50
    ... table; ... cost; ... indoor --dets objects,topview@r03 --variant v2.5sub
    # part 2
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/spires/cand_cover.py \
        timing --dets objects,topview@r03 --limit 40
    $R run --spec "topview@r03#64" --groups 50
    $R run --spec objects+topview@r03 --variant v5scan --groups 50
    ... extract --dets topview@r03 --role view --workers 3        # views of the rolling window (tuning)
    $R run --spec "objects+topview@r03#64" --groups 50 --grow 60,10
    $R run --spec objects+topview@r03 --groups 50 --tag _rec
    env -u PYTHONPATH uv run python scripts/spires/cand_floor.py --runs objects+topview@r03_v5sub_tri_g50_rec
    env -u PYTHONPATH uv run python scripts/spires/cand_triples.py --spec objects+topview@r03 --variant v2.5sub
