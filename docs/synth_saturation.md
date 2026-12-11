# Synthetic saturation study: recall at 100% precision against map size and landmark noise in SE2 (agent `synth`, 2026-12-11)

Brief: `data/work/demos/_status/brief_synth.md` (user request of 2026-12-11: map size on x, noise on y, colour =
detection recall at 100% precision; show from which map size the hash saturates; plane motion only (SE2), one constant
query radius). Branch `next/synth` from `devel` at `f9ab894`. Scripts: `scripts/synth_saturation/`. Outputs:
`data/work/demos/synth_saturation/` (called OUT below). No data set is read; every landmark is synthetic. The method is
the frozen final design, called without a change; no file under `src/ellipse_recog` was edited.

## Answer

1. **Saturation of the table.** In this world the quota table of the design holds at most about 3.1 M entries: the
   triple descriptors of a plane world occupy about 15,000 sub-cells, and each sub-cell keeps at most 256 entries. The
   table first drops map triples at 45,461 landmarks (0.1% of them), keeps 80% at 98,354 landmarks, 13.5% at 1.0 M and
   0.5% at 47.0 M landmarks (Table 2, Figure 3).
2. **Recall.** Recall at 100% precision is 500 of 500 in every cell up to 98 k landmarks for noise sigma up to 0.9 m.
   The largest sigma at which recall stays at or above 90% (450 of 500) falls with map size: 1.0 m (the end of the grid)
   up to 221 k landmarks, 0.9 m at 465 k, 0.75 m at 1.0 M, 0.65 m at 2.2 M, 0.55 m at 4.7 M, 0.4 m at 10.2 M, 0.3 m at
   21.8 M and 0.1 m at 47.0 M landmarks (Table 3, Figures 1 and 2). At 47.0 M landmarks and zero noise, 470 of 500.
3. **Cause of the loss (oracle).** The lost queries lose the true hypothesis, not the decision: of 21,733 map queries
   without a found answer (all cells), 21,657 (99.7%) have no group at the true pose in the list of groups (at most 50).
   The median votes of the group at the true pose fall from 786 (up to 45 k landmarks, zero noise) to 8 (47.0 M); the
   best group beyond 15 m holds a median of 4 to 8 votes in every cell (Figure 4). The sweep to 100% precision costs 368
   found answers in all 252 cells together.
4. **Map size axis.** The axis ends at 47.0 M landmarks (3,758 km2). The map of 101 M landmarks does not load in the
   10 GB host limit: the load test was ended by the limit (exit code 137); at 47.0 M the load peak is 9.0 GB (section 8).

## 1. Set-up (every fixed value)

**World.** A Poisson point process in the plane, density 0.0125 landmarks per m2 (one per 80 m2), all z = 0, one type
(objects, tag 0). Generated in square tiles of 50 m; tile (i, j) draws its count (Poisson, mean 31.25) and its points
(uniform in the tile) from its own generator (seed words: world seed 20261211, i, j). A map is a set of tiles, so a
tile is the same in every map and nothing is drawn twice. The generator takes a z spread (uniform in [-s/2, s/2], drawn
after x and y); it is 0 here and was not run with another value. Code: `scripts/synth_saturation/world.py`.

**Maps.** Nested squares centred on the origin: the map of radius R holds the tiles -R <= i, j < R (side 2 R x 50 m).
R = 9, 13, 19, 28, 42, 61, 90, 132, 194, 285, 418, 613 (about 3 maps per decade of landmarks, 10,209 to 46,964,151
landmarks). Landmark ids: blocks of 32 x 32 tiles in row order, tiles in row order inside a block, points in generation
order inside a tile.

**Map triples (the rule of the design, no views).** Each landmark with every 2 of its 8 nearest landmarks, all within
25 m of it, largest horizontal distance in the triple 4 to 40 m (`core.tuples._pool`, `wide_pool`), one neighbour rule
over all landmarks; descriptor `[L, along, across, dz_B, dz_C]` (`core.triples.canonical`). Built per block of 32 x 32
tiles with a halo of one tile (50 m: the anchor of an owned triple lies within 25 m of the block, its neighbours within
25 m of the anchor); a block keeps the triples whose smallest id lies in the block. The rows of the blocks, joined in
block order, are the rows of `core.tuples.map_tuples` of the whole map in its order (unit test and check 2).

**Map triple selection (design value `map_select = {rule = "cap_random", drop = 0.2}`).** `core.tuples.select_map_tuples`
over the whole map: cells of 1.6 m (2 x hash radius) in descriptor space; K = the smallest cap per cell that removes at
most 20% of the triples; in a cell with more than K triples the K with the smallest `stable_random` number stay (ties
by map row). Streamed in two passes over the blocks: pass 1 counts the triples per cell (gives K); pass 2 counts, per
cell above K, the triples below a window of numbers around the expected K-th value (10 standard deviations of the K-th
of n uniform numbers, plus 100) and keeps the (number, map row) pairs inside the window; this gives the K-th pair of
every such cell exactly. The table passes keep a triple of such a cell if its pair is not above the K-th pair.
`scripts/synth_saturation/build.py`.

**Quota table.** `gpu.layout_cache.build_layout_quota` (256 entries per sub-cell, mode "even", sub-cells of 0.8 m, 32
per lookup cell), fed with the selected triples of the blocks: the blocks are made by 9 worker processes, at most 18
blocks ahead, and handed to the builder as row sources with known lengths (class `LazyRows`), so the builder's three
passes over the triples make them three times; no triple set is held in memory or on disk. The builder's temporary
file holds the kept entries only (24 bytes each, at most 74 MB here).

**Map files of the method.** `landmarks.npz` (LandmarkMap: positions, tag 0, one map view; saliency, size and number of
observations are unused fields in small types), an engine cache with the map objects only (as the joint maps of
`scripts/scale_lookup/bench.py union2 thin`), the quota layout file next to it, and the chance table file that the
method reads at load. The chance table holds one value for every place (0.02425, the median of the stock table of the
smallest map, `core.decision.chance_table`); the count check test2 does not read it (check 2 ran the stock path with
its own stock table and gave the same answers). Folders: `OUT/maps/synth_s<R>/map`; engine caches and layouts:
`OUT/demos/boreas/engine/` (the path rule of `ours_engine.engine_cache_path`); chance files:
`data/work/demos/scale/kernels/chance/synth_*-map-r0.8.npz`.

**Method (the frozen final design).** `make_method('ours_gpu', values)` with the values of `[methods.ours_uf_car]` of
`configs/lidar_benchmarks/unified.toml`, read from the file at run time, and three changes:
`gpu.lookup = "inplace:fmt=f32,sub=1,quota=256"` (the quota table, docs/scale_lookup.md section 12; the entry reads
`inplace:fmt=f32,sub=1` with `cell_cap = 256`, the same candidates), `gpu.gpu_memory_gb = 10` (room of the GPU
allocator, as `scripts/runtime/scale_chain.py`), and the runtime options `lmrule_only`, `lm_counts`, `regroup_f32`,
`fit_once` (docs/runtime_cuda.md sections 10 and 11; the same answers: check 2 ran the stock path without them). The
map is loaded by the method's own `load_map`. A query's landmarks go to `_localize_vote`, the call that `localize`
makes after its front-end (there is no point cloud). The values as run (from `OUT/runs/main/s009/load.json`):

```
method ours_gpu, member_cap 65536, landmarks frontend_cuda, feature geom, record_bytes_per_point 4000,
map_tuples keyframe (not used: the map files are built by the study), query_pool map_rule
gpu = {decision vote, tuple triple_gravity, live_extraction false, gpu_memory_gb 10.0,
       lookup "inplace:fmt=f32,sub=1,quota=256", compact true}
engine (EngineConfig as run) = {dim 3, take 8, neighborhood_radius 25.0, min_span 4.0, max_span 40.0, query_cap 1024,
       order_slack 0.6, gate radius, hash_radius 0.8, gate_quantile 0.95, sigma 0.15, fit_radius 0.5,
       vote_weight count, vote_cell 3.0, vote_angle_deg 10.0, vote_dof gravity, groups 50, scale none,
       vote_scale false, pool_radii [4.0, 0.8, 0.8], count_radius 0.8, final_radius 0.4, decision nfa,
       accept_count 24.0, accept_slope 0.13, log_odds_threshold 20.7,
       extra {tuple triple_gravity, regroup 1.5, max_candidates 4000000, nfa_local true, cell_cap 256}}
spatial = {neighborhood_radius 25.0, min_span 4.0, max_span 40.0, hash_radius 0.8, fit_radius 0.5,
       verification_radius 0.8, min_fraction 0.15, min_extra 4}
map_select = {rule cap_random, drop 0.2}
lmrule = {rule test2, pick b, radius 0.3, theta -1e9, margin -1e9, types [objects, corners]}
lmrule_only, lm_counts, regroup_f32, fit_once = true
```

Check against the entry: the values above are the entry's values (engine, spatial, map_select, lmrule, member_cap,
gpu) except the three changes named; the engine fields not in the entry are the `EngineConfig` defaults. The query
radius of the descriptor lookup (`hash_radius`) is 0.8 m for every map. The count check test2 (radius 0.3 m, pick b
among the first 5 groups) decides the pick; theta and margin are -1e9, so every query with a group gets an answer.

**Queries.** 500 query poses, the same for every map and noise level: centre uniform in [-350, 350] m x [-350, 350] m
(the disc of 100 m lies in the smallest map), heading uniform in [-180, 180) deg (seed 101). Query landmarks: every
world landmark within 100 m of the centre (median 397, range 342 to 455), in a fixed order (tile row, tile column,
place in the tile), moved into the query frame. Noise: sigma times one fixed standard normal draw per landmark and axis
(x, y; seed words 201, query), so the cells differ by sigma only; z stays 0. Detection probability 1 and clutter share
0 (arguments of the generator, not changed). The map holds the true positions.

**Control queries.** 500 queries of the same form from an independent world (world seed 20261212, poses seed 102, noise
seed 202), sigma 0.1 m, run against every map. These places are in no map: every answer is a false answer.

**Count form and score.** Found = answer within 2 m and 5 deg of the true pose (rotation angle of R_est^T R_true);
wrong = beyond 15 m; near = between. Score = the test2 score of the picked candidate (no lead condition). Recall at 100%
precision of a cell (map, sigma): the score is swept from the top over the 500 answers of the cell and the 500 control
answers of that map; the found answers above the first score group that holds a wrong or a control answer count
(`scripts/lidar_benchmarks/u_test_eval.py r100`: a group = the answers at one score), divided by 500. Ground truth is
read only after the call, for these fields and for the fields named "oracle".

## 2. Noise grid and map sizes

Pilot (maps of 10,209, 464,832 and 21,845,701 landmarks; sigma 0 to 1.0 m in steps of 0.1 m; files
`OUT/runs/pilot/`, `OUT/cells_pilot.json`): recall at 100% precision stays 500 of 500 to sigma 1.0 m on the smallest
map, falls between 0.8 and 1.0 m on the 465 k map and between 0.2 and 0.7 m on the 21.8 M map. The target grid of 0 to
0.5 m would show the fall only for the two largest maps. **Grid of the full run: sigma = 0, 0.05, ..., 1.0 m (21
levels), 12 maps (R = 9 to 613, 10,209 to 46,964,151 landmarks).** 252 cells of 500 queries, 12 x 500 control queries:
132,000 calls of the method.

## 3. Maps (Table 2)

Map triples = the triples of the rule before the selection; after selection = the input of the table (the cap K of the
selection in brackets); kept of selected = table entries / selected triples; sub-cells = occupied sub-cells of the
table (share with 256 entries, the quota, in brackets). Build = selection passes + map files + table passes (9 worker
processes, shared machine). GPU map = memory of the loaded map (PyTorch allocated + CuPy pool in use). Host peak = the
largest resident memory of the run process up to the end of the load. Engine = the median time of the method's call
(`backend_s`: triples, lookup, fits, votes, groups, count check) over the 11,000 calls of the map, under the shared GPU
lock (not an exclusive timing).

| landmarks | area (km2) | map triples | after selection (K) | table entries | kept of selected | sub-cells (at quota) | build (s) | GPU map (GB) | host peak (GB) | engine (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,209 | 0.81 | 181,669 | 145,447 (277) | 145,447 | 100.0% | 8,838 (0.0%) | 1 | 0.01 | 0.95 | 3.2 |
| 21,142 | 1.69 | 376,862 | 301,583 (572) | 301,583 | 100.0% | 9,770 (0.0%) | 2 | 0.03 | 0.96 | 3.3 |
| 45,461 | 3.61 | 810,281 | 648,231 (1,254) | 647,637 | 99.9% | 10,453 (0.3%) | 5 | 0.06 | 0.98 | 3.6 |
| 98,354 | 7.84 | 1,753,633 | 1,403,160 (2,716) | 1,126,218 | 80.3% | 11,332 (24.5%) | 6 | 0.11 | 1.02 | 4.1 |
| 220,908 | 17.64 | 3,942,634 | 3,154,296 (6,088) | 1,445,912 | 45.8% | 12,120 (34.8%) | 11 | 0.21 | 1.12 | 4.4 |
| 464,832 | 37.21 | 8,299,351 | 6,639,666 (12,790) | 1,703,129 | 25.7% | 12,836 (41.7%) | 21 | 0.39 | 1.32 | 4.5 |
| 1,012,363 | 81.00 | 18,082,503 | 14,466,097 (27,909) | 1,955,343 | 13.5% | 13,555 (47.0%) | 40 | 0.79 | 1.81 | 4.6 |
| 2,178,018 | 174.24 | 38,904,206 | 31,123,577 (60,158) | 2,194,660 | 7.1% | 14,009 (52.6%) | 76 | 0.30 | 1.32 | 5.0 |
| 4,704,510 | 376.36 | 84,037,975 | 67,230,389 (130,076) | 2,433,130 | 3.6% | 14,416 (57.8%) | 186 | 0.56 | 1.72 | 5.0 |
| 10,154,728 | 812.25 | 181,398,004 | 145,118,426 (280,944) | 2,659,373 | 1.8% | 14,772 (62.8%) | 412 | 1.11 | 2.55 | 4.8 |
| 21,845,701 | 1,747.24 | 390,262,432 | 312,210,186 (604,748) | 2,873,424 | 0.9% | 15,004 (67.7%) | 946 | 2.28 | 4.29 | 5.0 |
| 46,964,151 | 3,757.69 | 839,024,309 | 671,219,599 (1,299,460) | 3,079,174 | 0.5% | 15,145 (72.6%) | 1,862 | 4.78 | 9.02 | 4.9 |

The rule gives 17.8 to 17.9 map triples per landmark; the selection removes 20.0% at every size. The descriptors of a
plane world have dz_B = dz_C = 0, so they fill a three-dimensional part of the descriptor space (L 4 to 40 m, along 0 to
L/2, across -L to L): the occupied sub-cells grow only from 8,838 to 15,145, and the table entries from 0.15 M to 3.1 M,
while the selected triples grow from 0.15 M to 671 M. The GPU memory is not monotonic at 1.0 M landmarks: below 50 M
cells of 1.6 m over the map box, the count grid of the method is a dense table (`gpu/count_grid.py` line 32), above it
holds the occupied cells only; the count-check grid switches between the same two maps (`gpu/lmrule_kernels.py` line
176). Build time of the 12 maps: 3,570 s (59.5 minutes); a selection or table pass makes about 0.11 to 0.13 M landmarks
per second at the two largest maps (9 worker processes).

## 4. Recall at 100% precision (Table 3)

Found answers at 100% precision, of 500 queries per cell (method: final design; data: synthetic SE2 world; count form:
found within 2 m and 5 deg, false = wrong beyond 15 m or any control answer). Columns: map size in landmarks.

| sigma (m) | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47.0 M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 497 | 470 |
| 0.05 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 496 | 461 |
| 0.10 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 495 | 455 |
| 0.15 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 492 | 444 |
| 0.20 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 487 | 411 |
| 0.25 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 474 | 374 |
| 0.30 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 452 | 308 |
| 0.35 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 493 | 414 | 232 |
| 0.40 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 497 | 467 | 362 | 164 |
| 0.45 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 491 | 437 | 286 | 116 |
| 0.50 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 482 | 387 | 229 | 82 |
| 0.55 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 451 | 316 | 184 | 51 |
| 0.60 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 491 | 402 | 256 | 131 | 38 |
| 0.65 | 500 | 500 | 500 | 500 | 500 | 500 | 498 | 459 | 337 | 198 | 80 | 23 |
| 0.70 | 500 | 500 | 500 | 500 | 500 | 500 | 494 | 427 | 269 | 148 | 56 | 14 |
| 0.75 | 500 | 500 | 500 | 500 | 500 | 500 | 482 | 372 | 200 | 111 | 36 | 8 |
| 0.80 | 500 | 500 | 500 | 500 | 500 | 498 | 439 | 309 | 166 | 76 | 23 | 7 |
| 0.85 | 500 | 500 | 500 | 500 | 499 | 489 | 376 | 252 | 115 | 44 | 14 | 3 |
| 0.90 | 500 | 500 | 500 | 500 | 499 | 468 | 330 | 185 | 81 | 27 | 8 | 2 |
| 0.95 | 500 | 499 | 498 | 495 | 484 | 437 | 242 | 129 | 55 | 19 | 2 | 1 |
| 1.00 | 496 | 497 | 495 | 487 | 462 | 389 | 176 | 88 | 37 | 12 | 2 | 2 |

Counts without a threshold (found / near / wrong of 500; every query gets an answer) and the threshold of each map
(largest control score; the largest wrong score of a cell raises it in some cells, `OUT/cells.json`):

| landmarks | sigma 0: found / near / wrong | sigma 0.5 | sigma 1.0 | largest control score |
|---|---|---|---|---|
| 10,209 | 500 / 0 / 0 | 500 / 0 / 0 | 500 / 0 / 0 | 10.88 |
| 21,142 | 500 / 0 / 0 | 500 / 0 / 0 | 500 / 0 / 0 | 10.00 |
| 45,461 | 500 / 0 / 0 | 500 / 0 / 0 | 500 / 0 / 0 | 10.88 |
| 98,354 | 500 / 0 / 0 | 500 / 0 / 0 | 499 / 0 / 1 | 12.12 |
| 220,908 | 500 / 0 / 0 | 500 / 0 / 0 | 475 / 1 / 24 | 10.75 |
| 464,832 | 500 / 0 / 0 | 500 / 0 / 0 | 411 / 0 / 89 | 11.38 |
| 1,012,363 | 500 / 0 / 0 | 500 / 0 / 0 | 229 / 2 / 269 | 13.88 |
| 2,178,018 | 500 / 0 / 0 | 500 / 0 / 0 | 103 / 1 / 396 | 10.75 |
| 4,704,510 | 500 / 0 / 0 | 482 / 0 / 18 | 42 / 2 / 456 | 11.12 |
| 10,154,728 | 500 / 0 / 0 | 387 / 0 / 113 | 12 / 2 / 486 | 10.25 |
| 21,845,701 | 497 / 0 / 3 | 231 / 2 / 267 | 4 / 0 / 496 | 11.12 |
| 46,964,151 | 470 / 0 / 30 | 83 / 0 / 417 | 2 / 0 / 498 | 11.50 |

Over all 252 cells: 36 near answers; 368 found answers lie at or below the threshold (at most 53 in one cell, 1.0 M
landmarks at sigma 1.0 m). The median score of a found answer is 394 to 395 at zero noise and 15 to 20 at sigma 1.0 m
on the smallest and the largest map; the median control score is 6.1 to 6.6 and the largest 10.0 to 13.9 (check 5).

Oracle fields per cell (`OUT/cells.json`): `oracle_votes_median` (votes of the best-ranked group within 2 m and 5 deg of
the true pose, 0 if none), `oracle_rank_median` (its rank in the decision order), `oracle_far_votes_median` (most votes
of a group beyond 15 m), `oracle_checked` (queries whose true pose is among the 5 groups the count check tests),
`oracle_present` (queries with a group at the true pose). In all cells together a group at the true pose is present
for 104,343 of 126,000 map queries and among the checked groups for 104,336; found answers: 104,267.

## 5. Figures

Folder `OUT/figs/` (plain matplotlib; one title, axis labels, legend or colour bar).

1. `saturation_heat.png` and `saturation_heat_line.png`: recall at 100% precision (colour, 0 to 100%) by map size
   (landmarks, logarithmic) and sigma; the second with a dashed line at 45,461 landmarks, where the table first drops
   triples.
2. `saturation_lines.png`: recall at 100% precision against map size for sigma 0, 0.2, 0.4, 0.6, 0.8, 1.0 m.
3. `saturation_table.png`: share of the selected map triples kept in the table and share of the occupied sub-cells at
   the quota against map size.
4. `saturation_votes.png`: median votes of the group at the true pose (oracle) and of the best group beyond 15 m against
   map size for sigma 0, 0.3, 0.6, 0.9 m (logarithmic axes; a median of 0 has no point).

## 6. Checks

1. **Zero noise, smallest map** (`OUT/checks/zero_R9.json`): 500 of 500 found, largest position error 1.2e-13 m,
   largest rotation error 1.2e-6 deg, the group at the true pose is first in every query. Oracle votes: median 786 of
   1,024 query triples (the query cap; minimum 653). Of the 1,024 query triples a median 76.7% are map triples and 73.3%
   survive the selection (oracle, by landmark id through the true pose): the other query triples hold a landmark whose 8
   nearest neighbours inside the 100 m query disc differ from those in the map. The votes (786) are 4.7% above the
   selected exact matches (751); the votes are distinct (query triple, map triple) pairs of the group, and this check
   does not split them further. No query fails.
2. **Streamed build against the stock path** (`OUT/checks/identity_R9.json`, `identity_R42.json`). Stock path:
   `core.tuples.map_tuples` of the whole landmark set, `select_map_tuples`, a full engine cache, the table built by the
   method at its first load (`InplaceGrid.from_cache_sub`), the chance table computed by the method, and no runtime
   options. Smallest map (10,209 landmarks; the quota does not act) and the map of 220,908 landmarks (table keeps 45.8%):
   every array of the quota layout file is equal (map triples, original rows, sub-cell and cell starts, keys, grid
   origin), and every answer, score, lead, pick, test2 score of the 5 candidates, group votes and counts of the first 10
   groups and counters of 4 x 500 queries (sigma 0, 0.1, 0.3 m and the controls) are equal. Unit test
   `tests/test_synth_world.py` (processor, 1 s): the block triples equal `map_tuples` and the streamed selection equals
   `select_map_tuples` on a map of 3 x 3 blocks with the cap acting.
3. **z = 0 inputs** (`OUT/checks/zplane.json`): every map descriptor has dz_B = dz_C = 0 (0 non-zero values in 1.57 G
   descriptors of the 12 maps, before the selection), no NaN in map descriptors, query landmarks or answers (132,000 answers), the z of every
   answer and of every stored group is 0.
4. **Nested maps** (`OUT/checks/nested_R9_R13.json`, `nested_R13_R42.json`): the triples whose landmarks lie at least
   one tile inside the smaller map are equal (positions, canonical order) in both maps: 141,005 (10,209 against 21,142
   landmarks) and 315,899 (21,142 against 220,908 landmarks).
5. **Control scores** (`OUT/checks/control_scores.json`): smallest map: largest 10.88, 99% value 9.88, median 6.38;
   largest map: largest 11.50, 99% value 9.38, median 6.13. The largest control score sets the threshold at every map
   (Table 3, last column).
6. **Repeat** (`OUT/checks/repeat_pilot_main.json`): the pilot and the full run give equal answers at the 36 levels both
   hold (18,000 queries, 0 differ).

7. **Recount by the lead session** (`scripts/synth_saturation/recount.py`, independent of `evaluate.py`): own pose
   errors from the stored answers and the stored query poses, own count form and threshold. All 252 cells give the
   same found / near / wrong counts, threshold and found answers at 100% precision as `OUT/cells.json`. Also checked
   from the stored files: every query landmark, moved to the world by the true pose, lies on a map landmark (largest
   distance 6e-14 m) and a query holds every map landmark within 100 m; no control landmark lies on a map landmark; the
   landmarks of each map are the landmarks of the larger map inside its square (maps of 10,209 to 464,832 landmarks);
   the run values differ from the config entry in the three changes of section 1 only.

## 7. Commands

```
scripts/synth_saturation/chain.sh                  # all stages: prep checks pilot build runs probe report
scripts/synth_saturation/chain.sh build runs report  # one part; every step skips existing outputs
env -u PYTHONPATH uv run pytest -q tests/test_synth_world.py
```

Single steps (all under `scripts/tools/mem_run.sh 10`, GPU steps under `scripts/tools/gpu_lock.sh shared`, with
`WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`): `build.py counts | select --R R | table --R R | stock --R R |
nested --R 9 --R2 13 | probe --R 900 [--remove]`, `run.py queries | map --R R --sigmas ... --control --tag main |
loadtrace --R 613 | loadprobe --R 900`, `checks.py identity | zero | zplane | control | repeat`,
`evaluate.py --tag main --figs`. Per-query rows: `OUT/runs/main/s<R>/s<sigma in mm>.jsonl` and `control.jsonl`
(fields: answer pose, position and rotation error, score, lead, pick, test2 scores, votes and count of the picked group,
tuples, probes, candidates, fits, groups, the first 10 groups, oracle fields, engine time); `load.json` per map.

## 8. What did not work

- **The map of 101 M landmarks (R = 900, 89.9 km x 89.9 km).** Not built. A load test (`chain.sh probe`: its landmarks
  and engine cache, a table of one block, no query) was ended by the 10 GB host limit (exit code 137,
  `OUT/checks/load_probe_R900_exit.json`; the test files were removed). Host memory per load step at 47.0 M landmarks
  (`OUT/checks/load_trace_R613.json`): landmark map 2.08 GB, engine cache objects 3.13 GB, count grid of the method
  peak 6.96 GB (`gpu/count_grid.py` lines 31-46, `local_grid`, called from `gpu/backend_tri.py` line 120), count-check
  grid peak 9.02 GB (`gpu/lmrule_kernels.py` lines 161-185, `LmGrid.__init__`, called from `methods/ours_gpu.py` line
  630). Both grids sort all map landmarks on the host with several temporary arrays of 8 to 24 bytes per landmark. The
  GPU memory of the map is 4.78 GB at 47.0 M landmarks, 102 bytes per landmark: 10.3 GB at 101 M by the same rate,
  above the 10 GB of the brief as well. The build itself (5 passes at about 0.11 M landmarks per second and pass)
  would take about 75 minutes; with it the total build time would be about 2.3 hours.
