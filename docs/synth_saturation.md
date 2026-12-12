# Synthetic saturation study: recall at 100% precision against map size, landmark noise and landmark heights

Part 1 (agent `synth`, brief `data/work/demos/_status/brief_synth.md`): the plane world, 12 maps of 10 thousand to 47
million landmarks. Part 2 (agent `synth2`, brief `brief_synth2.md` and the added task C of 2026-12-11): two worlds with
landmark heights, maps to 1.0 billion landmarks, a faster stream of the map triples, a reduced landmark set for the
largest plane maps, and the quota of the lookup table (128, 256, 512). Scripts: `scripts/synth_saturation/`. Outputs:
`data/work/demos/synth_saturation/` (called OUT below; the worlds with heights in `OUT/h1/` and `OUT/h2/`, the quota
ablation in `<world folder>/q512/` and `<world folder>/q128/`). No data set is read, except the landmark maps of
section 6 (read only). The method is the frozen final design, called without a change; no file under `src/ellipse_recog`
was edited.

**Worlds.** "Plane world": all heights 0. "Heights up to 10 m, most below 2 m": heights from a gamma distribution of
shape 2 and scale 1 m, cut at 10 m (59% of the landmarks in 0 to 2 m; folder `h1`). "Heights up to 10 m, wider
spread": shape 2, scale 2 m, cut at 10 m (28% in 0 to 2 m; folder `h2`). The noise sigma moves every query landmark on
x and y in the plane world, and on x, y and z in the worlds with heights.

## Answer

1. **Saturation of the table.** In the plane world the quota table holds at most 3.7 M entries at every map size: the
   descriptors occupy 8,838 to 15,570 sub-cells, each with at most 256 entries. The table first drops triples at 45,461
   landmarks and keeps 0.5% of the selected map triples at 47.0 M and 0.026% at 1.0 G landmarks (Table 2). Heights spread
   the descriptors over the two height dimensions: 3.0 M and 4.35 M occupied sub-cells at 47.0 M landmarks, 4.65 M and
   5.94 M at 1.0 G. The table of the worlds with heights first drops triples at 1.0 M and 4.7 M landmarks and grows with
   the map: 191.7 M and 336.0 M entries at 47.0 M (28.5% and 49.9% kept), 254.3 M and 445.0 M at 101 M, 497 M and 790 M
   at 1.0 G (Tables 4, 5, 8).
2. **Recall at 100% precision, plane world** (noise on x, y): 500 of 500 in every cell up to 98 k landmarks for sigma up
   to 0.9 m. The largest sigma with at least 450 of 500 falls with map size: 1.0 m up to 221 k landmarks, 0.9 m at 465 k,
   0.75 m at 1.0 M, 0.65 m at 2.2 M, 0.55 m at 4.7 M, 0.4 m at 10.2 M, 0.3 m at 21.8 M, 0.1 m at 47.0 M; above that no
   sigma reaches 450. At zero noise: 470 of 500 at 47.0 M, 412 at 101 M, 167 at 218 M, 85 at 470 M and 23 at 1.0 G
   landmarks (Table 3; the maps above 101 M on the reduced landmark set of section 7.2).
3. **Recall, worlds with heights** (noise on x, y and z): 500 of 500 at sigma up to 0.45 m in every map to 101 M
   landmarks (at 0.5 m: 498 and 484 of 500 at 47 M and 101 M in the first world, 500 in the second). Above 0.55 m recall
   falls already on the smallest map (sigma 1.0 m: 23 and 36 of 500 at 10.2 k landmarks, plane world 496), because the
   noise acts on five descriptor numbers instead of three: the group at the true pose holds a median of 51 votes at sigma
   0.5 m against 216 in the plane world (section 5.3). On large maps the worlds with heights keep more: at 47.0 M and
   sigma 0.6 m, 412 and 487 of 500 against 38 (Tables 6, 7).
4. **Map size axis.** The plane world runs to 1.0 G landmarks (80,089 km2): R = 900 (101 M) on the whole map, the
   larger maps on a reduced landmark set that gives the answers of the whole map (proof: 33,000 rows equal at 21.8 M,
   47.0 M and 101 M landmarks, section 7.2). The worlds with heights run to 101 M landmarks on the whole map; above that
   the load of the method needs more host memory than a process may use (about 38 GiB at 218 M; section 7.1), and the
   reduced set does not help, because their tables hold the triples of most landmarks; their table statistics to 1.0 G
   come from the count passes (section 7.3).
5. **Cause of the loss (oracle).** The lost queries lose the true hypothesis, not the decision. In the 84 cells of the
   plane maps from 101 M landmarks the queries with a group at the true pose and the found answers differ by at most one
   query per cell (5 cells), for example 23 and 23 at 1.0 G landmarks and sigma 0. The best group at another place holds
   a median of 4 votes in every one of these cells.
6. **Quota of the lookup table (section 8).** A quota of 512 entries per sub-cell (with the read cap of the engine at
   512) raises recall where the table saturates: plane world 47.0 M landmarks, sigma 0.3 m: 440 of 500 against 308 with
   the design value 256 (128: 177); at 101 M: 337 against 217. It costs time and GPU memory: 6.7 against 4.9 ms per query
   at 47.0 M (plane), 8.1 against 5.6 ms and 15.1 against 11.6 GB (first world with heights). A quota of 128 loses
   recall from 1.0 M landmarks on (plane, sigma 0.6 m) and saves about 20% of the time.

## 1. Set-up (every fixed value)

**Landmarks.** A Poisson point process in the plane, density 0.0125 landmarks per m2 (one per 80 m2), one type
(objects, tag 0). Generated in square tiles of 50 m; tile (i, j) draws its count (Poisson, mean 31.25) and its points
(uniform in the tile) from its own generator (seed words: world seed 20261211, i, j). A map is a set of tiles, so a
tile is the same in every map and nothing is drawn twice. Heights: in a world with heights, one uniform number u per
landmark is drawn from the tile generator after x and y, and z = F^-1(u F(10 m)) with F the gamma distribution function
of the world (inverse distribution function, no rejection loop; `world.height_ppf`, scipy `gammaincinv`). So x and y of
every landmark are those of the plane world, and the tile counts are the same in all worlds (unit tests
`tests/test_synth_world.py`). Measured on 98,354 landmarks (map R = 28): z in 0 to 2 m 59.4% and 27.6%; height
difference to the 8 nearest landmarks in x, y: standard deviation 1.98 and 3.19 m, median |dz| 1.15 and 2.09 m.
Code: `scripts/synth_saturation/world.py`.

**Maps.** Nested squares centred on the origin: the map of radius R holds the tiles -R <= i, j < R (side 2 R x 50 m).
R = 9, 13, 19, 28, 42, 61, 90, 132, 194, 285, 418, 613 (about 3 maps per decade, 10,209 to 46,964,151 landmarks), and
the larger maps R = 900 (101,242,342 landmarks), 1320 (217,807,302), 1940 (470,457,587) and 2830 (1,001,089,626).
Landmark ids: blocks of 32 x 32 tiles in row order, tiles in row order inside a block, points in generation order inside
a tile.

**Map triples (the rule of the design, no views).** Each landmark with every 2 of its 8 nearest landmarks (3-D distance),
both within 25 m (3-D) of it, largest 3-D distance in the triple 4 to 40 m (`core.tuples._pool`, `methods/ours.wide_pool`),
one neighbour rule over all landmarks; descriptor `[L, along, across, dz_B, dz_C]` (`core.triples.canonical`: L, along,
across horizontal; dz_B, dz_C the height differences to the first landmark). In the plane world 3-D and horizontal
distances are the same. Built per block of 32 x 32 tiles with a halo of one tile (50 m: a landmark of an owned triple
lies in the block, the first landmark within 25 m of it, the third within 25 m of the first); a block keeps the triples
whose smallest id lies in the block. The rows of the blocks, joined in block order, are the rows of
`core.tuples.map_tuples` of the whole map in its order (unit tests for all three worlds and check 2).

**Map triple selection (design value `map_select = {rule = "cap_random", drop = 0.2}`).** `core.tuples.select_map_tuples`
over the whole map: cells of 1.6 m (2 x hash radius) in descriptor space; K = the smallest cap per cell that removes at
most 20% of the triples; in a cell with more than K triples the K with the smallest `stable_random` number stay (ties
by map row). Streamed in two passes over the blocks: pass 1 counts the triples per cell (gives K); pass 2 counts, per
cell above K, the triples below a window of numbers around the expected K-th value (10 standard deviations of the K-th
of n uniform numbers, plus 100) and keeps the (number, map row) pairs inside the window; this gives the K-th pair of
every such cell exactly. The table passes keep a triple of such a cell if its pair is not above the K-th pair.

**Quota table.** The table of `gpu.layout_cache.build_layout_quota` (Q = 256 entries per sub-cell in the design, mode
"even": the entries floor(i n / Q), i < Q, of a sub-cell with n > Q entries in map-row order; sub-cells of 0.8 m, 32 per
lookup cell), built from the selected triples of the blocks without holding the triple set (section 3).

**Map files of the method.** `landmarks.npz` (LandmarkMap: positions, tag 0, one map view; unused fields in small types),
an engine cache with the map objects only (as the joint maps of `scripts/scale_lookup/bench.py union2 thin`), the quota
table file next to it, and the chance table file that the method reads at load. The chance table holds one value for
every place: the median of the stock table of the world's smallest map (`core.decision.chance_table`: 0.02425 in the plane world,
0.00625 and 0.00368 in the worlds with heights; the count check test2 does not read it, check 2 ran the stock path with its
own stock table). Folders: `<world folder>/maps/synth_<w>s<R>/map` (w = '', 'h1_', 'h2_'); engine caches and tables:
`<world folder>/demos/boreas/engine/`; chance files: `data/work/demos/scale/kernels/chance/synth_*-map-r0.8.npz`.

**Table forms.** `fmt=f32` (float32 descriptors on the GPU, 36 bytes per entry) where the map fits: under the shared
lock up to 9 GB of GPU memory, else under the exclusive lock up to 29 GB (`run.py plan`); the 8-bit form `fmt=x8` (21
bytes per entry; docs/scale_lookup.md section 14.6: the same answers by construction) only where f32 does not fit. Every
map of Tables 2, 4 and 5 ran in f32 (column "table form"). Equal answers of both forms, map R = 285 (10.2 M landmarks):
11,000 of 11,000 rows equal in each of the three worlds (`<world folder>/checks/forms_R285.json`).

**Method (the frozen final design).** `make_method('ours_gpu', values)` with the values of `[methods.ours_uf_car]` of
`configs/lidar_benchmarks/unified.toml`, read from the file at run time, and three changes:
`gpu.lookup = "inplace:fmt=f32,sub=1,quota=256"` (the quota table, docs/scale_lookup.md section 12; the entry reads
`inplace:fmt=f32,sub=1` with `cell_cap = 256`, the same candidates), `gpu.gpu_memory_gb = 10` (room of the GPU
allocator; up to 30 under the exclusive lock), and the runtime options `lmrule_only`, `lm_counts`, `regroup_f32`,
`fit_once` (docs/runtime_cuda.md sections 10 and 11; the same answers: check 2 ran the stock path without them). The
count of a group uses float64 differences to the map landmarks (`count_local`, on by default). The map is loaded by the
method's own `load_map`. A query's landmarks go to `_localize_vote`, the call that `localize` makes after its front-end
(there is no point cloud). The values as run (from `OUT/runs/main/s009/load.json`):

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

The query radius of the descriptor lookup (`hash_radius`) is 0.8 m in every map. The count check test2 (radius 0.3 m,
pick b among the first 5 groups) decides the pick; theta and margin are -1e9, so every query with a group gets an answer.

**Queries.** 500 query poses, the same for every map, world and noise level: centre uniform in [-350, 350] m x
[-350, 350] m (the disc of 100 m lies in the smallest map), z = 0, heading uniform in [-180, 180) deg (seed 101). Query
landmarks: every world landmark within 100 m (horizontal) of the centre (median 397, range 342 to 455; the same
landmarks in every world), in a fixed order (tile row, tile column, place in the tile), moved into the query frame.
Noise: sigma times one fixed standard normal draw per landmark and axis (seed words 201, query): x and y in the plane
world; in a world with heights also z, from a third draw made after the two of x and y, so the x and y noise of every
query is that of the plane world (unit test). Detection probability 1, clutter share 0. The map holds the true
positions.

**Control queries.** 500 queries of the same form from an independent world of the same kind (world seed 20261212, poses
seed 102, noise seed 202), sigma 0.1 m, run against every map. These places are in no map: every answer is a false
answer.

**Count form and score.** Found = answer within 2 m (3-D) and 5 deg (rotation angle of R_est^T R_true) of the true pose;
wrong = beyond 15 m; near = between. Score = the test2 score of the picked candidate. Recall at 100% precision of a cell
(map, sigma): the score is swept from the top over the 500 answers of the cell and the 500 control answers of that map;
the found answers above the first score group that holds a wrong or a control answer count
(`scripts/lidar_benchmarks/u_test_eval.py r100`), divided by 500. Ground truth is read only after the call, for these
fields and for the fields named "oracle".

## 2. Noise grid

Grid of every run: sigma = 0, 0.05, ..., 1.0 m (21 levels), fixed after the pilot of part 1 (maps of 10,209, 464,832
and 21,845,701 landmarks; `OUT/runs/pilot/`). Per map: 21 levels x 500 queries and 500 control queries, 11,000 calls of
the method. Maps per world and quota: R = 9 to 900 (13 maps; the plane world at the design quota also R = 1320, 1940,
2830 on the reduced set): 13 to 16 maps, 143,000 to 176,000 calls.

## 3. Map build: two streams of the map triples

The map triples of a map exist only block by block; every pass over the map makes them again.

**Reference stream (part 1, `world.block_triples`).** NumPy and SciPy on the processor (k-d tree of the block and its
halo, every 2 of the 8 nearest, `np.unique` of the rows, `core.triples.canonical`), 9 worker processes. It makes 0.11 to
0.13 M landmarks per second and pass on the largest maps of part 1.

**GPU stream (`gstream.block_triples_gpu`, `gbuild.py`).** The same rule with the same operations in the same order on
the GPU, in float64: (1) the 8 nearest landmarks of every landmark among the landmarks of the 3 x 3 tiles around its
tile (every landmark within 50 m lies there; a landmark within 25 m of the block has at least 8 others within 50 m in
every map of this study, so these are the 8 nearest of the k-d tree; for any other landmark they differ at most in
landmarks beyond 25 m, which form no triple); (2) the squared distances summed as NumPy sums them ((dx^2 + dy^2) + dz^2,
measured on NumPy's reduction), the span limits; (3) the sorted rows made unique through 64-bit keys a n^2 + b n + c
(the lexicographic order of `np.unique(axis=0)`); (4) the canonical order and the descriptor with the float64 operations
of `core/triples._descriptor`, each a separate GPU operation (IEEE rounding of +, -, x, /, square root as on the
processor; no fused multiply-add). The block points come from 4 worker processes. Every later step of a pass runs on the
GPU as well: the selection cell keys, `stable_random` (the splitmix64 hash in 64-bit integer arithmetic with logical
shifts), the window of pass 2, the sub-cell keys of the table (`layout_cache._sub_comb`, the same function) and the
quota rule (`layout_cache.quota_keep`, the same integer formula). The table file is written in buckets of sub-cells,
each sorted by (sub-cell, map row), in the format of `layout_cache.build_layout_quota`.

`gbuild.py` needs four passes instead of five: the minimum and maximum of the float32 descriptors of the selected
triples (the grid origin of the table) come from pass 2 (the rows of cells below the cap and the rows below the window
are selected for sure; the window rows are decided after the pass). The maps of sections 4 and 5 and the plane tables of
section 7 kept the float32 descriptors of the window rows for this; the statistics of section 7.3 check the range of all
window rows against the range of the rows selected for sure instead (when it is not inside, one more pass gives the
exact range; it was inside in all six cases), which needs 20 bytes less per window row (up to 117 M window rows at
1.0 G landmarks). Both versions give equal table files (plane R = 42, first world with heights R = 61). Map rows are
64-bit integers, so the builder has no limit at 2^31 selected triples (`build_layout_quota` asserts fewer,
`gpu/layout_cache.py` line 343). The layout file holds the original row of every entry as int32 (`orig`, read by the
method only to order the candidates of a bucket at the candidate cap): above 2^31 selected triples the builder stores
the rank of the row among the kept entries instead (the same order).

**Check of the GPU stream.**
- Test blocks of every world (`gstream.py verify`, corner, edge and inner blocks of the map of radius 42 tiles; 5
  blocks per world, 220 k to 582 k triples each): the same triples (global ids, canonical order, row order) and
  bit-equal float64 descriptors in all 15 blocks (0 values differ; `OUT/checks/gstream_verify_R42.json`).
- Whole builds against `build.py` (`gbuild.py compare`): plane world R = 42 (the table keeps 45.8%) and R = 613 (0.5%),
  first world with heights R = 61: the selection state (K, the cells above K, the K-th (number, row) pair of every such cell, the
  triples per block), the landmarks and every array of the table file (triples, original rows, sub-cell and cell starts,
  keys, grid origin, key width) are equal (`OUT/checks/gstream_build_R42.json`, `gstream_build_R613.json`,
  `h1/checks/gstream_build_R61.json`).
- Time: one block 6 ms on the GPU against 0.77 s on one processor thread; the whole build of the plane map of
  46,964,151 landmarks 61 s against 1,862 s (selection 31 s, table 28 s); one pass makes 2 to 3.4 M landmarks per
  second (pass 1: 14 s at 47.0 M, 225 to 468 s at 1.0 G landmarks).

## 4. Plane world

### 4.1 Maps (Table 2)

Map triples = the triples of the rule before the selection; after selection = the input of the table (the cap K of the
selection in brackets); kept of selected = table entries / selected triples; sub-cells = occupied sub-cells of the
table (share with 256 entries, the quota, in brackets). Build = selection passes + map files + table passes: maps up to
47.0 M landmarks with the reference stream of part 1 (9 worker processes), the maps from 101 M with the GPU stream
(section 3; the three largest without landmark files, "table only"). GPU map = memory of the loaded map (PyTorch
allocated + CuPy pool in use). Host peak = the largest resident memory of the run process up to the end of the load
(GiB). The maps from 218 M landmarks ran on the reduced landmark set (section 7.2): no load of the whole map. Times per
query: section 8 (exclusive lock).

**Table 2. Plane world.**

| landmarks | area (km2) | map triples | after selection (K) | table entries | kept of selected | sub-cells (at quota) | build (s) | table form | GPU map (GB) | host peak (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,209 | 0.81 | 181,669 | 145,447 (277) | 145,447 | 100.0% | 8,838 (0.0%) | 1 | f32 | 0.02 | 0.95 |
| 21,142 | 1.69 | 376,862 | 301,583 (572) | 301,583 | 100.0% | 9,770 (0.0%) | 2 | f32 | 0.05 | 0.96 |
| 45,461 | 3.61 | 810,281 | 648,231 (1,254) | 647,637 | 99.9% | 10,453 (0.3%) | 5 | f32 | 0.07 | 0.98 |
| 98,354 | 7.84 | 1,753,633 | 1,403,160 (2,716) | 1,126,218 | 80.3% | 11,332 (24.5%) | 6 | f32 | 0.11 | 1.02 |
| 220,908 | 17.64 | 3,942,634 | 3,154,296 (6,088) | 1,445,912 | 45.8% | 12,120 (34.8%) | 11 | f32 | 0.22 | 1.12 |
| 464,832 | 37.21 | 8,299,351 | 6,639,666 (12,790) | 1,703,129 | 25.7% | 12,836 (41.7%) | 21 | f32 | 0.41 | 1.32 |
| 1,012,363 | 81.00 | 18,082,503 | 14,466,097 (27,909) | 1,955,343 | 13.5% | 13,555 (47.0%) | 40 | f32 | 0.80 | 1.81 |
| 2,178,018 | 174.24 | 38,904,206 | 31,123,577 (60,158) | 2,194,660 | 7.1% | 14,009 (52.6%) | 76 | f32 | 0.31 | 1.32 |
| 4,704,510 | 376.36 | 84,037,975 | 67,230,389 (130,076) | 2,433,130 | 3.6% | 14,416 (57.8%) | 186 | f32 | 0.59 | 1.72 |
| 10,154,728 | 812.25 | 181,398,004 | 145,118,426 (280,944) | 2,659,373 | 1.8% | 14,772 (62.8%) | 412 | f32 | 1.14 | 2.55 |
| 21,845,701 | 1,747.24 | 390,262,432 | 312,210,186 (604,748) | 2,873,424 | 0.92% | 15,004 (67.7%) | 946 | f32 | 2.31 | 4.29 |
| 46,964,151 | 3,757.69 | 839,024,309 | 671,219,599 (1,299,460) | 3,079,174 | 0.46% | 15,145 (72.6%) | 1,862 | f32 | 4.82 | 9.02 |
| 101,242,342 | 8,100.00 | 1,808,737,892 | 1,446,990,452 (2,802,126) | 3,268,109 | 0.23% | 15,280 (77.2%) | 129 | f32 | 10.23 | 17.92 |
| 217,807,302 | 17,424.00 | 3,891,269,732 | 3,113,015,803 (6,029,899) | 3,441,933 | 0.11% | 15,390 (81.8%) | 514 | f32 (reduced set) | - | - |
| 470,457,587 | 37,636.00 | 8,405,143,005 | 6,724,114,508 (13,024,570) | 3,598,902 | 0.054% | 15,494 (86.2%) | 769 | f32 (reduced set) | - | - |
| 1,001,089,626 | 80,089.00 | 17,885,733,008 | 14,308,586,553 (27,714,016) | 3,713,523 | 0.026% | 15,570 (89.8%) | 1,322 | f32 (reduced set) | - | - |

The rule gives 17.8 to 17.9 map triples per landmark; the selection removes 20.0% at every size. The descriptors of the
plane world have dz_B = dz_C = 0, so they fill a three-dimensional part of the descriptor space (L 4 to 40 m, along 0 to
L/2, across -L to L): the occupied sub-cells grow only from 8,838 to 15,570, the table entries from 0.15 M to 3.7 M,
while the selected triples grow from 0.15 M to 14.3 G. The GPU memory is not monotonic at 1.0 M landmarks: below 50 M
cells of 1.6 m over the map box the count grid of the method is a dense table (`gpu/count_grid.py` line 32), above it
holds the occupied cells only; the count-check grid switches between the same two forms (`gpu/lmrule_kernels.py` line
176).

### 4.2 Recall at 100% precision (Table 3)

Found answers at 100% precision, of 500 queries per cell (method: final design; data: synthetic plane world; count
form: found within 2 m and 5 deg, false = wrong beyond 15 m or any control answer). Columns: map size in landmarks
(218 M to 1.0 G: reduced landmark set).

**Table 3. Plane world.**

| sigma (m) | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M | 218 M | 470 M | 1.00 G |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 497 | 470 | 412 | 167 | 85 | 23 |
| 0.05 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 496 | 461 | 392 | 166 | 76 | 23 |
| 0.10 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 495 | 455 | 364 | 161 | 71 | 22 |
| 0.15 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 492 | 444 | 358 | 150 | 63 | 22 |
| 0.20 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 487 | 411 | 330 | 132 | 54 | 21 |
| 0.25 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 474 | 374 | 278 | 114 | 35 | 18 |
| 0.30 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 452 | 308 | 217 | 85 | 24 | 9 |
| 0.35 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 493 | 414 | 232 | 162 | 51 | 11 | 5 |
| 0.40 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 497 | 467 | 362 | 164 | 112 | 31 | 7 | 3 |
| 0.45 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 491 | 437 | 286 | 116 | 81 | 17 | 1 | 3 |
| 0.50 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 482 | 387 | 229 | 82 | 54 | 7 | 0 | 2 |
| 0.55 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 451 | 316 | 184 | 51 | 30 | 8 | 1 | 0 |
| 0.60 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 491 | 402 | 256 | 131 | 38 | 20 | 4 | 0 | 0 |
| 0.65 | 500 | 500 | 500 | 500 | 500 | 500 | 498 | 459 | 337 | 198 | 80 | 23 | 15 | 1 | 0 | 0 |
| 0.70 | 500 | 500 | 500 | 500 | 500 | 500 | 494 | 427 | 269 | 148 | 56 | 14 | 12 | 2 | 0 | 0 |
| 0.75 | 500 | 500 | 500 | 500 | 500 | 500 | 482 | 372 | 200 | 111 | 36 | 8 | 5 | 0 | 0 | 0 |
| 0.80 | 500 | 500 | 500 | 500 | 500 | 498 | 439 | 309 | 166 | 76 | 23 | 7 | 4 | 0 | 0 | 0 |
| 0.85 | 500 | 500 | 500 | 500 | 499 | 489 | 376 | 252 | 115 | 44 | 14 | 3 | 2 | 0 | 0 | 0 |
| 0.90 | 500 | 500 | 500 | 500 | 499 | 468 | 330 | 185 | 81 | 27 | 8 | 2 | 0 | 0 | 0 | 0 |
| 0.95 | 500 | 499 | 498 | 495 | 484 | 437 | 242 | 129 | 55 | 19 | 2 | 1 | 0 | 0 | 0 | 0 |
| 1.00 | 496 | 497 | 495 | 487 | 462 | 389 | 176 | 88 | 37 | 12 | 2 | 2 | 0 | 0 | 0 | 0 |

Counts without a threshold (found / near / wrong of 500; every query gets an answer) and the largest control score of
each map:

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
| 101,242,342 | 412 / 0 / 88 | 54 / 0 / 446 | 0 / 0 / 500 | 10.75 |
| 217,807,302 | 167 / 0 / 333 | 7 / 0 / 493 | 0 / 0 / 500 | 10.88 |
| 470,457,587 | 85 / 0 / 415 | 0 / 0 / 500 | 0 / 0 / 500 | 11.00 |
| 1,001,089,626 | 23 / 0 / 477 | 2 / 0 / 498 | 0 / 0 / 500 | 10.75 |

The median score of a found answer is 394 to 395 at zero noise and 15 to 20 at sigma 1.0 m on the smallest and the
47.0 M map; the median control score is 6.1 to 6.6 and the largest 10.0 to 13.9 (check 5). Oracle fields per cell
(`OUT/cells.json`): `oracle_votes_median` (votes of the best-ranked group within 2 m and 5 deg of the true pose, 0 if
none), `oracle_rank_median`, `oracle_far_votes_median` (most votes of a group beyond 15 m), `oracle_checked` (queries
whose true pose is among the 5 groups of the count check), `oracle_present` (queries with a group at the true pose).

## 5. Worlds with heights

### 5.1 Maps (Tables 4 and 5)

Columns as Table 2. Built with the GPU stream (section 3; R = 9 and 61 also with the reference stream, equal). GPU map
and host peak: the load of the method for the runs of the design quota.

**Table 4. Heights up to 10 m, most below 2 m (folder h1).**

| landmarks | area (km2) | map triples | after selection (K) | table entries | kept of selected | sub-cells (at quota) | build (s) | table form | GPU map (GB) | host peak (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,209 | 0.81 | 181,895 | 145,846 (20) | 145,846 | 100.0% | 119,546 (0.0%) | 2 | f32 | 0.02 | 0.94 |
| 21,142 | 1.69 | 377,266 | 303,478 (41) | 303,478 | 100.0% | 208,842 (0.0%) | 4 | f32 | 0.05 | 0.95 |
| 45,461 | 3.61 | 811,090 | 649,375 (87) | 649,375 | 100.0% | 336,037 (0.0%) | 4 | f32 | 0.07 | 0.98 |
| 98,354 | 7.84 | 1,755,465 | 1,405,571 (187) | 1,405,571 | 100.0% | 498,716 (0.0%) | 5 | f32 | 0.14 | 1.02 |
| 220,908 | 17.64 | 3,947,080 | 3,158,656 (423) | 3,158,656 | 100.0% | 705,186 (0.0%) | 6 | f32 | 0.33 | 1.12 |
| 464,832 | 37.21 | 8,308,739 | 6,648,805 (885) | 6,648,805 | 100.0% | 937,518 (0.0%) | 26 | f32 | 0.61 | 1.32 |
| 1,012,363 | 81.00 | 18,103,132 | 14,484,265 (1,929) | 14,484,246 | 100.0% | 1,215,137 (0.0%) | 18 | f32 | 1.32 | 1.81 |
| 2,178,018 | 174.24 | 38,948,370 | 31,160,273 (4,153) | 31,025,737 | 99.6% | 1,523,610 (0.2%) | 26 | f32 | 1.66 | 1.33 |
| 4,704,510 | 376.36 | 84,132,778 | 67,307,526 (8,992) | 59,929,962 | 89.0% | 1,869,060 (3.9%) | 54 | f32 | 2.87 | 1.72 |
| 10,154,728 | 812.25 | 181,598,905 | 145,280,648 (19,421) | 95,294,240 | 65.6% | 2,239,978 (7.7%) | 80 | f32 | 4.51 | 2.56 |
| 21,845,701 | 1,747.24 | 390,696,060 | 312,558,625 (41,797) | 138,786,572 | 44.4% | 2,629,082 (11.3%) | 130 | f32 | 7.39 | 4.30 |
| 46,964,151 | 3,757.69 | 839,958,582 | 671,966,869 (89,745) | 191,718,799 | 28.5% | 3,014,020 (15.2%) | 230 | f32 | 11.64 | 9.03 |
| 101,242,342 | 8,100.00 | 1,810,757,371 | 1,448,607,864 (193,460) | 254,336,836 | 17.6% | 3,430,220 (19.0%) | 232 | f32 | 19.29 | 17.94 |

**Table 5. Heights up to 10 m, wider spread (folder h2).**

| landmarks | area (km2) | map triples | after selection (K) | table entries | kept of selected | sub-cells (at quota) | build (s) | table form | GPU map (GB) | host peak (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10,209 | 0.81 | 182,143 | 150,329 (8) | 150,329 | 100.0% | 139,286 (0.0%) | 3 | f32 | 0.02 | 0.94 |
| 21,142 | 1.69 | 377,885 | 306,291 (15) | 306,291 | 100.0% | 263,904 (0.0%) | 5 | f32 | 0.05 | 0.95 |
| 45,461 | 3.61 | 812,461 | 651,664 (31) | 651,664 | 100.0% | 483,542 (0.0%) | 6 | f32 | 0.08 | 0.97 |
| 98,354 | 7.84 | 1,758,692 | 1,409,322 (66) | 1,409,322 | 100.0% | 805,625 (0.0%) | 6 | f32 | 0.14 | 1.02 |
| 220,908 | 17.64 | 3,954,440 | 3,169,542 (149) | 3,169,542 | 100.0% | 1,205,734 (0.0%) | 8 | f32 | 0.33 | 1.12 |
| 464,832 | 37.21 | 8,324,595 | 6,661,958 (310) | 6,661,958 | 100.0% | 1,614,196 (0.0%) | 24 | f32 | 0.61 | 1.32 |
| 1,012,363 | 81.00 | 18,137,778 | 14,513,371 (675) | 14,513,371 | 100.0% | 2,065,153 (0.0%) | 16 | f32 | 1.33 | 1.81 |
| 2,178,018 | 174.24 | 39,023,126 | 31,219,806 (1,453) | 31,219,806 | 100.0% | 2,522,108 (0.0%) | 37 | f32 | 1.66 | 1.33 |
| 4,704,510 | 376.36 | 84,294,853 | 67,436,322 (3,144) | 67,416,439 | 100.0% | 2,994,918 (0.0%) | 55 | f32 | 3.14 | 1.72 |
| 10,154,728 | 812.25 | 181,951,891 | 145,564,149 (6,788) | 142,450,513 | 97.9% | 3,471,350 (2.0%) | 102 | f32 | 6.21 | 2.56 |
| 21,845,701 | 1,747.24 | 391,454,942 | 313,166,703 (14,608) | 235,049,088 | 75.1% | 3,937,290 (11.1%) | 140 | f32 | 10.86 | 4.35 |
| 46,964,151 | 3,757.69 | 841,583,298 | 673,268,440 (31,365) | 336,003,723 | 49.9% | 4,350,816 (17.9%) | 269 | f32 | 16.83 | 9.04 |
| 101,242,342 | 8,100.00 | 1,814,261,952 | 1,451,413,513 (67,615) | 444,964,606 | 30.7% | 4,789,716 (24.5%) | 330 | f32 | 26.15 | 17.94 |

The heights spread the descriptors over the two dz dimensions: at 47.0 M landmarks the table holds 3.0 M (first world
with heights) and 4.35 M (second) occupied sub-cells against 15,145 in the plane world, so it keeps 191.7 M and 336.0 M
entries (28.5% and 49.9% of the selected triples) against 3.1 M. The table first drops triples at 1.0 M landmarks
(19 entries; 0.4% at 2.2 M) and at 4.7 M landmarks (19,883 entries), against 45,461 landmarks in the plane world. The
GPU memory of the map grows with the table: 11.6 and 16.8 GB at 47.0 M landmarks (exclusive lock), against 4.8 GB.

### 5.2 Recall at 100% precision (Tables 6 and 7)

Found answers at 100% precision, of 500 queries per cell (method: final design; data: synthetic worlds with heights;
count form: found within 2 m and 5 deg, false = wrong beyond 15 m or any control answer). Columns: map size in
landmarks. The noise acts on x, y and z.

**Table 6. Heights up to 10 m, most below 2 m.**

| sigma (m) | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.05 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.10 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.15 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.20 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.25 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.30 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.35 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.40 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.45 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.50 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 498 | 484 |
| 0.55 | 500 | 500 | 500 | 499 | 500 | 500 | 499 | 500 | 499 | 499 | 497 | 483 | 430 |
| 0.60 | 497 | 498 | 498 | 500 | 496 | 498 | 498 | 495 | 490 | 490 | 454 | 412 | 301 |
| 0.65 | 477 | 479 | 476 | 479 | 466 | 471 | 465 | 469 | 436 | 437 | 361 | 265 | 188 |
| 0.70 | 420 | 428 | 424 | 414 | 402 | 403 | 406 | 408 | 339 | 332 | 229 | 147 | 84 |
| 0.75 | 331 | 328 | 322 | 304 | 280 | 278 | 280 | 277 | 217 | 204 | 109 | 58 | 40 |
| 0.80 | 227 | 212 | 209 | 189 | 168 | 93 | 112 | 162 | 106 | 115 | 43 | 22 | 13 |
| 0.85 | 128 | 120 | 112 | 116 | 79 | 77 | 63 | 80 | 42 | 44 | 14 | 6 | 5 |
| 0.90 | 60 | 63 | 53 | 51 | 14 | 34 | 13 | 30 | 12 | 17 | 5 | 3 | 2 |
| 0.95 | 33 | 37 | 30 | 9 | 16 | 12 | 11 | 8 | 3 | 3 | 4 | 1 | 1 |
| 1.00 | 23 | 26 | 18 | 15 | 9 | 11 | 10 | 5 | 3 | 2 | 1 | 1 | 1 |

**Table 7. Heights up to 10 m, wider spread.**

| sigma (m) | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.05 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.10 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.15 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.20 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.25 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.30 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.35 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.40 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.45 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.50 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.55 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 499 | 492 |
| 0.60 | 498 | 498 | 500 | 499 | 498 | 491 | 500 | 495 | 498 | 495 | 493 | 487 | 434 |
| 0.65 | 484 | 480 | 483 | 481 | 481 | 480 | 474 | 474 | 474 | 477 | 454 | 429 | 314 |
| 0.70 | 446 | 435 | 435 | 433 | 415 | 408 | 418 | 397 | 429 | 398 | 368 | 294 | 197 |
| 0.75 | 369 | 336 | 343 | 338 | 301 | 277 | 309 | 268 | 269 | 270 | 238 | 174 | 85 |
| 0.80 | 264 | 239 | 244 | 230 | 224 | 169 | 192 | 130 | 136 | 94 | 117 | 74 | 46 |
| 0.85 | 172 | 149 | 125 | 119 | 110 | 101 | 80 | 76 | 76 | 46 | 62 | 38 | 18 |
| 0.90 | 99 | 86 | 84 | 85 | 61 | 47 | 33 | 36 | 61 | 35 | 26 | 10 | 7 |
| 0.95 | 61 | 53 | 58 | 55 | 39 | 30 | 27 | 15 | 21 | 21 | 13 | 7 | 2 |
| 1.00 | 36 | 29 | 30 | 28 | 18 | 11 | 11 | 6 | 4 | 5 | 1 | 2 | 0 |

Counts without a threshold (found / near / wrong of 500) and the largest control score per map:

| landmarks | sigma 0: found / near / wrong | sigma 0.5 | sigma 1.0 | largest control score |
|---|---|---|---|---|
| 10,209 | 500 / 0 / 0 | 500 / 0 / 0 | 87 / 13 / 400 | 7.00 |
| 21,142 | 500 / 0 / 0 | 500 / 0 / 0 | 91 / 13 / 396 | 7.00 |
| 45,461 | 500 / 0 / 0 | 500 / 0 / 0 | 80 / 8 / 412 | 7.62 |
| 98,354 | 500 / 0 / 0 | 500 / 0 / 0 | 57 / 1 / 442 | 7.00 |
| 220,908 | 500 / 0 / 0 | 500 / 0 / 0 | 34 / 1 / 465 | 7.00 |
| 464,832 | 500 / 0 / 0 | 500 / 0 / 0 | 28 / 2 / 470 | 7.00 |
| 1,012,363 | 500 / 0 / 0 | 500 / 0 / 0 | 30 / 1 / 469 | 7.00 |
| 2,178,018 | 500 / 0 / 0 | 500 / 0 / 0 | 31 / 1 / 468 | 7.00 |
| 4,704,510 | 500 / 0 / 0 | 500 / 0 / 0 | 24 / 0 / 476 | 8.00 |
| 10,154,728 | 500 / 0 / 0 | 500 / 0 / 0 | 12 / 0 / 488 | 7.75 |
| 21,845,701 | 500 / 0 / 0 | 500 / 0 / 0 | 5 / 0 / 495 | 8.00 |
| 46,964,151 | 500 / 0 / 0 | 499 / 0 / 1 | 1 / 0 / 499 | 8.00 |
| 101,242,342 | 500 / 0 / 0 | 486 / 0 / 14 | 2 / 0 / 498 | 7.00 |

| landmarks | sigma 0: found / near / wrong | sigma 0.5 | sigma 1.0 | largest control score |
|---|---|---|---|---|
| 10,209 | 500 / 0 / 0 | 500 / 0 / 0 | 94 / 16 / 390 | 6.00 |
| 21,142 | 500 / 0 / 0 | 500 / 0 / 0 | 91 / 13 / 396 | 6.88 |
| 45,461 | 500 / 0 / 0 | 500 / 0 / 0 | 95 / 17 / 388 | 6.88 |
| 98,354 | 500 / 0 / 0 | 500 / 0 / 0 | 92 / 13 / 395 | 6.88 |
| 220,908 | 500 / 0 / 0 | 500 / 0 / 0 | 85 / 8 / 407 | 6.88 |
| 464,832 | 500 / 0 / 0 | 500 / 0 / 0 | 56 / 4 / 440 | 7.00 |
| 1,012,363 | 500 / 0 / 0 | 500 / 0 / 0 | 22 / 1 / 477 | 6.00 |
| 2,178,018 | 500 / 0 / 0 | 500 / 0 / 0 | 29 / 1 / 470 | 7.00 |
| 4,704,510 | 500 / 0 / 0 | 500 / 0 / 0 | 28 / 1 / 471 | 6.00 |
| 10,154,728 | 500 / 0 / 0 | 500 / 0 / 0 | 22 / 0 / 478 | 7.00 |
| 21,845,701 | 500 / 0 / 0 | 500 / 0 / 0 | 15 / 0 / 485 | 7.00 |
| 46,964,151 | 500 / 0 / 0 | 500 / 0 / 0 | 7 / 0 / 493 | 6.88 |
| 101,242,342 | 500 / 0 / 0 | 500 / 0 / 0 | 3 / 0 / 497 | 6.88 |

### 5.3 The three worlds side by side

Up to sigma 0.45 m the worlds with heights keep 500 of 500 in every map to 101 M landmarks (at 0.5 m: 498 and 484 of
500 at 47 M and 101 M in the first world), where the plane world finds 82 of 500 at 47.0 M and sigma 0.5 m. Above sigma 0.55 m the worlds with heights lose
recall on every map, also on the smallest one (sigma 1.0 m: 23 and 36 of 500 at 10.2 k landmarks, against 496 in the
plane world). Two causes, both in the descriptor: (1) in the worlds with heights the noise moves every query landmark
also in z, so the two dz entries of a query triple carry noise of two landmarks each (standard deviation sigma sqrt(2));
in the plane world the dz entries are exactly 0 in the query and in the map; (2) the radius test of the lookup is one
radius (0.8 m) over all five numbers, so the same sigma moves a query descriptor farther from its map triple when five
numbers carry noise instead of three. The group at the true pose then collects fewer votes. Median votes of the group at
the true pose (oracle, 0 when no group lies there) and found at 100% precision on the smallest map (10,209 landmarks):

| sigma (m) | plane world: votes / found | heights up to 10 m, most below 2 m: votes / found | heights up to 10 m, wider spread: votes / found |
|---|---|---|---|
| 0.0 | 786 / 500 | 736 / 500 | 744 / 500 |
| 0.1 | 752 / 500 | 704 / 500 | 713 / 500 |
| 0.2 | 685 / 500 | 577 / 500 | 583 / 500 |
| 0.3 | 510 / 500 | 288 / 500 | 290 / 500 |
| 0.4 | 338 / 500 | 122 / 500 | 122 / 500 |
| 0.5 | 216 / 500 | 51 / 500 | 53 / 500 |
| 0.6 | 140 / 500 | 23 / 497 | 23 / 498 |
| 0.7 | 92 / 500 | 10 / 420 | 10 / 446 |
| 0.8 | 60 / 500 | 4 / 227 | 4 / 264 |
| 0.9 | 38 / 500 | 2 / 60 | 2 / 99 |
| 1.0 | 26 / 496 | 0 / 23 | 0 / 36 |

At sigma 0.5 m the group at the true pose holds a median of 216 votes in the plane world and 51 and 53 votes in the
worlds with heights; at sigma 0.8 m, 60 against 4. The best group at another place holds a median of 4 to 8 votes in
the plane world and 2 to 4 votes in the worlds with heights in every cell (`oracle_far_votes_median` in the cells
files), so recall falls when the group at the true pose drops to that level. On large maps the order turns: at 47.0 M
landmarks and sigma 0.6 m the plane world finds 38 of 500, the worlds with heights 412 and 487, because their tables
keep a much larger share of the map triples (section 5.1).

## 6. Heights of real maps

The height difference dz of every landmark to its 8 nearest landmarks in maps of the final design (read only:
`landmarks.npz`; the map triples and sub-cells from the engine cache of the map, key cfce6e24, which holds the selected
triples), against the synthetic worlds (`scripts/synth_saturation/realmaps.py`, `OUT/checks/real_heights.json`). The
neighbours are taken in x, y (as the lead's first measurement) and in 3-D (the neighbour rule of the map triples).
Sub-cells: occupied sub-cells of the quota table rule (float32 descriptors, grid origin = minimum - 1.6 m, edge 0.8 m)
over the triples of the table input; for the synthetic worlds from the built maps of 98 k and 221 k landmarks (Tables 2,
4, 5), whose number of selected triples is near that of the real maps.

| map | landmarks | z std (m) | dz std, 8 nearest in x, y (m) | median abs dz (m) | dz std, 8 nearest in 3-D (m) | median abs dz (m) | map triples (table input) | occupied sub-cells | sub-cells per 1,000 triples |
|---|---|---|---|---|---|---|---|---|---|
| KITTI 00 | 13,895 | 4.75 | 1.17 | 0.62 | 1.01 | 0.56 | 590,040 | 217,184 | 368 |
| KITTI 13 | 16,722 | 4.30 | 1.56 | 0.59 | 0.86 | 0.34 | 625,096 | 123,046 | 197 |
| KITTI (runtime map) | 29,726 | 5.28 | 1.74 | 0.69 | 0.84 | 0.36 | 1,076,462 | 178,460 | 166 |
| MulRan (runtime map) | 96,233 | 2.11 | 1.86 | 0.94 | 0.91 | 0.40 | 3,253,683 | 420,627 | 129 |
| NCLT (runtime map) | 119,410 | 5.25 | 2.12 | 1.03 | 0.83 | 0.40 | 4,561,089 | 454,789 | 100 |
| plane world, map R 28 | 98,354 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1,403,160 | 11,332 | 8 |
| plane world, map R 42 | 220,908 | - | - | - | - | - | 3,154,296 | 12,120 | 4 |
| heights up to 10 m, most below 2 m, map R 28 | 98,354 | 1.40 | 1.98 | 1.15 | 1.94 | 1.13 | 1,405,571 | 498,716 | 355 |
| heights up to 10 m, most below 2 m, map R 42 | 220,908 | - | - | - | - | - | 3,158,656 | 705,186 | 223 |
| heights up to 10 m, wider spread, map R 28 | 98,354 | 2.25 | 3.19 | 2.09 | 3.07 | 2.00 | 1,409,322 | 805,625 | 572 |
| heights up to 10 m, wider spread, map R 42 | 220,908 | - | - | - | - | - | 3,169,542 | 1,205,734 | 380 |

Real maps: dz standard deviation 1.2 to 2.1 m and median |dz| 0.6 to 1.0 m with neighbours in x, y; with 3-D neighbours
0.8 to 1.0 m and 0.34 to 0.56 m (real heights are correlated in space: walls, poles, terrain). The first world with
heights matches the x, y numbers of the real maps at the upper end (2.0 m, 1.15 m); its heights are independent between
neighbours, so its 3-D numbers stay high (1.9 m, 1.13 m). Per 1,000 triples the real maps occupy 100 to 368 sub-cells,
the plane world 4 to 8, the first world with heights 223 to 355 and the second 380 to 573 at about the same number of
triples: the real maps lie between the plane world and the first world with heights, nearer to the latter.

## 7. Maps above 47 M landmarks

### 7.1 Host memory of the load and R = 900 on the whole map

The method's map load sorts all map landmarks on the host twice: the count grid (`gpu/count_grid.py` lines 31-46,
`local_grid`, called from `gpu/backend_tri.py` line 120) and the count-check grid (`gpu/lmrule_kernels.py` lines
161-185, `LmGrid.__init__`, called from `methods/ours_gpu.py` line 630), each with several temporary arrays of 8 to 24
bytes per landmark, while the landmark map and the engine cache are held. Measured peak resident memory of the run
process after the load: 9.02 GiB at 46,964,151 landmarks (part 1, all three worlds 9.03-9.04 GiB) and 17.92 GiB at
101,242,342 landmarks (R = 900, all three worlds and quotas 17.92-17.94 GiB): 206 and 190 bytes per landmark. The
machine stops any process of this repository above 24 GiB resident (`scripts/tools/mem_watchdog.sh`; the user raised the
limit from 16 GiB on 2026-12-11 for these runs); R = 900 loads on the whole map in the three worlds, under the exclusive
GPU lock with a host limit of 19 to 22 GB. By the same rate the map of R = 1320 (217.8 M landmarks) needs about 38 GiB
and does not load on the whole map.

R = 900 on the whole map: plane world all three quotas (Table 2, section 8); worlds with heights the design
quota (Tables 4 to 7) and all three quotas (section 8). GPU memory of the loaded map at R = 900, design quota: 10.23 GB (plane),
19.29 GB and 26.15 GB (worlds with heights; f32, exclusive lock).

**What a leaner host path would need (not implemented).** Both grids need only the cell of every landmark and the
landmarks in cell order. A load that builds them in pieces (the landmarks of a range of cells at a time, read from the
landmark file in chunks; one sort of 8-byte cell keys instead of several temporary arrays per landmark), that shares
one float64 copy of the positions between the landmark map, the engine cache and both grids (today the landmark map and
the engine cache hold one copy each), and that frees each temporary before the next step, would hold the positions once
and one 8-byte id array per grid, about 40 bytes per landmark plus one piece: about 4 GB at 101 M and 40 GB at 1.0 G
landmarks. On the GPU the map holds 101 bytes per landmark at R = 900 (10.23 GB in the plane world, whose table takes
0.12 GB); the count-check grid keeps its own float64 copy of the positions with type and id (32 bytes per landmark,
`gpu/lmrule_kernels.py` lines 173-175), which a shared copy would save.

### 7.2 Reduced landmark set (plane world from R = 900)

**Why.** The table of the plane world holds at most 3.7 M entries at every map size (Table 2); what does not fit above
R = 900 is the landmark set (190 bytes of host memory and 101 bytes of GPU memory per landmark at the load, section
7.1). The engine reads map landmarks only in three places:

1. through the table entries: the fit of every candidate, the pooled fits and the regroup read the three landmarks of a
   map triple (`gpu/kernels_scale.py`, `gpu/kernels_tri.group_pool`, `KS.regroup`);
2. in the count of every group at its pooled pose (`kernels_tri.group_solve` -> kernel `group_solve3` of
   `gpu/cuda/triples.cu`: per moved query landmark the nearest map landmark within the count radius 0.8 m,
   `count_near_local` of `gpu/cuda/item_math.cuh`, float64 differences, so the count does not depend on where the rest
   of the map lies) and in the final fit on these matches;
3. in the count check of the first 5 groups at their final pose and at 8 moved copies of it (shifts of 6 m, turns of
   90, 180, 270 deg; `LmGrid.assign` of `gpu/lmrule_kernels.py`: the nearest map landmark within the gate 1.5 m, the
   density within 3.0 m, float64).

**The set.** (a) every landmark of a table entry, and (b) every landmark of the tiles (50 m) that meet a disc of radius
D around the position t of each pose at which the run evaluates a count or a check. A moved query landmark R x + t lies
within |x| of t (3-D length of the landmark in the query frame, any rotation), so

    D = rho + 0.8 m around a count pose,   D = rho + 3.0 m around a check pose,

with rho the largest |x| of the query (measured per query and noise level; 100.0 to 103.0 m in all runs). The poses come from the run itself: two wrappers record the translation of every pooled pose (the output
of `kernels_tri.group_solve`) and of every check pose (the poses given to `LmGrid.assign`); they only read. The landmark
ids of the table are remapped to the set by rank (the order of the ids is kept, so every sort and every tie by object id
in the engine sees the same order). The set is generated from the tile seeds (the landmarks of a tile and their ids are
those of the whole map).

**Iteration per cell (map, sigma; and the control queries of a map).** Run 1 uses (a) and the tiles around the true
query positions (radius rho + 3.0 + 8 m; none for the control queries). The pooled poses depend only on the table
entries, so they are those of the whole map in every run. After a run, the tiles around every recorded pose (radius rho
+ 3.0 + 8 m; the 8 m only save reruns) are added and the cell runs again, until a run records no pose whose tiles (radius
rho + 0.8 m for a count pose, rho + 3.0 m for a check pose) are not all in the set. In that run every count and every
check read all map landmarks it would read on the whole map, so its answers are those of the whole map.

**What can still differ.** Two map landmarks at the same quantised squared distance from a moved query landmark in the
count (20-bit code of d^2 / r^2) are ordered by their place in the count grid, which depends on the set; one landmark
is matched instead of the other. The bound of the float32 pre-test of the regroup (`regroup_f32`) uses the largest
|coordinate| of the map; it is a bound for both sets (the set's largest is not above the whole map's), so the members do
not change. The float32 effect of the map centre (`gpu/count_grid.py`) applies only to the count without `count_local`;
the final design counts with `count_local` (float64 differences), so the map centre does not enter.

**Proof by run.** The reduced runs against the runs on the whole map, every row (answer pose, score, lead, pick, the
test2 scores of the 5 candidates, votes and counts of the first 10 groups, counters, oracle fields), 21 noise levels and
the control queries (`reduced.py compare`, `OUT/checks/reduced_R<R>.json`):

| map | landmarks | rows compared | rows different | landmarks of the last set (median of the 22 cells) | of which table entries | iterations |
|---|---|---|---|---|---|---|
| R = 418 | 21,845,701 | 11,000 | 0 | 12,104,627 | 5,541,460 | 2 in every cell |
| R = 613 | 46,964,151 | 11,000 | 0 | 14,711,193 | 6,619,967 | 2 in every cell |
| R = 900 | 101,242,342 | 11,000 | 0 | 16,316,705 | 7,581,163 | 2 in every cell |

Every cell needed two runs: the first on the table landmarks and the tiles around the true poses, the second with the
tiles around every recorded pose; the second run recorded no pose outside its set. No row of 33,000 differs; the tie
case of the count did not occur.

**Results above R = 900** (Table 2, rows marked "reduced set", and Table 3): the sets hold a median of 17.3 M, 17.8 M and 18.5 M landmarks at
R = 1320, 1940 and 2830 (218 M, 470 M and 1.0 G landmarks in the map; of them 8.4 M, 9.2 M and 9.9 M landmarks of table
entries), every cell converged in two runs, the largest set held 19.2 M landmarks. Peak resident memory of the run
process: 5.8, 6.6, 9.8, 7.2 and 7.9 GiB at R = 418, 900, 1320, 1940 and 2830 (`*.cover.json`; R = 613 not recorded),
below the 10 GB limit of the job; each load took at most 35 s. Recall at 100% precision at
zero noise: 167, 85 and 23 of 500; at sigma 0.3 m: 85, 24 and 9 (Table 3).

### 7.3 Table statistics of the worlds with heights above R = 900

Count passes only (passes 1 to 3 of the GPU stream: map triples, selection, sub-cells of the table; no layout file, no
load, no query; `gbuild.py stats`, `<world folder>/stats/stats_R<R>.json`), with the built maps of 47.0 M and 101 M
landmarks for comparison. Kept of selected = table entries / selected triples; at quota = share of the occupied
sub-cells with 256 entries. One count pass of the 1.0 G map took 225 to 237 s (passes 1, 2, 3: 225 + 234 + 236 s and
226 + 233 + 237 s), with a peak resident memory of 3.1 GiB.

**Table 8. Table statistics from 47 M landmarks.**

| world | landmarks | map triples | selected | table entries | kept of selected | sub-cells | at quota | from |
|---|---|---|---|---|---|---|---|---|
| plane world | 46,964,151 | 839,024,309 | 671,219,599 | 3,079,174 | 0.46% | 15,145 | 72.6% | build |
| plane world | 101,242,342 | 1,808,737,892 | 1,446,990,452 | 3,268,109 | 0.23% | 15,280 | 77.2% | build |
| heights up to 10 m, most below 2 m | 46,964,151 | 839,958,582 | 671,966,869 | 191,718,799 | 28.5% | 3,014,020 | 15.2% | build |
| heights up to 10 m, most below 2 m | 101,242,342 | 1,810,757,371 | 1,448,607,864 | 254,336,836 | 17.6% | 3,430,220 | 19.0% | build |
| heights up to 10 m, most below 2 m | 217,807,302 | 3,895,609,823 | 3,116,488,089 | 326,538,918 | 10.5% | 3,846,124 | 23.0% | count passes |
| heights up to 10 m, most below 2 m | 470,457,587 | 8,414,549,511 | 6,731,640,459 | 408,581,778 | 6.1% | 4,259,994 | 27.2% | count passes |
| heights up to 10 m, most below 2 m | 1,001,089,626 | 17,905,738,155 | 14,324,591,533 | 497,449,778 | 3.5% | 4,653,974 | 31.5% | count passes |
| heights up to 10 m, wider spread | 46,964,151 | 841,583,298 | 673,268,440 | 336,003,723 | 49.9% | 4,350,816 | 17.9% | build |
| heights up to 10 m, wider spread | 101,242,342 | 1,814,261,952 | 1,451,413,513 | 444,964,606 | 30.7% | 4,789,716 | 24.5% | build |
| heights up to 10 m, wider spread | 217,807,302 | 3,903,167,060 | 3,122,538,118 | 558,565,679 | 17.9% | 5,206,818 | 30.7% | count passes |
| heights up to 10 m, wider spread | 470,457,587 | 8,430,858,646 | 6,744,690,040 | 673,676,003 | 10.0% | 5,582,131 | 36.6% | count passes |
| heights up to 10 m, wider spread | 1,001,089,626 | 17,940,446,947 | 14,352,362,189 | 789,614,717 | 5.5% | 5,944,855 | 41.7% | count passes |

The tables keep 3.5% and 5.5% of the selected triples at 1.0 G landmarks (497.4 M and 789.6 M entries in 4.65 M and
5.94 M sub-cells): 134 and 213 times the entries of the plane table at the same size (3.7 M). In f32 these tables
alone would take 17.9 and 28.4 GB of GPU memory, in x8 10.4 and 16.6 GB.

## 8. Quota of the lookup table (task C)

**What changes.** The quota Q of the table (entries per sub-cell; design value 256), with the engine's read cap per
sub-cell set to the same value, so that the lookup reads every stored entry: lookup option `quota=Q` and
`engine.extra.cell_cap = Q` (the two changed values; `common.params(quota=Q)`). Everything else is the frozen entry
(max_candidates 4,000,000, groups 50, member room 65,536, selection, count check). Q = 512 (the user's request) and 128.
The table of Q is built from the selection of the map (`gbuild.py qtable`: passes 3 and 4 with the grid origin of the
design table, which depends only on the selected triples). Check 2 for Q = 512 (plane world, R = 42, 220,908 landmarks,
the table keeps 74.5%): the streamed table equals the table that the method builds at its first load from the stock
path's full engine cache with `cell_cap = 512` (every array), and the answers, scores, picks, votes and counts of 4 x 500
queries (sigma 0, 0.1, 0.3 m, controls) are equal (`OUT/q512/checks/identity_R42.json`).

**Where the table first drops triples:**

- plane world: quota 128: 21,142 landmarks (110 triples dropped); quota 256: 45,461 landmarks (594 triples dropped); quota 512: 98,354 landmarks (2,864 triples dropped).
- heights up to 10 m, most below 2 m: quota 128: 1,012,363 landmarks (43,403 triples dropped); quota 256: 1,012,363 landmarks (19 triples dropped); quota 512: 2,178,018 landmarks (422 triples dropped).
- heights up to 10 m, wider spread: quota 128: 2,178,018 landmarks (3,664 triples dropped); quota 256: 4,704,510 landmarks (19,883 triples dropped); quota 512: 10,154,728 landmarks (84,868 triples dropped).

**Recall at 100% precision per quota** (found of 500; sigma 0, 0.3, 0.6 m; all 21 levels in `<world
folder>/q<Q>/cells.json`):

**Plane world.**

| sigma (m) | quota | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M | 218 M | 470 M | 1.00 G |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 453 | 363 | 284 |  |  |  |
| 0.0 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 497 | 470 | 412 | 167 | 85 | 23 |
| 0.0 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 475 |  |  |  |
| 0.3 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 498 | 475 | 370 | 177 | 105 |  |  |  |
| 0.3 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 499 | 452 | 308 | 217 | 85 | 24 | 9 |
| 0.3 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 493 | 440 | 337 |  |  |  |
| 0.6 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 494 | 441 | 279 | 144 | 57 | 19 | 9 |  |  |  |
| 0.6 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 491 | 402 | 256 | 131 | 38 | 20 | 4 | 0 | 0 |
| 0.6 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 480 | 370 | 220 | 91 | 38 |  |  |  |

**Heights up to 10 m, most below 2 m.**

| sigma (m) | quota | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.0 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.0 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.6 | 128 | 497 | 498 | 498 | 500 | 496 | 498 | 498 | 497 | 493 | 464 | 405 | 323 | 207 |
| 0.6 | 256 | 497 | 498 | 498 | 500 | 496 | 498 | 498 | 495 | 490 | 490 | 454 | 412 | 301 |
| 0.6 | 512 | 497 | 498 | 498 | 500 | 496 | 498 | 498 | 495 | 493 | 493 | 478 | 460 | 382 |

**Heights up to 10 m, wider spread.**

| sigma (m) | quota | 10.2 k | 21.1 k | 45.5 k | 98.4 k | 221 k | 465 k | 1.01 M | 2.18 M | 4.7 M | 10.2 M | 21.8 M | 47 M | 101 M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.0 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.0 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 128 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 256 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.3 | 512 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 | 500 |
| 0.6 | 128 | 498 | 498 | 500 | 499 | 498 | 491 | 500 | 495 | 497 | 490 | 477 | 443 | 332 |
| 0.6 | 256 | 498 | 498 | 500 | 499 | 498 | 491 | 500 | 495 | 498 | 495 | 493 | 487 | 434 |
| 0.6 | 512 | 498 | 498 | 500 | 499 | 498 | 491 | 500 | 495 | 498 | 498 | 494 | 492 | 481 |

**Table statistics per quota** (entries; share of the selected triples kept; share of the occupied sub-cells at the
quota):

**Plane world.**

| landmarks | selected | entries 128 | entries 256 | entries 512 | kept 128 / 256 / 512 | sub-cells at quota 128 / 256 / 512 |
|---|---|---|---|---|---|---|
| 10,209 | 145,447 | 145,447 | 145,447 | 145,447 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 21,142 | 301,583 | 301,473 | 301,583 | 301,583 | 100.0% / 100.0% / 100.0% | 0.2% / 0.0% / 0.0% |
| 45,461 | 648,231 | 546,658 | 647,637 | 648,231 | 84.3% / 99.9% / 100.0% | 24.4% / 0.3% / 0.0% |
| 98,354 | 1,403,160 | 700,717 | 1,126,218 | 1,400,296 | 49.9% / 80.3% / 99.8% | 35.3% / 24.5% / 0.5% |
| 220,908 | 3,154,296 | 843,634 | 1,445,912 | 2,350,668 | 26.7% / 45.8% / 74.5% | 43.5% / 34.8% / 24.9% |
| 464,832 | 6,639,666 | 966,044 | 1,703,129 | 2,930,933 | 14.5% / 25.7% / 44.1% | 48.9% / 41.7% / 33.9% |
| 1,012,363 | 14,466,097 | 1,089,092 | 1,955,343 | 3,456,431 | 7.5% / 13.5% / 23.9% | 53.8% / 47.0% / 40.3% |
| 2,178,018 | 31,123,577 | 1,205,884 | 2,194,660 | 3,947,032 | 3.9% / 7.1% / 12.7% | 58.8% / 52.6% / 46.1% |
| 4,704,510 | 67,230,389 | 1,321,295 | 2,433,130 | 4,435,582 | 2.0% / 3.6% / 6.6% | 63.7% / 57.8% / 51.7% |
| 10,154,728 | 145,118,426 | 1,429,081 | 2,659,373 | 4,906,077 | 1.0% / 1.8% / 3.4% | 68.2% / 62.8% / 56.9% |
| 21,845,701 | 312,210,186 | 1,531,984 | 2,873,424 | 5,353,685 | 0.5% / 0.9% / 1.7% | 72.6% / 67.7% / 62.4% |
| 46,964,151 | 671,219,599 | 1,627,150 | 3,079,174 | 5,784,059 | 0.2% / 0.5% / 0.9% | 77.6% / 72.6% / 67.7% |
| 101,242,342 | 1,446,990,452 | 1,715,627 | 3,268,109 | 6,189,872 | 0.1% / 0.2% / 0.4% | 82.1% / 77.2% / 72.5% |

**Heights up to 10 m, most below 2 m.**

| landmarks | selected | entries 128 | entries 256 | entries 512 | kept 128 / 256 / 512 | sub-cells at quota 128 / 256 / 512 |
|---|---|---|---|---|---|---|
| 10,209 | 145,846 | 145,846 | 145,846 | 145,846 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 21,142 | 303,478 | 303,478 | 303,478 | 303,478 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 45,461 | 649,375 | 649,375 | 649,375 | 649,375 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 98,354 | 1,405,571 | 1,405,571 | 1,405,571 | 1,405,571 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 220,908 | 3,158,656 | 3,158,656 | 3,158,656 | 3,158,656 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 464,832 | 6,648,805 | 6,648,805 | 6,648,805 | 6,648,805 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 1,012,363 | 14,484,265 | 14,440,862 | 14,484,246 | 14,484,265 | 99.7% / 100.0% / 100.0% | 0.2% / 0.0% / 0.0% |
| 2,178,018 | 31,160,273 | 28,366,426 | 31,025,737 | 31,159,851 | 91.0% / 99.6% / 100.0% | 4.1% / 0.2% / 0.0% |
| 4,704,510 | 67,307,526 | 45,704,600 | 59,929,962 | 66,884,698 | 67.9% / 89.0% / 99.4% | 8.7% / 3.9% / 0.2% |
| 10,154,728 | 145,280,648 | 67,106,541 | 95,294,240 | 126,255,454 | 46.2% / 65.6% / 86.9% | 12.7% / 7.7% / 3.7% |
| 21,845,701 | 312,558,625 | 93,210,307 | 138,786,572 | 198,167,798 | 29.8% / 44.4% / 63.4% | 16.6% / 11.3% / 7.0% |
| 46,964,151 | 671,966,869 | 123,863,553 | 191,718,799 | 287,219,408 | 18.4% / 28.5% / 42.7% | 21.0% / 15.2% / 10.3% |
| 101,242,342 | 1,448,607,864 | 159,573,625 | 254,336,836 | 394,843,594 | 11.0% / 17.6% / 27.3% | 25.1% / 19.0% / 13.8% |

**Heights up to 10 m, wider spread.**

| landmarks | selected | entries 128 | entries 256 | entries 512 | kept 128 / 256 / 512 | sub-cells at quota 128 / 256 / 512 |
|---|---|---|---|---|---|---|
| 10,209 | 150,329 | 150,329 | 150,329 | 150,329 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 21,142 | 306,291 | 306,291 | 306,291 | 306,291 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 45,461 | 651,664 | 651,664 | 651,664 | 651,664 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 98,354 | 1,409,322 | 1,409,322 | 1,409,322 | 1,409,322 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 220,908 | 3,169,542 | 3,169,542 | 3,169,542 | 3,169,542 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 464,832 | 6,661,958 | 6,661,958 | 6,661,958 | 6,661,958 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 1,012,363 | 14,513,371 | 14,513,371 | 14,513,371 | 14,513,371 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 2,178,018 | 31,219,806 | 31,216,142 | 31,219,806 | 31,219,806 | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% |
| 4,704,510 | 67,436,322 | 66,406,905 | 67,416,439 | 67,436,322 | 98.5% / 100.0% / 100.0% | 1.5% / 0.0% / 0.0% |
| 10,154,728 | 145,564,149 | 112,942,248 | 142,450,513 | 145,479,281 | 77.6% / 97.9% / 99.9% | 11.7% / 2.0% / 0.0% |
| 21,845,701 | 313,166,703 | 162,539,264 | 235,049,088 | 303,474,071 | 51.9% / 75.1% / 96.9% | 18.8% / 11.1% / 2.7% |
| 46,964,151 | 673,268,440 | 216,945,242 | 336,003,723 | 488,862,467 | 32.2% / 49.9% / 72.6% | 26.1% / 17.9% / 10.6% |
| 101,242,342 | 1,451,413,513 | 273,753,712 | 444,964,606 | 692,920,890 | 18.9% / 30.7% / 47.7% | 32.6% / 24.5% / 17.0% |

**Run time.** Time per query of the method's call (`backend_s`: from the back-end call to the decision, the column
"engine" of part 1), median and 90% value over the 500 map queries at sigma 0.3 m, after one warm-up pass over the same
queries; per map one exclusive hold of the GPU lock for the three quotas (R up to 418) or one hold per quota (R = 613
and 900), each hold at most 10 minutes (`timing.py`, `WOUT/timing/R<R>_q<Q>.json`). Stage split from the engine's clock
(`gpu/backend._Clock` without synchronisation: GPU time between CUDA events): lookup = `pool_s + desc_s + lookup_s`
(query triples, descriptors, table lookup); fits and votes = `fit_vote_s + vote_s`; groups = `pool_pairs_s +
pooled_fit_s + regroup_s + group_s + transfer_s`; count check = `lmrule_s` (host wall time of the count check). Table
form f32 in every row, except R = 900 of the worlds with heights: x8 for all three quotas there (marked; in the second
world the 512 table does not fit the GPU in f32, so its answer runs at R = 900 used x8 as well). `vmstat 1 5` after the lock was taken: the processor was idle 56 to 99% (all five values of
all 117 holds; other agents' processor jobs, which run outside the GPU lock, used the rest); the only other GPU process
was the same idle process of 0.44 GB in every hold. Query triples probed per query (median): 1,421, 1,420 and 1,414 in
every map and quota of the three worlds. These times replace the engine times of part 1, which were taken under the
shared lock.

**Plane world.**

| landmarks | quota | call, median / 90% | lookup | fits and votes | groups | count check | candidates | GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| 10,209 | 128 | 3.30 / 3.57 | 0.53 | 0.75 | 1.27 | 0.62 | 89,160 | 0.02 |
| 10,209 | 256 | 3.31 / 3.40 | 0.53 | 0.75 | 1.27 | 0.62 | 89,160 | 0.02 |
| 10,209 | 512 | 3.31 / 3.50 | 0.54 | 0.75 | 1.27 | 0.62 | 89,160 | 0.02 |
| 21,142 | 128 | 3.51 / 3.61 | 0.56 | 0.83 | 1.35 | 0.63 | 184,378 | 0.05 |
| 21,142 | 256 | 3.50 / 3.59 | 0.55 | 0.83 | 1.35 | 0.63 | 184,391 | 0.05 |
| 21,142 | 512 | 3.47 / 3.57 | 0.55 | 0.83 | 1.34 | 0.62 | 184,391 | 0.05 |
| 45,461 | 128 | 3.73 / 3.89 | 0.58 | 0.93 | 1.46 | 0.62 | 335,468 | 0.06 |
| 45,461 | 256 | 3.83 / 4.01 | 0.60 | 0.97 | 1.50 | 0.63 | 391,670 | 0.07 |
| 45,461 | 512 | 3.80 / 3.95 | 0.59 | 0.97 | 1.50 | 0.62 | 391,832 | 0.07 |
| 98,354 | 128 | 3.91 / 4.03 | 0.59 | 1.02 | 1.55 | 0.62 | 452,042 | 0.11 |
| 98,354 | 256 | 4.32 / 4.51 | 0.64 | 1.19 | 1.74 | 0.63 | 698,264 | 0.11 |
| 98,354 | 512 | 4.65 / 5.00 | 0.69 | 1.32 | 1.86 | 0.64 | 848,888 | 0.14 |
| 220,908 | 128 | 4.01 / 4.11 | 0.60 | 1.07 | 1.59 | 0.62 | 529,494 | 0.20 |
| 220,908 | 256 | 4.74 / 4.93 | 0.67 | 1.38 | 1.93 | 0.63 | 936,808 | 0.22 |
| 220,908 | 512 | 5.62 / 5.96 | 0.80 | 1.73 | 2.35 | 0.63 | 1,479,920 | 0.25 |
| 464,832 | 128 | 4.07 / 4.16 | 0.60 | 1.10 | 1.61 | 0.63 | 570,755 | 0.38 |
| 464,832 | 256 | 4.95 / 5.10 | 0.69 | 1.47 | 2.03 | 0.63 | 1,066,426 | 0.41 |
| 464,832 | 512 | 6.39 / 6.71 | 0.87 | 2.00 | 2.70 | 0.67 | 1,899,716 | 0.46 |
| 1,012,363 | 128 | 4.23 / 4.60 | 0.63 | 1.14 | 1.64 | 0.66 | 597,830 | 0.76 |
| 1,012,363 | 256 | 5.09 / 5.30 | 0.70 | 1.53 | 2.09 | 0.63 | 1,148,612 | 0.80 |
| 1,012,363 | 512 | 6.71 / 6.99 | 0.88 | 2.14 | 2.91 | 0.64 | 2,155,472 | 0.86 |
| 2,178,018 | 128 | 4.20 / 4.29 | 0.61 | 1.14 | 1.66 | 0.67 | 615,476 | 0.29 |
| 2,178,018 | 256 | 5.22 / 5.37 | 0.71 | 1.56 | 2.14 | 0.68 | 1,199,214 | 0.31 |
| 2,178,018 | 512 | 7.02 / 7.26 | 0.90 | 2.25 | 3.05 | 0.68 | 2,308,012 | 0.41 |
| 4,704,510 | 128 | 4.25 / 4.32 | 0.61 | 1.15 | 1.69 | 0.68 | 627,228 | 0.53 |
| 4,704,510 | 256 | 5.27 / 5.38 | 0.70 | 1.58 | 2.18 | 0.68 | 1,233,338 | 0.59 |
| 4,704,510 | 512 | 7.15 / 7.32 | 0.90 | 2.30 | 3.13 | 0.69 | 2,406,586 | 0.68 |
| 10,154,728 | 128 | 4.28 / 4.36 | 0.61 | 1.16 | 1.71 | 0.69 | 636,550 | 1.09 |
| 10,154,728 | 256 | 5.40 / 5.55 | 0.72 | 1.61 | 2.21 | 0.71 | 1,256,248 | 1.14 |
| 10,154,728 | 512 | 7.48 / 7.92 | 0.95 | 2.36 | 3.20 | 0.78 | 2,471,777 | 1.25 |
| 21,845,701 | 128 | 4.31 / 4.42 | 0.61 | 1.16 | 1.72 | 0.69 | 642,712 | 2.25 |
| 21,845,701 | 256 | 5.36 / 5.47 | 0.71 | 1.62 | 2.23 | 0.69 | 1,274,330 | 2.31 |
| 21,845,701 | 512 | 7.36 / 7.53 | 0.92 | 2.38 | 3.24 | 0.71 | 2,517,028 | 2.41 |
| 46,964,151 | 128 | 3.86 / 3.98 | 0.56 | 1.04 | 1.55 | 0.56 | 647,484 | 4.76 |
| 46,964,151 | 256 | 4.92 / 5.37 | 0.67 | 1.46 | 2.01 | 0.68 | 1,286,466 | 4.82 |
| 46,964,151 | 512 | 6.65 / 6.77 | 0.84 | 2.15 | 2.89 | 0.67 | 2,549,912 | 4.92 |
| 101,242,342 | 128 | 3.84 / 3.96 | 0.55 | 1.05 | 1.56 | 0.56 | 650,552 | 10.16 |
| 101,242,342 | 256 | 4.85 / 4.96 | 0.65 | 1.46 | 2.01 | 0.57 | 1,294,422 | 10.23 |
| 101,242,342 | 512 | 6.70 / 6.85 | 0.84 | 2.17 | 2.91 | 0.68 | 2,573,646 | 10.33 |

**Heights up to 10 m, most below 2 m.**

| landmarks | quota | call, median / 90% | lookup | fits and votes | groups | count check | candidates | GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| 10,209 | 128 | 2.06 / 2.11 | 0.47 | 0.50 | 0.38 | 0.59 | 2,074 | 0.02 |
| 10,209 | 256 | 2.08 / 2.13 | 0.47 | 0.51 | 0.38 | 0.60 | 2,074 | 0.02 |
| 10,209 | 512 | 2.08 / 2.14 | 0.47 | 0.51 | 0.38 | 0.60 | 2,074 | 0.02 |
| 21,142 | 128 | 2.16 / 2.26 | 0.48 | 0.55 | 0.40 | 0.59 | 4,002 | 0.05 |
| 21,142 | 256 | 2.16 / 2.26 | 0.49 | 0.56 | 0.40 | 0.60 | 4,002 | 0.05 |
| 21,142 | 512 | 2.18 / 2.27 | 0.49 | 0.56 | 0.40 | 0.60 | 4,002 | 0.05 |
| 45,461 | 128 | 2.29 / 2.35 | 0.50 | 0.63 | 0.45 | 0.60 | 8,142 | 0.07 |
| 45,461 | 256 | 2.29 / 2.36 | 0.50 | 0.63 | 0.45 | 0.60 | 8,142 | 0.07 |
| 45,461 | 512 | 2.32 / 2.37 | 0.51 | 0.63 | 0.45 | 0.60 | 8,142 | 0.07 |
| 98,354 | 128 | 2.50 / 2.58 | 0.52 | 0.73 | 0.53 | 0.60 | 17,360 | 0.14 |
| 98,354 | 256 | 2.52 / 2.59 | 0.52 | 0.73 | 0.53 | 0.60 | 17,360 | 0.14 |
| 98,354 | 512 | 2.50 / 2.58 | 0.52 | 0.73 | 0.53 | 0.60 | 17,360 | 0.14 |
| 220,908 | 128 | 2.61 / 3.00 | 0.54 | 0.63 | 0.72 | 0.60 | 39,244 | 0.33 |
| 220,908 | 256 | 2.61 / 3.01 | 0.54 | 0.63 | 0.72 | 0.60 | 39,244 | 0.33 |
| 220,908 | 512 | 2.61 / 3.02 | 0.54 | 0.63 | 0.72 | 0.60 | 39,244 | 0.33 |
| 464,832 | 128 | 3.05 / 3.12 | 0.56 | 0.67 | 1.11 | 0.60 | 82,360 | 0.61 |
| 464,832 | 256 | 3.05 / 3.11 | 0.56 | 0.66 | 1.11 | 0.61 | 82,360 | 0.61 |
| 464,832 | 512 | 3.05 / 3.12 | 0.56 | 0.66 | 1.11 | 0.61 | 82,360 | 0.61 |
| 1,012,363 | 128 | 3.26 / 3.35 | 0.61 | 0.75 | 1.18 | 0.61 | 177,288 | 1.32 |
| 1,012,363 | 256 | 3.27 / 3.37 | 0.61 | 0.75 | 1.18 | 0.61 | 179,657 | 1.32 |
| 1,012,363 | 512 | 3.28 / 3.38 | 0.61 | 0.75 | 1.18 | 0.61 | 179,657 | 1.32 |
| 2,178,018 | 128 | 3.57 / 3.68 | 0.65 | 0.85 | 1.30 | 0.65 | 324,292 | 1.56 |
| 2,178,018 | 256 | 3.69 / 3.84 | 0.69 | 0.89 | 1.34 | 0.66 | 378,734 | 1.66 |
| 2,178,018 | 512 | 3.72 / 3.88 | 0.69 | 0.90 | 1.35 | 0.65 | 385,824 | 1.66 |
| 4,704,510 | 128 | 3.83 / 3.97 | 0.70 | 0.94 | 1.42 | 0.66 | 457,873 | 2.36 |
| 4,704,510 | 256 | 4.31 / 4.54 | 0.84 | 1.09 | 1.59 | 0.67 | 678,509 | 2.87 |
| 4,704,510 | 512 | 4.60 / 4.92 | 0.95 | 1.18 | 1.68 | 0.66 | 811,647 | 3.12 |
| 10,154,728 | 128 | 4.07 / 4.19 | 0.75 | 1.01 | 1.52 | 0.66 | 570,380 | 3.49 |
| 10,154,728 | 256 | 4.85 / 5.07 | 0.97 | 1.29 | 1.79 | 0.67 | 939,498 | 4.51 |
| 10,154,728 | 512 | 5.83 / 6.26 | 1.36 | 1.54 | 2.13 | 0.68 | 1,416,277 | 5.63 |
| 21,845,701 | 128 | 4.24 / 4.36 | 0.79 | 1.07 | 1.59 | 0.67 | 664,287 | 5.75 |
| 21,845,701 | 256 | 5.23 / 5.45 | 1.10 | 1.39 | 1.95 | 0.67 | 1,159,005 | 7.39 |
| 21,845,701 | 512 | 6.88 / 7.34 | 1.74 | 1.82 | 2.50 | 0.68 | 1,926,450 | 9.53 |
| 46,964,151 | 128 | 4.39 / 4.87 | 0.83 | 1.11 | 1.64 | 0.68 | 719,317 | 9.19 |
| 46,964,151 | 256 | 5.63 / 6.01 | 1.23 | 1.48 | 2.07 | 0.68 | 1,324,879 | 11.64 |
| 46,964,151 | 512 | 8.12 / 8.61 | 2.13 | 2.09 | 2.81 | 0.90 | 2,352,004 | 15.07 |
| 101,242,342 | 128 | 5.49 / 5.62 | 1.52 | 1.26 | 1.86 | 0.71 | 771,206 | 13.48 (x8) |
| 101,242,342 | 256 | 6.46 / 6.66 | 1.93 | 1.55 | 2.16 | 0.69 | 1,450,026 | 15.48 (x8) |
| 101,242,342 | 512 | 10.15 / 10.61 | 3.36 | 2.49 | 3.43 | 0.71 | 2,675,335 | 18.43 (x8) |

**Heights up to 10 m, wider spread.**

| landmarks | quota | call, median / 90% | lookup | fits and votes | groups | count check | candidates | GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| 10,209 | 128 | 2.02 / 2.07 | 0.46 | 0.48 | 0.36 | 0.59 | 914 | 0.02 |
| 10,209 | 256 | 2.03 / 2.14 | 0.46 | 0.48 | 0.37 | 0.60 | 914 | 0.02 |
| 10,209 | 512 | 2.04 / 2.13 | 0.46 | 0.48 | 0.37 | 0.60 | 914 | 0.02 |
| 21,142 | 128 | 2.05 / 2.10 | 0.47 | 0.49 | 0.37 | 0.60 | 1,569 | 0.05 |
| 21,142 | 256 | 2.04 / 2.09 | 0.47 | 0.49 | 0.37 | 0.59 | 1,569 | 0.05 |
| 21,142 | 512 | 2.05 / 2.10 | 0.47 | 0.49 | 0.37 | 0.60 | 1,569 | 0.05 |
| 45,461 | 128 | 2.12 / 2.21 | 0.49 | 0.51 | 0.40 | 0.60 | 2,979 | 0.08 |
| 45,461 | 256 | 2.10 / 2.15 | 0.48 | 0.51 | 0.39 | 0.60 | 2,979 | 0.08 |
| 45,461 | 512 | 2.11 / 2.20 | 0.48 | 0.51 | 0.40 | 0.60 | 2,979 | 0.08 |
| 98,354 | 128 | 2.29 / 2.42 | 0.50 | 0.61 | 0.44 | 0.60 | 6,122 | 0.14 |
| 98,354 | 256 | 2.29 / 2.37 | 0.50 | 0.61 | 0.44 | 0.60 | 6,122 | 0.14 |
| 98,354 | 512 | 2.29 / 2.42 | 0.50 | 0.61 | 0.44 | 0.60 | 6,122 | 0.14 |
| 220,908 | 128 | 2.48 / 2.58 | 0.52 | 0.70 | 0.53 | 0.60 | 13,546 | 0.33 |
| 220,908 | 256 | 2.49 / 2.64 | 0.52 | 0.70 | 0.53 | 0.61 | 13,546 | 0.33 |
| 220,908 | 512 | 2.51 / 2.68 | 0.53 | 0.70 | 0.54 | 0.61 | 13,546 | 0.33 |
| 464,832 | 128 | 2.69 / 3.04 | 0.55 | 0.64 | 0.73 | 0.63 | 28,158 | 0.61 |
| 464,832 | 256 | 2.71 / 3.05 | 0.55 | 0.64 | 0.73 | 0.64 | 28,158 | 0.61 |
| 464,832 | 512 | 2.74 / 3.24 | 0.56 | 0.65 | 0.73 | 0.65 | 28,158 | 0.61 |
| 1,012,363 | 128 | 3.03 / 3.09 | 0.56 | 0.65 | 1.09 | 0.61 | 61,246 | 1.33 |
| 1,012,363 | 256 | 3.03 / 3.09 | 0.56 | 0.65 | 1.09 | 0.61 | 61,246 | 1.33 |
| 1,012,363 | 512 | 3.02 / 3.09 | 0.56 | 0.65 | 1.09 | 0.61 | 61,246 | 1.33 |
| 2,178,018 | 128 | 3.24 / 3.32 | 0.59 | 0.71 | 1.17 | 0.65 | 131,121 | 1.66 |
| 2,178,018 | 256 | 3.28 / 3.37 | 0.60 | 0.72 | 1.17 | 0.66 | 131,174 | 1.66 |
| 2,178,018 | 512 | 3.28 / 3.37 | 0.60 | 0.72 | 1.17 | 0.66 | 131,174 | 1.66 |
| 4,704,510 | 128 | 3.54 / 3.67 | 0.66 | 0.81 | 1.27 | 0.66 | 271,302 | 3.10 |
| 4,704,510 | 256 | 3.55 / 3.69 | 0.67 | 0.82 | 1.28 | 0.66 | 283,018 | 3.14 |
| 4,704,510 | 512 | 3.55 / 3.68 | 0.67 | 0.82 | 1.28 | 0.66 | 283,253 | 3.14 |
| 10,154,728 | 128 | 3.88 / 4.02 | 0.74 | 0.92 | 1.42 | 0.67 | 424,770 | 5.15 |
| 10,154,728 | 256 | 4.21 / 4.46 | 0.87 | 1.01 | 1.54 | 0.67 | 577,470 | 6.21 |
| 10,154,728 | 512 | 4.29 / 4.56 | 0.90 | 1.04 | 1.56 | 0.67 | 610,656 | 6.32 |
| 21,845,701 | 128 | 4.10 / 4.24 | 0.79 | 0.99 | 1.51 | 0.67 | 542,476 | 8.25 |
| 21,845,701 | 256 | 4.81 / 5.09 | 1.04 | 1.22 | 1.76 | 0.67 | 875,128 | 10.86 |
| 21,845,701 | 512 | 5.62 / 6.09 | 1.40 | 1.43 | 2.00 | 0.67 | 1,218,267 | 13.32 |
| 46,964,151 | 128 | 4.29 / 4.44 | 0.83 | 1.05 | 1.58 | 0.69 | 634,089 | 12.54 |
| 46,964,151 | 256 | 5.29 / 5.53 | 1.20 | 1.36 | 1.92 | 0.68 | 1,112,614 | 16.83 |
| 46,964,151 | 512 | 6.84 / 7.37 | 1.84 | 1.76 | 2.43 | 0.68 | 1,808,896 | 22.33 |
| 101,242,342 | 128 | 5.37 / 5.53 | 1.52 | 1.21 | 1.80 | 0.71 | 700,211 | 15.88 (x8) |
| 101,242,342 | 256 | 6.26 / 6.49 | 1.92 | 1.46 | 2.05 | 0.69 | 1,284,354 | 19.48 (x8) |
| 101,242,342 | 512 | 9.42 / 9.99 | 3.22 | 2.24 | 3.09 | 0.71 | 2,262,881 | 24.68 (x8) |

**Reading.** In the plane world the quota decides recall at large maps: at 47.0 M landmarks and sigma 0.3 m, 177 / 308 /
440 of 500 for Q = 128 / 256 / 512; at sigma 0.6 m, 19 / 38 / 91. The time per query grows with the candidates the
lookup reads: 3.9 / 4.9 / 6.7 ms at 47.0 M (0.65 / 1.29 / 2.55 M candidates), and the GPU memory of the map only a
little (4.76 / 4.82 / 4.92 GB: the plane table is small at every quota). In the worlds with heights the quota matters
only above 2 M landmarks and mainly at sigma 0.6 m and more: at 47.0 M and sigma 0.6 m 323 / 412 / 460 and 443 / 487 /
492 of 500, for 4.4 / 5.6 / 8.1 ms and 4.3 / 5.3 / 6.8 ms per query and 9.2 / 11.6 / 15.1 GB and 12.5 / 16.8 / 22.3 GB
of GPU memory; at sigma up to 0.4 m all three quotas find the same number in every map of these worlds, and at
0.45 and 0.5 m they differ on the largest maps only (lead's check of cells.json, 2026-12-12: most heights below 2 m,
sigma 0.5 m: 499 / 500 / 499 at 21.8 M, 491 / 498 / 500 at 47.0 M, 432 / 484 / 496 at 101 M; sigma 0.45 m at 101 M:
486 / 500 / 500; wider spread at 101 M: 499 / 500 / 500 at 0.45 m and 491 / 500 / 500 at 0.5 m). At 47.0 M
landmarks a quota of 512 costs 29% to 44% more time per query than 256 (plane 35%, worlds with heights 44% and 29%) and
gains recall where the table saturates; a quota of 128 saves 19% to 22% of the time and loses recall (plane world from
1.0 M landmarks at sigma 0.6 m and from 21.8 M at sigma 0; worlds with heights from 10.2 M at sigma 0.6 m). At 101 M
landmarks: plane world, sigma 0.3 m, 105 / 217 / 337 of 500 for 3.8 / 4.9 / 6.7 ms; worlds with heights, sigma 0.6 m,
207 / 301 / 382 and 332 / 434 / 481 of 500 for 5.5 / 6.5 / 10.2 and 5.4 / 6.3 / 9.4 ms (x8) and 13.5 / 15.5 / 18.4 and
15.9 / 19.5 / 24.7 GB of GPU memory. Where the
three tables are equal (plane world 10.2 k; worlds with heights up to 465 k and 1.0 M landmarks), so are the
candidates per query, and the times differ by at most 0.05 ms.

## 9. Figures

Plain matplotlib, one title, axis labels, legend or colour bar; colour scale 0 to 100% and the noise axis of part 1.
The map size axis now runs to the largest map that ran in the world (part 1: 47.0 M landmarks; plane world now 1.0 G).

Per world (`OUT/figs/`, `OUT/h1/figs/`, `OUT/h2/figs/`; per quota also in `<world folder>/q<Q>/figs/`):
1. `saturation_heat.png`, `saturation_heat_line.png`: recall at 100% precision by map size and sigma; the second with
   a dashed line at the map size where the table first drops triples.
2. `saturation_lines.png`: recall against map size for sigma 0, 0.2, 0.4, 0.6, 0.8, 1.0 m.
3. `saturation_table.png`: share of the selected map triples kept in the table and share of the occupied sub-cells at
   the quota against map size.
4. `saturation_votes.png`: median votes of the group at the true pose (oracle) and of the best group beyond 15 m.

Across the worlds (`OUT/figs/`):
5. `compare_table_share.png`: share of the selected map triples kept in the table against map size, one line per world
   (to 1.0 G landmarks; worlds with heights above R = 900 from the count passes of section 7.3).
6. `compare_recall.png`: recall at 100% precision against map size at sigma 0.3 and 0.6 m, one line per world.
7. `quota_recall_<world>.png` (three files): recall at sigma 0.3 and 0.6 m against map size, one line per quota.
8. `quota_share.png`: share of the selected map triples kept in the table against map size, colour per world, line
   style per quota.
9. `quota_time_<world>.png` (three files): time per query (median, exclusive lock) against map size, one line per
   quota.

## 10. Checks

1. **Zero noise, smallest map** (`<world folder>/checks/zero_R9.json`): 500 of 500 found in every world, largest
   position error 1.2e-13 m, largest rotation error 1.2e-6 deg, the group at the true pose first in every query. Oracle
   votes median 786 / 736 / 744 (plane / heights most below 2 m / wider spread) of 1,024 query triples.
2. **Streamed build against the stock path** (stock path: `core.tuples.map_tuples` of the whole landmark set,
   `select_map_tuples`, a full engine cache, the table built by the method at its first load, no runtime options; every
   array of the table file and every answer, score, pick, test2 score, group vote and count of 4 x 500 queries equal):
   plane world R = 9 and 42 (part 1), worlds with heights R = 9, first world with heights R = 90 (the first map where
   the quota acts: 19 entries dropped), quota 512 R = 42 (plane). Not run: the second world with heights with the quota
   acting (first at R = 194, 4.7 M landmarks; the stock enumeration of `methods/ours.wide_pool` holds about 6 KB per
   landmark, about 28 GB here). Unit tests `tests/test_synth_world.py` (processor, seconds): the block triples equal
   `map_tuples` and the streamed selection equals `select_map_tuples` on a map of 3 x 3 blocks with the cap acting, in
   all three worlds.
3. **Inputs** (`OUT/checks/zplane.json`, `<world>/checks/zheights.json`): plane world: every map descriptor has dz_B =
   dz_C = 0, no NaN, the z of every answer and group is 0. Worlds with heights: no NaN in 1.57 G map descriptors per
   world (12 maps), in the query sets and in the answers; every dz entry equals the height difference of its landmarks
   (0 mismatches in 1,568,819,362 and 1,571,856,104 map triples, counted in selection pass 1).
4. **Nested maps** (`nested_R9_R13.json`, `nested_R13_R42.json` per world): the triples of the inner tiles are equal in
   both maps (plane 141,005 and 315,899; worlds with heights 141,175 / 316,284 and 141,364 / 316,733).
5. **Control scores** (`control_scores.json` per world): largest control score per map 10.0 to 13.9 (plane), 7.0 to
   8.0 and 6.0 to 7.0 (worlds with heights); it is the threshold in 2,251 of 2,520 cells (all worlds and quotas), a
   wrong answer of the cell in the others.
6. **Table forms**: f32 and x8 equal on R = 285 in every world (11,000 rows each).
7. **GPU stream** (section 3): test blocks of every world bit-equal; whole builds equal to `build.py` (plane R = 42 and
   613, first world with heights R = 61); the R = 900 maps built twice (before and after the removal of their files)
   with equal statistics.
8. **Reduced landmark set** (section 7.2): R = 418, 613 and 900, 33,000 rows equal to the whole map.
9. **Recount** (`recount.py --world <w> --quota <Q>`, independent of `evaluate.py`: own pose errors from the stored
   answers, own count form and threshold): every cell of every world and quota gives the same found / near / wrong
   counts, threshold and found answers at 100% precision as the cells files (252 to 336 cells per world and
   quota, 0 different). The lead's recount of the two worlds with heights (504 cells) gave the same found at 100%
   precision.

## 11. Commands

```
scripts/synth_saturation/chain.sh                    # part 1 and part 2 in order (stages below)
scripts/synth_saturation/chain.sh prep checks pilot build runs probe report        # part 1 (plane world)
SYNTH_WORLD=h1 scripts/synth_saturation/chain2.sh hprep hbuild hruns hreport forms # a world with heights (also h2)
SYNTH_WORLD=h1 scripts/synth_saturation/check2q.sh   # check 2 with the quota acting
SYNTH_WORLD=h1 scripts/synth_saturation/r900.sh      # R 900 on the whole map, three quotas (also plane, h2)
scripts/synth_saturation/chain2.sh b3prep b3proof b3runs                           # plane world, reduced set
SYNTH_WORLD=h1 scripts/synth_saturation/chain2.sh b4                               # statistics above R 900 (also h2)
scripts/synth_saturation/chain_quota.sh qcheck       # check 2 for quota 512
SYNTH_WORLD=plane SYNTH_QUOTA=512 scripts/synth_saturation/chain_quota.sh qbuild qruns qreport   # also 128
SYNTH_WORLD=h1 scripts/synth_saturation/chain_quota.sh qmap                        # worlds with heights, map by map
SYNTH_WORLD=plane scripts/synth_saturation/chain_quota.sh timing                   # run times (exclusive lock)
scripts/synth_saturation/chain2.sh report; scripts/synth_saturation/chain_quota.sh figs
env -u PYTHONPATH uv run python scripts/synth_saturation/gstream.py verify --R 42  # stream check
env -u PYTHONPATH uv run python scripts/synth_saturation/realmaps.py              # heights of real maps
env -u PYTHONPATH uv run python scripts/synth_saturation/tables.py all            # the tables of this document
env -u PYTHONPATH uv run pytest -q tests/test_synth_world.py
```

Every Python job runs under `scripts/tools/mem_run.sh` (10 GB; a job above runs through `big.sh`: exclusive lock, at most
23 GB, started only with 28 GB available), every job with the GPU or more than 2 threads under
`scripts/tools/gpu_lock.sh shared`, in pieces of at most 25 minutes (exclusive holds at most 10 minutes). Per-query rows:
`<world folder>[/q<Q>]/runs/main/s<R>/s<sigma in mm>.jsonl` and `control.jsonl` (fields of part 1), reduced runs in
`OUT/runs/red/` with `*.cover.json` (sets, iterations, peak memory), timing in `<world folder>/timing/`.

## 12. What did not work

- **R = 900 on the whole map under the first process limit.** With the machine's limit of 16 GiB resident per process
  every load of R = 900 was stopped (five stages); the load needs 17.9 GiB. They ran after the limit was raised to
  24 GiB (section 7.1). The maps of R = 1320 and above do not load on the whole map at any of these limits (about 38 GiB
  at R = 1320).
- **Check 2 of the second world with heights with the quota acting** (R = 194): the stock path was stopped at 17 GB
  (the stock enumeration needs about 28 GB). Not run.
- **Parallel GPU jobs of this agent.** Reduced runs, map builds and the check runs in parallel ran out of GPU memory
  (each process keeps what its allocator reserved; the reduced runs kept the arrays of earlier loads until garbage
  collection). Fixed by one GPU job at a time, a 10 GB fraction in the stream build and a release after every load; the
  stages ran again.
- **The first stream counters** kept every block's sort buffer on the GPU (outputs of `torch.unique` are views); the
  first table passes of R = 1320 and 1940 ran out of GPU memory at about 2,000 blocks. Fixed by a copy; the values are
  unchanged.
- **The first reduced run of R = 1940** made the tiles of all 8.6 M table landmarks at once (about 250 M landmarks) and
  was stopped at the 10 GB limit; the tiles are now made in pieces.
- **The first quota steps of R = 900 in the worlds with heights** stopped: the quota table read the design table after
  it had been removed, and a disk check with an upper bound of twice the design table refused the quota-512 table of the
  second world on the external disk. The quota tables now take the grid from the selection state, and the exact need is
  checked after pass 3; the steps ran again.
