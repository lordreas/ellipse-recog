# Limits of number formats and host memory for one joint map of 500 km and more (agent `limits`, 2026-11-20)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Brief: remove the number-format and host-memory limits that stop one joint map from growing to 500 km and more, without
changing any answer on today's maps. Source of the task: [cross_dataset.md](cross_dataset.md) sections 2.1, 5 and 9
(items 4 and 5). Run ids `limits-*`; results, tables and logs under `data/work/demos/limits/` and
`data/work/runs/limits-*`. Every time in this document was measured with other agents' jobs on the machine (under
load). Reference methods: triples `ours_gpu_tri_comb`, quads `v3_quat_nb_q8` (8-byte map quads, the quad reference
from 2026-11-20) and `v3_quat_nb_q` (16 bytes), CPU engine `ours_cpu_v3`.

**Update of 2026-11-21 (section 10).** By the user's decision `count_local` is the default of the GPU methods and the
CPU method; the new reference runs `ref2-*` (Glen Shields validation, test, freeway; the joint map `all5bu`) replace the
stored ones for comparisons. Above 2^25 map objects the 8-byte quads keep the 16-byte form. The map load reads a layout
file written at the first load: the GPU load peak is the resident map plus one query's working memory (1,292 MB for a
map of 1,062 MB at 500.7 km, was 5,661 MB). The triples' per-query table per map object is a hash table. Sections 1-9
are the state of 2026-11-20 except the corrected rows of the table of limits.

## Answer

1. **Object index.** The map-object field of the pooled-pair keys is 27 bits (was 23), the grid entry of the count keys
   32 bits (was 23). Limits: 134 M map objects in the kernels (12,300 km of freeway at 10,900 objects per km), 8,192
   query objects. The order of every key is the same, so no choice changes: Glen Shields validation gives the stored
   status and the stored counts in 523 of 523 queries for all four methods. The pose difference is 0 for the triples
   and the CPU engine, and 6.4e-14 to 8.5e-14 m for the GPU quads, the same as between two runs of unchanged quad code.
2. **8-byte quads above 2^25 objects** (33.5 M objects, about 3,000 km of freeway): measured, not changed. With the
   object order of today, 12-bit offsets put 2.7% (freeway, e500) to 12.2% (Glen Shields) of the quads in the side
   table: 8.7 to 10.9 bytes per quad, +0.1 to +0.8 MB per km. Proposal in section 3; decision for the user.
3. **Float32 count.** Option `count_local` (off by default): the count takes the place-dependent numbers in float64 and
   casts only the differences (below 1.6 m) to float32. With the option on, the count does not depend on where the map
   centre lies: on Glen Shields validation moved by 250 and 1,000 km, 523 of 523 queries keep their status and every
   group count (pose difference at most 4.9e-10 m), and every group count equals the float64 count at its pose (0 of
   3,514 triple groups and 0 of 3,781 quad groups differ). The control (reference count, its centre left 250 / 1,000 km
   away) changes the top count of 88 / 229 (triples) and 95 / 214 (quads) of the 523 queries. Against the stored
   runs, the option on changes the top count of 1 Glen Shields validation query (quads), 1 test query per method and
   105 to 136 of 16,647 freeway queries, and one status (a freeway triple query at the border of the ratio rule:
   found -> refused). Cost: count kernel +28% on the GPU, +11% on the CPU, 12 bytes less per map object.
4. **Host memory.** The load reads the engine cache as a memory map and builds the lookup in chunks. The 500.7 km
   distractor map now loads with 2.6 GB of RAM (was killed at 10.9 GB) and a GPU peak of 5.7 GB; the 249 km map with
   1.9 GB (was 6.7 GB, and the 8-byte quads were killed at 10.9 GB). The union build of the 500.7 km map needs 1.3 GB
   (was 8.3 GB) and writes the same arrays. On the 500.7 km map the 8-byte quads answer the fixed sample of 2,060
   queries with 2.9 GB of RAM and 1,135 MB of GPU map (2.27 MB per km): 1,017 found, 0 answers in a distractor copy,
   196 queries at the candidate cap (section 5.3). With the count's centre 250-310 km away, 392 of the 2,060 top
   counts and 7 statuses change against the place-independent count.

## 1. Limits before and after

"Holds up to" is the limit of the format; km figures at 10,900 objects per km (freeway) or 15,200 (town), 207,000 to
250,000 quads and 476,000 triples per km (measured, [cross_dataset.md](cross_dataset.md) section 2.2).

| Item (code) | Before | After | Holds up to (after) |
|---|---|---|---|
| Pooled-pair support key `support << 40 \| (2^40 - 1 - (q << PK_MBITS \| m))` (`pool_runs`, `q2_pool_runs`, `hash_best`, `pooled_pairs` of triples.cu, CPU `pooled_pairs`) | q 17 bits, m 23 bits, support 23 bits | q 13 bits (`PK_QBITS`), m 27 bits (`PK_MBITS`), support 23 bits | 134,217,728 map objects (12,300 km of freeway, 8,800 km of town); 8,192 query objects |
| Count key `(quantised squared distance, 20 bits) << CK_EBITS \| grid entry` (`group_solve`, `q2_group_solve`, `group_solve3`, `shift_counts`, `v3_shift_counts`, CPU `match_count`) | entry 23 bits | entry 32 bits (`CK_EBITS`); the grid's object ids are int32 | 2,147,483,647 map objects (int32 ids) |
| Query objects in a group kernel (shared memory) | 2,339 (`group_solve`), 2,144 (`group_solve3`) | unchanged; from 2026-12-30 the triple kernels `group_pool`, `group_solve3`, `shift_counts` run a larger query on per-block scratch in global memory (`kernels_tri.block_scratch`, the same results) | triples: 8,191 query objects (the 13-bit query field; `kernels_tri.pool` raises above) |
| Member keys `group << 56 \| q << 36 \| m` | g 7, q 20, m 36 bits | unchanged | 6.9e10 map objects |
| Distinct (query triple, map triple) pairs of the regroup votes `g << 40 \| (t x map triples + row)` (triples) | 40 bits: 1.07 G map triples at `query_cap` 1,024 (2,250 km) | `g << RK_GSHIFT` with `RK_GSHIFT` 56 | 7.0e13 map triples at `query_cap` 1,024 (the int32 rows bind first) |
| Map tuple rows in the candidate keys (`c & 0xffffffff`, int32) | 2.1 G tuples | unchanged | 8,600-10,400 km of quads, 4,500 km of triples |
| Vote pair of the triples (`(inv << sh) \| pair`, `sh + 21 <= 62`) | `query_cap` x map triples < 2^41 | unchanged | 2.1 G map triples (as the rows) |
| Anchor of the 8-byte map quads (`pack4`, `quad_objs`) | 25 bits | unchanged; above 2^25 objects the 16-byte form (section 10.4, 2026-11-21) | 8-byte form up to 33,554,432 objects (3,080 km of freeway); above, 16 bytes per quad up to the 2^27 of the keys |
| Match count positions | float32 relative to the map centre | `count_local`: float64 differences (an option on 2026-11-20, the methods' default from 2026-11-21) | the float64 range of the map coordinates; `count_local = false`: 16 mm spacing at 250 km |
| Vote bins, quads (`vote3d.make_layout`) and triples (`tri_vote_bins`) | | unchanged | 12,600 km per axis; +-6,291 km |
| Chance table, object grid, lookup cells | | unchanged | [cross_dataset.md](cross_dataset.md) section 2.1 |
| Engine cache load (`engine_map`, `InplaceGrid`) | the whole cache in RAM, then converted copies; GPU float64 descriptor copies | memory map, chunked grid, gather on the GPU (2026-11-20); from 2026-11-21 a layout file written at the first load (section 10.5) | host: 2.4 GB at 500.7 km (first load 4.6 GB); GPU load peak: the resident map plus one query's working memory (was 49-58 bytes per map tuple) |
| Union of the engine caches (`joint.union_caches`) | the whole union in RAM (64 bytes per quad) | streamed | host: the landmark map and its views (1.3 GB at 500.7 km) |

Not a format limit, from the code: the triples' `hash_best` kept one dense array per query, (groups x map objects)
int64: 64 bytes per map object per query (298 MB at 4.65 M objects, 8.6 GB at 134 M). The quads
use a hash table there (`q2_pool_runs`). From 2026-11-21 the triples use a hash table too (section 10.6).

## 2. Object index width (item 1)

**Change** (`gpu/cuda/item_math.cuh`, `gpu/limits.py`; kernels of backend.cu, triples.cu, vote3d.cu, scale.cu; CPU
engine `cpu/cpp/engine.cpp`): the constants `PK_QBITS = 13`, `PK_MBITS = 27`, `CK_EBITS = 32`, `RK_GSHIFT = 56`
replace the literal 23, 40 and their masks. The checks of the old asserts (`Backend._ensure_vote_grid`,
`TripleBackend`, `kernels.pool_runs`, `q2_pool_runs`, `kernels_tri.best`, `CpuMap`, `CpuEngine.run`) call
`limits.check_key_limits`; `cross/joint.build` warns above 2^27 and above the 2^25 of the 8-byte quads.

Why no answer changes: the support key compares (support, then the lower (q, m) in lexicographic order); with
q < 2^13 and m < 2^27 the 40-bit field `q << 27 | m` has the same order as `q << 23 | m` for every q, m that fit the old
form. The count key compares (quantised distance, then the grid entry); the shift does not change this order. The
regroup keys only count distinct keys per group.

**Check 1 (identity, final code, every option off)** against the stored runs, Glen Shields validation
(`scripts/limits/report_refs.sh identity`):

| Method | Stored run | This run | Queries with the same status | Group counts changed | Largest pose difference |
|---|---|---|---|---|---|
| `ours_gpu_tri_comb` | `scale-k-gs-validation-tri_comb-nr` | `limits-k2-gs-val` | 523 of 523 (391 found) | 0 | 0 |
| `v3_quat_nb_q` | `scale-v-gs-val-D2` | `limits-v2-gs-val` | 523 of 523 (378 found) | 0 | 8.5e-14 m |
| `v3_quat_nb_q8` | `scale-c3-g8-gs-val` | `limits-c2-gs-val` | 523 of 523 (378 found) | 0 | 6.4e-14 m |
| `ours_cpu_v3` | `scale-c3-cpu-gs-val` | `limits-c2-gs-val` | 523 of 523 (378 found) | 0 | 0 |
| `v3_quat_nb_q`, two runs of this code | `limits-v2-gs-val` | `limits-v2b-gs-val` | 523 of 523 | 0 | 6.4e-14 m |

"Group counts changed": queries in which any of the up to 8 group counts of the debug record differs. The GPU quads
differ from run to run in the last bits: `q2_group_solve` appends the pooled pairs and the matches in the order of
shared-memory atomics, so the fit sums change their order. The first identity runs (keys widened, before the load
change: `limits-k1-gs-val`, `limits-v1-gs-val`, `limits-c1-gs-val`) gave the same table (0, 8.0e-14 m, 5.7e-14 m, 0),
and so did the runs after the merge of `boreas-eval` 841aaa2 (aerial part 2: `limits-k3-gs-val`, `limits-v3-gs-val`,
`limits-c3-gs-val`: 523 of 523, 0 counts changed, 0, 6.4e-14 m, 6.4e-14 m, 0).

**Check 2 (test with map objects above 2^23)** `tests/test_limits.py`: a small scene behind 2^23 + 11 padding objects
50 km away (the scene's object indices and grid entries are above 2^23), triples and quads, CPU engine and kernels: the
same groups, votes, counts, matches (indices shifted) and poses as the scene alone. With the old 23-bit fields the map
index overflows into the query field.

## 3. 8-byte quads beyond 2^25 objects (item 2, measured, not changed)

The 8-byte quad holds the anchor (the first object in the order of `ours_gpu.object_order`: by the first map keyframe
that saw it) in 25 bits and three signed 13-bit offsets; a quad with |offset| > 4,095 goes to the side table (row 8
bytes plus four int32, 24 bytes more). A wider anchor leaves fewer offset bits. Share of the map quads (after the stop
list, the engine cache of `v3_quat_nb_q`) in the side table, and bytes per quad
(`scripts/limits/quad_offsets.py`; `tables/quad_offsets.json`):

| Map | km | Objects | Quads (per km) | 25 + 3 x 13 (today) | 28 + 3 x 12 | 31 + 3 x 11 | 34 + 3 x 10 |
|---|---|---|---|---|---|---|---|
| Glen Shields own | 4.51 | 68,699 | 1,707,960 (378,000) | 3.18%: 8.76 B, 3.16 MB/km | 12.20%: 10.93 B, 3.94 MB/km | 35.2%: 16.5 B, 5.94 MB/km | 59.4%: 22.2 B, 8.03 MB/km |
| Freeway own | 57.36 | 626,189 | 14,352,772 (250,000) | 0.013%: 8.00 B, 1.91 MB/km | 2.77%: 8.66 B, 2.07 MB/km | 18.8%: 12.5 B, 2.98 MB/km | 44.0%: 18.6 B, 4.43 MB/km |
| Joint `all5bu` | 65.28 | 741,642 | 17,304,064 (265,000) | 1.82%: 8.44 B, 2.13 MB/km | 5.57%: 9.34 B, 2.36 MB/km | 21.6%: 13.2 B, 3.33 MB/km | 45.8%: 19.0 B, 4.80 MB/km |
| Distractor map `e500` | 500.72 | 4,653,980 | 103,610,413 (207,000) | 0.82%: 8.20 B, 1.62 MB/km | 2.73%: 8.66 B, 1.71 MB/km | 15.4%: 11.7 B, 2.31 MB/km | 39.2%: 17.4 B, 3.44 MB/km |

The anchor limits: 25 bits 33.5 M objects (3,080 km of freeway), 28 bits 268 M (24,600 km), 31 bits 2.1 G.
The town map needs a larger offset range than the road maps: 4,095 objects cover 270 m of route at the town density
(15,200 objects per km) and 375 m on the freeway (10,900 per km). An order by place instead of by first sighting
(Hilbert curve over 4 m cells, `--order hilbert:4`, `tables/quad_offsets_hilbert4.json`) gives 3.75% / 3.75% / 4.38% /
3.75% in the side table today and 8.6% / 7.1% / 8.1% / 7.2% with 12-bit offsets (Glen Shields, freeway, `all5bu`,
`e500`): better on Glen Shields with 12 bits (12.2% -> 8.6%), worse on the road maps (freeway 0.013% -> 3.75% today).
The order of first sightings stays the better choice for road maps.

**Proposal for more than 33.5 M objects** (costs per km from the table; no change made):

- (a) 28-bit anchor and three 12-bit offsets for every map: limit 268 M objects; +0.09 MB/km on `e500`, +0.16 on the
  freeway, +0.78 on Glen Shields against today's form. A change of constants in `tup.cuh`, `lookup_inplace.pack4`,
  `cpu/engine.pack_quads`, `engine.cpp quad_row` (masks 0xfffffff and 0xfff, shifts 28/40/52, flag -2048, limit 2047);
  the answers do not change (the kernels decode the original indices). Not applied: it costs memory on every map of
  today, so it is the user's decision.
- (b) the form chosen per map: 25 + 3 x 13 below 2^25 objects, 28 + 3 x 12 above. No cost for today's maps; the
  kernels then read the field widths at run time (one more argument through `TUP_ARGS`, or one compiled module per
  form).
- (c) one 25-bit index range per map tile and a tile id per quad: one byte per quad more (+0.2 to +0.4 MB/km,
  the side table share of today) and 256 tiles of 33.5 M objects. The layout rows are sorted by descriptor cell, so
  the tile of a row is not known from the row; it needs the extra byte (or a cell table per tile).
- (d) 12-byte quads (32-bit anchor, three 21-bit offsets): no side table in practice, +4 bytes per quad (+0.8 to +1.4
  MB/km), the 16-byte form at 75%.

Recommendation: (b), because it keeps today's maps unchanged and the extra cost above 33.5 M objects is at most 0.2
MB/km on road maps (freeway, `e500` mix).

## 4. Float32 count (item 3)

### 4.1 The option and its form

The kernels count, for every group pose, the query objects that land within 0.8 m of a map object (the nearest map
object per query object, every map object once). The reference rounds the map objects to float32 relative to the map
centre (the mean of all map objects) and the moved query objects as well: a place D away from the centre is counted
with positions rounded to the float32 spacing at D (2 mm at 30 km, 16 mm at 250 km, 63 mm at 1,000 km).

`count_local = true` (method value, only stored when set; GPU methods and the CPU engine; `gpu/count_grid.py`,
`count_near_local` in `item_math.cuh`): the moved query object p = R a + t stays float64; its cell in a grid built in
float64 from the map minimum; for every map object of the 2 x 2 cells the difference xm - p in float64 (from the
back-end's float64 map objects, through the entry's object id), cast to float32; from there the float32 arithmetic of the
reference (sum order, radius test, 20-bit quantised distance, tie by grid entry) is unchanged. Every number then
depends on differences only, so the count does not depend on where the centre lies. With the option off, the kernels run
the old code (a branch on a kernel argument); the identity runs of section 2 are with the option off.

Form chosen: float64 differences (the "local origin" of the brief, taken at each moved query object). The two other
forms were not built: two float32 parts per position read 24 bytes per object, as this form does; positions relative
to a tile origin read 12 bytes per object, but their float32 rounding depends on the tile grid, so the count would
change when the map moves by a distance that is not a multiple of the tile. Cost of the chosen form, measured
(`scripts/limits/count_bench.py`, Glen Shields own map, 100 queries x 256 poses x 20, the count kernel `shift_counts`
alone, under load; `tables/count_bench.jsonl`):

| | Reference | `count_local` |
|---|---|---|
| GPU, per pose (one block, 186 query objects on average) | 0.265 us | 0.340 us (+28%) |
| GPU, per query object and pose | 1.43 ns | 1.83 ns |
| CPU engine (1 thread), per pose | 7.53 us | 8.35 us (+11%) |
| Count grid memory per map object (Glen Shields: dense cells dominate) | 381.8 B | 369.8 B (no float32 positions: -12 B per object) |
| Group stage of a query (`t_group_s`, median, Glen Shields validation runs): triples / 8-byte quads / CPU | 0.133 / 0.449 / 0.062 ms | 0.145 / 0.460 / 0.062 ms |

A query counts 8 group poses and the 32 shifted poses of the local term: +3.0 us per query on the GPU, +33 us on the
CPU (at 3 to 35 ms per query). The count kernel reads 24 bytes (float64 position) plus 8 bytes (id) per visited map
object instead of 12 plus 8. On `e500` the GPU map is 73 MB smaller with the option (1,135 -> 1,062 MB, 16 bytes per
object; section 5.3).

### 4.2 Invariance to where the map centre lies

Glen Shields validation (523 queries) on the stored Glen Shields map moved as a whole by 0, 250.0 and 1,000.0 km
(offsets (176,778, 176,778) m and (707,106, 707,106) m, multiples of the triples' 3 m vote cells; joint maps
`limits-s0`, `limits-s250`, `limits-s1000` of `scripts/limits/shift_maps.py` with the one part `gs`, yaw 0; engine caches
the union of the own caches; the truth moved with the map). Runs `limits-shift-s0`, `-s250`, `-s1000`
(`scripts/cross/cross.py`). The control `_pin` is the reference count with its centre pinned at the mean of the unmoved
map (`count_center`, a test value): there the map moves 250 or 1,000 km away from the centre, as a place in a large map.
Each moved run against the run at 0 km, query by query (`scripts/limits/report_shift.sh`; poses compared as
inv(truth) x answer):

| Method | Count | 250 km: same status / top count changed / any group count changed / largest pose difference | 1,000 km: the same |
|---|---|---|---|
| `ours_gpu_tri_comb` | `count_local` | 523 / 0 / 0 / 1.1e-10 m | 523 / 0 / 0 / 4.7e-10 m |
| | reference, centre pinned | 523 / 88 / 209 / 5.4 cm | 521 / 229 / 391 / 5.4 cm |
| `v3_quat_nb_q8` | `count_local` | 523 / 0 / 0 / 1.0e-10 m | 523 / 0 / 0 / 4.9e-10 m |
| | reference, centre pinned | 522 / 95 / 164 / 6.9 cm (377 found) | 522 / 214 / 320 / 6.9 cm (377 found) |
| `ours_cpu_v3` | `count_local` | 523 / 0 / 0 / 1.1e-10 m | 523 / 0 / 0 / 4.9e-10 m |
| | reference, centre pinned | 522 / 95 / 164 / 6.9 cm (377 found) | 522 / 214 / 320 / 6.9 cm (377 found) |

The control reproduces the effect of `scripts/cross/precision.py` (16.9% of the counts changed at 250 km, measured
offline): here the top count changes in 17% (triples) and 18% (quads) of the queries at 250 km, and 44% / 41% at
1,000 km. At 0 km the pinned runs give the stored runs (523 of 523, 0 group counts changed, pose difference 0, 8.5e-14,
0 m), and the `count_local` runs give the runs of section 4.4 (523 of 523, 0 counts changed).

### 4.3 The count equals the float64 count

`scripts/limits/count_check.py`: for every query and every group with a pooled pose (at least 3 pooled pairs), the
count of the back-end against the rule of `scripts/cross/precision.py` in float64 at the same pooled pose
(`count_grid.count_float64`: nearest map object within 0.8 m by a k-d tree, every map object once). Glen Shields
validation, moved maps; groups differing / groups (top groups differing / top groups), range of the difference
(`tables/count_check.jsonl`):

| Method | Count | 0 km | 250 km | 1,000 km |
|---|---|---|---|---|
| `ours_gpu_tri_comb` | `count_local` | 0 / 3,514 (0 / 523) | 0 / 3,514 (0 / 523) | 0 / 3,514 (0 / 523) |
| | reference, centre pinned | 0 / 3,514 (0 / 523) | 268 / 3,514 (89 / 523), -3..+2 | 715 / 3,514 (228 / 523), -4..+4 |
| `v3_quat_nb_q8` | `count_local` | 0 / 3,781 (0 / 521) | 0 / 3,781 (0 / 521) | 0 / 3,781 (0 / 521) |
| | reference, centre pinned | 1 / 3,781 (1 / 521), +1 | 190 / 3,781 (94 / 521), -2..+2 | 496 / 3,781 (211 / 521), -3..+4 |
| `ours_cpu_v3` | as `v3_quat_nb_q8` in every cell | | | |

The one group of the reference at 0 km (quads, query `bec7591090a244a3`, 1.0 km from the map centre, float32 spacing
0.06 mm there) counts 115 against 114 in float64. It is the query whose count the option changes in section 4.4.

### 4.4 The option on against the stored runs (a comparison, not a choice)

One run each, `count_local = true`, everything else frozen (configs `configs/limits/limits_gs.toml`,
`limits_fw.toml`, generated by `scripts/limits/make_config.py` from the source configs); `scripts/limits/report_refs.sh
count_local`:

| Set | Method | Stored run | Run | Queries | Same status | Top count changed | Any group count changed | Largest pose difference |
|---|---|---|---|---|---|---|---|---|
| Glen Shields validation | `ours_gpu_tri_comb` | `scale-k-gs-validation-tri_comb-nr` | `limits-cl-gs-val` | 523 | 523 | 0 | 0 | 0 |
| | `v3_quat_nb_q8` | `scale-c3-g8-gs-val` | `limits-cl-gs-val` | 523 | 523 | 1 | 1 | 6.9 mm |
| | `v3_quat_nb_q` | `scale-v-gs-val-D2` | `limits-cl-gs-val` | 523 | 523 | 1 | 1 | 6.9 mm |
| | `ours_cpu_v3` | `scale-c3-cpu-gs-val` | `limits-cl-gs-val` | 523 | 523 | 1 | 1 | 6.9 mm |
| Glen Shields test | `ours_gpu_tri_comb` | `scale-k-gs-test-tri_comb-nr` | `limits-cl-gs-test` | 4,442 | 4,442 | 1 | 2 | 1.0 cm |
| | `v3_quat_nb_q8` | `scale-c3-g8-gs-test` | `limits-cl-gs-test` | 4,442 | 4,442 | 1 | 4 | 1.8 cm |
| | `ours_cpu_v3` | `scale-c3-cpu-gs-test` | `limits-cl-gs-test` | 4,442 | 4,442 | 1 | 4 | 1.8 cm |
| Freeway (FA, FB, FC, FE, FN) | `ours_gpu_tri_comb` | `scale-k-fw-tri-comb` | `limits-cl-fw` | 16,647 | 16,646 | 136 | 335 | 8.2 cm |
| | `v3_quat_nb_q8` | `scale-c3-g8-fw` | `limits-cl-fw` | 16,647 | 16,647 | 105 | 240 | 15.3 cm |

Found, near and wrong place are those of the stored runs in every row (Glen Shields validation 391 / 378 found, test
3,817 / 3,739 found, 0 near, 0 wrong place, 0 of the 109 / 615 not-in-map queries answered; freeway quads 7,696 found,
11 near, 0 wrong place), except one freeway triple query: `a530eb32b90a26a5` (131 objects) is found in the stored run
and refused with the option: its top count stays 39, the count of the best group more than 5 m away goes from 13 to 14,
and the ratio rule (top at least 3 x rival) refuses at 39 < 42 (8,355 -> 8,354 found, 2 near, 0 wrong place). The
freeway places lie up to about 25 km from the centre of the freeway map (estimated from the map box; float32 spacing 2 mm), so more counts change
there (0.8% of the top counts) than on Glen Shields (0.02%).

## 5. Host memory of map build and load (item 4)

### 5.1 Changes

- `gpu/mapload.py`: `npz_mmap` (the arrays of an uncompressed engine cache as memory maps) and `read_rows` (row
  ranges by plain file reads, so no page of the file is mapped into the process); `hash_grid_chunked` (the reference
  grid of `torch_ops.HashGrid`: minimum, largest cell index and cell keys in chunks of 4,194,304 rows, the same
  operations per row, one `torch.argsort` of all keys: the same layout); `gather_rows` (the tuples uploaded in chunks,
  gathered by the layout on the GPU); `NpzWriter` (an `.npz` written member by member, large arrays from chunks).
- `lookup_inplace.InplaceGrid`: the chunked grid when the descriptors are not stored (`fmt=none`, no sub-cells, no
  projection: every reference method); no float64 descriptor copy on the GPU when they are not stored (before: two
  copies, 8 bytes x 6 per quad each); `pack4` in chunks (the same words).
- `ours_gpu.engine_map` returns memory maps of the tuples and descriptors; `load_map` releases the GPU cache after the
  load.
- `cross/joint.union_caches` streams the union.

Same answers: the identity runs of section 2 ran with this code; `tests/test_mapload.py` compares the chunked grid
with `HashGrid` (5 and 6 numbers, equal descriptors, chunks of 4,096 rows), the gather and `pack4` (one chunk against
many), the memory maps and the writer with `np.savez`; the streamed union of `e500` equals the stored union array by
array (section 5.2).

### 5.2 Memory before and after

`scripts/limits/load_mem.sh` (one process per load, `mem_run.sh 10`, `ru_maxrss` of the process; "before" is the code of
`boreas-eval` at 365e026 run from a copy of its sources); `tables/load_mem.jsonl`. GPU map: allocated after the load
(the map arrays; this work does not change them). Every row includes the warm-up query and a process base of 0.57 GB
(imports, CUDA context).

| Map | km | Method | Map tuples | Host peak before | Host peak after | GPU load peak before | after | GPU map (per km) |
|---|---|---|---|---|---|---|---|---|
| Freeway own | 57.4 | triples | 27,501,606 | 3.84 GB | 1.35 GB | 3,586 MB | 1,279 MB | 357 MB (6.23) |
| `e100` | 102.2 | quads 16 B | 25,348,421 | 3.57 GB | 1.53 GB | 3,908 MB | 1,394 MB | 467 MB (4.57) |
| `e100` | 102.2 | quads 8 B | 25,348,421 | 5.70 GB | 1.70 GB | 3,908 MB | 1,394 MB | 285 MB (2.79) |
| `e100` | 102.2 | triples | 48,628,632 | 4.92 GB | 1.47 GB | 6,337 MB | 2,262 MB | 629 MB (6.16) |
| `e250` | 249.2 | quads 16 B | 55,429,653 | 6.66 GB | 1.93 GB | 8,532 MB | 3,035 MB | 1,013 MB (4.06) |
| `e250` | 249.2 | quads 8 B | 55,429,653 | killed at 10.9 GB (exit 137) | 1.94 GB | - | 3,035 MB | 618 MB (2.48) |
| `e500` | 500.7 | quads 16 B | 103,610,413 | killed at 10.9 GB (`cross-scale-e500`) | 2.56 GB | - | 5,661 MB | 1,889 MB (3.77) |
| `e500` | 500.7 | quads 8 B | 103,610,413 | not run (above `e250`) | 2.57 GB | - | 5,661 MB | 1,135 MB (2.27) |

Per km of map above the process base: host before 24-29 MB per km (16-byte quads), 50 MB per km (8-byte quads, the
packing on the host), after 4.0 MB per km at 500.7 km (the landmark map and its views, the chance table). GPU load peak
before 162 bytes per quad and 137 per triple (the float32 grid with its int64 cell indices, two float64 descriptor
copies), after 57-58 bytes per quad and 49 per triple (cell keys, their order and the sort's scratch, then the tuples
before and after the gather). At 14 GB of GPU this is about 260 M quads (1,250 km) or 300 M triples (640 km) per
process at today's density.

Union build of `e500` (quads; `scripts/limits/union_check.py`, `tables/union_check.jsonl`): 1.31 GB of RAM in 19-22 s
(before: 8.3 GB, [cross_dataset.md](cross_dataset.md) section 2.2); the rebuilt file equals the stored union in every
array (`x`, views, `tuples`, `hashes`, `cfg`, `version`) and in the metadata except the source paths (the stored union
was built in another worktree).

### 5.3 The 500.7 km distractor map with the method

The fixed sample of 2,060 queries of [cross_dataset.md](cross_dataset.md) section 5 (Glen Shields validation 523,
every 20th freeway query 833, Christ Church 252, every 4th Venman 275 and D2 177 query) against the 500.7 km
distractor map `e500` (4,653,980 objects, 103,610,413 quads; union cache of the cross agent). Run `limits-e500`: the
8-byte and the 16-byte quads, count option off and on, one after the other in one process; run `limits-e500-far`:
the 8-byte quads with the reference count and its centre 250-310 km from the real parts (`v3_quat_nb_q8_far`,
`count_center` (-250, 5, 0) km). In `e500` the real parts lie 43-80 km from the map centre (the shelf packing puts 500 km
of road in a box of 175 x 101 km; float32 spacing 4-8 mm there), so the run with its own centre shows the effect at
that distance and the far run the effect at 250 km. Under load, `--gpu-gb 14`, shared lock
(`scripts/limits/report_e500.py`, `scripts/limits/compare_packs.py`; `tables/e500_limits-e500_limits-e500-far.csv`):

| Map | Method | Found (GS val / freeway / CC / Venman / D2) | Near | Wrong place in a real part | Answers in a distractor copy | Candidates median / max | Queries at the 4 M cap | Engine ms median / p95 | Working MB median / max | GPU map MB (per km) | Host RAM peak of the run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `all5bu` (65.3 km, stored `cross-joint-all5bu`) | `v3_quat_nb_q` | 1,264 (363 / 589 / 22 / 127 / 163) | 5 | 2 | - | 188,300 / 2.8 M | 0 | 10.0 / 54.6 | 31 / 162 | 320 (4.91) | |
| `e250` (249.2 km, stored `cross-scale-e250`) | `v3_quat_nb_q` | 1,041 (276 / 535 / 24 / 125 / 81) | 2 | 2 | 0 | 471,519 / 6.4 M | 123 | 20.9 / 78.8 | 31 / 230 | 1,013 (4.06) | 7.0 GB |
| `e500` (500.7 km) | `v3_quat_nb_q8` | 1,017 (252 / 516 / 24 / 125 / 100) | 2 | 2 | **0** | 732,454 / 7.5 M | 196 | 36.1 / 121.6 | 42 / 230 | 1,135 (2.27) | 2.9 GB (4 methods) |
| | `v3_quat_nb_q8`, `count_local` | 1,018 (252 / 517 / 24 / 125 / 100) | 2 | 2 | **0** | the same | 196 | 32.7 / 128.6 | 42 / 230 | 1,062 (2.12) | |
| | `v3_quat_nb_q` | 1,017, as `v3_quat_nb_q8` | 2 | 2 | **0** | the same | 196 | 24.7 / 80.1 | 42 / 230 | 1,889 (3.77) | |
| | `v3_quat_nb_q`, `count_local` | 1,018, as `v3_quat_nb_q8` with the option | 2 | 2 | **0** | the same | 196 | 27.9 / 96.0 | 42 / 230 | 1,816 (3.63) | |
| | `v3_quat_nb_q8`, centre 250-310 km away | 1,018 (254 / 516 / 24 / 125 / 99) | 2 | 1 | **0** | the same | 196 | 32.0 / 110.0 | 42 / 230 | 1,135 (2.27) | 2.8 GB |

GPU load peak 5,661 MB for every method on `e500`; load 6.5-13.8 s. The 16-byte quads give the answers of the 8-byte
quads (2,060 of 2,060, 0 counts changed, 2.5e-11 m). Query by query against the place-independent count (`count_local`):

| Count | Distance of the real parts from the count's centre | Same status | Top count changed | Any group count changed | Largest pose difference |
|---|---|---|---|---|---|
| reference, centre of `e500` | 43-80 km | 2,059 of 2,060 | 115 (5.6%) | 259 | 5.2 cm |
| reference, centre 250-310 km away | 250-310 km | 2,053 of 2,060 | 392 (19.0%) | 803 | 6.2 cm |

The 7 status changes of the far centre: 2 Glen Shields, 3 freeway, 1 D2 query, and the Christ Church hall query
`c3ac15360f90e316` that the other runs answer in Venman (the one wrong place of [cross_dataset.md](cross_dataset.md)
section 3.1), refused here. Found is 1,018 in both runs (Glen Shields 254 against 252, freeway 516 against 517, D2 99
against 100): the changes go in both directions and show the size of the effect in real answers.

At 500.7 km no query is answered in a distractor copy; found falls from 1,264 (65.3 km) to 1,041 (249.2 km) and 1,017
(500.7 km); 196 queries reach the candidate cap (all Venman; 123 at 249.2 km), the median of the candidates grows to 732,000.
These are properties of the method (ratio rule, 8 vote groups, candidate cap), not of the number formats; this work
does not change them.

## 6. What does not work

- **Quads' poses differ from run to run in the last bits** (6.4e-14 m on Glen Shields validation): the shared-memory
  atomics of `q2_group_solve`. So "pose difference 0" is shown only for the triples and the CPU engine; for the GPU
  quads the difference equals that of two runs of the same code.
- **The reference count depends on the place in the map**: 17-18% of the Glen Shields validation top counts change when
  the map lies 250 km from the centre, 41-44% at 1,000 km, and 1 to 2 statuses of 523 change (section 4.2). Off by
  default, as required; the option removes it.
- **GPU load peak grows with the map**: 49-58 bytes per map tuple during the load (5.7 GB at 103.6 M quads). Above
  about 260 M quads or 300 M triples a load exceeds 14 GB; the sort of all cell keys would then have to run in pieces.
- **Triples' working memory per query** grows with the map objects (`hash_best`, 64 bytes per map object, section 1).
- The Hilbert object order puts more quads in the side table than the order of first sightings on the road maps
  (section 3).

## 7. Not done

- The 8-byte quad layout for more than 33.5 M objects (section 3): proposal only.
- The triples on the 500.7 km map: the union cache of the triples needs the triple caches of the 19 distractor parts,
  built by the engine (`build_engine`, the engine's own build on the processor; not run, its memory not measured here).
  Their load would peak at about 11 GB on the GPU (49 bytes per triple measured at 102 km; about 238 M triples,
  estimated from the density of `e100`).
- An idle-machine timing: every time here is under load; commands in section 8 (exclusive lock).
- No change of the method, of any value, of the 2D engine (`core/`, except the optional `center` of
  `core/lookup.object_grid` and `SparseObjectGrid`, three lines).

## 8. Commands

Environment: `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas`;
the scripts take the GPU lock of the main checkout (`GPU_LOCK`) and `mem_run.sh 10`.

    env -u PYTHONPATH uv run python scripts/limits/make_config.py                         # configs/limits/*.toml
    # item 1 and the identity of the final code (Glen Shields validation)
    scripts/limits/runs.sh gs-validation:limits-k2-gs-val:boreas/kernels_gs.toml:ours_gpu_tri_comb \
        gs-validation:limits-v2-gs-val:boreas/vote3d_gs.toml:v3_quat_nb_q \
        gs-validation:limits-v2b-gs-val:boreas/vote3d_gs.toml:v3_quat_nb_q \
        gs-validation:limits-c2-gs-val:boreas/cpu3d_gs.toml:v3_quat_nb_q8,ours_cpu_v3
    scripts/limits/report_refs.sh identity
    # item 2
    env -u PYTHONPATH uv run python scripts/limits/quad_offsets.py --maps own:gs own:fw joint:all5bu joint:e500
    env -u PYTHONPATH uv run python scripts/limits/quad_offsets.py --maps own:gs own:fw joint:all5bu joint:e500 --order hilbert:4
    # item 3: the option against the stored runs
    scripts/limits/runs.sh gs-validation:limits-cl-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb_cl,v3_quat_nb_q8_cl,v3_quat_nb_q_cl,ours_cpu_v3_cl \
        gs-test:limits-cl-gs-test:limits/limits_gs.toml:ours_gpu_tri_comb_cl,v3_quat_nb_q8_cl,ours_cpu_v3_cl \
        fw:limits-cl-fw:limits/limits_fw.toml:ours_gpu_tri_comb_cl,v3_quat_nb_q8_cl
    scripts/limits/report_refs.sh count_local
    # item 3: moved maps, shift test, float64 count, cost
    scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/shift_maps.py
    for s in s0 s250 s1000; do scripts/limits/cross_run.sh joint:limits-$s limits-shift-$s "gs-val" \
        "ours_gpu_tri_comb_cl v3_quat_nb_q8_cl ours_cpu_v3_cl ours_gpu_tri_comb_pin v3_quat_nb_q8_pin ours_cpu_v3_pin"; done
    scripts/limits/report_shift.sh; scripts/limits/report_refs.sh shift0
    scripts/limits/count_checks.sh
    scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 8 env -u PYTHONPATH uv run python scripts/limits/count_bench.py --map own:gs
    # item 4: load and union memory, the 500.7 km map
    mkdir -p <old> && git archive 365e026 src | tar -x -C <old>           # the code before this work
    OLD_SRC=<old> scripts/limits/load_mem.sh before configs/cross/cross.toml v3_quat_nb_q joint:e100 joint:e250
    OLD_SRC=<old> scripts/limits/load_mem.sh before configs/limits/cross_limits.toml v3_quat_nb_q8 joint:e100 joint:e250
    OLD_SRC=<old> scripts/limits/load_mem.sh before configs/cross/cross.toml ours_gpu_tri_comb joint:e100 own:fw
    scripts/limits/load_mem.sh after configs/cross/cross.toml v3_quat_nb_q joint:e100 joint:e250 joint:e500
    scripts/limits/load_mem.sh after configs/limits/cross_limits.toml v3_quat_nb_q8 joint:e100 joint:e250 joint:e500
    scripts/limits/load_mem.sh after configs/cross/cross.toml ours_gpu_tri_comb joint:e100 own:fw
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/limits/union_check.py --map e500 --method v3_quat_nb_q8
    scripts/limits/cross_run.sh joint:e500 limits-e500 "gs-val fw@20 cc venman@4 d2@4" \
        "v3_quat_nb_q8 v3_quat_nb_q8_cl v3_quat_nb_q v3_quat_nb_q_cl" 14
    scripts/limits/cross_run.sh joint:e500 limits-e500-far "gs-val fw@20 cc venman@4 d2@4" "v3_quat_nb_q8_far" 14
    env -u PYTHONPATH uv run python scripts/limits/report_e500.py limits-e500 limits-e500-far
    env -u PYTHONPATH uv run python scripts/limits/compare_packs.py limits-e500:v3_quat_nb_q8_cl limits-e500-far:v3_quat_nb_q8_far
    env -u PYTHONPATH uv run python scripts/limits/compare_packs.py limits-e500:v3_quat_nb_q8_cl limits-e500:v3_quat_nb_q8
    env -u PYTHONPATH uv run python scripts/limits/stage_times.py limits-c2-gs-val:v3_quat_nb_q8 limits-cl-gs-val:v3_quat_nb_q8_cl

## 9. Decisions for the user

1. **`count_local` as the default?** It makes the count independent of the place in the map at +28% of the count
   kernel's time (+3 us per query on the GPU, +33 us on the CPU) and 12 bytes less per map object. On today's maps it
   changes the top count of 1 Glen Shields validation query, 1 test query per method and 0.6-0.8% of the freeway
   queries; one freeway triple query goes from found to refused (ratio rule border). Without it,
   the counts of a place 250 km from the map centre change in about 17% of the queries.
2. **8-byte quads above 33.5 M objects**: form (b) of section 3 (chosen per map) recommended; (a) is a change of
   constants but costs +0.1 to +0.8 MB per km on today's maps.
3. **Next memory limits**: the GPU load peak (49-58 bytes per map tuple, 14 GB at about 260 M quads) and the triples'
   dense per-query arrays (64 bytes per map object).

## 10. Second part (2026-11-21): the count default, new reference runs, the quad form per map, the GPU load peak

User decisions of 2026-11-21: `count_local` is the default; new reference runs; the 8-byte quads may fall back to the
16-byte form on big maps; explain and remove the GPU peak during the map load. Run ids `ref2-*` (reference runs and
their checks) and `limits-old-gs-val`. Long runs ran from a copy of the sources of one commit (`SRC`/`SNAP` of the run
scripts), so that later edits did not reach them: the reference runs `ref2-gpu-*`, `ref2-cpu-*` from b058981 (count
default, the load of 2026-11-20), the checks `ref2-id-*`, `ref2-e500`, `ref2-cross-all5bu` from 398c37d (with the layout
files and the triples' hash table). Every time is under load (the aerial agent and the lead's download ran at the
same time; load average 6-10 on 16 threads).

### 10.1 `count_local` on by default

`methods/ours_gpu.py` (the GPU methods and, through it, `ours_cpu`): `count_local` is true unless the config sets
`count_local = false` (the float32 count of the runs before 2026-11-21) or the test value `count_center` (which implies
false). The value is now always written to the method's parameters, so every manifest names the count it used. The
library classes (`Backend`, `TripleBackend`, `CpuMap`) keep their default off, so code that builds them directly does
not change: `aerial/tri_gpu.py` (the aerial agent's glue) builds `TripleBackend` itself and keeps the float32 count; it
follows the new default only if it passes `count_local=True` (its file, not changed here). Configs:
`configs/limits/*.toml` have `<name>_old` variants (`count_local = false`); `configs/cross/cross.toml` now also holds
`v3_quat_nb_q8` (source `configs/boreas/cpu3d_gs.toml`).

Tests: `tests/test_limits.py::test_method_count_default` (default, false, implied false, the error for both set); the
kernels' old count is still checked against the torch reference by the existing tests (`test_vote*`, `test_gpu_*`).
The old count with this code against the stored runs (run `limits-old-gs-val`, `ref2-cpu-gs-val:ours_cpu_v3_old`;
`scripts/limits/report_ref2.sh old`):

| Method (`count_local = false`) | Stored run | Same status | Group counts changed | Largest pose difference |
|---|---|---|---|---|
| `ours_gpu_tri_comb` | `scale-k-gs-validation-tri_comb-nr` | 523 of 523 | 0 | 0 |
| `v3_quat_nb_q8` | `scale-c3-g8-gs-val` | 523 of 523 | 0 | 1.0e-13 m |
| `v3_quat_nb_q` | `scale-v-gs-val-D2` | 523 of 523 | 0 | 6.4e-14 m |
| `ours_cpu_v3` | `scale-c3-cpu-gs-val` | 523 of 523 | 0 | 0 |

### 10.2 New reference runs (the defaults of 2026-11-21)

One run each, every value frozen (the source configs copied unchanged into `configs/limits/limits_gs.toml`,
`limits_fw.toml`), no refine, no value chosen. Found = within 2 m and 5 deg; wrong place = an answer beyond 15 m;
counted among the queries in the map, the answers to the not-in-map queries (set E on Glen Shields; FE and FN on the
freeway, whose places the freeway map does not hold) apart (`scripts/limits/ref2_table.py`, the counting of
`scripts/study/cpu3d_report.py`):

| Set | Method | Run | Queries (in map / not in map) | Found | Near | Wrong place | Not in map answered |
|---|---|---|---|---|---|---|---|
| Glen Shields validation | `ours_gpu_tri_comb` | `ref2-gpu-gs-val` | 414 / 109 | 391 | 0 | 0 | 0 (0 found) |
| Glen Shields validation | `v3_quat_nb_q8` | `ref2-gpu-gs-val` | 414 / 109 | 378 | 0 | 0 | 0 (0 found) |
| Glen Shields validation | `v3_quat_nb_q` | `ref2-gpu-gs-val` | 414 / 109 | 378 | 0 | 0 | 0 (0 found) |
| Glen Shields validation | `ours_cpu_v3_8` | `ref2-cpu-gs-val` | 414 / 109 | 378 | 0 | 0 | 0 (0 found) |
| Glen Shields validation | `ours_cpu_v3` | `ref2-cpu-gs-val` | 414 / 109 | 378 | 0 | 0 | 0 (0 found) |
| Glen Shields test | `ours_gpu_tri_comb` | `ref2-gpu-gs-test` | 3,827 / 615 | 3,817 | 0 | 0 | 0 (0 found) |
| Glen Shields test | `v3_quat_nb_q8` | `ref2-gpu-gs-test` | 3,827 / 615 | 3,739 | 0 | 0 | 0 (0 found) |
| Glen Shields test | `v3_quat_nb_q` | `ref2-gpu-gs-test` | 3,827 / 615 | 3,739 | 0 | 0 | 0 (0 found) |
| Glen Shields test | `ours_cpu_v3_8` | `ref2-cpu-gs-test` | 3,827 / 615 | 3,739 | 0 | 0 | 0 (0 found) |
| Glen Shields test | `ours_cpu_v3` | `ref2-cpu-gs-test` | 3,827 / 615 | 3,739 | 0 | 0 | 0 (0 found) |
| Freeway | `ours_gpu_tri_comb` | `ref2-gpu-fw` | 11,222 / 5,425 | 8,305 | 2 | 0 | 49 (49 found) |
| Freeway | `v3_quat_nb_q8` | `ref2-gpu-fw` | 11,222 / 5,425 | 7,665 | 9 | 0 | 33 (31 found) |
| Freeway | `v3_quat_nb_q` | `ref2-gpu-fw` | 11,222 / 5,425 | 7,665 | 9 | 0 | 33 (31 found) |
| Freeway | `ours_cpu_v3_8` | `ref2-cpu-fw` | 11,222 / 5,425 | 7,665 | 9 | 0 | 33 (31 found) |
| Freeway | `ours_cpu_v3` | `ref2-cpu-fw` | 11,222 / 5,425 | 7,665 | 9 | 0 | 33 (31 found) |

On the freeway the not-in-map queries (FE, FN) that are answered are FN frames (Glen Shields frames) on the roads the
freeway map also covers; almost all are answered at their true place (31 of 33, 49 of 49), as in the stored runs. Every
count equals the one of the runs of 2026-11-20 with the option on (next table); against the stored runs with the
float32 count the differences are those of section 4.4 (one freeway triple query found -> refused).

Against the runs of 2026-11-20 with the option on (`limits-cl-*`, the same count, the load of before), query by query:

| Set | Method | Compared with | Same status | Group counts changed | Largest pose difference |
|---|---|---|---|---|---|
| Glen Shields validation | `ours_gpu_tri_comb` | `limits-cl-gs-val:ours_gpu_tri_comb_cl` | 523 of 523 | 0 | 0 |
| | `v3_quat_nb_q8`, `v3_quat_nb_q` | `limits-cl-gs-val:v3_quat_nb_q8_cl`, `_q_cl` | 523 of 523 | 0 | 6.4e-14 m |
| | `ours_cpu_v3`, `ours_cpu_v3_8` | `limits-cl-gs-val:ours_cpu_v3_cl` | 523 of 523 | 0 | 0 |
| Glen Shields test | `ours_gpu_tri_comb` | `limits-cl-gs-test:ours_gpu_tri_comb_cl` | 4,442 of 4,442 | 0 | 0 |
| | `v3_quat_nb_q8`, `v3_quat_nb_q` | `limits-cl-gs-test:v3_quat_nb_q8_cl` | 4,442 of 4,442 | 0 | 9.1e-13 m |
| | `ours_cpu_v3`, `ours_cpu_v3_8` | `limits-cl-gs-test:ours_cpu_v3_cl` | 4,442 of 4,442 | 0 | 0 |
| Freeway | `ours_gpu_tri_comb` | `limits-cl-fw:ours_gpu_tri_comb_cl` | 16,647 of 16,647 | 0 | 0 |
| | `v3_quat_nb_q8`, `v3_quat_nb_q` | `limits-cl-fw:v3_quat_nb_q8_cl` | 16,647 of 16,647 | 0 | 2.2e-11 m, 1.5e-11 m |
| | `ours_cpu_v3`, `ours_cpu_v3_8` | `limits-cl-fw:v3_quat_nb_q8_cl` (GPU) | 16,647 of 16,647 | 0 | 2.2e-11 m (CPU against GPU; 0 between the two CPU forms) |

The pose differs by 0 for the triples and the CPU engine and in the last bits for the GPU quads (the order of the
shared-memory atomics, section 2). `ours_cpu_v3_8` (8-byte quads on the CPU) gives the answers of `ours_cpu_v3` in every
query (pose difference 0).

### 10.3 The new cross-dataset reference: the joint map `all5bu`

The joint map `all5bu` of [cross_dataset.md](cross_dataset.md) (65.3 km: Boreas Glen Shields and freeway as one part,
Christ Church, Venman, D2; union caches), every query pack, with `v3_quat_nb_q8` and `ours_gpu_tri_comb` at the
defaults (run `ref2-cross-all5bu`, `scripts/cross/cross.py` with `configs/cross/cross.toml`), against the stored
`cross-joint-all5bu` (`v3_quat_nb_q` with 16-byte quads and the float32 count; `ours_gpu_tri_comb` with the float32
count), query by query (`scripts/limits/report_ref2.sh all5bu`):

| Pack | Method: stored -> new | Queries | Found | Near | Wrong place (in another dataset) | Same status | Top count changed | Largest pose difference (answered by both) | Working MB median | Engine ms median |
|---|---|---|---|---|---|---|---|---|---|---|
| gs-val | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 523 | 363 -> 363 | 0 -> 0 | 0 (0) -> 0 (0) | 523 | 15 | 1.1e-02 m | 31 -> 31 | 8.4 -> 14.9 |
| gs-val | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 523 | 362 -> 362 | 0 -> 0 | 0 (0) -> 0 (0) | 523 | 10 | 1.3e-02 m | 96 -> 32 | 26.2 -> 17.1 |
| gs-test | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 4,442 | 3,625 -> 3,625 | 0 -> 0 | 0 (0) -> 0 (0) | 4,442 | 87 | 1.6e-01 m | 31 -> 31 | 6.0 -> 10.0 |
| gs-test | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 4,442 | 3,769 -> 3,769 | 0 -> 0 | 0 (0) -> 0 (0) | 4,442 | 91 | 7.8e-02 m | 94 -> 18 | 23.0 -> 13.6 |
| fw | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 16,647 | 11,649 -> 11,649 | 10 -> 10 | 0 (0) -> 0 (0) | 16,647 | 209 | 1.3e-01 m | 31 -> 31 | 6.9 -> 10.2 |
| fw | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 16,647 | 12,641 -> 12,642 | 1 -> 1 | 0 (0) -> 0 (0) | 16,646 | 215 | 5.7e-02 m | 96 -> 29 | 27.7 -> 11.5 |
| cc | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 252 | 22 -> 22 | 0 -> 0 | 1 (1) -> 1 (1) | 252 | 5 | 1.4e-02 m | 31 -> 31 | 14.3 -> 12.9 |
| cc | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 252 | 0 -> 0 | 0 -> 0 | 0 (0) -> 0 (0) | 252 | 3 | 0.0e+00 m | 106 -> 89 | 40.6 -> 22.6 |
| venman | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 1,100 | 502 -> 502 | 3 -> 3 | 1 (0) -> 1 (0) | 1,100 | 35 | 1.9e-02 m | 95 -> 95 | 50.0 -> 52.1 |
| venman | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 1,100 | 421 -> 421 | 0 -> 0 | 0 (0) -> 0 (0) | 1,100 | 51 | 1.5e-02 m | 106 -> 92 | 54.8 -> 30.5 |
| d2 | `v3_quat_nb_q` -> `v3_quat_nb_q8` | 706 | 639 -> 639 | 14 -> 14 | 0 (0) -> 0 (0) | 706 | 73 | 9.1e-02 m | 31 -> 31 | 14.1 -> 15.6 |
| d2 | `ours_gpu_tri_comb` -> `ours_gpu_tri_comb` | 706 | 649 -> 649 | 3 -> 3 | 0 (0) -> 0 (0) | 706 | 70 | 3.4e-02 m | 95 -> 28 | 34.7 -> 13.2 |

- **Status**: the same in 23,670 of 23,670 queries for the quads and in 23,669 of 23,670 for the triples (one freeway
  query found with the new count, refused before: 12,641 -> 12,642 found). Apart from it, found, near, wrong place
  and the answers in another dataset are those of the stored run in every pack: the Christ Church hall query answered
  in Venman stays (1), the Venman query 47 m off inside Venman stays (1).
- **Counts**: the top count changes in 1.2-10.3% of the queries per pack (most in D2 and Venman, 70-73 of 706 and 35-51
  of 1,100; the parts lie 16-39 km from the centre of `all5bu`, float32 spacing 2-4 mm), by the place-independent count.
  The 8-byte and the 16-byte quads give the same answers (sections 2, 10.2), so the change of the quad form does not
  enter.
- **Working memory** of the triples per query (median): 94-106 MB -> 18-92 MB (the hash table of section 10.6 in place
  of 47 MB of dense array at 741,642 map objects). Engine times are under load at different hours; not compared.

Run `ref2-cross-all5bu` (`v3_quat_nb_q8`, `ours_gpu_tri_comb`) is the new cross-dataset reference; table
`scripts/limits/all5bu_table.py`.

### 10.4 The quad form chosen per map

`gpu/limits.quad8_fits(n)`: below 2^25 map objects the 8-byte quads of today; above, a method that asks for them
(`idx=16`) keeps the 16-byte form (four int32 per quad) automatically: `InplaceGrid.pack4` returns without packing
(`form = 'plain'`), `CpuMap` drops the object order, the layout file of section 10.5 is written in the plain form. The
16-byte form is the one of `v3_quat_nb_q`, the same kernels and the same answers; no new kernel code. Chosen over the
28-bit anchor with 12-bit offsets because it needs no change of the packed layout (simple) and gives the 16-byte
method's answers by construction (safe).

Cost, as if `e500` were above the limit (its own numbers, run `ref2-e500` with the layout load): map tuples 16 bytes
per quad instead of 8.2 (8-byte form with its side table of 0.82%); GPU map 1,816 MB instead of 1,062 MB (3.63 instead
of 2.12 MB per km, +1.51 MB per km); layout file 1.67 GB instead of 0.88 GB. Time on the `e500` sample under load:
engine median 33.9 ms (16-byte) and 45.1 ms (8-byte), p95 111 and 148 ms; the same 1,018 found, the same answers in
2,060 of 2,060 queries (2.3e-11 m). The 8-byte form is not faster here (it decodes each quad); the difference lies within
the spread of the machine's load.

Tests (`tests/test_limits.py`): a quad scene behind 2^25 + 11 padding objects; the CPU engine and the kernels with the
8-byte form requested give the groups, votes, counts, matches and poses of the 16-byte map (and the matched map
indices lie above 2^25).

### 10.5 The GPU peak during the map load

**What the peak was (for the user).** The in-place lookup keeps the map tuples sorted by the cell of their descriptor,
so that a probe reads one contiguous range per cell. The load built this order on the GPU every time: it computed an
8-byte cell key for every map tuple, sorted all keys in one sort (the sort holds the keys, the sorted keys, the order
and a scratch buffer: about 32 bytes per tuple at once), then copied the tuples into the sorted order (the unsorted and
the sorted copy at the same time: 32 bytes per quad). Only the sorted tuples (8 or 16 bytes per quad) and a small cell
table stay on the GPU. So the GPU briefly held 4 to 5 times the final map: 49-58 bytes per map tuple against 11-19
resident (5.7 GB at 500.7 km for a map of 1.1 GB).

**The change.** The sorted order does not change between loads of the same map. It is now computed once, the first
time a map is loaded, and written to disk next to the engine cache (the layout file, `gpu/layout_cache.py`): the cell
keys on the GPU one chunk of 4.2 M tuples at a time (the same float32 operations as before), the sort on the host
(numpy's stable sort, the order of the GPU sort: equal on the 7 engine caches of Glen Shields, the freeway, `e100` and
`e500`, quads and triples, `scripts/limits/sort_check.py`; and a unit test), the tuples written in the sorted order (and
packed for the 8-byte quads). Every load reads this file and copies it to the GPU in chunks into the final arrays
(`InplaceGrid.from_layout`). The file holds the engine cache's name, size and modification time (and the object
order's SHA-1 for the 8-byte quads); a changed cache makes the next load build the file again. Without write access
or room next to the cache, the load builds the grid in memory as before (test). It is used by every reference method
(in-place lookup without stored descriptors); `ours_gpu.LAYOUT_FILES = False` builds at every load.

Measured (`scripts/limits/load_mem.sh`; one process per load; GPU allocated memory; host `ru_maxrss` with a process base
of 0.57 GB; count defaults of 2026-11-21; `tables/load_mem.jsonl`). "Before" is the chunked load of 2026-11-20 (the
float32 count then, so its GPU map is 12 bytes per object larger):

| Map | Method | Map tuples | GPU map (per km) | GPU load peak: before / first load (builds the file) / later loads | Load time: before / first / later | Host peak: first / later | Layout file on disk (per km) |
|---|---|---|---|---|---|---|---|
| `e100` (102.2 km) | `v3_quat_nb_q8` | 25,348,421 | 268 MB (2.62) | 1,394 / 365 / 365 MB | 2.9 / 8.6 / 1.2 s | 2.29 / 1.29 GB | 227 MB (2.2 MB) |
| `e250` (249.2 km) | `v3_quat_nb_q8` | 55,429,653 | 579 MB (2.32) | 3,035 / 775 / 775 MB | 6.8 / 27.7 / 2.1 s | 3.17 / 1.69 GB | 487 MB (2.0 MB) |
| `e500` (500.7 km) | `v3_quat_nb_q8` | 103,610,413 | 1,062 MB (2.12) | 5,661 / 1,292 / 1,292 MB | 12.2 / 58.9 / 7.2 s | 4.56 / 2.35 GB | 884 MB (1.8 MB) |
| `e100` | `v3_quat_nb_q` | 25,348,421 | 449 MB (4.39) | 1,394 / 546 / 546 MB | 1.7 / 6.2 / 1.1 s | 1.85 / 1.28 GB | 417 MB (4.1 MB) |
| `e250` | `v3_quat_nb_q` | 55,429,653 | 973 MB (3.91) | 3,035 / 1,169 / 1,169 MB | 3.6 / 18.6 / 2.3 s | 2.71 / 1.67 GB | 901 MB (3.6 MB) |
| `e500` | `v3_quat_nb_q` | 103,610,413 | 1,816 MB (3.63) | 5,661 / 2,045 / 2,045 MB | 8.1 / 31.3 / 4.7 s | 4.07 / 2.31 GB | 1,674 MB (3.3 MB) |
| Freeway own (57.4 km) | `ours_gpu_tri_comb` | 27,501,606 | 347 MB (6.05) | 1,279 / 490 / 490 MB | 2.6 / 7.8 / 0.6 s | 2.10 / 1.11 GB | 333 MB (5.8 MB) |
| `e100` | `ours_gpu_tri_comb` | 48,628,632 | 611 MB (5.98) | 2,262 / 759 / 759 MB | 2.3 / 12.7 / 0.9 s | 2.17 / 1.22 GB | 587 MB (5.7 MB) |

The GPU load peak is now the resident map plus 97-230 MB: the working memory of the warm-up query that `load_map` runs
(the same amount for the 8-byte and the 16-byte quads on one map). Per map tuple: 13-15 bytes (8-byte quads), 21-23
(16-byte quads), 16-19 (triples) against 11, 18 and 13 resident; before 57-58 (quads) and 49 (triples). The first load
takes 5-52 s longer (the keys and the host sort); its host peak lies 4.0 GB above the process base at 103.6 M quads
(38 bytes per tuple: the keys and their order, 16 bytes per tuple, the sort's scratch, the landmark map, and up to 1.7 GB
of pages of the engine cache that the gather reads; those pages are file pages that the system can drop), so 10 GB at
about 260 M tuples (1,250 km of quads) by this measure. Computing the cell table chunk by chunk (no sorted copy of the
keys) did not change the measured peak (4.59 GB, run `layout-build2`). Disk, cell table included: 8.5 bytes per quad in the 8-byte form, 16.2 in the 16-byte form, 12.1
per triple; 1.8-5.8 MB per km next to the engine cache (the engine cache of `e500` holds 6.9 GB).

Identity (the layout load and the triples' hash table of section 10.6, from commit 398c37d, against the reference runs
of section 10.2 with the load of before; `scripts/limits/report_ref2.sh ids`, `e500`):

| Set | Method | Reference (the load of before) | Run (layout load, hash table) | Same status | Group counts changed | Largest pose difference |
|---|---|---|---|---|---|---|
| Glen Shields validation | `ours_gpu_tri_comb` | `ref2-gpu-gs-val` | `ref2-id-gs-val` | 523 of 523 | 0 | 0 |
| | `v3_quat_nb_q8` | `ref2-gpu-gs-val` | `ref2-id-gs-val` | 523 of 523 | 0 | 8.6e-14 m |
| | `v3_quat_nb_q` | `ref2-gpu-gs-val` | `ref2-id-gs-val` | 523 of 523 | 0 | 6.4e-14 m |
| Freeway | `ours_gpu_tri_comb` | `ref2-gpu-fw` | `ref2-id-fw` | 16,647 of 16,647 | 0 | 0 |
| | `v3_quat_nb_q8` | `ref2-gpu-fw` | `ref2-id-fw` | 16,647 of 16,647 | 0 | 2.2e-11 m |
| `e500` sample (2,060) | `v3_quat_nb_q8` | `limits-e500` (`_cl`) | `ref2-e500` | 2,060 of 2,060 | 0 | 2.3e-11 m |
| | `v3_quat_nb_q` | `limits-e500` (`_cl`) | `ref2-e500` | 2,060 of 2,060 | 0 | 2.3e-11 m |

The triples' hash table is part of the triple rows (the dense array before). The final code (0dd46d5: the cell table
built chunk by chunk, the fallback without write access) rebuilt the layout file of `e500` and gives `ref2-e500` again
(run `ref2-e500-head`, `v3_quat_nb_q8`: 2,060 of 2,060, 0 counts changed, 2.2e-11 m).

**When is a GPU full after the change** (resident map plus the working memory of one query, the largest measured: 230
MB for the quads on `e500`, 270 MB for the triples on `e100`; the allocator limit of the process; at the densities of
`e500` for the quads, 207,000 quads and 9,300 objects per km, and of `e100` for the triples, 476,000 triples per km):

| Method | Bytes per km resident | 14 GB full at | 32 GB full at | The format limit before it |
|---|---|---|---|---|
| `v3_quat_nb_q8` (8-byte form up to 2^25 objects, 3,600 km at 9,300 objects per km; 16-byte above) | 2.12 MB (up to 3,600 km), then 3.63 MB | 3,880 km (16-byte form) | 8,960 km | int32 tuple rows: 10,370 km |
| `v3_quat_nb_q` | 3.63 MB | 3,880 km | 8,960 km | int32 tuple rows: 10,370 km |
| `ours_gpu_tri_comb` | 5.98 MB | 2,350 km | 4,500 km: the int32 tuple rows (2.1 G triples) come first | 2^31 triples at 4,510 km |

A 14 GB process holds about 3,900 km of quads or 2,350 km of triples; a 32 GB GPU (no other job) about 9,000 km of quads,
and the triples stop at 4,500 km on the int32 rows. The CUDA context (a few hundred MB) lies outside the allocator
limit.

### 10.6 The triples' per-query table

`kernels_tri.best` / `hash_best` (`triples.cu`): the best support per (group, map object) is now kept in a hash table
(keys group << 40 | map object, values the atomic maximum; `q2_hmax` / `q2_hget` of the quads) instead of a dense
(groups x map objects) int64 array: the working memory of a query no longer grows with the map (was 64 bytes per map
object: 298 MB at 4.65 M objects, 8.6 GB at 134 M). The table has room for every pooled-pair key of the query (twice as
many slots). Same maxima, so the same pooled pairs: tests `test_gpu_triples`, `test_cpu_engine`, `test_limits`
(triples on the GPU against the CPU engine, map objects above 2^23) and the identity runs above.

The triples on `e500` were not run: the union cache of the triples needs the triple caches of the 19 distractor parts
(`build_engine` on the processor, the engine's own build), not built here.

### 10.7 What does not work, not done, commands, decisions (second part)

- **First load of a map**: 5-52 s longer and a host peak of about 38 bytes per tuple above the process base; 10 GB at
  about 260 M tuples (1,250 km of quads). Above that the host sort would need pieces (a merge of sorted runs); not
  done.
- **The layout file must match its engine cache**: a cache rebuilt in place (same name) gets a new size or modification
  time, and the next load builds the file again; a cache copied with its old time and size would not be noticed.
- The layout files of the stored Boreas maps were written next to their engine caches (`data/work/demos/boreas/engine/`,
  `*.layout-*.npz`, 552 MB for Glen Shields and the freeway) and those of the joint maps next to theirs
  (`data/work/demos/cross/demos/boreas/engine/`, 5.7 GB with `e100`, `e250`, `e500`, `all5bu`); they can be deleted,
  the next load builds them again.
- Not done: the triples on `e500`; an idle-machine timing (commands below, exclusive lock).

Commands:

    git archive <commit> src scripts | tar -x -C <snap> && bash <link data configs external docs into <snap>>
    SRC=<snap> scripts/limits/runs.sh gs-validation:ref2-gpu-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8,v3_quat_nb_q \
        gs-validation:limits-old-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb_old,v3_quat_nb_q8_old,v3_quat_nb_q_old \
        gs-test:ref2-gpu-gs-test:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8,v3_quat_nb_q \
        fw:ref2-gpu-fw:limits/limits_fw.toml:ours_gpu_tri_comb,v3_quat_nb_q8,v3_quat_nb_q
    SRC=<snap> scripts/limits/runs.sh gs-validation:ref2-cpu-gs-val:limits/limits_gs.toml:ours_cpu_v3_8,ours_cpu_v3,ours_cpu_v3_old \
        gs-test:ref2-cpu-gs-test:limits/limits_gs.toml:ours_cpu_v3_8,ours_cpu_v3 fw:ref2-cpu-fw:limits/limits_fw.toml:ours_cpu_v3_8,ours_cpu_v3
    SNAP=<snap of 398c37d> scripts/limits/ref2_runs.sh          # ref2-id-gs-val, ref2-e500, ref2-cross-all5bu, ref2-id-fw
    scripts/limits/report_ref2.sh old; scripts/limits/report_ref2.sh ref2; scripts/limits/report_ref2.sh ids
    scripts/limits/report_ref2.sh e500; scripts/limits/report_ref2.sh all5bu
    scripts/limits/load_mem.sh layout-build configs/cross/cross.toml v3_quat_nb_q8 joint:e100 joint:e250 joint:e500   # first load
    scripts/limits/load_mem.sh layout configs/cross/cross.toml v3_quat_nb_q8 joint:e100 joint:e250 joint:e500         # later loads
    LOAD_ARGS=--no-layout scripts/limits/load_mem.sh chunked configs/cross/cross.toml v3_quat_nb_q8 joint:e500      # the load of before
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/limits/sort_check.py own:gs own:fw joint:e100 joint:e500
    # idle machine (the lead): exclusive lock, one job
    scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/cross/cross.py run \
        --map joint:e500 --packs gs-val fw@20 cc venman@4 d2@4 --methods v3_quat_nb_q8 v3_quat_nb_q --run-id ref2-idle-e500 --gpu-gb 14

Decisions for the user (second part):

1. **Layout files**: written next to every engine cache at the first load (1.8-5.8 MB per km of disk). Keep them as
   the default (recommended: the load peak is the resident map, later loads take 1-7 s), or switch them off
   (`ours_gpu.LAYOUT_FILES`) where disk matters more than the GPU.
2. **The quad form above 2^25 objects** is the 16-byte form (+1.5 MB per km against the 8-byte form on `e500`). If
   that memory matters above 3,600 km, the 28-bit anchor with 12-bit offsets (section 3, form (a) for such maps only)
   would cost +0.09 MB per km instead; not built.
