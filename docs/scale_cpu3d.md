# The upright-free quad reference on the CPU, and 16-byte against 8-byte quads (agent "cpu3d", 2026-11-20)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

The quad reference is `v3_quat_nb_q` (`ours_gpu_quad_comb` with the option table `vote3d`: bins of x, y of 3 m and
the unit quaternion on the cube of the 4D space with 18 cells per face axis; neighbour sums over 3^5 = 243 bins for the
1,024 largest bins; rotation binned in the frame of the first query tuple; [scale_vote3d.md](scale_vote3d.md)). This
document gives (part 1) the 8-byte map quads of the GPU method under these bins and (part 2) the same bins in the CPU
engine of [scale_cpu.md](scale_cpu.md). Run ids `scale-c3-*`; outputs `data/work/demos/scale/cpu3d/`. Found = answered
within 2 m and 5 deg of the truth; near = other answers within 15 m; wrong place = answers beyond 15 m; no ICP
(`--no-refine`). Every number is measured unless marked "estimated". Every time in this document was measured while
other agents loaded the machine (load average 20 to 35 on 16 hardware threads, marked "under load"), except the GPU
bench of part 1 (load average 1.3 to 3.4, "light load"; other agents were starting).

## Summary

- **8-byte quads give the same answers under the upright-free bins** (GPU, part 1): the same status as the 16-byte
  runs in all 523 / 4,442 / 16,647 queries of Glen Shields validation / test / the freeway, poses within 1.5e-11 m;
  map 2.79 instead of 4.66 MB per km (freeway), GPU working memory 31.2 MB for both, +0.46 to +0.75 ms per freeway query
  (median 4.61 against 3.86 / 4.15 ms; light load). Limit: 33.5 million map objects (about 3,100 km at today's
  density); the side table grows with the drives over one place (Glen Shields 3.2% of the quads, freeway 0.013%).
  **Recommendation: make the 8-byte quads the map form of the quad reference**, and measure the side-table share on the
  first joint map of several drives.
- **The CPU engine has the upright-free bins** (`ours_cpu_v3*`): the same algorithm, the per-item maths of the bins
  moved unchanged into the shared header `item_math.cuh` (GPU path unchanged: PTX, a kernel check on every rotation
  cell, an identity run).
- **The same answers as the GPU** in every query: Glen Shields validation 523 of 523 (378 found), test 4,442 of 4,442
  (3,739 found), freeway 16,647 of 16,647 (7,665 found, 9 near, 0 wrong place, 33 of 5,425 not-in-map answered);
  largest pose difference 1.5e-11 m. No bin key differs between GPU and CPU in 29.2 million candidates of 723 bench
  queries; the frames and fits differ in the last bits only because the GPU contracts multiply-add (`--fmad=true`);
  compiled with `--fmad=false` the GPU gives the CPU's frames and fits bit by bit (shown; default not changed).
- **Rotation test on the CPU** (all 523 validation queries turned by a random rotation): the same status in 523 of 523,
  poses within 4.0e-14 m. **8-byte quads on the CPU**: bit by bit the 16-byte result (validation, test).
- **Without `vote3d`** the CPU methods reproduce `scale-c-f-gs-val` bit by bit (523 of 523, both kinds).
- **Map RAM** (freeway): 264.5 MB = 4.61 MB per km as the GPU, 593.0 MB (10.34) with stored descriptors, 157.4 MB
  (2.74) with 8-byte quads. Working memory per query: 10.9 MB median, 35.7 MB largest (freeway).
- **Time, under load** (freeway, 8 threads, engine + decision median): plain C++ 69.6 ms, ISPC 38.2 ms, ISPC with stored
  descriptors 16.0 ms; today's bins in the same session 71.1 / 38.6 / 15.9 ms: **the upright-free bins cost the same
  on the CPU.** The neighbour sums and the 1,024 largest bins are not the expensive stage (vote stage 1.8 ms; neighbour
  sums 0.4, top bins 0.3 ms); a faster exact form of the neighbour sums (rotation table, no trig and no sort per query)
  is in. The lookup (without stored descriptors) and the fits (with them) dominate. Numbers on the idle machine: one
  command for the lead (`scripts/cpu/cpu3d_bench_chain.sh idle`).

## Part 1: 16-byte against 8-byte map quads on the GPU (upright-free bins)

Variant `v3_quat_nb_q8` = `v3_quat_nb_q` with `gpu.lookup = "inplace:fmt=none,idx=16"` (the map quads of
[scale_quads.md](scale_quads.md) item 9: one 64-bit word per quad, the anchor in the order of the first map keyframe that
saw an object and three signed 13-bit offsets; side table for the rest). Configs
[cpu3d_gs.toml](../configs/boreas/cpu3d_gs.toml), [cpu3d_fw.toml](../configs/boreas/cpu3d_fw.toml) (written by
[cpu3d_methods.py](../scripts/cpu/cpu3d_methods.py) from the `v3_quat_nb_q` sections of vote3d_gs/fw.toml and checked
against them). Script [cpu3d_gpu8.sh](../scripts/cpu/cpu3d_gpu8.sh).

**Answers** (full runs, shared GPU lock, compared query by query with the stored 16-byte runs; per-query result files in
`data/work/runs/<run id>/results*`):

| Set | 8-byte run | 16-byte run (stored) | Queries | Same status | Answered (both) | Largest pose difference | Found / near / wrong place (both) | Not in map answered |
|---|---|---|---|---|---|---|---|---|
| Glen Shields validation | `scale-c3-g8-gs-val` | `scale-v-gs-val-D2` | 523 | 523 | 378 | 6.4e-14 m | 378 / 0 / 0 of 414 | 0 of 109 |
| Glen Shields test | `scale-c3-g8-gs-test` | `scale-v-gs-test-nbq` | 4,442 | 4,442 | 3,739 | 9.1e-13 m | 3,739 / 0 / 0 of 3,827 | 0 of 615 |
| Freeway (FA, FB, FC, FE, FN) | `scale-c3-g8-fw` | `scale-v-fw-nbq` | 16,647 | 16,647 | 7,707 | 1.5e-11 m | 7,665 / 9 / 0 of 11,222 | 33 of 5,425 (31 found, 2 near) |

Freeway found per set (both forms): FA 5,342, FB 550, FC 1,773; FE 19 and FN 12 answers (the sets FE and FN are not in
the map; the answers there are within 15 m of the truth). The rotation of the bins, the votes, groups and counts do not
depend on the quad form: the kernels decode the same original object indices.

**Map, memory and time** (bench of [kernel_bench.py](../scripts/study/kernel_bench.py): back end alone, query objects in,
groups and decision out; 523 Glen Shields validation and 1,000 freeway bench queries; one process, the 16-byte form
first and last; exclusive GPU lock; light load; rows tag `g8-a` in `data/work/demos/scale/cpu3d/bench_<split>.csv`,
per query `bench_<split>_queries.csv`):

| | Glen Shields 16 bytes | Glen Shields 8 bytes | Freeway 16 bytes | Freeway 8 bytes |
|---|---|---|---|---|
| Map on the GPU, MB (MB per km; 6.66 and 57.36 km) | 56.2 (8.44) | 44.7 (6.71) | 267.3 (4.66) | 160.2 (2.79) |
| of it: map quads, MB (CPU count of the same arrays) | 26.1 | 14.5 | 219.0 | 111.9 |
| GPU working memory per query, median / largest | 31.2 / 31.2 MB | 31.2 / 31.2 MB | 31.2 / 31.2 MB | 31.2 / 31.2 MB |
| Engine ms median / p95 / largest (first pass; last pass of the 16-byte form) | 2.34 / 2.79 / 3.07 (2.35 / 2.84 / 3.17) | 2.44 / 3.08 / 3.59 | 3.86 / 5.50 / 7.36 (4.15 / 5.94 / 8.05) | 4.61 / 7.41 / 10.34 |
| of it: lookup ms median (freeway) | | | 2.26 | 2.72 |
| Same answers as the first pass | | 523 of 523 | | 1,000 of 1,000 (1.5e-11 m) |

The Glen Shields map holds a dense object grid of the count (25.0 MB), so its MB per km is higher. The 8-byte form costs
0.46 to 0.75 ms per freeway query (median, +11 to +20% against the two 16-byte passes), all of it in the lookup, which
decodes the anchor through the object order (one more random load per tested quad). The GPU working memory (31.2 MB) is
the same: the candidates, fits and bins do not depend on the quad form.

**Limits of the 8-byte form** (measured on the two maps; the 500 km figures are estimated from today's densities):

| Limit | Value | At today's object density |
|---|---|---|
| anchor of a quad (25 bits) | 33,554,432 map objects | freeway 10,917 objects per km: 3,074 km; Glen Shields 10,315 per km: 3,253 km |
| row of a candidate (32 bits of the candidate key; both forms) | 4,294,967,296 map quads | 250,223 quads per km (freeway): 17,164 km |
| offsets (13 bits, +-4,095 in the object order) | quads beyond go to the side table: 8 + 24 bytes instead of 8, a binary search per decode | freeway 1,902 of 14,352,772 quads (0.013%); Glen Shields 54,365 of 1,707,960 (3.18%: the map drive passes the same roads twice) |

A 500 km map needs about 5.5 million objects (estimated), far below the 33.5 million of the anchor. The share of the
side table does not grow with the length of the map but with the number of drives over the same place: the objects are
ordered by the first map keyframe that saw them, and a quad of a later drive joins old and new objects. At a 100% share
the form costs 32 bytes per quad, twice the 16-byte form. Not measured on a multi-drive map. A spatial object order
(for example a space-filling curve of the object positions) does not depend on the drives and could keep the offsets
small; not built, not measured.

**Recommendation:** make the 8-byte quads the map form of the quad reference: the same answers in all 21,612 queries,
2.79 instead of 4.66 MB per km on the freeway (-40%; about 1.4 instead of 2.3 GB for 500 km, estimated), for about
0.5 to 0.75 ms more per freeway query; measure the side-table share on the first joint map of several drives before 500 km.

## Part 2: the upright-free bins on the CPU

### 2.1 What was ported, and where the code is

Methods `ours_cpu_v3*` = the values of `v3_quat_nb_q` with `method = "ours_cpu"` and a `cpu` table (same configs as
part 1): `ours_cpu_v3` (plain C++, 3 threads in the runs), `_ispc`, `_store` (ISPC and stored float32 descriptors),
`_8` (8-byte map quads), `_rot` (rotation test, `rotate_seed = 1`).

- **Shared per-item maths.** The functions of the bins moved unchanged from `vote3d.cu` into a new section of
  [item_math.cuh](../src/ellipse_recog/gpu/cuda/item_math.cuh), which both builds compile: `v3_rf` (R F), `v3_quat`
  (Shepperd), `v3_rotbin` (cube face and cells, tangent warp), `v3_cellquat`, `v3_field`, `v3_key`, `v3_decode`,
  `v3_inrow`; and two new names for code that was inline in a kernel: `v3_nbkey` (the loop body of `v3_nbsum`: the
  key of neighbour e) and `v3_query_frame` (the body of `v3_frame`). [vote3d.cu](../src/ellipse_recog/gpu/cuda/vote3d.cu)
  calls them; `vote3d.py` already prepended the header.
- **Options without torch.** `V3Options`, `parse_options`, the key layout (`layout_array`, the 32 numbers of `lay`),
  `query_rotation` and `cube_cell_volumes` moved unchanged from `gpu/vote3d.py` to the new
  [gpu/vote3d_config.py](../src/ellipse_recog/gpu/vote3d_config.py); `vote3d.py` imports them, `ours_gpu.py` imports
  `parse_options` and `query_rotation` from there, so `ours_cpu` reads the table `vote3d` without torch or CuPy.
- **CPU engine** ([engine.cpp](../src/ellipse_recog/cpu/cpp/engine.cpp), [engine.py](../src/ellipse_recog/cpu/engine.py)):
  new parameters `v3`, `v3_query`, `v3_ntop`, `lay[32]` (CParams) and the stage times `t_vgroup`, `t_vtop`, `t_vnb`
  (COut); new functions `v3_fit_bins`, `v3_tables`, `v3_top`, `v3_row`, `v3_sum_votes`, `v3_nbsum`, `v3_choose` and the
  members branch of `cpu_run`. The 8-byte map quads: `CMap.pk, n2o, exrow, ext, nexc`, `quad_row` (the decode of
  `quad_objs` in tup.cuh), `pack_quads` (numpy twin of `InplaceGrid.pack4`), `CpuMap(objorder=...)`.
  [ours_cpu.py](../src/ellipse_recog/methods/ours_cpu.py) accepts the table `vote3d` and `idx=16`.
- **Scope.** Ported: `bins = "quat"`, `border = "nbsum"`, both frames, z bins, any rotation step, any number of top
  bins; the rotation and pitch tests run in the method (shared with the GPU method). Not ported (the CPU method raises
  `NotImplementedError`): two shifted grids (`shift2`), the lattice (`perm`), the rotation gate, the 6-DoF decision.
  With `vote3d` absent the CPU path is the one of yesterday (section 2.8).

### 2.2 The same operations in the same order

| Stage | GPU (vote3d.py, vote3d.cu) | CPU (engine.cpp) | Why the result is the same |
|---|---|---|---|
| frame of the query | `v3_frame` | `v3_query_frame` (same function) | same expressions; the GPU contracts with `--fmad=true` (section 2.4) |
| fit, key, twin rule | `v3_bins` (q2_fit, v3_key) | `v3_fit_bins` (quad_fit_cand = fit4, v3_key) | same expressions; fit4 contracted on the GPU (section 2.4) |
| votes per bin | `torch.sort`, `key_runs` | hash group-by (`group_by`) | integer counts per key |
| the 1,024 largest bins | `torch.topk` | `v3_top` | the tie rule of CUDA `torch.topk`, measured (below) |
| neighbour sums | `v3_nbsum`: 243 keys by `v3_nbkey`, bitonic sort, unique, binary search in the sorted bins | `v3_row` (same keys; rotation part from a table, see 2.7) and hash tables | same sorted unique rows (checked on every rotation cell), integer sums |
| choice | `torch.sort(stable)`, `v3_nbchoose` | `std::stable_sort`, `v3_choose` | same rule; ties in top-list order |
| members | `v3_members`: first group whose row holds the candidate's key | one sorted table of the chosen rows, the smallest group per key | same group per candidate |
| pooled pairs, pooled fit, count, final fit | `q2_pool_runs`, `q2_group_solve` | `pooled_pairs`, `group_solve` | the path of [scale_cpu.md](scale_cpu.md) section 3 |
| decision | `OursGpu._decide` | the same Python code | |

**Tie order of `torch.topk` for k above 32** (measured with torch 2.15 on this GPU: 7,380 int64 vectors of 1 to
3,000,000 entries with many equal values, k from 33 to 1,024): values descending, equal values in index order (the
selection: every entry above the k-th value, then the first entries equal to it). Every case agreed. For k up to 32
the bitonic rule of scale_cpu.md applies, now with any k (also k below 32; unit test against CUDA). The index of a bin
is the rank of its key, so the CPU orders the top bins by (votes descending, key ascending) without a sorted vote
table.

**Neighbour rows at face borders.** A neighbour cell beyond a face border goes through `tan` and `atan` of each
platform; some of these centres lie exactly on a cell border (the clamp at the face border or a tie of two equal
components decides there). Measured: for every rotation cell of the cube (4 x 18^3 = 23,328 cells, also 4 x 12^3 for
15 deg cells), with and without z, at translation fields 0, the field maximum and in between, the kernel `v3_nbsum` and
the CPU give the same sorted rows ([cpu3d_nbsum_check.py](../scripts/study/cpu3d_nbsum_check.py) for the kernel before
and after the move; unit test `test_neighbour_rows_match_kernel` for GPU against CPU).

### 2.3 Proof that the GPU path did not change

- **PTX** ([cpu_ptx_check.py](../scripts/study/cpu_ptx_check.py), now with the vote3d module, against 185493e): every
  function of backend (both flags), triples (both flags), scale and lookup_inplace is byte-identical. In the vote3d
  module 39 of 41 functions are byte-identical, `v3_frame` has the same instructions in another order, and `v3_nbsum`
  differs by integer moves (one `selp.b64` against two `mov.b64` and one `shl.b64`); its floating-point instructions
  are the same.
- **v3_nbsum on every input it can see** ([cpu3d_nbsum_check.py](../scripts/study/cpu3d_nbsum_check.py)): the kernel
  compiled from the sources of 185493e and from this branch, on all 23,328 (6,912) rotation cells as top bins with
  translation fields 0, maximum and inside, without and with z: 12 of 12 cases give the same rows, lengths and sums.
- **Run** `scale-c3-gpu-gs-val` (`v3_quat_nb_q`, this code) against `scale-v-gs-val-D2`: 523 of 523 queries with the
  same status, 378 found, largest pose difference 6.4e-14 m.
- **Tests**: tests/test_vote3d.py (15) and the full suite pass (section 2.9).

### 2.4 Identity with the GPU runs

Runner, `CUDA_VISIBLE_DEVICES=""`, `--no-refine`, 3 threads; compared query by query with
[cpu3d_report.py](../scripts/study/cpu3d_report.py) (status, pose before the ICP) from the per-query result files
`data/work/runs/<run id>/results*`.

| Set | CPU run : method | GPU run : method | Queries | Same status | Answered (both) | Found / near / wrong place | Not in map answered | Largest pose difference |
|---|---|---|---|---|---|---|---|---|
| Glen Shields validation | `scale-c3-cpu-gs-val:ours_cpu_v3` | `scale-v-gs-val-D2:v3_quat_nb_q` | 523 | 523 | 378 | 378 / 0 / 0 | 0 of 109 | 6.4e-14 m |
| | `scale-c3-cpu-gs-val:ours_cpu_v3_8` (8-byte) | the same | 523 | 523 | 378 | 378 / 0 / 0 | 0 | 6.4e-14 m (0 against `ours_cpu_v3`) |
| | `scale-c3-cpu-gs-val:ours_cpu_v3_rot` (rotation test) | `scale-v-gs-val-D2:v3_quat_nb_q_rot` | 523 | 523 | 378 | 378 / 0 / 0 | 0 | 8.5e-14 m |
| Glen Shields test | `scale-c3-cpu-gs-test:ours_cpu_v3` | `scale-v-gs-test-nbq:v3_quat_nb_q` | 4,442 | 4,442 | 3,739 | 3,739 / 0 / 0 | 0 of 615 | 9.1e-13 m |
| | `scale-c3-cpu-gs-test:ours_cpu_v3_8` (8-byte) | `scale-c3-g8-gs-test:v3_quat_nb_q8` | 4,442 | 4,442 | 3,739 | 3,739 / 0 / 0 | 0 | 9.4e-13 m (0 against `ours_cpu_v3`) |
| Freeway (FA, FB, FC, FE, FN) | `scale-c3-cpu-fw:ours_cpu_v3_store` (ISPC, stored descriptors) | `scale-v-fw-nbq:v3_quat_nb_q` | 16,647 | 16,647 | 7,707 | 7,665 / 9 / 0 of 11,222 | 33 of 5,425 (31 found, 2 near) | 1.5e-11 m |
| | the same | `scale-c3-g8-fw:v3_quat_nb_q8` (8-byte, part 1) | 16,647 | 16,647 | 7,707 | | | 1.5e-11 m |

Found per set: Glen Shields validation A 67, B 21, B2 21, C 199, D 70; test A 382, B 318, B2 315, C 1,487, D 1,237;
freeway FA 5,342, FB 550, FC 1,773 (the 9 near answers are in FC), FE 19 and FN 12 answers (2 near): the counts of the
GPU runs. The same answers give the same tables as [scale_vote3d.md](scale_vote3d.md) (Glen Shields test, freeway) and
the found 378 of `scale-v-gs-val-D2`.

**Stage check** ([cpu3d_check.py](../scripts/study/cpu3d_check.py); bench queries of kernel_bench.py; per query
`check_v3_<split>.csv`, every differing key would be in `check_v3_<split>_keys.csv`): for the CPU's candidates and twin
masks, the frame of the query, the fit (R, t) and the bin key of every candidate before and after the twin rule from the
kernels (`v3_frame`, `v3_bins`, `q2_fit_rt`) and from the CPU, then the whole query on both.

| Bench queries | Candidates | Frames with other bits (largest entry difference) | Fits with other bits (largest t, R difference) | Keys that differ | Same bins, groups, votes, counts, pairs | Largest group pose difference |
|---|---|---|---|---|---|---|
| Glen Shields validation, 523 | 8,981,093 | 481 of 523 (1.1e-14) | 8,973,403 (99.9%; 1.7e-9 m, 1.2e-10) | 0 | 523 of 523 | 9.9e-11 m |
| freeway, 200 (evenly spaced over the 1,000) | 20,177,738 | 191 of 200 (9.0e-15) | 20,155,806 (99.9%; 5.0e-9 m, 1.7e-10) | 0 | 200 of 200 | 9.2e-11 m |
| Glen Shields validation, 523, vote3d module compiled with `--fmad=false` | 8,981,093 | 0 | 0 | 0 | (not run) | |

**Every difference explained.** No query has another status, and no bin key differs. The poses differ in the last bits
(at most 1.5e-11 m) for two reasons, both fused multiply-add on the GPU: (1) the vote3d module (with the fit code of
backend.cu) is compiled with `--fmad=true` (the flags of the q2 kernels), so the GPU contracts multiplies and adds in
the 4-point fit and in the frame of the query where the CPU (`-ffp-contract=off`) rounds twice; (2) the pooled fits and
the final fit (`q2_group_solve`, kernels.py) are compiled with `--fmad=true` as well ([scale_cpu.md](scale_cpu.md)
section 3). One query shows (1): Glen Shields validation `4dd46f70f9f47d34` (17,023 candidates): with the GPU's
default 17,016 fits differ from the CPU's in the last bits (largest 1.7e-9 m in t, 8.5e-11 in R) and one of the nine
entries of the frame differs (5.6e-17); every bin key, the groups and the answer are the same (pose 5.7e-14 m). The
same kernels compiled with `--fmad=false` give the CPU's frame and all 17,023 fits bit by bit (and all 8,981,093 fits
of the 523 queries). So `--fmad=false` for the vote3d module would make the frames, fits and keys of GPU and CPU the
same bits (the remaining platform difference, `atan` and `tan` of CUDA against glibc, changed no key in these checks
and no neighbour row on any rotation cell). The pooled and final fits would need the group kernels of kernels.py with
`--fmad=false` as well (the open proposal of scale_cpu.md section 3; not shown here). The flag would change the GPU's
poses in the last bits, not (judging by these checks) any status; it needs a new GPU reference run. Not applied
(brief).

How likely a key difference is (estimated): a candidate's key changes only if its t lies within the fit difference of
a 3 m cell border or its quaternion within the difference of a rotation cell border. With the largest differences seen
(5e-9 m, 2e-10) that is about 1e-8 per candidate in the worst case and far less for the median difference; over the
29.2 million candidates of the checks none happened. A key difference moves one vote between neighbouring bins; the
neighbour sums then still count it for every top bin whose neighbourhood holds both cells.

### 2.5 Rotation test on the CPU

`ours_cpu_v3_rot` (each query's objects turned by the rotation of [scale_vote3d.md](scale_vote3d.md), seed 1, uniform
in SO(3); the answer turned back) on all 523 Glen Shields validation queries: 378 / 0 / 0 found / near / wrong place, 0
of 109 not-in-map answered; the same status as without the rotation in 523 of 523 queries (poses within 4.0e-14 m),
and the same status as the GPU's rotation run `v3_quat_nb_q_rot` in 523 of 523 (8.5e-14 m). Unit test
`test_rotation_invariant`: four rotations of the synthetic query give the same groups, votes and counts, poses within
1e-7 m after turning back.

### 2.6 Map layouts and memory

Arrays the CPU query reads (numpy bytes, MB = 2^20 bytes; [cpu3d_tables.py](../scripts/study/cpu3d_tables.py), rows of
the bench). The upright-free bins add no map array; the CPU method builds one table of the rotation neighbours per cell
size (23,328 cells x 27 int32 + counts, 2.5 MB for 10 deg cells; constant, not per km).

| Map | Layout | Objects | Quads | Descriptors | Cells | Count grid | Total MB | MB per km |
|---|---|---|---|---|---|---|---|---|
| Freeway (57.36 km) | as the GPU (16-byte quads, descriptors recomputed) | 14.3 | 219.0 | | 9.1 | 22.1 | 264.5 | 4.61 |
| | stored descriptors (`store=1`) | 14.3 | 219.0 | 328.5 | 9.1 | 22.1 | 593.0 | 10.34 |
| | 8-byte quads | 14.3 | 111.9 | | 9.1 | 22.1 | 157.4 | 2.74 |
| | GPU, 16 / 8 bytes (part 1) | | | | | | 267.3 / 160.2 | 4.66 / 2.79 |
| Glen Shields (6.66 km) | as the GPU | 1.6 | 26.1 | | 3.5 | 25.0 | 56.2 | 8.43 |
| | stored descriptors | 1.6 | 26.1 | 39.1 | 3.5 | 25.0 | 95.3 | 14.30 |
| | 8-byte quads | 1.6 | 14.5 | | 3.5 | 25.0 | 44.6 | 6.70 |

The 8-byte form fits the CPU layout without a change of the engine's structure: the quad words, the object order
(`n2o`, 4 bytes per object) and the side table are three more arrays, and every read of a map quad goes through
`quad_row` (the lookup without stored descriptors, the fits, the members). With stored descriptors and ISPC the lookup
reads the descriptors only; the 8-byte decode then costs only in the fits and members (not benched in this
combination).

Working memory of a query (the engine's own count of its buffers at their largest; the same for every thread count and
code form): freeway 10.9 MB median, 35.7 MB largest (today's bins: 17.0 and 43.5 MB: two grids of keys); Glen Shields
4.8 and 7.2 MB (today's 4.6 and 9.6 MB). Per candidate: the candidate key and twin mask (12 bytes), the fit key and vote
key (16 bytes), then the hash group-by and the vote tables per bin (almost one bin per candidate: 16,657 bins for
16,963 candidates in the median Glen Shields query), plus the rows of the 1,024 top bins (2 MB with 3^5 neighbours,
6 MB with z). All of it grows with the candidates of the query, not with the map. Process: RSS after the map load 613 MB (freeway, as the GPU), 946 MB (stored
descriptors), 540 MB (8-byte quads); the map build (numpy load of the engine cache, the layout) peaks at about 2.8 GB
once (3.4 GB with the packing of the 8-byte form).

### 2.7 Time per query (under load)

[cpu_bench.py](../scripts/study/cpu_bench.py) through [cpu3d_bench_chain.sh](../scripts/cpu/cpu3d_bench_chain.sh) (tag
`load-c`, final engine 990de6f): the bench queries of kernel_bench.py (freeway 1,000, Glen Shields validation 523), map
loaded once per block, 5 warm-up queries, then every query through `run_backend` and `_decide`; threads bound to cores
(1 and 8 threads on separate cores, 16 = both hardware threads of every core). Rows in
`data/work/demos/scale/cpu3d/cpu/bench_<split>.csv` (per query `bench_<split>_queries.csv`). **Under load**: load
average 20 to 31 at the start of the blocks, other processes 1.5 to 14 cores during them. Every row gave the answers of
the GPU bench (`g8-a`) in every query (1,000 of 1,000 freeway, pose within 1.5e-11 m; 523 of 523 Glen Shields, 8.5e-14
m).

Engine and decision, ms median (1 / 8 / 16 threads; p95 / largest at 8 threads):

| Variant | Freeway 1 / 8 / 16 | Freeway p95 / max at 8 | Glen Shields 1 / 8 / 16 | Glen Shields p95 / max at 8 |
|---|---|---|---|---|
| plain C++ (A) | 583.2 / 69.6 / 61.2 | 126.9 / 189.5 | 127.4 / 18.0 / 16.5 | 32.0 / 52.7 |
| ISPC (B) | 337.2 / 38.2 / 60.2 | 72.2 / 122.3 | 72.3 / 10.6 / 11.2 | 17.8 / 27.4 |
| ISPC + stored descriptors | 87.7 / 16.0 / 43.3 | 30.8 / 68.6 | 28.8 / 5.0 / 16.2 | 13.4 / 27.1 |
| 8-byte quads, plain C++ | - / 101.6 / - | 186.8 / 347.7 | - / 23.0 / - | 41.0 / 62.5 |
| 8-byte quads, ISPC | - / 44.6 / - | 86.0 / 124.1 | - / 12.5 / - | 20.7 / 39.6 |
| today's bins (`ours_cpu_quad_comb`), plain C++ | - / 71.1 / - | 136.5 / 224.4 | - / 18.3 / - | 33.0 / 56.1 |
| today's bins, ISPC | - / 38.6 / - | 70.2 / 166.0 | - / 10.7 / - | 19.6 / 31.2 |
| today's bins, ISPC + stored descriptors | - / 15.9 / - | 29.9 / 67.0 | - / 4.5 / - | 7.9 / 27.0 |
| GPU `v3_quat_nb_q` (part 1, light load) | 3.86-4.15 | 5.50-5.94 / 7.36-8.05 | 2.34-2.35 | 2.79-2.84 / 3.07-3.17 |

Stage medians at 8 threads, ms (pool / lookup / fit / vote = vgroup + vtop + vnb / members / group / decision; vgroup:
votes per bin and the vote tables, vtop: the 1,024 largest bins, vnb: neighbour sums and the choice):

| Variant | Freeway | Glen Shields |
|---|---|---|
| plain C++ (A) | 0.40 / 60.16 / 5.69 / 1.81 = 1.04 + 0.32 + 0.38 / 0.28 / 0.10 / 0.37 | 0.41 / 14.79 / 0.86 / 1.00 = 0.37 + 0.29 + 0.33 / 0.17 / 0.06 / 0.27 |
| ISPC (B) | 0.41 / 28.92 / 5.82 / 1.77 = 0.98 + 0.33 + 0.39 / 0.29 / 0.10 / 0.37 | 0.41 / 7.37 / 0.82 / 1.00 = 0.37 + 0.28 + 0.33 / 0.16 / 0.06 / 0.26 |
| ISPC + stored descriptors | 0.40 / 5.78 / 6.54 / 1.75 = 0.98 + 0.32 + 0.38 / 0.28 / 0.10 / 0.35 | 0.40 / 1.70 / 1.02 / 0.93 = 0.35 + 0.26 + 0.31 / 0.16 / 0.06 / 0.23 |
| 8-byte quads, plain C++ | 0.41 / 90.23 / 6.47 / 1.89 / 0.29 / 0.10 / 0.38 | 0.42 / 19.51 / 0.94 / 1.04 / 0.17 / 0.07 / 0.28 |
| 8-byte quads, ISPC | 0.41 / 35.25 / 5.84 / 1.83 / 0.29 / 0.10 / 0.37 | 0.41 / 9.35 / 0.86 / 0.95 / 0.16 / 0.06 / 0.24 |
| today's bins, plain C++ | 0.41 / 60.70 / 5.44 / 2.72 / 0.10 / 0.10 / 0.39 | 0.42 / 14.89 / 0.81 / 1.02 / 0.07 / 0.07 / 0.28 |
| today's bins, ISPC + stored descriptors | 0.40 / 5.87 / 5.93 / 2.53 / 0.10 / 0.10 / 0.37 | 0.39 / 1.63 / 0.86 / 1.03 / 0.06 / 0.05 / 0.19 |

Stage medians at 1 thread (ms; freeway / Glen Shields): plain C++ lookup 519.9 / 113.7, fit 49.4 / 6.7, vote 4.9 / 2.7
(of it neighbour sums 2.5 / 2.0); ISPC + stored descriptors lookup 27.6 / 13.5, fit 50.2 / 8.1, vote 4.6 / 2.6. At 16
threads the rows are disturbed by the load (section "Not done"); the complete tables at 1, 8 and 16 threads are the
output of `cpu3d_tables.py --prefix load-c`.

Reading:

- **The upright-free bins cost what today's bins cost on the CPU** (same session, 8 threads): freeway 69.6 / 38.2 /
  16.0 ms against 71.1 / 38.6 / 15.9 ms (plain C++ / ISPC / stored descriptors), Glen Shields 18.0 / 10.6 / 5.0 against
  18.3 / 10.7 / 4.5 ms. The vote stage is cheaper on the freeway (1.75-1.81 against 2.53-2.72 ms: one grid of keys
  instead of two), the members cost 0.2 ms more (one table search per candidate).
- **The neighbour sums and the top 1,024 are not the expensive stage.** At 8 threads the whole vote stage is 1.8 ms
  of 16 to 70 ms on the freeway (3 to 11%) and 0.9 to 1.0 ms of 5 to 18 ms on Glen Shields (5 to 20%); of it the
  neighbour sums 0.3 to 0.4 ms, the 1,024 largest bins 0.26 to 0.33 ms (one thread for the small Glen Shields queries:
  their group-by has one partition). The lookup dominates without stored descriptors, the fit (4-point fit of every
  candidate, also every twin) with them.
- **A faster exact form of the neighbour sums** (commits 06f056f and 990de6f; same rows, shown above): the rotation
  part of a row comes from a table per cell size (built once with `v3_nbkey` itself), the translation offsets are added
  in ascending order, so a row needs no `tan`, `atan` or sort per query; the vote lookups are prefetched in blocks of
  64. Neighbour sums at 1 thread, Glen Shields (plain C++ block, under load): 5.87 ms (first form, tag `load-a`), 3.87
  ms (interior rows in order, `load-b`), 2.03 ms (table, `load-c`); freeway 3.81 to 2.46 ms (`load-b` to `load-c`).
- **8-byte quads on the CPU**: the same answers; +46% engine time with plain C++ and +17% with ISPC on the freeway (8
  threads; Glen Shields +28% and +18%), because the lookup that recomputes descriptors decodes every tested quad (one more load through the object
  order) and has no prefetch in this form. Map 2.74 instead of 4.61 MB per km.
- **Threads**: from 1 to 8 threads the engine time falls 8.4, 8.8 and 5.5 times on the freeway (plain C++, ISPC,
  stored descriptors; under load). 16 threads under load are slower than 8 in most rows (barriers wait for threads
  that the scheduler took off; vgroup 4.6 to 9.4 ms at 16 threads against 1.0 at 8), so they say nothing about the
  idle machine.
- **Against the GPU**: at 8 threads ISPC with stored descriptors needs 16.0 ms per freeway query (GPU 3.9 to 4.2 ms
  under light load) and 5.0 ms per Glen Shields query (GPU 2.3 ms); not comparable loads.

### 2.8 Without vote3d: yesterday's runs

`ours_cpu_tri_comb` and `ours_cpu_quad_comb` of kernels_gs.toml with this code (run `scale-c3-old-gs-val`, 8 threads
bound to 3 processors) against `scale-c-f-gs-val`: 523 of 523 queries with the same status for both (391 and 375
answered), pose difference 0 (the same bits). `top_list` now takes k (32 for these paths, as before); the old member
loop moved into the `else` branch of `cpu_run` unchanged (it calls the same `member_keys`, which reads a quad through
`quad_row`: the plain rows when the map has no 8-byte form).

### 2.9 Tests

`env -u PYTHONPATH uv run pytest -q` in this worktree with the GPU: 375 passed, 5 skipped (the 362 + 1 of boreas-eval
and the 17 new tests; four of the skips need code that is not in a fresh worktree: external/bevplace2 weights, the native
BTC/STD builds; log `data/work/demos/scale/cpu3d/logs/pytest_full_rs.log`). New: tests/test_cpu_vote3d.py (17 tests; 8
of them need the GPU).

## Not done, caveats

- **Load.** Every CPU time was measured under load (other agents; load average 20 to 31 at the start of the blocks,
  other processes using 1.5 to 14 cores during them). The 16-thread rows are the most disturbed: with every hardware
  thread asked for and other processes running, OpenMP threads wait at the barriers for threads that the scheduler has
  taken off (an earlier block, tag `load-a`: Glen Shields pool stage 0.4 ms at 8 threads, 18.9 ms at 16). Ratios inside
  one block (stage against stage) and between variants of the same session are more reliable than the absolute
  numbers. The lead repeats the bench on the idle machine with one command (How to run). The earlier blocks `load-a`,
  `load-b` (engines before the faster neighbour sums; stopped when the engine changed) stay in the raw files.
- **Identity runs and engine versions.** The Glen Shields runs `scale-c3-cpu-gs-val`, `-gs-test` ran the plain C++
  engine of commit ed08b9c; the freeway run ran ISPC with stored descriptors (`ours_cpu_v3_store`, 3 to 4 times faster
  under load) of commit 06f056f (neighbour rows of interior bins in order); the final engine 990de6f (rotation table)
  ran `scale-c3-cpu-gs-val2` (`ours_cpu_v3` and `ours_cpu_v3_store`: 523 of 523 as `scale-v-gs-val-D2`, 6.4e-14 m, and
  bit by bit as `scale-c3-cpu-gs-val`) and every bench row of section 2.7 (1,000 of 1,000 freeway and 523 of 523 Glen
  Shields bench queries with the GPU's answers, for every variant and thread count). The final engine was not run on
  the full freeway and test sets.
- **Contraction.** The GPU's fits and frames differ from the CPU's in the last bits (section 2.4). No bin key differed
  in the 29.2 million candidates of the stage checks; a key at a bin border can differ in principle (one vote moves to a
  neighbour bin). Compiling the vote3d module with `--fmad=false` removes these differences (shown); the GPU build
  default was not changed.
- **Not ported**: two shifted grids, the lattice, the rotation gate, the 6-DoF decision (raise `NotImplementedError` on
  the CPU). The triples' 8-byte form on the CPU (not asked).
- **8-byte quads**: limits in part 1. The side-table share on a joint map of several drives is not measured.
- [scale_plan.md](scale_plan.md), [demo_status.md](demo_status.md) not edited (the lead does).

## How to run

    # methods (configs/boreas/cpu3d_gs.toml, cpu3d_fw.toml from the v3_quat_nb_q sections of vote3d_*.toml)
    env -u PYTHONPATH uv run python scripts/cpu/cpu3d_methods.py
    # part 1: 8-byte quads on the GPU: full runs (shared lock), bench (exclusive lock, 16-byte form first and last)
    scripts/cpu/cpu3d_gpu8.sh runs
    scripts/cpu/cpu3d_gpu8.sh bench g8-a          # the lead on the idle machine: another tag, e.g. g8-idle
    # part 2: CPU runs (no GPU, 3 threads): validation (+ rotation test, 8-byte), test, freeway; old variants; GPU check
    scripts/cpu/cpu3d_runs.sh cpu
    scripts/cpu/cpu3d_runs.sh old
    scripts/cpu/cpu3d_runs.sh gpu
    scripts/cpu/cpu3d_runs.sh final
    # counts and query-by-query identity from the per-query result files
    env -u PYTHONPATH uv run python scripts/study/cpu3d_report.py scale-c3-cpu-fw:ours_cpu_v3_store \
        --pairs scale-v-fw-nbq:v3_quat_nb_q scale-c3-cpu-fw:ours_cpu_v3_store
    # stage checks against the kernels (keys, frames, fits; the whole query), and with --fmad=false
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_check.py --split outbound
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_check.py --split outbound --fmad-false
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_check.py --split freeway --limit 200
    # the GPU path: PTX against 185493e, v3_nbsum before and after on every rotation cell
    env -u PYTHONPATH uv run python scripts/study/cpu_ptx_check.py --rev 185493e
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python scripts/study/cpu3d_nbsum_check.py --rev 185493e
    # TIMING ON THE IDLE MACHINE (the lead; every block waits until other processes use less than half a core):
    scripts/cpu/cpu3d_bench_chain.sh idle
    env -u PYTHONPATH uv run python scripts/study/cpu3d_tables.py --prefix idle --max-other 0.6
    # the same under load (this document)
    scripts/cpu/cpu3d_bench_chain.sh load-c nowait
    env -u PYTHONPATH uv run python scripts/study/cpu3d_tables.py --prefix load-c

Tests: [tests/test_cpu_vote3d.py](../tests/test_cpu_vote3d.py): the pose of the synthetic scene, the rotation test, 1
and 8 threads, stored descriptors, ISPC and the 8-byte quads bit by bit, no state between queries, the 8-byte decode
(also with most quads in the side table), the top-bin order; with a GPU: every result against `run_vote_v3` (five
option sets, three queries each, also a turned query), `torch.topk` on CUDA, the neighbour rows of every rotation cell
against the kernel.
