# The query path on the processor (agent "cpu", 2026-11-19)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

The combined variants `ours_gpu_tri_comb` and `ours_gpu_quad_comb` ([scale_plan.md](scale_plan.md), sections 10.4
and 10.5) run in CUDA kernels. Some labs do not accept a method that needs a GPU. This document gives the same query
path on the processor: methods `ours_cpu_tri_comb` and `ours_cpu_quad_comb`, step A in plain C++ with OpenMP, step B
with the lookup loop in ISPC. Run ids start with `scale-c-`. Outputs: `data/work/demos/scale/cpu/`.

## Summary

- **The answers are the same.** Final code (commit 638d456), runner, `--no-refine`, against the stored GPU runs, query
  by query: same status in every query of Glen Shields validation (523), Glen Shields test (4,442) and the freeway
  (16,647), for both variants; largest pose difference 3.6e-12 m (triples) and 2.2e-11 m (quads); equal scores
  (section 5). One fault of the CPU engine was found by the first freeway run and is fixed (section 5).
- **Time per query** (engine: query objects in, groups and decision out; 1,000 freeway bench queries, idle machine,
  median; section 6):

  | Freeway, ms median | 1 thread | 8 threads | 16 threads | GPU (stored bench) |
  |---|---|---|---|---|
  | triples, plain C++ (A) | 323.8 | 45.8 | 35.0 | 7.16 |
  | triples, ISPC (B) | 183.8 | 26.8 | 25.9 | |
  | triples, ISPC + stored descriptors | 98.6 | 17.6 | 16.7 | |
  | quads, plain C++ (A) | 403.7 | 55.9 | 37.3 | 3.99 |
  | quads, ISPC (B) | 184.8 | 26.0 | 22.7 | |
  | quads, ISPC + stored descriptors | 56.3 | 10.9 | 9.7 | |

  Glen Shields validation (523 queries; map 6.7 km), 8 threads: triples 6.6 / 4.1 / 2.9 ms (A / B / B with stored
  descriptors), GPU 1.82 ms; quads 14.0 / 6.9 / 2.9 ms, GPU 2.46 ms.
- **At 8 threads the CPU needs 6.4 (triples) and 14 (quads) times the GPU time with plain C++, 3.7 and 6.5 times with
  ISPC, and 2.5 and 2.7 times with ISPC and stored descriptors (17.6 and 10.9 ms), which cost 0.5 and 0.3 GB more RAM.**
  On the small Glen Shields map the best CPU variant needs 1.2 to 1.6 times the GPU time. All measured.
- The lookup is the large stage. Without stored descriptors it waits on the loads of the map objects (3 or 4 objects
  of 24 bytes per tested tuple, at random places), so SIMD gives 2.2 to 2.5 times there; with stored descriptors it
  reads the descriptors in order and SIMD gives 4.6 to 5.9 times (stored, plain C++ against ISPC). Then the candidate
  fits, the votes and the regroup (about 12 ms of the 17.6 ms of the triples) remain, which are plain C++ in both steps.
- An AVX2-only build (typical lab processor) needs 16% (triples) and 35% (quads) more engine time with ISPC, 1 to 3%
  more with stored descriptors (memory bound), and the same time for plain C++.
- RAM of the map: the arrays of the GPU method (freeway 354.3 MB triples, 264.5 MB quads; 6.2 and 4.6 MB per km);
  stored descriptors +524.6 and +328.5 MB. Working memory of a query: triples 40 MB median, 194 MB largest; quads 17
  and 44 MB.

## 1. What runs where

- **Map (numpy, at load).** The CPU method reads the same map files as the GPU method: the map objects and the
  selected map tuples of the engine cache (stop list), the chance table of the decision (cached file). It builds the
  lookup arrays with numpy ([cpu/engine.py](../src/ellipse_recog/cpu/engine.py)): the reference grid of
  `torch_ops.HashGrid` (cells of 2 x radius over the float32 descriptors, torch's float32 cell arithmetic, the stable
  order of the cell keys), the map tuples in its layout order, and the count grid of `core.lookup.object_grid`
  (dense or occupied cells only, as `kernels.ObjectGridT` passes it). Option `cpu.store`: also the float32
  descriptors in layout order (structure of arrays).
- **Query (C++, one shared library).** [cpu/cpp/engine.cpp](../src/ellipse_recog/cpu/cpp/engine.cpp), every stage of
  the compact pipeline of the in-place lookup without stored descriptors (`TripleBackend.run_compact`,
  `Backend.run_vote_compact`): query tuples (knn, pool, rank), descriptors of every ordering, lookup with twin masks,
  candidate fits and bin keys of both grids, votes, `torch.topk`, group choice, members and pooled pairs, pooled fits,
  regroup (triples), count and final fits; and the counts of the local term (`shift_counts`). The decision without a
  line (`core.decision.decide_nfa`) is the same Python code as for the GPU method (`OursGpu._decide`).
- **Build.** [cpu/build.py](../src/ellipse_recog/cpu/build.py): `g++ -O3 -fopenmp -ffp-contract=off -fno-math-errno
  -std=c++17 -march=...`, loaded with ctypes. No new Python dependency. Variants: `arch` = `native` (AVX-512 on this
  machine), `avx2` (x86-64-v3), `avx512` (x86-64-v4); `simd` = `none` (step A) or `ispc` (step B). The library is
  rebuilt when a source or a flag changes; builds go to `src/ellipse_recog/cpu/_build/` (not in git).
- **No GPU.** The query path runs with `CUDA_VISIBLE_DEVICES=""`. The CPU method imports neither torch nor CuPy (the
  bench checks `sys.modules` after every block; unit test `test_no_gpu_stack_imported`). For this, `check_config` of
  the triples moved from `gpu/backend_tri.py` (which builds CUDA tensors at import) to the torch-free
  [gpu/tri_config.py](../src/ellipse_recog/gpu/tri_config.py).

Method options (table `cpu` of the config; [methods/ours_cpu.py](../src/ellipse_recog/methods/ours_cpu.py)):

| Option | Values | Meaning |
|---|---|---|
| `threads` | 8 | OpenMP threads |
| `lookup_mode` | `onepass` (default), `countwrite` | A.5 (a): one pass with an output buffer per chunk of probes, or count then write (the GPU's two passes) |
| `store` | `false` (default), `true` | A.5 (b): float32 descriptors kept in RAM (no recomputation) |
| `simd` | `none` (default), `ispc` | step B: the lookup loop in ISPC |
| `arch` | `native` (default), `avx2`, `avx512` | build target |
| `chunk` | 4 | good probes per work item of the lookup |
| `prefetch` | 8 (plain C++), 16 (ISPC), 0 = off | prefetch of the map objects this many entries ahead in the lookup without stored descriptors (a memory hint) |
| `par_min` | 16,384 | the members and regroup stages run in parallel from this many candidates on |

The other tables (`gpu`, `engine`, `vote`, `spatial`, `map_select`) are copies of the GPU sections
([scripts/study/cpu_methods.py](../scripts/study/cpu_methods.py) writes them into
[freeway_gpu.toml](../configs/boreas/freeway_gpu.toml) and [kernels_gs.toml](../configs/boreas/kernels_gs.toml) and
checks that the values equal those of the GPU section). Also in the configs: `_store` and `_cw` variants.

## 2. One header for the per-item maths

[gpu/cuda/item_math.cuh](../src/ellipse_recog/gpu/cuda/item_math.cuh) holds the functions that both builds compile:
the query descriptors of triples and quads (`tri_query_desc`, `quad_query_desc`), the reference cell of a bucket and
its box test (`bucket_cell`, `find_cell`), the descriptor of a map tuple recomputed from its objects and the radius
test (`tri_desc_m`, `quad_pre`, `quad_hit`, `dsum`), the candidate fits (`tri_fit_pts`; Horn's rotation and `fit4` of
the quads) and the bin keys (`bin_key`, `q2_bin`). The code was moved unchanged out of `lookup_inplace.cu`,
`scale.cu`, `backend.cu` and `triples.cu`; the four Python drivers prepend the header to the module source. On the
host the round-to-nearest intrinsics (`__fadd_rn`, ...) are plain IEEE operations. One function is new and used by
the CPU only: `tri_hit_early`, the expressions of `tri_desc_m` tested as they are computed (exact: a squared term above
r2 makes the float32 sum exceed r2, because the terms are not negative and rounding is monotone).

Proof that the GPU path did not change:

- **PTX** ([scripts/study/cpu_ptx_check.py](../scripts/study/cpu_ptx_check.py)): every module (backend, triples with
  `--fmad=false` and `--fmad=true`, scale, lookup_inplace with all 60 template instances) compiled with NVRTC from
  the sources before the move (commit 96bd1c1) and after. 206 of the 217 function bodies are byte-identical; the
  other 11 (`descriptors` in four modules, `tri_descriptors` in two, `tri_fit_c`, `s2_bins`, `s2_members`, the
  `ip_write` instances of the quads) have the same multiset of instructions: the stores moved behind the arithmetic,
  other register names. With `--fmad=false` an IEEE operation gives the same bits in any order.
- **Tests**: the full suite passes (GPU tests included).
- **Identity run** `scale-c-gpucheck-gs-val` (Glen Shields validation, both GPU variants, `--no-refine`): triples
  combined bit-identical to the stored `scale-k-gs-validation-tri_comb-nr` (523 of 523, pose difference 0); quads
  combined 523 of 523 with the same status as `scale-q-gs-val-comb`, largest pose difference 6.4e-14 m (the GPU quads
  collect the pooled pairs with atomic counters, so their order varies between GPU runs; scale_quads.md item 4).

## 3. Where the CPU can and cannot give the same numbers

- **Contraction.** `lookup_inplace.cu` and `scale.cu` are compiled with `--fmad=false`, and so are the kernels of the
  `EXACT` lists of `kernels.py` and `kernels_tri.py` (query tuples and descriptors). The other kernels of `backend.cu`
  and `triples.cu` are compiled with `--fmad=true`: the quad candidate fits (`q2_bins`, `q2_members`, `fit_pairs`),
  all pooled fits and counts (`group_pool`, `group_solve3`, `q2_group_solve`) and the local-term counts
  (`shift_counts`). There the GPU fuses multiplies and adds where the source does not say so; the CPU (`-ffp-contract
  =off`) rounds twice. Same operation order, not the same bits.
- **Transcendental functions.** The triple fit uses `atan2`, `cos`, `sin` (and the quad bin key `atan2`): CUDA's
  math library on the GPU, glibc on the CPU. They differ in the last bit for some arguments.
- **Reductions.** The pooled fits sum over the pairs in blocks of 256 threads. The CPU repeats this order: pair i goes
  to thread i mod 256, each warp adds its 32 partial sums in the xor tree of `__shfl_xor_sync` (16, 8, 4, 2, 1), the 8
  warp sums are added in order from 0. The triples' pooled pairs and matches are in query order on both sides; the
  quads' are in the order of atomic counters on the GPU (varies between GPU runs) and in query order on the CPU.
- **`torch.topk`** (the 32 largest vote bins of each grid). Its tie order is not the index order. Measured on CUDA
  (torch 2.15, 507 of 507 random tensors of 1 to 10^6 entries; unit test against CUDA): the k-th largest value v*, then
  every entry above v* and the first entries equal to v* in index order, then PyTorch's bitonic sort of 32 slots
  (`bitonicSortKVInPlace` with `GTOp`: equal keys swap in the final merge, empty slots last). The CPU repeats this rule
  (`topk32`, `bitonic32`). The index of a bin is its rank in the sorted bin keys, so the CPU needs no sorted vote
  tensor: it counts the votes in a hash group-by and orders only the bins at or above v* by key.
- **Everything else** is integer work or float32 / float64 arithmetic without contraction in the same order: equal
  bits.

Stage check against the kernels ([scripts/study/cpu_check.py](../scripts/study/cpu_check.py) `gpu`, every Glen Shields
validation bench query, 523; table `check_gpu_outbound.csv`):

| Stage | Triples combined | Quads combined |
|---|---|---|
| query tuples, descriptors (bit by bit), good flags | equal in 523 of 523 queries | equal in 523 of 523 |
| candidates and twin masks (no cap) | equal in 523 of 523 | equal in 523 of 523 |
| candidate fits with other bits (of all fits) | 6,017,137 of 16,662,910 (36%): heading 5,795,937, position 1,304,021 | 8,973,403 of 8,981,093 (99.9%) |
| largest difference | position 4.5e-13 m, heading 8.9e-16 rad | position 1.7e-9 m, rotation 1.2e-10 |
| residual gate, bin keys of both grids | equal for every fit | equal for every fit |

The same on 200 freeway bench queries (evenly spaced over the 1,000; `check_gpu_freeway.csv`): query tuples,
descriptors, good flags, candidates and twin masks equal in 200 of 200 queries for both variants. Triples: 32,783,351
of 92,232,006 fits with other bits (35.5%), largest position difference 7.3e-12 m, heading 8.9e-16 rad. Quads:
20,155,806 of 20,177,738 (99.9%), position 5.0e-9 m, rotation 1.7e-10. The residual gate and both bin keys are equal
for all 112.4 million fits. So the last-bit differences of `atan2` / `sin` / `cos` and of the contraction reach no
decision on these queries.

**Proposal (not applied to the GPU path):** compile the quad fit and the group kernels with `--fmad=false` and give
both builds one own implementation of `atan2`, `sin` and `cos` in `item_math.cuh` (a fixed polynomial with a fixed
argument reduction); then the CPU and the GPU give the same bits in every stage. The GPU answers would change in the
last bits (not in status, judging by the tables above), so it needs the user's decision and a new GPU reference run.

## 4. Step A.1: map tuples tested by the lookup

[scripts/study/cpu_lookup_tests.py](../scripts/study/cpu_lookup_tests.py) recomputes in numpy, for every good probe,
the cells of the reference grid that the in-place lookup visits (the kernel's float32 cell arithmetic and float64 box
test) and sums their entries. The probes come from the GPU method's own back-end. The CPU engine counts the same
number in its lookup (`tested`, equal on every bench query). Bench queries of kernel_bench.py; pairs = all pairs
within the radius (before the cap).

| Split, variant | Queries | Map tuples tested per query: median / p95 / largest | Pairs: median / p95 / largest | Pairs per tested tuple, median | Good probes, median |
|---|---|---|---|---|---|
| freeway, triples combined | 1,000 | 25.7 M / 55.7 M / 79.8 M | 374,890 / 1,174,243 / 2,258,404 | 1.5% | 1,305 |
| freeway, quads combined | 1,000 | 18.1 M / 34.4 M / 50.0 M | 90,080 / 216,177 / 398,692 | 0.51% | 1,532 |
| Glen Shields validation, triples combined | 523 | 2.9 M / 4.7 M / 6.5 M | 30,332 / 52,182 / 71,488 | 1.0% | 1,332 |
| Glen Shields validation, quads combined | 523 | 4.2 M / 7.8 M / 10.4 M | 16,963 / 35,033 / 51,402 | 0.41% | 1,752 |

Measured. The estimate for the median triple query (50 million tested, 471,000 candidates, 99% rejected) is about 2
times too high in tested tuples and 1.3 times in pairs; the rejected share (98.5%) is as estimated.

## 5. Identity with the GPU runs

Runner (`scripts/cpu/cpu_runs.sh`), `CUDA_VISIBLE_DEVICES=""`, `--no-refine`, 8 threads, plain C++ (step A); compared
query by query with [kernel_compare.py](../scripts/study/kernel_compare.py) (status, pose before the ICP, score).

| Set | Variant | CPU run | GPU run | Queries | Same status | Answered (both) | Largest pose difference | Score difference |
|---|---|---|---|---|---|---|---|---|
| Glen Shields validation | triples | `scale-c-f-gs-val` | `scale-k-gs-validation-tri_comb-nr` | 523 | 523 | 391 | 2.9e-14 m | 0 |
| | quads | `scale-c-f-gs-val` | `scale-q-gs-val-comb` | 523 | 523 | 375 | 8.5e-14 m | 0 |
| Glen Shields test | triples | `scale-c-f-gs-test` | `scale-k-gs-test-tri_comb-nr` | 4,442 | 4,442 | 3,817 | 2.3e-13 m | 0 |
| | quads | `scale-c-f-gs-test` | `scale-q-gs-test-comb` | 4,442 | 4,442 | 3,727 | 9.4e-13 m | 0 |
| Freeway (FA, FB, FC, FE, FN) | triples | `scale-c-f-fw` | `scale-k-fw-tri-comb` | 16,647 | 16,647 | 8,357 | 3.6e-12 m | 0 |
| | quads | `scale-c-f-fw` | `scale-q-fw-comb` | 16,647 | 16,647 | 7,585 | 2.2e-11 m | 0 |

The same answers give the same found, near and wrong-place counts as the GPU tables of scale_kernels.md and
scale_quads.md. Bench queries (section 6): every variant and thread count gives the answers of the stored GPU bench,
1,000 of 1,000 freeway and 523 of 523 Glen Shields queries (pose within 9.1e-13 m for the triples, 1.5e-11 m for the
quads).

**A fault found and fixed.** The first freeway run (`scale-c-a-fw`) answered 58 of 16,647 quad queries differently
from the GPU (57 not answered, 1 answered; all with 2,000 to 14,000 candidates). Cause: the members and regroup stages
run on one thread below 16,384 candidates (option `par_min`), but the key lists of the other threads still held the
keys of an earlier, larger query, and these were added. Fix (commit 638d456): every per-thread list is emptied before
the stage; test `test_engine_keeps_no_state` (a query after a larger one on the same engine) fails without the fix.
With the fix the 58 queries give the GPU's status (pose within 7.3e-12 m), and the final runs above are identical.
The earlier runs `scale-c-a-gs-val`, `scale-c-a-gs-test` and the triples of `scale-c-a-fw` ran code without the fault
and are identical too; `scale-c-gpucheck-gs-val` is the GPU identity run of section 2.

## 6. Time per query on the idle machine

[scripts/study/cpu_bench.py](../scripts/study/cpu_bench.py) (the CPU twin of kernel_bench.py): the bench queries of
kernel_bench.py (`bench_freeway_FA-FB-FC-FE-FN_200.npz`, 1,000 freeway queries; `bench_outbound_A-B-B2-C-D-E_1000.npz`,
523 Glen Shields validation queries), map loaded once, 5 warm-up queries per block, then every query through
`run_backend` and `_decide` (the decision without a line with the local term included, as the GPU bench). Threads bound
to cores (`OMP_PLACES=cores`, `OMP_PROC_BIND=close`: 1, 4 and 8 threads on separate cores, 16 = both hardware threads
of every core). AMD Ryzen 7 9800X3D (8 cores, 96 MB L3), DDR5, Ubuntu 24.04, g++ 13.3, ISPC 1.32.0. Tables:
[scripts/study/cpu_tables.py](../scripts/study/cpu_tables.py), raw rows `bench_freeway.csv`, `bench_outbound.csv`
(tags `idle-*`). GPU: the stored idle benches of scale_kernels.md and scale_quads.md (same queries, not re-measured).

**Idle machine.** Before every block the bench waits until other processes use less than 0.5 core (from /proc/stat
minus its own CPU time, over 3 s) and stores the CPU time other processes used during the block (`other_cores`) and the
load average. The load average at the start is 1.0 to 9.9: it contains the bench's own threads of the block before.
Other processes used 0.16 to 0.52 cores in every row of the tables (desktop programs). Three blocks ran beside a busy
wait loop of this agent's own monitor (one core, `other_cores` 1.0 to 1.26): freeway quads plain C++ (all thread
counts), Glen Shields triples ISPC 1 thread, Glen Shields triples plain C++ with stored descriptors 8 threads. They were
repeated with the same tags (`scripts/cpu/cpu_bench_repeat.sh`); the tables use the repeated rows (cpu_tables.py takes
the last row and leaves out rows above 0.6 cores); the raw files keep both.

### Freeway (1,000 bench queries): engine ms median at 1 / 4 / 8 / 16 threads; p95 and largest at 8 threads

| Variant | Kind | 1 | 4 | 8 | 16 | p95 / max at 8 | Lookup ms median at 1 / 8 | Other cores (max) | Same answers as the GPU bench |
|---|---|---|---|---|---|---|---|---|---|
| plain C++ (A) | tri | 323.8 | 85.4 | 45.8 | 35.0 | 107.1 / 159.1 | 260.3 / 35.2 | 0.34 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 9.1e-13 m |
| ISPC, AVX-512 (B) | tri | 183.8 | 49.0 | 26.8 | 25.9 | 65.9 / 104.6 | 119.0 / 16.0 | 0.41 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 9.1e-13 m |
| ISPC, AVX2 build (B) | tri | 218.7 | 58.2 | 31.1 | 27.9 | 76.5 / 119.0 | 153.4 / 20.2 | 0.35 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 9.1e-13 m |
| ISPC + stored descriptors, AVX-512 | tri | 98.6 | 29.0 | 17.6 | 16.7 | 42.1 / 63.6 | 16.0 / 4.9 | 0.36 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 9.1e-13 m |
| ISPC + stored descriptors, AVX2 build | tri | 101.8 | 29.7 | 17.7 | 16.6 | 42.9 / 68.2 | 17.5 / 5.0 | 0.39 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 9.1e-13 m |
| GPU (stored bench `idle-fw-tri`) | tri | | | 7.16 | | 13.18 / 21.07 | | | |
| plain C++ (A) | quad | 403.7 | 104.3 | 55.9 | 37.3 | 101.0 / 145.4 | 373.9 / 49.6 | 0.27 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 1.5e-11 m |
| ISPC, AVX-512 (B) | quad | 184.8 | 48.5 | 26.0 | 22.7 | 46.9 / 69.1 | 151.3 / 20.1 | 0.33 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 1.5e-11 m |
| ISPC, AVX2 build (B) | quad | 254.7 | 66.1 | 35.1 | 25.7 | 64.3 / 92.4 | 221.0 / 28.9 | 0.36 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 1.5e-11 m |
| ISPC + stored descriptors, AVX-512 | quad | 56.3 | 17.1 | 10.9 | 9.7 | 18.0 / 27.4 | 16.8 / 3.7 | 0.42 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 1.5e-11 m |
| ISPC + stored descriptors, AVX2 build | quad | 58.5 | 17.8 | 11.2 | 10.0 | 18.7 / 28.3 | 17.4 / 3.8 | 0.33 | 1000/1000, 1000/1000, 1000/1000, 1000/1000; pose <= 1.5e-11 m |
| GPU (stored bench `idle-q2-fw`) | quad | | | 3.99 | | 5.68 / 7.56 | | | |

### Freeway (1,000 bench queries): stage medians at 8 threads, ms (pool / lookup / fit / vote / members / pooled / regroup / group), working memory, map

| Variant | Kind | Stages | Engine median | Working MB median / max | Map MB | Tested median |
|---|---|---|---|---|---|---|
| plain C++ (A) | tri | 0.19 / 35.24 / 4.88 / 3.13 / 0.16 / 0.01 / 2.24 / 0.07 | 45.8 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| ISPC, AVX-512 (B) | tri | 0.19 / 16.05 / 4.75 / 3.08 / 0.15 / 0.01 / 2.29 / 0.07 | 26.8 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| ISPC, AVX2 build (B) | tri | 0.18 / 20.23 / 4.56 / 3.09 / 0.13 / 0.01 / 2.38 / 0.06 | 31.1 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| ISPC + stored descriptors, AVX-512 | tri | 0.19 / 4.87 / 6.31 / 3.12 / 0.15 / 0.01 / 2.52 / 0.07 | 17.6 | 40.4 / 193.6 | 878.9 | 25,707,148 |
| ISPC + stored descriptors, AVX2 build | tri | 0.19 / 5.02 / 6.25 / 3.13 / 0.14 / 0.01 / 2.64 / 0.07 | 17.7 | 40.4 / 193.6 | 878.9 | 25,707,148 |
| plain C++, stored descriptors | tri | 0.19 / 22.55 / 6.42 / 3.07 / 0.16 / 0.01 / 2.41 / 0.07 | 35.0 | 40.4 / 193.6 | 878.9 | 25,707,148 |
| plain C++, count then write | tri | 0.19 / 67.60 / 4.88 / 3.16 / 0.16 / 0.01 / 2.26 / 0.07 | 78.4 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| plain C++, AVX2 build | tri | 0.19 / 35.25 / 4.84 / 3.28 / 0.14 / 0.01 / 2.48 / 0.07 | 46.3 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| plain C++, no prefetch | tri | 0.19 / 37.10 / 4.88 / 3.13 / 0.16 / 0.01 / 2.25 / 0.07 | 47.6 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| ISPC, no prefetch | tri | 0.19 / 15.97 / 4.82 / 3.15 / 0.16 / 0.01 / 2.29 / 0.07 | 26.9 | 40.4 / 193.6 | 354.3 | 25,707,148 |
| GPU | tri | | 7.16 | 81.2 / 158.0 | 357.1 | |
| plain C++ (A) | quad | 0.25 / 49.62 / 3.46 / 1.93 / 0.06 / 0.00 / 0.00 / 0.07 | 55.9 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| ISPC, AVX-512 (B) | quad | 0.25 / 20.08 / 3.39 / 1.88 / 0.05 / 0.00 / 0.00 / 0.07 | 26.0 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| ISPC, AVX2 build (B) | quad | 0.26 / 28.90 / 3.50 / 1.90 / 0.05 / 0.00 / 0.00 / 0.06 | 35.1 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| ISPC + stored descriptors, AVX-512 | quad | 0.26 / 3.72 / 4.50 / 1.93 / 0.06 / 0.00 / 0.00 / 0.07 | 10.9 | 17.0 / 43.5 | 593.0 | 18,139,226 |
| ISPC + stored descriptors, AVX2 build | quad | 0.26 / 3.85 / 4.70 / 1.94 / 0.05 / 0.00 / 0.00 / 0.07 | 11.2 | 17.0 / 43.5 | 593.0 | 18,139,226 |
| plain C++, stored descriptors | quad | 0.26 / 17.22 / 4.55 / 1.95 / 0.06 / 0.00 / 0.00 / 0.07 | 24.5 | 17.0 / 43.5 | 593.0 | 18,139,226 |
| plain C++, count then write | quad | 0.26 / 97.69 / 3.37 / 1.96 / 0.06 / 0.00 / 0.00 / 0.07 | 103.5 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| plain C++, AVX2 build | quad | 0.26 / 49.70 / 3.62 / 1.99 / 0.05 / 0.00 / 0.00 / 0.07 | 56.3 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| plain C++, no prefetch | quad | 0.26 / 53.47 / 3.39 / 1.92 / 0.06 / 0.00 / 0.00 / 0.07 | 59.4 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| ISPC, no prefetch | quad | 0.25 / 19.38 / 3.29 / 1.87 / 0.06 / 0.00 / 0.00 / 0.07 | 25.6 | 17.0 / 43.5 | 264.5 | 18,139,226 |
| GPU | quad | | 3.99 | 31.2 / 31.2 | 267.3 | |

### Glen Shields validation (523 queries): engine ms median at 1 / 4 / 8 / 16 threads; p95 and largest at 8 threads

| Variant | Kind | 1 | 4 | 8 | 16 | p95 / max at 8 | Lookup ms median at 1 / 8 | Other cores (max) | Same answers as the GPU bench |
|---|---|---|---|---|---|---|---|---|---|
| plain C++ (A) | tri | 38.2 | 11.1 | 6.6 | 5.1 | 10.0 / 12.8 | 32.9 / 4.4 | 0.52 | 523/523, 523/523, 523/523, 523/523; pose <= 2.9e-14 m |
| ISPC, AVX-512 (B) | tri | 21.1 | 6.5 | 4.1 | 4.0 | 6.0 / 8.4 | 15.6 / 2.0 | 0.30 | 523/523, 523/523, 523/523, 523/523; pose <= 2.9e-14 m |
| ISPC, AVX2 build (B) | tri | 24.3 | 7.5 | 4.6 | 4.3 | 6.8 / 8.8 | 18.7 / 2.5 | 0.24 | 523/523, 523/523, 523/523, 523/523; pose <= 2.9e-14 m |
| ISPC + stored descriptors, AVX-512 | tri | 9.9 | 3.9 | 2.9 | 2.7 | 4.5 / 5.4 | 3.6 / 0.5 | 0.24 | 523/523, 523/523, 523/523, 523/523; pose <= 2.9e-14 m |
| ISPC + stored descriptors, AVX2 build | tri | 9.9 | 3.8 | 2.8 | 2.7 | 4.1 / 5.2 | 3.6 / 0.5 | 0.21 | 523/523, 523/523, 523/523, 523/523; pose <= 2.9e-14 m |
| GPU (stored bench `idle-gs-tri`) | tri | | | 1.82 | | 2.10 / 2.43 | | | |
| plain C++ (A) | quad | 99.4 | 26.0 | 14.0 | 9.7 | 24.9 / 32.2 | 92.0 / 12.1 | 0.39 | 523/523, 523/523, 523/523, 523/523; pose <= 6.4e-14 m |
| ISPC, AVX-512 (B) | quad | 43.7 | 12.1 | 6.9 | 5.6 | 11.0 / 14.2 | 36.5 / 4.9 | 0.48 | 523/523, 523/523, 523/523, 523/523; pose <= 6.4e-14 m |
| ISPC, AVX2 build (B) | quad | 59.7 | 15.8 | 8.7 | 6.5 | 14.6 / 19.1 | 52.4 / 6.8 | 0.36 | 523/523, 523/523, 523/523, 523/523; pose <= 6.4e-14 m |
| ISPC + stored descriptors, AVX-512 | quad | 13.7 | 4.5 | 2.9 | 2.6 | 4.3 / 5.3 | 6.6 / 0.9 | 0.23 | 523/523, 523/523, 523/523, 523/523; pose <= 6.4e-14 m |
| ISPC + stored descriptors, AVX2 build | quad | 14.7 | 4.7 | 3.0 | 2.6 | 4.5 / 5.5 | 7.2 / 1.0 | 0.26 | 523/523, 523/523, 523/523, 523/523; pose <= 6.4e-14 m |
| GPU (stored bench `idle-q2-gs`) | quad | | | 2.46 | | 2.95 / 3.24 | | | |

### Glen Shields validation (523 queries): stage medians at 8 threads, ms (pool / lookup / fit / vote / members / pooled / regroup / group), working memory, map

| Variant | Kind | Stages | Engine median | Working MB median / max | Map MB | Tested median |
|---|---|---|---|---|---|---|
| plain C++ (A) | tri | 0.19 / 4.42 / 0.31 / 1.27 / 0.03 / 0.01 / 0.13 / 0.03 | 6.6 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| ISPC, AVX-512 (B) | tri | 0.19 / 2.04 / 0.30 / 1.22 / 0.03 / 0.01 / 0.13 / 0.03 | 4.1 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| ISPC, AVX2 build (B) | tri | 0.19 / 2.47 / 0.30 / 1.26 / 0.03 / 0.01 / 0.15 / 0.03 | 4.6 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| ISPC + stored descriptors, AVX-512 | tri | 0.21 / 0.53 / 0.41 / 1.32 / 0.04 / 0.01 / 0.14 / 0.03 | 2.9 | 4.9 / 14.3 | 130.4 | 2,917,636 |
| ISPC + stored descriptors, AVX2 build | tri | 0.20 / 0.52 / 0.43 / 1.25 / 0.03 / 0.01 / 0.16 / 0.03 | 2.8 | 4.9 / 14.3 | 130.4 | 2,917,636 |
| plain C++, stored descriptors | tri | 0.20 / 3.15 / 0.42 / 1.33 / 0.04 / 0.01 / 0.15 / 0.03 | 5.6 | 4.9 / 14.3 | 130.4 | 2,917,636 |
| plain C++, count then write | tri | 0.19 / 8.52 / 0.31 / 1.27 / 0.03 / 0.01 / 0.13 / 0.03 | 10.6 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| plain C++, AVX2 build | tri | 0.19 / 4.46 / 0.31 / 1.28 / 0.03 / 0.01 / 0.15 / 0.03 | 6.7 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| plain C++, no prefetch | tri | 0.19 / 4.52 / 0.31 / 1.27 / 0.03 / 0.01 / 0.13 / 0.03 | 6.7 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| ISPC, no prefetch | tri | 0.20 / 1.96 / 0.30 / 1.18 / 0.03 / 0.01 / 0.14 / 0.03 | 4.0 | 4.9 / 14.3 | 66.5 | 2,917,636 |
| GPU | tri | | 1.82 | 9.2 / 9.7 | 66.5 | |
| plain C++ (A) | quad | 0.24 / 12.14 / 0.55 / 0.79 / 0.03 / 0.00 / 0.00 / 0.03 | 14.0 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| ISPC, AVX-512 (B) | quad | 0.25 / 4.93 / 0.55 / 0.78 / 0.03 / 0.00 / 0.00 / 0.02 | 6.9 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| ISPC, AVX2 build (B) | quad | 0.25 / 6.84 / 0.58 / 0.74 / 0.03 / 0.00 / 0.00 / 0.03 | 8.7 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| ISPC + stored descriptors, AVX-512 | quad | 0.25 / 0.92 / 0.63 / 0.80 / 0.03 / 0.00 / 0.00 / 0.03 | 2.9 | 4.6 / 9.6 | 95.3 | 4,166,558 |
| ISPC + stored descriptors, AVX2 build | quad | 0.26 / 0.99 / 0.65 / 0.83 / 0.03 / 0.00 / 0.00 / 0.03 | 3.0 | 4.6 / 9.6 | 95.3 | 4,166,558 |
| plain C++, stored descriptors | quad | 0.25 / 4.96 / 0.65 / 0.83 / 0.03 / 0.00 / 0.00 / 0.03 | 7.1 | 4.6 / 9.6 | 95.3 | 4,166,558 |
| plain C++, count then write | quad | 0.25 / 23.82 / 0.55 / 0.77 / 0.03 / 0.00 / 0.00 / 0.03 | 25.6 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| plain C++, AVX2 build | quad | 0.26 / 12.19 / 0.59 / 0.76 / 0.03 / 0.00 / 0.00 / 0.03 | 14.0 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| plain C++, no prefetch | quad | 0.25 / 12.64 / 0.55 / 0.79 / 0.03 / 0.00 / 0.00 / 0.03 | 14.6 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| ISPC, no prefetch | quad | 0.25 / 4.88 / 0.56 / 0.78 / 0.03 / 0.00 / 0.00 / 0.03 | 6.8 | 4.6 / 9.6 | 56.2 | 4,166,558 |
| GPU | quad | | 2.46 | 31.2 / 31.2 | 56.2 | |

Reading:

- **Threads.** From 1 to 8 threads the engine time falls 5.2 to 7.2 times (freeway; plain C++ 7.1 and 7.2 times);
  16 threads (both hardware threads of every core) take 3 to 33% less time than 8, most for plain C++. The variants with
  stored descriptors gain least from more threads: their lookup is memory bound.
- **SIMD (step B).** Lookup at 8 threads, plain C++ against ISPC: 35.2 against 16.1 ms (triples), 49.6 against 20.1
  ms (quads), 2.2 and 2.5 times; with stored descriptors 22.6 against 4.9 ms and 17.2 against 3.7 ms, 4.6 times. The
  lookup without stored descriptors waits on the loads of the map objects. The 14.3 MB of map objects fit in the 96 MB
  L3 cache of this processor; a processor with a smaller L3 cache will likely pay more here (not measured).
- **The rest.** With ISPC and stored descriptors the lookup is 4.9 of 17.6 ms (triples); the candidate fits (6.3 ms;
  atan2, sin, cos per candidate), the votes (3.1 ms, hash group-by of about 750,000 bin keys) and the regroup (2.5 ms)
  are the larger part. They are plain C++ in both steps (step B is the lookup loop only).
- **AVX2.** The AVX2-only build (x86-64-v3, ISPC target avx2-i32x8) needs 16% (triples) and 35% (quads) more engine
  time than the AVX-512 build with ISPC, 1 to 3% more with stored descriptors, and the same time for plain C++.
- **Glen Shields** (6.7 km map, 523 queries): the best CPU variant (ISPC, stored descriptors, 8 threads) needs 2.9 ms
  for both, against 1.82 and 2.46 ms on the GPU.

## 7. Options of step A (A.5) and the prefetch

At 8 threads, engine ms median, freeway / Glen Shields (stage tables above):

| Option | Triples | Quads | Note |
|---|---|---|---|
| one pass, per-chunk output buffers (default) | 45.8 / 6.6 | 55.9 / 14.0 | every chunk of 4 good probes writes its pairs to its own buffer; the first `cap` in the reference order are copied out |
| count, then write (the GPU's two passes) | 78.4 / 10.6 | 103.5 / 25.6 | tests every map tuple twice; less memory only during the lookup (the peak is in the vote stage, the same for both) |
| stored float32 descriptor, plain C++ | 35.0 / 5.6 | 24.5 / 7.1 | +524.6 / +328.5 MB on the freeway map (15.3 and 10.3 MB per km in all) |
| stored float32 descriptor, ISPC | 17.6 / 2.9 | 10.9 / 2.9 | the fastest variant |
| no prefetch, plain C++ | 47.6 / 6.7 | 59.4 / 14.6 | the prefetch (8 entries ahead) saves 4 to 6% on the idle machine |
| no prefetch, ISPC | 26.9 / 4.0 | 25.6 / 6.8 | no gain on the idle machine |

All options give the same candidates, twin masks and answers (section 3, `check_variants_*.csv`, and the bench rows).
The prefetch was added after an interleaved comparison under load (40 freeway queries, 1 thread, load average about
30): there it halved the plain C++ lookup (median ratio 0.48 for the triples, 0.42 for the quads), because other jobs
shared the L3 cache. On the idle machine the map objects stay in the L3 cache and the gain is small; the prefetch stays
the default (no number depends on it). The one-pass lookup is the default.

## 8. RAM

Freeway map (57.36 km), arrays the query reads (bytes of the numpy arrays):

| Part | Triples, MB | Quads, MB |
|---|---|---|
| map objects (float64) | 14.3 | 14.3 |
| map tuples in layout order (int32) | 314.7 | 219.0 |
| cell table (keys, starts, origin) | 3.2 | 9.1 |
| count grid (float32 positions, ids, occupied cells) | 22.1 | 22.1 |
| **total** | **354.3 (6.2 MB per km)** | **264.5 (4.6 MB per km)** |
| GPU, same map | 357.1 | 267.3 |
| stored float32 descriptors (option) | +524.6 | +328.5 |

- Glen Shields map (6.66 km): 66.5 MB (triples) and 56.2 MB (quads); 25.0 MB of it is the dense count grid of this
  small map. With stored descriptors 130.4 and 95.3 MB.
- Process: RSS after the map load 925 MB (triples) and 619 MB (quads) on the freeway, with Python, numpy and the
  landmark map; the map build (numpy load of the engine cache, the layout) peaks at 4.4 GB (triples) and 2.8 GB (quads)
  once. The chance table of the decision is the cached file of the GPU method.
- Working memory of a query (the engine's own count of its buffers at their largest: candidates, fits and bin keys,
  the vote table, member keys): freeway triples 40.4 MB median, 193.6 MB largest (GPU 81 / 158 MB); quads 17.0 and 43.5
  MB (GPU 31.2 MB); Glen Shields 4.9 / 14.3 and 4.6 / 9.6 MB. The buffers are kept between queries (no page faults, no
  zero fill), so the process holds the largest query's buffers.

## 9. Not done, caveats

- The CPU and the GPU agree in the answers, not in every bit (section 3): the GPU's quad fits, pooled fits and counts
  are compiled with contraction, and atan2 / sin / cos differ between CUDA and glibc. The proposal of section 3 would
  make both bit-identical; it changes the GPU path and needs the user's decision.
- The identity runs are step A (plain C++). Step B and the other options are checked on the 1,523 bench queries
  (candidates, twin masks and answers), not with full runs; everything after the lookup is the same code.
- Settings that change only the time were chosen on freeway bench queries: the prefetch distance (8 plain, 16 ISPC),
  the chunk of 4 probes, the threshold of the parallel stages (`par_min`, 16,384 candidates). No answer depends on them.
- NEON (ARM) is not built or tested; ISPC has the target (`neon-i32x4`), the build script would need it added.
- The map build is single-threaded numpy (11 s and 4.4 GB peak for the freeway triples).
- Timing blocks that ran beside a busy wait loop were repeated (section 6); no other block had another process above
  0.52 cores.


## How to run

    # build (also done on first use): plain C++ for this machine, ISPC, AVX2 builds
    env -u PYTHONPATH uv run python -m ellipse_recog.cpu.build [--arch native|avx2|avx512] [--simd none|ispc]
    # one run through the normal runner, no GPU (Glen Shields validation; freeway: configs/boreas/freeway_gpu.toml)
    CUDA_VISIBLE_DEVICES="" scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
        --config configs/boreas/kernels_gs.toml --methods ours_cpu_tri_comb ours_cpu_quad_comb --split validation \
        --no-refine --run-id scale-c-<name>
    # the identity runs of this document (Glen Shields validation and test, freeway), logs in data/work/demos/scale/cpu/logs
    scripts/cpu/cpu_runs.sh scale-c-a
    # timing on the idle machine (CPU twin of kernel_bench.py; every block waits for a load average below 1.5)
    scripts/cpu/cpu_bench_chain.sh idle
    CUDA_VISIBLE_DEVICES="" OMP_PLACES=cores OMP_PROC_BIND=close scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run \
        python scripts/study/cpu_bench.py --split freeway --threads 1 4 8 16 \
        --variants configs/boreas/freeway_gpu.toml:ours_cpu_tri_comb --cpu simd=ispc --ref ours_gpu_tri_comb:idle-fw-tri
    env -u PYTHONPATH uv run python scripts/study/cpu_tables.py --tags idle-a idle-b
    # checks: tested map tuples (A.1, GPU), PTX of the kernels against commit 96bd1c1, the lookup variants against each
    # other (no GPU), the CPU stages against the kernels (GPU)
    scripts/tools/gpu_lock.sh exclusive env -u PYTHONPATH uv run python scripts/study/cpu_lookup_tests.py --split freeway \
        --variants configs/boreas/freeway_gpu.toml:ours_gpu_tri_comb configs/boreas/freeway_gpu.toml:ours_gpu_quad_comb
    env -u PYTHONPATH uv run python scripts/study/cpu_ptx_check.py --rev 96bd1c1
    CUDA_VISIBLE_DEVICES="" env -u PYTHONPATH uv run python scripts/study/cpu_check.py variants --split freeway
    scripts/tools/gpu_lock.sh exclusive env -u PYTHONPATH uv run python scripts/study/cpu_check.py gpu --split freeway --limit 200

Tests: [tests/test_cpu_engine.py](../tests/test_cpu_engine.py) (lookup against a brute-force float32 test, the lookup
variants against each other, 1 against 8 threads bit by bit, the topk rule; with a GPU: every result against the
kernels on the synthetic maps of the GPU tests, also at a cap inside the candidates, the local-term counts, topk against
CUDA).
