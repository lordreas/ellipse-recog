# Memory work for the quads (agent "quads", 2026-11-18)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

The quad counterpart of the triples' memory work of [scale_kernels.md](scale_kernels.md): the map arrays on the GPU
(item 1), no stored descriptor (item 2), the cell size of the lookup (item 3), the identity checks (item 4), the
compact pipeline (item 5, S2), the stop list (item 6, S4), the cap (item 7) and the combined quad variant (item 8).
New run ids start with `scale-q-`. Outputs: `data/work/demos/scale/quads/`. Every new behaviour is an option; the
frozen quad methods give the answers they gave (their map on the GPU is smaller, item 1).

Definitions (user's decision of 2026-11-18): found = answered within 2 m and 5 deg of the truth, in every set
(including FE, FN and Glen Shields E); near = other answers within 15 m; wrong place = answers beyond 15 m. No ICP.

## Summary

Freeway map 57.36 km (15,947,491 map quads); found = within 2 m and 5 deg. Times: back-end alone on the idle machine
(bench of 1,000 freeway queries, 200 per set; load average 1.5-2.1; exclusive GPU lock). Working memory = GPU peak of a
query minus the map. "Same answers" = query by query, same status, poses within 1e-9 m.

| Variant | Freeway FA / FB / FC / FE / FN found | Near / wrong place (freeway) | Glen Shields val / test found | Map on GPU, MB (MB per km) | Engine ms median / p95 / max | Working memory, largest |
|---|---|---|---|---|---|---|
| stored quads `ours_gpu_quad_k` (2026-11-17) | 5,209 / 532 / 1,459 / 11 / 0 | 0 / 0 | 368 / 3,712 | 1,154.7 (20.13); now 850.6 (14.83) | 2.14 / 2.74 / 3.02 | 138.7 MB |
| exact reference, new layout `ours_gpu_quad_k2` | same answers | 0 / 0 | same answers | **291.6 (5.08)** | 5.49 / 10.0 / 13.0 | **31.2 MB** |
| the same, 8-byte quads `_k8` | same answers (bench, GS val run) | | | 172.4 (3.01) | 6.35 / 12.9 / 17.6 | 31.2 MB |
| **combined `ours_gpu_quad_comb`** | **5,301 / 542 / 1,695 / 19 / 14** | 14 / **0** | **375 / 3,726** | **267.3 (4.66)** | **3.99 / 5.68 / 7.56** | 32.6 MB (runs) |
| the same, 8-byte quads `_comb8` | same answers (all freeway queries, GS val) | | | 160.2 (2.79) | 4.40 / 6.83 / 9.57 | 31.2 MB |
| the same, cells 1 x radius `_comb_alt` | same answers (bench) | | | 461.2 (8.04) | 3.52 / 4.63 / 5.87 | 31.2 MB |
| for comparison: quads no line + local term, stored descriptor (`scale-k-fw-quad-k-noline-local`) | 5,233 / 537 / 1,660 / 19 / 9 | 13 / 0 | 370 / - | 1,154.7 (20.13) | | 138.7 MB |
| for comparison: triples combined `ours_gpu_tri_comb` | 5,497 / 557 / 2,252 / 26 / 23 | 2 / 0 | 391 / 3,817 | 357 (6.2) | 7.16 / 13.2 / 21.1 | 158 MB |

- The budget holds: below 10 MB per km on the GPU with every quad variant without stored descriptors; 5.08 (all
  quads, cells 2 x radius), 4.66 with the stop list, 2.79 with 8-byte quads.
- The working memory is at most 31-33 MB in every run at the frozen cap and with the cap of 4 million (no quad query
  reaches 4 million pairs; the largest has 456,287 with the stop list). Measured beyond: 64 MB for a query with
  900,604 candidates and no cap (about 70 bytes per candidate; frozen pipeline 308 MB). At the cap of 4 million this
  is about 0.3 GB. No array of the query grows with the map (the dense groups x map objects array of `pool_runs`,
  40 MB on this map, is replaced by a hash table).
- Items 1-5 and 9 are exact: the new layout gives the stored answers on all 16,647 freeway queries, all 4,442 Glen
  Shields test and all 523 validation queries.
- The combined quad variant finds more than the stored quads with the line (FA +92, FB +10, FC +236, FE +8, FN +14;
  Glen Shields +7 / +14) and gives no answer at a wrong place; it stays below the triples' combined variant in found
  answers (FA 93.3% against 96.8%, FC 34.2% against 45.4%) with 25% less map and 44% less engine time.

## Methods and how to run

Methods (both configs; written by [scripts/gpu/quad_methods.py](../scripts/gpu/quad_methods.py), derived from the
frozen quad values of `ours_gpu_quad_s1sub`, engine map):

| Method | Lookup | Pipeline | Map quads | Decision | Cap |
|---|---|---|---|---|---|
| `ours_gpu_quad_k` (stored reference, 2026-11-17) | float32 descriptor, cells 1 x radius | frozen | all | line | 400,000 |
| `ours_gpu_quad_n2` / `_n1` | no stored descriptor, cells 2 x / 1 x radius | frozen | all | line | 400,000 |
| `ours_gpu_quad_c2` / `_c1` | the same | compact | all | line | 400,000 |
| `ours_gpu_quad_k2` (new exact reference, = `_c2`) | no stored descriptor, cells 2 x radius | compact | all | line | 400,000 |
| `ours_gpu_quad_stop05` ... `_stop30` | as `_k2` | compact | stop list `cap_random` 5-30% | line | 400,000 |
| `ours_gpu_quad_comb` (combined) | as `_k2` | compact | stop list `cap_random` 10% | no line, local term | 4 million |
| `ours_gpu_quad_comb_alt` (bench only) | cells 1 x radius | compact | as `_comb` | as `_comb` | 4 million |
| `ours_gpu_quad_k8`, `_comb8` (item 9) | as `_k2`, 8-byte map quads (`idx=16`) | compact | as `_k2`, `_comb` | as `_k2`, `_comb` | as `_k2`, `_comb` |
| `ours_gpu_quad_k2_nocap`, `_n2_cap4m` (memory only) | as `_k2`, `_n2` | compact, frozen | all | line | none, 4 million |

New options: `gpu.lookup = "inplace:fmt=none"` and `"inplace:...,idx=16"` (8-byte map quads) now also for quads;
`gpu.compact = true` for quads (`Backend.run_vote_compact`); `map_select` for quads (the selected map quads of
`ours_engine`, its cache).

    # runs (shared GPU lock, 10 GB RAM limit, --no-refine), logs in data/work/demos/scale/quads/logs/
    scripts/gpu/quad_runs.sh gs-validation:ours_gpu_quad_comb:scale-q-gs-val-comb fw:ours_gpu_quad_comb:scale-q-fw-comb
    # table of runs (found / near / wrong place per set, candidates, caps, runner times, working memory)
    env -u PYTHONPATH uv run python scripts/study/quad_report.py scale-q-fw-comb --out fw_comb.csv
    # GPU bytes of every map array (fresh process per variant)
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python \
        scripts/study/quad_map_bytes.py configs/boreas/freeway_gpu.toml:ours_gpu_quad_comb
    # check of the recomputed descriptor against the stored one (all map quads of a cache)
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python \
        scripts/study/quad_desc_check.py freeway-ours-681279b46ff1-9d41c910
    # timing on the idle machine
    scripts/tools/mem_run.sh 10 scripts/tools/gpu_lock.sh exclusive scripts/gpu/quad_bench.sh idle-q

Tests: [tests/test_gpu_quads.py](../tests/test_gpu_quads.py).

## Item 1: the map arrays on the GPU

[scripts/study/quad_map_bytes.py](../scripts/study/quad_map_bytes.py) loads the method's map in a fresh process
(its own `load_map`, warm-up included) and lists every CUDA tensor reachable from the back-end once (by storage).
Freeway map: 57.36 km, 15,947,491 map quads, 626,189 map objects. Output `data/work/demos/scale/quads/map_bytes.csv`.

| Array | What it is | Before (`ours_gpu_quad_k`, code of 2026-11-17) | `ours_gpu_quad_k` now | `_n1` (1 x radius) | `_n2` = `_k2` (2 x radius) |
|---|---|---|---|---|---|
| `lookup.store` | float32 descriptors, 6 per quad | 365.0 MB (24.0 B per quad) | 365.0 | removed | removed |
| `mtuples` | the back-end's own copy of the map quads (int32 x 4) | 243.3 MB (16.0) | removed | removed | removed |
| `lookup.mtup` | map quads in the layout order (int32 x 4) | 243.3 MB (16.0) | 243.3 | 243.3 | 243.3 |
| `lookup.substart` | sub-cell table of the 1 x radius cells (64 int32 per occupied cell, 794,287 cells) | 193.9 MB (12.75) | 193.9 | 193.9 | none |
| `lookup.orig` | original row of each quad (int32), for the order of the bucket that straddles the cap | 60.8 MB (4.0) | removed | removed | none |
| `xm` | map objects, float64 | 14.3 MB | 14.3 | 14.3 | 14.3 |
| `_vote_grid.*` | object grid of the count (sparse; positions float32, ids, keys, starts, counts int64) | 24.9 MB | 24.9 | 24.9 | 24.9 |
| `lookup.ukeys`, `cstart` | reference cell table | 9.1 MB | 9.1 | 9.1 | 9.1 |
| **Total (allocated after the load)** | | **1,154.7 MB = 75.9 B per quad = 20.13 MB per km** | **850.6 MB, 14.83** | **485.6 MB, 8.46** | **291.6 MB = 19.2 B per quad = 5.08 MB per km** |

- The 72-76 bytes per quad were: the descriptor (24), two copies of the quad (32), the sub-cell table of the 1 x
  radius cells (12.75), the row array (4), and 3 bytes of objects and cell tables.
- Removed without a change of any answer: the back-end's second copy of the quads (`Backend` now reads the quads
  and, without stored descriptors, the objects of the in-place lookup), and the row array: the map quads of the
  engine are in the lexicographic order of their sorted object indices (checked at build), so the original row of a
  quad is recomputed from its four indices (two 42-bit keys, two stable sorts of the one straddling bucket). The
  frozen `ours_gpu_quad_k` keeps its answers and needs 850.6 MB instead of 1,154.7 MB.
- Kept: the map objects (the count and the descriptor need them), the object grid of the count (its int64 arrays
  could be int32: 8 MB), the cell tables.

## Item 2: no stored descriptor for quads

**Change** ([src/ellipse_recog/gpu/cuda/lookup_inplace.cu](../src/ellipse_recog/gpu/cuda/lookup_inplace.cu),
`quad_hit`, `quad_pre`, `ip_pass_q`): the lookup recomputes the 6-number descriptor of a map quad from its four map
objects. The map quad rows hold the objects in canonical order (`Descriptor.canonical`), and the stored descriptor is
`encode_ordered` of the row's four objects.

- **The operation order of numpy.** A first version with the order of the query-side kernel (`descriptors` of
  `backend.cu`: dot products ((a0 b0 + a1 b1) + a2 b2)) differed from the stored float64 descriptor in 80% of the
  rows (by up to 2.6e-12 m) and in the float32 value of 1 freeway row. Measured on this machine (numpy 2.4.4, 10^6
  random vectors): `np.linalg.norm(axis=1)` sums the squares in order ((s0 + s1) + s2); `np.einsum('nki,ni->nk')`
  sums three products as (p0 + p2) + p1 (its SIMD horizontal sum); `np.cross` is a1 b2 - a2 b1, ... With this order
  the kernel arithmetic gives the stored float64 descriptor **bit by bit for all 1,896,835 Glen Shields and all
  15,947,491 freeway map quads** ([scripts/study/quad_desc_check.py](../scripts/study/quad_desc_check.py)). A sample of
  200,000 rows per map gave the identity order under `Descriptor.canonical`. Caveat: the einsum order depends on the
  SIMD path of numpy on the machine that builds the map cache; `quad_desc_check.py` checks it for any cache.
- **Cost and the pre-test.** Without a stored descriptor the lookup computes, per examined quad, two square roots and
  six divisions in float64 (slow on this GPU) and loads four objects. First version: lookup 5.1 ms (1 x radius) and
  11.8 ms (2 x radius) per freeway query against 0.9 ms with the stored float32 descriptor. Two exact changes:
  1. A float32 pre-test (`quad_pre`) that only rejects: the six numbers in float32 from the float64 coordinate
     differences, each with an error bound m_k (first-order rounding analysis, margins 3.5-5 times the bound); the
     quad is rejected when the sum of max(|v'_k - q_k| - m_k, 0)^2 exceeds (r + 1e-4)^2 (1 + 2e-5), i.e. when its real
     distance is provably beyond r + 0.1 mm. The exact float64 test decides every quad it keeps. Kept quads: 16.25
     million for 16.12 million hits on 100 freeway queries (a per-number box test kept 124 million).
  2. One warp per bucket would wait for the float64 test of a single kept lane in most steps. The kept quads of a
     bucket are collected in a per-warp buffer (shared memory, entry order) and the exact test runs on 32 at a time
     (`ip_pass_q`); the pairs are written in the same order as before.
  Lookup per freeway query (100 queries, micro-benchmark under the shared lock at low load): 0.70 ms stored float32;
  without descriptor 2.24 ms (1 x radius) and 3.42 ms (2 x radius). The pairs are the same: 16,120,147 on these queries for every variant.
- **Same candidates.** Unit tests (`test_none_same_candidates`): the same candidate keys and twin masks as the
  float32 storage at caps inside a bucket, also for 3,000 probes placed 0.795-0.805 from map descriptors (radius
  0.8: the border of the pre-test margins). Bench of 1,000 freeway queries: the same candidate count for every query
  and every variant. No difference in numbers was found anywhere.

## Item 3: cells of 2 x radius against 1 x radius

Bench on the idle machine ([scripts/gpu/quad_bench.sh](../scripts/gpu/quad_bench.sh), tag `idle-q2`, outputs
`bench_freeway.csv`, `bench_outbound.csv` in `data/work/demos/scale/quads/`; load average 1.5-2.4). Every variant up to
`_k8` gives the answers and the candidate count of the first row on every query (poses within 2.2e-11 m); the three
combined variants give the same answers and candidate counts as each other.

Freeway, 1,000 queries:

| Variant | Map on GPU, MB (MB per km) | Engine ms median / p95 / max | Working memory median / max, MB |
|---|---|---|---|
| stored descriptor, cells 1 x radius, frozen pipeline (`ours_gpu_quad_k`) | 850.6 (14.83) | 2.14 / 2.74 / 3.02 | 73 / 139 |
| no descriptor, cells 2 x radius, frozen pipeline (`_n2`) | 291.6 (5.08) | 5.01 / 8.93 / 12.7 | 73 / 139 |
| no descriptor, cells 1 x radius, frozen pipeline (`_n1`) | 485.6 (8.46) | 3.65 / 5.48 / 6.34 | 73 / 139 |
| no descriptor, cells 2 x radius, compact (`_c2` = `_k2`) | 291.6 (5.08) | 5.49 / 10.0 / 13.0 | 31 / 31 |
| no descriptor, cells 1 x radius, compact (`_c1`) | 485.6 (8.46) | 4.17 / 6.54 / 7.56 | 31 / 31 |
| `_k2` with 8-byte quads (`_k8`) | 172.4 (3.01) | 6.35 / 12.9 / 17.6 | 31 / 31 |
| combined, cells 2 x radius (`_comb`) | 267.3 (4.66) | 3.99 / 5.68 / 7.56 | 31 / 31 |
| combined, cells 1 x radius (`_comb_alt`) | 461.2 (8.04) | 3.52 / 4.63 / 5.87 | 31 / 31 |
| combined, 8-byte quads (`_comb8`) | 160.2 (2.79) | 4.40 / 6.83 / 9.57 | 31 / 31 |

Glen Shields validation, 523 queries (map 6.66 km; the dense object grid of the count, 26.6 MB, is part of every row):

| Variant | Map on GPU, MB (MB per km) | Engine ms median / p95 / max | Working memory max, MB | Found of 414 |
|---|---|---|---|---|
| `ours_gpu_quad_k` | 177.6 (26.7) | 1.87 / 2.15 / 2.43 | 43 | 368 |
| `_n2` | 59.1 (8.9) | 2.43 / 3.43 / 4.29 | 43 | 368 |
| `_n1` | 134.2 (20.1) | 2.49 / 3.11 / 3.61 | 43 | 368 |
| `_c2` = `_k2` | 59.1 (8.9) | 2.66 / 3.76 / 4.62 | 31 | 368 |
| `_c1` | 134.2 (20.1) | 2.78 / 3.55 / 4.14 | 31 | 368 |
| `_k8` | 46.2 (6.9) | 2.89 / 4.41 / 5.73 | 31 | 368 |
| `_comb` | 56.2 (8.4) | 2.46 / 2.95 / 3.24 | 31 | 375 |
| `_comb_alt` | 131.3 (19.7) | 2.83 / 3.34 / 3.80 | 31 | 375 |
| `_comb8` | 44.7 (6.7) | 2.57 / 3.09 / 3.50 | 31 | 375 |

Reading:

- The cell table of 1 x radius costs 193.9 MB on the freeway (64 int32 sub-cell starts per occupied cell, 12.75 B per
  quad; the triples need 32 per cell and have about 6 times more tuples per cell, 124 against 20). So for the quads
  the choice is 5.08 against 8.46 MB per km (with the stop list 4.66 against 8.04), and 3.99 against 3.52 ms median
  for the combined variant (5.49 against 4.17 ms without the stop list).
- Chosen for `_k2` and `_comb`: cells of 2 x radius, as the user decided for the triples (memory first). The
  alternative is in the configs (`_comb_alt`).
- Without the stop list the stored descriptor is faster (2.1 ms): the lookup of the no-descriptor storage costs
  2.2-3.4 ms per freeway query (micro-benchmark, item 2) against 0.7 ms. The stop list removes the crowded cells,
  which cost most.
- The compact pipeline adds 0.5 ms (two more fits per candidate, the extra waits) and removes 108 MB of working
  memory at the frozen cap.
- The 8-byte quads add 0.4-0.9 ms (the decoding through the object order, the side table).

## Item 4: identity checks

`ours_gpu_quad_k2` (items 1-3 and the compact pipeline of item 5: no stored descriptor, cells of 2 x radius, one copy
of the map arrays, row key recomputed, compact pipeline) and `ours_gpu_quad_c1` (the same with cells of 1 x radius,
where the bucket that straddles the cap is re-sorted by the recomputed row key) against the stored runs, query by
query ([scripts/study/kernel_compare.py](../scripts/study/kernel_compare.py); status and pose, `--no-refine`):

| Run | Against | Queries | Same status | Answered | Largest pose difference |
|---|---|---|---|---|---|
| `scale-q-gs-val-k2` | `scale-k-gs-validation-quad_k-nr` | 523 | 523 | 368 | 1.0e-13 m |
| `scale-q-gs-test-k2` | `scale-k-gs-test-quad_k-nr` | 4,442 | 4,442 | 3,712 | 9.1e-13 m |
| `scale-q-fw-k2` | `scale-k-fw-quad-s1sub` | 16,647 | 16,647 | 7,211 | 2.2e-11 m |
| `scale-q-fw-k2` | `freeway-quad`, `freeway-quad-fc` (PyTorch engine) | 16,647 | 16,647 | 7,211 | 3.6e-11 m |
| `scale-q-fw-c1` (cells 1 x radius) | `scale-k-fw-quad-s1sub` | 16,647 | 16,647 | 7,211 | 2.2e-11 m |
| `scale-q-gs-val-k8` (8-byte quads) | `scale-q-gs-val-k2` | 523 | 523 | 368 | 6.4e-14 m |
| `scale-q-gs-val-comb8` (8-byte quads) | `scale-q-gs-val-comb` | 523 | 523 | 375 | 8.6e-14 m |
| `scale-q-fw-comb8` (8-byte quads) | `scale-q-fw-comb` | 16,647 | 16,647 | 7,585 | 1.5e-11 m |

Every result is identical within 1e-9 m; the pose differences come from the order of float sums in the group stage
(the pooled pairs are collected by atomic counters, so their order varies between runs; this was so before). Further
checks: the bench of 1,000 freeway queries (200 per set) gives the same status, the same candidate count and poses
within 1.5e-11 m for `_n2`, `_n1`, `_c2`, `_c1` against `ours_gpu_quad_k`; unit tests
([tests/test_gpu_quads.py](../tests/test_gpu_quads.py)) at caps inside a bucket, for both cell sizes: the kept
candidates are the first pairs of `torch_ops.HashGrid.query` (the engine's order), the candidate keys and twin masks
equal those of the stored float32 descriptor, and the compact results equal those of `run_vote`.

The triples share the twin-mask write of the lookup and `tup.cuh`. Check after all changes: `ours_gpu_tri_k`,
`ours_gpu_tri_comb` and `ours_gpu_tri_k8` on Glen Shields validation (runs `scale-q-check-gs-val-tri_*`) give the
stored runs `scale-k-gs-validation-tri_*-nr` bit by bit (523 of 523, pose difference 0). The full test suite passes
(319 tests, 1 skipped).

## Item 5: compact pipeline for quads

**What changed** (`gpu.compact = true` with the in-place lookup; `Backend.run_vote_compact` in
[src/ellipse_recog/gpu/backend.py](../src/ellipse_recog/gpu/backend.py), kernels `q2_*` at the end of
[src/ellipse_recog/gpu/cuda/backend.cu](../src/ellipse_recog/gpu/cuda/backend.cu)):

- A candidate is 8 bytes (probe << 32 | layout row) and an int32 twin mask. The triples keep a 6-bit twin mask in
  bits 48-53 of the key; a quad tuple has 24 orderings, so its mask needs up to 23 bits, which do not fit next to the
  probe (15 bits) and the row (24 bits, and more on a larger map). The lookup therefore writes the mask into a side
  array (4 bytes per candidate): bit k is set when the earlier ordering k of the same query tuple is a good probe and
  also hits the same map quad. Such a pair is in an earlier probe, so it is kept whenever the candidate is kept.
- Per vote grid, one kernel (`q2_bins`) fits every candidate again with the code of `fit_pairs` (`load_pair` and
  `fit4`, the same compiled module and flags; R and t are bit-identical to `fit_pairs` on every candidate of the
  unit test) and writes its bin key (the formula of `vote_bins3`), or the sentinel when it fails the residual gate
  or when a twin of it passes the gate and falls into the same bin. Then the reference's vote count (distinct
  (query tuple, map quad) pairs per bin) is the run length of the sorted keys: the same vote tensor per grid, so
  `torch.topk` sees the same tensor.
- `q2_choose` is `vote_choose` with the two grids in separate arrays; it returns the keys of the chosen bins.
- `q2_members`: every candidate that passes the gate and whose bin of grid 1 (else grid 0) is chosen writes its four
  (group, query object, map object) keys, as `vote_members` does for the members (the non-members of the reference
  only add sentinel keys). Room for 16,384 members; a query with more is repeated with room for all (the kernel
  counts beyond the room, so the size is exact; never needed on the freeway).
- `q2_pool_runs`, `q2_group_solve`: `pool_runs` and `group_solve` with the best value per (group, map object) in a
  hash table instead of the dense array of groups x map objects (8 x 626,189 x 8 bytes = 40 MB per query on the
  freeway, growing with the map). Otherwise the same code.
- Peak per candidate: the key (8 B), the twin mask (4 B), one grid's bin keys (8 B), their sort (16 B plus the
  library's scratch), the run flags (4 B) and prefix sums (8 B): about 50 bytes. The fixed buffers of a query (bucket
  counts and offsets of the lookup, 24,576 probes x 64 cells x 12 B = 19 MB, probes, tuples) do not depend on the
  map either.
- Glue in libraries: allocation, `torch.sort` (bin keys, member keys), `torch.cumsum` (run starts), `torch.topk` (the
  reference's operation and tie order), `torch.cat` and one copy to the host. Host waits: the number of pairs, the
  number of bins of each grid, the final transfer.

**Exactness:** `ours_gpu_quad_k2` uses this pipeline; it gives the stored answers on all three sets (item 4).
Unit tests: the same counts, votes, pairs and poses (within 1e-9 m) as `run_vote` at caps of 400,000, 300 and 123
(cutting inside the candidates), on a map with twins (squares: several orderings of a query quad hit the same map
quad), and with a forced repeat (member room 1).

**Working memory** (freeway, 1,000 bench queries, the largest with 900,604 pairs): at the frozen cap 31.2 MB at most
with the compact pipeline against 138.7 MB with the frozen pipeline; without a cap (`ours_gpu_quad_k2_nocap`) 64.0 MB
for the largest query, and the frozen pipeline with a cap of 4 million (`ours_gpu_quad_n2_cap4m`) 307.7 MB (bench tag
`mem-q`). So about 70 bytes per candidate (compact) against about 340 (frozen). The answers of the uncapped variants
differ from the capped ones in one query of 1,000 (more candidates).

## Item 6: stop list

### Choice rule (fixed on 2026-11-18 before any stop-list run)

The rule of the map agent for the triples ([scale_map.md](scale_map.md), section 2.2), applied to the quads:

- Variants: `map_select = {rule = "cap_random", drop = D}` with D = 5%, 10%, 20%, 30% of the map quads (the shares
  of the triples' ablation).
- Runs: Glen Shields validation (523 queries: 414 in map, 109 not in map (E)), the quad reference of the new layout
  (`ours_gpu_quad_k2`: no stored descriptor, cells of 2 x radius, compact pipeline, frozen cap) with the frozen line
  (the map agent's primary rule was under the frozen line).
- Reference: `ours_gpu_quad_k2` on the same queries (expected 368 found, as `scale-k-gs-validation-quad_k-nr`).
- A variant qualifies if it gives no wrong answer (no near answer 2-15 m, no wrong place beyond 15 m, no answer on E)
  and finds at least the reference minus 2 queries (366 of 414).
- Choice: the qualifying variant with the fewest candidates per query (median over all 523 queries). If none
  qualifies, the combined variant has no stop list.
- Nothing is chosen on freeway results.

### Results (Glen Shields validation, frozen line, frozen cap; runs `scale-q-gs-val-k2`, `scale-q-gs-val-stopNN`)

Table `data/work/demos/scale/quads/gs_val_stop.csv` ([scripts/study/quad_report.py](../scripts/study/quad_report.py)).
Map memory: resident GPU memory after the load in the run (the map of 6.66 km; the dense object grid of this small map
is part of it).

| Variant | Map quads | Removed | K (quads per cell, cells of 1.6 m) | Found of 414 (A / B / B2 / C / D) | Near / wrong place / E answered | Candidates, median | Map on GPU, MB |
|---|---|---|---|---|---|---|---|
| reference `_k2` | 1,896,835 | 0 | | 368 (68 / 21 / 21 / 187 / 71) | 0 / 0 / 0 | 28,819 | 59.1 |
| 5% | 1,802,286 | 4.98% | 394 | 369 (68 / 21 / 21 / 188 / 71) | 0 / 0 / 0 | 21,905 | 57.6 |
| **10% (chosen)** | 1,707,960 | 9.96% | 213 | **366** (68 / 21 / 21 / 186 / 70) | 0 / 0 / 0 | **16,963** | 56.2 |
| 20% | 1,519,225 | 19.9% | 89 | 363 (68 / 21 / 21 / 183 / 70) | 0 / 0 / 0 | 9,913 | 53.3 |
| 30% | 1,332,647 | 29.7% | 44 | 357 (68 / 21 / 21 / 181 / 66) | 0 / 0 / 0 | 5,943 | 50.4 |

**Choice (rule above): `cap_random`, 10% of the map quads removed.** 5% and 10% qualify (no wrong answer, at least 366
found); 10% has fewer candidates (16,963 against 21,905). 20% (363) and 30% (357) miss the floor. The quads lose
more than the triples at the same share (triples: 20% kept 386 of 387): a quad hit needs four objects, and the cells
are less crowded (median occupancy 31 quads per cell of the 6-number space, mean 156).

## Item 7: the cap

Candidates = all pairs within the radius of a query (before the cap), from the runs' debug text.

| Run | Queries | Median | 99th percentile | Largest | Above the frozen cap of 400,000 | Above 4 million |
|---|---|---|---|---|---|---|
| `scale-q-fw-k2` (all map quads) | 16,647 | 146,120 | 665,297 | 1,150,347 | 1,247 (7.5%): FA 415, FB 16, FC 531, FE 19, FN 266 | 0 |
| `scale-q-fw-comb` (stop list 10%) | 16,647 | 92,849 | 302,547 | 456,287 | 10 (0.06%): FA 3, FC 5, FN 2 | 0 |
| `scale-q-gs-val-comb` | 523 | 16,963 | 46,074 | 51,402 | 0 | 0 |
| `scale-q-gs-test-comb` | 4,442 | 10,121 | 31,839 | 42,148 | 0 | 0 |

The cap of 4 million is a memory bound as for the triples (not tuned): no quad query reaches it. With the stop list
the frozen cap would cut 10 freeway queries. Glen Shields cannot choose a cap (no query reaches either).

Working memory of the runs (GPU peak of a query minus the resident map): at most 31.2 MB (`scale-q-fw-k2`, every set)
and 32.6 MB (`scale-q-fw-comb`); Glen Shields 31.2 MB. The fixed part is the lookup's bucket arrays (19 MB) and the
query buffers; at 4 million candidates the compact pipeline would add about 0.28 GB (70 bytes per candidate, item 5),
independent of the map size.

## Item 8: the combined quad variant

`ours_gpu_quad_comb` (both configs): no stored descriptor, cells of 2 x radius, compact pipeline (exact, items 1-5),
stop list `cap_random` 10% (item 6, chosen on Glen Shields validation), cap of 4 million (item 7, a memory bound),
decision without a line with the local term (`gpu.accept = "nfa"`, `gpu.nfa_local = true`; the user's decisions for
the triples). Runs `scale-q-gs-val-comb`, `scale-q-gs-test-comb`, `scale-q-fw-comb` (`--no-refine`; tables
`gs_k2_comb.csv`, `fw_comb.csv`). The exact reference with the line in the new layout is `ours_gpu_quad_k2` (runs
`scale-q-*-k2`, the stored answers, item 4). Runner times are under load (four runs at once, load average 10-30);
the idle times are in item 3.

| Set | n | `_k2` (line, = stored) found | `_comb` found | `_comb` near | `_comb` wrong place | Candidates median `_k2` / `_comb` | `_comb` runner ms median / p95 / max |
|---|---|---|---|---|---|---|---|
| GS val A | 69 | 68 | 67 | 0 | 0 | 36,852 / 19,095 | 3.7 / 9.3 / 10.3 |
| GS val B | 21 | 21 | 21 | 0 | 0 | 28,220 / 16,449 | |
| GS val B2 | 21 | 21 | 21 | 0 | 0 | 28,326 / 16,851 | |
| GS val C | 217 | 187 | 195 | 0 | 0 | 32,106 / 18,536 | |
| GS val D | 86 | 71 | 71 | 0 | 0 | 41,057 / 21,630 | |
| GS val E (not in map) | 109 | 0 answered | 0 answered | | | 6,664 / 4,753 | |
| **GS validation, in map** | 414 | 368 (88.9%) | **375 (90.6%)** | 0 | 0 | 28,819 / 16,963 (all 523) | 3.5 / 8.2 / 17.1 |
| GS test A | 382 | 382 | 382 | 0 | 0 | 14,182 / 10,007 | |
| GS test B | 318 | 318 | 318 | 0 | 0 | 10,870 / 8,202 | |
| GS test B2 | 318 | 313 | 316 | 0 | 0 | 12,896 / 8,994 | |
| GS test C | 1,529 | 1,487 | 1,481 | 0 | 0 | 19,506 / 12,427 | |
| GS test D | 1,280 | 1,212 | 1,229 | 1 | 0 | 16,446 / 11,035 | |
| GS test E (not in map) | 615 | 0 answered | 0 answered | | | 4,471 / 2,920 | |
| **GS test, in map** | 3,827 | 3,712 (97.0%) | **3,726 (97.4%)** | 1 | 0 | 14,710 / 10,121 (all 4,442) | 3.2 / 8.9 / 35.3 |
| FA | 5,679 | 5,209 (91.7%) | **5,301 (93.3%)** | 0 | 0 | 154,522 / 97,769 | 7.5 / 14.4 / 34.6 |
| FB | 588 | 532 (90.5%) | **542 (92.2%)** | 0 | 0 | 104,699 / 70,635 | 7.2 / 14.2 / 24.5 |
| FC | 4,955 | 1,459 (29.4%) | **1,695 (34.2%)** | 13 | 0 | 151,733 / 99,093 | 8.0 / 14.7 / 36.9 |
| FE | 247 | 11 (4.5%) | **19 (7.7%)** | 0 | 0 | 124,273 / 93,850 | 8.0 / 14.7 / 25.1 |
| FN | 5,178 | 0 | **14 (0.3%)** | 1 | 0 | 139,183 / 85,989 | 7.9 / 15.7 / 31.3 |

- No answer at a wrong place in any set. 15 near answers: on the freeway 13 at 2.0-3.2 m and one at 0.65 m with a
  rotation error above 5 deg (largest rotation error 6.7 deg); on Glen Shields test D one at 1.19 m and 6.2 deg. The
  stored quads without a line (`scale-k-fw-quad-k-noline-local`) have 13 near answers on the freeway.
- Against the stored quads without a line and with the local term (stored descriptor, all map quads, frozen cap): FA
  +68, FB +5, FC +35, FE 0, FN +5 found. With the stop list only 10 freeway queries exceed the frozen cap, so the gain
  comes from the stop list (fewer crowded candidates), not from the cap.
- Map on the GPU 267.3 MB (4.66 MB per km); Glen Shields 56.2 MB. Working memory at most 32.6 MB (runs).

**Fall-off with the distance to the map drive** (all 16,647 freeway queries, found = within 2 m and 5 deg;
[scripts/study/scale_bands.py](../scripts/study/scale_bands.py), second table, `data/work/demos/scale/bands_all.csv`):

| Distance to the nearest map keyframe, m | Queries | Quads frozen (line) | Quads, no line + local term | Quads, new layout (line) | **Quads combined** | Triples combined |
|---|---|---|---|---|---|---|
| 0-5 | 5,902 | 91.4% | 91.9% | 91.4% | 93.1% | 96.5% |
| 5-15 | 365 | 95.1% | 95.3% | 95.1% | 95.3% | 98.4% |
| 15-20 | 466 | 52.4% | 57.3% | 52.4% | 57.9% | 78.3% |
| 20-25 | 427 | 54.1% | 57.6% | 54.1% | 61.8% | 77.5% |
| 25-30 | 61 | 88.5% | 90.2% | 88.5% | 93.4% | 98.4% |
| 30-35 | 710 | 44.5% | 51.1% | 44.5% | 53.0% | 63.7% |
| 35-40 | 1,023 | 20.5% | 24.9% | 20.5% | 25.6% | 37.7% |
| 40-45 | 1,693 | 19.8% | 23.3% | 19.8% | 22.9% | 33.3% |
| 45-50 | 575 | 12.0% | 13.9% | 12.0% | 13.7% | 16.3% |
| 50-60 | 88 | 10.2% | 17.0% | 10.2% | 19.3% | 23.9% |
| 60-70 | 120 | 1.7% | 5.0% | 1.7% | 5.0% | 6.7% |
| 70-80 | 72 | 0.0% | 2.8% | 0.0% | 2.8% | 12.5% |
| 80-100 | 134 | 0.0% | 3.7% | 0.0% | 5.2% | 6.7% |
| 100-150 | 332 | 0.0% | 0.0% | 0.0% | 0.3% | 0.6% |
| > 150 | 4,679 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

No quad variant answers at a wrong place in any band.

## Item 9: map quads in 8 bytes

**Format** (`InplaceGrid.pack4` in [lookup_inplace.py](../src/ellipse_recog/gpu/lookup_inplace.py), `quad_objs` in
[tup.cuh](../src/ellipse_recog/gpu/cuda/tup.cuh), `q2_objs` in `backend.cu`; option `idx=16` of the lookup, compact
pipeline only): one 64-bit word per quad, the anchor (25 bits) in a renumbering of the map objects by the first map
keyframe that saw them (`ours_gpu.object_order`, as the triples' 8-byte form) and three signed 13-bit offsets of the
other members; a quad whose offsets exceed 4,095 has the first offset -4096 and its four indices in a side table
(rows sorted, binary search). The kernels decode the original indices, so the answers do not change.

Largest offset per quad in this order: freeway median 434, 99th percentile 2,500, largest 5,819: 99.99% fit in 13
bits (2,062 quads in the side table); Glen Shields: 96.8% fit (the map drive passes the same places twice).

| Variant | Map on GPU, freeway MB (MB per km) | of it: quads | Engine ms median / p95 / max (idle bench) | Answers |
|---|---|---|---|---|
| `_k2` (16-byte quads) | 291.6 (5.08) | 243.3 | 5.49 / 10.0 / 13.0 | (reference) |
| `_k8` | 172.4 (3.01) | 121.7 + objects order 2.4 | 6.35 / 12.9 / 17.6 | same as `_k2`: 1,000 freeway bench queries (2.2e-11 m), Glen Shields validation run (523 of 523) |
| `_comb` | 267.3 (4.66) | 219.0 | 3.99 / 5.68 / 7.56 | (reference) |
| `_comb8` | 160.2 (2.79) | 109.5 + 2.4 | 4.40 / 6.83 / 9.57 | same as `_comb`: all 16,647 freeway queries (run `scale-q-fw-comb8`, 7,585 answered, 1.5e-11 m), Glen Shields validation run (523 of 523) |

Unit test (`test_packed_quads_same_result`): the same candidates, twin masks, counts, votes and poses with the objects
in drive order and in a random order with a limit of 300 (many quads in the side table); the fit code gives R, t bit
by bit as `fit_pairs` for both forms.

## Parts of the quad pipeline that assume a near-level sensor or planar motion (not changed)

Needs no vertical (fully 3D): the 6-number frame descriptor of a quad (invariant to every rotation), the query
tuples (3D nearest neighbours and spans), the 4-point fit and the pooled fits (6-DoF, Horn), the residual gate, the
descriptor radius test and the match count (3D distances).

Assumes a near-level sensor or planar motion:

1. **Vote bins** (`vote_bins3` of `backend.cu`, `q2_bin`): bins of (x, y, yaw), 3 m, 3 m, 10 deg, yaw =
   atan2(R10, R00). The height z and roll and pitch are not binned: candidate poses that differ only in height or tilt
   vote in the same bin, and for a strongly tilted pose atan2(R10, R00) is not the heading (undefined at a pitch of
   90 deg).
2. **Group choice** (`vote_choose`, `q2_choose`): two bins are neighbours by their x, y and yaw distances only.
3. **Count grid** (`core/lookup.object_grid`, `ObjectGridT`, `group_solve`): cells in x and y only (2 x the count
   radius), all heights in one cell. The match test is 3D, so this is correct in 3D, but objects stacked in z share
   a cell (cost only).
4. **Chance table** of the decision without a line (`core/decision.chance_table`): per 40 m cell in x, y, the map
   near the cell is turned about the vertical by a uniform angle and shifted 3-20 m horizontally.
5. **Local term** (`core/decision.NFA_SHIFTS`): 32 horizontal shifts (6-18 m in x, y) of the top group's pose at the
   same rotation.
6. **Map views and tuples**: map tuples are formed inside one map keyframe's objects (a drive); no level assumption,
   but a view is one scan position.
7. **Front end** (the input of the quad pipeline, not part of it): the object extractor keeps objects by a vertical
   extent (`min_extent_z`) and a horizontal footprint (`max_footprint`) in the sensor frame, so it expects a
   near-level sensor.

Items 1, 2, 4 and 5 would need a 6-DoF form (for example bins of the translation in 3D and of the rotation vector,
shifts in 3D) for a sensor that is not level.

## Not done, caveats

- Every number of this document was measured in this session; "same answers" claims are query-by-query comparisons
  (item 4). The combined quad variant and the 8-byte quads have no earlier run to compare with (new results).
- Not run on the full sets: `_n2`, `_n1` (the frozen pipeline without descriptor; bench of 1,000 freeway queries and
  523 Glen Shields queries only), `_comb_alt` (bench only), `_k8` (bench and Glen Shields validation only),
  `_comb8` on Glen Shields test.
- The recomputed descriptor reproduces the stored one because the kernel repeats numpy's operation order, including
  the summation order of `np.einsum`, which depends on numpy's SIMD path on the machine that builds the map cache.
  For a cache built elsewhere, run [scripts/study/quad_desc_check.py](../scripts/study/quad_desc_check.py) first; a
  different order would move single pairs at the radius (float32 values), not more.
- The error margins of the float32 pre-test come from a first-order rounding analysis with factors 3.5-5, not from a
  formal proof. Checked by equal pair counts on every query of every comparison (1,000 freeway bench queries per
  variant, all runs of item 4) and by probes at the border of the radius in the unit tests.
- The 8-byte quads are read by the compact pipeline only (as the triples' 8-byte form). 13-bit offsets in the order of
  the first map keyframe that saw an object fit 99.99% of the freeway quads and 96.8% of the Glen Shields quads; the
  rest goes to a side table (24 bytes each). The anchor has 25 bits (33 million map objects).
- The stop list was chosen under the frozen line (the map agent's primary rule); the decision without a line was not
  used to choose it.
- The object grid of the count keeps int64 arrays (24.9 MB on the freeway; int32 would save 8 MB).
- Library glue left in the query path: torch allocation, `torch.sort`, `torch.cumsum`, `torch.topk`, `torch.cat`, one
  copy to the host (as the triples).
- The planar assumptions of the section above are listed, not changed.
- [scale_plan.md](scale_plan.md) and [demo_status.md](demo_status.md) are not edited (the lead does).
