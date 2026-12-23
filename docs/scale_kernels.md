# Scale work on the kernels (agent "kernels", 2026-11-17/18)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Items S1, S7, S2, the decision without a line in the kernels, the reference runs and the S3 analysis of
[scale_plan.md](scale_plan.md). Every new behaviour is an option that is off by default; the frozen methods
(`ours_gpu_tri_live`, `ours_gpu_vote_live`, `ours_engine_tri`, `ours_engine`) are unchanged. New run ids start
with `scale-k-`. Outputs: `data/work/demos/scale/kernels/`.

Status (2026-11-18, 02:20): S1, S7, S2, the decision without a line in the kernels, all reference runs (Glen
Shields validation and test, freeway), the lifted caps, the S3 analysis, the 8-byte map triples, the local term
(lead's request) and the stop list in the kernels are done; three runs of the local term and the combined variant
were still queued when this agent stopped (listed in their sections). Times are measured under load.

## Summary (numbers below; times measured under load)

| Variant | Glen Shields val found (of 414) | GS test found (of 3,827 in map) | Freeway found FA / FB / FC | Wrong (all sets) | Candidates, freeway median | Engine ms, freeway median (bench, free GPU) | Working memory, freeway max | Map MB per km (freeway) |
|---|---|---|---|---|---|---|---|---|
| PyTorch engine, triples (stored runs) | 387 | 3,818 | 94.7 / 94.4 / 39.6% | 0 | 672k (cap 400k) | 36 (runner) | 11.0 GB (16.0 GB with the map) | 51.0 |
| frozen kernel triples (`ours_gpu_tri_live` layout) | 387 | 3,818 | same answers (bench) | 0 | 505k (bench) | 2.36 | 404 MB | 30.4 |
| S1, f32 (`ours_gpu_tri_s1sub`) | 387 | 3,818 | 94.7 / 94.4 / 39.6% | 0 | 672k | 2.21 | 152 MB | 19.6 |
| S1 + S7 none + S2, line (`ours_gpu_tri_k`) | 387 | 3,818 | 94.7 / 94.4 / 39.6% | 0 | 672k | 9.7 | 81.6 MB | 7.6 |
| the same, no line (`_noline`) | 384 | 3,816 | 94.6 / 94.0 / 41.4% | 0 (2 near) | 672k | 9.7 | 81.6 MB | 7.6 |
| 8-byte triples (`ours_gpu_tri_k8`, further variant) | 387 | | same answers (bench) | 0 | | 10.1 | 81.6 MB | 5.4 |
| cap 4 million, line (`_cap4m`) | 387 | | 97.0 / 95.2 / 43.8% | **1** (FC) | 672k | 10.9 | 350 MB | 7.6 |
| no cap, line (`_nocap`) | 387 | | 96.9 / 94.9 / 43.8% | **1** (FC) | 672k | 10.7 | 668 MB | 7.6 |
| PyTorch engine, quads (stored runs) | 368 | 3,712 (`ours_vote`) | 91.7 / 90.5 / 29.4% | 0 | 155k | 42 (runner) | 7.1 GB (8.9 GB with the map) | 28.3 |
| quads S1 (`ours_gpu_quad_k`), line | 368 | 3,712 | 91.7 / 90.5 / 29.4% | 0 | 155k | 2.31 | 139 MB | 20.1 |
| quads S1, no line | 370 | 3,715 | 92.2 / 91.3 / 33.5% | 0 (11 FC near) | 155k | | 139 MB | 20.1 |

Every "same answers" is query by query: same status, poses within 1e-10 m (bit-identical against the frozen
kernels on Glen Shields). Not-in-map answers are in step 5 (none at a wrong place).

## How to run

- Glen Shields: [configs/boreas/kernels_gs.toml](../configs/boreas/kernels_gs.toml) (map split `outbound`,
  validation by default, `--split test` for the test sets).
- Freeway: [configs/boreas/freeway_gpu.toml](../configs/boreas/freeway_gpu.toml) (map split `freeway`, sets FA,
  FB, FC, FE, FN; queries with `--no-refine`, the ICP columns later with `--refine-only`; exclusive GPU lock).
- Table of section 5 of the plan for runs: [scripts/study/kernel_report.py](../scripts/study/kernel_report.py).
- Query-by-query comparison with a method filter: [scripts/study/kernel_compare.py](../scripts/study/kernel_compare.py).
- GPU bytes of the map per variant: [scripts/study/kernel_map_bytes.py](../scripts/study/kernel_map_bytes.py).
- Tests: [tests/test_gpu_scale.py](../tests/test_gpu_scale.py).
- Timing benches (one process per call, all variants on the same queries, load average stored):
  [scripts/study/kernel_bench.py](../scripts/study/kernel_bench.py), driven by
  [scripts/gpu/kernel_chain_a.sh](../scripts/gpu/kernel_chain_a.sh) (Glen Shields) and
  [scripts/gpu/kernel_chain_a2.sh](../scripts/gpu/kernel_chain_a2.sh) (freeway), each under the exclusive lock.
- Runs: [scripts/gpu/kernel_fw_runs.sh](../scripts/gpu/kernel_fw_runs.sh) (freeway, shared lock, `--no-refine`),
  [scripts/gpu/kernel_gs_ref.sh](../scripts/gpu/kernel_gs_ref.sh) (Glen Shields, `--no-refine`); the after-ICP
  columns with [scripts/study/kernel_refine.py](../scripts/study/kernel_refine.py): it copies the stored result of
  the common ICP from a donor run (the PyTorch or frozen kernel run) for every answer with the same pose (within
  1e-6 m) and runs the ICP only for the other answers (the ICP took over 1 s per query under tonight's load).
- S3 analysis: [scripts/study/kernel_s3.py](../scripts/study/kernel_s3.py).

Example commands:

    # one Glen Shields validation run of a kernel method (shared GPU lock)
    scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
        --config configs/boreas/kernels_gs.toml --methods ours_gpu_tri_k --split validation --no-refine \
        --run-id scale-k-gs-validation-tri_k-nr
    # freeway, all five sets
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh shared env -u PYTHONPATH uv run \
        python -m ellipse_recog.eval.run --config configs/boreas/freeway_gpu.toml --methods ours_gpu_tri_k \
        --no-refine --run-id scale-k-fw-tri-k
    # after-ICP columns with the stored ICP of identical answers
    env -u PYTHONPATH uv run python scripts/study/kernel_refine.py scale-k-fw-tri-k \
        --config configs/boreas/freeway_gpu.toml --donors freeway-tri freeway-tri-fc
    # section-5 table of runs (one row per run with --pooled)
    env -u PYTHONPATH uv run python scripts/study/kernel_report.py scale-k-fw-tri-k --out fw_tri_k.csv

Method options (`[methods.<name>.gpu]` of `ours_gpu`):

| Option | Values | Meaning |
|---|---|---|
| `lookup` | `grid` (frozen), `inplace[:sub=1,fmt=...,proj=...,step=...]` | S1 lookup that tests in place; S7 storage of the map descriptors |
| `map` (quads) | `ours` (frozen, `index.npz`), `engine` | quads read the map tuples of `ours_engine` (its cache) |
| `compact` (triples) | `false` (frozen), `true` | S2: 8-byte candidates, sparse vote table |
| `accept` | `line` (frozen), `nfa` | decision without a line (`core/decision.py`, `decide_nfa`); the triples also take `engine.decision = "nfa"` |

## S1: lookup that tests in place

**What changed.** [src/ellipse_recog/gpu/lookup_inplace.py](../src/ellipse_recog/gpu/lookup_inplace.py),
[src/ellipse_recog/gpu/cuda/lookup_inplace.cu](../src/ellipse_recog/gpu/cuda/lookup_inplace.cu). The unit of work
is a bucket = (probe, cell offset) of the reference grid (`torch_ops.HashGrid`, cells of 2 x radius, 2^D cells per
probe); one warp per bucket. Pass 1 counts the map tuples within the radius (the float32 test of `HashGrid.query`,
same operation order); a prefix sum over the buckets gives each bucket's offset and the number of all pairs;
pass 2 writes only the buckets that start below the cap. So the working memory is 12 bytes per bucket and 8
bytes per kept pair. It does not depend on the examined tuples or on the map size. Five numbers (triples) and
six numbers (quads) use the same kernel.

- The engine's cap keeps the first 400,000 pairs in the order (probe, cell offset, map row). The buckets are in
  this order, so the kept set is the reference set. No later stage depends on the order of the kept pairs
  (checked by the frozen kernels already).
- Map arrays are stored in the layout order; a candidate is (probe << 32 | layout row), 8 bytes, and indexes the
  map tuples directly (no row array).
- Option `sub=1`, cells of 1 x radius: inside each reference cell the map tuples are sorted by sub-cell (one half
  per axis, 2^D sub-cells); a warp reads only the sub-cells whose box lies within the radius + 1 mm. Inside the
  bucket that straddles the cap, the pairs are sorted by the reference row (the original row order of the
  engine's map tuples is the lexicographic order of the sorted object indices, checked at build; otherwise the
  original row is stored, 4 bytes per tuple).
- Every cell and sub-cell box is pruned in float64 with a margin of 1 mm, so rounding never prunes a pair that
  the float32 test keeps.
- The float32 sums follow torch's order, measured on 4 million random vectors: 5 numbers ((s0 + s4) + s2) + (s1
  + s3), 6 numbers ((s0 + s4) + s2) + ((s1 + s5) + s3).
- Count stage: the object grid follows the engine's rule (`core.lookup.object_grid`: dense cells, occupied
  cells only for wide maps). On the freeway the dense grid would hold 164.6 million cells (2.6 GB, growing with
  the map area); the kernels now search the occupied cells (binary search; same cell ids and entry order, so
  the same matches). Glen Shields keeps the dense grid.
- Quads: option `map = "engine"` reads the map tuples of `ours_engine` (its cache), so the quads have the
  candidates of the PyTorch engine (the frozen kernel quads read `index.npz` and test in float64).

**Glue left in libraries** (no compute stage): tensor allocation (torch), `torch.cumsum` over the bucket counts,
`torch.argsort` of the one bucket that straddles the cap (`sub=1` only), one copy of three numbers to the host
(the number of pairs; the frozen kernels also wait once here). The reference grid is built once per map with
torch (`HashGrid`), not per query.

**Equality checks** (`--no-refine`; status and pose of every query):

| Run | Method | Against | Queries | Same status | Largest pose difference |
|---|---|---|---|---|---|
| `scale-k-val-ours_gpu_tri_s1` | triples, cells 2 r | `gpu-tri-val` (frozen kernels) | 523 | 523 | 0 (bit-identical) |
| | | `engine-tri-val` (PyTorch) | 523 | 523 | 3.3e-13 m |
| `scale-k-val-ours_gpu_tri_s1sub` | triples, cells 1 r | `gpu-tri-val` | 523 | 523 | 0 |
| | | `engine-tri-val` | 523 | 523 | 3.3e-13 m |
| `scale-k-val-ours_gpu_quad_s1` | quads, cells 2 r, engine map | `engine-val` (PyTorch) | 523 | 523 | 2.9e-13 m |
| | | `gpu-vote-live-val-k2` (frozen kernels) | 523 | 523 | 9.0e-14 m |
| `scale-k-test-tri-s1sub` | triples, cells 1 r, test split | `gpu-tri-test-{ab,c,de}` | 4,442 | 4,442 (3,818 answered) | 0 (bit-identical) |
| | | `engine-tri-test-{ab,c,de}` | 4,442 | 4,442 | 1.6e-12 m |
| `scale-k-fw-tri-s1sub` | triples, cells 1 r, freeway FA, FB, FC, FE, FN | `freeway-tri`, `freeway-tri-fc` (PyTorch) | 16,647 | 16,647 (7,908 answered) | 4.4e-11 m |
| `scale-k-fw-quad-s1sub` | quads, cells 1 r, engine map, freeway | `freeway-quad`, `freeway-quad-fc` (PyTorch) | 16,647 | 16,647 (7,211 answered) | 3.6e-11 m |

Freeway, `scale-k-fw-tri-s1sub` against the PyTorch runs (same answers; times under load, load average 23-28;
working memory = GPU peak during the engine call - allocated after it):

| Set | n | Found (both) | Wrong | Candidates (all pairs), median | At the cap of 400,000 | Kernels: engine ms median / p95 / max | Kernels: working memory median / max, MB | PyTorch engine (2026-11-16): working memory median / max |
|---|---|---|---|---|---|---|---|---|
| FA | 5,679 | 5,380 (94.7%) | 0 | 672,114 | 78.6% | 5.5 / 11.0 / 29.0 | 152 / 152 | 1.54 / 11.04 GB (all sets) |
| FB | 588 | 555 (94.4%) | 0 | 352,858 | 43.5% | 4.3 / 9.3 / 18.3 | 143 / 152 | |
| FC | 4,955 | 1,963 (39.6%) | 0 | 659,658 | 80.4% | 5.2 / 9.4 / 37.4 | 152 / 152 | largest query 16.0 GB |
| FE (not in map) | 247 | 10 answered, all at the right place | | 722,234 | 85.4% | 5.1 / 9.6 / 14.6 | 152 / 152 | |
| FN (not in map) | 5,178 | 0 answered | | 293,898 | 26.2% | 3.8 / 9.0 / 20.6 | 132 / 152 | |

Map structures on the GPU after the load: 1,125 MB (PyTorch engine 2,926 MB). The working memory is flat at
152 MB: it is set by the buffers sized by the cap (400,000 candidates) and by the query tuples, not by the map.
All pairs within the radius per freeway query (no cap): median 0.62 million, 99th percentile 3.45 million,
largest 10.4 million (sample of 1,257 queries).

Unit tests on a synthetic map (`tests/test_gpu_scale.py`): the same candidate set as the frozen lookup at caps
that cut inside a bucket, for both cell sizes, and the same groups, votes, counts and poses (bit-identical).

## S7: bytes per map triple and the compression of the stored descriptor

**Layouts.** A map triple of the frozen kernels (`ours_gpu_tri_live`) holds three int32 object indices (12 B),
the float32 descriptor in grid order (20 B), the int32 grid row (4 B) and a share of the cell table; the PyTorch
engine holds 89 B (int64 indices, two descriptor copies). The in-place lookup stores the triples in grid order
(no row array) and one descriptor copy. Storage options of the descriptor (`fmt`):

- `f32`: float32 (exact);
- `f16`: float16;
- `fx16`: 16-bit fixed point, one step for all numbers = largest range / 65,000 (0.66 mm on Glen Shields);
- `rel8`: 8 bits relative to the corner of the triple's lookup cell: step = cell / 256 (3.1 mm with cells of
  1 x radius, 6.25 mm with 2 x radius). The grid order gives the high bits for free. (An absolute 8-bit code
  would need a step of 0.31 m for the 80 m range; not run);
- `none`: no stored descriptor; the lookup recomputes it in float64 from the three map objects and rounds it to
  float32. It reproduced the stored float32 value in every test so far (same candidates); a map triple is then
  its three indices;
- 4 numbers (`proj`): an orthonormal projection of the 5 numbers, so every 5-number pair within the radius stays
  a pair (more candidates, none lost): drop one number, or `merge_dz` = (zB - zA + zC - zA) / sqrt(2).

**Glen Shields validation** (523 queries: 414 in map, 109 not in map; cells of 1 x radius unless stated; frozen
line). Found = answered within 2 m and 5 deg before ICP. Candidates = all pairs within the radius, median.
GPU map memory measured with [scripts/study/kernel_map_bytes.py](../scripts/study/kernel_map_bytes.py) (fresh
process; triples, descriptors, cell tables, map objects and the object grid; Glen Shields has the dense object
grid of the engine, 26.6 MB, which dominates the total there).

| Variant | Lookup bytes per triple | Map on GPU, MB (B per triple) | MB per km (6.66 km) | Found of 414 | Wrong | Not-in-map answered of 109 | Candidates, median |
|---|---|---|---|---|---|---|---|
| frozen kernel layout (`gpu-tri-val`) | 36.8 | 235.5 (59.0) | 35.4 | 387 (93.5%) | 0 | 0 | 47,412 |
| in place, f32, cells 2 r | 32.4 | 156.1 (39.1) | 23.4 | 387 | 0 | 0 | 47,412 |
| in place, f32, cells 1 r | 36.8 | 175.0 (43.9) | 26.3 | 387 | 0 | 0 | 47,412 |
| f16 | 26.8 | 134.6 (33.8) | 20.2 | 387 | 0 | 0 | 47,404 |
| fx16 (0.66 mm) | 26.8 | | | 387 | 0 | 0 | 47,412 |
| rel8 (3.1 mm) | 21.8 | 114.7 (28.8) | 17.2 | 387 | 0 | 0 | 47,418 |
| rel8, cells 2 r (6.25 mm) | 17.4 | 96.3 (24.1) | 14.5 | | | | |
| none | 16.8 | 94.8 (23.8) | 14.2 | 387 | 0 | 0 | 47,412 |
| none, cells 2 r | 12.4 | 76.3 (19.1) | 11.5 | | | | |
| 4 numbers f16, drop zC - zA | 20.6 (cells 4D) | | | 386 | 0 | 0 | 255,318 |
| 4 numbers f16, drop zB - zA | | | | 391 | 0 | 0 | 353,435 |
| 4 numbers f16, merge_dz | 20.6 | 108.9 (27.3) | 16.4 | 389 | 0 | 0 | 228,659 |
| 4 numbers f16, drop c_along | | | | 385 | 0 | 0 | 475,941 |
| 4 numbers f16, drop c_across | | | | 378 | 0 | 0 | 986,585 |
| 4 numbers f16, drop L | | | | 372 | 0 | 0 | 1,037,955 |

Runs `scale-k-val-ours_gpu_tri_s7_*`; table `data/work/demos/scale/kernels/s7_val_pooled.csv`. The cell table of
1 x radius costs 4.8 B per triple on Glen Shields (32 sub-cell offsets per occupied cell, 27 triples per cell)
and about 1 B on the freeway (124 triples per cell).

**Freeway** (57.36 km, 34,376,018 map triples, 626,189 map objects; GPU memory after the map load, bench; all
answers identical to the PyTorch runs where checked):

| Layout | Map on GPU, MB | Bytes per map triple (all map structures / triples) | MB per km |
|---|---|---|---|
| PyTorch engine (2026-11-16) | 2,926 | 89.2 | 51.0 |
| frozen kernel layout (`ours_gpu_tri_live` lookup) | 1,746 | 53.3 | 30.4 |
| in place, f32, cells 1 r (S1) | 1,125 | 34.3 | 19.6 |
| chosen: in place, none, cells 2 r (`ours_gpu_tri_k`) | 436 | 13.3 | 7.6 |
| alternative: none, cells 1 r (`ours_gpu_tri_k_sub`) | 470 | 14.3 | 8.2 |
| further variant: none, 8-byte triples (`ours_gpu_tri_k8`) | 307 | 9.4 | 5.4 |

The budget of 10 MB per km holds with the chosen layout (7.6) and with the 8-byte triples (5.4). The 8-byte
triples gave the same answers on the 1,000 freeway bench queries and on all 523 Glen Shields validation queries
(run `scale-k-gs-validation-tri_k8-nr`, bit-identical to `gpu-tri-val`; there 1.4% of the triples go through the
side table). The rest above the
triples is the map objects (float64 positions, the sparse object grid of the count) and the cell table. Engine
time: see the freeway timing tables (the chosen layout costs about 7 ms per query on the freeway).

Reading: every 5-number storage gives the same found, wrong and not-in-map answers; the candidates differ by at
most 6 of 47,412 (pairs at the radius). Four numbers are not enough on their own: the lookup returns 4.8 to 22
times more candidates. Dropping a height difference keeps or raises the found count (386-391), dropping a
horizontal number lowers it (372-385); on a larger map the extra candidates fill the cap sooner. With the
"4 float16" layout the descriptor shrinks from 20 to 8 bytes, but the triple indices (12 B) stay, so the map
shrinks by 1.3 times, not 4 times (lookup part 36.8 to 20.6 B).

## S2: compact candidates and a sparse vote table (triples)

**What changed** (`gpu.compact = true`, needs the in-place lookup; `TripleBackend.run_compact`,
[src/ellipse_recog/gpu/cuda/scale.cu](../src/ellipse_recog/gpu/cuda/scale.cu),
[src/ellipse_recog/gpu/kernels_scale.py](../src/ellipse_recog/gpu/kernels_scale.py)):

- A candidate is 8 bytes: probe << 32 | layout row. The lookup also writes a twin mask in the unused bits 48-53:
  bit o' is set when an earlier ordering o' of the same query triple also hits the same map triple. Such a pair
  comes earlier in the reference order, so it is kept whenever the candidate is kept.
- Per grid (the two shifted vote grids, one after the other): one kernel fits every candidate again (the 4-DoF
  fit of the frozen kernels, same operation order) and writes its bin key, or a sentinel when it fails the
  residual gate or when a twin with the same bin exists (the reference counts distinct (query triple, map
  triple) pairs per bin). The keys are sorted; run lengths over the sorted keys are the votes of the occupied
  bins. This is the reference's vote tensor (same bins, same order), so `torch.topk` sees the same tensor and
  breaks ties the same way.
- The choice of the 8 groups by key (`s2_choose`, the greedy rule of the frozen kernels); members, pooled pairs
  and the regroup test are recomputed from the 8-byte candidates (no per-candidate pose, no bin index, no
  distinct-pair hash table).
- Peak per candidate: the candidate (8 B), the gate flag (4 B), the keys of one grid and their sort (about 32 B).
  `max_candidates = 0` lifts the cap; the member tables, when they must grow, grow to the counted members (not to
  all candidates).
- Glue in libraries: allocation, `torch.sort` (bin keys), `torch.cumsum` (run starts), `torch.topk` (as the
  reference), one `torch.cat` and one copy to the host at the end. The compact pipeline waits for the host once
  per grid (number of bins) besides the lookup.

**Freeway:** the reference triples `ours_gpu_tri_k` (S1 + S7 + S2) give the answers of the PyTorch runs on all
16,647 freeway queries at the frozen cap (step 5). Working memory 81.6 MB at most (S1 alone 152 MB, frozen kernel
layout 404 MB, PyTorch engine up to 16 GB). The memory per candidate of the compact pipeline: about 50 bytes at the
peak (candidate 8, gate flag 4, one grid's keys 8, their sort 16 plus the library's scratch, run starts 12).

**Lifted caps** (variants, off by default): on this map the pairs within the radius per query are 0.62 million
(median), 3.45 million (99th percentile), 10.4 million (largest), so the cap of 4 million cuts 0.6% of the
queries. Bench of 1,000 freeway queries (see the freeway timing tables): cap 4 million 483 answered (frozen cap
470), no cap 481; working memory largest 278 MB (4 million) and 479 MB (no cap). The capped variant's working
memory is bounded by the cap (about 50 B x 4 million = 0.2 GB plus the fixed buffers), independent of the map
size. Without a cap it follows the candidates, which grow with the map (26 times more candidates for 8.2 times
more map between Glen Shields and the freeway; plan section 1): about 0.5 GB at 57 km, so it would exceed 1 GB
at a few hundred km. The full runs of both variants are in step 5.

**Equality checks:** unit tests (three caps, both cell sizes, a map with twin triples); 20 Glen Shields map
queries with 3.5 million candidates (0.55% with a twin mask): identical groups, votes, counts and poses; Glen
Shields validation (`scale-k-val-ours_gpu_tri_s2`, `_cap4m`, `_nocap`): 523 of 523 queries with the same status
and bit-identical poses as `gpu-tri-val` (no Glen Shields query reaches the cap of 400,000, so the three caps
give the same answers there).

## Step 4: the decision without a line in the kernel methods

`gpu.accept = "nfa"` (quads) or `engine.decision = "nfa"` (triples) calls `decide_nfa` of
[src/ellipse_recog/core/decision.py](../src/ellipse_recog/core/decision.py) on the up to 8 groups of the
kernels, with the inputs of the PyTorch engine: group counts, votes and final positions, n = query objects, H =
candidate poses that voted (the fits that pass the residual gate), p = `chance_at` at the top group's position,
`min_tests` = number of map views (one per map keyframe that saw objects: 2,237 on `outbound`, 22,003 on
`freeway`). The chance table (`chance_table` of the map objects, count radius 0.8 m) is computed once per map and
cached in `data/work/demos/scale/kernels/chance/`. No copy of the rule.

The debug files of the kernel methods now hold the groups as `ours_engine` stores them (`group_count`,
`group_votes`, `group_t_cm`, `group_yaw`, `group_t`, `n`, `vote_total`, `best_group`, `accepted`; with `nfa`
also `chance_p`, `log10_nfa`, `count_far`), so both decisions can be applied offline.

Check against the PyTorch run `noline-val` (Glen Shields validation, 523 queries):

| Run | Against | Same status | Answered | Largest pose difference |
|---|---|---|---|---|
| `scale-k-val-ours_gpu_tri_s1sub_noline` | `noline-val`, `ours_engine_tri_noline` | 523 of 523 | 384 and 384 | 3.3e-13 m |
| `scale-k-val-ours_gpu_quad_s1sub_noline` | `noline-val`, `ours_engine_noline` | 523 of 523 | 370 and 370 | 2.9e-13 m |

## Timings on Glen Shields validation (measured under load)

[scripts/study/kernel_bench.py](../scripts/study/kernel_bench.py): every variant in one process, map loaded, 5
warm-up queries, then the 523 validation queries through the back-end only (query objects from the object cache
in, groups and decision out; the runner's `backend_s`), GPU peak per query; answers compared with the first
variant. Exclusive GPU lock, 2026-11-17 20:48, **load average 16.1-17.6 on 16 cores** (other sessions' CPU jobs);
the lead repeats the timing on the idle machine. Output `data/work/demos/scale/kernels/bench_outbound.csv`.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive scripts/gpu/kernel_chain_a.sh

| Variant | Map on GPU, MB | Engine time median / p95 / max, ms | Working memory median / max, MB | Found of 414 | Pose difference to the first row |
|---|---|---|---|---|---|
| frozen triples (`ours_gpu_tri_live`) | 235.1 | 1.27 / 1.56 / 2.00 | 25.3 / 58.8 | 387 | (reference) |
| S1, cells 2 r | 155.9 | 1.39 / 1.65 / 1.81 | 17.3 / 50.8 | 387 | 0 |
| S1, cells 1 r | 173.4 | 1.55 / 1.82 / 4.52 | 17.3 / 50.8 | 387 | 0 |
| S1 + S2 (compact), cells 1 r | 173.4 | 1.51 / 1.81 / 4.92 | 9.4 / 15.8 | 387 | 0 |
| S7 f16 | 133.5 | 1.50 / 1.78 / 5.60 | 17.3 / 50.8 | 387 | 2.6 cm |
| S7 rel8 | 113.6 | 1.69 / 2.00 / 4.72 | 17.3 / 50.8 | 387 | 1.1 cm |
| S7 rel8, cells 2 r | 96.0 | 1.50 / 1.75 / 2.00 | 17.3 / 50.8 | 387 | 1.1 cm |
| S7 none | 93.7 | 2.10 / 2.70 / 5.36 | 17.3 / 50.8 | 387 | 0 |
| S7 none, cells 2 r | 76.1 | 2.08 / 3.31 / 6.45 | 17.3 / 50.8 | 387 | 0 |
| S7 4 numbers f16, merge_dz | 108.7 | 1.73 / 2.07 / 6.07 | 50.4 / 84.9 | 389 | 8.0 cm (4 queries change status) |
| frozen quads (`ours_gpu_vote_live`) | 219.9 | 1.66 / 1.91 / 4.00 | 12.6 / 43.2 | | (reference) |
| quads S1, cells 2 r, engine map | 131.4 | 1.93 / 2.36 / 5.48 | 31.2 / 43.2 | | |
| quads S1, cells 1 r, engine map | 213.8 | 2.09 / 2.54 / 4.68 | 31.2 / 43.2 | | |

On Glen Shields the queries are small (45,003 candidates median), so the in-place lookup (two passes, one wait
for the host, a prefix sum) is not faster than the frozen one; it bounds the working memory. Glen Shields does
not show the gain of the 1 x radius cells (few triples per cell); the freeway does (next sections).

**S7 choice** (rule fixed before the freeway runs, from Glen Shields validation only): every 5-number storage
gives the same found, wrong and not-in-map answers; take the smallest map, `fmt=none` with cells of 2 x radius
(12.4 B per triple in the lookup structure on Glen Shields, against 36.8 B in the frozen layout). Its answers are
exact by construction: the kernel recomputes the descriptor with numpy's operations in float64 (square, sum,
square root, the same products; no fused multiply-add), so the float32 value equals the stored one. Cost: +0.7 ms
median per query on Glen Shields. The freeway times are reported but choose nothing. The 4-number descriptors are
not taken (4.8-22 times more candidates).

The reference methods of step 5 are `ours_gpu_tri_k` (lookup `inplace:fmt=none`, `compact = true`), with
`_noline`, `_cap4m`, `_nocap`; quads `ours_gpu_quad_k` (lookup `inplace:sub=1`, engine map) and `_noline`
([scripts/gpu/kernel_chosen_methods.py](../scripts/gpu/kernel_chosen_methods.py) writes them into both configs).

## Timings on the freeway (measured under load)

Same bench, 1,000 freeway queries (200 per set FA, FB, FC, FE, FN, evenly spaced), exclusive GPU lock,
2026-11-17 21:11-21:12, **load average 20-28**. Output `data/work/demos/scale/kernels/bench_freeway.csv`.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/tools/gpu_lock.sh exclusive scripts/gpu/kernel_chain_a2.sh

| Variant | Map on GPU, MB (MB per km, 57.36 km) | Build s / peak GB | Engine ms median / p95 / max | Working memory median / max, MB | Answers |
|---|---|---|---|---|---|
| frozen kernel triples (`ours_gpu_tri_frozen`, lookup writes all pairs) | 1,746 (30.4) | 5.0 / 4.3 | 2.36 / 3.95 / 9.63 | 185 / 404 | 470 answered of 1,000 |
| S1, cells 1 r (`ours_gpu_tri_s1sub`) | 1,125 (19.6) | 12.5 / 5.0 | 2.21 / 3.13 / 12.2 | 152 / 152 | identical |
| S1 + S2 (`ours_gpu_tri_s2`) | 1,125 (19.6) | 9.9 / 5.0 | 2.73 / 3.57 / 6.82 | 81.5 / 81.6 | identical |
| chosen: S1 + S2 + S7 none, cells 2 r (`ours_gpu_tri_k`) | 436 (7.6) | 7.0 / 4.5 | 10.4 / 19.8 / 32.0 | 81.5 / 81.6 | identical |
| frozen kernel quads (`ours_gpu_quad_frozen`, `index.npz`) | 1,594 (27.8) | 1.6 / 1.8 | 2.45 / 3.22 / 5.09 | 73.2 / 139.6 | 422 answered |
| quads S1, cells 1 r, engine map (`ours_gpu_quad_s1sub`) | 1,155 (20.1) | 3.3 / 2.9 | 2.31 / 2.97 / 3.58 | 73.2 / 138.7 | identical (pose 1.5e-11 m) |

The bench times are the back-end alone on a free GPU; the runner's `backend_s` in the runs is 2-3 times larger
(the GPU is shared with other sessions there, and the runner adds its own work).

**The cost of the chosen storage on the freeway.** Without a stored descriptor the lookup reads the three map
objects of every examined triple. With cells of 2 x radius it examines many triples per probe, so the engine
time rises from 2.7 to 10.4 ms (median) on the freeway, although Glen Shields showed only +0.7 ms (its cells are
nearly empty). The choice stays (rule: Glen Shields only); the cells of 1 x radius examine far fewer triples (next
rows).

Second hold, 21:13-21:31 (it waited for the shared jobs), load average 15-24, same 1,000 queries; answers compared
with `ours_gpu_tri_k` (first row):

| Variant | Map on GPU, MB (MB per km) | Engine ms median / p95 / max | Working memory median / max, MB | Answered of 1,000 | Status changes |
|---|---|---|---|---|---|
| chosen `ours_gpu_tri_k` (none, cells 2 r) | 436 (7.6) | 9.72 / 19.0 / 31.6 | 81.5 / 81.6 | 470 | (reference) |
| further variant `ours_gpu_tri_k8`: 8-byte map triples | 307 (5.4) | 10.1 / 19.6 / 31.5 | 81.5 / 81.6 | 470 | 0 (pose difference 0) |
| alternative `ours_gpu_tri_k_sub` (none, cells 1 r) | 470 (8.2) | 5.95 / 11.3 / 17.7 | 81.5 / 81.6 | 470 | 0 |
| cap 4 million, f32 cells 1 r (`ours_gpu_tri_s2_cap4m`) | 1,125 (19.6) | 2.98 / 7.84 / 11.4 | 82.7 / 278 | 483 | 29 |
| no cap, f32 cells 1 r (`ours_gpu_tri_s2_nocap`) | 1,125 (19.6) | 2.86 / 7.64 / 17.2 | 82.7 / 479 | 481 | 31 |
| cap 4 million, chosen storage (`ours_gpu_tri_k_cap4m`) | 436 (7.6) | 10.9 / 31.9 / 49.7 | 82.7 / 278 | 483 | 29 |
| no cap, chosen storage (`ours_gpu_tri_k_nocap`) | 436 (7.6) | 10.7 / 31.7 / 66.8 | 82.7 / 479 | 481 | 31 |

The quads bench rows are in the first table. Whether the extra answers of the lifted caps are right is in the
full runs (step 5).

## Step 5: reference runs on kernels (table of section 5 of the plan)

Methods: triples `ours_gpu_tri_k` (in-place lookup, no stored descriptor, cells 2 x radius, compact pipeline;
S1 + S7 + S2), quads `ours_gpu_quad_k` (in-place lookup, cells 1 x radius, engine map; S1); (a) the frozen line,
(b) the decision without a line (`_noline`). Runs with `--no-refine`; the after-ICP columns come from
[scripts/study/kernel_refine.py](../scripts/study/kernel_refine.py) (the stored result of the common ICP for every
answer whose pose equals a donor's within 1e-6 m, a new ICP for the rest). Found = answered and within 2 m and 5
deg; after ICP = still within 2 m and 5 deg after the common ICP; wrong = answered in map and more than 15 m off
(near = the rest that is not found). Times are the runner's `backend_s` under load (load average in the run logs,
`data/work/demos/scale/kernels/logs/`); the bench tables above give the back-end alone on a free GPU.

### Freeway (57.36 km map; 16,647 queries)

| Method | Set | n | Found before ICP | After ICP: found / near / wrong place | Not-in-map answered | Candidates median (at the cap) | Engine ms median / p95 / max | Working memory median / max, MB | Map on GPU MB (MB per km) |
|---|---|---|---|---|---|---|---|---|---|
| triples (a) line `scale-k-fw-tri-k` | FA | 5,679 | 5,380 (94.7%) | 5,380 / 0 / 0 | | 672k (78.6%) | 14.1 / 23.0 / 46.3 | 81.5 / 81.6 | 436 (7.6) |
| | FB | 588 | 555 (94.4%) | 555 / 0 / 0 | | 353k (43.5%) | 12.9 / 22.3 / 41.3 | 80.9 / 81.5 | |
| | FC | 4,955 | 1,963 (39.6%) | 1,843 / 88 / 32 | | 660k (80.4%) | 13.2 / 20.9 / 37.2 | 81.5 / 81.6 | |
| | FE | 247 | | | 10 (all at the right place; 5 stay after ICP) | 722k (85.4%) | 13.9 / 24.6 / 32.9 | 81.5 / 81.5 | |
| | FN | 5,178 | | | 0 | 294k (26.2%) | 12.7 / 19.9 / 37.0 | 80.3 / 81.7 | |

| triples (b) no line `scale-k-fw-tri-k-noline` | FA | 5,679 | 5,372 (94.6%) + 1 near (2.08 m) | 5,373 / 0 / 0 | | 672k (78.6%) | 14.1 / 23.5 / 44.4 | 81.5 / 81.6 | 436 (7.6) |
| | FB | 588 | 553 (94.0%) + 1 near (2.10 m) | 554 / 0 / 0 | | 353k (43.5%) | 13.3 / 23.4 / 42.8 | 80.9 / 81.5 | |
| | FC | 4,955 | 2,052 (41.4%) | 1,932 / 87 / 33 | | 660k (80.4%) | 13.3 / 21.3 / 38.7 | 81.5 / 81.6 | |
| | FE | 247 | | | 23 (all at the right place; 9 stay after ICP) | 722k (85.4%) | 14.4 / 25.2 / 36.5 | 81.5 / 81.5 | |
| | FN | 5,178 | | | 28 (all at the right place: Glen Shields frames 50-102 m from the freeway; 1 stays after ICP) | 294k (26.2%) | 13.8 / 22.2 / 39.0 | 80.3 / 81.7 | |

| quads (a) line `scale-k-fw-quad-s1sub` (= `ours_gpu_quad_k`) | FA | 5,679 | 5,209 (91.7%) | 5,209 / 0 / 0 | | 155k (7.3%) | 5.7 / 9.9 / 23.7 | 77.8 / 138.7 | 1,155 (20.1) |
| | FB | 588 | 532 (90.5%) | 532 / 0 / 0 | | 105k (2.7%) | 5.4 / 9.6 / 19.0 | 65.4 / 138.7 | |
| | FC | 4,955 | 1,459 (29.4%) | 1,353 / 79 / 27 | | 152k (10.7%) | 4.9 / 9.2 / 16.3 | 77.1 / 138.7 | |
| | FE | 247 | | | 11 (all at the right place; 6 stay after ICP) | 124k (7.7%) | 5.0 / 9.3 / 14.3 | 70.3 / 138.7 | |
| | FN | 5,178 | | | 0 | 139k (5.1%) | 5.5 / 9.4 / 17.4 | 74.0 / 138.7 | |
| quads (b) no line `scale-k-fw-quad-k-noline` | FA | 5,679 | 5,234 (92.2%) | 5,234 / 0 / 0 | | 155k (7.3%) | 5.8 / 10.8 / 34.6 | 77.8 / 138.7 | 1,155 (20.1) |
| | FB | 588 | 537 (91.3%) | 537 / 0 / 0 | | 105k (2.7%) | 5.4 / 9.2 / 15.6 | 65.4 / 138.7 | |
| | FC | 4,955 | 1,660 (33.5%) + 11 near | 1,537 / 96 / 38 | | 152k (10.7%) | 5.0 / 9.0 / 21.3 | 77.1 / 138.7 | |
| | FE | 247 | | | 20 (19 at the right place, 1 within 15 m; 10 stay after ICP) | 124k (7.7%) | 4.2 / 8.8 / 14.6 | 70.3 / 138.7 | |
| | FN | 5,178 | | | 10 (9 at the right place, 1 within 15 m; 1 stays after ICP) | 139k (5.1%) | 5.9 / 9.3 / 33.7 | 74.0 / 138.7 | |

Quads: (a) equals the PyTorch runs `freeway-quad` and `freeway-quad-fc` on all 16,647 queries (3.6e-11 m); (b)
answers FA 5,234, FB 537, FC 1,671, FE 20, FN 10, the counts of the lead's offline table with the map-view floor;
no answer at a wrong place before ICP (11 FC and 2 not-in-map answers are 2-15 m off). After-ICP columns: (a) all
7,211 copied, (b) 7,182 copied and 290 computed.

Triples, (a): no wrong answer before ICP (0 near, 0 wrong place in every set); same answers as the PyTorch runs
`freeway-tri` and `freeway-tri-fc` for all 16,647 queries (largest pose difference 4.4e-11 m), so S2 and the S7
storage are exact on the freeway too. (b): the answered counts equal the lead's offline table of the stored
PyTorch groups (FA 5,373, FB 554, FC 2,052, FE 23, FN 28); 2 of the new answers are 2.08 and 2.10 m from the truth
(near, not wrong place; the common ICP brings both within 2 m). The decision itself adds no wrong answer; the
common ICP moves 33 correct FC answers to a wrong place (beyond 30 m from the map; known, log of 2026-11-17).
After-ICP columns: 7,812 copied from the PyTorch runs (identical poses), 218 computed.

### Glen Shields test (4,442 queries: A 382, B 318, B2 318, C 1,529, D 1,280 in map; E 615 not in map)

Found before ICP (after ICP within 2 m and 5 deg); no near or wrong-place answer before or after ICP in any row;
0 of 615 not-in-map queries answered. Times: runner, under load (load average 10-28).

| Method | A | B | B2 | C | D | All in map (3,827) | Candidates median | Engine ms median / p95 / max | Working MB median / max |
|---|---|---|---|---|---|---|---|---|---|
| triples (a) line `scale-k-gs-test-tri_k-nr` | 382 (382) | 318 (318) | 318 (318) | 1,527 (1,522) | 1,273 (1,273) | 3,818 (3,813), 99.8% | 19k-37k | 3.0-4.4 / 13.1 / 25.0 | 9.3 / 21.9 |
| triples (b) no line `..._tri_k_noline-nr` | 382 (382) | 318 (318) | 318 (318) | 1,523 (1,518) | 1,275 (1,275) | 3,816 (3,811), 99.7% | 19k-37k | 2.6-3.0 / 4.3 / 10.4 | 9.3 / 21.9 |
| quads (a) line `..._quad_k-nr` | 382 (382) | 318 (318) | 313 (313) | 1,487 (1,482) | 1,212 (1,212) | 3,712 (3,707), 97.0% | 4k-20k | 1.7-3.3 / 3.9 / 7.8 | 31.2 / 37.5 |
| quads (b) no line `..._quad_k_noline-nr` | 382 (382) | 318 (318) | 313 (313) | 1,483 (1,478) | 1,219 (1,219) | 3,715 (3,710), 97.1% | 4k-20k | 2.3-3.0 / 6.0 / 9.0 | 31.2 / 37.5 |

Identity: (a) triples bit-identical to `gpu-tri-test-{ab,c,de}` (frozen kernels; the chosen S7 storage and S2
applied once to the test split); (b) triples: the counts of the lead's offline table (A 382, B 318, B2 318, C 1,523,
D 1,275, E 0); (a) quads identical to `vote-test-{ab,c,de}` (`ours_vote`, PyTorch; 1.7e-12 m) and
`gpu-vote4-test-*` (frozen kernel quads). After-ICP columns copied from those runs (3 answers of the triples (b)
and 10 of the quads (b) computed). The quads without a line have no stored reference on the test split (the
lead's offline table has the triples only); 0 wrong, 0 of 615 not in map answered.

## Step 6: S3 analysis (hierarchical vote table; offline, no build)

[scripts/study/kernel_s3.py](../scripts/study/kernel_s3.py), on the vote keys of the S2 pipeline without a cap
(`ours_gpu_tri_s2_nocap`; the vote keys do not depend on the storage of the map descriptors), 150 queries per set
FA, FB, FC (evenly spaced). Per query: the candidate poses that pass the residual gate, their fine bins (3 m, 3 m,
3 m, 10 deg; two grids shifted by half a bin, as the frozen votes) and coarse cells of C = 6, 12, 24 m in x and y
and 20 deg in heading (z not split). Each coarse grid is shifted with its fine grid, so a fine bin lies in exactly
one coarse cell of its grid and cannot have more distinct-pair votes than that cell; counts are distinct (query
triple, map triple) pairs, as the frozen votes.

- Exact rule, per grid: refine coarse cells from the largest count down; stop when the K-th largest fine count
  found is at least the count of the next coarse cell. K = 32 is what the group choice reads (the 4 x 8 largest
  bins of each grid), so the chosen groups equal those of the flat table; K = 8 is shown for comparison (it does
  not guarantee the same groups). Reported: the share of the candidates that lie in the refined coarse cells
  (the larger of the two grids), median and 90th percentile, and its inverse (reduction).
- Fixed "top K cells" rule: the rank (by count) of the coarse cell that holds the correct group, i.e. a chosen
  group within 2 m and 5 deg of the true pose (the analysis reads the truth; the method does not). The group is
  lost if the rank is above K.

Smoke test on Glen Shields validation (8 queries of sets A and C): the exact rule (K = 32) refines 2.1% (6 m),
6.3% (12 m) and 31% (24 m) of the candidates (median); no correct group outside the 2 largest coarse cells.

**Freeway results** (450 queries, 2026-11-17 22:20-22:49; `data/work/demos/scale/kernels/s3_queries.csv`,
`s3_summary.csv`). Candidates passing the gate per query, median: FA 669k, FB 340k, FC 639k; largest 7.2 million.
A correct group exists in 144 of 150 FA, 143 of 150 FB and 76 of 150 FC queries (always the top group).

Exact rule, share of the candidates in the refined coarse cells, median / 90th percentile / largest over the 450
queries (both grids, the larger share), and the median reduction:

| Coarse cell | K = 32 (same groups as the flat table) | Reduction, median | K = 8 | Coarse cells refined, median (K = 32) |
|---|---|---|---|---|
| 6 m, 20 deg | 0.4% / 1.3% / 11.7% | 226-330 times (per set) | 0.2% / 0.5% / 8.8% | 216 |
| 12 m, 20 deg | 3.2% / 14.6% / 40.3% | 21-54 times | 1.5% / 9.7% / 35.6% | 1,940 |
| 24 m, 20 deg | 23.9% / 49.5% / 77.3% | 3.5-6.6 times | 17.0% / 42.2% / 73.3% | 11,316 |

Fixed "top K cells" rule (6 m cells; correct groups lost of those that exist):

| Set | Correct groups | top 1 | top 2 | top 4 | top 8 | top 16 | top 32 | top 64 |
|---|---|---|---|---|---|---|---|---|
| FA | 144 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| FB | 143 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| FC | 76 | 16 | 12 | 10 | 6 | 2 | 1 | 1 |

With 12 m cells top 64 still loses 6 of 76 FC groups, with 24 m cells 22 of 76 (and 4 of 144 FA, 4 of 143 FB).

Reading:
- Small coarse cells work best: a large cell collects the false votes of a large area, so its count bounds its
  fine bins loosely and the exact rule must open many cells. At 6 m the exact rule reads 0.4% of the candidates
  (median) in fine bins; the plan's threshold (at least 5 times fewer with no lost group) is met at 6 m and 12 m
  (worst query 8.5 and 2.5 times).
- A fixed top-K rule loses true groups exactly where they are weak (FC, 15-50 m from the map), as the plan feared:
  16 of 76 with the single best cell, still 1 with 64 cells. Only the exact rule is safe.
- What level 0 costs: every candidate still needs its coarse key and a distinct-pair count per coarse cell (a sort
  of all candidates, about 16 bytes each). S3 saves the fine keys, their sort and the recomputed fits of the 99.6%
  of the candidates outside the refined cells. With S2 at the frozen cap the vote stage is already 82 MB; S3 pays
  only when the cap is lifted on maps far larger than 57 km. Not built tonight.

### Glen Shields validation (6.66 km map; 523 queries)

Found before ICP (after ICP within 2 m and 5 deg) per set; E is not in the map (answered). No wrong answer (near or
wrong place) before or after ICP in any row. Candidates: no Glen Shields query reaches the cap. Times: runner,
under load (load average 30-52). Map on the GPU from the bench: triples `k` 76 MB (11.4 MB per km; 26.6 MB of it is
the dense object grid of this small map), quads `k` 214 MB.

| Method | A (69) | B (21) | B2 (21) | C (217) | D (86) | All in map (414) | E answered (109) | Candidates median | Engine ms median / p95 / max | Working MB median / max |
|---|---|---|---|---|---|---|---|---|---|---|
| triples (a) line `scale-k-gs-validation-tri_k-nr` | 69 (69) | 21 (21) | 21 (21) | 203 (194) | 73 (73) | 387 (378), 93.5% | 0 | 36k-57k | 4.0-4.7 / 9.3 / 18.9 | 9.4 / 16.4 |
| triples (b) no line `..._tri_k_noline-nr` | 68 (68) | 21 (21) | 21 (21) | 200 (193) | 74 (74) | 384 (377), 92.8% | 0 | as (a) | 3.4-4.7 / 13.6 / 21.2 | 9.4 / 16.4 |
| quads (a) line `..._quad_k-nr` | 68 (68) | 21 (21) | 21 (21) | 187 (183) | 71 (71) | 368 (364), 88.9% | 0 | 7k-41k | 3.4-4.3 / 14.9 / 25.2 | 31.2 / 43.2 |
| quads (b) no line `..._quad_k_noline-nr` | 66 (66) | 21 (21) | 21 (21) | 191 (187) | 71 (71) | 370 (366), 89.4% | 0 | as (a) | 3.0-6.3 / 12.4 / 18.3 | 31.2 / 43.2 |

Identity: (a) triples equal `gpu-tri-val` (bit-identical) and `engine-tri-val`; (b) triples equal
`noline-val:ours_engine_tri_noline` (523 of 523, 3.3e-13 m); (a) quads equal `engine-val` (2.9e-13 m); (b) quads
equal `noline-val:ours_engine_noline` (2.9e-13 m). All after-ICP columns copied from those runs (identical poses).

## Not done, not verified, caveats

- Times are measured under load (load average 15-56 on 16 cores); the lead repeats them on the idle machine. The
  bench commands are given above. Memory numbers and answer identity do not depend on the load.
- Quads: S1 only (in-place lookup, engine map). The compact pipeline (S2) and the storage options (S7) exist for the
  triples only; the six-number ablation of the quads was not run.
- The 4-number descriptors were run with float16 only (rel8 4-number variant built and smoke-tested on 10 queries).
- S3: analysis only (by the plan), no hierarchical table built.
- The no-cap variant keeps all candidates of a query (8 B each plus about 40 B in the vote stage at the peak): its
  working memory grows with the candidates and so with the map (0.48 GB at most on 1,000 freeway queries); only
  the capped variants meet "independent of the map size".
- Library glue left in the query path of the kernel methods: tensor allocation (torch), `torch.cumsum` (bucket
  offsets, run starts), `torch.sort` (bin keys; the one straddling bucket with 1 x radius cells), `torch.topk`
  (kept for the reference's tie order), `torch.cat` and one copy to the host for the result. The frozen kernel
  methods use the same kinds of glue. The reference grid of the lookup is built once per map with torch.
- The 8-byte map triples need an order of the map objects along the drive (first map keyframe that saw an object);
  with another order more triples fall into the side table (98.6% fit on Glen Shields, 100% on the freeway).

### Lifted cap (variant, not frozen): freeway, cap 4 million

Run `scale-k-fw-tri-k-cap4m` (`ours_gpu_tri_k_cap4m`: the reference triples with `max_candidates = 4000000`,
frozen line), all 16,647 freeway queries, `--no-refine` (no ICP columns: the poses differ from the stored runs).
Under load (load average about 29).

| Set | n | Found before ICP (frozen cap) | Wrong place | Not-in-map answered | Candidates median (at the 4M cap) | Engine ms median / p95 / max | Working memory median / max, MB |
|---|---|---|---|---|---|---|---|
| FA | 5,679 | 5,509, 97.0% (5,380, 94.7%) | 0 | | 672k (1.2%) | 15.6 / 33.2 / 111.4 | 84.6 / 349.9 |
| FB | 588 | 560, 95.2% (555, 94.4%) | 0 | | 353k (3.9%) | 11.9 / 39.7 / 65.8 | 80.9 / 276.4 |
| FC | 4,955 | 2,172, 43.8% (1,963, 39.6%) | **1** | | 660k (0.4%) | 13.8 / 29.5 / 57.6 | 84.5 / 277.9 |
| FE | 247 | | | 13, all at the right place (10) | 722k (0.8%) | 14.1 / 39.6 / 53.0 | 85.2 / 276.0 |
| FN | 5,178 | | | 0 (0) | 294k (0.1%) | 9.9 / 24.2 / 53.5 | 80.3 / 277.1 |

**The wrong answer:** FC query `4f2b5e4efc7b677e` (2.0 million candidates) is answered 3,158 m and 167 deg off:
its best group counts 49 matches against the line threshold of 47.1 (24 + 0.13 x 178 objects); the next groups
count 15, 14, 8. The decision without a line accepts it too (49 >= 3 x 15, and the bound holds). Applied offline to
the groups of this run ([scripts/study/kernel_decision_offline.py](../scripts/study/kernel_decision_offline.py)),
the decision without a line answers FA 5,464, FB 557, FC 2,177 (1 wrong, this query), FE 27, FN 27 (all at the
right place). At the frozen cap this query is not answered by either rule. So more candidates bring more found
answers (+129 FA, +5 FB, +209 FC) and, on the full freeway, one wrong answer that neither acceptance rule stops;
the rules were set at the frozen cap. Not analysed further tonight.

### Lifted cap (variant, not frozen): freeway, no cap

Run `scale-k-fw-tri-k-nocap` (`ours_gpu_tri_k_nocap`: `max_candidates = 0`, frozen line), all 16,647 freeway
queries, `--no-refine`, under load (about 16-29).

| Set | n | Found before ICP (frozen cap) | Wrong place | Not-in-map answered | Candidates median | Engine ms median / p95 / max | Working memory median / max, MB |
|---|---|---|---|---|---|---|---|
| FA | 5,679 | 5,505, 96.9% (5,380) | 0 | | 672k | 16.6 / 35.0 / 137.0 | 84.6 / 667.6 |
| FB | 588 | 558, 94.9% (555) | 0 | | 353k | 13.3 / 42.9 / 69.6 | 80.9 / 478.6 |
| FC | 4,955 | 2,170, 43.8% (1,963) | **1** (the same query as with the 4M cap) | | 660k | 15.3 / 31.5 / 76.7 | 84.5 / 483.6 |
| FE | 247 | | | 13, all at the right place | 722k | 16.5 / 40.5 / 66.5 | 85.2 / 363.3 |
| FN | 5,178 | | | 0 | 294k | 12.5 / 26.4 / 61.3 | 80.3 / 407.1 |

The decision without a line applied offline to its groups: FA 5,457, FB 552, FC 2,176 (1 wrong, the same query),
FE 27, FN 27 answered. Removing the cap entirely adds nothing over 4 million on this map (FA 5,505 against 5,509;
the order of the candidates changes which groups win in a few queries) and raises the largest working memory from
350 to 668 MB.

## Local term (variant, designed after the cap-4M wrong answer on the freeway)

**Label:** this term was designed by the lead on a freeway failure (FC query `4f2b5e4efc7b677e`, cap 4 million).
Glen Shields validation has no wrong answer to test it on, so it is a variant and not a frozen choice.

Rule (lead, [src/ellipse_recog/core/decision.py](../src/ellipse_recog/core/decision.py), `log10_local`,
`NFA_SHIFTS`; commit 9539876): the bound of the decision without a line gets one more test per shifted pose of the
top group: 32 horizontal shifts of 6-18 m at the same heading; for each, the unique-match count c_s of the query at
the top group's pooled pose moved by the shift (count radius, the rule of the group count); the term
sum_s P(Binomial(n, c_s / n) >= k) is added to the bound. Cause of the wrong answer (lead): a dense band of low map
objects along the road matches 40-52 of 178 query objects at every pose aligned with the band; the chance table
(random rotations) gives p = 0.11 there.

Kernel version: `gpu.nfa_local = true` (quads) or `engine.extra.nfa_local = true` (triples, with `decision = "nfa"`);
the 32 counts come from a new kernel `shift_counts` in
[src/ellipse_recog/gpu/cuda/triples.cu](../src/ellipse_recog/gpu/cuda/triples.cu) (one block per shifted pose, the
float32 match code of the frozen count kernel `group_solve3`) and are passed to `decide_nfa(..., shift_counts=...)`;
no copy of the rule. The debug files hold `log10_local` and `shift_max`. Methods `ours_gpu_tri_k_noline_local`,
`ours_gpu_tri_k_cap4m_noline_local`, `ours_gpu_quad_k_noline_local` in both configs.

Offline first (the lead's [scripts/study/shift_contrast.py](../scripts/study/shift_contrast.py) on the groups of
`scale-k-fw-tri-k-nocap`; counts at the final pose, an approximation): the local term refuses the wrong answer and
keeps all 8,236 right answers of the decision without a line (FA 5,456, FB 551, FC 2,175, FE 27, FN 27; FA and FB
keep 1 near answer each).

Kernel runs with the local term, Glen Shields validation (523 queries; `--no-refine`):

| Run | Answered | Wrong | Against |
|---|---|---|---|
| `scale-k-gs-validation-tri_k_noline_local-nr` | 384 | 0 | the same status as `noline-local-val:ours_engine_tri_noline_local` (523 of 523, 3.3e-13 m) and as the kernels without the term (0 answers lost) |
| `scale-k-gs-validation-tri_k_cap4m_noline_local-nr` | 384 | 0 | the same as without the cap (no Glen Shields query reaches it) |
| `scale-k-gs-validation-quad_k_noline_local-nr` | 370 | 0 | the same status as `noline-local-val:ours_engine_noline_local` (2.9e-13 m) and as the kernels without the term |

On Glen Shields validation the term refuses nothing (median log10 of the term -36, largest +1.0; largest shifted
count 60 against top counts of 40-150), so it cannot be tested there; it was designed on the freeway failure.
Unit test (`tests/test_gpu_scale.py::test_shift_counts_match_engine`): all 32 kernel counts equal the engine's
`match_objects` counts at the same poses, and `log10_local`, `shift_max` and the decision equal the engine's.

Freeway, all 16,647 queries, `--no-refine`, under load (load average 7-21):

| Run | Set | n | Found (near) | Wrong place | Not-in-map answered | Engine ms median / p95 / max | Working MB median / max |
|---|---|---|---|---|---|---|---|
| `scale-k-fw-tri-k-cap4m-noline-local` (cap 4M, no line, local term) | FA | 5,679 | 5,463, 96.2% (1) | 0 | | 15.5 / 34.4 / 113.3 | 84.6 / 349.9 |
| | FB | 588 | 555, 94.4% (1) | 0 | | 13.4 / 43.9 / 72.6 | 80.9 / 276.4 |
| | FC | 4,955 | 2,176, 43.9% (0) | **0** | | 14.9 / 31.5 / 65.6 | 84.5 / 277.9 |
| | FE | 247 | | | 27, all at the right place | 15.7 / 43.7 / 58.9 | 85.2 / 276.0 |
| | FN | 5,178 | | | 27, all at the right place | 13.0 / 27.8 / 61.1 | 80.3 / 277.1 |

Against the same groups without the term (cap 4M, decision without a line, offline: FA 5,464, FB 557, FC 2,177
with 1 wrong, FE 27, FN 27 answered): the term refuses the wrong FC answer, keeps all FA, FC, FE and FN answers
and answers one FB query less. The time of the term (32 counts of the top group) is not measurable in the runner
under load (FA median 15.5 ms against 15.6 ms with the line at the same cap).

| `scale-k-fw-tri-k-noline-local` (frozen cap, no line, local term) | FA | 5,679 | 5,372 (1) | 0 | | 14.4 / 24.6 / 46.5 | 81.6 max |
| | FB | 588 | 552 (1) | 0 | | 13.4 / 23.1 / 43.6 | |
| | FC | 4,955 | 2,052 (0) | 0 | | 13.8 / 23.0 / 38.1 | |
| | FE | 247 | | | 23, all at the right place | 14.6 / 26.5 / 32.6 | |
| | FN | 5,178 | | | 28, all at the right place | 13.1 / 22.7 / 40.2 | |

At the frozen cap the term refuses one right FB answer (553 to 552 found) and nothing else (the decision without a
line alone: FA 5,372 + 1 near, FB 553 + 1 near, FC 2,052, FE 23, FN 28). Not finished when this agent stopped
(02:20; queued, shared lock): the quads with the term on the freeway (`scale-k-fw-quad-k-noline-local`), the
combined variant on Glen Shields test (`scale-k-gs-test-tri_comb-nr`) and on the freeway (`scale-k-fw-tri-comb`);
scripts `scripts/gpu/kernel_local_chain.sh`, `scripts/gpu/kernel_comb_chain.sh`.

## Combined variant (every part chosen on Glen Shields validation or exact)

`ours_gpu_tri_comb` (both configs): the reference triples (S1 lookup in place, S7 no stored descriptor, S2 compact
pipeline: exact), the stop list of the map agent (`map_select = {rule = "cap_random", drop = 0.2}`, chosen by the
map agent on Glen Shields validation with a rule fixed before the results), cap 4 million (S2 variant; on Glen
Shields validation no query reaches either cap), the decision without a line (user's decision) with the local term
(variant; designed after the freeway failure, refuses 3 of 3 wrong-place answers on 13 rows of Glen Shields
validation in the submap agent's runs, per the lead).

The kernel method reads the selected map triples of `ours_engine` through `ours_engine.engine_cache_path`
(`map_select` is part of the cache name only when set; the frozen names are unchanged). Identity check of the stop
list alone: `ours_gpu_tri_k_stop` (line, `scale-k-gs-validation-tri_k_stop-nr`) against the map agent's PyTorch
run `scale-m-stop-rand-val` (`tri_stop_rand20`): the same status for 523 of 523 queries, 386 answered (all found,
0 wrong), largest pose difference 3.3e-13 m.

Runs queued at 01:30 (shared lock; the GPU was held by other agents' exclusive jobs): Glen Shields validation
`scale-k-gs-validation-tri_k_stop-nr`, `scale-k-gs-validation-tri_comb-nr`, test `scale-k-gs-test-tri_comb-nr`,
freeway `scale-k-fw-tri-comb` (after the local-term freeway runs). Results below when they exist.

Glen Shields validation, `scale-k-gs-validation-tri_comb-nr` (523 queries, `--no-refine`, under load):

| Set | A (69) | B (21) | B2 (21) | C (217) | D (86) | All in map (414) | E answered (109) | Candidates median | Engine ms median / p95 / max | Working MB median / max | Map on GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| combined | 68 | 21 | 21 | 207 | 74 | 391 (94.4%), 0 near, 0 wrong | 0 | 29k-32k | 5.8 / 16.1 / 20.7 | 9.2 / 9.7 | 66.7 MB |
| reference triples, line (for comparison) | 69 | 21 | 21 | 203 | 73 | 387 (93.5%) | 0 | 36k-57k | | | 76 MB |

### Freeway and Glen Shields test of the combined variant, and the quads with the local term (added by the lead, 02:40)

The kernels agent stopped before these runs ended; its detached scripts finished them. Counts by the lead from the
result files (found = status ok and within 2 m and 5 deg before ICP; near = 2-15 m; `--no-refine`; times under load,
load average about 20).

`scale-k-fw-tri-comb` (`ours_gpu_tri_comb`, all 16,647 freeway queries); in brackets the frozen method (PyTorch
runs `freeway-tri`, `freeway-tri-fc`, line):

| Set | n | Found | Near | Wrong place | Engine ms median / p95 / max | GPU peak, MB |
|---|---|---|---|---|---|---|
| FA | 5,679 | 5,497, 96.8% (5,380, 94.7%) | 0 | 0 | 11.8 / 17.7 / 35.3 | 555 |
| FB | 588 | 557, 94.7% (555, 94.4%) | 1 | 0 | 11.1 / 19.2 / 40.2 | 515 |
| FC | 4,955 | 2,252, 45.4% (1,963, 39.6%) | 1 | 0 | 12.0 / 18.3 / 36.1 | 514 |
| FE | 247 | 26 answered, all at the right place (10) | 0 | 0 | 12.7 / 18.6 / 25.9 | 472 |
| FN | 5,178 | 23 answered, all at the right place (0) | 0 | 0 | 10.7 / 17.0 / 43.2 | 482 |

Map on the GPU 357 MB (6.2 MB per km; the stop list removes 20% of the triples), working memory at most 198 MB
(frozen PyTorch run: map 2,926 MB, working memory up to 13.0 GB). Candidates that voted, median on every 7th
query: FA 474k, FB 300k, FC 504k; none of the sampled queries at the cap of 4 million.

`scale-k-gs-test-tri_comb-nr` (Glen Shields test, 4,442 queries): 3,817 of 3,827 found (A 382, B 318, B2 318, C
1,522, D 1,277; frozen 3,818), no near or wrong answer, none of the 615 not-in-map queries answered; engine 3.8-4.5
ms median per set, GPU peak 76 MB with a map of 67 MB.

`scale-k-fw-quad-k-noline-local` (quads, decision without a line with the local term, freeway): FA 5,233, FB 537,
FC 1,660, FE 20 answered, FN 10 answered; 13 near, 0 wrong place. Against `scale-k-fw-quad-k-noline`: one right
answer lost (FA), none gained. Engine 2.8-3.3 ms median per set, 3.7-7.4 ms p95.

## Timings on the idle machine and GPU process memory (lead, 2026-11-18, 02:50)

All agents had finished; load average 1.2-2.0 on 16 cores (desktop programs only), exclusive GPU lock. Same bench
as above ([kernel_bench.py](../scripts/study/kernel_bench.py), tags `idle-*` in `bench_freeway.csv` and
`bench_outbound.csv`): the back-end alone, query objects in, groups and decision out (the local term included
where the method has it). These replace the times measured under load.

**Freeway**, 1,000 queries (200 per set FA, FB, FC, FE, FN):

| Variant | Map on GPU, MB (per km) | Engine ms median / p95 / max | Working memory median / max, MB | Answered of 1,000 |
|---|---|---|---|---|
| frozen kernel layout (`ours_gpu_tri_frozen`) | 1,746 (30.4) | 2.23 / 3.82 / 5.73 | 185 / 404 | 470 |
| S1 (`ours_gpu_tri_s1sub`) | 1,125 (19.6) | 2.02 / 2.70 / 3.27 | 152 / 152 | 470, identical |
| S1 + S2 (`ours_gpu_tri_s2`) | 1,125 (19.6) | 2.44 / 3.22 / 4.38 | 81 / 82 | 470, identical |
| reference `ours_gpu_tri_k` (no stored descriptor, cells 2 r) | 436 (7.6) | 9.22 / 17.8 / 27.9 | 81 / 82 | 470, identical |
| `ours_gpu_tri_k_sub` (cells 1 r) | 470 (8.2) | 5.55 / 10.5 / 15.4 | 81 / 82 | 470, identical |
| `ours_gpu_tri_k8` (8-byte triples) | 307 (5.4) | 9.73 / 18.9 / 30.4 | 81 / 82 | 470, identical |
| `ours_gpu_tri_k_noline` | 436 (7.6) | 9.25 / 17.8 / 30.5 | 81 / 82 | 480 |
| `ours_gpu_tri_k_noline_local` | 436 (7.6) | 9.67 / 18.3 / 31.3 | 81 / 82 | 480 |
| `ours_gpu_tri_k_cap4m` | 436 (7.6) | 10.3 / 30.7 / 50.2 | 83 / 278 | 483 |
| `ours_gpu_tri_k_cap4m_noline_local` | 436 (7.6) | 10.5 / 31.7 / 49.8 | 83 / 278 | 492 |
| `ours_gpu_tri_k_stop` (stop list 20%, line) | 357 (6.2) | 6.83 / 9.58 / 14.0 | 81 / 82 | 477 |
| combined `ours_gpu_tri_comb` | 357 (6.2) | 7.16 / 13.2 / 21.1 | 81 / 158 | 495 |
| frozen kernel quads (`ours_gpu_quad_frozen`) | 1,594 (27.8) | 2.35 / 3.16 / 3.48 | 73 / 140 | 422 |
| quads `ours_gpu_quad_k` | 1,155 (20.1) | 2.30 / 2.97 / 3.28 | 73 / 139 | 422, identical |
| quads `ours_gpu_quad_k_noline_local` | 1,155 (20.1) | 2.38 / 3.00 / 3.64 | 73 / 139 | 443 |

**Glen Shields validation**, 523 queries:

| Variant | Map on GPU, MB (per km, 6.66 km) | Engine ms median / p95 / max | Working memory median / max, MB | Found of 414 |
|---|---|---|---|---|
| frozen kernel triples (`ours_gpu_tri_live`) | 235 (35.3) | 1.03 / 1.21 / 1.35 | 25 / 59 | 387 |
| S1 | 173 (26.0) | 1.25 / 1.43 / 1.75 | 17 / 51 | 387 |
| S1 + S2 | 173 (26.0) | 1.33 / 1.53 / 2.22 | 9 / 16 | 387 |
| reference `ours_gpu_tri_k` | 76 (11.4) | 2.12 / 3.61 / 5.02 | 9 / 16 | 387 |
| `ours_gpu_tri_k_noline_local` | 76 (11.4) | 2.17 / 3.43 / 4.76 | 9 / 16 | 384 |
| `ours_gpu_tri_k_stop` | 67 (10.0) | 1.65 / 1.99 / 2.22 | 9 / 10 | 386 |
| combined `ours_gpu_tri_comb` | 67 (10.0) | 1.82 / 2.10 / 2.43 | 9 / 10 | 391 |
| frozen kernel quads (`ours_gpu_vote_live`) | 220 (33.0) | 1.44 / 1.61 / 1.97 | 13 / 43 | 368 |
| quads `ours_gpu_quad_k` | 214 (32.1) | 1.93 / 2.37 / 2.84 | 31 / 43 | 368 |
| quads `ours_gpu_quad_k_noline_local` | 214 (32.1) | 2.03 / 2.32 / 2.60 | 31 / 43 | 370 |

Reading:

- The local term costs 0.1 to 0.4 ms per query (32 more counts of the query objects).
- The storage without a descriptor costs time on the large map: 9.2 ms against 2.4 ms (S1 + S2 with float32
  descriptors, 19.6 MB per km). With cells of 1 x radius it is 5.6 ms at 8.2 MB per km. The stop list removes the
  crowded cells, which are the expensive ones for this storage: 6.8 ms at 6.2 MB per km.
- The combined variant: 7.2 ms median and 21 ms at most on the 57 km map, 1.8 ms on Glen Shields; working memory
  at most 158 MB.

**GPU memory of the process against the counters** (freeway, 1,000 bench queries, `nvidia-smi` for the process):

| Method | Allocated after the map load (counter) | Reserved by the allocator | Process after the map load | Peak allocated in the queries | Process after the queries |
|---|---|---|---|---|---|
| combined | 357 MB | 402 MB | 1,524 MB | 515 MB | 1,672 MB |
| reference `ours_gpu_tri_k` | 436 | 482 | 1,604 | 517 | 1,672 |
| frozen kernel layout | 1,746 | 1,802 | 2,924 | 2,150 | 3,370 |

The process holds a fixed 1,122 MB that does not depend on the map or the query (CUDA context 500 MB, libraries
622 MB) plus the allocator's reserve, which is within 35 to 100 MB of the counters. The kernels allocate nothing
outside this allocator (CuPy pool 0 MB; the kernels write into the allocator's buffers). So the map and working
memory numbers of this document are the memory the method needs; the fixed 1.1 GB comes on top once per process.
