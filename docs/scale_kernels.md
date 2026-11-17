# Scale work on the kernels (agent "kernels", 2026-11-17/18)

Items S1, S7, S2, the decision without a line in the kernels, the reference runs and the S3 analysis of
[scale_plan.md](scale_plan.md). Every new behaviour is an option that is off by default; the frozen methods
(`ours_gpu_tri_live`, `ours_gpu_vote_live`, `ours_engine_tri`, `ours_engine`) are unchanged. New run ids start
with `scale-k-`. Outputs: `data/work/demos/scale/kernels/`.

Status: work in progress; this file is updated after every step.

## How to run

- Glen Shields: [configs/boreas/kernels_gs.toml](../configs/boreas/kernels_gs.toml) (map split `outbound`,
  validation by default, `--split test` for the test sets).
- Freeway: [configs/boreas/freeway_gpu.toml](../configs/boreas/freeway_gpu.toml) (map split `freeway`, sets FA,
  FB, FC, FE, FN; queries with `--no-refine`, the ICP columns later with `--refine-only`; exclusive GPU lock).
- Table of section 5 of the plan for runs: [scripts/study/kernel_report.py](../scripts/study/kernel_report.py).
- Query-by-query comparison with a method filter: [scripts/study/kernel_compare.py](../scripts/study/kernel_compare.py).
- GPU bytes of the map per variant: [scripts/study/kernel_map_bytes.py](../scripts/study/kernel_map_bytes.py).
- Tests: [tests/test_gpu_scale.py](../tests/test_gpu_scale.py).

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

Unit tests on a synthetic map (`tests/test_gpu_scale.py`): the same candidate set as the frozen lookup at caps
that cut inside a bucket, for both cell sizes, and the same groups, votes, counts and poses (bit-identical).
