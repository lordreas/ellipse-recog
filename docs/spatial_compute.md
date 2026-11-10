# Compute-constrained 2D / 3D tuple retrieval

The shared implementation is in `tuplehash/descriptors.py` and `tuplehash/index.py`.
It complements the legacy 2D QPI experiment; ellipse recognition is unchanged.

## What is implemented

1. Actual wall-clock deadlines in the existing 2D matcher and the shared matcher.
2. One 2D/3D pipeline for neighborhood selection, tuple indexing, radius retrieval,
   proper rigid fitting, pose voting, and additional-point verification.
3. Astrometry's original 2D quad; metric and scale-normalized coordinate frames;
   labeled edge distances; triangles, four-point tuples, and five-point tuples.
4. Uniform, surface-constrained, and repeated-geometry map generators.
5. C2O-inspired tetrahedral selection/matching, BTC-inspired triangle/vertex-feature
   matching, and a feature-correspondence RANSAC control.

These last controls are **mechanism adaptations**, not full upstream systems.
They cannot establish state-of-the-art performance or novelty by themselves.

## Deadline semantics

The clock starts before query preparation. Pools, descriptors, ordering variants,
ball retrieval, feature scoring, fitting, voting, verification and refinement are
charged. Offline map/descriptor/feature trees are excluded. A decision must finish
verification and refinement before its deadline to count. No partial pose is
accepted just because it has enough votes.

Stopping is cooperative between bounded fitting/verification batches and native
calls. A single KD-tree call cannot be interrupted, so elapsed runtime can exceed
the deadline; `overrun_s` records this. This is **not a hard real-time guarantee**.
Late computations never contribute accepted results. Budgets are executed as
separate actual runs in randomized method/budget order, not reconstructed from
uncensored timings. Small nonmonotonicities across budgets can arise from timing
variation. The current study runs once per query/method/budget.

## Descriptor construction

Choose the longest pair A/B; orient it by comparing sums of incident distances.
In 3D, choose C with largest distance from AB. Order any remaining vertices by
distance to A. In 2D, order all remaining vertices by distance to A. Near ties,
probe plausible permutations with noise-aware slack and retain their explicit
vertex correspondences. Exact symmetries do not have a unique geometric ordering.

The proper coordinate frame places A at the origin, B on +x, and (in 3D) C in
+y within the xy plane; z is the cross product. Store all free coordinates:

- 2D, four points: `(L, Cx, Cy, Dx, Dy)` (5 values).
- 3D, four points: `(L, Cx, Cy, Dx, Dy, Dz)` (6 values).
- Adding a fifth point adds two/three coordinates respectively.
- Scale normalization divides the non-L coordinates by L and drops L.
- Edge descriptors store **labeled** pairwise lengths, not an unordered sorted
  bag. Five-point edge lists have redundant coordinates; the main five-point
  experiment uses the minimal coordinate frame instead.

Features follow each explicit vertex permutation. Color does not establish the
canonical ordering. No PCA is used. Noncollinear planar configurations are kept;
near-collinear frames are rejected. The 3D coordinate frame preserves chirality;
edge distances do not, so the proper rigid fit rejects incompatible reflections.

Descriptor radii are calibrated on independent same-tuple noisy/clean pairs,
targeting 99% conditional coverage, then audited on disjoint pairs. Normalized
hashes use radius divided by each query base length. This does not guarantee the
map and query selected the same tuple: repeatability is measured separately.

## Matching strategies

| Strategy | Candidate scheduling |
| --- | --- |
| Exhaustive | Check each fitted candidate, stop at first verified acceptance |
| Feature-ranked | Rank all retrieved correspondences for the current tuple by feature agreement, then fit/check in that order |
| Geometry voting | One vote per query tuple/pose cluster; check its winning representative |
| Feature voting | Same voting, with Gaussian feature weights |
| Feature selection | Spatial-plus-feature neighbor selection before ranked verification or voting |
| BTC-inspired | Triangle edge retrieval, vertex-feature compatibility gate, then verification |
| C2O-inspired | Prefer locally near-regular tetrahedra, retrieve six edge lengths, then verify |
| Feature RANSAC | Feature ball retrieval, sample three distinct correspondences, fit, then verify |

Feature ranking exhausts the current tuple before proceeding to the next; it is
not a globally optimal hypothesis scheduler. Voting retains the legacy winner-
only restriction for comparison. All geometric lookup uses exact balls, no top-k
truncation. The feature gate rejects candidates *after* exact geometric retrieval.

The new common verifier excludes all seed vertices, counts unique map matches,
and requires at least six AND 50% additional matches plus log evidence >= log(1e9).
It uses the dimension-specific Poisson ball volume. That likelihood is approximate
on structured maps; precision and wrong accepts must be examined alongside recall.
This stricter common policy and changed batching mean new timings should not be
interpreted as exact replacements for legacy timings.

## Reproduce

Run timing experiments serially, without other benchmark jobs:

```bash
uv run python scripts/synthetic/run_budget_2d.py --queries 6
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_spatial_study.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/audit_spatial_retrieval.py
uv run python scripts/synthetic/report_spatial_study.py
```

The legacy study reads saved `qpi_final` maps/queries. The shared study uses fresh
seeds 410/420, 10k/100k maps, 4/8 cm noise, and 5/20/100 ms deadlines. Structured
layouts use 100k maps and 8 cm noise. Each setting has 12 positive + 4 absent
queries across two maps; crops overlap. This is a pilot, not a precise population
estimate. The stored-record byte ceiling is matched at 192 bytes/map point,
not total process memory. Index construction time and actual record bytes are saved.
Source/configuration hashes prevent silently resuming a changed experiment.

[Generated results and plots](../data/benchmarks/spatial_compute/report.md)

## Related-work scope

- [C2O, On efficient 3D object retrieval](https://link.springer.com/article/10.1007/s00778-024-00884-7):
  six-distance tetrahedral indexing. Our control does not reproduce its donut
  search, exact query semantics, or index structure.
- [V4PCS](https://users.encs.concordia.ca/~thkwok/publication/JMD17_V4PCS.pdf):
  volumetric four-point congruent sets for pairwise registration. Not separately
  reproduced here; our tetrahedral representation is a related primitive.
- [BTC](https://doi.org/10.1109/TRO.2024.3353076): triangle geometry with local binary
  vertex descriptors. Our control uses the same supplied RGB as all other methods,
  not BTC's extracted binary descriptors or plane-based verification.
- [STD](https://arxiv.org/pdf/2209.12435): triangle lengths plus normal dot products.
  A bare edge triangle in our study is **not full STD**. Uniform point maps do not
  provide meaningful surface normals, so those additional attributes are absent.

Full released-system comparisons, larger independent query cohorts, descriptor
feature-noise sweeps in 3D, and robust verification on structured scenes remain
necessary before any novelty or deployment claim.

## Scheduling follow-up

`tuplehash/scheduling.py` adds a shared priority queue across sampled tuples. Every
ball is still exhaustive. After each new tuple, it verifies a small batch of the
best queued hypotheses, then retrieves another tuple. Unchecked candidates stay
queued; after sampling, the remaining queue is drained until acceptance/deadline.
Geometry priority uses normalized hash distance; feature priority uses aligned
feature similarity with geometric distance as a tie-break.

```bash
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_spatial_scheduling.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/run_queue_control.py
uv run python scripts/synthetic/report_spatial_scheduling.py
```

The first follow-up explores checking 4/16 candidates between new tuple samples.
The separate control fixes that quantum to 8 for both geometric and feature
priorities, isolating the priority change. It also tests feature selection with
five-point tuples. Both use the same uniform 3D maps/query cohort, with separately
rerun comparisons; they do not fix the structured-scene verification problem.
See [scheduling results](../data/benchmarks/spatial_scheduling/report.md).

The feature-correspondence RANSAC control samples three correspondences in both
2D and 3D. It is not the minimal two-correspondence 2D variant and should not be
read as the best possible feature-only baseline in 2D.
