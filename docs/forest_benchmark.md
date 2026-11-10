# Forest benchmark

All new evaluations use one cylinder-and-sphere scene family. The older uniform
point experiments remain archived; their numbers are not pooled with this study.

## Scene and observation model

Each tree has a cylindrical trunk and spherical crown. Sizes and positions vary;
internal surfaces at primitive intersections are rejected. Points are sampled
proportional to primitive surface area, with 512 visible points per tree by default.
The map is noise free. Independent random RGB patches (0.5 m texture cells) are
fixed on the surface and persist across observations. RGB is not a tree identity.

Queries contain multiple trees within an 8 m radius crop, with 10% dropout, an
unknown proper rigid pose, Gaussian positional noise and independent RGB noise.
They retain up to 4096 observations. Standard queries observe stored landmarks;
the resampling stress test independently samples the underlying surfaces. These
are two distinct assumptions and are reported separately. Analytic surface normals
are never supplied to matchers; native baselines estimate their own geometry.

The 2D diagnostic projects the same forest onto x/z before applying SE(2). It is
explicitly a projection experiment, not a cross-section or a claim that projection
preserves 3D information. The primary surface comparisons are 3D.

Negatives come from another independently generated forest, with independent
textures. Repeated-geometry forests use identical tree shapes on a regular grid
but different textures; the target is the original source location.

## Controlled comparisons

Triangle edges, tetrahedral edges, four-point coordinate frames, and five-point
coordinate frames share exact ball retrieval, correspondence-aware RGB scores,
the cross-tuple queue, a quantum of eight verification attempts, and verification.
Geometry and feature priority are both tested. Feature-guided neighbor selection
is separately tested for four/five-point coordinate frames.

Radii target 99% noisy/clean same-tuple coverage on an independent calibration
forest (seed 6019). Separate held-out pairs audit this conditional coverage; it
does not imply tuple-selection repeatability, especially under resampling.

Records share a ceiling of 192 bytes per map point; this is not total process
memory. Index construction time and record counts are recorded. Query time charges
preparation, retrieval, scoring, fitting and verification. Cooperative deadlines
can be exceeded by atomic calls; only completed in-budget hypotheses count.

The common surface verifier excludes seed points on both sides, requires at least
six additional unique map matches, and scores the fraction satisfying geometric
and RGB tolerances. It does not use the uniform-volume Poisson likelihood. Each
query keeps its best completed score, allowing precision–recall sweeps after a
fixed-compute run. RGB verification is supplied to every controlled method,
including geometry-priority controls; therefore the latter are not wholly
geometry-only systems. Refinement is rechecked before recording a score.

The feature-first baseline uses feature-ball correspondences and constructs
samples with pairwise distance consistency, then applies a proper rigid fit and
the same verifier. It samples two correspondences in 2D and three in 3D. This is
our generic-feature prerejective implementation, not a claim of PCL runtime.

## Published baselines and adaptations

The C2O public repository currently contains only a README (checked at integration).
`synthetic/donut_selection.py` reproduces Algorithm 1's sphere-neighbor, nearest-circle and
virtual-fourth-point construction. Exact circle search uses a conservative
spatial enclosing ball, not a top-k truncation. The result is indexed by our
canonical edge hash and uses our queue. This **does not reproduce C2O's full query
enumeration, original index, or completeness guarantee**. The query construction
samples up to 128 evenly spaced input anchors to bound preparation cost.

BTC and STD use the released C++ extraction, candidate matching and plane
verification code, plus their provided plane ICP for pose refinement. Only ROS
configuration/visualization glue is removed. Sparse-input safety fixes guard
empty plane lists and neighbor counts; exact source commits and fixes are in
`external/standalone/provenance.json`. The wrapper explicitly initializes settings.
These are standalone adaptations of the released cores, not their whole ROS SLAM
applications. BTC's binary features encode geometry, not our RGB; STD receives
mean RGB as intensity. This information difference matters in interpreting results.

Every fixed map tile is indexed (8 m xy spacing, 12 m radius, full height); no
query's ground-truth location selects its candidate tiles. Tile duplication,
indexing cost, descriptor counts and peak native RSS are reported. Original
candidate selection is retained, including its 50-frame cap, independently of
our controlled exact-ball comparisons.

Native code runs to completion and reports elapsed query extraction + matching +
refinement time. Budget-qualified results discard outputs completed too late;
native calls are not cooperatively interrupted. CSV parsing/file loading is
excluded, like supplying arrays to the Python matcher. Native and Python runtimes
are end-to-end implementation measurements, not pure algorithmic work comparisons.

## Reproduction

Python studies use `scripts/synthetic/run_forest_study.py`; native studies use
`scripts/synthetic/run_forest_native.py`. Both use the same generator/seeds/query parameters.
Run timing experiments serially with `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1`. Validation and evaluation worlds must use separate seeds.

Native build inputs are in `scripts/native/`. `prepare_sources.py` makes auditable
standalone source copies, leaving original checkout files intact. A Dockerfile
provides dependencies. The current run extracted the required dynamic libraries
into `external/native_runtime` and deleted its large temporary build image/cache.
The native runner uses the bundled dynamic loader; it does not require ROS.

## Recorded runs

The main 3D cohort uses held-out seeds 7301/7302/7303, 16 and 64 trees
(8,192 and 32,768 points), and eight positive plus eight absent queries per seed.
Each operating point therefore has 24 positive and 24 absent queries. The
standard condition is 4 cm positional noise and 0.03 RGB noise. Stress tests at
64 trees separately use 8 cm positional noise, 0.15 RGB noise, independently
resampled surfaces, and repeated tree geometry. Budgets are 100 and 500 ms.
The C2O construction and feature-selection variants run in the standard condition;
the stress sweep compares the four descriptor families with feature priority and
the feature-first baseline. All native methods run all conditions.

Seed 7201 supplies eight positive/eight absent validation queries per condition.
Thresholds are frozen separately for each method, condition and budget, above the
largest incorrect validation score (minimum 0.1). They are **not** guarantees of a
population false-accept rate; held-out false accepts are reported explicitly.
Surface resampling keeps the same persistent texture, so its drop in performance
cannot be explained by independently randomizing query colors.

For exact run settings consult each saved `config.json`. Reproduce the primary
runs serially:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_study.py --out data/benchmarks/forest_validation_final --seeds 7201 --trees 16 --positive 8 --negative 8 --budgets .1,.5 --stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_study.py --positive 8 --negative 8 --stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_native.py --out data/benchmarks/forest_native_validation_final --seeds 7201 --trees 16 --positive 8 --negative 8 --stress
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python scripts/synthetic/run_forest_native.py --positive 8 --negative 8 --stress
OPENBLAS_NUM_THREADS=1 uv run python scripts/synthetic/measure_forest_memory.py
uv run python scripts/synthetic/report_forest_study.py
```

Run `bash scripts/native/build.sh` to build from the pinned BTC/STD git
submodules in `external/`. Their commits are also recorded in
`external/standalone/provenance.json`.
The current measured binaries were compiled with `g++ -O2 -std=c++17`; native
query extraction, matching and refinement are single-thread limited. Runtime
library paths are explicitly supplied by the Python runner. No host package
installation is necessary. The temporary dependency image requires several GB
of Docker storage; the actual retained runtime library bundle is about 34 MB.

A native identity sanity check is saved in `forest_native_identity`: BTC recovers
identity with score 1 on an identical forest tile. STD extracts no triangles on
that tile. This establishes a significant scene/extractor limitation; it is not
an adequate positive functional test of STD registration accuracy.

## Lazy feature-first follow-up

The original eager baseline fetched feature matches for every query point at
once. Under 0.15 RGB noise this produced up to about 59 million correspondences,
with a maximum measured deadline overrun of 7.38 s. That implementation artifact
made its zero recall in the noisy-feature case an unsuitable comparison.

`synthetic/forest_feature_first.py` instead caches complete feature balls as query points
are sampled, checks deadlines between lookups, and verifies after up to eight
sample attempts. It retains all candidates in each retrieved ball. The follow-up
runs the exact same scenes and observations with two bandwidths: fixed 0.08 and
`max(0.03, feature_noise)`. For each condition and budget, the final report selects
the bandwidth that gives more correct validation accepts after thresholding;
ties prefer the noise-aware variant. No held-out scores choose the variant.

Run `scripts/synthetic/run_forest_feature_first.py` after the source study configs exist.
It writes `forest_feature_first_v2`. The original eager rows remain intact in
`forest/results.csv`; final reports replace only that baseline using the follow-up
rows and save `feature_baseline_selection.json`. They do not alter the tuple
measurements. Both variants and all raw times remain available for audit.

After the lazy follow-up, generate final artifacts with:

```bash
uv run python scripts/synthetic/report_forest_study.py
uv run python scripts/synthetic/report_forest_2d.py
uv run python scripts/synthetic/report_forest_feature_first.py
uv run python scripts/synthetic/write_forest_findings.py
uv run python scripts/synthetic/package_forest_study.py
```

The supplemental projection runs use `--dimensions 2 --trees 16 --positive 4
--negative 4` with seed 7201 for validation and 7301/7302/7303 for evaluation,
writing `forest_2d_validation` and `forest_2d` respectively. Their source/config
manifests are checked when packaging, alongside the primary 3D and native runs.
