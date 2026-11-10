# Related work and comparison targets

Literature check: 18 October 2026. This is a targeted review for geometric tuple
retrieval with feature-weighted pose voting, not a comprehensive leaderboard.

The Astrometry-inspired geometry-only verifier is implemented and evaluated in
the [final benchmark](qpi_benchmark.md), including separately timed early-exit queries.

## Closest precedents

| Work | Connection to this experiment | What to compare |
| --- | --- | --- |
| [Astrometry.net, Lang et al., AJ 2010](https://arxiv.org/abs/0910.2233) | Four-/five-star geometric hashing proposes alignments, followed by Bayesian hypothesis verification. This is the direct source of the repository's quad descriptor. | A stronger geometry-only hypothesis verifier; unit-weight voting is not the full Astrometry.net baseline. |
| [Drost et al., CVPR 2010: Model Globally, Match Locally](https://campar.in.tum.de/pub/drost2010CVPR/drost2010CVPR.pdf) | Oriented point-pair features retrieve compatible model relations and cast pose votes, then cluster poses. | A foundational geometric-feature-plus-voting baseline in 3D; different primitives and application. |
| [Choi & Christensen, IROS 2012: 3D Pose Estimation of Daily Objects Using an RGB-D Camera](https://people.ece.umn.edu/~cchoi/pub/Choi12iros_3d.pdf) | Color point-pair features combine appearance and geometry within pose voting, explicitly seeking speed and accuracy improvements. | This is particularly close prior art for the broad “color disambiguates geometric votes” argument. |
| [Choi & Christensen, RAS 2016: RGB-D Object Pose Estimation in Unstructured Environments](https://people.csail.mit.edu/cchoi/research_rgbdpe.html) | Extended RGB-D pose-estimation work incorporating color in a voting method. | Color/geometry fusion and quantization; object recognition rather than place retrieval in one large map. |
| [STD: Stable Triangle Descriptor, ICRA 2023](https://arxiv.org/abs/2209.12435) | Triangle shape provides a rigid-motion-invariant key and vertex correspondences for geometric verification. | A highly relevant 3D geometric-tuple baseline, with a different keypoint extraction stage. |
| [BTC: Binary and Triangle Combined Descriptor, T-RO 2024](https://doi.org/10.1109/TRO.2024.3353076) | Combines triangle geometry with binary descriptions around the vertices to improve triangle matching and place recognition. | Probably the closest structural comparison for feature-decorated geometric tuples. Test geometry-only versus geometry-plus-vertex-descriptor versions. |
| [iBTC, RA-L 2024, official repository](https://github.com/hku-mars/iBTC) | Extends BTC/STD using camera measurements alongside LiDAR for place recognition. | A particularly important multimodal comparison if the eventual per-point features come from images. |
| [Deep Hough Voting, ICCV 2021](https://arxiv.org/abs/2109.04310) | Learned geometric correspondences form triplets that vote in 6D pose space, with learned vote refinement. | Closely related pose-consensus machinery, but pairwise point-cloud registration instead of retrieval against a growing map. |

The inference from these papers is that **combining local appearance, geometric
relations and pose voting is established**. A possible contribution would need a
more specific result: a robust tuple descriptor, an efficient collision-aware
retrieval/verification strategy, a statistically justified sequential decision
rule, or measured scaling benefits with realistic descriptors and fair resource
budgets. The present synthetic study can test a mechanism; it cannot establish
novelty or a state-of-the-art place-recognition result.

## What “SOTA” should mean here

There is no single interchangeable target. This prototype estimates a continuous
SE(2) pose in one unsegmented map. Much of the place-recognition literature ranks
stored scans or submaps, while registration papers assume the matching pair is
already supplied. Recall@1 over scans, successful registration of a known pair,
and pose recall in a continuous map are different tasks.

For the current test, compare these approaches in order:

1. The requested ablation: identical QPI pipeline, color weights on/off.
2. A stronger plain-QPI baseline with whole-query geometric verification. The
   implementation is available via `--geometry-verifier`; the final study times
   each method separately, but does not impose equal wall-clock budgets. Do not infer that
   unit-weight voting is the best geometry-only method.
3. Feature-only matching plus robust SE(2) fitting. Independent random RGB may
   identify points so well that tuple indexing contributes little.
4. Joint geometry-and-feature retrieval or a color prefilter, to test whether
   post-retrieval weighting is the most efficient way to spend appearance data.
5. Constant/shuffled features, repeated palettes, descriptor noise, increasing
   distractors and radius/noise sweeps. Keep sample streams paired.

For a future real 3D place-recognition paper, **STD, BTC and iBTC** should be near
the front of the comparison list because their mechanisms are so closely related.
Then choose current learned and nonlearned baselines for the exact sensor and
benchmark, rather than declaring one method universally best:

- [SALSA (2024)](https://arxiv.org/abs/2407.08260) learns local features and a
  scene descriptor, with geometric re-ranking for retrieval and localization.
  It is a useful learned retrieval-plus-localization comparison.
- [RING++ (T-RO 2023)](https://arxiv.org/abs/2210.05984) treats sparse-map global
  localization with rotation/translation-invariant representations and pose
  estimation. [RING# (2024 preprint)](https://arxiv.org/abs/2409.00206) instead
  learns equivariant BEV representations and derives place recognition from
  pose estimation. Both are relevant when the operating regime is mostly planar.
- [HeLiOS (ICRA 2025)](https://arxiv.org/abs/2501.18943) focuses on heterogeneous
  LiDARs and overlap-based training. It matters if the query sensor differs from
  the map sensor or has a much narrower field of view.
- [DSTD (online article, November 2026 journal issue)](https://www.sciencedirect.com/science/article/pii/S0924271626004053)
  is a recent extension of triangle-based place recognition using two triangle
  constructions, hash voting and temporal re-ranking. Its publisher page is
  available at the review date, although the issue date is later. It is relevant
  new work to track; its temporal information and single-scan inputs must be
  accounted for in any comparison.

These are relevant comparison targets, **not a verified universal ranking as of
2026**. Their training sets, sensor inputs, temporal information and candidate
verification budgets differ. Reproduce released results on the selected protocol
before making a SOTA claim.

Dataset choice should follow the deployment: KITTI/MulRan for outdoor driving,
NCLT for long-term changes, and heterogeneous benchmarks if sensors differ.
[WHU-PCPR (2026)](https://arxiv.org/abs/2601.06442) explicitly targets
cross-platform and cross-sensor place recognition over long time spans.
3DMatch/3DLoMatch are useful for registration robustness, but alone do not
demonstrate scalability of place retrieval against a large map.

## Recommended next experiment

Keep the present synthetic study as a mechanism check. Before implementing a
new 3D QPI, run the feature-only control and a small repeated-color/noise sweep.
If the benefit survives, port the feature interface to real keypoint descriptors
and compare against a triangle-plus-feature baseline inspired by BTC. Keep
radius-result counts, index memory, time to decision, pose errors, calibration
transfer and false accepts visible alongside recall. A faster system that
returns a plausible wrong location is not an improvement in place recognition.
