# Final colored-point QPI benchmark

[Plot gallery and captions](../data/benchmarks/qpi_final/figures/README.md).
Raw decisions, configuration and summaries are in `data/benchmarks/qpi_final/`.

## Four methods

| Label | Quad selection | Hypotheses checked with additional points |
| --- | --- | --- |
| Astrometry.net-style | Geometry | Every geometrically valid candidate, until acceptance |
| Geometry only | Geometry | Representative of the winning unit-weight pose cluster |
| Feature voting | Geometry | Representative of the winning feature-weighted cluster |
| Feature selection + voting | Spatial + feature distance | Representative of the winning feature-weighted cluster |

The first baseline is our **2D adaptation**, not the upstream Astrometry.net sky
solver. Exhaustive verification covers retrieved hypotheses from the sampled
quads, not all possible quads in the query. The first three methods share quad
construction and geometric candidates for any given sample prefix.

## Retained method

1. Geometry selection uses nearest neighbors. Feature selection considers up to
   12 neighbors within 2 m and ranks them by
   `squared spatial distance + 16 * mean(squared feature difference)`.
   This accepts arbitrary feature dimensions, assuming suitably scaled features.
2. Around each anchor, the map enumerates triples among the best five neighbors;
   the query takes the best three. Filter invalid quads and deduplicate. Retain
   spans 0.8–4 m; the map has an offline storage budget.
3. Try query quads in descending longest-pair length ("largest span first").
   Larger quads reduce the relative effect of position noise on the hash.
4. Normalize the longest pair to A=(0,0), B=(1,1), then store C/D coordinates as
   the geometric 4D hash. Probe feasible alternative orderings near ambiguities.
   Features follow each explicit correspondence; they are not in the hash.
5. Use exhaustive 4D ball retrieval, with no top-k cap. Fit SE(2) to each returned
   correspondence and reject large residuals.
6. Accumulate pose votes within 0.3 m / 5 degrees, with at most one contribution
   per sampled query quad per cluster. Feature weight is
   `exp(-mean(squared feature difference)/(2*0.08**2))`; plain weight is one.
7. Voting checks at most one new winning representative per sample. A cached,
   already rejected winner does not cause a runner-up check. This is a recall
   limitation of the current scheduler. Exhaustive verification has no such
   restriction.
8. Every acceptance excludes the four seed query/map points and requires at
   least six unique additional matches plus log evidence >= log(1e9).
   Evidence is computed before pose refinement. This approximate likelihood
   threshold is fixed, not empirically recalibrated for each operating point.
   Pose agreement alone never stops a query.

## Protocol

- Three maps (seeds 210, 220, 230), each with 20 positive and 5 absent queries:
  **60 positive + 15 absent per setting**. Eight query quads maximum.
- Noise-free map positions and RGB; query noise per coordinate/channel plus
  10% dropout. Noisy RGB is clipped to [0,1]. Density is one point per square metre;
  query crop radius is 4 m. Success requires <=0.5 m translation AND <=5 degrees.
- Map sizes: 1k, 10k, 100k, 1m. Smaller indices are exact spatial subsets of the
  largest index, preserving stored local tuples. Largest indices contain three
  million quads each; smaller tuple counts are approximately three per point.
  Query centers stay in the smallest region to pair the map-size comparison.
- Position noise: 0, .02, .04, .06, .08, .12 m at 100k points. Fixed-radius panels
  use .08 hash / .16 m fit and verification. Adaptive panels use
  max(.02,2 sigma) hash / max(.04,4 sigma) m fit and verification.
- Feature noise: 0, .03, .06, .12, .24, .5, 1 at 100k points and position noise
  .04/.08 m. Selection weight and voting bandwidth stay fixed; no fallback.
- Each method is timed separately with actual early exit, excluding offline
  indexing. Geometry results are reused across feature-noise settings because
  their geometric inputs are identical. Median times include absent queries.
- Shaded bands show the range across three maps, not confidence intervals.
  Query crops can overlap. These are synthetic pilot results, not a claim about
  real-world performance or a precise false-accept rate.

## What the results support

At one million points, position noise .04 m and feature noise .03, selection +
voting reaches 96.7% recall in 25.5 ms median, versus 93.3% in 67.7 ms for the
Astrometry-style baseline. At .08 m, both reach 90%, in 775.6 versus 2266.3 ms.
The two-query recall difference at .04 m is weak evidence; the clearer result
is reduced time at similar recall.

Hash collisions add candidates without deleting the true candidate. An
exhaustive verifier can preserve recall by doing more work. Weighted voting
prioritizes a small number of checks, but can miss a valid candidate. For the
same sampled geometric candidates and verifier, exhaustive checking is a useful
recall ceiling (subject to false early acceptances), not an equal-time baseline.
Feature selection changes the candidate set and can exceed that ceiling.

Feature noise can make the method **worse than geometry only**. It changes both
neighbor ranking and vote ranking; weights do not automatically become equal.
At 100k points and .08 m position noise, feature noise .24 gives 28.3% recall for
selection + voting versus 45% geometry voting and 90% exhaustive verification.
An explicit fallback or uncertainty model would be new work.

At .12 m position noise, even the adaptive policy fails: enlarging the
verification radius makes accidental matches common and the fixed evidence
threshold difficult to satisfy. This experiment does not isolate retrieval
failure from verification failure at that operating point.

## Reproduce

```bash
uv run python scripts/synthetic/run_final_qpi.py
uv run python scripts/synthetic/plot_final_qpi.py
uv run python scripts/synthetic/illustrate_final_qpi.py
```

The worked illustration uses a separate real generated example selected for
legibility. It does not contribute to benchmark statistics. Intermediate PCA,
projection and other unsuccessful selectors were removed. Historical generated
data may remain on disk, but is not needed for these plots.
