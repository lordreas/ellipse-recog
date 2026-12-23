# Object features as a lookup key (scale plan item S5)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "features", started 2026-11-17 19:38. Plan: [scale_plan.md](scale_plan.md), item S5 and decision D5.
Question of the user: can object features (curvature, shape, height, intensity) split the lookup, so that a
query examines fewer map triples and gets fewer candidates on a large map? A key needs (a) repeatability: the
feature of one physical object agrees between the query scan and the map; (b) selectivity: the feature
splits the map objects. Every choice is made on Glen Shields validation (map split `outbound`); the freeway
tables are reported and choose nothing.

Status (2026-11-17, 21:45): steps 1-4 done, with the after-ICP columns of the test and freeway runs.

## Verdict

- **Decision rule of the brief** (candidates at least 3 times fewer at a recall loss below 0.5 points on Glen
  Shields validation, C and D do not fall): **met on Glen Shields validation** by a class key on one feature,
  `top` (highest point of the object above the local ground, 5 classes, query margin 0.78 m): 3.64 times fewer
  candidates, 5.13 times fewer examined triples, 389 against 387 of 414 found, C and D do not fall, no wrong
  answer. Applied once to Glen Shields test: 4.21 times fewer candidates, 3,814 against 3,818 of 3,827 found
  (-0.10 points; C -4, D 0), no wrong answer with the frozen line (one near answer with the decision without a
  line).
- **Not met where it matters, on the 57 km freeway** (the rule of the plan names the freeway): the same key
  gives only 1.73 times fewer candidates there (2.73 times fewer examined triples) and keeps 87% of the rows
  at the true pose; on the 1,188 stretch queries it costs 0.9 points (11 queries) while the gain from the cap
  could not be measured. The freeway objects are lower and more alike, so one height class splits them less.
- **Cost of building it:** with the margin a query object probes 2.1 of 5 classes, so a query triple probes 9.4
  class triples: as sub-tables, about 10 cell lookups per probe. The best two-feature key (hmean + density)
  probes 4,444 class triples per query triple: not buildable.
- **Features:** only the height of the object above the local ground carries (top, hmean, base, profile; one
  feature, absolute rank correlation 0.81-0.96), stable over sessions and viewing sides, weaker beyond 60 m.
  Curvature, roughness, eigenvalue shape and footprint pass 74-86% of random pairs at 90% agreement (factor 1.2-1.4):
  not usable. Intensity depends on the season and on the sensor (2025 sensor: another scale): not usable for
  cross-dataset maps. `geom` (the stored feature) separates as on 2026-11-12 in the same direction but fails
  from the opposite direction on the freeway (59-76% of the true rows at the Glen Shields threshold).
- **Recommendation:** do not build a class key into the lookup for scale. Its saving on the large map (1.7
  times) is far below what S1/S4/S6 target, and the descriptor already holds the height differences, which
  limits any height key. If wanted at all, the class can be tested inside a cell (one byte per map object,
  no probe multiplication; no saving in examined triples) as a cheap candidate filter; its value then depends
  on the recall gained by reaching the cap later, which needs the features of the whole freeway map (about
  45 min of extraction on 4 processes).

## Data and code

- Objects: the frozen extractor (`objects`, `max_range` 100 m, `max_footprint` 4 m, `min_extent_z` 0.25 m,
  `min_points` 6). [object_features.py](../src/ellipse_recog/landmarks/object_features.py) repeats its steps and
  keeps the points of every object. Every re-extracted frame was compared with the stored landmark cache
  `objects-ec9a8b6d43`: all 6,894 frames give the same objects (count and centroids bit-identical). The caches
  and maps were only read.
- Features of one object from one scan (24 numbers): `height` (vertical extent), `top` and `base` (highest and
  lowest point above the local ground), `hmean` (mean height of the voxel points above the local ground),
  `major`, `minor`, `footprint`, eigenvalue shape `linearity`, `planarity`, `scattering`, `verticality`,
  local surface `curvature` and `roughness` (median over the points, neighbours within 0.45 m), vertical
  profile `slice0`-`slice3` (point share at 0.3-1, 1-2, 2-3, 3-6 m above ground), `width_ratio` (upper against
  lower half), `nvox`, `density` (raw points x range^2), intensity `int_mean`, `int_std`, `int_med`.
- Map object feature: a map object is merged from several observations (one per keyframe that saw it; Glen
  Shields median 5 observations, freeway 6). Its feature is the median over its observations. The tables also
  give the agreement with single observations ("per observation").
- Frames ([feature_extract.py](../scripts/study/feature_extract.py), 4 processes, 9.6 min for the freeway):
  - Glen Shields: all 2,237 map keyframes and the 523 validation queries (A 69, B 21, B2 21, C 217, D 86,
    E 109).
  - Freeway: three stretches of 2 km of the map drive, route km 0-2 (FB, 0-15 m), 30-32 (FC, 30-50 m) and
    47-49 (FC, 15-30 m), fixed before any feature was computed. Map keyframes with 150 m on both sides: 2,946
    of 22,003. Queries whose nearest map keyframe (true position) lies in a stretch: 1,188 (FA 597, FB 192,
    FC 399). 71,663 of the 626,189 map objects have all observations in these keyframes; only they have
    features.
- Pairs ([feature_pairs.py](../scripts/study/feature_pairs.py); ground truth only here): a true pair is a query
  object moved with the true pose whose nearest map object is within 0.8 m (the hash radius). A random pair is
  every query object with one random map object of the region (Glen Shields: map objects within 100 m of a
  validation query, 13,388; freeway: the 71,663 of the stretches). Glen Shields: 48,022 true pairs (60% of
  80,068 query objects); freeway: 101,873 (60% of 170,455). Check of the observation order: an observation lies
  0.20 m from its merged map object (median; p99 0.58 m, below the merge radius 0.6 m).

## Step 1: the test of 2026-11-12 again (feature `geom`)

Measure as on 2026-11-12: per candidate the cosine of the `geom` feature of its object pairs, mean over the
pairs; the threshold that keeps a share of the candidates at the true pose (2 m, 5 deg heading); the share of
the other candidates it keeps. Here for the frozen triples `ours_engine_tri`, on the engine's own lookup rows
([feature_lookup.py](../scripts/study/feature_lookup.py) repeats the engine's lookup and fits; its candidate
counts equal the stored runs). For triples every lookup row passes the fit (`fits` = `candidates` in every
query), so "before" and "after the fit" are the same. Script: [feature_gate.py](../scripts/study/feature_gate.py).

Glen Shields validation, all 523 queries (78,823 rows at the true pose, 28.9 million other rows; others
sampled 4,000 per query and weighted):

| set | queries | other rows kept at 99 / 95 / 90 / 80% of the true rows | fixed thresholds of "all": 90% (cos 0.941) true / other kept |
|---|---|---|---|
| A | 69 | 55 / 32 / 21 / 11% | 90 / 20% |
| B | 21 | 42 / 18 / 11 / 5% | 94 / 15% |
| B2 | 21 | 50 / 28 / 17 / 8% | 88 / 15% |
| C | 217 | 57 / 31 / 20 / 11% | 90 / 20% |
| D | 86 | 56 / 27 / 17 / 9% | 90 / 17% |
| E (not in map) | 109 | - | - / 17% |
| all | 523 | 54 / 29 / 19 / 10% | 90 / 19% |

- At 90% of the true rows, 19% of the other rows stay (2026-11-12, quads of `ours_vote`: 16%). The frozen quads
  `ours_engine` on the same queries: 20%.
- A key needs every pair to agree. With the smallest cosine of the three pairs instead of the mean: 30% of the
  other rows stay at 90% of the true rows.

Freeway, fixed subsample of 1,770 queries: the 1,188 queries of the three stretches and every 20th FA, every
4th FB and every 20th FC query of the rest of the route (row order of the split). Lookup rows per query median
473,754 (the cap of 400,000 cuts them), examined map triples median 40.2 million, rows at the true pose median 39
(Glen Shields 116). Mean cosine over the three pairs:

| set | queries | rows at the true pose | other rows kept at 99 / 95 / 90 / 80% of the true rows | Glen Shields threshold 0.941: true / other kept |
|---|---|---|---|---|
| FA (same direction) | 852 | 92,365 | 46 / 21 / 11 / 4% | 96 / 23% |
| FB (opposite, 0-15 m) | 291 | 28,011 | 79 / 57 / 41 / 23% | 76 / 19% |
| FC 15-30 m | 238 | 7,785 | 75 / 58 / 48 / 33% | 70 / 21% |
| FC 30-50 m | 389 | 4,321 | 89 / 77 / 69 / 54% | 59 / 26% |
| all | 1,770 | 132,482 | 71 / 43 / 26 / 10% | 89 / 23% |

- Same direction (FA) the feature separates as on Glen Shields (11% of the others at 90%). From the opposite
  direction it does not: at 90% of the true rows 41% (FB), 48% and 69% (FC) of the others stay; with the Glen
  Shields threshold only 59-76% of the true rows stay. This repeats the 2026-11-12 finding (not stable between
  viewing sides) on the larger map, more strongly: `geom` holds the visible extents and the lowest point
  relative to the sensor, which change with the side and the range.
- With the smallest cosine of the three pairs: 36% of the others stay at 90% (all sets).

`geom` is a continuous similarity, not a class. Steps 2 and 3 measure what classes can do.

## Step 2: repeatability and selectivity per feature

Script: [feature_study.py](../scripts/study/feature_study.py). Key design: k equal-frequency classes (borders =
quantiles of the region's map objects), and a margin on the query side (a query value within the margin of a
border probes both classes). Agreement = share of true pairs whose map class is probed; pass = share of random
pairs whose map class is probed; factor = 1 / pass. For each target agreement the design with the largest
factor (k from 2 to 8, 71 margins). Chosen on Glen Shields validation.

**Glen Shields validation** (48,022 true pairs, 80,068 random pairs). Cells: classes, margin, agreement, pass,
factor.

| feature | true |d| p50 / p90 | random |d| p50 | rank corr. (true pairs) | MI, 8 classes (bits of 3) | key at 90% | key at 95% | key at 99% |
|---|---|---|---|---|---|---|---|---|
| hmean (m) | 0.21 / 1.07 | 1.58 | 0.90 | 1.20 | 6, 0.65, 90.1%, 38%, 2.65 | 5, 1.12, 95.1%, 53%, 1.89 | 6, 2.53, 99.0%, 79%, 1.26 |
| top (m) | 0.26 / 1.35 | 1.73 | 0.88 | 1.08 | 5, 0.78, 90.2%, 42%, 2.37 | 8, 1.60, 95.0%, 55%, 1.81 | 8, 3.01, 99.1%, 81%, 1.24 |
| slice3 | 0 / 0.36 | 0.43 | 0.86 | 0.69 | 4, 0.10, 90.0%, 48%, 2.10 | 8, 0.41, 95.4%, 60%, 1.66 | 2, 0.58, 99.0%, 85%, 1.18 |
| base (m) | 0.19 / 1.38 | 1.49 | 0.82 | 0.82 | 4, 0.74, 90.0%, 48%, 2.09 | 8, 1.66, 95.2%, 61%, 1.65 | 4, 2.86, 99.3%, 86%, 1.17 |
| slice0 | 0.02 / 0.28 | 0.21 | 0.83 | 0.69 | 6, 0.13, 90.3%, 57%, 1.76 | 8, 0.28, 95.3%, 66%, 1.52 | 6, 0.64, 99.1%, 83%, 1.20 |
| density | 0.50 / 1.61 | 1.38 | 0.74 | 0.57 | 5, 1.17, 90.2%, 58%, 1.73 | 8, 1.83, 95.2%, 71%, 1.41 | 6, 2.87, 99.1%, 90%, 1.11 |
| verticality | 0.10 / 0.51 | 0.34 | 0.73 | 0.54 | 6, 0.42, 90.2%, 68%, 1.48 | 5, 0.56, 95.5%, 80%, 1.25 | 2, 0.51, 99.1%, 92%, 1.09 |
| height (m) | 0.31 / 1.29 | 0.69 | 0.69 | 0.49 | 4, 0.71, 90.0%, 68%, 1.47 | 6, 1.21, 95.2%, 81%, 1.24 | 2, 1.32, 99.1%, 94%, 1.07 |
| int_std | 2.9 / 10.5 | 5.4 | 0.62 | 0.35 | 3, 5.2, 90.3%, 71%, 1.42 | 3, 7.5, 95.2%, 80%, 1.25 | 3, 14, 99.1%, 95%, 1.05 |
| footprint | 0.63 / 2.02 | 1.30 | 0.66 | 0.42 | 8, 1.69, 90.4%, 71%, 1.41 | 5, 2.02, 95.0%, 82%, 1.22 | 5, 3.18, 99.1%, 95%, 1.06 |
| int_mean | 3.9 / 15.8 | 7.2 | 0.59 | 0.31 | 2, 5.7, 90.8%, 73%, 1.38 | 2, 7.5, 95.1%, 82%, 1.22 | none |
| major (m) | 0.37 / 1.29 | 0.79 | 0.64 | 0.38 | 8, 1.11, 90.2%, 73%, 1.38 | 8, 1.45, 95.0%, 83%, 1.20 | 5, 2.08, 99.1%, 97%, 1.03 |
| scattering | 0.03 / 0.14 | 0.06 | 0.65 | 0.42 | 2, 0.04, 90.3%, 74%, 1.36 | 2, 0.06, 95.3%, 89%, 1.13 | none |
| roughness (m) | 0.010 / 0.035 | 0.023 | 0.63 | 0.38 | 4, 0.02, 90.4%, 78%, 1.28 | 6, 0.04, 95.4%, 87%, 1.15 | 5, 0.05, 99.0%, 96%, 1.04 |
| curvature | 0.015 / 0.060 | 0.031 | 0.62 | 0.36 | 2, 0.02, 90.7%, 80%, 1.26 | 3, 0.04, 95.1%, 88%, 1.14 | 2, 0.07, 99.1%, 97%, 1.03 |
| linearity | 0.11 / 0.35 | 0.18 | 0.51 | 0.24 | 2, 0.18, 90.0%, 80%, 1.25 | 6, 0.38, 95.1%, 91%, 1.10 | none |
| planarity | 0.09 / 0.30 | 0.13 | 0.43 | 0.17 | 2, 0.15, 90.5%, 84%, 1.19 | 6, 0.31, 95.0%, 92%, 1.08 | none |
| width_ratio | 0.23 / 0.71 | 0.31 | 0.25 | 0.07 | 2, 0.40, 90.4%, 86%, 1.16 | 3, 0.69, 95.2%, 93%, 1.07 | none |

Not in the table (factor at 90% below 1.6): slice1, slice2, nvox, minor, int_med. Curvature and roughness are
NaN for 21% of the objects (fewer than 5 neighbours); NaN counts as "every class". Full table:
`data/work/demos/scale/features/study_gs_validation.md`.

Two features together (both must agree; search over the Pareto designs of the 8 best features):

| target agreement | features | classes | agreement | random pass | factor |
|---|---|---|---|---|---|
| 90% | hmean + density | 6 x 8 | 90.2% | 34% | 2.93 |
| 95% | hmean + density | 8 x 6 | 95.1% | 50% | 1.99 |
| 97% | hmean + slice0 | 8 x 8 | 97.1% | 61% | 1.65 |
| 99% | hmean + slice0 | 8 x 8 | 99.0% | 77% | 1.30 |

Correlation between features (rank, over the map objects): the height group is one feature: top-hmean 0.96,
base-hmean 0.93, hmean-slice3 0.93, hmean-slice0 -0.89; also minor-footprint 0.96, curvature-roughness 0.95,
linearity-planarity -0.90, int_mean-int_med 0.88. So the best second feature is from another group (density).

**Agreement by group** (true pairs; each feature with its 90% key of Glen Shields validation):

| group | true pairs | hmean | top | base | slice0 | density | curvature | planarity | int_mean |
|---|---|---|---|---|---|---|---|---|---|
| (random pairs pass) | 80,068 | 38% | 42% | 48% | 57% | 58% | 80% | 84% | 73% |
| set A (same direction, 2020-12) | 9,101 | 91.0% | 91.2% | 90.6% | 90.4% | 92.6% | 91.6% | 91.1% | 96.1% |
| set B (opposite, map session) | 3,848 | 91.1% | 91.1% | 90.3% | 92.9% | 91.9% | 91.3% | 90.8% | 97.3% |
| set B2 (opposite, 2020-12) | 3,679 | 88.2% | 89.3% | 88.3% | 91.0% | 91.7% | 90.6% | 90.2% | 95.3% |
| set C (same direction, 2021) | 20,898 | 90.4% | 90.3% | 90.5% | 89.4% | 89.3% | 90.7% | 90.4% | 87.7% |
| set D (opposite, 2021) | 10,496 | 89.1% | 89.1% | 89.0% | 90.8% | 88.8% | 89.4% | 90.4% | 88.2% |
| range 0-20 m | 8,442 | 96.5% | 95.4% | 94.5% | 92.8% | 83.5% | 86.7% | 89.9% | 94.3% |
| range 20-40 m | 17,700 | 89.8% | 90.4% | 89.7% | 91.7% | 89.3% | 89.5% | 90.4% | 94.3% |
| range 40-60 m | 9,371 | 89.8% | 90.5% | 90.4% | 89.6% | 93.5% | 93.3% | 91.7% | 90.5% |
| range 60-100 m | 12,509 | 86.6% | 86.2% | 87.3% | 87.1% | 93.6% | 93.0% | 90.3% | 83.5% |
| view angle 0-45 deg | 34,015 | 90.6% | 90.3% | 90.8% | 90.5% | 93.0% | 91.1% | 90.9% | 91.3% |
| view angle 45-135 deg | 12,079 | 88.8% | 89.8% | 88.1% | 89.7% | 83.3% | 89.2% | 89.7% | 89.5% |
| view angle 135-180 deg | 1,928 | 89.8% | 90.7% | 88.1% | 90.6% | 84.4% | 92.3% | 89.3% | 88.5% |
| session 2021-01 snow | 9,193 | 90.6% | 90.8% | 90.5% | 90.7% | 90.7% | 90.8% | 90.8% | 86.0% |
| session 2021-04 rain | 10,801 | 89.7% | 90.6% | 89.8% | 90.2% | 91.1% | 91.3% | 90.6% | 94.9% |
| session 2021-07 summer | 5,104 | 89.4% | 88.4% | 89.4% | 88.5% | 86.2% | 88.9% | 89.0% | 83.1% |
| session 2021-09 night | 6,296 | 89.9% | 88.7% | 90.4% | 89.1% | 86.1% | 89.0% | 90.5% | 82.3% |

Per observation (map side = one keyframe's object, 651,496 pairs): hmean 92.9%, top 91.8%, base 91.9%,
density 90.8%, curvature 93.3%, int_mean 89.6%.

**Freeway, the Glen Shields designs applied unchanged** (101,873 true pairs, 170,455 random pairs; full table
`study_freeway_with_gs_validation.md`):

| feature | key at 90% of Glen Shields: agreement, pass, factor | key at 95% | key at 99% |
|---|---|---|---|
| hmean | 92.5%, 46%, 2.15 | 96.4%, 59%, 1.71 | 99.2%, 79%, 1.26 |
| top | 92.8%, 47%, 2.13 | 96.4%, 58%, 1.74 | 99.3%, 78%, 1.29 |
| slice0 | 87.3%, 44%, 2.29 | 93.0%, 52%, 1.91 | 98.6%, 75%, 1.33 |
| base | 92.8%, 60%, 1.68 | 96.6%, 70%, 1.42 | 99.4%, 87%, 1.14 |
| density | 92.9%, 65%, 1.54 | 96.9%, 77%, 1.30 | 99.5%, 94%, 1.07 |
| curvature | 91.6%, 79%, 1.26 | 94.9%, 86%, 1.16 | 99.1%, 97%, 1.04 |
| int_mean | 97.8%, 90%, 1.12 | 98.8%, 92%, 1.09 | none |

By set (90% keys): hmean FA 94.1%, FB 93.4%, FC 15-30 m 85.5%, FC 30-50 m 88.7%; top 94.4 / 93.1 / 86.6 /
89.1%; density 95.0 / 91.8 / 89.6 / 86.6%. By range: hmean 97.5% at 0-20 m, 91.1% at 60-100 m. Viewing angle
135-180 deg: hmean 96.3%. With the borders at the same quantile levels of the freeway's own map objects instead
of the Glen Shields borders: hmean 93.9% agreement at 48% pass (about the same).

**Reading of step 2.**

- No feature is both repeatable and selective. At 90% agreement per object the best feature (hmean) passes 38%
  of random pairs (Glen Shields; freeway 46%); at 95% it passes 53% (59%); at 99% 79% (79%). Two features
  together add little: 34% at 90%, 50% at 95%.
- The useful features all measure height above the local ground (hmean, top, base, the profile slices); they
  are one feature (absolute rank correlation 0.81-0.96). They do not depend on the session (snow, rain, summer, night:
  88-91% at the 90% key) or on the viewing side (opposite side 88-91% on Glen Shields, 96% on the freeway).
  They drop with range: 96.5% at 0-20 m, 86.6% at 60-100 m (Glen Shields).
- Curvature, roughness, eigenvalue shape (linearity, planarity, scattering), footprint and width ratio are
  weak: at 90% agreement they pass 74-86% of random pairs (factor 1.2-1.4). Curvature is not a usable key.
- Intensity depends on the session (int_mean at its 90% key: 96-97% in the 2020 sessions, 82-86% in snow,
  summer and night) and on the sensor: the 2025 scans have another intensity scale (in one scan of each:
  median 12 against 9, 99th percentile 63 against 100), so the Glen Shields borders do not split the freeway objects (pass 90%).
  Not usable for cross-dataset maps.
- `density` (points x range^2) depends on the viewing side and range (83-84% at 45-180 deg on Glen Shields).

## Step 3: what a key would save (Glen Shields validation)

Script: [feature_key.py](../scripts/study/feature_key.py). The engine's lookup of every query, with each design
of step 2 as a class key: a map triple is stored under the class triple of its objects; a query triple probes
every class triple its objects allow. Counted per query: examined map triples (all triples of the probed grid
cells) and those the key keeps; lookup rows (candidates) and those kept; rows at the true pose and those
kept. No Glen Shields validation query reaches the cap, so the factor on candidates is exact here.

Cells: factor on examined triples / factor on candidates / share of the true rows kept (pooled over the
queries of the set). 414 in-map queries, 109 not in map.

| design (step 2, per object) | A | B | B2 | C | D | E | all in map |
|---|---|---|---|---|---|---|---|
| hmean 90% | 4.82 / 3.06 / 88.9% | 4.27 / 2.74 / 94.4% | 4.43 / 2.84 / 90.1% | 4.65 / 2.86 / 92.3% | 4.54 / 2.91 / 94.7% | 3.98 / 2.50 | 4.64 / 2.90 / 92.2% |
| hmean 95% | 2.50 / 1.99 / 94.9% | 2.26 / 1.79 / 97.4% | 2.30 / 1.81 / 95.3% | 2.43 / 1.90 / 97.4% | 2.34 / 1.86 / 98.2% | 2.35 / 1.82 | 2.41 / 1.90 / 96.9% |
| hmean 99% | 1.30 / 1.23 / 98.4% | 1.28 / 1.21 / 99.3% | 1.28 / 1.21 / 98.6% | 1.35 / 1.27 / 99.5% | 1.30 / 1.23 / 99.7% | 1.39 / 1.30 | 1.32 / 1.25 / 99.2% |
| top 90% | 5.33 / 3.67 / 87.4% | 5.30 / 3.70 / 89.6% | 5.35 / 3.73 / 83.6% | 5.03 / 3.44 / 89.0% | 5.20 / 3.75 / 91.7% | 4.99 / 3.12 | 5.13 / 3.55 / 88.9% |
| top 95% | 2.75 / 2.19 / 94.1% | 2.70 / 2.14 / 95.1% | 2.70 / 2.14 / 93.0% | 2.65 / 2.10 / 95.7% | 2.65 / 2.15 / 97.1% | 2.90 / 2.09 | 2.67 / 2.13 / 95.4% |
| density 90% | 3.41 / 3.32 / 88.7% | 2.75 / 2.66 / 90.8% | 2.84 / 2.76 / 87.3% | 3.64 / 3.50 / 85.2% | 3.18 / 3.06 / 88.6% | 2.97 / 2.96 | 3.43 / 3.32 / 87.3% |
| slice0 90% | 5.00 / 4.24 / 73.7% | 4.59 / 3.95 / 83.4% | 4.61 / 4.11 / 76.4% | 4.40 / 3.89 / 78.7% | 4.21 / 3.78 / 82.4% | 8.61 / 6.53 | 4.47 / 3.94 / 78.8% |
| hmean + density 90% | 5.70 / 3.87 / 89.9% | 4.43 / 3.07 / 93.5% | 4.72 / 3.26 / 88.1% | 5.59 / 3.74 / 90.7% | 5.02 / 3.44 / 94.0% | 4.40 / 3.09 | 5.40 / 3.66 / 91.4% |
| hmean + density 95% | 2.79 / 2.23 / 94.9% | 2.24 / 1.84 / 97.2% | 2.30 / 1.87 / 95.5% | 2.71 / 2.15 / 96.3% | 2.45 / 1.99 / 97.8% | 2.40 / 1.93 | 2.63 / 2.11 / 96.4% |

Every design in `data/work/demos/scale/features/key/report_gs_validation.md` (34 designs). No in-map query
loses all its true rows, except slice0 at 90% (2 queries) and slice3 at 90% (3).

**Reading of step 3.**

- The true rows survive much better than "0.9 per object, 73% per triple": the 90% keys keep 87-92% of the
  true rows. Objects that form a true triple are well seen, so their features agree more often than an
  average true object pair.
- The candidates fall much less than random pairs predict: hmean at 90% passes 38% of random object pairs
  (5.5% of random triples), but keeps 34% of the candidates (factor 2.9). The candidates already agree in the
  triple descriptor, which holds the height differences of the three centroids; so their objects are similar in
  height, and the height key repeats part of what the descriptor knows.
- The examined triples fall more (4.6 times for hmean at 90%): the probed grid cells hold triples far from the
  probe, which the key splits better.
- Against the rule (candidates at least 3 times fewer): only the 90% designs reach it or come close: hmean
  2.90 (92.2% of true rows), top 3.55 (88.9%), density 3.32 (87.3%), hmean + density 3.66 (91.4%). Whether
  losing 8-11% of the true rows costs recall is measured in step 4.

**Freeway, the Glen Shields designs applied unchanged** (the 1,188 stretch queries; only lookup rows whose
three map objects lie in the stretches can be tested: 10% of the examined triples and 10% of the candidates;
all rows at the true pose). Same cells; "rel" = borders at the same quantile levels of the freeway's own map
objects (a relative quantity):

| design | FA (597) | FB (192) | FC 15-30 m | FC 30-50 m | all in map | rel borders, all | queries losing every true row (of 1,147 with one) |
|---|---|---|---|---|---|---|---|
| hmean 90% | 2.67 / 1.62 / 90.0% | 2.86 / 1.86 / 92.0% | 2.92 / 1.80 / 82.4% | 1.80 / 1.29 / 93.7% | 2.54 / 1.61 / 89.9% | 2.59 / 1.66 / 91.4% | 14 |
| top 90% | 2.87 / 1.75 / 87.8% | 3.16 / 2.07 / 86.1% | 2.97 / 1.86 / 82.9% | 1.97 / 1.38 / 92.9% | 2.73 / 1.73 / 87.3% | 2.96 / 1.85 / 89.3% | 17 |
| top 95% | 2.07 / 1.46 / 94.8% | 2.18 / 1.61 / 94.3% | 2.15 / 1.54 / 90.5% | 1.57 / 1.22 / 97.6% | 2.00 / 1.44 / 94.5% | 2.00 / 1.45 / 95.4% | 5 |
| density 90% | 2.84 / 2.69 / 91.6% | 2.98 / 2.91 / 91.3% | 2.69 / 2.60 / 85.5% | 2.61 / 2.48 / 87.1% | 2.79 / 2.66 / 91.1% | 2.88 / 2.68 / 90.2% | 20 |
| hmean + density 90% | 3.37 / 2.14 / 91.4% | 3.51 / 2.41 / 93.1% | 3.56 / 2.34 / 86.1% | 2.32 / 1.70 / 93.8% | 3.20 / 2.11 / 91.4% | 3.08 / 2.07 / 92.3% | 15 |

- On the freeway the height key saves half as much as on Glen Shields: top at 90% 1.73 times fewer candidates
  (Glen Shields 3.55), 2.73 times fewer examined triples (5.13), 87.3% of the true rows kept. The freeway
  objects are lower (map objects of the region, median top 1.78 m against 3.38 m on Glen Shields; 45% fall in
  the lowest of the 5 top classes against 20%), so a height class splits them less, and the far FC queries (30-50 m)
  gain least (1.38).
- Borders at the freeway's own quantiles help little (1.85 instead of 1.73).
- 17 of 1,147 stretch queries with rows at the true pose lose all of them (top at 90%); these are mostly FC
  queries with few true rows (median rows at the true pose 39 per query on the freeway, 116 on Glen Shields).
- Data: `data/work/demos/scale/features/key/report_freeway.md`.

**Probe multiplication.** With the margins of these designs a query object probes about 2 classes: top at 90%
2.1 of 5 classes (5% of the query objects probe one class), hmean at 90% 2.3 of 6. A query triple then probes
9.4 (top) or 11.8 (hmean) class triples, so a key built as sub-tables needs about 10 cell lookups per probe
instead of one, each in a table about 5 times smaller. The two-feature key hmean + density at 90% probes 16.5
of 48 class combinations per object and 4,444 class triples per query triple: not buildable as sub-tables.
(Glen Shields validation; the freeway gives 2.0 and 7.9 for top.)

**Key on fewer objects of the triple** (variant, to lower the probe multiplication; stored rows of step 1, Glen
Shields validation, top at 90%): class of object A only: 96.1% of the true rows kept, candidates 1.86 times
fewer, 2.1 probes per query triple; A and B: 92.1%, 2.78 times, about 4.4 probes; all three: 88.9%, 3.45 times
(3.55 in the exact count above), 9.4 probes. hmean at 90%: 97.2% / 1.80, 94.2% / 2.47, 92.2% / 2.81. The
objects add their factors nearly independently, so no position carries the key alone.

## Step 4: prototype on Glen Shields validation

Method `ours_engine_feat` ([feature_method.py](../scripts/study/feature_method.py), run through
[feature_run.py](../scripts/study/feature_run.py), configuration
[scale_features.toml](../configs/boreas/scale_features.toml)): the frozen `ours_engine_tri` with the class test.
Map object features: the median over the observations (from the map scans and map poses, as any map); query
features from the query scan (cached per frame). Two modes:

- `key`: the engine's lookup grid is wrapped; rows whose object pairs disagree are removed before the cap, as a
  key in the lookup would do. The count is unchanged. The examined triples are not reduced (the grid still
  examines them).
- `cos`: the engine option `feat_min_cos`, with the classes encoded as unit vectors (map: one-hot class
  combination; query: normalised indicator of the probed combinations; threshold 0.9 / sqrt(K));
  [test_object_features.py](../tests/test_object_features.py) checks that this cosine test equals the class
  test. It acts after the cap, on the candidates and on the count (a match whose classes disagree does not
  count).

Check of the wrapper: a key with one class (every row passes), 90 validation queries (15 per set, run
`scale-f-check-identity`): the same status as `engine-tri-val` for all 90, largest pose difference 1.1e-13.

Runs `scale-f-val-key` and `scale-f-val-cos` (standard runner, validation split, 523 queries; the first 176
queries of `scale-f-val-key` ran with the common ICP, the rest without, because the machine was loaded; the
after-ICP columns of these two runs are not reported). Reference: the frozen run `engine-tri-val`. Found =
answered and within 2 m and 5 deg before ICP; "no line" = the decision without a line applied offline to the
stored groups (ratio 3 at 5 m and a-contrario bound 0.01, as `scripts/study/freeway_decision.py`; nothing
tuned). Candidates = lookup rows that reach the fits, pooled over all 523 queries.

| method | A (69) | B (21) | B2 (21) | C (217) | D (86) | in-map found, line | in-map right, no line | E answered (109) | near / wrong place | candidates, factor |
|---|---|---|---|---|---|---|---|---|---|---|
| frozen `ours_engine_tri` | 69 | 21 | 21 | 203 | 73 | 387 (93.5%) | 384 (92.8%) | 0 | 0 / 0 | 1 |
| key: hmean 90% | 69 | 21 | 21 | 203 | 74 | 388 (93.7%) | 390 | 0 | 0 / 0 | 2.71 |
| key: hmean 95% | 69 | 21 | 21 | 203 | 73 | 387 (93.5%) | 387 | 0 | 0 / 0 | 1.85 |
| key: top 90% | 69 | 21 | 21 | 203 | 75 | 389 (94.0%) | 390 | 0 | 0 / 0 | 3.64 |
| key: top 95% | 69 | 21 | 21 | 204 | 75 | 390 (94.2%) | 389 | 0 | 0 / 0 | 2.12 |
| key: density 90% | 68 | 21 | 21 | 202 | 75 | 387 (93.5%) | 389 | 0 | 0 / 0 | 3.03 |
| key: hmean + density 90% | 69 | 21 | 21 | 204 | 75 | 390 (94.2%) | 395 | 0 | 0 / 0 | 3.33 |
| key: hmean + density 95% | 69 | 21 | 21 | 204 | 76 | 391 (94.4%) | 388 | 0 | 0 / 0 | 1.97 |
| cos: hmean 90% | 69 | 21 | 21 | 187 | 71 | 369 (89.1%) | 391 | 0 | 0 / 0 | 2.71 |
| cos: top 90% | 69 | 21 | 21 | 189 | 71 | 371 (89.6%) | 393 | 0 | 0 / 0 | 3.64 |
| cos: top 95% | 69 | 21 | 21 | 197 | 72 | 380 (91.8%) | 390 | 0 | 0 / 0 | 2.12 |
| cos: density 90% | 68 | 21 | 21 | 191 | 73 | 374 (90.3%) | 392 | 0 | 0 / 0 | 3.03 |
| cos: hmean + density 90% | 69 | 21 | 21 | 187 | 71 | 369 (89.1%) | 398 | 0 | 0 / 0 | 3.33 |

Tables per set with candidates and the decision without a line: `data/work/demos/scale/features/eval_val_key.md`
and `eval_val_cos.md`.

- **Key mode:** no design loses a query. Found with the frozen line 387-391 of 414 (frozen 387); C and D do not
  fall (C 202-204 against 203, D 73-76 against 73; density loses one query in A and one in C). No wrong answer,
  no not-in-map answer. With the decision without a line: 387-395 against 384.
- **Cos mode** (the engine option, which also filters the count): with the frozen line, C and D fall (C 187-197,
  D 71-73), because the count of the right group falls by the matches whose classes disagree and the line was
  calibrated without that. With the decision without a line it gains (390-398 against 384): the count of the
  false groups falls more than that of the right group, which helps the ratio test.
- **Choice (on validation only): `top` at 90% in key mode** (5 classes of the highest point above the local ground,
  borders 1.58, 2.74, 4.07, 5.31 m; query margin 0.78 m). It meets the rule on validation: candidates 3.64 times
  fewer (step 3: 3.55 pooled, examined triples 5.13 times fewer), 389 against 387 found, C and D do not fall,
  no wrong answer. Reasons over the others: largest factor of the single features; one metric feature that does
  not depend on the sensor (`density` depends on the beam count, intensity on the sensor scale); a single
  feature keeps the probe multiplication at about 9 class triples per query triple. The two-feature key
  hmean + density at 90% is as good in answers (390; 395 without a line) but not buildable as sub-tables
  (4,444 class triples per query triple); it is applied to test as a second variant only.

## Step 4: applied once to Glen Shields test

Run `scale-f-test` (standard runner, test split, all 4,442 queries: A 382, B 318, B2 318, C 1,529, D 1,280 in
map, E 615 not in map); reference: the frozen runs `engine-tri-test-ab`, `-c`, `-de`. Found = within 2 m and
5 deg before ICP; counts per set; candidates = lookup rows that reach the fits, mean of the per-set medians
weighted by the queries.

| method | A | B | B2 | C | D | in-map found, line | in-map right, no line | E answered | near / wrong place, line | near / wrong place, no line | candidates, factor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen `ours_engine_tri` | 382 | 318 | 318 | 1,527 | 1,273 | 3,818 (99.76%) | 3,816 | 0 | 0 / 0 | 0 / 0 | 1 |
| key: top 90% (chosen) | 382 | 318 | 318 | 1,523 | 1,273 | 3,814 (99.66%) | 3,808 | 0 | 0 / 0 | 1 / 0 | 4.21 |
| cos: top 90% | 382 | 318 | 318 | 1,518 | 1,265 | 3,801 (99.32%) | 3,812 | 0 | 0 / 0 | 1 / 0 | 4.21 |
| key: hmean + density 90% | 382 | 318 | 318 | 1,526 | 1,275 | 3,819 (99.79%) | 3,813 | 0 | 0 / 0 | 0 / 0 | 3.58 |

- The chosen key loses 4 of 3,827 in-map queries (0.10 points), all in C (1,523 against 1,527, 0.26 points); D
  is equal. Candidates fall 4.2 times (median per set 4,084-5,553 against 18,809-23,713). No wrong answer and
  no not-in-map answer with the frozen line.
- With the decision without a line (offline) the chosen key gives one near answer: query `b4bea66b67929392`
  (set D) is accepted with its top group 2.6 m and 1.6 deg off (count 37, second group 8); the frozen method
  answers it right (0.24 m). The key removed votes of the right group, and a group 2.6 m away won.
- The two-feature key keeps every query (3,819) at 3.6 times fewer candidates, but it cannot be built as
  sub-tables (step 3).
- After the common ICP (`--refine-only` on `scale-f-test`): found and still within 2 m and 5 deg, chosen key
  3,809 against 3,813 frozen (C 1,518 against 1,522; A, B, B2, D equal); (0.25 m, 2 deg) before / after ICP:
  key 3,761 / 3,789, frozen 3,769 / 3,793. hmean + density: 3,814 found after ICP, 3,767 / 3,794. cos mode:
  3,796 found after ICP.

## Step 4: the freeway subsample

Runs `scale-f-fw-top90-key` and `scale-f-fw-top90-cos` (configuration
[scale_features_freeway.toml](../configs/boreas/scale_features_freeway.toml), one process each, exclusive GPU
lock, 2.3 and 2.1 min): the 1,188 stretch queries (FA 597, FB 192, FC 399). Map object features exist only in
the stretches (71,663 of 626,189 map objects); every other map object counts as "every class". So the key
removes rows at the true pose (they lie in the stretches) but only a few false rows (90% of them come from map
triples outside the stretches): this run shows the cost of the key in found queries, not its gain from
reaching the cap later. Reference: the frozen runs `freeway-tri` and `freeway-tri-fc` on the same queries.

| method | FA (597) | FB (192) | FC 15-30 m (200) | FC 30-50 m (199) | all found, line | all right, no line | near / wrong place | queries at the cap |
|---|---|---|---|---|---|---|---|---|
| frozen `ours_engine_tri` | 583 (97.7%) | 176 (91.7%) | 63 (31.5%) | 51 (25.6%) | 873 (73.5%) | 891 | 0 / 0 | FA 68%, FC 79-88% |
| key: top 90% | 580 (97.2%) | 173 (90.1%) | 59 (29.5%) | 50 (25.1%) | 862 (72.6%) | 877 | 0 / 0 | the same |
| cos: top 90% | 577 (96.6%) | 172 (89.6%) | 54 (27.0%) | 47 (23.6%) | 850 (71.5%) | 862 | 0 / 0 | the same |

- The key costs 11 of 1,188 queries (0.9 points) with the line, 14 without; no wrong answer.
- After the common ICP (`--refine-only` on `scale-f-fw-top90-key`): every found answer of the key stays within
  2 m and 5 deg (580, 173, 59, 50); (0.25 m, 2 deg) before / after ICP: FA 576 / 580, FB 170 / 173, FC 15-30 m
  57 / 59, FC 30-50 m 47 / 50 (frozen, same queries: 579 / 583, 172 / 176, 60 / 63, 47 / 51). This is the cost
  side only: with features on the whole map, step 3 expects 1.73 times fewer candidates (top at 90%), so a
  capped query would reach later query triples (on the full freeway, 10 times the cap gave FA 94.7 to 97.2%).
  That gain is not measured here.
- A full measurement needs the features of all 22,003 map keyframes (about 45 min on 4 processes at the
  measured 7 frames per second); not done, as the brief limits the extraction to stretches.
