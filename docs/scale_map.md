# Map size at scale: which part of the map carries the matches

Agent "map", night of 2026-11-17. Items S6 B (oracle), S4 (stop list) and S6 A (thinning) of
[scale_plan.md](scale_plan.md). Frozen method: the triples `ours_engine_tri` (PyTorch engine). Settings are
chosen on Glen Shields validation only; freeway tables choose nothing. Ground truth is read only by the
evaluation scripts, never by a method.

Status: step 1 (oracle) done. Steps 2-4 below as they finish.

## 1. Map oracle (S6 B)

Script: [scripts/study/map_oracle.py](../scripts/study/map_oracle.py). Outputs:
`data/work/demos/scale/map/{gs_val,fw}_{queries.csv,objects.parquet,hits.npz,summary.txt}`.

**Method.** Per query of a stored run: the cached query objects are moved into the map with the true pose.

- Object match: the nearest map object (3D) within 0.8 m (the hash and count radius). Control: the same share
  at the true pose moved 10 m forward (chance level).
- Query triples: the engine's query rule (`core.tuples.query_pool`, largest span first, at most 1,024) and
  every ordering the engine probes. A probe has a **true hit** if a map triple in the stored map tuple list
  has, in the engine's pairing (probe order against canonical map order), each object within 0.8 m of its
  query object, its descriptor within the hash radius (0.8) of the probe, and an RMS of the three pair
  distances at the true pose of at most 0.5 m (the fit radius; an upper bound of the fit residual).
- Per query triple, three levels: all three objects matched; a map triple of such objects exists (any order);
  a true hit.
- Cap: candidates per probe from a k-d tree on the map descriptors, in the engine's probe order. A hit is
  **reached** if its probe starts before the cap of 400,000 candidates.
- Thinning bound: hits whose map triple holds only objects seen in at least 3, 5, 10 keyframes. These triples
  stay in a map with `min_obs` 3, 5, 10 (such a map also forms new triples, so this is a lower bound).

**Data.** Glen Shields validation, map `outbound`, run `engine-tri-val`, sets A, B, B2, C, D: all 414 queries.
Freeway, map `freeway`, runs `freeway-tri` and `freeway-tri-fc`: **every 5th query per set in route order**,
FA 1,136 of 5,679, FB 118 of 588, FC 991 of 4,955. The subsample finds 95% (FA), 92% (FB), 42% (FC); the full
sets 94.7%, 94.4%, 39.6%.

**Check against the engine.** On Glen Shields the oracle's candidate count equals the engine's (debug text)
in 392 of 414 queries; the others differ at the float32 border of the radius. The true hits per query
correlate with the votes of the engine's top group at 0.97 (the top group has 1.3 times more votes, median:
the regroup also takes candidates with residuals up to 1.5 m).

### 1.1 Per set, found and not found

obj 0.8 / 1.2: share of all query objects with a map object within 0.8 / 1.2 m. Control: the same within 0.8
m at a pose 10 m off. d: distance of the matched objects (median / 90th percentile, m). Triples: % of all query
triples with all three objects matched / with a map triple of them / with a true hit. Hits: true hits per query
(median); reached: median and share of all hits before the cap. Kept: % of the hits whose map triple holds only
objects seen in at least 3 / 5 / 10 keyframes.

| Set | n | found | obj 0.8 / 1.2 | control | d | triples: matched / exists / hit (%) | hits | reached | kept 3 / 5 / 10 |
|---|---|---|---|---|---|---|---|---|---|
| A | 69 | 69 (100%) | 67 / 76% | 7% | 0.29 / 0.62 | 43.2 / 20.5 / 14.1 | 181 | 181 (100%) | 87 / 68 / 38 |
| B | 21 | 21 (100%) | 75 / 85% | 10% | 0.31 / 0.63 | 55.9 / 28.3 / 22.3 | 351 | 351 (100%) | 89 / 71 / 39 |
| B2 | 21 | 21 (100%) | 71 / 81% | 10% | 0.33 / 0.64 | 44.3 / 19.5 / 14.2 | 217 | 217 (100%) | 87 / 66 / 37 |
| C found | 203 | | 56 / 67% | 7% | 0.34 / 0.67 | 33.3 / 14.3 / 9.6 | 134 | 134 (100%) | 89 / 70 / 42 |
| C not found | 14 | | 31 / 41% | 6% | 0.39 / 0.70 | 9.8 / 3.8 / 2.2 | 14 | 14 (100%) | 91 / 72 / 45 |
| D found | 73 | | 61 / 75% | 9% | 0.35 / 0.67 | 37.2 / 16.4 / 12.4 | 194 | 194 (100%) | 89 / 71 / 44 |
| D not found | 13 | | 35 / 49% | 5% | 0.43 / 0.71 | 8.9 / 1.9 / 0.7 | 7 | 7 (100%) | 83 / 51 / 31 |
| FA found | 1,077 | | 68 / 77% | 5% | 0.30 / 0.62 | 35.7 / 14.9 / 9.8 | 104 | 72 (75%) | 83 / 57 / 25 |
| FA not found | 59 | | 59 / 70% | 5% | 0.33 / 0.64 | 22.8 / 5.4 / 2.0 | 18 | 7 (32%) | 75 / 39 / 10 |
| FB found | 109 | | 66 / 75% | 5% | 0.31 / 0.63 | 34.8 / 13.6 / 8.4 | 106 | 85 (84%) | 89 / 71 / 42 |
| FB not found | 9 | | 59 / 69% | 7% | 0.34 / 0.63 | 26.6 / 5.7 / 2.1 | 19 | 7 (30%) | 84 / 63 / 29 |
| FC found | 412 | | 47 / 55% | 4% | 0.34 / 0.66 | 19.4 / 5.6 / 3.4 | 31 | 23 (84%) | 89 / 72 / 44 |
| FC not found | 579 | | 34 / 43% | 3% | 0.39 / 0.69 | 9.2 / 1.4 / 0.7 | 4 | 3 (62%) | 85 / 62 / 30 |

FC per distance band to the map drive:

| Band | n | found | obj 0.8 / 1.2 | d | triples: matched / exists / hit (%) | hits | reached |
|---|---|---|---|---|---|---|---|
| 15-20 m | 92 | 65 (71%) | 52 / 61% | 0.33 / 0.65 | 20.7 / 6.5 / 4.1 | 34 | 34 (93%) |
| 20-25 m | 87 | 64 (74%) | 51 / 60% | 0.35 / 0.67 | 21.6 / 5.6 / 3.2 | 30 | 25 (87%) |
| 25-30 m | 13 | 12 (92%) | 56 / 65% | 0.32 / 0.65 | 27.3 / 8.0 / 5.2 | 66 | 66 (90%) |
| 30-35 m | 141 | 79 (56%) | 41 / 50% | 0.35 / 0.67 | 14.3 / 4.6 / 2.8 | 23 | 16 (82%) |
| 35-40 m | 204 | 65 (32%) | 38 / 47% | 0.37 / 0.68 | 11.3 / 2.5 / 1.4 | 10 | 5 (67%) |
| 40-45 m | 339 | 112 (33%) | 37 / 45% | 0.38 / 0.68 | 11.3 / 2.0 / 1.0 | 7 | 5 (69%) |
| 45-50 m | 115 | 15 (13%) | 34 / 42% | 0.38 / 0.69 | 9.8 / 1.4 / 0.7 | 6 | 2 (53%) |

FC per range of the query object from the sensor (all FC objects): within 0.8 m 23% (0-20 m), 32% (20-40 m),
45% (40-60 m), 43% (60-100 m). FA: 60, 65, 68, 70%. On the far carriageway the objects near the query are the
ones the map drive saw worst.

**How many true hits a query needs** (found share per bin of reached hits; queries of both tables):

| reached hits | 0 | 1-4 | 5-9 | 10-19 | 20-49 | 50-99 | 100+ |
|---|---|---|---|---|---|---|---|
| Glen Shields validation | 0 of 1 | 3 of 9 | 8 of 15 (53%) | 18 of 24 (75%) | 36 of 39 (92%) | 59 of 62 | 263 of 264 |
| freeway subsample | 0 of 126 | 9 of 286 (3%) | 48 of 194 (25%) | 197 of 264 (75%) | 413 of 440 (94%) | 475 of 477 | 456 of 458 |

A query needs about 10-20 true hits that the lookup reaches. With 5-9 the larger map finds half as often as
Glen Shields (25 against 53%): more false votes compete.

### 1.2 Which map objects carry the matches

Map objects within 60 m (horizontal) of the true query position, by the number of keyframes that saw them.
Matched = the nearest map object of a query object within 0.8 m. Summed over the queries of the set.

| Set | class | share of the map near the query | matched (p) | share of all matches |
|---|---|---|---|---|
| Glen Shields A | 2 | 38% | 0.03 | 18% |
| | 3-5 | 37% | 0.04 | 29% |
| | 6-10 | 15% | 0.07 | 19% |
| | > 10 | 10% | 0.19 | 34% |
| Glen Shields C | 2 / 3-5 / 6-10 / > 10 | 39 / 37 / 15 / 10% | 0.02 / 0.03 / 0.05 / 0.14 | 20 / 29 / 19 / 33% |
| FA | 2 / 3-5 / 6-10 / > 10 | 39 / 37 / 15 / 9% | 0.03 / 0.05 / 0.08 / 0.20 | 19 / 30 / 21 / 30% |
| FB | 2 / 3-5 / 6-10 / > 10 | 38 / 37 / 14 / 11% | 0.02 / 0.04 / 0.06 / 0.17 | 18 / 26 / 19 / 38% |
| FC | 2 / 3-5 / 6-10 / > 10 | 39 / 37 / 15 / 9% | 0.03 / 0.04 / 0.06 / 0.14 | 21 / 29 / 19 / 30% |

(B, B2, D in `gs_val_summary.txt`: the same pattern; objects seen in more than 10 keyframes are 7% of their map
near the query and carry 25-27% of the matches.)

A map object seen in more than 10 keyframes is matched 5.6-7.6 times as often as one seen in 2 (p 0.14-0.20
against 0.02-0.03). But the objects seen in at most 5 keyframes are 75-80% of the map and still carry 44-57% of
the matches. For triples the loss multiplies: of the true hits, only 82-89% have all three objects seen in at
least 3 keyframes, 56-71% in at least 5, 25-44% in at least 10 (table 1.1). FA, the same driving direction as the map, depends most on the
short-lived objects (25% kept at 10).

### 1.3 Distance of a one-sided view to the merged map object

A map object is the mean of the observations of several keyframes (2 m apart; median 3 keyframes) that were
merged within 0.6 m. A query scan sees one side of an object. Distance of a query object to its nearest map
object at the true pose (all objects of the set; `*_objects.parquet`):

| Set | view | within 0.2 / 0.4 / 0.6 / 0.8 / 1.2 / 2.0 m | matched: median / p90 |
|---|---|---|---|
| Glen Shields A | same direction | 20 / 45 / 60 / 67 / 76 / 84% | 0.29 / 0.62 m |
| Glen Shields B | opposite | 20 / 49 / 65 / 75 / 85 / 94% | 0.31 / 0.63 m |
| FA | same direction | 19 / 46 / 60 / 68 / 77 / 86% | 0.30 / 0.62 m |
| FB | opposite, map drive within 15 m | 17 / 43 / 57 / 66 / 75 / 86% | 0.31 / 0.63 m |
| FC | opposite, 15-50 m | 7 / 22 / 33 / 39 / 48 / 60% | 0.36 / 0.68 m |

The opposite view (FB, Glen Shields B) is as close to the map object as the same view (FA, A): 66-75% within
0.8 m, median 0.31 m. From 0.8 to 1.2 m the share grows by 8-14 points in every set; these objects are
displaced, not absent, and a larger radius would also take more false matches (control 3-10% at 0.8 m). Of the
matched objects, 20-29% lie at 0.5-0.8 m.

### 1.4 Verdict for the submap question

- **The map cannot be thinned to stable objects.** Objects seen in more than 10 keyframes are 7-11% of the map
  near a query and are matched 5.6-7.6 times as often as objects seen in 2 keyframes, but objects seen in at
  most 5 keyframes still carry 44-57% of the object matches. Of the true triple hits only 25-44% consist of
  objects seen in at least 10 keyframes and 56-71% of objects seen in at least 5 (FA 25% and 56%). The engine runs of
  step 3 measure what this costs in recall.
- **A complete object is within the radius of its one-sided view for most objects.** Two thirds of the query
  objects lie within 0.8 m of a merged map object (Glen Shields 55-75%, FA 68%, FB 66%), at 0.30 m median and
  0.62-0.68 m at the 90th percentile; a view from the opposite direction is not farther (FB 0.31 / 0.63 m, Glen
  Shields B 0.31 / 0.63 m). A submap object that moves the centroid by a similar amount (0.3 m) keeps most
  matches; the 20-29% of the matched objects at 0.5-0.8 m are at risk.
- **The far carriageway (FC) fails for another reason.** Only 39% of its objects have a map object within 0.8
  m (23% of the objects within 20 m of the sensor), 3.2% of its query triples exist in the map and 1.8% are
  hits; not-found FC queries have 4 hits (median). The map lacks the objects or the triples, not the precision.
- **The cap hides a quarter of the hits on the freeway.** On FA 25% of the true hits come after the cap of
  400,000 candidates (Glen Shields: none); for not-found FA and FB queries 68-70%. Uncapped candidates, median:
  672,000 (FA), 1.08 million for not-found FA queries. Fewer candidates per probe (stop list, S4) or a larger
  cap (S2) reach them.
- **Most matched objects do not make a map triple.** On FA 35% of the query triples have all three objects
  matched, but only 14% exist as a map triple: the map forms triples inside each keyframe view from the 8
  nearest objects, and a query scan has other neighbours. This is the largest loss after the object match
  itself; a submap with the same per-view rule does not change it.
