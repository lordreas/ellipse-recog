# Map size at scale: which part of the map carries the matches

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "map", night of 2026-11-17. Items S6 B (oracle), S4 (stop list) and S6 A (thinning) of
[scale_plan.md](scale_plan.md). Frozen method: the triples `ours_engine_tri` (PyTorch engine). Settings are
chosen on Glen Shields validation only; freeway tables choose nothing. Ground truth is read only by the
evaluation scripts, never by a method.

Status: all four steps done, plus one further variant (section 5). Runs, caches and tables:
`data/work/runs/scale-m-*`, `data/work/demos/scale/map/`.

## Summary

- **Which part of the map carries the matches.** Objects seen in more than 10 keyframes are matched 5.6-7.6
  times as often as objects seen in 2, but the objects seen in at most 5 keyframes are 75-80% of the map and carry
  44-57% of the matches (section 1.2). Of the triples, the 13% that are formed in at least two map views carry
  49-55% of the true hits (section 5).
- **Submap question.** A one-sided view lies within the 0.8 m radius of the merged map object for two thirds of
  the objects (median 0.30 m), and the view from the opposite direction is not farther (section 1.3). The
  far-carriageway queries (FC) fail because objects and triples are missing from the map, not because of
  centroid error.
- **Stop list (S4), chosen on Glen Shields validation: `cap_random`, 20% of the triples removed.** Glen Shields
  test 3,821 of 3,827 found (frozen 3,818); freeway FA 95.5% (frozen 94.7%), FB 95.2% (94.4%), FC 41.3% (39.6%);
  no wrong answer; no 5 km segment of the route loses. Map 20% smaller, candidates 0.8 times per query on the freeway
  (cap limited), 0.5 times on the Glen Shields not-in-map queries (E).
- **Thinning (S6 A).** Under the frozen line no switch qualifies; the losses come from the line, not the votes
  (the top group stays at the truth). Under the decision without a line `min_obs` 3 qualifies; with the stop list
  it has 58% of the freeway triples and gives FC 2,167 right (frozen 2,052), 0 wrong.
- **Map memory on the freeway (GPU, measured):** frozen 51.0 MB per km, stop list 41.0, `min_obs` 3 + stop list
  29.6. **Only the multi-view rule (section 5) meets the 10 MB per km budget:** 12.8% of the triples, 410 MB = 7.1
  MB per km, candidates 0.16 times, 98.4% found on Glen Shields test and 90.9% on FA (frozen 94.7%), no wrong
  place.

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

## 2. Stop list for crowded lookup cells (S4)

**Change (map only, off by default).** `core.tuples.select_map_tuples` keeps a subset of the map triples when the
engine map is built; `ours_engine` takes it as the method parameter `map_select = {rule, drop}` and names its
engine cache after it (`methods/ours_engine.engine_cache_path`; the frozen cache names do not change, checked
by [tests/test_map_select.py](../tests/test_map_select.py)). Cells: side 1.6 m (2 x hash radius) in the 5-number
descriptor space, origin 0. Rules:

- `cap_span`: at most K triples per cell; the K with the longest horizontal |AB| stay;
- `cap_random`: at most K triples per cell, a fixed pseudo-random choice (hash of the object ids);
- `drop_cells`: every triple of a cell with more than L triples goes.

The limit is the relative quantity `drop`, the share of the map triples removed: K (or L) is the smallest
value that removes at most this share. The same share gives a larger K on a larger map: at 10% removed, K = 520
triples per cell on Glen Shields (3.0 x the median occupancy seen by a triple, 171) and 7,271 on the freeway
(4.5 x 1,610). A fixed multiple of the median would remove more on the freeway. Only the share is tested here.

**Variant "votes with a weight that falls with the occupancy": not built.** It needs an engine change in
`core/engine.py` (not owned by this agent): a weight per map triple stored with the map tuples (for example
min(1, K / n) for a triple in a cell with n triples), passed as the candidate weight to `vote_groups` and
`distinct_count`, and the triples' check `vote_weight == 'count'` relaxed for it. The engine already sums
weights when `weight` is given (the covariance path); about 10 lines.

**Kernel method.** `ours_gpu.engine_map` computes its cache name from `map_key` alone, so it does not see a
selection. It needs the parameter `map_select` and a call of `methods.ours_engine.engine_cache_path(workdir,
ecfg, map_select)` (or `build_engine`) instead of its own name rule. Not edited here (agent kernels owns the
file).

### 2.1 Offline: do the true hits lie in the crowded cells?

Script [scripts/study/map_stop_oracle.py](../scripts/study/map_stop_oracle.py) on the true hits of section 1.
Expected candidates: probes distributed like the map triples (a cell with n triples, k of them kept, gives n x
k of n x n). Hits reached: hits whose probe starts before the cap today (a stop list also lets the lookup reach
later probes; not modelled).

The 10% of the triples in the most crowded cells hold 5.0% of the true hits on Glen Shields and 2.4% on the
freeway; the 20% hold 15.7% and 8.0%.

| Map | rule | removed | K or L (x median) | expected candidates kept | hits kept | hits reached kept | queries with >= 10 hits |
|---|---|---|---|---|---|---|---|
| Glen Shields | cap_span | 5% | 845 (4.9) | 75% | 98.1% | 98.1% | 389 -> 388 |
| | cap_span | 10% | 520 (3.0) | 61% | 94.3% | 94.3% | 389 -> 387 |
| | cap_span | 20% | 271 (1.6) | 42% | 82.0% | 82.0% | 389 -> 379 |
| | cap_span | 30% | 164 (1.0) | 30% | 67.4% | 67.4% | 389 -> 373 |
| | cap_random | 10% | 520 (3.0) | 61% | 93.4% | 93.4% | 389 -> 384 |
| | cap_random | 20% | 271 (1.6) | 42% | 81.3% | 81.3% | 389 -> 379 |
| | drop_cells | 5% | 1,580 (9.2) | 71% | 98.3% | 98.3% | 389 -> 388 |
| | drop_cells | 10% | 1,029 (6.0) | 54% | 95.0% | 95.0% | 389 -> 388 |
| | drop_cells | 20% | 581 (3.4) | 34% | 84.3% | 84.3% | 389 -> 381 |
| | drop_cells | 30% | 372 (2.2) | 22% | 70.7% | 70.7% | 389 -> 376 |
| Freeway (subsample) | cap_span | 5% | 11,437 (7.1) | 75% | 99.0% | 99.9% | 1,773 -> 1,771 |
| | cap_span | 10% | 7,271 (4.5) | 60% | 97.0% | 99.2% | 1,773 -> 1,766 |
| | cap_span | 20% | 3,547 (2.2) | 38% | 89.6% | 94.7% | 1,773 -> 1,727 |
| | cap_span | 30% | 1,906 (1.2) | 25% | 79.7% | 86.6% | 1,773 -> 1,670 |
| | cap_random | 20% | 3,547 (2.2) | 38% | 89.1% | 94.2% | 1,773 -> 1,728 |
| | drop_cells | 5% | 20,344 (12.6) | 71% | 99.1% | 99.9% | 1,773 -> 1,772 |
| | drop_cells | 10% | 14,755 (9.2) | 53% | 97.6% | 99.6% | 1,773 -> 1,765 |
| | drop_cells | 20% | 8,386 (5.2) | 30% | 92.0% | 97.2% | 1,773 -> 1,740 |
| | drop_cells | 30% | 4,714 (2.9) | 17% | 81.6% | 89.5% | 1,773 -> 1,670 |

(All 24 rows in `{gs_val,fw}_stop_oracle.csv`; `cap_random` is within 1 point of `cap_span` everywhere.)

Reading: the crowded cells hold few true hits. Dropping whole crowded cells removes the most expected
candidates per hit lost: on the freeway, removing 20% of the triples this way keeps 92% of the hits and 30% of
the expected candidates.

### 2.2 Choice rule (fixed before the engine results were read)

On Glen Shields validation (414 in-map queries, 109 not-in-map queries of set E), against the reference
`tri_ref` (= `ours_engine_tri`, 387 found): a variant qualifies if it gives no wrong answer (near, wrong place,
answer on E) and finds at least 385 queries (at most 2 fewer, 0.5%). Stop list: the qualifying variant with the
fewest candidates per query (median). Thinning (section 3): the qualifying variant with the smallest map. The
validation set is small; 2 queries are within its noise, so the rule prefers the safe side.

### 2.3 Engine runs on Glen Shields validation

Runs `scale-m-stop-span-val` (with `tri_ref`), `scale-m-stop-rand-val`, `scale-m-stop-drop-val`; config
[configs/boreas/scale_map.toml](../configs/boreas/scale_map.toml); table script
[scripts/study/map_table.py](../scripts/study/map_table.py) (`gs_val_stop_table.csv`). 523 queries: 414 in map
(A 69, B 21, B2 21, C 217, D 86) and 109 not in map (E). Frozen line (24 + 0.13 N). Found = answered and within
2 m and 5 deg before ICP, % of the 414 in-map queries; after ICP: still within 2 m and 5 deg. Map memory: the
engine cache loaded alone in a fresh process (GPU allocation); per km of the 4.51 km map drive. Candidates: per
query, median over all 523 (no query reaches the cap of 400,000). Wrong: near (2-15 m) / wrong place (> 15 m)
/ answers on E. Ratio: candidates per query against `tri_ref` on the same query (median); lost / gained: queries
found by only one of the two.

`tri_ref` gives the same answers as the frozen run `engine-tri-val` (387 found, same per set).

| Variant | triples | map MB (per km) | candidates | ratio | found (of 414) | after ICP | wrong | lost / gained | A / B / B2 / C / D found |
|---|---|---|---|---|---|---|---|---|---|
| tri_ref (frozen) | 4,181,876 | 380 (84) | 45,003 | 1 | 387 (93.5%) | 378 | 0 / 0 / 0 | | 69 / 21 / 21 / 203 / 73 |
| span 5% | 3,972,977 | 362 (80) | 43,777 | 0.99 | 385 (93.0%) | 377 | 0 / 0 / 0 | 2 / 0 | 69 / 21 / 21 / 201 / 73 |
| span 10% | 3,763,968 | 344 (76) | 40,130 | 0.91 | 385 (93.0%) | 376 | 0 / 0 / 0 | 2 / 0 | 69 / 21 / 21 / 201 / 73 |
| span 20% | 3,346,806 | 309 (68) | 30,490 | 0.70 | 385 (93.0%) | 377 | 0 / 0 / 0 | 4 / 2 | 69 / 21 / 21 / 200 / 74 |
| span 30% | 2,932,323 | 274 (61) | 22,928 | 0.52 | 379 (91.5%) | 372 | 0 / 0 / 0 | 9 / 1 | 69 / 21 / 20 / 198 / 71 |
| random 5% | 3,972,977 | 362 (80) | 43,219 | 0.98 | 386 (93.2%) | 378 | 0 / 0 / 0 | 1 / 0 | 69 / 21 / 21 / 202 / 73 |
| random 10% | 3,763,968 | 344 (76) | 39,629 | 0.89 | 385 (93.0%) | 377 | 0 / 0 / 0 | 2 / 0 | 69 / 21 / 21 / 201 / 73 |
| **random 20%** | 3,346,806 | 309 (68) | 30,332 | 0.69 | **386 (93.2%)** | 379 | 0 / 0 / 0 | 3 / 2 | 69 / 21 / 21 / 201 / 74 |
| random 30% | 2,932,323 | 274 (61) | 22,894 | 0.52 | 382 (92.3%) | 375 | 0 / 0 / 0 | 7 / 2 | 69 / 21 / 21 / 198 / 73 |
| drop cells 5% | 3,973,900 | 362 (80) | 43,967 | 1.00 | 386 (93.2%) | 378 | 0 / 0 / 0 | 1 / 0 | 69 / 21 / 21 / 202 / 73 |
| drop cells 10% | 3,764,686 | 344 (76) | 40,471 | 0.95 | 386 (93.2%) | 378 | 0 / 0 / 0 | 1 / 0 | 69 / 21 / 21 / 202 / 73 |
| drop cells 20% | 3,347,413 | 309 (68) | 29,935 | 0.70 | 384 (92.8%) | 376 | 0 / 0 / 0 | 5 / 2 | 69 / 21 / 21 / 200 / 73 |
| drop cells 30% | 2,930,978 | 274 (61) | 21,315 | 0.49 | 381 (92.0%) | 373 | 0 / 0 / 0 | 6 / 0 | 69 / 21 / 21 / 198 / 72 |

(The map memory follows the triples: 89 bytes per triple plus 26 MB for the 68,699 objects.)

**Choice (rule of 2.2): `cap_random`, 20% of the triples removed.** It finds 386 of 414 (reference 387) with
no wrong answer and the fewest candidates of the qualifying variants (30,332, 0.69 times the reference per
query). Span 20% is within 160 candidates of it (385 found). Drop cells 20% has fewer candidates (29,935) but
finds 384 and misses the rule by one query. No variant gives a wrong answer. On Glen Shields the candidates fall
less than the triples' share suggests (20% of the triples, 31% of the candidates): the map is small and few
cells are crowded (on the freeway the oracle expects 62% fewer candidates at the same share, section 2.1).

## 3. Thinning with the existing switches (S6 A)

Run `scale-m-thin-val` (six methods of [configs/boreas/scale_map.toml](../configs/boreas/scale_map.toml), each
with its own map folder and engine cache), same queries and columns as 2.3. Oracle of section 1 on each variant
map: `gs_val_tri_*_{queries.csv,summary.txt}` (`map_oracle.py --map-of-run`).

| Variant | objects | triples | candidates | found (of 414) | after ICP | wrong | A / B / B2 / C / D found |
|---|---|---|---|---|---|---|---|
| frozen (`tri_ref`) | 68,699 | 4,181,876 | 45,003 | 387 (93.5%) | 378 | 0 / 0 / 0 | 69 / 21 / 21 / 203 / 73 |
| `min_obs` 3 | 40,440 | 3,113,642 | 35,078 | 364 (87.9%) | 360 | 0 / 0 / 0 | 69 / 21 / 21 / 186 / 67 |
| `min_obs` 5 | 19,459 | 1,819,683 | 21,392 | 333 (80.4%) | 333 | 0 / 0 / 0 | 66 / 20 / 19 / 166 / 62 |
| `min_obs` 10 | 6,843 | 585,790 | 6,592 | 167 (40.3%) | 167 | 0 / 0 / 0 | 50 / 15 / 14 / 63 / 25 |
| `keyframe_stride` 2 | 36,823 | 1,827,392 | 20,674 | 353 (85.3%) | 351 | 0 / 0 / 0 | 68 / 21 / 20 / 179 / 65 |
| `keyframe_stride` 5 | 13,618 | 508,268 | 6,096 | 278 (67.1%) | 278 | 0 / 0 / 0 | 58 / 20 / 17 / 129 / 54 |
| `merge_radius` 1.0 m | 59,297 | 4,329,139 | 44,094 | 381 (92.0%) | 374 | 0 / 0 / 0 | 69 / 21 / 21 / 196 / 74 |

Map memory on the GPU (MB, per km of the 4.51 km drive): frozen 380 (84), `min_obs` 3 290 (64), `min_obs` 5 178
(39), `min_obs` 10 75 (17), `keyframe_stride` 2 179 (40), `keyframe_stride` 5 67 (15), `merge_radius` 1.0 391 (87).

Oracle on the variant maps (all query objects of the 414 queries; hits = true hits per query, median; >= 10 /
>= 20: queries with at least that many hits):

| Variant | obj 0.8 / 1.2 | d (median / p90) | triples: matched / exists / hit (%) | hits | >= 10 | >= 20 |
|---|---|---|---|---|---|---|
| frozen | 60 / 71% | 0.33 / 0.66 | 35.9 / 15.9 / 11.2 | 143 | 389 | 365 |
| `min_obs` 3 | 51 / 61% | 0.33 / 0.66 | 27.7 / 14.8 / 10.5 | 137 | 385 | 360 |
| `min_obs` 5 | 39 / 46% | 0.31 / 0.66 | 18.3 / 12.3 / 8.9 | 114 | 370 | 344 |
| `min_obs` 10 | 23 / 27% | 0.26 / 0.62 | 9.1 / 7.9 / 5.8 | 66 | 335 | 307 |
| `keyframe_stride` 2 | 49 / 60% | 0.34 / 0.67 | 25.4 / 11.9 / 8.4 | 98 | 370 | 339 |
| `keyframe_stride` 5 | 31 / 39% | 0.32 / 0.67 | 12.6 / 7.0 / 5.0 | 53 | 337 | 298 |
| `merge_radius` 1.0 m | 58 / 72% | 0.39 / 0.70 | 32.7 / 15.4 / 9.8 | 100 | 377 | 355 |

**Choice (rule of 2.2, frozen line): no thinning qualifies.** `min_obs` 3 loses 23 queries, `merge_radius` 1.0
loses 6 and has more triples. No variant gives a wrong answer.

**But the votes do not fail; the line does.** The top group (by count) lies at the true pose (2 m, 5 deg) as
often on the thinned maps as on the frozen one: 403 of 414 for `min_obs` 3 (frozen 401), 392 for `min_obs` 5,
369 for `min_obs` 10, 394 for `keyframe_stride` 2. The oracle agrees: `min_obs` 3 keeps 137 true hits per query
(frozen 143). The frozen line (count >= 24 + 0.13 N) counts query objects that land on a map object; a map with
fewer objects gives a smaller count at the right pose, and the line was calibrated on the frozen map.

### 3.1 The decision without a line on all variant runs (offline)

Script [scripts/study/map_decision.py](../scripts/study/map_decision.py): the rule of
`scripts/study/freeway_decision.py` (best group at least 3 times the best group more than 5 m away, and
a-contrario bound below 0.01), unchanged values, chance level measured on each variant's own map objects, on the
8 stored groups per query. Number of tested poses in the bound: the candidates of the query (`vote_total`) alone,
as in `freeway_decision.py`; the engine option (`decision = 'nfa'`) uses at least the number of map views, which
is stricter (lead: frozen FN 28 answers with the engine rule against 30 here). All "no line" columns of this
document use the candidates alone. Right = the best group within 2 m and 5 deg. User's decision D2 makes this the
acceptance rule from now on; the runs themselves keep the frozen line.

| Variant | top group at the truth | line: found | no line: right / wrong | answers on E (109) |
|---|---|---|---|---|
| frozen (`tri_ref`) | 401 | 387 | 384 / 0 | 0 |
| stop list random 20% | 405 | 386 | 391 / 0 | 0 |
| stop list random 30% | 402 | 382 | 386 / 0 | 0 |
| stop list span 20% | 402 | 385 | 387 / 0 | 0 |
| stop list drop cells 20% | 401 | 384 | 388 / 0 | 0 |
| stop list drop cells 30% | 399 | 381 | 385 / 0 | 0 |
| `min_obs` 3 | 403 | 364 | **389 / 0** | 0 |
| `min_obs` 5 | 392 | 333 | 373 / 0 | 0 |
| `min_obs` 10 | 369 | 167 | 344 / 0 | 0 |
| `keyframe_stride` 2 | 394 | 353 | 381 / 0 | 0 |
| `keyframe_stride` 5 | 383 | 278 | 360 / 0 | 0 |
| `merge_radius` 1.0 m | 405 | 381 | 387 / 0 | 0 |

(All 19 variants in `gs_val_decision.csv`; every stop list finds 384-391 without a line, none answers wrongly.)

Under the decision without a line every stop list up to 30% and `min_obs` 3 find at least as many queries as
the frozen map (384), with no wrong answer. `min_obs` 10 keeps 89% of the right top groups (369 of 414) with
10% of the objects and 14% of the triples; the bound rejects 25 of them. With this rule the same choice rule
picks the stop list `drop_cells` 30% (fewest candidates, 21,315) and the thinning `min_obs` 3 (smallest
qualifying map).

**What step 4 applies.** Primary, by the rule fixed before the results (frozen line): `cap_random` 20% on the
frozen map (`tri_stop`). Second, labelled variant, by the same rule under the decision without a line that D2
makes the acceptance rule: `min_obs` 3 with `cap_random` 20% (`tri_stop_minobs3`; the stop list as chosen in 2.3,
the thinning as chosen here; under the decision without a line the stop-list rule alone would pick `drop_cells`
30%, which was not run further). It is first run on Glen Shields validation to check that the combination still
qualifies.

### 3.2 The second variant on Glen Shields validation

Run `scale-m-combo-val`, method `tri_stop_minobs3` (`min_obs` 3, then `cap_random` 20% of its triples): 40,440
objects, 2,491,064 triples (60% of the frozen map), 21,425 candidates per query (median; frozen 45,003). Line:
365 found (88.2%; A 69, B 21, B2 21, C 185, D 69), 361 after ICP. Decision without a line: 392 right, 0 wrong
(frozen map 384), top group at the truth 403. No answer on E with either rule. It qualifies under the decision
without a line, not under the line.

## 4. Application: Glen Shields test and freeway

Variants (section 3): **`tri_stop_rand20`** = frozen map with the stop list `cap_random` 20% (primary, chosen by
the rule of 2.2 under the frozen line); **`tri_stop_minobs3`** = `min_obs` 3 and the same stop list on its
triples (second, chosen by the same rule under the decision without a line). Engine: PyTorch (`ours_engine`),
because the kernel method does not read `map_select` (section 2). Decision in the runs: the frozen line; the
decision without a line offline (`map_decision.py`). Reference: the stored frozen runs on the same queries.

### 4.1 Glen Shields test (A, B, B2, C, D, E; all 4,442 queries)

Runs `scale-m-test-{ab,c,de}` against `engine-tri-test-{ab,c,de}`. Candidates: frozen, median per set (in map) and
on E; variants, ratio against the frozen run on the same query (median per set); no query reaches the cap.

| Variant | triples | candidates (ratio, in map / E) | line: found of 3,827 in map | after ICP | no line: right / wrong | wrong (line) | answers on E (615) |
|---|---|---|---|---|---|---|---|
| frozen | 4,181,876 | 18,809-23,713 per set / 37,303 | 3,818 (99.76%) | 3,813 | 3,815 / 0 | 0 / 0 | 0 |
| stop list 20% | 3,346,806 | 0.88-0.93 / 0.50 | 3,821 (99.84%) | 3,816 | 3,816 / 0 | 0 / 0 | 0 |
| `min_obs` 3 + stop list | 2,491,064 | 0.66-0.73 / 0.36 | 3,807 (99.48%) | 3,802 | 3,818 / 0 | 0 / 0 | 0 |

Per set (line, found): frozen A 382, B 318, B2 318, C 1,527, D 1,273; stop list 382, 318, 318, 1,527, 1,276
(3 gained in D, none lost); `min_obs` 3 + stop list 382, 318, 317, 1,524, 1,266 (12 lost, 1 gained). After ICP
the common ICP moves 5 found answers of set C out of 2 m and 5 deg in each run (frozen C 1,522, stop list 1,522,
`min_obs` 3 + stop list 1,519). Glen
Shields test is nearly saturated (99.8% found), so it shows mainly that neither variant breaks anything: no
wrong answer, no answer on E, fewer candidates (E: half and a third).

### 4.2 Freeway (FA, FB, FC, FE, FN; all 16,647 queries; nothing chosen here)

Runs `scale-m-fw-{fab,fc,fen}` (both variants in one process per set group, exclusive GPU lock, GPU cap 26 GB,
`--no-refine`, then `--refine-only` with the tiled ICP) against `freeway-tri` and `freeway-tri-fc`. All queries
have status `ok` or `none`: no error. Map triples on the freeway: frozen 34,376,018; stop list 27,501,606 (K =
3,547 per cell, 2.2 times the median occupancy 1,610); `min_obs` 3: 375,714 objects, 24,855,575 triples, 19,884,744
after the stop list (K = 2,341).

Line (the frozen decision), found = answered and within 2 m and 5 deg before ICP, count and % of the set:

| Set | n | frozen | stop list 20% | `min_obs` 3 + stop list |
|---|---|---|---|---|
| FA same direction | 5,679 | 5,380 (94.7%) | 5,423 (95.5%) | 5,361 (94.4%) |
| FB opposite, < 15 m | 588 | 555 (94.4%) | 560 (95.2%) | 553 (94.0%) |
| FC opposite, 15-50 m | 4,955 | 1,963 (39.6%) | 2,045 (41.3%) | 1,821 (36.8%) |
| FE not in map (> 50 m) | 247 | 10 answered | 10 answered | 6 answered |
| FN not in map (Glen Shields) | 5,178 | 0 answered | 0 answered | 0 answered |
| near / wrong place (all sets) | | 0 / 0 | 0 / 0 | 0 / 0 |

All FE answers are at the right place (within 2 m and 5 deg; these frames see the map across the median, as in
the frozen runs). Same queries, lost / gained against the frozen run: stop list FA 20 / 63, FB 3 / 8, FC 62 / 144;
`min_obs` 3 + stop list FA 106 / 87, FB 11 / 9, FC 326 / 184.

Decision without a line (offline, `map_decision.py`; the frozen rows equal the lead's table in
[scale_plan.md](scale_plan.md) section 8): right / wrong.

| Set | frozen | stop list 20% | `min_obs` 3 + stop list |
|---|---|---|---|
| FA | 5,373 / 0 | 5,413 / 0 | 5,380 / 0 |
| FB | 554 / 0 | 564 / 0 | 556 / 0 |
| FC | 2,052 / 0 | 2,162 / 0 | 2,167 / 0 |
| FE | 23 / 0 | 21 / 0 | 22 / 0 |
| FN | 30 / 0 | 24 / 0 | 22 / 0 |

(FN answers are Glen Shields frames 50-102 m from the freeway drive that see it; at the right place, as the lead
found for the frozen run.)

Candidates per query on the same queries (median; share at the cap of 400,000; ratio against frozen, median):

| Set | frozen | stop list 20% | `min_obs` 3 + stop list |
|---|---|---|---|
| FA | 509,683; 78.6% | 439,580; 63.0%; 0.80 | 358,257; 42.1%; 0.63 |
| FB | 352,858; 43.5% | 272,610; 27.9%; 0.82 | 199,692; 18.5%; 0.62 |
| FC | 513,129; 80.4% | 443,350; 64.6%; 0.81 | 363,208; 42.6%; 0.64 |
| FE | 525,581; 85.4% | 461,092; 71.3%; 0.83 | 387,809; 47.4%; 0.65 |
| FN | 293,898; 26.2% | 226,052; 9.6%; 0.78 | 163,936; 4.8%; 0.57 |

The cap limits these numbers: most frozen queries stop at it. The stop list moves 16 points of FA queries below
the cap; the probes it reaches beyond the old cap explain the gained queries.

After the common ICP (FA, FB): every found answer stays within 2 m and 5 deg for all three, none moves to a wrong
place; (0.25 m, 2 deg) before / after ICP, FA: frozen 5,356 / 5,367, stop list 5,405 / 5,410, `min_obs` 3 + stop
list 5,347 / 5,348; FB: 550 / 553, 556 / 558, 547 / 551. On FC the common ICP moves answers away as it does for
the frozen run (log of 2026-11-17): found answers that leave 2 m and 5 deg after ICP, frozen 120 of 1,963 (32 of
them more than 15 m off), stop list 122 of 2,045 (29), `min_obs` 3 + stop list 112 of 1,821 (29); found after ICP
1,843, 1,923, 1,709. FE after ICP: 5 of 10, 6 of 10, 4 of 6 stay within 2 m and 5 deg. The variants do not change
this ICP effect; the methods themselves give no wrong answer.

**Recall per 5 km of the route** (`map_route.py`, `fw_stop_route.md`, `fw_minobs3_route.md`): the stop list loses
in no 5 km segment. In each of the 12 segments of FA and of FB + FC it gains at least as many queries as it loses
(largest loss: 12 of 498 queries in FB + FC km 5-10, with 12 gained). Regular posts along the road do not show
up as a loss. `min_obs` 3 + stop list loses under the line in km 30-55 (FA 9-17 per segment, FB + FC km 35-50:
34-64 per segment) and gains in km 0-10.

| km | FA frozen | FA stop list | FB + FC frozen | FB + FC stop list |
|---|---|---|---|---|
| 0-5 | 463 of 496 | 463 | 305 of 417 | 309 |
| 5-10 | 385 of 495 | 396 | 82 of 498 | 82 |
| 10-15 | 440 of 501 | 448 | 122 of 502 | 128 |
| 15-20 | 490 of 500 | 492 | 179 of 498 | 191 |
| 20-25 | 492 of 500 | 496 | 186 of 499 | 192 |
| 25-30 | 477 of 499 | 486 | 67 of 502 | 75 |
| 30-35 | 497 of 501 | 497 | 115 of 499 | 135 |
| 35-40 | 488 of 499 | 489 | 224 of 500 | 227 |
| 40-45 | 494 of 500 | 495 | 268 of 399 | 278 |
| 45-50 | 487 of 501 | 492 | 315 of 501 | 324 |
| 50-55 | 432 of 451 | 433 | 427 of 495 | 436 |
| 55-57 | 235 of 236 | 236 | 228 of 233 | 228 |

## 5. Further variant after the list: only triples formed in several map views

**Idea (from the oracle, not in the plan).** The map is the union of the triples of 22,003 (freeway) or 2,237
(Glen Shields) keyframe views. 87% of the map triples are formed in one view only; the 13% formed in at least
two views hold 55% (Glen Shields) and 49% (freeway) of the true hits. A triple formed in several views is to the
triples what an object seen in several keyframes is to the objects, but here the stable part carries the
matches (section 2.1 table rows `min_views`; `map_stop_oracle.py`). Rule: `map_select = {rule = "min_views",
views = 2}` (`core.tuples.map_tuple_views` counts the views with the map rule of `map_tuples`).

Oracle (true hits of section 1): Glen Shields 87.0% of the triples removed, 55.0% of the hits kept, expected
candidates 14%; queries with at least 10 hits 389 -> 357. Freeway 87.2% removed, 49.4% kept (49.7% of the reached
ones), expected candidates 16%; 1,773 -> 1,479. `min_views` 3: 96% removed, 30-36% kept.

Glen Shields validation (run `scale-m-views-val`; same columns as 2.3 and 3.1):

| Variant | triples | candidates | line: found (of 414) | after ICP | no line: right / wrong | wrong (line) | answers on E |
|---|---|---|---|---|---|---|---|
| frozen | 4,181,876 | 45,003 | 387 (93.5%) | 378 | 384 / 0 | 0 / 0 | 0 |
| `min_views` 2 | 543,242 (13%) | 7,408 | 371 (89.6%) | 364 | 375 / 0 | 0 / 0 | 0 |
| `min_views` 3 | 169,105 (4%) | 2,667 | 353 (85.3%) | 347 | 368 / 0 | 0 / 0 | 0 |

Per set (line), `min_views` 2: A 69, B 21, B2 20, C 193, D 68 of 69, 21, 21, 217, 86.

Map memory on the GPU: `min_views` 2 73 MB (16 MB per km; the 68,699 objects take 26 MB of it), `min_views` 3
43 MB (9 MB per km); frozen 380 MB (84).

`min_views` 2 does not meet the choice rule (it loses 16 queries under the line, 9 without a line), so it is not
the chosen setting. It is the only variant here that meets the map budget of the plan on the freeway (below: 7.1 MB per km). It is run on Glen Shields test and the freeway as a labelled further variant:

**Glen Shields test** (runs `scale-m-test-views-{ab,c,de}`; 4,442 queries): found 3,767 of 3,827 in-map queries
(98.4%; frozen 3,818): A 382, B 318, B2 317, C 1,495, D 1,255; after ICP 3,763. One near answer (D, 2.10 m and
2.3 deg before ICP, 0.06 m after; the right place just over the 2 m limit), no wrong place, no answer on E.
Without a line: 3,776 right, 0 wrong. Candidates 0.16 times the frozen run per query (median, every set).

**Freeway** (runs `scale-m-fw-views-{fab,fc,fen}`; 4,395,657 triples, 12.8%; map on the GPU 410 MB = 7.1 MB per
km, frozen 2,927 MB = 51.0):

| Set | n | frozen (line) | `min_views` 2 (line) | frozen (no line) | `min_views` 2 (no line) | candidates (median; at cap) |
|---|---|---|---|---|---|---|
| FA | 5,679 | 5,380 (94.7%) | 5,160 (90.9%) | 5,373 | 5,180 | 83,857; 3.0% (frozen 509,683; 78.6%) |
| FB | 588 | 555 (94.4%) | 536 (91.2%) | 554 | 538 | 44,198; 9.0% |
| FC | 4,955 | 1,963 (39.6%) | 1,652 (33.3%) | 2,052 | 1,868 (+1 near) | 81,668; 2.0% |
| FE | 247 | 10 answered | 12 answered | 23 | 27 | 91,507; 8.1% |
| FN | 5,178 | 0 answered | 0 answered | 30 | 21 | 37,512; 0.8% |

No near or wrong answer under the line; all FE answers at the right place. Without a line one FC answer is near
(best group 2.2 m and 1.4 deg off; the frozen run did not answer this query). After ICP (line): FA and FB keep
every found answer; FC 1,549 of 1,652 stay (22 more than 15 m off after ICP, the known ICP effect on the far
carriageway); FE 6 of 12. Per 5 km of the route (`fw_views_route.md`), FA loses 1-53 queries per segment (largest
at km 25-30: 477 -> 431); FB + FC loses most at km 15-20 and 30-50 (up to 69 per segment).

**Reading.** With 13% of the triples and 16% of the candidates the multi-view map keeps 96% of the found FA
queries (5,160 of 5,380) and 98.7% on Glen Shields test, with no wrong place. It is not a free lunch: FC loses 16%
of its found queries. But it is the only variant that reaches the map budget of the plan, and it removes the cap
problem (3% of FA queries at the cap instead of 79%), so the candidate cap no longer decides which query tuples
vote. Not chosen; proposed for the review as the scale direction (section 6).

## 6. Table of the plan (section 5) and open points

Found = answered and within 2 m and 5 deg before ICP (line), % of all queries of the set. Wrong = near / wrong
place over all in-map sets (line). Not-in-map: answers on E (Glen Shields, 615) and FN (5,178); FE answers are
at the right place and counted as found. Map memory: the engine cache loaded alone on the GPU (MB), per km of
the map drive (Glen Shields 4.51 km, freeway 57.36 km). Candidates: median per query (freeway FA; share of FA
queries at the cap). Times are not reported here (shared machine; the kernels agent measures them).

| Variant | triples (freeway) | map on the GPU (freeway): MB, MB per km | candidates FA (at cap) | GS test found (A, B, B2, C, D) | FA / FB / FC / FE found | wrong | E / FN answered |
|---|---|---|---|---|---|---|---|
| frozen | 34,376,018 | 2,927 MB, 51.0 | 509,683 (78.6%) | 99.8% (382, 318, 318, 1,527, 1,273) | 94.7 / 94.4 / 39.6 / 4.0% | 0 / 0 | 0 / 0 |
| stop list 20% (chosen) | 27,501,606 | 2,349 MB, 41.0 | 439,580 (63.0%) | 99.8% (382, 318, 318, 1,527, 1,276) | 95.5 / 95.2 / 41.3 / 4.0% | 0 / 0 | 0 / 0 |
| `min_obs` 3 + stop list | 19,884,744 | 1,696 MB, 29.6 | 358,257 (42.1%) | 99.5% (382, 318, 317, 1,524, 1,266) | 94.4 / 94.0 / 36.8 / 2.4% | 0 / 0 | 0 / 0 |
| `min_views` 2 (further) | 4,395,657 | 410 MB, 7.1 | 83,857 (3.0%) | 98.4% (382, 318, 317, 1,495, 1,255) | 90.9 / 91.2 / 33.3 / 4.9% | 1 / 0 | 0 / 0 |

Open points and what others need:

- **Kernel method.** `ours_gpu.engine_map` names its cache by `map_key` alone and has no `map_select`
  parameter, so the stop list and the multi-view map ran on the PyTorch engine only. Needed (agent kernels):
  accept `map_select` and read the triples through `methods.ours_engine.engine_cache_path(workdir, ecfg,
  map_select)` (or `build_engine`). Thinned maps (`min_obs`) need nothing: they have their own map folder.
- **The line and thinner maps.** The frozen line counts matched objects, so it rejects right poses on a map with
  fewer objects (section 3). Any map reduction should be judged with the decision without a line, or the line
  must scale with the map density.
- **Multi-view map as the scale direction (proposal for the review).** 12.8% of the triples, 16% of the
  candidates, no cap problem; it loses 4 points on FA and 6 points on FC. Two things could recover part of it:
  keep single-view triples where the descriptor space is sparse (the stop list shows that the hits lie there),
  and S7 (36 bytes per triple instead of about 85). Not tested here. At 7.1 MB per km the map objects take a
  large share: on Glen Shields 26 MB of 73 MB are object structures (about 370 bytes per object), so S7 should
  look at the object grid too.
- **Oracle for the submap agent.** `map_oracle.py --map-of-run` measures object matches, triple hits and the cap
  on any map variant with the true pose; the submap maps can be checked the same way.
- **Not done:** votes weighted by the cell occupancy (needs an engine change, described in section 2); the
  stop-list share as a multiple of the median occupancy instead of a share removed (section 2).
