# Place background for the count rule (2026-12-04, development sets only)

Question: does a threshold relative to the wrong-place counts of the map give one global setting of the count rule
(`lmrule` test2, docs/unified_method.md) for KITTI, MulRan, NCLT and Oxford Spires? Answer: no. Every variant has a
pooled setting with 0 wrong places and 0 control answers, but no variant passes leave-one-data-set-out with useful
recall. No test sequence, no Spires validation sequence and no locked site was used.

## Method

- **Map-only step.** Each view of a map is a virtual query against the same map: the map landmarks that its keyframe
  observed (stored observations of the map), moved into the keyframe frame. Engine of U, list of 50, test2 with
  top = 50. The hypotheses within 30 m of the view pose are dropped. The test2 counts c of the others are wrong-place
  counts. The first 5 remaining hypotheses simulate the rule on a query outside the map: best c (pick b) and lead.
- **Loop closure (KITTI, MulRan Riverside03).** Causal: each view runs once, against the first block map that holds
  it. The background of a block map pools its views and those of the earlier block maps. All views were used (no
  sample). Counts of early views come from smaller maps.
- **Variant M (map level).** B = largest simulated best c of the map, L = largest simulated lead. Forms: add
  (c - B, g - L), ratio (c / B, g / L), share (c/n - B/n, g/n - L/n, n = landmarks of the query or view).
- **Variant P (place level).** Place k = map keyframe nearest to the picked hypothesis. Samples of k: wrong-place
  counts within 10 m of k; fewer than 20 samples: map values. Forms: z ((c - mean_k) / sd_k, g / sd_k), quantile
  (c / max_k, g / max_k), z share (the same with c/n).
- **Global values.** Policy of docs/spires_tls_bench.md 19.0 on the pooled four sets: lead from a fixed grid with the
  most found, level = largest negative + margin. Leave-one-data-set-out: set on three, applied to the fourth; pass =
  0 wrong places and 0 control answers.
- The Spires scores are the stored offline test2 scores (round 10); the background uses the engine test2 (same
  formula). NCLT query landmark counts were extracted again (the cache of `u_eval.py` was missing; the NCLT share
  rows of docs/unified_method.md used n = 1).

## Background per map (simulated best wrong-place count c, over all views)

| Data set | Maps | median | 90% | 99% | max | B per map (range) | L per map (range) | n view / n query (median) |
|---|---|---|---|---|---|---|---|---|
| KITTI | 125 | 18.2 | 26.1 | 35.0 | 42.2 | 11.8 - 55.1 | 5.9 - 33.9 | 309 / 332 |
| MulRan | 51 | 13.9 | 32.2 | 48.1 | 64.6 | 32.3 - 64.6 | 26.3 - 64.6 | 286 / 350 |
| NCLT | 2 | 10.0 | 14.8 | 20.8 | 41.0 | 41.0 | 30.4 | 160 / 220 |
| Spires | 3 | 6.8 | 19.5 | 29.0 | 34.5 | 12.4 - 34.5 | 7.8 - 16.8 | 121 / 175 |

The median and the 90% values follow the order of the per-data-set pairs (car sets high, Spires low). The maximum does
not: the NCLT map has B = 41, above the NCLT own theta (27.75). One look-alike view sets B and makes the M forms strict
on NCLT.

## Results (form 1 "place / pose of positives (W)"; form 2 "found / near / wrong, control")

| Rule | Global values | KITTI | MulRan (lc + across sessions) | NCLT | Spires tuning |
|---|---|---|---|---|---|
| Own pair (reference) | per set | 1,326 / 1,326 (0); 1,646 / 0 / 0, 0 | 1,760 / 1,760 (15); 2,389 / 182 / 0, 0 | 8,061 / 8,056 (4); 8,325 / 9 / 0, 0 | 953; 953 / 1 / 0, 0 |
| M add | 8.75, 5 | 1,326 / 1,326 (0); 1,646 / 0 / 0, 0 | 1,773 / 1,773 (51); 3,208 / 708 / 0, 0 | 4,033 / 4,033 (0); 4,134 / 0 / 0, 0 | 798; 798 / 1 / 0, 0 |
| M ratio | 1.795, 1.0 | 1,322 / 1,322 (0); 1,569 / 0 / 0, 0 | 1,646 / 1,646 (11); 2,153 / 145 / 0, 0 | 1,185 / 1,185 (0); 1,188 / 0 / 0, 0 | 751; 751 / 1 / 0, 0 |
| M share | 0.067, 0.05 | 1,320 / 1,320 (0); 1,539 / 0 / 0, 0 | 0; 0 / 0 / 0, 0 | 17 / 17 (0); 17 / 0 / 0, 0 | 688; 688 / 0 / 0, 0 |
| P z | 17.8, 8 | 1,206 / 1,206 (0); 1,470 / 0 / 0, 0 | 1,302 / 1,302 (46); 1,770 / 306 / 0, 0 | 3,347 / 3,347 (0); 3,449 / 0 / 0, 0 | 679; 679 / 0 / 0, 0 |
| P quantile | 3.52, 1.0 | 1,278 / 1,278 (0); 1,515 / 0 / 0, 0 | 1,644 / 1,643 (43); 2,089 / 293 / 0, 0 | 3,390 / 3,390 (0); 3,508 / 0 / 0, 0 | 735; 735 / 0 / 0, 0 |
| P z share | 23.3, 8 | 768 / 768 (0); 899 / 0 / 0, 0 | 210 / 210 (0); 249 / 0 / 0, 0 | 22 / 22 (0); 22 / 0 / 0, 0 | 94; 94 / 0 / 0, 0 |

The pooled setting is safe by construction. M add is the best pooled row: KITTI as its own pair, MulRan more found
(3,208 against 2,389, but W = 51 on positives), NCLT half (4,134 against 8,325), Spires 798 against 953.

## Leave-one-data-set-out (values set on the other three; wrong places, control answers)

| Rule | KITTI | MulRan | NCLT | Spires |
|---|---|---|---|---|
| M add | **2**, 0 (fail) | 0, 0 | 0, 0 | 0, 0 |
| M ratio | **15**, 0 (fail) | 0, 0 | 0, 0 | 0, 0 |
| M share | 0, 0 | 0, 0 (0 found) | 0, 0 (17 found) | 0, 0 |
| P z | 0, 0 | **3**, 0 (fail) | 0, 0 | 0, 0 |
| P quantile | **11**, 0 (fail) | 0, 0 | 0, 0 | 0, 0 |
| P z share | 0, 0 | 0, 0 | 0, **1** (fail) | 0, 0 |

Only M share passes every fold, and it gives 0 answers on MulRan and 17 on NCLT. With the counts (M add, P z) the
failures are few (2 and 3 wrong places), against 22 for the raw count pair of docs/unified_method.md section 3.

## Cost

| Data set | Maps | Views run | Query time (s) | Load time (s) | ms per view |
|---|---|---|---|---|---|
| KITTI | 125 | 4,285 | 115 | 17 | 27 |
| MulRan | 70 | 6,852 | 324 | 25 | 47 |
| NCLT | 2 | 5,091 | 414 | 1 | 81 |
| Spires | 3 | 710 | 9 | 1 | 12 |

Shared GPU, 3 processor threads, times not exclusive. Bytes added to a map: M 8 bytes (B, L as float32); P 12 bytes
per keyframe (mean, spread, maximum as float32), for example 43 kB for the NCLT map of 3,549 keyframes.

## Reading

- The background explains part of the spread: on the relative scales the levels move closer (M add 8.75 above B), and
  leave-one-out fails with 2-3 wrong places in place of 22. It does not give one safe setting.
- The map maximum is a noisy statistic (one look-alike view), and the place statistics are sparse in block maps.
- The share forms fail: views of the map (merged landmarks) and queries have different landmark counts and densities.

## Code

`scripts/lidar_benchmarks/place_bg.py bg --data <set>` (map-only step, outputs `data/work/demos/lidar_benchmarks/
place_bg/bg/`), `place_bg.py report` (`place_bg/eval.json`). No change to the engine, the hash or the vote.

## Follow-ups (not started)

1. A robust map level (99% quantile of the best wrong count, or the mean of the top 1%) in place of the maximum.
2. Virtual queries from raw keyframe landmarks (the extractor cache) in place of the merged map landmarks.
3. Fix the NCLT landmark cache path of `u_eval.py nclt_data` (worktree checkout) and recompute the share rows of
   docs/unified_method.md.
4. Combine M add with a per-data-set lead only, and test whether the level alone transfers.

## Follow-up

The tail model of docs/map_null.md (2026-12-06) replaces the map maximum and passes leave-one-data-set-out with one
setting on the development sets.
