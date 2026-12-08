# A learned selector of the query triples (study, 2026-12-08; development data only)

Branch `work/selector` (from `devel`). Question of the user: does a small learned selector of the query triples give
more right answers than the present distance rule, at the same budget of 1,024 (and 512) triples, with one network for
all data sets? Validation sets: k13 (KITTI 13) and n0526 (NCLT 2012-05-26) of the size bench
(docs/scale_lookup.md); never trained on. No test sequence, no Spires validation sequence, no locked site was read.

Code: [select_tri.py](../src/ellipse_recog/gpu/select_tri.py) (option of the engine),
[scripts/selector/](../scripts/selector/) (data, training, runs, evaluation). Data: `data/work/demos/selector/` of the
main checkout.

## 1. Method

**Pool.** The present rule forms every triple of a landmark with 2 of its 8 nearest (span 4-40 m, neighbourhood 25 m),
ranks them by the largest side (span) and keeps the first 1,024. The option `query_select` (engine `extra`, off by
default) forms the same whole pool, gives every triple a score and keeps the 1,024 (or 512) triples with the highest
scores, in score order (ties: the present order). Only the choice of the query triples changes; descriptor, lookup,
vote, groups, count check and decision are the engine's.

**Rules.**

| Rule | Score of a triple |
|---|---|
| present rule (span) | minus the position in the span order |
| rarity rule (map only) | minus log(1 + map entries read): thinly filled cells of the map table first; a triple that reads nothing comes last |
| logistic regression | 5 features (chosen greedily on held-out training queries): mean range from the sensor, mean height against the scan's median landmark height, smallest use count of its landmarks, number of orderings, pool size |
| MLP, geometry | 29 features -> 64 -> 64 -> 1 (ReLU), 6,000 weights |
| MLP, geometry + map reads | the 29 features and 2 more: log map entries read, minus the median of the scan's pool (so the map size drops out) |
| MLP, geometry + map reads, cost term beta | the score above minus beta x log(1 + map entries read). beta = 1.0 chosen on held-out training queries (the largest found-again count at no more map reads than the present rule); beta = 0.5 as the middle point |

**Features** (per triple, geometric, sensor-independent, no data-set identity): the three horizontal side lengths,
shape (2 x area / longest side^2), height range and middle height step, mean and lowest height against the scan's
median landmark height, number of top-view corners (one-hot 0-3), smallest / mean / largest horizontal range from the
sensor, bearing of the centroid (cos, sin), local landmark density (landmarks within 3 m and 10 m), use count of each
landmark in the pool (smallest, mean, largest), number of good orderings, position in the span order, and three
numbers of the scan (landmarks, share of corners, pool size). All are computed on the GPU from the query landmarks.

**Label (ORACLE, training and offline evaluation only).** A triple is *found again* when the lookup of the engine
variant (finer index, 256 entries per sub-cell, radius 0.8 m) returns at least one map triple whose three landmarks
lie within 1.0 m of the triple's landmarks moved by the true pose. Cost of a triple: the map entries the lookup reads
(`reads`) and the candidates it returns (chance candidates but for the few true ones). Ground truth labels the
training rows only; the model file holds weights only, and the engine never reads a pose.

**Data (development only; one model for all data sets).** Each training set is one drive: map = 2 m keyframes of the
frames more than 60 s (Riverside03: 90 s) before a split frame; queries = later frames, one per metre, within 5 m of a
map keyframe, at most 400.

| Set | Map keyframes | Queries | Pool triples per query (mean) | Found again (share of the pool) |
|---|---|---|---|---|
| KITTI 07 / 09 / 15 / 16 / 18 | 113 / 361 / 318 / 70 / 215 | 13 / 10 / 50 / 177 / 101 | 3,741 / 3,647 / 3,213 / 3,498 / 2,813 | 23 / 20 / 40 / 44 / 35% |
| MulRan Riverside01 / Riverside03 | 988 / 1,157 | 400 / 400 | 2,336 / 2,593 | 19 / 19% |
| NCLT 2012-08-20 | 1,673 | 393 | 2,282 | 13% |
| Validation k13 (own map: KITTI 13, frames 0-1416) | 509 | 1,000 | 4,114 | 13.8% (569 per query) |
| Validation n0526 (own map: NCLT 2012-01-15) | 3,549 | 1,000 | 2,158 | 10.3% (221 per query) |

The NCLT training drive (2012-08-20) has its own map; the validation map (2012-01-15) is not used in training.

Training: 1,324 queries (all positives, 3,000 negatives per query with weights, the same total weight for KITTI,
MulRan and NCLT), 220 held out for the model choice (seed fixed). Weighted cross-entropy, AdamW, 12 epochs, processor,
93 s for all models. No per-data-set fine-tuning; the validation sets were not used for any choice.

Not included: Oxford Spires (its single-scan queries come from another pipeline against TLS maps; not reachable in the
time) and the forest sets.

**Engine variant of every run:** the finer index of the size bench, 256 entries per sub-cell
(`member=65536+ccap=256`, lookup `inplace:fmt=f32,sub=1`, stored float32 descriptors; the 300 km step with
`inplace:fmt=none,sub=1`, the same answers in less GPU memory, docs/scale_lookup.md section 11). Decision: rule A
(docs/map_null.md section 10) with the own-map statistics of the same variant, selector included (map-only step on
the own map, `bench.py nullstat --null-variant`); the frozen pair of U beside it. Check: the option with the rule
`span` gives the stored answers of the size bench (1,000 of 1,000 equal: k13 own and 100 km, n0526 own, 100 km and
300 km), and the rule-A levels of `span` equal the stored ones (k13 53.94 / 28.97, n0526 27.03 / 16.11).

## 2. Offline: found-again triples and map entries read (ORACLE labels, own map)

Sum over the 1,000 queries of each validation set, divided by 1,000 (per query). "Available" = all found-again
triples of the pool, at most the budget. Reads and candidates: of the selected triples, own map.

| Set, budget | Rule | Found-again triples per query | Share of the selected | Map entries read per query (M) | Candidates per query (M) |
|---|---|---|---|---|---|
| k13, 1,024 (available 436) | present rule (span) | 122.6 | 0.120 | 2.27 | 0.19 |
| | rarity rule | 117.5 | 0.115 | 1.18 | 0.09 |
| | logistic regression | 159.6 | 0.156 | 13.57 | 1.38 |
| | MLP, geometry | 207.3 | 0.202 | 12.99 | 1.41 |
| | MLP, geometry + map reads | 216.9 | 0.212 | 12.21 | 1.32 |
| | same, cost term 0.5 | 173.6 | 0.170 | 4.85 | 0.53 |
| | same, cost term 1.0 | 140.3 | 0.137 | 2.05 | 0.21 |
| k13, 512 (available 240) | present rule (span) | 52.8 | 0.103 | 0.24 | 0.017 |
| | rarity rule | 49.8 | 0.097 | 0.12 | 0.007 |
| | logistic regression | 75.4 | 0.147 | 7.08 | 0.71 |
| | MLP, geometry | 112.0 | 0.219 | 6.73 | 0.74 |
| | MLP, geometry + map reads | 116.5 | 0.227 | 6.33 | 0.70 |
| | same, cost term 0.5 | 81.6 | 0.159 | 1.56 | 0.17 |
| | same, cost term 1.0 | 57.0 | 0.111 | 0.22 | 0.018 |
| n0526, 1,024 (available 221) | present rule (span) | 108.1 | 0.108 | 11.22 | 0.86 |
| | rarity rule | 97.5 | 0.098 | 8.40 | 0.66 |
| | logistic regression | 139.0 | 0.139 | 18.21 | 1.57 |
| | MLP, geometry | 148.1 | 0.148 | 19.84 | 1.80 |
| | MLP, geometry + map reads | 150.7 | 0.151 | 19.40 | 1.73 |
| | same, cost term 0.5 | 144.8 | 0.141 | 15.82 | 1.40 |
| | same, cost term 1.0 | 131.5 | 0.128 | 12.34 | 1.08 |
| n0526, 512 (available 212) | present rule (span) | 50.8 | 0.099 | 3.06 | 0.23 |
| | rarity rule | 38.5 | 0.076 | 1.75 | 0.13 |
| | logistic regression | 81.0 | 0.159 | 9.64 | 0.84 |
| | MLP, geometry | 92.7 | 0.182 | 9.99 | 0.91 |
| | MLP, geometry + map reads | 94.0 | 0.185 | 9.70 | 0.87 |
| | same, cost term 0.5 | 87.6 | 0.171 | 6.96 | 0.62 |
| | same, cost term 1.0 | 69.3 | 0.135 | 4.02 | 0.35 |

Held-out training queries (220; KITTI / NCLT / MulRan), budget 1,024: present 39,863 found-again triples, rarity
38,406, logistic regression 54,626, MLP geometry 69,764 (+75%), MLP geometry + reads 69,691. The gain holds on every
family (KITTI +100%, NCLT +79%, MulRan +57%).

Figures: `data/work/demos/selector/figures/budget_k13.png`, `budget_n0526.png` (found-again triples per query
against the budget, every rule and the ORACLE order).

Reading:
- **The network finds what the present rule misses: 70% more found-again triples on KITTI 13, 37-39% more on NCLT
  (1,024), 2.1 and 1.8 times as many at 512.** One network, no fine-tuning; the gain is larger on KITTI than on NCLT.
- **It does so by choosing triples of near, compact landmark groups** (permutation check on held-out queries: the
  relative map reads, the mean range, the bearing and the height steps matter most; the logistic regression chose mean
  range first). These triples sit in crowded parts of the descriptor space: 5-6 times the map reads and 7 times the
  candidates of the present rule on KITTI 13, 1.7-2.1 times on NCLT.
- **The present rule is close to the cheapest rule already:** the long-span triples read few map entries (rarity rule
  -50% reads on k13 at the same found-again count). The rarity rule alone does not find more.
- The cost term trades the two: at 1.0 the network keeps the reads of the present rule (k13 -10%, n0526 +10%) with
  +14% (k13) and +22% (n0526) found-again triples.

## 3. Engine runs on the validation sets (1,000 queries each; rule A)

Cells: found / near / wrong / distractor (found = 2 m and 5 deg; wrong = beyond 15 m in the own-map box; distractor =
an answer in a distractor part); x100: answers against the distractor parts alone (every answer is false). Maps: own
map (k13 1.1 M map triples, n0526 4.6 M), 100 km (85 M / 121 M), 300 km (n0526 only, 353 M).

**k13 (KITTI 13)**

| Budget | Rule | Own map | 100 km | x100 |
|---|---|---|---|---|
| 1,024 | present rule (span) | 444/0/0/0 | 418/0/0/0 | 0 |
| 1,024 | rarity rule | 447/0/0/0 | 423/0/0/0 | 0 |
| 1,024 | logistic regression | 453/0/0/0 | 403/0/0/0 | 0 |
| 1,024 | MLP, geometry | 457/0/0/0 | 418/0/0/0 | 0 |
| 1,024 | MLP, geometry + map reads | 458/0/0/0 | 425/0/0/0 | 0 |
| 512 | present rule (span) | 417/0/0/0 | 407/0/0/0 | 0 |
| 512 | rarity rule | 416/0/0/0 | 409/0/0/0 | 0 |
| 512 | logistic regression | 447/0/0/0 | 360/0/0/0 | 0 |
| 512 | MLP, geometry | 441/0/0/0 | 374/0/0/0 | 0 |
| 512 | MLP, geometry + map reads | 447/0/0/0 | 404/0/0/0 | 0 |

**n0526 (NCLT 2012-05-26)**

| Budget | Rule | Own map | 100 km | 300 km | x100 |
|---|---|---|---|---|---|
| 1,024 | present rule (span) | 778/0/0/0 | 691/0/0/0 | 616/0/0/0 | 0 |
| 1,024 | rarity rule | 774/0/0/0 | 662/0/0/0 | 554/0/0/0 | 1 |
| 1,024 | logistic regression | 756/1/0/0 | 634/1/0/0 | 535/0/0/0 | 1 |
| 1,024 | MLP, geometry | 766/0/0/0 | 647/0/0/0 | 533/1/0/1 | 1 |
| 1,024 | MLP, geometry + map reads | 752/0/0/0 | 655/0/0/0 | 545/2/0/0 | 2 |
| 512 | present rule (span) | 724/2/0/0 | 634/0/0/1 | 565/2/0/0 | 0 |
| 512 | rarity rule | 731/1/0/0 | 612/0/0/1 | 500/1/0/0 | 2 |
| 512 | logistic regression | 735/2/0/0 | 549/0/0/0 | 420/0/0/0 | 0 |
| 512 | MLP, geometry | 757/1/0/0 | 587/0/0/0 | 452/2/0/1 | 0 |
| 512 | MLP, geometry + map reads | 755/0/0/0 | 600/2/0/0 | 489/1/0/0 | 1 |

Rule-A levels (theta / delta in counts, own map, same variant): k13 span 53.9 / 29.0, rarity 54.5 / 29.5, logistic
regression 62.7 / 33.4, MLP geometry 59.6 / 29.6, MLP geometry + reads 59.4 / 27.3; n0526 span 27.0 / 16.1, rarity
27.9 / 16.4, logistic regression 30.9 / 16.8, MLP geometry 30.3 / 17.3, MLP geometry + reads 31.0 / 18.4 (budget 512:
k13 49.0 / 32.0 for span against 58.5-62.6 for the learned rules; n0526 23.6 / 14.1 against 27.3-29.1).

True place among the 5 strongest vote groups (ORACLE, position within 2 m), map entries read and candidates per query
(median, M):

| Set, budget | Rule | Own map | 100 km | 300 km |
|---|---|---|---|---|
| k13, 1,024 | present rule (span) | 455; 1.9; 0.16 | 428; 21.8; 1.24 | - |
| | MLP, geometry + map reads | 458; 12.2; 1.31 | 430; 35.5; 2.42 | - |
| k13, 512 | present rule (span) | 439; 0.1; 0.01 | 425; 6.1; 0.33 | - |
| | MLP, geometry + map reads | 449; 6.3; 0.70 | 410; 18.5; 1.27 | - |
| n0526, 1,024 | present rule (span) | 909; 10.8; 0.80 | 815; 28.4; 1.75 | 740; 31.5; 1.91 |
| | MLP, geometry + map reads | 915; 20.4; 1.80 | 808; 35.7; 2.63 | 718; 37.1; 2.74 |
| n0526, 512 | present rule (span) | 845; 2.6; 0.19 | 747; 11.5; 0.68 | 684; 13.9; 0.80 |
| | MLP, geometry + map reads | 893; 10.0; 0.89 | 738; 17.8; 1.28 | 650; 18.6; 1.34 |

Frozen pair of U on the same runs (for the record): k13 1,024 present 444 / 420 (2 wrong at 100 km), MLP geometry +
reads 458 / 426 (1 wrong); n0526 1,024 present 790 / 701 / 621, x100 0; MLP geometry + reads 808 / 703 / 595, x100 3.
All rows: `data/work/demos/selector/eval.json`.

**Cost-term network (MLP geometry + map reads, score - beta log(1 + reads)).** k13 under rule A (own-map statistics
of the same variant): budget 1,024, beta 1.0: 454/0/0/0 own, 432/0/0/0 at 100 km, x100 0 (present 444 / 418 / 0);
beta 0.5: 452 / 428 / 0. Budget 512, beta 1.0: 429 / 407 / 0; beta 0.5: 440 / 408 / 0 (present 417 / 407 / 0).
n0526 under the frozen pair only (its rule-A statistics were still queued at the stop): 1,024, beta 1.0: 806/1/0/0
own, 705/1/0/0 at 100 km, x100 2 (present 790 / 701 / 0); beta 0.5: 813 / 702 (1 distractor) / x100 2. 512, beta 1.0:
753 / 623 / x100 0; beta 0.5: 774 / 631 / 0 (present 709 / 614 / 1). Reads and candidates per query (median) at 100
km, 1,024, beta 1.0: k13 26.4 M / 1.79 M (present 21.8 / 1.24); n0526 32.1 M / 2.35 M (present 28.4 / 1.75).

## 4. Verdict

- **The network does what it was trained for, and that is the wrong target.** One network for KITTI, MulRan and NCLT
  selects 70% (KITTI 13) and 39% (NCLT) more found-again triples at 1,024, about twice as many at 512. These are
  triples of near, compact landmark groups in crowded parts of the descriptor space: 1.7-7 times the map reads and
  candidates, more chance votes at wrong places. Under rule A with the statistics of the same variant the levels rise
  (k13 theta 54 -> 59, n0526 27 -> 31) and the right answers do not follow the found-again count:
  - k13, 1,024: +14 own map, +7 at 100 km (MLP geometry + reads); 512: +30 own map, -3 at 100 km.
  - n0526, 1,024: -26 own map, -36 at 100 km, -71 at 300 km, out-of-map 2 against 0; 512: +31 own map, -34 / -76.
- **The span rule is a good selector already.** Long-span triples are rare in the descriptor space; their votes carry
  more bits per read. The rarity rule (map only) halves the reads at the same found-again count but loses answers on
  NCLT at 100 / 300 km (-29 / -62) and gives out-of-map answers; it does not give most of the gain, there is no gain
  to give.
- **With a cost term (beta = 1.0) the network gives a small, uneven gain:** k13 +10 own, +14 at 100 km (rule A, 0
  false answers); n0526 +16 own, +4 at 100 km under the frozen pair with 2 out-of-map answers (present: 0); rule A
  and 300 km not measured. The gain is not the same on KITTI and NCLT.
- **Recall and precision against the present rule** (rule A, budget 1,024): k13 recall 0.444 -> 0.458 own (MLP
  geometry + reads), 0.418 -> 0.432 at 100 km (cost 1.0); precision 1.000 in every k13 row. n0526 recall 0.778 ->
  0.752-0.774 own, 0.691 -> 0.634-0.662 at 100 km, 0.616 -> 0.533-0.554 at 300 km for every non-cost rule; precision
  0.996-1.000; out-of-map answers 1-2 for every new rule against 0.
- **Recommendation:** keep the span rule. A selector would have to be trained on the contribution of a triple to the
  vote margin at the joint map (true votes against chance votes), not on found-again; that is a different study.

## 5. Not done

- n0526 rule-A statistics, 300 km and x100 of the cost variants (the 300 km map's engine cache and layout were deleted
  by the size bench after its runs; a rebuild needs about 19 GB of disk and more than 10 GB of host memory).
- Exclusive timing runs (queued, not reached). Shared-GPU medians are in eval.json; the selection forms the whole pool,
  its descriptors, map reads and features (under 1 ms of GPU work per query by its size, not measured exclusively).
- Oxford Spires and the forest sets in the training mix.
- No test sequence was read.

## 6. Changes (option off by default)

| File | Change | With the option off |
|---|---|---|
| `gpu/select_tri.py` | new: whole pool, features, rarity rule, linear / MLP score, cost term, top-cap selection | - |
| `gpu/backend_tri.py` | `pool()`: `extra['query_select']` calls `select_tri.select` | unchanged path |
| `core/engine.py` | `EXTRA['query_select'] = None` | - |
| `methods/ours_gpu.py` | sets the landmark types per query when `query_select` is set | unchanged |
| `scripts/scale_lookup/bench.py` | token `sel=`, link root `SL_LINK_ROOT`, nullstat `--null-variant`, `--null-out` | defaults as before |

The tuple hash (descriptor, map triples, radius) is not changed. Rule `span` = the stored answers (1,000 of 1,000).
