# Key ablation under the final design (2026-12-23; development data only)

Branch `exp/key-ablation` (code not merged). Scripts: `scripts/key_ablation/`. Rows and map-only files:
`/media/leonard/T9/ellipse-recog/key_ablation/` (runs, null, tables, enum); evaluation:
`data/work/key_ablation/eval.json`, `eval_stored.json`, `oracle/`.

## 1. Question

The claim of the paper: the smallest tuple that fixes a pose is enough; the agreement of many weak matches gives
the selectivity; a more descriptive tuple loses answers, because every added part must be seen again. This study
changes only the key (the tuple and the numbers that are hashed) and keeps every other part of the final design
(docs/map_null.md section 13).

Terms:
- **Tuple**: 2, 3 or 4 landmarks of one view. **Key**: the numbers of a tuple that go into the hash grid.
- **Candidate**: a pair (query tuple, map tuple) whose keys are within the hash radius.
- **Right candidate**: a candidate whose 4-DoF fit is within 2 m and 5 deg of the true pose (evaluator only).
- **Read cap**: at most 256 map tuples are read from one sub-cell of the grid (evenly spaced over the sub-cell).
- **Found / near / wrong**: an answer within 2 m and 5 deg / between / more than 15 m from the true pose.
- **Map (a) own**: the map of the query set. **(b) 100**: own map plus 100 km of other drives (21 parts for
  KITTI, 23 for NCLT, `data/work/demos/mapsize/plan.json`). **(c) x100**: the 100 km without the own map: every
  answer is false.
- **theta, delta**: the count and lead levels from the map-only step (frozen map-null rule, P <= 1e-3), measured
  per row on that row's own map and used unchanged on the joint maps (rule A).

## 2. Design

Fixed for every row: front-end and landmarks (objects plus top-view corners), the view rule of the map tuples
(each landmark with its nearest neighbours inside one keyframe view, neighbours within 25 m, span 4-40 m), the
stop list (cap_random, 20 % dropped, cells of 2 r), the query rule (largest span first, at most 1,024 query
tuples), the slack rule of the orderings (0.6 m), the lookup (sub-cells of edge r, read cap 256, float32
distance test), at most 4 million candidates, the 4-DoF fit per candidate with the 0.5 m gate, the vote in
(x, y, z, heading) cells of 3 m and 10 deg on two offset grids, one vote per distinct (query tuple, map tuple),
50 groups, the pooled 6-DoF fit, regroup, the count at 0.8 m, the final fit, the count check (test 2, first 5
hypotheses, radius 0.3 m, pick b, lead over places more than 5 m away) and the decision by the map statistics
(map-only step on every view of the own map, tail model, P <= 1e-3 for count and lead).

Rows (key; numbers; tuples per landmark at 8 neighbours):

| row | key | numbers | tuples per anchor |
|---|---|---|---|
| 1 pair | horizontal distance L, height difference dz >= 0 (A = the lower point) | 2 | 8 |
| 2 tri3 | triple, planar numbers only: L, c_along, c_across | 3 | 28 |
| 3 tri5 (ours) | triple: L, c_along, c_across, zB-zA, zC-zA | 5 | 28 |
| 4 sides | triple: the three horizontal side lengths, sorted (key of STD and Outram) | 3 | 28 |
| 5 quad | triple of row 3 plus a fourth point D: d_along, d_across, zD-zA | 8 | 56 |

Order of the quad: AB = the longest horizontal pair; A = the end with the smaller sum of horizontal distances to
the other two; C = the nearer of the other two to A; D = the last. A query quad is tried in every order that the
slack allows (AB within s of the longest, the A rule and the C rule within 3 s; s = 0.6 m). Every candidate is
fitted with all points of its tuple (2, 3 or 4 points); a pair fixes the 4-DoF pose (heading and 3-D translation,
gravity known), so all five keys are minimal or above.

Chosen values (rule stated before the runs):
- **Reference values** for every key: 8 neighbours, radius 0.8 m.
- **Fair values**: radius 0.8 m x sqrt(D / 5) (D = number of key numbers): the same noise per number as the
  reference, since a ball of radius r in D numbers holds noise of r / sqrt(D) per number. Neighbours: the count
  whose tuples per anchor is nearest to the 28 of the triples (pairs: 28 neighbours, 28 pairs; quads: 7
  neighbours, 35 quads). Pair 0.506 m, tri3 and sides 0.62 m, quad 1.01 m.
- **Radius sweep of the reference**: 0.6, 0.8, 1.0 m.
- **Read cap**: 256 (reference) and none, rows 1-5 on maps (a) and (b).

Data (development only; no test set was read): k13 (KITTI 13, 1,000 queries), n0526 (NCLT 2012-05-26 against the
2012-01-15 map, 1,000 queries), r03 (MulRan Riverside03 against the Riverside01 map, 1,000 queries evenly spread
over 5,301, own map only).

## 3. Path and its check against the stored answers (row 3)

All rows run on one PyTorch path (`scripts/key_ablation/engine.py`), not on the CUDA kernels (these exist for
triples only). Proof on row 3:
- the map table of row 3 rebuilt by `maps.py` equals the stored engine cache bit for bit (k13 own map);
- query triples: the CUDA pool kernel of the final design (the processor rule differs in ties of the neighbour
  search; with the processor rule 9 of 1,000 k13 queries differed, with the kernel 7);
- the lookup reproduces the kernel's buckets (base cell in float32, 2^D cells, box pruning at r + 1 mm);
- k13 own map, 1,000 queries: the same answer (present or not), the same pick in every query; 7 queries differ by
  one in a count, the largest pose difference is 4 mm;
- the map-only step of row 3 on k13 gives theta 53.94 and delta 28.97, the stored values exactly;
- k13 100 km, 200 queries: the same answer (present or not) in every query; the pick differs in 2, a count-check
  score in 71 (by small amounts).

Found / near / wrong after the decision (stored rows of the CUDA kernels with the stored map statistics, against
this path with its own map-only step):

| map | stored final design | this path, row 3 |
|---|---|---|
| k13 own | 444 / 0 / 0 | 444 / 0 / 0 |
| k13 100 | 418 / 0 / 0 | 418 / 0 / 0 |
| k13 x100 (answers) | 0 | 0 |
| n0526 own | 778 / 0 / 0 | 778 / 0 / 0 |
| n0526 100 | 691 / 0 / 0 | 688 / 0 / 0 |
| n0526 x100 (answers) | 0 | 0 |
| r03 own | 290 / 198 / 0 | 290 / 198 / 0 |

Row 3 reproduces the stored answers exactly except n0526 at 100 km (3 answers fewer of 691).

Two differences remain, both at the level of float rounding: the kernels compute the map descriptors from the
placed coordinates of the joint map (so at 100 km a few candidates of about 600,000 differ), and the kernels sum
the fits in another order (some counts differ by one). Found / near / wrong of row 3 on this path against the
stored rows: section 4.

A fault of the PyTorch reference found on the way: `gpu/vote_ops.match_objects` packs the map object index in 20
bits; on maps of more than 1,048,576 objects (the 100 km maps hold 2.4 and 3.1 million) it returns wrong objects
and the final fits go to other places. The ablation uses a copy with 40 bits (`engine.match_objects`). The CUDA
kernels have no such limit. `src/` is not changed by the ablation. Later fix (2026-12-24, docs/boreas_log.md):
`vote_ops.match_objects` packs the index in 40 bits as well; the copy stays, so the code of the stored runs is
unchanged.

## 4. Results

Cells: found / near / wrong answers of 1,000 queries after the decision; on x100 (every answer is false) the
number of answers. "nb": neighbours per landmark; "-": not run. No test set was read. r03: the stored ground
truths of Riverside01 and Riverside03 do not align (docs/tuple_selectivity.md section 2.1), so many right answers
are labelled "near"; found + near is the better count there, and the oracle numbers of r03 below are not valid.

### 4.1 Reference values (8 neighbours, radius 0.8 m, read cap 256)

| key | values | k13 own | k13 100 | k13 x100 | n0526 own | n0526 100 | n0526 x100 | r03 own |
|---|---|---|---|---|---|---|---|---|
| pairs | 8 nb, r 0.8 m, cap 256 | 436 / 0 / 0 | 3 / 0 / 0 | 0 | 548 / 5 / 0 | 27 / 2 / 0 | 1 | 98 / 79 / 3 |
| triples, no heights | 8 nb, r 0.8 m, cap 256 | 437 / 0 / 0 | 341 / 0 / 0 | 0 | 735 / 4 / 0 | 269 / 4 / 2 | 3 | 202 / 116 / 0 |
| triples, 5 numbers (ours) | 8 nb, r 0.8 m, cap 256 | 444 / 0 / 0 | 418 / 0 / 0 | 0 | 778 / 0 / 0 | 688 / 0 / 0 | 0 | 290 / 198 / 0 |
| sorted sides | 8 nb, r 0.8 m, cap 256 | 431 / 0 / 0 | 296 / 0 / 0 | 0 | 700 / 4 / 0 | 175 / 0 / 0 | 1 | 154 / 104 / 1 |
| quads | 8 nb, r 0.8 m, cap 256 | 398 / 0 / 0 | 394 / 0 / 0 | 0 | 620 / 3 / 0 | 545 / 1 / 0 | 2 | 68 / 39 / 0 |

### 4.2 Fair values (radius 0.8 m x sqrt(D/5), tuples per landmark near 28)

| key | values | k13 own | k13 100 | k13 x100 | n0526 own | n0526 100 | n0526 x100 | r03 own |
|---|---|---|---|---|---|---|---|---|
| pairs | 28 nb, r 0.506 m, cap 256 | 427 / 0 / 0 | 2 / 0 / 0 | 0 | 674 / 0 / 0 | 110 / 1 / 0 | 1 | 154 / 110 / 2 |
| triples, no heights | 8 nb, r 0.62 m, cap 256 | 449 / 0 / 0 | 386 / 0 / 0 | 0 | 750 / 1 / 0 | 312 / 3 / 0 | 1 | 217 / 144 / 0 |
| triples, 5 numbers (ours) | 8 nb, r 0.8 m, cap 256 | 444 / 0 / 0 | 418 / 0 / 0 | 0 | 778 / 0 / 0 | 688 / 0 / 0 | 0 | 290 / 198 / 0 |
| sorted sides | 8 nb, r 0.62 m, cap 256 | 441 / 0 / 0 | 333 / 0 / 0 | 0 | 724 / 3 / 0 | 228 / 2 / 1 | 3 | 193 / 102 / 0 |
| quads | 7 nb, r 1.01 m, cap 256 | 418 / 0 / 0 | 405 / 0 / 0 | 0 | 706 / 3 / 0 | 663 / 1 / 1 | 0 | 177 / 46 / 0 |

### 4.3 Radius of the reference key

| key | values | k13 own | k13 100 | k13 x100 | n0526 own | n0526 100 | n0526 x100 | r03 own |
|---|---|---|---|---|---|---|---|---|
| triples, 5 numbers (ours) | 8 nb, r 0.6 m, cap 256 | 439 / 0 / 0 | 414 / 0 / 0 | 0 | 760 / 0 / 0 | 688 / 2 / 1 | 0 | 259 / 157 / 0 |
| triples, 5 numbers (ours) | 8 nb, r 0.8 m, cap 256 | 444 / 0 / 0 | 418 / 0 / 0 | 0 | 778 / 0 / 0 | 688 / 0 / 0 | 0 | 290 / 198 / 0 |
| triples, 5 numbers (ours) | 8 nb, r 1 m, cap 256 | 443 / 0 / 0 | 421 / 0 / 0 | 0 | 781 / 0 / 0 | 673 / 0 / 0 | 0 | 280 / 168 / 0 |

### 4.4 Without the read cap (map (a) and (b); at most 4 million candidates per query stay)

| key | values | k13 own | k13 100 | k13 x100 | n0526 own | n0526 100 | n0526 x100 | r03 own |
|---|---|---|---|---|---|---|---|---|
| pairs | 8 nb, r 0.8 m, cap 0 | 455 / 0 / 0 | 114 / 0 / 0 | - | 676 / 0 / 0 | 136 / 0 / 2 | - | - |
| triples, no heights | 8 nb, r 0.8 m, cap 0 | 441 / 0 / 0 | 372 / 0 / 0 | - | 678 / 1 / 0 | 297 / 3 / 0 | - | - |
| triples, 5 numbers (ours) | 8 nb, r 0.8 m, cap 0 | 441 / 0 / 0 | 407 / 0 / 0 | - | 763 / 0 / 0 | 591 / 0 / 0 | - | - |
| sorted sides | 8 nb, r 0.8 m, cap 0 | 443 / 0 / 0 | 356 / 0 / 0 | - | 638 / 2 / 0 | 215 / 1 / 2 | - | - |
| quads | 8 nb, r 0.8 m, cap 0 | 398 / 0 / 0 | - | - | 622 / 3 / 0 | - | - | - |

### 4.5 How each key works: candidates, bits, right candidates, votes, levels, time, memory

- **Candidates per query**: pairs (query tuple, map tuple) within the radius, after the read cap; above 4 million
  the count stops (lower bound).
- **Bits per lookup**: log2(map tuples / candidates per probe); a probe is one query tuple in one order.
- **Right candidates**: candidates whose own 4-DoF fit is within 2 m and 5 deg of the true pose (queries within
  5 m of a map keyframe; evaluator only).
- **Votes true / best wrong**: the votes of the best hypothesis within 2 m and 5 deg of the truth, and of the best
  hypothesis more than 15 m away (same queries, medians).
- **Time**: median wall time of `localize` per query on this PyTorch path (not the CUDA kernels; the stored
  CUDA time of row 3 is lower). Rows on the own maps ran under the shared GPU lock beside other jobs (except the
  first four rows of k13), so their times are only indicative; the 100 km rows ran under the exclusive lock.
- **Table MB**: map key numbers (float32), sorted rows, sub-cell index and tuple indices on the GPU.
- **Quads on the joint maps** (run 2026-12-24 under the exclusive GPU lock): the map table is put together on the
  host (float32 keys, int32 indices), the sub-cell keys are computed and sorted on the GPU, and the sorted copy is
  gathered on the host and uploaded in pieces, so the GPU holds one copy of the keys instead of two. Same values,
  same order, same answers (checked: 150 k13 queries on the own map, identical rows). Peak GPU memory: 11.5 GB
  (k13, 7 nb) to 26.0 GB (n0526, 8 nb, 339 million map quads).

| set | map | key and values | map tuples (M) | table MB | candidates per query (median) | bits per lookup | right candidates (median) | votes true / best wrong (median) | theta / delta | ms per query (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| k13 | own | pair t8 r0.8 c256 | 0.15 | 3 | 550834 | 7.9 | 64 | 120 / 31 | 56.4 / 29.7 | 32 |
| k13 | own | tri3 t8 r0.8 c256 | 1.08 | 30 | 794512 | 11.0 | 838 | 643 / 61 | 52.2 / 34.1 | 28 |
| k13 | own | tri5 t8 r0.8 c256 | 1.08 | 43 | 157643 | 13.1 | 458 | 615 / 90 | 53.9 / 29.0 | 36 |
| k13 | own | sides t8 r0.8 c256 | 1.08 | 30 | 1077460 | 10.4 | 625 | 464 / 43 | 53.3 / 30.7 | 30 |
| k13 | own | quad t8 r0.8 c256 | 3.07 | 199 | 131 | 23.0 | 92 | 108 / 6 | 40.0 / 26.1 | 163 |
| k13 | own | pair t28 r0.506 c256 | 0.86 | 17 | 827526 | 10.5 | 110 | 140 / 30 | 48.8 / 31.6 | 40 |
| k13 | own | tri3 t8 r0.62 c256 | 1.08 | 31 | 594639 | 11.5 | 865 | 642 / 60 | 51.9 / 25.8 | 71 |
| k13 | own | sides t8 r0.62 c256 | 1.08 | 30 | 828994 | 10.7 | 636 | 506 / 42 | 52.3 / 31.7 | 81 |
| k13 | own | quad t7 r1.01 c256 | 1.82 | 112 | 3770 | 18.0 | 228 | 282 / 36 | 48.5 / 28.4 | 185 |
| k13 | own | pair t8 r0.8 c0 | 0.15 | 3 | 8302135 | 4.2 | 423 | 740 / 184 | 58.4 / 30.9 | 182 |
| k13 | own | tri3 t8 r0.8 c0 | 1.08 | 30 | 2469088 | 9.1 | 1533 | 1076 / 191 | 56.1 / 33.7 | 77 |
| k13 | own | tri5 t8 r0.8 c0 | 1.08 | 43 | 189103 | 12.7 | 472 | 638 / 114 | 54.4 / 33.9 | 58 |
| k13 | own | sides t8 r0.8 c0 | 1.08 | 30 | 4396647 | 8.2 | 1213 | 847 / 144 | 48.4 / 27.7 | 104 |
| k13 | own | quad t8 r0.8 c0 | 3.07 | 199 | 131 | 23.0 | 92 | 108 / 6 | 40.0 / 26.1 | 219 |
| k13 | 100 | pair t8 r0.8 c256 | 12.12 | 242 | 549643 | 14.3 | 0 | 0 / 9 | 56.4 / 29.7 | 28 |
| k13 | 100 | tri3 t8 r0.8 c256 | 85.30 | 2389 | 1364106 | 16.5 | 38 | 33 / 15 | 52.2 / 34.1 | 31 |
| k13 | 100 | tri5 t8 r0.8 c256 | 85.30 | 3133 | 1236998 | 16.7 | 262 | 337 / 47 | 53.9 / 29.0 | 75 |
| k13 | 100 | sides t8 r0.8 c256 | 85.30 | 2389 | 1571257 | 16.1 | 21 | 15 / 11 | 53.3 / 30.7 | 31 |
| k13 | 100 | quad t8 r0.8 c256 | 247.47 | 14492 | 2104 | 25.4 | 92 | 108 / 14 | 40.0 / 26.1 | 168 |
| k13 | 100 | pair t28 r0.506 c256 | 75.51 | 1510 | 830891 | 16.9 | 1 | 0 / 11 | 48.8 / 31.6 | 40 |
| k13 | 100 | tri3 t8 r0.62 c256 | 85.30 | 2389 | 1295912 | 16.6 | 64 | 57 / 14 | 51.9 / 25.8 | 31 |
| k13 | 100 | sides t8 r0.62 c256 | 85.30 | 2389 | 1508499 | 16.2 | 31 | 24 / 11 | 52.3 / 31.7 | 32 |
| k13 | 100 | quad t7 r1.01 c256 | 143.47 | 8210 | 69014 | 20.8 | 222 | 273 / 60 | 48.5 / 28.4 | 174 |
| k13 | 100 | pair t8 r0.8 c0 | 12.12 | 242 | 6807060 | 10.7 | 14 | 0 / 47 | 58.4 / 30.9 | 135 |
| k13 | 100 | tri3 t8 r0.8 c0 | 85.30 | 2389 | 8006531 | 13.8 | 156 | 128 / 51 | 56.1 / 33.7 | 76 |
| k13 | 100 | tri5 t8 r0.8 c0 | 85.30 | 3133 | 5737448 | 14.2 | 386 | 477 / 160 | 54.4 / 33.9 | 212 |
| k13 | 100 | sides t8 r0.8 c0 | 85.30 | 2389 | 26192812 | 11.8 | 68 | 51 / 35 | 48.4 / 27.7 | 103 |
| n0526 | own | pair t8 r0.8 c256 | 0.73 | 15 | 313120 | 10.1 | 18 | 24 / 24 | 18.2 / 12.1 | 74 |
| n0526 | own | tri3 t8 r0.8 c256 | 4.56 | 128 | 1380132 | 12.5 | 312 | 89 / 52 | 22.3 / 13.3 | 138 |
| n0526 | own | tri5 t8 r0.8 c256 | 4.56 | 175 | 800234 | 13.1 | 316 | 419 / 167 | 27.1 / 16.3 | 90 |
| n0526 | own | sides t8 r0.8 c256 | 4.56 | 128 | 1695620 | 11.9 | 205 | 55 / 37 | 21.7 / 12.6 | 68 |
| n0526 | own | quad t8 r0.8 c256 | 11.94 | 762 | 5415 | 20.1 | 50 | 56 / 37 | 26.5 / 15.5 | 412 |
| n0526 | own | pair t28 r0.506 c256 | 4.18 | 84 | 829944 | 12.7 | 52 | 50 / 31 | 23.4 / 13.9 | 56 |
| n0526 | own | tri3 t8 r0.62 c256 | 4.56 | 128 | 1263770 | 12.6 | 325 | 100 / 55 | 23.3 / 14.0 | 33 |
| n0526 | own | sides t8 r0.62 c256 | 4.56 | 128 | 1543208 | 12.1 | 212 | 66 / 40 | 21.9 / 12.4 | 33 |
| n0526 | own | quad t7 r1.01 c256 | 7.09 | 431 | 69501 | 16.6 | 165 | 202 / 133 | 27.2 / 16.0 | 256 |
| n0526 | own | pair t8 r0.8 c0 | 0.73 | 15 | 16962258 | 4.5 | 243 | 335 / 270 | 20.9 / 12.2 | 173 |
| n0526 | own | tri3 t8 r0.8 c0 | 4.56 | 128 | 10363908 | 9.5 | 844 | 212 / 236 | 19.9 / 12.3 | 107 |
| n0526 | own | tri5 t8 r0.8 c0 | 4.56 | 175 | 1653554 | 11.9 | 428 | 586 / 268 | 28.8 / 17.1 | 127 |
| n0526 | own | sides t8 r0.8 c0 | 4.56 | 128 | 10605648 | 8.9 | 621 | 147 / 194 | 20.4 / 11.6 | 72 |
| n0526 | own | quad t8 r0.8 c0 | 11.94 | 762 | 5415 | 19.9 | 50 | 56 / 37 | 26.4 / 14.9 | 204 |
| n0526 | 100 | pair t8 r0.8 c256 | 17.62 | 352 | 313392 | 14.7 | 0 | 0 / 8 | 18.2 / 12.1 | 21 |
| n0526 | 100 | tri3 t8 r0.8 c256 | 120.82 | 3383 | 1541498 | 17.0 | 17 | 0 / 13 | 22.3 / 13.3 | 34 |
| n0526 | 100 | tri5 t8 r0.8 c256 | 120.82 | 4434 | 1745757 | 16.8 | 83 | 106 / 50 | 27.1 / 16.3 | 98 |
| n0526 | 100 | sides t8 r0.8 c256 | 120.82 | 3383 | 1772082 | 16.6 | 11 | 0 / 12 | 21.7 / 12.6 | 33 |
| n0526 | 100 | quad t8 r0.8 c256 | 339.42 | 19977 | 77586 | 21.8 | 45 | 49 / 51 | 26.5 / 15.5 | 210 |
| n0526 | 100 | pair t28 r0.506 c256 | 99.82 | 1996 | 832826 | 17.3 | 3 | 0 / 15 | 23.4 / 13.9 | 39 |
| n0526 | 100 | tri3 t8 r0.62 c256 | 120.82 | 3384 | 1440345 | 17.1 | 22 | 0 / 12 | 23.3 / 14.0 | 33 |
| n0526 | 100 | sides t8 r0.62 c256 | 120.82 | 3383 | 1748434 | 16.6 | 13 | 0 / 12 | 21.9 / 12.4 | 33 |
| n0526 | 100 | quad t7 r1.01 c256 | 201.32 | 11499 | 577612 | 19.2 | 120 | 138 / 110 | 27.2 / 16.0 | 265 |
| n0526 | 100 | pair t8 r0.8 c0 | 17.62 | 352 | 6715201 | 10.3 | 18 | 0 / 95 | 20.9 / 12.2 | 136 |
| n0526 | 100 | tri3 t8 r0.8 c0 | 120.82 | 3383 | 5401384 | 15.2 | 74 | 0 / 64 | 19.9 / 12.3 | 67 |
| n0526 | 100 | tri5 t8 r0.8 c0 | 120.82 | 4434 | 4278414 | 15.5 | 152 | 181 / 167 | 28.8 / 17.1 | 201 |
| n0526 | 100 | sides t8 r0.8 c0 | 120.82 | 3383 | 5250902 | 15.1 | 36 | 0 / 45 | 20.4 / 11.6 | 61 |
| r03 | own | pair t8 r0.8 c256 | 0.46 | 9 | 327496 | 9.5 | 0 | 0 / 18 | 38.5 / 24.9 | 23 |
| r03 | own | tri3 t8 r0.8 c256 | 3.25 | 91 | 1236299 | 12.1 | 2 | 0 / 36 | 43.6 / 30.9 | 49 |
| r03 | own | tri5 t8 r0.8 c256 | 3.25 | 127 | 470839 | 13.2 | 0 | 0 / 71 | 48.7 / 30.6 | 80 |
| r03 | own | sides t8 r0.8 c256 | 3.25 | 91 | 1509609 | 11.5 | 3 | 0 / 30 | 39.5 / 27.0 | 38 |
| r03 | own | quad t8 r0.8 c256 | 9.22 | 596 | 1266 | 20.9 | 0 | 0 / 10 | 38.7 / 24.7 | 212 |
| r03 | own | pair t28 r0.506 c256 | 2.73 | 55 | 828092 | 12.1 | 1 | 0 / 20 | 44.2 / 26.6 | 45 |
| r03 | own | tri3 t8 r0.62 c256 | 3.25 | 92 | 1096788 | 12.2 | 2 | 0 / 30 | 43.2 / 30.1 | 53 |
| r03 | own | sides t8 r0.62 c256 | 3.25 | 91 | 1304991 | 11.7 | 3 | 0 / 29 | 41.3 / 29.4 | 62 |
| r03 | own | quad t7 r1.01 c256 | 5.45 | 336 | 28120 | 17.4 | 0 | 0 / 29 | 44.8 / 29.7 | 255 |

## 5. The three model predictions against the measurements

### 5.1 Larger tuples repeat less, about q^n

q = share of query landmarks with a map landmark within 1 m at the true pose (queries within 5 m of a map
keyframe; evaluator only). "All n found again": share of query tuples whose n landmarks all have such a partner.
"Partner tuple in the map table": share of query tuples whose partner tuple was also formed in a map view (the
same n landmarks among the neighbours of one view) and kept by the stop list.

| set | variant | n | q | q^n | all n found again | partner tuple in the map table |
|---|---|---|---|---|---|---|
| k13 | pair_t28_r0.506_c256 | 2 | 0.908 | 0.825 | 0.829 | 0.503 |
| k13 | pair_t8_r0.8_c256 | 2 | 0.908 | 0.825 | 0.826 | 0.382 |
| k13 | quad_t7_r1.01_c256 | 4 | 0.908 | 0.681 | 0.719 | 0.109 |
| k13 | quad_t8_r0.8_c256 | 4 | 0.908 | 0.681 | 0.716 | 0.108 |
| k13 | sides_t8_r0.8_c256 | 3 | 0.908 | 0.750 | 0.764 | 0.236 |
| k13 | tri3_t8_r0.8_c256 | 3 | 0.908 | 0.750 | 0.764 | 0.239 |
| k13 | tri5_t8_r0.8_c256 | 3 | 0.908 | 0.750 | 0.764 | 0.236 |
| n0526 | pair_t28_r0.506_c256 | 2 | 0.847 | 0.718 | 0.677 | 0.198 |
| n0526 | pair_t8_r0.8_c256 | 2 | 0.847 | 0.718 | 0.653 | 0.130 |
| n0526 | quad_t7_r1.01_c256 | 4 | 0.847 | 0.515 | 0.502 | 0.016 |
| n0526 | quad_t8_r0.8_c256 | 4 | 0.847 | 0.515 | 0.476 | 0.014 |
| n0526 | sides_t8_r0.8_c256 | 3 | 0.847 | 0.608 | 0.573 | 0.049 |
| n0526 | tri3_t8_r0.8_c256 | 3 | 0.847 | 0.608 | 0.573 | 0.049 |
| n0526 | tri5_t8_r0.8_c256 | 3 | 0.847 | 0.608 | 0.573 | 0.048 |
| r03 | pair_t28_r0.506_c256 | 2 | 0.237 | 0.056 | 0.153 | 0.035 |
| r03 | pair_t8_r0.8_c256 | 2 | 0.237 | 0.056 | 0.162 | 0.024 |
| r03 | quad_t7_r1.01_c256 | 4 | 0.237 | 0.003 | 0.112 | 0.000 |
| r03 | quad_t8_r0.8_c256 | 4 | 0.237 | 0.003 | 0.113 | 0.000 |
| r03 | sides_t8_r0.8_c256 | 3 | 0.237 | 0.013 | 0.129 | 0.004 |
| r03 | tri3_t8_r0.8_c256 | 3 | 0.237 | 0.013 | 0.129 | 0.004 |
| r03 | tri5_t8_r0.8_c256 | 3 | 0.237 | 0.013 | 0.129 | 0.004 |

Result: the share of tuples whose points are all seen again follows q^n within 0.07 on k13 and n0526 (k13: 0.83,
0.76, 0.72 for n = 2, 3, 4 against 0.83, 0.75, 0.68). The share whose partner tuple is in the map table falls much
faster with n (k13: 0.38, 0.24, 0.11; n0526: 0.13, 0.05, 0.014): the map must also form the same n-subset among
the neighbours of one view, and this costs more than seeing the points. The prediction holds for the points; in
the map table the step from 3 to 4 points costs a factor 0.46 (k13) and 0.29 (n0526), not q = 0.91 and 0.85.

### 5.2 Chance votes per cell do not grow along roads; 5.3 the count needed grows with log map size

Votes: the best wrong hypothesis (more than 15 m away) on the own map, and the best hypothesis on x100 (all
wrong). Counts: the excess count of the count check. sigma, theta: tail scale and count level of the own map's
map-only step. "p99 predicted at x100" = own p99 + sigma ln(M_x100 / M_own) (exponential tail, chances in
proportion to map tuples).

| set | variant | votes best wrong, own (median) | votes best, x100 (median / p99) | sigma | theta own | own null: best excess p99 / max | M x100 / M own | p99 predicted at x100 | excess best, x100 (p99 / max) | answers on x100 |
|---|---|---|---|---|---|---|---|---|---|---|
| k13 | pair_t28_r0.506_c256 | 30 | 9 / 18 | 3.11 | 48.8 | 40.9 / 48.9 | 87 | 54.7 | 15.5 / 20.6 | 0 |
| k13 | pair_t8_r0.8_c256 | 31 | 9 / 18 | 4.62 | 56.4 | 43.6 / 50.0 | 82 | 63.9 | 15.4 / 20.6 | 0 |
| k13 | quad_t7_r1.01_c256 | 36 | 62 / 275 | 4.99 | 48.5 | 34.2 / 41.2 | 78 | 56.0 | 18.2 / 25.2 | 0 |
| k13 | quad_t8_r0.8_c256 | 6 | 13 / 119 | 4.77 | 40.0 | 28.8 / 33.4 | 80 | 49.6 | 18.1 / 31.1 | 0 |
| k13 | sides_t8_r0.62_c256 | 42 | 11 / 29 | 4.62 | 52.3 | 39.3 / 46.2 | 78 | 59.5 | 15.1 / 18.1 | 0 |
| k13 | sides_t8_r0.8_c256 | 43 | 10 / 24 | 4.80 | 53.3 | 38.7 / 45.4 | 78 | 59.6 | 15.5 / 18.1 | 0 |
| k13 | tri3_t8_r0.62_c256 | 60 | 13 / 28 | 3.75 | 51.9 | 41.6 / 53.6 | 78 | 58.0 | 17.0 / 20.2 | 0 |
| k13 | tri3_t8_r0.8_c256 | 61 | 13 / 31 | 3.75 | 52.2 | 42.0 / 46.4 | 78 | 58.3 | 15.4 / 22.8 | 0 |
| k13 | tri5_t8_r0.6_c256 | 45 | 38 / 111 | 4.28 | 52.4 | 40.7 / 46.0 | 78 | 59.3 | 18.8 / 26.5 | 0 |
| k13 | tri5_t8_r0.8_c256 | 90 | 47 / 130 | 3.90 | 53.9 | 42.7 / 49.8 | 78 | 59.7 | 19.1 / 31.1 | 0 |
| k13 | tri5_t8_r1_c256 | 138 | 49 / 129 | 3.32 | 50.6 | 41.6 / 49.4 | 78 | 56.1 | 17.4 / 22.1 | 0 |
| n0526 | pair_t28_r0.506_c256 | 31 | 10 / 22 | 2.19 | 23.4 | 18.0 / 34.0 | 23 | 24.9 | 18.9 / 25.9 | 1 |
| n0526 | pair_t8_r0.8_c256 | 24 | 8 / 17 | 1.79 | 18.2 | 13.7 / 20.9 | 23 | 19.3 | 13.5 / 20.6 | 1 |
| n0526 | quad_t7_r1.01_c256 | 133 | 98 / 768 | 2.95 | 27.2 | 19.1 / 40.2 | 27 | 28.8 | 21.8 / 28.5 | 0 |
| n0526 | quad_t8_r0.8_c256 | 37 | 46 / 399 | 2.93 | 26.5 | 18.7 / 43.9 | 27 | 28.4 | 22.3 / 37.6 | 2 |
| n0526 | sides_t8_r0.62_c256 | 40 | 10 / 34 | 2.16 | 21.9 | 16.1 / 43.4 | 25 | 23.1 | 16.5 / 24.1 | 3 |
| n0526 | sides_t8_r0.8_c256 | 37 | 10 / 29 | 2.15 | 21.7 | 16.5 / 37.2 | 25 | 23.5 | 16.4 / 22.4 | 1 |
| n0526 | tri3_t8_r0.62_c256 | 55 | 10 / 33 | 2.35 | 23.3 | 17.1 / 39.6 | 25 | 24.7 | 17.0 / 26.8 | 1 |
| n0526 | tri3_t8_r0.8_c256 | 52 | 10 / 31 | 2.16 | 22.3 | 17.1 / 36.9 | 25 | 24.1 | 19.5 / 32.5 | 3 |
| n0526 | tri5_t8_r0.6_c256 | 91 | 35 / 182 | 3.00 | 28.5 | 20.5 / 42.5 | 25 | 30.2 | 20.9 / 37.8 | 0 |
| n0526 | tri5_t8_r0.8_c256 | 167 | 41 / 194 | 2.79 | 27.1 | 19.8 / 44.4 | 25 | 28.8 | 20.5 / 26.4 | 0 |
| n0526 | tri5_t8_r1_c256 | 232 | 43 / 157 | 2.71 | 26.6 | 19.0 / 42.6 | 25 | 27.8 | 21.6 / 24.8 | 0 |

Result 5.2: the chance votes do not grow with 100 km of other roads; they fall (k13 tri5: 90 on the own map, 47
on x100; n0526: 167 and 41). The wrong places with many votes on the own map are places of the same drive (the
same road seen again), not chance. The prediction holds.

Result 5.3: the chance count does not grow as predicted. On k13 the p99 of the best excess on x100 (15-19) is far
below the own map's p99 (39-44) and the prediction (55-64): the own map's tail is made by places of the own drive
that look alike, not by the number of map tuples. On n0526 the x100 p99 (13-22) is near the own p99 (14-21) and
below the prediction (19-30); single maxima on x100 (21-38) reach the own maxima (21-44). With own-map levels (rule A),
the 5-number triple gives no answer on x100 at every radius, while the weaker keys give 1-3 on n0526 and the quads
at reference values give 2. The data do
not support "the count needed grows with log map size" over this range (x23 to x87 in tuples); they support "the
level from the own map is enough at 100 km for the 5-number triple, not for the weaker keys".

## 6. Conclusion

What the tables show:

- **(a) The smallest tuple that fixes the pose is not enough at 100 km.** Pairs fix the 4-DoF pose (heading and
  3-D translation with a known vertical) and do well on the own maps (436-455 on k13), but under the read cap they
  find 3 (k13) and 27 (n0526) at 100 km: with 2 numbers the 100 km map falls into 635 sub-cells (k13), and the cap of
  256 reads keeps almost no right map pair (right candidates 0). Fair values (28 neighbours, 0.506 m) give 2 and
  110; without the cap 114 and 136, with 2 false answers on n0526. The claim "the smallest tuple is enough" is not
  supported.
- **(b) The two height numbers carry the scaling.** Triples without heights find 437 / 735 on the own maps
  (against 444 / 778 with heights) but 341 / 269 at 100 km (against 418 / 688), and give 2 wrong answers at 100 km
  and 3 answers on x100 on n0526. With heights the 5-number triple gives no false answer on any map at 0.8 m. The
  sorted sides (STD, Outram) behave like the planar triples (296 / 175 at 100 km). These keys lose to the read cap
  (crowded sub-cells: right candidates 38 and 21 against 262 on k13 at 100 km) and to chance votes (n0526 100 km:
  median 0 true votes against 12-13 wrong).
- **(c) The quads lose fewer answers from the own map to 100 km, but stay below the 5-number triple and add false
  answers.** Fair values (7 neighbours, 1.01 m): 418 -> 405 on k13 and 706 -> 663 on n0526 (the triple: 444 -> 418
  and 778 -> 688), with 1 wrong answer at 100 km on n0526. Reference values (8 neighbours, 0.8 m): 398 -> 394 and
  620 -> 545, 2 answers on x100 on n0526. The quads have 19-25 bits per lookup at 100 km and lose little to the read
  cap, but their tuples repeat less (partner quad in the map table for 11 % and 1.4 % of query quads against 24 %
  and 5 % for triples), so they start lower; the gap closes at 100 km (k13: 13 against 26 answers lost) but does
  not reverse at this size. Their map tables are 2.6 and 4.6 times larger (k13 100 km: 8.2 and 14.5 GB against 3.1 GB) and
  the queries 2-3 times slower on this path.
- In one sentence: on these development maps up to 100 km the 5-number triple gives the most answers and no false
  answer; weaker keys lose at scale to the read cap and chance votes, the quads lose because their tuples do not
  repeat, and the smallest tuple (the pair) is not enough.
- The radius of the reference is not critical: 0.6, 0.8 and 1.0 m give 414-421 (k13 100 km) and 673-688 (n0526
  100 km); 0.6 m gave one wrong answer on n0526 at 100 km.

## 7. Limits

- The quad trend (fewer answers lost per map step than the triple) is measured at one map size; at much larger
  maps the order could change. Quad tables at 100 km need 8-20 GB of GPU memory on this path.
- All rows run on the PyTorch path. Row 3 matches the stored answers except 3 of 691 answers on n0526 at 100 km
  (float rounding of descriptors and fits). Times are those of this path; the own-map times were taken on a shared
  GPU.
- The "fair" values follow one rule each (noise per number, tuples per landmark); other rules could change the
  rows of the weaker keys by tens of answers (see the fair against the reference rows).
- No-cap rows keep at most 4 million candidates per query (the design limit); the weak keys reach it.
- r03: the ground truths of the two sessions do not align; found and near are not separable there, and the oracle
  numbers of r03 are not valid.
- Development data only: k13 and n0526 each 1,000 queries, r03 1,000 of 5,301. The joint maps are the 100 km step
  of the size study (KITTI 21 parts, NCLT 23 parts), without mirrored copies.
- The model predictions use the oracle (ground truth) only for diagnosis; the decision of every row uses only the
  map statistics of its own map.

## 8. Commands

```
source <env>   # PYTHONPATH=src, WORK_ROOT and BOREAS_ROOT of the main checkout
python scripts/key_ablation/maps.py enum  --qset k13 --step 100 --n 3 --take 8
python scripts/key_ablation/maps.py table --qset k13 --step 100 --key tri5 --take 8 --radius 0.8
python scripts/key_ablation/run.py null   --qset k13 --variant tri5_t8_r0.8_c256      # map-only step
python scripts/key_ablation/run.py run    --qset k13 --step 100 --variant tri5_t8_r0.8_c256
python scripts/key_ablation/run.py oracle --qset k13 --variant tri5_t8_r0.8_c256      # ground truth
python scripts/key_ablation/check_ref.py  --qset k13 --step own                      # row 3 check
python scripts/key_ablation/evaluate.py; python scripts/key_ablation/predict.py
```

Changes outside `scripts/key_ablation/`: `scripts/mapsize/parts.py` (Wild-Places and Spires paths fall back to
the lab NAS when the T9 copies are missing). `src/` and the tuple-hash algorithm are not changed.
