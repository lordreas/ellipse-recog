# Hash dimensionality and hash levels (agent "dims", night 2026-11-24 to 2026-11-25)

Brief: `data/work/demos/_status/brief_dims.md`; rules: `agent_rules_v5.md`. Progress: `data/work/demos/_status/dims.md`.
Branch `dims` (worktree `agent-a5e2db8331bb91c80`, from `satellite-recog` at `255b4c9`). No file under `src/` is
changed: this is a statistics study, not a method. All numbers are on the tune part (204 single images); no report
run. "Oracle" = the number uses the truth (diagnosis only).

**Result (tune part; predicted counts come from the validated vote model, true counts are ORACLE).**

- Two keys share the sweet spot: the triple with its three edge directions in the key (3 points + 3 directions
  relative to AB, 6 numbers, 10.9 bits; predicted 173-175 of 204 tune queries with the true bin verified, measured
  181-182) and the pair with its two directions (3 numbers, 5.8 bits; the model says 163, but the engine measured 178
  and the model's miss is on the pair's true votes, section 8; on strips the model gives pairs 174, triples 170).
  3 points without directions: 145; 4 points with the cap: 102-123, without the cap 119-147; 5 points: 55-61; hash
  level 2: 47-79.
- Directions in the key give the same candidates and the same true votes as today's test after the lookup (91 M
  candidates per query at 2,460 km2 instead of 1.9 G enumerated): the key can replace the test.
- More numbers from more points do not pay: the corners are found again with 0.48, the map rebuilds 72% of the true
  triples but only 64% of the 4-tuples (9% of the 5-tuples with the cap), and overlapping 4-tuples of one chance
  alignment vote together (the 512th chance bin of a piece has 17-28 votes for 4-tuples against 9 for triples).
- The query cap "largest span first" removes the 4-tuples that the map reproduces (true-bin votes 7 with the cap, 26
  without).
- Counting distinct query corners per bin instead of tuples removes most of the 4-tuple clumping (+7 to +16) but does
  not help the triples at 512 bins per piece (-8; +3 at 2,048).
- Hash levels: no gain. Sparse objects are almost never rebuilt by the map (true level-2 tuple in 0-3 of 204
  queries), dense objects in 49-133 of 204; as the voting tuple they give 47-79 verified queries.
- Neighbours and tolerance: at equal chance candidates a larger map take and no query cap add no true triples;
  take 12 on both sides adds true triples (39 vs 26) but they clump like the 4-tuples, so the vote test shows no gain
  at 512 bins per piece (171-174 vs 175), also with the corner vote rule; the tolerance optimum is broad (2.5-3 m,
  10-15 deg) and today's 2.5 m / 10 deg is on it.
- The model (validated on today's variant: 175 vs 181 measured) ranks constructions; a single 1 km2 sample block is
  not enough (block 0 alone was 6-12 too optimistic).

## 1. Method of the study

Scripts: `scripts/aerial/dm_lib.py` (tuples, orderings, numbers, GPU lookup, 2D fit, engine bins, the engine's choice
with suppression), `dm_study.py` (the two passes), `dm_levels.py` (hash levels), `dm_vote.py` (tables and the vote
test), `dm_plots.py` (plots). Data: query corners and directions of `d_harris05_d5k_ow4_z19`, the map corners of
`big_d_harris05_d5k_z19` (+-24.8 km, 11.8 million) with the directions of `harris05_d5k_ow4`, the truth of
`Frames().true_similarity(frame, Mount.load(), 80.0)`; query coordinates in metres with the measured height (as the
engine sees them).

- **Tuples.** The pool rule of the engine for any k: each corner with every k-1 of its 8 nearest, all within 80 m,
  span 10-150 m, duplicates removed; the query keeps the 1,024 with the largest span (the engine's cap).
- **Order.** Map: A, B the farthest pair, A the end with the smaller sum of distances, the other points by their
  distance from A (for k = 3 the rule of `core/triples.canonical`). Query: every ordering that the slack rule allows
  (slack 0.6 m = the engine's `order_slack`; for k > 3 the sum rule within 3 x slack x (k - 2) and the other points
  within 2 x slack).
- **Numbers.** Metric: L = |AB|, then x, y of every further point in the frame of AB (2k - 3 numbers). Without scale:
  x / L, y / L (2k - 4), with the tolerance r / L of the map tuple. Directions (edge direction modulo 90 deg): relative
  to AB (one per corner) or differences to corner A (k - 1). "fit" = today's test after the lookup (the three
  directions under the heading of the triple fit). Tolerance: Euclidean over the metric numbers <= r, every angle
  number <= a.
- **Candidate** = one (query tuple, map tuple) pair with at least one ordering within the tolerance; it is fitted
  (2D rigid fit, gate: rms <= 3 m) and votes in the two engine grids (5 m cells, 36 heading steps, grid 1 shifted by
  half a step), as `aerial/pieces.run_piece`.
- **True pass (per query).** ORACLE funnel: query tuples with all corners found again (the nearest map corner within
  3 m of the true position); of these, the map built the same tuple; of these, the numbers within the tolerance (query
  corners in the map tuple's order). Votes of the true bin (not an oracle on the method side): every query tuple
  against every map tuple near the true place (footprint plus 30 m), the best bin within one cell and one heading
  step of the truth, the definition of the engine's `votes_true`.
- **Chance pass.** Sample blocks of 1 km2 at the centres of 5 x 5 pieces spread over the 10 x 10 pieces of the
  2,460 km2 box (the flight piece replaced by one 10 km away). Every query against the map tuples whose first point
  lies in the block plus 150 m; candidates per km2 count map tuples with the first point in the block; the votes
  count bins whose translation lies in the block (so each such bin has all its votes).
- **Bits** = -log2 (candidates / (query tuples x map tuples)), pooled over queries and blocks.
- **Vote test.** The engine verifies the best 512 chosen bins of each 5 km piece (`P5o200`; a piece holds 5.4 x 5.4
  km of map tuples with the overlap). Predicted: the true bin is verified if fewer than 512 chosen chance bins of a
  piece have at least as many votes as the true bin; the chosen chance bins per km2 come from the sample blocks with
  the engine's choice and suppression (`pc_choose`: a bin within one cell and one heading step of a chosen bin is
  skipped). The threshold per piece does not depend on the map size (each piece verifies its own 512 bins), so the
  prediction is the same at 100, 625 and 2,460 km2 when the map is cut into 5 km pieces.

## 2. Validation of the vote test on today's variant

Today's variant (3 points + 3 directions under the fit heading, 2.5 m, 10 deg) with the engine's own map triples
(the piece files of `pc-tune-B24.8km-P5o200-dircd12k-h25`, stop list `cap_random` 20% recomputed per piece), against
the measured columns of the reference run `pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0` (per-piece files
`pieces_runs/h24800_p5o200_dircd12k_h25_b512/s0/`). 204 queries, chance from 8 sample blocks (8 km2) x 204 queries.
`dm_vote.py --true val_engine --chance val_engine --validate`, per query in `diag/dm_validation_val_engine_val_engine.csv`.

| Quantity | Model | Measured |
|---|---|---|
| rule check: true votes > votes of the 512th chosen bin of the true piece | | 181 (= `rank_chosen >= 0`: 181, the same queries) |
| votes of the true bin, median (q25, q75) | 17 (10, 25) | 17 (11, 26) |
| per query: model - measured | median 0; within 2 votes in 203 of 204; r = 0.999 | |
| votes of the 512th chosen chance bin of the piece, median | 7 | 6 |
| chance candidates per query and km2 after the direction test | 24,600 (sample blocks) | 19,900 (all pieces) / 22,200 (true piece) |
| queries with the true bin verified | **175** | **181** (all 175 also measured; the 6 others: modelled 512th bin 9-10, measured 7-8) |
| the same at 2.0 m (measured run `pc-tune-B24.8km-P5o200-dircd12k-g512-s0`) | 165 | 173 |

- The true side is exact: the votes of the true bin come out as the engine counts them.
- The chance side is about one vote too high (the sample blocks have 10-20% more chance candidates per km2 than the
  pieces on average), so the model gives 6-8 queries fewer than measured (3-4%). One block alone gave 183, four blocks
  176: the spread between blocks is of the same size. **The model ranks variants; differences of fewer than about 8
  queries are not resolved.**

## 3. Part A: one hash, variants (2D, known scale)

Own map tuples (no stop list), query cap 1,024 (largest span first), 2.5 m and 10 deg. True: all 204 tune queries
(found = the true place in the best 300 of `pc-tune-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa`, 166 queries; lost =
the other 38). Chance: 102 queries (every second) x 4 sample blocks (`b00 b06 b12 b18`; sample size in
`diag/dm_table_a_own_a_own.csv`, column `pairs_tested`, at least 1.6 x 10^11 tuple pairs per variant). Candidates
per query = candidates per km2 x area (they grow linearly with the area). Variant names: kN = N points; d = directions
relative to AB (one per corner); ddM = M direction differences to corner A; fit = today's test after the lookup;
s = without scale. Run `dm_study.py --pass true/chance --tag a_own`, table `dm_vote.py --true a_own --chance a_own`.

| Variant | Numbers | Bits | Map tuples per km2 | Query tuples (kept) | True tuples, found queries q25 / median / q75 (ORACLE) | True, lost queries, median | True-bin votes, found / lost (median) | Candidates per query at 100 / 625 / 2,460 km2 (millions) | 512th chance bin per piece (median) | Predicted queries with the true bin verified (of 204) |
|---|---|---|---|---|---|---|---|---|---|---|
| k2_d2: 2 points + 2 directions | 3 | 5.8 | 15k | 241 | 14 / 21 / 34 | 8 | 10 / 5 | 6.4 / 40 / 156 | 5 | 163 (engine measured 178; section 8) |
| k3: 3 points (today's key) | 3 | 6.3 | 76k | 1,024 | 29 / 54 / 76 | 14.5 | 39.5 / 12.5 | 93 / 579 / 2,278 | 20 | 145 |
| k3_dd1: + 1 direction difference | 4 | 7.9 | 76k | 1,024 | 24 / 38 / 59 | 10 | 30.5 / 9.5 | 30 / 186 / 733 | 13 | 152 |
| k3_dd2: + 2 direction differences | 5 | 8.6 | 76k | 1,024 | 21 / 36 / 56 | 8 | 27.5 / 8 | 19 / 117 / 462 | 12 | 148 |
| k3_fit: today (key + test after the lookup) | 6 | 10.9 | 76k | 1,024 | 18 / 33 / 48 | 5.5 | 27 / 8 | 3.7 / 23 / 91 | 9 | 173 |
| k3_d3: 3 points + 3 directions in the key | 6 | 10.9 | 76k | 1,024 | 17 / 31 / 46 | 6.5 | 27 / 8 | 3.7 / 23 / 91 | 9 | 173 |
| k4: 4 points | 5 | 13.0 | 173k | 1,024 of 2,444 | 1 / 5 / 12 | 1 | 8 / 2 | 1.9 / 12 / 47 | 6 | 102 |
| k4_dd1 | 6 | 14.8 | 173k | 1,024 | 0 / 4 / 9 | 0.5 | 6 / 1.5 | 0.6 / 3.6 / 14 | 4 | 107 |
| k4_dd3 | 8 | 16.4 | 173k | 1,024 | 0 / 3 / 7 | 0 | 4 / 1 | 0.2 / 1.1 / 4 | 3 | 99 |
| k4_d4: 4 points + 4 directions | 9 | 18.6 | 173k | 1,024 | 0 / 2 / 7 | 0 | 4 / 1 | 0.04 / 0.2 / 0.9 | 2 | 123 |
| k5: 5 points | 7 | 19.2 | 235k | 1,024 of 3,234 | 0 / 0 / 3 | 0 | 1 / 0 | 0.03 / 0.2 / 0.7 | 2 | 61 |
| k5_dd4 | 11 | 23.2 | 235k | 1,024 | 0 / 0 / 1 | 0 | 0 / 0 | 0.002 / 0.01 / 0.04 | 0 | 55 |

## 4. Part B: hash levels (hash of hashes)

`scripts/aerial/dm_levels.py`; families `l2s5 l2s6 l2s3` (sparse) and `l2d5 l2d6` (dense) of `dm_study.py`. A level-1
object is a triple in its canonical order (centroid, shape L / along / across, orientation of AB). Rules:

- sparse: one triple per corner (the corner and its 2 nearest corners, span 10-150 m); an object's neighbours are its 3
  nearest objects (centroids) within 60 m;
- dense: every triple of a corner with 2 of its 4 nearest (6 per corner); neighbours: the 6 nearest objects.

Forms: two objects sharing one corner (5 corners, 7 independent numbers, `*5`), two separate objects (6 corners, 9
numbers, `*6`), an object with two of its neighbours (up to 9 corners and 15 numbers, `l2s3`). Numbers: all member
points in the frame of the first member (the member with the larger |AB|; a query also tries the other order when
the two |AB| are within 2 x slack, and the member orderings of the slack rule). `_dd` = plus the direction difference
of every further corner to the first corner. True: 204 queries; chance: 102 queries x 4 blocks.

| Form | Queries with >= 1 true level-2 tuple (ORACLE; 2.5 / 4 / 5 m) | Map builds the same tuple in >= 1 (queries) | Bits (2.5 / 4 m) | Candidates per query at 2,460 km2 (2.5 / 4 m) | Predicted verified (2.5 / 4 m) |
|---|---|---|---|---|---|
| sparse, 5 corners | 2 / 3 / 3 | 3 | | | |
| sparse, 6 corners | 0 / 0 / 1 | 5 | | | |
| sparse, 3 objects | 0 / 0 / 0 | 0 | | | |
| dense, 5 corners | 80 / 127 / 133 | 140 | 17.1 / 13.2 | 0.7 M / 10 M | 60 / 65 |
| dense, 5 corners + directions | | 140 | 19.8 / 16.0 | 0.10 M / 1.3 M | 58 / 75 |
| dense, 6 corners | 49 / 98 / 112 | 118 | 21.2 / 16.1 | 0.05 M / 1.6 M | 47 / 65 |
| dense, 6 corners + directions | | 118 | 24.5 / 19.4 | 0.005 M / 0.15 M | 48 / 79 |
| triples k3_d3 (for comparison) | 202 (2.5 m) | | 10.9 | 91 M | 173 |

Levels 3 and 4 (counted, upper bounds): a true level-3 tuple made of two level-2 tuples needs at least two true
level-2 tuples in the query; dense 5 corners: 62 queries (2.5 m) / 108 (4 m); level 4 (four level-2 tuples): 43 / 81;
sparse: 0. The pairing must also be built in both views, so the true numbers are lower.

- **No gain from levels on the aerial corners**, as the user expected above level 2, and level 2 itself loses: both
  members must be reproduced as objects in both views. The sparse objects (2 nearest corners) are almost never
  reproduced (the map builds the same level-2 tuple in 0-5 queries); the dense objects are, but then the pairing of
  neighbours is as unstable as the 4-point tuples of part A.
- The extra bits are not needed: with the triples the chance bins of a piece already stop at 7-9 votes (512th bin)
  while the true bin has 27 votes (median, found queries). A level-2 candidate is two triple candidates that agree on
  one pose, which is what the vote counts.
- Cost: dense map 54,000 (5 corners) / 59,000 (6 corners) level-2 tuples per km2, plus the objects.

## 5. Vote rules: tuples or distinct corners (the lead's question of 23:40)

Overlapping tuples vote together: a 4-tuple chance alignment of 5-7 corners gives many tuple votes. Rules for the
value of a bin (ranking and the 512 chosen bins per piece), measured in the model (`--rules`, `dm_rules_table.py`):
tuples = today (candidates per bin); a = distinct query corners among the voting candidates; b = distinct (query
corner, map corner) pairs; c = distinct first corners A of the ordered query tuples (a proxy for "distinct anchors":
the study keeps tuples sorted, not the anchor of the pool rule). ORACLE true side (204 queries), chance 102 queries x 4
blocks. Columns: 512th chosen chance bin of a piece (median) | true bin found / lost queries (median) | predicted
queries with the true bin verified at 512 / 2,048 bins per piece.

| Construction | tuples | a | b | c |
|---|---|---|---|---|
| 3 pts + 3 dirs, cap 1,024, 2.5 m / 10 deg | 9 \| 27 / 8 \| **175 / 182** | 12.5 \| 23 / 11 \| 167 / **185** | 15 \| 26 / 12.5 \| 151 / 175 | 6 \| 14 / 6 \| 168 / 181 |
| 3 pts + 3 dirs, cap 1,024, 3 m / 15 deg | 16 \| 42.5 / 15 \| 173 / 183 | 18 \| 30 / 17 \| 168 / 185 | 22.5 \| 35 / 18 \| 148 / 165 | 10 \| 19 / 10 \| 169 / 183 |
| 4 pts + 4 dirs, no cap, 2.5 m / 10 deg | 8 \| 23.5 / 5 \| 147 / 166 | 11 \| 18.5 / 7.5 \| 154 / 171 | 13 \| 19 / 8 \| 134 / 157 | 5 \| 9 / 3 \| 144 / 165 |
| 4 pts + 4 dirs, no cap, 3 m / 15 deg | 17 \| 44 / 8.5 \| 145 / 165 | 16 \| 26 / 13 \| 153 / 166 | 22 \| 28.5 / 13.5 \| 127 / 145 | 8 \| 14 / 5 \| 150 / 160 |
| 4 pts + 4 dirs, no cap, 4 m / 10 deg | 28 \| 64.5 / 12.5 \| 139 / 154 | 19.5 \| 30.5 / 14 \| 155 / 172 | 29 \| 39 / 17 \| 133 / 148 | 10 \| 17.5 / 6.5 \| 145 / 162 |

- For the triples no rule gains at 512 bins (a: -8, c: -7, b: -24); with 2,048 bins rule a gains 3. A chance
  alignment of triples also spreads over many corners (chance bins of 12-15 distinct corners), and the lost queries
  gain only from 8 to 11.
- For the 4-tuples rule a removes the clumping (4 m: 512th chance bin 28 -> 19.5 while the lost queries keep 14) and
  gains 7-16 queries (139-147 -> 153-155), but stays 20 below the triples with today's rule (175).

### 3.1 The query cap and the 4-point tuples

The engine keeps the 1,024 query tuples with the largest span. For triples this drops 92 of 1,116 (median) and costs
little; for 4-tuples it keeps 1,024 of 2,444 and removes the ones the map reproduces (ORACLE, 4 pts, 2.5 m, found
queries): with the cap 38.5 have all corners found again, the map builds 13, the tolerance keeps 4, true-bin votes 7;
without the cap 131 / 84 / 29.5 / 26. The map builds the same 4-tuple for 64% of the found ones (triples 72%), so the
"map builds another set" loss of the 4-point engine runs is mostly the cap. Without the cap (`--cap 0`; chance 102
queries x 4 blocks, `dm_vote.py --true a_k4nocap --chance v_k4c0`):

| Variant, no cap | Tolerance | Bits | Candidates per query at 2,460 km2 | True tuples found / lost (median, ORACLE) | True-bin votes found / lost | 512th chance bin | Predicted verified |
|---|---|---|---|---|---|---|---|
| k4 (5 numbers) | 2.5 m | 10.8 | 539 M | 43.5 / 4 | 34.5 / 6.5 | 20 | 119 |
| k4_d4 (9 numbers) | 2.5 m, 10 deg | 15.6 | 21 M | 23 / 2 | 23.5 / 5 | 8 | 147 |
| k4_d4 | 3 m, 15 deg | 13.1 | 115 M | 48 / 5 | 43.5 / 8.5 | 17 | 145 |
| k4_d4 | 4 m, 10 deg | 12.6 | 158 M | 49.5 / 6 | 64.5 / 12.5 | 28 | 139 |
| k3_d3 with cap (reference) | 2.5 m, 10 deg | 10.9 | 91 M | 31 / 6.5 | 27 / 8 | 9 | 173 |

The strong queries gain, the weak (lost) ones do not: their true bin stays near the chance level, which is higher for
4-tuples because overlapping 4-tuples of one chance alignment vote together (section 5).

**Rule a with take 12 / 12 without cap** (the lead's question of 01:15; `rl_q12c0`, 51 queries x the same 4 blocks;
ORACLE true side). Verified at 512 / 2,048 bins: tuples 171 / 182 (1.5 m), 174 / 184 (2.0 m), 174 / 186 (2.5 m);
rule a 172 / 187, 176 / 187, **179 / 190** (2.5 m, 336 M candidates per query at 2,460 km2). Against today (take 8,
tuples, 175 / 182) rule a with take 12 gains 4 at 512 bins (inside the model's resolution) and 8 at 2,048 bins, at 3.5
times the candidates. On block 0 alone it gave 187-193; the other blocks hold more chance clusters.

## 6. Constructions at equal chance (the lead's question of 23:00)

### 6.1 Tolerance of 3 points + 3 directions (take 8, cap 1,024)

True 204 queries (ORACLE columns), chance 102 queries x 4 blocks (`scripts/aerial/dm_tol.sh`, tag `tl_k3`).

| Tolerance | Bits | Candidates per query at 2,460 km2 | True tuples found / lost (median) | True-bin votes found / lost | 512th chance bin | Predicted verified, 512 / 2,048 bins |
|---|---|---|---|---|---|---|
| 1.5 m, 15 deg | 11.7 | 54 M | 18.5 / 2 | 15 / 4 | 6 | 163 / 173 |
| 2.0 m, 10 deg | 11.8 | 50 M | 23 / 4 | 19 / 5 | 7 | 167 / 181 |
| 2.0 m, 15 deg | 10.5 | 125 M | 30 / 6 | 22 / 7.5 | 8 | 169 / 179 |
| **2.5 m, 10 deg (today)** | 10.9 | 91 M | 31 / 6.5 | 27 / 8 | 9 | **175** / 182 |
| 2.5 m, 15 deg | 9.6 | 229 M | 40.5 / 10 | 33 / 10 | 12 | 174 / 181 |
| 3.0 m, 10 deg | 10.2 | 150 M | 37 / 8 | 35 / 11.5 | 12 | 174 / 182 |
| 3.0 m, 15 deg | 8.9 | 367 M | 49 / 12 | 42.5 / 15 | 16 | 173 / 183 |
| 3.5 m, 10 deg | 9.6 | 228 M | 41.5 / 9 | 43 / 13.5 | 16 | 169 / 187 |

The optimum is broad (2.5-3 m, 10-15 deg) and today's value is on it. At equal candidates (about 229 M) 2.5 m / 15 deg
gives 174 and 3.5 m / 10 deg 169: a wider angle adds less chance clumping than a wider metric tolerance.

## 7. Part C

### 7.1 LiDAR row: Boreas Glen Shields validation (523 queries)

`scripts/aerial/dm_lidar.py` (`diag/dm_lidar_table.csv`). Query objects as `ours_gpu_tri_comb` gets them (query pack
`demos/cross/queries/gs-val.npz`), map objects `maps/outbound/ours-681279b46ff1` (68,699), map tuples by the
keyframe rule of `ours_gpu_tri_comb` (the pool rule on the objects each keyframe observed: 8 nearest, 25 m, span
4-40 m), triples with gravity (L, along, across, dz_B, dz_C = today's 5 numbers). ORACLE: an object is found again
if a map object lies within 1 m of its true position; the map "builds" a tuple if a keyframe within 40 m formed it.
Chance: 33 queries (every 16th) against 10 fixed map windows of 100 m radius more than 500 m from the query (sample
size in the column `pairs_tested`); query tuples in canonical order only. Medians over the 523 queries (about 110
queries have no true tuple at all: no keyframe near them).

| Variant | Numbers | Bits at 0.8 m | True tuples at 0.5 / 0.8 / 1.2 m (median) | Queries with >= 1 true (0.8 m) |
|---|---|---|---|---|
| triple without z (L, along, across) | 3 | 9.7 | 120 / 152 / 161 | 414 |
| triple, z of C dropped | 4 | 12.5 | 78 / 127 / 157 | 414 |
| **triple, all 5 numbers (today)** | 5 | 14.8 | 60 / 121 / 155 | 414 |
| triple with L, dz_B, dz_C only | 3 | 8.9 | 86 / 139 / 158 | 414 |
| 4 objects without z | 5 | 16.1 | 71 / 100 / 112 | 413 |
| 4 objects, all 8 numbers | 8 | 24.0 | 21 / 65 / 100 | 401 |
| level 2: two triples sharing an object (11 numbers, 4 nearest objects) | 11 | 28.0 | 0 / 2 / 6 | 288 |
| level 2 without z | 7 | 23.5 | 2 / 6 / 8 | 318 |

- LiDAR objects repeat better than the aerial corners: 4-object tuples keep 65-100 true tuples per query at 0.8-1.2 m
  with 20-24 bits, against 121-155 for the triples at 12-15 bits. Dropping the z numbers costs 5 bits and adds few
  true tuples above 0.8 m. Level 2 keeps 2-8 true tuples per query: no gain here either.
- The vote test was not run for LiDAR (no chance-bin model of the LiDAR pieces); the clumping of overlapping 4-tuples
  found on the aerial data (section 5) applies to the 4-object tuples as well and is not measured here.

### 6.2 Neighbours per anchor and the query cap at equal chance

`scripts/aerial/dm_takes.sh`, `dm_takes2.sh` (tags `tk_q<query take>m<map take>[c0]`, c0 = no query cap);
`dm_equal.py` interpolates the median true tuples (ORACLE, 204 queries) and the true-bin votes along the metric
tolerance (10 deg) to the chance candidates of the reference (take 8 / 8, cap 1,024, 2.5 m, 10 deg: 33,900 per km2
and query = 83 M at 2,460 km2; chance 51 queries x 3 blocks). `diag/dm_equal_all.csv`, `dm_equal_at_ref.csv`.

| Construction (3 pts + 3 dirs) | Query tuples (median) | Map tuples per km2 | Metric tolerance at the reference chance | True tuples (median) | True-bin votes (median) |
|---|---|---|---|---|---|
| take 8 / 8, cap 1,024 (reference) | 1,024 | 81k | 2.50 m | 26.0 | 22.5 |
| take 8 / 8, no cap | 1,116 | 81k | 2.27 m | 26.4 | 21.8 |
| take 8 / map 12, cap 1,024 | 1,024 | 195k | 2.12 m | 24.5 | 22.4 |
| take 8 / map 12, no cap | 1,116 | 195k | 1.96 m | 25.2 | 21.3 |
| take 8 / map 16, cap 1,024 | 1,024 | 340k | 1.97 m | 23.4 | 20.6 |
| **take 12 / 12, no cap** | 2,641 | 195k | 1.67 m | **38.9** | **32.9** |
| take 12 / 12, no cap, 7.5 deg | 2,641 | 195k | 2.12 m | 42.2 | 41.1 |

At fixed tolerance (2.5 m, 10 deg) the map rebuilds 68.5 of 106 found triples with take 8 / 8, 90 with map take 12, 96
with map take 16, and 216 of 296.5 with take 12 on both sides. A larger map take alone raises the chance as much as
the true tuples; the same larger take on both sides gives more true triples per chance candidate.

**Vote test of take 12 / 12 without cap** (same 4 sample blocks as the take-8 study; take 12 with 51 queries, take 8
with 102; `dm_compare.py --runs tl_k3:tl_k3 tk_q12m12c0:v_q12c0`; ORACLE true side). Predicted verified at 512 /
2,048 bins per piece, candidates per query at 2,460 km2, 512th chance bin:

| Construction, tolerance | Candidates | 512th chance bin | True-bin votes found / lost | Verified 512 / 2,048 |
|---|---|---|---|---|
| take 8 / 8, cap 1,024, 2.0 m, 10 deg | 53 M | 7 | 19 / 5 | 167 / 181 |
| take 8 / 8, cap 1,024, 2.5 m, 10 deg | 97 M | 9 | 27 / 8 | **175** / 182 |
| take 12 / 12, no cap, 1.5 m, 10 deg | 80 M | 11 | 33.5 / 8.5 | 171 / 182 |
| take 12 / 12, no cap, 2.0 m, 10 deg | 181 M | 18 | 54 / 16.5 | 174 / 184 |
| take 12 / 12, no cap, 2.5 m, 10 deg | 336 M | 27 | 80.5 / 24.5 | 174 / 186 |

The extra true triples of take 12 come with the clumping of section 5: each corner lies in 66 query triples instead of
28, and the 512th chance bin of a piece rises with the true-bin votes. No gain at 512 bins; +2 to +4 at 2,048 bins at
2-4 times the candidates.

### 7.2 Strips of 7 images

`dm_study.py --strip 3 --cap 4096` (tag `s3_own`; the strip in the frame of its middle image from the image motion,
`queries.strip_points`; the found / lost split is that of the single images). True 204 queries (ORACLE columns),
chance 51 queries x 4 blocks. Measured on the engine for comparison (triples with the stop list, 625 km2, cap 4,096):
175 verified at 2.0 m, 174 at 3.0 m (`pieces_runs/h12500_p5_dircd12kq4k[_h30]_b512/s3`).

| Variant | Tolerance | Bits | Candidates per query at 2,460 km2 | True tuples found / lost (median) | True-bin votes found / lost | 512th chance bin | Predicted verified |
|---|---|---|---|---|---|---|---|
| 2 pts + 2 dirs | 2.0 m, 10 deg | 6.0 | 242 M | 24 / 14 | 10 / 7 | 5 | 170 |
| 2 pts + 2 dirs | 2.5 m, 10 deg | 5.8 | 293 M | 27 / 16 | 12 / 8 | 6 | 174 |
| 3 pts + 3 dirs | 2.0 m, 10 deg | 11.2 | 165 M | 33 / 13.5 | 28 / 11 | 11 | 167 |
| 3 pts + 3 dirs | 2.5 m, 10 deg | 10.3 | 302 M | 47.5 / 20.5 | 44 / 18 | 15 | 170 |
| 3 pts + 3 dirs | 3.0 m, 15 deg | 8.4 | 1,153 M | 83 / 40 | 67.5 / 27.5 | 28 | 166 |
| 4 pts + 4 dirs (cap 4,096) | 2.5 m, 10 deg | 15.6 | 35 M | 19.5 / 9.5 | 23 / 8.5 | 9 | 148 |
| 4 pts (cap 4,096) | 2.5 m, 10 deg | 10.7 | 1,005 M | 34 / 15.5 | 32.5 / 16 | 20 | 123 |

For strips the pairs are at least as good as the triples in the model (174 vs 170), as the engine found for single
images (section 8). The model is about 5-8 low for the triples on strips as on single images (170 vs 174-175).

### 7.3 Flight height unknown (scale-free rows)

`dm_study.py --sim` (tag `sf_q10`; `sf_q16` = the query coordinates also multiplied by 1.6, a wrong height): keys
without scale (the further points divided by |AB|, tolerance r / |AB| of the map tuple), similarity fit, scale gate
0.45-2.2 (prior 0.5-2) and scale bins of 10% in the vote (two grids, half a bin shifted, suppression in 4 numbers).
True: 204 queries; chance: 26 queries x 2 blocks (b00, b12) only. Same two blocks for the known-scale triple: 181 /
189 verified (2.5 m, 10 deg, 69 M candidates).

| Variant, height unknown | Tolerance (metric equivalent) | Bits | Candidates per query at 2,460 km2 | True-bin votes found / lost | 512th chance bin | Predicted verified 512 / 2,048 |
|---|---|---|---|---|---|---|
| 3 pts without scale (2 numbers) | 2.5 m, - | 3.4 | 18,700 M | 25.5 / 10.5 | 20 | 111 / 125 |
| **3 pts without scale + 3 dirs (5)** | 2.5 m, 10 deg | 8.6 | 520 M | 18 / 6 | 8 | **168 / 180** |
| 3 pts without scale + 3 dirs | 2.0 m, 10 deg | 9.1 | 350 M | 14.5 / 5 | 7 | 159 / 173 |
| 4 pts without scale (4) | 2.5 m | 7.8 | 2,100 M | 8 / 4 | 16 | 32 / 45 |
| 4 pts without scale + 4 dirs (8) | 2.5 m, 10 deg | 13.5 | 39 M | 5 / 2 | 5 | 72 / 103 |

- With the height unknown the triple without scale plus its three directions keeps 168 of the 181 (same blocks) at
  7.5 times the candidates; the scale bins spread the true votes (18 instead of 27 for the found queries). The true
  side hardly depends on the wrong height: with the query scaled by 1.6 the true-bin votes are 17 / 6 (`sf_q16`).
- 4 points without scale lose (32-72).

## 8. Check against the engine's pairs (agent "tuples", form k2-rel01-key)

The engine found pairs + 2 directions as good as triples + 3 directions (true bin verified at 625 km2, 204 tune
queries: pairs 178, triples 182; true place in the best 300: pairs 178, triples 167), while the model predicted 163
against 173-175. `scripts/aerial/dm_pairs_check.py` compares the model with the engine's vote records
(`results/tk-votes-tk_h12500_p5_k2-rel01-key.csv`, `tk-votes-pc-tune-B12.5km-P5-dircd12k-h25.csv`):

- The construction is the same (each corner with its 8 nearest, span >= 10 m, 241 pairs per image; |dL| <= 2.5 m and
  both directions relative to AB within 10 deg; the engine stores both orders on the map, the model tries both on the
  query).
- The chance side agrees: 512th chance bin of the true piece, median 5 in the model and in the engine; the engine's
  measured true-bin votes judged with the model's thresholds give 179 verified (measured 178).
- The true side disagrees per query: the medians agree (9 and 9), but the per-query votes scatter by -3 to +5
  (r = 0.84; own triples against the engine's triples r = 0.97, with 0.77 of the votes because of the stop list).
  With the pair votes only 4 above the threshold, the scatter decides: the model gives 163-164 (also with the pair
  fitted on A, B, B as in `ktuples.py`). Probable reason, not measured: the engine's stop list acts on the pair key
  (lengths and directions), so it removes the crowded common pairs, which are chance more often than truth; the
  model's own pairs have no stop list.
- Corrected pair row of part A: 178 verified (measured), equal to the triples (182 measured) within the noise. The
  count after verification (best 300) is outside the model.

**Take 16 / 16 without cap** (4,750 query triples per image; 2 sample blocks b00 + b06 with 51 queries, compared on
the same blocks; `dm_compare.py --runs tl_k3:tl_k3 tk_q12m12c0:v_q12c0 tk_q16m16c0:v_q16c0`): verified at 512 / 2,048
bins 168 / 179 (1.5 m, 187 M candidates), 173 / 183 (2.0 m, 427 M), 168 / 181 (2.5 m, 801 M); on the same two blocks
take 8 / 8 gives 171 / 178 (2.5 m, 124 M) and take 12 / 12 165-171. No gain at 2-6 times the candidates.

## 9. Plots

`scripts/aerial/dm_plots.py --table dm_table_a_own_a_own "dm_table_a_k4nocap_v_k4c0: no cap" dm_table_b_levels_b_levels`
(2.5 m, 10 deg; one point per variant): `data/work/demos/aerial/fig/night2/dims_kept.png` (share of the true tuples
kept, ORACLE), `dims_candidates.png` (candidates per query at 2,460 km2), `dims_verified.png` (predicted tune queries
with the true bin verified). x = bits of the key.

## 10. Not done

- The unknown-height rows have a small chance sample (26 queries x 2 blocks) and no chance run with the wrong height.
- The vote model has no count stage (best 300 after the verification count) and no stop list on the own tuples.
- No LiDAR vote model (true tuples and bits only).
- Level 3 and 4 are upper bounds from level-2 counts, not built.

## 11. Commands

From the worktree root, `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`;
`L="scripts/tools/mem_run.sh 4 /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python"`:

    # validation on the engine's triples (section 2)
    $L scripts/aerial/dm_study.py --pass true --source engine --fams k3 --tag val_engine
    $L scripts/aerial/dm_study.py --pass chance --source engine --fams k3 --tag val_engine --gpu-gb 1 --blocks 0 6 12 18 24 2 10 14
    env -u PYTHONPATH uv run python scripts/aerial/dm_vote.py --true val_engine --chance val_engine --validate
    # part A (section 3)
    $L scripts/aerial/dm_study.py --pass true --source own --fams k3 k2 k4 k5 k4drop k4s k3s --tag a_own
    $L scripts/aerial/dm_study.py --pass chance --source own --fams k3 k4 k5 k2 --qstep 2 --tag a_own --gpu-gb 1 --blocks 0 6 12 18
    $L scripts/aerial/dm_study.py --pass true --fams k4 --tag a_k4nocap --cap 0 --wide
    $L scripts/aerial/dm_study.py --pass chance --fams k4 --cap 0 --wide --qstep 2 --tag v_k4c0 --blocks 0 6 12 18
    env -u PYTHONPATH uv run python scripts/aerial/dm_vote.py --true a_own --chance a_own
    # part B (section 4)
    $L scripts/aerial/dm_study.py --pass true --fams l2s5 l2s6 l2d5 l2d6 l2s3 --tag b_levels --wide
    $L scripts/aerial/dm_study.py --pass chance --fams l2d5 l2d6 --wide --qstep 2 --tag b_levels --blocks 0 6 12 18
    # vote rules (section 5), tolerance and neighbours (section 6)
    bash scripts/aerial/dm_rules.sh k3; bash scripts/aerial/dm_rules.sh k4
    env -u PYTHONPATH uv run python scripts/aerial/dm_rules_table.py --tags rl_k3 rl_k4c0 rl_q12c0
    bash scripts/aerial/dm_tol.sh
    bash scripts/aerial/dm_takes.sh true; bash scripts/aerial/dm_takes2.sh true; bash scripts/aerial/dm_takes2.sh chance
    env -u PYTHONPATH uv run python scripts/aerial/dm_equal.py
    env -u PYTHONPATH uv run python scripts/aerial/dm_compare.py --runs tl_k3:tl_k3 tk_q12m12c0:v_q12c0 tk_q16m16c0:v_q16c0
    # part C (section 7), engine check (section 8)
    $L scripts/aerial/dm_lidar.py --windows 10 --qstep 16
    bash scripts/aerial/dm_partc.sh true; bash scripts/aerial/dm_partc.sh chance
    env -u PYTHONPATH uv run python scripts/aerial/dm_pairs_check.py --true tk_q8m8 --chance a_own --variant k2_d2 --engine tk-votes-tk_h12500_p5_k2-rel01-key
