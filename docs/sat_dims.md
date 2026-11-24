# Hash dimensionality and hash levels (agent "dims", night 2026-11-24 to 2026-11-25)

Brief: `data/work/demos/_status/brief_dims.md`; rules: `agent_rules_v5.md`. Progress: `data/work/demos/_status/dims.md`.
Branch `dims` (worktree `agent-a5e2db8331bb91c80`, from `satellite-recog` at `255b4c9`). No file under `src/` is
changed: this is a statistics study, not a method. All numbers are on the tune part (204 single images); no report
run. "Oracle" = the number uses the truth (diagnosis only).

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
| k2_d2: 2 points + 2 directions | 3 | 5.8 | 15k | 241 | 14 / 21 / 34 | 8 | 10 / 5 | 6.4 / 40 / 156 | 5 | 163 |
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
