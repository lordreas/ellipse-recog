# Pairs, 4-point and 5-point tuples in the piece engine; unknown flight height (night 2026-11-24 to 2026-11-25)

Agent "tuples" (brief `data/work/demos/_status/brief_tuples.md`, rules `agent_rules_v5.md`). Tune part only (204
single images); no report-part run. Run ids `tk-...`; per-query files in `data/work/demos/aerial/results/`, piece
outputs in `data/work/demos/aerial/pieces_runs/tk_*`, logs in `data/work/demos/aerial/tk_logs/`. ORACLE = a number
that uses the ground truth (evaluation and diagnosis only). All times were measured while other agents used the GPU
("under load").

## 0. Summary (tune part only; all counts recomputed from the per-query files)

- **New front, engine unchanged.** `aerial/ktuples.py` gives the piece engine tuples of 2 to 5 points (pairs with two
  edge directions in the key; triples with 0 to 3 direction numbers; 4 and 5 points; scale-free triples and 4-point
  tuples) and hands each candidate on as the triple candidate of its first three points, so the vote, verification,
  dense count, decision and lists are the reference code. Check: the triple through the new front reproduces the
  reference (found 107 against 106, lists 173 / 174 and 174 / 175 at 100 km2; candidates within 0.002%). No file under
  `core`, `gpu`, `cpu` changed.
- **Dimensionality ablation at 100 km2** (true place in the best 100, tail order; voting candidates per query): pairs +
  2 directions (3 numbers) 170, 8.4 M; triples + 1 / 2 direction differences (4 / 5) 153 / 155, 18 / 9.3 M; triples +
  3 directions (6, the reference) 174, 1.9 M; 4 points (5) 79; 4 points + 4 directions (9) 124 with the query cap, 150
  without it, 0.23 M; 5 points (7) 96. At equal voting candidates the triples cover the most queries; 4 and 5 points lose
  the queries with few corners found again (section 5).
- **The low end gains with the map size.** Pairs: 170 / 179 / 173 against the triples' 174 / 174 / 158 at 100 / 625 /
  2,460 km2 (best 100, tail order); pairs and triples are complementary.
- **Comparison table (lead's request; section 8).** At 2,460 km2 (204 queries) with the frozen image check: the rank
  merge of the pair list and the t12q4k triple list (the agent "key") finds 182 / 188 at N = 100 / 300 against 156 /
  164 for last night's list, 0 wrong place, 0 control acceptances; pairs alone 170 / 173, t12q4k alone 171 / 178. At
  625 km2 the merged lists find 189 / 190.
- **Strips of 7 at 2,460 km2** (section 8b; 204 queries, image check at N = 100 / 300): triples of last night's setting
  149 / 158, pairs 166 / 172, triples with 12 query neighbours 178 / 184, the rank merge of pairs and 12-neighbour
  triples 186 / 191 (last night's tune strips: 135 / 138), 0 wrong place, 0 control acceptances.
- **Unknown flight height** (factor 0.5-2 unknown): the scale-free triple finds 85 / 66 (today's rule) and covers 143 /
  146 at 100 / 625 km2 against 107 / 73 and 174 / 174 with the known scale; at 2,460 km2 (every 4th query, 51) 11 found and 36 / 37 in the best 100 / 300 against 12 and 38 / 42 for the known-scale reference on the same queries. The fitted scale is 0.976 of the
  rangefinder scale (median): the rangefinder scale is about 1-3% too large; a constant 0.97 lifts the lists at 625
  km2 (179 / 184 against 174 / 176) but today's rule answers fewer (68 against 73) because the best scale varies along
  the flight (section 6).

## 1. Method

**One front, the engine stages unchanged.** `src/ellipse_recog/aerial/ktuples.py` replaces only the query tuples,
their descriptors and the lookup of `aerial/pieces.run_piece`; the vote, the choose of 512 bins per piece, the
verification (members, pooled fit, regroup, final fit), the count with the direction test on the dense count set
(12,000 corners per km2), the decision terms and the hypothesis lists are the code of the reference runs
`pc-tune-B{5km-single,12.5km-P5,24.8km-P5o200}-dircd12k-h25-g512-s0` (config `configs/aerial/ft/c64_h25_f10n10.toml`:
lookup tolerance 2.5 m, direction test 10 deg, period 90 deg). Nothing under `core`, `gpu` or `cpu` changed.

**Tuple forms** (`ktuples.parse_form`; k points in 2D, each corner with its edge direction modulo 90 deg):

| Form | Numbers | Lookup | Test after the lookup |
|---|---|---|---|
| `k2-rel01-key` (pair) | 1 + 2 | length and both directions relative to AB (scaled: 10 deg = 2.5 m), ball 2.5 x sqrt(3) | length 2.5 m, each direction 10 deg |
| `k3` | 3 | the triple of today | none |
| `k3-diff1`, `k3-diff12` | 3 + 1, 3 + 2 | the triple of today | direction of B (and C) minus the direction of A, 10 deg |
| `k3-fit` | 3 + 3 | the triple of today | today's test (`s2_dir`: three directions under the heading of the fit) = the reference |
| `k4`, `k4-drop4` | 5, 4 | the 4-point descriptor (across of D left out) | none |
| `k4-fit` | 5 + 3 | the 4-point descriptor | `s2_dir` on A, B, C |
| `k4-rel0123` | 5 + 4 | the 4-point descriptor | the four directions relative to AB, 10 deg |
| `k5` | 7 | the first 6 numbers | all 7 numbers within 2.5 m |
| `k3f-rel012`, `k4f-rel0123` | 2 + 3, 4 + 4 | the shape numbers (coordinates / AB), tolerance r (unitless) | directions relative to AB, scale of the candidate in the prior range |

Descriptor: A, B = the pair with the largest distance, A the end with the smaller sum of distances to the other points,
the others in the order of their coordinate along AB; numbers [|AB|, along_C, across_C, along_D, ...] in metres
(2k - 3; for k = 3 the numbers of `core/triples`). Map: the canonical ordering (each anchor with every k - 1 of its 8
nearest within 80 m, span 10 to 150 m, the rule of the triples); the stop list (`cap_random`, 20%) on the lookup key.
Query: the 1,024 tuples of largest span, every ordering that a noise of 0.6 m can make canonical (pair within slack of
the largest, A rule within k x slack, along order within slack). **Pairs**: the map holds both orderings of every pair,
the query one, so no ordering rule is needed; the 90 deg period of the directions enters only the descriptor (the probe
is repeated across the wrap at 0 / 90 deg), the pose comes from the two points.

**Into the engine stages.** A candidate (query ordering, map tuple) is handed on as the triple candidate of its first
three points (pairs: A, B, B): key `slot << 32 | layout row`, slot = 6 x ordering. The fit, votes, members, regroup and
count of the triples run unchanged; the further points act through the lookup and the test. Distinct pairs: one
candidate per (query tuple, map tuple, bin of grid 0). The in-place lookup is compiled for 4 to 6 numbers: shorter keys
get zero columns (same distances), the 7 numbers of `k5` are looked up on 6 and tested on 7 (a coarser lookup with an
exact test gives the same voting candidates as the key).

**Enumerated and voting candidates.** "Enumerated" = the pairs that the lookup writes; "voting" = those that pass the
test (they are fitted and voted). For every form except the pair the directions are tested after the lookup (as the
reference); the agent "key" moves them into the key, which lowers the enumerated, not the voting candidates.

## 2. Checks

| Check | Result |
|---|---|
| `k3-fit` through the new front against `pc-tune-B5km-single-dircd12k-h25` (100 km2, 10 queries) | same votes of the true bin, count at the truth and ORACLE count in 10 of 10; enumerated and voting candidates within 0.002% (the map has 28 more triples: ties of the 8th neighbour) |
| full test suite (`scripts/aerial/tk_tests.sh`) | 431 passed, 6 skipped (external models, native builds, Boreas data: not in the worktree), 0 failed |
| `k3-fit` through the new front, all 204 queries at 100 km2 | found 107 (reference 106), true in best 100 / 300: 173 / 174 count, 174 / 175 tail (the same as the reference) |
| unit tests `tests/test_ktuples.py` | the canonical order is one of the query orderings (k = 3, 4, 5); triples equal `core/triples.canonical_2d`; numbers do not depend on the pose; pairs hold both orderings; the wrap probes; the similarity fit |

## 3. All forms at 100 km2 (tune, single map, 512 bins per piece; numbers = geometric + direction numbers)

Recomputed from the per-query files by `scripts/aerial/tk_table.py` (results/tk-table-100km2.csv). Found = today's
rule at 8 bins; count / tail = true place among the first 100 / 300 hypotheses of the merged list in count or tail
order; true_verified = a true group among the verified groups. Engine ms per query median, under load (the GPU ran 4
to 5 other jobs). k3f / k4f: scale unknown (section 6). 'nan' control: no control run.

| map_km2 | form | numbers | enumerated | voting | ms | gpu_mb | found | near | wrong | control_answers | count_100 | count_300 | tail_100 | tail_300 | true_verified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | k2-rel01-key | 3 | 21.19 M | 8.36 M | 518 | 1705 | 89 | 0 | 0 | 0 | 170 | 170 | 170 | 170 | 170 |
| 100 | k3-diff1 | 4 | 68.20 M | 18.09 M | 660 | 2782 | 110 | 0 | 0 | 0 | 153 | 153 | 153 | 153 | 153 |
| 100 | k3-diff12 | 5 | 68.20 M | 9.26 M | 636 | 1810 | 106 | 0 | 0 | 0 | 155 | 155 | 155 | 155 | 155 |
| 100 | k3-fit | 6 | 68.20 M | 1.90 M | 684 | 2685 | 107 | 0 | 0 | 0 | 173 | 174 | 174 | 175 | 175 |
| 100 | k3-fit-q99999 | 6 | 84.68 M | 2.58 M | 631 | 2443 | 104 | 0 | 0 | nan | 174 | 174 | 174 | 175 | 175 |
| 100 | k4 | 5 | 1.94 M | 1.94 M | 382 | 1053 | 32 | 0 | 0 | 0 | 79 | 79 | 79 | 79 | 79 |
| 100 | k4-rel0123 | 9 | 1.94 M | 21680 | 597 | 1051 | 38 | 0 | 0 | 0 | 123 | 124 | 124 | 124 | 124 |
| 100 | k4-rel0123-q99999 | 9 | 11.78 M | 0.23 M | 341 | 1027 | 92 | 0 | 0 | 0 | 150 | 150 | 150 | 150 | 150 |
| 100 | k5-q99999 | 7 | 6.28 M | 0.64 M | 863 | 1594 | 52 | 0 | 0 | nan | 96 | 96 | 96 | 96 | 96 |
| 100 | k3f-rel012-r0.06 | 5 | 139.60 M | 2.42 M | 1873 | 4766 | 85 | 0 | 0 | 0 | 142 | 143 | 143 | 143 | 144 |
| 100 | k4f-rel0123-r0.06 | 8 | 4.21 M | 35134 | 791 | 1010 | 33 | 0 | 0 | 0 | 81 | 81 | 81 | 81 | 81 |

Not run: `k3` (3 numbers, the triple without direction): 68 M voting candidates per query at 100 km2 need more than
the 4.5 GB GPU cap of a job tonight (last night's run without direction, `aerial-tune-B5km-tri-cap64m`: 56 found at
2 m without the dense count).

## 4. ORACLE funnel of the true tuples (100 km2 map, 51 tune queries: every fourth)

`scripts/aerial/tk_funnel.py` (results `tk-funnel-100km2.csv`, `tk-funnel-nocap.csv`). Per query and form: query tuples,
of these the tuples whose corners all have a map corner within 3 m at the true pose, of these the tuples whose set the
map also builds (map rule on the corners within 400 m of the truth, no stop list), of these the tuples with a query
ordering within the lookup tolerance of the map tuple, of these the tuples that pass the direction test of the form.
Median (quartiles). `q99999` = no query cap (all tuples formed; the reference keeps the 1,024 of largest span).

| Form | Tolerance (m) | Query tuples | All corners found | Map builds the set | Descriptor within | + direction test |
|---|---|---|---|---|---|---|
| `k2-rel01-key` | 2.5 | 246 (213-269) | 46 (35.5-82) | 33 (22.5-54.5) | 29 (20-49.5) | 17 (11-29) |
| `k2-rel01-key` | 3.5 | 246 (213-269) | 46 (35.5-82) | 33 (22.5-54.5) | 33 (22-53.5) | 20 (12.5-32.5) |
| `k3-fit` | 2.5 | 1024 (989-1024) | 107 (66-189.5) | 67 (37-113) | 36 (18-72.5) | 27 (14.5-48) |
| `k3-fit` | 3.5 | 1024 (989-1024) | 107 (66-189.5) | 67 (37-113) | 54 (26-97) | 42 (19.5-69.5) |
| `k4` | 2.5 | 1024 (1024-1024) | 44 (26-90.5) | 12 (4.5-33.5) | 4 (0-9.5) | 4 (0-9.5) |
| `k4` | 3.5 | 1024 (1024-1024) | 44 (26-90.5) | 12 (4.5-33.5) | 9 (1-20) | 9 (1-20) |
| `k4-rel0123` | 2.5 | 1024 (1024-1024) | 44 (26-90.5) | 12 (4.5-33.5) | 4 (0-9.5) | 2 (0-6) |
| `k4-rel0123` | 3.5 | 1024 (1024-1024) | 44 (26-90.5) | 12 (4.5-33.5) | 9 (1-20) | 4 (0-8) |
| `k5` | 2.5 | 1024 (1024-1024) | 18 (5-54.5) | 3 (0-8.5) | 0 (0-2) | 0 (0-2) |
| `k5` | 3.5 | 1024 (1024-1024) | 18 (5-54.5) | 3 (0-8.5) | 1 (0-4) | 1 (0-4) |
| `k4-rel0123-q99999` | 2.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 110 (26-175) | 29 (5.5-67) | 21 (3-36) |
| `k4-rel0123-q99999` | 3.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 110 (26-175) | 55 (14.5-113) | 33 (9.5-63) |
| `k4-rel0123-q99999-t15` | 2.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 110 (26-175) | 29 (5.5-67) | 26 (5.5-52) |
| `k4-rel0123-q99999-t15` | 3.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 110 (26-175) | 55 (14.5-113) | 43 (11-84) |
| `k3-fit-q99999` | 2.5 | 1113 (989-1238.5) | 125 (74.5-232) | 95 (41.5-157.5) | 48 (21-98) | 35 (16.5-67) |
| `k3-fit-q99999` | 3.5 | 1113 (989-1238.5) | 125 (74.5-232) | 95 (41.5-157.5) | 65 (31.5-125.5) | 50 (23-87.5) |
| `k4-rel0123-q99999-mt12` | 2.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 130 (42.5-223) | 46 (5.5-85) | 26 (3.5-42.5) |
| `k4-rel0123-q99999-mt12` | 3.5 | 2421 (2134-2669.5) | 160 (66.5-297.5) | 130 (42.5-223) | 75 (20-156.5) | 39 (11.5-75.5) |

Reading:
- **The query cap is the largest loss for 4 points** (lead's message, from the "dims" statistics; confirmed here): with
  the cap of 1,024 largest-span tuples 44 tuples have all corners found and 12 are built by the map; without the cap
  160 and 110. The large-span tuples that the cap keeps are the ones the map builds least often.
- The cap also costs the triples: 27 against 35 true triples (with directions, 2.5 m), although only about 8% of the
  formed triples are cut (median 1,113 formed).
- 5 points: 0 true tuples with the cap (1 at 3.5 m).
- Pairs: the direction test relative to AB loses 40% (29 -> 17): the direction of a short AB is uncertain.

## 5. Equal candidates: the 4-point form with 4 directions (lead's request, 100 km2, tune, single map)

The lead's question in its fair form: which tuple order gives the most covered queries at a fixed number of chance
(voting) candidates? The 4-point form with 4 directions has 100 times fewer voting candidates than the triples at the
same construction, so its budget went into recall, step by step (`scripts/aerial/tk_chain_a.sh`, `tk_path.sh`). Count /
tail order = true place among the first 100 hypotheses of the merged list ordered by count or by the binomial tail;
ORACLE true tuples from section 4 (median of 51 queries).

| Form | Query cap | Tolerance | Voting candidates per query | True in best 100 / 300 (count; tail) | Found (8 bins) | ORACLE true tuples |
|---|---|---|---|---|---|---|
| triples + 3 directions (`k3-fit`, = reference) | 1,024 | 2.5 m, 10 deg | 1.90 M | 173 / 174; 174 / 175 | 107 | 27 |
| triples, no cap (`k3-fit-q99999`) | none | 2.5 m, 10 deg | 2.58 M | 174 / 174; 174 / 175 | 104 | 35 |
| pairs + 2 directions (`k2-rel01-key`) | (all pairs) | 2.5 m, 10 deg | 8.36 M | 170 / 170; 170 / 170 | 89 | 17 |
| 4 points (`k4`) | 1,024 | 2.5 m | 1.94 M | 79 / 79; 79 / 79 | 32 | 4 |
| 4 points + 4 dir (`k4-rel0123`) | 1,024 | 2.5 m, 10 deg | 0.022 M | 123 / 124; 124 / 124 | 38 | 2 |
| same | 1,024 | 3.5 m, 10 deg | 0.10 M | 131 / 131; 131 / 131 | 49 | 4 |
| same | none | 2.5 m, 10 deg | 0.23 M | 150 / 150; 150 / 150 | 92 | 21 |
| same | none | 3.5 m, 10 deg | 1.12 M | 146 / 146; 146 / 146 | 91 | 33 |
| same | none | 3.5 m, 15 deg | 3.19 M | 149 / 149; 149 / 149 | 91 | 43 |

0 wrong place in every row; 0 control answers where the control map was run.

Reading:
- **At equal voting candidates the triples cover more queries.** The 4-point form with 4 directions saturates at
  146-150 of 204 from 0.23 M to 3.2 M voting candidates; the triples reach 174 with 1.9 M. More tolerance (3.5 m, 15
  deg) raises its true tuples (21 -> 43, ORACLE) and its chance votes alike, and covers no more queries.
- The 4-point form has more true votes per chance candidate (true bin 11 votes against 5 for the 512th chosen bin, see
  the vote record) but loses the weak queries: in the 27 queries that it loses and the triples keep, its true bin has
  4 votes (triples 10) and 1,871 bins have more (triples 44). A 4-point tuple needs four corners found again; the weak
  queries have few (section 4: lower quartile 3 true 4-point tuples).
- The query cap costs the 4-point form most (124 -> 150) and the triples nothing measurable at 100 km2 (the coverage
  saturates at 174-175).
- The vote record (`results/tk-votes-<tag>.csv`, `scripts/aerial/tk_votes.py`; ORACLE; quartiles of the true bin's votes
  and of the 512th chosen bin of the piece that holds the truth): 4 points no cap 2.5 m 5 / 11 / 24 against 4 / 5 / 6;
  3.5 m 11 / 23 / 44 against 10 / 12 / 14; triples 10.75 / 17 / 26 against 6 / 7 / 8; pairs 7 / 9 / 14 against 6 / 6 / 6;
  the triple reference at 625 and 2,460 km2 (pieces of 25 km2) 11 / 17 / 26 against 6 / 6 / 7.

## 6. Unknown flight height (scale-free forms)

**Protocol.** The query corners (and the dense count set of the query) are divided by a factor f, log-uniform in
[0.5, 2], fixed per frame (seed = frame number), after the rangefinder scaling of the reference; the truth scale is f.
The method knows only the prior range [0.5, 2] (flight height 40 to 160 m for 80 m nominal). The detected corners stay
the same points: a real higher flight would also change the corners themselves (not simulated).

**Method** (`ktuples.run_piece_scale`, option of the front; the stages are the engine's). Lookup on the shape numbers
(coordinates divided by |AB|, tolerance 0.06), direction test (relative to AB, 10 deg), and the scale of the candidate
(|AB| map / |AB| query) inside the prior range (widened by half a slice). The vote has a scale axis: slices of 10% in
log scale with a stride of 5% (each candidate in the two nearest slices, as the two vote grids in position); in slice j
the query is scaled by the slice centre and the candidates of the slice are fitted, voted and verified by the unchanged
stages (fits: twice the voting candidates). The 512 bins with the most votes over all slices are chosen (the lattice
rule inside a slice). Each verified group gets a 2D similarity fitted on its matches (scale, heading, translation)
and is counted there (direction test, dense count set): the count uses the fitted scale.

**Results at 100 km2** (tune, single map, 512 bins; control = the map without the flight area; scale error = fitted /
true scale of the top group when it is the true place):

| Form | Scale | Numbers | Voting candidates (fits) | Found (8 bins) | True in best 100 / 300 (count; tail) | Control answers | Fitted / true scale, median (quartiles) | Engine ms per query (median, under load) |
|---|---|---|---|---|---|---|---|---|
| `k3-fit` | known | 3 + 3 | 1.90 M | 107 | 173 / 174; 174 / 175 | 0 | - | 684 |
| `k3f-rel012-r0.06` | unknown, 0.5 to 2 | 2 + 3 | 2.42 M (4.84 M) | 85 | 142 / 143; 143 / 143 | 0 | 0.976 (0.955 - 0.996) | 1,873 |
| `k4-rel0123` (cap 1,024) | known | 5 + 4 | 0.022 M | 38 | 123 / 124; 124 / 124 | 0 | - | 597 |
| `k4f-rel0123-r0.06` (cap 1,024) | unknown, 0.5 to 2 | 4 + 4 | 0.035 M (0.070 M) | 33 | 81 / 81; 81 / 81 | 0 | 0.976 (0.957 - 1.005) | 791 |

**The scale offset.** Both scale-free forms fit 0.976 times the scale that the rangefinder gives (the scale of every
known-scale run). ORACLE check (`scripts/aerial/tk_scalecheck.py`, 204 tune queries, count with directions on the dense
count set at the true pose): the median count over the queries is largest at 0.97 times the rangefinder scale (55
against 51 at 1.00); the best factor per query has a median of 0.99 (quartiles 0.96 - 1.01). So the rangefinder
scale is about 1 to 3% too large on average; a scale refit per group could help the known-scale method too (not
tested).

**Calibration of the query scale (lead's request; tune, 625 km2, the reference triple setting through the k-tuple
front).** (a) Query and count-set coordinates x 0.97 after the rangefinder scaling (`tk-tune-B12.5km-P5-k3-fit-qs0.97`):
true place among the first 1 / 100 / 300 (tail) 129 / 179 / 184 against 108 / 174 / 176 for the reference; count order
99 / 166 / 179 against 106 / 162 / 167; true group verified 185 against 179; found by today's rule 68 against 73; 0
wrong place, 0 control answers. The 0.97 was measured on the tune part and is evaluated on it.

Why today's rule answers 5 fewer (per-query records, `results/tk-scalecheck.csv` and the two g8 CSVs): 14 queries are
lost and 9 gained. In all 14 lost queries the true group is still the first group, but it fails the ratio rule (count at
least 1.5 x the best count of another place): their own best scale is above the rangefinder scale (per-frame best
factor median 1.018), so x 0.97 moves them about 5% away and their true count falls (frame 5316: 79 -> 62, the other
place 34 -> 45). The 9 gained queries have a best factor of 0.96 (median). Of the queries whose true group is first, the
ratio rule passes 73 of 121 (reference) and 68 of 123 (x 0.97), the bound 117 and 110. The best factor varies along the
flight: median 0.950 for frames 2000-4000 (height above ground 87.5 m), 0.97-0.99 for most segments, 1.011 for frames
10000-12000 (70.6 m); per frame it does not correlate with the height (Spearman -0.09). So a constant factor helps
some segments and hurts others; a per-query scale (the narrow scale-free search) is the consistent form.

## 7. At 625 and 2,460 km2 (tune, single images, 512 bins per piece)

625 km2: 25 pieces of 5 km, all 204 tune queries. 2,460 km2: 100 pieces with 200 m overlap; under tonight's GPU load a
piece-query took 0.5 to 1 s (the reference runs of last night 0.05 to 0.08 s), so the runs at 2,460 km2 took every
second tune query (102); the pairs were then run on the other 102 as well and joined (`scripts/aerial/tk_merge_halves.py`;
run `tk-tune-B24.8km-P5o200-k2-rel01-key-all`). Rows on 102 queries are compared with the reference on the same 102
queries (`tk_table.py --subset-of`). Found = today's rule at 8 bins; true in best 100 / 300 = ORACLE, tail order
(count order in brackets).

All 204 tune queries unless marked (102 = every second query):

| Map | Form (run) | Numbers | Voting candidates per query | Found (8 bins) | True in best 100 / 300, tail order (count order) | Control answers | Engine time per query (own load) |
|---|---|---|---|---|---|---|---|
| 625 km2 | triples, reference (`pc-tune-B12.5km-P5-dircd12k-h25`) | 3 + 3 | 12.6 M | 73 | 174 / 176 (162 / 167) | 0 | 2.3 s |
| 625 km2 | triples t12q4k of the agent "key" (`ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k`) | 3 + 3 | 26.1 M | 81 | 186 / 187 (170 / 183) | 0 | 12.7 s |
| 625 km2 | pairs (`tk-tune-B12.5km-P5-k2-rel01-key`) | 1 + 2 | 51.8 M | 59 | 179 / 179 (175 / 178) | 0 | 8.1 s |
| 625 km2 | triples, query scale x 0.97 (`tk-tune-B12.5km-P5-k3-fit-qs0.97`) | 3 + 3 | 13.0 M | 68 | 179 / 184 (166 / 179) | 0 | 3.4 s |
| 625 km2 | scale-free triple, scale unknown 0.5-2 (`...-k3f-rel012-r0.06`) | 2 + 3 | 16.6 M | 66 | 146 / 146 (141 / 145) | 0 | 37.7 s |
| 625 km2 | scale-free triple, prior 0.92-1.04, 3% slices (`...-k3f-rel012-r0.06-narrow`) | 2 + 3 | 2.8 M | 80 | 149 / 149 (149 / 149) | 0 | 5.3 s |
| 2,460 km2 | triples, reference (`pc-tune-B24.8km-P5o200-dircd12k-h25`) | 3 + 3 | 70.7 M | 54 | 158 / 166 (143 / 154) | 0 | 7.1 s |
| 2,460 km2 | triples t12q4k (`ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k`) | 3 + 3 | 145.5 M | 54 | 172 / 179 (155 / 165) | 0 | 28.5 s |
| 2,460 km2 | pairs, joined halves (`tk-tune-B24.8km-P5o200-k2-rel01-key-all`) | 1 + 2 | 159.9 M | 58 | 173 / 177 (161 / 173) | 0 | 31.5 s |
| 2,460 km2 (102) | triples, reference, the same 102 queries | 3 + 3 | 71.5 M | 27 | 80 / 85 (75 / 80) | 0 | 7.1 s |
| 2,460 km2 (102) | pairs, first half (`tk-tune-B24.8km-P5o200-k2-rel01-key`) | 1 + 2 | 160.3 M | 26 | 87 / 89 (84 / 88) | 0 | 36.0 s |
| 2,460 km2 (102) | triples + 2 direction differences (`...-k3-diff12`) | 3 + 2 | 353.2 M | 29 | 84 / 85 (77 / 80) | 0 | 61.4 s |
| 2,460 km2 (102) | 4 points + 4 directions, no cap (`...-k4-rel0123-q99999`) | 5 + 4 | 10.5 M | 26 | 70 / 75 (66 / 69) | 0 | 56.0 s |
| 2,460 km2 (51) | scale-free triple, scale unknown 0.5-2, every 4th query (`tk-tune-B24.8km-P5o200-k3f-rel012-r0.06-e4`) | 2 + 3 | 86.2 M (fits 172 M) | 11 | 36 / 37 (34 / 35) | 0 | 32.6 s |
| 2,460 km2 (51) | triples, reference, the same 51 queries | 3 + 3 | 71.1 M | 12 | 38 / 42 (36 / 39) | 0 | 7.1 s |
| 2,460 km2 (102) | triples t12q4k (my front, the test after the lookup), query scale x 0.97 (`tk-tune-B24.8km-P5o200-k3-fit-qt12-q4096-qs0.97`) | 3 + 3 | 150.0 M | 26 | 87 / 92 (82 / 87) | 0 | 24.6 s |
| 2,460 km2 (102) | triples t12q4k of the agent "key" (scale 1.00), the same 102 queries | 3 + 3 | 142.2 M | 32 | 87 / 91 (81 / 87) | 0 | 28.6 s |

0 wrong place in every row. The t12q4k rows: the run files of the agent "key"; the tail-order lists made by me with
`pc_order.py` under the run ids `tk-ky625-t12q4k` and `tk-ky2460-t12q4k` (the same rule as its own lists).


Reading:
- **The pairs gain with the map size.** 100 km2: 170 against 174 for the triples (tail, best 100); 625 km2: 179 against
  174; 2,460 km2 (102 queries): 87 against 80. Today's rule finds about the same (59 / 73 at 625 km2, 26 / 27 at 2,460
  km2 on 102). Their voting candidates are 2 to 4 times those of the triples.
- **Pairs and triples are complementary** (lead's recount): at 2,460 km2 on the 102 queries 10 are covered (best 300,
  tail) by the pairs only, 6 by the triples only. ORACLE vote record (`scripts/aerial/tk_why_pairs.py`): for the queries
  that only the pairs cover, the triples verify the true bin in 1 of 13 (100 km2), 4 of 12 (625 km2) and 6 of 10 (2,460
  km2); at 2,460 km2 5 of these 10 are in the triple list at ranks 337 to 976 (ordering loss) and 5 not at all (vote
  loss). The pairs' 512th chosen bin keeps 5 to 6 votes at every map size, their true bin 7 to 10.
- The triples with 2 direction differences (5 numbers) at 2,460 km2 (102 queries): 84 / 85 (tail), found 29, against
  80 / 85 and 27 for the reference: no clear difference on 102 queries; at 100 km2 they were below (155 against 174).
- The scale-free triple (section 6) at 625 km2: 146 / 146 (tail), found 66, against 174 / 176 and 73 with the known scale.

## 8. The comparison table of the night (lead's request; tune, single images, all 204 queries, tail order)

Lists of 1,000 hypotheses per query in the binomial-tail order of `scripts/aerial/pc_order.py`, the first 100 and 300
used. Image check: the frozen protocol (`scripts/aerial/ic_protocol.sh` steps through `scripts/aerial/tk_ic2.sh`;
gradient rule, threshold 5.057 for single images, the RoMa stage n3 > 16 on the acceptances) with the control by
omission of the flight pieces; scored with NMAX = 300 (the counts at N = 100 and 300 equal those of NMAX = 1,000).
Protocol files `data/work/demos/aerial/imgcheck/protocol_<id>-g512-s0-ordnfa.md`. Voting candidates and engine time:
medians per query, a merged row = the per-query sum of its two runs; each run measured under its own load (mine 4 to
5 times the per-piece time of last night's reference runs). Tables: `scripts/aerial/tk_compare.py --map 625|2460`
(`results/tk-compare-625.md`, `tk-compare-2460.md`).

**Merge rules** (`scripts/aerial/tk_merge_lists.py`; no ground truth): (d) and (e), the lead's rule: the hypotheses of
both lists ordered by the tail score; a hypothesis within 5 m and 5 deg of a better one is dropped (the tail score is
comparable: same dense count with the direction test, same count set for the chance rate). (d') and (e'), the rank
merge: the two lists alternate by rank (A1, B1, A2, B2, ...), the same dropping. The rank merge was added after the
ORACLE coverage on the tune part showed that at 2,460 km2 the score merge puts fewer true places into the first 100
than the pair list alone (168 against 173): the triples' wrong groups have higher tail scores than the pairs' true
groups. It is a choice made on the tune part with the ORACLE coverage; at 625 km2 both rules give the same coverage.

**625 km2** (ids `tk625-ref`, `tk625-t12`, `tk625-k2`, `tk625-mk2ref`, `tk625-mk2t12`; with RoMa: found at N = 100 /
300: (a) 167 / 169, (b) 178 / 180, (c) 169 / 170, (d) 177 / 180, (e) 182 / 183; 0 wrong place, 0 control in all):

| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | N = 300: found / near / wrong / control acc. | Voting candidates per query | Engine time per query |
|---|---|---|---|---|---|
| (a) triples, reference | 174 / 176 (of 204) | 172 / 1 / 0 / 0 | 174 / 1 / 0 / 0 | 12.6 M | 2.3 s |
| (b) triples t12q4k (key) | 186 / 187 (of 204) | 185 / 1 / 0 / 0 | 185 / 1 / 0 / 0 | 26.1 M | 12.7 s |
| (c) pairs | 179 / 179 (of 204) | 173 / 1 / 0 / 0 | 173 / 1 / 0 / 1 | 51.8 M | 8.1 s |
| (d) merged (c) + (a) | 184 / 188 (of 204) | 183 / 1 / 0 / 0 | 186 / 1 / 0 / 0 | 65.7 M | 10.4 s |
| (e) merged (c) + (b) | 190 / 193 (of 204) | 189 / 1 / 0 / 0 | 190 / 1 / 0 / 0 | 76.8 M | 20.9 s |
| (d') rank merge (c) + (a) | 185 / 188 (of 204) | - | - | 65.7 M | 10.4 s |
| (e') rank merge (c) + (b) | 190 / 193 (of 204) | - | - | 76.8 M | 20.9 s |
| (f) triples, query scale x 0.97 | 179 / 184 (of 204) | - | - | 13.0 M | 3.4 s |

The near answer of rows (a), (b), (d), (e): frame 12891 (te 1.69 m, re 7.97 deg in (a), (d); 1.40 m, 7.41 deg in (b),
(e)): the right place with a heading error over the 5 deg rule; row (c): frame 1941 (te 2.92 m, re 5.01 deg). The one
control acceptance of row (c) at N = 300 is refused by the RoMa stage. Rows (d'), (e') and (f) at 625 km2 were not
image-checked (the same coverage as (d), (e); no further 625 km2 variants by the lead's order).

**2,460 km2** (ids: (a) last night's `tune-B24.8km-P5o200-dircd12k-h25` (NMAX = 1,000), (b) `tk2460-t12`, (c)
`tk-tune-B24.8km-P5o200-k2-rel01-key-all`, (d) `tk-tune-B24.8km-P5o200-mergedk2k3`, (e) `tk2460-mk2t12`, (d')
`tk2460-mrrk2k3`, (e') `tk2460-mrrk2t12`; with RoMa: found at N = 100 / 300: (a) 150 / 158, (b) 166 / 173, (c) 167 /
169, (d) 161 / 170, (e) 169 / 175, (d') 172 / 179, (e') 176 / 183, (f) 83 / 88 of 102; 0 wrong place, 0 control in all):

| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | N = 300: found / near / wrong / control acc. | Voting candidates per query | Engine time per query |
|---|---|---|---|---|---|
| (a) triples, reference | 158 / 166 (of 204) | 156 / 0 / 0 / 0 | 164 / 1 / 0 / 0 | 70.7 M | 7.1 s |
| (b) triples t12q4k (key) | 172 / 179 (of 204) | 171 / 1 / 0 / 0 | 178 / 1 / 0 / 0 | 145.5 M | 28.5 s |
| (c) pairs | 173 / 177 (of 204) | 170 / 1 / 0 / 0 | 173 / 1 / 0 / 0 | 159.9 M | 31.5 s |
| (d) merged (c) + (a) | 168 / 178 (of 204) | 166 / 0 / 0 / 0 | 176 / 1 / 0 / 0 | 238.1 M | 38.4 s |
| (e) merged (c) + (b) | 176 / 182 (of 204) | 175 / 1 / 0 / 0 | 181 / 1 / 0 / 0 | 303.6 M | 60.0 s |
| (d') rank merge (c) + (a) | 179 / 185 (of 204) | 177 / 0 / 0 / 0 | 183 / 1 / 0 / 0 | 238.1 M | 38.4 s |
| (e') rank merge (c) + (b) | 183 / 189 (of 204) | 182 / 1 / 0 / 0 | 188 / 1 / 0 / 0 | 303.6 M | 60.0 s |
| (f) triples t12q4k, query scale x 0.97 (every 2nd query) | 87 / 92 (of 102) | 87 / 0 / 0 / 0 | 92 / 0 / 0 / 0 | 150.0 M | 24.6 s |

Row (f) covers every second query (102); on the same 102 queries the image check finds 87 / 92 (f), 86 / 90 for the
t12q4k list at scale 1.00 (b) and 78 / 83 for the reference (a): the calibration adds 1 to 2 there. Its image check
ran unchanged: the image check has no scale parameter (it warps the drone image with the measured height).
The near answers at 2,460 km2: frame 12891 (te 1.40-1.69 m, re 7.41-7.97 deg) in the triple-based lists, frame 1941
(te 2.92 m, re 5.01 deg) in the pair list, the same frames as at 625 km2.


Reading:
- **The best list, the rank merge of pairs and t12q4k triples (e'), finds 182 / 188 of 204 at N = 100 / 300 with the
  image check, against 156 / 164 for last night's list (a)**, with 0 wrong place and 0 control acceptances; with RoMa
  176 / 183 against 150 / 158. It costs the voting candidates of both runs (304 M per query against 71 M).
- The pairs alone (c) find 170 / 173, the t12q4k triples alone (b) 171 / 178; their union is the gain.
- The lead's score merge (e) finds 175 / 181: below the rank merge (e') at 2,460 km2, equal at 625 km2.

**Plot** (`scripts/aerial/tk_plot.py`, `data/work/demos/aerial/fig/night2/tuples_tail300_vs_candidates.png`): true place
among the best 300 (tail order, % of the queries of each run) against the voting candidates per query (median), one
point per form and map size (100 / 625 / 2,460 km2); the data are `results/tk-table-plot.csv`.

## 8b. Strips of 7 images at 2,460 km2 (lead's follow-up of 2026-11-25 03:20; tune, all 204 queries)

The strip query: the 7 images around the frame, their corners merged in the frame of the middle image (as last night),
138.5 corners per strip (median, 166 at most); the dense count set of the strip; 512 bins per piece; control by
omission of the flight pieces. The image check takes the middle image with the frozen strip threshold 4.813 (the
protocol of last night). Last night's tune strips at 2,460 km2 (first pass, direction only, without the dense count):
135 / 138 found at N = 100 / 300.

- (a) triples, last night's strip setting (4,096 query triples, 2 m) with the layout and the bound key of the agent
  "key" (`configs/aerial/ky/c64_q4k_f10n10_kbL.toml`; the same candidates as the test after the lookup, faster),
  `pc_run.py` in two processes on disjoint pieces: run `tk-tune-B24.8km-P5o200-dircd12kq4k-kbL`.
- (b) pairs with 2 directions in the key: 408 query pairs per strip (median; 502 at most), so no cap is needed; run
  `tk-tune-B24.8km-P5o200-k2-rel01-key-s7`.
- (c) triples with 12 query neighbours and a cap of 8,192 query triples: a strip forms 4,952 such triples (median;
  6,146 at most), so the cap cuts nothing (`configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml`); run
  `tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL`.
- Lists in tail order, rank merges (b) + (a) and (b) + (c) (`tk_merge_lists.py --mode rank`).

Results (`scripts/aerial/tk_compare.py --map 2460s3`, `results/tk-compare-2460-strips.md`; image check ids
`tk2460s-<ref|k2|mrrk2k3|t12|mrrk2t12>-g512-s3-ordnfa`; with RoMa n3 > 16, found at N = 100 / 300: (a) 149 / 158, (b)
163 / 167, (b) + (a) 166 / 172, (c) 171 / 177, (b) + (c) 178 / 185; 0 wrong place, 0 control acceptances in all):

| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | N = 300: found / near / wrong / control acc. | Voting candidates per query | Engine time per query |
|---|---|---|---|---|---|
| (a) triples, 4,096 query triples, 2 m (bound key) | 149 / 158 (of 204) | 149 / 1 / 0 / 0 | 158 / 1 / 0 / 0 | 108.5 M | 9.2 s |
| (b) pairs | 167 / 174 (of 204) | 166 / 1 / 0 / 0 | 172 / 1 / 0 / 0 | 278.5 M | 10.6 s |
| (b) + (a), rank merge | 171 / 179 (of 204) | 170 / 1 / 0 / 0 | 177 / 1 / 0 / 0 | 393.4 M | 19.9 s |
| (c) triples, 12 query neighbours, cap 8,192 (bound key) | 178 / 184 (of 204) | 178 / 1 / 0 / 0 | 184 / 1 / 0 / 0 | 180.9 M | 8.3 s |
| (b) + (c), rank merge | 186 / 192 (of 204) | 186 / 1 / 0 / 0 | 191 / 1 / 0 / 0 | 469.0 M | 18.8 s |

Found by today's rule (8 bins): (a) 42, (b) 53, (c) 60; 0 wrong place, 0 control answers. The near answer of every
row: frame 12891 (te 1.54-1.73 m, re 7.24-7.57 deg). Engine times measured with the GPU free of other agents' jobs.

Reading:
- **On strips the pairs (b) beat last night's triple setting (a)** by 17 / 14 at N = 100 / 300 with the image check
  (166 / 172 against 149 / 158); the triples with 12 query neighbours (c) beat both (178 / 184).
- **The rank merge of pairs and 12-neighbour triples (b) + (c) finds 186 / 191 of 204 strips** at N = 100 / 300 (last
  night's tune strips at 2,460 km2: 135 / 138), with 0 wrong place and 0 control acceptances; it costs the voting
  candidates of both runs (469 M per strip).
- (a) with the layout and bound key of the agent "key": its image check accepts every true place in the list (149 of
  149, 158 of 158).


## 9. The tuple forms for LiDAR (not run; no engine file changed)

No file under `core`, `gpu` or `cpu` changed this night, so the LiDAR reference is unchanged by construction (rule 4
needs no identity run). The front is 2D. In 3D, k points give 3k - 6 numbers under a rigid motion and 3k - 4 with a
known vertical (gravity); each landmark direction (a horizontal edge direction or the normal of a vertical plane,
modulo 180 or 90 deg) adds one number with a known vertical. The descriptor of `ktuples.geo_numbers` extends by the
height differences:

| Form | 2D (this night) | 3D, known vertical (LiDAR engine) | 3D, no vertical |
|---|---|---|---|
| pair | 1 + 2 directions | 2 (horizontal distance, height difference) + 2 directions; one pair fixes the 4-DoF pose | 0: no pose |
| triple | 3 | 5 = today's `triple_gravity` (`core/triples.py`) | 3 (STD-like sides) |
| 4 points | 5 | 8 | 6 |
| 5 points | 7 | 11 | 9 |

For the LiDAR engine (`methods/ours_gpu.py`, the triple path) the k-tuple front would be an option of the tuple
(`extra['tuple'] = 'ktuple'` with k and the direction numbers), off by default: the map tuples built by the same rule in
3D, the candidates handed on as triple candidates of their first three objects (pairs: A, B, B) exactly as here, so the
fit, vote, regroup and count kernels stay as they are. Not measured on LiDAR: the satellite result (sections 3 to 5:
4-point tuples lose the queries with few landmarks found again) would apply wherever the re-detection rate is low.

## 10. Cost (per km2 of map and per query)

Map tuples of the 100 km2 single map (`results` piece files of the `tk_h5000_single_*` runs; sets = formed before the
canonical order and the stop list; rows = after the 20% stop list, pairs in both orderings; GPU = the k-tuple layout
with stored float32 numbers, which the reference does not store (it recomputes the triple's numbers: 18 bytes per
triple); build = one core, host):

| Form | Sets formed | Map rows | Rows per km2 | GPU MB | Bytes per row | Build s | Query orderings (median) | Query side ms |
|---|---|---|---|---|---|---|---|---|
| `k2-rel01-key` | 1,625,362 | 2,600,580 | 26,006 | 150 | 61 | 2 | 241 | 0.2 |
| `k3-fit` | 7,947,724 | 6,358,197 | 63,582 | 278 | 46 | 31 | 1,278 | 2.4 |
| `k3-fit-q99999` | 7,947,724 | 6,358,197 | 63,582 | 278 | 46 | 20 | 1,430 | 2.4 |
| `k4` | 17,868,407 | 14,294,826 | 142,948 | 721 | 53 | 67 | 1,219 | 7.9 |
| `k4-rel0123-q99999` | 17,868,407 | 14,294,826 | 142,948 | 939 | 69 | 66 | 3,222 | 18.3 |
| `k5-q99999` | 24,093,591 | 19,275,956 | 192,760 | 1,632 | 89 | 207 | 4,785 | 212.4 |
| `k3f-rel012-r0.06` | 7,947,724 | 6,358,186 | 63,582 | 351 | 58 | 21 | 1,201 | 2.4 |

Per query (2,460 km2, medians, sums over 100 pieces, under load): pairs 401 M enumerated / 160 M voting, 31 s; triples
t12q4k 146 M voting (the agent "key"'s run with the directions in its key), 28.5 s; the reference 71 M voting, 7.1 s
(last night's load); the merged list adds both. GPU per piece job: 0.5 to 2.5 GB for pairs and triples, up to 5.5 GB
for the dense pieces of the 4-point form without the query cap (layout build); host peak 2 to 6.3 GB (5 points). The
pieces of a 4- or 5-point map are built at load (20 to 70 s per 25 km2 piece on one core, in a thread one piece ahead).

## 11. Commands (from the worktree root; tune part only)

    export BOREAS_ROOT=/home/leonard/git/ellipse-recog/data/boreas WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
    # one run (GPU lock, memory limit, slot a = single map, b = pieces; cap GPU_GB, default 4.5 GB):
    bash scripts/aerial/tk_job.sh <tag> --form <form> --half 5000 --single [--exclude-flight] [--scale-test]
    bash scripts/aerial/tk_job.sh <tag> --form <form> --half 12500                      # 25 pieces
    bash scripts/aerial/tk_job.sh <tag> --form <form> --half 24800 --overlap 200 --every 2   # 100 pieces, 102 queries
    # a batch with controls and evaluation (100 = single map + control map; 625 / 2460 = pieces, control by omission):
    [EXTRA="--scale-test"] bash scripts/aerial/tk_batch.sh <100|625|2460> <form> [<form> ...]
    bash scripts/aerial/tk_path.sh <form> ...                                           # 100 km2 without control
    bash scripts/aerial/tk_eval.sh <tag> <run id> [<control tag> | none]                # CSVs, lists (count, tail)
    env -u PYTHONPATH uv run python scripts/aerial/tk_table.py <tag>:<run id>[:<tail run id>] ... [--subset-of <tag>]
    env -u PYTHONPATH uv run python scripts/aerial/tk_votes.py <tag> ...                  # ORACLE vote record
    env -u PYTHONPATH uv run python scripts/aerial/tk_funnel.py --forms <form> ... --radius 2.5 3.5   # ORACLE funnel
    env -u PYTHONPATH uv run python scripts/aerial/tk_scalecheck.py                      # ORACLE scale check
    env -u PYTHONPATH uv run python scripts/aerial/tk_plot.py <table.csv>                 # the plot
    NMAX=1000 NS="100 300" bash scripts/aerial/tk_ic.sh <run id prefix> ordnfa           # image check (frozen protocol)
    env -u PYTHONPATH uv run pytest -q -p no:warnings tests/test_ktuples.py

## 12. What does not work, what was not done, open decisions

What does not work (measured):
- **4 and 5 points.** At equal voting candidates the triples cover more queries (section 5): 4 points + 4 directions
  saturate at 146-150 of 204 at 100 km2 (triples 174) and give 70 / 75 of 102 at 2,460 km2 (reference 80 / 85); 5
  points 96 at 100 km2. Measured reason: the weak queries have few corners found again; a 4-point tuple needs four of
  them (ORACLE: the true bin of the lost queries has 4 votes, the triples' 10). The 512th chance bin of a 25 km2 piece
  has 4 votes with 4-tuples, not the 17-28 of the "dims" model.
- **The query cap of 1,024 largest-span tuples** removes most 4-tuples that the map builds (44 -> 12 against 160 -> 110
  without the cap, ORACLE). For triples it costs about a quarter of the true triples but no coverage at 100 km2.
- **More tolerance for 4 points** (3.5 m, 15 deg): more true tuples (21 -> 43, ORACLE), no more covered queries.
- **One vote of pairs and triples** (same bins): 183 / 184 at 100 km2 against 187 / 188 for the merged list of the two
  separate runs; the true bin does not gain against the 512th bin. Not run at 2,460 km2.
- **The score merge at 2,460 km2**: 168 / 178 against 179 / 185 for the rank merge (pairs + reference).
- **The scale-free triple** (unknown flight height): 143 at 100 km2 and 146 at 625 km2 against 174 with the known scale;
  the scale-free key (no length number) lets in more chance candidates. Found by today's rule 85 / 66 against 107 / 73.
- **A constant scale factor 0.97** lifts the lists (179 / 184 against 174 / 176 at 625 km2) but today's rule answers 68
  against 73: the queries whose own best scale is above 1 lose their ratio (section 6).
- Nine run attempts stopped with CUDA out-of-memory when the card was full (all agents) or at my per-job cap (dense pieces of
  the 4-point form): all were resumed or rerun; every evaluated run read all its pieces (column `pieces` of
  `tk_table.py`).

Not done:
- Strips of 7 at 100 and 625 km2; the scale-free forms and the 4- and 5-point forms on strips (section 8b ran the
  strips at 2,460 km2 only).
- `k3` (3 numbers, no direction) at 100 km2: needs more than the 4.5 GB cap of a job; `k4-drop4`, `k4-fit` without the
  cap, 5 points at 625 / 2,460 km2, `k3-diff1` at 2,460 km2: dropped by the lead's priorities.
- The scale-free 4-point form without the cap; the known-scale vote with a per-group similarity refit only in the count
  (would combine the coverage of the known-scale key with the found count of the narrow scale search; not run: no
  further 625 km2 variants by the lead's order).
- The image check with the fitted or calibrated scale: the image check has no scale parameter (it warps the drone image
  with the measured height); calibrated lists were checked unchanged.
- LiDAR: no run (no engine file changed); section 9 says how the forms map to 3D.
- Report part: not run (rule 2).

Open decisions:
- The list for the image check: the rank merge of pairs and t12q4k triples (182 / 188 at 2,460 km2 on tune) costs both
  runs (304 M voting candidates per query); the pairs alone (170 / 173) or the t12q4k triples alone (171 / 178) cost
  half. The merge rule (rank, chosen on tune with the ORACLE coverage) would need the report part to confirm.
- The query scale: a constant 0.97 or a per-query scale; a per-query similarity refit inside the known-scale method is
  the next test.
