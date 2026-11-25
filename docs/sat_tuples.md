# Pairs, 4-point and 5-point tuples in the piece engine; unknown flight height (night 2026-11-24 to 2026-11-25)

Agent "tuples" (brief `data/work/demos/_status/brief_tuples.md`, rules `agent_rules_v5.md`). Tune part only (204
single images); no report-part run. Run ids `tk-...`; per-query files in `data/work/demos/aerial/results/`, piece
outputs in `data/work/demos/aerial/pieces_runs/tk_*`, logs in `data/work/demos/aerial/tk_logs/`. ORACLE = a number
that uses the ground truth (evaluation and diagnosis only). All times were measured while other agents used the GPU
("under load").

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

AT_SCALE_TABLE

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
