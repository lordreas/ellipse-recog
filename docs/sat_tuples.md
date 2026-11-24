# Pairs, 4-point and 5-point tuples in the piece engine; unknown flight height (night 2026-11-24 to 2026-11-25)

Agent "tuples" (brief `data/work/demos/_status/brief_tuples.md`, rules `agent_rules_v5.md`). Tune part only (204
single images); no report-part run. Run ids `tk-...`; per-query files in `data/work/demos/aerial/results/`, piece
outputs in `data/work/demos/aerial/pieces_runs/tk_*`, logs in `data/work/demos/aerial/tk_logs/`. ORACLE = a number
that uses the ground truth (evaluation and diagnosis only). All times were measured while other agents used the GPU
("under load").

(Sections are filled in as the runs end.)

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
fit, vote, regroup and count kernels stay as they are. LiDAR landmarks are fewer and sparser than the 5,000 corners
per km2 here (Boreas: poles, trunks, building corners), so pairs with two directions would give many candidates of
similar length; 4-point tuples need all four objects found again, which the LiDAR re-detection rate makes likely only
for strong objects.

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
