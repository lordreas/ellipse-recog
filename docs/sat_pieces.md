# The vote over all candidates of a large satellite map, in pieces (night 2026-11-23 to 2026-11-24)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "pieces" (brief `data/work/demos/_status/brief_pieces.md`). Tune part only (204 queries; single images and
strips of 7). Run ids `pc-...`; per-query files in `data/work/demos/aerial/results/`. All times were measured while
other agents used the GPU ("under load"). ORACLE = a number that uses the ground truth (evaluation and diagnosis
only; it never enters a step of the method).

## 0. Summary

- **The vote over all candidates of the 2,460 km2 map works in pieces** within the memory limits: 100 pieces of 5 km
  with 200 m overlap, no candidate cap, host peak 2.2 GB, GPU peak 0.3-0.6 GB per piece; 909 M candidates per single
  image (2,550 M per strip of 7 with a query cap of 4,096) are all fitted and voted; 5.6 s / 11.2 s per query (report
  run, under load). The single map did not load (section 17.1 of docs/aerial_satellite.md).
- **Checks:** one piece = the single 100 km2 map reproduces the engine exactly (with and without direction, with the
  dense count set); 4 pieces with overlap differ from the single map only by the stop list of each piece.
- **Tune, geometry only (today's rule, 8 bins per piece), single images / strips, found of 204, 0 wrong place:**
  first pass (direction) 41 / 64 at 2,460 km2; second pass (dense count) 55 single images at 2,460 km2.
- **Lists for the image check** (512 bins per piece, 100 best merged hypotheses): the true group is in the list for
  140-143 single images and 135 strips of 204 at 2,460 km2 (tune); on the report part 93 / 109 of 203. The image check
  of the imgcheck agent found 93 / 107 of 203 at 2,460 km2 on the report part (best 100), 0 wrong place, 0 control
  acceptances (lead's message).
- **Report part (203 queries, second pass, today's rule):** single images 51 / 32 / 20 and strips 61 / 29 / 20 found at
  100 / 625 / 2,460 km2, 0 wrong place, 0 control answers.
- **Decision:** more verified bins put the true group first more often, but today's ratio rule then refuses more. The
  bound's local term has no factor for the number of places tested (found on tune; option `nfa_local_ref_fits`, off by
  default, LiDAR identity checked). A bound with that factor scales on tune, but its tune threshold fails on the report
  part (8 wrong places at 100 km2): not safe as a geometry-only decision.
- **Order of the lists:** ranking the merged hypotheses by the binomial tail of their count at the chance rate of
  their place (instead of the raw count) puts 158 instead of 143 true groups into the first 100 at 2,460 km2 (2.5 m,
  tune, single images; section 7b).
- **Losses of the lists of 100** (tune, 625 and 2,460 km2): the vote (the true bin not among the 512 verified bins of
  any piece) loses 29-31 single images and 29-48 strips of 204; the ordering by count 12-30; the verification 1-4. A
  lookup tolerance of 2.5 m lowers the vote loss for single images (29 to 22 at 625 km2); 3 m does not help strips.
- **Dropped:** weighted votes and finer vote cells (worse in every variant).

## 1. Method

**Map in square pieces** (`src/ellipse_recog/aerial/pieces.py`). The map box is cut into squares of 5 km (the last
row and column end at the map border). A piece owns the map triples whose first landmark (canonical order) lies in
its core, optionally widened by an overlap (section 4); it holds the landmarks of the core plus 400 m (members of
triples across the border, the count). Each piece has its own stop list (`cap_random` 20%, computed inside the piece
on the global landmark ids, so the pseudo-random choice in a cell is that of the single map) and its own lookup
layout. Build: 2 s per piece of 25 km2 (one core), host peak 1.4 GB for the 2,460 km2 box (11.8 million landmarks in
memory, one piece of triples at a time); 32 bytes per triple on disk before the stop list.

**Query.** Piece by piece (load one piece, run every query of the run on it, save, free): the stages of
`gpu/backend_tri.TripleBackend.run_compact` called one by one, with two options:

- no candidate cap: every candidate of the piece is fitted and voted;
- `B` vote bins verified per piece (members, pooled fit, regroup, count, final fit). The kernels hold at most 64
  groups, so the bins are verified in batches of 64 in choose order; group g of a batch depends only on groups
  0..g-1 of the same batch, so the results for every B' < B are the first B' groups of one run with B. The choose
  step is the rule of `s2_choose` (both grids, a bin within one cell and one heading step of a chosen bin is
  skipped), computed on the half-cell lattice on the GPU (`choose_lattice`; the same bins as the kernel in 480 checked
  piece-queries and in the unit test up to 1,500 bins). Order of equal votes: the engine takes `torch.topk` (order of ties not specified); `stable`
  sorts equal votes by bin key so that the choice for a small B is the start of the choice for a large B.

Verification runs on compacted candidate lists: the members of the chosen bins (exact bin keys of both grids, the
rule of `s2_members`), and for the regroup only the candidates whose first map landmark lies within (largest query
radius + regroup radius) of a group position (a candidate outside cannot fit the group pose within the regroup
radius). Same groups, counts and poses as the full lists (checked: all arrays equal on 10 queries of the 100 km2
map); the verification of 512 bins fell from 1,200 to 270 ms per query at 44 million candidates.

**Global step** (`scripts/aerial/pc_eval.py`): the groups of all pieces of a query are pooled; the top group (count,
ties: votes) is answered if the decision accepts it. Today's decision (`core/decision.decide_nfa`) with the number of
tests = the fits of all pieces, the chance and the local term of the top group's piece. Variants: B per piece, or
"global choose" (the B bins with the most votes over all pieces; the kept bins are a prefix of every piece's list;
the chance and local term come from the stored running tops of each piece). With overlapping pieces a bin found in
two pieces is kept once (the copy with more votes).

**Directions** (features work, merged from `worktree-agent-af9f2de3e432701f1`, HEAD 94b5a77): query variant
`d_harris05_d5k_ow4_z19`, map directions `harris05_d5k_ow4` (`pieces.box_dirs`, cached per box), config
`configs/aerial/ft/c64_f10n10.toml` (filter of the candidates 10 deg after the lookup, count with a direction test 10
deg, period 90 deg). The count with the direction test runs on the GPU for all groups of a piece at once
(`pieces.GpuCount`: the rule of the host `aerial/tri_gpu.DirCount`, float64).

## 2. Checks

| Check | Result |
|---|---|
| 100 km2 as one piece, engine order, B = 8, no direction, against `aerial-tune-B5km-tri-cap64m-s0/-s3` | same status, count, count elsewhere, log10 NFA, error, candidates, fits in all 408 queries (56 / 52 found) |
| the same with direction, against `ft-tune-B5km-c64_f10n10-s0/-s3` | same in all 408 queries (89 / 78 found): GpuCount = DirCount, local term included |
| compacted verification against verification on all candidates (B = 512) | all group arrays equal (10 queries) |
| lattice choose against the choose kernel, both orders | same bins and votes in 160 piece-queries per order |
| dense count set (second pass): 25 km2 as one piece, engine order, B = 8, against `ft-tune-B2.5km-c64_f10n10_cd12k` | same status, count, count elsewhere, true rank, candidates, fits in all 408 queries (105 / 84); one log10 NFA differs by 0.024 (chance table subsamples a cell in point order) |
| every piece of the second pass read a complete count set (`pc_check_count.py`) | yes: newest count chunk at least 542 s older than the read (625 km2 and 2,460 km2) |
| batches of 255 groups against batches of 64 (2,048 bins, 10 queries) | first 64 groups equal; counts of all 2,048 groups equal, positions 99.9% equal |
| core option `nfa_local_ref_fits` off: Glen Shields validation against `ref2-gpu-gs-val` | 523 of 523 same status and class for `ours_gpu_tri_comb` and `v3_quat_nb_q8`, no group count changed |
| tests | `tests/test_pieces.py` (ownership of the triples with and without overlap, GPU count = host count, lattice choose = kernel, the decision option); full suite: 0 failures, 5 skipped (environment) |
| union of the triples of 4 pieces against the single 100 km2 map | 7,947,750 against 7,947,690; 10,633 / 10,573 differ, every one has a member whose 8th and 9th neighbours are at the same distance (a tie on the 0.5 m grid: another window picks another neighbour); no triple in two pieces |

## 3. Weighted votes and finer cells (lead's proposal; dropped)

`scripts/aerial/pc_votes.py`, 100 km2 as one piece, direction on, all 408 queries (`results/pc-votes-B5km-dir.csv`).
A candidate votes with w = n(q)^-a (n(q): candidates of its query triple, all orderings) or w = occ^-a (occ: map
triples in the lookup cell of its map triple). ORACLE measure: bins ranked above the true bin (both grids) and the
position of the true bin among the chosen bins.

| Cells | Weight | Single images: bins above true (25/50/75 %) | true bin in first 8/32/128/512 chosen | Strips: bins above | first 8/32/128/512 |
|---|---|---|---|---|---|
| 5 m, 10 deg | none (today) | 0 / 1 / 91 | 118 / 135 / 153 / 164 | 0 / 8 / 368 | 93 / 109 / 126 / 145 |
| 5 m, 10 deg | n^-0.5 | 20 / 152 / 1,256 | 44 / 76 / 109 / 146 | 92 / 1,249 / 7,238 | 28 / 39 / 61 / 85 |
| 5 m, 10 deg | n^-1 | 1,569 / 6,348 / 16,875 | 8 / 14 / 18 / 34 | 3,016 / 15,553 / 42,166 | 3 / 7 / 12 / 27 |
| 5 m, 10 deg | occ^-0.5 | 26 / 144 / 1,232 | 35 / 69 / 114 / 145 | 104 / 1,122 / 6,764 | 16 / 39 / 62 / 91 |
| 5 m, 10 deg | occ^-1 | 1,838 / 6,724 / 20,458 | 0 / 4 / 8 / 26 | 4,302 / 17,065 / 49,408 | 1 / 2 / 4 / 19 |
| 2.5 m, 5.6 deg | none | 0 / 8 / 790 | 83 / 100 / 110 / 125 | 3 / 130 / 4,108 | 45 / 59 / 74 / 90 |
| 2.5 m, 5.6 deg | n^-0.5 | 134 / 1,044 / 10,294 | 16 / 31 / 62 / 88 | 928 / 11,690 / 77,537 | 9 / 16 / 27 / 42 |

(2.5 m cells: 64 headings of 5.625 deg, because the bin key holds 6 bits of heading; 8 / 12 queries have no bin near
the truth.) Every weight and the finer cells rank the true bin lower. Reading: a query triple of a rare shape has
few candidates, and most query triples have no true partner in the map at all, so one chance candidate of a rare
triple gives a chance bin a weight that outweighs many true votes of common triples. Not used further.

## 4. Pieces against the single map at 100 km2 (M2)

Tune, found (single images / strips); wrong place 0 in every row. At 100 km2 the 4 pieces meet at the centre of the
flight area (the worst case for borders: 76 single images and 112 strips have the truth within 1.5 query extents of a
border).

| Map | Direction | Bins | Rule | Found | True group first | Run |
|---|---|---|---|---|---|---|
| single, engine order | no | 8 | today | 56 / 52 | 82 / 61 | `pc-tune-B5km-single-topk-g8` (= `aerial-tune-B5km-tri-cap64m`) |
| single, stable order | no | 8 | today | 54 / 51 | 82 / 61 | `pc-tune-B5km-single-g8` |
| 4 pieces | no | 8 per piece | today | 43 / 52 | 86 / 69 | `pc-tune-B5km-P5-g8` |
| 4 pieces, single-map triples | no | 8 per piece | today | 42 / 52 | 86 / 69 | `pc-tune-B5km-P5split-g8` |
| single, engine order | yes | 8 | today | 89 / 78 | 118 / 95 | `pc-tune-B5km-single-dir-topk-g8` (= `ft-tune-B5km-c64_f10n10`) |
| single, stable order | yes | 8 / 32 / 128 / 512 | today | 86/81/71/66 and 77/83/86/92 | 116/128/135/137 and 95/111/121/131 | `pc-tune-B5km-single-dir-g*` |
| 4 pieces | yes | B per piece | today | 75/70/66/56 and 72/79/89/83 | 124/127/133/133 and 96/113/125/130 | `pc-tune-B5km-P5-dir-g*` |
| 4 pieces | yes | B global choose | today | 83/79/70/66 and 69/78/83/88 | 113/125/132/135 and 90/108/119/129 | `pc-tune-B5km-P5-dir-g*gc` |
| 4 pieces, overlap 200 m | yes | B global choose | today | 87/79/67/64 and 76/84/88/92 | 116/127/135/136 and 96/112/123/131 | `pc-tune-B5km-P5o200-dir-g*gc` |

Reading:
- Without overlap, the queries that differ from the single map (direction, 8 bins, global choose: 11 / 8) lie at piece
  borders (8 / 8; the votes of such a query are split between two pieces), the other 3 have the same top count and
  another best count elsewhere (each piece has its own stop list).
- **Overlap** (lead's decision): a piece owns the triples whose first landmark lies in its core widened by 200 m. A
  true triple of a query has all its map landmarks within the query radius (at most 133 m for strips of 7, 167 m for
  15) of the query origin, so every place lies fully inside the piece whose core holds the origin; the 400 m landmark
  margin still covers the count. Duplicate bins of two pieces are removed in the global step. Cost: 8,595,736
  against 7,947,750 triples at 100 km2 (+8%; +17% for an inner piece). With overlap the differences fall to 3 / 1 at
  8 bins: the 3 single images are the stop-list cases above; the strip (frame 9991) has its true bin at 7 votes, at
  the cut of the 8 chosen bins, and the stop lists of the pieces give other bins 8 or 9 votes.
- More verified bins put the true group first more often, but today's rule refuses more (section 5).

## 5. Decision study (lead's request; 100 km2, single map, direction)

`scripts/aerial/pc_decide.py`. Not-in-map control: the same map without the landmarks within 150 m of the flight box
(`pc_run.py --single --exclude-flight`; every answer there is false). Rules: (a) today's rule (ratio 1.5 and bound
with the local term, eps 0.01); (b) the bound only, threshold on log10 NFA; (c) the null sample of the query: `gap1` =
top count minus the best count of a verified group more than 50 m from the top group; `gap10` = minus the 10th best;
`tail` = an exponential tail fitted to the 20 best of them. (b) and (c) take the threshold that gives 0 (and at most
2) answers among the 204 control queries. Found (wrong place on the map run in brackets):

| Count | Query | Bins | (a) today | control answers of (a) | (b) bound | (c) gap1 | (c) gap10 | (c) tail |
|---|---|---|---|---|---|---|---|---|
| 10 deg | images | 8 | 86 (0) | 1 | 86 (0) | 73 (0) | 83 (1) | - |
| 10 deg | images | 32 | 81 (0) | 1 | 89 (0) | 78 (0) | 90 (1) | 68 (2) |
| 10 deg | images | 128 | 71 (0) | 0 | 92 (0) | 88 (0) | 92 (0) | 74 (1) |
| 10 deg | images | 512 | 66 (0) | 0 | 93 (0) | **97 (0)** | 91 (0) | 60 (0) |
| 10 deg | strips | 8 | 77 (0) | 0 | 80 (1) | 82 (0) | 83 (0) | - |
| 10 deg | strips | 32 | 83 (0) | 1 | 84 (0) | 91 (0) | 90 (0) | 79 (0) |
| 10 deg | strips | 128 | 86 (0) | 0 | 90 (0) | 102 (0) | 100 (0) | 74 (0) |
| 10 deg | strips | 512 | 92 (0) | 0 | 100 (0) | **114 (0)** | 112 (0) | 78 (0) |
| 5 deg | images | 512 | 65 (0) | 0 | 78 (0) | 80 (0) | 95 (0) | 62 (0) |
| 5 deg | strips | 512 | 85 (0) | 0 | 86 (0) | 116 (0) | 115 (0) | 88 (0) |
| dense count, 10 deg | images | 8 | 100 (0) | 0 | 106 (0) | 101 (0) | 96 (0) | - |
| dense count, 10 deg | images | 32 | 96 (0) | 0 | 115 (0) | 103 (1) | 98 (0) | 91 (1) |
| dense count, 10 deg | images | 128 | 95 (0) | 0 | **130 (0)** | 109 (1) | 107 (0) | 59 (0) |
| dense count, 10 deg | images | 512 | 83 (0) | 0 | 126 (0) | 108 (0) | 104 (0) | 78 (0) |
| dense count, cap 4,096 | strips | 8 | 105 (0) | 0 | 111 (0) | 105 (0) | 102 (0) | - |
| dense count, cap 4,096 | strips | 32 | 111 (0) | 0 | 128 (0) | 117 (0) | 118 (0) | 87 (0) |
| dense count, cap 4,096 | strips | 128 | 110 (0) | 0 | **137 (0)** | 126 (0) | 125 (0) | 120 (0) |
| dense count, cap 4,096 | strips | 512 | 105 (0) | 0 | 144 (1) | 130 (0) | 128 (0) | 108 (0) |

(columns at 0 control answers; the table at 2 control answers is printed by the script.) Thresholds of gap1 at 0
control answers, 10 deg count: more than 10 / 11 (images / strips) at 8 bins, 6 / 8 at 128, 4 / 6 at 512. The true
tops on the map have gap1 4 / 8 / 14 (quartiles, images, 512 bins), 11 / 18 / 28 (strips).

Reading:
- With 512 verified bins and the gap rule the single 100 km2 map finds 97 / 114 of 204 (today's rule at 8 bins: 86
  / 77; the same map at 8 bins with the engine's order: 89 / 78), 0 wrong place, 0 answers on the control.
- The bound alone is better than today's rule at 128 and 512 bins (93 / 100), but below the gap rule.
- The 5 deg count does not help single images (gap1 80 against 97) and helps strips a little (116 against 114).
- With the dense count set (second pass, section 7b) the bound calibrated on its own 100 km2 control is the best rule:
  130 / 137 at 128 bins (control 0, wrong 0); its threshold does not carry unchanged to larger maps without the
  scaled local term (section 10).
- The gap of a chance top over the next chance group does not grow with the number of groups (the spacing of the
  largest values of a sample with an exponential tail is about one scale, whatever the sample size); this is the
  reason to try it on the larger maps with the same threshold (sections 6 and 7).

## 6. 625 km2 (25 pieces, M3)

Map `--half 12500`, 25 pieces of 5 km (the flight area lies inside the central piece; no overlap needed here),
3,035,581 landmarks, 39,914,943 map triples after the stop lists of the pieces (the single 625 km2 map: 39,914,567).
Not-in-map control: the central piece left out (600 km2 of map; every answer is false).

**With direction (c64_f10n10, 2 m), today's rule** (runs `pc-tune-B12.5km-P5-dir-g<B>[gc]-s<0|3>`):

| Bins | B per piece: found | true first | true kept | global choose: found | true first | control answers |
|---|---|---|---|---|---|---|
| 8 | 60 / 77 | 113 / 94 | 129 / 100 | 68 / 62 | 96 / 69 | 0 / 0 |
| 32 | 48 / 80 | 113 / 107 | 142 / 123 | 62 / 72 | 105 / 84 | 0 / 0 |
| 128 | 37 / 74 | 111 / 116 | 162 / 141 | 52 / 75 | 110 / 92 | 0 / 0 |
| 512 | 28 / 64 | 109 / 118 | 172 / 160 | 41 / 74 | 108 / 103 | 0 / 0 |

Wrong place 0 in every row (near: 1 single image at 8 bins, global choose). Per query (medians; under load):
candidates 215 M / 211 M before the direction filter, 6.5 M / 5.3 M after it (= fits); engine time 3.5 / 3.9 s (sum
of 25 pieces); GPU peak 0.34 GB; host peak 2.1 GB; a piece loads in 9 s (stop list, layout, chance table). The true
group, when kept, is the top count in the median query (rank by count 0; by votes 0 up to 2). Best wrong count of a
piece (median over pieces, median over queries): 11 / 12 at 8 bins, 15 / 18 at 512; the largest of the 25 pieces
17 / 20 at 8 bins, 21 / 26 at 512. ORACLE count of the fit from the true pose: median 20 / 30.5.

The single 625 km2 map without direction found 25 / 23 (cap 64 M) and 43 / 32 (cap 64 M, 1.5 m), section 17.1 of
docs/aerial_satellite.md.

**Decision at 625 km2.** Thresholds of the 100 km2 control (section 5), applied unchanged (B per piece):

| Rule | Bins | Threshold (images / strips) | Found | Wrong place | Control answers |
|---|---|---|---|---|---|
| today | 8 | ratio 1.5, eps 0.01 | 60 / 77 | 0 / 0 | 0 / 0 |
| gap1 | 128 | > 6 / > 8 | **59 / 86** | **0 / 0** | **0 / 0** |
| gap1 | 512 | > 4 / > 6 | 66 / 90 | 0 / 3 | 0 / 4 |
| gap10 | 512 | > 8 / > 10 | 63 / 95 | 0 / 1 | 0 / 2 |
| bound | 512 | log10 NFA < -2.43 / -2.31 | 88 / 100 | 5 / 2 | 7 / 2 |

The gap1 threshold holds at 128 bins per piece (and for single images at 512); the bound threshold does not hold:
its false answers grow with the map. Calibrated on the 625 km2 control itself (0 answers), the best rows are: strips
at 512 bins, bound 99 (wrong 0); single images 62-68 (bound, gap1, margin of the piece maxima; Gumbel lower).

**Hypotheses for the image check** (lead's request): `results/pc-hyp-<run>.npz` for every run id (100 best merged
hypotheses per query: frame, count, votes, t = (x, y, z) ENU, head in rad, piece). At 512 bins per piece the true
group is among the 100 hypotheses of 151 / 143 queries (first 109 / 118, among the first 5: 129 / 128, 20: 146 / 136).

## 7. 2,460 km2 (100 pieces, M4)

Map `--half 24800`: the largest box whose tiles are complete (2,460 km2; 11,838,151 landmarks). 100 pieces of 5 km
(the last row and column 4.6 km) with 200 m overlap: 220,053,894 map triples before the stop lists (+15% for the
overlap), 7.0 GB on disk; build 220 s on one core, host peak 1.4 GB. The flight area lies at the corner of 4 pieces
(44, 45, 54, 55); the not-in-map control leaves these 4 out (2,360 km2 of map). Map directions per piece from the
direction chunks (exact match by position; 116 of 11.8 million landmarks have no direction because 70 chunks of the
direction detector have 1 to 3 points more or fewer; they get no direction test). The whole 2,460 km2 map never was in
memory as one block: the run holds one piece (host peak 2.2 GB).

**First pass: direction (c64_f10n10, 2 m), 512 bins per piece** (`h24800_p5o200_dir_b512`, runs
`pc-tune-B24.8km-P5o200-dir-g<B>[gc]-s<0|3>[-nim]`; wrong place 0 and 0 control answers in every row except the
global choose at 8 bins, single images: 1 wrong place, 1 control answer):

| Bins | today's rule, B per piece: found | true first | true group verified | global choose: found | true first |
|---|---|---|---|---|---|
| 8 | **41 / 64** | 101 / 90 | 127 / 99 | 59 / 43 | 73 / 47 |
| 32 | 32 / 58 | 101 / 104 | 144 / 120 | 57 / 53 | 84 / 59 |
| 128 | 26 / 51 | 97 / 113 | 159 / 139 | 45 / 62 | 92 / 79 |
| 512 | 21 / 43 | 93 / 115 | 170 / 155 | 38 / 57 | 92 / 83 |

Per query (median, under load): 976 M / 953 M candidates, 36 M / 29 M after the direction filter (= fits), engine
time 8.0 / 7.4 s (sum of 100 pieces); GPU peak 0.37 GB; host peak 2.18 GB. The true group, when verified, is the top
count of the median query (rank by count 0, upper quartile 0-30; by votes median 0-15). Best wrong count of a piece
(median over pieces) 12 / 14 at 8 bins to 16 / 19 at 512; the largest of the 100 pieces 20 / 24 to 23 / 28; the true
group's count 23-26 / 35-44.

**Decision at 2,460 km2** (thresholds of the 100 km2 control, unchanged; control = the 4 flight pieces left out):

| Rule | Bins | Threshold | Found | Wrong place | Control answers |
|---|---|---|---|---|---|
| today | 8 | ratio 1.5, eps 0.01 | 41 / 64 | 0 / 0 | 0 / 0 |
| gap1 | 8 | > 10 / > 11 | 37 / 65 | 0 / 0 | 0 / 0 |
| gap1 | 32 | > 8 / > 10 | 41 / 67 | 0 / 0 | 0 / 0 |
| gap1 | 128 | > 6 / > 8 | 46 / 69 | 0 / 0 | 0 / **1** |
| bound | 128 | log10 NFA < -2.43 / -2.31 | 83 / 95 | 7 / 4 | 15 / 6 |

Threshold for 0 control answers at 100 / 625 / 2,460 km2: gap1, single images, 128 bins 6 / 6 / 6, 512 bins 4 / 4 / 7;
strips, 128 bins 8 / 8 / 13 (one control query). The bound (largest -log10 NFA of a control answer, single images): 2.43
/ 3.3-3.8 / 3.7: it rises by about log10 of the area ratio (1.39 from 100 to 2,460 km2), as if one factor of the map
area were missing from the number of tests (the tests are the fits; the chance p comes from random rotations of the
local map). So the gap rule is about stable for single images and the bound is not.

**Hypothesis lists** (ORACLE): the true group among the first 1 / 5 / 20 / 100 / 300 / 1,000 merged hypotheses (512
bins per piece): single images 93 / 104 / 122 / 143 / 148 / 153, strips 115 / 121 / 126 / 135 / 138 / 145 (625 km2: 109
/ 129 / 146 / 151 / 162 / 170 and 118 / 128 / 136 / 143 / 152 / 157; 100 km2 single map: 137 / 146 / 158 / 163 / 163 /
163 and 131 / 136 / 145 / 145 / 146 / 146). Where the others are lost (`scripts/aerial/pc_lists.py`):

| Map | Not in the list of 100 | vote (true bin not among the 512 verified bins of any piece) | verification | ordering by count | Not in 1,000: vote / verification / ordering |
|---|---|---|---|---|---|
| 100 km2 | 41 / 59 | 39 / 55 | 2 / 3 | 0 / 1 | 39 / 2 / 0 and 55 / 3 / 0 |
| 625 km2 | 53 / 61 | 29 / 43 | 4 / 3 | 21 / 17 | 29 / 4 / 2 and 41 / 3 / 3 |
| 2,460 km2 | 61 / 69 | 31 / 48 | 4 / 3 | 27 / 20 | 31 / 4 / 17 and 46 / 3 / 10 |

The vote loses the most; the ordering by count loses 20-27 at 2,460 km2 for a list of 100, 10-17 for 1,000. Files:
`results/pc-hyp-<run>.npz` (100) and `results/pc-hyp1000-<run>.npz` (1,000; the first 100 are the same), normal and
`-nim` (control). The image check of the imgcheck agent on these lists (lead's message): 143 / 135 found at N = 100, 0
wrong place, 0 accepted on the controls.



## 7b. Second pass: the dense count set (lead's request; features work)

The triples stay at 5,000 corners per km2; a denser corner set with direction (`d_harris05_d12k_ow4_z19`, 12,000 per
km2) is used only in the count, its chance table and its local term. Per piece, the count set of the core plus 400 m
(`pieces.piece_count_set`), counted on the GPU (`GpuCount`); identity: 25 km2 as one piece reproduces
`ft-tune-B2.5km-c64_f10n10_cd12k` (105 / 84 found, same status, count, ranks, candidates and fits in all 408 queries;
one query's log10 NFA differs by 0.024: the chance table subsamples a cell's points in point order). Single images
with `c64_f10n10`, strips with `c64_q4k_f10n10` (query cap 4,096 triples; at 625 km2 576 M candidates per strip query
before the direction filter, 19.4 M after it). Runs `pc-tune-<map>-dircd12k-*` (images) and `-dircd12kq4k-*` (strips).

| Map | Query | today's rule, found at 8 / 32 / 128 / 512 bins | true first (512) | true group among the first 1 / 5 / 20 / 100 / 300 / 1,000 |
|---|---|---|---|---|
| 100 km2 (one piece) | images | 100 / 96 / 95 / 83 | 143 | |
| 100 km2 (one piece) | strips | 105 / 111 / 110 / 105 | 155 | |
| 625 km2 | images | 68 / 57 / 39 / 21 | 110 | 110 / 123 / 138 / 154 / 162 / 171 |
| 625 km2 | strips | 58 / 38 / 26 / 19 | 119 | 119 / 136 / 148 / 162 / 168 / 173 |
| 2,460 km2 | images | 55 / 44 / 25 / 20 | 102 | 102 / 117 / 121 / 140 / 151 / 155 |
| 2,460 km2 | strips | not run (the tune strips at 2,460 km2 were dropped by the lead; the report run tests the variant) | | |

Wrong place 0 in every row of today's rule. At 625 km2 the lists lose (not in the list of 100): single images 50 =
vote 29 + verification 4 + ordering 18; strips 42 = 29 + 1 + 12. At 2,460 km2 (single images) 64 = 31 + 4 + 30 (for a
list of 1,000: 49 = 31 + 4 + 15): the dense count puts more true groups first (102 against 93) but does not shorten
the ordering loss at this size. Every piece of the second pass read a complete count set (section 2). Engine time per
query at 2,460 km2: 21 s (sum of 100 pieces, median), with up to four other processes on the GPU (first pass: 8 s).

**Third pass (look ahead, tune only): lookup tolerance 2.5 m** (`c64_h25_f10n10`, single images, dense count, 625
km2; the features agent's funnel showed that the 2 m tolerance loses about a third of the true triples). No rebuild:
the tolerance only changes the stop-list cell and the lookup layout, which are made when a piece is loaded. Runs
`pc-tune-B12.5km-P5-dircd12k-h25-*`. Candidates per query 409 M before the direction filter (2 m: 215 M), 12.6 M
after it (2 m: 6.5 M); engine 2.3 s per query (2 m: 1.9 s). Today's rule at 8 bins: 73 found (2 m: 68), 0 wrong place.
True group among the first 1 / 5 / 20 / 100 / 300 / 1,000 merged hypotheses: 106 / 125 / 143 / 162 / 167 / 175 (2 m:
110 / 123 / 138 / 154 / 162 / 171). Not in the list of 100: 42 = vote 22 + verification 3 + ordering 17 (2 m: 50 = 29 +
4 + 18): the wider tolerance mostly reduces the loss in the vote.

**Third pass at 2,460 km2, single images at 2.5 m** (runs `pc-tune-B24.8km-P5o200-dircd12k-h25-*`): 1.86 G candidates
per query before the direction filter (2 m: 0.98 G), 7.1 s per query (under load). Today's rule at 8 bins: 54 found
(2 m: 55), 0 wrong place. True group among the first 1 / 5 / 20 / 100 / 300 / 1,000: 97 / 117 / 128 / 143 / 154 / 162 (2
m: 102 / 117 / 121 / 140 / 151 / 155); not in the list of 100: 61 = vote 23 + verification 3 + ordering 35 (2 m: 64 =
31 + 4 + 30). The wider tolerance moves losses from the vote to the ordering by count.

**2,048 bins per piece** (625 km2, single images, 2.5 m; runs `pc-tune-B12.5km-P5-dircd12k-h25-b2048-*`): true group
among the verified groups 185 (the first 512 bins of the same run: 179); true group among the first 1 / 5 / 20 / 100 /
300 / 1,000 merged hypotheses 101 / 118 / 132 / 152 / 166 / 175 (512 bins: 106 / 125 / 143 / 162 / 167 / 175); not in the
list of 100: 52 = vote 18 + verification 1 + ordering 33 (512 bins: vote 22). The extra bins move about 4 queries out of
the vote loss but push true groups out of the first 100 (more verified wrong groups); 2.84 s against 2.30 s per query.

**Third pass, strips at 3 m** (`c64_q4k_h30_f10n10`, tune, 625 km2, runs `pc-tune-B12.5km-P5-dircd12kq4k-h30-*`):
1.82 G candidates per query before the direction filter (2 m: 576 M), 5.2 s per query. True group among the first 1 /
5 / 20 / 100 / 300 / 1,000: 115 / 132 / 150 / 160 / 168 / 173 (2 m: 119 / 136 / 148 / 162 / 168 / 173); not in the list
of 100: 44 = vote 29 + verification 1 + ordering 14. The wider tolerance does not help the strips at this size.

**Order of the lists by a chance-normalised score** (lead's last check; offline from the stored groups,
`scripts/aerial/pc_order.py`; no ground truth in the score). Per group the chance rate at its place, p = (1 - exp(-rho
pi r^2)) f, from the density rho of the piece's count points within 40 m of the group position (r = 2 m count radius, f
= 2 x 10 / 90 for the direction test), and the query's n count landmarks: `tail` = -log10 P(Binomial(n, p) >= count)
(the first term of the bound per group, without the number of tests and the local term), `z` = (count - n p) /
sqrt(n p). True group among the first 1 / 5 / 20 / 100 / 300 / 1,000 merged hypotheses (tune, single images, dense count):

| Map, run | count (today) | votes | tail | z |
|---|---|---|---|---|
| 625 km2, 2.5 m, 512 bins | 106 / 125 / 143 / 162 / 167 / 175 | 102 / 118 / 133 / 151 / 162 / 170 | **108 / 141 / 162 / 174 / 176 / 177** | 25 / 66 / 129 / 163 / 176 / 177 |
| 625 km2, 2.5 m, 2,048 bins | 101 / 118 / 132 / 152 / 166 / 175 | 102 / 118 / 132 / 150 / 161 / 171 | **85 / 124 / 150 / 172 / 180 / 182** | 10 / 28 / 65 / 141 / 167 / 182 |

| 2,460 km2, 2 m, 512 bins | 102 / 117 / 121 / 140 / 151 / 155 | 81 / 96 / 109 / 123 / 131 / 147 | **69 / 103 / 126 / 152 / 162 / 168** | 9 / 22 / 54 / 111 / 147 / 169 |
| 2,460 km2, 2.5 m, 512 bins | 97 / 117 / 128 / 143 / 154 / 162 | 83 / 101 / 116 / 128 / 136 / 150 | **78 / 106 / 132 / 158 / 166 / 174** | 13 / 34 / 61 / 123 / 149 / 172 |

Reading: the tail order puts 12-20 more true groups into the first 100 (2,460 km2, 2.5 m: 158 against 143) and 11-12
more into the first 300; it loses at the first place (78 against 97), so a decision on the first hypothesis should keep
the count. The z score and the votes are worse. Lists of 1,000 in the tail order for the 2,460 km2 tune runs and their
controls: `results/pc-hyp1000-pc-tune-B24.8km-P5o200-dircd12k[-h25]-g512-s0[-nim]-ordnfa.npz` (field `score` = tail).

## 7c. Report part (the one run with the lead's go)

Variant fixed on tune by the lead: the second pass (direction filter and count 10 deg, dense count set d12k, lookup
tolerance 2 m, 512 bins per piece, 200 m overlap at 2,460 km2; single images `c64_f10n10`, strips `c64_q4k_f10n10`).
Run from commit 468d4d4 (later commits change only the evaluation's file writing and documents):
`bash scripts/aerial/pc_report.sh second 0` (single images, 100 / 625 / 2,460 km2) and
`bash scripts/aerial/pc_report_sizes.sh second 3 "100 625"` and `... second 3 2460` (strips). Controls: 100 km2 a
separate map without the flight area (`-nimmap`), 625 and 2,460 km2 the flight pieces left out (`-nim`). Lists:
`results/pc-hyp[1000]-pc-report-<map>-<variant>-g512-s<0|3>[-nim|-nimmap].npz`; per-query CSVs
`results/pc-report-*.csv`. No choice was made on report results. Every piece read a complete count set.

**Counts of the report part** (`scripts/aerial/pc_report_table.py`; 203 queries; thresholds frozen on tune):

| Query | Map | today's rule (8 bins): found / near / wrong / control answers | scaled bound (128 bins, tune threshold): found / wrong / control | ORACLE: true group in the first 1 / 5 / 20 / 100 / 300 / 1,000 |
|---|---|---|---|---|
| images | 100 km2 | 51 / 0 / 0 / 0 | 70 / **8** / **6** | 87 / 90 / 95 / 97 / 97 / 97 |
| images | 625 km2 | 32 / 0 / 0 / 0 | 63 / **3** / **3** | 66 / 79 / 83 / 90 / 96 / 101 |
| images | 2,460 km2 | 20 / 0 / 0 / 0 | 54 / 0 / 0 | 59 / 76 / 87 / 93 / 97 / 102 |
| strips | 100 km2 | 61 / 0 / 0 / 0 | 94 / **4** / **5** | 111 / 114 / 119 / 128 / 129 / 130 |
| strips | 625 km2 | 29 / 0 / 0 / 0 | 82 / 0 / 0 | 85 / 100 / 105 / 115 / 122 / 130 |
| strips | 2,460 km2 | 20 / 0 / 0 / 0 | 72 / 0 / 0 | 73 / 99 / 104 / 109 / 117 / 120 |

Reading:
- Today's rule keeps 0 wrong place and 0 control answers on the report part at every size.
- **The scaled bound with its tune threshold does not hold on the report part**: 8 wrong places and 6 control answers
  for single images at 100 km2, 3 / 3 at 625 km2, 4 / 5 for strips at 100 km2. The threshold was set on the tune
  control (0 answers of 204); the report part has other places (section 16 of docs/aerial_satellite.md: the report
  part is harder, with another share of chance matches). As a geometry-only decision it is not safe.
- The lists: the image check of the imgcheck agent (frozen thresholds, lead's message) found 94 / 92 / 97 single
  images and 113 / 116 strips of 203 at 100 / 625 / 2,460 km2 and 100 / 625 km2, with 0 wrong place and 0 control
  acceptances; the ORACLE ceiling of a list of 100 is 97 / 90 / 93 and 128 / 115.

## 8. Costs (per km2 of map and per query)

**Cost table** (second pass, report-part runs, medians per query; times measured with other agents on the GPU, the
lowest load of the night):

| Map | Pieces | Landmarks | Map triples after the stop lists | Query | Candidates (before / after the direction filter) | Engine time per query | GPU peak | Host peak |
|---|---|---|---|---|---|---|---|---|
| 100 km2 | 1 | 487,614 | 6,358,169 | images | 33 M / 0.90 M | 0.18 s | 0.83 GB | 1.9 GB |
| 100 km2 | 1 | | | strips (cap 4,096) | 92 M / 2.78 M | 0.26 s | 1.65 GB | 1.9 GB |
| 625 km2 | 25 | 3,035,581 | 39,914,943 | images | 199 M / 5.78 M | 1.35 s | 0.24 GB | 2.1 GB |
| 625 km2 | 25 | | | strips (cap 4,096) | 540 M / 17.5 M | 2.30 s | 0.46 GB | 2.1 GB |
| 2,460 km2 | 100 (200 m overlap) | 11,838,151 | 176,044,704 | images | 909 M / 31.6 M | 5.61 s | 0.29 GB | 2.2 GB |
| 2,460 km2 | 100 (200 m overlap) | | | strips (cap 4,096) | 2,550 M / 98.6 M | 11.2 s | 0.60 GB | 2.2 GB |

Per km2 of map: 4,810 landmarks, 71,600 map triples after the stop lists with overlap (89,400 before), about 1.3 MB of
map on the GPU if all pieces stay resident (18 bytes per triple; 3.2 GB for 2,460 km2), 2.9 MB on disk (32 bytes per
triple before the stop list). Per query and km2: 0.37 M candidates (images; strips with cap 4,096: 1.0 M) before the
direction filter, 2.3 ms (images) and 4.6 ms (strips) of engine time. Piece load (stop list, layout, chance table):
8-9 s per piece of 25 km2; build 2.2 s per piece on one core.

**Map.** 4,810 landmarks and 77,700 map triples per km2 before the stop list (2,460 km2: 11,838,151 landmarks,
191,229,617 triples in 100 pieces; the single block build had 191,229,735, the difference is ties); with 200 m
overlap 89,400 per km2 (220,053,894, +15%). After the stop list (20%) about 64,000 per km2. Disk: 32 bytes per triple
before the stop list (6.1 GB for 2,460 km2, 7.0 GB with overlap). GPU: about 18 bytes per map triple after the stop
list, about 30 MB per piece of 25 km2; all 100 pieces of 2,460 km2 resident would take about 3 GB; in this night the
pieces were loaded in turn (one piece of all queries at a time), 9 s per piece load (stop list, layout, chance table;
under load). Host memory: build 1.4 GB (all 11.8 million landmarks plus one piece), run 2.1 GB.

**Query.** 0.35 million candidates per km2 before the direction filter, about 0.01 million after it. Time per piece of
25 km2 and query (625 km2, central piece, single images, under load: the 2,460 km2 run on the same GPU; synchronised
stage timers, `scripts/aerial/pc_prof.py`): lookup 40 ms (about 9 million candidates), direction filter 5 ms, fit and
votes 2 ms, choose of 512 bins 9 ms, verification of 512 bins in 8 batches about 40 ms (mostly fixed costs per batch:
small kernels, two host waits, the cell mask), direction count of 512 groups 28 ms, local term 3 ms per top group.
Per query at 625 km2 (sum of 25 pieces, median, under load): 3.5 s (images) / 3.9 s (strips) = vote stage (lookup,
filter, votes) 1.05 / 1.10 s + choose 0.22 / 0.24 s + verification 1.06 / 1.16 s + direction counts, local terms and
the running tops 1.15 / 1.37 s (the running tops serve only the global-choose evaluation). With 8 bins the time per
piece would be about 60 ms, two thirds of it the lookup. GPU peak per piece job 0.34 GB with direction, about 1 GB
without (9 million candidates fitted and voted).

**Direction in the lookup key (not built).** The lookup examines all candidates of the 5-number descriptor and the
direction filter then keeps 3% of them (215 M to 6.5 M at 625 km2), so most lookup work is thrown away. The direction
of each corner relative to a side of its own triple (for example the angle between the corner's edge direction and
the direction from the first to the second point, modulo 90 deg) does not depend on the unknown heading, so three such
numbers can join the descriptor: 5 + 3 numbers, the direction tolerance (10 deg, circular modulo 90 deg) as the lookup
radius of those three. In the in-place lookup (`InplaceGrid`, kernels templated on the dimension D) this means D = 8
with stored descriptors (`fmt = 'f32'` or `'fx16'`, 3 more numbers per map triple; `fmt = 'none'` recomputes the
descriptor from the points and has no directions), and the circular wrap handled by testing the probe also shifted by
+-90 deg in the direction numbers near the wrap. The candidates and the lookup time should then fall by about the
filter's share (3%). It is close to, not the same as, the present filter (which compares the directions under the
heading of the candidate's own fit).

**Not-in-map control by omission.** The pieces are independent: the control is the same run with the pieces that
touch the flight box (+-150 m) left out. No other piece holds a landmark of that box (the nearest landmark of another
piece is 1,517 m away at 625 km2 and 3,816 m at 2,460 km2 with overlap), so the other pieces give exactly the results
of a map without the flight area (600 km2 and 2,360 km2 of map). The control hypothesis files are
`results/pc-hyp-<run>-nim.npz`.


## 9. The same method for LiDAR (step 8; not run)

The piece method changes nothing in the matching: a piece is an ordinary map of the engine (map objects, map triples
after the stop list, lookup layout, count grid, chance table), and the query runs the stages of
`TripleBackend.run_compact` on it. What is new is the order of work and the global step:

- **Pieces along the route.** A LiDAR map is a drive, not a square. Cut it into pieces by distance along the route
  (or by squares of the ground plane, which is the same code: `PieceGrid` on x, y): a piece owns the map triples
  whose first object lies in its part, widened by an overlap of one query radius (the LiDAR query reaches about 50-80
  m; the triple span is at most `max_span`), and holds the objects of its part plus that overlap plus the count
  radius. The stop list (`cap_random`) is then computed per piece on the global object ids, as here.
- **Memory.** A piece needs the GPU memory of a small map (about 18 bytes per map triple plus about 91 bytes per
  candidate of the piece). All pieces can stay on the GPU when their sum fits (2,460 km2 of satellite map: about 3 GB);
  otherwise they are loaded in turn. Host memory of the build is one piece.
- **Global step.** The groups of all pieces are pooled, duplicates of the overlap are removed, the decision sees the
  fits of all pieces as its tests (`decide_nfa`, unchanged), or a calibrated rule (section 5).

What must change in `methods/ours_gpu.py` (an option, off by default, so that the LiDAR reference stays the same):
`_load_map_tri` builds one `TripleBackend` per piece (from the engine cache of the whole map, split by the first
object of each triple, as `pc_run.py --split-single` does, or from per-piece caches), with its own count grid and
chance table; `run_backend` loops over the pieces (or over the pieces near a position prior, if one is given) and
concatenates the group arrays (`count`, `votes`, `t`, `R`, `R_pool`, `t_pool`, matches with piece-local object ids
mapped back to global ids); `_decide` takes the chance and the local term from the top group's piece
(`_shift_counts` with that piece's count grid) and the fits summed over pieces. `n_views` (the minimum number of
tests) stays a property of the whole map. Nothing in `core`, `gpu` or `cpu` changes for the piece method itself
(the code of this night is in `aerial/pieces.py` and calls the backend stages; the only kernels it adds are a choose
for more than 64 groups and a per-candidate bin-key pass, both in `aerial/pieces.py`).

## 10. The bound across map sizes, and the three geometry-only rules side by side

**Finding.** The bound of `core/decision.decide_nfa` already counts the fits of all pieces of a query as its tests
(log10 H 6.0 / 6.8 / 7.55 at 100 / 625 / 2,460 km2). The best answers of the not-in-map control are decided by the
local term (32 shifted poses of the top group; binomial term -9 to -13, local term -2.4 to -3.9 in log10), and the
local term has no factor for the number of places tested; so the largest -log10 NFA of a control answer rises with
the map (single images, first pass: 2.43 / 3.3-3.8 / 3.7). Scaling the local term by H / H_ref (H_ref = median fits
of the 100 km2 control; `scripts/aerial/pc_bound.py` on the stored scores, no new run) makes the 100 km2 threshold
hold at 2,460 km2. It is now an option of the engine, `extra['nfa_local_ref_fits']` (off when absent; LiDAR
identity on Glen Shields validation 523 of 523 for both reference methods; docs/boreas_log.md, 2026-11-24).

**The three rules** (thresholds of the 100 km2 control, 0 answers, applied unchanged; `scripts/aerial/pc_rules.py`;
found / wrong place / control answers; tune):

| Pass | Query | Map | today (8 bins): found / wrong / control | gap1 (128 bins) | scaled bound (128 bins) |
|---|---|---|---|---|---|
| first pass (direction) | images | 100 km2 | 86 / 0 / 1 | 88 / 0 / 0 | 94 / 0 / 0 |
| first pass (direction) | images | 625 km2 | 60 / 0 / 0 | 59 / 0 / 0 | 69 / 2 / 3 |
| first pass (direction) | images | 2,460 km2 | 41 / 0 / 0 | 46 / 0 / 0 | 58 / 0 / 0 |
| first pass (direction) | strips | 100 km2 | 77 / 0 / 0 | 102 / 0 / 0 | 90 / 0 / 0 |
| first pass (direction) | strips | 625 km2 | 77 / 0 / 0 | 86 / 0 / 0 | 83 / 0 / 0 |
| first pass (direction) | strips | 2,460 km2 | 64 / 0 / 0 | 69 / 0 / 1 | 72 / 0 / 0 |
| second pass (dense count) | images | 100 km2 | 100 / 0 / 0 | 109 / 1 / 0 | 131 / 0 / 0 |
| second pass (dense count) | images | 625 km2 | 68 / 0 / 0 | 73 / 0 / 3 | 107 / 0 / 1 |
| second pass (dense count) | images | 2,460 km2 | 55 / 0 / 0 | 67 / 1 / 1 | 93 / 0 / 0 |
| second pass (dense count, query cap 4,096) | strips | 100 km2 | 105 / 0 / 0 | 126 / 0 / 0 | 137 / 0 / 0 |
| second pass (dense count, query cap 4,096) | strips | 625 km2 | 58 / 0 / 0 | 83 / 1 / 3 | 120 / 1 / 1 |
| third pass (dense count, tolerance 2.5 m) | images | 100 km2 | 106 / 0 / 0 | 101 / 0 / 0 | 136 / 0 / 0 |
| third pass (dense count, tolerance 2.5 m) | images | 625 km2 | 73 / 0 / 0 | 54 / 0 / 1 | 108 / 1 / 1 |
| third pass (dense count, tolerance 2.5 m) | images | 2,460 km2 | 54 / 0 / 0 | 42 / 0 / 1 | 94 / 0 / 0 |
| third pass (dense count, cap 4,096, tolerance 3 m) | strips | 100 km2 | 119 / 0 / 0 | 132 / 0 / 0 | 138 / 0 / 0 |
| third pass (dense count, cap 4,096, tolerance 3 m) | strips | 625 km2 | 44 / 0 / 0 | 73 / 2 / 6 | 113 / 0 / 0 |

Thresholds: thresholds of h5000_single_dir_b512, strip 0: gap1 > 6, scaled bound -log10 NFA > 2.36, H_ref = 976342 fits; thresholds of h5000_single_dir_b512, strip 3: gap1 > 8, scaled bound -log10 NFA > 2.36, H_ref = 786657 fits; thresholds of h5000_single_dircd12k_b512, strip 0: gap1 > 12, scaled bound -log10 NFA > 1.58, H_ref = 976342 fits; thresholds of h5000_single_dircd12kq4k_b512, strip 3: gap1 > 13, scaled bound -log10 NFA > 1.03, H_ref = 2996216 fits; thresholds of h5000_single_dircd12k_h25_b512, strip 0: gap1 > 16, scaled bound -log10 NFA > 1.67, H_ref = 1844096 fits; thresholds of h5000_single_dircd12kq4k_h30_b512, strip 3: gap1 > 13, scaled bound -log10 NFA > 1.78, H_ref = 9132690 fits.

Reading:
- The scaled bound finds the most in every row with the dense count: single images 131 / 107 / 93 at 100 / 625 /
  2,460 km2 (today's rule at 8 bins: 100 / 68 / 55), 0 wrong place, control answers 0 / 1 / 0. Strips at 625 km2: 120
  (1 wrong place, 1 control answer).
- First pass: the scaled bound holds at 2,460 km2 (0 / 0) but gives 3 control answers at 625 km2 for single images.
- gap1 is close to today's rule for the first pass and holds there (except 1 control answer for strips at 2,460 km2);
  with the dense count its threshold does not hold (1-3 control answers).
- The strips at 2,460 km2 of the second pass were not run on tune (dropped by the lead).
- Third pass (wider tolerance; thresholds of its own 100 km2 control at the same tolerance): the scaled bound finds 136
  / 108 / 94 single images (control answers 0 / 1 / 0) and 138 / 113 strips at 100 / 625 km2.
- **These are tune numbers. On the report part the scaled bound's tune threshold failed** (section 7c): the table shows
  how the rules scale with the map, not a safe geometry-only decision.

## 10b. Figures (`data/work/demos/aerial/fig/night/`, `scripts/aerial/pc_plots.py`)

- `pc_found_area.png`: found on tune against map area, single images and strips: frozen cap, cap 64 M, the one-piece
  run without direction, pieces with direction (today's rule, 8 bins), the scaled bound at 128 bins (first and second
  pass), and the ORACLE ceiling of an image check (true group among the 100 merged hypotheses).
- `pc_counts_area.png`: ORACLE count of the fit started from the true pose and the best count of a wrong group (median,
  quartile band), first pass, 512 bins.
- `pc_time_area.png`: engine time per query (median, under load) and candidates per query against map area.

## 11. Commands

From the worktree root; `M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"`; every GPU run goes through
`/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared`.

    bash scripts/aerial/pc_runs.sh single5 | dir5 | decide5 | overlap5 | build24     # 100 km2 checks, 2,460 km2 build
    $M scripts/aerial/pc_run.py --tag build24o --half 24800 --size 5000 --overlap 200 --build-only   # overlapping pieces
    $M scripts/aerial/pc_check_union.py --half 5000                                    # union of the piece triples
    bash scripts/aerial/pc_runs.sh dir12                                               # 625 km2, direction (2 m, 1.5 m)
    bash scripts/aerial/pc_runs.sh dir24                                               # 2,460 km2, direction (first pass)
    bash scripts/aerial/pc_chain_cd12k.sh                                              # second pass (dense count)
    bash scripts/aerial/pc_chain_rest.sh                                               # 2,048 bins, runs without direction
    bash scripts/aerial/pc_evaluate.sh <tag> <run-id prefix>                           # CSVs, lists, decision, table
    CAL=pc-decide-h5000_single_dircd12k_b512 bash scripts/aerial/pc_decide_steps.sh <tag> <run-id prefix>
    $M scripts/aerial/pc_decide.py --tag h5000_single_dir_b512 --control-tag h5000_single_dir_b512_nim
    $M scripts/aerial/pc_bound.py --calib pc-decide-h5000_single_dir_b512 --apply pc-decide-h24800_p5o200_dir_b512
    $M scripts/aerial/pc_rules.py; $M scripts/aerial/pc_lists.py <run ids>; $M scripts/aerial/pc_plots.py
    $M scripts/aerial/pc_votes.py --half 5000 --out pc-votes-B5km-dir                 # weighted votes (dropped)
    $M scripts/aerial/pc_prof.py --half 12500 --piece 12 --config configs/aerial/ft/c64_f10n10.toml \
        --map-dir harris05_d5k_ow4 --qvariant d_harris05_d5k_ow4_z19                   # stage times
    bash scripts/limits/runs.sh gs-validation:pc-id-gs-val:limits/limits_gs.toml:ours_gpu_tri_comb,v3_quat_nb_q8
    $M scripts/limits/compare.py pc-id-gs-val:ours_gpu_tri_comb ref2-gpu-gs-val:ours_gpu_tri_comb
    bash scripts/aerial/pc_calib_tol.sh                                                # 100 km2 controls at 2.5 m / 3 m
    bash scripts/aerial/pc_chain_ahead.sh; bash scripts/aerial/pc_chain_last.sh        # third pass (2.5 m, 3 m, 2,048 bins)
    $M scripts/aerial/pc_check_count.py --tag <tag> --strip <0|3>                       # complete count sets
    # REPORT PART (run once with the lead's go, from commit 468d4d4):
    bash scripts/aerial/pc_report.sh second 0                                          # single images, 3 map sizes
    bash scripts/aerial/pc_report_sizes.sh second 3 "100 625"; bash scripts/aerial/pc_report_sizes.sh second 3 2460
    bash scripts/aerial/pc_report_scores.sh 0; bash scripts/aerial/pc_report_scores.sh 3   # decision scores
    $M scripts/aerial/pc_report_table.py                                               # report-part counts

## 12. What does not work, what was not done, open decisions

What does not work (measured):
- **Weighted votes** (n(q)^-a, occupancy^-a) and **finer vote cells** (2.5 m, 5.6 deg): the true bin ranks lower in
  every variant (section 3).
- **Today's rule with more verified bins**: the true group is first more often, but the best wrong count rises with the
  number of verified groups and the ratio rule (1.5) refuses more (section 5); at 2,460 km2, 512 bins per piece find
  21 / 43 against 41 / 64 at 8 bins.
- **The bound with an unchanged threshold** across map sizes: its control answers grow with the map (6-23 at 2,460 km2
  with the 100 km2 threshold), because the local term has no factor for the number of places (section 10).
- **The scaled bound as a geometry-only decision**: it scales across map sizes on tune, but its tune threshold gives
  8 wrong places and 6 control answers on the report part (single images, 100 km2; section 7c). A threshold from 204
  tune control queries does not carry to other places.
- **Gumbel fit to the piece maxima** and the exponential tail of the other groups: below gap1 and the bound in every
  row (sections 5 and 6).
- The vote is the largest loss for the lists: 29-31 single images and 41-48 strips of 204 have no true bin among the 512
  verified bins of any piece at 625 and 2,460 km2.

Not done:
- The direction in the lookup key (described in section 8, not built).
- Longer strips (15 and 31 images): the run file exists (`scripts/aerial/pc_chain_strips.sh`), not run (GPU time went to
  the second pass and the report part).
- The runs without direction at 625 and 2,460 km2 (`scripts/aerial/pc_chain_nodir.sh`): not run (lowest priority).
- The tune strips of the second pass at 2,460 km2 (D3) and the strips at 3 m at 2,460 km2 (D5d): dropped by the lead.
- 2,048 bins per piece at 2,460 km2: dropped; the check at 625 km2 with 2.5 m is in section 7b.
- LiDAR joint map `ref2-cross-all5bu` in pieces (step 8 of the brief): not run; section 9 describes the change.
- Timing without load: every time of this night was measured while other agents used the GPU.

Open decisions for the user:
- The decision: on the report part only today's rule (geometry only) and the image check (other agent, on the lists
  of this night) kept 0 wrong place; the scaled bound did not. The option `nfa_local_ref_fits` stays off by default;
  whether the local term should count the places tested is a question of the engine's bound that the report part does
  not settle (its failure there is the threshold, not the scaling, which held on tune at 2,460 km2).
- Bins per piece: 8 for today's rule; 128 for the calibrated rules; 512 for the lists of the image check.
- Piece size and overlap: 5 km pieces with 200 m overlap (+15% triples) were used; smaller pieces would make the chance
  sample of the piece maxima larger, larger pieces would cost fewer loads.

## 13. Variant 2 of the report part (declared by the lead before any run, 2026-11-24)

Variant 2 = the reported variant (section 7c) with (i) the hypothesis lists ordered by the binomial tail at each group's
place (`scripts/aerial/pc_order.py`, section 7b) and (ii) for single images the lookup tolerance 2.5 m
(`c64_h25_f10n10`). Run from commit 9134db5 (`bash scripts/aerial/pc_report_sizes.sh v2 0 "100 625 2460"`; the method
code is the one of 468d4d4).

Lead's decision, 03:40, made before any report number of variant 2 existed: "the strips use the tail order in variant
2. Reason: on the variant's own setup (625 km2, dense count, cap 4,096) it wins at N = 100 and 300; the 2,460 km2 row
comes from the first pass without the dense count set and is not the variant. The headline list length of variant 2 is
N = 300 for single images and strips (where the tail order wins in every tune row); N = 100 and 1,000 are reported
next to it."

Tune numbers behind it (true group among the first 1 / 5 / 20 / 100 / 300 / 1,000, strips): 625 km2, second pass,
count 119 / 136 / 148 / 162 / 168 / 173, tail 76 / 122 / 154 / 170 / 172 / 174; 2,460 km2, first pass (direction only,
cap 1,024), count 115 / 121 / 126 / 135 / 138 / 145, tail 55 / 84 / 111 / 132 / 147 / 150.

Files of variant 2 (`data/work/demos/aerial/results/`; lists of 1,000; tail order = headline, count order = comparison;
written without evaluation; technical checks: same frames and number of hypotheses as the count-order lists, sorted by
the field `score`, every piece read a complete count set):
- single images, 2.5 m: `pc-hyp1000-pc-report-<B5km-single|B12.5km-P5|B24.8km-P5o200>-dircd12k-h25-g512-s0[-nim|-nimmap... ]-ordnfa.npz`
  (count order: the same names without `-ordnfa`; the 100 km2 control map has `-nimmap` after the variant name);
- strips (2 m, cap 4,096) and the single images of the reported variant (2 m), rewritten offline in the tail order
  (`scripts/aerial/pc_order_report.sh`): `pc-hyp1000-pc-report-<map>-dircd12kq4k-g512-s3[-nim]-ordnfa.npz` and
  `pc-hyp1000-pc-report-<map>-dircd12k-g512-s0[-nim]-ordnfa.npz`.

Geometry only, variant 2 report run (single images, 2.5 m, today's rule at 8 bins per piece; 203 queries): found 47 /
28 / 21 at 100 / 625 / 2,460 km2, 0 wrong place, 0 control answers (2 m: 51 / 32 / 20). The lists are scored by the
imgcheck agent with its frozen thresholds; this document does not evaluate them.
