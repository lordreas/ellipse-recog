# The vote over all candidates of a large satellite map, in pieces (night 2026-11-23 to 2026-11-24)

Agent "pieces" (brief `data/work/demos/_status/brief_pieces.md`). Tune part only (204 queries; single images and
strips of 7). Run ids `pc-...`; per-query files in `data/work/demos/aerial/results/`. All times were measured while
other agents used the GPU ("under load"). ORACLE = a number that uses the ground truth (evaluation and diagnosis
only; it never enters a step of the method).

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
  skipped), computed on the half-cell lattice on the GPU (`choose_lattice`; the same bins as the kernel in all 1,280
  checked piece-queries). Order of equal votes: the engine takes `torch.topk` (order of ties not specified); `stable`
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

(sections 4 to 9 follow below)
