# How the satellite piece pipeline scales with the map size (agent "scaling", 2026-11-26)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Branch `worktree-agent-aaf354bbb50b310f7` (from `satellite-recog` at deb86c4). Tune part only (204 single images);
no file of the held-out ("report") part was run or read. ORACLE = a number that uses the ground truth (evaluation
and diagnosis only). The variant is the current best one (`docs/scale_plan.md` 10.21-10.24): triples with 12 query
neighbours (at most 4,096 query triples), lookup tolerance 2.5 m, the three edge directions in the lookup key and the
direction test (10 deg), stop list 20%, pieces of 5 km with 200 m overlap, 512 bins verified per piece with the count
on the dense corner set, the merged list in tail order, the second geometric check of the best 300
(`aerial/check2.py`) and the decision without images (`scripts/aerial/ni_decide.py`). Config
`configs/aerial/standard/single.toml`. No file under `src/` was changed.

## 0. Summary

**Formulas** (section 2.1; A map area, T = 71,600 A map triples, Q query triples, P = A / 25 km2 pieces, B = 512
bins per piece, N = 300 hypotheses). Every stage of the vote and of the verification is linear in A: lookup
P R 32 log(cells) + p_e R T entries read, direction test p_k R T, fit and vote p_v R T log, choice of bins P B^2,
verification and dense count P B. The query side (query triples, descriptors) does not depend on A but is repeated
for every piece (P times). The merge of the pieces is almost flat (it stops at 1,000 hypotheses), the second check
(N) and the decision are constant.

**Measured exponents** (log-log slope against A from 25 to 2,460 km2, nested maps of 1 to 100 pieces; medians of
204 queries for counts, of 51 queries for times; GPU under the exclusive lock, processor load 0.75-8.5):

| Quantity per query | 25 km2 | 2,460 km2 | Slope | Line: per km2 |
|---|---|---|---|---|
| map triples | 1.85 M | 176 M | 0.99 | 71,600 |
| map entries read by the lookup | 86 M | 8.0 G | 0.99 | 3.25 M |
| candidates of the lookup (radius and direction key) | 6.5 M | 660 M | 1.01 | 271,000 |
| candidates after the direction test (voting) | 1.3 M | 146 M | 1.04 | 60,000 |
| occupied vote bins (both grids) | 2.0 M | 208 M | 1.03 | 86,000 |
| bins verified | 512 | 51,200 | 1.00 | 20.8 |
| time, total (minimum of 3 runs) | 28 ms | 3.06 s | 1.02 | 1.25 ms |
| time of the unchanged `run_piece` | 29 ms | 3.12 s | 1.02 | 1.27 ms |
| piece load (one pass over the map) | 7.0 s | 765 s | 1.02 | 0.31 s |
| GPU memory of the map (all pieces resident) | 0.16 GB | 15.2 GB | 0.99 | 6.2 MB |
| second check, per hypothesis (one thread) | 2.94 ms | 2.99 ms | 0.00 | - |

Time per stage at 2,460 km2 (sum over the 100 pieces, minimum of 3 runs, median query): verification 0.86 s (28%),
decision terms of today's rule 0.61 s (20%), lookup 0.42 s (14%), dense count 0.35 s (11%), query side 0.29 s (10%),
direction test 0.16 s, choice of bins 0.14 s, fit and vote 0.13 s, member lists 0.06 s. Every stage has a slope of
0.99-1.03 (decision terms 1.11, because the flight piece is cheaper than the others; 1.03 from 4 to 100 pieces).

**Is anything super-linear or reallocated?** No stage grows faster than the map. The slopes above 1.0 (up to 1.04)
come from the map, not from the code: the outer pieces have a little more candidates per km2 than the inner ones, and
the second half of the pieces was timed with a processor load of 4-8 from other agents (+1.9 ms per piece-query,
section 3.2). No buffer of the query path grows with the map: the pieces are processed one after the other and every
buffer is sized by the candidates of one piece (section 3.1). The PyTorch allocator reserved new memory inside 772 of
20,400 piece-queries (3.8%, median 84 MB; it keeps what it reserved until the next piece is loaded), and its reserved
memory reaches 1.8 GB per piece (median; 5.9 GB at most) for an allocated peak of 0.15 GB (0.67 GB at most): the
cache, not the method, sets the GPU memory of a run. The member and regroup tables were enlarged and the batch run
again 25 and 174 times (in 170 of the 20,400 piece-queries); CuPy allocates nothing. The cost of a piece-query is
mostly fixed: 21 ms + 0.043 ms per million entries read + 1.7 ms per million voting candidates + 4.1 ms per million
candidates in the regroup list (R2 0.87): about two thirds of the 30 ms of a piece are costs per piece (kernel
launches, host waits, the query triples made on the host, the verification batches, the decision terms), not work
per candidate.

**S3: the verification work must grow with the map.** The true bin's rank inside its own piece does not depend on the
map: the true bin is among the first 26 / 193 / 1,909 chosen bins of its piece for 90 / 95 / 100% of the 196 queries
that have it among 2,048 (512 per piece keep 191 of 204; the verification then finds the true place for 187). Over the
whole map the bins with more votes grow with the area: with one global list sorted by votes, 90 / 95% of the queries
need 26 / 193 bins at 25 km2 and 7,134 / 29,274 at 2,460 km2 (per piece: 2,600 / 19,300 in all). In the merged list
the true place is in the best 300 for all 187 up to 625 km2, for 186 at 1,225 km2 and for 179 at 2,460 km2; the list
length that holds it for 95% of the 187 is 9 / 33 / 95 / 187 at 400 / 625 / 1,225 / 2,460 km2 (about linear in A).
The evidence of the true place does not grow with the map, its chance competitors do. A Poisson model of the chance
votes is wrong by 30 orders of magnitude: chance bins come in clumps (a chance coincidence of a few corners is shared
by many triples), the measured tail falls only as about exp(-0.6 v) (a piece of 25 km2 has 423 bins with 10 or more
votes, Poisson says 0.001).

**S4: ranked avenues** (numbers at 2,460 km2, tune part; details in section 5):

1. **Fewer bins per piece (new): 128 or 256 instead of 512.** The true bin's rank in its piece does not change with the
   map, but every verified chance group competes in the merged list. With 128 bins per piece the true place is in the
   best 300 for 182 of 204 at every size (512 bins: 187 up to 625 km2, 179 at 2,460 km2) and first for 112 (97); the
   decision without images finds 179 (union, later view allowed; 512 bins: 177) and 144 by one view (139), with 256
   bins 181 and 141; 0 wrong place and 0 control acceptances in all. Verification and dense count cost a quarter
   (128) or half (256): with 128, measured on 6 pieces, verification 2.1-3.0 ms per piece against 7.5-11.0, dense
   count 1.1-1.2 against 3.3, choice 1.0 against 1.3: 0.84 s less per query (28%) at 2,460 km2. Still linear in A.
   Chosen on the tune part (not held out).
2. **Leave out what the declared variant does not read** (exact): the decision terms of today's rule (0.61 s per query,
   20%) and the chance table of every piece (73% of the piece load).
3. **Make the query side once per query** (exact): 0.29 s (10%) at 2,460 km2; measured on 25 resident pieces (697
   against 769 ms per query).
4. **Keep the pieces resident** (exact): no load per query, the GPU stages are as fast as with one piece; 6.2 MB per km2
   (15.2 GB at 2,460 km2; 3.3 MB per km2 possible).
5. **Verification of all pieces in one call** (not built): up to 0.57 s per query if each candidate is still tested
   against at most 64 groups; the existing option of 255 groups per batch is slower (regroup 4 times).
6. Dropped: one global list of K bins (equal at K = 16,384 at 2,460 km2, but K must grow with the map and 128 bins per
   piece do better with less), query triples by rarity with a budget (the true triples are the common ones; a budget of 20 M candidates at 2,460 km2 loses the true bin of 37 of 191 queries in its own piece and makes the vote only 1.8 times faster),
   a coarse selection of pieces by their best bin (118 of 187 in the best 300 with 16 of 100 pieces), more bits in the
   key (7 times fewer candidates but 10-25% fewer true places, existing studies).

Ranks 1-3 together: about 1.3 s per query at 2,460 km2 instead of 3.06 s (estimate from measured stages), still
linear in A (about 0.5 ms per km2). No avenue makes the vote independent of the map at the same results: the
evidence of the true place is fixed and its chance competitors grow with the area (S3). A cost that does not grow with
the map needs more evidence per query (strips, sequences) or a bound on the searched area (a position prior).

**Recall and false answers per map size** (section 8, follow-up of 2026-11-26; 512 bins per piece, 25 to 2,460 km2,
of 204): recall@1 after the vote and count 87% to 48%; recall@1 after the second check 91% to 87%; the causal decision
(one view, or two earlier views) with the frozen threshold finds 83% to 80%, with a threshold fitted on the control of
each size 89% to 80%; 0 wrong place and 0 answers on the not-in-map control at every size and in every rule (95% upper
bound 1.5%); precision 98.8-98.9% (the other answers are the right place with a heading error just above 5 deg).

## 1. Set-up of the measurement

- **Nested maps.** Squares of 1, 4, 9, 16, 25, 49 and 100 pieces of the stored 2,460 km2 map (pieces
  `big_d_harris05_d5k_z19_h24800_s5000_m400_af3cef3977e6_o200`) around piece 44: 25, 100, 225, 400, 625, 1,225 and
  2,460 km2 (`scripts/aerial/sc_global.nested`). All 204 tune queries have their true place in piece 44. The pieces are
  independent, so the cost of a map of P pieces is the sum over its pieces; one pass over the 100 pieces gives every
  size. The nested maps keep the 200 m overlap and the stop lists of the 2,460 km2 pieces (they are not the 100 and
  625 km2 maps of earlier runs).
- **Run** (`scripts/aerial/sc_run.py`, tag `sc-time`): each piece is loaded (timed by part) and every tune query runs
  on it with a synchronising timer after each stage. Pass A: all 204 queries once (counts, ORACLE numbers, vote
  histograms). Pass B: every 4th query (51) twice more, so these have 3 timed runs. Pass C: the same 51 with the
  unchanged `pieces.run_piece` (its own total time, without the extra synchronisations: 3.12 s against 3.06 s at 2,460
  km2, so the timers cost about 2%). The stages are those of `pieces.run_piece`, copied with more timers.
- **Identity checks:** the verified groups (bin keys, counts and votes of all 512 groups) equal the stored tune run
  `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` in 20,400 of 20,400 piece-queries; the merged list of 1,000 (tail
  order) built from them equals the stored list `pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa` in 204 of 204 queries and its
  control (`-nim`) in 204 of 204; the decision chain run again on the stored lists gives 139 (one view) and 163 / 177
  found (union, earlier views only / later view allowed), 2 near, 0 wrong, 0 control (`results/ni-sc-refcheck-*`), as
  `docs/sat_noimg_report.md` section 2.
- **Load.** GPU: RTX 5090, exclusive lock for every timed job (no other process on the GPU during a timed job; the
  display uses 2.6 GB). Processor: 16 threads. Load average at the start of each piece (stored in its file): 0.75-2.5
  for the 50 pieces nearest the flight area, 4-8.5 for the other 50 (other agents' processor jobs). Before its third
  job of 25 pieces the run waited about 18 minutes for the lock (another agent's shared GPU job).
- **Times reported:** per query the sum over the pieces of the map. "min" / "median" = the sum over the pieces of the
  per-piece minimum / median of the 3 runs; then the median over the 51 queries. Only the method is timed: the ORACLE
  numbers and the extra counts are computed after the timers stop. The piece load is reported apart.

## 2. S1: operation counts and measured exponents

### 2.1 Formulas

Symbols: A map area (km2); P = A / 25 km2 pieces; T = tau A map triples after the stop list (tau = 71,600 per km2
with the 200 m overlap; 89,400 before the stop list); Q query triples (median 2,641; cap 4,096); R good probes (the
orderings within the slack; median 3,256 = 1.23 Q); B = 512 bins verified per piece; N = 300 hypotheses checked;
n_c corners of the query in the dense count set (median 173); p_e, p_k, p_v the shares of all (probe, map triple)
pairs that the lookup reads, keeps (radius and direction key) and that pass the direction test (measured at 25 km2:
1.4e-2, 1.1e-3, 2.2e-4: the lookup reads 13 entries for each candidate it keeps; the direction test keeps 20%).

| Stage | Operations per query (current code) | Grows with A? |
|---|---|---|
| query triples (12 neighbours, on the host) | O(n log n + Q) per piece, so P times | only because it is repeated per piece |
| descriptors, direction ranges of the probes | O(6 Q) per piece | same |
| lookup | P R 2^5 log2(cells of a piece) (search of the cells) + p_e R T (entries read) | linear |
| direction test | p_k R T | linear |
| fit and vote | 2 p_v R T log(p_v R T / P) (sort of the bin keys, per piece and grid) | linear (times the log of a piece) |
| choice of bins | P (U_p + (8 B)^2 / 2): top 4 B of the U_p bins of each grid, the near-pair test on the lattice | linear |
| member lists | p_v R T log B | linear |
| verification | P ceil(B / 64) batches (fixed cost each) + members + regroup list (candidates within reach of a group) | linear |
| dense count | P B n_c 4 K (K: most count points in a 4 m cell of the piece) | linear |
| decision terms (today's rule only; not read by the tail order) | P (4 + up to 32 running tops) x 32 shifts x n_c 4 K | linear |
| tail score of every group | P B log(count points of a piece) | linear |
| merge of the pieces, tail order | sort of P B groups + greedy merge until 1,000 are kept | almost flat (measured 30-31 ms from 4 to 100 pieces) |
| second check | N (n_c log + local corners) | no (measured) |
| decision | O(1) per query (two views: one partner) | no |
| map load, per piece | read, directions, count set, stop list, layout, key, chance table, count grid | P times (in turn), or once (resident) |

### 2.2 Counts and times per map size

Per query, median of the 204 queries (counts) and of the 51 timed queries (times, minimum of 3 runs, ms); files
`results/sc-s1-queries.csv` (one row per map size and query), `results/sc-s1-maps.csv` (one row per map size),
`results/sc-s1-fits.csv` (slope and line of every quantity).

| Map | km2 | Map triples | Entries read | Candidates kept | Voting | Bins | Verified | Regroup list | Query side | Lookup | Direction test | Fit and vote | Choice | Member lists | Verification | Dense count | Decision terms | Total | `run_piece` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 piece | 25 | 1.85 M | 86 M | 6.5 M | 1.3 M | 2.0 M | 512 | 1.2 M | 2.8 | 4.4 | 1.5 | 1.2 | 1.3 | 0.6 | 8.9 | 3.3 | 3.5 | 28 | 29 |
| 4 | 100 | 7.4 M | 340 M | 25 M | 4.6 M | 7.2 M | 2,048 | 3.7 M | 11 | 18 | 5.8 | 4.6 | 5.2 | 2.1 | 32 | 13 | 22 | 113 | 115 |
| 9 | 225 | 16.7 M | 753 M | 57 M | 11.4 M | 17 M | 4,608 | 9.3 M | 25 | 39 | 13 | 11 | 12 | 5.0 | 76 | 30 | 54 | 262 | 266 |
| 16 | 400 | 29.9 M | 1.32 G | 94 M | 18.0 M | 28 M | 8,192 | 14 M | 45 | 68 | 22 | 18 | 21 | 8.2 | 126 | 52 | 95 | 455 | 461 |
| 25 | 625 | 46.1 M | 2.08 G | 164 M | 35.4 M | 52 M | 12,800 | 27 M | 70 | 108 | 39 | 32 | 33 | 15 | 210 | 81 | 149 | 739 | 748 |
| 49 | 1,225 | 89.8 M | 4.07 G | 333 M | 74.6 M | 106 M | 25,088 | 55 M | 139 | 212 | 78 | 68 | 65 | 31 | 422 | 161 | 297 | 1,483 | 1,499 |
| 100 | 2,460 | 176 M | 8.00 G | 660 M | 146 M | 208 M | 51,200 | 107 M | 292 | 420 | 156 | 133 | 139 | 62 | 864 | 347 | 610 | 3,058 | 3,119 |

Plots: `fig/scaling/s1_counts.png` (counts against A), `fig/scaling/s1_times.png` (time per stage against A).

Reading:
- Every count and every stage time is linear in the area (slope 0.99-1.04; R2 of the line 0.998 or more). The time
  per km2 and query is 1.25 ms; per piece of 25 km2 about 30 ms.
- What the declared variant does not use: the decision terms (local terms and running tops of today's rule, 20% of
  the time) and the chance table of every piece (73% of the piece load, section 2.3) serve only today's geometry
  rule. The tail order reads the count, the votes and the density of the count set around a group
  (`scripts/aerial/pc_order.py`); it does not read them. Dropping both changes no list (by construction).
- The query side (query triples with 12 neighbours made on the host, descriptors, direction ranges, upload of the
  count corners) does not depend on the map but is made again on every piece: 2.9 ms per piece, 10% of the time.
- The second check does not depend on the map (`scripts/aerial/sc_check2_time.py`, `results/sc-check2-time.csv`): the
  same 122 hypotheses (those of the stored lists of every 8th query that lie inside the 25 km2 box) checked on the
  dense corner map cut to 25 / 100 / 625 / 2,460 km2 take 2.94 / 2.96 / 2.92 / 2.99 ms (median, one thread); the
  corner map holds 9 / 38 / 234 / 915 MB on the host and loads in 1.8 / 2.3 / 4.2 / 4.6 s. The merge of the pieces
  takes 30-31 ms per query from 4 to 100 pieces (8 ms with one piece; section 4.2).

### 2.3 Piece load, resident against loaded in turn

Load of one piece (mean over the 100 pieces): chance table 5.56 s (73%), count set read from the corner chunks 0.68 s,
stop list 0.68 s, map directions from the chunks 0.55 s, layout and key 0.09 s, piece file 0.05 s, count grid 0.03 s:
7.65 s in all (765 s for the 2,460 km2 map; the chance table took 8 s per piece under a processor load of 6).

- **Loaded in turn** (as the runs so far: one piece, all queries, next piece): the load is paid once per pass over the
  map and shared by the queries of the pass. One query alone would pay 765 s (2.1 s without the chance table: 210 s).
  Host memory of the run 1.8-2.1 GB at every map size (one piece at a time); GPU memory one piece (0.15 GB) plus the
  working memory (section 3.2).
- **Resident**: the queries pay no load; the GPU holds all pieces: 6.2 MB per km2 (15.2 GB at 2,460 km2; section 3.3).

**Measured with 25 pieces resident** (the 625 km2 map; `scripts/aerial/sc_resident.py`, `results/sc-s1-resident.csv`;
the 51 timed queries, each through all 25 pieces, 3 runs; processor load 4-7.7): GPU 3.71 GB for the 25 pieces (148
MB per piece; the cache of PyTorch then reserves 5.7 GB). Time per query, sum of the per-piece minima: 769 ms resident
against 739 ms loaded in turn for the same pieces and queries (timed at load below 2.5); per stage the GPU stages
agree within 1% (lookup 108.8 / 108.3 ms, regroup 87.5 / 87.3), the host-side stages are 3-12% slower under the
higher load (query triples, choice, dense count, decision terms). The wall time per query is 805 ms: 36 ms (1.4 ms per
piece) of Python between the pieces. So keeping the pieces resident removes the load and changes nothing else; no
effect of many resident pieces on the GPU stages was seen.

## 3. S2: memory, allocation, latency

### 3.1 The vote space and the buffers of the query path

**How the vote space is stored.** As the documents say: no hash table and no dense array of bins. Per grid, every
voting candidate gets its bin key (64 bits: grid, x, y, z, heading) in one array (8 bytes per candidate, `s2_bins`),
the keys are sorted (`torch.sort`), run starts are flagged and prefix-summed, and the occupied bins are written as
(unique key, run length = votes) (`s2_scatter`, `s2_votes`). The memory is about 50 bytes per voting candidate at the
peak (key 8, sorted keys 8 and the sort's indices 8 plus its scratch, flags 4, prefix sum 8), for one grid at a time;
the bins of both grids stay (16 bytes per occupied bin). A twin (the same query triple and map triple in another
ordering, same bin) gets the sentinel key, so a run counts distinct pairs. Hash tables are used only for the members
of the verified bins (sized by the members, not by the candidates).

**Buffers of the query path** (all through the PyTorch caching allocator; the CuPy kernels run on PyTorch tensors and
CuPy allocates nothing: its pool holds 0 bytes after the resident runs):

| Buffer | Size | Grows with |
|---|---|---|
| pinned host buffer of the query points (`TripleBackend.upload`) | doubles when a query has more points | the largest query; one per piece object, so a piece loaded in turn allocates it again |
| query triples (`_host_pool`, 12 neighbours) | 4,096 x 3 int32, made on the host for every piece | nothing (cap) |
| descriptors, good flags, direction ranges | 6 x 4,096 probes x (40 + 1 + 12) bytes | nothing (cap) |
| lookup counts and prefix sums | 32 x 6 x 4,096 x (4 + 8) bytes = 9.4 MB | nothing (cap) |
| lookup output | 8 bytes per candidate kept by the lookup | the candidates of the piece (6.5 M in the flight piece: 52 MB) |
| direction test | 1 byte per kept candidate, then 8 bytes per voting candidate | the candidates of the piece |
| bin keys, sort, run lengths | about 50 bytes per voting candidate, one grid at a time | the candidates of the piece |
| choice of bins | top 4 B of each grid; the near-pair test of 8 B x 8 B bins in blocks of 1,024 rows (about 20 MB of temporaries) | B |
| member lists | bin keys of both grids (16 bytes) and the first map object (4 bytes) per voting candidate | the candidates of the piece |
| member and regroup hash tables | 3 x capacity entries, capacity = min(list, 2,048); a batch whose members exceed 3 x 2,048 runs again with a table for all of them (25 + 174 times in 20,400 piece-queries) | the members of the batch |
| dense count | per chunk of 128 groups: 128 x n_c x 4 K entries (K = most count points in a 4 m cell of the piece) | n_c and K |

None of these depends on the map size when the pieces are processed one after the other: the largest buffers follow
the candidates of one piece, which follow the map density, not the map area. Measured working memory (allocated peak
during a piece-query minus before it): median 149 MB, 99th percentile 424 MB, largest 669 MB; 77 MB per million
voting candidates + 59 MB. The PyTorch cache is much larger than this peak: its reserved memory grows inside 3.8% of
the piece-queries (median step 84 MB, 96 of the 772 steps in the first query of a piece) and reaches 1.8 GB per piece
(median over the pieces; 5.9 GB at most, the cap of the run was 6 GB); `torch.cuda.empty_cache()` runs only at the
load of a piece. On a device with little memory the cache, not the method, would set the limit
(`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or fixed buffers sized by a candidate cap; not tested here).

### 3.2 Time per piece-query, first call, outliers

`results/sc-s2-piecequeries.csv` (one row per piece, query and run), `results/sc-s2-pieces.csv`; plot
`fig/scaling/s2_time_vs_candidates.png`.

- **Model** (pass A, 20,400 piece-queries, least squares): time = 21.2 ms + 0.043 ms per million entries read +
  1.71 ms per million voting candidates + 4.08 ms per million candidates in the regroup lists (R2 0.87). With the
  median piece (80 M entries, 1.45 M voting, 1.07 M in the regroup lists) that is 21 + 10 ms: two thirds of a
  piece's time do not depend on its candidates. Fixed part by stage: decision terms 6.3 ms, dense count 3.7, verification
  5.7 (members 1.5, the host step that selects the regroup candidates 2.1, regroup 0.8, final fits 1.3), query side 2.4,
  choice of bins 1.4, lookup 1.3, the rest under 0.2 each.
- **First call against steady state:** the first query on a piece takes 32.6 ms (median), the later ones 30.4 ms. The
  first call of a process compiles the kernels (16 s once; not in any time above). The pinned host buffer of the query
  points is allocated again for each piece object.
- **Repeats:** the 3 runs of a piece-query differ by 2.1% (median of (max - min) / min), 8.7% at the 95th percentile,
  32% at most.
- **Outliers:** residuals of the model: median -0.2 ms, 99th percentile 5.5 ms, 99.9th 8.1 ms, largest 34 ms. 9 of
  20,400 piece-queries are more than 10 ms above the model; in 7 of them the decision terms (a host loop with up to
  36 small GPU calls) take the extra time, in 1 the dense count, in 1 the host step of the verification. The largest
  (piece 45, query 54, 67 ms against 32 predicted, at load average 1.2) is slow in every GPU stage (choice 7.4 ms,
  verification 32 ms): something outside the process slowed the GPU for about 40 ms; the cause was not found. The
  outliers are not tied to the allocator (new reserved memory in 6.4% of the top 1% against 3.8% of all), to the
  enlarged member tables (1.0% against 0.8%) or to the first call (2% against 0.5%; +1.3 ms).
- **Processor load:** the 50 pieces timed at a load average of 3 or more are 1.9 ms per piece-query slower than the
  50 at a lower load (model residual +0.74 against -1.15 ms; the query triples on the host 2.94 against 2.68 ms).

### 3.3 Storage

At 2,460 km2 (100 pieces with 200 m overlap; per km2 of map; per map triple after the stop list):

| Item | Where | Total | Per km2 | Per map triple |
|---|---|---|---|---|
| map triples (3 x int32) | GPU | 2.11 GB | 0.86 MB | 12 B |
| stored descriptors (5 x float32, `fmt=f32`) | GPU | 3.52 GB | 1.43 MB | 20 B |
| direction key codes (3 x 8 bits, packed) and keyed sub-cell table | GPU | 0.97 GB | 0.39 MB | 5.5 B |
| cell and sub-cell tables | GPU | 0.02 GB | 0.01 MB | 0.1 B |
| landmarks (3 x float64) and their directions | GPU | 0.44 GB | 0.18 MB | 2.5 B |
| count grid of the landmarks (dense cells, final fit) | GPU | 3.55 GB | 1.44 MB | 20 B |
| dense count set (12,000 corners per km2 plus the 400 m margins) with its grid | GPU | 4.44 GB | 1.80 MB | 25 B |
| cell of every landmark (regroup filter) | GPU | 0.06 GB | 0.03 MB | 0.4 B |
| **all map structures on the GPU** | GPU | **15.2 GB** | **6.2 MB** | 86 B |
| piece files (triples and descriptors before the stop list, landmarks) | disk | 7.4 GB | 3.0 MB | 42 B |
| dense corner map of the second check (position, direction, strength) | host | 0.92 GB | 0.37 MB | - |
| working memory of the query path (one piece at a time) | GPU | median 149 MB, largest 669 MB | - | 77 MB per million voting candidates + 59 MB |
| host memory of a run (one piece at a time) | host | 1.8-2.1 GB at every size | - | - |

The lookup part alone is 2.7 MB per km2 (the sat_key number of 2.5-2.9 MB). The two count structures (3.2 MB per km2)
are larger than the lookup: the count grid of the landmarks is a dense grid of 4 m cells (`core.lookup.object_grid`
keeps dense cells below its width limit; the occupied-cell form would be much smaller), and the dense count set is
stored with its own cell grid per piece, with the 400 m margins (15,200 points per km2 held for 12,000). The triples
can be rebuilt from the corners (2.2 s per piece on one core, docs/sat_pieces.md section 8), so the disk could hold the
corners only.

## 4. S3: does the verification work have to grow with the map?

ORACLE throughout (`results/sc-s3-ranks.csv`, `sc-s3-summary.csv`, `sc-s3-lists.csv`, `sc-s3-lists-summary.csv`,
`sc-s3-model.csv`; plots `fig/scaling/s3_bins_to_verify.png`, `s3_list_rank.png`, `s3_model.png`). The true bin = the
bin with the most votes within one cell and one heading step of the true pose (as `run_piece`); every one of the 204
queries has one, always in piece 44. "Chosen" = the bins in the engine's choose order (votes, then the suppression of
bins near a chosen one), 2,048 per piece recorded.

### 4.1 Rank of the true bin

| Map | km2 | Rank among all bins of the map (median / 75% / 90%) | Rank among the chosen bins of the map (median / 75% / 90%) | Global list: bins for 90 / 95 / 100% | Per piece: B for 90 / 95 / 100% (bins in all) | Queries with a piece above 2,048 |
|---|---|---|---|---|---|---|
| 1 piece | 25 | 0 / 2 / 85 | 0 / 2 / 23 | 26 / 193 / 1,909 | 26 / 193 / 1,909 | 0 |
| 4 | 100 | 0 / 6 / 193 | 0 / 3 / 41 | 52 / 510 / 6,153 | (104 / 772 / 7,636) | 5 |
| 9 | 225 | 0 / 18 / 687 | 0 / 10 / 154 | 222 / 1,680 / 14,988 | (234 / 1,737 / 17,181) | 7 |
| 16 | 400 | 0 / 20 / 793 | 0 / 13 / 176 | 252 / 2,279 / 21,755 | (416 / 3,088 / 30,544) | 7 |
| 25 | 625 | 1 / 87 / 4,064 | 0 / 61 / 1,019 | 1,499 / 7,016 / 38,089 | (650 / 4,825 / 47,725) | 12 |
| 49 | 1,225 | 2 / 215 / 9,287 | 1 / 141 / 2,785 | 4,064 / 16,563 / 75,789 | (1,274 / 9,457 / 93,541) | 14 |
| 100 | 2,460 | 3.5 / 434 / 16,224 | 2 / 235 / 4,772 | 7,134 / 29,274 / 160,017 | (2,600 / 19,300 / 190,900) | 14 |

(Percentages of the 196 queries whose true bin is among the 2,048 chosen bins of piece 44; the global ranks count
ties as above, so they are upper bounds; "a piece above 2,048": a piece whose 2,048th chosen bin still has more votes
than the true bin, so the global rank is a lower bound for that query.)

- The rank inside the true piece does not depend on the map: B per piece is the same at every size. With B = 512 per
  piece 191 of 204 true bins are verified; the verification turns 187 of them into the true place.
- Over the whole map the bins with more votes than the true bin grow with the area: the 90% point of the global rank
  grows from 26 to 7,134 (25 to 2,460 km2). From 625 km2 on a global list sorted by votes needs more bins than the
  per-piece choice for 90% (the pieces differ in density; per piece is a local threshold).

### 4.2 Rank in the merged list before the second check

| Map | km2 | True place among the verified groups | In the best 1 / 5 / 20 / 100 / 300 / 1,000 | List length for 90 / 95 / 100% of them | Merge, ms per query |
|---|---|---|---|---|---|
| 1 piece | 25 | 187 | 178 / 186 / 187 / 187 / 187 / 187 | 1 / 1 / 8 | 8 |
| 4 | 100 | 187 | 161 / 182 / 187 / 187 / 187 / 187 | 2 / 4 / 20 | 30 |
| 9 | 225 | 187 | 142 / 171 / 184 / 187 / 187 / 187 | 4 / 7 / 54 | 28 |
| 16 | 400 | 187 | 140 / 171 / 184 / 187 / 187 / 187 | 4 / 9 / 72 | 29 |
| 25 | 625 | 187 | 122 / 148 / 171 / 185 / 187 / 187 | 15 / 33 / 121 | 28 |
| 49 | 1,225 | 187 | 107 / 132 / 159 / 178 / 186 / 187 | 49 / 95 / 369 | 29 |
| 100 | 2,460 | 187 | 97 / 123 / 145 / 172 / 179 / 187 | 90 / 187 / 717 | 31 |

300 hypotheses are enough up to 625 km2 (all 187) and lose 1 at 1,225 km2 and 8 at 2,460 km2. The list length for a
fixed share grows about linearly with the area from 400 km2 on (95%: 9, 33, 95, 187). The merge itself does not grow
(it stops when 1,000 are kept); the per-group tail score is a per-piece cost (1.7 microseconds per group, 0.9 ms per
piece and query, `scripts/aerial/sc_groups.py`).

### 4.3 Model

Per piece, the vote of a query puts its F voting candidates into the bins of two grids. Poisson model: the votes of a
bin are Poisson with a mean lambda found from the occupied bins (F / occupied = lambda / (1 - exp(-lambda)); median
lambda 0.53), and the bins above v are (bins of the vote space) x P(Poisson >= v). Against the measured histograms
(every 4th query, all pieces; median per piece):

| Votes v | 2 | 5 | 8 | 10 | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| bins with at least v votes, measured | 332,000 | 14,850 | 1,546 | 423 | 24 | 2 | 0 |
| Poisson model | 416,000 | 928 | 0.40 | 0.0012 | 1e-10 | 3e-18 | 5e-35 |

The model predicts a median global rank of the true bin below 1e-30 at every size; the measured median is 0-3.5 and the
90% point 85-16,224. The chance votes are clumped: one chance coincidence of m corners at a pose is shared by every
query triple of those corners (each corner is in about 66 query triples with 12 neighbours), so bins get votes in
groups and the tail falls as about exp(-0.6 v) instead of the Poisson's faster fall. What does hold is the linear part
of the model: the number of chance bins above a given vote count is the sum of independent pieces, so it grows with the
area; the true bin's votes do not. Hence the answer to S3: to keep the same share of true places, the number of
verified bins and the length of the checked list must both grow about linearly with the map, as long as the evidence
per query (its triples, corners and directions) stays the same.

## 5. S4: ways to a cost per query that grows more slowly

The cost per query has three parts with different scaling (2,460 km2, current code): the vote (query side, lookup,
direction test, fit and vote, choice, member lists: 1.20 s, linear because the chance candidates are linear in A),
the verification and dense count (1.21 s, linear because B bins are verified in each piece) and the decision terms
of today's rule (0.61 s, not needed). The checks after the vote (merge 31 ms, second check 300 x 3 ms on one
thread, decision) do not grow. All list numbers below are ORACLE coverage on the tune part ("true place in the best
300" of the merged list in tail order, of 204; 187 of them have the true place among the 512 verified groups of their
piece) and, for the lists at 2,460 km2, the found count of the decision without images (second check of the best 300,
rule of one view with the half-split tail thresholds of the variant's own statistics, two views, union; the chain of
`docs/sat_noimg_report.md` section 7; `scripts/aerial/sc_decide.sh`). Files `results/sc-s3-lists*.csv`,
`results/ni-sc-<variant>-{past,both}[-nim].csv`, `results/g2-stats-sc-<variant>-s0[-nim]-rts.npz`.

### 5.1 Fewer bins per piece (new; a prefix of today's choice)

The choice of bins is a prefix (the first B' of a run with B are the first B' groups), so B < 512 per piece can be read
from the stored groups without a new run. Plot: `fig/scaling/s4_list_variants.png`.

| Bins per piece | Verified at 2,460 km2 | True place in the best 300 at 25 / 100 / 400 / 625 / 1,225 / 2,460 km2 | At 2,460 km2: best 1 / 100 / 1,000; list length for 95% / 100% | Decision at 2,460 km2: one view / union (earlier only, later allowed); wrong / control |
|---|---|---|---|---|
| 512 (today) | 51,200 | 187 / 187 / 187 / 187 / 186 / 179 | 97 / 172 / 187; 187 / 717 | 139 / 163, 177; 0 / 0 |
| 256 | 25,600 | 186 / 186 / 186 / 186 / 186 / 184 | 105 / 177 / 186; 95 / 374 | 141 / 168, 181; 0 / 0 |
| 128 | 12,800 | 182 / 182 / 182 / 182 / 182 / 182 | 112 / 177 / 182; 52 / 195 | 144 / 168, 179; 0 / 0 |
| 64 | 6,400 | 177 / 177 / 177 / 177 / 177 / 177 | 118 / 177 / 177; 26 / 90 | 144 / 165, 174; 0 / 0 |
| 32 | 3,200 | 172 at every size | | |

Fewer bins per piece lose a few true bins inside the piece (the rank in the piece does not depend on the map: 182 of
187 true groups are among the first 128 bins of their piece) but put fewer chance groups into the merged list, so the
true place stays in the best 300 at every size up to 2,460 km2 and is first more often (112 against 97 with 128 bins).
Measured with 128 bins per piece (`sc_run.py --B 128`, tag `sc-b128`, pieces 44, 45, 54, 55, 22, 77; 51 queries,
minimum of 3 runs; at a processor load of about 6 against 0.7-2.4 for the 512-bin times):

| Piece | Choice of bins, 512 / 128 (ms) | Verification | Dense count | Decision terms | Total |
|---|---|---|---|---|---|
| 44 | 1.3 / 1.0 | 8.9 / 2.5 | 3.3 / 1.2 | 3.5 / 3.8 | 27.9 / 20.0 |
| 45 | 1.3 / 1.0 | 7.8 / 2.2 | 3.3 / 1.2 | 5.2 / 5.5 | 28.0 / 20.1 |
| 54 | 1.3 / 1.0 | 8.1 / 2.3 | 3.3 / 1.1 | 6.0 / 5.7 | 28.9 / 21.1 |
| 55 | 1.3 / 1.0 | 7.5 / 2.1 | 3.2 / 1.2 | 6.0 / 5.7 | 27.8 / 20.4 |
| 22 | 1.4 / 1.1 | 11.0 / 3.0 | 3.3 / 1.2 | 6.0 / 5.6 | 34.8 / 24.7 |
| 77 | 1.3 / 1.0 | 7.6 / 2.1 | 3.3 / 1.1 | 6.9 / 5.7 | 28.4 / 20.3 |

The verification falls to 0.28 of today's, the dense count to 0.36 (its fixed cost per call stays), the choice to
0.77: about 8.4 ms less per piece, 0.84 s per query at 2,460 km2 (28%); against 512 bins timed at the same load
(`sc-b64again`, pieces 44, 45, 54, 55: 29.5-30.8 ms) the saving is 9.4-10.7 ms per piece. The cost stays linear in A
(P x B bins), with a smaller constant.

### 5.2 (a) One global list of the K bins with the most votes

| K | True place in the best 300 at 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2 | Decision at 2,460 km2: one view / union (earlier only, later allowed), wrong / control |
|---|---|---|
| per piece, 512 (today) | 187 / 187 / 187 / 187 / 187 / 186 / 179 | 139 / 163, 177; 0 / 0 |
| 16,384 | 187 / 187 / 187 / 187 / 187 / 186 / 179 | 142 / 165, 176; 0 / 0 |
| 8,192 | 187 / 187 / 187 / 187 / 187 / 177 / 173 | 137 / 159, 169; 0 / 0 |
| 4,096 | 187 / 187 / 187 / 187 / 183 / 173 / 168 | 140 / 161, 167; 0 / 0 |
| 2,048 | 187 / 187 / 187 / 185 / 174 / 166 / 159 | |
| 512 | 187 / 186 / 177 / 177 / 159 / 151 / 146 | |

A fixed K keeps the results only up to a size: 4,096 up to 400 km2, 8,192 up to 625 km2, 16,384 up to 2,460 km2.
Section 4.1 gives the reason: the global vote rank of the true bin grows with the area. At equal verified bins the
per-piece choice is better at 1,225 and 2,460 km2 (12,800 bins at 2,460 km2: 182 with 128 bins per piece against
about 176 for a global list of that size, between 8,192 and 16,384): a global list spends its bins in dense pieces.
Dropped in favour of 5.1.

### 5.3 (b) Query triples by rarity with a budget of candidates

Offline (`results/sc-s4b-rarity.csv`): per map and budget of voting candidates, the query keeps its triples with the
fewest voting candidates in the whole map, up to the budget; ORACLE: the query triples with a candidate in a bin near
the truth (median 75.5 per query). At 2,460 km2 (146 M voting candidates per query, median):

| Budget (voting candidates) | Triples kept (of 2,641) | True triples kept, rarest first | True triples kept, the same number at random | Voting candidates, random |
|---|---|---|---|---|
| 5 M | 911 | 3 | 26 | 46 M |
| 20 M | 1,462 | 14 | 42.5 | 78 M |
| 50 M | 1,952 | 34.5 | 59.5 | 107 M |

The true triples are not rare: the shapes that the map repeats are common shapes (regular corners of buildings and
roads), and the rarest query triples are mostly shapes that no map corner repeats. Per voting candidate the rarest
triples carry about 1.25-1.5 times the true triples of a random choice (0.75-0.92 against 0.60 per million), but a
fixed budget keeps fewer true triples the larger the map (at 5 M: 62 at 25 km2, 3 at 2,460 km2), so the true bin
loses its votes.

**Online test** (`scripts/aerial/sc_budget.py`, tag `sc-budget`; the probes of the dropped triples are switched off,
so the lookup skips them; the vote and the choice of 2,048 bins per piece, no verification; `results/sc-s4b-budget.csv`,
`sc-s4b-budget-summary.csv`). The rarity of a triple is its number of voting candidates in the map of that size (from
the full run; a system would read it from a table of the key cells). ORACLE: the true bin's votes, its rank among the
first 512 bins of its piece and its rank in one global list of the chosen bins of all pieces:

| Map | Budget | Voting candidates (median) | Triples kept | True-bin votes (median) | True bin among the first 512 of its piece | Global rank below 4,096 / 16,384 | Vote time without the choice (ms) |
|---|---|---|---|---|---|---|---|
| 100 km2 | none | 4.6 M | 2,641 | 32 | 191 | 196 / 196 | 40 |
| 100 km2 | 5 M | 4.6 M | 2,603 | 31.5 | 191 | 197 / 197 | 43 |
| 625 km2 | none | 35 M | 2,641 | 32 | 191 | 186 / 193 | 260 |
| 625 km2 | 20 M | 20 M | 2,244 | 23 | 191 | 187 / 193 | 216 |
| 625 km2 | 5 M | 5.0 M | 1,445 | 7 | 152 | 145 / 164 | 152 |
| 2,460 km2 | none | 146 M | 2,641 | 32 | 191 | 175 / 185 | 1,048 |
| 2,460 km2 | 20 M | 20 M | 1,462 | 7 | 154 | 127 / 148 | 593 |
| 2,460 km2 | 5 M | 5.0 M | 911 | 2 | 78 | 48 / 79 | 503 |

(The full vote's times are from pass A of `sc-time`, the budget runs ran at a processor load of 4-6.) A budget of about
half the candidates keeps the results (625 km2, 20 M); a fixed budget does not: at 2,460 km2 the budget of 20 M (7
times fewer candidates) loses the true bin of 37 of the 191 queries in its own piece, and the vote is only 1.8 times
faster because the vote's fixed cost per piece stays (query side and lookup launches: about 4 of its 10.5 ms per
piece). The online run with the same number of triples taken at random was stopped (GPU time); offline, a random
choice keeps more true triples but needs 2-9 times the candidates (table above). Dropped.

### 5.4 (c) A coarse first vote that selects pieces

Offline from the stored groups: verify only the m pieces whose best bin has the most votes (all 512 bins of each).
True place in the best 300 at 2,460 km2: 83 / 94 / 100 / 111 / 118 with m = 1 / 2 / 4 / 8 / 16 (today 179); already at
225 km2 the best 2 pieces keep 133. The vote count of a piece's best bin does not tell the true piece (dense pieces have
higher chance bins). A coarse vote with fewer query triples would only rank pieces worse than the full vote, and the
coarse vote table of `docs/scale_kernels.md` step 6 saves at most the bin sorts (fit and vote 0.13 s of 3.06 s), not the
lookup. Dropped.

### 5.5 (d) Keys with more bits

From the existing studies, no new build (`docs/scale_plan.md` 10.20, `docs/sat_dims.md`): 4 points + 4 directions
without the query cap give 10.5 M voting candidates per query at 2,460 km2 against 71 M for the triples of that night
(about 7 times fewer, the same factor on the lookup, vote and member list), but the true place in the best 100 / 300
falls from 80 / 85 to 70 / 75 of 102 queries; the dims model predicts 139-147 verified true bins of 204 against
173-175. Reason: a corner is found again with 0.48, so a 4-tuple is rebuilt less often (64% against 72%), and
overlapping 4-tuples of one chance alignment vote together (the 512th chance bin of a piece has 17-28 votes against
9). More bits lower the constant of the linear cost, not its order, and not at the same results. Dropped.

### 5.6 (e) Verification batched over the pieces

The existing option of 255 groups per batch (`--batch 255`, 4 flight pieces; `results/sc-s4e-batch.csv`) is slower,
not faster: verification 14-20 ms per piece against 7.8-9.3 ms with 64 groups timed again at the same processor load
(6.4-7.8; tag `sc-b64again`; 7.5-8.9 ms at load 0.8-1.2): the regroup takes 11-17 ms against 2.6-4.0. The regroup
tests every candidate of the list against the groups of the batch until one fits, and the list of a batch of 255
groups is larger, so the work per candidate grows with the batch. The fixed part of the verification is 5.7 ms per piece (8 batches, model of
section 3.2); a call over all pieces at once could remove most of it (up to 0.57 s per query at 2,460 km2, 19%) only if
each candidate is tested against the groups of its own piece and batch, not against more groups. Not built.

### 5.7 Same results, less work (exact, no change of any list)

| Change | Saving per query at 2,460 km2 | Basis |
|---|---|---|
| leave out the decision terms of today's rule (local terms, running tops) | 0.61 s (20%) | measured stage; the tail order does not read them |
| leave out the chance table at the piece load | 556 s per pass over the map (73% of the load) | measured; only today's rule reads it |
| make the query side once per query instead of once per piece | 0.29 s (10%): 3.0 ms once against 2.8 ms per piece | measured on 25 resident pieces: 697 against 769 ms per query (`sc-res25-shared`); the same input tensors for every piece (not compared group by group) |
| keep the pieces resident | the load (765 s per pass, 210 s without the chance table) | 6.2 MB per km2 of GPU memory |

The GPU memory of a resident map could be about halved without a change of any answer: the stored descriptors
(1.43 MB per km2) can be recomputed from the three landmarks at lookup time (`fmt=none`, docs/scale_kernels.md S7;
not timed here with the direction key), and the dense count grid of the landmarks (1.44 MB per km2) has an
occupied-cell form; with both, about 3.3 MB per km2 (8 GB at 2,460 km2).

### 5.8 Ranked list

Ordered by the time saved at 2,460 km2 at the same or better results (tune part; every saving still leaves the cost
linear in A unless said otherwise):

| Rank | Avenue | Result at 2,460 km2 (decision union, later view allowed; one view) | Time per query saved | Kind |
|---|---|---|---|---|
| 1 | 128 or 256 bins per piece instead of 512 (5.1) | 179 / 181 against 177; 144 / 141 against 139; 0 wrong, 0 control | 0.84 s (28%) with 128 (measured on 6 pieces) | linear, smaller constant |
| 2 | leave out the decision terms of today's rule and the chance table (5.7) | identical lists | 0.61 s (20%); 556 s per load pass | exact |
| 3 | the query side once per query (5.7) | identical inputs | 0.29 s (10%) | exact; removes the only per-piece repetition of query work |
| 4 | pieces resident (2.3, 5.7) | identical | the load (765 s per pass) | exact; 6.2 MB per km2 of GPU (3.3 possible) |
| 5 | verification of all pieces in one call, 64 groups per candidate (5.6) | identical (if built so) | up to 0.57 s (estimate) | not built |
| - | one global list of K bins (5.2) | 176 with K = 16,384; less with smaller K | 0.8 s at K = 16,384 | K must grow with A; below 5.1 at equal work |
| - | rarity budget (5.3) | true bin lost in its piece for 37 of 191 (20 M) | vote 1.8 times faster | dropped |
| - | coarse selection of pieces (5.4) | 118 of 187 in the best 300 with 16 pieces | | dropped |
| - | more bits in the key (5.5) | about 10-25% fewer true places | about 7 times fewer candidates | dropped |

Together, ranks 1-3 would take the measured 3.06 s per query at 2,460 km2 to about 1.3 s (estimate from the
measured stages: the vote without the repeated query side 0.91 s, the verification and dense count at 128 bins per
piece 0.34 s (measured per piece), the merge 0.03 s), that is about 0.5 ms per km2 and query. The rest is the vote,
which is linear because the chance candidates are; section 4 shows why no selection before the verification keeps the results
at a fixed cost: the true place's evidence does not grow with the map, and its chance competitors at every stage (bins,
groups, hypotheses) grow linearly with it. A cost per query that does not grow with the map needs either more
evidence per query as the map grows (strips of images, more query triples; the strips of 7 have about twice the
triples) or a bound on the searched area (a position prior from the last fix and the motion, so that only the pieces
within its uncertainty are searched: the cost then follows the searched area, not the map). Neither was measured here.

## 6. Not done, not verified

- **Held-out part:** not run and not read (rule of the brief). Every list and decision number is on the 204 tune queries,
  and the new variants of section 5 (fewer bins per piece, a global list) were chosen on them: not held out.
- **Load:** every time was taken under the exclusive GPU lock, but half of the pieces of the main run, the batch-255
  run, the resident runs and the budget runs ran at a processor load average of 4-8.5 from other agents' processor
  jobs (about +6% per piece-query, section 3.2; the slopes above 1.0 partly come from this). Times on a fully idle
  machine were not taken. The second check was timed on one thread at load 1-3 (2.9-3.0 ms per hypothesis) and in the
  decision runs with 5 workers at load 8-12 (4.2-4.5 ms).
- **One true piece:** all tune queries lie in piece 44, so the ORACLE ranks of section 4 describe the competition
  that piece 44's true bins meet from the other 99 pieces; a query in a sparser or denser piece would meet another
  share. The nested maps are squares around piece 44 with the 200 m overlap of the 2,460 km2 pieces; they are not the
  100 and 625 km2 maps of the earlier runs (no overlap, other borders).
- **Offline list variants:** the lists of fewer bins per piece and of a global list are built from the stored 512
  groups per piece (the prefix property of the choice, docs/sat_pieces.md section 1); a run with 128 bins per piece
  (`sc-b128`, 6 pieces) gave the same first 128 groups as the stored run in 1,224 of 1,224 piece-queries. The decision
  numbers of these variants come from lists of 1,000 rebuilt offline, not from a full run of the method with B = 128.
- **Model:** only the Poisson model was compared; a model of clumped chance votes (compound Poisson over the chance
  coincidences of corners) was not fitted.
- **Single images only:** strips of 7 images were not measured (their query has about twice the triples; the counts
  scale the same way with the map).
- **Not built:** the verification batched over pieces (5.6), the query side shared by pieces in the method code (5.7:
  measured only in the resident script), a sparse count grid and stored descriptors in fewer bytes for the resident
  map, the allocator setting `expandable_segments`.
- **Entries read by the lookup** are counted by a copy of the keyed count kernel with one line changed
  (`sc_run.examined`); the binary search of the cells (32 per probe and piece) is not in that count.

## 7. Commands

From the worktree root, with `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work` (the scripts read the data
there; this worktree also has a symbolic link `data/work` to it) and
`M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"`. Every GPU job takes the exclusive lock of the main
checkout (`/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh exclusive`; the chain scripts do it).

    bash scripts/aerial/sc_chain.sh time            # 100 pieces, 4 jobs of 25 (sc_run.py, tag sc-time): S1, S2, S3 data
    bash scripts/aerial/sc_chain.sh batch255        # verification in batches of 255 groups, 4 pieces (tag sc-b255)
    bash scripts/aerial/sc_chain2.sh resident       # 25 pieces resident; then with the query side shared
    bash scripts/aerial/sc_chain2.sh budget         # the vote with a budget of candidates (the random step was stopped)
    bash scripts/aerial/sc_chain3.sh                # 128 bins per piece (6 pieces), batches of 64 again (4 pieces)
    $M scripts/aerial/sc_groups.py                  # tail score of every verified group of the stored run (CPU)
    $M scripts/aerial/sc_global.py --write-lists    # merged lists on the nested maps, list variants (CPU)
    $M scripts/aerial/sc_global.py --per-piece 32 64 128 256 --K 16384 --m 16 --out sc-s3-perpiece
    $M scripts/aerial/sc_global.py --sizes 100 --per-piece 64 128 256 --K 16384 --m 16 --out sc-s3-p100 --write-lists
    bash scripts/aerial/sc_decide.sh refcheck global16384 global8192 global4096 perpiece128 perpiece64 perpiece256
    OMP_NUM_THREADS=1 $M scripts/aerial/sc_check2_time.py                        # second check against the map size
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s1              # results/sc-s1-*.csv, fig/scaling/s1_*
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s2              # results/sc-s2-*.csv, s2 plot
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s3              # results/sc-s3-ranks.csv, -summary, -model
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s3lists [sc-s3-perpiece]   # list coverage tables
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s4b             # results/sc-s4b-rarity.csv (offline)
    env -u PYTHONPATH uv run python scripts/aerial/sc_analyze.py s4              # batches, resident, budget tables

Raw files (not in git): `data/work/demos/aerial/scaling/<tag>/<piece>.npz` (per piece: stage times of every query and
run, counts, vote histograms, ORACLE ranks, per-triple candidates), `scaling/sc-groups/` (groups with tail scores),
`scaling/logs/`. Per-query tables: `data/work/demos/aerial/results/sc-*.csv`; lists `results/sc-hyp1000-*-P100*.npz`.
Columns of `sc-s1-queries.csv`: P, area_km2, map_triples, q, frame, timing_subset, n, ntup, probes, examined (entries
read), kept, voting, fits, bins, chosen, members_list, regroup_list, regrow, gpu_work_mb_max, then per stage group
tA_* (pass A, ms), tmin_* and tmed_* (51 queries), t_run_piece_ms.

## 8. Recall and false answers per map size (follow-up of 2026-11-26)

User request (2026-11-26): the success rate (recall@1) at every map size of the sweep, and the false positive rate.
Tune part only (204 single images); the nested maps of section 1; nothing of the held-out part was run or read.

**Definitions** (all ORACLE: the truth labels the answers; it enters no step of the method):
- **Recall@1 after the count:** the first hypothesis of the merged list (tail order) is the true place (10 m and
  5 deg). No decision.
- **In the best 300:** a hypothesis of the best 300 of that list is the true place.
- **Recall@1 after the check:** the first hypothesis after the second geometric check of the best 300 is the true
  place. No decision.
- **Decision** (`scripts/aerial/ni_decide.py`, unchanged): the rule of one view accepts the first hypothesis after the
  check if its score2 passes the threshold of the tail rule 1e-3. The **main variant is causal**: one view, or two
  earlier views agree (column "causal"). Two more columns: the same union with a later view allowed ("later view"),
  and the rule of one view alone ("one view"). Found = within 10 m and 5 deg; wrong place = beyond 50 m; near = the
  other answers; no answer = 204 - answers.
- **Thresholds:** (A) the value frozen on 2026-11-25 from the 2,460 km2 run (88.574, `results/ni-thresholds.json`):
  what a deployed system would use at every size; (B) the tail rule 1e-3 fitted again on the not-in-map control of
  each map size alone (300 hypotheses of each of the 204 control queries).
- **Not-in-map control of a map size:** a map of the same number of pieces that does not hold the flight area: the P
  pieces nearest the flight area outside the 4 flight pieces (44, 45, 54, 55); at 100 pieces the other 96 pieces, the
  control of the 2,460 km2 runs. Its lists are made, checked and decided as the in-map lists (same partners for two
  views). Every answer there is false.
- **False positive rate:** (i) wrong-place answers of the in-map queries / 204; (ii) answers on the control / 204;
  (iii) precision = found / answers of the in-map queries. A count of 0 of 204 has the 95% upper bound 3 / 204 = 1.5%.

**Method of the run** (`scripts/aerial/sc_r1_check.py`, `scripts/aerial/sc_r1_decide.py`): the merged lists of every
size and of its control are rebuilt from the stored verified groups (`sc_groups.py`). The second check
(`check2.DEFAULTS`) runs once per distinct hypothesis (620,569 checks, 3.5 ms median on one of 5 workers, processor
load 5-11) and its statistics are shared by every list that holds the hypothesis. A hypothesis whose check window
reaches outside the pieces of its map (core plus 400 m) is checked again on the corners of that map alone (51
hypotheses, 49 of them in the 1-piece control). Checks at 2,460 km2: the lists of 1,000 and the statistics of the check
equal the stored files (`pc-hyp1000-pc-tk2460-t12-g512-s0[-nim]-ordnfa`, `g2-stats-tk2460-t12-s0[-nim]-rts`) in all
204 queries, bit for bit; the chain on the stored lists with the half-split thresholds gives 139 / 163 / 177 found, 0
wrong, 0 control (`sc_decide.sh refcheck`, run again on `satellite-recog` 370d4b3), and with the frozen threshold
138 / 163 / 177 (as `results/ni-tune-frozen-*`).

**512 bins per piece (the declared variant), frozen threshold (A) = 88.574.** Counts of 204 (percent):

| Map | km2 | Recall@1 after the count | In the best 300 | Recall@1 after the check | Causal: found / near / wrong / no answer | Later view: found / near / wrong / no answer | One view: found / near / wrong / no answer |
|---|---|---|---|---|---|---|---|
| 1 piece | 25 | 178 (87.3%) | 187 (91.7%) | 186 (91.2%) | 170 (83.3%) / 2 / 0 / 32 | 186 (91.2%) / 4 / 0 / 14 | 140 (68.6%) / 0 / 0 / 64 |
| 4 | 100 | 161 (78.9%) | 187 (91.7%) | 186 (91.2%) | 170 (83.3%) / 2 / 0 / 32 | 186 (91.2%) / 4 / 0 / 14 | 140 (68.6%) / 0 / 0 / 64 |
| 9 | 225 | 142 (69.6%) | 187 (91.7%) | 186 (91.2%) | 170 (83.3%) / 2 / 0 / 32 | 186 (91.2%) / 2 / 0 / 16 | 140 (68.6%) / 0 / 0 / 64 |
| 16 | 400 | 140 (68.6%) | 187 (91.7%) | 186 (91.2%) | 170 (83.3%) / 2 / 0 / 32 | 186 (91.2%) / 2 / 0 / 16 | 140 (68.6%) / 0 / 0 / 64 |
| 25 | 625 | 122 (59.8%) | 187 (91.7%) | 185 (90.7%) | 170 (83.3%) / 2 / 0 / 32 | 185 (90.7%) / 2 / 0 / 17 | 140 (68.6%) / 0 / 0 / 64 |
| 49 | 1,225 | 107 (52.5%) | 186 (91.2%) | 184 (90.2%) | 168 (82.4%) / 2 / 0 / 34 | 184 (90.2%) / 2 / 0 / 18 | 140 (68.6%) / 0 / 0 / 64 |
| 100 | 2,460 | 97 (47.5%) | 179 (87.7%) | 178 (87.3%) | 163 (79.9%) / 2 / 0 / 39 | 177 (86.8%) / 2 / 0 / 25 | 138 (67.6%) / 0 / 0 / 66 |

**512 bins per piece, threshold (B) fitted on the control of each size** (recall@1 after the count and after the
check and the best 300 do not depend on the threshold: as in the table above):

| Map | km2 | Threshold (B) | Causal: found / near / wrong / no answer | Later view: found / near / wrong / no answer | One view: found / near / wrong / no answer |
|---|---|---|---|---|---|
| 1 piece | 25 | 56.5 | 181 (88.7%) / 2 / 0 / 21 | 186 (91.2%) / 4 / 0 / 14 | 165 (80.9%) / 1 / 0 / 38 |
| 4 | 100 | 63.0 | 181 (88.7%) / 2 / 0 / 21 | 186 (91.2%) / 4 / 0 / 14 | 165 (80.9%) / 0 / 0 / 39 |
| 9 | 225 | 70.7 | 180 (88.2%) / 2 / 0 / 22 | 186 (91.2%) / 2 / 0 / 16 | 160 (78.4%) / 0 / 0 / 44 |
| 16 | 400 | 74.5 | 178 (87.3%) / 2 / 0 / 24 | 186 (91.2%) / 2 / 0 / 16 | 154 (75.5%) / 0 / 0 / 50 |
| 25 | 625 | 79.9 | 173 (84.8%) / 2 / 0 / 29 | 185 (90.7%) / 2 / 0 / 17 | 146 (71.6%) / 0 / 0 / 58 |
| 49 | 1,225 | 82.3 | 170 (83.3%) / 2 / 0 / 32 | 184 (90.2%) / 2 / 0 / 18 | 145 (71.1%) / 0 / 0 / 59 |
| 100 | 2,460 | 88.2 | 164 (80.4%) / 2 / 0 / 38 | 177 (86.8%) / 2 / 0 / 25 | 139 (68.1%) / 0 / 0 / 65 |

**False positive rate** (every row of both tables, every size, every rule): (i) wrong place 0 of 204 (0%, 95% upper
bound 1.5%); (ii) answers on the not-in-map control 0 of 204 (0%, upper bound 1.5%); (iii) precision of the causal
rule 98.8-98.9% (163 / 165 to 181 / 183), of the rule with a later view 97.9-98.9% (2 to 4 near), of the rule of one
view 99.4-100% (at most 1 near). Every near answer is the right place with a heading error just above 5 deg: frames
10416 (1.4 m, 5.1 deg) and 12891 (0.5 m, 7.1 deg); with a later view also 12141 (1.3 m, 5.1 deg) and 12216 (4.2 m,
5.6 deg).

**128 and 256 bins per piece (rebuilt lists, section 5.1;** 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2**):**

| Bins | Threshold | Recall@1 after the count | In the best 300 | Recall@1 after the check | Causal found | Later view found | One view found |
|---|---|---|---|---|---|---|---|
| 256 | A | 180 / 168 / 152 / 152 / 134 / 113 / 105 | 186 up to 1,225 km2, 184 | 186 / 186 / 184 / 184 / 185 / 184 / 182 | 169 / 169 / 169 / 169 / 169 / 168 / 167 | 185 / 185 / 183 / 183 / 184 / 183 / 181 | 139 at every size |
| 256 | B | as A | as A | as A | 181 / 181 / 179 / 179 / 175 / 170 / 167 | 186 / 186 / 183 / 183 / 184 / 183 / 181 | 165 / 165 / 159 / 159 / 150 / 144 / 139 |
| 128 | A | 179 / 168 / 158 / 158 / 138 / 124 / 112 | 182 at every size | 183 / 183 / 182 / 182 / 182 / 181 / 180 | 167 / 167 / 167 / 167 / 167 / 166 / 166 | 182 / 182 / 181 / 181 / 181 / 180 / 179 | 139 at every size |
| 128 | B | as A | as A | as A | 178 / 178 / 178 / 176 / 176 / 171 / 168 | 183 / 183 / 182 / 181 / 181 / 180 / 179 | 163 / 163 / 161 / 157 / 157 / 150 / 145 |

0 wrong place and 0 control answers in every row; 2-4 near answers per rule (the frames above). Thresholds (B) for 256
bins: 55.3 / 61.2 / 69.4 / 72.2 / 77.7 / 82.0 / 88.9; for 128 bins: 56.9 / 57.9 / 65.7 / 69.4 / 72.2 / 77.2 / 82.1.

Plot: `fig/scaling/r1_recall.png` (512 bins: recall@1 after the count, after the check, and found by the causal
decision with the thresholds A and B, against the map area). Files: `results/sc-r1-queries.csv` (one row per bins,
map size, threshold kind and query: first_after_count, true_in_300, first_after_check, score2, te, re, partners, and
per rule (one, past, both) answer, found, near, wrong, control_answer), `results/sc-r1-recall.csv` (one row per bins,
map size and threshold kind: the counts above, thr_control, thr_in_map, precision), the lists
`results/sc-r1-hyp-b<B>-P<P>[-nim].npz`, the statistics `results/g2-stats-sc-r1-b<B>-P<P>-s0[-nim]-rts.npz`, the
re-scored lists `results/pc-hyp1000-g2-sc-r1-*`, the decisions `results/ni-sc-r1-b<B>-P<P>-<A|B>-{past,both}[-nim].csv`.

Reading:
- The vote and count alone lose the first place as the map grows (recall@1 87% at 25 km2, 48% at 2,460 km2). The
  second check restores it almost to the list's ceiling at every size (91% to 87%; the true place in the best 300: 92%
  to 88%). What the map size still costs after the check is the true places that fall out of the best 300 (8 of 187 at
  2,460 km2; with 128 or 256 bins per piece none below 2,460 km2).
- With the frozen threshold the causal decision finds 170 (83%) up to 625 km2 and 163 (80%) at 2,460 km2: the
  threshold set at the largest map is safe at every smaller one (0 wrong, 0 control) but answers fewer queries there
  than it could.
- The threshold that keeps the chance answers at 1e-3 per query grows with the map: 56.5 at 25 km2 to 88.2 at 2,460
  km2 (about 16 per factor of 10 in area): the best chance score of a query grows with the number of places tested.
  With the threshold of each size the causal decision finds 181 (89%) at 25 km2 and 164 (80%) at 2,460 km2, still 0
  wrong and 0 control answers. A system must take the threshold of the largest map it searches (A), or set it from
  the searched area (B); (B) gains 3-11 queries below 1,000 km2.
- At 2,460 km2, 128 or 256 bins per piece give the same or more found answers than 512 (causal 166 / 167 against 163
  with A; later view 179 / 181 against 177), as in section 5.1.
- The false positive rates are 0 of 204 at every size; with 204 queries this bounds them only below 1.5% (95%).

Caveats: tune part only (204 queries; the frozen threshold was set on these same queries at 2,460 km2, and the
thresholds B on their controls: in-sample); the control of a map size is a map of other pieces (the flight pieces
cannot be left out of the 1- and 4-piece maps), so it shows the chance answers of a map of that size, not of that map
without the flight area; the second check of every size reads the corners of the 2,460 km2 map except near the map
borders (handled as above); the 128- and 256-bin rows come from rebuilt lists, not from runs of the method with
B < 512; the near answers depend on the 5 deg limit of "found".

Commands (from the worktree root, `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`; processor only):

    bash scripts/aerial/sc_decide.sh refcheck                    # 139 / 163 / 177, 0 wrong, 0 control at 2,460 km2
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/aerial/sc_r1_check.py
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/sc_r1_decide.py

## 9. Speed changes and bins per piece (agent "speed", 2026-11-26/27)

User approval (2026-11-26): "also try the other bins on the satellite map. Also go ahead with points 3 ...": the exact
speed changes of section 5.7 (ranks 2 and 3 of section 5.8) and full runs of the method with 128 and 256 verified bins
per piece (rank 1). Branch `worktree-agent-a730e5e39eed820de`. Tune part only (204 queries, single images and strips
of 7, 2,460 km2); no file of the held-out ("report") part was run or read. ORACLE = a number that uses the truth
(labels only).

### 9.0 Summary

- **Exact speed options** (off by default; section 9.1): no decision terms of today's rule and no chance table
  (`--no-terms`), the query side once per query (`--shared-query`). Groups identical to the stored tune runs in
  every check (section 9.2): 20,400 of 20,400 piece-queries with the options off and on, the merged lists 204 of 204
  (and the control), and six full runs (128 / 256 / 512 bins, single images and strips) equal to the stored groups.
- **Time per query** (51 timing queries, 3 runs, minimum, median; processor load median 6.4): 25 km2 28.7 to 24.8 ms
  (-14%), 625 km2 763 to 542 ms (-29%), 2,460 km2 3,185 to 2,231 ms (-30%). Piece load per pass over the 2,460 km2
  map: 1,168 to 242 s (the chance table was 79%). GPU memory unchanged except the query sides kept for the run
  (1.3 MB per query).
- **Bins per piece** (full runs, decision without images; table in 9.4): with each variant's own frozen threshold, the
  causal decision finds 163 / 167 / 168 single images and 170 / 174 / 176 strips with 512 / 256 / 128 bins; 0 wrong
  place and 0 control answers in every row. With the threshold frozen from the 512-bin lists (88.574) the single
  images give 163 / 167 / 166, as the offline prediction (sections 5.1 and 8: 167 and 166). Time per query with the
  options on, single images, 2,460 km2, the three numbers of bins timed one after the other per query (51 queries, 3
  runs): 2,428 / 1,707 / 1,329 ms for 512 / 256 / 128 bins (-30% and -45%).
- **Recommendation: 128 bins per piece** with its own frozen threshold (82.443 single images, 64.807 strips): the most
  causal answers in both query types, 0 wrong, 0 control, and the fastest (section 9.5). Chosen on the tune part.

### 9.1 Options and their names

All options are off by default. Only `src/ellipse_recog/aerial/pieces.py` changed under `src/` (nothing in `core/`,
`gpu/`, `cpu/`).

| Option | Kind | What it leaves out | Why the answers do not change |
|---|---|---|---|
| `run_piece(terms=False)` | engine, new | the decision terms of today's rule: chance and local term (32 shifted counts) of the top group of every prefix and of up to 32 running tops (`top*`, `rt_*` stay -1 / NaN / 0) | the tail order of the lists (`pc_order.py`) reads only the count, the votes, the pose and the density of the count set near the group |
| `PieceEngine(chance=False)` | engine, existed | the chance table of the piece at the load | only the decision terms read it |
| `run_piece(query=QuerySide(...))`; class `pieces.QuerySide`, function `pieces.query_sig` | engine, new | the query side made once per query, not once per piece: query points on the GPU, query triples (12 neighbours, on the host), descriptors, code ranges of the direction key, query directions, count-set tensors | none depends on the map; `query_sig` lists what they depend on (query cap, neighbours, order slack, tag weight, key specs and radius) and `run_piece` refuses a query side made with another configuration. The default path builds the same object for every piece with the same calls as before |
| `run_piece(stage_ms={})` | engine, new | nothing: the time of every stage, with a synchronisation after each (measurement only) | |
| `pc_run.py --no-terms --shared-query` | runner, new | `--no-terms` = `terms=False` and `chance=False`; `--shared-query` = the query sides of all queries made at the first piece and kept on the GPU (265 MB for the 204 tune queries); their time per query is stored (`ms_query` in `s<strip>/queries.npz`) | |

Item (c), other fixed costs per piece: one change was tried and removed (commit bcda5c8 only): `local_mask`, the cell
mask of the regroup filter tested on a square of cells around each group instead of every cell of the piece. Same
mask (20,400 of 20,400 piece-queries), but slower: verification 1,114 against 1,004 ms per query at 2,460 km2 (first
timing pass `sp-time`); the host work and one more wait per batch cost more than the 32 small kernels it replaced
(the profile that pointed to it counted kernel launches, not time). Not built: the dense count in one call for all
groups of a piece (about 2 ms per piece at 512 bins, nothing at 128; its working memory grows with the bins), and the
verification of all pieces in one call (section 5.6).

### 9.2 Identity checks

| Check | Result |
|---|---|
| options off (`run_piece` defaults), all 8 group arrays (`g_count, g_votes, g_pairs, g_t, g_head, g_bvotes, g_key, g_count_geo`, packed as `pc_run.pack`) against the stored run `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` | 20,400 of 20,400 piece-queries (`sp-time`, all queries, all pieces) |
| options on (`sp-time`, with the removed local mask), the same arrays | 20,400 of 20,400 |
| merged lists of 1,000 (tail order) from those groups against `pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa` and its control | 204 of 204 and 204 of 204, all six list arrays (`results/sp-ident-sp-time.csv`) |
| options on as kept: second timing pass `sp-time2` (51 queries, both modes) and the bins timing `sp-time-bins` (51 queries, the first B groups) | 5,100 of 5,100 per mode (`sp-time2`) and per number of bins (`sp-time-bins`) |
| full runs with the options on (`pc_run.py --no-terms --shared-query`): groups against the first B groups of the stored 512-bin runs (single images `ky_...b512`, strips `tk_h24800_p5o200_s3q8k_t12_kbL_b512`) | 20,400 of 20,400 for each of B = 128, 256, 512, single images and strips (`results/sp-prefix-sp_b<B>_s<0,3>.csv`) |
| merged lists of the 512-bin full runs against the stored lists (single images, strips; map and control) | 204 of 204 in all four (`results/sp-listcmp-sp_b512_s{0,3}.csv`) |
| the decision chain on the stored 512-bin lists (`sp_tables.py decide --tag stored`) | as `results/ni-tune-frozen-*`: single images 138 / 163 / 177, strips 155 / 170 / 180, 0 wrong, 0 control |
| unit test `tests/test_pieces.py::test_speed_options_keep_the_groups` (two synthetic pieces; the query side made with the other piece) | passes; full suite after the merge of `satellite-recog`: 497 passed, 7 skipped, 0 failed (before the change: 0 failed) |
| LiDAR | no run: nothing in `core/`, `gpu/`, `cpu/` changed; the only LiDAR caller of `pieces.py` (`scripts/limits/fo_lib.py`) uses `_verify`, `cell_mask` and the piece shim, whose code is unchanged |

The 128- and 256-bin groups equal the first groups of the 512-bin run, so the full runs give exactly the lists that
section 5.1 rebuilt offline; the decisions with threshold A equal those of section 8 at 2,460 km2.

### 9.3 Times before and after

Second timing pass `sp-time2` (`sp_time.py --timing-only`, options as kept): pieces loaded in turn, the 51 timing
queries of section 1, 3 runs per mode; per query the two modes run one after the other (order alternating per run),
so both see the same load. Before = defaults; after = `terms=False` and the query side once (made at the first piece
of each job, 3 times, minimum). Time per query = sum over the pieces of the per-piece minimum of 3 runs (no stage
timers), plus the query side once (after); median over the 51 queries. Exclusive GPU lock for every job (RTX 5090; two
Blender processes of the user held 0.9 GB of GPU memory, idle); 16 processor threads. Processor load average at the
start of each piece: median 6.4, 2.2 to 53.5, above 10 for 19 of 100 pieces (other agents' processor jobs).

| Map | km2 | Before, min / median of 3 (ms) | After, min / median of 3 (ms) | Saved | Piece load per pass, before / after (s) |
|---|---|---|---|---|---|
| 1 piece | 25 | 28.7 / 29.8 | 24.8 / 25.2 | 3.9 ms (14%) | 8.0 / 2.0 |
| 25 pieces | 625 | 763 / 773 | 542 / 551 | 221 ms (29%) | 212 / 52 |
| 100 pieces | 2,460 | 3,185 / 3,291 | 2,231 / 2,296 | 954 ms (30%) | 1,168 / 242 |

Time per stage (ms per query, sum of the per-piece minima, median of the 51 queries; `results/sp-time2-stages.csv`):

| Stage | 25 km2 before / after | 625 km2 before / after | 2,460 km2 before / after |
|---|---|---|---|
| query side, per piece | 3.02 / 0.01 | 73.9 / 0.3 | 300.9 / 1.5 |
| query side, once per query | - / 2.84 | - / 2.84 | - / 2.84 |
| lookup (with the key ranges before) | 4.45 / 4.43 | 109.5 / 110.0 | 429.6 / 433.4 |
| direction test | 1.53 / 1.53 | 39.1 / 39.2 | 160.1 / 160.2 |
| fit and vote | 1.25 / 1.24 | 32.8 / 32.9 | 137.3 / 137.6 |
| choice of bins | 1.32 / 1.31 | 32.9 / 32.8 | 139.6 / 139.3 |
| member lists | 0.58 / 0.57 | 15.2 / 15.2 | 63.5 / 63.6 |
| verification | 9.16 / 9.11 | 218.8 / 218.6 | 915.2 / 913.7 |
| dense count | 3.40 / 3.38 | 84.4 / 84.0 | 360.2 / 359.6 |
| decision terms | 3.72 / 0 | 154.1 / 0 | 647.5 / 0 |

GPU memory: map 152-155 MB per piece (14.1 GB for all 100 pieces if resident), the same in both modes; working memory
per piece-query median 101 / 100 MB, largest 466 / 465 MB; the query sides of the 204 queries 265 MB (1.3 MB each),
held for the run. Host peak 2.1-2.2 GB. Per-query and per-map tables: `results/sp-time2-{queries,maps,stages}.csv`.

Reading:
- The two options remove what section 5.7 predicted: the decision terms (648 ms at 2,460 km2, 20%) and 299 of the
  301 ms of the query side made per piece; every other stage is the same within 1%. The piece load loses the chance
  table (926 of 1,168 s per pass). The saving is linear in the map (about 9.5 ms per piece).
- The absolute times are 4% above those of the scaling study (3,185 against 3,058 ms before) at a higher processor
  load. The first pass (`sp-time`, with the removed local mask, load median 12.7) gave 3,608 / 2,584 ms
  (`results/sp-time-maps.csv`).

### 9.4 Bins per piece: full runs of the method

Full runs on the tune part, 2,460 km2, options on (`pc_run.py --no-terms --shared-query`, tags `sp_b<B>_s<0|3>`), then
the chain of `docs/sat_noimg_report.md`: lists of 1,000 in tail order with their control (`pc_order.py`), second check
of the best 300 (`g2_check.py`, `check2.DEFAULTS`), re-scored lists (`g2_eval.py --write-list lsd`), decision
(`ni_decide.py decide`). The 512-bin rows are the stored lists through the same code (`sp_tables.py decide --tag
stored`; the 512-bin full runs gave the same lists). Thresholds of the rule of one view: A = frozen on 2026-11-25
from the 512-bin lists (88.574 single images, 72.247 strips); B = tail rule 1e-3 fitted on the control of the same
variant; F = the variant's own freeze (the larger of the in-map and the control value, the rule of `ni_decide.py
freeze`; for 512 bins F = A). Counts of 204: found / near / wrong place / no answer; control = answers on the
not-in-map control (all false). "First after the count" and "in the best 300": ORACLE positions in the list before
the check; "first after the check": the first hypothesis after the check is the true place.

| Query | Bins | Thr. | Value | First after the count | In the best 300 | First after the check | Causal: found / near / wrong / no answer | Later view allowed | One view | Control answers (causal / later / one) |
|---|---|---|---|---|---|---|---|---|---|---|
| single images | 512 | A = F | 88.574 | 97 | 179 | 178 | 163 / 2 / 0 / 39 | 177 / 2 / 0 / 25 | 138 / 0 / 0 / 66 | 0 / 0 / 0 |
| single images | 512 | B | 88.221 | | | | 164 / 2 / 0 / 38 | 177 / 2 / 0 / 25 | 139 / 0 / 0 / 65 | 0 / 0 / 0 |
| single images | 256 | A | 88.574 | 105 | 184 | 182 | 167 / 2 / 0 / 35 | 181 / 2 / 0 / 21 | 139 / 0 / 0 / 65 | 0 / 0 / 0 |
| single images | 256 | B = F | 88.856 | | | | 167 / 2 / 0 / 35 | 181 / 2 / 0 / 21 | 139 / 0 / 0 / 65 | 0 / 0 / 0 |
| single images | 128 | A | 88.574 | 112 | 182 | 180 | 166 / 2 / 0 / 36 | 179 / 2 / 0 / 23 | 139 / 0 / 0 / 65 | 0 / 0 / 0 |
| single images | 128 | B | 82.120 | | | | 168 / 2 / 0 / 34 | 179 / 2 / 0 / 23 | 145 / 0 / 0 / 59 | 0 / 0 / 0 |
| single images | 128 | F | 82.443 | | | | 168 / 2 / 0 / 34 | 179 / 2 / 0 / 23 | 145 / 0 / 0 / 59 | 0 / 0 / 0 |
| strips of 7 | 512 | A = B = F | 72.247 | 75 | 184 | 184 | 170 / 1 / 0 / 33 | 180 / 1 / 0 / 23 | 155 / 0 / 0 / 49 | 0 / 0 / 0 |
| strips of 7 | 256 | A | 72.247 | 91 | 191 | 191 | 171 / 1 / 0 / 32 | 181 / 1 / 0 / 22 | 155 / 0 / 0 / 49 | 0 / 0 / 0 |
| strips of 7 | 256 | B = F | 68.771 | | | | 174 / 1 / 0 / 29 | 182 / 1 / 0 / 21 | 159 / 0 / 0 / 45 | 0 / 0 / 0 |
| strips of 7 | 128 | A | 72.247 | 111 | 192 | 192 | 171 / 1 / 0 / 32 | 181 / 1 / 0 / 22 | 154 / 0 / 0 / 50 | 0 / 0 / 0 |
| strips of 7 | 128 | B | 64.775 | | | | 176 / 1 / 0 / 27 | 184 / 1 / 0 / 19 | 160 / 0 / 0 / 44 | 0 / 0 / 0 |
| strips of 7 | 128 | F | 64.807 | | | | 176 / 1 / 0 / 27 | 184 / 1 / 0 / 19 | 160 / 0 / 0 / 44 | 0 / 0 / 0 |

In-map thresholds of the tail rule (for F): single images 86.896 (256), 82.443 (128); strips 68.323 (256), 64.807
(128). The stored 512-bin numbers of the brief (163 / 177 / 139) are the rows A (one view 138) and B (139); the strip
numbers of `docs/sat_noimg_report.md` section 3 (one view 155, union 170 / 180) are the row A. The offline prediction
of section 8 (threshold A at 2,460 km2; 256 bins 167 / 181 / 139, 128 bins 166 / 179 / 139, in the best 300 184 /
182) holds exactly.

Near answers: the same 2 single images (frames 10416, 12891) and 1 strip in every row; precision 98.8% (single images)
and 99.4% (strips) for the causal rule, 100% for one view.

Time per query, full runs (ms, one run per query, median of 204: the query side once plus the sum of `run_piece`'s
time over the 100 pieces; processor load of the run in brackets): single images 512 / 256 / 128 bins 2,507 (11-19) /
1,806 (12-22) / 1,440 (6-14); strips 2,505 (5) / 1,772 (4.5-5) / 1,399 (5-8). The second check (300 hypotheses per
query) takes 2.9 ms (single images) and 3.3 ms (strips) per hypothesis on one thread, the same for every B.

Time per query under the same load (`sp-time-bins`: `sp_time.py --bins 128 256 512`, after mode, the three numbers
of bins one after the other for every query, order alternating per run; 51 timing queries, 3 runs, minimum; load
average at the start of each piece median 7.4, 4.2 to 29.7, above 10 for 41 of 100 pieces;
`results/sp-time-bins-{queries,maps,stages}.csv`):

| Map | km2 | 512 bins (ms) | 256 bins | 128 bins | Verification 512 / 256 / 128 | Dense count 512 / 256 / 128 | Choice 512 / 256 / 128 |
|---|---|---|---|---|---|---|---|
| 1 piece | 25 | 32.5 | 24.0 | 19.2 | 11.8 / 6.0 / 3.2 | 6.3 / 3.3 / 2.0 | 2.2 / 1.9 / 1.7 |
| 25 pieces | 625 | 704 | 494 | 379 | 277 / 145 / 76 | 148 / 81 / 46 | 53 / 44 / 40 |
| 100 pieces | 2,460 | 2,428 | 1,707 | 1,329 | 976 / 503 / 260 | 423 / 227 / 126 | 158 / 122 / 107 |

The other stages do not depend on the bins (lookup 440, direction test 164, fit and vote 142, member lists 64-66 ms
at 2,460 km2; query side once 3.9 ms). This job ran slower than `sp-time2` (512 bins after: 2,428 against 2,231 ms;
the dense count of piece 44: 6.3 against 3.4 ms) at a higher processor load, so its ratios are the result: 128 bins
cost 55% and 256 bins 70% of 512 bins. At the level of `sp-time2` that is about 1.2 s per query at 2,460 km2 for 128
bins (the estimate of section 5.8 for ranks 1 to 3 together: about 1.3 s), still linear in the map.

### 9.5 Recommendation

**128 bins per piece**, with its own frozen threshold (82.443 single images, 64.807 strips), for single images and
strips. Reasons (tune part, 2,460 km2):
- the most answers of the causal decision in both query types: 168 single images and 176 strips against 167 / 174
  (256 bins) and 163 / 170 (512 bins); also by the rule of one view (145 / 160 against 139 / 159 and 138 / 155);
  0 wrong place and 0 control answers, as every row;
- the true place first after the count for 112 single images and 111 strips (256: 105 / 91; 512: 97 / 75);
- the fastest: 1,329 ms per query against 1,707 (256 bins) and 2,428 (512 bins) at the same load, -22% against 256.
Fewer chance groups in the merged list lower the chance tail of the control (82.1 against 88.9 for 256 bins), so the
rule of one view accepts more. Against it: 256 bins keep 2 more true places in the best 300 for single images at
2,460 km2 and 4 more at the smaller maps (section 8: 186 against 182), and give 2 more single-image answers with a
later view (181 against 179). The differences between 128 and 256 bins are 1 to 6 queries of 204, about what a
held-out part can change. For a held-out run, freeze 128 bins and its thresholds F before the run; 256 bins is the
fallback.

### 9.6 Commands and files

From the worktree root (`export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`; every GPU job takes the
exclusive lock):

    bash scripts/aerial/sp_chain.sh time          # sp_time.py --timing-only, tag sp-time2, 4 jobs of 25 pieces
    bash scripts/aerial/sp_chain.sh timebins      # sp_time.py --bins 128 256 512, tag sp-time-bins
    bash scripts/aerial/sp_chain.sh p2            # the six full runs, prefix checks, lists, check, decision
    M="scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python"
    $M scripts/aerial/sp_tables.py time --tag sp-time2                # and --tag sp-time-bins
    $M scripts/aerial/sp_tables.py decide --tag stored --strip 0      # and --strip 3: the 512-bin rows
    $M scripts/aerial/sp_tables.py summary                           # results/sp-p2-summary.csv, sp-p2-queries.csv

The first pass (`sp-time`, all 204 queries in both modes, with the local mask) needs the code of commit bcda5c8.
Code: `src/ellipse_recog/aerial/pieces.py` (options), `scripts/aerial/pc_run.py` (flags), `scripts/aerial/sp_time.py`,
`sp_tables.py`, `sp_chain.sh`, `tests/test_pieces.py`. Per-query tables (`data/work/demos/aerial/results/`):
`sp-ident-sp-time.csv` (per query: pieces equal before / after, list and control list equal), `sp-time2-queries.csv`
and `sp-time-bins-queries.csv` (per map size, mode and query: total min / median, every stage), `sp-prefix-<run>.csv`
(per query: pieces whose groups equal the stored ones), `sp-listcmp-sp_b512_s{0,3}.csv`, `sp-p2-queries.csv` (per run,
threshold kind and query: first after the count, true in 300, first after the check, score2, te, re, partners, per
rule answer / found / near / wrong / control answer, time per query), `sp-p2-summary.csv`; decisions
`ni-sp-<run>-{A,B,F}-{past,both}[-nim].csv`; lists `pc-hyp1000-sp_b<B>_s<st>-g<B>-s<st>[-nim]-ordnfa.npz`, statistics
`g2-stats-sp_b<B>_s<st>-s<st>[-nim]-rts.npz`, re-scored lists `pc-hyp1000-g2-sp_b<B>_s<st>-s<st>[-nim]-rts.npz`. Raw:
`data/work/demos/aerial/speed/<tag>/` (per piece: totals and stage times of every run, load parts, GPU memory, identity
flags), `pieces_runs/sp_b<B>_s<st>/`, logs `speed/logs/`.

### 9.7 Not done

- Held-out part: not run, not read. 128 bins and its thresholds were chosen on the tune part (in-sample).
- The verification of all pieces in one call and the dense count in one call per piece (section 9.1).
- Pieces resident on the GPU with the options on (section 2.3 measured resident pieces without them).
- Strips were not timed before / after with 3 runs (their full-run times are one run per query).
- The processor load of other agents' jobs could not be avoided (stated per pass); the first pass and the full runs of
  single images ran at a load of 10 to 20.
