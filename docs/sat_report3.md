# Held-out run of the best list at 2,460 km2 (variant 3, report part; agent "report3", 2026-11-25)

Brief: `data/work/demos/_status/brief_report3.md`; rules: `data/work/demos/_status/agent_rules_v5.md`. Progress:
`data/work/demos/_status/report3.md`. Declaration: `docs/scale_plan.md` 10.21. Run ids `r3-report-*` (per-query
files in `data/work/demos/aerial/results/`, piece runs `data/work/demos/aerial/pieces_runs/r3_*`, logs
`data/work/demos/aerial/r3_logs/`). The user allowed one run per declared variant on the report part (2026-11-25);
nothing on these runs is chosen. Found = within 10 m and 5 deg of the truth; wrong place = beyond 50 m; near = the
rest. ORACLE = a number that reads the truth (list coverage), never a step of the method.

## 1. The declared runs and the scripts

| Query | List A: pairs with 2 directions in the key | List B: triples with 12 query neighbours |
|---|---|---|
| single images | `tk_run.py --form k2-rel01-key` (tune run `tk-tune-B24.8km-P5o200-k2-rel01-key-all`) | `pc_run.py`, `configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml` (tune run `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512`, list alias `tk-ky2460-t12q4k`) |
| strips of 7 | the same with `--strips 3` (tune `tk-tune-B24.8km-P5o200-k2-rel01-key-s7`) | `pc_run.py`, `configs/aerial/tk/c64_q8k_t12_f10n10_kbL.toml` (tune `tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL`) |

Common: 2,460 km2 (`--half 24800 --size 5000 --overlap 200`, 100 pieces), 512 bins per piece, query corners
`d_harris05_d5k_ow4_z19`, map directions `harris05_d5k_ow4`, count set `d_harris05_d12k_ow4_z19`, all 203 report
queries. Then per query type, as on tune: `tk_eval.sh` (CSVs at 8 and 512 bins, lists of 1,000 in count and tail
order, control by omission of the flight pieces 44, 45, 54, 55), the rank merge A + B (`tk_merge_lists.py --mode
rank`, A first), the image check `tk_ic2.sh` (frozen protocol, thresholds 5.057 single / 4.813 strips, NMAX 300,
N = 100 and 300, RoMa stage n3 > 16) of A, B and the merged list, each with its control.

Driver: `scripts/aerial/r3_runs.sh` (steps `check`, `fixcheck`, `fixtune`, `fix625`, `runA`, `runB`, `listA`,
`listB`). Its only additions to the tune commands: `--part report`, and `--pieces` for several processes on disjoint
pieces followed by one pass over all pieces (as the tune scripts do). Changes for the report part:
`tk_run.py --part` takes `report`; `tk_eval.py` takes run ids `r3-` and refuses a run whose part does not match its
id (`-report-` exactly for report-part runs). `pc_run.py`, `pc_order.py`, `tk_merge_lists.py` and the image-check
scripts needed no change: they read the queries of the run (`queries.npz`), and `ic_eval.py` asserts that the frames
of a list equal those of the run that its links name.

## 2. Checks before the first report run

**Sameness on tune** (`r3_runs.sh check`, `scripts/aerial/r3_check.py`, log `r3_logs/check.log`): the report-capable
scripts on 3 tune queries (frames 616, 641, 666) and pieces 0, 44, 45 give the same per-piece arrays as the stored
tune runs (all arrays except times; 34 arrays for `tk_run.py`, 30 for `pc_run.py`): 0 different arrays for all four
runs (pairs single, t12q4k single, pairs strips, t12 strips).

**The part of every result file** (`scripts/aerial/r3_verify.py 0|3`): the frames of every piece file, query table,
per-query CSV (8 and 512 bins, map and control), list (count order, tail order, merged), image-check score file and
per-query image-check file against the 203 frames of the report part (`configs/aerial/split.toml` through
`run.part_frames`; frames 2691 ... 11641, none in the tune part), in the order of the engine run; the `part` column and
the json; the targets of the links that `tk_ic2.sh` makes; the thresholds in the image-check files. Results in
section 5.

## 3. Defect found before the run: the pair key and corners without direction

**What.** In the stored tune runs of list A at 2,460 km2 (single images `tk_h24800_p5o200_k2-rel01-key-all`, strips
`tk_h24800_p5o200_k2-rel01-key-s3`) 33 of the 100 pieces give 0 candidates for every query. They are exactly the 33
pieces whose map directions hold 1 to 16 NaN values among 121,000 to 166,000 corners (pieces 0-9, 11-17, 22, 23, 25,
27, 60, 62, 67, 71, 78-81, 88-90, 99; 33 of 33 match). The flight pieces 44, 45, 54, 55 have none, so no true place
was lost; the chance hypotheses of a third of the map were. At 625 km2 piece 15 of 25 is affected; at 100 km2 none.
The triple runs (list B) have candidates in all pieces. The lead stopped list A on the report part (decision (b)).

**Root cause** (`scripts/aerial/r3_nan.py map`, log `r3_logs/nan_map.log`). A corner without direction gives NaN
direction numbers (`aerial/ktuples.py`, `dir_numbers`), and with `key` they go into the lookup key
(`key_numbers`, line 245 after the fix; the filters are lines 282 and 345). In an affected piece 6 to 142 of 0.73 to 1.02 million pair rows have a NaN
key. Two places then fail for the whole piece:
- the lookup grid: `gpu/torch_ops.py` line 67, `HashGrid.__init__`: `self.lo = h.min(0).values - self.c`; the minimum
  of a key column with a NaN is NaN (r3_nan.py: key column minima `[10.0, nan, nan]` in every affected piece), so the
  grid origin is NaN and no probe finds a cell: 0 candidates;
- the stop list: `core/tuples.py` lines 165 and 168, `cell_occupancy`: `np.floor(NaN).astype(int64)` and
  `k -= k.min(0)` overflow, so most rows fall into one cell (largest cell 0.28 to 0.53 million rows against 19,700 to
  61,600 without the NaN rows) and the stop-list limit is 20,596 to 160,703 instead of 3,767 to 10,746.
The unit test reproduces it: on the code before the fix one NaN direction among 260 map corners leaves 0 of 1,243
candidates.

**Query side** (`scripts/aerial/r3_nan.py queries`, log `r3_logs/nan_queries.log`): 0 of 204 tune and 0 of 203 report
queries, single images and strips, have a corner without direction (pair tuples: tune 49,127 / 81,186, report 37,971
/ 67,507 for single / strips). On the code before the fix a NaN query corner gives its own tuples 0 candidates and
changes no candidate of the other tuples (synthetic check on 3 corners, `tests/test_ktuples_nan.py` scene).

**Fix** (`src/ellipse_recog/aerial/ktuples.py`, `map_side` and `query_side`, commit 9f295e3): with `key` a tuple that
holds a corner without direction is left out (map side before the stop list, query side after the query cap), every
other tuple is unchanged; forms without `key` keep these tuples (a NaN direction passes their test). No setting of
the method changes; no file under `core/`, `gpu/`, `cpu/` changes. Test `tests/test_ktuples_nan.py`: one NaN direction
in the map (or in the query) does not change the candidates of the tuples without that corner (GPU lookup and exact
tests); it fails on the code before the fix.

**Sameness of the fix on tune** (`r3_runs.sh fixcheck`, log `r3_logs/fixcheck.log`): all 204 tune queries on the
pieces without NaN 10, 44, 45, 66 give the same per-piece arrays as the stored tune runs, single images and strips
(0 different arrays). With 0 NaN query corners and no NaN map direction in the other 67 pieces, the fixed code gives
those pieces' stored results unchanged; only the 33 affected pieces are run again (section 4).

## 4. Old against fixed on tune (milestone M0)

The 33 affected pieces run again with the fixed code on all 204 tune queries (`r3_runs.sh fixtune 0|3`, two processes
on disjoint pieces; tags `tk_h24800_p5o200_k2-rel01-key-all-fix33`, `tk_h24800_p5o200_k2-rel01-key-s3-fix33`), joined
with the stored files of the other 67 pieces (`scripts/aerial/r3_join.py`: rerun rows put into the stored query
order by frame, query table checked equal; tags `...-key-all-fix`, `...-key-s3-fix`). The join equals a full run with
the fixed code because the fixed code reproduces the stored arrays of pieces without NaN (section 3, 4 of 67 pieces,
all 204 queries) and changes nothing in them by construction (no NaN map direction there, no NaN query corner).
After the fix every piece has candidates. Then as on tune: `tk_eval.sh`, rank merge with the stored list B (single
images `tk-ky2460-t12q4k-g512-s0`, strips `tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL-g512-s3`), image checks.
Counts: `scripts/aerial/r3_table.py fixcmp 0|3` (files `r3_logs/table_fixcmp_s0.md`, `_s3.md`). All TUNE part.

**Single images, 2,460 km2** (204 queries; run ids old / fixed: `tk-tune-B24.8km-P5o200-k2-rel01-key-all[-fix]`,
merged `tk-tune-B24.8km-P5o200-mergedrrk2t12[-fix]`; image-check ids old `tk-tune-B24.8km-P5o200-k2-rel01-key-all-g512-s0-ordnfa`,
`tk2460-mrrk2t12-g512-s0-ordnfa`, fixed `tk2460-k2fix-g512-s0-ordnfa`, `tk2460-mrrk2t12fix-g512-s0-ordnfa`):

| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | N = 300 | With RoMa N = 100 | N = 300 | Geometry only (8 bins) found / near / wrong / control | Voting candidates per query | Engine time per query |
|---|---|---|---|---|---|---|---|---|
| A pairs, old (NaN defect) | 173 / 177 | 170 / 1 / 0 / 0 | 173 / 1 / 0 / 0 | 167 / 1 / 0 / 0 | 169 / 1 / 0 / 0 | 58 / 0 / 0 / 0 | 159.9 M | 31.5 s |
| A pairs, fixed | 167 / 174 | 164 / 1 / 0 / 0 | 171 / 1 / 0 / 0 | 161 / 1 / 0 / 0 | 168 / 1 / 0 / 0 | 42 / 0 / 0 / 0 | 249.2 M | 34.0 s |
| A + B rank merge, old | 183 / 189 | 182 / 1 / 0 / 0 | 188 / 1 / 0 / 0 | 176 / 1 / 0 / 0 | 183 / 1 / 0 / 0 | - | 303.6 M | 60.0 s |
| A + B rank merge, fixed | 172 / 186 | 171 / 1 / 0 / 0 | 185 / 1 / 0 / 0 | 166 / 1 / 0 / 0 | 178 / 1 / 0 / 0 | - | 389.6 M | 62.6 s |

Near answer in every row: single images frame 1941 (te 2.92 m, re 5.01 deg) for A, frame 12891 (1.40 m, 7.41 deg) for
the merged list. Times: medians of the per-query sums over the pieces, under load, the 33 rerun pieces measured today
beside other jobs; old and fixed times are not comparable to better than about 20%.

**Strips of 7, 2,460 km2** (204 queries; run ids `tk-tune-B24.8km-P5o200-k2-rel01-key-s7[-fix]`, merged
`tk-tune-B24.8km-P5o200-s7-mergedrrk2t12[-fix]`; image-check ids old `tk2460s-k2-g512-s3-ordnfa`,
`tk2460s-mrrk2t12-g512-s3-ordnfa`, fixed `tk2460s-k2fix-g512-s3-ordnfa`, `tk2460s-mrrk2t12fix-g512-s3-ordnfa`):

| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | N = 300 | With RoMa N = 100 | N = 300 | Geometry only (8 bins) found / near / wrong / control | Voting candidates per strip | Engine time per strip |
|---|---|---|---|---|---|---|---|---|
| A pairs, old (NaN defect) | 167 / 174 | 166 / 1 / 0 / 0 | 172 / 1 / 0 / 0 | 163 / 1 / 0 / 0 | 167 / 1 / 0 / 0 | 53 / 0 / 0 / 0 | 278.5 M | 10.6 s |
| A pairs, fixed | 166 / 172 | 165 / 1 / 0 / 0 | 170 / 1 / 0 / 1 | 161 / 1 / 0 / 0 | 166 / 1 / 0 / 0 | 42 / 0 / 0 / 0 | 437.0 M | 13.8 s |
| A + B rank merge, old | 186 / 192 | 186 / 1 / 0 / 0 | 191 / 1 / 0 / 0 | 178 / 1 / 0 / 0 | 185 / 1 / 0 / 0 | - | 469.0 M | 18.8 s |
| A + B rank merge, fixed | 178 / 187 | 178 / 1 / 0 / 0 | 187 / 1 / 0 / 1 | 172 / 1 / 0 / 0 | 181 / 1 / 0 / 0 | - | 622.7 M | 22.2 s |

Near answer in every row: frame 12891 (te 1.54 m, re 7.24 deg). The control acceptance of the fixed strips at
N = 300 (A and merged): frame 5716, a hypothesis 27.4 km from the truth in one of the 33 rerun pieces, image score
4.857 against the threshold 4.813, 0 RoMa matches that agree with the pose (the RoMa stage refuses it).

**Single images, 625 km2** (`r3_runs.sh fix625`: piece 15 of 25 again; run ids `tk-tune-B12.5km-P5-k2-rel01-key[-fix]`,
merged `tk-tune-B12.5km-P5-mergedrrk2t12-fix`; image-check ids `tk625-k2-g512-s0-ordnfa`, `tk625-k2fix-g512-s0-ordnfa`,
`tk625-mrrk2t12fix-g512-s0-ordnfa`; `r3_table.py fix625`): list A old and fixed give the same counts (true in the
best 100 / 300 179 / 179; image check 173 / 1 / 0 / 0 and 173 / 1 / 0 / 1; RoMa 169 / 170; geometry only 59), voting
candidates 51.8 M -> 53.9 M. The rank merge with the fixed A (the old rank merge was not image-checked; its list,
remade from the stored files, has 190 / 193 true places): 190 / 193 true, image check 189 / 1 / 0 / 0 and
190 / 1 / 0 / 0, RoMa 184 / 184, 78.7 M candidates. The control acceptance of A at N = 300 (frame 13041, 13.7 km away,
score 5.063) is the same before and after the fix; RoMa refuses it (0 matches).

Reading:
- The defect made list A easier: a third of the map had no chance hypotheses. With the fix the pairs keep
  167 / 174 (single) and 166 / 172 (strips) true places in the best 100 / 300 (-6 / -3 and -1 / -2), and the merged
  list loses more at N = 100 (-11 single, -8 strips) than at N = 300 (-3, -5): the pairs' new chance hypotheses push the
  true places of the triples down the alternating list.
- The image check of the merged list finds 171 / 185 single images and 178 / 187 strips (old 182 / 188 and 186 / 191):
  at N = 300 above each list alone, at N = 100 equal to list B (single: A 164 / 171, B 171 / 178; strips: A 165 / 170,
  B 178 / 184).
- The control is no longer clean for the strips at N = 300 (1 acceptance), as for the long lists of variant 2.
- Voting candidates per query +56% (single) and +57% (strips) for the pairs.

## 5. Report part

The lead's go for list A with the fix: 2026-11-25 about 09:45 (amendment in `docs/scale_plan.md` 10.21, before any pair
run on the report part). List B ran from 08:39 (not affected by the defect). One run per list and query type; no
setting was chosen on these runs.

**Runs** (piece runs `data/work/demos/aerial/pieces_runs/<tag>`, logs `r3_logs/<tag>.log`; each with 2 or 3 processes on
disjoint pieces and one pass over all pieces; 0 repeats of an engine run):

| Query | List A (pairs, fixed key) | List B (triples, 12 query neighbours) | Merged (rank, A first) |
|---|---|---|---|
| single images | tag `r3_h24800_p5o200_k2-s0`, run `r3-report-B24.8km-P5o200-k2-s0` | `r3_h24800_p5o200_t12q4k-s0`, `r3-report-B24.8km-P5o200-t12-s0` | `r3-report-B24.8km-P5o200-mrr-s0` |
| strips of 7 | `r3_h24800_p5o200_k2-s7`, `r3-report-B24.8km-P5o200-k2-s7` | `r3_h24800_p5o200_t12q8k-s7`, `r3-report-B24.8km-P5o200-t12-s7` | `r3-report-B24.8km-P5o200-mrr-s7` |

Files of a run id R and strip mode s (0 or 3): `results/R-g8-ss[-nim].csv` (geometry only), `R-g512-ss[-nim].csv`,
`pc-hyp1000-R-g512-ss[-nim][-ordnfa].npz` (lists), image check `ic-h1000-R-g512-ss[-nim]-ordnfa-gpu05-mean_z-thrall100-n{100,300}.csv`,
RoMa `imgcheck/roma/scores_h1000_R-g512-ss-ordnfa.csv`, protocol `imgcheck/protocol_R-g512-ss-ordnfa.md`. The merged
list takes the queries (truth, geometry file) of run A, as on tune. Counts: `scripts/aerial/r3_table.py report 0|3`
(`r3_logs/table_report_s0.md`, `_s3.md`).

**Every piece has candidates** (`r3_verify.py pieces <tag> <strip>`, `r3_logs/pieces_check.log`): in all four report
runs all 100 pieces have candidates for all 203 queries (B single images checked after its evaluation, the other three
before).

**Part of every result file** (`r3_verify.py 0`, `r3_logs/verify_s0.log`): 259 files of the single images, 0 problems:
every piece file, query table, CSV, list, merged list, link of `tk_ic2.sh`, score file and per-query image-check file
holds the 203 report frames in the order of the run, none of the tune part; the meta files say part report, every 1,
limit 0; the CSVs have part = report; the controls drop the pieces 44, 45, 54, 55; the image-check threshold is
5.0569 in every file.

### 5.1 Single images (203 queries; milestone M1)

Each cell: report part, then the fixed tune number of the same list (section 4, 204 queries), then variant 2 of
2026-11-23 on the report part (one triple list, tail order, 2.5 m; `protocol_report-B24.8km-P5o200-dircd12k-h25-g512-s0-ordnfa.md`).
Found = within 10 m and 5 deg. Every report cell has 0 near answers, 0 wrong places and 0 control acceptances, by the
image check, with RoMa and by the geometry rule.

| List | True in best 100 / 300 (ORACLE) | Image check found, N = 100 / 300 | With RoMa, N = 100 / 300 | Geometry only (8 bins) found | Voting candidates per query (median) | Engine time per query (median) |
|---|---|---|---|---|---|---|
| A pairs (fixed key) | **95 / 98**; tune 167 / 174 | **95 / 97**; tune 164 / 171 | **91 / 93**; tune 161 / 168 | **21**; tune 42 | 197.4 M; tune 249.2 M | 11.8 s |
| B triples, 12 query neighbours | **102 / 107**; tune 172 / 179 | **101 / 106**; tune 171 / 178 | **96 / 101**; tune 166 / 173 | **25**; tune 54 | 89.1 M; tune 145.5 M | 11.8 s |
| A + B rank merge | **104 / 109**; tune 172 / 186 | **103 / 108**; tune 171 / 185 | **98 / 103**; tune 166 / 178 | - | 298.0 M; tune 389.6 M | 23.6 s |
| variant 2 (23 Nov), report | 94 / 100 | 94 / 99 | 89 / 94 | 21 | 57.8 M | 9.6 s (other load) |

Near answers, wrong places, control acceptances: none in any list, at N = 100 and 300, with and without RoMa, and none
by the geometry rule (control answers 0). Times: medians of the per-query sums over the 100 pieces, under load (my
other engine and image-check processes and one LiDAR agent beside it); the tune times were measured under other
loads and do not compare.

Reading (report part, single images):
- The merged list finds 103 / 108 at N = 100 / 300 with the image check (variant 2: 94 / 99), 0 wrong place, 0 control
  acceptances. The lead's expectation before the runs was about 120 (110-135).
- The triples alone (B) find 101 / 106; the pairs add 2 queries at each N. The image check accepts every true place in
  the list except one at each N (merged: 104 / 109 true places in the list).
- On the report part the lists hold far fewer true places than on tune (109 of 203 against 186 of 204 in the best 300
  of the merged list).

### 5.2 Strips of 7 (203 queries; milestone M2)

(to follow)
