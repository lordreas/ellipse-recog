# Cost of the single-corner vote (round 10)

Goal: make the single-corner vote of `docs/sat_desc.md` sections 14.2 and 16.3 (B1) cheaper, with the same answers
or nearly the same. Map: 625 km2 box, 30,000 corners per km2, Hamming radius 19 of 64 bits, 12 heading banks.

Scripts: `scripts/aerial/ds_r10_vote.py` (the vote of `ds_r6_s.py` with options, all off by default),
`ds_r10.sh` (vote + code count + per-query rule + two views + table), `ds_r10_cmp.py` (bin-by-bin comparison of two
lists), `ds_r10_table.py` (summary). Results: `results/ds-r10-summary.csv`; per query
`results/ds-r3-<run>-<flight>-queries.csv`, `results/ds-dev-<run>-<flight>-vote.csv`; logs `desc/logs/r10-*`.
Existing code paths are not changed. Every time run had the GPU lock in exclusive mode.

## 1. Where the time goes (profile, 4 valley queries, path of `ds_r6_s.py`)

| Stage | Time per query | Share |
|---|---|---|
| Match (XOR, popcount, Hamming test in torch, chunks of 2^24 pairs, 4 headings) | 35.9 s | 99% |
| Vote (pose of every match, sort-based bins, best 40 per tile) | 0.33 s | 1% |
| Code count of the 1,000 bins (CPU, `ds_r3.py rescore`, main list) | 0.57 s | - |

About 220 M code matches per valley query (median; town: 33 M) from about 1.2 x 10^11 code tests (1,200 query
corners x 25 M map corners with the tile overlap x 4 headings). The torch path writes about 20 full-size int64
tensors per chunk and heading: it is limited by memory traffic, not by the popcount.

## 2. Exact speed-ups (idea 4)

- `--fused`: one Triton kernel tests all 4 headings of a block of 32 query x 128 map corners in registers and
  writes only the matches (atomic counter). Same float64 bank as before: identical bins; match 3.8 s per query (4 profile queries).
- `--f32`: the bank of a pair in float32, once per pair (heading k adds 3k banks, since 90 deg = 3 banks). The float64
  division was the cost. Differs only within about 1e-6 rad of a bank border.
- `--ctl-reuse`: the control list from the matches of the main list without the flight-piece corners (no second
  match of those tiles).
- `--dense`: bin counts by bincount in a dense array per tile and topk; no sort.

Bin check (`ds_r10_cmp.py`, all 405 valley queries against the reference lists `r8s`): 121,496 of 121,500 of the best
300 bins equal (control list: 121,497); first bin equal for 405 of 405. The 4 other bins are ties at the 40th place
of a tile or bank borders.

## 3. Approximations (ideas 1, 2, 3, 5), every 5th query

All rows use the exact speed-ups of section 2. True first = after the code count. One view = per-query rule
p = 1e-7: found / near / wrong / no answer (causal is the same on every 5th query: no partner). Times are medians per
query: vote stage = match + vote; verify = code count of the main list.

| Run | Flight | True in 300 / first | One view | Control | Vote stage | Match | Vote | Verify | Matches |
|---|---|---|---|---|---|---|---|---|---|
| exact, sort-based vote (`r10-ex`) | AMvalley01 (81) | 61 / 57 | 24 / 1 / 0 / 56 | 0 | 674 ms | 326 ms | 304 ms | 346 ms | 216 M |
| exact (`r10-exd`, + `--dense`) | AMvalley01 (81) | 61 / 57 | 24 / 1 / 0 / 56 | 0 | 583 ms | 325 ms | 239 ms | 346 ms | 216 M |
| strongest 600 query corners | AMvalley01 (81) | 60 / 55 | 29 / 1 / 0 / 51 | 0 | 408 ms | 216 ms | 191 ms | 346 ms | 114 M |
| strongest 400 | AMvalley01 (81) | 57 / 54 | 32 / 2 / 0 / 47 | 0 | 319 ms | 138 ms | 180 ms | 346 ms | 76 M |
| strongest 250 | AMvalley01 (81) | 53 / 51 | 37 / 1 / 0 / 43 | 0 | 280 ms | 105 ms | 174 ms | 346 ms | 46 M |
| rarest 400 codes | AMvalley01 (81) | 54 / 49 | 29 / 2 / 0 / 50 | 0 | 435 ms | 134 ms | 175 ms | 346 ms | 49 M |
| coarse 150 m cells, K = 100, stage 1 on the strongest 30% of the map | AMvalley01 (81) | 16 / 14 | 12 / 1 / 0 / 68 | 0 | 201 ms | 97 ms | 107 ms | 346 ms | 58 M |
| coarse K = 100, stage 1 with the strongest 300 query corners | AMvalley01 (81) | 27 / 25 | 13 / 1 / 0 / 67 | 0 | 223 ms | 108 ms | 123 ms | 346 ms | 57 M |
| coarse K = 300, 30% map and 300 query corners in stage 1, heading filter | AMvalley01 (81) | 37 / 36 | 28 / 1 / 0 / 52 | 0 | 243 ms | 80 ms | 162 ms | 346 ms | 42 M |
| exact (`r10-exd`) | AMtown02 (48) | 43 / 43 | 33 / 0 / 0 / 15 | 0 | 324 ms | 154 ms | 167 ms | 208 ms | 33 M |
| strongest 600 | AMtown02 (48) | 43 / 43 | 33 / 0 / 0 / 15 | 0 | 323 ms | 154 ms | 168 ms | 208 ms | 33 M |
| strongest 400 | AMtown02 (48) | 44 / 43 | 33 / 0 / 0 / 15 | 0 | 295 ms | 126 ms | 167 ms | 208 ms | 28 M |
| strongest 250 | AMtown02 (48) | 44 / 44 | 33 / 0 / 0 / 15 | 0 | 265 ms | 97 ms | 167 ms | 208 ms | 17 M |
| coarse K = 300, 30% map and 300 query corners in stage 1, heading filter | AMtown02 (48) | 28 / 28 | 25 / 0 / 0 / 23 | 0 | 79 ms | 35 ms | 43 ms | 188 ms | 10 M |

- The exact run gives the round-6 values (section 14.2: valley 61 / 57, 24 found; town 43 / 43, 33 found).
- **Coarse-to-fine loses the list** (valley 16-37 of 61 in the best 300): a cell count of code matches is mostly
  chance; the true place is often not among the best 100-300 cells. Not worth it after the exact speed-up, which
  leaves only 0.3 s of matching to save.
- **Fewer query corners** shrink the list a little (valley 53-60 of 61) but the per-query rule accepts more (29-37
  against 24): the strongest corners repeat more (section 14.1), so the tail of the list falls faster than the true
  place. The town does not change.

## 4. All 405 valley queries (reference: run `r8s`, section 16.3 B1)

| Run | True in 300 / first | One view | Causal union | Control | Vote stage (median / mean) | Match | Vote | Verify |
|---|---|---|---|---|---|---|---|---|
| reference `r8s` (torch path, GPU shared) | 311 / 277 | 149 / 3 / 0 / 253 | 185 / 4 / 0 / 216 | 0 | 29.0 s / 34.6 s | about 99% | about 1% | about 0.57 s |
| exact (`r10-all-exd`) | 311 / 277 | 149 / 3 / 0 / 253 | 185 / 4 / 0 / 216 | 0 | 588 ms / 551 ms | 328 ms | 240 ms | 568 ms |
| strongest 400 (`r10-all-q400`) | 300 / 273 | 176 / 5 / 0 / 224 | 199 / 5 / 0 / 201 | **2** | 319 ms / 311 ms | 138 ms | 180 ms | 565 ms |
| strongest 250 (`r10-all-q250`) | 280 / 258 | 184 / 3 / 0 / 218 | 199 / 4 / 0 / 202 | **2** | 282 ms / 278 ms | 105 ms | 174 ms | 568 ms |

- **The exact variant gives the same answer at every one of the 405 queries** (true in 300, true first, one view,
  causal, control: 0 differences per query) and cuts the vote stage from 29 s to 0.59 s per query (49 times).
  Options: `--fused --f32 --ctl-reuse --dense`.
- Fewer query corners add 14 causal answers (199 against 185) with 0 wrong, but give 2 control answers each
  (q400: frames 1343, 1763; q250: 1763, 1793). The per-query rule is not safe with them; not recommended without a
  new check.
- After the speed-up the CPU code count (0.57 s per query for the main list, the same again for the control list) is
  as large as the vote stage. Total per query: about 1.2 s (vote 0.59 s + verify 0.57 s) against about 30 s.
