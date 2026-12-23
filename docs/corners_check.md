# Objects plus three-plane corners on Glen Shields test and on the freeway

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "corners", 2026-11-20. The user's question: do the three-plane corners (added to today's objects on 2026-11-19,
[spires_e2e.md](spires_e2e.md) section 3) help on the Glen Shields test split and on the freeway? One run per cell,
every value frozen (`configs/boreas/corners_gs.toml`: corner support 1.6 m, duplicate distance 0.4 m), tag weight off
(w = 1). Nothing is tuned. Definitions (user's decision of 2026-11-18): found = answered within 2 m and 5 deg of the
truth; wrong place = answered beyond 15 m; near = the other answers; refused = no answer. No ICP. Runs `corner-*`
(`data/work/runs/`), tables and per-query files in `data/work/demos/corners_check/`.

## Answer

| Data set (queries) | Method | Found, objects alone | Found, objects + corners | Gained / lost | Near, wrong place (both) | Not-in-map answered (both) |
|---|---|---|---|---|---|---|
| Glen Shields test, in map (3,827) | triples `ours_gpu_tri_comb` | 3,817 | 3,818 | +5 / -4 | 0, 0 | 0 of 615 (E) |
| | quads `v3_quat_nb_q` | 3,739 | **3,753** | **+18 / -4** | 0, 0 | 0 of 615 (E) |
| | quads, other draws of the stop list (seed 1, 2) | 3,738, 3,739 | | +7 / -8, +10 / -10 | 0, 0 | 0 of 615 |
| Freeway, all sets (16,647) | triples | 8,355 | 8,355 | +10 / -10 | 2, 0 | 49 / 50 of 5,425 (FE, FN), all found |
| | quads | 7,696 | 7,696 | +4 / -4 | 11, 0 | 33 of 5,425 (31 found, 2 near) |

- **Glen Shields test:** the corners add nothing to the triples (+1 net, inside the spread of the method) and a
  small gain to the quads (+14 net of 3,827, +0.37 points; 18 of the 22 changed queries are gains). Three draws of
  the quads' stop list without corners change 15 to 20 queries each, with a net change of -1 to +1; the quads' gain
  is larger than that spread, the triples' change is not. No answer at a wrong place, no near answer, no answer to the
  615 not-in-map queries in any cell.
- **Freeway:** no effect. Net 0 for both methods, gained = lost (triples 10, quads 4), also in FC (triples +7 / -7,
  quads +4 / -1). The freeway has few corners: 6.7% of the map keyframes and 9.5% of the FC queries have at least
  one; the merged map holds 269 corners in 57.4 km (4.7 per km, against 154 per km in the town).
- **Cost:** map on the GPU +2.2% (triples) and +1.8% (quads) in the town, unchanged on the freeway; engine time not
  changed beyond the noise of the loaded machine. The corner extractor costs 0.49 s (freeway) and 0.61 s (town) per
  scan on one processor thread at a load average of 1 (objects 0.22 and 0.26 s), about 0.85 s under the load of
  today.
- **Caveat:** one run per cell. A gain of a few queries cannot be separated from the random part of the method (the
  pseudo-random draw of the map stop list, which the corners change: they add map tuples, so the cell limit K and the
  draw inside every crowded cell change). The spread was measured on one cell only (Glen Shields test, quads, objects
  alone, two other seeds); the triples' spread was not measured.

## 1. Set-up

- **Landmark sets.** "Objects": today's objects (cache `objects-ec9a8b6d43`). "Objects + corners": landmark kind
  `objects_corners` (cache `objects_corners-659eeaad8e`, corners in `plane_corners-65a94bda09`), the configuration of
  `tri_corners_w1` / `v3nbq_corners_w1` in `configs/boreas/corners_gs.toml`. Map and queries use the same kind.
- **Methods.** [corners_check_gs.toml](../configs/boreas/corners_check_gs.toml) and
  [corners_fw.toml](../configs/boreas/corners_fw.toml), written by
  [corners_methods.py](../scripts/study/corners_methods.py): the frozen blocks of `ours_gpu_tri_comb` and
  `v3_quat_nb_q` (Glen Shields: kernels_gs.toml, vote3d_gs.toml; freeway: freeway_gpu.toml, vote3d_fw.toml) and their
  corner copies `tri_corners_w1`, `v3nbq_corners_w1` (the same blocks as in corners_gs.toml; on the freeway with the
  freeway's `gpu_memory_gb = 8`). Checked by a script: every block equals its source block.
- **Data.** Glen Shields test: map split `outbound` (2,237 keyframes, 6.66 km), 4,442 queries (A 382, B 318, B2 318,
  C 1,529, D 1,280 in map; E 615 not in map). Freeway: map `boreas-2025-07-18-16-24` (22,003 keyframes, 57.36 km),
  16,647 queries (FA 5,679, FB 588, FC 4,955, FE 247, FN 5,178). All scans were on disk (0 missing; checked first).
- **Objects alone** = the stored reference runs `scale-k-gs-test-tri_comb-nr`, `scale-v-gs-test-nbq`,
  `scale-k-fw-tri-comb`, `scale-v-fw-nbq`, after this code reproduced them (section 2).
- **Corner extraction** ([corners_extract.py](../scripts/study/corners_extract.py),
  [run_corners_check.sh](../scripts/study/run_corners_check.sh) `extract`): independent worker processes of one
  thread, `nice -n 10`, each through `mem_run.sh` (3 GB; peak 0.46 GB measured). One cache file per frame and claim
  files: a stopped job resumes; workers can be added at any time. Glen Shields: 4,442 query scans (the map keyframes
  were cached on 2026-11-19), 6 workers, 663 s. Freeway: 34,971 scans (3,679 FN frames were cached from Glen
  Shields), 5 workers and a sixth after the Glen Shields GPU runs, 5,570 s; 0 errors.

## 2. Checks

**Reproduction of the stored runs** (this worktree, same day; [corners_check.py](../scripts/study/corners_check.py)
`identity`, `data/work/demos/corners_check/identity_*.md`):

| New run: method | Stored run | Same status | Found new / stored | Largest pose difference |
|---|---|---|---|---|
| `corner-gs-test-ref:ours_gpu_tri_comb` | `scale-k-gs-test-tri_comb-nr` | 4,442 of 4,442 | 3,817 / 3,817 | 0 |
| `corner-gs-test-ref:v3_quat_nb_q` | `scale-v-gs-test-nbq` | 4,442 of 4,442 | 3,739 / 3,739 | 6.8e-13 |
| `corner-fw-tri-ref:ours_gpu_tri_comb` | `scale-k-fw-tri-comb` | 16,647 of 16,647 | 8,355 / 8,355 | 0 |
| `corner-fw-quad-ref:v3_quat_nb_q` | `scale-v-fw-nbq` | 16,647 of 16,647 | 7,696 / 7,696 | 1.5e-11 |
| `corner-gs-val-ref:ours_gpu_quad_comb` | `scale-q-gs-val-comb` | 523 of 523 | 375 / 375 | 8.5e-14 |
| `corner-gs-val-ref:ours_gpu_tri_comb` | `scale-k-gs-validation-tri_comb-nr` | 523 of 523 | 391 / 391 | 0 |
| `corner-gs-val-ref:v3_quat_nb_q` | `scale-v-gs-val-D2` | 523 of 523 | 378 / 378 | 5.7e-14 |

The validation rows are the identity run required for the one engine change (section 6). The runs read the
selected map tuples from the engine caches, so the stop list itself was also recomputed with this code and compared
with the stored caches (`stopcheck`, `stopcheck_*.md`; 6 cache files: 4 on Glen Shields, 2 on the freeway): the same
tuples in the same order for the Glen Shields caches of `ours_gpu_tri_comb`, `v3_quat_nb_q` (= `ours_gpu_quad_comb`),
`tri_corners_w1`, `v3nbq_corners_w1` and the freeway caches of `ours_gpu_tri_comb`, `v3_quat_nb_q`.

**Object part of the corner maps:** on both data sets the objects of the corner map equal the objects-only map row by
row, bit by bit (the map builder merges each tag on its own); only corners are added.

## 3. Glen Shields test (map split outbound; 3,827 in map, 615 not in map)

Found / near / wrong place / refused per set ([table_gs.md](../data/work/demos/corners_check/table_gs.md)):

| Cell | A (382) | B (318) | B2 (318) | C (1,529) | D (1,280) | E (615) | In map: found / near / wrong / refused |
|---|---|---|---|---|---|---|---|
| triples, objects | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 1,522 / 0 / 0 / 7 | 1,277 / 0 / 0 / 3 | 0 / 0 / 0 / 615 | 3,817 / 0 / 0 / 10 |
| triples, objects + corners | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 1,524 / 0 / 0 / 5 | 1,276 / 0 / 0 / 4 | 0 / 0 / 0 / 615 | 3,818 / 0 / 0 / 9 |
| quads, objects | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 315 / 0 / 0 / 3 | 1,487 / 0 / 0 / 42 | 1,237 / 0 / 0 / 43 | 0 / 0 / 0 / 615 | 3,739 / 0 / 0 / 88 |
| quads, objects + corners | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 315 / 0 / 0 / 3 | 1,494 / 0 / 0 / 35 | 1,244 / 0 / 0 / 36 | 0 / 0 / 0 / 615 | 3,753 / 0 / 0 / 74 |
| quads, objects, seed 1 | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 314 / 0 / 0 / 4 | 1,487 / 0 / 0 / 42 | 1,237 / 0 / 0 / 43 | 0 / 0 / 0 / 615 | 3,738 / 0 / 0 / 89 |
| quads, objects, seed 2 | 382 / 0 / 0 / 0 | 318 / 0 / 0 / 0 | 315 / 0 / 0 / 3 | 1,489 / 0 / 0 / 40 | 1,235 / 0 / 0 / 45 | 0 / 0 / 0 / 615 | 3,739 / 0 / 0 / 88 |

Gained / lost (found in the second cell and not in the first / the reverse); every change is between found and
refused:

| Pair | B2 | C | D | All |
|---|---|---|---|---|
| triples: objects -> objects + corners | +0 / -0 | +4 / -2 | +1 / -2 | +5 / -4 (net +1) |
| quads: objects -> objects + corners | +0 / -0 | +9 / -2 | +9 / -2 | **+18 / -4 (net +14)** |
| quads objects: seed 0 -> seed 1 | +0 / -1 | +6 / -6 | +1 / -1 | +7 / -8 (net -1) |
| quads objects: seed 0 -> seed 2 | +0 / -0 | +7 / -5 | +3 / -5 | +10 / -10 (net 0) |
| quads objects: seed 1 -> seed 2 | +1 / -0 | +7 / -5 | +2 / -4 | +10 / -9 (net +1) |

(A, B and E: no change in any pair.)

- **Spread of the method.** The only random part is the pseudo-random draw of the map stop list `cap_random` (a fixed
  hash of the tuple's object ids; the query cap is a deterministic ranking; the rotation of the rotation test changes
  no Glen Shields status, docs/scale_vote3d.md). The new option `map_select.seed` (section 5) gives other fixed
  draws with the same limit K and the same number of removed tuples. Three draws: 3,739 / 3,738 / 3,739 found; 15,
  20 and 19 queries change status between two draws, in both directions about equally.
- **The quads' corner effect against the spread:** 22 changes, 18 of them gains; between draws the gains and losses
  are 7-10 each. If the 22 changes were symmetric coin flips as between the draws, 18 or more gains would have a
  chance of 0.2% (sign test); this assumes independent queries, which neighbouring queries (5 m apart) are not.
  So the quads' gain is likely real but small; the triples' +5 / -4 is inside the spread.
- The gained queries have corners: median 7 (4-13) for the triples, 4 (0-9) for the quads; 2 of 22 changed quad
  queries have no corner (they change through the map: the corners add 36,082 quads and 70,576 triples to the map,
  the stop list limit K goes from 213 to 219 (quads) and 271 to 278 (triples), and the draw in every crowded cell
  changes).
- Validation for comparison ([spires_e2e.md](spires_e2e.md) 3.3): triples +7 / -1, quads +5 / -0 of 414. Test: triples
  +5 / -4, quads +18 / -4 of 3,827.

**Corners** ([corners_gs.md](../data/work/demos/corners_check/corners_gs.md)):

| Frames | Scans | Corners per scan: mean / median / p90 / largest | Scans with >= 1 corner |
|---|---|---|---|
| map keyframes | 2,237 | 3.36 / 2 / 9 / 18 | 1,472 (65.8%) |
| queries, all | 4,442 | 2.37 / 1 / 7 / 17 | 2,528 (56.9%) |
| queries A / B / B2 | 382 / 318 / 318 | 3.49 / 3.03 / 2.98 (mean) | 71.7% / 64.5% / 62.6% |
| queries C / D | 1,529 / 1,280 | 2.77 / 2.29 (mean) | 65.0% / 58.8% |
| queries E (not in map) | 615 | 0.21 / 0 / 1 / 6 | 104 (16.9%) |

- In-map queries with at least one corner: 2,424 of 3,827 (63.3%). The test queries have more corners than the
  validation queries (mean 2.37 against 1.02; validation 35.8% with a corner): the validation stretch is poorer in
  corners.
- Map: 68,699 objects + 1,027 merged corners (seen in at least 2 keyframes, merged within 0.6 m) = 154 corners per
  km (1,128 per km in the keyframes before the merge); objects 10,316 per km.

**Map on the GPU and engine time** ([quad_map_bytes.py](../scripts/study/quad_map_bytes.py) per method, fresh
process; runs of this study for the time):

| Method | Map on the GPU, MB (MB per km): objects / objects + corners | Map tuples after the stop list | Engine ms median / p90, objects / + corners | Candidates (median) | Working GPU memory, MB |
|---|---|---|---|---|---|
| triples | 66.7 (10.02) / 68.2 (10.24) | 3,346,806 / 3,417,382 | 5.73 / 14.70 against 5.71 / 10.82 | 19,618 / 19,886 | 9.6 / 9.6 |
| quads | 56.2 (8.44) / 57.2 (8.59) | 1,707,960 / 1,744,042 | 5.81 / 15.51 against 6.19 / 11.65 | 10,121 / 10,459 | 31.2 / 31.2 |

Times under load (shared GPU lock, load average 7-30 from the other agents): the same quads without corners gave 5.81,
4.10 and 2.66 ms median in three runs (seeds 0, 1, 2) on the same day. The engine-time difference of the corners is
not measurable this way; the candidate counts (+1.4% triples, +3.3% quads) bound it.

## 4. Freeway (Boreas Road Trip map, 57.36 km; 16,647 queries)

Found / near / wrong place / refused per set ([table_fw.md](../data/work/demos/corners_check/table_fw.md)):

| Cell | FA (5,679) | FB (588) | FC (4,955) | FE (247) | FN (5,178) | All: found / near / wrong / refused |
|---|---|---|---|---|---|---|
| triples, objects | 5,497 / 0 / 0 / 182 | 557 / 1 / 0 / 30 | 2,252 / 1 / 0 / 2,702 | 26 / 0 / 0 / 221 | 23 / 0 / 0 / 5,155 | 8,355 / 2 / 0 / 8,290 |
| triples, objects + corners | 5,496 / 0 / 0 / 183 | 557 / 1 / 0 / 30 | 2,252 / 1 / 0 / 2,702 | 26 / 0 / 0 / 221 | 24 / 0 / 0 / 5,154 | 8,355 / 2 / 0 / 8,290 |
| quads, objects | 5,342 / 0 / 0 / 337 | 550 / 0 / 0 / 38 | 1,773 / 9 / 0 / 3,173 | 19 / 1 / 0 / 227 | 12 / 1 / 0 / 5,165 | 7,696 / 11 / 0 / 8,940 |
| quads, objects + corners | 5,339 / 0 / 0 / 340 | 550 / 0 / 0 / 38 | 1,776 / 9 / 0 / 3,170 | 19 / 1 / 0 / 227 | 12 / 1 / 0 / 5,165 | 7,696 / 11 / 0 / 8,940 |

- FE and FN are the sets of the split more than 50 m from every map keyframe ("not in map" by the old label; under
  the user's rule an answer there is classified by its error). Answers: triples 49 (objects) and 50 (corners), all
  found; quads 33 in both cells (31 found, 2 near). No answer at a wrong place in any cell.
- Gained / lost: triples FA +1 / -2, FC +7 / -7, FE +1 / -1, FN +1 / -0, all +10 / -10; quads FA +0 / -3, FC +4 / -1,
  all +4 / -4. Every change is between found and refused. The changed queries have 0-3 corners (median 1 and 0); 3 of
  20 (triples) and 5 of 8 (quads) have none: these change through the map (the corners move the stop list limit K
  from 3,547 to 3,546 for the triples and from 1,381 to 1,382 for the quads, and with it the draw in the crowded
  cells).

**Gain per band of the distance to the map drive, FC** (nearest map keyframe; found, objects / objects + corners):

| Band, m | Queries | Triples | Gained / lost | Quads | Gained / lost |
|---|---|---|---|---|---|
| 15-20 | 466 | 365 / 363 | +0 / -2 | 278 / 279 | +1 / -0 |
| 20-25 | 427 | 331 / 331 | +0 / -0 | 266 / 266 | +0 / -0 |
| 25-30 | 61 | 60 / 60 | +0 / -0 | 59 / 59 | +0 / -0 |
| 30-35 | 710 | 452 / 452 | +2 / -2 | 383 / 384 | +1 / -0 |
| 35-40 | 1,023 | 386 / 387 | +1 / -0 | 286 / 286 | +0 / -0 |
| 40-45 | 1,693 | 564 / 565 | +4 / -3 | 423 / 423 | +1 / -1 |
| 45-50 | 575 | 94 / 94 | +0 / -0 | 78 / 79 | +1 / -0 |

The same table over all sets (0-5 m to beyond 150 m) is in table_fw.md: no band changes by more than 3 queries.

**Corners** ([corners_fw.md](../data/work/demos/corners_check/corners_fw.md)):

| Frames | Scans | Corners per scan: mean / median / p90 / largest | Scans with >= 1 corner |
|---|---|---|---|
| map keyframes | 22,003 | 0.09 / 0 / 0 / 7 | 1,475 (6.7%) |
| queries FA | 5,679 | 0.09 / 0 / 0 / 7 | 423 (7.4%) |
| queries FB | 588 | 0.31 / 0 / 1 / 4 | 144 (24.5%) |
| queries FC | 4,955 | 0.12 / 0 / 0 / 5 | 472 (9.5%) |
| queries FE | 247 | 0.19 / 0 / 1 / 2 | 43 (17.4%) |
| queries FN (Glen Shields frames) | 5,178 | 3.50 / 3 / 8 / 19 | 3,943 (76.1%) |

Map: 626,189 objects + 269 merged corners = 4.7 corners per km (35.8 per km in the keyframes before the merge);
objects 10,916 per km.

**Map on the GPU and engine time:**

| Method | Map on the GPU, MB (MB per km): objects / objects + corners | Map tuples after the stop list | Engine ms median / p90, objects / + corners | Candidates (median) | Working GPU memory, MB (median / largest) |
|---|---|---|---|---|---|
| triples | 357.5 (6.23) / 357.4 (6.23) | 27,501,606 / 27,518,661 | 7.48 / 11.24 against 7.73 / 12.05 | 368,225 / 367,331 | 81.4 / 197.5 against 81.4 / 197.4 |
| quads | 267.3 (4.66) / 267.5 (4.66) | 14,352,772 / 14,362,303 | 4.49 / 5.88 against 4.44 / 5.83 | 92,849 / 92,912 | 31.7 / 31.7 |

The engine times are from the runs `corner-fw-*-ref` and `corner-fw-*-corners` of this study (shared lock, under
load). The map MB differ by less than the rounding of the allocator (17,055 more triples, 9,531 more quads).

## 5. Extraction time and cost per km and per query

| Measurement | Scans | Corners per scan, s: median / mean / p90 | Objects per scan, s | Load average |
|---|---|---|---|---|
| Glen Shields test queries, during the extraction (6 workers) | 4,442 | 0.85 / 0.86 / 1.10 (object cache read, corners, merge, cache writes) | (cached) | median 15 |
| Freeway map and queries, during the extraction (5-6 workers) | 34,971 | 0.82 / 0.90 / 1.20 (map scans 0.89, query scans 0.65) | (cached) | median 23 |
| Freeway, bench of 150 scans spread over the frames, one process | 150 | 0.49 / 0.49 / 0.61 | 0.22 | 1.1 |
| Glen Shields test map and queries, bench of 150 scans, one process | 150 | 0.61 / 0.60 / 0.71 | 0.26 | 1.1 |

The benches ran at 14:35-14:39 with a load average of about 1 (the other agents were quiet); they are close to idle
but not certified idle.

Scale (rule 10): the corners add a fixed cost per query (one extraction per scan, 0.5-0.6 s on one processor thread
at a load average of 1, more than twice the objects' 0.22-0.26 s and about 100 times the engine time) and per km of
map 4.7 to 154 corners, +0 to +2.2% of the map on the GPU. Neither grows with the map area. Scan loading (read and
deskew): 0.02-0.03 s.

## 6. Changes to the code

Commits on the branch `worktree-agent-a4e2e67e390f314e8`:

- **Engine option `map_select.seed`** (`core/tuples.py`: `stable_random(tuples, seed=0)`, `tag_weighted_keys(...,
  seed=0)`, `select_map_tuples` reads `seed` for `cap_random` and rejects it for other rules). The start value of the
  splitmix64 mix is the splitmix64 finaliser of the seed, which is 0 for seed 0, so absent or 0 is the frozen draw
  bit by bit. A seed is part of the engine cache name only when set (through `map_select`). Purpose: the spread of
  the method between draws. Not a default of any method. Identity: section 2 (523 of 523 queries for 3 methods on
  validation; stop lists of the 6 stored engine caches recomputed tuple by tuple). Tests:
  [test_stop_seed.py](../tests/test_stop_seed.py).
- Not changed: tuple rule, descriptors, lookup, fits, votes, groups, count, decision, extractors, every frozen value.
- Scripts: [corners_extract.py](../scripts/study/corners_extract.py) (independent resumable workers, timing rows,
  `--split`, `--bench`), [run_corners_check.sh](../scripts/study/run_corners_check.sh),
  [corners_check.py](../scripts/study/corners_check.py) (tables), [corners_methods.py](../scripts/study/corners_methods.py)
  (also writes the two new configs; corners_gs.toml and configs/spires/e2e.toml come out unchanged).
- No crash or limit forced a change; the warm-up cap of 2026-11-19 was enough.

## 7. Not done, caveats

- One run per cell; the spread was measured for the quads on Glen Shields test only (3 draws). The triples' spread and
  the freeway spread were not measured.
- Engine times were measured under load; for the idle machine see the commands.
- The per-query sign test assumes independent queries; neighbouring queries share map tuples and scenery.
- The query corners were extracted from the cache; a live front-end would add the extraction time above to every query.
- Disk written: corner caches 0.53 GB, freeway corner map 1.1 GB, engine caches 3.3 GB, runs 0.9 GB, tables and
  timing rows 0.2 GB; about 6 GB in all (budget 30 GB).

## Commands

    # configs (frozen blocks), corner cache (resumable workers), maps and engine caches on the processor
    env -u PYTHONPATH uv run python scripts/study/corners_methods.py
    scripts/study/run_corners_check.sh extract configs/boreas/corners_check_gs.toml test 0 5
    scripts/study/run_corners_check.sh extract configs/boreas/corners_fw.toml all 0 5
    scripts/study/run_corners_check.sh prebuild configs/boreas/corners_fw.toml tri_corners_w1 v3nbq_corners_w1
    scripts/study/run_corners_check.sh prebuild configs/boreas/corners_check_gs.toml v3_quat_nb_q_seed1
    scripts/study/run_corners_check.sh prebuild configs/boreas/corners_check_gs.toml v3_quat_nb_q_seed2
    # runs (shared GPU lock); run ids as in the tables
    scripts/study/run_corners_check.sh run corner-gs-test-ref configs/boreas/corners_check_gs.toml test ours_gpu_tri_comb v3_quat_nb_q
    scripts/study/run_corners_check.sh run corner-gs-test-corners configs/boreas/corners_check_gs.toml test tri_corners_w1 v3nbq_corners_w1
    scripts/study/run_corners_check.sh run corner-gs-val-ref configs/boreas/corners_check_gs.toml validation ours_gpu_quad_comb ours_gpu_tri_comb v3_quat_nb_q
    scripts/study/run_corners_check.sh run corner-gs-test-seed1 configs/boreas/corners_check_gs.toml test v3_quat_nb_q_seed1
    scripts/study/run_corners_check.sh run corner-gs-test-seed2 configs/boreas/corners_check_gs.toml test v3_quat_nb_q_seed2
    scripts/study/run_corners_check.sh run corner-fw-tri-ref configs/boreas/corners_fw.toml all ours_gpu_tri_comb
    scripts/study/run_corners_check.sh run corner-fw-quad-ref configs/boreas/corners_fw.toml all v3_quat_nb_q
    scripts/study/run_corners_check.sh run corner-fw-tri-corners configs/boreas/corners_fw.toml all tri_corners_w1
    scripts/study/run_corners_check.sh run corner-fw-quad-corners configs/boreas/corners_fw.toml all v3nbq_corners_w1
    # checks and tables (data/work/demos/corners_check/)
    env -u PYTHONPATH uv run python scripts/study/corners_check.py identity \
        corner-gs-test-ref:v3_quat_nb_q=scale-v-gs-test-nbq:v3_quat_nb_q ...
    env -u PYTHONPATH uv run python scripts/study/corners_check.py stopcheck configs/boreas/corners_fw.toml:ours_gpu_tri_comb ...
    env -u PYTHONPATH uv run python scripts/study/corners_check.py corners gs     # and fw
    env -u PYTHONPATH uv run python scripts/study/corners_check.py table gs       # and fw
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/study/corners_check.py bytes gs                                  # and fw
    # timings on the idle machine (the lead): extraction per scan, and the engine under the exclusive lock
    env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/study/corners_extract.py \
        --config configs/boreas/corners_fw.toml --method tri_corners_w1 --bench 150
    scripts/tools/gpu_lock.sh exclusive scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python -m \
        ellipse_recog.eval.run --config configs/boreas/corners_fw.toml --methods ours_gpu_tri_comb tri_corners_w1 \
        v3_quat_nb_q v3nbq_corners_w1 --run-id corner-fw-idle-time
