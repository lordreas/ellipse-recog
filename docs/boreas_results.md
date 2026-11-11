# Boreas results (2026-11-11, all six query sets)

Single-frame place recognition without a prior on Boreas: one LiDAR scan plus
its forward image in, a map pose out, or "not in map". All seven planned
sequences are on disk and evaluated. Implementation details, deviations and
every intermediate number are in [boreas_log.md](boreas_log.md).

## Summary

1. **The setup works and the yardstick is good to about 5 cm.** ICP started
   at the ground-truth pose moves it by 4.8 cm (median).
2. **Camera retrieval is view-dependent, as hypothesised, in every
   condition.** `visual` (DINOv2 retrieval, LightGlue, PnP) finds the place
   for 87% of same-direction queries five days later and 66% across snow,
   rain, summer and night, but for at most 3% of opposite-direction queries
   in any set. With a map from both directions it recovers to 79%.
   MegaLoc, a trained retrieval model, in the same pipeline
   (`visual_megaloc`) is stronger in the same view (A 100%, C 92%) and
   equally view-dependent (2–4% in the opposite view).
3. **The tuple hash as ported does not work on real data** (at most 4%). The
   merged map is 6–9 times denser than one scan, so a query tuple almost never
   exists in the index.
4. **The first working variant** (`ours_single_check`: per-keyframe map
   tuples, map-rule query pool, loosened LiDAR objects, geometry only, one
   acceptance test per candidate) works well five days later (A 93%, B 97%,
   B2 76%) but drops across seasons (C 52%, D 43%). The cause is the
   acceptance test, not retrieval: in 93–100% of the failed condition
   queries the correct tuple is retrieved and fits, and is then rejected.
5. **`ours`** (user decision 2026-11-11) adds a refit before the decision, a
   lower assumed re-match rate and a pose polish; retrieval is unchanged.
   Test split:

   | | A | B | B2 | C (conditions, same view) | D (conditions, opposite view) |
   |---|---:|---:|---:|---:|---:|
   | finds the place | 100% | 100% | 93% | 84% | 78% |
   | within (0.25 m, 2°) **before ICP** | 98% | 97% | 89% | 82% | 76% |
   | best baseline, finds the place | 100% (Scan Context, filtered; MegaLoc) | 78% (BTC) | 67% (BTC) | 92% (MegaLoc) | 40% (BTC) |
   | best baseline within (0.25 m, 2°) before ICP | 97% (MegaLoc) | 46% (BTC) | 36% (BTC) | 73% (MegaLoc) | 20% (BTC) |

   Its median error before ICP is 6–10 cm and 0.1°.
6. **No wrong answers.** No variant of `ours` returned a wrong pose (0 of
   3,279 answers for the best variant) or accepted any of the 615 not-in-map
   queries. BTC shares this property; Scan Context, STD and the two camera
   baselines need a score threshold.
7. **Where baselines are ahead: same-view queries.** MegaLoc with local
   matching finds the place for 100% of same-view queries in snow, rain and
   summer (`ours`: 77%, 97%, 81%) and for 100% of the
   hold-out same-view queries (92%). At night it drops to 67% (82%). Scan
   Context with a point filter, followed by ICP, is also ahead in rain,
   summer and night (98–100%). In the opposite view every baseline is behind
   (at most 78% five days later, at most 52% across conditions).
8. **Speed is not a selling point yet.** Retrieval and verification take
   21 ms (median) when the answer is found, but object extraction adds
   0.34–0.41 s per scan in Python, failed queries use the whole 2 s budget,
   and not-in-map queries take 1.5 s. BTC takes 0.2 s in every case. A first
   GPU benchmark evaluates every candidate of a query in at most 75 ms
   (validation queries, extraction not included); see the Time section.

**Hold-out check of item 5.** The verification changes were designed after
looking at failed C and D test queries, so those sets are not a clean test
for this variant. Three sessions that nothing had used were therefore added
(a second winter, a second summer, one year after the map), and all
configurations were frozen before the first of their frames was read:

| method | same view (H, 1,352 queries) | opposite view (HD, 1,018 queries) |
|---|---|---|
| ours | 92% [89–95], 89% within (0.25 m, 2°) before ICP | 90% [87–93], 86% |
| ours_single_check | 80% [75–84], 59% | 69% [62–75], 52% |
| scan_context_filtered | 99% [98–100], 7% (99% after ICP) | 43% [37–49], 0% (40% after ICP) |
| btc | 61% [56–66], 48% | 52% [47–57], 29% |
| std | 54% [49–59], 15% | 37% [33–41], 6% |
| visual (camera) | 90% [87–92], 78% | 3% [2–4], 0% |
| visual_megaloc (camera) | 100% [100–100], 96% | 4% [2–5], 0% |

Per session, `ours` reaches 99 / 99% (winter, same / opposite
view), 81 / 79% (summer) and 96 / 92% (one year later). It gave no wrong
answer in 2,165 answers. The hold-out agrees with sets C and D. `visual`
gave 658 wrong poses in 1,895 answers and `visual_megaloc` 733 in 2,119
(none of them in the same view, 733 of 770 answers in the opposite view).
The MegaLoc row was added after the freeze and nothing about it was tuned.
All runs except the MegaLoc runs shared the machine with other runs, which
matters for methods with a time budget.

## Setup

- **Map:** outbound leg of `boreas-2020-11-26-13-58`, 2,237 keyframes (2 m).
- **Query sets** (one query per 10 m):

  | set | view | session | queries (test split) |
  |---|---|---|---:|
  | A | same | `2020-12-01`, five days later | 451 (382) |
  | B | opposite | return leg of the map session | 339 (318) |
  | B2 | opposite | `2020-12-01` | 339 (318) |
  | C | same | snow `2021-01-26`, rain `2021-04-29`, summer `2021-07-20`, night `2021-09-14` | 1,746 (1,529) |
  | D | opposite | the same four sessions | 1,366 (1,280) |
  | E | not in map | `2022-08-05`, other roads | 724 (615) |

- **Validation region:** the first 15% of the route (for E: the first 15% of
  frames). All tables use the **test split** unless stated.
- **Output and scoring:** one pose and one score per query. A copy is refined
  with one common ICP, and both are scored against ground truth.
- **Levels:** place (within 15 m), (0.5 m, 5°), (0.25 m, 2°).
- **Budget:** 2 s for the back-end.

## Methods in the tables

| row | what it is |
|---|---|
| `scan_context_top50` | Scan Context, 50 ring-key candidates |
| `scan_context_filtered` | the same after removing isolated points (0.5 m voxels with fewer than 3 points) from map and query scans; filter chosen on the validation region |
| `btc`, `std` | released BTC / STD cores, upstream outdoor configurations, single scans, their plane ICP off |
| `visual` | whitened GeM-DINOv2 retrieval (top 50), SuperPoint + LightGlue, PnP; forward camera only |
| `visual_megaloc` | the same pipeline with the MegaLoc global descriptor (trained for place recognition, used as released) |
| `ours_single_check` | tuple hash with per-keyframe map tuples and the map-rule query pool on LiDAR objects (about 200 per scan); geometry only; one acceptance test per candidate. This was `ours` until the evening of 2026-11-11 |
| `ours_refit_polish` | the same plus: a hypothesis that fails acceptance is refitted on its matches and tested again; after acceptance the pose is polished on landmark matches |
| `ours` | the same with the verifier's assumed re-match probability lowered from 0.8 to 0.6 (user decision 2026-11-11) |

The polish matches objects to map objects; it is not a dense registration.

Names in the run directories: results recorded before the rename carry the
name `ours_refit_p06_polish` for `ours` and `ours` for `ours_single_check`.
A check after the rename gave the same answer and the same pose for all 90
validation queries of A and B.

## Main tables (test split)

Share of queries (%) for which the method **finds the place** (within 15 m).
Brackets: 95% block-bootstrap interval over 100 m route blocks. After the
common ICP, almost every one of these is within (0.25 m, 2°).

| method | A | B | B2 | C | D |
|---|---:|---:|---:|---:|---:|
| scan_context_top50 | 82 [69–92] | 63 [53–73] | 51 [40–62] | 71 [64–78] | 35 [30–40] |
| scan_context_filtered | **100** | 44 [34–55] | 43 [34–53] | 79 [73–85] | 27 [23–32] |
| btc | 84 [77–90] | 78 [73–84] | 67 [59–74] | 60 [56–63] | 40 [36–44] |
| std | 77 [70–83] | 57 [48–65] | 43 [36–50] | 47 [43–51] | 28 [24–31] |
| visual | 87 [83–90] | 3 [1–6] | 1 [0–3] | 66 [61–71] | 1 [0–2] |
| visual_megaloc | **100** | 4 [2–7] | 3 [1–5] | **92** [89–95] | 2 [1–4] |
| ours_single_check | 93 [89–96] | 97 [94–100] | 76 [70–83] | 52 [46–57] | 43 [37–48] |
| ours_refit_polish | 98 [97–99] | 98 [96–100] | 88 [83–93] | 64 [59–69] | 57 [51–63] |
| **ours** | **100** [99–100] | **100** [99–100] | **93** [88–96] | 84 [81–87] | **78** [74–82] |

Share within **(0.25 m, 2°) before ICP / after ICP** (%):

| method | A | B | B2 | C | D |
|---|---:|---:|---:|---:|---:|
| scan_context_top50 | 6 / 82 | 0 / 60 | 0 / 50 | 6 / 70 | 0 / 33 |
| scan_context_filtered | 9 / 100 | 0 / 42 | 0 / 40 | 6 / 77 | 0 / 24 |
| btc | 69 / 84 | 46 / 78 | 36 / 67 | 45 / 59 | 20 / 40 |
| std | 25 / 77 | 9 / 56 | 8 / 43 | 11 / 46 | 3 / 27 |
| visual | 75 / 87 | 0 / 1 | 0 / 0 | 49 / 65 | 0 / 0 |
| visual_megaloc | **97** / 100 | 0 / 3 | 0 / 1 | 73 / 91 | 0 / 1 |
| ours_single_check | 66 / 93 | 67 / 97 | 58 / 76 | 39 / 51 | 35 / 43 |
| ours_refit_polish | 98 / 98 | 98 / 98 | 88 / 88 | 64 / 64 | 57 / 57 |
| **ours** | **98** / 100 | **97** / 100 | **89** / 93 | **82** / 83 | **76** / 78 |

Median error of the place-level successes, before ICP:

| method | A | B | B2 | C | D |
|---|---|---|---|---|---|
| btc | 0.14 m, 0.35° | 0.17 m, 1.63° | 0.21 m, 1.60° | 0.16 m, 0.40° | 0.21 m, 1.60° |
| visual | 0.10 m, 0.11° | (wrong) | (wrong) | 0.14 m, 0.18° | (wrong) |
| visual_megaloc | 0.08 m, 0.09° | (wrong) | (wrong) | 0.13 m, 0.17° | (wrong) |
| ours_single_check | 0.16 m, 0.34° | 0.17 m, 0.41° | 0.17 m, 0.37° | 0.17 m, 0.37° | 0.15 m, 0.31° |
| ours | 0.06 m, 0.09° | 0.07 m, 0.10° | 0.10 m, 0.11° | 0.10 m, 0.12° | 0.09 m, 0.13° |

Scan Context returns a keyframe pose (0.7 m off in the same direction, about
5 m in the opposite one), so it reaches the pose levels only after ICP.

## Conditions per session (test split)

Each cell: finds the place / within (0.25 m, 2°) before ICP (%).

**Set C, same view**

| method | snow | rain | summer | night |
|---|---|---|---|---|
| scan_context_filtered | 17 / 1 | **100** / 6 | **98** / 11 | **99** / 7 |
| btc | 70 / 49 | 74 / 60 | 47 / 35 | 48 / 35 |
| std | 37 / 5 | 70 / 22 | 40 / 8 | 40 / 9 |
| visual | 70 / 48 | 95 / 86 | 75 / 58 | 23 / 3 |
| visual_megaloc | **100** / **89** | **100** / **97** | **100** / **93** | 67 / 13 |
| ours_single_check | 20 / 18 | 83 / 59 | 49 / 38 | 54 / 41 |
| ours | 77 / 75 | 97 / 93 | 81 / 79 | 82 / **79** |

**Set D, opposite view**

| method | snow | rain | summer | night |
|---|---|---|---|---|
| scan_context_top50 | 5 / 0 | 64 / 0 | 34 / 0 | 38 / 0 |
| btc | 50 / 24 | 56 / 30 | 26 / 13 | 29 / 15 |
| std | 24 / 3 | 41 / 4 | 23 / 2 | 23 / 3 |
| visual | 1 / 0 | 2 / 0 | 1 / 0 | 1 / 0 |
| visual_megaloc | 3 / 0 | 3 / 0 | 2 / 0 | 1 / 0 |
| ours_single_check | 25 / 23 | 66 / 50 | 39 / 32 | 42 / 34 |
| ours | **82** / **82** | **90** / **89** | **69** / **65** | **70** / **69** |

- For the LiDAR methods the "night" session behaves like the summer one. It
  was recorded in September, so the likely driver is foliage, not light.
- Snow is the hardest condition for Scan Context (5–17%) and for
  `ours_single_check` (20–25%).
- The camera baselines are weakest at night. For MegaLoc the loss is in the
  local matching: the correct keyframe is among its 50 candidates for every
  night query, and the pose is found for 67%.
- The point filter helps Scan Context in the same view but hurts it in the
  opposite view on the test split (B 63 → 44%, D 35 → 27%), although it had
  helped there on the validation region.

## Not-in-map queries and wrong answers (test split)

| method | wrong answers of all answers (all six sets) | answers to the 615 not-in-map queries | at the validation threshold: found (C+D) / precision (C+D) / not-in-map accepted |
|---|---:|---:|---|
| ours_single_check / ours_refit_polish / ours | **0** of 2,242 / 2,682 / 3,279 | **0** | no threshold needed |
| btc | **0** of 2,211 | **0** | no threshold needed |
| scan_context_filtered | always answers | 615 | 46% / 92% / 0 |
| std | 2,382 of 4,062 | 553 | 17% / 99% / 0 |
| visual | 1,201 of 2,569 | 237 | 34% / 88% / 8 |
| visual_megaloc | 1,415 of 3,253 | 316 | 47% / 89% / 20 |

The threshold is the lowest score with place-level precision of at least 99%
on the validation queries of C, D and E.

The wrong answers of the camera baselines come from the opposite view and
from the not-in-map set. `visual_megaloc` gave 10 wrong poses in 1,796
same-view answers (A and C) and 1,089 in 1,141 opposite-view answers (B, B2
and D).

## Image retrieval alone (test split)

Share of queries (%) for which a retrieved map keyframe lies within 15 m of
the true position, without local matching (`scripts/boreas/retrieval_recall.py`):

| global descriptor | candidates | A | B | B2 | C | D |
|---|---|---:|---:|---:|---:|---:|
| MegaLoc | first | 100 | 2 | 2 | 96 | 2 |
| MegaLoc | first 50 | 100 | 23 | 20 | 100 | 25 |
| whitened GeM-DINOv2 (`visual`) | first | 17 | 2 | 1 | 6 | 1 |
| whitened GeM-DINOv2 (`visual`) | first 50 | 84 | 25 | 21 | 69 | 20 |

- With the 25 m radius that image-retrieval papers use, the first MegaLoc
  candidate is correct for 100% (A) and 97% (C) of same-view queries and
  for 3–5% of opposite-view queries.
- Per session in set C, the first MegaLoc candidate is correct for 100% of
  the snow, rain and summer queries and for 85% of the night queries.
- The untrained descriptor of `visual` depends on the local matching of 50
  candidates; its first candidate is correct for 17% of the A queries.
- A list of 50 candidates out of 2,237 keyframes contains a keyframe within
  15 m for 20–25% of opposite-view queries, but the local matching does not
  find a pose from the reversed view.

## Time

| | `ours` | btc | scan_context_filtered |
|---|---|---|---|
| per-scan extraction | 0.34–0.41 s (Python object extraction) | included below | included below |
| answer found | 21 ms median, 0.28 s at the 90th percentile | 0.20 s | 0.03 s, plus ICP |
| in-map query not found | 2 s (the budget) | 0.18 s | always answers |
| not-in-map query | 1.5 s median | 0.07 s | always answers |

- Common ICP: 0.09 s (median) per answered query in these runs.
- `visual_megaloc` takes 1.5 s per query (median; 1.8 s at the 95th
  percentile) on the GPU: 16 ms for the global descriptor, 2 ms for the
  search and the rest for local matching of 50 candidates.
- The extraction is dominated by one clustering step. A range-image
  clustering option brings it from 0.29 s to 0.12 s but yields a different
  segmentation (424 instead of 197 objects per scan); its accuracy is not
  evaluated yet.
- An earlier, stricter variant of `ours` kept 77 / 90 / 57% (A / B / B2) at a
  0.1 s back-end budget against 83 / 92 / 64% at 2 s; the sweep has not been
  repeated for the current variants.

**Benchmark, 2026-11-11: every candidate in one batch on the GPU**
(`scripts/bench/exhaustive_gpu.py`, validation queries, PyTorch operations
without custom kernels, object extraction not included). All query tuples are
looked up, all candidates (34,000 at the median) are fitted and counted
against the map, and the unchanged acceptance test runs on the eight best.

| back-end time | sequential search (`ours`) | every candidate on the GPU |
|---|---:|---:|
| answer found: median / maximum | 22 ms / 2.0 s | 28 ms / 65 ms |
| in map, no answer: median / maximum | 2.0 s / 2.0 s | 23 ms / 75 ms |
| not in map: median / maximum | 2.0 s / 2.0 s | 6 ms / 59 ms |

It finds every validation query that the sequential search finds and four
more in set C, with no wrong answer and no not-in-map query accepted. The
numbers are from the validation region only; a run on the test split needs
the path as a registered method. Details and the pose-vote measurement are in
boreas_log.md.

## Control: map from both directions

All 796 `2020-12-01` queries are then same-view (all splits):

| method | finds the place | (0.25 m, 2°) before / after ICP |
|---|---:|---:|
| btc | 83 | 64 / 83 |
| scan_context_top50 | 85 | 7 / 85 |
| std | 65 | 19 / 65 |
| visual | 79 | 65 / 79 |
| ours_single_check | 98 | 53 / 98 |

`visual` goes from 1% on B2 to 79% here, on the same queries: its failure was
the viewing direction, nothing else.

## Why the port failed, and why `ours_single_check` failed across seasons

**The port** (audit, 60 queries per set, ported map-tuple rule):

| landmarks | per frame | within 0.2 m of a map landmark (A / B) | map landmarks in range | query tuples found in the index |
|---|---:|---:|---:|---:|
| L1 LiDAR corners | 400 | 18.5 / 16.4% | 3,700 | 0.2% |
| L2 image corners | 338 / 282 | 19.0 / 9.4% | 2,500 | 0.9 / 0.4% |
| L3 LiDAR objects | 41 / 44 | 27.6 / 30.7% | 343 | 1.6 / 2.7% |

The merged map is 6–9 times denser than one scan, so a query anchor's nearest
neighbours are not its counterpart's nearest neighbours in the map. Building
map tuples per keyframe and letting the query enumerate combinations from one
more neighbour fixes that. LiDAR landmarks repeat equally well in both
directions; image corners lose half their repeatability in the opposite view.

**`ours_single_check` across seasons** (ground truth used for the diagnosis only; the
re-match share is from same-view test queries, the other two columns from 30
failed C and D test queries per session):

| session | share of a scan's objects that re-match the map at the true pose | failed queries with a correct tuple retrieved and fitted | failed queries where the verifier accepts a correct tuple |
|---|---:|---:|---:|
| 5 days later (A) | 71% | | |
| rain | 68% | 100% | 7% |
| summer | 59% | 93% | 0% |
| night | 58% | 93% | 0% |
| snow | 43% | 100% | 3% |

The ported verifier assumes that 80% of the objects re-match and tests each
hypothesis at the pose fitted from four objects, which is too rough for
distant objects to fall within the match radius. Refitting on the matches
before deciding, lowering the assumed rate to 0.6 and polishing the accepted
pose recovers most of these queries without producing a wrong answer.

## Ablations on A, B, B2 (test split, finds the place, %)

| variant | A | B | B2 |
|---|---:|---:|---:|
| ported tuple hash on LiDAR corners / image corners / LiDAR objects | 2 / 0 / 2 | 1 / 0 / 4 | 1 / 0 / 1 |
| feature-first on the same landmarks (L1 / L2-clip / L3-clip) | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| association without index (L1 / L2-clip / L3-clip) | 1 / 3 / 6 | 0 / 0 / 5 | 1 / 0 / 0 |
| + keyframe tuples and map-rule query (about 40 objects per scan) | 34 | 53 | 18 |
| + triangles instead of 4-point tuples | 38 | 58 | 19 |
| + looser object filter (4-point tuples) | 83 | 92 | 64 |
| + still looser object filter (about 200 objects per scan) = `ours_single_check` | 93 | 97 | 76 |
| + refit and polish | 98 | 98 | 88 |
| + re-match probability 0.6 = `ours` | 100 | 100 | 93 |

CLIP features on the objects made no difference to the tuple hash (identical
results with the purely geometric feature).

## Comparison with published numbers

No paper evaluates our exact task (single frame, no prior, pose accuracy,
explicit opposite-view sets). The closest, with sources, are in
[boreas_published_numbers.md](boreas_published_numbers.md).

- **Scan Context on Boreas:** Ma et al. (T-IV 2024) report 97.4% top-1 within
  4 m with 2020-11-26 as reference; RaLF reports 0.89 R@1 within 3 m. Our
  first implementation reached 82% on A. With the isolated-point filter it
  reaches 100% on A and 98–100% in rain, summer and night, in line with Ma
  et al. In snow it stays at 17%, while they report high recall with the
  snow session too (96.6% with snow as the reference); we have not explained
  the difference.
- **Learned LiDAR descriptors on Boreas** (not implemented here): ITDNet shows
  that reverse traversals cut OverlapTransformer/CVTNet R@1 from 0.16–0.22
  to 0.10–0.17 (snow sequence), the same direction effect.
- **BTC / STD:** no Boreas numbers exist. On MulRan, Outram-GSF reports
  success (< 5 m, < 10°) of 20–65% for BTC and 18–50% for STD. Ours are
  40–84% (BTC) and 28–77% (STD). STD's own paper (KITTI 00) shows about
  0.2 m / 0.5° before its ICP; our 0.35–0.64 m median is coarser.
- **Image retrieval on Boreas:** DXPR reports DINOv2-SALAD retrained on Boreas
  at 71.5% R@1 within 5 m across sequences, without separating directions.
  Our untrained, whitened DINOv2-GeM with LightGlue reaches 87% (same
  direction, five days later), 66% (same direction, conditions) and 1–3%
  (opposite direction).
- **MegaLoc:** its paper reports the share of queries whose first retrieved
  image is within 25 m as 91.0% (MSLS val), 94.1% (Pitts30k), 96.5%
  (Tokyo 24/7) and 52.8% (SF-XL night), and names database images that show
  only one direction as a failure case. Ours with the same criterion: 100%
  (A), 97% (C; 85% within 15 m at night) and 3–5% in the opposite view.
- **Object association (ROMAN, Kimera-Multi):** CLIPPER reaches 9% overall
  and 0% for opposite-direction pairs; ROMAN reaches 29% and 19%. Our
  no-index `association` on L3 objects (6% / 5% / 0%) is in the same range.

## Open points

1. **Camera-only variant of `ours`.** First attempt (2026-11-11): objects from
   monocular depth (Depth Anything 3, metric model). The depth is usable
   (scale within about 10%, 3–7% median relative error after scale alignment
   on eight frames), but one forward image gives only 2–16 compact objects,
   most of them vehicles, against about 200 in a full LiDAR scan. Image
   corners with exact LiDAR depth reach 29% in the same view and 0% in the
   opposite view with the improved pipeline, so corners with monocular depth
   are not promising either. The first place-recognition run of the
   camera-only variant gave 0% on the validation queries of A, B and B2: a
   median image has 6 objects, and one of them is found again in the map.
   See boreas_log.md.
2. **Baselines that are missing or weak:** learned LiDAR descriptors
   (BEVPlace++, LoGG3D-Net), Outram; BTC and STD with accumulated scans; the
   unexplained Scan Context result in snow.
3. **Speed:** object extraction (0.34–0.41 s) is now the largest part. The
   2 s cost of unanswered queries disappears when every candidate is evaluated
   in one batch on the GPU (benchmark in the Time section); this path is not a
   registered method yet.
4. **Same-view queries:** MegaLoc with local matching (100% in snow, rain
   and summer) and filtered Scan Context plus ICP (98–100% in rain, summer
   and night) are ahead of `ours` (77–97%). More repeatable
   objects in snow and under foliage change is the lever. A camera candidate
   list as a second source of hypotheses for the same verifier is another
   option; it is not tested.
5. **A second dataset** is needed before a submission.

## Reproduce

```bash
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml \
    --methods ours btc --sets A B B2 C D E --split all --run-id <id>   # main rows
env -u PYTHONPATH uv run python scripts/boreas/results_table.py data/work/runs/<run> ... --sets C D
env -u PYTHONPATH uv run python scripts/boreas/condition_table.py data/work/runs/<run> ...
env -u PYTHONPATH uv run python -m ellipse_recog.viz.play data/work/runs/imp17-ours_refit_p06_polish-c \
    --method ours_refit_p06_polish --only failures
```

Run directories (logs, manifests, per-query rows, overlay payloads) are under
`data/work/runs/`. The merged report with figures for all rows above is
`data/work/runs/merged-all/`.
