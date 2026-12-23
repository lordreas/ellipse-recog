# Boreas results (2026-11-12, all six query sets and the hold-out)

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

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
5. **`ours`** (user decision 2026-11-11; sequential search with a 2 s
   budget) adds a refit before the decision, a lower assumed re-match rate
   and a pose polish. Test split: A 100%, B 100%, B2 93%, C 84%, D 78%.
6. **New on 2026-11-12: one decision per query from pose votes, on the GPU
   (`ours_vote`).** Map, objects, tuples and candidates are those of `ours`.
   All candidates vote for a pose; each of the 8 largest vote groups gets one
   pose fit on the object pairs of all its tuples, one match count and one
   threshold test. Work per query is fixed; there is no time budget. Test
   split, finds the place / within (0.25 m, 2°) **before ICP**:

   | | A | B | B2 | C (conditions, same view) | D (conditions, opposite view) |
   |---|---:|---:|---:|---:|---:|
   | `ours` | 100 / 98 | 100 / 97 | 93 / 89 | 84 / 82 | 78 / 76 |
   | `ours_vote` | 100 / 100 | 100 / 100 | 98 / 98 | 97 / 94 | 95 / 90 |
   | `ours_vote_dense` (map tuples from 3 of 7 neighbours) | 100 / 100 | 100 / 100 | 99 / 99 | 98 / 95 | 97 / 93 |
   | BEVPlace++, 50 candidates (LiDAR, learned) | 100 / 90 | 100 / 51 | 100 / 42 | 97 / 76 | 95 / 40 |
   | MegaLoc with local matching (camera) | 100 / 97 | 4 / 0 | 3 / 0 | 92 / 73 | 2 / 0 |

7. **A learned LiDAR baseline is level at the place level.** BEVPlace++ with
   its released KITTI weights finds the place as often as `ours_vote` in
   every set, also in the opposite view, and more often on the hold-out
   same-view queries (99.8% against 96–98%). The earlier margin of `ours`
   over the baselines in the opposite view (22–38 points over BTC) does not
   hold against it. `ours_vote` is ahead in four points: no wrong answer,
   pose before ICP, snow (98–99% against 84–89%) and time. When no wrong
   answer is allowed, `ours_vote` finds more in B, B2, C, D and on the
   hold-out opposite view (96.5% against 94.9%), and BEVPlace++ more on the
   hold-out same view (99.8% against 96.3%).
8. **No wrong answers.** No variant of `ours` returned a wrong pose (0 of
   3,712 answers for `ours_vote` on the test split, 0 of 2,284 on the
   hold-out) or answered any of the 615 not-in-map queries. BEVPlace++ always
   answers; at the threshold with no wrong answer on validation it gives 4
   wrong answers in 3,697 on the test split and 1 in 2,345 on the hold-out.
   BTC also has none; Scan Context, STD and the camera baselines need a
   threshold.
9. **Time.** The whole query runs on the GPU with custom CUDA kernels and
   takes 2.4 ms at the median and 3.7 ms at most, from the scan points to
   the pose (idle machine, 523 validation queries): 0.8 ms for the objects
   (264 ms on the processor, identical objects) and 1.6 ms for candidates,
   votes and the decision. With a map 64 times larger (synthetic distractor
   areas, 119 million tuples) it takes 7.5 ms, with no wrong answer. `ours` needed 281 ms at the median and 2 s plus
   the extraction for a query without answer. BEVPlace++ takes 42 ms with 50
   candidates and 21 ms with one, Scan Context 28 ms, BTC 120 ms, MegaLoc
   1.2 s.
10. **Two-stage method (`ours_two_stage`).** The misses of `ours_vote` and
    of BEVPlace++ do not overlap: every in-map query of the test split is
    found by at least one of them. The object count of the vote-first
    decision verifies a BEVPlace++ pose with the unchanged acceptance line:
    it accepts 3,699 of 3,719 correct poses and none of the 108 wrong and
    615 not-in-map poses (test split). The two-stage method answers with
    `ours_vote` and, only without an answer, with the verified and refitted
    BEVPlace++ pose. Test split: 3,826 of 3,827 in-map queries found (A, B,
    B2, C 100%, D 99.9%), no wrong answer, no not-in-map query answered;
    95–100% within (0.25 m, 2°) before ICP. Hold-out, one run: 99.85% (same
    view) and 99.80% (opposite view), no wrong answer. Time: 2.6 ms when
    the first stage answers; the second stage (44 ms) runs for 3% of the
    in-map test queries and for every not-in-map query (mean 9 ms per test
    query).
11. **Camera-only query: not solved.** The detectors give enough landmarks
    (with exact depth, 59–67% are found again in the opposite view); the
    depth of a single image is the limit (poles are off by 3–5 m). An
    exhaustive search over all map poses, the upper bound for any retrieval,
    ranks the true pose first for 2–5% of opposite-view images with
    monocular depth, 26% with a 0.3 m stereo pair (error model) and 41–55%
    with exact depth. A corner submap from 6 s of driving reaches 56% with
    perfect odometry and 14% with a simple camera-only odometry. Details are
    in the section "Camera-only query".
12. **Triples with the known vertical find nearly everything (added
    2026-11-12 in the afternoon).** `ours_engine_tri` uses tuples of three
    objects with a 5-number descriptor that assumes the LiDAR z axis is the
    vertical (tilt on Boreas 1.6° median); the rest is the vote-first
    decision in the shared engine. Frozen on validation, then one run on the
    test split: A 100, B 100, B2 100, C 99.9, D 99.5% found (3,818 of 3,827
    in-map queries; `ours_vote` 3,712), no wrong answer, none of the 615
    not-in-map queries answered; (0.25 m, 2°) before / after ICP: A 100/100,
    B 100/100, B2 99.4/100, C 97.9/98.2, D 98.1/99.5%. With 50% and 30% of
    the query objects kept (validation) it finds 312 and 180 of 414, against
    193 and 37 for `ours_vote`. One geometric stage reaches the level of the
    two-stage method. Not yet done: the hold-out sets, a kernel version (the
    PyTorch engine takes 16 ms per query on the idle machine, the same as
    the quads in that engine). Details: boreas_log.md, section "Day of
    2026-11-12", and [demo_status.md](demo_status.md).

**Hold-out.** The verification changes of `ours` were designed after looking
at failed C and D test queries. Three sessions that nothing had used were
therefore added (a second winter, a second summer, one year after the map).
Every configuration was frozen before its hold-out run, ran once, and no
hold-out query was inspected:

| method | same view (H, 1,352 queries) | opposite view (HD, 1,018 queries) | wrong answers |
|---|---|---|---:|
| ours_two_stage | 99.85% [99.5–100], 98% within (0.25 m, 2°) before ICP | 99.80% [99.5–100], 96% | 0 of 2,366 |
| ours_two_stage_dense | 99.85% [99.5–100], 98% | 99.80% [99.5–100], 98% | 0 of 2,366 |
| ours_vote | 96% [95–98], 95% | 97% [95–98], 93% | 0 of 2,284 |
| ours_vote_dense | 98% [96–99], 96% | 98% [96–99], 96% | 0 of 2,315 |
| ours_gpu | 94% [91–96], 93% | 92% [89–94], 90% | 0 of 2,198 |
| ours | 92% [89–95], 89% | 90% [87–93], 86% | 0 of 2,165 |
| ours_single_check | 80% [75–84], 59% | 69% [62–75], 52% | 0 |
| bevplace_top50 | 99.9% [99.6–100], 82% (99.9% after ICP) | 98.9% [97.6–99.8], 42% (98.8% after ICP) | 13 of 2,370; at the threshold 1 of 2,345 (found 99.8% / 97.7%) |
| scan_context_filtered | 99% [98–100], 7% (99% after ICP) | 43% [37–49], 0% (40% after ICP) | always answers |
| btc | 61% [56–66], 48% | 52% [47–57], 29% | 0 |
| std | 54% [49–59], 15% | 37% [33–41], 6% | – |
| visual (camera) | 90% [87–92], 78% | 3% [2–4], 0% | 658 of 1,895 |
| visual_megaloc (camera) | 100% [100–100], 96% | 4% [2–5], 0% | 733 of 2,119 |

Per session (winter / summer / one year later), `ours_vote` reaches 99.6 /
91.3 / 98.0% in the same view and 99.7 / 92.3 / 97.4% in the opposite view;
`ours_vote_dense` 99.8 / 94.7 / 98.4% and 99.7 / 94.7 / 98.8%; `ours` 99 /
81 / 96% and 99 / 79 / 92%. The summer session is the weak one for the
tuple hash; BEVPlace++ reaches 98–100% there. The camera baselines give
their wrong poses in the opposite view (`visual_megaloc`: none in the same
view, 733 of 770 answers in the opposite view). The MegaLoc, BEVPlace++ and
GPU rows were added after the first freeze; nothing about them was tuned on
the hold-out. The runs of 2026-11-11 shared the machine with other runs,
which matters for methods with a time budget.

Limit of the two-stage hold-out rows: the idea came from a table of which
method finds which query, computed for the test split and the hold-out in
one step. So it was known before the design that no hold-out query is
missed by both methods. The rows test only whether the object count
verifies the BEVPlace++ poses there (1,350 of 1,352 and 1,016 of 1,018 in
map found; per session 100.0 / 99.6 / 100.0% and 100.0 / 99.4 / 100.0%).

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
| `ours_gpu` | `ours` with every candidate evaluated in one batch by CUDA kernels; the unchanged acceptance test of `ours` runs on the 8 candidates with the highest match counts; no time budget |
| `ours_vote` | same map, objects, tuples and candidates; decision from pose votes: 8 largest vote groups, one pooled pose fit and one match count per group, accepted if `count >= 20 + 0.16 N` (N = query objects); line set on the validation split |
| `ours_vote_dense` | `ours_vote` with map tuples from 3 of the 7 nearest objects (6.15 million tuples, not 1.90 million); query tuples unchanged; line `15 + 0.17 N` |
| `ours_two_stage` | first `ours_vote` in its kernel version with live GPU extraction; only if it has no answer, BEVPlace++ (50 candidates, no inlier threshold) gives a pose, and the object count verifies it: nearest map object per query object within 4 m, rigid fit, the same at 0.8 m twice, one count, the line `20 + 0.16 N` of `ours_vote`, pose refitted. Nothing was tuned for the second stage |
| `ours_two_stage_dense` | the same with `ours_vote_dense` as the first stage |
| `ours_vote_feat` | `ours_vote` with the geometric object feature: a candidate votes only if the mean feature cosine of its four object pairs is at least 0.935, and a match counts only at a cosine of at least 0.95; line `2 + 0.14 N` (ablation) |
| `bevplace` | BEVPlace++ (official code, released KITTI weights): bird's-eye-view image, global descriptor, first candidate, local features with RANSAC for x, y, yaw; height, roll and pitch from the map keyframe |
| `bevplace_top50` | the same with a pose check on the first 50 candidates; the candidate with the most inliers wins (number of candidates chosen on validation, as for the other baselines) |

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
| bevplace | 99 [98–100] | 92 [86–97] | 90 [82–96] | 94 [91–96] | 83 [79–87] |
| bevplace_top50 | **100** | **100** [99–100] | **100** | 97 [95–99] | 95 [93–98] |
| ours | **100** [99–100] | **100** [99–100] | 93 [88–96] | 84 [81–87] | 78 [74–82] |
| ours_gpu | **100** | **100** [99–100] | 95 [91–98] | 87 [84–89] | 80 [76–84] |
| **ours_vote** | **100** | **100** | 98 [96–100] | 97 [96–98] | 95 [93–96] |
| ours_vote_dense | **100** | **100** | 99 [98–100] | 98 [97–99] | 97 [95–98] |
| **ours_two_stage** | **100** | **100** | **100** | **100** | **99.9** |
| ours_two_stage_dense | **100** | **100** | **100** | **100** | **100** |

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
| bevplace | 89 / 99 | 46 / 92 | 38 / 90 | 70 / 92 | 33 / 82 |
| bevplace_top50 | 90 / 100 | 51 / 99 | 42 / 100 | 76 / 95 | 40 / 95 |
| ours | 98 / 100 | 97 / 100 | 89 / 93 | 82 / 83 | 76 / 78 |
| ours_gpu | **100** / 100 | **100** / 100 | 93 / 95 | 86 / 85 | 79 / 80 |
| **ours_vote** | **100** / 100 | **100** / 100 | 98 / 98 | 94 / 96 | 90 / 95 |
| ours_vote_dense | **100** / 100 | **100** / 100 | 99 / 99 | 95 / 96 | 93 / 97 |
| **ours_two_stage** | **100** / 100 | **100** / 100 | **100** / 100 | 96 / 98 | 95 / 100 |
| ours_two_stage_dense | **100** / 100 | **100** / 100 | **100** / 100 | **97** / 98 | **96** / 100 |

Median error of the place-level successes, before ICP:

| method | A | B | B2 | C | D |
|---|---|---|---|---|---|
| btc | 0.14 m, 0.35° | 0.17 m, 1.63° | 0.21 m, 1.60° | 0.16 m, 0.40° | 0.21 m, 1.60° |
| visual | 0.10 m, 0.11° | (wrong) | (wrong) | 0.14 m, 0.18° | (wrong) |
| visual_megaloc | 0.08 m, 0.09° | (wrong) | (wrong) | 0.13 m, 0.17° | (wrong) |
| ours_single_check | 0.16 m, 0.34° | 0.17 m, 0.41° | 0.17 m, 0.37° | 0.17 m, 0.37° | 0.15 m, 0.31° |
| ours | 0.06 m, 0.09° | 0.07 m, 0.10° | 0.10 m, 0.11° | 0.10 m, 0.12° | 0.09 m, 0.13° |
| ours_vote | 0.06 m, 0.08° | 0.07 m, 0.10° | 0.10 m, 0.12° | 0.10 m, 0.13° | 0.10 m, 0.15° |
| bevplace_top50 | 0.11 m, 0.29° | 0.17 m, 1.92° | 0.20 m, 1.94° | 0.15 m, 0.34° | 0.20 m, 1.90° |

Scan Context returns a keyframe pose (0.7 m off in the same direction, about
5 m in the opposite one), so it reaches the pose levels only after ICP.
BEVPlace++ estimates x, y and yaw and takes height, roll and pitch from the
map keyframe. In the opposite view roll and pitch are then off by 1.9°
(median), which is why it reaches (0.25 m, 2°) for 40–51% before ICP there;
its yaw (0.13°) and position (0.10–0.14 m) are accurate.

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
| bevplace_top50 | 89 / 77 | **100** / 89 | **100** / 71 | **99** / 68 |
| ours | 77 / 75 | 97 / 93 | 81 / 79 | 82 / 79 |
| ours_gpu | 79 / 77 | 97 / 97 | 85 / 83 | 86 / 85 |
| **ours_vote** | 98 / **97** | **100** / 99 | 96 / 88 | 95 / 90 |
| ours_vote_dense | 99 / 97 | **100** / **100** | 96 / 90 | 96 / 93 |
| **ours_two_stage** | **100** / **98** | **100** / 99 | **100** / 92 | **100** / 95 |
| ours_two_stage_dense | **100** / **98** | **100** / **100** | **100** / **94** | **100** / **96** |

**Set D, opposite view**

| method | snow | rain | summer | night |
|---|---|---|---|---|
| scan_context_top50 | 5 / 0 | 64 / 0 | 34 / 0 | 38 / 0 |
| btc | 50 / 24 | 56 / 30 | 26 / 13 | 29 / 15 |
| std | 24 / 3 | 41 / 4 | 23 / 2 | 23 / 3 |
| visual | 1 / 0 | 2 / 0 | 1 / 0 | 1 / 0 |
| visual_megaloc | 3 / 0 | 3 / 0 | 2 / 0 | 1 / 0 |
| ours_single_check | 25 / 23 | 66 / 50 | 39 / 32 | 42 / 34 |
| bevplace_top50 | 84 / 45 | **99** / 42 | **100** / 35 | **99** / 37 |
| ours | 82 / 82 | 90 / 89 | 69 / 65 | 70 / 69 |
| ours_gpu | 85 / 85 | 92 / 92 | 71 / 69 | 74 / 72 |
| **ours_vote** | 98 / **98** | 98 / 96 | 89 / 81 | 93 / 85 |
| ours_vote_dense | 99 / 98 | 98 / 97 | 95 / 88 | 95 / 90 |
| **ours_two_stage** | **100** / **99** | **100** / 97 | **100** / 90 | **100** / 92 |
| ours_two_stage_dense | **100** / **99** | **100** / **99** | **100** / **93** | **100** / **94** |

- For the LiDAR methods the "night" session behaves like the summer one. It
  was recorded in September, so the likely driver is foliage, not light.
- Snow is the hardest condition for Scan Context (5–17%) and for
  `ours_single_check` (20–25%).
- BEVPlace++ is weakest in snow (84–89%): airborne snow doubles the occupied
  cells near the sensor, and the retrieval fails. The vote-first methods are
  weakest in summer and in the September night session (89–96%).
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
| ours_two_stage / ours_two_stage_dense | **0** of 3,826 / 3,827 | **0** | no further threshold (second stage accepted by the line of `ours_vote`) |
| ours_gpu / ours_vote / ours_vote_dense | **0** of 3,356 / 3,712 / 3,749 | **0** | no further threshold (the acceptance line of the vote-first methods was set on validation) |
| bevplace_top50 | always answers; 108 of 3,827 in-map answers wrong | 615 | at 27 inliers (no wrong answer on validation): 95% / 99.9% / 2 |
| bevplace | always answers; 380 of 3,827 in-map answers wrong | 615 | at 24 inliers: 87% / 99.6% / 0 |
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

**Found rate when no wrong answer is allowed.** For loop closure a wrong
answer costs more than a missed one. The table gives the share of in-map
queries found when the score threshold rejects every wrong pose and every
answer to a not-in-map query. For the baselines the threshold is chosen
afterwards on the same queries, which favours them; the vote-first methods
use their fixed acceptance line and have no wrong answer.

| method | A | B | B2 | C | D | hold-out H | hold-out HD |
|---|---:|---:|---:|---:|---:|---:|---:|
| ours_two_stage | 100 | **100** | **100** | **100** | 99.9 | **99.85** | **99.80** |
| ours_vote | 100 | **100** | 98.4 | 97.3 | 94.7 | 96.3 | 96.5 |
| ours_vote_dense | 100 | **100** | 99.4 | 97.6 | 96.9 | 97.6 | 97.7 |
| bevplace_top50 (threshold 34 on the test split, 39 on the hold-out) | 100 | 98.4 | 97.5 | 96.7 | 92.3 | 99.8 | 94.9 |
| bevplace (first candidate; threshold 43) | 97.9 | 86.2 | 83.3 | 91.1 | 72.2 | – | – |
| visual_megaloc (threshold 114) | 91.6 | 0.3 | 0.0 | 63.3 | 0.0 | – | – |

For the 615 not-in-map test queries the best vote group of `ours_vote`
reaches at most 59% of the acceptance line (median 20%); the line lies 1.7
times above the highest of them (1.56 times on the validation split, where
it was set).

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

Measured on 2026-11-12 on the idle machine (RTX 5090, Ryzen 7 9800X3D), one
process at a time, on the 523 validation queries of all six sets
(`scripts/boreas/run_timing_idle.sh`; runs `idle-*`). Time per query from the
scan in host memory to the pose, in milliseconds. Not included, and the same
for every method: reading the scan from disk with motion compensation
(13 ms; 81 ms with the image) and the common ICP (about 0.1 s).

| method | front-end, median | back-end when the place is found: median / 99th percentile / maximum | back-end without answer: in map / not in map, median | total: median / 99th percentile |
|---|---:|---:|---:|---:|
| **ours_gpu_vote_live** (`ours_vote` in kernels, objects extracted on the GPU) | 0.8 | 1.6 / 2.0 / 2.5 | 1.6 / 1.4 | **2.4 / 3.0** (maximum 3.7) |
| ours_gpu_vote_dense (dense map tuples) | 0.8 | 1.6 / 2.0 / 2.1 | 1.6 / 1.5 | 2.4 / 2.8 (maximum 2.9) |
| ours_two_stage (measured 05:45, one process) | 0.9 | first stage answers (368 queries): 1.7; second stage answers (27): 44 | 47 / 43 | 2.7 / 49 (mean 14.9; maximum 77) |
| ours_gpu (top 8 by count, acceptance test on the processor) | 0.7 | 2.9 / 4.0 / 4.4 | 2.5 / 1.2 | 3.4 / 6.0 (maximum 6.7) |
| ours_vote (PyTorch operations) | 0.7 | 17 / 29 / 31 | 16 / 10 | 17 / 31 |
| ours (sequential search on the processor) | 264 (objects on the processor) | 17 / 1,299 / 1,991 | 2,001 / 2,000 | 281 / about 2,270 (extraction median plus back-end) |
| bevplace_top50 | 20 | 23 / 25 / 68 | always answers: 22 | 42 / 46 |
| bevplace (first candidate) | 20 | 0.9 / 1.1 / 45 | always answers: 0.8 | 21 / 23 |
| scan_context_filtered | included | 28 / 30 / 31 | always answers: 25 | 28 / 30 |
| btc | included | 146 / 213 / 217 | 122 / 68 | 120 / 206 |
| visual_megaloc | 13 | 1,228 / 1,479 / 1,536 | 958 / 1,167 | 1,203 / 1,501 |

- The front-end of the first three rows is the live GPU extraction. For
  `ours` the total is the processor extraction plus the back-end.
- The first two rows were measured again at 04:42 after the lookup of the
  pipeline changed to grid cells of one radius (before: 2.6 and 3.0 ms at the
  median). The other rows are from the run at 03:26-03:54.
- `ours_gpu_vote_live` has the same answers as `ours_vote` (same status on
  all 4,442 test and 523 validation queries, poses within 2e-12), also with
  the objects extracted on the GPU at query time.
- The worst query of `ours_gpu_vote_live` takes 3.7 ms; the worst query of
  `ours` took 2.0 s plus the extraction.
- `ours_two_stage`: the second stage (BEVPlace++ 41.5 ms and 0.5 ms for the
  verification) ran for 155 of the 523 validation queries (46 in-map queries
  without a first-stage answer and all 109 not-in-map queries). On the test
  split it ran for 730 of 4,442 queries (115 in map, 615 not in map): median
  2.0 ms, mean 9.3 ms, measured with three processes in parallel. Its mean
  depends on the share of queries that are not in the map. One first-stage
  answer took 77 ms in the idle run; the next slowest took 3.6 ms; the cause
  is not found.

Stages of `ours_gpu_vote_live` (median, ms; 28,819 candidates per query at
the median, 123,283 at most; 18 million candidates per second):

| object extraction | tuple selection | orderings and descriptors | lookup | candidate fits | votes and groups | pooled pairs | group fits and counts | transfer | total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.81 | 0.13 | 0.03 | 0.37 | 0.10 | 0.40 | 0.09 | 0.28 | 0.03 | 2.38 |

GPU memory: 235 MiB for the map structures (651 MiB with dense tuples) and
44 MiB of working memory per query.

Object extraction (120 validation frames, 210,000 points and 196 objects at
the median; identical objects):

| | processor: median / 90th percentile / maximum | GPU |
|---|---:|---:|
| end to end | 264 / 356 / 418 ms | 0.70 / 0.74 / 0.77 ms |
| largest stage | neighbour pairs and links 198 ms | cluster statistics 0.38 ms, links 0.19 ms |

Descriptor lookup (1,752 descriptors and 28,819 result pairs per query at
the median; kernel time):

| structure | median | 90th percentile |
|---|---:|---:|
| hash grid, cells of 1 x radius (hash table or binary search) | 0.11 ms | 0.13 ms |
| hash grid, cells of 2 x radius | 0.70 ms | 0.82 ms |
| k-d tree on the GPU (stack-free, 4,096 sub-tree threads per query) | 0.73 ms | 0.89 ms |
| hash grid with PyTorch operations | 2.8 ms | 5.7 ms |
| `cKDTree` on the processor, one thread (measured under load) | 42–99 ms | |

- CUDA threads can walk a k-d tree in parallel and the result is exact. It is
  slower than the grid because each step waits for the memory read of the
  step before it, and because only 5–11% of the threads in a group do useful
  work (the walks differ in length).
- The grid scales to large indexes: 2.0 ms for 4,000 descriptors at 200
  million map tuples (5.8 GiB; measured under load).
- An earlier, stricter variant of `ours` kept 77 / 90 / 57% (A / B / B2) at a
  0.1 s back-end budget against 83 / 92 / 64% at 2 s. The budget no longer
  exists in the GPU methods.

## Scaling with map size (synthetic distractor areas, validation queries)

Candidates per query grow with the number of map tuples. To measure the
effect, the real map (68,699 objects, 1.90 million tuples, 4.5 km of road)
was extended by distractor areas: copies of the map objects with a position
jitter of 1.0 m, 30% of the objects replaced, a random rotation, placed
beyond the map. `ours_gpu_vote_live`, 523 validation queries, acceptance line
unchanged (`scripts/bench/scale_bench.py`).

| map size | map tuples | GPU memory | candidates per query, median | time per query: median / 99th percentile / maximum | found of 414 in-map queries | wrong answers; not-in-map answered | highest false group relative to the acceptance line |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x | 1.90 M | 0.21 GiB | 28,819 | 2.2 / 2.9 / 9.3 ms | 368 | 0; 0 of 109 | 0.64 |
| 4x | 7.45 M | 0.91 GiB | 99,037 | 2.5 / 2.9 / 9.9 ms | 368 | 0; 0 | 0.64 |
| 16x | 29.7 M | 3.7 GiB | 378,856 | 3.6 / 4.5 / 11.4 ms | 366 | 0; 0 | 0.56 |
| 64x | 118.9 M | 15.3 GiB | 1,502,198 | 7.5 / 11.9 / 12.8 ms | 364 | 0; 0 | 0.58 |
| 64x, lookup cells of half the radius | 118.9 M | 15.5 GiB | 1,502,198 | 5.0 / 8.3 / 11.3 ms | 364 | 0; 0 | 0.58 |
| 64x, candidate cap raised | 118.9 M | 15.3 GiB | 1,502,198 | 10.0 / 25.1 / 27.9 ms | 366 | 0; 0 | 0.64 |

- No wrong answer and no answer in a distractor area at any size. The found
  rate falls by 2 to 4 of 414 queries at 64x; 2 of them are due to the cap of
  400,000 candidates.
- Time model with the cap: 2.2 ms + 0.045 ms per million map tuples. 64x is
  the largest map that fits in 24 GiB; the dense object grid and the
  descriptors in double precision use most of it.
- The distractor areas have 62% of the real map's descriptor density, so by
  candidates 64x corresponds to about 53 real map sizes (about 240 km of road
  if the 4.5 km scale linearly).
- With the first pipeline lookup (grid cells of twice the radius) the 64x
  query took 41 ms, 39 ms of it in the lookup. Cells of one radius brought it
  to 7.5 ms with identical answers.
- Harder case, jitter 0.5 m (near-copies of real places), 16x: a distractor
  group reaches the acceptance line for 8 in-map queries (up to 1.49 times
  the line). All 8 are found, because the group at the true pose has the
  higher count, but there is no margin against such near-copies.
- The study is synthetic. A real map of that size is not available here.

## Camera-only query (validation split, studies of 2026-11-12)

Goal: a query from the camera alone that works in both driving directions.
Result: not reached, and the measurements say why. All numbers are from the
validation region with ground truth used for diagnosis; details and scripts
(`scripts/study/`) are in boreas_log.md.

**1. The detectors give enough landmarks; the depth of one image is the
limit.** Opposite direction (B, B2, D), landmarks per image / share with a
map landmark within 0.8 m at the true pose / chance level:

| landmark type | exact (LiDAR) depth | monocular depth (Depth Anything 3) |
|---|---|---|
| corners on structures (poles, signs, buildings, fences), against the same type from the map images | 74 / 59% / 6% | 174 / 28% / 6% |
| semantic objects (poles, signs), vehicles and people masked, against the LiDAR object map | 8 / 66% / 6% | 9 / 15% / 5% |
| SAM segments on static classes | 56 / 39% / 6% | 66 / 18% / 6% |
| LiDAR objects inside the camera view (reference) | 33 / 68% / 12% | – |

After the per-image scale correction the monocular position is off by
1.3–1.8 m (median) for corners and 3–4.7 m for poles.

**2. Frames from the half second before the query do not repair it.** The
car moves along the viewing direction, so only 12% of the corners get an
accurate triangulated depth, and 21.5% of the opposite-direction images get
none (night, rain). Where it works the corner error falls from 2.5 m to
1.2 m (0.6 m with the exact scale; the camera-only scale is off by 6% per
image).

**3. Upper bound for any retrieval: exhaustive pose search.** Every pose
along the map is scored by the landmarks that agree with the map. Share of
images where the true pose ranks first:

| depth of the camera landmarks, rule | same direction | opposite direction |
|---|---:|---:|
| monocular, direction ±0.5° with range ±25% | 32% | 4% |
| monocular, 3D distance 0.8 m (present rule) | 22% | 2% |
| exact, 3D distance 0.5 m | 86% | 55% |
| stereo error model, 0.3 m baseline, 3D distance 0.8 m | 84% | 26% |
| stereo error model, 0.12 m baseline | 72% | 17% |
| objects against the LiDAR object map, by direction (any depth) | 0% | 0% |

The exact-depth and stereo rows use corners against a corner map of the
validation region only (0.87 km of trajectory), so they are optimistic.

**4. Selection by appearance works but does not change the picture.** With
256 visual words (DINOv2) or a small network, the best 40 corners per image
are found again at 61% against 39% for a random 40 (monocular query, chance
19–21%). Only the DINOv2 feature matters; class, height and range add at
most 2 points.

**5. A submap from 6 s of driving (a multi-frame query).** Thirteen frames at
0.5 s spacing (41–51 m of travel). Corners are tracked and triangulated with
the window poses; objects are found by ray voting in the ground plane.
Exhaustive pose search, share of queries where the true pose ranks first
(216 validation queries; 3D distance 0.8 m):

| landmarks and odometry | same direction | opposite direction |
|---|---:|---:|
| corners, poses of the window from the pose files (upper bound for any odometry) | 75% | 56% (B 90%, D 48%) |
| corners, camera-only odometry (chained essential matrices, scale from monocular depth) | 41% | 14% |
| objects by ray voting against the LiDAR object map, poses from the pose files | 3% | 1% |
| for comparison, one image with exact depth, corners | 86% | 41% |
| for comparison, one image with monocular depth, corners | 22% | 2% |

With good odometry the corner submap reaches the level of exact depth. The
simple camera-only odometry drifts by 5.5 m (median) over the window, and
by 23–42 m at night, in rain and in summer on the opposite-direction drives.
Objects from ray voting are 0.7 m off (median) and too few (14 per window)
against the dense LiDAR object map. As above, the corner map covers only
0.87 km of trajectory, so the corner rows are optimistic.

**Reading.** One forward camera with monocular depth cannot be localised in
the opposite direction with landmark geometry (bound 2–5%; MegaLoc: 2–4%).
With depth of LiDAR quality the bound is about half of the queries, with a
0.3 m stereo pair about a quarter. What limits it beyond depth is the view:
81° of field of view, seen from the other side. A side-looking or surround
camera rig, or a top-down view, changes that; Boreas has neither. A window
of several seconds with good odometry (for example visual-inertial) brings
the bound to about half of the opposite-direction queries; that is a
multi-frame query and still far below the LiDAR result (95–100%).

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

**Steps of 2026-11-12 on all five sets** (test split, finds the place, %):

| variant | A | B | B2 | C | D | wrong answers |
|---|---:|---:|---:|---:|---:|---:|
| `ours` (sequential search, 2 s budget) | 100 | 100 | 93 | 84 | 78 | 0 |
| every candidate counted on the GPU, acceptance test of `ours` on the best 8 (`ours_gpu`) | 100 | 100 | 95 | 87 | 80 | 0 |
| decision from pose votes and pooled fits (`ours_vote`) | 100 | 100 | 98.4 | 97.3 | 94.7 | 0 |
| + object features: a candidate votes only if its four object pairs agree in the geometric feature, and only agreeing matches are counted (`ours_vote_feat`) | 100 | 100 | 98.4 | 98.0 | 94.2 | 0 |
| + denser map tuples, without features (`ours_vote_dense`) | 100 | 100 | 99.4 | 97.6 | 96.9 | 0 |

- **Object features add almost nothing to the vote-first decision.** On the
  validation split the feature variant accepted 379 queries against 368 (the
  best of 21 settings); on the test split it finds 6 more of 3,827 in-map
  queries (C +12, D −6). The geometric feature separates true from false
  object pairs only moderately: a threshold that keeps 90% of the true
  matches keeps 46% of the false ones. The size ratio adds nothing.
- With few query objects, denser map tuples about double the found rate
  (validation, a random share of the query objects kept; A / B / B2 / C / D):
  50% kept: 68 / 86 / 81 / 41 / 44 with the present rule against 80 / 90 / 90 /
  58 / 58; 30% kept: 17 / 38 / 5 / 5 / 6 against 36 / 62 / 24 / 11 / 17; 20%
  kept: at most 14%.
- Vote-first parameters (groups 4-32, bins 2-5 m and 5-15°, hash radius
  0.6-1.2 m) change the validation result by at most 2-3 queries per set. A
  query tuple cap of 256 instead of 1,024 loses 6-14 points.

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
- **BEVPlace++:** with the released weights and the released KITTI images the
  port reproduces the published recall at 1 to within 1.8 points per
  sequence (KITTI 00 / 02 / 05 / 06 / 08: 100.0 / 99.4 / 98.2 / 100.0 / 99.4;
  paper 100.0 / 99.3 / 100.0 / 100.0 / 99.1) and the published success rate
  of global localisation on KITTI 08 (98.5%). LRFusionPR reports BEVPlace++
  on Boreas at 99.5% (rain) and 88.4% (snow) recall at 1; ours, first
  candidate within 15 m in the same view: 98% and 84%. Published run time
  (RTX 3090): 20.8 ms features, 0.24 ms retrieval, 12.7 ms pose.
- **Other learned LiDAR descriptors on Boreas** (not implemented here): ITDNet shows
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

1. **Which row becomes `ours`.** Candidates: `ours_vote` in its kernel
   version (`ours_gpu_vote_live`; the tuple hash alone, 2.4 ms, 95–100%
   found), and `ours_two_stage` (the same plus verified BEVPlace++ poses for
   queries without an answer; 99.8–100% found, no wrong answer, 2.6 ms for 97%
   of the in-map queries and 44 ms otherwise; it needs the BEVPlace++
   network and its 865 MB map). This is the user's decision; the tables keep
   the present names until then.
2. **BEVPlace++ alone is level with `ours_vote` at the place level** and
   ahead on the hold-out same-view queries (99.8% against 96–98%). The weak
   session of the tuple hash is summer (foliage changes the objects). The
   two-stage method removes that gap, with BEVPlace++ as a part of the
   method. Training BEVPlace++ on Boreas, LoGG3D-Net, Outram, and BTC / STD
   with accumulated scans are not done. The Scan Context result in snow is
   still unexplained.
3. **Camera-only query:** not reached with one forward camera (section
   above). Options: a dataset with stereo of a wide baseline or with side
   cameras, or the top-down case (aircraft or satellite image against an
   aerial map), where both sides have the same view.
4. **Time:** the whole query runs on the GPU. Frame loading from disk
   (20–45 ms, the same for every method) and the common ICP (about 0.1 s)
   are now larger than the method itself. Map building is still processor
   code.
5. **A second dataset** is needed before a submission.

## Reproduce

```bash
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/main.toml \
    --methods ours btc --sets A B B2 C D E --split all --run-id <id>   # main rows
env -u PYTHONPATH uv run python scripts/boreas/results_table.py data/work/runs/<run> ... --sets C D
env -u PYTHONPATH uv run python scripts/boreas/condition_table.py data/work/runs/<run> ...
env -u PYTHONPATH uv run python -m ellipse_recog.viz.play data/work/runs/imp17-ours_refit_p06_polish-c \
    --method ours_refit_p06_polish --only failures
# GPU methods (kernel version of the vote-first decision, live GPU extraction) and the baselines of 2026-11-12
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/gpu.toml \
    --methods ours_gpu_vote_live ours_gpu_vote_dense --sets A B B2 C D E --split test --run-id <id>
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/bevplace.toml \
    --methods bevplace_top50 --sets A B B2 C D E --split test --run-id <id>
scripts/boreas/run_timing_idle.sh idle     # all timings, one process at a time
```

Run directories (logs, manifests, per-query rows, overlay payloads) are under
`data/work/runs/`. The merged report with figures for all rows above is
`data/work/runs/merged-all/`.
