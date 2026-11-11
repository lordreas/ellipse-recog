# Boreas: first results (2026-11-11)

Single-frame place recognition without a prior on Boreas: one LiDAR scan plus
its forward image in, a map pose out. Sets A, B and B2 only; the condition sets
(C, D) and the not-in-map set (E) need sequences that are not on disk yet.
Implementation details, deviations and every intermediate number are in
[boreas_log.md](boreas_log.md).

## Summary

1. **The setup works and the yardstick is good to about 5 cm.** ICP started
   at the ground-truth pose moves it by 4.8 cm (median) on A and B.
2. **Feature-first image retrieval is view-dependent, as hypothesised.**
   `visual` (DINOv2 retrieval, LightGlue, PnP) finds the place for 87% of
   same-direction queries (75% within 0.25 m / 2° before ICP) but for 3% and
   1% of opposite-direction ones. With a map from both directions it is back
   to 79%.
3. **The tuple hash as ported does not work on real data:** at most 4% on any
   landmark type. The audit shows why. Merging all keyframes makes the map
   6–9 times denser than one scan, so a query tuple almost never exists in
   the index (0.2–2.7% survive).
4. **Improvement milestone:** two changes to how tuples are chosen, with the
   hashing, retrieval and verification unchanged, plus a looser LiDAR-object
   extractor, give `ours_l3_kfq_more2`:

   | | A | B | B2 |
   |---|---:|---:|---:|
   | finds the place | **93%** | **97%** | **76%** |
   | within (0.5 m, 5°) before ICP | 90% | 93% | 73% |
   | within (0.25 m, 2°) before ICP | 66% | 67% | 58% |

   It gives **no wrong answer** (0 of 907) and uses geometry only (no CLIP).
   Its retrieval and verification take 17 ms (median), but the object
   extraction before them takes 0.34 s per scan in unoptimised Python
   (0.62 s while other jobs were running). End to end it is therefore about
   2 times slower than BTC (0.18 s, compiled C++, extraction included), not
   faster. 78% of the extraction is one clustering step that collects every
   point pair within 0.9 m; that step can be made much faster, but this is
   not shown yet.

   The two tuple changes are:
   - map tuples built per keyframe, so they come from a set as dense as one scan;
   - the query enumerating combinations from more neighbours, as the map side does.

   That beats BTC on every set: BTC finds the place for 84 / 78 / 67%, has
   83 / 73 / 64% within (0.5 m, 5°) and 69 / 46 / 36% within (0.25 m, 2°)
   before ICP. A stricter object filter
   (`ours_l3_kfq_more`, 83 / 92 / 64%) is more precise when it succeeds. These
   variants were chosen on the validation region; the numbers here are the
   test split.

## Setup

- **Map:** outbound leg of `boreas-2020-11-26-13-58`, 2,237 keyframes (2 m).
- **Query sets:**
  - **A:** `2020-12-01`, same direction (451 queries);
  - **B:** return leg of the map session, opposite direction, same day (339);
  - **B2:** `2020-12-01`, opposite direction (339).
- **Validation region:** the first 15% of the route. All tables below use the
  **test split**: A 382, B 318, B2 318 queries.
- **Output and scoring:** one pose and one score per query. A copy is refined
  with one common ICP, and both are scored.
- **Levels:** place (within 15 m), (0.5 m, 5°), (0.25 m, 2°).
- **Budget:** 2 s for the back-end.
- **Caveat:** method groups ran in parallel on a loaded machine (load average
  25–37 on 16 cores), so absolute times are inflated.

## Main table (test split)

Success rate (%), before ICP / after ICP. Brackets: 95% block-bootstrap
interval (100 m route blocks) at the place level.

| method | A place | A 0.25 m, 2° | B place | B 0.25 m, 2° | B2 place | B2 0.25 m, 2° |
|---|---:|---:|---:|---:|---:|---:|
| keyframe_oracle (reference) | 100 | 9 / 100 | 100 | 0 / 100 | 100 | 0 / 100 |
| scan_context (top 10, original) | 78 [65–89] | 6 / 78 | 57 [48–67] | 0 / 52 | 40 [30–50] | 0 / 36 |
| scan_context_top50 | 82 [69–92] | 6 / 82 | 63 [53–73] | 0 / 60 | 51 [40–62] | 0 / 50 |
| btc | 84 [77–90] | 69 / 84 | 78 [73–84] | 46 / 78 | 67 [59–74] | 36 / 67 |
| std | 77 [70–83] | 25 / 77 | 57 [48–65] | 9 / 56 | 43 [36–50] | 8 / 43 |
| visual (camera) | **87** [83–90] | **75** / 87 | 3 [1–6] | 0 / 1 | 1 [0–3] | 0 / 0 |
| *ported tuple hash* | | | | | | |
| ours_l1 (LiDAR corners) | 2 | 2 / 2 | 1 | 0 / 1 | 1 | 1 / 1 |
| ours_l2_* (image corners; rgb, desc, dino, clip) | 0 | 0 | 0 | 0 | 0 | 0 |
| ours_l3_clip (LiDAR objects) | 2 | 2 / 2 | 4 | 4 / 4 | 1 | 1 / 1 |
| *group-1 baselines, same landmark maps* | | | | | | |
| feature_first (L1 / L2-clip / L3-clip) | 0 / 0 / 1 | | 0 / 0 / 0 | | 0 / 0 / 0 | |
| association (L1 / L2-clip / L3-clip) | 1 / 3 / 6 | | 0 / 0 / 5 | | 1 / 0 / 0 | |
| *improvement milestone (not the port)* | | | | | | |
| ours_l3_clip_kfq | 34 [25–42] | 33 / 34 | 53 [43–63] | 51 / 53 | 18 [11–26] | 17 / 18 |
| ours_l3_clip_kfq3 (triangles) | 38 [30–46] | 37 / 38 | 58 [48–68] | 55 / 58 | 19 [13–28] | 17 / 19 |
| **ours_l3_kfq_more** | 83 [77–88] | **75** / 83 | **92** [88–96] | **83** / 92 | 64 [56–72] | **55** / 64 |
| ours_l3_kfq_more_axis | 76 [69–83] | 69 / 76 | 95 [90–99] | 86 / 95 | 53 [44–63] | 45 / 53 |
| **ours_l3_kfq_more2** (looser objects) | **93** [89–96] | 66 / 93 | **97** [94–100] | 67 / 97 | **76** [70–83] | 58 / 76 |

Median error of the place-level successes before ICP, median back-end time
(for `ours`: after landmark extraction, which adds 0.34 s per scan; for BTC
and STD: the full native call including their own extraction), and wrong
answers:

| method | median error A / B / B2 | back-end | wrong answers |
|---|---|---:|---:|
| btc | 0.14 / 0.17 / 0.21 m | 0.41 s | 0 of 782 |
| std | 0.35 / 0.60 / 0.59 m | 0.29 s | 356 of 967 |
| visual | 0.10 m on A (B, B2: wrong) | 2.0 s (budget) | 321 of 667 |
| scan_context_top50 | 0.70 / 4.75 / 4.81 m | 0.03 s | always answers; 342 of 1,018 wrong |
| ours_l3_kfq_more | 0.11 / 0.11 / 0.14 m | **0.016 s** | **0 of 814** |
| ours_l3_kfq_more2 | 0.16 / 0.17 / 0.17 m | **0.017 s** | **0 of 907** |

Scan Context and `keyframe_oracle` return a keyframe pose. In the opposite
direction that pose is in the other lane, about 5 m off, so they reach the
pose levels only after ICP. From the oracle's start ICP always converges.

## Recall against back-end budget (test split, before ICP, idle machine)

Place-level success (%) at budgets of 0.1 / 0.5 / 2 s. Results later than the
budget count as failures. The budget limits the back-end only; landmark
extraction for `ours` (0.34 s per scan, Python) is outside it, while BTC's and
STD's native calls include their extraction. Median back-end time is from the
same runs, run
one after another without parallel load.

| method | A | B | B2 | median back-end |
|---|---|---|---|---:|
| ours_l3_kfq_more | 77 / 82 / 83 | 90 / 92 / 92 | 57 / 63 / 64 | 11 ms |
| btc | 17 / 84 / 84 | 14 / 78 / 78 | 17 / 67 / 67 | 179 ms (late at 0.1 s) |
| std | 77 / 77 / 77 | 57 / 57 / 57 | 43 / 43 / 43 | 106 ms |
| scan_context_top50 | 82 / 82 / 82 | 63 / 63 / 63 | 51 / 51 / 51 | 19 ms |
| visual | 39 / 74 / 90 | 1 / 2 / 3 | 0 / 1 / 1 | 0.13 / 0.52 / 1.2 s |
| ours_l3_clip (ported) | 2 / 2 / 2 | 4 / 4 / 4 | 1 / 1 / 1 | 4 ms |

The improved tuple hash keeps 77-90% at 0.1 s of back-end time (plus its
extraction, see above). BTC needs about 0.18 s per
query, and `visual` needs its full budget to reach 90% on A.

## Control: map from both directions (all 796 `2020-12-01` queries same-view)

| method | place | 0.5 m, 5° before / after ICP | 0.25 m, 2° before / after ICP |
|---|---:|---:|---:|
| btc | 83 | 81 / 83 | 64 / 83 |
| scan_context_top50 | 85 | 26 / 85 | 7 / 85 |
| std | 65 | 42 / 65 | 19 / 65 |
| visual | 79 | 72 / 79 | 65 / 79 |
| ours_l3_clip (ported) | 3 | 3 / 3 | 3 / 3 |
| ours_l3_clip_kfq | 56 | 55 / 56 | 50 / 56 |
| ours_l3_kfq_more | 93 | **88** / 93 | **69** / 93 |
| **ours_l3_kfq_more2** | **98** | 84 / 98 | 53 / 98 |

`visual` goes from 1% on B2 to 79% here, on the same queries. Its failure
was the viewing direction, nothing else.

## Audit: why the port fails

60 queries per set, outbound map (ported map-tuple rule):

| landmarks | set | per frame | within 0.2 m | map in range | tuple survival | feature: true match in top 10 |
|---|---|---:|---:|---:|---:|---:|
| L1 LiDAR corners | A / B | 400 | 18.5 / 16.4% | 3,700 / 3,400 | 0.2 / 0.2% | 0.2% (eig) |
| L2 image corners | A / B | 338 / 282 | 19.0 / 9.4% | 2,500 / 2,400 | 0.9 / 0.4% | 10.6 / 4.9% (clip) |
| L3 LiDAR objects | A / B | 41 / 44 | 27.6 / 30.7% | 343 / 328 | 1.6 / 2.7% | 23 / 8.6% (clip) |

- **Map density:** the merged map is 6–9 times denser than one scan. The
  query's nearest neighbours around an anchor are therefore not among the
  counterpart's nearest neighbours in the map. This is backlog item 1 of the
  plan (selection breaks on extra points) showing up on real data.
- **The improvement fixes this:** with per-keyframe map tuples and the
  map-rule query pool, surviving tuples per L1 query go from 0.2 to 16 on A.
- **Direction dependence of the landmarks themselves:** LiDAR landmarks repeat
  equally well in both directions; image corners lose half their
  repeatability in the opposite view.

## Comparison with published numbers

No paper evaluates our exact task (single frame, no prior, pose accuracy,
explicit opposite-view sets). The closest, with sources, are in
[boreas_published_numbers.md](boreas_published_numbers.md).

- **Scan Context on Boreas:** Ma et al. (T-IV 2024) report 97.4% top-1 within
  4 m with 2020-11-26 as reference; RaLF reports 0.89 R@1 within 3 m.
  - Our 82% (A, within 15 m) is lower. Our map holds only the outbound leg at
    2 m spacing and only same-direction keyframes count; theirs likely holds
    both directions at 1 m.
  - With both directions mapped, ours reaches 85%.
  - The descriptor itself is fine: the full SC distance always picks a
    correct keyframe within 300 m. The loss is in the ring-key pre-selection.
- **Learned LiDAR descriptors on Boreas** (not implemented here): ITDNet shows
  that reverse traversals cut OverlapTransformer/CVTNet R@1 from 0.16–0.22
  to 0.10–0.17 (snow sequence). That is the same direction effect in
  learned LiDAR descriptors.
- **BTC / STD:** no Boreas numbers exist.
  - On MulRan, Outram-GSF reports success (< 5 m, < 10°) of 20–65% for BTC
    and 18–50% for STD. Our 67–84% (BTC) and 43–77% (STD) are in line or
    better; Boreas has a denser 128-beam LiDAR and a simpler route.
  - STD's own paper (KITTI 00) shows about 0.2 m / 0.5° before its ICP. Our
    0.35–0.60 m median is coarser.
- **Image retrieval on Boreas:** DXPR reports DINOv2-SALAD retrained on Boreas
  at 71.5% R@1 within 5 m across sequences, without separating directions.
  Our untrained, whitened DINOv2-GeM with LightGlue re-ranking reaches 87% on
  same-direction queries and 1–3% on opposite-direction ones.
- **Object association (ROMAN, Kimera-Multi):** CLIPPER reaches 9% overall
  and 0% for opposite-direction pairs; ROMAN reaches 29% and 19%. Our
  no-index `association` on L3 objects (6% / 5% / 0%) is in the same range,
  and the improved index-based `ours` is far above it.

## Findings and ideas

1. **Geometry-first retrieval works on real data once tuple selection does
   not depend on map density.** The key changes were not in the hash:
   - per-keyframe map tuples (density matched);
   - a query pool that tolerates one extra point;
   - enough repeatable landmarks (about 40 or more objects per scan).

   BTC, also a geometric hashing method (triangles, per-keyframe database),
   is consistent with this.
2. **Features are not needed for retrieval here.** CLIP versus the purely
   geometric `geom` feature makes no difference: the true tuple is found
   within the first few candidates or not at all. CLIP may still matter for
   verification or under clutter; that is untested.
3. **Precision is perfect so far** (no wrong answer in about 3,200 answers of
   the improved variants), and successes take 6–9 ms. The 2 s budget is
   almost unused, which leaves room to use more of it, for example for more
   tuples or a second landmark type.
4. **The number of repeatable landmarks per scan is the main lever.**
   Failed frames have fewer objects, a larger hash radius changes nothing,
   and loosening the object filter raised the success rate from 34 to 83 to
   93% on A. Looser objects (up to 4 m footprint) cost some precision (median
   error 16–17 cm instead of 11–14 cm), which the common ICP removes.
   Ideas in order:
   - a better object extractor: stable segmentation, and the poles/trunks
     that the axis variant already helps on B;
   - combine L3 objects with a better corner type;
   - keep tuples over several keyframes, as a map of viewpoints;
   - the transient-object flag for cross-session sets (A and B2 are harder
     than B, so session changes hurt more than view changes).
5. **Weak spots of the setup:**
   - B and B2 have only 21 validation queries each, and validation was
     optimistic (B2: 62% in validation, 18% in test, for one variant);
   - the absent set E is missing, so precision is measured only against
     wrong poses;
   - times come from a loaded machine.

## Reproduce

```bash
scripts/boreas/run_main.sh m1                    # main comparison, parallel groups, merged report
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/improve.toml \
    --methods ours_l3_kfq_more --split all --run-id imp9-more-full
env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/both.toml --run-id both
env -u PYTHONPATH uv run python scripts/boreas/results_table.py data/work/runs/<run> ...   # test-split tables
env -u PYTHONPATH uv run python -m ellipse_recog.viz.play data/work/runs/imp9-more-full --method ours_l3_kfq_more --set B2
```

Run directories (logs, manifests, per-query rows, overlay payloads) are under
`data/work/runs/`. The merged main report with figures is
`data/work/runs/merged-m1/`.
