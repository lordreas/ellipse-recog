# Boreas evaluation — implementation log

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Running record required by section 14 of [boreas_plan.md](boreas_plan.md):
what is done and verified, deviations from the plan, and every change made
inside `tuplehash`. Newest entries at the end of each section.

## Milestones

### M0 — repository move (2026-11-10)

- Package reorganised as in plan section 11: `tuplehash/` (core),
  `synthetic/` and `synthetic/legacy2d/` (all study code), new `boreas/`.
  Tests moved to `tests/synthetic/`, study scripts to `scripts/synthetic/`.
- `tuplehash/quad2d.py` holds `HashingError`, `_quad_unit_square_coordinates`,
  `FeatureKernel`, `GaussianFeatureKernel`, `canonical_quad_batch`,
  `hash_ball_feasible`, `quad_query_variants`, moved byte-for-byte (AST line
  ranges) from `qpi.py` and `ellipse_matcher.py`, which re-import them.
  `import ellipse_recog.tuplehash.scheduling` loads no synthetic module.
- The top-level `ellipse_recog/__init__.py` no longer re-exports the legacy 2D
  API (it moved to `synthetic/legacy2d/__init__.py`), so importing the package
  does not pull in Dash/Plotly.
- Provenance path lists in the study scripts point at the new files; old
  study output directories will not resume (accepted in the plan).
- Optional dependency groups `boreas`, `lidar`, `viz`, `vision` in
  `pyproject.toml`. Install with `uv sync --all-extras`; syncing a subset
  uninstalls the others.
- Check: 107 tests pass; every `ellipse_recog` import in every study script
  resolves; the `ellipse-recog` CLI starts.

### M1 — data layer (2026-11-10, checks partly pending data)

- `boreas/sequence.py`: pose tables in the devkit convention (vectorised;
  equal to `pyboreas` `get_transform` and `body_rate` in tests), scan-image
  pairing (nearest image, at most 60 ms), exact constant-velocity de-skew to
  the image time (equal to the devkit's per-point transform to 1e-9 in tests;
  `remove_motion` itself bins time into 21 steps at the bin start, which is
  off by up to 17 cm at speed, so it is not used), frames with ground truth
  kept in `FrameRecord`, never in `Frame`.
- Facts checked on the data: LiDAR and camera pose rows have exactly the
  file-name stamps (9,984 and 20,624 in the map sequence); per-point time is
  in seconds relative to the scan stamp.
- Splits generated (`configs/splits/`): outbound map 2,237 keyframes, both
  3,962. Sets (outbound): A 451, B 339, B2 339, C 1,746, D 1,366, E 724
  queries; validation share A 69, B 21, B2 21, C 217, D 86, E 109.
- Overlay check: LiDAR projects onto poles, lamp posts and tree trunks at
  0.7 m/s and 12.4 m/s (`WORK_ROOT/checks/overlay/`).
- Ground-truth check (`scripts/boreas/check_ground_truth.py`, dense outbound
  map from all 2,237 keyframes, 19.2 M points): starting the fine ICP stage at
  the ground-truth pose moves it by a median of 4.8 cm (95th percentile
  8.3 cm) and 0.05 deg (0.10 deg) for 49 frames of set A (other session), and
  4.9 cm (7.6 cm) and 0.06 deg (0.12 deg) for 50 frames of set B (same
  session, opposite direction). Median fitness 0.98-0.99. So the yardstick
  is good to about 5 cm; differences below that at the 0.25 m level are
  measurement noise.

### M2 — harness (2026-11-10)

- `api.py`, registry, runner (resumable JSON lines per method, debug payloads,
  manifest), metrics (four levels before/after ICP, block bootstrap, PR, AP,
  operating point from validation precision 0.95), report, player (rerun).
- The budget limits the back-end only: the runner subtracts the method's
  reported `frontend_wall_s` before the late check.
- Fixture tests: oracle 100% / abstain 0%, resume, GT permutation leaves
  estimates unchanged, every method runs, the player writes an .rrd.

### M3-M6 (2026-11-11)

- M3: common ICP (`eval/refine.py`), `scan_context`, `keyframe_oracle`; full
  runs on A, B, B2. `keyframe_oracle` reaches 100% at the place level before
  ICP and 99.7-100% within (0.25 m, 2 deg) after ICP.
- M4: L1, L2, L3 extractors, cache, shared landmark maps, audit for A and B.
- M5: `ours`, `feature_first`, `association` on L1, L2 (four features), L3
  (geom, clip); overlays play back in rerun.
- M6: `visual`, `btc`, `std` on A, B, B2.
- M7 partly: both-directions control, feature ablations, merged report and
  figures (`data/work/runs/merged-m1/`), results in
  [boreas_results.md](boreas_results.md). Missing: sets C, D, E (sequences
  not on disk). Budget sweep done (0.1 / 0.5 / 2 s, idle machine, see
  boreas_results.md); README has a Boreas section.

## Deviations from the plan

- Download order (section 4): files are fetched in priority order (poses and
  calibration, every 10th scan with its image, every 2nd scan, the rest, radar
  and videos) so development can start before a sequence is complete.
  `BOREAS_ALLOW_INCOMPLETE=1` lets the data layer use an incomplete sequence;
  runs made with it are marked in the manifest and must not be reported.
- Download bandwidth on this machine is about 10 MB/s in total (measured with
  1-64 parallel connections), so the two first sequences (217 GB) take about
  six hours. The download was restarted with `--first` so that exactly the
  map keyframes and query frames come first.
- Data check (section 4 said: refuse a sequence without `.complete`): the
  runner instead checks that **every frame it uses** (map keyframes, queries)
  has its scan and image on disk, and refuses to run otherwise. Same safety,
  but runs on the A/B/B2 frames are valid before the rest of the sequences
  (radar, videos, in-between scans) has arrived. The manifest records the
  check; maps built while keyframes were missing are rebuilt automatically.
- Dense ICP map (section 8.7 said one scan per metre): built from the map
  split's keyframes, one per 2 m. At 0.25 m voxels and 80 m range each
  surface is still covered by dozens of scans.
- `visual` global descriptor: MegaLoc loads through `torch.hub`, which runs
  code fetched from GitHub at run time; that was not permitted in this
  session. The plan's fallback is used: GeM-pooled DINOv2-base, centred and
  PCA-whitened with map-image statistics (raw pooled features gave cosine
  0.98-0.999 for every pair). To use MegaLoc, allow the hub load and set
  `global_model = "megaloc"`.
- `visual` retrieval depth: first run with top 5 (plan text did not fix k):
  A 50% place, falling from 97% on the first 650 m to 17-52% later. The
  fallback descriptor's recall within 10 m on A is 22% at 1, 42% at 5, 66%
  at 20, 85% at 50 (every 4th A query). Rerun with top 50, hloc's standard
  setting for local matching after retrieval (`m1-visual50`).
- Scan Context retrieval depth: the original 10 ring-key candidates contain
  the true keyframe for 78% of set-A queries, while the full SC distance over
  all keyframes within 300 m picks a correct one for 100% (91 queries). Both
  `scan_context` (10) and `scan_context_top50` are reported.
- L3 `transient` zero-shot flag: not implemented (it was not to be applied by
  default).
- BTC/STD "every keyframe is a candidate": upstream skips database frames with
  `query_id - db_id <= skip_near_num`. STD's frame id is `unsigned int`, so the
  negative value first used (-1,000,000, which works for BTC's signed
  arithmetic) wrapped to about 4.29e9 and STD skipped every candidate (0% in
  the first run). STD now uses 0, which is equivalent here because the query
  id is always larger than every keyframe id; STD was rerun.

## Changes inside `tuplehash`

1. `scheduling.query_best_first`: new keyword argument `kernel=None`; when
   given it replaces `GaussianFeatureKernel(cfg.feature_bandwidth)` for the
   feature priority. Default behaviour is unchanged (synthetic tests pass).
   `ours` passes a cosine kernel that skips missing features (plan 8.1).

Everything else `ours` needs is configuration of the existing code: the
verifier's background `density` (constructor argument of `ExtraVerifier`),
spans, radii, `min_fraction`, `log_threshold`, `record_bytes_per_point`
(set high enough that the index keeps every tuple; map bytes are reported).

## Interim findings (2026-11-11, first main run `m1`, partial)

- Audit, outbound map, 60 queries per set:

  | landmarks | set | per frame | within 0.1 / 0.2 / 0.5 m | map in range | tuple vertices matched | tuple survival | feature rank median / top-1 / top-10 |
  |---|---|---:|---|---:|---:|---:|---|
  | L1 lidar corners (eig) | A | 400 | 4.3 / 18.5 / 71% | 3,687 | 15.5% | 0.2% | 22,846 / 0% / 0.2% |
  | L1 lidar corners (eig) | B | 400 | 3.5 / 16.4 / 67% | 3,443 | 12.5% | 0.2% | 26,397 / 0% / 0.2% |
  | L2 image corners (clip) | A | 338 | 5.1 / 19.0 / 60% | 2,516 | 3.8% | 0.9% | 6,986 / 4.3% / 10.6% |
  | L2 image corners (clip) | B | 282 | 2.0 / 9.4 / 44% | 2,366 | 1.3% | 0.4% | 7,264 / 1.5% / 4.9% |

  | L3 objects (clip) | A | 41 | 10.2 / 27.6 / 55% | 343 | 21.3% | 1.6% | 409 / 7.9% / 23.0% |
  | L3 objects (clip) | B | 44 | 11.2 / 30.7 / 59% | 328 | 27.2% | 2.7% | 521 / 2.7% / 8.6% |

  On B, L2 feature ranks: dino 2,689, clip 7,264, desc 9,008, rgb 33,876
  (median rank of the true match among about 90k map landmarks).
- Reading: LiDAR corners are equally (un)repeatable in both directions;
  image corners lose half their repeatability in the opposite view. The
  merged map is 6-9 times denser than one scan, so a query anchor's nearest
  neighbours are rarely among its counterpart's nearest neighbours in the
  map: almost no query tuple exists in the index. `ours` therefore retrieves
  hundreds to thousands of candidates per query, verifies them all, and
  accepts none; when the right tuple is retrieved it accepts within 0.06 s
  (one B query: 130 inliers, 0.38 m before ICP).

- Improvement idea, audit only (L1, validation queries, 40 per set): surviving
  query tuples per query, A / B: ported about 0.2 / 0.2; keyframe map tuples
  3.9 / 0.6; keyframe map tuples + map-rule query pool 16.1 / 3.7; map-rule
  query pool alone 0.6 / 0.9. The index grows from 0.36 M to 3.6 M tuples.
  Density matching on the map side is what makes tuples survive.

## Improvement milestone (separate from the ported method; validation queries)

Ideas from the audit, all configuration options of `ours` that are off in
the main comparison (`configs/boreas/improve.toml`):

- `map_tuples = "keyframe"`: map tuples chosen within each keyframe's own
  observed landmarks (same density as one scan), stored with merged ids;
- `query_pool = "map_rule"`: the query enumerates (k-1)-combinations of each
  anchor's k+1 nearest neighbours, like the map side (tolerates one extra
  point near the anchor), largest span first, at most 1,024;
- `points = 3`: triangles instead of 4-point tuples.

Validation queries (A 69, B 21, B2 21), success rate at the place level;
almost all successes are also within (0.25 m, 2 deg) before ICP:

| variant | A | B | B2 | median error | median back-end s |
|---|---:|---:|---:|---:|---:|
| ours_l3_clip (ported) | 8.7% | 33% | (not yet run) | 9-12 cm | 0.02 |
| + keyframe tuples | 35% | 57% | 52% | 10-17 cm | 0.01 |
| + keyframe tuples + map-rule query | 49% | 71% | 62% | 7-17 cm | 0.02 |
| + keyframe + map-rule + triangles | 58% | 71% | 57% | 8-18 cm | 0.22 |
| ours_l1_kf (L1 corners) | 17% | 0% | 0% | 31 cm | 2.0 (budget) |
| ours_l1_kfq | 8.7% | 0% | 0% | 45 cm | 2.0 (budget) |
| ours_l1_kfq3 | 8.7% | 0% | 0% | 23 cm | 2.0 (budget) |

L1 variants run into the budget: the larger index (3.6 M tuples) returns
too many candidates for the uninformative `eig` feature to order. Ordering by
hash distance instead (`priority = "geometry"`) does not help either (A 7%,
B and B2 0%). With 18% of corners repeating within 0.2 m, L1 corners cannot
carry tuples; a better corner detector would be needed. L3
objects work: view-independent (B and B2 as good as A or better) and
accurate before any ICP.
- L3 position at the object's axis on the ground (`position = "axis"`) with
  keyframe tuples + map-rule query, validation: A 55%, B 67%, B2 67% (vs.
  49 / 71 / 62% with centroids); median rotation error 0.24-0.28 deg vs.
  0.26-0.38 deg. Too few B/B2 validation queries (21 each) to call it.
- Full A/B/B2 run of the best L3 variants (`imp3-l3full`), **test split**:
  keyframe tuples + map-rule query, CLIP: A 34.0%, B 52.5%, B2 18.2% (place;
  nearly all within 0.25 m / 2 deg before ICP, median error 8-10 cm, median
  back-end 24 ms); with triangles: A 38.2%, B 57.5%, B2 19.5% (0.55 s);
  with the `geom` feature instead of CLIP: identical to the CLIP variant.
  Validation had been optimistic (B2 62% there). No answer was wrong on any
  set (precision 100%). Failures drain the candidate queue in 20-60 ms
  after 40-70 checks: the true tuple is not retrieved; failed frames have
  fewer objects (median 34-39 vs 41-49).
- Larger hash radius (1.2, 1.6 m instead of 0.8): no change on validation
  (the true tuple is not near the boundary, it is absent).
- Wider neighbourhoods (`tuple_take` 6 and 7 instead of the map rule's 5, on
  both sides; index 46-62 MB): A 49 -> 52 -> 55%, B and B2 unchanged,
  slightly worse fine accuracy. Remaining failures are mostly missing object
  detections, so the next lever is the object extractor, not the hash.

### Interim test-split table (01:50, L1 group 72% done)

Success rate (%) of the returned pose, test split; n = A 382, B 318, B2 318.
Each cell: before ICP / after ICP. 95% block-bootstrap interval for the place level in brackets.

| method | A place | A 0.5 m, 5° | A 0.25 m, 2° | B place | B 0.5 m, 5° | B 0.25 m, 2° | B2 place | B2 0.5 m, 5° | B2 0.25 m, 2° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keyframe_oracle | 100 / 100 [100–100] | 36 / 100 | 9 / 100 | 100 / 100 [100–100] | 0 / 100 | 0 / 100 | 100 / 100 [100–100] | 0 / 100 | 0 / 100 |
| scan_context | 78 / 78 [65–89] | 25 / 78 | 6 / 78 | 57 / 57 [48–67] | 0 / 52 | 0 / 52 | 40 / 40 [30–50] | 0 / 36 | 0 / 36 |
| scan_context_top50 | 82 / 82 [69–92] | 26 / 82 | 6 / 82 | 63 / 63 [53–73] | 0 / 60 | 0 / 60 | 51 / 51 [40–62] | 0 / 50 | 0 / 50 |
| btc | 84 / 84 [77–90] | 83 / 84 | 69 / 84 | 78 / 78 [73–84] | 73 / 78 | 46 / 78 | 67 / 67 [59–74] | 64 / 67 | 36 / 67 |
| std | 77 / 78 [70–83] | 53 / 77 | 25 / 77 | 57 / 57 [48–65] | 25 / 56 | 9 / 56 | 43 / 43 [36–50] | 18 / 43 | 8 / 43 |
| visual | 87 / 87 [83–90] | 81 / 87 | 75 / 87 | 3 / 3 [1–6] | 0 / 1 | 0 / 1 | 1 / 1 [0–3] | 0 / 0 | 0 / 0 |
| ours_l1 | 2 / 2 [0–4] | 2 / 2 | 2 / 2 | 1 / 1 [0–2] | 1 / 1 | 0 / 1 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 |
| ours_l2_clip | 0 / 0 [0–0] | 0 / 0 | 0 / 0 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 |
| ours_l3_clip | 2 / 2 [0–6] | 2 / 2 | 2 / 2 | 4 / 4 [2–8] | 4 / 4 | 4 / 4 | 1 / 1 [0–2] | 1 / 1 | 1 / 1 |
| feature_first_l3_clip | 1 / 1 [0–3] | 1 / 1 | 1 / 1 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 |
| association_l3_clip | 6 / 6 [4–8] | 6 / 6 | 6 / 6 | 5 / 5 [2–7] | 5 / 5 | 4 / 5 | 0 / 0 [0–0] | 0 / 0 | 0 / 0 |
| ours_l3_clip_kfq | 34 / 34 [25–42] | 34 / 34 | 33 / 34 | 53 / 53 [43–63] | 53 / 53 | 51 / 53 | 18 / 18 [11–26] | 18 / 18 | 17 / 18 |
| ours_l3_clip_kfq3 | 38 / 38 [30–46] | 38 / 38 | 37 / 38 | 58 / 58 [48–68] | 58 / 58 | 55 / 58 | 19 / 19 [13–28] | 19 / 19 | 17 / 19 |

Median error of place-level successes before ICP, median back-end / total time, wrong answers:

| method | A median error | B median error | B2 median error | back-end s | total s | wrong answers |
|---|---:|---:|---:|---:|---:|---:|
| keyframe_oracle | 0.68 m, 0.00° | 4.91 m, 0.00° | 5.13 m, 0.00° | 0.000 | 0.000 | 0 of 1018 answered |
| scan_context | 0.71 m, 0.60° | 4.82 m, 2.88° | 5.03 m, 2.45° | 0.015 | 0.015 | 410 of 1018 answered |
| scan_context_top50 | 0.70 m, 0.60° | 4.75 m, 2.61° | 4.81 m, 2.49° | 0.031 | 0.031 | 342 of 1018 answered |
| btc | 0.14 m, 0.35° | 0.17 m, 1.63° | 0.21 m, 1.60° | 0.406 | 0.406 | 0 of 782 answered |
| std | 0.35 m, 1.10° | 0.60 m, 1.81° | 0.59 m, 1.62° | 0.294 | 0.294 | 356 of 967 answered |
| visual | 0.10 m, 0.11° | 5.19 m, 178.18° | 11.66 m, 179.03° | 2.027 | 2.027 | 321 of 667 answered |
| ours_l1 | 0.16 m, 0.41° | 0.38 m, 1.01° | – | 1.864 | 1.867 | 0 of 10 answered |
| ours_l2_clip | – | – | – | 2.010 | 2.012 | 0 of 0 answered |
| ours_l3_clip | 0.08 m, 0.17° | 0.11 m, 0.26° | 0.07 m, 0.60° | 0.009 | 0.010 | 0 of 24 answered |
| feature_first_l3_clip | 0.08 m, 0.52° | – | – | 2.000 | 2.001 | 0 of 4 answered |
| association_l3_clip | 0.08 m, 0.17° | 0.07 m, 0.15° | – | 0.223 | 0.223 | 0 of 38 answered |
| ours_l3_clip_kfq | 0.09 m, 0.22° | 0.08 m, 0.24° | 0.10 m, 0.24° | 0.025 | 0.027 | 0 of 355 answered |
| ours_l3_clip_kfq3 | 0.09 m, 0.22° | 0.09 m, 0.27° | 0.12 m, 0.26° | 0.594 | 0.594 | 0 of 391 answered |
- Object extractor, more objects (`max_footprint` 3 m, `min_extent_z` 0.3 m,
  `min_points` 8, `max_range` 80 m), keyframe tuples + map-rule query, `geom`
  feature, validation: A 81%, B 81%, B2 76% (vs. 49 / 71 / 62%), still no
  wrong answer, back-end 8 ms; fewer within 0.25 m before ICP (67 / 48 / 43%)
  because larger objects have noisier centroids. Merge radius 1.2 m instead
  of 0.6 m: no change (A 48%, B 71%, B2 67%).
- Control map from both directions (`configs/boreas/both.toml`), all 796
  `2020-12-01` queries same-view: ported `ours_l3_clip` 3%, improved
  `ours_l3_clip_kfq` 56% (place), 50% within 0.25 m before ICP.
- **Full run of the more-objects variant (`imp9-more-full`), test split**
  (`ours_l3_kfq_more`: keyframe tuples + map-rule query, `geom` feature, looser
  object filter): A 83%, B 92%, B2 64% (place); within (0.25 m, 2 deg) before
  ICP 75 / 83 / 55%; median error 11-14 cm; 0 wrong answers of 814; median
  back-end 16 ms. For comparison BTC: 84 / 78 / 67%, 69 / 46 / 36% before ICP,
  0 wrong, 406 ms.
- Looser object filter (`ours_l3_kfq_more2`: `max_footprint` 4 m,
  `min_extent_z` 0.25 m, `min_points` 6, `max_range` 100 m), validation A 90%,
  B 95%, B2 86%; **test split A 93%, B 97%, B2 76%** (place), within
  (0.5 m, 5 deg) before ICP 90 / 93 / 73%, within (0.25 m, 2 deg) 66 / 67 /
  58%; 0 wrong of 907; back-end 17 ms. Triangles on top of `more` objects:
  validation A 83%, B 71%, B2 67% (no gain).

## Correction (2026-11-11): speed

The first report called the improved `ours` "25 times faster than BTC". That
compared its back-end (17 ms) with BTC's full native call (0.18-0.41 s,
including BTC's own feature extraction). `ours` also needs the L3 object
extraction: 0.34 s per scan on a quiet machine (median of 8 scans; 0.62 s
under load), 78% of it in `objects.cluster` (all point pairs within 0.9 m via
`cKDTree.query_pairs`). End to end, `ours` is about 2 times slower than BTC
today. A faster clustering (voxel-grid or range-image connected components)
is the obvious fix and would change the landmarks, so it needs re-evaluation.

## Decision (2026-11-11): the improved configuration is `ours`

The user decided that the improvement-milestone configuration becomes the
method. In `configs/boreas/main.toml`, `ours` is now the tuple hash with
keyframe map tuples and the map-rule query pool on loosened L3 objects
(identical to `ours_l3_kfq_more2`). The ported configurations (`ours_l1`,
`ours_l2_*`, `ours_l3*`) remain as ablation rows. The code paths are the
options `map_tuples`, `query_pool` (and `tuple_take`) of `methods/ours.py`;
`tuplehash/` itself is unchanged apart from the `kernel` argument.

## Sets C, D, E and the verifier (2026-11-11, all seven sequences complete)

- All seven sequences are complete on disk (`.complete` markers). C, D, E were
  run with `ours` (the improved configuration) and the baselines
  (`cde-refs`, `cde-visual`, `cde-ours`; tables from
  `scripts/boreas/condition_table.py`). Test split, place level:
  C (same view; snow / rain / summer / night / all): `ours` 20 / 83 / 49 / 54 /
  52%, BTC 70 / 74 / 47 / 48 / 60%, Scan Context top 50 11 / 100 / 86 / 88 /
  71%, `visual` 70 / 95 / 75 / 23 / 66%, STD 37 / 70 / 40 / 40 / 47%.
  D (opposite view): `ours` 25 / 66 / 39 / 42 / 43%, BTC 50 / 56 / 26 / 29 /
  40%, Scan Context 5 / 64 / 34 / 38 / 35%, STD 24 / 41 / 23 / 23 / 28%,
  `visual` 1%. E (615 absent test queries): `ours` and BTC answer none;
  Scan Context always answers, STD 553, `visual` 237. `ours` gave 0 wrong
  answers of 1,335 on C+D; BTC 0 of 1,429.
- Back-end time of `ours` depends on the outcome: successes take 11-34 ms
  (median per set), but failed in-map queries run into the 2 s budget, and
  absent queries take 0.77 s (median). BTC takes 0.18-0.20 s either way.
  The earlier "median 17 ms" reflected the high success rate on A, B, B2.
- Diagnosis of the condition failures (ground truth used for the diagnosis
  only): in 93-100% of the failed C/D queries a true tuple is retrieved by
  the hash and fits within `fit_radius`, but the verifier rejects it at the
  pose fitted from the tuple (accepted in 0-7% of failed queries). At the
  ground-truth pose the share of a scan's objects that re-match the map
  within 0.8 m is 71% (A), 68% (rain), 58-59% (summer, night), 43% (snow);
  the ported verifier's likelihood hard-codes a hit probability of 0.8 and
  needs about 45% at the hypothesis pose, which is rougher than the true one.
- Improvement variants, all options of `methods/ours.py` (off in `ours`;
  `tuplehash/` untouched): `p_hit` (hit probability), `refit` (a failed
  hypothesis that passes the `min_fraction` gate is refitted on its matches
  and re-tested), `polish` (after acceptance, re-match and refit on landmark
  matches until the match set stops growing, then two tighter rounds).
  Validation split (A 69, B 21, B2 21, C 217, D 86, E 109 queries), cells
  place / (0.5 m, 5 deg) / (0.25 m, 2 deg) before ICP:

  | variant | A | B | B2 | C | D | wrong | E accepted |
  |---|---|---|---|---|---|---:|---:|
  | ours | 90/87/67 | 95/76/38 | 86/67/43 | 59/57/43 | 64/57/34 | 0/283 | 0/109 |
  | p_hit 0.5 | 96/84/55 | 100/48/29 | 90/62/33 | 78/63/39 | 71/47/22 | 0/336 | 0/109 |
  | refit | 94/88/67 | 100/81/33 | 90/67/43 | 66/63/46 | 69/57/37 | 0/307 | 0/109 |
  | refit + p_hit 0.6 | 99/88/59 | 100/52/29 | 90/67/38 | 78/65/41 | 71/45/21 | 0/338 | 0/109 |
  | refit + polish | 94/94/94 | 100/100/100 | 90/90/90 | 66/66/65 | 69/69/66 | 0/307 | 0/109 |
  | refit + p_hit 0.6 + polish | 99/96/96 | 100/95/95 | 90/86/86 | 78/76/74 | 71/66/64 | 0/338 | 0/109 |
  | refit + p_hit 0.5 + polish | 99/97/94 | 100/90/86 | 90/86/86 | 80/77/73 | 73/66/62 | 0/345 | 0/109 |

  (A first polish with a fixed three-round radius schedule was worse for the
  lowered thresholds, e.g. B 100/86/71 at p_hit 0.6; the table shows the
  converge-then-tighten version.) Selection rule fixed before the runs: best
  mean (0.5 m, 5 deg) rate over the five in-map sets with no wrong answer and
  no accepted absent query. `refit + polish` and `refit + p_hit 0.6 + polish`
  tie at 83.8; the latter is higher at the place level and was taken as the
  candidate; both are run on the test split.
- Maps are now cached per registry method and map key (not per run name), so
  variants of one method share a map.
- **Test split, all six sets** (`imp17-*`, six processes in parallel), place /
  (0.25 m, 2 deg) before ICP: `ours_refit_p06_polish` A 100 / 98, B 100 / 97,
  B2 93 / 89, C 84 / 82, D 78 / 76; `ours_refit_polish` A 98 / 98, B 98 / 98,
  B2 88 / 88, C 64 / 64, D 57 / 57; `ours` A 93 / 66, B 97 / 67, B2 76 / 58,
  C 52 / 39, D 43 / 35. Per session for the p06 variant, C: snow 77, rain 97,
  summer 81, night 82; D: 82 / 90 / 69 / 70. Wrong answers: 0 of 3,279 /
  2,682 / 2,242 answers; no accepted absent query (615). Median error before
  ICP 6-10 cm, 0.09-0.13 deg. Back-end of the p06 variant: answered 21 ms
  median (90th percentile 0.28 s), failed in-map 2.0 s, absent 1.5 s.
- **Disclosure:** the funnel diagnosis that motivated `refit`, `p_hit` and
  `polish` used failed C/D *test* queries. The parameters were chosen on the
  validation split, but C and D are not a clean hold-out for these variants.
- **Scan Context point filter** (baseline fairness). A check on 80 set-A
  queries showed that removing isolated points lifts Scan Context from 81%
  to 100%; the likely cause is sparse high returns such as overhead wires in
  a maximum-height descriptor. (That first check used test queries; the
  setting was then chosen on the validation split only,
  `configs/boreas/baseline_tuning.toml`, run `tune-sc-val`: place level
  A / B / B2 / C / D without filter 93 / 95 / 95 / 56 / 66; 0.5 m voxels with
  fewer than 3 points removed everywhere 100 / 95 / 95 / 84 / 92; within 50 m
  100 / 95 / 95 / 80 / 91; within 25 m 100 / 95 / 95 / 57 / 76.) Selected:
  everywhere, for map and query (`scan_context_filtered`). Test split: A 100,
  B 44, B2 43, C 79 (snow 17, rain 100, summer 98, night 99), D 27. So it
  helps in the same view and hurts in the opposite view on test, against the
  validation result; both Scan Context rows are reported.
- Object extraction: `cluster = "range_image"` option (range-image adjacency
  with the same range-adaptive distance): 0.12 s instead of 0.29 s per scan
  on a loaded machine, 424 instead of 197 objects, only 25% of them within
  0.3 m of an object of the current extractor. Not evaluated for accuracy.
- Merged report with figures for all main rows: `data/work/runs/merged-all/`.

## Hold-out sessions (2026-11-11)

Because the verification variants were designed after inspecting C/D test
queries, three Boreas sessions that nothing had touched were added as a
hold-out: `boreas-2021-02-02-14-07` (winter), `boreas-2021-08-05-13-34`
(summer), `boreas-2021-11-23-14-27` (one year after the map). Sets `H` (same
view, 1,352 queries) and `HD` (opposite view, 1,018) in `configs/splits`; the
existing rows of the split files are unchanged. All configurations were
frozen at commit `a0a5ac5` before the first hold-out frame was read
(`scripts/boreas/run_holdout.sh`); runs `holdout-*`. No choice of any kind
may be made on these sets.

- MegaLoc (2026-11-11): the user permitted the `torch.hub` load. New row
  `visual_megaloc`: MegaLoc global descriptor (8,448-D, compared by cosine
  similarity as it comes, no whitening), top 50, same SuperPoint + LightGlue
  + PnP as `visual`. It was added after the hold-out freeze; nothing about it
  was tuned on any set. Runs `megaloc-*` on all eight sets start after the
  hold-out `visual` group so they do not slow that budget-limited run.

### Hold-out results (2026-11-11, frozen at a0a5ac5; all queries of the three sessions)

Place level / (0.25 m, 2 deg) before ICP, H (same view) and HD (opposite view):
`ours_refit_p06_polish` 92 / 89 and 90 / 86; `ours_refit_polish` 86 / 86 and
79 / 79; `ours` 80 / 59 and 69 / 52; `scan_context_filtered` 99 / 7 and 43 / 0
(99 and 40 after ICP); `scan_context_top50` 92 / 6 and 54 / 0; `btc` 61 / 48
and 52 / 29; `std` 54 / 15 and 37 / 6. Wrong answers: `ours` variants 0 of
1,775 / 1,969 / 2,165; `btc` 0 of 1,363. Per session, p06 variant (H / HD):
2021-02-02 99 / 99, 2021-08-05 81 / 79, 2021-11-23 96 / 92;
`scan_context_filtered` 100 / 50, 98 / 39, 100 / 41; `btc` 76 / 69, 40 / 30,
67 / 59. `visual`: 90 / 78 and 3 / 0 (per session H / HD place: 97 / 3, 84 / 2, 87 / 2), 658 wrong of 1,895 answers. `visual_megaloc`: see the next section.

### MegaLoc baseline, all eight sets (2026-11-11, runs `megaloc-abc`, `megaloc-de`, `megaloc-h`)

Runs at commit `7f7cdd9`, machine otherwise idle, 2 s budget. Test split,
place level / (0.25 m, 2 deg) before ICP [after ICP]:
A 100 / 97 [100], B 4 / 0 [3], B2 3 / 0 [1], C 92 / 73 [91], D 2 / 0 [1].
Per session C: snow 100 / 89, rain 100 / 97, summer 100 / 93, night 67 / 13;
D: 3, 3, 2, 1 (place). Hold-out (all queries): H 100 / 96 [100],
HD 4 / 0 [2]; per session H 100, 100, 100 and HD 4, 3, 4.
Answers: A 382 of 382 (0 wrong), B 288 of 318 (274 wrong), B2 118 (110 wrong),
C 1,414 of 1,529 (10 wrong), D 735 of 1,280 (705 wrong), E 316 of 615 (all
wrong by definition); H 1,349 (0 wrong), HD 770 (733 wrong). Threshold with
validation precision >= 0.99 (inlier count 23): C+D recall 47%, precision
89%, 20 of 615 not-in-map queries accepted.
Time: 1.52 s median per query (descriptor 16 ms, search 2 ms, local matching
of 50 candidates 1.48 s), 1.78 s at the 95th percentile.

Retrieval alone (`scripts/boreas/retrieval_recall.py`, from the candidate
lists in the debug records; test split; a retrieved keyframe within 15 m):
MegaLoc first candidate A 100, B 2, B2 2, C 96, D 2; first 50: 100, 23, 20,
100, 25. Within 25 m, first candidate: 100, 5, 3, 97, 4. Set C per session,
first candidate: 100, 100, 100, night 85 (first 50: 100 everywhere).
Whitened GeM-DINOv2 (`visual`), first candidate: 17, 2, 1, 6, 1; first 50:
84, 25, 21, 69, 20.

Reading: on same-view queries MegaLoc is the strongest baseline at the place
level (A, snow, rain, summer, hold-out). It loses at night in the local
matching, not in the retrieval. In the opposite view it fails like `visual`.

### Run-time measurements of `ours_refit_p06_polish` (2026-11-11)

- Front-end (object extraction), median of 8 scans, two other runs active:
  total 321 ms = range crop 7, ground removal 19, voxel grid 15, k-d tree 15,
  all point pairs within 0.9 m 70 (2.9 million pairs from 86,000 voxel
  points), pair distances and threshold 138, connected components 34,
  per-cluster statistics 41 (371 clusters, 243 objects).
- Back-end, medians from the test runs: answer found: 67 query tuples, 85
  hash searches, 16 candidates, 17 verified hypotheses, 19 ms (hash search 7,
  verification 8). In-map query not found: 638 tuples, 1,010 hash searches,
  4,118 candidates, 2,690 verified hypotheses, 2.0 s (hash search 0.12, fits
  0.04, verification 1.81; 0.67 ms per hypothesis). Not-in-map query: 3,236
  verified hypotheses, 1.9 s. Found answers needed 17 verified hypotheses at
  the median, 337 at the 90th percentile, 2,087 at the 99th.

### Camera-only variant, first attempt (2026-11-11)

- Depth model. FoundationStereo needs a stereo pair; Boreas has one camera.
  Monocular candidates from a web search: Depth Anything 3 (metric model),
  UniDepthV2, MoGe-2, Metric3D v2, Depth Pro. Measured on nine Boreas images
  against the LiDAR: Depth Pro (in `transformers`): scale factor to LiDAR
  1.2-4.2, median relative error after scale alignment 3-19%; Depth Anything
  3 metric large (PyPI package `depth-anything-3`, needs numpy < 2, so it
  runs in its own environment `data/work/envs/da3`; 57 ms per image at
  1008 x 840): scale factor 0.89-1.01, median relative error 2.6-10.5%
  (3-7% on six of eight frames; the snow frame fails for both models).
  Chosen: Depth Anything 3 metric. Depth maps are cached per frame by
  `scripts/boreas/mono_depth_da3.py` under `WORK_ROOT/mono_depth/`.
- `landmarks/mono_objects.py`: pixels back-projected with the intrinsics,
  depth discontinuities removed, then the same ground removal, clustering
  and filter as the LiDAR objects. Query side: model scale, camera-centred
  frame, no LiDAR point read. Map side: scale from the median LiDAR / model
  depth ratio. Result on eight frames: 2-13 objects per image (up to 16 with
  loose settings), mostly vehicles and a few poles; 5-21 LiDAR objects lie
  in the same field of view within 40 m, and a full scan gives about 200.
- `methods/ours_mono.py`: scale-invariant descriptor, similarity fit from
  the four object pairs, verification with the scale as an unknown
  (`tuplehash` untouched). Not yet run; the depth cache for all frames is
  being computed.
- Image corners (L2, SuperPoint, LiDAR depth) with keyframe tuples, map-rule
  query pool, refit, p_hit 0.6 and polish, validation split: A 29% (loose
  radii) or 7% (tight), B 0%, B2 0%; no wrong answer. This is an upper bound
  for corners with monocular depth.
- The object extractor was refactored (`cluster_statistics`); the output is
  identical to the cached landmarks on five frames.
- First run of `ours_mono` (run `mono1-val`, validation split, depth cache
  complete for all 9,626 map and query images): A 0% (69 queries), B 0% (21),
  B2 0% (21); one answer in total, and it was wrong (24 m, 174 deg). The map
  has 2,170 objects and 4,650 tuples (LiDAR variant: 68,699 and 1.9 million).
  A query image gives 6 objects at the median on A (90th percentile 12), 7 on
  B, 0 on B2. At the true pose, with the map-side scale, 24% of the objects
  of an A image lie within 1 m of a map object (16% within 0.5 m); 5% on B,
  0% on B2; the median image has one re-detected object. So the direct
  transfer of the object landmarks to one forward camera does not work.

### Rename (2026-11-11 evening, user decision)

`ours_refit_p06_polish` becomes `ours` (`configs/boreas/main.toml`). The
previous `ours` (one acceptance test per candidate, re-match probability 0.8,
no polish) stays as the ablation row `ours_single_check`. Run directories
recorded before the rename keep the old names. Check: run `rename-check`
(new `ours`, validation queries of A and B, 90 queries) gives the same
answer / no-answer result and the same pose (difference 0.0 m) as the recorded
`ours_refit_p06_polish` rows.

### Run-time work, step 1: every candidate in one batch on the GPU (2026-11-11)

`scripts/bench/exhaustive_gpu.py`. Motivation: 99% of the unanswered in-map
queries of `ours` end at the 2 s budget, not at the end of the candidate list
(0.8% used all query tuples). A complete query produces 1,000 to 2,700
descriptor lookups and 7,000 to 120,000 candidates; the sequential search
verifies about 2,700 of them in 2 s (0.68 ms each).

The benchmark looks up every query tuple, fits every candidate, counts the
matches of every candidate pose against the map objects, and then runs the
unchanged acceptance test of `ours` (refit, score, polish) on the eight
candidates with the highest counts. Batch stages on the GPU (RTX 5090) with
PyTorch operations, no custom kernels yet:

- orderings and descriptors of all tuples (24 orderings tested per tuple);
- descriptor lookup in a hash grid over the six descriptor numbers (cell =
  twice the search radius, so a search ball touches 2 cells per axis, 64 cells
  per lookup; sorted cell keys and binary search). Read-only, built in 0.1 s;
- 4-point fits with Horn's quaternion solution (batched 4 x 4 symmetric
  eigen-solver; the batched 3 x 3 singular value decomposition in double
  precision took 33 ms for 34,000 fits, this takes 4 ms);
- match counts with a dense 2D grid over the map objects (cell = twice the
  match radius, 4 cells per lookup, 3D distance test).

Check against the processor code on one query (37,424 candidates): identical
orderings, descriptors (difference 2e-14), lookup pairs (37,424 of 37,424),
fits (1e-11), and match counts for 37,420 candidates (4 differ by one match,
single precision at the radius boundary).

Result on the validation queries (A 69, B 21, B2 21, C 217, D 86, E 109),
against the recorded sequential runs:

| | sequential (2 s budget) | exhaustive on the GPU |
|---|---:|---:|
| finds the place, A / B / B2 / C / D (%) | 99 / 100 / 90 / 76 / 71 | 99 / 100 / 90 / 78 / 71 |
| queries found by only one of the two | 0 | 4 (all in C) |
| wrong answers, not-in-map accepted | 0, 0 of 109 | 0, 0 of 109 |
| back-end time, answer found: median / 99th percentile / maximum | 22 / 1,969 / 2,004 ms | 28 / 61 / 65 ms |
| back-end time, in map without answer: median / maximum | 2,001 / 2,008 ms | 23 / 75 ms |
| back-end time, not in map: median / maximum | 2,001 / 2,015 ms | 6 / 59 ms |

Stage medians when an answer is found (34,000 candidates): tuple selection on
the processor 1.6 ms, descriptors 0.4 ms, lookup 3.5 ms, fits 4.1 ms, match
counts 15.8 ms, acceptance test on the processor 1.8 ms. The first candidate
by count passed the acceptance test in all but a few queries (at most two were
tried when an answer was found).

With every query tuple instead of the 1,024 largest (median 1,141, maximum
2,471 tuples; up to 276,000 candidates) the found rate does not change and the
time doubles. The limit of 1,024 is therefore not what loses the remaining
queries.

Pose votes (diagnosis with ground truth on the validation queries only):
each candidate votes for its pose in bins of 3 m and 10 deg; 0.34 ms on the
GPU.

| set | a correct candidate exists | largest bin is at the true pose | found by `ours` | correct candidates (median) | largest correct / largest wrong bin (median) |
|---|---:|---:|---:|---:|---:|
| A | 100% | 96% | 99% | 80 | 96 / 10 |
| B | 100% | 100% | 100% | 141 | 155 / 7 |
| B2 | 100% | 95% | 90% | 98 | 104 / 11 |
| C | 97% | 82% | 78% | 43 | 47 / 9 |
| D | 94% | 73% | 71% | 58 | 66 / 8 |

- Not-in-map validation queries: largest bin 5 (median), 14 (maximum).
- Of the 75 in-map validation queries without an answer, 63 have a correct
  candidate (median 5 correct candidates) and for 28 the largest bin is at
  the true pose. The acceptance test rejects them because too few objects
  re-match (highest count 31 at the median, about 68 needed).
- Votes alone as the decision (largest bin of at least 15): 75% accepted and
  correct, 18 of 414 accepted at another pose, 0 of 109 not-in-map accepted.
  Votes rank well; they do not replace the acceptance test.

Not yet done: custom kernels, object extraction on the GPU, a registered
method that uses this path (the benchmark reads landmarks from the cache), a
run on the test split.


## Night of 2026-11-11/12: GPU pipeline, vote-first decision, new baseline, camera landmarks

User decisions (2026-11-11, late evening): go for the run-time steps R2-R5,
the vote-first decision (V1), dense tuple sampling (V0, V2), BEVPlace++ (B1)
and the camera landmark studies (C1-C4). Wrong answers matter more than
missed ones (loop closure). CuPy raw kernels are accepted as the tool chain.
Oxford RobotCar is dropped (withdrawn by its owners on 2026-10-22; calibration
problems reported to the user). Implementation by Opus agents in parallel;
the lead session checks each delivery and writes this log. Times measured
during the night share the GPU and the processor with other jobs and are
marked; the timing table on the idle machine is at the end of this section.

Preparation: `cupy-cuda13x` 14.2 as the optional dependency `gpu` (raw
kernels compile at run time; arrays are shared with PyTorch without copies).
The batch stages of the benchmark moved to `src/ellipse_recog/gpu/torch_ops.py`.
`methods/__init__.py` imports optional method modules if they exist;
`make_extractor` finds a landmark kind `<kind>` in `landmarks/<kind>.py`.

### R3: object extraction on the GPU (`landmarks/objects_gpu.py`)

Same rule as `landmarks/objects.py`: range and height filter with the ground
grid, voxel downsampling, links between voxels within the range-dependent
distance, connected components, cluster statistics. Ten CUDA kernels in
`gpu/extract_kernels.py`; PyTorch does the radix sorts and prefix sums.

- Links: uniform grid with cells of 0.9 m; every voxel tests the forward half
  of its 27 neighbour cells; linked voxels are joined in a union-find with
  atomic compare-and-swap. The smaller root wins, so the root is the smallest
  voxel index, which is SciPy's label order.
- Identical output by construction: every float operation that decides a
  filter or a link runs in NumPy's order without fused multiply-add; voxel
  sums run in input order; the cluster mean falls back to a sequential sum
  where the parallel sum could round differently.
- Agreement (agent, 747 frames: 224 map keyframes and all 523 validation
  queries): voxels, labels, object count (137,129) and float32 positions
  bit-identical; 3 objects differ in a `geom` value by at most 1.8e-15.
  Independent check by the lead session on 40 other validation frames: 7,353
  objects on both sides, no difference in position, size, saliency or feature.
- Time, measured under load (processor load 40-55 on 16 threads): GPU 0.80 ms
  median per scan end to end (0.43 ms device time), processor 717 ms in the
  same run (216-314 ms at lower load). Largest GPU parts: union-find 0.10 ms,
  three radix sorts 0.09 ms, upload of the points 0.08 ms.
- The cached processor landmarks stand for the GPU extractor in accuracy
  runs. `position = "axis"` and `cluster = "range_image"` are not implemented
  on the GPU.
- Processor-code quirk found and reproduced, not changed:
  `height_above_ground` looks up the 3 x 3 neighbour cells through the linear
  index, which wraps at the row ends to a cell about 200 m away. It changes
  the height-filter decision for 9 of 8.7 million kept points in 60 frames.

### R4 and R2: custom kernels for the back-end and the method `ours_gpu`

Files: `gpu/cuda/backend.cu` (kernels), `gpu/kernels.py` (compilation with
CuPy, map structures), `gpu/backend.py` (`Backend`, one method per stage,
exchangeable lookup and decision), `methods/ours_gpu.py`,
`configs/boreas/gpu.toml`, `scripts/bench/kernels_bench.py`.

Stages, all on the GPU, from the query object positions to ranked candidates:

1. Tuple selection (5 nearest neighbours per object, one warp per object;
   rank by span). Same tuples in the same order as `_map_rule_pool`.
2. The 24 orderings and 6 descriptor numbers, one thread per (tuple,
   ordering). Float64 without fused multiply-add, so the validity decisions
   equal NumPy's.
3. Lookup in the hash grid, one warp per probe over 64 cells; distance test in
   float32 with a margin band, entries inside the band are decided in float64.
4. 4-point fit per candidate: largest eigenvalue of Horn's matrix by Newton's
   method on the characteristic polynomial, eigenvector from the adjugate and
   two steps of inverse iteration (without them the rotation was off by 8.5e-7
   where two eigenvalues are close).
5. Match count per candidate, one warp per candidate; float32 relative to the
   map centre with an error band, decisions inside the band are redone in
   float64.
6. Pose-vote bins (not used by `ours_gpu`).

`ours_gpu` uses the map and the cached objects of `ours`. Decision: the
unchanged acceptance test of `ours` (refit, polish, on the processor) on the
8 candidates with the highest counts. No time budget.

Agreement with the processor code:

- Agent, all 523 validation queries: same tuples, same probes, same
  17,359,788 candidate pairs, poses within 2.4e-10 (rotation) and 2.0e-9 m, 0
  of 1,023,552 sampled counts differ.
- Lead session, own script, 12 validation queries: same tuples; pair count
  equal to the `cKDTree` result and every pair within the radius; 3,600
  sampled candidates with fits within 1e-11 of `fit_rigid` and identical
  counts.

Results, recomputed by the lead session from the run directories
(`gpu-val-*`, `gpu-test-*`, `gpu-holdout-*`) with the standard evaluator;
finds the place before ICP / pose within (0.25 m, 2 deg) before ICP / after
ICP, in %:

| set | `ours` (sequential, 2 s budget) | `ours_gpu` |
|---|---:|---:|
| A (test, 382) | 100 / 98 / 100 | 100 / 100 / 100 |
| B (test, 318) | 100 / 97 / 100 | 100 / 100 / 100 |
| B2 (test, 318) | 93 / 89 / 93 | 95 / 93 / 95 |
| C (test, 1,529) | 84 / 82 / 83 | 87 / 86 / 85 |
| D (test, 1,280) | 78 / 76 / 78 | 80 / 79 / 80 |
| H (hold-out, 1,352) | 92 / 89 / 92 | 94 / 93 / 94 |
| HD (hold-out, 1,018) | 90 / 86 / 90 | 92 / 90 / 92 |

- Wrong answers: 0 of 3,356 answers on the test split, 0 of 2,198 on the
  hold-out; largest position error of any answer 1.42 m. Not-in-map queries
  answered: 0 of 615.
- The hold-out was run once with the frozen configuration. Its first start
  failed with an out-of-memory error while the map loaded (other jobs held
  31.4 of 32 GB); no query had been evaluated.
- The gain over `ours` comes from the removed time budget: every candidate is
  evaluated, and more exact poses come from the top candidates by count.
- Time, measured under load (GPU shared, processor load 41-57): the whole
  batch takes 2.2 ms (median), 9.7 ms (90th percentile), 18.5 ms (maximum) for
  29,000 candidates at the median. The acceptance test on the processor takes
  1.7 ms (median) and is now about half of the back-end. Back-end as recorded
  by the runner on the test split: 11.4 ms median, 45 ms maximum when found;
  12.1 / 49 ms in map without answer; 6.4 / 19 ms not in map (`ours`: 21 ms /
  2.0 s, 2.0 s, 1.5 s). The torch operations of step 1 took 76 ms per query
  in the same loaded run.
- The fused fit-and-count kernel is slower than the two separate kernels
  (1.04 ms against 0.36 ms) and is not the default.

### Decision before the hold-out run of the vote-first methods (2026-11-12, about 01:35)

Both vote-first configurations are frozen in `configs/boreas/vote.toml`
(calibrated on the validation split only; test-split results seen).
`ours_vote` (same map and index as `ours`) is the main row; `ours_vote_dense`
(map tuples from 3 of 7 neighbours) is the dense-sampling variant. Both run
once on H and HD; both results are reported whatever they are.

### V1: vote-first decision (`methods/ours_vote.py`, `gpu/vote_ops.py`, `configs/boreas/vote.toml`)

Same map, objects, query tuples and candidates as `ours`. Only the decision
differs. Work per query is fixed (candidate cap 400,000, 8 groups, fixed
passes); there is no time budget.

1. Every candidate gets its 4-pair pose (batch; fit-residual gate).
2. The poses vote in bins of 3 m and 10 deg in (x, y, yaw), on two grids
   offset by half a bin. A vote is a distinct (query tuple, map tuple) pair.
   The 8 largest groups that do not overlap are kept.
3. Each group pools the object pairs (query object, map object) of its
   candidates, makes them one-to-one by mutual best support, and gets one
   least-squares rigid fit on all pooled pairs. Three fixed passes refit on
   the pooled pairs within 4 m, 0.8 m and 0.8 m of the current pose. The wide
   pass removes pairs of wrong candidates that fell into the bin; each pass
   selects among all pooled pairs.
4. One match count per group: query objects that land on distinct map objects
   within 0.8 m at the pooled pose.
5. The group with the highest count is the answer if
   `count >= 20 + 0.16 N` (N = number of query objects). Output pose: one fit
   on the counted matches and one refit on the matches within 0.4 m.

Calibration on the validation split (414 in-map and 109 not-in-map queries):

- Counts of the 3,326 groups that are not at the true pose: median 6, 99th
  percentile 19, maximum 35. They grow slowly with N (largest 8 for N <= 50,
  35 for N of 300-400).
- Best group at the true pose (375 of 414 in-map queries): count minimum 24,
  5th percentile 46, median 112.
- The line `20 + 0.16 N` lies at least 1.56 times above every false group.
- The log-likelihood form of `ExtraVerifier` separates worse, because the
  false counts do not grow like p0 N: with the parameters of `ours` it
  accepts 354 of the 375 true groups, the linear rule 368-371 at a margin of
  1.3-1.5.
- Sweeps (groups 4-32, bins 2-5 m and 5-15 deg, hash radius 0.6-1.2, tuple
  cap 512-all, pass radii) change the found rate by at most 2-3 queries per
  set. A query tuple cap of 256 loses 6-14 points.
- Two validation queries that `ours` finds are lost (3 and 6 correct
  candidates among 19,000 and 57,000; their bins have 2-4 votes, below wrong
  bins of 6-9). 32 queries that `ours` misses are found.
- Changes to the design of the brief, each from a measured failure: the first
  fit uses all pooled pairs and the wide 4 m pass follows (a least-squares
  fit followed by drop-only passes failed when a few pairs were 34-37 m off);
  unweighted fit (3 more queries than weighting by support, none lost);
  linear acceptance.

Results, recomputed by the lead session from the run directories (`vote-val`,
`vote-test-*`, `vote-dense-test-*`); finds the place / pose within (0.25 m,
2 deg) before ICP / after ICP, in %; test split:

| set | `ours` | `ours_gpu` (top 8 by count) | `ours_vote` | `ours_vote_dense` |
|---|---:|---:|---:|---:|
| A (382) | 100 / 98 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| B (318) | 100 / 97 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| B2 (318) | 93 / 89 / 93 | 95 / 93 / 95 | 98 / 98 / 98 | 99 / 99 / 99 |
| C (1,529) | 84 / 82 / 83 | 87 / 86 / 85 | 97 / 94 / 96 | 98 / 95 / 96 |
| D (1,280) | 78 / 76 / 78 | 80 / 79 / 80 | 95 / 90 / 95 | 97 / 93 / 97 |
| wrong answers | 0 of 3,279 | 0 of 3,356 | 0 of 3,712 | 0 of 3,749 |
| not-in-map answered | 0 of 615 | 0 of 615 | 0 of 615 | 0 of 615 |

- Per session, `ours_vote` (`ours`): C snow 98 (77), rain 100 (97), summer 96
  (81), night 95 (82); D snow 99 (82), rain 98 (90), summer 89 (69), night 93
  (70). `ours_vote_dense`: C 99 / 100 / 96 / 96, D 99 / 98 / 95 / 95.
- Largest position error of any answer: 1.37 m (`ours_vote`), 1.10 m (dense).
- Validation: A 99, B 100, B2 100, C 86, D 83 (`ours`: 99 / 100 / 90 / 76 /
  71), no wrong answer, 0 of 109 not-in-map.
- A query without any candidate raised an error during the test run (3
  not-in-map queries). The agent fixed the code (the query now returns "not
  in map"), removed those 3 rows and reran them. No parameter changed.
- Time (torch operations, measured under load): 14 ms median, 29 ms maximum
  at low load in the prototype; 37-88 ms median and up to 547 ms in the
  test-split runs under heavy load. The kernel version and the idle-machine
  timing follow below.

### V0 and V2: denser tuple sampling (`scripts/bench/tuple_rules.py`)

Diagnosis on the 414 in-map validation queries (medians per query): 187
objects, 107 (61%) with a map counterpart within 0.8 m at the true pose (63%
for found queries, 33% for lost queries of A-C, 36% for lost queries of D).
"True match" = a query tuple whose four objects all have counterparts and
whose counterpart 4-set is a map tuple.

| rule on both sides | map tuples | query tuples | true matches, all tuples | true matches within the 1,024 cap | queries without a true match within the cap |
|---|---:|---:|---:|---:|---:|
| 3 of 5 nearest (present) | 1.90 M | 1,090 | 34 | 30 | 12 |
| 3 of 7 | 6.15 M | 3,652 | 106 | 37 | 15 |
| 3 of 9 | 13.7 M | 8,495 | 244 | 33 | 30 |
| 3 of 12 | 31.4 M | 20,638 | 539 | 26 | 35 |
| all 4-subsets within 8 / 12 m | 0.8 / 5.8 M (estimate) | 2,948 / 20,256 | 9 / 72 | 2 / 1 | 140 / 165 |

- Denser rules raise the number of true matches about linearly with the
  number of query tuples; the share of true matches among the query tuples
  stays near 3%. A gain needs the cap removed, which multiplies the
  candidates.
- Vote-first decision per rule, validation, finds the place A / B / B2 / C / D
  (no wrong answer in any run): map 3 of 5 and query 3 of 5: 99 / 100 / 100 /
  86 / 83 (29,000 candidates at the median); map 3 of 7, query 3 of 5: 99 /
  100 / 100 / 88 / 83 (58,000); both 3 of 7, all tuples: 100 / 100 / 100 / 88 /
  85 (209,000, margin to the false groups only 1.37); both 3 of 9: 100 / 100 /
  100 / 90 / 84 (507,000, margin 1.23).
- Frozen as `ours_vote_dense`: map 3 of 7, query 3 of 5, line `15 + 0.17 N`
  (margin 1.52). Index 384 MB on disk (present: 124 MB), built in 104 s.
- Thinned queries (a random share of the query objects kept; finds the place
  A / B / B2 / C / D, no wrong answer): 50% kept: 68 / 86 / 81 / 41 / 44 with
  the present rule, 80 / 90 / 90 / 58 / 58 with the dense map; 30% kept: 17 /
  38 / 5 / 5 / 6 against 36 / 62 / 24 / 11 / 17 (both sides 3 of 9: 43 / 67 /
  43 / 14 / 24); 20% kept: 1 / 5 / 5 / 1 / 0 against 7 / 14 / 14 / 4 / 5.
  The acceptance line calibrated on full scans (intercept 20) is too strict
  for few objects; queries with few objects need their own calibration.
- Reading: on full scans the gain of denser sampling is small (5 of 414
  validation queries; 1-2 points on the test split). With few objects it
  about doubles the found rate, which supports the user's hypothesis for
  sparse queries; it does not make a query with 20% of the objects work.

### R4, lookup structures (`gpu/lookup_grid.py`, `gpu/lookup_kdtree.py`, `scripts/bench/lookup_bench.py`)

Question of the user: can CUDA threads walk a k-d tree in parallel, and how
does it compare with the grid? Three structures behind one interface
(`query(q (Q, 6)) -> (query row, map row)`), all custom kernels:

- `GridSorted`: cells of `cell x radius`, sorted cell keys, binary search.
- `GridHash`: the same cells, found through an open-addressing hash table.
- `KDTree`: left-balanced k-d tree in one flat array, built on the GPU, with
  stack-free traversal (after Wald, arXiv 2211.00120 and 2210.12859). Each
  query is split into 2^L threads, one per sub-tree at level L.

Agreement with `cKDTree` (agent, 523 validation queries): the same pair sets
apart from pairs within 1e-5 of the radius (8 missing and 14 extra of
17,359,788 at radius 0.8). Lead session, own script, 8 queries: no missing,
no extra and no duplicate pair for all three structures.

Kernel time per query (1,752 descriptors and 28,819 result pairs at the
median; structures alternating call by call; measured under load):

| structure | median | 90th percentile |
|---|---:|---:|
| PyTorch `HashGrid` (cells of 2 x radius) | 3.32 ms | 6.67 ms |
| `GridHash`, cells of 1 x radius | 0.100 ms | 0.118 ms |
| `GridSorted`, cells of 1 x radius | 0.103 ms | 0.119 ms |
| `GridHash`, cells of 2 x radius | 0.693 ms | 0.814 ms |
| `KDTree`, start level 12 | 0.730 ms | 0.886 ms |
| `cKDTree` on the processor, one thread | 42-99 ms (load dependent) | |

- Cells of 1 x radius test 814 points per descriptor, cells of 2 x radius
  4,909, for 21.5 pairs found.
- The k-d tree is exact and runs in parallel, but each step reads an address
  that depends on the step before, and only 5-11% of the lanes of a warp do
  useful work, because the sub-trees of one query need between 0 and 4,579
  node visits (263 node visits per pair found). With one thread per query it
  takes 22 ms; the split into sub-trees brings it to 0.73 ms. In six
  dimensions with a radius close to the point spacing the search ball touches
  very many one-point regions; the grid reaches the same volume with a few
  independent lookups.
- Scaling (map copies with offsets; time for 4,000 descriptors): `GridSorted`
  0.18 ms at 2 million, 0.25 ms at 10 million, 0.78 ms at 50 million, 1.96 ms
  at 200 million descriptors (structure 5.8 GiB); k-d tree 1.7 / 5.2 / 10.8 /
  37.1 ms. When the local density rises (552 pairs per descriptor at 50
  million), cells of half the radius are faster (2.5 ms against 4.5 ms).
- Radius 1.6 (1.46 million pairs per query): grid 0.60-1.95 ms, k-d tree
  5.7 ms, `cKDTree` 806 ms.
- The public library cudaKDTree (read on the web, not built): closest-point
  and k-nearest queries; a generic N-dimensional point type exists; a
  fixed-radius query that returns all neighbours with a variable-length
  output is not provided.
- Memory at 1.9 million: 64 MB (`GridSorted`), 119 MB (`GridHash`), 51 MB
  (k-d tree). Build time 11-25 ms.

### B1: BEVPlace++ baseline (`methods/bevplace.py`, `configs/boreas/bevplace.toml`, `external/bevplace2`)

Official code (github.com/zjuluolun/BEVPlace2, commit 2d0636d, MIT licence)
and the released weights (trained on KITTI). Global descriptor retrieval,
then rotation-equivariant local features with RANSAC for x, y and yaw;
height, roll and pitch from the retrieved keyframe, as in the paper.

Checks of the port by the agent: the bird's-eye-view generator reproduces
the released KITTI images pixel by pixel (the script in the repository does
not; the released images use `min(30 x count, 255)`); recall at 1 on KITTI
00 / 02 / 05 / 06 / 08: 100.0 / 99.4 / 98.2 / 100.0 / 99.4 (paper 100.0 /
99.3 / 100.0 / 100.0 / 99.1); KITTI 08 global localisation 98.5% success
(paper 98.5%); 100 of 100 Boreas map keyframes retrieve themselves with zero
pose error. One deliberate deviation: pixels are converted to metres at the
cell centre (the upstream corner convention adds up to 0.57 m for reversed
views). `localize` reads only the points of the frame.

Two rows: `bevplace` (first candidate, upstream protocol) and
`bevplace_top50` (pose check on the first 50 candidates, most inliers wins;
the number of candidates and the acceptance threshold were the tuned values,
as for the other baselines). Threshold frozen on validation: 27 inliers (no
wrong answer on validation).

Results recomputed by the lead session from the run directories
(`bevplace-test-*`, `bevplace-holdout-*`); test split; finds the place /
(0.25 m, 2 deg) before ICP / after ICP, in %:

| set | `bevplace` | `bevplace_top50` | `bevplace_top50` at threshold 27: found, wrong answers |
|---|---:|---:|---:|
| A | 99 / 89 / 99 | 100 / 90 / 100 | 100, 0 |
| B | 92 / 46 / 92 | 100 / 51 / 99 | 99.7, 0 |
| B2 | 90 / 38 / 90 | 100 / 42 / 100 | 98.4, 0 |
| C | 94 / 70 / 92 | 97 / 76 / 95 | 96.9, 1 |
| D | 83 / 33 / 82 | 95 / 40 / 95 | 93.7, 1 |
| E (not in map) | always answers | always answers | 2 of 615 answered |
| H (hold-out) | – | 99.9 / 82 / 99.9 | 99.8, 1 |
| HD (hold-out) | – | 98.9 / 42 / 98.8 | 97.7, 0 |

- Without a threshold the method always answers: 108 wrong poses in 3,827
  in-map answers (`bevplace_top50`), 380 (`bevplace`).
- Before ICP the pose in the opposite direction is limited by roll and pitch
  taken from the map keyframe (median 1.9 deg in B and B2); yaw (0.13 deg)
  and position (0.10-0.14 m) are accurate.
- Per session, place level: C snow 89, rain 100, summer 100, night 99; D
  snow 84, rain 99, summer 100, night 99. Snow fails in retrieval (airborne
  snow doubles the occupied cells near the sensor).
- Time (low load, 100 queries): front-end 25 ms (image 10, network 15),
  retrieval 0.3 ms, pose check of 50 candidates 69 ms, total 95 ms. First
  candidate only: about 40 ms. Map: 865 MB (2,237 keyframes, 2.86 million
  keypoints with descriptors).
- Consequence: a learned LiDAR method with rotation invariance reaches the
  place level of the vote-first method in every set, also in the opposite
  direction. The earlier statement "the best baseline reaches 40-78% in the
  opposite direction" no longer holds.

### Hold-out result of the vote-first methods (2026-11-12, one run each, frozen)

Runs `vote-holdout` and `vote-dense-holdout` (all queries of the three
hold-out sessions; no error, no retry). Finds the place [95% interval] /
(0.25 m, 2 deg) before ICP / after ICP, in %:

| method | H (same direction, 1,352) | HD (opposite direction, 1,018) | wrong answers | per session, H | per session, HD |
|---|---:|---:|---:|---|---|
| `ours` (sequential) | 92.2 [90-95] / 89 / 92 | 90.2 [87-93] / 86 / 90 | 0 of 2,165 | 99.3 / 80.9 / 96.5 | 99.1 / 79.1 / 92.4 |
| `ours_gpu` (top 8 by count) | 93.6 [91-96] / 93 / 94 | 91.7 [89-94] / 90 / 92 | 0 of 2,198 | 99.3 / 84.0 / 97.3 | 99.1 / 81.1 / 94.7 |
| `ours_vote` | 96.3 [95-98] / 95 / 96 | 96.5 [95-98] / 93 / 97 | 0 of 2,284 | 99.6 / 91.3 / 98.0 | 99.7 / 92.3 / 97.4 |
| `ours_vote_dense` | 97.6 [96-99] / 96 / 98 | 97.7 [96-99] / 96 / 98 | 0 of 2,315 | 99.8 / 94.7 / 98.4 | 99.7 / 94.7 / 98.8 |
| `bevplace_top50`, threshold 27 | 99.8 / 82 / 99.8 | 97.7 / 42 / 97.7 | 1 of 2,345 | 99.8 / 99.8 / 100.0 (no threshold) | 99.1 / 97.9 / 99.7 (no threshold) |

Sessions in order: 2021-02-02, 2021-08-05, 2021-11-23. The summer session is
the weak one for the vote-first methods (91-95%); BEVPlace++ is at 98-100%
there. Largest position error of any answer: 1.12 m (`ours_vote`), 0.91 m
(`ours_vote_dense`). No hold-out query was inspected.

### Vote-first decision in kernels, live extraction (`ours_gpu` with `decision = "vote"`)

New kernels in `gpu/cuda/backend.cu`: vote bins on both grids, greedy group
selection, group members and pooled pairs, support and mutual-best
assignment, and one block per group for the pooled fit, the three passes,
the match count and the final fit. Configurations `ours_gpu_vote`,
`ours_gpu_vote_dense` and `ours_gpu_vote_live` (objects extracted with
`objects_gpu` at query time) in `configs/boreas/gpu.toml`.

Equality with the torch reference (`ours_vote`, `ours_vote_dense`):

- Agent, engine against engine on all 523 validation queries: same groups,
  votes, pooled pairs, counts and decisions. The candidate count differs by
  one in 20 queries (33 for the dense map): pairs within 7.2e-7 m of the hash
  radius, decided in float32 by the reference lookup and in float64 by the
  kernel lookup. With the reference lookup plugged in, every output is
  identical.
- Lead session, run directories compared query by query (`gpu-vote2-*`
  against `vote-*`): the same answered / not answered status for all 4,442
  test queries and all 523 validation queries, for both configurations and
  for the live-extraction variant; largest pose difference 1.8e-12 before
  ICP and 2.3e-13 after ICP. The result tables are therefore those of
  `ours_vote` and `ours_vote_dense`. The hold-out was not run again.
- Time recorded by the runner on the test split, under load: back-end 4.4 ms
  median, 12.4 ms at the 99th percentile, 18.3 ms maximum when found; 4.8 /
  11.4 ms in map without answer; 4.4 / 13.7 ms not in map. Live extraction
  1.9 ms median in the runner. The torch reference took 37 ms (median) and up
  to 547 ms in its runs under load.
- GPU memory: 213 MiB for the map structures and 57 MiB working memory per
  query (torch reference: 147 + 863 MiB).
- 183 tests pass.

### C1: which landmarks of one camera image are found again (`scripts/study/camera_landmarks.py`, `redetect.py`)

Validation split only (ground truth used for diagnosis): 414 query images
(A 69, B 21, B2 21, C 217, D 86) and the 429 map images within 100 m of
them. Landmark types: SAM segments (`sam_*`), semantic classes from
Mask2Former trained on Mapillary Vistas (`sem_*`; vehicles and people are
removed, as the user proposed with a YOLO-like mask network), SuperPoint
corners restricted by class (`corners_*`), ground marks, vertical lines, and
the present `mono_objects`. Depth sources: LiDAR points projected into the
image (upper bound) and the cached monocular depth (Depth Anything 3 metric).
Map sides: M1 = the same landmark type from the map images with LiDAR depth,
merged within 0.5 m, seen in at least 2 frames; M2 = the LiDAR object map of
`ours` (68,699 objects). "Found again" = a map landmark within 0.8 m at the
true pose. Chance = the same after a random shift of 3-8 m.

Opposite direction (B, B2, D; 128 images): landmarks per image / share found
again / chance:

| type | LiDAR depth, M1 | LiDAR depth, M2 | monocular depth, M1 with LiDAR depth | monocular depth, M2 |
|---|---|---|---|---|
| corners on static classes (`corners_static`) | 146 / 57% / 14% | – | 414 / 34% / 15% | – |
| corners on structures (`corners_struct`: poles, signs, buildings, fences, walls) | 74 / 59% / 6% | 74 / 33% / 5% | 174 / 28% / 6% | 174 / 12% / 4% |
| semantic objects (`sem_obj`: poles, signs, static objects) | 8 / 53% / 1% | 8 / 66% / 6% | 9 / 12% / 1% | 9 / 15% / 5% |
| SAM segments on static classes | 56 / 39% / 6% | 56 / 34% / 6% | 66 / 18% / 6% | 66 / 11% / 5% |
| ground marks | 2 / 37% / 5% | – | 1 / 36% / 4% | – |
| LiDAR objects in the camera view (reference) | – | 33 / 68% / 12% | – | – |
| present `mono_objects` | – | – | – | 4 / 12% / 4% |

- Agreed criterion (at least 40 landmarks per image, at least 40% found
  again in the opposite direction, chance at most half the share): passed
  with LiDAR depth by the corner types against M1 and by `corners_struct`
  against M2; not passed by any type with monocular depth.
- Cause: the monocular depth per landmark. After the per-image scale
  correction the position is off by 1.3-1.8 m (median) for corners, 2.4-4 m
  for segments and 3-4.7 m for poles; the monocular / LiDAR depth ratio of
  poles spans 0.75-1.22 (10th to 90th percentile). The lead session checked
  one overlay: all corners on a utility pole are wrong with monocular depth
  and right with LiDAR depth.
- "Found again" for corners means that some map corner of the type lies
  within 0.8 m, not that the same physical corner was detected. It measures
  structure, which serves verification; tuple hashing needs positions that
  repeat.
- Classes against M2 with LiDAR depth: traffic signs 88-89%, billboards 88%,
  utility poles 74%, poles 55% (chance 3-6%).
- A thin-or-wide attribute agrees between camera landmark and LiDAR object
  for 62% of true matches and 25% of chance matches.
- 17 of the 21 B2 validation images have water or dirt on the lens (the
  monocular scale is off by a factor of 12); B2 does not test camera
  methods.
- Dense tuples: all 4-subsets within a 30 m span give 1.4e5 true 4-subsets
  per query image for `corners_struct` with LiDAR depth, but 1.9e12 map
  tuples for the whole route. For `sem_obj` against M2 with monocular depth
  90% of the images have no true 4-subset.
- C2 (visual words): the DINOv2 features of map-side `corners_static` were
  clustered into 256 words; words were ranked by their re-detection rate on
  one half of the route and tested on the other half. The best 80 corners per
  image (monocular query) are found again at 49% (chance 18%), a random 80 at
  34%, the nearest 80 at 41%. Selection by appearance helps; it does not
  remove the depth error.

### C4: depth from a few frames (`scripts/study/fewframe_depth.py`)

Frames 0.1, 0.3 and 0.5 s before the query (0.85, 2.55 and 4.3 m of travel
at the median). Variants, all camera-only: SuperPoint + LightGlue matches,
relative pose from the essential matrix, triangulation, scale from the
median of the monocular depth; Depth Anything 3 in its any-view mode
(DA3-LARGE-1.1); an oracle with the true relative poses.

- Coverage: 12-13% of the corners get a triangulated depth with an expected
  error below 2%. The car moves along the camera axis (1.3 deg off at the
  median), and corners within 10 deg of the travel direction get no usable
  depth. 21.5% of the B and D images get no few-frame depth at all, because
  the relative pose fails its check (night, rain).
- Accuracy in the opposite direction (median 3D error, `corners_struct`):
  monocular 2.51 m; any-view network with estimated poses 1.74 m (80%
  coverage); triangulated 1.21 m (12% coverage; the monocular error on the
  same corners is 1.52 m); triangulated with the LiDAR scale 0.64 m; true
  poses 0.57 m.
- The camera-only metric scale is off by 6.0-6.5% per image at the median,
  twice what the lead session had assumed (3%).
- Poles: 3.67 m monocular, 2.10 m triangulated (10% coverage); the any-view
  network does not lower the pole error (3.85 m).
- Re-detection in the opposite direction: no type passes the criterion when
  images without few-frame depth count as zero. `corners_static` against M1
  passes narrowly on the images that have depth (41-44% found, chance 16-17%).
- Objects clustered from the any-view depth: 3 per image, 19% found again
  against M2 (reference: 33 LiDAR objects in the camera view, 68%).
- Time under load: 4 views through the any-view network 0.46 s; three
  LightGlue pairs and poses 0.12 s.
- Reading: frames from a forward camera on a forward-moving car give little
  parallax where the landmarks are. A side-looking camera or a stereo pair
  would; Boreas has neither.

### Camera: exhaustive pose search as an upper bound for any retrieval (`scripts/study/posesearch.py`)

Question: can one image be localised against the map at all, if retrieval
were perfect? For each validation query image every pose on a grid over the
map is scored by the number of camera landmarks that agree with the map
(score = min of agreeing landmarks and agreeing map objects). Grid: the
trajectory of the map drive every 1 m (M1) or 2 m (M2), lateral offsets 0 and
+-3 m, yaw in 0.25 deg bins; roll, pitch and height from the nearest map
frame. The truth counts as found if it has the best score (best within 2 m
and 5 deg of the true pose; poses within 10 m and 20 deg are not wrong; ties
count against the truth). M1 covers 0.87 km of trajectory (validation
region), M2 4.48 km. Images: 35-44 per same-direction set, B 21, D 86 (S5
rows: A 23, C 20).

Share of images where the truth ranks first / is among the best 10 peaks:

| score | same direction (A, C) | opposite direction (B, D) |
|---|---:|---:|
| objects (`sem_obj`) against M2, direction +-1 deg and range +-25%, monocular or LiDAR depth; 8 gate variants | 0% / 0% | 0% / 0% |
| `corners_struct` against M1, direction +-0.5 deg and range +-25%, monocular | 32% / 53% | 4% / 12% |
| the same with LiDAR depth | 48% / 67% | 3% / 22% |
| `corners_struct` against M1, 3D distance 0.8 m, monocular (present rule) | 22% / 47% | 2% / 13% |
| `corners_struct` against M1, 3D distance 0.5 m, LiDAR depth | 86% / 86% | 55% / 71% |
| the same at 0.8 m | 86% / 86% | 41% / 64% |
| at 0.8 m with a stereo error model, baseline 0.3 m | 84% / 86% | 26% / 56% |
| at 0.8 m with a stereo error model, baseline 0.12 m | 72% / 79% | 17% / 36% |
| `corners_struct` against M2, 3D distance 0.5 m, LiDAR depth | 16% / 28% | 24% / 40% |
| `sem_obj` (+ vertical lines) against M2, 0.5 m, LiDAR depth | 21% / 30-42% | 31% / 48-50% |

Stereo error model: range noise z^2 x 0.2 px / (f b) with f = 1,440 px, no
bias, on top of the LiDAR depth.

- With monocular depth no score localises in the opposite direction (at most
  5% first, 16% in the best 10). A loose range gate gives wrong poses more
  matches than the truth (82 against 40 at the median), a tight gate loses
  the true matches to the depth error.
- Object-level landmarks against the dense LiDAR object map have no power:
  about 9 landmarks per image, 68,699 map objects.
- With exact depth and a 0.5 m gate the truth ranks first for 55% of the
  opposite-direction images (B 67%, D 52%; D night 38%) and 86% of the
  same-direction images. A 0.3 m stereo pair would keep 26% in the opposite
  direction. These rows are optimistic: the M1 grid covers 0.87 km; the whole
  route has about five times as many wrong peaks.
- Reading: for one forward camera, depth of LiDAR quality is needed to reach
  about half of the opposite-direction queries, and that is the bound for any
  retrieval, the tuple hash included. MegaLoc reaches 2-4% there.

### C2 and C3: selecting repeatable landmarks (`scripts/study/selection.py`)

`corners_static`, B2 left out, two folds over 100 m route blocks (ranked or
trained on one half, measured on the other). Share found again within 0.8 m
/ chance, at 40 landmarks per image, opposite direction (107 images):

| selection | map LiDAR depth, query monocular | map and query monocular | map and query LiDAR depth |
|---|---:|---:|---:|
| random | 39% / 18% | 50% / 28% | 60% / 17% |
| nearest | 42% / 24% | 56% / 38% | 65% / 20% |
| 256 visual words (DINOv2), ranked by re-detection rate | 61% / 21% | 53% / 22% | 67% / 11% |
| small network (DINOv2 feature, height, range, class, score) | 61% / 19% | 66% / 29% | 78% / 17% |

- Selection by appearance raises the share by about 20 points at 40
  landmarks per image and less at 80 and 150 (network, monocular query: 61 /
  54 / 48%).
- Only the DINOv2 feature matters: without it the network falls from 61% to
  29%; removing class, height, range or detector score changes at most 2
  points.
- Words ranked on opposite-direction data and words ranked on same-direction
  data give the same result against the LiDAR-depth map (within 4 points).
  "Repeats from the other side" is not a separate property there.
- A network trained on the LiDAR label selects badly for monocular queries
  (25% against 39% for random): a landmark that is detected again is not
  always one that monocular depth places well.
- Per session with words (40 per image, monocular query): B 79%, D summer
  72%, D rain 67%, D snow 45%, D night 42%.
- Selection does not change the conclusion of the pose search; it would
  matter once the depth is good enough.

### Last kernel step and R5: timing on the idle machine (2026-11-12, 03:26-03:54)

Last kernel step: the vote stage (about 55 torch operations) became about 15
launches (both grids in one array, one sort per stage, `torch.topk` kept for
its tie order, one thread for the greedy group selection), and one host wait
per query was removed. Checked by the lead session: `gpu-vote3-test-*` has
the same status as `vote-test-*` on all 4,442 test queries, largest pose
difference 1.6e-12; 186 tests pass. Keeping the objects on the GPU between
extraction and back-end was not done (it would save one copy of 9 KB).

Timing: `scripts/boreas/run_timing_idle.sh idle`, after every agent had
stopped (load average 0.4-5, no other GPU job), one process at a time, 523
validation queries, no ICP. Sources: `data/work/bench/query_validation_idle.jsonl`
and `data/work/logs/timing-idle-*.log` (query, extraction and lookup
benchmarks), run directories `data/work/runs/idle-*` (standard runner),
table by `scripts/boreas/timing_table.py`.

- `ours_gpu_vote_live`, scan points on the host to pose: 2.69 ms median,
  3.32 ms at the 99th percentile, 3.76 ms maximum (query benchmark); 2.6 /
  3.3 / 3.7 ms in the runner. By outcome (median): found 2.74, in map
  without answer 2.70, not in map 2.34 ms.
- Stage medians (ms): extraction 0.83, tuple selection 0.14, descriptors
  0.03, lookup 0.62, candidate fits 0.10, votes and groups 0.41, pooled
  pairs 0.10, group fits and counts 0.29, transfer 0.03.
- `ours_gpu_vote_dense` 3.00 / 3.68 / 3.80 ms; `ours_gpu` (top 8, processor
  acceptance) 3.35 / 5.97 / 6.67 ms; `ours_vote` in torch 16.9 / 31.4 /
  33.5 ms; `ours_vote_dense` in torch 22.9 / 45.4 / 48.7 ms.
- Extraction (120 frames): processor 264 / 356 / 418 ms (median / 90th
  percentile / maximum), GPU 0.70 / 0.74 / 0.77 ms, GPU device time 0.45 ms;
  objects identical on 120 of 120 frames.
- Lookup kernels (53 queries, structures alternating): grid with cells of
  1 x radius 0.114-0.117 ms, k-d tree 0.733 ms, torch grid 2.83 ms.
- `ours` (sequential): back-end 17 ms median when found (1.3 s at the 99th
  percentile), 2.0 s otherwise.
- BEVPlace++: 50 candidates 42.4 ms total (front-end 20, pose check 22-23);
  first candidate 20.8 ms. The 95 ms reported earlier was measured under
  load.
- Scan Context (filtered) 28 ms, BTC 120 ms (146 ms when found), MegaLoc
  1.2 s.
- Frame loading in the runner (scan and image from disk): 81 ms median; the
  scan alone 13 ms.

### Found rate at zero wrong answers (analysis of existing runs, 2026-11-12)

For each method the score threshold was set just above the highest score of
any wrong in-map answer or any answer to a not-in-map query on the evaluated
queries (an after-the-fact threshold, favourable to the method). Found rate
that remains, test split A / B / B2 / C / D: `bevplace_top50` 100 / 98.4 /
97.5 / 96.7 / 92.3 (threshold 34); `bevplace` 97.9 / 86.2 / 83.3 / 91.1 /
72.2 (43); `visual_megaloc` 91.6 / 0.3 / 0.0 / 63.3 / 0.0 (114); `ours_vote`
100 / 100 / 98.4 / 97.3 / 94.7 and `ours_vote_dense` 100 / 100 / 99.4 / 97.6 /
96.9 with their fixed lines (no wrong answer to reject). Hold-out H / HD:
`bevplace_top50` 99.8 / 94.9 (threshold 39), `ours_vote` 96.3 / 96.5,
`ours_vote_dense` 97.6 / 97.7. The lowest margin of an accepted `ours_vote`
answer above its line on the test split is 0.0 counts (1st percentile 10.9,
median 58.7).

Margin on unseen not-in-map queries (615 test queries of set E, from the
debug records): best group count 7 at the median and 27 at most
(`ours_vote`; 28 for the dense variant) with 77 objects at the median;
count divided by the acceptance line: median 0.20, 99th percentile 0.42,
maximum 0.59 (`ours_vote`), 0.25 / 0.47 / 0.57 (dense). The line is 1.70 and
1.75 times above the highest false group.

### Scaling with map size, first run (`scripts/bench/scale_bench.py`, synthetic distractor areas)

Question: candidates per query grow with the number of map tuples; how do
time, found rate and false vote groups change? The real map (68,699 objects,
1.90 million tuples, 4.5 km of road) was extended by distractor areas: the
map objects with a position jitter (sigma 1.0 m; 0.5 m as the harder case),
30% dropped and the same number added near kept objects, rotated by a random
angle and placed 500 m beyond the map extent on a lattice. Tuples per
keyframe as for the real map. `ours_gpu_vote`, 523 validation queries,
acceptance line as frozen, cap of 400,000 candidates.

| map size | tuples | GPU memory, structures | candidates per query, median | total time: median / 99th percentile / maximum | found of 414 in map | wrong; not-in-map answered | highest false group / line: not-in-map, distractor area |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x | 1.90 M | 0.19 GiB | 28,819 | 2.4 / 3.3 / 12.1 ms | 368 | 0; 0 | 0.64, – |
| 4x | 7.45 M | 0.84 GiB | 99,037 | 3.6 / 4.7 / 12.8 ms | 368 | 0; 0 | 0.64, 0.58 |
| 16x | 29.7 M | 3.48 GiB | 378,856 | 9.9 / 13.1 / 17.8 ms | 366 | 0; 0 | 0.56, 0.51 |
| 64x | 118.9 M | 14.3 GiB | 1,502,198 | 41.4 / 60.2 / 75.9 ms | 364 | 0; 0 | 0.36, 0.58 |
| 64x, cap raised | 118.9 M | 14.3 GiB | 1,502,198 | 44.5 / 69.6 / 86.0 ms | 366 | 0; 0 | 0.56, 0.64 |

- The lead session recomputed the medians, the outcomes and the false-group
  ratios from the per-query records.
- No wrong answer and no answer in a distractor area at any size. The found
  rate falls by 2-4 of 414 queries at 64x; 2 of them come from the candidate
  cap.
- The lookup is 38.7 of 41.4 ms at 64x (0.55 ms at 1x). It is the grid with
  cells of twice the radius. The other stages are bounded by the cap.
- With a jitter of 0.5 m (near-copies of real places) and 16x, a distractor
  group reaches the acceptance line for 8 in-map queries (ratio up to 1.49).
  All 8 are still found, because the group at the true pose has the higher
  count; the margin is gone for such near-copies.
- The distractor areas have 62% (sigma 1.0) and 77% (sigma 0.5) of the real
  map's descriptor density, so candidates grow 52 times from 1x to 64x, not
  64 times. In candidates, the time is 0.86 ms + 26.8 microseconds per
  thousand candidates per query.
- Dense configuration: 2.8 ms at 1x, 18.4 ms at 16x (96 million tuples,
  9.2 GiB), 373 found at both sizes, no wrong answer.
- Library change for large maps: wider bit fields in three packed keys (more
  than 1,048,576 objects, more than 67 million tuples); the 1x result is
  unchanged (523 of 523 queries identical).

Next: the pipeline lookup with cells of 1 x radius (0.10 ms against 0.69 ms
per query at 1x in the lookup benchmark), then the same study again.

### Pipeline lookup with cells of one radius; scaling study repeated (2026-11-12, 04:25-04:45)

`grid_sorted:cell=1` of `gpu/lookup_grid.py` is now the lookup of
`ours_gpu_vote`, `ours_gpu_vote_live` and `ours_gpu_vote_dense`. A new kernel
recomputes the reference order key of every pair when the candidate cap is
exceeded, so the cap keeps the same candidates as before.

- Equality: engine against engine on 523 validation queries (same groups,
  votes, counts and decisions; 368 and 373 accepted); lead session: the
  runner on the test split (`gpu-vote4-test-*`) has the same status as
  `vote-test-*` on all 4,442 queries, largest pose difference 1.6e-12; 187
  tests pass.
- Inside the pipeline (120 queries, median): lookup 0.29 ms against 0.53 ms
  at 1x, 1.19 ms against 7.57 ms at 16x, 0.34 ms against 0.91 ms on the dense
  map. Cells of half the radius are faster only on large maps (64x: 5.0 ms
  against 7.5 ms total).
- Scaling with the new lookup (sigma 1.0; total median / 99th percentile /
  maximum): 1x 2.19 / 2.85 / 9.28 ms; 4x 2.47 / 2.92 / 9.85; 16x 3.62 / 4.52 /
  11.43; 64x 7.47 / 11.89 / 12.80 (lookup 4.85 ms; 15.3 GiB); 64x without cap
  10.01 / 25.12 / 27.94; 16x with sigma 0.5: 3.83 / 4.92 / 10.23. Outcomes
  and false-group ratios as in the first run (recomputed by the lead
  session). Model: 2.17 ms + 0.045 ms per million tuples. 128x does not fit
  in 24 GiB (about 30.5 GiB, extrapolated).
- Idle-machine timing repeated by the lead session at 04:42 (523 validation
  queries): `ours_gpu_vote` total 2.38 / 2.99 / 3.70 ms (extraction 0.81,
  back-end 1.55; lookup 0.37, votes 0.40, groups 0.28); `ours_gpu_vote_dense`
  2.37 / 2.82 / 2.90 ms; 18 and 35 million candidates per second; structures
  235 and 651 MiB. In the runner: 2.53 / 3.30 / 3.83 ms.

### Object features in the vote-first decision (`ours_vote_feat`, 2026-11-12)

Question: the vote-first decision uses no object feature; do the geometric
object features (`geom`: log extents, eigenvalues, base height; and `size`)
add anything? Validation split for all design work.

- Diagnosis (medians, true against other): feature cosine of the object
  pairs of candidates 0.990 / 0.914; of counted matches 0.981 / 0.903; size
  ratio 0.88 / 0.60 and 0.78 / 0.59. At a threshold that keeps 90% of the
  true ones: the mean cosine over a candidate's four pairs keeps 16% of the
  other candidates; the pair cosine keeps 46% of the false matches; the size
  ratio keeps 70%.
- Variants, each with the acceptance line recalibrated by the same procedure
  (margin at least 1.5; no wrong answer, no not-in-map query accepted),
  accepted of 414 in-map validation queries: no feature 368 (369 with the
  recalibrated line); count only matches with cosine >= 0.95: 373; vote gate
  at mean cosine >= 0.935: 376 (best group at the true pose 383 against
  375); gate and count rule together: 379. Vote weights in place of the gate:
  360-374. 21 settings were tried.
- Frozen as `ours_vote_feat` (gate 0.935, count cosine 0.95, line
  `2 + 0.14 N`, margin 1.64). Defaults unchanged: the lead session checked
  that `ours_vote` with the new code has the same status as `vote-val` on 523
  of 523 queries (pose difference 1.1e-13); 188 tests pass.
- Test split (recomputed by the lead session from `vote-feat-test-*`): A 100,
  B 100, B2 98.4, C 98.0, D 94.2% against 100 / 100 / 98.4 / 97.3 / 94.7 for
  `ours_vote`; 3,718 against 3,712 of 3,827 in-map queries found; no wrong
  answer, 0 of 615 not-in-map answered. Found only with features: B2 2, C 13,
  D 20; only without: B2 2, C 1, D 26.
- Reading: the validation gain (+11) did not carry over (+6 on test, D
  lower). The geometric feature of an object is not stable enough between
  sessions and viewing sides to add to the geometry of the tuples. H and HD
  were not run for this variant.
- Idle-machine time of the torch methods: `ours_vote` back-end 15.3 ms
  median (30.6 ms maximum), `ours_vote_feat` 15.9 ms (31.0 ms).

### Complete GPU pipeline on the whole test split; cleanup (2026-11-12, 05:05-05:15)

- `ours_gpu_vote_live` (objects extracted on the GPU at query time, lookup
  with cells of one radius, vote-first decision in kernels) on the test split
  of all six sets, runs `gpu-live-test-{ab,c,de}`: the same answered / not
  answered status as `ours_vote` on all 4,442 queries, 3,712 answers, largest
  pose difference 1.6e-12 before ICP and 2.3e-13 after. With three processes
  sharing the GPU: front-end 1.2 ms, back-end 1.9 ms, total 3.1 ms at the
  median, 8.7 ms at most.
- Cleanup: `map_workdir` reads an explicit `map_registry_name` from a method
  that uses another method's map; `ours_gpu` and `ours_vote` set it to
  `ours` (before: an overridden `registry_name` property). All eight
  configurations resolve to their map folders as before; a validation run of
  B and D gives the same answers (107 queries); 188 tests pass.

### Failures of `ours_vote` and of BEVPlace++ do not overlap (analysis of recorded runs)

In-map queries found (place level) by `ours_vote`, by `bevplace_top50` at its
threshold of 27 inliers, by both, by neither:

| set | queries | both | only `ours_vote` | only BEVPlace++ | neither |
|---|---:|---:|---:|---:|---:|
| A (test) | 382 | 382 | 0 | 0 | 0 |
| B (test) | 318 | 317 | 1 | 0 | 0 |
| B2 (test) | 318 | 308 | 5 | 5 | 0 |
| C (test) | 1,529 | 1,440 | 47 | 42 | 0 |
| D (test) | 1,280 | 1,131 | 81 | 68 | 0 |
| H (hold-out) | 1,352 | 1,299 | 3 | 50 | 0 |
| HD (hold-out) | 1,018 | 959 | 23 | 36 | 0 |

With `ours_vote_dense` in place of `ours_vote` on the test split: B2 311 / 5 /
2 / 0, C 1,446 / 47 / 36 / 0, D 1,159 / 81 / 40 / 0. Every in-map query of
the test split and of the hold-out is found by at least one of the two
methods. If the misses were independent, about 6 or 7 common misses would be
expected over these sets. Next: test whether the object count of the
vote-first decision can verify a BEVPlace++ pose (study
`scripts/bench/seeded_verify.py`).

### Seeded verification: the vote-first object count verifies BEVPlace++ poses (`scripts/bench/seeded_verify.py`)

The pose that BEVPlace++ returned for a query (a method output) is used as
one more group of the vote-first decision: nearest map object per query
object within 4 m (one-to-one), rigid fit, the same at 0.8 m twice, one
count at 0.8 m, acceptance with the unchanged line `20 + 0.16 N`, output
pose refitted. Offline study on the recorded runs; ground truth only for
scoring. The lead session repeated it with its own implementation and got
the same numbers.

| | validation | test split |
|---|---:|---:|
| correct BEVPlace++ poses verified | 387 of 392 | 3,699 of 3,719 |
| wrong in-map poses verified (highest count / line) | 0 of 22 (0.62) | 0 of 108 (0.55) |
| not-in-map answers verified (highest count / line) | 0 of 109 (0.40) | 0 of 615 (0.54) |
| two-stage (`ours_vote`, else the verified BEVPlace++ pose): in-map queries found | 395 of 414 | 3,826 of 3,827 |
| wrong answers; not-in-map answered | 0; 0 | 0; 0 |
| queries that need the second stage | 155 of 523 | 730 of 4,442 (115 in map, 615 not in map) |

- Test split per set, two-stage: A 100, B 100, B2 100, C 100, D 99.9%. With
  `ours_vote_dense` as the first stage (agent): 3,827 of 3,827.
- The verified pose is more accurate than the BEVPlace++ pose: 3,630 of the
  3,699 verified test poses are within (0.25 m, 2 deg) before ICP, against
  2,315 for BEVPlace++'s own poses. Largest error of a verified pose 1.04 m.
- Starting the passes at 8 m changes nothing (the missing roll and pitch of
  the seed do not matter at 4 m).
- Time model (2.4 ms for the first stage, 42 ms for BEVPlace++ only when the
  first stage has no answer): median 2.4 ms, mean 9.3 ms per query on the
  test split (3.7 ms for in-map queries, about 45 ms for not-in-map queries).

Decision before any hold-out run of the two-stage method (2026-11-12, 05:25):
the passes and the acceptance line are those of `ours_vote`; nothing was
tuned for the second stage. It will run once on H and HD as a registered
method after its validation and test runs reproduce the table above.
Disclosure: the idea came from the overlap table above, which was computed
for the test split and the hold-out in one step, so the lead session knew
before the design that no hold-out query is missed by both methods. The
hold-out number of the two-stage method is therefore not a clean test of the
idea; it tests only whether the count verifies the BEVPlace++ poses there.

### Two-stage method as a registered method (`methods/ours_two_stage.py`, `configs/boreas/twostage.toml`)

Stage 1: `ours_gpu` with the vote decision and live GPU extraction. Stage 2,
only without an answer: `bevplace` with 50 candidates and no inlier
threshold; its pose seeds `verify_seed` (passes 4 m, 0.8 m, 0.8 m, one count,
line `20 + 0.16 N`, refit); the query objects come from stage 1. The method
has its own small map folder that names the two existing sub-maps; nothing
was rebuilt. Frozen 2026-11-12; nothing was tuned for stage 2.

- Runner against the offline study: the same answer and the same answering
  stage on every one of the 523 validation and 4,442 test queries, for both
  configurations (agent). Recomputed by the lead session from the run
  directories (`twostage-val-*`, `twostage-test-*`):

| | A | B | B2 | C | D | in-map found | wrong; not-in-map answered |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ours_two_stage`, test: place | 100 | 100 | 100 | 100 | 99.9 | 3,826 of 3,827 | 0; 0 of 615 |
| (0.25 m, 2 deg) before / after ICP | 100 / 100 | 99.7 / 100 | 99.7 / 100 | 96.2 / 98.4 | 94.5 / 99.9 | | |
| `ours_two_stage_dense`, test: place | 100 | 100 | 100 | 100 | 100 | 3,827 of 3,827 | 0; 0 of 615 |
| (0.25 m, 2 deg) before / after ICP | 100 / 100 | 100 / 100 | 99.7 / 100 | 97.2 / 98.4 | 96.0 / 100 | | |
| `ours_two_stage`, validation: place | 100 | 100 | 100 | 93.1 | 95.3 | 395 of 414 | 0; 0 of 109 |
| `ours_two_stage_dense`, validation: place | 100 | 100 | 100 | 94.5 | 95.3 | 398 of 414 | 0; 0 of 109 |

- Per session on the test split (`ours_two_stage`): place 100% in every C
  and D session; (0.25 m, 2 deg) before ICP: C snow 98, rain 99, summer 92,
  night 95; D snow 99, rain 97, summer 90, night 92.
- Hold-out, one run per configuration (`twostage-holdout`,
  `twostage-dense-holdout`; no error row; see the disclosure in the section
  on the seeded verification): `ours_two_stage` H 1,350 of 1,352 (99.85%
  [99.5-100]), HD 1,016 of 1,018 (99.80% [99.5-100]); (0.25 m, 2 deg) before
  / after ICP 97.9 / 99.9 and 96.1 / 99.8; no wrong answer in 2,366; largest
  error 1.12 m; per session 100.0 / 99.6 / 100.0 and 100.0 / 99.4 / 100.0;
  stage 2 used for 50 and 36 queries; back-end median 1.9 ms, mean 3.8 and
  3.5 ms. `ours_two_stage_dense`: the same found counts, no wrong answer,
  stage 2 used for 32 and 23 queries.
- Time. Test split, three processes in parallel: answered by stage 1 2.0 ms
  median (4.2 ms at the 99th percentile); answered by stage 2 52.7 ms; not in
  map 42.7 ms; all queries median 2.0 ms, mean 9.3 ms; stage 2 for 730 of
  4,442 queries. Idle machine, one process, validation (`idle3-twostage`):
  median 2.66 ms, mean 14.9 ms, 99th percentile 49.4 ms; stage 2 for 155 of
  523 queries at 44.4 ms (BEVPlace++ 41.5 ms, verification 0.5 ms). One
  stage-1 answer took 77 ms (query 38 of the run; the next slowest 3.6 ms);
  the cause is not found. The agent saw three such queries (100-158 ms) in
  the parallel test runs.
- 190 tests pass (2 new).

### C4: landmark submap from a 6 s driving window (`scripts/study/submap.py`, multi-frame query)

Validation split, 216 queries (A 69, C 40, B 21, D 86). Window: 13 images at
0.5 s spacing; travel 41-51 m (median per set). Per frame: Mask2Former
objects with vehicles and people masked, SuperPoint corners on structure
classes, Depth Anything 3. Window poses: (i) from the pose files (upper bound
for any odometry; diagnosis), (ii) camera-only: chained essential matrices
with the scale from the monocular depth.

- Objects: every detection gives a ray; rays from different frames vote in a
  ground-plane grid (0.25 m cells) inside a range gate of +-40% around the
  monocular depth; peaks with rays from at least 3 frames and a crossing
  angle of at least 5 deg; one ray per landmark (without that rule 113-156
  peaks per window, mostly ghosts; with it 10-29).
- Corners: SuperPoint + LightGlue tracks over consecutive frames,
  triangulated with the window poses (at least 3 observations, expected
  error below 0.3 m, reprojection gate 6 px).

Landmarks per query (median), share found again within 0.8 m (chance), and
pose-search rank 1 at 0.8 m / 0.5 m; opposite direction (B, D) / same
direction (A, C):

| | landmarks | found again | rank 1 at 0.8 m | rank 1 at 0.5 m |
|---|---|---|---|---|
| objects against M2, poses from the pose files | 14 / 13 | 28% (4) / 36% (6) | 1 / 3 | 7.5 / 10 |
| objects against M2, camera-only odometry | 13 / 14 | 9% (4) / 17% (6) | 0 / 0 | 0 / 1 |
| corners against M1, poses from the pose files | 45 / 81 | 53% (7) / 78% (14) | 56 / 75 | 50 / 73 |
| corners against M1, camera-only odometry | 17 / 74 | 33% (7) / 47% (14) | 14 / 41 | 10 / 39 |
| single image, exact depth, corners (earlier run) | 73 / 104 | 59% (6) / 87% (14) | 41 / 86 | 55 / 86 |
| single image, monocular depth, corners (earlier run) | 183 / 214 | 29% (6) / 33% (12) | 2 / 22 | – |

- Per set, corners with poses from the pose files, 0.8 m: A 87%, C 55%, B
  90%, D 48% rank 1 (recomputed by the lead session from `search.csv`).
- Camera-only odometry, end error over the window (median): A 2.7 m, B
  3.6 m, C snow 4.5 m, C summer 4.9 m, C night 13.7 m, C rain 15.0 m, D snow
  5.1 m, D night 22.8 m, D rain 37.1 m, D summer 41.5 m.
- Submap objects: position error against the LiDAR position of the same
  object 0.72 m (median); only 15% have a LiDAR detection of the query scan
  within 2 m, because most were already passed.
- Reading: with good odometry a 6 s corner submap is as good as exact depth
  for one image (56% against 41% in the opposite direction), and far better
  than monocular depth (2%). The odometry is the limit; the test odometry was
  simple (no bundle adjustment, no inertial data). Objects by ray voting do
  not localise against the dense LiDAR object map. The M1 grid covers
  0.87 km, so the corner rows are optimistic.

## Day of 2026-11-12: shared engine and triples with the known vertical

State and verdicts of the whole multi-modal phase are in
[demo_status.md](demo_status.md). This section records what changed in the
tuple-hash method for Boreas.

### Shared engine (`src/ellipse_recog/core/`, method `ours_engine`)

- The vote-first pipeline of `ours_vote` as an engine that takes landmark
  sets (`core/types.py`). `tuplehash` is unchanged. With default values it
  gives the same result as `ours_vote` on all 523 validation queries (same
  status, 368 answers, largest pose difference 1.4e-13; run `engine-val`).
- Options added, all off by default: vote spaces (6 DoF with soft votes and
  regrouping, votes with gravity), 2D variant with the astrometry quad, scale
  (normalised descriptor, scale vote, scale term), covariance gate, vote
  weights, likelihood decision, tilt gate and 4-DoF fits with the known
  vertical, kind-consistent matching, ratio of the best to the second group.
- Validation, 414 in-map and 109 not-in-map queries, 0 wrong in every row:
  (x, y, heading) votes 368; 6-DoF votes 351, with soft votes and regrouping
  365; covariance gate 369-371; weighted votes 358-365; likelihood decision
  361-371. None of these changes the Boreas result.

### Triples with the known vertical (change to the tuple-hash method, option `extra.tuple = 'triple_gravity'`)

- A tuple has three objects, not four. Descriptor, 5 numbers in metres:
  horizontal length of AB, C along and (signed) across AB in the horizontal
  plane, and the two height differences. It does not change under a rotation
  about the vertical and a translation. Candidate pose: 4-DoF fit (heading
  and translation) from the three pairs. Votes in (x, y, z, heading), then
  regrouping, the pooled fit, the count and the line as before
  (`core/triples.py`).
- Assumption: the LiDAR z axis is the vertical. On Boreas the scans are used
  as recorded; their tilt against the map vertical is 1.6 deg (median) and
  4.2 deg (99th percentile), measured with ground truth for this note only.
- Tuples: each object with every 2 of its 8 nearest; hash radius 0.8 m.
  43 candidates per lookup (quads 21.5).
- Validation, found with 100% / 50% / 30% of the query objects, frozen line
  20 + 0.16 N, 0 wrong and 0 not-in-map answered in every row: quads 368 /
  193 / 37; triples with the 8 nearest 385 / 312 / 180; with the 5 nearest
  380 / 291 / 126 (their margin over false groups is 1.30, so they were not
  frozen).
- **Frozen 2026-11-12 as `ours_engine_tri`** (`configs/boreas/engine.toml`):
  8 nearest, votes with gravity, regrouping 1.5 m, line 24 + 0.13 N (margin
  1.51 over every false group of validation; 387 of 414 found).
- **Test split, one run** (runs `engine-tri-test-{ab,c,de}`; evaluated by the
  lead session with `eval.metrics`), found at place level, and (0.25 m,
  2 deg) before / after the common ICP:

  | set | `ours_engine_tri` | `ours_vote` |
  |---|---|---|
  | A (382) | 100.0%; 100.0 / 100.0 | 100.0%; 100.0 / 100.0 |
  | B (318) | 100.0%; 100.0 / 100.0 | 100.0%; 99.7 / 100.0 |
  | B2 (318) | 100.0%; 99.4 / 100.0 | 98.4%; 98.1 / 98.4 |
  | C (1,529) | 99.9%; 97.9 / 98.2 | 97.3%; 93.7 / 95.8 |
  | D (1,280) | 99.5%; 98.1 / 99.5 | 94.7%; 89.8 / 94.7 |

  In-map queries found: 3,818 of 3,827 (`ours_vote` 3,712). Wrong answers: 0.
  Not-in-map queries answered: 0 of 615.
- Not done: the hold-out sets (the user decides), a kernel version, timing on
  the idle machine (the PyTorch engine took 32-45 ms per query under load).

### Hold-out run of the frozen triples (2026-11-13, user's go)

Kernel version `ours_gpu_tri_live` (same answers as `ours_engine_tri` on validation and test), sets H and HD
once, run `tri-holdout`, evaluated by the lead session with `eval.metrics`: H 1,340 of 1,352 found (99.11%),
HD 1,008 of 1,018 (99.02%), no wrong answer; (0.25 m, 2 deg) after ICP 99.1% and 99.0%. For comparison on the
same sets: `ours_vote` 96.30% and 96.46%; the two-stage method with BEVPlace++ 99.85% and 99.80%; all with no
wrong answer.

## 2026-11-13: object front-end on EuRoC (item V7) and an appearance check in the engine

- Engine change (no change to the tuple hash, the lookup or the votes): `LandmarkSet.feat` (unit appearance vector per
  landmark, optional) and the option `extra.feat_min_cos` (default None = off). When set and both sets carry `feat`,
  a candidate is kept only if all its pairs have a cosine of at least this value, and the count keeps only matches
  above it (the nearest map landmark is taken first, then tested). `Engine.save` / `load` store `feat`. The CUDA
  kernels do not have the option. Engine tests pass (`tests/test_engine.py`, `test_gpu_triples.py`,
  `test_uncertainty.py`).
- Front-end `scripts/vio/objects_extract.py` (SAM 2.1 hiera-large of the transformers pipeline, 32 x 32 points and one
  crop layer, rectified left image, stereo depth by OpenCV SGBM, CLIP ViT-B-16 laion2b) and `scripts/vio/objects.py`
  (segments of the window linked within 0.2 m and CLIP cosine 0.8; map = objects of all map windows, merged by the same
  rule). Settings chosen on V1 only (`objects_found.py`, `found_v1_*.csv`): one frame per object (min_frames 1)
  doubles the objects at the same found-again share.
- `scripts/vio/run_engine.py`: the query set keeps `feat`; debug runs of the object front-end no longer write the
  landmark viewer's map files (a first debug run had overwritten `map_V1_01_easy.npz` and `map_V1_02_medium.npz`; both
  were written again from the landmark run `tri_t5_g32`).
- Results: `docs/demo_status.md`, item V7.

## 2026-11-16: larger map, Boreas Road Trip freeway (user's request)

Request: recall, false positive rate, latency and memory of the current Boreas setup with a much larger map.

**Data.** Boreas Road Trip (arXiv 2602.16870), freeway route, same ENU frame as the original Boreas. Map split
`freeway` (`splits.py`, `build_freeway`): map = southbound drive `boreas-2025-07-18-16-24` (57.4 km), keyframes every
2 m: 22,003 (Glen Shields `outbound`: 2,237). Queries every 10 m, all test, nothing chosen on this data:
- FA: second southbound drive `boreas-2025-08-13-11-52`, 5,679 (same direction);
- FB: northbound drive `boreas-2025-08-13-07-54` where a map keyframe is within 15 m, 588 (opposite direction; the
  two carriageways are mostly 15-50 m apart, so only 10% of the northbound drive qualifies, 588 of 5,804 frames;
  corrected 2026-11-17, the first text said about 20%; the 15-50 m frames are set FC, next section);
- FE: northbound frames more than 50 m from every map keyframe, 247 (not in map);
- FN: Glen Shields query frames (10 sequences) more than 50 m from every freeway keyframe, 5,178 (not in map).
LiDAR only: the scans and poses of the needed frames, 114 GB (`download.py --only --no-images`); the runner option
`images = false` (frames need a camera pose for the truth, not the image file).

**Calibration of the 2025 sequences (found during this work; changes the ground truth).** The release's
`calib/T_camera_lidar.txt` disagrees with the two Applanix pose files by 0.937 deg and 0.086 m (original Boreas:
at most 0.001 deg). Scan pairs about 25 m apart in the map drive, registered by ICP from the truth
(`small_gicp` GICP, 60 pairs): the camera-based truth needs a 0.92 deg correction about the vehicle's lateral axis
(p10-p90 0.90-0.95 deg); with `lidar_poses.csv` -0.005 deg; Glen Shields -0.011 deg. So the file is off in
pitch. Symptoms with the file value: opposite-direction answers tilted by 1.72 deg against the truth (median,
p90 1.86; the error appears twice between opposite drives, the predicted axis matches), the ICP worsened the tilt
of same-direction answers (0.13 to 0.51 deg), and the map objects were smeared in height. Fix:
`Sequence.T_cam_lidar` uses the extrinsic implied by the pose files when the file disagrees by more than 0.2 deg
(only the three 2025 sequences); the scan-pair test then gives -0.002 deg. The split keeps its frames (resampling
with the corrected truth picks 4% other keyframes, which were not downloaded); positions move by 8.3 cm and 9 labels
change (8 FB frames become `other`, 1 frame becomes FE; `build_freeway(keep_frames=True)`). All maps, caches and runs
were rebuilt; the first runs are kept with the suffix `-calibfile` (results below in the last paragraph).

**Methods.** Frozen `ours_engine_tri` and `ours_engine` (quads), PyTorch engine, unchanged
(`configs/boreas/freeway.toml`). One process per method. Changes to the setup only:
- GPU memory cap 26 GB instead of 5 GB. At 12 GB, 16 of the first 1,372 FA queries of the triples failed after the
  engine's out-of-memory retries (working memory of single queries above 9 GB; partial run
  `freeway-tri-12gb-partial`; the retries, 30 s per failing query, are meant for a shared GPU). Expandable allocator
  segments. The cap changes no answer of a query below it: FN gave the same status for all 5,178 queries in two runs
  except 10 out-of-memory errors of the 12 GB run (`freeway-tri-fn-loaded`, calibration file).
- Engine cache file per map split (before: one file name for all splits, so a second split would have loaded the
  Glen Shields engine).
- Common ICP on a tiled dense map (`refine.py`, `TiledRefiner`, used above 5,000 map keyframes): same scans, voxel
  merge and ICP schedule; the target of a query is the 100 m tiles within 100 m of the estimate. The whole map has
  200.5 M points at 0.25 m (Glen Shields: 19 M; 394 M with the faulty calibration file, whose tilt smears the map);
  the first try with the whole map was killed at the 26 GB RAM limit after 6,400 of 22,003 scans. Check on Glen Shields (`scripts/boreas/check_tiled_icp.py`, 1,194 estimates of
  `gs-mem-ref`): tiled against whole map, largest difference 1.8 mm and 0.007 deg. Queries ran with `--no-refine`,
  the after-ICP columns come from `--refine-only`.
- Per query, the runner stores the GPU memory: peak allocated during the engine call and allocated after it
  (`t_gpu_peak_mb`, `t_gpu_resident_mb`); working memory = peak - map.

**Results** (runs `freeway-tri`, `freeway-quad`, idle machine; `scripts/boreas/freeway_report.py`,
`data/work/demos/freeway/summary.csv`). Found = within 2 m and 5 deg before ICP. Glen Shields reference: run
`gs-mem-ref` (engine.toml, test split, 200 queries per set; A/B/C in map, E not in map).

| Set | n | triples found | quads found | wrong place / near | (0.25 m, 2 deg) before / after ICP, triples; quads |
|---|---|---|---|---|---|
| FA same direction | 5,679 | 5,380 (94.7%) | 5,209 (91.7%) | 0 / 0 | 5,356 / 5,367; 5,174 / 5,199 |
| FB opposite direction | 588 | 555 (94.4%) | 532 (90.5%) | 0 / 0 | 550 / 553; 527 / 531 |
| FE not in map (northbound) | 247 | 10 answered | 11 answered | 0 / 0 | 10 / 5; 6 / 5 (after ICP 5 of 10 and 6 of 11 stay within 2 m and 5 deg) |
| FN not in map (Glen Shields) | 5,178 | 0 answered | 0 answered | | |
| Glen Shields A / B / C | 200 each | 100 / 100 / 100% | 100 / 100 / 97% | 0 / 0 | 596 / 597; 588 / 591 |
| Glen Shields E not in map | 200 | 0 answered | 0 answered | | |

The FE answers are at the right place (at most 0.22 m and 0.36 deg off for the triples, 0.94 m and 1.04 deg for
the quads): these queries are 51-77 m from the nearest map keyframe and see the map objects across the median
strip; the label only uses the keyframe distance. No answer of either method on either map is more than 2 m or
5 deg off before ICP.

ICP: on the in-map sets it keeps every answer within 2 m and 5 deg and raises the (0.25 m, 2 deg) count (table);
median error after ICP 7.6 cm and 0.05 deg on FA (before 8.3 cm and 0.06 deg); ICP time 54-65 ms median (Glen
Shields 37-41 ms). On FE only 5 of the 10 (triples) and 6 of the 11 (quads) correct answers stay within 2 m
and 5 deg; the others move 4-38 m away: these queries are 51-77 m from the map drive, and the dense map holds points
up to 80 m from it, so the scan overlaps the map only at its edge.

Latency of the engine (back-end, scan objects to pose; the object extraction does not depend on the map), median /
95th / 99th percentile / maximum over all 11,692 queries: triples 35.8 / 43.9 / 49.0 / 78.9 ms (Glen Shields 16.9 /
19.4 / 20.9 / 24.0); quads 41.9 / 85.3 / 97.6 / 119.8 ms (Glen Shields 14.6 / 20.2 / 23.1 / 28.2). No query over the
budget, no error.

Memory (`scripts/boreas/freeway_memory.py`, each map in a fresh process, `data/work/demos/freeway/memory.csv`;
working memory from the runs):

| | Glen Shields triples | freeway triples | Glen Shields quads | freeway quads |
|---|---|---|---|---|
| map objects | 68,699 | 626,189 | 68,699 | 626,189 |
| map tuples | 4.18 M | 34.4 M | 1.90 M | 15.9 M |
| GPU memory of the map | 379 MB | 2,926 MB | 217 MB | 1,627 MB |
| GPU working memory per query, median / p95 / max | 0.11 / 0.41 / 0.91 GB | 1.54 / 4.01 / 11.04 GB | 0.28 / 0.65 / 1.00 GB | 2.43 / 4.77 / 7.13 GB |
| largest GPU memory of one query (map + working) | | 13.9 GB | | 8.7 GB |
| host memory increase after loading | 1.6 GB | 4.4 GB | 1.4 GB | 2.6 GB |
| engine cache on disk | 260 MB | 2,136 MB | 149 MB | 1,255 MB |
| landmark map folder | 123 MB | 1,042 MB | (shared) | (shared) |

Build times: landmark map 625 s (Glen Shields 19.5 s), engine tuples about 4 min (triples) and 2 min (quads), tiled
dense map 25 min (1,531 tiles, 200.5 M points, peak RAM about 2 GB). Object extraction ran beforehand, while the
scans arrived.

**Candidates and the cap.** Candidates per query, median: triples 510k on FA (Glen Shields 19k-23k), quads 155k
(11k-20k). 4,462 of 5,679 FA queries of the triples reach the frozen cap of 400,000 (quads: 415): the lookups stop
after the first query tuples (largest span first), and the later tuples give no votes. Ablation, not frozen:
`ours_engine_tri_cap4m` (cap 4,000,000, 10 times, like the keyframes), 600 queries per set evenly spaced (run
`freeway-cap4m`, `cap_ablation.csv`): FA 583 against 568 found of 600 (97.2 against 94.7%), FB 560 against 555 of
588, FE 13 against 10 answered (all at the right place), FN 0 and 0, no wrong answer; engine time median / p95 /
max 41 / 166 / 430 ms against 36 / 44 / 79 ms; largest GPU memory of one query 16.3 GB.

**Where the misses are.** FA found share of the triples per 5 km of the drive: 93, 78, 88% in the first 15 km,
95-100% after it. In the first runs (calibration file) the same section was the weakest (84, 66, 76%); there the
share of query objects with a map object within 0.5 m at the true pose was 0.36-0.43 against 0.43-0.53 elsewhere,
so scene change explains a part. Not analysed further.

**First runs with the calibration file** (superseded, runs `*-calibfile`): triples FA 5,105 (89.9%), FB 557 of 596
(93.5%), quads 5,051 (88.9%) and 526 (88.3%); FE 4 and 5 answered, all at the right place; FN 0; no wrong answer.
(0.25 m, 2 deg) before / after ICP, triples: FA 4,540 / 3,918, FB 318 / 333. The corrected truth adds 4.8 (triples)
and 2.8 points (quads) on FA.

## 2026-11-17: recall per distance to the map, northbound drive (user's request)

Request: recall per band of the distance between the query and the map drive.

**New set FC.** A wide median separates the two directions of the freeway. Of the 5,804 northbound query frames,
588 (10%) have a map keyframe within 15 m (FB) and 247 (4%) are more than 50 m from every keyframe (FE). The other
4,955 (85%) were in no set. FC = northbound frames 15-50 m from the nearest map keyframe whose heading differs from
the query heading by more than 150 deg (`build_freeway`; the label stays `other`). FA, FB, FE and FN keep their
frames and labels. 14 northbound frames stay in no set: 9 at 15-50 m fail the heading test (near both ends of the
drive and at its km 14.2), 5 are within 15 m. `splits.py --freeway --keep-frames` on the committed split gives
the new `queries.csv` byte for byte. Distance = horizontal distance from the true query position to the nearest map
keyframe (`near_map_m`). Route position = arc length of that keyframe along the map drive (km from its north
end), for FA and the northbound sets alike. Both read the truth: evaluator only.

Runs `freeway-tri-fc` and `freeway-quad-fc`: frozen methods, same method settings and map as `freeway-tri` and
`freeway-quad` (manifests compared; no engine change since), `--sets FC --no-refine`, then `--refine-only`. The FC
scans were downloaded for this (4,947 files, 19.7 GB, `download.py --only --no-images`). All
4,955 queries of both methods have status `ok` or `none`: no error, no late query. Largest GPU memory of one
query: triples 16.0 GB (other sets: 13.9 GB), quads 8.9 GB (8.7 GB); below the 26 GB cap.

**Results** (`scripts/boreas/freeway_bands.py`, `data/work/demos/freeway/bands*.csv`). Found = answered and
within 2 m and 5 deg before ICP, in % of all queries of the band. FB and FE come from the runs of 2026-11-16; the
script gives the same numbers as `summary.csv` for them.

| Distance to the map | set | n | triples found | quads found | (0.25 m, 2 deg) before / after ICP, triples; quads | found and still within 2 m, 5 deg after ICP, triples; quads |
|---|---|---|---|---|---|---|
| 0-15 m | FB | 588 | 555 (94.4%) | 532 (90.5%) | 550 / 553; 527 / 531 | 555 of 555; 532 of 532 |
| 15-20 m | FC | 466 | 332 (71.2%) | 244 (52.4%) | 326 / 332; 230 / 244 | 332 of 332; 244 of 244 |
| 20-25 m | FC | 427 | 306 (71.7%) | 231 (54.1%) | 297 / 306; 213 / 231 | 306 of 306; 231 of 231 |
| 25-30 m | FC | 61 | 58 (95.1%) | 54 (88.5%) | 58 / 58; 51 / 54 | 58 of 58; 54 of 54 |
| 30-35 m | FC | 710 | 400 (56.3%) | 316 (44.5%) | 370 / 368; 279 / 294 | 390 of 400; 306 of 316 |
| 35-40 m | FC | 1,023 | 321 (31.4%) | 210 (20.5%) | 298 / 247; 179 / 152 | 300 of 321; 191 of 210 |
| 40-45 m | FC | 1,693 | 482 (28.5%) | 335 (19.8%) | 454 / 392; 314 / 277 | 412 of 482; 283 of 335 |
| 45-50 m | FC | 575 | 64 (11.1%) | 69 (12.0%) | 58 / 44; 56 / 37 | 45 of 64; 44 of 69 |
| all FC, 15-50 m | FC | 4,955 | 1,963 (39.6%) | 1,459 (29.4%) | 1,861 / 1,747; 1,322 / 1,289 | 1,843 of 1,963; 1,353 of 1,459 |
| more than 50 m (not in map) | FE | 247 | 10 (4.0%) | 11 (4.5%) | 10 / 5; 6 / 5 | 5 of 10; 6 of 11 |

Coarse bands, triples / quads: 0-15 m 94.4 / 90.5% (588), 15-30 m 73.0 / 55.5% (954), 30-40 m 41.6 / 30.4%
(1,733), 40-50 m 24.1 / 17.8% (2,268). The 25-30 m band is small and lies at km 43-45 and 54, where the found
share is high at all distances (see below).

**Wrong answers: none.** No answer of either method in FA, FB, FC or FE is more than 2 m or 5 deg off before ICP:
0 near, 0 wrong place (`bands_wrong.csv` is empty). Largest error of an FC answer: triples 1.49 m and 1.65 deg,
quads 1.83 m and 2.47 deg (median 0.10 m). With more distance the methods answer less often; they do not answer
wrongly.

**ICP.** Up to 30 m the common ICP keeps every answer within 2 m and 5 deg and raises the (0.25 m, 2 deg) count
(15-30 m, triples: 681 to 696 of 954). From 30 m on it moves correct answers away, more with distance: triples 10
of 400 (30-35 m), 21 of 321, 70 of 482, 19 of 64 (45-50 m, 30%); quads 10 of 316, 19 of 210, 52 of 335, 25 of
69 (36%); FE (from 2026-11-16) 5 of 10 and 5 of 11. In all FC, 120 of 1,963 (triples) and 106 of 1,459 (quads)
correct answers leave the 2 m and 5 deg limit; after ICP, 32 and 27 of them are more than 15 m off (wrong place),
the others 2-15 m. So in the outer bands the common ICP makes wrong answers that the methods did not give. The
(0.25 m, 2 deg) count at 30-50 m falls from 1,180 to 1,051 (triples) and from 828 to 760 (quads). The moved
answers come in runs of consecutive frames (triples, FC and FE: 125 answers in 35 cells of 500 m of the route).
They move mostly across the road (triples, FC, median: 5.9 m across, 2.8 m along, 5.8 deg). ICP fitness (share
of scan points within 0.5 m of the dense map after ICP), median: 0.47 for the moved FC answers, 0.90 for the
kept ones (0.97-0.98 up to 25 m, 0.79-0.87 at 30-50 m). A fitness below 0.6 marks 88% of the moved answers and 3%
of the kept ones (triples, FC and FE); this is not used as a gate. The dense map holds points up to 80 m from the
map drive. At 30-50 m the query's own roadside is still inside that range, so the range limit (the reason given
for FE) is not the full cause here; the map sees the northbound side only from across the median. Not checked
further.

**Distance or place.** The two are confounded along the route. Route position, quartiles: 15-30 m frames at
km 47-52, 30-40 m at km 27-39, 40-50 m at km 10-24. Triples, found % (n) per band and 5 km of the route
(`bands_cross.csv`; quads in the same file):

| Distance | km 0-5 | 5-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30-35 | 35-40 | 40-45 | 45-50 | 50-55 | 55-57 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-15 m | 89 (295) | | | | | | | | | | 100 (68) | 100 (225) |
| 15-30 m | 100 (31) | | | | | | | | 100 (16) | 61 (473) | 84 (426) | 50 (8) |
| 30-40 m | 100 (4) | 46 (57) | | 38 (150) | 31 (117) | 13 (172) | 23 (380) | 45 (500) | 73 (324) | 100 (28) | 100 (1) | |
| 40-50 m | 8 (87) | 13 (441) | 24 (502) | 35 (348) | 39 (382) | 13 (330) | 24 (119) | | 27 (59) | | | |
| FA, same direction | 93 (496) | 78 (495) | 88 (501) | 98 (500) | 98 (500) | 96 (499) | 99 (501) | 98 (499) | 99 (500) | 97 (501) | 96 (451) | 100 (236) |

Checks on FB + FC (`bands_place.csv`, `bands_km.csv`; 1 km cells of the route):
- Same distance, other place: in the 40-45 m band the found share per km is 5 / 25 / 53% (p10 / median / p90,
  25 km with at least 10 queries; quads 1 / 15 / 43%). At a median distance of 41 m, km 25-30 gives 13% (67 of
  502) and km 15-25 gives 36-37% (179 of 498, 186 of 499).
- Same place, other distance: inside one km the bands differ by only 5-12 m in mean distance. 0-15 against
  15-30 m (5 km, mean 7.8 against 19.9 m): the farther band is lower in 3 km, higher in 1, equal in 1 (triples;
  quads lower in 4, higher in 1). 30-40 against 40-50 m (11 km, 37.8 against 42.6 m): lower in 7, higher in 4
  (pooled 32 against 27%); quads lower in 6, higher in 5 (20 against 21%). Over all such km pairs, the farther
  band is lower in 11 of 18 for both methods: no clear effect at this scale.
- Along the route (57 km with at least 20 queries): the found share per km falls with the median distance (rank
  correlation -0.75; quads -0.72) and rises with the FA found share of the same km (0.49; 0.46). FA was driven on
  the same day as the northbound drive, so it measures scene change and map content at that km. With the other
  variable removed (partial rank correlation): distance -0.71 (-0.70), FA 0.35 (0.41).
- FA's weak section (km 5-15: 78 and 88%) is also weak northbound (16 and 24%), but the northbound drive is as
  weak at km 25-35 (13 and 23%), where FA finds 96 and 99%. So the northbound drop is not FA's weak section.

Finding: both contribute, and this drive cannot separate them fully. The place matters at a fixed distance
(5-53% at 40-45 m). The distance is the best single predictor along the route and keeps its weight when the FA
measure of the place is removed. But the median width is itself a property of the place, and inside one place the
distance changes by only 5-12 m, too little to measure its own effect (11 of 18 km pairs point to a drop with
distance). Not done, possible next check: the share of query objects with a map object within 0.5 m at the true
pose, per query, against the found share (as for FA on 2026-11-16).

**Latency** (engine, `backend_s`). Triples: median 41.6-47.1 ms and p95 50.8-58.1 ms per FC band, FB 34.9 / 44.1
ms (run of 2026-11-16). The difference is the host copy of all votes for the debug files (`t_votes_out_s`):
median 10.8 ms in the FC run, 3.6-3.9 ms in the runs of 2026-11-16, at the same number of votes (400,000), so
2.8 times slower per vote (quads 2.0 times). The GPU stages take the same time on both days at the same candidate
count. The cause on the machine is not known. Without the vote copy, triples: 32.1-34.7 ms median and 37.1-40.9
ms p95 per FC band, FB 31.6 / 40.2 ms, so FC does not differ from FB. Quads without the copy: 30.8 ms (15-20 m) to
56.6 ms (45-50 m) median, p95 55.9-77.4 ms, FB 33.1 / 71.1 ms; the quads' time follows their candidate count
(median 105,000 at 15-20 m, 288,000 at 45-50 m). The triples reach the 400,000 candidate cap in 46-98% of the
FC queries per band, so their time is flat. No query over the budget.

Commands:

    env -u PYTHONPATH uv run python -m ellipse_recog.boreas.splits --freeway --keep-frames
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True env -u PYTHONPATH uv run python -m ellipse_recog.eval.run \
        --config configs/boreas/freeway.toml --methods ours_engine_tri --sets FC --no-refine --run-id freeway-tri-fc
    (same with --methods ours_engine --run-id freeway-quad-fc), then for each run id:
    env -u PYTHONPATH uv run python -m ellipse_recog.eval.run --config configs/boreas/freeway.toml \
        --run-id freeway-tri-fc --refine-only
    env -u PYTHONPATH uv run python scripts/boreas/freeway_bands.py freeway-tri freeway-quad freeway-tri-fc freeway-quad-fc

## 2026-11-17, evening: decision without a line in the engine; what the common ICP does (user's decisions)

Scale work started after the user's go on [scale_plan.md](scale_plan.md): three agents (kernels, map, features),
results in `docs/scale_kernels.md`, `docs/scale_map.md`, `docs/scale_features.md`. This section holds the two
items of the lead session.

### Decision without a line (`decision = "nfa"`)

- **Rule** ([decision.py](../src/ellipse_recog/core/decision.py), `decide_nfa`): the best group is answered if
  its count is at least 3 times the best count more than 5 m away, and `H * P(Binomial(N, p) >= count) < 0.01`.
  `N` = query objects. `p` = chance that a query object lands within the count radius (0.8 m) of a map object at
  a wrong pose; it comes from a table measured on the map (per 40 m cell: map objects moved by random rigid
  motions, `chance_table`), so a query costs one table read. No value is fitted to a data set.
- **Change against the study of 2026-11-13:** `H` is the number of candidates, but at least the number of map
  views (`nfa_tests = "views"`, the default). Reason: the one wrong answer of the quads on the freeway (an FN
  frame with 4 of 28 objects matched) came from a query with a single candidate pose, so `H = 1` and the bound
  was weak. A map with V views has at least V places for a chance group. The floor changes that one decision
  and no other decision of any stored run (Glen Shields validation and test, freeway, triples and quads). It was
  found on freeway data; it has no free value, and Glen Shields validation is identical with and without it.
- **Engine option:** `decision = "nfa"` in the `engine` table of a method
  ([noline.toml](../configs/boreas/noline.toml): `ours_engine_tri_noline`, `ours_engine_noline`). The frozen
  methods keep the line. Live run `noline-val` (Glen Shields validation): 523 of 523 decisions equal the offline
  rule for both methods.
- **Result, offline on the stored groups** ([decision_check.py](../scripts/study/decision_check.py), table
  `data/work/demos/vote_study/decision_check_table.csv`; right answers, "right" = top group within 2 m and 5 deg):

| Data | Set | Queries | Triples: line | Triples: no line | Quads: line | Quads: no line |
|---|---|---:|---:|---:|---:|---:|
| Glen Shields validation | A, B, B2, C, D | 414 | 387 | 384 | 368 | 370 |
| Glen Shields validation | E (not in map) | 109 | 0 answered | 0 answered | 0 answered | 0 answered |
| Glen Shields test | A, B, B2, C, D | 3,827 | 3,818 | 3,816 | - | - |
| Glen Shields test | E (not in map) | 615 | 0 answered | 0 answered | - | - |
| Freeway | FA | 5,679 | 5,380 | 5,373 | 5,209 | 5,234 |
| Freeway | FB | 588 | 555 | 554 | 532 | 537 |
| Freeway | FC | 4,955 | 1,963 | 2,052 | 1,459 | 1,671 |
| Freeway | FE | 247 | 10 | 23 | 11 | 20 |
| Freeway | FN (not in map by label) | 5,178 | 0 answered | 28 answered | 0 answered | 10 answered |

  Wrong answers: 0 in every cell. The FN answers are Glen Shields frames of 2020-2021 that are 50-102 m from the
  freeway drive of 2025; every one is at the true place (label rule: more than 50 m = not in map). Each part of
  the rule alone is not safe: ratio alone 8 wrong (freeway triples), bound alone 76 wrong.
- **Limit (unchanged):** the 5 m of the ratio rule assume road scenes; the rule failed on EuRoC and DigiForests
  in the night report of 2026-11-13.
- The kernel methods get the same rule from the agent "kernels" (same function); their debug files will store
  the groups so that this check also runs on them.

### What the common ICP does to right answers, and a fitness gate (reference)

Offline from the stored columns of each run ([icp_gate.py](../scripts/boreas/icp_gate.py), tables
`data/work/demos/freeway/icp_gate.csv`, `icp_gate_sweep.csv`). The ICP fitness is the share of scan points within
0.5 m of the dense map after the ICP. Gate: use the ICP pose only if the fitness is at least 0.5, else keep the
pose of the method (`FITNESS_GATE` in [metrics.py](../src/ellipse_recog/eval/metrics.py)). The gate was chosen on
Glen Shields validation only: there the answers that the ICP moves away have a fitness of 0.37-0.47 and the ones
it keeps 0.61 or more. The columns "after ICP" of every run are unchanged; the gate is a third column in
reports (`*_gate`).

Right answers at (2 m, 5 deg), frozen triples (quads in brackets):

| Data | Before ICP | After ICP | Moved out by the ICP | Of these beyond 15 m | After ICP with the gate |
|---|---:|---:|---:|---:|---:|
| Glen Shields validation | 387 (368) | 378 (364) | 9 (4), all in set C | 0 | 387 (368) |
| Glen Shields test | 3,818 | 3,813 | 5, all in set C | 0 | 3,818 |
| Freeway FA | 5,380 (5,209) | 5,380 (5,209) | 0 | 0 | 5,380 (5,209) |
| Freeway FB | 555 (532) | 555 (532) | 0 | 0 | 555 (532) |
| Freeway FC | 1,963 (1,459) | 1,843 (1,353) | 120 (106) | 32 (27) | 1,920 (1,426) |
| Freeway FE | 10 (11) | 5 (6) | 5 (5) | 5 (2) | 10 (11) |

- The ICP never moves a wrong answer to the right place (there is none), and it moves right answers away only
  where the scan and the dense map overlap little: set C (other seasons) and the far carriageway (FC, FE). There
  it costs 6.1% of the right answers of the triples (120 of 1,963; quads 7.3%), and 1.6% end more than 15 m off.
- Where the overlap is good the ICP improves the precise level (0.25 m, 2 deg): Glen Shields test 3,769 to 3,793,
  freeway FA 5,356 to 5,367.
- With the gate of 0.5: no loss on Glen Shields (validation and test). On the freeway 43 of the 125 moved answers
  of the triples stay moved (FC), 5 beyond 15 m. Freeway sweep, for information only (nothing is chosen on the
  freeway): gate 0.6 keeps 7,893 of 7,908, gate 0.7 keeps 7,904, gate 0.8 keeps all; Glen Shields validation
  does not separate gates between 0.48 and 0.60, and a gate of 0.8 starts to lose precise answers there.

## 2026-11-17, night: checks of the agents' runs; one wrong answer with a lifted candidate cap; a local term for the bound

### Agents' numbers checked from the result files

Counts below are recomputed by the lead from `results.parquet` of each run (found = status ok and within 2 m and
5 deg before ICP; near = 2-15 m; wrong = beyond 15 m), not copied from the agents' documents.

- **Kernels, freeway, all 16,647 queries.** `scale-k-fw-tri-k` (reference triples on kernels: in-place lookup, no
  stored descriptor, compact candidates) against `freeway-tri` + `freeway-tri-fc` (PyTorch engine): same status
  for 16,647 of 16,647, 7,908 answered by both, largest pose difference 4.4e-11. `scale-k-fw-quad-s1sub` against
  `freeway-quad` + `freeway-quad-fc`: 16,647 of 16,647, 7,211 answered, 3.6e-11. GPU peak of the triples run 517
  MB with a map of 436 MB (7.6 MB per km); the PyTorch run peaked at 16.0 GB with a map of 2.9 GB.
- **Kernels, decision without a line in the kernels** (`scale-k-fw-tri-k-noline`, `scale-k-fw-quad-k-noline`):
  answered FA 5,373, FB 554, FC 2,052, FE 23, FN 28 (triples) and 5,234, 537, 1,671, 20, 10 (quads), the counts
  of the offline table of the evening. No answer beyond 15 m. Near answers: triples 2 (2.08 and 2.10 m), quads 13
  (0.65 to 3.2 m; two of them fail the 5 deg only).
- **Map, stop list `cap_random` 20%** (`scale-m-fw-*`, `scale-m-test-*`, PyTorch engine, frozen line): freeway FA
  5,423, FB 560, FC 2,045 found (frozen 5,380, 555, 1,963), FC after ICP 1,923, FE 10 answered, FN 0, no near or
  wrong answer; Glen Shields test 3,821 found (frozen 3,818), 3,816 after ICP, none on E. `min_obs` 3 with the
  stop list: freeway 5,361, 553, 1,821; test 3,807. (The agent's test table repeated the before-ICP numbers in
  its after-ICP column; corrected in commit d9362a1.)
- **Features** (evening): the chosen key finds 389 of 414 on validation (frozen 387), 3,814 on the test (3,818),
  862 against 873 on the freeway stretch queries, no wrong answer; the agent's verdict is not to build the key.

### The wrong answer of the lifted cap

`scale-k-fw-tri-k-cap4m` (kernels agent; reference triples with `max_candidates` 4 million instead of 400,000;
frozen line; a variant, not a frozen setting): FA 5,509 (97.0%), FB 560 (95.2%), FC 2,172 (43.8%), FE 13, FN 0, and
**one answer at a wrong place**: FC query `4f2b5e4efc7b677e`, 3,158 m and 167 deg from the truth. It is the first
wrong-place answer before ICP on the freeway in any run. Both rules accept it: count 49 of 178 objects against
the line 47.1; no line: far count 15 (ratio 3.3), bound 10^-3.2.

What happened ([wrong_cap4m.py](../scripts/study/wrong_cap4m.py), figure
`data/work/demos/vote_study/wrong_cap4m.png` from [wrong_cap4m_fig.py](../scripts/study/wrong_cap4m_fig.py)):

- The top group has 13 votes of 2.0 million candidates (the other groups 9 to 18), so the votes do not single it
  out; its count does.
- At the answer the map has a dense band of low objects on both sides of the road: 1,519 map objects within 80 m
  (972 at the true place), chance table p = 0.1065 (the 99th percentile of the table is 0.109), so 19 chance matches expected.
- The query shifted along the band from -8 to +36 m matches 39 to 52 of its 178 objects at every 2 m step. The
  count of 49 is the level of the band, not a peak. At the true place the count is 46 with a sharp peak: at most
  25 at any shift of 3 m or more (median 6 to 12 on rings of 3 to 40 m; at the answer the largest count on these
  rings is 42 to 53).
- The ratio rule does not see it: it compares with the other vote groups (best 15), and the shifted poses get no
  votes. The bound does not see it: the chance table is measured with random rotations, and a pose aligned with
  the band matches about 2.5 times more often than a random one (46 of 178 against 0.1065).
- At the frozen cap the group of this pose is not found (best count 17), so no rule is asked.

### Local term of the bound (variant, off by default)

`core/decision.py`: `NFA_SHIFTS` (32 poses: the top group's pooled pose moved by 6, 10, 14 and 18 m in 8
directions each, same heading), `log10_local`, `decide_nfa(..., shift_counts=)`; engine option `nfa_local`
(`core/engine.py`), commit 9539876. The query is counted at the 32 shifted poses with the rule of the group
count. Each shifted pose is one more test with its own measured chance rate c_s / n:

    H P(Binomial(n, p) >= k) + sum over s of P(Binomial(n, c_s / n) >= k) < 0.01

No new threshold: the same 0.01; the rings lie beyond the 5 m of the ratio rule and inside the 20 m of the chance
table. A correct answer has shifted counts at the chance level, so its term is far below the bound; on a band
c_s is near k and one shifted pose alone gives a term near 0.5.

Offline on the stored groups ([shift_contrast.py](../scripts/study/shift_contrast.py); approximation: the shifted
counts are taken at the final pose, the engine takes them at the pooled pose). Right answers / near / wrong of
the decision without a line, without and with the term:

| Run | Without the term | With the term | Right answers lost |
|---|---|---|---|
| Glen Shields validation, triples | 384 / 0 / 0 | 384 / 0 / 0 | 0 |
| Glen Shields validation, quads | 370 / 0 / 0 | 370 / 0 / 0 | 0 |
| Freeway, triples, frozen cap | 8,028 / 2 / 0 | 8,024 / 2 / 0 | 4 (FA 2, FC 2) |
| Freeway, triples, cap 4 million | 8,249 / 2 / 1 | 8,249 / 2 / 0 | 0 |
| Freeway, triples, no cap | 8,236 / 2 / 1 | 8,236 / 2 / 0 | 0 |
| Freeway, quads | 7,459 / 13 / 0 | 7,452 / 12 / 0 | 7 |

- The wrong answer is refused with a bound of 10^-0.06 (limit 10^-2). Margin of the right answers: the local term
  is below 10^-6.7 for all 384 right answers on Glen Shields validation; on the freeway (cap 4 million) its 99.9th
  percentile is 10^-5.7.
- Two other forms were tried on the same data. p = the larger of the table value and the mean share at the shifted
  poses: refuses the wrong answer by a small margin only (10^-1.7). p = the largest share at a shifted pose: safe,
  but it loses 62 right answers of 8,028 (triples, frozen cap) and 103 of 7,459 (quads).
- Live run of the engine with the term (`noline-local-val`, methods `ours_engine_tri_noline_local` and
  `ours_engine_noline_local` of [noline.toml](../configs/boreas/noline.toml), Glen Shields validation, 523 queries):
  the same decision as `noline-val` for 523 of 523 queries of both methods (384 and 370 found, no wrong answer,
  none of the 109 not-in-map queries answered), poses equal to 1e-13.
- **Independent check on Glen Shields validation (submap agent, checked from the result files).** The submap
  study has rows with wrong answers under the decision without a line (queries that are submaps, maps of
  windows). 13 rows of 523 queries were run again with the term (`scale-s-x-local-q`, `scale-s-x-local-m`;
  [scale_submap.md](scale_submap.md), section "Local term of the bound"). Without the term 3 rows answer one
  not-in-map query each, 19 to 20 km from the truth (count 27 of 270, 18 of 189, 10 of 31; bound 10^-2.2,
  10^-11.1, 10^-5.4). With the term all 3 are refused (largest shifted count 25, 11 and 9; bound 10^0.2, 10^-1.2,
  10^-0.1), no row answers a not-in-map query, and the found counts are the same in all 13 rows (one scan 384,
  chosen submap 410). The 7 near answers stay (right place; heading error 5.0 to 6.0 deg or position 2.07 to
  2.6 m).
- **Status: variant, off by default; recommended to the user as part of the decision without a line.** The term
  was designed after one failure on the freeway. On Glen Shields validation it then stopped 3 of 3 wrong-place
  answers that it was not designed on and cost no right answer (single scans: 384 and 370 unchanged; 13 submap
  rows unchanged). Open: the full freeway runs with the term in the kernels (kernels agent).

### Count at the refined pose (tried, not pursued)

The engine counts the matches of a group at its pooled pose and then refits the pose on them. For some right
freeway answers the same query matches far more objects at the refitted pose (28 to 80, 50 to 92, 23 to 58).
[recount.py](../scripts/study/recount.py) counts at the final pose and after one and two further fits (6 DoF),
and applies the decisions to these counts. Glen Shields validation, decision without a line: triples 384 right
with the stored count, 385 at the final pose, 383 and 382 after one and two more fits; quads 370, 374, 373, 373,
with 1, 2 and 2 answers on the 109 not-in-map queries (none with the stored count; the local term stops one of
them). The median count of the top group does not change (85). No gain on validation and new answers on
not-in-map queries: not pursued.

Freeway, for information (`recount_scale-k-fw-tri-k-noline.csv`, one further fit): the count at the refitted pose
finds a few more queries with the decision without a line (FC 2,052 to 2,065 at the final pose and 2,083 after one
more fit) and gives 5 and 8 wrong-place answers (FA 1, FC 3 to 6, FN 1), 8 and 13 with the cap of 4 million. The
local term stops 3 to 9 of them, not all: a fit that maximises the count also raises it at a wrong pose. The
stored-count rows of the script reproduce the runs (5,380, 555, 1,963; 5,509, 560, 2,172 and the one wrong answer).

### No cap on the candidates (kernels agent's run, checked)

`scale-k-fw-tri-k-nocap` (all candidates kept; frozen line): FA 5,505, FB 558, FC 2,170, FE 13, FN 0, and the same
one wrong answer (`4f2b5e4efc7b677e`); no further wrong answer from the 0.6% of the queries with more than 4
million candidates. GPU peak 1,103 MB with the 436 MB map; engine time 14.5 ms median, 31.9 ms p95, 137 ms largest
(under load). With the decision without a line offline: 8,236 right, 2 near, the same wrong answer; the local term
refuses it and loses no right answer. Lifting the cap from 4 million to none finds nothing more (FA 5,509 to
5,505), so the cap of 4 million is the bounded-memory variant to carry on.

### Local term and stop list in the kernels (kernels agent's runs, checked from the result files)

Live runs on kernels, `--no-refine`; found = within 2 m and 5 deg before ICP; times under load.

| Run | FA | FB | FC | FE answered | FN answered | Near | Wrong place |
|---|---|---|---|---|---|---|---|
| frozen cap, line (`scale-k-fw-tri-k`) | 5,380 (94.7%) | 555 (94.4%) | 1,963 (39.6%) | 10 | 0 | 0 | 0 |
| frozen cap, no line (`-noline`) | 5,372 | 553 | 2,052 (41.4%) | 23 | 28 | 2 | 0 |
| frozen cap, no line, local term (`-noline-local`) | 5,372 | 552 | 2,052 | 23 | 28 | 2 | 0 |
| cap 4 million, line (`-cap4m`) | 5,509 (97.0%) | 560 (95.2%) | 2,172 (43.8%) | 13 | 0 | 0 | **1** |
| cap 4 million, no line, local term (`-cap4m-noline-local`) | 5,463 (96.2%) | 555 (94.4%) | 2,176 (43.9%) | 27 | 27 | 2 | 0 |

- The live term costs one right answer (FB) at either cap and removes the wrong answer; the offline estimate was
  4 lost at the frozen cap and 0 at 4 million (it counted at the final pose, the kernels count at the pooled pose).
  All FE and FN answers are at the right place.
- Cap 4 million with the term: GPU peak 786 MB with the 436 MB map (working memory 350 MB), engine time 15.5 ms
  median, 34 ms p95, 113 ms largest (under load).
- Stop list in the kernel method (`map_select`, commit 172c135): `scale-k-gs-validation-tri_k_stop-nr` gives the
  found queries of the map agent's PyTorch run `scale-m-stop-rand-val` (`tri_stop_rand20`): 386, none lost, none
  gained.
- **Combined variant** `ours_gpu_tri_comb` (reference triples on kernels + stop list 20% + cap 4 million + decision
  without a line + local term): Glen Shields validation 391 of 414 found (A 68, B 21, B2 21, C 207, D 74; frozen
  line 387, no line 384), Glen Shields test 3,817 of 3,827 (A 382, B 318, B2 318, C 1,522, D 1,277; frozen 3,818),
  no near or wrong answer, none of the 109 and 615 not-in-map queries answered.
- **Combined variant on the freeway** (`scale-k-fw-tri-comb`, all 16,647 queries): FA 5,497 (96.8%), FB 557 (94.7%),
  FC 2,252 (45.4%), FE 26 and FN 23 answered (all at the right place), 2 near answers, **no answer at a wrong
  place**. Frozen method: 94.7%, 94.4%, 39.6%. Map 357 MB on the GPU (6.2 MB per km; frozen PyTorch 2,926 MB, 51
  MB per km), working memory at most 198 MB (frozen up to 13.0 GB), engine 11.8 ms median, 17.7 ms p95 on FA
  under load (frozen 36 ms).
- Quads with the local term on the freeway (`scale-k-fw-quad-k-noline-local`): one right answer lost (FA), no
  wrong place.

### Submaps (submap agent's runs, checked from the result files)

Details: [scale_submap.md](scale_submap.md). Query submap chosen on Glen Shields validation: the scans of the 40 m
before the query, at least 4 m apart (about 10 scans), each de-skewed with the motion source, objects extracted
per scan and kept if 2 scans of the submap see them. Counts recomputed by the lead (found = within 2 m and 5 deg
before ICP; decision without a line).

PyTorch engine, frozen scan map and window maps (`scale-s-val-2x2`, `scale-s-test-2x2`, `scale-s-fw-scanmap`,
`scale-s-fw-winmap`; freeway = subsample of every 10th query: FA 568, FB 59, FC 496):

| Query to map | Glen Shields validation (414) | Glen Shields test (3,827) | FA | FB | FC |
|---|---|---|---|---|---|
| scan to scan map | 384 | 3,816 | 539 | 55 | 211 (42.5%) |
| submap to scan map | 410 | 3,825 | 556 | 56 | 296 (59.7%) |
| scan to window map, 10 m windows | 388 | 3,804 | 542 | 55 | 187 |
| submap to window map, 10 m windows | 408 | 3,826 | 561 | 56 | 289 |
| scan to window map, 20 m windows | 379 | 3,782 | 522 | 55 | 180 |
| submap to window map, 20 m windows | 403 | 3,822 | 553 | 56 | 287 |

No answer at a wrong place in any cell; near answers at the right place (2-4.4 m or 5-6.4 deg): validation 0, test
0 to 3 per cell, freeway 0 to 1 per cell. Not-in-map sets: E 0 answered; FN 0 to 3 of 259 answered, all at the
right place.

On the kernel methods (`scale-s-k-val`, `scale-s-k-test`, `scale-s-k-fw`; the agent's identity check: same status
as the PyTorch cells for 523 of 523 validation queries in six cells). Combined variant `ours_gpu_tri_comb`, scan
map:

| Query | Glen Shields validation | after ICP | Glen Shields test | after ICP | FA (568) | FB (59) | FC (496) | in map after ICP |
|---|---|---|---|---|---|---|---|---|
| one scan | 391 | 383 | 3,817 | 3,812 | 555 (97.7%) | 56 | 226 (45.6%) | 823 of 837 |
| submap, oracle odometry | 410 | 402 | 3,825 | 3,822 | 565 (99.5%) | 57 | 337 (67.9%) | 934 of 959 |
| submap, ICP odometry | 408 | 400 | not run | | not run | not run | 323 (65.1%) | 299 of 323 |

No answer at a wrong place; 2 near answers on the test (submap); none of the 109 and 615 not-in-map queries
answered; FN 3 of 259 answered, all at the right place. The stop list and the lifted cap add to the gain of the
submap on the far carriageway: PyTorch frozen map 59.7%, combined variant 67.9%.

### After the common ICP: combined variant (lead)

`scripts/study/kernel_refine.py` on the runs of `ours_gpu_tri_comb` (no donor: the poses differ from the stored
runs, so the common ICP ran for every answer). Found within 2 m and 5 deg before / after ICP / after ICP with the
fitness gate of 0.5:

| Set | Before | After ICP | Near / wrong place after ICP | With the gate |
|---|---|---|---|---|
| Glen Shields validation (414) | 391 | 383 | 8 / 0 (set C) | 391 |
| Glen Shields test (3,827) | 3,817 | 3,812 | 5 / 0 (set C) | 3,817 |
| Freeway FA | 5,497 | 5,497 | 0 / 0 | 5,497 |
| Freeway FB | 557 | 558 | 0 / 0 | 558 |
| Freeway FC | 2,252 | 2,098 | 116 / 39 | 2,200 (4 beyond 15 m) |
| Freeway FE (26 answered) | 26 | 10 | 4 / 12 | 26 |
| Freeway FN (23 answered) | 23 | 1 | 8 / 14 | 23 |

The ICP behaves as for the frozen method: it costs nothing where the overlap is good and moves right answers away
beyond 30 m from the map drive. Precise level (0.25 m, 2 deg): Glen Shields test 3,763 before and 3,792 after
ICP; freeway FA 5,483 and 5,483, FC 2,066 and 1,982. The same for `scale-k-fw-tri-k-cap4m-noline-local`: FA 5,463
/ 5,464, FB 555 / 556, FC 2,176 / 2,019 (36 beyond 15 m; with the gate 2,124, 4 beyond 15 m).

### Timing on the idle machine and process memory (lead)

Tables in [scale_kernels.md](scale_kernels.md), last section. Back-end alone, load average 1.2-2.0. Freeway:
frozen kernel layout 2.2 ms median with a 1,746 MB map; reference triples without a stored descriptor 9.2 ms with
436 MB; combined variant 7.2 ms median, 13.2 ms p95, 21.1 ms largest with 357 MB and at most 158 MB of working
memory. Glen Shields: 1.0 ms (frozen kernel triples) and 1.8 ms (combined). The GPU process holds a fixed 1,122
MB (context and libraries) plus the allocator's reserve, which is within 35-100 MB of the reported counters; the
kernels allocate nothing outside it.

## 2026-11-18: memory work for the quads (agent "quads")

Details, tables and commands: [scale_quads.md](scale_quads.md). Run ids `scale-q-*`, outputs
`data/work/demos/scale/quads/`.

- **Map arrays (item 1).** The quad map on the GPU was 1,154.7 MB on the freeway (75.9 B per quad): the float32
  descriptor (24 B), two copies of the quad indices (the back-end's own and the lookup's, 16 B each), the sub-cell
  table of the 1 x radius cells (12.75 B), a row array (4 B), objects and cell tables (3 B). The second copy and the
  row array are removed for every quad method (the row order is recomputed from the four sorted indices); the frozen
  `ours_gpu_quad_k` now needs 850.6 MB with the same answers.
- **No stored descriptor for quads (item 2).** The lookup recomputes the 6 numbers from the four map objects.
  `np.einsum` sums three products as (p0 + p2) + p1 on this machine; with that order the kernel gives the stored
  float64 descriptor bit by bit for all 17.8 million map quads (freeway and Glen Shields). A float32 pre-test with
  error margins rejects far quads; the exact test runs on the kept ones, 32 at a time per warp. Same pairs everywhere.
- **Cells (item 3).** Freeway, idle machine: 2 x radius 291.6 MB (5.08 MB per km), 1 x radius 485.6 MB (8.46); engine
  5.5 and 4.2 ms median (compact). Chosen: 2 x radius (memory first, as the user's decision for the triples).
- **Identity (item 4).** `ours_gpu_quad_k2` (no descriptor, cells 2 x radius, compact) gives the stored answers on all
  16,647 freeway queries (also against the PyTorch runs), all 4,442 Glen Shields test and 523 validation queries
  (poses within 3.6e-11 m); `_c1` (cells 1 x radius) the same on the freeway.
- **Compact pipeline for quads (item 5).** 8-byte candidates and an int32 twin mask (24 orderings do not fit in the
  key), bins recomputed with the fit code of `fit_pairs`, members from the keys, the dense (groups x map objects)
  array of `pool_runs` replaced by a hash table. Working memory at most 31.2 MB at the frozen cap (frozen pipeline
  138.7 MB); about 70 bytes per candidate without a cap.
- **Stop list (item 6).** Rule fixed before the runs (the map agent's rule, frozen line, at least 366 of 414 and no
  wrong answer, fewest candidates): `cap_random` 10% (5%: 369, 10%: 366, 20%: 363, 30%: 357 found).
- **Cap (item 7).** No quad query reaches 4 million pairs (largest 1.15 million without, 456,287 with the stop list);
  1,247 freeway queries exceed the frozen cap of 400,000 without the stop list, 10 with it.
- **Combined quad variant (item 8)** `ours_gpu_quad_comb`: freeway FA 5,301 (93.3%), FB 542 (92.2%), FC 1,695
  (34.2%), FE 19, FN 14 found, 14 near, no wrong place; Glen Shields validation 375 of 414, test 3,726 of 3,827 (1
  near), nothing answered on E. Map 267.3 MB = 4.66 MB per km; engine 4.0 ms median, 7.6 ms largest (idle, 1,000
  freeway queries); working memory at most 32.6 MB.
- **8-byte quads (item 9).** 25-bit anchor and three 13-bit offsets in the order of the first map keyframe that saw an
  object, side table for the rest: combined variant 160.2 MB = 2.79 MB per km, 4.4 ms, the same answers.
- The quad pipeline's planar assumptions (vote bins in x, y, yaw; group neighbours; count grid in x, y; chance table
  and local term with rotations about the vertical and horizontal shifts) are listed in scale_quads.md, not changed.

## 2026-11-19: cloth simulation filter as the ground step, an ablation (agent "csf")

Details, tables and commands: [extractor_csf.md](extractor_csf.md). Run ids `csf-*`, outputs `data/work/demos/csf/`.
The user's instruction: ablate the filter, do not apply it. The default extractor and every stored cache, map and run
are unchanged.

- **Option.** `landmarks/objects.py`: `ground = "csf"` (off by default) takes the height above ground from the cloth of
  the cloth simulation filter (package `cloth-simulation-filter` 1.1.7, extra `lidar`) in place of the 3 x 3 cell
  minimum; the steps after the ground step do not change. The parameters enter the cache key only when the option is
  set (default key `objects-ec9a8b6d43` tested). Processor code only; the GPU extractor has no such option.
- **Not deterministic with threads.** The library's parallel cloth step changes the cloth with the thread count (up to
  0.35 m on one scan between 1 and 4 threads). All object sets were extracted with one thread per process.
- **Driver check.** The stored ground step through the new driver gives the stored map (68,699 objects, same
  positions), the stored repeatability (61.5%) and the stored runs query by query (`csf-val-default`: triples 391,
  quads 375 of 414, 523 of 523 statuses and poses equal); DigiForests M1 176, D2 282 / 236 (frozen line), as stored.
- **Object level, Glen Shields validation** (414 in-map queries): stored ground step 187 objects per scan, 61.5% found
  again within 0.8 m at the true pose, 107 matched (medians). Cloth variants (resolution 0.5 / 1 / 2 m, rigidness 1-3,
  slope smoothing, split at 0.5 m): 168-181 objects, 60.7-64.0% found again, 93-106 matched. Higher share, fewer
  matched objects: the cloth removes far high objects whose 3 x 3 window has no ground and low objects (it lies
  0.04-0.13 m above the cell minimum). The route is flat (road grade at most 4%).
- **Glen Shields validation, end to end** (no ICP; triples / quads of 414; stored 391 / 375): cloth with the
  realtime_trees values 382 / 369; library defaults 375 / 371 (2 near quad answers); resolution 0.5 m (outside the
  pre-set rule) 391 / 376 with as many queries gained as lost. No wrong place, no not-in-map query answered. The loss
  is largest on the snow sequence (triples 72 to 65 and 61). No gain, so the test split was not run.
- **DigiForests (sloped forest floor):** cloth 177 / 190 on M1 (stored 176), D2 across sessions 235 / 591 (282), inside
  sessions 204 / 521 (236), fewer wrong answers (6 against 10, 2 against 4).
- **Time per scan** (processor, under load): cell minimum 10 ms, cloth 189 ms (1 m, one thread), 103 ms (four threads),
  1,414 ms (0.5 m, one thread); forest scans (40 m): 7.3 against 47.6 ms.

## 2026-11-19: landmarks without a vertical: plane-removal clusters and three-plane corners (agent "planes")

Investigation, nothing becomes a default; details, parameters and caveats in
[extractor_planes.md](extractor_planes.md). New files only: `landmarks/planes.py`, `landmarks/plane_clusters.py`,
`landmarks/plane_corners.py` (kinds of `make_extractor`), `spires.py` and `spires_submap.py` (Oxford Spires reader,
1 s submaps with GICP odometry), `scripts/study/extractor_planes*.py`, `scripts/study/spires_download.py`. Engine,
kernels and today's extractor unchanged; `tuplehash` unchanged.

- **Data.** Oxford Spires (CC BY-NC-SA 4.0), Christ Church 02 (map) and 03 (queries; indoor, staircase): raw
  LiDAR, IMU, trajectories, calibration, 7.62 GB in `data/datasets/oxford_spires/`. Ground truth checked by GICP
  against the map scans: 0.8 cm and 0.13 deg median, once the reference time is the sweep middle (with the sweep
  start: 10 cm, the uncompensated translation of the sweep).
- **Plane clusters** (large planes removed without a vertical, rest clustered): town (Glen Shields validation, 414
  queries) 302 per scan, 60.0% within 0.8 m (today's objects 187, 60.0%), chance at a random 3D pose 1.3% (0.7%);
  indoors one scan 19 per scan, 66.3% (32, 83.8%), chance 3.0% (3.3%); indoor 1 s submaps 42, 78.5% (34, 81.2%),
  chance 3.3% (1.7%). Ratio to the 3D chance below today's everywhere (47 / 83, 22 / 25, 24 / 49); against a
  turn about the vertical better indoors, worse in the town.
- **Three-plane corners**: 0 per scan (median) in every setting; matched corners 3-9 cm from the map corner
  (median), but no quads. Building bases are hidden in the town; the old interior has arches and doorways at its
  corners.
- **Today's objects on the hand-held data** with the IMU gravity (1.9 deg median tilt error) repeat as well as
  with the true vertical (83.8% against 84.4%).
- The optional end-to-end quad run was not made (condition not met). Times of the processor prototypes: town
  1.08 s and 0.89 s per scan, hand-held 0.23 s and 0.22 s (today's processor extractor 0.45 s and 0.07 s).

## 2026-11-19: upright-free voting for the quads (agent "vote3d")

Details, tables and commands: [scale_vote3d.md](scale_vote3d.md). Run ids `scale-v-*`, outputs
`data/work/demos/scale/vote3d/`. Every new behaviour is behind the method table `vote3d` (absent = unchanged).

- **Today's members' rotations.** A member's 4-point fit gives only its bin (x, y, yaw = atan2(R10, R00)); its
  rotation is then dropped. The group pools the members' object pairs (mutual best support), fits them and refines
  with fixed passes (4, 0.8, 0.8 m).
- **Step A, rotation gate** (members within theta of the pooled rotation, then pool, fit and count again): Glen Shields
  validation 373 / 375 / 376 / 375 found at 5 / 10 / 15 / 20 deg against 375, margins unchanged. Diagnosis with the
  truth: 16% of the top group's members are not true; a 10 deg gate removes 27% of them and 4% of the true ones.
- **Step D, quaternion cube bins**: largest component positive, 4 faces, tangent warp, 18 cells per face axis (centre
  cell 10 deg; cell volumes 7.8-10.0 deg, ratio 2.11). Two shifted grids keep 46% of a true group, neighbour sums of
  the 243 neighbour bins 98% (today's bins 80%). Bins in the frame of the first query tuple make the voting exactly
  invariant to the sensor's orientation. Chosen (rule fixed on validation): `v3_quat_nb_q`, 378 of 414 (today 375), 0
  near, 0 wrong, 0 E; z bins of 3 m lose 6.
- **Step P, permutohedral lattice** of x, y and the quaternion (both lifts): 374 of 414.
- **Rotation test**: the chosen variant gives the same status for 523 of 523 validation, 4,442 of 4,442 test and
  16,646 of 16,647 freeway queries (poses within 2.2e-11 m) under a random rotation per query. Today's bins lose 60
  validation queries at a pitch of 90 deg (375 to 315, 3 near).
- **Glen Shields test**: 3,739 of 3,827 (today 3,726), 0 near (1), 0 wrong, 0 of 615 E. **Freeway**: FA 5,342, FB 550,
  FC 1,773, FE 19, FN 12 found (today 5,301 / 542 / 1,695 / 19 / 14), 11 near (14), 0 wrong place.
- **Decision**: unchanged (it works in the map frame; invariant in the rotation test). Its 6-DoF form lets 13-17 of
  109 E queries pass the bound (today 0); not recommended.
- Identity: `ours_gpu_quad_comb` with this code gives the stored answers on validation (523 of 523) and test (4,442 of
  4,442); the new pipeline with today's bins equals `run_vote_compact` (unit test, validation run).

## 2026-11-19: the query path on the processor (agent "cpu")

Details, commands and tables: [scale_cpu.md](scale_cpu.md). Commits f868345, cfc89e2, 638d456 and the documentation
commit.

- **Methods** `ours_cpu_tri_comb` and `ours_cpu_quad_comb` (and `_store`, `_cw`, `_ispc`) in freeway_gpu.toml and
  kernels_gs.toml: the values of the GPU sections, the map arrays built with numpy, every stage of the compact pipeline
  in C++ with OpenMP (`src/ellipse_recog/cpu/`, one shared library, g++ `-O3 -fopenmp -ffp-contract=off`, ctypes), the
  lookup loop also in ISPC (compress-store with AVX-512, a mask table with AVX2). No torch, no CuPy, no GPU.
- **Shared per-item maths:** `gpu/cuda/item_math.cuh` (descriptors, cells, radius tests, fits, bin keys), moved
  unchanged out of the four CUDA files. PTX: 206 of 217 kernel bodies byte-identical, 11 with the same instructions in
  another order; Glen Shields validation GPU run of both combined variants unchanged (triples bit-identical).
- **Identity:** same status in every query of Glen Shields validation, test and the freeway for both variants (runs
  `scale-c-f-*`; poses within 3.6e-12 m and 2.2e-11 m). A fault of the engine (stale per-thread keys in small queries)
  changed 58 freeway quad answers in the first run and is fixed.
- **Not bit by bit:** the GPU compiles the quad fits, the pooled fits and the counts with `--fmad=true`, and atan2 /
  sin / cos differ between CUDA and glibc; the fits differ in the last bits (at most 5e-9 m), the gates and bin keys
  never (138 million fits checked). `torch.topk`'s tie order on CUDA was measured and is repeated.
- **Tested map tuples per query** (freeway median / largest): triples 25.7 / 79.8 million, quads 18.1 / 50.0 million.
- **Time** (freeway, 1,000 bench queries, idle machine, median at 1 / 8 threads): triples plain C++ 323.8 / 45.8 ms,
  ISPC 183.8 / 26.8 ms, ISPC with stored descriptors 98.6 / 17.6 ms (GPU 7.16 ms); quads 403.7 / 55.9 ms, 184.8 /
  26.0 ms, 56.3 / 10.9 ms (GPU 3.99 ms). The stored descriptors cost +524.6 and +328.5 MB of map (freeway). AVX2-only
  build with ISPC: +16% and +35% engine time. Glen Shields, 8 threads, ISPC with stored descriptors: 2.9 ms for both
  (GPU 1.82 and 2.46 ms).
- Three timing blocks ran beside a busy wait loop of the agent's own monitor (one core) and were repeated with the same
  tags; the tables use the repeated rows.

## 2026-11-19: end-to-end on Oxford Spires; objects plus three-plane corners with a tag weight (agent "spires")

Details, tables and commands: [spires_e2e.md](spires_e2e.md). Code commit a2b5871. Runs `scale-x-*`. Nothing tuned;
every method value is the frozen Boreas value.

- **Christ Church 03 against 02 (252 queries), frozen methods.** Best: plane clusters on 1 s submaps with
  `v3_quat_nb_q`, 133 found (hall 107 of 215, staircase 26 of 37), 1 near, 1 wrong place. Today's objects
  (IMU-levelled): 27 (one scan) and 47 (submap) with `v3_quat_nb_q`; triples 4 and 20. The top group lies at the truth
  far more often (triples: 208 and 236 of 252); the ratio rule refuses because the hall is self-similar (rivals median
  16 m from the truth, half of the triples' rivals turned by 160-180 deg). No frozen value with a scale reason limits
  the result; the one changed value (objects' minimum range 2.5 -> 1.0 m, marked rows) gives mixed changes (+6 to +10
  for the upright-free quads, -5 to -8 for today's bins).
- **Corners added to today's objects** (support 1.6 m; a corner within 0.4 m of an object would be dropped, none is):
  Glen Shields validation triples 391 -> 397, upright-free quads 378 -> 383, 0 near, 0 wrong, 0 E answered; Spires
  27 -> 35 (one scan), 47 -> 71 (submap). The tag weight w = 2, 4 adds nothing (397 / 393, 383 / 383, 34 / 32,
  71 / 74).
- **Changes to the engine** (all off by default; without the option the code path is unchanged, identity run
  `scale-x-gs-val-ref`: 523 of 523 queries with the stored status for `ours_gpu_quad_comb`, `ours_gpu_tri_comb` and
  `v3_quat_nb_q`, pose entries within 8.5e-14):
  - option `tag_weight` of `ours_gpu`: a tuple with at least one tagged landmark is w times as likely to be kept.
    Query cap (a deterministic ranking by span): rank r / w (`core.tuples.weighted_cap`, `gpu/kernels.tag_cap`; the
    existing kernels rank the whole pool, then a stable sort on the GPU). Map stop list `cap_random` (a pseudo-random
    draw per crowded cell): Efraimidis-Spirakis keys -ln(1 - u) / w (`core.tuples.tag_weighted_keys`,
    `select_map_tuples(weight, tagged)`, `ours_engine.build_engine`); the number of removed tuples does not change.
  - `Landmarks.tag`, `LandmarkMap.tag`; the map builder merges per tag (`landmarks.map.merge_tagged`; untagged input:
    unchanged path; the object part of a tagged map equals the objects-only map bit by bit).
  - new extractor kind `objects_corners`; option `Objects.min_range` (default 2.5 m, cache key unchanged).
  - the warm-up query of `ours_gpu.load_map` and `TripleBackend.warmup` takes at most 2,300 map objects (a dense
    indoor map exceeded the shared memory of `group_solve`; stored Boreas maps of `ours` reach at most 2,043).
  - not changed: tuple rule, descriptors, lookup, fits, votes, groups, count, decision; no CUDA source.

## 2026-11-20: joint map of several datasets, first step (agent "cross")

Details, tables and commands: [cross_dataset.md](cross_dataset.md). Run ids `cross-*`; caches under
`data/work/demos/cross/`. Nothing tuned; every method value is the frozen Boreas value (configs/cross/cross.toml is a
checked copy of `v3_quat_nb_q` and `ours_gpu_tri_comb`).

- **Change to the engine** (one; it changes no stored run): `TripleBackend.warmup` takes at most
  `kernels_tri.GROUP_SOLVE3_MAX` = 2,144 map objects for its warm-up query (`ours_gpu.warmup_objects` got a `limit`
  argument; default `WARMUP_MAX` = 2,300 as before, so the quads are unchanged). Reason: the DigiForests D2 map with
  today's objects holds more than 2,300 objects within 50 m of its first object, and the warm-up of the triples raised
  "2300 query objects exceed the shared memory of group_solve3" (that kernel holds 2,144). The warm-up answer is not
  used; Boreas maps hold at most 2,043 objects there, so their warm-up is the same query as before.
- **Identity** (own maps, new driver `scripts/cross/cross.py`): same class in every query against the stored runs:
  Glen Shields validation 523 of 523 (`scale-v-gs-val-D2`, `scale-k-gs-validation-tri_comb-nr`), test 4,442 of 4,442
  (`scale-v-gs-test-nbq`, `scale-k-gs-test-tri_comb-nr`), freeway 16,647 of 16,647 (`scale-v-fw-nbq`,
  `scale-k-fw-tri-comb`), Christ Church 252 of 252 (`scale-x-spires-obj1`); answer positions within 2.2e-11 m.
- No other engine file changed. The joint map is an ordinary `LandmarkMap` (src/ellipse_recog/cross/joint.py).
- **Results** (counts from `data/work/runs/cross-*/results/<pack>/<method>.jsonl`): reference joint map `all5bu`
  (Glen Shields + freeway as one part in their common frame, Christ Church, Venman and D2 with the common values, each
  part with its own stop list; 65.3 km): found own -> joint, quads / triples: Glen Shields validation 378 -> 363 /
  391 -> 362, test 3,739 -> 3,625 / 3,817 -> 3,769, freeway 7,696 -> 11,649 / 8,355 -> 12,641 (FN found through the
  Glen Shields map), Christ Church 27 -> 22 / 4 -> 0, Venman 511 -> 502 / 436 -> 421, D2 658 -> 639 / 648 -> 649; one
  answer in another dataset. Leave one out: 1 false answer in 2 x 23,670 queries. Distractor test: 0 answers in a copy
  at 102 and 249 km; the 500.7 km map does not load under 10 GB of RAM.

## 2026-11-20: the upright-free quad reference on the CPU; 16-byte against 8-byte quads (agent "cpu3d")

Details, tables and commands: [scale_cpu3d.md](scale_cpu3d.md). Code commits ed08b9c, 06f056f, 990de6f (and the
documentation commit). Runs `scale-c3-*`.

- **8-byte map quads under the upright-free bins** (`v3_quat_nb_q8` = `v3_quat_nb_q` with `idx=16`, GPU): the same
  status as the stored 16-byte runs in every query (Glen Shields validation 523, test 4,442, freeway 16,647; pose within
  1.5e-11 m); map 2.79 instead of 4.66 MB per km (freeway), GPU working memory 31.2 MB for both, engine +0.46 to
  +0.75 ms per freeway query (median 4.61 against 3.86 / 4.15 ms, light load). Limits: 33.5 million map objects
  (anchor of 25 bits, about 3,100 km at today's density); the side table (offsets beyond +-4,095) holds 0.013% of the
  freeway quads and 3.2% of the Glen Shields quads and grows with the drives over one place, not with the map length.
- **Engine changes** (no option changes what the GPU computes):
  - the per-item maths of the upright-free bins moved unchanged from `gpu/cuda/vote3d.cu` into
    `gpu/cuda/item_math.cuh` (`v3_rf`, `v3_quat`, `v3_rotbin`, `v3_cellquat`, `v3_field`, `v3_key`, `v3_decode`,
    `v3_inrow`; new names for inline code: `v3_nbkey` = loop body of `v3_nbsum`, `v3_query_frame` = body of
    `v3_frame`). PTX against 185493e: every module byte-identical except `v3_frame` (same instructions, other order)
    and `v3_nbsum` (integer moves); `v3_nbsum` before and after gives the same rows on every rotation cell of the cube;
    run `scale-c3-gpu-gs-val`: 523 of 523 as `scale-v-gs-val-D2` (6.4e-14 m).
  - `V3Options`, `parse_options`, the key layout (`layout_array`), `query_rotation`, `cube_cell_volumes` moved from
    `gpu/vote3d.py` to the torch-free `gpu/vote3d_config.py` (imported by `vote3d.py` and `ours_gpu.py`).
  - CPU engine: the bins of `v3_quat_nb_q` (`vote3d` with bins quat, border nbsum; any frame, z, step, top count) and
    the 8-byte map quads (`gpu.lookup = "inplace:fmt=none,idx=16"`); `torch.topk`'s tie order for k above 32 measured
    on CUDA (values descending, ties in index order) and repeated; `top_list` takes k (default 32: old path
    unchanged). Not ported: shift2, lattice, gate, 6-DoF decision (`NotImplementedError`).
  - `ours_cpu_tri_comb` and `ours_cpu_quad_comb` without `vote3d` (run `scale-c3-old-gs-val`) give yesterday's
    `scale-c-f-gs-val` bit by bit (523 of 523, pose difference 0).
- **Identity CPU against GPU** (`v3_quat_nb_q`, query by query): Glen Shields validation 523 of 523
  (`scale-c3-cpu-gs-val`, 378 found), test 4,442 of 4,442 (`scale-c3-cpu-gs-test`, 3,739 found), freeway 16,647 of
  16,647 (`scale-c3-cpu-fw`, ISPC with stored descriptors; 7,665 found, 9 near, 0 wrong place); poses within 1.5e-11 m.
  No bin key differs in 29.2 million candidates of 723 bench queries; frames and fits differ in the last bits by the
  GPU's contraction only (with `--fmad=false`: the same bits; default not changed). Rotation test on the CPU: 523 of
  523 with the same status.
- **Faster exact neighbour sums on the CPU**: the rotation part of a neighbour row from a table per cell size (built
  once with `v3_nbkey`), translation offsets in ascending order: no tan, atan or sort per query (same rows on every
  rotation cell against the kernel).
- **Time under load** (freeway, 8 threads, median): plain C++ 69.6 ms, ISPC 38.2 ms, ISPC with stored descriptors
  16.0 ms; today's bins in the same session 71.1 / 38.6 / 15.9 ms. Map RAM 4.61 MB per km (as the GPU), 10.34 with
  stored descriptors, 2.74 with 8-byte quads. Idle-machine bench: `scripts/cpu/cpu3d_bench_chain.sh idle` (the lead).

## 2026-11-20: aerial demo, nadir drone images against a building map (agent "aerial")

- New front-end only (`src/ellipse_recog/aerial/`, `scripts/aerial/`, `configs/aerial/`), MARS-LVIG AMtown01;
  document `docs/aerial_satellite.md`. **No change to the engine or to `tuplehash`**: `core/engine.py` in 2D with
  the existing options (normalised descriptor, scale votes, scale gate, decision `nfa` with the local term); only
  values in `configs/aerial/e2d_{known,unknown}_d.toml`, chosen on a spatial tune part.
- No satellite image source at 0.3-1 m allows a stored map here (terms of use; question to the user open); the map
  is the Microsoft building footprints (ODbL). Results per query: `data/work/demos/aerial/results/aerial-*.csv`.

## 2026-11-20: objects plus three-plane corners on Glen Shields test and the freeway (agent "corners")

Details, tables and commands: [corners_check.md](corners_check.md). Runs `corner-*`. One run per cell; every value
frozen (`corners_gs.toml`, tag weight off).

- **Glen Shields test** (3,827 in map, 615 not in map): triples 3,817 -> 3,818 found (+5 / -4), upright-free quads
  3,739 -> 3,753 (+18 / -4); 0 near, 0 wrong place, 0 of 615 E answered in every cell. Three draws of the quads' stop
  list without corners: 3,739 / 3,738 / 3,739 found, 15-20 queries change between two draws (net -1 to +1). The
  quads' gain is above that spread; the triples' change is not.
- **Freeway** (16,647): triples 8,355 -> 8,355 (+10 / -10), quads 7,696 -> 7,696 (+4 / -4); FC triples +7 / -7,
  quads +4 / -1; near and wrong place unchanged (2 / 0 and 11 / 0). Corners are rare there: 6.7% of the map keyframes,
  9.5% of FC queries; 4.7 merged map corners per km (town 154).
- Map on the GPU: Glen Shields +2.2% (triples) / +1.8% (quads), freeway unchanged (6.23 and 4.66 MB per km). Corner
  extraction 0.49-0.61 s per scan on one thread at a load average of 1 (objects 0.22-0.26 s).
- **Engine change** (off by default): option `map_select.seed` of the stop list `cap_random`
  (`core.tuples.stable_random(tuples, seed)`, `tag_weighted_keys(..., seed)`, `select_map_tuples`): another fixed
  pseudo-random draw with the same limit K; absent or 0 is the frozen draw bit by bit (the start value of the mix is
  the splitmix64 finaliser of the seed, 0 for seed 0). For the spread of the method only. Identity: run
  `corner-gs-val-ref` gives the stored status in 523 of 523 queries for `ours_gpu_quad_comb`, `ours_gpu_tri_comb`,
  `v3_quat_nb_q`; the stop lists of the 6 stored engine caches (4 Glen Shields, 2 freeway) recomputed with this code are
  the same tuples in the same order; the reruns `corner-gs-test-ref` and `corner-fw-*-ref` reproduce the stored test
  and freeway runs in 4,442 of 4,442 and 16,647 of 16,647 queries. Tests: `tests/test_stop_seed.py`.
- Not changed: tuple rule, descriptors, lookup, fits, votes, groups, count, decision, extractors. No crash or limit
  forced a change.

## 2026-11-20 (afternoon): 2D triples as an engine option (agent "aerial", user's decision of 2026-11-20)

- **New option `extra['tuple'] = 'triple_2d'` of the 2D engine (`dim = 2`), off by default** (`core/triples.py`:
  `canonical_2d`, `variants_2d`; `core/tuples.py`: `triple_2d`, width, map tuples, query descriptors; `core/engine.py`:
  config check). Tuples of 3 landmarks (each with every 2 of its `take` nearest, as the 3D triples); ordering rule of
  the 3D triples on 2D distances. `scale = 'none'`: 3 numbers (|AB|, C along and across AB; equivalent to the three
  side lengths, signed: the handedness is known from above); `scale = 'normalised'`: 2 numbers (C along / |AB|, across
  / |AB|), the triangle's shape only, per-probe lookup radius `hash_radius / |AB|`, similarity candidate fits (3
  pairs), the scale from the fits and the votes (`vote_scale`), optional prior and gate (`scale_gate`). Lookup, votes,
  groups, count and decision unchanged.
- Identity with the option off: the 10 stored tune runs of the first aerial part rerun (`aerial-tune-ident-*`): 2,040
  of 2,040 rows with the same status, largest difference 1.3e-13 m (`scripts/aerial/identity_check.py`).
  Tests: `tests/test_aerial.py` (descriptor invariance; engine recovers a similarity, metric and shape).
- The CUDA triple reference (`ours_gpu_tri_comb`) runs unchanged on the aerial points (3D with z = 0); glue only
  (`aerial/tri_gpu.py`), no kernel change.

## 2026-11-20: limits of the number formats and of the host memory for joint maps of 500 km and more (agent "limits")

Details, tables and commands: [scale_limits.md](scale_limits.md). Runs `limits-*`. Engine changes:

- **Key widths** (`gpu/cuda/item_math.cuh`, `gpu/limits.py`; kernels and CPU engine): the pooled-pair support keys
  hold map objects below 2^27 (was 2^23) and query objects below 2^13 (was 2^17); the count keys hold grid entries
  below 2^32 (was 2^23); the triples' regroup pair keys have 56 bits for (query triple x map triples + row) (was 40).
  The order of every key is unchanged, so no choice changes. Identity on Glen Shields validation with the final code:
  523 of 523 queries with the stored status and group counts for `ours_gpu_tri_comb`, `v3_quat_nb_q`, `v3_quat_nb_q8`,
  `ours_cpu_v3` (pose difference 0, 8.5e-14, 6.4e-14, 0 m; two runs of the same quad code differ by 6.4e-14 m).
  Test: `tests/test_limits.py` (map objects above 2^23).
- **Option `count_local`** (method value, off by default, only stored when set; `gpu/count_grid.py`,
  `count_near_local`): the match count takes the moved query object, its grid cell and its difference to each map
  object in float64 and casts only the difference to float32. Off: the kernels run the old code. On: the count does not
  depend on where the map centre lies (Glen Shields validation moved by 250 and 1,000 km: 523 of 523 with the same
  status and counts) and equals the float64 count at every pooled pose. Against the stored runs: 1 top count changed
  on Glen Shields validation (quads), 1 per method on test, 105-136 of 16,647 on the freeway; one freeway triple query
  found -> refused (ratio rule border). Not the default; decision for the user.
- **Test value `count_center`** (method value): the centre of the reference count's float32 positions (precision
  test only). `core/lookup.object_grid` and `SparseObjectGrid` take an optional `center` (three lines; default the mean).
- **Map load and union** (`gpu/mapload.py`, `lookup_inplace.InplaceGrid`, `ours_gpu.engine_map`,
  `cross/joint.union_caches`): memory-mapped engine caches read in chunks, the reference grid built in chunks (the same
  layout), no float64 descriptor copy without stored descriptors, `pack4` in chunks, the GPU cache released after the
  load, the union written chunk by chunk (the same arrays). The 500.7 km distractor map loads with 2.6 GB of RAM (was
  killed at 10.9 GB); its union builds with 1.3 GB (was 8.3 GB).
- Not changed: the method, every frozen value, the 8-byte quad layout (proposal for more than 2^25 objects in
  scale_limits.md section 3).

## 2026-11-21: count_local the default, new reference runs, the quad form per map, the map load from a layout file (agent "limits")

Details, tables and commands: [scale_limits.md](scale_limits.md) section 10. Runs `ref2-*`, `limits-old-gs-val`.

- **Default changed (user's decision):** `count_local` is on in `ours_gpu` and `ours_cpu` unless a config sets
  `count_local = false` (or the test value `count_center`); the value is always written to the method's parameters.
  The library classes keep their default off. The old count with this code reproduces the stored Glen Shields
  validation runs (523 of 523, 0 counts changed, pose difference 0 to 1.0e-13 m). New reference runs `ref2-gpu-*`,
  `ref2-cpu-*` (Glen Shields validation, test, freeway; `ours_gpu_tri_comb`, `v3_quat_nb_q8`, `v3_quat_nb_q`,
  `ours_cpu_v3_8`, `ours_cpu_v3`) and the joint map `ref2-cross-all5bu`; they equal the option-on runs `limits-cl-*`.
- **Quad form per map:** a method that asks for the 8-byte quads keeps the 16-byte form when the map holds 2^25 objects
  or more (`gpu/limits.quad8_fits`; `InplaceGrid.pack4`, `CpuMap`): the same kernels and answers as the 16-byte method.
- **Map load from a layout file** (`gpu/layout_cache.py`, `InplaceGrid.from_layout`, `from_cache`; used by every method
  with the in-place lookup without stored descriptors; `ours_gpu.LAYOUT_FILES`): the reference grid's cell table and the
  tuples in layout order (packed for the 8-byte quads) are written next to the engine cache at the first load (cell keys
  on the GPU in chunks, a stable sort on the host: the order of `torch.argsort`, checked on 7 engine caches); later
  loads upload them in chunks. GPU load peak at 500.7 km: 1,292 MB for a map of 1,062 MB (was 5,661 MB). Identity:
  Glen Shields validation and the freeway against the reference runs, the `e500` sample (2,060 of 2,060, 0 counts
  changed).
- **Triples' per-query table:** the best support per (group, map object) in a hash table instead of a dense (groups x
  map objects) array (64 bytes per map object per query); the same pooled pairs.
- Not changed: the method, every frozen value, the 8-byte quad layout below 2^25 objects.

## 2026-11-23 — direction test of the triple candidates (option, off by default; agent features, aerial demo)

- **New kernel `s2_dir`** (`gpu/cuda/scale.cu`) with the wrapper `kernels_scale.dir_filter` and the backend method
  `TripleBackend.set_directions(mdir, tol_deg, period_deg)` (compact pipeline `run_compact` only). Every object may
  carry one direction (radians modulo a period, NaN = none). When the map directions are set and the method gives
  the query directions (`backend.qdir`), the lookup returns all candidates, a candidate is kept only if its three
  (query, map) direction pairs agree within the tolerance under the heading of its own triple fit (`fit4`), the twin
  bits of failing orderings are cleared, and the cap applies to the kept list. Without `set_directions` nothing
  changes (the new branch is not entered).
- **Host count** (`aerial/tri_gpu.DirCount`, the aerial glue, not the engine): the backend's count at the pooled pose,
  with an optional direction test in the count; equal to the backend count with the test off (1 group of about 320
  differs on 40 aerial tune queries, a float32 boundary).
- **Identity with the option off:** Glen Shields validation, `ft-id-gs-val` against `ref2-gpu-gs-val`
  (`scripts/limits/compare.py`): `ours_gpu_tri_comb` 523 of 523 same status and class, no group count changed, pose
  difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference 5.9e-14 m.
- Use for LiDAR: a horizontal direction per landmark (wall edge, vertical plane normal, footprint axis), NaN for
  round objects; results of the aerial demo in `docs/sat_features.md`.
- Later the same night: with the direction test on, the lookup runs in pieces of 128 query triples (6 orderings
  each, so twins stay together; the slots get the offset of the piece): the same kept candidates in the same order as
  one pass (unit test with pieces of 3 triples; the flight-area tune run gives the same 204 rows), with the working
  memory of one piece (a strip of 7 with a query cap of 4,096 at 625 km2 enumerates more than 600 million
  candidates). Only the option's branch changed; with the option off the code path is the one of the identity runs.

## 2026-11-24 — local term of the decision once per place tested (option, off by default; agent pieces, aerial demo)

- **New option `extra['nfa_local_ref_fits']`** of `core/decision.decide_nfa` (off when absent): the local term
  (`log10_local`, the 32 shifted poses of the top group) is multiplied by H / nfa_local_ref_fits, H = the fits of the
  query (the number of tests of the bound). Reason (aerial map in pieces, `docs/sat_pieces.md` sections 5 and 7): the
  best answers of the not-in-map control are decided by the local term (binomial term -9 to -13, local term -2.4 to
  -3.9 in log10), which has no factor for the number of places tested; the largest -log10 NFA of a control answer
  rose from 2.43 (100 km2) to 3.7 (2,460 km2) although H already counts the fits of the whole map. With the local term
  times H / H_ref (H_ref = median fits of the 100 km2 control), the threshold of the 100 km2 control gives 0 control
  answers at 2,460 km2 (checked offline on the stored scores, `scripts/aerial/pc_bound.py`).
- **Identity with the option off:** Glen Shields validation, `pc-id-gs-val` against `ref2-gpu-gs-val`
  (`scripts/limits/compare.py`): `ours_gpu_tri_comb` 523 of 523 same status and class, no group count changed, pose
  difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference 6.4e-14 m.
- Use for LiDAR: set `nfa_local_ref_fits` to the median fits of the map on which the threshold was calibrated (for
  example the validation map); a larger map (500 km of drive) then gets a local term that grows with its fits.
- Also in this night, outside the engine: `aerial/pieces.py` (the map in pieces; it calls the backend stages unchanged
  and adds a choose for more than 64 groups and a per-candidate bin-key pass in its own kernels).

## 2026-11-24 — hash levels: level 2 (triples or pairs of triangle objects) before the level-1 vote (option, off by default; agent levels)

- **New option `engine.extra['levels']`** (a table; off when absent) of `ours_gpu` with the triples: a level-1 triple
  of the object rule (`compact<n>`: per anchor the n most compact valid pairs of its neighbours) is an OBJECT
  (centroid, sorted side lengths, orientation); objects and level-2 tuples are built inside each map keyframe view and
  joined; level-2 triples (or pairs) of objects are looked up on their centroid key, tested on the object attributes
  (shape, orientation), fitted and voted on the centroids; a group is counted with the level-1 objects at its pooled
  pose and refitted on the matched level-1 objects. `mode = "alone"` answers from level 2 only; `mode = "fallback"`
  runs the level-1 vote when the decision refuses level 2 (the level-2 fits are added to the tests); `mode =
  "merged"` runs both and decides once over all their groups; `mode = "objcheck"` runs only level 1 and accepts a
  group that the decision refuses only by the ratio test if its count of objects passes the ratio (no level-2
  lookup; values frozen 2026-11-25 01:30). Code: `core/levels.py` (new), `methods/ours_gpu.py` (+65 lines: build at
  map load, `_levels_first`, the branch in `_localize_vote`). Nothing in `gpu/`, `cpu/` or the other files of `core/`
  changed.
- **Identity with the option off:** Glen Shields validation against `ref2-gpu-gs-val` (`scripts/limits/compare.py`),
  three times during the night, the last with the final code (`lv-id3-gs-val`, commit bb85a85): `ours_gpu_tri_comb`
  523 of 523 same status and class, no group count changed, pose difference 0; `v3_quat_nb_q8` 523 of 523, no group
  count changed, largest pose difference 5.9e-14 m (earlier runs `lv-id-gs-val`, `lv-id2-gs-val`: the same).
- Results and use for LiDAR: `docs/sat_levels.md` section 5.

## 2026-11-24 — attribute key of the lookup and two lookup options of the backend (options, off by default; agent key, aerial demo)

- **New files:** `gpu/attr_key.py` (`AttrSpec`, `AttrKey`, `KeyLookup`), `gpu/cuda/lookup_key.cu` (the buckets of
  `lookup_inplace.cu` with a key test; keyed sub-cells), `gpu/cuda/attr_ranges.cu` (code ranges of the probes).
  Document `docs/sat_key.md`.
- **Attribute key** (`TripleBackend.set_attr_key(key, map_attrs)`, per query `backend.qattr`; for the Harris
  directions `TripleBackend.set_dir_key(mode, tol_deg)`, config `extra['dir_key']` = 'bound' | 'diff' | 'fixed' and
  `extra['dir_key_deg']`, read by `aerial/pieces.PieceEngine` and `aerial/tri_gpu.TriGpuEngine`): every map triple
  carries up to 12 attribute numbers as 8-bit codes; the lookup returns only the pairs within the radius whose codes
  lie in the probe's ranges. Mode 'bound' (the direction test's tolerance plus asin(r / sqrt(S_q)) per probe) and
  'diff' give the same voting candidates as the direction test after the lookup (proof in `docs/sat_key.md` 1;
  100 km2 aerial tune: every per-query array equal in 204 of 204 queries); 'fixed' is lossy (12 deg: 1.7% of the
  voting candidates). With sub-cells the key sorts the map triples inside each sub-cell by a coarse cell of key
  number 0 (the grid then serves one key).
- **`TripleBackend.lookup`**, **`extra['query_take']`** (query triples with more neighbours than the map's `take`,
  from `core.tuples.query_pool` on the host; the kernel holds at most 8; equal to the kernel's pool with the map's take
  in a unit test), and the warm-up of the compact pipeline capped at 4 M candidates (its result is not used).
- **Lookup layout for the aerial pieces:** `extra['lookup']` of `aerial/pieces.PieceEngine` (default
  'inplace:fmt=none', today's). The existing options `fmt=f32` (stored descriptors) and `sub=1` (sub-cells) give the
  same pairs and cut the lookup of a 100 km2 query from 333 ms to 40 ms (`docs/sat_key.md` 4).
- Nothing changed in `core/`, `cpu/`, or the existing kernels; with the options off the code path is the one of the
  identity runs.
- **Identity with the options off:** Glen Shields validation, `ky-id-gs-val` (sources of commit 58e3eb6) against `ref2-gpu-gs-val` (`scripts/limits/compare.py`): `ours_gpu_tri_comb` 523 of 523 same status and class, no group count changed, pose difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference 9.0e-14 m. Again with the final sources (commit 6ef2e4f, run `ky-id2-gs-val`): `ours_gpu_tri_comb` 523 of 523, no group count changed, pose difference 0; `v3_quat_nb_q8` 523 of 523, no group count changed, largest pose difference 6.4e-14 m.
- Use for LiDAR: a horizontal direction per landmark (wall edge, plane normal, footprint axis) as an 'ab' attribute
  (period 180 deg, 90 deg for building corners), NaN for round objects (never rejects); shape numbers (trunk radius,
  pole height) as 'raw' linear attributes. The bound term uses the horizontal geometry only, so it holds for the 3D
  triples with a known vertical. With the upright-free voting (3D rotation) a direction is not invariant: not built.

## 2026-11-25 — pair key without corners that have no direction (aerial k-tuple front, a fix; agent report3)

- **Defect:** in a k-tuple form with the directions in the lookup key (`k2-rel01-key`, the pairs of variant 3) a
  corner without direction (NaN in the map directions) gave a NaN key. One NaN key broke the lookup grid of the whole
  piece (`gpu/torch_ops.HashGrid`: origin `h.min(0) - cell` is NaN, so no probe finds a cell) and its stop list
  (`core/tuples.cell_occupancy`: NaN to int64 overflows). At 2,460 km2, 33 of 100 pieces (1 to 16 NaN directions
  among 121,000 to 166,000 corners, map edges) gave 0 candidates in every tune run of the pairs; at 625 km2 1 of 25.
  The flight pieces were not affected. Queries: 0 of 407 have a corner without direction.
- **Fix:** `aerial/ktuples.py` `map_side` and `query_side`: with `key`, a tuple that holds a corner without direction
  is left out (map side before the stop list, query side after the query cap); every other tuple is unchanged. Forms
  without `key` are unchanged. No change in `core/`, `gpu/`, `cpu/`; no LiDAR path uses this front, so no identity run.
- **Checks:** `tests/test_ktuples_nan.py` (one NaN direction in the map or the query does not change the candidates of
  the other tuples; fails on the code before the fix); all 204 tune queries on pieces 10, 44, 45, 66 give the stored
  per-piece arrays (single images and strips). The tune lists of the pairs were rebuilt on the 33 pieces
  (`docs/sat_report3.md` section 4). For LiDAR: a landmark attribute that can be missing must not enter a lookup key as
  NaN; the triple path of the engine (`gpu/attr_key.py`) already treats NaN as "never rejects".

## 2026-11-26 — SegMatch as a baseline on the freeway (agent segbase; details in [lidar_baseline_seg.md](lidar_baseline_seg.md))

- **Method** `segmatch` (`methods/segmatch.py`): SegMatch (ICRA 2017) re-implemented from the released source
  (ethz-asl/segmap, commits 78429432 and 3bdff9f); the random forest (OpenCV ml RTrees) and the geometric consistency
  grouping (PCL) are the release's libraries, called through `scripts/native/segmatch_native.cpp`. No change in
  `core/` or `tuplehash`. SegMap was not run: its weights sit behind an expired TLS certificate.
- **Choices on Glen Shields only:** forest trained on validation-region pairs of three sessions, threshold on two
  others; least cluster size by the rule "no wrong place, no set E answer" on the validation queries.
- **Freeway:** submap form (every 10th query): published values find 2 of 568 same-direction and 0 of 555
  opposite-direction queries (reference 565 and 394); one scan: 0-5 of 11,469; guard (set E) 0 answers. Cause: the
  true map segment ranks at a median of 14% of the 45,233 map segments in feature space; k = 200 keeps 7.6% of them
  (Glen Shields map: 28.8%).

## 2026-12-23 — calibration of the decision rule (agent calibration; details in [calibration.md](calibration.md))

- Frozen design measured, no value changed: at eps 0.1 to 1e-3 the measured false-answer rate is at most 0.9 eps on 97,188 out-of-map queries (control, outside the map, joint maps, hard queries with their place taken out of the map); 17 false answers at 1e-3; below 1e-3 not resolved; rows for any later rule under `/media/leonard/T9/ellipse-recog/calibration/`.

## 2026-12-23 — audit of the false answers of the final design (details in [fp_audit.md](fp_audit.md))

- 20 false answers in all stored rows (car 2, Road Trip 18, forests 0). The rule keeps its promised rate (1e-3 per
  out-of-map query); 15 come from out-of-map city-route roads whose two roadside corner lines fit one map road.
- Recommended added test, chosen on development data only: Fisher combination F of the count evidence S and the
  object-only count evidence O, F >= 3.7. Development: all 16 false answers removed (price: MulRan xs 9 %, NCLT 3 %,
  others 0-0.1 %). Locked: 1 of 4 removed (KITTI 08); MulRan DCC03 passes with F 3.73; two accumulated slides on the
  2024-12-04 loop come from the accumulated window (odometry), not from the rule. No change in `src/`.

## 2026-12-23 — three more baseline rows (EgoNN + SpectralGV, STD on Sejong, Outram not run)

- [baselines_extra.md](baselines_extra.md): EgoNN + SpectralGV on the six car test sets (three accept scores,
  development thresholds), STD on MulRan Sejong in 5 map shards (967 found, 292 wrong), Outram blocked (semantic
  labels, no map builder, ROS 1, clique input of up to 602,000 correspondences with our objects). Code in
  `scripts/baselines_extra/`; no change in `src/` or existing scripts.

- [outram_protocol.md](outram_protocol.md): the frozen final design (`ours_uf`, `ours_ufa`) on Outram's protocol
  (maps DCC03 and KAIST02 with 2 m keyframes, every scan of DCC01 / DCC02 / KAIST01 / KAIST03 a query, success 5 m /
  10 deg). Single scan, forced answer: 61.3 / 97.3 / 97.4 / 99.96 % (Outram published 82.5 / 90.5 / 84.4 / 85.6 %);
  DCC01: 189 of 190 sampled failures are a 4.5 m offset of the session truths (99.8 % against GICP-corrected
  truth); decision: 94-99.9 % answered, 0 beyond 15 m. MCD NTU not run. Code in `scripts/outram_protocol/`; no
  change in `src/` or existing scripts; outputs on the T9.
- 2026-12-23: MapClosures baseline (docs/baseline_mapclosures.md): authors' v2.2.0 code, native and same-data rows on the six test sets, thresholds frozen per data set before each test run (761a9341, 86a01357, 35609712); Road Trip with single scans through the rt_baselines machinery. Behind ours on every set and route; at the published rule (> 5 inliers) 0 wrong answers on the Road Trip. No change in `src/` or existing scripts.

- **2026-12-24, baselines with the same scans and the map rule on their scores**
  ([baselines_same_and_mapthreshold.md](baselines_same_and_mapthreshold.md)): BEVPlace++, EgoNN, Scan Context on the
  joined clouds of `ours_ufa` (thresholds frozen in 6d5b8f3d before the test runs): no set where a baseline beats our
  accumulation; joining hurts EgoNN on all six sets and every network on KITTI. Our map-null rule on the baselines'
  own scores: 42-502 false answers on single scans, 0 only for BEVPlace++ inliers on joined clouds at 27% of our
  found answers; the low false count of ours is due to the landmark-count statistic, not the threshold rule alone.
- 2026-12-24: MapClosures Road Trip rows with several scans per query (docs/baseline_mapclosures.md 5.1): same data as ours_ufa (stored GICP odometry of rt_night, accumulated map entries) on all 70 drives, native 100 m local maps on 46 drives (loop 2025-08-06, one drive of loop 2024-12-04 and 17 Glen Shields drives not run). Behind ours in recall on every route; fewer wrong answers with the same data.


## 2026-12-24 — four baselines on the Road Trip queries (agent rt_baselines; details in [boreas_rt_baselines.md](boreas_rt_baselines.md))

- BEVPlace++, EgoNN, Scan Context and BTC on the 109,343 query scans of our Road Trip run (7 routes, same map
  keyframes, queries and labels), wrappers and released weights of the earlier runs; thresholds A (4 Glen Shields
  drives), B (oracle per route), C (MulRan across sessions). No change in `src/`, `core/` or `tuplehash`.
- Same direction, all routes except the control: ours 84.5% / 8 wrong; EgoNN A 89.3% / 1,493, B 71.8% / 0;
  BEVPlace++ A 75.5% / 1,974, B 63.7% / 0; Scan Context A 63.7% / 3,405; BTC A 27.3% / 23 (without the freeway).
- EgoNN finds more than ours on Glen Shields (98.7% against 92.9%, other drives, same) and the freeway same direction
  (99.0% against 94.9%) with few wrong answers; ours leads on the freeway opposite direction, at 15-50 m from the map
  drive, and on the control (0 against 94 for EgoNN A).
- Deviations: BEVPlace++ freeway map built and searched in 4 parts (memory; same answer); BTC not run on the freeway
  (server killed at 8 GB); EgoNN ground cut -1.9 m (Boreas ground + 0.23 m, its KITTI loader rule).

## 2026-12-24 — odometry of the accumulated query (details in [odo_fix.md](odo_fix.md))

- No scan is missing: the loader moves each scan to the time of its paired camera image (camera 100 ms, LiDAR
  103.7 ms), so every 27 scans the reference time steps by 200 ms; the stored GICP odometry starts from the previous
  step and keeps it along roads with little cross structure.
- Repair (frozen on development data, in `scripts/odo_fix/`, not in `src/`): first guess = last step scaled by the
  reference-time step. Locked routes: bad windows 29.5 % to 0.8 % (loop 2024-12-04), 22.5 % to 11.8 % (farm), 20.5 %
  to 2.4 % (freeway); loop 2024-12-04 found 4,733 to 5,142, near 328 to 26, the two false answers found; farm and
  freeway about +7 % found (estimate from samples), no new false answer. A tunnel on the short road stays.

## 2026-12-24 — bit width of the grid entry in `vote_ops.match_objects` (engine, reference path)

- Defect: `src/ellipse_recog/gpu/vote_ops.py` `match_objects` packed the quantised squared distance (20 bits) and the
  grid entry (20 bits) into one int64 key. On a map with more than 1,048,576 objects in the object grid, a match to
  an entry at or above 2^20 returned another object.
- Change: the grid entry has 40 bits (`EBITS`), as in `scripts/key_ablation/engine.py`; the distance takes bits
  40-59 (int64 has 63). Assertions stop the call above 2^40 map objects and above 2^20 query objects (query index
  of the second key, unchanged). Below 2^20 entries the order of the keys is the same, so the answers do not change.
  No value, threshold or algorithm step changed; `tuplehash` and the CUDA kernels (`gpu/cuda/item_math.cuh`,
  `CK_EBITS` 32) are not touched.
- Test: `tests/test_match_objects_large.py` (2^20 + 3 map objects; fails with the 20-bit key, passes with the new
  one).
- Same change in `gpu/torch_ops.py` `ObjectGrid.counts` (count step of `gpu/backend.py` `Backend._run_torch`, the
  PyTorch path of the quad back-end; not used by the triple back-end of the final design): the grid entry has 40
  bits. Below 2^20 entries the answers do not change.

## 2026-12-25 — tail diagnostics of the decision rule (details in [tail_diagnostics.md](tail_diagnostics.md))

- Measurement only on stored rows and map views (no new query, no map-only run, nothing in `src/` changed); code
  `scripts/tail_diag/`.
- Count tail lighter than exponential on most maps (median GPD shape -0.21); lead tail about exponential, heavier on
  30-50 % of the maps: the lead test alone passes 1.2-1.8 eps of the map views (in-sample, pooled), 1.76 eps of the
  hard queries. Joint rule 0.0-0.31 eps in-sample pooled, 0.41 eps on hard queries, 0.12 eps on out-of-map queries.
- Anti-conservative maps: NCLT (count shape 0.23 [0.13, 0.36]; both tests 2.3 eps in-sample, 2.0 eps on hard
  queries); borderline MulRan KAIST03 and Road Trip loop 2025-08-06 (count alone 7.4 eps in-sample, joint 0.6 eps).
- Tail start 80 / 90 / 95 %: false answers at 1e-3 12 / 10 / 9 (out-of-map) and 7 / 7 / 4 (hard).
- No distribution-free bound (Bates et al. Prop. 3) certifies 1e-3 for both tests on any map (needs 4,605 views).
- Object count of the third test: light tail, but S and O correlate on car maps (Spearman up to 0.68): the Fisher
  level of F alone is optimistic (59 views with F >= 3 against 23.5 expected).

## 2026-12-25 — third test F in the final design (details in [map_null.md](map_null.md) section 17, numbers in [final_design_f.md](final_design_f.md))

- User decision of 2026-12-24: answer only if S >= 3, G >= 3 and F >= 3.7, F = -log10[q (1 - ln q)],
  q = P_b(s) P_o(o) (Fisher combination of the count evidence and the object-only evidence; level fixed by the audit,
  docs/fp_audit.md 6).
- Engine change (no change of any answer of the two-test rule): `ours_gpu._decide_lm` also returns the object-only
  excess count of every candidate (`debug['lm_obj']`, `lmrules.object_excess`; same one-to-one assignment, no extra
  GPU call; `LmGrid.assign` counts-only path returns `c3_obj`). `tuplehash`, the vote and the CUDA kernels are not
  touched.
- `core/map_statistics.py`: `view_statistics` returns the object count of each view's wrong pick (`obj`), `fisher`,
  `decide_f`, `LEVEL_F = 3.7`; `decide` (two tests) keeps its name for the stored rows. `map_null.run_views` stores
  `obj` per hypothesis; new modes `f3` / `f3_accr` (new folders, stored files untouched). `lc.OursLC.query` writes
  `lm_obj`.
- Check: same F as the audit on all 84,760 development rows (largest difference 0.0), the same 16 of 16 development
  false answers removed; engine `lm_obj` equal to the audit's object count on 5,631 NCLT queries and 3,549 views.
- Runs: `scripts/final_f/` (map-only steps with the object count, the answered queries of every car test set again,
  the Road Trip accumulated query with the A odometry); new rows `ours_uf3`, `ours_ufa3` in
  `data/work/demos/final_f/rows/`.
- Result: test-row false answers of the car sets 2 to 1 (KITTI 08/913 removed, MulRan DCC03/2795 remains, F 3.73);
  Road Trip single scan 11 to 0, accumulated with repair A 5 to 0 (all city route, out of the map); hard out-of-map
  queries 7 to 6. Price: 0-0.45 % of the found answers, NCLT 2.3 % (single) and 1.3 % (accumulated). Road Trip loop
  2025-08-06 accumulated on 4 of 6 drives (2 drives wait for the A odometry). Accumulated car rows with repair A:
  not yet run. Run times of these rows are not clean (shared GPU).

## 2026-12-25 — proof of the tail diagnostics and of the calibration table (details in [proof/tail_diagnostics_proof.md](proof/tail_diagnostics_proof.md))

- Independent recomputation from the stored rows and views (`scripts/proof/tail_proof.py`; nothing imported from
  `scripts/tail_diag`, `scripts/calibration` or `src/`; no query run, `src/` not changed). Every count of both
  documents that was recomputed is reproduced; stored S and G with difference 0.
- Refuted or weakened: (1) no map is certified by Bates et al. Proposition 3: it needs independent views, the tail
  views of the count come in runs (extremal index, median 0.15); smallest V is 4,604, not 4,605. (2) The xi
  intervals take independent excesses: with a block bootstrap of the views no count interval lies above 0 (NCLT
  [-0.18, 0.50]). (3) NCLT above eps (2.3 eps on views, 2.0 eps on hard queries) is one 20 m stretch of road seen
  by both samples; by places the hard-query interval is [0.16, 8.2] eps. (4) The intervals of calibration.md are
  too narrow by 1.6 times at 1e-3 and by 5 times at 0.1 (design effect by places), not by 2-4 times at every eps:
  city route at 1e-3 [0.22, 2.42] per 1,000. (5) The KS test of calibration.md experiment 5 used the p-value of a
  known scale: the exponential is rejected on 25-27 % of the maps, not 6-10 %.
- Corrected in place (marked "proof 2026-12-25"): tail_diagnostics.md with `scripts/tail_diag/doc_template.md`,
  calibration.md. No change of the method, of `tuplehash` or of the engine.

## 2026-12-25 — proof of the headline numbers from the stored rows (details in [proof/numbers.md](proof/numbers.md))

- `scripts/proof/recount.py` recounts every result table of the paper from the stored per-query rows with its own
  counting code (te / re again from estimate and truth where the rows hold both). No method run, `src/`,
  `tuplehash` and the engine not changed, no result document edited.
- Reproduced exactly: paper_tables.md 1-2, 4a (R100), 5, 6; Road Trip ours single and accumulated per route and
  direction, fall-off; the four Road Trip baselines with thresholds A and B recomputed; MapClosures car sets and Road
  Trip; same-scan baselines; Outram protocol; key ablation 4.1-4.4; calibration lines incl. hard and joint queries;
  the 20 stored false answers; odometry A on loop 2024-12-04 and the short road; kb/results 10 and 11 main tables.
- Differences: SegMap native KITTI global 903 / 1 / 16 with the frozen threshold (baseline_segmap.md 12.3 gives the
  unthresholded 1,174 / 8 / 38; six-set false total 33, not 55); STD on Sejong has rows (967 / 468 / 292, 5 map
  shards) though paper_tables.md says "not run"; NCLT near answers 243 of 268 within 2 m (not all); boreas_rt.md
  short road opposite 5-15 m text 62.7 % against 65.8 % in the rows; the MapClosures native row covers 2,204 of the
  10,066 out-of-map city queries. Corrections proposed in proof/numbers.md section 4, not applied.

## 2026-12-25 — repair A of the odometry adopted (details in [odo_fix.md](odo_fix.md) section 9)

- Odometry with repair A for 65 of 67 Road Trip query drives (`odo_fix/A/rel_<drive>.npy` on the T9, marker
  `.DONE`, `README_A.txt`); missing 2025-08-06-11-32 and 2025-08-06-12-20 (NAS only, too slow, stopped).
- Branch `next/boreas-night` (`rt_night.py`, `rt_night.sh`) rebased onto `devel`; its importers fall back to the old
  worktree.
- Code: `lc.StepGuess` (repair A) is the default initial guess of `lc.odometry`, `xs.odometry_at`,
  `farm_run.odometry` and `rt_night.py odo` (new file names `rel_a.*`; `repair=False` / `RT_NIGHT_ODO=stored` for the
  old guess). No change to `tuplehash`, the engine or the decision rule.

## 2026-12-25 — fixes after the review of F and repair A (details in [proof/design_changes_review.md](proof/design_changes_review.md); numbers in [final_design_f.md](final_design_f.md), [odo_fix.md](odo_fix.md) 9.5)

- Finding 1 (rows of F): `ff_table.check_rerun` stops a table whose re-run file does not cover every answered
  query with the stored count and lead; a missing re-run file raises. All rows and tables of `data/work/demos/final_f`
  made again with it (car, rt1, rtacc): every row passes; only `kgl_ours_uf3` had the mix-up and it was made again at
  13:20 (2,466 to 2,465 found). Road Trip tables per direction only (the "all" line is gone).
- Finding 2 (no silent refusal): `map_statistics.decide_f` raises for a query that passes S and G without an object
  count, and for a map without object statistics; `tail_model` raises for an empty sample (before: IndexError).
  `ff_table` counts answers on a map without a map-only file in a class of their own (`no_statistic`), never as
  removed by F. Default change in `src/`: errors where there were silent values; no stored number changes.
- Findings 4-6 (one repair A): `lc.odo_prep` / `odo_align` / `odo_chain` with the settings of the 65 stored A files
  (20 neighbours), used by `lc.odometry`, `xs.odometry_at`, `farm_run.odometry`, `rt_night.py odo` and `odo.py`.
  Default change: `lc.odometry`, `xs.odometry_at`, `farm_run.odometry` with repair A now use 20 neighbours (before:
  10); no `rel_a.*` file of these three existed, so no stored file changes. `lc.ref_times` without fall-back (loaders
  state `ref_times`); `boreas_ref_times` checks stamps and pairing; `lc.time_ratio_count` (no limit added);
  `odo.py --n` writes its own name. `adopt_chain.sh` not edited: it was running (two pending drives).
- Finding 3 (explicit odometry): `--odo stored|A` (`lc.select_odo`, `lc.odo_path`) in lc.py, xs.py, ff.py and the
  same-data baselines (same_data_cloud.py, run_unilgl.py, run_mc.py, run_segmap.py, baselines_same/same.py,
  runtime/chain.py); rows carry `odo`. Default change: `lc.odometry` / `xs.odometry_at` without `repair` raise unless
  an odometry was chosen. Stored baseline rows of the car sets all used the stored odometry (odo_fix.md 9.5).
- Finding 12 (F in the methods): `map_null.decide_rows` / `rule_frame` decide with F for the map files of modes f3*;
  `farm_run.tails(third=True)` / `decide3`, `rt.eval_row` writes O, F; `rt_night.py acc` with `RT_NIGHT_RULE=three`
  (default; raises on map statistics without object counts, `two` gives the stored rule). Same decisions as the
  final_f tables on 233,588 car rows and 100,368 Road Trip accumulated rows (0 differ).
- Finding 11: tests/test_third_test.py (the six surviving mutants are killed; checked by mutation), `c3_obj` in
  tests/test_lmrules.py. Incident: the mutation check left a stale bytecode file of map_statistics (LEVEL_F 4.5)
  from 13:39 to 13:55; removed; no row of this work was made in that window.
- Findings 7, 8, 10 (documents): map_null.md section 17 (fixed third threshold, no independence, what F removes on
  data not used for the choice), final_design_f.md section 7, erratum in odo_fix.md 4.1 (NCLT scan times).

## 2026-12-25 — result documents corrected after the proofs (sources: [proof/numbers.md](proof/numbers.md) section 4, [proof/critique_checks.md](proof/critique_checks.md))

Documents only; no code, no run, no stored row or table changed. Every changed block is marked "(corrected
2026-12-25, ...)" with the old value.

- baseline_segmap.md 12.3 (D1, D2): SegMap native KITTI global row 903 / 1 / 16 with the frozen stage-1 threshold
  (1,174 / 8 / 38 without it); native false answers over six sets 33 (was 55).
- paper_tables.md (D3, D4): STD on MulRan Sejong has rows (map in 5 shards, 967 / 468 / 292, c 0 of 2,146) in
  "Missing rows" and tables 1-2, 3 (bound from these counts), 4a (R100 0.0); cells of 4b, 5, 7 "not computed".
  Section 12: 243 of 268 NCLT near answers within 2 m, 25 at 2-15 m.
- boreas_rt.md (D5, D6): short road opposite at 5-15 m 65.8 % (was 62.7 %); short-road false answer 16.4 m (was
  16.5 m).
- baseline_mapclosures.md 5.1 (D7): out-of-map city queries, same data 0 of 10,066, native 0 of 2,204 (2 drives).
- outram_protocol.md 6 (D9): KAIST01-03 are test sequences of our MulRan loop-closure set, not development data.
- final_design_f.md: section 5, single-scan F removes 10 false answers (was 11; split and price unchanged); section 6,
  two readings: stored odometry F removes 17 of 20, A odometry 14 of 20; section 7, the car test sets hold no
  development drive (development numbers from the audit's separate drives); new section 7a "Sensitivity of the level
  of F" (critique_checks.md check 1).
- fp_audit.md 10.1: loop 2025-08-06 near answers with a bad window 110 of 1,160 counts both directions; same
  direction 110 of 1,156.
- tail_diagnostics.md 2 and calibration.md 1: the accumulated pool (30,403 / the two accumulated car lines) holds car
  lines only; city route > 200 m accumulated added (6 / 5 / 0 of 10,066; final_design_f.md 4).
- Not applied here: D8 (facts_round2.md) and the kb/results parts of D2, D3, D4, D9 live in the paper repository
  `/home/leonard/latex/hough_pr`, not in this repository. D10 needs no change.

## 2026-12-25 — Road Trip baselines with the same joined scans as our accumulated query (details in [boreas_rt_baselines_same.md](boreas_rt_baselines_same.md))

- BEVPlace++, EgoNN, Scan Context unchanged on joined clouds (query scan plus one earlier scan per 10 m back to 60 m,
  odometry A; map entries with the same window on the truth poses): 73,664 queries on 6 of 7 routes beside ours with
  A odometry. Not run: farm loop, freeway drive 2025-08-13-11-52, two farm-control drives (lab NAS too slow); loop
  2025-08-06 drives -11-32 and -12-20 pending (no A odometry).
- Threshold A (4 Glen Shields development drives, joined): 57 / 14 / 0.7754, written before the other routes.
- Same direction: ours 88.2% / 5 wrong; EgoNN A 90.5% / 981; BEVPlace++ A 79.8% / 157, oracle 79.3% / 0. Opposite:
  ours 99.5% / 0, best baseline 74.7% / 635.
- No change to `tuplehash` or the engine. Code `scripts/boreas/rt_baselines_same/` (BEVPlace++ map merged with
  memory-mapped local descriptors, same answers on 30 checked queries).


## 2026-12-25 — run time of the engine and of the odometry (branch exp/runtime-engine; details in [runtime_engine.md](runtime_engine.md))

- Engine changes, all with the same answers (regression of the final design on c236c30d: 1,382 rows, 0 differences;
  300 queries x 3 sets x single / accumulated equal to the unchanged engine): speed options `regroup_f32`,
  `fit_once`, `lm_counts`, `views_one_wait` on in `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car` (E1); host fixes
  (one memory-statistics call, raw stream test, no pageable copy in the lookup, `lmrules.poses`) (E1h); `pool_pick`:
  the kept pooled pair per (group, query object) in one pass, read by `group_pool` and `group_solve3` (E2);
  `s2_choose` on one warp (E3); `s2_members_r` reads the bin keys of the one fit of `s2_bins2` (E4); unique matches
  in `group_solve3`, `shift_counts` and `lm_unique` in O(n) with a scratch hash table and atomicMin (E5). No value,
  threshold or rule changed; `tuplehash` not touched.
- Wall time per query after the front-end (median): single scan 4.85 -> 2.81 ms (k13), 9.73 -> 5.17 ms (100 km);
  accumulated 10.79 -> 5.66 ms, 25.02 -> 12.67 ms.
- Odometry: variant `ds0.5_it30_sk3c` chosen on the development sets (frozen in
  scripts/runtime_engine/odo_choice.json before the locked check); not yet wired into the producer of the rel files.

## 2026-12-25 — run time of the query front-end (details in [runtime_frontend.md](runtime_frontend.md))

- Branch `exp/runtime-frontend` (not on `devel`). Front-end only: `landmarks/objects_topview.py`,
  `landmarks/frontend_cuda.py`, new `landmarks/topview_exact.py`. No change to `tuplehash`, the engine, the vote or
  lookup kernels, the odometry, or any stored value (extractor kinds and values unchanged, so cache and engine keys
  stay).
- NCLT `objects_topview` runs its objects with `FrontendCuda` on the GPU; 3 x 3 peaks only above the threshold;
  radius suppression always with the pair query; blur, Harris and peaks on the GPU with kernels that repeat the float
  operations of the installed OpenCV (5.0.0.93, x86-64) bit for bit; self-check once per process, else the OpenCV
  step on the host (option `host_corners`).
- Landmarks bit-identical to `devel` on 600 scans (KITTI 13, NCLT 2012-05-26, MulRan Riverside03); regression of the
  clean-up 1,382 rows, 0 differences. Front-end 1.5-1.7 ms per scan (was 4.3-4.7 ms; NCLT 35 ms); full query KITTI
  9.2 to 6.6 ms, NCLT 44.1 to 8.6 ms, MulRan 9.4 to 7.1 ms (exclusive GPU lock, load 8-10 of 16).

## 2026-12-25 — recall study (docs/recall_study.md, branch exp/recall)

- Loss classes of every development query of the final design and decision-side, query-side and second-look
  variants. Scripts `scripts/recall/` (re-runs with all 50 hypotheses recorded, offline decisions). No change to
  `src/`, `tuplehash` or the engine; variants are options of the scripts only.
- Chosen on development data (frozen 2026-12-25 07:42, `data/work/demos/recall/choice.json`): free variant "G waived
  when F >= 6.25" (+54 found, 0 false); second look "accumulated query when the single scan is refused" (+2,204 found
  on four re-run sets, 0 wrong and 0 control answers; hard false answers on NCLT 11 to 34, mostly inside the 60 m
  window). No locked run.

## 2026-12-26 — evaluation documents of the night of 2026-12-25 (no change to `tuplehash` or the engine)

- Checks with their own documents: hard out-of-map queries on the city route
  ([proof/hard_city_route.md](proof/hard_city_route.md)), de-skew source ([proof/deskew_check.md](proof/deskew_check.md)),
  dense check of the false answers ([proof/dense_check.md](proof/dense_check.md)), forests and the map-size study with F
  ([proof/f_forests_scale.md](proof/f_forests_scale.md)), loop closure with block maps from odometry poses
  ([proof/lc_odometry_maps.md](proof/lc_odometry_maps.md)), corrected truth on MulRan across sessions, three sequences
  ([proof/truth_corrected.md](proof/truth_corrected.md)).
- Loop 2025-08-06 on 6 of 6 drives (A odometry of drives -11-32 and -12-20 complete): accumulated rows in
  [final_design_f.md](final_design_f.md) section 5; joined-scan baselines in
  [boreas_rt_baselines_same.md](boreas_rt_baselines_same.md) (BEVPlace++ and EgoNN maps of the route built again: the
  cached map files of every route were gone on 2026-12-25, cause unknown).
- Accumulated rows with repair A ([final_design_f.md](final_design_f.md) section 8): KITTI, NCLT and MulRan across
  sessions done; MulRan loop closure and Sejong running. NCLT found 22,105 to 23,638 (two tests), no wrong answer, no
  control answer.
- Evaluation code only: `scripts/final_f/ff_table.py odoa` (frames with no row run again are left out; rows of a map
  without a third-test file that the two tests refuse stay refused), `scripts/proof/truth_score.py` (stored pose as
  list or JSON string).
- MulRan loop closure and Sejong with repair A done ([final_design_f.md](final_design_f.md) section 8): MulRan loop
  closure found 10,057 to 10,105 (two tests) and 10,035 to 10,081 (+ F); Sejong 10,413 to 10,710 and 10,402 to 10,698;
  no wrong answer. `ff_table.py odoa`: Sejong case added (checked on the stored outputs), MulRan loop-closure controls
  no longer counted twice in `not_run`.

## 2026-12-26 — evaluation documents of the day (morning wave and review analyses)

No engine change and no `tuplehash` change; evaluation code only. Every document reproduces the stored rows it uses.

- Run time with the third test F ([proof/runtime_f.md](proof/runtime_f.md), `scripts/proof/runtime_f.py`): F costs
  0.03-0.09 ms per query; 19,384 timed calls equal the stored rows.
- Fall-off with the distance to the map drive on the final design ([proof/falloff_f.md](proof/falloff_f.md),
  `scripts/proof/falloff_f.py`): stored tables reproduced (128 cells).
- Control queries with repair A ([final_design_f.md](final_design_f.md) section 8; `ff.py queries --controls`,
  `ff_table.py ctlcheck`): 0 control answers on all six car sets.
- Dense check, second run ([proof/dense_check.md](proof/dense_check.md) sections 8-10): held-out sample, the frozen
  rule rejects 15 of 1,128 found answers; not valid with the whole accumulated window.
- MulRan loop closure on odometry maps with repair A ([proof/lc_odometry_maps.md](proof/lc_odometry_maps.md),
  `lc_odo.py --odo A`): all false answers on DCC03; controls 0 of 2,145.
- Analyses asked for by the simulated review of the paper outline (stored rows only):
  [proof/classes_and_scoring.md](proof/classes_and_scoring.md) (error bands, near counted as false, planar scoring),
  [proof/intervals_and_negatives.md](proof/intervals_and_negatives.md) (block bootstrap; the pool of 70,122 decisions
  holds 41,588 distinct scans), [proof/rule_gain_final.md](proof/rule_gain_final.md) (map rule against fixed pairs,
  rank form and thinned views).
- Tilt test M12 ([proof/tilt_test.md](proof/tilt_test.md), `scripts/proof/tilt_test.py`): the tilt is applied to the
  input by a wrapper; development data only (NCLT 2012-05-26, MulRan Riverside03).
- Joint-map statistics of the map-size study (M23, [proof/scale_statistics.md](proof/scale_statistics.md),
  `scripts/proof/scale_stats.py`): stored outputs decided again with the statistics of the whole joint map and of the
  answered part; answered part: 1 false answer in 15,000 test queries with two tests, 0 with F.
- Type label ([proof/no_type.md](proof/no_type.md), `scripts/proof/no_type.py`): one label for every landmark by a
  wrapper on the input, maps and statistics built again; development data.
- Sensitivity of 24 engine values, one at a time ([proof/sensitivity.md](proof/sensitivity.md),
  `scripts/proof/sensitivity.py`), development data; no default changed. Found on the way, not fixed: the parameter
  `lmrule.perturb` is not passed on by `ours_gpu._decide_lm` (set as a module constant for the sweep).
- Hard out-of-map check with stretches cut out of the map ([proof/cut_map.md](proof/cut_map.md),
  `scripts/proof/cut_map.py`): NCLT and the Road Trip city route; single scan 0 false answers in 19,707 rows.

## 2026-12-26 (evening) — held-out test prepared; no engine change

- Held-out set chosen by the user: HeLiPR Town01 (map) and Town02 (queries), Ouster OS2-128 only.
- Protocol version 1 committed before any HeLiPR scan or truth file was read
  ([proof/heldout_protocol.md](proof/heldout_protocol.md), commit `35916a04`): car row `ours_uf_car` unchanged, frozen
  paths, one run, every repeat logged in its section 10.
- Data goes to the NAS folder `/mnt/ugnas/Datasets/helipr/` (user: download right to the NAS, at most 3 connections).
  The Drive refused anonymous downloads from about 19:05 to 20:30; download started at 20:32 (2 connections).
- T9, deleted with the user's word (finished runs only, results kept): `f_forests_scale`, `verify_branches`,
  `truth_fix/cache`; free space 57 GB to 101 GB. The corrected truth (`truth_fix/truth`, `reg`, `plan.json`) stays.

## 2026-12-27 — held-out chain hardened, recount, four studies; no change to `tuplehash` or the engine

`src/` is equal to the protocol commit 35916a04 (empty diff). Documents and scripts only.

- **Held-out test (HeLiPR Town01 -> Town02), prepared on the sample only; no Town file read, nothing scored.**
  Loader, truth check, evaluator and chain: [proof/heldout_loader.md](proof/heldout_loader.md) (e97efef4, 717cbb44).
  Truth rotation of the sample has a mirrored pitch: [proof/heldout_orient.md](proof/heldout_orient.md) (db9352f3,
  6c459797); loader option `HELIPR_ORIENT`, default `off` (bit-equal). Red-team review:
  [proof/heldout_redteam.md](proof/heldout_redteam.md) (c99efa03). Engineering fixes and a full dry run of every method
  on the sample (row gate passes, 54 row files): 5d801520, 548b8a13, c38f9f55, c48f12a5, d99f88ea; frozen-path diff
  against 35916a04 adds data-set entries only. Open: the protocol log entry (author), the Town archives.
- **Independent recount** of five documents with separate scoring code: [proof/recheck_20261227.md](proof/recheck_20261227.md)
  (cfad2cf6); about 5,300 values equal; two text lines corrected (3826bc01).
- **Inventory of never-opened sequences:** [proof/heldout_inventory.md](proof/heldout_inventory.md) (12f719bf).
- **Maps from keyframe poses with errors:** [proof/pose_error_map.md](proof/pose_error_map.md) (e77fe257). Pitch costs
  far more than roll; open drift makes the map statistics refuse everything; 0 control answers in every model.
- **Proposals on branches, none adopted:**
  - `exp/count-radius` (9b2b18aa), `docs/proof/count_radius.md`: keep the count check radius 0.3 m. The branch also
    holds a fix of the `lmrule.perturb` pass-through (600 / 600 default rows equal); not on `devel`.
  - `exp/reversed-road` (afe74e13), `docs/proof/reversed_road.md`: twin test B exists; gain only in perturbed runs of
    one road; not adopted.
  - `exp/acc-rule` (f3e54891), `docs/proof/acc_rule.md`: keep the map rule for the accumulated query; the union form
    (single scan first, accumulated query where it refuses) is an option that needs no engine run.

## 2026-12-29 — run-time series on `devel` (branch merge/runtime; details in [proof/branches_verification.md](proof/branches_verification.md) section 12)

- The 12 commits of `verify/runtime-both` replayed on `devel` cb42d3f9: engine changes E1-E5 (speed options on,
  `pool_pick`, `s2_choose` on one warp, `s2_members_r` reads the keys of the one fit, unique matches in O(n)) and the
  front-end changes (NCLT objects on the GPU, peaks above the threshold only, pair suppression, the OpenCV-exact
  corner step on the GPU), plus the `td` -> `tdist` fix. No value, threshold or rule changed; `tuplehash` not touched.
- Same answers as `devel` with F and repair A: regression 1,382 rows, 0 differ; equality sets 1,206 rows (36,366
  values, `lm_obj` of F included), 0 differ; 3,238 landmark files byte-equal (GPU and forced host corner step).
  Tests: 552 passed, 7 skipped.
- Times (quiet machine, RTX 5090, median ms, devel -> merge/runtime): full single-scan query KITTI 13 7.89 -> 4.30,
  100 km map 10.47 -> 6.64, NCLT 39.70 -> 5.10; after the front-end, accumulated query 9.22 -> 5.07 (k13),
  23.08 -> 11.63 (100 km), 18.29 -> 8.96 (NCLT). Odometry 3 threads: repair A 44.1 ms per scan, chosen variant
  8.4 ms (not wired in yet). `scripts/runtime_frontend/chain_time.py` gained `--map kitti_j100`.

## 2026-12-29 — level of the third test F from the map (branch `exp/f-from-map`); no engine change; study on stored development rows

[proof/f_from_map.md](proof/f_from_map.md), `scripts/proof/f_from_map.py`. Development data only; no test-set row
opened; no engine run, no map-only step run (every view file with the object count of the development maps is
stored). Variants in addition to S >= 3 and G >= 3: V0 none, V1 F >= 3, V2 F >= 3.7 (reproduces the stored rows), V3
Fc >= 3 (tail model fitted per map to F of the map's views; one eps for all three tests), V4 O >= 3.
- Development totals, single scan (found / wrong; found lost): V0 37,866 / 10, V1 37,777 / 2 (89), V2 37,479 / 0
  (387), V3 37,730 / 2 (136), V4 30,065 / 0 (7,801). Road Trip accumulated (A): V0 26,557 / 5, V1 1 wrong, V2 and V3
  0 wrong (1 found lost), V4 0 wrong (65). Control answers 0 everywhere.
- V3's level of F per map: 2.54-4.07 (answering maps 2.90-4.24). V3 keeps city route 2024-12-03-13-13 / 861 and
  / 863 (F 3.40, 3.35 against the level 3.28). Fc >= 3 passes 40 of 24,220 views (1.7e-3; 2.5-4 times eps on the
  three large maps).
- Car development accumulated rows: no object count stored; V0 only. Not adopted; the choice is the user's.

## 2026-12-29 — calibrated third test is the design (branch `feat/f-calibrated`); engine change: decision only

User decision of 2026-12-29 after [proof/f_from_map.md](proof/f_from_map.md): the third test takes its level from
the map like S and G (variant V3). Answer iff S >= 3, G >= 3 and Fc >= 3; Fc = -log10 P_F(F), P_F = the tail model of
`map_statistics` fitted per map to F of the map's own views at their wrong pick; one eps = 1e-3 for all three tests.
Why: no hand-set constant (the level 3.7 was the largest development false answer plus 0.3).
- `core/map_statistics.py`: `f_tail`; `object_tail` carries the tail of F (key `f`); `decide_f` returns S, G, O, F,
  Fc and the answer; `row_score` = min(S, G, Fc) for precision-recall sweeps; `LEVEL_F` removed (scripts that
  reproduce old rows keep `LEVEL_F_HANDSET = 3.7`). S, G, O, F, the count check, lookup, vote and map-only step
  unchanged; `tuplehash` not touched. Stored map-only files stay usable: the tail of F is fitted at load time from the
  stored per-view values.
- Callers carry F and Fc: `map_null.decide_rows` (score `sc` = min(S, G, Fc)), `ff_rt.py`, `ff_table.py`,
  `farm_check/farm_run.decide3`, `rt.py`; record scripts adapted to the six return values.
- Checks: engine decision = V3 of the study on all 116,900 development rows (0 differ; single scan 37,730 found / 2
  false, Road Trip accumulated 26,556 / 0; `scripts/proof/f_calibrated_check.py`); regression 1,382 rows against
  `mr29_mr`, 0 differ (two-test rows, no answer flag changes); tests 555 passed, 7 skipped.
  [final_design_f.md](final_design_f.md) section 10.

## 2026-12-29 — numbers of the final design with the calibrated third test (branch `feat/f-calibrated`); no run

[proof/final_calibrated.md](proof/final_calibrated.md), `scripts/proof/final_calibrated.py`. Stored rows only, one
computation with the decided variant; binary scoring (TP within 2 m and 5 deg, every other answer FP, wrong place
above 15 m; control and out-of-map answers FP at a wrong place); corrected truth on DCC02, Riverside02, Sejong02.
Six car sets, corrected truth, TP / FP / wrong place: single scan 53,473 / 594 / 0, accumulated (repair A) 58,323 /
1,649 / 0, union 61,141 / 1,031 / 0; control answers 0. Old design (F >= 3.7) reproduces the stored rows exactly;
DCC03 / 2795 (old design's one wrong place) is refused by Fc. Locked Road Trip routes: 0 wrong place in every row.
Forests unchanged. Every stored baseline row has 4-765 wrong-place answers over the six sets.
- Correction (same day): the corrected truth of Riverside02 had also been applied to the Riverside02 queries of MulRan
  loop closure (map = earlier part of the same drive); now only on MulRan across sessions and Sejong. Baselines gain
  TP (BEVPlace++ 47,207 -> 47,740); totals equal classes_and_scoring.md section 5. Rows of ours unchanged.

## 2026-12-29 — truth check by scan registration, NCLT and Road Trip summer loops; no engine change

Branch `exp/truth-check` (from `devel` a638cd42); documents and scripts only, `src/` and `tuplehash` not touched; no
method run, no stored row changed. Report: [proof/truth_check_nclt_rt.md](proof/truth_check_nclt_rt.md).

- Procedure of [proof/truth_corrected.md](proof/truth_corrected.md) (two starts from the stored truth, three-stage
  GICP, same quality test); changed: ground rule of the grid search (0.7 m above the ground of the scan), fitness and
  inlier RMSE also at our answer and at BEVPlace++'s; seeded samples. MulRan control: same corrected truth to 0.000 m.
- NCLT (1,521 queries, 84.2% corrected): the stored rotation is off, not our pose; 233 of the 268 answers of ours
  outside tolerance are inside tolerance of the registered pose (with F 223 of 250). Drive 2012-11-16: yaw offset
  follows the turn rate, a time offset of 0.31 s between scan and stored pose.
- Road Trip loops 2025-07-18 and 2025-08-06 (900 queries each, 99.3% corrected): truth off by about 2 m in height and
  1 m horizontally on stretches of single drives (on 4 stretches the map drive); all 1,196 corrected sampled answers
  outside tolerance move inside. Full correction (20,747 queries, about 31 CPU-hours) stopped after 2,150 queries;
  no corrected truth files written.

## 2026-12-29 — Spires loaders and scripts; no engine change (branch `exp/spires-final`)

- New: `scripts/spires/final_spires.py` (map-only step on the TLS map, query runs of the final design `ours_uf_car`
  with the cached hand-held landmarks of front-end C, full-chain timing), `final_spires_eval.py` (decision S, G, Fc
  applied offline, scoring of 2026-12-29, stored baselines scored again, diagnosis), `final_chain.sh`.
- No change to `src/`, to `tuplehash` or to the engine. The calibrated third test (Fc >= 3) is applied offline to
  the engine outputs (s, g, o); reference `MapStat` / `decide` of `exp/f-from-map:scripts/proof/f_from_map.py`.
- Design decision flagged: the accumulated map views of a TLS map come from a virtual walk on the viewpoint grid
  (the TLS map has no drive order). Results: [spires_final.md](spires_final.md).

## 2026-12-29 — Spires front-end study; no engine change (branch `exp/spires-frontend`)

- Goal: more true positives for the hand-held LiDAR against the TLS map with zero false answers. Details and all
  rows: [spires_frontend.md](spires_frontend.md).
- Final candidate `mb_g3o23sv` (`scripts/spires/fe_run.py`): front-end C unchanged, levelled by the vertical from
  the planes of the submap (`landmarks/scene_gravity.py`, no IMU levelling); TLS map from a 3 m viewpoint grid,
  merge radius 0.3 m, objects in >= 2 views, corners in >= 3 views.
- Single view, TP / FP / wrong place (control answers 0 everywhere): tuning 809 / 1 / 0 -> 907 / 0 / 0; validation
  551 / 0 / 0 -> 681 / 0 / 0 (BEVPlace++ fine-tuned 601 / 41 / 5); Bodleian, scored once, 154 / 0 / 0 ->
  177 / 0 / 0 (BEVPlace++ fine-tuned 260 / 7 / 0).
- Negative results: plane-pair edges and 3D clusters (418 to 646 TP on tuning against 809); map views rendered
  with a sensor model; a floor plane for the landmark height (+10 TP, inside the spread).
- No change to `src/ellipse_recog/core`, the GPU kernels, `tuplehash`, the key, the vote, the count check or the
  decision. Regression `regress.py` (KITTI, NCLT, forest; 1,382 rows): 0 differences against `mr29_mr`.
- Round 2 (2026-12-30, tuning only for choices): indoors the limit is the map coverage, not the key or the list of
  hypotheses. Candidate `im_v2` adds viewpoints under cover to the TLS map (`scripts/spires/fe_indoormap.py`):
  validation 681 / 0 / 0 -> 717 / 0 / 0, indoor 132 -> 195, outdoor 549 -> 522; not scored at Bodleian. Objects
  after plane removal (`landmarks/plane_objects.py`): more repeatable objects, worse end to end (755 to 867 TP on
  tuning against 907). Engine values as a diagnostic through script options only: none helps Spires and is neutral
  on KITTI 13, NCLT and Riverside03; no default changed. Two maps per site: +88 to +109 TP on tuning, 1 control
  answer in 1 of 3 seeds; not adopted.

## 2026-12-30 — side tables recounted with the final decision; no run

[proof/fc_recount.md](proof/fc_recount.md), `scripts/proof/fc_recount.py`. Stored rows only (review of the paper
draft: several tables still used two tests or F >= 3.7). Method check: 10 of 10 rows of final_calibrated.md equal;
in every recounted table the earlier decision reproduces the published cells. Results with S, G, Fc >= 3, TP / FP /
wrong place:
- Map size, own-map thresholds: no wrong place at any size (NCLT +5 to +11 TPs). Thresholds of the answered part:
  1 wrong place in 15,000 test queries (NCLT at 1,000 km, 40 m, Fc 3.23; refused by F >= 3.7).
- Maps from odometry poses: KITTI earlier scans 1 -> 3 wrong place.
- Earlier scans with the stored odometry (the odometry of the baselines' same-scans rows), six sets, corrected truth:
  56,267 / 2,059 / 0 (repair A: 58,323 / 1,649 / 0).
- Negative queries: car out of the map 1 -> 0, hard car queries 5 -> 3; city route beyond 200 m 0 -> 2, hard
  city-route queries 3 -> 5, one cut-map answer returns.
- Sensitivity, type label, tilt, pose errors recounted; Riverside03 with earlier scans loses TPs (249 -> 198).
- Not possible from stored rows: first key ablation (no object count stored).

## 2026-12-30 — stored rows scored with the full corrected truth (Road Trip summer loops); no engine change

Branch `exp/rescore-truth` (exp/truth-check rebased onto devel 57872985). Report: [proof/final_rescored.md](proof/final_rescored.md),
script `scripts/proof/final_rescored.py` (imports final_calibrated.py; its numbers unchanged). No method ran.

- Corrected truth of the full chain (rt_l0718: 11,142 of 11,189 ok; rt_l0806: 9,474 of 9,558), joined on drive and
  time stamp, 0 unmatched queries for every row. Stored-truth counts equal final_calibrated.md.
- Ours single scan, loop 2025-07-18: 9,105 / 1,403 -> 10,494 / 14 (TP / FP; the 14 on queries without a corrected
  truth); loop 2025-08-06 same direction 8,311 / 1,153 -> 9,461 / 3; 0 at a wrong place. BEVPlace++ 9,448 -> 11,100
  and 7,717 -> 8,752 TP, EgoNN 9,458 -> 11,113 and 8,299 -> 9,446. No TP count falls.
- The Road Trip rows with earlier scans (repair A) hold no answer pose: bounded by the triangle inequality (TP as a
  range); the union is nearly decided (10,664-10,868 and 9,487-9,504 TP).
- truth_check_nclt_rt.md section 6 rewritten for the full corrections of both loops.
- Same day: the Road Trip earlier-scans rows were run again with the answer pose (`scripts/final_f/chain_rt_pose.sh`,
  `ff_rt.py acc` now writes `est`; same maps, statistics, A odometry; devel design). 0 of 20,747 rows differ from the
  stored rows (answers, S, G, F, Fc, te, re). Exact counts replace the bounds: earlier scans 9,347 / 1,506 -> 10,839 /
  14 and 8,302 / 1,201 -> 9,473 / 30; union 9,355 / 1,527 -> 10,868 / 14 and 8,347 / 1,161 -> 9,501 / 7.
- NCLT (same day, chain ended 03:56): six truth files, 24,347 of 27,970 queries corrected (87.0%), joined on session
  and frame, 0 unmatched, every answer with a pose; stored-truth counts equal final_calibrated.md (19 rows). Ours
  single scan 20,689 / 264 -> 20,904 / 49 (203 of 231 FP -> TP on 2012-11-16); union 24,428 / 653 -> 24,750 / 331.
  Six car sets: single 53,473 / 594 -> 53,688 / 379, earlier scans 58,323 / 1,649 -> 58,763 / 1,209, union
  61,141 / 1,031 -> 61,463 / 709, 0 wrong place. TP falls only for ImLPR (913 -> 885) and SegMap same scans
  (15 -> 14); TP -> FP answers are mostly near the 5 deg limit. truth_check_nclt_rt.md section 6.3 added.

## 2026-12-30 — key ablation with the final design and an astrometry quad (ablation code only; no engine change)

- Branch `exp/key-ablation-final`; [key_ablation_final.md](key_ablation_final.md). Seven keys (pair, triple with 3 and
  5 numbers, sorted sides, 8-number quad, astrometry quad with and without span) on the development sets k13, n0526,
  r03; decision S >= 3, G >= 3, Fc >= 3 applied offline with the reference of exp/f-from-map; map statistics per key.
- Code: `scripts/key_ablation_final/`; additive changes in `scripts/key_ablation/` (astrometry keys, object count,
  read-only stored caches). `src/` and `tuplehash` unchanged.
- Key 3 on the ablation path gives the engine's decisions on every query (count differences on the 100 km map only).
- Result: key 3 has the most true positives on every set and map and no false answer; key 5 gives 2 and key 2 gives 3 control answers on n0526; the astrometry quad falls to 112 / 46 (no scale) and 393 / 424 (with span) at 100 km.

## 2026-12-30 — Spires scoring script on the calibrated design (integration of `exp/spires-frontend`)

- `scripts/spires/final_spires_eval.py` read `core.map_statistics.LEVEL_F`, removed in 693fba10; it now keeps the old
  level 3.7 as the local constant `LEVEL_F_HANDSET` (only for the old-design column). No change under `src/`.
- Check: reference row of spires_frontend.md section 5 (front-end C, stored map builder) run again from the
  integration branch on the tuning sites: 809 / 1 / 0 (TP / FP / wrong place), 0 of 2,588 control answers; all 3,882
  rows equal to the stored run except the time columns. Car and forest regression (1,382 rows): 0 differences.

## 2026-12-30 — correction of final_calibrated.md: baselines on the farm drives against the freeway map; no run

- [proof/final_calibrated.md](proof/final_calibrated.md) section 4 counted every baseline answer of the three farm
  drives on the freeway map as an FP at a wrong place. Only the queries more than 200 m from the freeway map are
  control queries (5,447 of 5,755); the others lie on the shared road. `scripts/proof/final_calibrated.py rtbase` now
  scores these drives like the city route (TP within 2 m and 5 deg; every answer to a control query an FP at a wrong
  place). Recomputed from the stored rows on the CPU; only these six rows change.
- Both directions, TP / FP / wrong place, before -> after: BEVPlace++ 0 / 65 / 65 -> 65 / 0 / 0; EgoNN 0 / 170 / 170
  -> 76 / 94 / 94; Scan Context 0 / 61 / 61 -> 44 / 17 / 7. Equal to boreas_rt_baselines.md section 7, rows "Farm
  control (freeway map)". Document section 8 holds the note; the stored T9 outputs are from before the correction.

## 2026-12-30 — engine: the assignment gate of the count check removed (branch `exp/engine-final`)

User decision of 2026-12-30: a part of the method that has no effect is removed. The count check assigned each query
landmark to its nearest map landmark of the same type within a gate of 1.5 m (`lmrule.gate`). Read from the code:
test 2 counts only assigned offsets within the count radius 0.3 m; a query landmark that counts has its nearest map
landmark within 0.3 m, and every query landmark that could take that map landmark from it is closer, so also within
0.3 m. So the counts c3 and c3_obj, hence S, G, O, F and Fc, are the same for every gate of at least 0.3 m. In the
rules `llr` and `lookalike` (not in the final design; Spires and NCLT-scanner configurations) the gate is an identity
only above 3 sigma of the type (at most 1.23 m in every stored configuration), so the claim "any gate >= 0.3 m" does
not hold there.
- `core/lmrules.py`: `gate` removed from the parameters (a configuration that sets it raises); new `reach(o)`: the
  largest offset the rule reads (test 2: `radius`; llr and lookalike: 3 x the largest sigma of the types, look-alike
  statistics included). `gpu/lmrule_kernels.py`: `LmGrid(xyz, tag, reach, rho)`: nearest map landmark within `reach`;
  cells of rho / 2 = 1.5 m (a bucket size only, the same cells as before). Callers: `methods/ours_gpu.py`,
  `scripts/key_ablation/engine.py`, `scripts/lamaria/ours.py` and `configs/lamaria/ours.toml` (gate removed);
  `scripts/proof/sensitivity.py` (variant `lm_gate` removed); `docs/runtime_cuda.md` 9.2. Frozen documents
  (`docs/proof/heldout_protocol.md`, older results) keep the old text. `tuplehash` not touched.
- Check: regression of the final design (`data/work/cleanup/regress.py`, development data: KITTI 13, NCLT
  2012-05-26, Wild-Places Venman) 1,382 rows against the untouched branch (tag `ef30_base`, itself 0 differences
  against `fcal29_feat`): 0 differences, largest numeric difference 0 (every pose, score and count bit-equal).
  New test `tests/test_lmrules.py::test_reach_is_the_count_radius` (counts equal for reach 0.3, 0.5, 1.5, 2.9 m).
  Tests: 556 passed, 7 skipped.

## 2026-12-30 — engine: a query with more than 2,144 landmarks (branch `exp/engine-final`)

Defect found by the method review (`kb/review/method_facts_2026-12-30.md`, defect 1): a single scan with more than
2,144 landmarks raised ValueError. Cause: the per-group arrays of the group kernels of the triples live in dynamic
shared memory, at most 44 KB per block: `group_solve3` 21 bytes per query landmark (query index, map index, map
object, packed distance key, flag; limit 2,144), `group_pool` 13 bytes (limit 3,464), `shift_counts` 12 bytes (limit
3,754). Single scans have no landmark cap; only the query with earlier scans stops at 2,000.
- Fix (`gpu/kernels_tri.py`, `gpu/cuda/triples.cu`): `block_scratch` puts the same arrays in a global buffer of
  blocks x bytes per block when they do not fit in shared memory; the kernels take the buffer as their last
  arguments (null = shared memory, as before). Same code, same order of operations: the same results; slower only
  above the old limits. The one limit left is 8,191 query landmarks (13-bit query field of the pooled-pair keys,
  `gpu/limits.py`); `kernels_tri.pool` now raises a clear ValueError above it, before any work (was an assert at
  65,536 and a late error in `best`). `docs/scale_limits.md` section 1 updated.
- Check: regression 1,382 rows against `ef30_base`: 0 differences, largest numeric difference 0 (these queries hold fewer than 2,144 landmarks: the shared-memory path); the same regression with every group kernel forced to
  global memory (`SHARED_MAX = 0`, KITTI 13 and NCLT parts, 844 rows): 0 differences, largest numeric difference 0. New tests
  `tests/test_large_query.py`: a 4,127-landmark query (raised ValueError in `group_pool` before; now equal to the
  PyTorch engine in count, votes and pose of every group, and `shift_counts` equal to the engine's count function),
  bit-equal outputs of the global-memory path on queries that fit in shared memory, the clear error at 8,192
  landmarks. Tests: 559 passed, 7 skipped.

## 2026-12-30 — engine: map entries that no query reads are not stored (branch `exp/engine-final`)

Method review, defect 2: with the read cap `cell_cap` = 256 a sub-cell with n > 256 entries is read at the entries
floor(i n / 256), i < 256 (`cuda/lookup_inplace.cu`), the same for every query (the choice depends on n only, not on
the probe; the twin test reads the same entry); the other n - 256 entries stayed in GPU memory and were never read.
- `gpu/backend_tri.py`: `PRUNE_UNREAD = True`: a sub-cell layout loaded from the engine cache with a read cap and
  none of the options that read past it is the quota layout of `layout_cache.build_layout_quota` (mode `even`,
  docs/scale_lookup.md section 12): only the read entries, in the same order; the lookup then reads every stored
  entry. A query that would read other entries (another `cell_cap`, `cell_skip`, `bucket_budget`, directions,
  attribute keys, or the reference path `run`) raises ValueError. The choice depends on the sub-cell's full count:
  the full tuple cache stays on disk and a map that grows or is joined is laid out again from it (a pruned layout
  cannot be extended in place). No configuration change; `tuplehash` not touched.
- GPU memory of the lookup table (`InplaceGrid.nbytes`: map triples, float32 descriptors, cell tables, reference
  rows; `scripts/proof/prune_memory.py`), development maps, configuration `ours_uf_car`:

  | map | entries before | entries after | table before | table after | GPU allocated after load, before / after |
  |---|---|---|---|---|---|
  | KITTI 13 own map (1.2 km) | 1,076,349 | 974,939 (90.6%) | 43.0 MB | 39.4 MB | 45.6 / 42.8 MB |
  | KITTI 13 joint map, 100 km (`ours_u_k13_all_100`) | 85,304,291 | 34,478,055 (40.4%) | 3.11 GB | 1.28 GB | 3.20 / 1.37 GB |

  The 100 km map is the largest development map that loads within the 4 GB GPU share of the method; the 300 km map
  (13 GB before) does not. The share kept falls with map size (docs/scale_lookup.md section 12.1: 28% at 300 km).
- Check: regression 1,382 rows against `ef30_base` (the KITTI 13 and NCLT own maps load the pruned layout): 0
  differences, largest numeric difference 0. New test `tests/test_gpu_scale.py::test_unread_entries_not_stored`
  (read caps 3 and 7: fewer entries, every group of three queries bit-equal, another cap and `run` raise). Tests:
  561 passed, 7 skipped.

## 2026-12-30 — engine: the decision of the final design and the union rule inside the engine (branch `exp/engine-final`)

User decision of 2026-12-30: "move the decisions into the engine, not as a separate script". Until now `localize`
returned the hypothesis with the count-check values (lm_score, lm_pick, lm_margin, lm_obj) and scripts decided
afterwards (S, G, Fc >= 3 from the map statistics; union only as an evaluation row).
- `core/map_statistics.py`: `MapStatistics` (per-view b, l, o of the map-only step and the tail models P_b, P_l,
  P_o, P_F; `from_views`, `from_view_file`, `save` / `load` as `map_statistics.npz` (single scan) and
  `map_statistics_earlier.npz` (earlier scans) in the map folder; `min_views` 20 / 100); `decide_many` / `decide`:
  answer or refusal with S, G, O, F, Fc, score min(S, G, Fc) and the reason (answer, refused, no hypothesis, few
  views); it calls `decide_f`, so the numbers are those of the scripts. `engine_values` (s, g, o from the count check),
  `union_decision` (single scan first; earlier scans only where the single scan refuses).
- `methods/ours_gpu.py`: the statistics are read at map load from the map folder (or `set_map_statistics`); with them
  every query carries `debug['decision']` (mode single or earlier) and the estimate is the answer (pose, score min(S,
  G, Fc)) or a refusal (no pose; `debug['hypothesis_T']` and the scores stay for precision-recall sweeps). Without
  them `localize` is unchanged. `localize_earlier(frame, earlier)`: the query with earlier scans (the join of
  `lc.Accum`: objects and the 64 strongest corners of each earlier scan, at most 2,000 landmarks) inside the engine;
  `localize_union(frame, earlier)`: the rule of the union row. Ground truth never reaches these functions (the
  earlier scans come with odometry poses).
- Who writes the statistics files: not yet the map-only step (`map_null.run_views` writes its view file as before);
  `MapStatistics.from_view_file(view_file, window).save(map_folder / MapStatistics.FILES[mode])` makes them. Block
  maps of loop closure use the views of the earlier blocks too (`map_null.bg`); their caller builds the statistics
  with `from_views(bg(...))` and passes them with `set_map_statistics`.
- Scripts: the decision functions are the engine's (`core/map_statistics.py`); the scripts that recount stored rows
  (60 files under `scripts/`, among them `map_null.decide_rows`, `final_calibrated.py`, `ff_table.py`, `ff_rt.py`,
  `farm_run.py`, `heldout_eval.py`) still call `decide_f` / `tail_p` on stored values themselves (a thin layer: the
  same functions). Not rewired tonight; `map_null.py` and `heldout_eval.py` are frozen paths of the held-out protocol.
- Check, development data only: (1) stored development rows of `scripts/proof/f_from_map.py` (the rows of
  `f_calibrated_check.py`): single scan 77,867 rows (38,690 answers), earlier scans 39,033 rows (26,568 answers):
  engine = scripts, 0 rows differ; score >= 3 equals the answer on every row; union on the two Road Trip development
  routes, 39,033 queries (26,621 answers, 2,084 from earlier scans): 0 differ in answer and mode
  (`scripts/proof/engine_decision_rows.py`). (2) Regression queries run through the engine with the statistics of
  the regression's view files (`scripts/proof/engine_decision_regress.py`): single scan 600 queries (355 answers),
  earlier scans 240 (163), union 240 (168, 27 from earlier scans): 0 differ in answer, score, mode and pose; the
  count-check values equal the regression rows on 600 of 600 queries; `localize_earlier` gives the same values as
  `lc.Accum`. Found on the way: a query with earlier scans where no earlier scan is kept (first frame) was decided by
  the scripts with the statistics of earlier scans; the engine does the same (`localize_earlier` sets the mode).
  (3) Regression 1,382 rows against `ef30_base` (no statistics file in the regression maps, so `localize` unchanged):
  0 differences, largest numeric difference 0. New tests `tests/test_engine_decision.py` (decide = decide_f, save / load, refusal reasons, union rule,
  the method's decision and union with stubs). Tests: 566 passed, 7 skipped.

## 2026-12-31 — ablations of the final design (branch `exp/ablations-final`); three engine options, off by default

[proof/ablations_final.md](proof/ablations_final.md), `scripts/proof/ablations_recount.py`, `ablations_final.py`,
`ablations_frontend.py`. Engine options for the ablations only, defaults leave every answer unchanged (default run =
stored sample rows, exact): `extra.one_grid` (grid 0 only in the choice of the hypotheses), `extra.final_refit = false`
(answer pose = pooled fit), `extra.fit = 'gravity'` in the triple kernels (pooled and final fits about z only; flag
`g_fit_gravity` in `block_fit2` of triples.cu; `tri_config.check_config` accepts it; test updated). No change of the
tuple-hash algorithm. Development sample (NCLT 2012-05-26, MulRan Riverside03, 1,000 own queries each): no effect on
this sample for the regroup (10 % of the query time), the residual test, the candidate limit, the turns of the moved
copies, the smallest side; effect shown for the second grid, the final refit, the 6-DoF fits, the excess count, the
shifts and number of copies, the largest side (one W), the order slack, the neighbour radius, the stop list (memory),
both landmark types, the sub-cells, the triple order, the re-rank.

## 2026-12-31 — removal of parts without a shown effect (branch `exp/removals`), a: residual test of the triple fit

[proof/removals_final.md](proof/removals_final.md). Rule of the author (2026-12-30): a part without a shown effect is
removed. Branch `exp/removals` = devel 0f98a1b5 + the ablation commits of `exp/ablations-final` (cherry-picked; the
three engine options stay off by default) + output switch of `ablations_final.py` (`ABLATIONS_OUT`, `ABLATIONS_STAGE`).
Base check: sample default equal to the stored rows on every query (797 / 1 / 0, 279 / 174 / 0, 0 control), regression
1,382 rows 0 differences, tests 566 passed / 7 skipped.
- a: `unified.toml` rows `ours_uf_car`, `ours_uf_nclt`, `ours_ufo_car`: `fit_radius` 0.5 -> 1000 m (no residual test
  of the triple fit for the LiDAR method). Configuration only: the kernels keep the test, the aerial demo uses it
  (3.0); `SpatialConfig` refuses `inf`. No change of the tuple-hash algorithm. Regression 1,382 rows: 0 differences;
  sample bit-equal.
- b: small rules of the tail model removed (`core/map_statistics.py`): floor 0.25 of the tail scale, the case m = 0
  (now `NoTail` raised by `tail_model`; `MapStatistics` then keeps no tails: no answer, reason `few views`), the
  20-view minimum of the single scan (`MIN_VIEWS` 20 -> 1, a guard), the rule "views with at least 10 landmarks" of
  `map_null.run_views`. `MIN_VIEWS_ACC` 100 kept. Stored-row recount: 0 rows differ (single 37,730 / 958 / 2 / 0,
  earlier scans 26,556 / 12 / 0 / 0); regression 1,382 rows 0 differences; sample bit-equal; tests 567 passed, 7 skipped.
