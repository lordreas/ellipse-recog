# Boreas evaluation — implementation log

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
