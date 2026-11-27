# The frozen method and the learned baseline on new flights (agent "devrun", 2026-11-26)

Goal (user, 2026-11-26): "I don't wanna overfit the method to this one sequence." The frozen drone-image-to-satellite-map
method of AMtown01 and the frozen learned baseline run on flights that were never used for tuning. Branch
`worktree-agent-ab6de6a86aeedabc6` (from `satellite-recog` at d064ce0).

Abbreviations: AGL = height above ground level; ENU = local east-north-up frame; RTK = real-time kinematic positioning;
NCC = normalised cross-correlation; RANSAC = random sample consensus; ORACLE = a number that uses the ground truth
(evaluation and diagnosis only; it never enters a step of a method).

## 0. Summary

- Protocol committed before the first query of a new flight: cdde358. Every setting and threshold frozen from
  AMtown01; the stored scripts run unchanged (identity checks on the AMtown01 tune part: 0 differences, section 2).
- **AMtown02** (village, 240 queries): ours causal 152 found (one view 141, later view 152), baseline K = 100: 192.
  **AMvalley01** (valley with relief, 405 queries): ours causal 19 (one view 12, later view 15), baseline K = 100: 320.
  **0 wrong places and 0 control answers** for every rule and every K on both flights.
- AMtown02 over the AMtown01 held-out side: ours 49 of 101, baseline 71; over the tune side: 79 of 93 and 80.
- Diagnosis (ORACLE): AMvalley01 fails in the vote (no verified true group for 301 of 405 queries); its corners are
  found again at the true pose at 0.27 (chance 0.15) against 0.48 on AMtown01 tune and AMtown02; a better scale per
  query (relief) raises that only to 0.32. AMtown02 has the AMtown01 corner quality (0.477).

## 1. Protocol (written and committed before the first query of a new flight was run)

### 1.1 Split and rules

- Split (approved by the user, docs/aerial_datasets.md section 6, proposal A). Development flights, which this agent may
  run: AMtown02, AMvalley01, HKisland01, HKisland_GNSS01, the even segments of VPAIR. Locked flights (not run, not
  described, no image opened): every HKairport run, AMtown03, AMvalley02, AMvalley03, HKisland02, HKisland03,
  HKisland_GNSS02, HKisland_GNSS03, HKisland_GNSS_Evening, the odd segments of VPAIR; the held-out part of AMtown01.
  `dv_common.UavSeq` refuses every flight that is not a development flight.
- This round: AMtown02 (240 queries) and AMvalley01 (405 queries), single images, both inside the stored 2,460 km2 map
  of AMtown01 (no rebuild: same pieces, same corners, same dense corner set, same MegaLoc database).
- Nothing is tuned. Every setting and threshold is the frozen one of AMtown01. One run per flight and method; no
  re-run with other values after a look at a result. A re-run forced by a technical fault (crash, wrong file) is
  reported with what happened. A number added after a look at the results is marked "post hoc".

### 1.2 Data and front-end

Loader `src/ellipse_recog/aerial/uavscenes.py` (`SeqFrames`, agent "datasets"); queries `SeqFrames.queries()` = every
5th cruise frame of the 2 Hz release (one query per 2.5 s; `data/datasets/mars_lvig/<seq>/queries.csv`).

The query front-end is the one of AMtown01 (`scripts/aerial/dv_frontend.py`, which calls the stored code):

1. the image levelled with the camera tilt from gravity (heading removed) and resampled with the MEASURED height above
   ground to 0.25 m per pixel (`img_cache.py` rule; `uavscenes.nadir_image_k` with the AM camera model, equal to
   `camera.nadir_image` by unit test);
2. Harris corners at 0.5 m with edge directions (o4, window 4 m): 5,000 per km2 for the triples
   (`harris05_d5k_ow4`), 12,000 per km2 for the count and the second check (`harris05_d12k_ow4`), run by
   `det_run._drone` itself; points in metres at the assumed 80 m, scaled by AGL / 80 at query time (`pc_run.queries`
   rule, `height_source = "rangefinder"`);
3. the image motion between consecutive query frames: SIFT (4,000) + RANSAC similarity on the images levelled at
   0.25 m for the assumed 80 m (`drone_frontend.sift_motion` rule).

Where the new loader differs from the AMtown01 path, and the effect:

| | AMtown01 (bag) | New flights (UAVScenes) | Effect |
|---|---|---|---|
| Frames | 10 Hz bag; processed frame = every 25th cruise frame (2.5 s) | 2 Hz release (every 5th camera frame); query = every 5th cruise frame (2.5 s) | Same query step (2.5 s). The image motion links consecutive queries, as on AMtown01 (no frames in between are needed for single images). Where the cruise is interrupted (once per run, besides the start) two consecutive queries are more than 2.5 s apart; their motion link is computed the same way and is dropped if it has fewer than 15 inliers (`seqcheck.chain_pixels`). |
| Pose for the levelling | DJI attitude (100 Hz) composed with the mount calibration (heading 179.3 deg; mount tilt not modelled) | UAVScenes camera pose `T4x4`, which contains the mount tilt (about 1.3 deg larger than the AMtown01 tilt) | The new images are levelled about 1.3 deg better: the nadir pixel is the true nadir point (AMtown01: 1.7 m off at 80 m, a constant shift of the query frame that the AMtown01 truth absorbs with `shift_q`). No `shift_q` is needed on the truth side. The scale change of a 1.3 deg tilt is below 0.03%. |
| Height above ground | median LiDAR range within 15 m of the camera axis, bag LiDAR | the same rule on the UAVScenes LiDAR scan of each frame | Equal on AMtown01 (0.002 m median, 95% within 0.20 m). The scale of the whole image is set by the ground under the nadir point. AMvalley01 has relief (AGL 40-150 m within the run; 46 queries below 60 m, 184 at 120-150 m): ground at another height than the nadir point gets a wrong scale (no orthorectification); an expected loss, reported per AGL band. |
| Truth | RTK + attitude + mount; `shift_en`, `shift_q` from `truth_offset.py` | UAVScenes pose fitted to the RTK of the run (datasets report section 3.1) plus the evaluation offset of section 1.4 | Evaluation only. |
| Flight | 4 m/s, tilt 5.1 deg median | AMtown02: 8 m/s (20 m between queries), tilt 8.4 deg; AMvalley01: 4 m/s, tilt 4.7 deg | More tilt and motion blur on AMtown02. |

### 1.3 Our method (frozen main variant; single images)

- Engine (`scripts/aerial/dv_run.py` = `pc_run.py` unchanged with the flight's query reader; the variant of
  `r3_runs.sh` list B): the 2,460 km2 map in 100 pieces of 5 km with 200 m overlap; triples with 12 query neighbours
  (`configs/aerial/ky/c64_h25_f10n10_kbL_t12q4k.toml`: lookup 2.5 m, direction filter and count 10 deg, query cap
  4,096); 512 vote bins per piece, stable order; map directions per piece; dense count set (d12k).
- Lists (`dv_chain.py lists` = `tk_eval.sh` steps): all groups of all pieces merged, ordered by the binomial tail at
  each group's place (`pc_order.py`, `-ordnfa`), 1,000 per query.
- Second geometric check of the best 300 (`g2_check.py`, `check2.DEFAULTS`) on the dense corner set of the map
  (`cache/g2/countset_harris05_d12k_ow4_h24800.npz`); score2 = `llr_dd + llr_rev_dd` (`lsd`); re-scored lists
  (`g2_eval.py --write-list lsd --no-truth`).
- Decision without images (`ni_decide.py` unchanged): one view = score2 of the first hypothesis above the frozen
  threshold **88.5740** (tail rule 1e-3, `results/ni-thresholds.json`, 2026-11-25); two views = the first hypotheses of
  the query and of its partner agree (10 m + 10% of the distance, 5 deg); partner = the nearest query of the flight
  block whose footprint overlaps that of the query by at most 0.1 (from the image motion), at most 40 query steps
  away. Motion source: the image motion chain, as on AMtown01 (the new data has images every 2.5 s, so the same source
  is available; no ORACLE motion is needed). Flight block: the queries of the run in time order (one block); a missing
  link breaks the chain. Rules reported: **one view**; **causal** = one view or two views with an earlier partner
  (the main number); **later view allowed** = one view or two views with an earlier or later partner (a delayed
  answer). The answer is always the first hypothesis of the query itself.

### 1.4 Evaluation (ORACLE)

- Truth in the map frame: `t = camera centre (UAVScenes) + offset - sat_shift`, heading of the camera x axis, scale
  1 at the measured AGL. `sat_shift` = (-1.34, -0.62) m (satellite minus AMtown01 bag truth; subtracted from every map
  landmark when the map was built). `offset` = satellite minus drone of this flight, measured by
  `scripts/aerial/dv_offset.py`: the rule of `oracle_overlay.py` (agent "datasets") on every query frame: gradient
  NCC of the central 60% of the levelled drone image (true AGL, 0.5 m per pixel) against the zoom-19 tiles at the
  true pose within +-20 m; confident if the peak is above 0.25 and above 1.2 times the second peak; offset = median of
  the confident frames. A template of the central 30% is reported as a check; the 60% value is used. The datasets
  agent measured (-1.66, -2.12) m for AMtown02 and (+1.0, -0.7) m for AMvalley01 on 40 frames each.
- Found = within 10 m and 5 deg of the truth; near = answered, not found, within 50 m; wrong place = beyond 50 m;
  no answer. True place in the best 300 = a hypothesis of the vote list within 10 m and 5 deg (list pose); first
  after vote and count = the first hypothesis of the tail-ordered list is the true place; first after the second check
  = the first hypothesis of the re-scored list is the true place (refined pose).
- Not-in-map control: the same queries on the map without the pieces that hold the flight area (rule: a piece's
  landmark box, core + 400 m, meets the camera positions +- 150 m): AMtown02 pieces 44, 45, 54, 55 (as AMtown01);
  AMvalley01 pieces 55 and 65 (the flight lies in piece 65; piece 55 holds its western part in its margin and
  overlap). Same lists, check, decision and partners; every answer there is false.

### 1.5 Learned baseline (frozen; docs/sat_baseline_lr.md section 11)

`scripts/aerial/dv_lr.py` runs the stored `lr_query.py`, `lr_pairs.py`, `lr_match_lg.py`, `lr_eval.py` unchanged:
MegaLoc database of the 2,460 km2 map as built (984,064 tiles of 100 m, stride 50 m, 322 x 322 pixels); the query
(levelled image at 0.25 m of step 1.2.1) at 24 headings, black fill; exact retrieval, the best 300 tiles; SuperPoint +
LightGlue (2,048 keypoints, 4 rotations); RANSAC similarity (2 m, 5,000 iterations); score = inliers; thresholds of
`results/lr-report-thresholds.json` (K = 20 / 50 / 100 / 300: 54.05 / 59.03 / 62.91 / 67.34). **K = 100 is the declared
main row**; K = 20, 50, 300 are side rows of the same matching pass. Control: the same queries against the database
without the tiles whose centre lies within 300 m of the true nadir point (truth of section 1.4). Labels as in 1.4;
tile recall: a tile centre within 50 m of the true nadir point.

### 1.6 Reported

Per flight: ours: true place in the best 300, first after vote and count, first after the second check; found / near
/ wrong / no answer for one view, causal, later view allowed; control answers; time per query (engine sum over the
100 pieces, second check, decision; measured under the load of other agents). Baseline: tile recall @1 / 5 / 20 / 100 /
300; per K found / near / wrong / no answer, control answers, matching time. The per-query overlap of the baseline
(K = 100) with our causal rule. The numbers of AMtown01 tune and held-out from the stored files beside them. A map
figure per flight (where each method finds its queries). AMvalley01 per AGL band (below 60, 60-90, 90-120, 120-150,
150 m and more). AMtown02 per side of the AMtown01 split line (`configs/aerial/split.toml`: tune side, margin,
held-out side), as information: the new images over the AMtown01 tune side show places whose map area was used for
tuning.

Diagnosis (ORACLE): for the queries our causal rule misses, the true place absent from the best 300 (the vote) or
present but refused (the decision); the share of the query corners (d5k) that have a map corner within 3 m at the true
pose (and the same share at random poses within 2 km of the truth as the chance level), per flight, against AMtown01
tune computed by the same code (published: 0.48, chance 0.15).

### 1.7 Checks before the run (AMtown01 tune part only)

- Engine: `dv_run.py --seq AMtown01-tune` on 3 tune queries and pieces 44, 45, 0 against the stored tune run
  `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` (`r3_check.py`: every array equal except times).
- Chain: `dv_chain.py all --seq AMtown01-tune` on the stored tune engine run: the tail-ordered lists, the statistics
  of the second check and the decisions with the frozen threshold must equal the stored files
  (`pc-hyp1000-pc-tk2460-t12-g512-s0[-nim]-ordnfa`, `g2-stats-tk2460-t12-s0[-nim]-rts`,
  `ni-tune-frozen-s0-{past,both}[-nim]`: 138 / 163 / 177 found, 0 wrong, 0 control).
- Baseline: `dv_lr.py describe / retrieve / recall` on the tune queries against the stored descriptors, lists and
  recall (`q/full`, `lists/full`, `lr-recall-full.csv`); the matcher and the evaluation are unchanged code.

## 2. Checks (AMtown01 tune part)

- **Chain** (`dv_chain.py all --seq AMtown01-tune` on the stored tune engine run, `dv_idcheck.py`,
  `logs/idcheck_chain_compare.log`): the tail-ordered lists, the 55 statistics of the second check, the re-scored lists
  and the 18 columns of the four decision files equal the stored tune files bit for bit (0 differences; in-map and
  control). Counts: true place in the best 300 179, first after vote and count 97, first after the check 178; one
  view 138, causal 163, later view 177 found, 0 wrong, 0 control (as `ni-tune-frozen-s0`). The control rule of
  `dv_common.flight_pieces` gives pieces 44, 45, 54, 55 for AMtown01, as `pc_eval.flight_pieces`.
- **Engine** (`dv_runs.sh idengine`: `dv_run.py --seq AMtown01-tune --limit 3 --pieces 44,45,0`, then `r3_check.py`;
  `logs/idengine_check.log`): the 30 arrays of every piece file (groups, counts, poses, oracle columns; times left out)
  equal the stored tune run `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` for the 3 queries on the 3 pieces
  (0 different arrays). This check waited for the same GPU lock as the AMtown02 engine run and ran at the same time
  as its first pieces (21:06-21:07); the chain check (above) had passed before.
- **Baseline** (`dv_runs.sh lrcheck`: `dv_lr.py describe / retrieve / recall AMtown01-tune`, then `dv_lrcheck.py`;
  `logs/lrcheck.log`; finished before the first baseline stage of a new flight): the query descriptors (MegaLoc, DINOv2
  GeM and mean) equal the stored ones bit for bit; the per-piece lists (in-map and control: 400 arrays) are equal;
  recall @1 / 5 / 20 / 100 / 300 = 60 / 85 / 114 / 156 / 184, equal per query. The matcher and the evaluation are the
  stored scripts; only the drone image folder is replaced.
- **Front-end**: `dv_frontend.py` calls `det_run._drone` (the AMtown01 detector call) and the levelling of
  `SeqFrames.query_image` (equal to `camera.nadir_image` for the AM camera by unit test,
  `tests/test_aerial_uavscenes.py`). AMtown02: 240 frames in 36 s, 239 motion links, inliers 66 at least (median
  344), none below 15 (also the link over the cruise gap at the start). AMvalley01: 405 frames in 86 s, 404 links, median 694 inliers, one link below 15 (it breaks
  the chain there).

## 3. The evaluation offset (ORACLE; `dv_offset.py`, rule of section 1.4)

| Flight | Query frames | Confident (60% / 30% template) | Offset satellite - drone, 60% (median, m) | 30% template (m) | Spread (median distance to the median) | Datasets agent (40 frames) | Shift of the truth into the map frame (offset - sat_shift) |
|---|---|---|---|---|---|---|---|
| AMtown02 | 240 | 213 / 206 | (-1.56, -2.25) | (-1.68, -2.40) | 0.70 m | (-1.66, -2.12) | (-0.22, -1.63) |
| AMvalley01 | 405 | 232 / 315 | (+1.00, -0.78) | (+1.28, -1.05) | 1.14 m | (+1.0, -0.7) | (+2.34, -0.16) |

- AMtown02: 10-90% of the confident frames: east -2.33 to -0.77 m, north -3.06 to -1.48 m. One value fits the run.
- AMvalley01: the offset depends on the height above ground (median of the confident frames per band: below 60 m
  (16 frames) (-0.09, -3.49) m; 60-90 m (22) (+0.99, -2.04); 90-120 m (47) (+1.45, -1.05); 120-150 m (134)
  (+1.48, -0.51); 150 m and more (13) (+0.99, -0.55)). The low frames lie in another part of the valley; relief and
  the levelled image (one scale for the whole image) both move the correlation peak. The spread is up to 3.6 m from
  the value used, inside the 10 m of "found" but not negligible near its edge.
- Sensitivity (post hoc, `dv_offset_sens.py`): with the 30% template offset or with no offset at all (raw UAVScenes
  truth), every count of our method stays the same on both flights: the found answers lie at most 2.7 m (AMtown02)
  and 4.0 m (AMvalley01) from the truth (median 0.94 m and 1.11 m). The median error vector of our found answers
  (answer minus truth, causal rule) is (-0.18, -0.02) m on AMtown02 and (+0.45, +0.57) m on AMvalley01: the offset
  measured with the images agrees with the method's own answers within 0.2 m and 0.7 m.

## 4. Results (2,460 km2 map, single images; every count recounted from the per-query files)

Found / near / wrong place / no answer; "control" = answers on the not-in-map control (every one false). AMtown01
columns: stored files (`ni-tune-frozen-s0-*`, `ni-report-s0-*`, `lr-report-megaloc_black_r24-lg.csv`); the AMtown01
tune row of the baseline uses the frozen thresholds in-sample (docs/sat_baseline_lr.md section 11).

| | AMtown01 tune (in-sample) | AMtown01 held-out | **AMtown02** | **AMvalley01** |
|---|---|---|---|---|
| Queries | 204 | 203 | **240** | **405** |
| Ours: true place in the best 300 | 179 | 107 | **171** | **62** |
| Ours: first after vote and count | 97 | not stored | **67** | **3** |
| Ours: first after the second check | 178 | 104 | **165** | **60** |
| Ours, one view | 138 / 0 / 0 / 66 | 83 / 0 / 0 / 120 | **141 / 0 / 0 / 99** | **12 / 0 / 0 / 393** |
| **Ours, causal (main)** | 163 / 2 / 0 / 39 | 85 / 0 / 0 / 118 | **152 / 0 / 0 / 88** | **19 / 0 / 0 / 386** |
| Ours, a later view allowed | 177 / 2 / 0 / 25 | 99 / 0 / 0 / 104 | **152 / 0 / 0 / 88** | **15 / 0 / 0 / 390** |
| Ours: control answers (one view, causal, later) | 0, 0, 0 | 0, 0, 0 | **0, 0, 0** | **0, 0, 0** |
| Ours: answerable by two views (earlier / later allowed) | 143 / 204 | 169 / 203 | 233 / 240 | 341 / 397 |
| Baseline: tile recall @1 / 5 / 20 / 100 / 300 | 60 / 85 / 114 / 156 / 184 | 58 / 91 / 115 / 151 / 166 | **75 / 128 / 159 / 185 / 213** | **157 / 234 / 274 / 315 / 333** |
| Baseline K = 20 | 126 / 1 / 0 / 77 | 118 / 0 / 0 / 85 | **163 / 0 / 0 / 77** | **280 / 0 / 0 / 125** |
| Baseline K = 50 | 159 / 1 / 0 / 44 | 138 / 0 / 0 / 65 | **182 / 0 / 0 / 58** | **300 / 0 / 0 / 105** |
| **Baseline K = 100 (declared)** | 178 / 1 / 0 / 25 | 146 / 0 / 0 / 57 | **192 / 0 / 0 / 48** | **320 / 1 / 0 / 84** |
| Baseline K = 300 | 196 / 1 / 0 / 7 | 160 / 0 / 0 / 43 | **214 / 0 / 0 / 26** | **329 / 2 / 0 / 74** |
| Baseline: control answers (every K) | 0 | 0 | **0** | **0** |
| Baseline: true pose in K (K = 20 / 50 / 100 / 300) | - | 121 / 142 / 154 / 168 | 166 / 188 / 197 / 222 | 284 / 313 / 335 / 347 |

**Per query, baseline K = 100 against our causal rule** (found by both / baseline only / ours only / neither / union):
AMtown01 tune 148 / 30 / 15 / 11 / 193 (half-split thresholds, docs/sat_baseline_lr.md section 0); held-out
80 / 66 / 5 / 52 / 151; **AMtown02 142 / 50 / 10 / 38 / 202**; **AMvalley01 18 / 302 / 1 / 84 / 321**.

**Time per query** (medians; under load: 3 engine processes or 2 matchers of this agent at a time, other agents on
the GPU, exclusive timing jobs of another agent in between):

| | AMtown01 (stored) | AMtown02 | AMvalley01 |
|---|---|---|---|
| Ours: engine, sum over the 100 pieces | 11.8 s held-out run (3.06 s with pieces in turn, docs/sat_scaling.md) | 5.75 s (90%: 6.72 s) | 12.27 s (90%: 12.92 s) |
| Ours: second check of 300 hypotheses, one thread | 0.81 s (2.7 ms per hypothesis) | 1.44 s (4.79 ms) | 1.15 s (3.82 ms) |
| Ours: decision | below 1 ms | 1.1 ms | 5.6 ms |
| Baseline: matching at K = 20 / 50 / 100 / 300 | 0.42 / 1.04 / 2.10 / 6.37 s held-out run | 0.98 / 2.48 / 4.98 / 15.05 s | 0.82 / 2.11 / 4.26 / 13.05 s |

The engine times of the two flights do not compare with each other: AMvalley01 ran with 3 engine processes and both
matchers at the same time (and has fewer candidates than AMtown02: 285 M against 601 M per query).

**Along the flight** (figures `data/work/demos/aerial_dev/fig/dv_AMtown02_map.png`, `dv_AMvalley01_map.png`: every
query on the flight path, marked found by both, ours only, baseline only, neither).

AMtown02 by the side of the AMtown01 split line (`configs/aerial/split.toml`; information: the new images over the
AMtown01 tune side show places whose map area served for tuning):

| Side | Queries | AGL median | True in 300 | First after check | Ours one view / causal / later | Baseline K = 100 / 300 | Tile recall @100 | Corners found again (d5k) |
|---|---|---|---|---|---|---|---|---|
| AMtown01 tune side | 93 | 84 m | 83 | 83 | 70 / 79 / 80 | 80 / 91 | 69 | 0.51 |
| margin | 46 | 76 m | 31 | 29 | 23 / 24 / 24 | 41 / 42 | 45 | 0.44 |
| AMtown01 held-out side | 101 | 75 m | 57 | 53 | 48 / 49 / 48 | 71 / 81 | 71 | 0.46 |

AMvalley01 by the height above ground (bands declared in section 1.6):

| AGL band | Queries | AGL median | True in 300 | First after check | Ours one view / causal / later | Baseline K = 100 / 300 | Tile recall @100 | Corners found again (d5k) / chance |
|---|---|---|---|---|---|---|---|---|
| below 60 m | 46 | 40 m | 0 | 0 | 0 / 0 / 0 | 0 / 0 | 2 | 0.24 / 0.22 |
| 60-90 m | 45 | 83 m | 4 | 4 | 0 / 0 / 0 | 25 / 28 | 28 | 0.29 / 0.16 |
| 90-120 m | 117 | 106 m | 3 | 3 | 1 / 1 / 1 | 102 / 104 | 96 | 0.26 / 0.14 |
| 120-150 m | 184 | 134 m | 49 | 47 | 5 / 12 / 8 | 181 / 184 | 177 | 0.27 / 0.14 |
| 150 m and more | 13 | 155 m | 6 | 6 | 6 / 6 / 6 | 12 / 13 | 12 | 0.33 / 0.13 |

Reading:
- **AMtown02 (village, new flight, same map):** our causal rule finds 152 of 240 (63%), 0 wrong place, 0 control
  answers; between our AMtown01 tune (80%) and held-out (42%) numbers. Over the AMtown01 tune side it finds 79 of 93
  (85%), over the held-out side 49 of 101 (49%): the part of the village decides more than the flight (8 m/s, more
  tilt). The baseline finds 192 at K = 100 (80%), 0 wrong, 0 control; 10 queries only ours, 50 only the baseline.
- **AMvalley01 (valley, relief, AGL 40-150 m):** our method collapses: 19 of 405 found (causal), 0 wrong, 0 control.
  The true place reaches the best 300 for only 62 queries. The baseline finds 320 of 405 at K = 100, 0 wrong,
  0 control (1 near). Both fail below 60 m (0 of 46 each).
- **No false answer anywhere:** 0 wrong places and 0 control answers for every rule of ours and every K of the
  baseline on both flights, with every threshold frozen on AMtown01. Our margin: the best first-hypothesis score2 on
  the control is 81.0 (AMtown02) and 72.3 (AMvalley01) against the threshold 88.57 (AMtown01 tune: 60.1).
- With a later view allowed, our rule does not find more here (152 and 15): the flights are one long block, so almost
  every query has an earlier partner; a later partner nearer in time replaces it and can disagree (AMvalley01: 15
  against 19).

## 5. Diagnosis (ORACLE)

**Where our causal rule misses** (misses = not found by the causal rule):

| | AMtown01 tune | AMtown01 held-out | AMtown02 | AMvalley01 |
|---|---|---|---|---|
| Misses | 41 | 118 | 88 | 386 |
| true place not in the best 300 (list) | 25 | 96 | 69 | 343 |
| - of these: no verified true group in any piece (the vote, 512 bins) | 17 | not stored | 45 | 301 |
| - of these: true group verified, below rank 300 of the tail order | 8 | not stored | 24 | 42 |
| in the best 300, not first after the check | 1 | 3 | 6 | 2 |
| first after the check, refused by the decision | 15 | 19 | 13 | 41 |

(Verified true group: `true_rank >= 0` of `<run>-g512-s0.csv`: AMtown01 tune 187, AMtown02 195, AMvalley01 104. The
best 300 of the count order would hold 165 / 173 / 98 true places, of the tail order (the frozen list) 179 / 171 / 62:
on AMvalley01 the tail order holds 36 fewer true places than the count order. Post hoc observation; nothing changed.)

**Corners found again at the true pose** (3 m; `dv_diag.py`; chance = the query turned at random with its centroid
on a random map corner within 2 km of the flight; mean over the queries):

| | AMtown01 tune | AMtown02 | AMvalley01 |
|---|---|---|---|
| Triple corners (d5k): per query (median) | 72 | 72 | 153 |
| found again / chance | **0.481 / 0.155** (published 0.48 / 0.15) | **0.477 / 0.159** | **0.270 / 0.150** |
| Count corners (d12k): per query; found again / chance | 174; 0.631 / 0.274 | 174; 0.620 / 0.280 | 367; 0.418 / 0.270 |
| Engine count at the true pose (median) | 51 | 51 | 31 |
| score2 of the true first hypotheses: median; above 88.57 | 135.9; 138 of 178 | 166.2; 141 of 165 | 21.0; 12 of 60 |

**Relief or ground?** (post hoc, `dv_relief.py`): the found-again share of the triple corners by distance from the
nadir point, and with the query scaled about the nadir point by the best factor per query (0.80-1.25):

| | AMtown01 tune | AMtown02 | AMvalley01 |
|---|---|---|---|
| share at 0-20 / 20-40 / 40-60 / 60-80 / 80-100 m from the nadir point | 0.54 / 0.49 / 0.48 / 0.46 / 0.40 | 0.49 / 0.50 / 0.48 / 0.47 / 0.45 | 0.36 / 0.31 / 0.28 / 0.26 / 0.24 |
| share at scale 1 / at the best scale per query | 0.481 / 0.526 | 0.477 / 0.519 | 0.270 / 0.324 |
| best scale factor: median; queries with abs(f - 1) >= 0.05 | 0.975; 74 of 204 | 0.975; 104 of 240 | 1.025; 263 of 405 |

Reading:
- AMtown02 has the corner quality of AMtown01 tune (0.477 against 0.481): same village, same detector, same map.
  Its losses are the vote (45) and the order (24), as on AMtown01, and they lie mostly on the AMtown01 held-out side.
- AMvalley01 is a failure of the vote: for 301 of 405 queries no verified group of any piece is the true place. The
  corners are found again at 0.27 (chance 0.15), within 20 m of the nadir point only at 0.36. The best scale per
  query raises the share only to 0.32: relief (a wrong scale away from the nadir point) explains a small part; the
  ground itself (dry grass, shrubs, rock, few buildings) gives few corners that the satellite image repeats. When the
  true place is in the list, the second check puts it first (60 of 62), but its score2 is low (median 21): the rule of
  one view refuses 48 of 60, the two-view rule rescues 7.
- The learned baseline does not need repeatable corners: its tile recall at 100 is 315 of 405 on AMvalley01 and its
  matcher confirms 320.

## 6. Caveats

- **AMtown02 is not fully unseen.** It flies over the same village as AMtown01 on the same day (70 minutes earlier),
  against the same map, and the AMtown01 tune side of the village served for the choices of the method. The fair
  AMtown02 number is the AMtown01 held-out side: 49 of 101 (ours, causal) against 71 of 101 (baseline, K = 100).
- **AMvalley01 is the only new terrain of this round**, and it is a hard one for corners (dry valley, strong relief,
  very few buildings: median 0 buildings per image, docs/aerial_datasets.md section 3.4). Two flights do not give a
  rate for "unseen flights" in general; the Hong Kong and VPAIR flights of the next rounds are needed for that.
- **Relief, not corrected.** The scale of every query comes from the LiDAR height under the nadir point; no
  orthorectification (both methods). Some AMvalley01 heights are implausibly low (5% of the queries below 40 m, the
  lowest 15.6 m); they were used as the loader gives them (not checked against the flight height; both methods find
  none of the 46 queries below 60 m).
- **The evaluation offset** is measured per flight with the truth and the tiles (section 3); on AMvalley01 it varies
  with the height by up to 3.6 m. No count changes with another offset (section 3, sensitivity).
- **The controls differ** (as on AMtown01): ours leaves out the pieces that hold the flight area (AMtown02: 44, 45,
  54, 55; AMvalley01: 55, 65), the baseline removes the tiles within 300 m of each query's truth. Both gave 0 answers.
- **Times were measured under load** (section 4); the engine and matching times are upper values, not a comparison
  of the two methods (docs/sat_baseline_lr.md section 6 has the timing under the exclusive lock).
- **Order of the runs.** The protocol commit cdde358 came before the first query of a new flight. The front-end and
  the evaluation offset of both flights ran before the engine identity check had finished (the GPU was locked by
  another agent's timing job); the engine identity check ran at the same time as the first AMtown02 pieces and passed.
  No setting was changed after that; every run on a new flight was made once (no technical re-run was needed; the
  matcher jobs stop after 25 minutes and resume by design).
- **"First after vote and count"** of the AMtown01 held-out part is not in the stored files and was not computed (the
  held-out part is closed).
- Single images only (no strips of 7); our image check was not run on the new flights.

## 7. Commands

From the worktree root (`WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`; GPU steps take the shared lock of
`/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh`):

    bash scripts/aerial/dv_runs.sh idengine                         # engine identity check (AMtown01 tune)
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/aerial/dv_chain.py all --seq AMtown01-tune \
        --tag ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512 --run dvchk-tune-t12   # chain check (link to the stored run
                                                                  # under demos/aerial_dev/pieces_runs)
    env -u PYTHONPATH uv run python scripts/aerial/dv_idcheck.py     # compare with the stored tune files
    bash scripts/aerial/dv_runs.sh lrcheck                          # baseline identity check
    bash scripts/aerial/dv_runs.sh frontend AMtown02                # front-end caches (also AMvalley01)
    bash scripts/aerial/dv_runs.sh offset AMtown02                  # ORACLE evaluation offset
    bash scripts/aerial/dv_runs.sh engine AMtown02                  # engine run (3 processes on disjoint pieces)
    bash scripts/aerial/dv_runs.sh chain AMtown02                   # lists, second check, re-scored lists, decision
    bash scripts/aerial/dv_runs.sh lr AMtown02                      # learned baseline, frozen
    bash scripts/aerial/dv_runs.sh diag AMtown01-tune AMtown02 AMvalley01      # ORACLE corners found again
    bash scripts/aerial/dv_runs.sh relief AMtown01-tune AMtown02 AMvalley01    # ORACLE, post hoc
    bash scripts/aerial/dv_runs.sh table AMtown02 AMvalley01        # every table of sections 4-5, figures
    env -u PYTHONPATH uv run python scripts/aerial/dv_offset_sens.py AMtown02 AMvalley01   # post hoc

## 8. Files

Code (this branch): `scripts/aerial/dv_common.py` (query reader, truth with the offset, control pieces, motion chain
and labels for the stored scripts), `dv_frontend.py`, `dv_offset.py`, `dv_run.py`, `dv_chain.py`, `dv_lr.py`,
`dv_lr.sh`, `dv_runs.sh`, `dv_table.py`, `dv_diag.py`, `dv_relief.py`, `dv_offset_sens.py`, `dv_idcheck.py`,
`dv_lrcheck.py`, `dv_status.sh`. No stored script and nothing under `src/` was changed.

Data under `data/work/demos/aerial_dev/` (4.5 GB):
- `results/dv-<seq>-perquery.csv` (**one row per query, for a recount**): frame, east, north, agl, agl_band,
  side_amtown01_split; ours: true_in_300, first_count (first after vote and count), true_first (first after the
  check), te, re, dx, dy (answer minus truth), score2, one_view, causal, later (acceptances), partner_past / gap_past,
  partner_both / gap_both, ctrl_one_view, ctrl_causal, ctrl_later, ctrl_score2, engine_s; baseline: lr_r@1 ... lr_r@300
  (tile recall), lr<K>_accepted / found / near / wrong_place / true_in_K / ctrl_accepted / score_best / ms_matching for
  K = 20, 50, 100, 300; diagnosis: n_d5k, share_d5k, chance_d5k, n_d12k, share_d12k, chance_d12k. A found answer of a
  rule = its acceptance column and `true_first`; wrong place = the acceptance and te > 50 m.
- `results/dv-summary.csv`, `dv-bands.csv` (the tables of section 4), `dv-<seq>-corners.csv`, `dv-<seq>-relief.csv`.
- Files of the stored scripts, as on AMtown01: `results/dv-<seq>-t12-g{8,512}-s0[-nim].csv|.json` (engine
  evaluation), `pc-hyp1000-dv-<seq>-t12-g512-s0[-nim][-ordnfa].npz` (lists), `g2-stats-dv-<seq>-t12-s0[-nim]-rts.npz`,
  `pc-hyp1000-g2-dv-<seq>-t12-s0[-nim]-rts.npz`, `ni-dv-<seq>-t12-s0-{past,both}[-nim].csv` and `.json` (decision),
  `lr-<seq>-megaloc_black_r24-lg.csv`, `lr-recall-<seq>.csv` (baseline).
- `pieces_runs/dv_<seq>_t12/` (engine output per piece), `cache/<seq>/` (img025, det, mot, sift, motion.npz),
  `oracle/<seq>_offset.json|_offsets.csv`, `baselines/lr/{q,lists,match}/<seq>*` (`db` is a link to the AMtown01
  database), `fig/dv_<seq>_map.png`, `logs/`.

## 9. Not done

- The Hong Kong flights (HKisland01, HKisland_GNSS01) and the even VPAIR segments (later rounds; section 10).
- Strips of 7 and our image check on the new flights; an orthorectification of the AMvalley01 queries.
- No check of the low AMvalley01 heights against the flight height; no per-query look at the AMvalley01 images.

## 10. What the later rounds need (no locked data was opened for this list)

**Code: the satellite side has the AMtown ENU frame built in.** `geo.ORIGIN` is the default origin of
`satellite.raster`, `satellite.py` line 146 (`ground_resolution`), `bigmap_frontend.py` (chunk grid `E0`, `N0`,
`CENTRE`, tile root `S.STUDENT_ROOT` = `AMtown01/maps`), `pieces.box_of` (centre (285.4, 234.6)),
`pieces.piece_dirs` / `piece_count_set` (constants of `bigmap_frontend`), `lr_common.Rasterizer` and `CENTRE`,
`imgcheck.SatSampler._affine` (default origin), `satmap.SHIFT` / `sat_shift.json` (the AMtown01 georeference shift).
A Hong Kong or VPAIR map needs an area parameter (origin, box, tile root, shift) through these modules (additive,
default unchanged). The flights' frame tables are already in their own ENU frames (HKisland: 22.2057 N, 114.2597 E;
VPAIR: 50.65 N, 7.10 E). `dv_common` needs only the map name and its control pieces per area.

**Map build per area, from the AMtown01 build** (2,460 km2: 11.8 M triple corners; disk per km2 measured on the
AMtown01 files; times on this machine):

| Step | Per km2 | 100 km2 | 625 km2 | 2,347 km2 |
|---|---|---|---|---|
| Zoom-19 tiles (the lead) | 3.9 MB | 0.4 GB | 2.5 GB | 9.2 GB |
| Corner chunks harris05_d5k, harris05_d5k_ow4, harris05_d12k_ow4 (`bigmap_frontend.py`; the first pass, harris05_d5k, ran at 822 km2 per hour in the AMtown01 build; the two detectors with directions cost 2.8 and 3.7 s per km2 on one core against 0.54 s) | 2.6 MB | 0.26 GB; first pass 7 min | 1.6 GB; first pass 46 min | 6.1 GB; first pass 2.9 h |
| Pieces of 5 km with 200 m overlap (`pc_run.py --build-only`, 2.2 s per piece, one core) | 2.85 MB | 4 pieces, 0.29 GB, 10 s | 25 pieces, 1.8 GB, 1 min | 100 pieces, 6.7 GB, 4 min |
| Dense corner set of the second check (`g2_mapcache.py`) | 0.27 MB | 27 MB | 0.17 GB | 0.63 GB |
| MegaLoc database of the baseline (`lr_build_all.sh`; 31 min per 2,460 km2 on an idle GPU, 62 min under load) | 6.76 MB | 0.68 GB, 1-3 min | 4.2 GB, 8-16 min | 15.9 GB, 30-60 min |
| Our query run (engine about 2.3 ms per query and km2 plus 8-9 s per piece load) | | 0.2 s per query | 1.4 s per query | 5.4 s per query |

The frozen threshold 88.574 holds for every map up to 2,460 km2 (it is conservative below: docs/sat_scaling.md
section 8, threshold A). The evaluation offset per flight (`dv_offset.py`) works unchanged once the tile root is a
parameter.

**Loader points already visible (frame tables only):**
- HKisland01 / HKisland_GNSS01: the HK camera block (`uavscenes.camera_model`) is handled by `nadir_image_k`; the
  front-end needs no change. About half of every image is sea (docs/aerial_datasets.md section 3.4): few corners per
  query are to be expected; the control must leave out the pieces of the HKisland flight area.
- VPAIR: one query every 9th image (about 350 m apart) with a footprint of about 330 x 250 m: consecutive queries do
  not overlap, so the image motion chain between consecutive QUERIES fails. The chain must run over all 2,706 images
  (38.6 m apart) as the processed frames, with the queries a subset (`dv_common` already separates `cached` and
  `frames`; `dv_frontend.py` processes only the queries and needs that change). The images are at 0.36-0.49 m per
  pixel and are upsampled to 0.25 m by the front-end rule; a query holds about 400 triple corners (AMtown01: 72), so
  the cap of 4,096 query triples keeps a much smaller share of the query's triples than on AMtown01.

# Round 2: HKisland01, HKisland_GNSS01 and the even VPAIR segments (2026-11-27)

## 11. Protocol of round 2 (written and committed before the first query of these flights was described or run)

Rules of section 1.1 unchanged (split, nothing tuned, one run per flight and method, re-runs only after a technical
fault and reported, numbers added after a look marked "post hoc"). Everything frozen from AMtown01 as in round 1:
front-end of section 1.2, our main variant of section 1.3 (threshold 88.5740), labels of section 1.4 (found 10 m and
5 deg, wrong beyond 50 m), the baseline of section 1.5 (K = 100 declared; 20 / 50 / 300 side rows).

**Maps** (agent "maps", docs/aerial_maps.md; built from tiles only, no flight data):

| Flight | Queries | Map (`--area`) | Size | Pieces | Calibration shift of the map |
|---|---|---|---|---|---|
| HKisland01 | 212 | `hkisland`, square of half 11,000 m around the fetch centre | 484 km2 (about 38% open sea without tiles) | 25 | none |
| HKisland_GNSS01 | 211 | same map | 484 km2 | 25 | none |
| VPAIR even segments (0, 2, 4, 6, 8, 10) | 156 | `vpair`, the fixed box E -26,500..10,400, N -14,900..12,700 | 1,018 km2 | 48 | (-0.35, -0.26) m subtracted from every map point (`vpair_map_shift.json`, measured on the even segments) |

**Evaluation offset (ORACLE).** HKisland flights: `dv_offset.py` (rule of section 1.4) against the HK tiles; the map
has no shift, so the truth moves by the measured offset. VPAIR: the map points already carry the stored shift of the
even segments, so the truth is the VPAIR pose without a further shift.

**Controls.** Ours: the same queries on the map without the pieces whose landmark box (core + 400 m) meets the flight
area. HKisland (small flight area): the flight box of the camera positions +- 150 m (rule of round 1). VPAIR (a flight
of 10 km segments across the map): per query, its camera position +- 400 m (150 m plus half the diagonal of a
footprint of up to 330 x 250 m); the control lists are made per query (`pc_order` takes a drop set per query; the
engine-rule CSV of the control is not made). Baseline: per query, the tiles within 300 m of the truth removed (frozen).

**Front-end differences.** HKisland: the UAVScenes loader with the HK camera block (`uavscenes.camera_model`); height
above ground from the LiDAR (as AMtown02). VPAIR (`aerial.vpair.VpairFrames`): camera 800 x 600, 300-400 m above
ground; height above ground = the median depth of the dataset's render near the image centre (a surface model with
buildings and trees, not a LiDAR); the levelling with the GNSS/INS tilt. The frozen front-end resamples the VPAIR
images from 0.36-0.49 m to 0.25 m per pixel (upsampling) and keeps 5,000 / 12,000 corners per km2: a footprint of
about 0.08 km2 gives about 410 triple corners and 990 count corners per query (AMtown01: 72 and 174); the cap of
4,096 query triples then keeps a much smaller share of the query's triples. Nothing is changed for that.

**Two views.** HKisland: as AMtown02 (motion between consecutive queries, 2.5 s apart; one block per run). VPAIR: the
queries are every 9th frame (about 350 m apart, footprints do not overlap), so the image motion chain runs over ALL
frames of the even segments (38.6 m apart; same SIFT rule); one flight block per even segment; no frame of an odd
segment is opened. If the chain of a segment breaks (a link below 15 inliers), its queries may lack a partner. Main
number for VPAIR: the causal rule if every even segment holds a chain from its first to its last query; otherwise the
rule of one view, with the causal rule beside it.

**Baseline database.** MegaLoc only (the frozen baseline uses no DINOv2 descriptor), the frozen tiles of 100 m with a
stride of 50 m (322 x 322 pixels) over every 5 km piece of the map, the tiles read at map + map shift in the map's
frame (`lr_common.set_area`, `lr_build.py --area`). Retrieval over the whole map (all pieces).

**Reported per flight** as in round 1 (table, overlap at K = 100, controls, map figure, times, per-query tables
`results/dv-<flight>-perquery.csv`, front-end caches `cache/<flight>/`). Bands: VPAIR per segment; HKisland by the
"textured land share" of the image (ORACLE: the share of 10 m cells of the footprint at the true pose that hold a map
count corner; sea gives none), bands below 0.25, 0.25-0.5, 0.5-0.75, 0.75 and more. Diagnosis (ORACLE): misses by
stage (vote, order, check, decision); corners found again within 3 m at the true pose against chance.

**Query-side code for other maps** (additive, AMtown default unchanged): `pc_run.EXTERNAL_QUERIES` (a run on another
area when `dv_run.py` supplies the queries; the meta file records the area), `pc_order.py` (count set of the run's
area; a drop set per query), `g2_check.py --area` (the map's count set), `lr_common.set_area` and `--area` of
`lr_build.py` (+ `--models`), `imgcheck.SatSampler(area=...)` (tiles, frame and shift of the map, used by
`lr_match_lg.py`), `dv_*` (map of each flight, VPAIR loader, per-query control, blocks per segment). Check before the
runs: the engine identity check of round 1 (3 AMtown01 tune queries, 3 pieces) and the chain identity check
(`dv_idcheck.py`) again with the changed code, and the baseline tile centres of all 100 AMtown pieces against the
stored database.

## 12. Results of round 2 (every count recounted from the per-query files)

**Checks before the runs** (changed code, AMtown01 tune): chain `dv_idcheck.py` 0 differences; engine 3 queries x 3
pieces 0 different arrays; baseline tile centres of all 100 AMtown pieces equal to the stored database (float32
storage, at most 0.4 mm). Logs `logs/idcheck_chain2_compare.log`, `logs/idengine_check.log`, `logs/round2.log`.

**Technical faults, re-run once each (reported):** (1) the HKisland engine runs stopped at pieces without any
landmark (open sea: `pieces.piece_dirs` of an empty piece); fix b3fe983 (`pc_run.py` skips a piece without
landmarks); the runs resumed, the finished pieces were kept. (2) `pc_eval.py` computed the map area from `half`,
which the fixed VPAIR box does not have; same fix commit. The chains of all three flights ran again after the fix.
No setting changed.

**Evaluation offsets (ORACLE):** HKisland01 (+1.49, -0.50) m from only 7 confident frames of 212 (30% template:
(+1.49, -0.20) m, 44 frames); HKisland_GNSS01 (+0.49, -0.51) m from 19 frames (30%: (+0.90, +0.19) m, 36 frames): the
sea makes the correlation weak. VPAIR: the map carries the stored shift; no further shift. ORACLE check of the HK
truth (post hoc): rotating the truth by +-2 / 4 deg, scaling it by 0.95 / 1.05 or moving it by 4 m never raises the
share of query corners with a map corner within 2 m (0.199 at the truth; AMtown02 0.328): the truth is consistent.

**VPAIR motion chain:** links below 15 inliers inside segments 2 (4 links), 6 (5) and 10 (1); segments 0, 4, 8 have
a chain from the first to the last query. By the protocol, **the rule of one view is the VPAIR main number**.

Found / near / wrong place / no answer; control = answers on the not-in-map control:

| | **HKisland01** | **HKisland_GNSS01** | **VPAIR even segments** |
|---|---|---|---|
| Queries; map | 212; hkisland 484 km2 | 211; hkisland 484 km2 | 156; vpair 1,018 km2 |
| Ours: true place in the best 300 / first after vote and count / first after the check | 1 / 0 / 0 | 2 / 0 / 0 | 28 / 0 / 28 |
| Ours, one view | 0 / 0 / 0 / 212 | 0 / 0 / 0 / 211 | **23 / 0 / 0 / 133 (main)** |
| Ours, causal | **0 / 0 / 0 / 212 (main)** | **0 / 0 / 0 / 211 (main)** | 24 / 0 / 0 / 132 |
| Ours, a later view allowed | 0 / 0 / 0 / 212 | 0 / 0 / 0 / 211 | 24 / 0 / 0 / 132 |
| Ours: control answers (one, causal, later) | 0, 0, 0 (piece 12 left out) | 0, 0, 0 (piece 12) | 0, 0, 0 (1-4 pieces per query) |
| Baseline: tile recall @1 / 5 / 20 / 100 / 300 | 43 / 75 / 108 / 154 / 193 | 46 / 82 / 133 / 205 / 211 | 53 / 72 / 80 / 95 / 104 |
| Baseline K = 20 | 86 / 1 / 0 / 125, control 0 | 98 / 0 / 0 / 113, control **1** | 75 / 0 / 0 / 81, control 0 |
| Baseline K = 50 | 92 / 0 / 0 / 120, control 0 | 109 / 0 / 0 / 102, control 0 | 81 / 0 / 0 / 75, control 0 |
| **Baseline K = 100 (declared)** | **95 / 0 / 0 / 117, control 0** | **113 / 0 / 0 / 98, control 0** | **85 / 0 / 0 / 71, control 1** |
| Baseline K = 300 | 100 / 0 / 0 / 112, control 0 | 107 / 0 / 0 / 104, control 0 | 89 / 0 / 0 / 67, control 3 |
| Overlap K = 100 against our causal rule: both / baseline only / ours only / neither | 0 / 95 / 0 / 117 | 0 / 113 / 0 / 98 | 22 / 63 / 2 / 69 |
| Time per query (median, under load): our engine; second check; baseline matching at K = 100 | 7.5 s; 1.3 s; 5.1 s | 6.7 s; 2.4 s; 5.2 s | 14.2 s; 3.7 s; 5.0 s |

- **Baseline control answers.** VPAIR K = 100: frame 162; K = 300: frames 162, 1593, 2250. They lie 0.9, 2.4 and
  5.5 m from the truth: the true place, matched through a tile more than 300 m away (the frozen 300 m removal radius
  was set for AMtown footprints of up to 133 m; a VPAIR footprint is up to 330 x 250 m). By the frozen protocol they
  count as control answers. HKisland_GNSS01 K = 20: frame 782, 1,289 m from the truth (56 inliers against the
  threshold 54.05): a real false answer at the side row K = 20.
- **Ours:** no wrong place and no control answer on any flight. On HKisland our method finds nothing.

**Bands.** HKisland by the textured land share of the image (section 11): below 0.25: 5 / 4 queries (baseline K = 100
finds 0 / 0); 0.25-0.5: 54 / 61 (36 / 35); 0.5-0.75: 152 / 146 (59 / 78); ours 0 in every band. VPAIR per even
segment (queries; ours one view; baseline K = 100; tile recall @100): 0: 25; 4; 21; 21 - 2: 29; 5; 24; 25 - 4: 27; 0;
2; 8 - 6: 30; 11; 23; 23 - 8: 28; 1; 8; 8 - 10: 17; 2; 7; 10 (`results/dv-bands.csv`).

## 13. Diagnosis of round 2 (ORACLE)

| | HKisland01 | HKisland_GNSS01 | VPAIR even | AMtown02 (round 1) |
|---|---|---|---|---|
| Misses of the main rule: not in the best 300 / in 300 not first / refused | 211 / 1 / 0 | 209 / 2 / 0 | 128 / 0 / 5 | 69 / 6 / 13 |
| True group verified (any piece, 512 bins) | 8 | 5 | 43 | 195 |
| Votes of the true bin (median) | 1 | 1 | 2 | 25 |
| Triple corners per query; found again within 3 m / chance | 96; 0.364 / 0.146 | 97; 0.381 / 0.140 | 445; 0.269 / 0.121 | 72; 0.477 / 0.159 |
| Count corners per query; found again / chance | 231; 0.523 / 0.270 | 234; 0.508 / 0.262 | 1,068; 0.416 / 0.222 | 174; 0.620 / 0.280 |
| Engine count at the true pose (median) | 20 | 20 | 171 | 51 |

- **All three flights fail in the vote**, not in the decision: the true place reaches the best 300 for 1, 2 and 28
  queries. When it does, the second check puts it first (VPAIR 28 of 28) and the rule of one view accepts 23.
- **HKisland:** about half of each image is sea; the corners of rock, vegetation and the few buildings are found again
  at 0.36-0.38 within 3 m but only 0.20 within 2 m (AMtown02: 0.33), and the true bin gets a median of 1 vote. The
  learned baseline finds 95 and 113 (K = 100) on the same queries with the same truth.
- **VPAIR:** about 445 triple corners per query (6 times AMtown) are found again at 0.27 (chance 0.12), and the cap of
  4,096 query triples uses a small share of them; segments 4 and 8 (open country; Bonn lies in segments 0-2, docs/aerial_datasets.md section 6) give almost
  nothing to either method (tile recall @100 of 8 and 8).

## 14. Caveats and files of round 2

- HKisland offsets rest on 7 and 19 confident frames; the baseline counts move little with them (found poses within
  about 1 m), ours are 0 anyway. HKisland_GNSS01 is a second campaign (October 2023) over the same islands.
- The VPAIR control of ours is per query (camera +- 400 m); the baseline control (300 m) does not cover a VPAIR
  footprint (the 4 control answers above lie on the true place).
- Two-view answers on VPAIR: segments 2, 6 and 10 have broken chains; the one-view rule is the main number.
- Times measured under load (two matchers, engine processes of this agent, other agents).
- Files (`data/work/demos/aerial_dev/`): `results/dv-<flight>-perquery.csv` (flight = HKisland01, HKisland_GNSS01,
  VPAIR-even; columns of section 8 plus `land_share` and `land_band` (HK) or `segment` (VPAIR)), `results/dv-summary.csv`,
  `results/dv-bands.csv`, `ni-dv-<flight>-t12-s0-*.csv`, `lr-<flight>-megaloc_black_r24-lg.csv`,
  `fig/dv_<flight>_map.png`, `oracle/HKisland*_offset.json`, front-end caches `cache/<flight>/`; MegaLoc databases
  `data/work/demos/aerial/maps/{vpair,hkisland}/lr/db/` (MegaLoc only). Commands: `bash scripts/aerial/dv_round2.sh`,
  then `dv_round2b.sh` (the re-run after the fault), `dv_runs.sh diag|table HKisland01 HKisland_GNSS01 VPAIR-even`.
