# The frozen method and the learned baseline on new flights (agent "devrun", 2026-11-26)

Goal (user, 2026-11-26): "I don't wanna overfit the method to this one sequence." The frozen drone-image-to-satellite-map
method of AMtown01 and the frozen learned baseline run on flights that were never used for tuning. Branch
`worktree-agent-ab6de6a86aeedabc6` (from `satellite-recog` at d064ce0).

Abbreviations: AGL = height above ground level; ENU = local east-north-up frame; RTK = real-time kinematic positioning;
NCC = normalised cross-correlation; RANSAC = random sample consensus; ORACLE = a number that uses the ground truth
(evaluation and diagnosis only; it never enters a step of a method).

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
