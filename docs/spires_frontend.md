# Front-end study on Oxford Spires: hand-held LiDAR against the TLS map (night of 2026-12-29)

Branch `exp/spires-frontend`, from `exp/spires-final` (9a545490). The engine, the key, the vote, the count check
and the decision are not changed. Only the Spires front-end, the builder of the TLS map and scripts are new.

## 1. Result

True positives / false positives / wrong places, single view. Control answers are 0 in every row of ours.

| split | queries | final design (before) | this study (`mb_g3o23sv`) | BEVPlace++ fine-tuned |
|---|---|---|---|---|
| tuning (choices made here) | 1,294 | 809 / 1 / 0 | **907 / 0 / 0** | not comparable (390 queries) |
| validation | 928 | 551 / 0 / 0 | **681 / 0 / 0** | 601 / 41 / 5, 1 control answer |
| Bodleian (scored once) | 333 | 154 / 0 / 0 | **177 / 0 / 0** | 260 / 7 / 0, 1 control answer |

| part of validation | before | after |
|---|---|---|
| Christ Church (397) | 93 | 206 |
| Keble College (342) | 312 | 313 |
| Observatory Quarter (189) | 146 | 162 |
| indoor (309) | 77 | 132 |
| outdoor (619) | 474 | 549 |

- Two changes give the gain: a denser viewpoint grid for the TLS map with a tighter merge rule, and the vertical
  from the scene in place of the IMU.
- The detectors are those of the final design. Landmarks without the top view (plane edges, 3D clusters) lost
  clearly (4.5).
- Indoors on tuning (28 of 321) and at Bodleian (4 of 42) the method stays weak.
- Round 2 (2026-12-30, section 9a): the cause indoors is the map, not the key or the list. The viewpoint grid
  gives too few viewpoints under cover. With more of them (`im_v2`, map builder only) validation rises to
  **717 / 0 / 0** with 0 control answers (indoor 132 -> 195, outdoor 549 -> 522). `im_v2` was not scored at
  Bodleian. Objects after plane removal lose end to end (9a.2). No engine value helps Spires without a cost on
  the cars (9a.3).

## 2. Terms

| term | meaning |
|---|---|
| query | one 1 s submap of the hand-held LiDAR (Hesai QT64), built by scan-to-scan registration |
| TLS map | landmarks detected in the survey-scanner cloud of one site |
| viewpoint | a position 1.6 m above a floor of the TLS cloud; a virtual 1 s submap is rendered there |
| view | the map landmarks that one viewpoint observes; views give the map statistics |
| front-end C | the detectors of the final design: `objects` (clusters above the ground, tag 0) and `topview@r03` (corners of the top-view occupancy of two height bands, tag 1) |
| merge radius, views rule | map builder: detections of all viewpoints closer than the merge radius become one landmark; it is kept if at least n views saw it |
| S, G, Fc | the three test values of the decision; the method answers if S >= 3, G >= 3 and Fc >= 3 |
| TP | answer within 2 m and 5 deg of the truth |
| FP | any other answer on the own map; wrong place: error above 15 m |
| control answer | an answer of a query on the map of another site (two control maps per query) |
| highest negative score | largest min(S, G, Fc) of a negative on a map (control queries and own queries whose pick is more than 15 m from the truth); 3 gives an answer, so 3 minus this value is the margin |
| f3@0.3, f2@0.3 | share of the query landmarks with a map landmark of the same tag within 0.3 m at the true pose, in 3D and in the horizontal plane (reads the truth; audit only) |
| CC, KC, OQ | Christ Church, Keble College, Observatory Quarter (the tuning and validation sites) |

Data rules of the night: every choice was made on the tuning sequences of CC, KC and OQ. Validation was opened
four times (sections 7, 8a and 9a.4). Bodleian was scored once with the final candidate. Blenheim and New College were not opened.
One thing to know: the stored evaluator (`final_spires_eval.truth`) loads the truth file of the Bodleian queries
into its table on every call, also for tuning rows. The table is read by query id, so no tuning or validation
number used it, and no Bodleian score existed before the one run of section 8.

## 3. Final front-end

Candidate `mb_g3o23sv` of `scripts/spires/fe_run.py`. Order of events: it was the best acceptable row on tuning
(section 5) when validation was scored for it (23:23); it was recorded as final in this file at 23:25 (commit
9ec38dca), before the Bodleian run (23:25:31). One more tuning candidate arrived after that (corners with the asym
ground, 4.4). It is worse on tuning and changed nothing.

1. Query: the stored 1 s submap of the hand-held LiDAR, as in the final design (scan-to-scan registration; the
   gyroscope removes the motion distortion and gives the start value of the registration; the start value is not
   needed, 4.3).
2. Vertical: from the planes of the submap (`scene_gravity.estimate_up_multi`, `select='prefer_z'`). No IMU levelling.
3. Landmarks: front-end C with its stored values on the levelled submap: `objects` (tag 0) and `topview@r03`
   (tag 1). The landmarks are 3D points; the detectors still need the vertical and the top view.
4. TLS map: virtual 1 s submaps at viewpoints on a 3 m grid, 1.6 m above the floors; the same detectors;
   detections merged with a radius of 0.3 m; objects kept if seen in at least 2 views, corners in at least 3.
5. Engine, key, vote, count check, map statistics from the map's own views and the decision (S, G, Fc >= 3):
   unchanged.

Selection rule used on tuning: no wrong place, no control answer, no answer that is not a TP, the highest negative
score of every map at most 2.5, then the most TP. A gain below 15 TP between neighbouring settings counts as equal.

## 4. What was measured

### 4.1 Where the reference loses (audit with the truth, tuning)

- Horizontal repeatability f2@0.3 of front-end C outdoors: 0.43 to 0.51. In 3D (f3@0.3): 0.16 to 0.28. The height of
  a landmark is the weak coordinate.
- Indoors: f2 0.18 to 0.23, f3 0.06 to 0.09.
- Outdoor corners against the raw detections of the viewpoints: f3 0.50. Against the merged map (0.6 m, 2 views):
  0.28. The map builder loses a large part of the agreement.
- The virtual scan has no occlusion test. Measured: 1 to 19 % of its points lie behind a real surface. This is not
  the main cause and was not followed.

### 4.2 Builder of the TLS map (agent "mapb", 27 candidates on tuning)

- Main effect: the density of the viewpoints. The outdoor TP rate is 0.89 for queries within 3 m of a viewpoint and
  0.56 at 4 to 6 m (5 m grid). A 3 m grid gives +60 to +75 TP. A 2.5 m grid gives no further gain.
- Merge radius 0.3 m in place of 0.6 m: +30 TP on the 5 m grid.
- Corners kept only if seen in 3 views: fewer TP by a small amount, larger margin at OQ (highest negative score
  2.33 -> 2.10). Corners seen in one view have a ratio of true to chance matches of about 10, others 16 to 77.
- No gain: other position rules for a merged landmark (best view, medoid, median); a sensor model on the map side
  (viewpoint height 1.85 m: -24 TP; with the measured range fall-off: -48 TP).
- Rules with 1 view are not safe: 0.6 m and 1 view gives 2 control answers (IMU vertical) and 1 (scene vertical).
- Neighbouring settings differ by 10 to 15 TP, and control answers appear and disappear between neighbours. 6 of
  the 27 candidates are not acceptable. The choice below used the margin, not only the count of TP.
- Cost: 2.8 times more views and about twice the landmarks per map. No measured increase of the engine time.

### 4.3 Vertical without the IMU (agent "gravity")

- `scene_gravity.estimate_up_multi`: the vertical from the planes of the submap. Wall normals are perpendicular to
  it, floor normals parallel. 1 m voxels, 5 start directions, robust weights. No IMU, no truth.
- Tilt error against the truth (tuning): scene vertical 0.48 deg median, 1.29 deg at 95 %. IMU vertical of the
  final design: 1.54 deg and 3.92 deg.
- End to end on the stored maps: IMU 809 / 1 / 0, truth vertical 823 / 0 / 0, scene vertical 823 / 0 / 0. All with
  0 control answers. So IMU levelling costs 14 TP against a perfect vertical, all outdoors, and the scene vertical
  recovers all of them.
- The gyroscope is still used to remove the motion distortion of a scan. Without it f3 of outdoor corners drops
  from 0.30 to 0.21. The start value of the registration from the gyroscope is not needed.
- Time: 113 ms median per query on one processor core.

### 4.4 Floor model and landmark height (agent "height")

- A plane fitted to the floor near the sensor, used as ground on both sides, reduces the ground difference between
  query and view from 0.13 m to 0.06 m (corners outdoors) and from 0.21 m to 0.055 m (corners indoors).
- Repeatability of corners rises: f3 0.279 -> 0.31 to 0.34 outdoors, 0.094 -> 0.12 to 0.16 indoors, 0.045 -> 0.175
  on the upper floor of Christ Church.
- End to end the gain is small on the 5 m builder: best acceptable rows 821 and 822 TP against 811 for the
  reference through the same runner (+10, inside the spread between variants). The pure plane loses corners at
  sunken lawns (CC outdoors: 56 corners per query in place of 92) and gives 2 control answers in one variant.
- Reason: the views gain repeatability too, so the levels of the map rise with the counts of the queries.
- On the final candidate (3 m grid, scene vertical) the asym ground for corners gives no gain: 894 / 0 / 0 against
  907 / 0 / 0, Christ Church 122 against 138, highest negative score at OQ 2.30 against 1.98. With the objects at a
  canonical height above the plane: 858 / 0 / 0. The +10 TP on the 5 m builder were inside the gain of the dense
  grid or noise. The stored detectors stay.

### 4.5 Landmarks without the top view: plane edges and 3D clusters (agent "planes"; negative)

- Edges where two planes meet: f3@0.3 outdoors 0.46 to 0.47 (corners of front-end C: 0.28), but only 25 to 29 per
  query (front-end C: about 170 landmarks).
- End to end no variant of edges, vertical-wall edges, poles or 3D clusters reaches the reference: 418 to 646 TP
  against 809. One variant gave a wrong place. Corners placed at floor + 1 m gave 3 control answers.
- The method needs many landmarks per query. Few exact landmarks lose against many moderate ones.
- Check failed, stated openly: the end-to-end runner of this agent gives counts that differ from the lead's runner
  on 1,703 of 3,882 rows for the same map (by 1 to 5 counts). The cause was not found. The rows of this agent for
  front-end C are not used. Its negative result stands: the gap (160 to 390 TP) is far above this difference.

### 4.6 Map statistics from rendered views with a sensor model (agent "views"; negative)

- Idea: views that look like a real query (measured range fall-off of the hand-held sensor) could lower the strict
  level at Christ Church.
- Result: no. Own queries at CC whose pick is more than 30 m from the truth reach counts of 29.2 (90 %) and 36.8
  (maximum). The level of s there is 39.9. The level is not too strict; a lower level would be dangerous.
- At KC and OQ the stored views are too light for negatives of the same site: 25 to 27 % of them lie above the
  90 % value of the views (nominal 10 %).
- The statement "too heavy" in `spires_final.md` section 6.2 comes from the control queries, which dominate the
  negatives there. It needs a correction.
- Measured sensor facts: share of points beyond 20 m 0.073 (real) against 0.188 (virtual); kept share by range 1.0
  below 10 m, 0.81 at 10 m, 0.41 at 20 m, 0.12 at 50 m.

## 5. Candidates on tuning (1,294 queries, single view, 2,588 control runs)

All rows from the lead's runner `scripts/spires/fe_run.py`. The reference row reproduces `spires_final.md` to the
digit, and a rerun under another name gives identical rows.

| candidate | query vertical | viewpoint grid | merge radius | views rule (objects, corners) | TP | FP | wrong place | control answers | TP CC / KC / OQ | TP indoor / outdoor | highest negative score CC / KC / OQ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref (final design) | IMU | 5 m | 0.6 | 2, 2 | 809 | 1 | 0 | 0 | 62 / 594 / 153 | 15 / 794 | 0.95 / 2.30 / 1.97 |
| m03o2 | IMU | 5 m | 0.3 | 2, 2 | 839 | 0 | 0 | 0 | 99 / 593 / 147 | 22 / 817 | 1.49 / 1.51 / 2.72 |
| m03o1 | IMU | 5 m | 0.3 | 1, 1 | 845 | 0 | 0 | 0 | 96 / 596 / 153 | 26 / 819 | 1.13 / 2.09 / 2.55 |
| m06o1 | IMU | 5 m | 0.6 | 1, 1 | 822 | 2 | 0 | **2** | 71 / 594 / 157 | 18 / 804 | 1.10 / 2.31 / 3.65 |
| g_scene2 | scene | 5 m | 0.6 | 2, 2 | 823 | 0 | 0 | 0 | 68 / 599 / 156 | 14 / 809 | 0.52 / 2.30 / 2.35 |
| g_scene2_m03o2 | scene | 5 m | 0.3 | 2, 2 | 868 | 1 | 0 | **1** | 112 / 600 / 156 | 24 / 844 | 1.80 / 1.90 / 3.06 |
| g_scene2_m03o1 | scene | 5 m | 0.3 | 1, 1 | 862 | 2 | 0 | 0 | 103 / 600 / 159 | 25 / 837 | 1.15 / 1.63 / 2.23 |
| g_scene2_m06o1 | scene | 5 m | 0.6 | 1, 1 | 840 | 0 | 0 | **1** | 81 / 600 / 159 | 16 / 824 | 0.83 / 1.83 / 3.20 |
| mb_g3o2 | IMU | 3 m | 0.3 | 2, 2 | 902 | 0 | 0 | 0 | 131 / 606 / 165 | 27 / 875 | 0.98 / 2.62 / 2.33 |
| mb_g3o23 | IMU | 3 m | 0.3 | 2, 3 | 904 | 0 | 0 | 0 | 141 / 602 / 161 | 27 / 877 | 1.92 / 1.80 / 2.10 |
| **mb_g3o23sv** | scene | 3 m | 0.3 | 2, 3 | **907** | 0 | 0 | 0 | 138 / 605 / 164 | 28 / 879 | 0.91 / 1.79 / 1.98 |
| mb_g3m02o2 | IMU | 3 m | 0.2 | 2, 2 | 908 | 0 | 0 | 0 | 139 / 604 / 165 | 34 / 874 | 2.04 / 2.20 / 2.40 |
| mb_g25o2 | IMU | 2.5 m | 0.3 | 2, 2 | 901 | 0 | 0 | 0 | 123 / 604 / 174 | 35 / 866 | 0.69 / 2.24 / 2.70 |
| mb_g25m02o2 | IMU | 2.5 m | 0.2 | 2, 2 | 914 | 0 | 0 | 0 | 141 / 606 / 167 | 38 / 876 | 1.96 / 2.62 / 2.83 |
| hc_g3o23sv_asym (corners with asym ground) | scene | 3 m | 0.3 | 2, 3 | 894 | 0 | 0 | 0 | 122 / 605 / 167 | 27 / 867 | 2.03 / 1.84 / 2.30 |
| hc_g3o23sv_asym_canon (and objects at plane height) | scene | 3 m | 0.3 | 2, 3 | 858 | 0 | 0 | 0 | 92 / 600 / 166 | 15 / 843 | 1.43 / 1.54 / 2.30 |

- Rows with a control answer are not acceptable (bold count).
- The FP of `ref` and the FPs of the 5 m rows are near answers at OQ (3.1 to 3.4 m from the truth).
- `mb_g3o23sv` has the largest margin on every map among the rows above 900 TP, and no answer that is not a TP.
- Levels that its maps give (count s / geometry g): CC 41.3 / 14.0, KC 25.4 / 17.5, OQ 18.2 / 13.5. Landmarks per
  map: 13,452 / 13,435 / 11,644. Views: 995 / 613 / 374.

## 6. What stays weak

- Indoors: 28 of 321 tuning queries. The true place is in the list of 50 hypotheses for 95 of them only. For 289
  the count at the true pose is below the level of the map: too few landmarks repeat (9a.1). A longer list or
  another key does not help.
- Christ Church: 138 of 441. The level of s is 41.3 there and is justified by the real negatives (4.6).
- The views at OQ hold about a third of the corners of a real query (54 to 64 against 182). 28 % of the OQ
  negatives lie above the 90 % value of the views (nominal 10 %). The decision still holds at the level 3 (highest
  negative score 1.98), but the statistics are not calibrated there.

## 7. Validation

Validation: 928 queries of other sequences of CC, KC and OQ; 1,856 control runs. Single view.

| row | TP | FP | wrong place | control answers | TP CC / KC / OQ (of 397 / 342 / 189) | TP indoor / outdoor (of 309 / 619) | highest negative score CC / KC / OQ | R100 |
|---|---|---|---|---|---|---|---|---|
| final design (`ref`), stored row | 551 | 0 | 0 | 0 | 93 / 312 / 146 | 77 / 474 | | 64.0 |
| final design through `fe_run.py` (check of the runner) | 551 | 0 | 0 | 0 | 93 / 312 / 146 | 77 / 474 | | 64.0 |
| **`mb_g3o23sv`** | **681** | 0 | 0 | 0 of 1,856 | 206 / 313 / 162 | 132 / 549 | 0.60 / 1.67 / 1.56 | 74.5 |
| BEVPlace++ fine-tuned (stored row) | 601 | 41 | 5 | 1 of 928 | | | | 1.4 |
| final design with earlier views (stored row) | 604 | 0 | 0 | 0 | 79 / 338 / 187 | | | 68.5 |

- R100: recall at a decision level that gives no answer on any negative (definition of `spires_final.md`).
- The gain is at Christ Church (93 -> 206) and indoors (77 -> 132). Keble and OQ were near their limit before.
- Validation was opened twice for single view: once for the reference (check of the runner, result known before)
  and once for `mb_g3o23sv`, after it was fixed on tuning. The third look is the row with earlier views (8a). No
  other candidate was run on validation and nothing was changed after.

## 8. Bodleian Library 02 (scored once)

Bodleian Library 02 is the opened test site. Nothing was chosen on it. The final candidate was scored once
(`scripts/spires/fe_chain.sh bod mb_g3o23sv`, 2026-12-29 23:25). Before that run only its inputs were made: the
landmarks of the 333 queries, the 3 m viewpoint grid (1,591 viewpoints), the map (39,105 landmarks: 29,369 objects,
9,736 corners) and the map statistics. Control runs: the Bodleian queries on the three development maps (999) and
the tuning queries on the Bodleian map (1,294).

| row | TP | FP | wrong place | control answers | TP indoor (of 42) | TP outdoor (of 291) | R100 |
|---|---|---|---|---|---|---|---|
| final design, single view (stored row) | 154 | 0 | 0 | 0 of 2,293 | 4 | 150 | 62.8 |
| **`mb_g3o23sv`**, single view | **177** | 0 | 0 | 0 of 2,293 | 4 | 173 | 72.7 |
| BEVPlace++ fine-tuned (stored row) | 260 | 7 | 0 | 1 of 2,293 | | | 42.0 |

- Levels that the Bodleian map gives: s 38.97, g 16.6, F 4.61 (1,591 views).
- The gain is +23 TP, all outdoors. BEVPlace++ fine-tuned still finds more places there (260), with 7 FP and 1
  control answer.
- R100 is 72.7 %: 242 of 333 queries have a right pose with a score above every negative. The decision at the
  level 3 answers 177 of them.
- The row with earlier views: section 8a.

## 8a. Row with earlier views (follow-up of 2026-12-30; nothing chosen on it)

The final candidate with the accumulated query of the final design (`fe_run.py --acc`): the query joins the
landmarks of the earlier views of the last 60 m; the map statistics come from accumulated map views of a virtual
walk on the viewpoint grid. Spires value: the walk takes its node step from the viewpoint grid, so on the 3 m grid
an earlier view falls every 9 m (3 nodes; 10 m in the final design), up to 60 m (20 nodes). No value was tuned.
The path reproduces the stored row of the final design on tuning (862 / 2 / 0, 1 control answer; map statistics
bit-identical). Bodleian was scored once for this row (2026-12-30 00:24).

| split | row | TP | FP | wrong place | control answers | TP indoor / outdoor |
|---|---|---|---|---|---|---|
| tuning (1,294) | final design, earlier views (stored) | 862 | 2 | 0 | 1 of 2,588 | |
| tuning | `mb_g3o23sv`, earlier views | 829 | 3 | 0 | 0 of 2,588 | 52 / 777 |
| tuning | `mb_g3o23sv`, single view | 907 | 0 | 0 | 0 of 2,588 | 28 / 879 |
| validation (928) | final design, earlier views (stored) | 604 | 0 | 0 | 0 of 1,856 | |
| validation | `mb_g3o23sv`, earlier views | 586 | 0 | 0 | 0 of 1,856 | 111 / 475 |
| validation | `mb_g3o23sv`, single view | 681 | 0 | 0 | 0 of 1,856 | 132 / 549 |
| Bodleian (333) | final design, earlier views (stored) | 159 | 1 | 0 | | |
| Bodleian | `mb_g3o23sv`, earlier views | 185 | 3 | 0 | 0 of 2,293 | 18 / 167 |
| Bodleian | `mb_g3o23sv`, single view | 177 | 0 | 0 | 0 of 2,293 | 4 / 173 |

| site | tuning, earlier views: TP of queries | validation, earlier views: TP of queries | level of s, single view | level of s, earlier views |
|---|---|---|---|---|
| Christ Church | 1 of 441 | 63 of 397 | 41.3 | 173.1 |
| Keble College | 636 of 661 (3 FP) | 334 of 342 | 25.4 | 71.6 |
| Observatory Quarter | 192 of 192 | 189 of 189 | 18.2 | 42.6 |

- Keble and Observatory Quarter are close to complete with earlier views. Christ Church collapses: the accumulated
  map views of the dense grid give a level of s of 173, and the real accumulated queries there stay below it.
- The 3 FP on tuning are near answers at Keble: position error 0.4 to 1.0 m, rotation error 5.2 to 5.6 deg (limit
  5 deg). The 3 FP at Bodleian were not inspected.
- Validation was opened a third time for this row. Nothing was changed after it.
- A per-site union (single view where it answers, else earlier views) was not computed; it would be a choice on
  these results.

## 9. Regression of the car and forest results, run time

Regression (`data/work/cleanup/regress.py run --repo <this branch> --tag fe29_frontend`, then `compare`; 1,382 rows):

| part | rows | answers | differences against `mr29_mr`, `mr29_devel`, `rtf1` |
|---|---|---|---|
| KITTI 13 | 422 | 195 | 0 |
| NCLT 2012-05-26 on 2012-01-15 | 422 | 328 | 0 |
| Wild-Places Venman | 538 | 537 | 0 |

- No numeric value differs. Run twice: at 7a73329b (tag `fe29_frontend`) and at 447b0032 (tag
  `fe29_frontend_final`). The commits after 447b0032 change only `docs/` and `scripts/spires/`.
- `git diff 9a545490 HEAD` is empty for `src/ellipse_recog/core`, the GPU kernels, `methods`, `configs` and the
  frozen held-out files. The branch adds files under `scripts/spires/`, `src/ellipse_recog/landmarks/` and `docs/`.

Run time per query (processor, one thread, median; validation queries):

| stage | time |
|---|---|
| scene vertical (`estimate_up_multi`) | 102 ms |
| objects, bench detector | 309 ms |
| top-view corners, bench detector | 123 ms |
| engine, count check and decision (shared GPU lock, not a clean time) | 4.7 ms median, 7.1 ms at 95 % |

- The detectors are those of the final design. Their GPU form exists (`frontend_cuda`, 3.7 ms for objects and
  corners, `spires_final.md` section 8). It was not rerun with the scene vertical.
- Path of the scene vertical to the GPU: one pass that adds the first and second moments of the points per 1 m
  voxel (the same scatter step as the ground grid of `frontend_cuda`), a 3 x 3 eigen-solve per voxel, then the
  robust iterations on a few thousand voxel normals. Estimate: below 1 ms. Not built, not measured.
- The engine time did not rise with the larger maps (4.4 ms for `ref` on the same runs).
- Map side, offline: 2 to 3 minutes per site for the detection on the 3 m grid (one processor worker).

## 9a. Round 2 (2026-12-30): indoor audit, objects after plane removal, engine values as a diagnostic

All choices of round 2 are on the tuning sequences. The candidate that was scored at Bodleian (`mb_g3o23sv`) did
not change. One new candidate came out of round 2: `im_v2`, the same front-end with more viewpoints under cover
in the TLS map (9a.4). Validation was opened once for it (look 4). Bodleian was not opened in round 2.

### 9a.1 Why indoor queries get no answer (audit with the truth; `scripts/spires/fe_indoor_audit.py`)

The audit replays the engine rules on the processor for all 321 indoor tuning queries and 300 outdoor ones, with
the maps and landmarks of `mb_g3o23sv`. Its replayed count at the stored pick equals the stored count on 40 of 40
queries.

| group | queries | landmarks per query (objects / corners) | repeatable in 3D within 0.3 m (objects / corners) | count s at the TRUE pose | level of s of the map |
|---|---|---|---|---|---|
| indoor, Christ Church | 261 | 30 / 102 | 3 / 6 | 8.9 | 41.3 |
| indoor, Keble College | 60 | 12 / 42 | 1 / 2 | 2.8 | 25.4 |
| outdoor, Christ Church | 50 | 36.5 / 90 | 9.5 / 38 | 45.9 | 41.3 |
| outdoor, Keble College | 188 | 51.5 / 141.5 | 18 / 60.5 | 75.8 | 25.4 |
| outdoor, Observatory Quarter | 62 | 88 / 165 | 24 / 60 | 79.5 | 18.2 |

Medians per query. Exclusive classes of the 321 indoor queries:

| class | indoor queries |
|---|---|
| count at the true pose below the level of s: no list, key or vote can give an answer | 289 |
| keys of true triples do not meet, or no vote at the true pose | 0 |
| true pose outside the first 50 hypotheses, with a count that would pass | 0 |
| right pick in the list, fails one test (Fc) | 4 |
| answered | 28 |

- The lever indoors is the number of landmarks that repeat between the hand-held submap and the map (7 % of the
  landmarks indoors, 30 to 40 % outdoors). The count must rise by a factor of 2.7 to 11.8 (quartiles).
- A longer hypothesis list gains 0 queries (measured). A better key gains 0 (measured): every true triple meets
  its map key. Lower levels would gain at most 19 queries at 0.75 of the level (estimate; the effect on control
  answers was not measured).
- All 28 answers are in the lowest third of the height of each site. The upper floors (215 queries) give none.
- Check by the lead with an independent count (any tag, no cap): 287 of 321 indoor queries have fewer repeatable
  landmarks than the level. This agrees.

### 9a.2 Objects after the removal of large planes (`landmarks/plane_objects.py`, `scripts/spires/fe_planeobj.py`)

Idea of the user: as the ground is removed on the cars, remove the large planes (floor, ceiling, walls above a size
limit) and cluster the rest into objects, in the hand-held submap and in the views of the TLS map alike. Detector:
0.10 m voxels, planar 0.5 m cells grown into regions, regions above `plane_area` removed within a band, the rest
clustered by connected components, landmark = 3D centroid. Voxel reductions only, so it can run on the GPU.
Processor: 100 to 130 ms per query.

Audit with the truth (300 tuning queries, map from the 5 m grid views, merge 0.3 m, 2 views; landmarks per query
that have a map landmark within 0.3 m in 3D):

| detector | per query, indoor / outdoor | repeatable per query, indoor / outdoor | chance share at false poses, indoor / outdoor |
|---|---|---|---|
| stored objects | 23.5 / 50 | 1.6 / 10.0 | 0.001 / 0.004 |
| same clustering without plane removal | 24.5 / 57.5 | 2.0 / 12.2 | 0.002 / 0.004 |
| `objects_pr`, default (coarse) | 37 / 78 | 2.9 / 18.4 | 0.002 / 0.005 |
| `objects_pr`, dense (`po15`) | 60.5 / 225.5 | 10.3 / 74.5 | 0.004 / 0.008 |

The plane removal works as a detector: it adds about 50 % repeatable landmarks to the same clustering, and the
dense setting gives 6 to 7 times the repeatable objects. End to end it loses in all six variants:

| candidate (tuning, 1,294 queries) | TP | FP | wrong place | control answers | TP CC / KC / OQ | TP indoor / outdoor | highest negative score CC / KC / OQ | level of s CC / KC / OQ |
|---|---|---|---|---|---|---|---|---|
| `mb_g3o23sv` (final candidate) | 907 | 0 | 0 | 0 | 138 / 605 / 164 | 28 / 879 | 0.91 / 1.79 / 1.98 | 41.3 / 25.4 / 18.2 |
| `po_a_def`: coarse `objects_pr` in place of the stored objects | 864 | 0 | 0 | 0 | 101 / 602 / 161 | 20 / 844 | 0.98 / 1.59 / 1.85 | 49.5 / 29.3 / 20.8 |
| `po_b_def`: coarse `objects_pr` added as a third tag | 848 | 0 | 0 | 0 | 119 / 599 / 130 | 25 / 823 | 0.49 / 1.67 / 2.20 | 53.9 / 33.3 / 21.2 |
| `po_a_po15`: dense `objects_pr` in place of the stored objects | 760 | 0 | 0 | **2** | 0 / 598 / 162 | 5 / 755 | 0.53 / 1.89 / 3.67 | 142.6 / 65.6 / 38.3 |
| `po_b_po15`: dense `objects_pr` added as a third tag | 755 | 0 | 0 | 0 | 2 / 592 / 161 | 6 / 749 | 0.84 / 1.54 / 2.44 | 138.8 / 66.9 / 31.0 |
| `po_a_iso`: sparse `objects_pr` in place of the stored objects | 867 | 1 | 0 | 0 | 102 / 604 / 161 | 27 / 840 | 0.97 / 1.40 / 1.76 | 45.1 / 26.8 / 17.3 |
| `po_b_iso`: sparse `objects_pr` added as a third tag | 841 | 0 | 0 | **1** | 113 / 595 / 133 | 26 / 815 | 0.66 / 1.35 / 3.11 | 50.1 / 32.1 / 19.7 |

Sparse = a cluster is kept only if its centroid stands off every removed plane except the floor by 0.3 m, and no
larger kept cluster lies within 1.0 m (33 to 102 per query). The one FP of `po_a_iso` is a near answer at
Observatory Quarter (2.5 m, 5.7 deg).

- Why: every added landmark raises the level that the map gives more than it raises the count of the real query.
  At Christ Church with the dense setting the right picks have a count of 132 (median; quartiles 102 and 169)
  against a level of 138.8. With the final candidate: 49 (42 and 61) against 41.3.
- The views do not hold more of these landmarks than the queries (lead's count: 144 / 196 / 229 per view at CC /
  KC / OQ against 153 / 253 / 270 per outdoor query). The level rises because a map view is made of the map's own
  landmarks: all of them repeat. A real query repeats 30 to 40 % of its landmarks outdoors and 7 % indoors. Real
  negatives at Christ Church also reach high counts with the dense landmarks (up to 141): small clusters along
  similar walls match at wrong places.
- The same pattern showed three times in this study: the row with earlier views (8a), the floor plane (4.4) and
  these objects. More landmarks do not help while the share that repeats stays the same.
- The engine takes a third tag with no change: the count check matches by tag.

### 9a.3 Engine values as a diagnostic

No default was changed and nothing is adopted. The values were overridden at method construction by options of
`scripts/spires/fe_engine_diag.py` (Spires) and `scripts/spires/fe_engine_cars.py` (cars: a wrapper of the stored
regression runner). With no override both reproduce the stored rows exactly (Spires: all 3,882 rows of the
`mb_g3o23sv` run and its statistics files; KITTI and NCLT: 844 rows of tag `mr29_mr`; Riverside03: 300 rows of
the stored run). The map-only step was rerun for every setting, because the map statistics use the same values.

Noise first. The map keeps a random 80 % of its tuples per cell. Another seed of this draw, with no value
changed, gives:

| seed of the map tuple selection | TP | FP | wrong place | control answers | TP CC / KC / OQ |
|---|---|---|---|---|---|
| default | 907 | 0 | 0 | 0 | 138 / 605 / 164 |
| 1 | 893 | 0 | 0 | 0 | 129 / 604 / 160 |
| 2 | 895 | 0 | 0 | 0 | 130 / 603 / 162 |

A difference of 14 TP on Spires tuning is therefore noise. Almost all of it is at Christ Church.

Spires tuning, one value changed at a time (1,294 queries, 2,588 control runs; FP 0 and wrong place 0 unless
stated):

| value | default | settings tried: TP | note |
|---|---|---|---|
| hypothesis list (`engine.groups`) | 50 | 64: 900 | 64 is the limit of the GPU kernels; 100 and more cannot run |
| count check on the first n (`lmrule.top`) | 5 | 10: 908; 20: 915; 50: 910 | highest negative score at OQ 2.07 to 2.18 |
| query triples kept (`query_cap`) | 1,024 | 2,048: 887 with **1 control answer**; 4,096: 896 | |
| neighbours on the query side (`query_take`) | 8 | 10: 890 | 8.3 ms per query |
| neighbours on the map side (`take`) | 8 | 6: 887; 10: 908 with **1 FP and 1 control answer** | map tuples rebuilt; 11.3 ms |
| key gate (`hash_radius`) | 0.8 m | 1.0: 909; 0.6: 906 | |
| vote cell, vote angle | 3 m, 10 deg | 2 m: 901; 4 m: 894; 5 deg: 900 | |
| count radius of the vote stage | 0.8 m | 0.5: 909 | |
| cell cap | 256 | 1,024: 902 | |
| shortest side of a triple (`min_span`) | 4 m | 2: 895; 3: 896 | map tuples rebuilt |
| longest side of a triple (`max_span`) | 40 m | 25: 915; 20: 898 | map tuples rebuilt |
| neighbourhood radius | 25 m | 15: 895 | map tuples rebuilt |
| map tuple selection, share dropped | 0.2 | 0: 888 with **1 FP** | |
| count check on 20 and longest side 25 m together | | **925**, 0 control answers | highest negative score at OQ 2.66 (above the limit 2.5 of this study) |

- No single value leaves the noise band. The combination is 18 above the default and 30 above the other seeds,
  with a smaller margin at Observatory Quarter. It is a candidate for a decision, not a result.
- Hypothesis list (audit with the truth): with 50 hypotheses the true place is in the list for 95 of 321 indoor
  and 947 of 973 outdoor queries; in every one of these cases it is among the first 5. With 64: 95 and 948. The
  list length is not a lever.
- Indoors the pick is at the true pose for 91 queries; the decision refuses 63 of them (too few repeatable
  landmarks for the levels, 9a.1).

The same values on the car development sets (300 queries each; KITTI 13 on its own map, NCLT 2012-05-26 on the
2012-01-15 map, MulRan Riverside03 on Riverside01):

| setting | KITTI 13 single scan: TP | NCLT single scan: TP | NCLT accumulated: answers / TP / FP | Riverside03: answers / within 2 m / 2 to 15 m / wrong place | Riverside control answers |
|---|---|---|---|---|---|
| default | 136 | 220 | 108 / 102 / 6 | 148 / 91 / 57 / 0 | 0 of 100 |
| hypothesis list 64 | 136 | 220 | 107 / 102 / 5 | 150 / 92 / 58 / 0 | 0 |
| count check on 10 | 136 | 223 | 108 / 102 / 6 | 149 / 91 / 58 / 0 | 0 |
| count check on 20 | 136 | 224 | 108 / 102 / 6 | 149 / 91 / 58 / 0 | 0 |
| count check on 50 | 136 | 224 | 108 / 102 / 6 | 148 / 91 / 57 / 0 | 0 |
| count check on 20 and longest side 25 m | 138 | 216 | 106 / 102 / 4 | 129 / 79 / 50 / 0 | 0 |
| longest side 25 m alone | 137 | 208 | 103 / 99 / 4 | 127 / 77 / 50 / 0 | 0 |

- The one Spires candidate outside the noise band (count check on 20 with longest side 25 m, +18 on Spires) is not
  neutral on the cars: Riverside03 loses 19 answers (12 of them within 2 m) and NCLT single scan loses 4 TP; KITTI
  gains 2. By the rule of this diagnostic it does not count. The longest side of 25 m alone loses 12 TP on NCLT
  and 21 answers on Riverside03.
- The count check on 20 alone is the only value that is neutral or better everywhere (Spires +8, NCLT +4, KITTI
  and Riverside the same). Its Spires gain is inside the noise.
- Result of the diagnostic: no engine value tested helps Spires and is at least neutral on the cars. One engine
  value set for all domains costs Spires nothing that was measured here.

- Single-scan rows have 0 FP on KITTI and NCLT in every setting. KITTI accumulated: 59 of 59 in every row. The
  Riverside answers at 2 to 15 m are the known offsets of the MulRan truth (`docs/mulran_truth_check.md`).
- Times were taken under a shared GPU lock on a loaded machine (6 to 12 ms per query); they are not clean times.

### 9a.4 Viewpoints under cover for the TLS map (`scripts/spires/fe_indoormap.py`, `fe_twomaps.py`)

Finding of the audit: the 3 m grid gives few viewpoints indoors. The floor rule of the viewpoint generator wants
free space of 2.2 m above a 0.5 m disc of floor. Furniture breaks this test: near the upper-floor queries of
Christ Church 71 % of the 0.5 m floor cells fail it. The builder keeps a landmark only if 2 views (objects) or 3
views (corners) saw it, so rooms with one viewpoint give almost no map landmarks.

Viewpoint sets (made from the TLS cloud only; "under cover" = at least 10 TLS points in a column of 0.5 m radius
between 0.5 and 12 m above the viewpoint):

| set | content | views CC / KC / OQ |
|---|---|---|
| stored | 3 m grid of the final candidate | 995 / 613 / 374 |
| V1 | stored + viewpoints under cover of a 1.5 m grid | 1,457 / 823 / 576 |
| V2 | V1 + viewpoints under cover of a 1.5 m grid with a relaxed floor rule (disc 0.25 m, free space 1.8 m) | 1,756 / 945 / 775 |

Coverage of the indoor tuning queries (audit with the truth): median distance to the nearest viewpoint / median
number of viewpoints within 5 m.

| queries | stored | V1 | V2 |
|---|---|---|---|
| Christ Church indoor, lowest third of the height (70) | 1.5 m / 3 | 0.8 m / 13 | 0.8 m / 17 |
| Christ Church indoor, middle third (23) | 2.6 m / 2 | 1.4 m / 11 | 0.8 m / 18 |
| Christ Church indoor, highest third (168) | 2.9 m / 1 | 1.3 m / 6 | 1.0 m / 11 |
| Keble College indoor, highest third (33) | 2.4 m / 1 | 0.8 m / 10 | 0.7 m / 14 |

One map per site (tuning, 1,294 queries, 2,588 control runs; merge rule and query side as in the final
candidate; FP 0, wrong place 0 and control answers 0 unless stated):

| candidate | TP | TP CC / KC / OQ | TP indoor / outdoor | TP CC upper floor (168) | highest negative score CC / KC / OQ | level of s CC / KC / OQ |
|---|---|---|---|---|---|---|
| `mb_g3o23sv` (final candidate) | 907 | 138 / 605 / 164 | 28 / 879 | 0 | 0.91 / 1.79 / 1.98 | 41.3 / 25.4 / 18.2 |
| `im_v1` (V1) | 914 | 152 / 609 / 153 | 47 / 867 | 1 | 1.03 / 2.48 / 1.56 | 43.2 / 25.9 / 27.6 |
| `im_v1_o22` (V1, corners in 2 views) | 905 | 139 / 609 / 157 | 47 / 858 | 0 | 1.90 / 2.15 / 2.54 | 47.0 / 27.6 / 27.4 |
| `im_v1r8` (V1, added views keep detections within 8 m) | 906 | 138 / 606 / 162 | 36 / 870 | 0 | 1.02 / 1.83 / 2.86 | 41.7 / 25.7 / 18.8 |
| `im_v1r5` (the same within 5 m) | 912, **1 FP** | 143 / 605 / 164 | 35 / 877 | 0 | 2.04 / 1.89 / 2.21 | 41.1 / 25.3 / 17.2 |
| `im_v1g10` (stored + 1.0 m grid under cover) | 910 | 141 / 609 / 160 | 60 / 850 | 8 | 1.18 / 2.50 / 1.75 | 46.4 / 25.6 / 30.7 |
| **`im_v2`** (V2) | **929** | 152 / 609 / 168 | **62** / 867 | 13 | 1.02 / 1.81 / 2.24 | 44.8 / 25.2 / 27.0 |

Seeds of the map tuple selection (default / 1 / 2): `im_v2` 929 / 935 / 929 with indoor 62 / 71 / 61, no FP, no
control answer, highest negative score at most 2.28. `mb_g3o23sv`: 907 / 893 / 895. The gain of `im_v2` is 22 to
42 TP at the same seed, all of it indoors. This is above the noise of 14.

- With V2 the true place is in the list of 50 hypotheses for 245 to 249 of the 321 indoor queries (stored grid:
  95). Retrieval indoors was limited by the coverage of the map, not by the key or by the length of the list.
- The decision then refuses most of them. On the upper floor of Christ Church the median number of repeatable
  landmarks rises from 6 to 38, and the level of s of the whole-site map is 44.8.
- Lead's check: the V2 inputs hold the stored 3 m views unchanged (viewpoints and detections identical at all
  three sites); the runner is the unchanged `fe_run.py`.

Two maps per site (diagnostic; `fe_twomaps.py`). The level of a map comes from its own views. Views in the open
hold many landmarks and set a high level for the whole site. A second map from the viewpoints under cover alone
(`im_in_v2`) has the levels of s 27.2 / 15.6 / 26.8. Rule tested: a query has an answer if either map of the site
answers by the unchanged decision; if both answer, the one with the larger min(S, G, Fc) is taken. Control runs:
both maps of the two other sites (5,176).

| pair (tuning) | TP | FP | wrong place | control answers | TP CC / KC / OQ | TP indoor / outdoor | TP CC upper floor |
|---|---|---|---|---|---|---|---|
| `mb_g3o23sv` alone | 907 | 0 | 0 | 0 of 2,588 | 138 / 605 / 164 | 28 / 879 | 0 |
| `mb_g3o23sv` + `im_in_v2` | 1,006 | 0 | 0 | 0 of 5,176 | 228 / 612 / 166 | 121 / 885 | 62 |
| the same, seed 1 | 981 | 0 | 0 | 0 | 204 / 612 / 165 | 106 / 875 | |
| the same, seed 2 | 1,004 | 0 | 0 | **1** | 224 / 613 / 167 | 124 / 880 | |
| `im_v2` + `im_in_v2` | 993 | 0 | 0 | 0 | 212 / 612 / 169 | 124 / 869 | 66 |
| `im_out_v2` (viewpoints in the open only) + `im_in_v2` | 1,010 | 0 | 0 | 0 | 231 / 612 / 167 | 120 / 890 | 62 |

- The pair gains 88 to 109 TP at the same seed, four times the indoor answers. Where both maps answer
  (736 queries) they never disagree. Lead's own scoring of the stored results agrees (1,006 / 0 / 0).
- It is NOT acceptable as it is: the map under cover of Keble College has a highest negative score of 2.43 /
  2.68 / 3.52 over the three seeds, and the last one is a control answer (an outdoor query of Observatory Quarter,
  Fc 3.52). The map under cover of Christ Church stays at 2.24 to 2.35, the whole-site maps at 2.07 or below.
  A small map of light views gives levels that heavy queries of another site can pass.
- One repair was tested and failed (`fe_statviews.py`): the statistics of the map under cover from the views of
  the whole site (all V2 viewpoints with the landmarks of `im_v2`), so that heavy views in the open are among the
  negatives. The level of s at Keble rises only from 15.6 to 16.5 - 18.4. The same control query still gets an
  answer at seed 2 (3.27), seed 1 stays at 2.76, and the pair loses about 35 TP (970 / 968 / 968). Real negatives
  reach a count of 20.9 on this map; its views reach 13.5. The pair of two disjoint maps (in the open, under
  cover) gives 1,010 / 1,002 / 1,018 with the same control answer at seed 2.
- Upper floor of Christ Church with the map under cover: 126 of 168 picks are at the true pose, their count s is
  30 / 35 / 39 (quartiles) against the level 27.2, and 62 are answered; G or Fc refuse the others. Upper floor of
  Keble College (33 queries): at most 8 repeatable landmarks, 1 pick at the true pose, no answer on any map.

Validation of the one candidate of round 2 (`im_v2`; fixed on tuning with three seeds, then run once, 2026-12-30
01:15; 928 queries, 1,856 control runs, single view):

| row (validation) | TP | FP | wrong place | control answers | TP CC / KC / OQ | TP indoor / outdoor (of 309 / 619) | highest negative score CC / KC / OQ | R100 |
|---|---|---|---|---|---|---|---|---|
| `mb_g3o23sv` (section 7) | 681 | 0 | 0 | 0 of 1,856 | 206 / 313 / 162 | 132 / 549 | 0.60 / 1.67 / 1.56 | 74.5 |
| **`im_v2`** | **717** | 0 | 0 | 0 of 1,856 | 233 / 317 / 167 | **195** / 522 | 0.78 / 2.51 / 1.36 | 81.2 |
| BEVPlace++ fine-tuned (stored row) | 601 | 41 | 5 | 1 of 928 | | | | 1.4 |

- Indoors +63 (Christ Church 105 -> 164 of 253, Keble 27 -> 31 of 56). Outdoors -27: 38 outdoor queries of the
  sequence Christ Church 05 lose their answer. Their pick is still right; the test G refuses 37 of them. The
  added views raise the level of g at Christ Church from 14.0 to 19.0.
- The margin at Keble College is smaller: highest negative score 2.51 (1.67 before); 3 gives an answer.
- So one map per site trades outdoor answers for indoor answers through the common level. Two maps per site
  would avoid the trade, but the map under cover is not safe as built (above).

## 10. Proposals that need the user's decision

1. **Take the builder of the TLS map into the Spires domain values**: 3 m viewpoint grid, merge radius 0.3 m,
   objects in at least 2 views, corners in at least 3. These are values of the Spires map builder
   (`tls_e2e.MERGE_RADIUS`, `MIN_OBS`, the grid step), not of the engine. Effect: +95 TP on tuning.
2. **Take the scene vertical as the levelling of the hand-held front-end** (`scene_gravity.py`). It removes the
   IMU from the levelling and gives +3 to +14 TP. The gyroscope stays for the motion distortion.
3. **Correct `spires_final.md` section 6.2**: the views are not too heavy at Christ Church. For negatives of the
   same site they are too light at KC and OQ (4.6).
4. **Map statistics at Observatory Quarter** (not changed, engine side): a view holds a third of the corners of a
   real query there, and 28 % of the negatives lie above the 90 % value of the views (nominal 10 %). The level 3
   still holds (highest negative score 1.98 on tuning, 1.56 on validation). A view generator that matches the
   landmark count of real queries would repair the calibration. The first attempt (4.6) did not; it needs a
   decision whether to follow it.
5. **Indoors needs landmarks that repeat, not a longer list of hypotheses** (measured in round 2, 9a.1 and 9a.3).
   For 289 of 321 indoor tuning queries the count at the true pose is below the level of the map. A list of 64
   gains 0 queries; the key loses 0 true triples. The decision is which landmark type to try next indoors. Objects
   after plane removal repeat more often but do not pass the levels (9a.2).
6. **Decision level**: at Bodleian 242 queries have a right pose with a score above every negative, and the
   decision answers 177. The level was not changed. The distance between the two numbers is the price of the
   level 3 from the map's own views.
7. **Open check**: the runner of the "planes" study differs from the lead's runner by 1 to 5 counts per row on the
   same map (4.5). Find the cause before any number of `fe_planes_e2e.py` is used.
8. **Not done**: the GPU form of the scene vertical; a rerun of `frontend_cuda` with the scene vertical; the baselines on the same data in (stored rows
   were used).
9. **Row with earlier views**: measured (section 8a). It is below the single-view row at Christ Church and has
   false positives. A decision is needed on how the accumulated map views are made on a dense grid.
10. **`im_v2` as the Spires map builder** (9a.4): viewpoints under cover on a 1.5 m grid with the relaxed floor
   rule, added to the 3 m grid. Validation 681 -> 717 with 0 false answers and 0 control answers; indoor +63,
   outdoor -27; the margin at Keble falls to 0.49. It was not scored at Bodleian: that run needs the user's word
   (and the V2 viewpoints of the Bodleian map, about 5 minutes).
11. **Two maps per site** (9a.4): +88 to +109 TP on tuning and no trade between indoor and outdoor, but 1 control
   answer in 1 of 3 seeds from the small map under cover of Keble College. It needs a rule of its own (which map
   answers) and a way to make the levels of a small submap safe. Both are design decisions above the front-end.
12. **Count check on the first 20 hypotheses** (`lmrule.top`, engine value; 9a.3): the only engine value that is
   neutral or better on Spires and on the three car development sets (Spires +8 inside the noise, NCLT +4). Not
   adopted.
13. **Objects after plane removal** (9a.2): the detector works (6 to 7 times the repeatable objects in the dense
   setting), the end-to-end result is worse in all six variants. Not adopted. It stays in the code as a record.

## 11. Files

| file | content |
|---|---|
| `src/ellipse_recog/landmarks/scene_gravity.py` | vertical from the planes of a submap (no IMU) |
| `src/ellipse_recog/landmarks/floor_frame.py` | floor plane, ground models, height variants of front-end C (study) |
| `src/ellipse_recog/landmarks/plane_edges.py` | plane-pair edges and 3D clusters (negative result, record) |
| `scripts/spires/fe_run.py`, `fe_chain.sh` | candidate runner: map build, map-only step, queries, evaluation (`fe_chain.sh tune\|val\|bod <candidate>`) |
| `scripts/spires/fe_mapb.py` | builder of the TLS map: viewpoint grids, rendering, merge rules |
| `scripts/spires/fe_gravity.py`, `fe_gravity_nogyro.py` | vertical study |
| `scripts/spires/fe_height.py`, `fe_height_e2e.py`, `fe_height_sv.py` | height study |
| `scripts/spires/fe_final_inputs.py` | inputs of the final scoring: scene-vertical landmarks of validation and Bodleian queries, 3 m grid of Bodleian |
| `scripts/spires/fe_planes*.py` | plane and cluster study |
| `scripts/spires/fe_views.py` | rendered views with a sensor model |
| `scripts/spires/fe_repeat.py`, `fe_vsub_cache.py` | repeatability audit, cache of the virtual submaps |
| `scripts/spires/fe_indoor_audit.py` | round 2: audit of the indoor queries with the truth (9a.1) |
| `src/ellipse_recog/landmarks/plane_objects.py`, `scripts/spires/fe_planeobj.py`, `fe_planeobj_engine.sh` | round 2: objects after plane removal (9a.2; negative end to end) |
| `scripts/spires/fe_engine_diag.py`, `fe_engine_cars.py` | round 2: engine values as a diagnostic on Spires and on the car development sets (9a.3) |
| `scripts/spires/fe_indoormap.py`, `fe_twomaps.py`, `fe_statviews.py` | round 2: viewpoints under cover, two maps per site, statistics from the views of another map (9a.4) |

Caches: `/media/leonard/T9/ellipse-recog/spires_frontend/` (about 20 GB).
