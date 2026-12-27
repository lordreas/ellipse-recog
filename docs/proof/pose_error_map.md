# Maps built from keyframe poses with errors (review item E6; HeLiPR mirrored pitch), 2026-12-27

Question: the map is built from keyframe scans placed with the true poses. How does the frozen final design degrade
when these map poses carry errors? Two reasons: review item E6 (maps from SLAM poses instead of truth,
`kb/critique/review_sim_2026-12-26.md`), and the truth of HeLiPR, whose pitch is mirrored on the sample
(`heldout_orient.md`): what does such an error cost on development data? Evaluation only: nothing under `src/`
changed, no threshold moved, nothing chosen on test data, nothing under the HeLiPR folder read.

Commands:

```
scripts/proof/pose_error_map_chain.sh                                    # poses, all maps, queries, tables
env -u PYTHONPATH uv run python scripts/proof/pose_error_map.py table    # tables and figure from the stored runs
```

Outputs (`summary.json`, `models.json`, `rows.pkl`, map-only files, map change records, logs):
`/media/leonard/T9/ellipse-recog/pose_error_map/`. Figure: [../figures/proof/pose_error_map.png](../figures/proof/pose_error_map.png).

## 1. Terms

- **Final design**: single scan `ours_uf`, accumulated query `ours_ufa` ([../final_design_f.md](../final_design_f.md)).
  **Two tests**: S >= 3 and G >= 3. **Three tests**: also F >= 3.7. S, G, F come from the statistics of the map
  itself (map-only step).
- **Map keyframe**: map scan every 2 m of travel. The map builder places its landmarks with the keyframe pose and
  merges landmarks of the same type within 0.6 m; a landmark seen by fewer than 2 keyframes is dropped.
- **Map-only step**: every map keyframe is run as a query on its own map (single scan: its merged landmarks, mode
  `f3`; accumulated: the extractor landmarks of the keyframe and of its earlier keyframes at 10-60 m of path, joined
  with the map poses, mode `f3_accr`). The counts at wrong places give the thresholds.
- **Pose-error model**: a rule that changes the poses of the map keyframes only. The keyframe set (2 m rule on the
  true poses), the queries, their odometry and their truth stay as they are. The map builder and the map-only step
  get the changed poses; `localize` never gets a pose.
- **Found / near / wrong / refused**: answer within 2 m (3-D) and 5 deg of the true query pose / other answer
  within 15 m / answer more than 15 m away (a false answer) / no answer. Scored against the **true** query pose.
- **Relative to the map**: the answer T is moved through the true pose of the map keyframe k nearest to it in the
  changed map: T' = P_true[k] P_changed[k]^-1 T, then scored as above (as in [lc_odometry_maps.md](lc_odometry_maps.md)
  section 2). It removes the global offset of a drifted map. It is meaningful for the drift and noise models; for a
  rotated keyframe it moves the answer by the lever arm, so for the rotation models only the true-pose label counts.
- **Control query**: a query against the map of another place; every answer is false.
- **Drift rate**: the KITTI odometry metric of the changed poses against the true poses: mean of |translation error|
  / length over all segments of 100, 200, ..., 800 m of path (starts every 5th keyframe).

## 2. Data

Development data only, the sets and sample of the tilt test ([tilt_test.md](tilt_test.md) section 3; seed 20261226):

| Set | Queries | Own map (keyframes, path) | Control map (keyframes, path) |
|---|---|---|---|
| NCLT 2012-05-26 | 1,000 own, 564 control | 2012-01-15, `lm_test2` (3,549; 7.5 km) | KITTI 00, `control_kitti00_lm_test2` (1,542; 3.7 km) |
| MulRan Riverside03 | 1,000 own, 531 control | Riverside01 (2,338; 6.4 km) | DCC01 (2,044; 4.9 km) |

The control maps carry the same model as the own maps (own random draw). They are built from KITTI 00 and DCC01
scans, as in the tilt test; no query of those sets runs. True pitch of the map keyframes (|pitch|, median / 95th
percentile): NCLT 0.75 / 2.32 deg (mean -0.69 deg), Riverside01 0.12 / 0.44 deg, KITTI 00 0.69 / 1.96 deg, DCC01
0.23 / 0.68 deg. The Road Trip city route was not run (time).

## 3. Models

Pose P = (R, p), R = Rz(yaw) Ry(pitch) Rx(roll). Seeds: `np.random.default_rng([20261227, model index, map index])`
(model index in `pose_error_map.MODELS`, map index in `KEYS`: 0 NCLT, 1 KITTI 00, 2 Riverside01, 3 DCC01).

| Model | Rule |
|---|---|
| none | P unchanged (the equality check) |
| pitch1, pitch2, pitch4 | constant body-frame offset: R' = R Ry(1, 2, 4 deg); p unchanged |
| roll1, roll2 | R' = R Rx(1, 2 deg) |
| mirror | R' = Rz(yaw) Ry(-pitch) Rx(roll): effective error -2 x true pitch |
| mirror_c3 | R' = Rz(yaw) Ry(-pitch) Rx(roll) Ry(3 deg): effective error -2 x true pitch + 3 deg (the HeLiPR sample model) |
| drift05, drift10 | heading random walk psi (step sigma x * 1 mrad * sqrt(ds)) and horizontal position walk (step sigma x * 1 cm * sqrt(ds)) along the path; each step's displacement is turned by psi; R' = Rz(psi) R. Scale x set by bisection so that the drift rate is 0.5 % / 1.0 %. No z error |
| drift05_lc, drift10_lc | the same draw and scale, loop-closure-like correction to zero end error: psi becomes a bridge (psi - s/S psi_end), positions are integrated with it, the remaining position error loses the ramp s/S e_end |
| zdrift05, zdrift10 | z random walk only (step sigma x * 1 cm * sqrt(ds)), scaled to a drift rate of 0.5 % / 1.0 %; R unchanged |
| noise_t01, noise_t03 | independent per keyframe: p' = p + t n, n ~ N(0, I3), t = 0.1 / 0.3 m (per axis) |
| noise_r05, noise_r10 | independent per keyframe: R' = R Exp(r m), m ~ N(0, I3), r = 0.5 / 1.0 deg (per axis) |

Pose error of the own maps (`models.json`; median / largest; rotation angle in deg, horizontal and vertical offset in
m, drift rate in %). NCLT | Riverside01:

| Model | Rotation | Horizontal | Vertical | Drift rate |
|---|---|---|---|---|
| mirror | 1.51 / 13.1 \| 0.25 / 3.4 | 0 | 0 | 0.93 \| 0.45 |
| mirror_c3 | 4.36 / 16.1 \| 3.01 / 6.4 | 0 | 0 | 2.34 \| 4.15 |
| drift05 | 2.9 / 11.4 \| 3.6 / 7.3 | 7.7 / 98 \| 29 / 87 | 0 | 0.50 \| 0.50 |
| drift10 | 4.3 / 13.7 \| 0.8 / 3.1 | 24 / 126 \| 7.3 / 24 | 0 | 1.00 \| 1.00 |
| drift05_lc | 1.9 / 4.7 \| 0.4 / 1.5 | 11.5 / 33 \| 3.6 / 14 | 0 | 0.44 \| 0.55 |
| drift10_lc | 1.6 / 6.9 \| 0.7 / 3.8 | 10.7 / 25 \| 10.1 / 37 | 0 | 0.91 \| 1.21 |
| zdrift05 | 0 | 0 | 3.8 / 8.7 \| 2.7 / 17 | 0.50 \| 0.50 |
| zdrift10 | 0 | 0 | 9.0 / 21 \| 2.4 / 12.5 | 1.00 \| 1.00 |
| noise_t03 | 0 | 0.35 / 1.2 \| 0.34 / 1.1 | 0.21 / 1.1 \| 0.20 / 1.1 | 0.24 \| 0.23 |
| noise_r10 | 1.54 / 4.4 \| 1.54 / 4.5 | 0 | 0 | 0.98 \| 2.01 |

One draw per model and map: the drift of one draw is not the drift of a typical draw (drift10 on Riverside01 is
smaller in offset than drift05).

## 4. Check: model none equals the stored maps and rows

| Map | Map (every array of `landmarks.npz`, `index.npz`) | Map-only file single (`map_null/src_f3`) | Map-only file accumulated (`src_f3_accr`) | Rows single / accumulated: s, g, pose, decision equal |
|---|---|---|---|---|
| NCLT `lm_test2` | equal | equal (every array) | equal | 1,000 / 1,000 of 1,000 |
| KITTI 00 control | equal | no stored file | no stored file | 564 / 564 of 564 |
| Riverside01 | equal | equal | equal | 1,000 / 1,000 of 1,000 |
| DCC01 | equal | equal | equal | 531 / 531 of 531 |

Rows are compared with the 0 deg rows of the tilt test (which equal the stored rows; `tilt_test.md` section 4):
largest difference of s and g 0, same answer pose on every query, same decision. The KITTI 00 control rows of the
tilt test are decided with two tests (no stored map-only file of the third test); here that map gets its own
map-only files, so its control queries are decided with three tests. The none rows: NCLT 789 / 0 / 0 / 211 single,
832 / 40 / 0 / 128 accumulated; MulRan 264 / 162 / 0 / 574 and 249 / 163 / 0 / 588 (the MulRan near answers come
from the offset of the stored Riverside03 truth, [truth_corrected.md](truth_corrected.md); the same in the stored
rows).

## 5. Results

Entries: found / near / wrong / refused of the 1,000 own queries, three tests, against the true poses; in brackets
found relative to the map (drift and noise models). Control answers: **0 in every row** (two tests and three tests,
1,095 control queries per model and row, 18 models).

| Model | NCLT single | NCLT accumulated | MulRan single | MulRan accumulated |
|---|---|---|---|---|
| none | 789 / 0 / 0 / 211 | 832 / 40 / 0 / 128 | 264 / 162 / 0 / 574 | 249 / 163 / 0 / 588 |
| pitch1 | 759 / 0 / 0 / 241 | 833 / 26 / 0 / 141 | 233 / 133 / 0 / 634 | 124 / 58 / 0 / 818 |
| pitch2 | 777 / 0 / 0 / 223 | 871 / 34 / 0 / 95 | 181 / 119 / **1** / 699 | 54 / 32 / 0 / 914 |
| pitch4 | 718 / 8 / 0 / 274 | 848 / 46 / 0 / 106 | 113 / 99 / 0 / 788 | 37 / 30 / 0 / 933 |
| roll1 | 778 / 2 / 0 / 220 | 824 / 32 / 0 / 144 | 263 / 163 / **1** / 573 | 252 / 154 / 0 / 594 |
| roll2 | 756 / 5 / 0 / 239 | 827 / 38 / 0 / 135 | 235 / 142 / **1** / 622 | 264 / 161 / 0 / 575 |
| mirror | 789 / 1 / 0 / 210 | 844 / 33 / 0 / 123 | 253 / 167 / 0 / 580 | 272 / 183 / 0 / 545 |
| mirror_c3 | 718 / 18 / 0 / 264 | 842 / 42 / 0 / 116 | 137 / 95 / **3** / 765 | 50 / 29 / 0 / 921 |
| drift05 | 0 / 0 / 0 / 1,000 | 0 / 0 / 0 / 1,000 | 0 / 0 / 0 / 1,000 | 0 / 0 / 0 / 1,000 |
| drift10 | 0 / 0 / 0 / 1,000 | 0 / 0 / 0 / 1,000 | 17 / 45 / 8 / 930 (25) | 16 / 20 / 1 / 963 (28) |
| drift05_lc | 54 / 446 / 82 / 418 (564) | 65 / 528 / 107 / 300 (641) | 41 / 113 / 9 / 837 (81) | 42 / 87 / 0 / 871 (81) |
| drift10_lc | 9 / 272 / 197 / 522 (452) | 19 / 356 / 240 / 385 (551) | 11 / 57 / 30 / 902 (51) | 19 / 24 / 17 / 940 (37) |
| zdrift05 | 220 / 533 / 0 / 247 (739) | 245 / 664 / 0 / 91 (837) | 111 / 245 / 22 / 622 (209) | 165 / 263 / 32 / 540 (254) |
| zdrift10 | 9 / 626 / 120 / 245 (727) | 10 / 725 / 160 / 105 (797) | 84 / 232 / 1 / 683 (177) | 127 / 313 / 0 / 560 (244) |
| noise_t01 | 780 / 0 / 0 / 220 (780) | 852 / 38 / 0 / 110 (852) | 252 / 154 / 0 / 594 (248) | 312 / 202 / 0 / 486 (310) |
| noise_t03 | 717 / 1 / 0 / 282 (717) | 841 / 34 / 0 / 125 (841) | 193 / 122 / 0 / 685 (167) | 338 / 220 / 0 / 442 (302) |
| noise_r05 | 764 / 0 / 0 / 236 (761) | 841 / 40 / 0 / 119 (838) | 259 / 153 / 0 / 588 (253) | 347 / 224 / 0 / 429 (342) |
| noise_r10 | 756 / 1 / 0 / 243 (751) | 866 / 36 / 0 / 98 (841) | 223 / 127 / 0 / 650 (207) | 360 / 218 / 0 / 422 (344) |

Pose error of the found answers (true poses, median): unchanged within 0.1 m and 0.5 deg for the rotation, mirror
and noise models, except pitch4 and mirror_c3 on NCLT (below) (none: NCLT 0.13 m / 1.41 deg single, 0.25 m / 1.97 deg accumulated; MulRan 1.68 m / 1.28 deg and
1.58 m / 1.26 deg). pitch4 and mirror_c3 on NCLT: 0.23-0.37 m, 2.2-2.3 deg.

### 5.1 Rotation of the keyframes (constant offset, mirror)

- **Pitch costs much more than roll**, and MulRan much more than NCLT. MulRan accumulated: found 249 -> 124 / 54 /
  37 at 1 / 2 / 4 deg pitch; roll 1-2 deg: 252, 264. MulRan single: 264 -> 233 / 181 / 113. NCLT single 789 -> 718
  at 4 deg (-9 %), accumulated 832 -> 848.
- Why pitch: with a pitched keyframe, a landmark ahead at range d is placed d sin(a) too low and behind too high.
  As the car passes, the observations of one landmark move from below to above: they no longer merge within 0.6 m.
  The map splits landmarks (Riverside01: 96,225 -> 106,624 / 116,245 / 130,035 at 1 / 2 / 4 deg; +11 / +21 / +35 %)
  and places them with a vertical offset (median / 90th percentile 0.17 / 0.52 m at 1 deg, 0.71 / 2.0 m at 4 deg).
  A roll error places a landmark at the side of the road with the same height error from every keyframe that
  passes it: the map stays consistent, only tilted (Riverside01 roll2: 96,226 landmarks, unchanged).
- **The mirrored pitch alone costs little on these roads**: NCLT 789 / 844 (single / accumulated; none 789 / 832),
  MulRan 253 / 272 (264 / 249). The effective error is 2 x the true pitch: median 1.5 deg NCLT, 0.25 deg Riverside01.
- **With the 3 deg constant it costs like a constant pitch of 3-4 deg**: NCLT 718 / 842, MulRan 137 / 50 (-48 % /
  -80 %). The constant, not the mirror, carries the loss.
- False answers: 6 runs over 4 models (pitch2, roll1, roll2: 1 each; mirror_c3: 3), all MulRan single scan, all the
  reversed road (heading error 180 deg, 38-99 m): query 5760 in each of the four models, 5750 and 957 in mirror_c3.
  5760 and 5750 are the reversed-road queries of the tilt test (`tilt_test.md` 5.7), refused on the true map by G.
  None in the accumulated rows, none on NCLT.

### 5.2 Drift

- **Open drift (no correction): the method refuses almost everything** (NCLT 0 answers in both rows at 0.5 % and
  1 %; MulRan 0 at 0.5 %, 62-70 answers at 1 %). Reason, measured on the map-only files: the drive revisits places
  (campus, river loop), and with drift the second visit is mapped tens of metres away from the first. A map view
  then finds its own place again, 33-63 m away (median distance of the top 1 % wrong picks), and counts it as a
  wrong place. The 99 % value of the wrong-place counts rises from 19.8 to 84.8 (NCLT single) and 38.6 to 151 (MulRan
  single); the count level from 27 to 157 (NCLT) and 49 to 274 (MulRan). The map statistics see the doubled map and
  raise the thresholds: no control answer, no answer.
- **Drift with the loop-closure-like correction**: the levels return to normal (NCLT 28 / 43, MulRan 42-47 / 109-115).
  Answers come back, but against the true poses most are near or wrong: the map is offset by 4-37 m (median 3.6-11.5
  m). Relative to the map: NCLT 564 / 641 found at 0.5 % and 452 / 551 at 1 % (none 789 / 832); MulRan 81 / 81 and
  51 / 37 (264 / 249).
- **False answers relative to the map** (answer more than 15 m off after the nearest-keyframe transfer): drift10_lc
  NCLT 3 single, 2 accumulated (19-21 m); drift10_lc MulRan 15 single, 9 accumulated (16-20 m); drift10 MulRan 7 single,
  1 accumulated (19-30 m). All have a heading error below 4.3 deg: the answer lies on the other copy of the same
  road. The 0.5 % models have none relative to the map. This is the same kind as the false answers on the MulRan
  odometry maps (DCC03, 24-27 m, heading error 6-12 deg; [lc_odometry_maps.md](lc_odometry_maps.md) section 4).
- **z drift alone**: the vote holds z, so the answers are right horizontally (NCLT zdrift10: 755 of 755 single-scan
  answers within 2 m horizontally) and carry the z offset of the map (median 9.4 m). Against the true 3-D pose they
  become near or wrong; relative to the map NCLT keeps 727-837 found (-8 % to +1 %), MulRan 177-254 (-33 % to +2 %).
  Two false answers relative to the map, both MulRan single scan on the reversed road (5769, 960; 180 deg).

### 5.3 Independent noise per keyframe

- 0.1 m and 0.5 deg cost at most 5 % of the found answers. 0.3 m: NCLT single -9 %, MulRan single -27 %. 1 deg: NCLT
  single -4 %, MulRan single -16 %.
- The MulRan accumulated row **gains** found answers with noise (249 -> 312 / 338 / 347 / 360). Its count level falls
  from 135 to 85-114. The accumulated map views join the keyframes with the noisy map poses, so their windows are
  less sharp than a real query window (joined with the query odometry), and their wrong-place counts fall (99 %
  value 105.5 -> 65.5 at 1 deg). The thresholds become lower than the real queries need. No wrong or control answer
  came of it here (0 of 1,000 own, 0 of 531 control per model); it is a risk to watch, not a measured false answer.
- The map grows by splitting (noise_t03 NCLT 119,396 -> 138,375 landmarks; observations kept 80 % -> 74 %); the spread
  of the joined observations (true poses, median) rises from 0.27 to 0.39 m.

### 5.4 Map change (own maps; full record in `summary.json`, key `maps`)

| Model | NCLT landmarks | NCLT obs. kept | Riverside01 landmarks | Riverside01 obs. kept | Riverside01 vertical offset median / p90 (m) |
|---|---|---|---|---|---|
| none | 119,396 | 80.4 % | 96,225 | 88.5 % | 0 / 0 |
| pitch1 / pitch2 / pitch4 | 116,953 / 123,693 / 139,650 | 80.9 / 79.4 / 75.2 % | 106,624 / 116,245 / 130,035 | 86.8 / 84.9 / 81.1 % | 0.17 / 0.52; 0.36 / 1.02; 0.71 / 2.02 |
| roll1 / roll2 | 119,656 / 124,598 | 80.4 / 79.2 % | 96,170 / 96,226 | 88.5 / 88.5 % | 0.25 / 0.55; 0.50 / 1.11 |
| mirror / mirror_c3 | 124,000 / 141,051 | 79.2 / 73.9 % | 97,229 / 123,849 | 88.1 / 82.8 % | 0.03 / 0.15; 0.53 / 1.54 |
| drift05 / drift10 | 129,954 / 132,194 | 76.8 / 75.9 % | 119,560 / 118,179 | 80.8 / 81.0 % | horizontal 24.1 / 57.2; 6.7 / 18.1 |
| zdrift05 / zdrift10 | 138,337 / 145,119 | 75.2 / 71.8 % | 125,173 / 128,155 | 77.7 / 74.6 % | 2.36 / 13.3; 2.07 / 6.97 |
| noise_t03 / noise_r10 | 138,375 / 127,724 | 74.3 / 75.7 % | 119,543 / 110,136 | 77.1 / 76.3 % | 0.14 / 0.37; 0.16 / 0.55 |

Vertical offset: distance of each map landmark from the mean of its own observations placed with the true poses.
Near duplicates (share of landmarks with a landmark of the same type within 0.3 m) stay at 0.0-0.7 % in every model:
errors split landmarks into pieces farther apart than the merge radius, not into close duplicates.

## 6. What was known before (cited, not measured again)

[lc_odometry_maps.md](lc_odometry_maps.md) (experiment M32): loop-closure block maps placed with scan-to-scan GICP
odometry instead of truth. KITTI (median residual drift 4.6 m inside a block map): found -5 % single scan, -4 %
accumulated, one false answer with F (accumulated, 08 / 933, reversed road). MulRan (median drift 19.5-28.9 m, up to
204 m): found roughly halved (single 9,882 -> 5,530 with repair A), 2 single and 9 accumulated false answers with F on
DCC03 at 15-27 m; 0 control answers of 2,145. Odometry repair: [../odo_fix.md](../odo_fix.md). What is new here:
error models that separate rotation, drift, z drift and noise, maps with one fixed map drive (not block maps), and
the HeLiPR model.

## 7. What a mirrored pitch predicts (low-grade roads)

On roads with little grade, a map built with the pitch of every pose mirrored has an effective tilt error of 2 x the
true pitch. On NCLT (median |pitch| 0.75 deg) and Riverside01 (0.12 deg) this cost at most 4 % of the found answers
and added no false answer; the mirror alone is harmless there. A constant mount offset on top costs much more: 3 deg
removes 9 % of the NCLT single-scan answers and 48-80 % of the MulRan answers, with no control answer and 3 extra
reversed-road answers on MulRan (queries refused by G on the true map). So a HeLiPR map built with the stored truth
should lose answers mainly through the constant C (about 4 deg on the sample) and, after C is removed, keep the loss of
a pitch error of 2 x the grade change. Limits: on the HeLiPR sample that part is already 3.1-5.4 deg (block medians,
`heldout_orient.md` section 9 B), larger than on these two sets, so it is closer to the pitch2-pitch4 rows than to
the mirror row; a varying error behaves between the constant and the noise models, neither of which matches it
exactly. The sensitivity also depends on the scanner and the place: NCLT (Velodyne HDL-32E, campus, short ranges) loses
9 % at 4 deg, MulRan (Ouster OS1-64, river road, long ranges) loses 57-85 %. HeLiPR uses other scanners and other
roads; this predicts the direction and the order of magnitude, not the number. No false answer at any model came
from a control query.

## 8. Limits

- Two sets, one map drive each (plus two control maps), 1,000 own queries per set; one random draw per model and map.
- The keyframe set is fixed by the true poses; a SLAM map would select its keyframes on its own poses (2 m apart in
  its frame).
- The drift models are random walks in heading, horizontal position and z; a real SLAM front-end has structured
  drift (scale, turns, slopes). The loop-closure correction is a ramp, not a pose-graph solution: places revisited
  inside the loop stay doubled.
- Queries and their odometry are unchanged (the true scans with their own GICP odometry), as for a robot on a map made
  earlier by another system.
- MulRan Riverside03 is scored against the stored truth (offset against the map drive; many near answers already at
  none).
- The KITTI 00 control map has no stored map-only file of the third test to compare with; only its map was checked.
- Road Trip city route not run.

## 9. Files

- `scripts/proof/pose_error_map.py` (poses, do, clean, table, figure), `scripts/proof/pose_error_map_chain.sh` (model
  none, then three streams; GPU jobs under the shared lock, 8 GB memory limit; end marker `END pose_error_map_chain`).
- Runs: `/media/leonard/T9/ellipse-recog/pose_error_map/{poses,stats,info,rows,logs}`, `models.json`,
  `summary.json`, `rows.pkl`. The map folders and engine caches were deleted after each model.
