# Agreement of consecutive queries: a decision without images (agent "seq", 2026-11-25)

Brief: `data/work/demos/_status/brief_seq.md`; rules `agent_rules_v5.md`. Progress file:
`data/work/demos/_status/seq.md`. Run ids and files: `sq-`. Tune part only (204 queries); the report part was not
read or run. No engine file was changed; no image and no tile enters the check.

## Summary

- **With the second check of "geo2" (section 10), two views suffice.** On the re-scored lists the first hypotheses
  of two queries without footprint overlap agree safely: single images 90 of 125 (causal, first answer after 38 s)
  and 146 of 195 (delayed), 0 wrong place, 0 control acceptances at N = 1, 3 and 10 in all 32 settings each.
  Neighbouring images (2.5-5 s) still share their false first place (control: 7 and 2 acceptances at N = 1).
- Sections 1-9 below use the tail-ordered lists of the vote (before the second check).
- **Consecutive queries do not give a safe decision.** One query step is 25 frames (2.5 s, 10 m); the footprints
  (about 105 m x 126 m) overlap by 0.92 (median). Two overlapping images see the same corners, so they vote for the
  same false places in the same relative pose: a false pair agrees in 193-200 of 200 consecutive query pairs, in
  the lists and in the not-in-map control alike. The rate of false agreement per hypothesis pair falls by a factor
  of 1,000-6,000 from overlap 0.8-1.0 to overlap 0 (section 3).
- **Three independent views are safe.** The current query and two earlier queries whose footprints do not overlap
  (overlap at most 0.1, chosen from the motion, without truth): accept a hypothesis of the current query only if
  both earlier lists hold a hypothesis that agrees with it. With the image motion chain (no truth), tolerance
  10 m + 10% of the distance and 5 deg: single images 42 / 46 / 48 of 61 answerable queries found at N = 100 / 300 /
  1,000, 0 wrong place, 0 control acceptances. At 2,460 km2, of 108 tolerance settings of the image motion only 1
  (20 m + 10%, N = 1,000) gives a control acceptance; no setting gives a wrong place.
- **N must scale with the map area.** At 625 km2 the same rule fails with N = 1,000 (up to 4 wrong places and 22
  control acceptances at the widest settings): the chance agreement grows with the hypothesis density N / area. With
  N <= 300 and at most 10 m + 10% none of 504 settings fails (both sizes, strips, oracle, image and drift-model
  motion, causal and delayed; 0 wrong place, 0 control acceptances). Proposed setting: N = 300
  at 2,460 km2 (single images: 46 of 61 causal, 99 of 153 delayed; 625 km2: 48 and 108).
- **The cost is flight time.** The second independent view lies about 26-32 query steps back (65-80 s, 260-320 m).
  The tune blocks are short (100-170 s), so only 61 of 204 queries have two such views in their block (causal).
  With later views allowed (an answer delayed by a median of 13 steps, 33 s) 153 queries have them and 84 / 99 / 108
  are found, 0 wrong place, 0 control.
- **Pairs are not enough.** One independent view (the first earlier query without overlap, median 14 steps back)
  finds more (oracle motion, N = 100: 92 of 135) but leaves 1-3 control acceptances at N = 100-300 with the oracle
  motion, and 1-6 wrong places and 1-38 control acceptances with the image motion. A joint-score threshold fitted on
  one half does not repair it (0-1 wrong, 1-2 control on the other half).
- **Motion.** The image motion table chains well over short gaps (0.37 m, 0.13 deg median per step) but drifts
  4-8% of the distance over the gap of an independent view (4.7 m median, 14.8 m largest at 14 steps). A drift
  model on the oracle motion shows that an odometry with 2% of the distance and 1 deg per 100 m (1 sigma) keeps the
  oracle counts at a fixed tolerance of 10 m.

## 1. Setting

- Lists: `results/pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz` (single images) and
  `pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa.npz` (strips of 7), 1,000 hypotheses per tune query in tail order
  (`score` = the binomial tail score), triples with 12 query neighbours, 2,460 km2. Controls: the same names with
  `-nim` (the flight pieces left out; every hypothesis is false). Size check: `pc-hyp1000-pc-tk625-t12-g512-s0-ordnfa`.
  The pair lists and the merged lists were not used.
- A hypothesis is a pose of the query's nadir point: `p_map = R(head) q + t`, `q` in metres of the levelled query
  image (scale from the measured height, as the method). The motion of query b in the frame of query a is
  `(phi, d)`: `head_b = head_a + phi`, `t_b = t_a + R(head_a) d` (`src/ellipse_recog/aerial/seqcheck.py`).
- Two hypotheses **agree** if the first, moved by the motion, is within `tol + tol_rel * |d|` metres and `tol_deg`
  degrees of the second. The answer is always a hypothesis of the current query's own list.
- Truth (evaluation and ORACLE only): `Frames().true_similarity(frame, Mount.load(), 80.0)`. Found = within 10 m
  and 5 deg; wrong place = beyond 50 m; near = the rest. Control acceptance = any answer with the `-nim` lists.
- Causal: query q is answered with earlier queries of its block only. The tune part has 4 blocks of 68, 54, 42 and
  40 consecutive queries (frames 616-2291, 5216-6541, 9491-10516, 12066-13041). A query without the needed earlier
  queries in its block is not answered; the tables give the number of answerable queries.
- Thresholds (brief): a threshold on the joint score (sum of the tail scores of the agreeing hypotheses) fitted on
  one half of the queries (even / odd index) as the largest joint score of a wrong-place answer and of any control
  answer, counted on the other half, both ways summed (columns "halves").

## 2. Motion between queries

Image motion table (`cache/drone/motion.npz`, SIFT + RANSAC similarity between consecutive processed frames on the
levelled images, written by `drone_frontend.py`). It covers every consecutive pair of the 498 processed frames
(616-13041, every 25th frame); all 497 links have 182 or more inliers. The tune queries are consecutive processed
frames, so one query step is one link and any gap is a chain of links (no new processing needed). Drift of the
chain against the truth (`sq_motion.py`, `results/sq-motion-tune.csv`; position of b's nadir point in a's frame):

| Gap (steps) | Time, distance (median) | Pairs | Position error m: median / 90% / largest | Share of the distance: median / 90% | Heading error deg: median / 90% / largest | Scale error: median / 90% |
|---|---|---|---|---|---|---|
| 1 | 2.5 s, 10 m | 200 | 0.37 / 0.85 / 3.52 | 0.04 / 0.35 | 0.13 / 0.35 / 6.03 | 0.007 / 0.029 |
| 2 | 5 s, 20 m | 196 | 0.35 / 1.11 / 3.73 | 0.02 / 0.20 | 0.24 / 0.61 / 5.89 | 0.013 / 0.045 |
| 4 | 10 s, 40 m | 188 | 0.64 / 1.71 / 4.02 | 0.02 / 0.09 | 0.49 / 1.07 / 9.59 | 0.023 / 0.057 |
| 8 | 20 s, 80 m | 172 | 1.67 / 4.12 / 8.15 | 0.02 / 0.06 | 0.88 / 1.99 / 6.43 | 0.038 / 0.092 |
| 12 | 30 s, 119 m | 156 | 3.43 / 7.70 / 12.1 | 0.03 / 0.08 | 1.28 / 2.64 / 6.86 | 0.05 / 0.14 |
| 14 | 35 s, 135 m | 148 | 4.66 / 9.91 / 14.8 | 0.04 / 0.08 | 1.42 / 2.70 / 7.16 | 0.06 / 0.17 |
| 16 | 40 s, 148 m | 140 | 5.29 / 11.2 / 20.1 | 0.04 / 0.08 | 1.54 / 2.95 / 7.30 | 0.07 / 0.18 |
| 24 | 60 s, 185 m | 108 | 9.61 / 18.6 / 40.3 | 0.06 / 0.11 | 2.08 / 3.50 / 8.49 | 0.11 / 0.23 |
| 32 | 80 s, 230 m | 76 | 14.4 / 26.2 / 39.0 | 0.07 / 0.18 | 2.16 / 4.31 / 9.24 | 0.12 / 0.27 |

- The large shares at gaps 1-2 come from a hover (one step of 0.03 m). The heading errors of 6 deg at gap 1 are single
  links; the truth heading in turns may contribute (not separated).
- The scale of the chain is not used (the pose scale comes from the measured height, as in the method); its error
  grows to 12% at 80 s.
- Tolerance for the image motion: `tol + 0.05 |d|` or `tol + 0.1 |d|` (at 14-16 steps the share of the distance is
  0.08 at the 90th and 0.12-0.14 at the 99th percentile) and 5 or 8 deg; every setting run is reported in the files.

## 3. Oracle motion (upper bound): pairs at fixed gaps, single images

ORACLE relative motion from the truth. Query b answered with query a = b - gap; 10 m, 5 deg; N = 100 / 300 / 1,000.
"False" = at least one hypothesis of the agreeing pair beyond 50 m. Files `results/sq-s0-2460-oracle-pair{,-long}{,-nim}.csv`.

| Gap | Pairs | Both true in N | True pair agrees | Pairs with a false agreement | No threshold: found / near / wrong / control | Halves: found / wrong / control |
|---|---|---|---|---|---|---|
| 1 | 200 | 155 / 164 / 177 | 155 / 164 / 177 | 193 / 199 / 200 | 121-122 / 1 / 74-77 / 193-200 | 0 / 1 / 1 |
| 2 | 196 | 149 / 159 / 171 | 149 / 159 / 170 | 141 / 177 / 195 | 132-135 / 1 / 43-62 / 142-195 | 3-4 / 0-1 / 2-3 |
| 4 | 188 | 140 / 153 / 164 | 140 / 153 / 164 | 74 / 129 / 171 | 131-137 / 1 / 23-39 / 73-172 | 8 / 1 / 1 |
| 8 | 172 | 131 / 141 / 154 | 131 / 141 / 154 | 26 / 42 / 98 | 123-137 / 0 / 11-21 / 27-98 | 12-18 / 0-1 / 1-2 |
| 12 | 156 | 118 / 127 / 139 | 118 / 127 / 138 | 13 / 24 / 47 | 116-134 / 0 / 3-8 / 13-47 | 10-53 / 1 / 1-2 |
| 16 | 140 | 103 / 113 / 123 | 103 / 113 / 123 | 6 / 9 / 29 | 103-120 / 0-1 / 3-4 / 6-30 | 8-21 / 1 / 1 |
| 24 | 108 | 77 / 84 / 92 | 77 / 84 / 91 | 0 / 1 / 17 | 77 / 84 / 91; 0 / 0 / 0 wrong; 0 / 1 / 15 control | 42-77 / 0 / 0-1 |
| 32 | 76 | 48 / 55 / 62 | 48 / 55 / 62 | 0 / 0 / 12 | 48 / 55 / 62; 0 wrong; 0 / 0 / 11 control | 35-55 / 0 / 0-1 |

- "Pairs with a false agreement" counts the query pairs of the lists; the control lists give the same counts within 3.
- The true pair agrees whenever both true places are in the lists, but for 0-1 query pairs per row (oracle motion,
  10 m).
- The joint score does not separate: false pairs reach a joint score of 335 at gap 1 (true pairs: median 93-107).
  The halves rule finds 0 at gap 1 and leaves 1 control acceptance in almost every row.
- 5 m and 20 m give the same picture (N = 300, gap 1: found 124 / 121, wrong 74 / 77, control 199 / 199).

**Footprint overlap against the false agreements** (`sq_overlap.py`; ORACLE overlap of the two levelled image
rectangles; N = 300 and 1,000, 10 m, 5 deg; all gaps 1-32 pooled). The uniform model for independent places is
3.6e-9 per hypothesis pair (pi 10^2 / 2,460 km2 x 10/360).

| Overlap | Query pairs | With a false agreement N = 300: list / control | False pairs per query pair, N = 300 | Rate per hypothesis pair, N = 300 / 1,000 |
|---|---|---|---|---|
| 0 | 225 | 1 / 1 | 0.004 | 4.9e-8 / 1.2e-7 |
| 0-0.2 | 193 | 6 / 6 | 0.05 | 5.8e-7 / 3.4e-7 |
| 0.2-0.4 | 140 | 26 / 27 | 0.30 | 3.3e-6 / 2.1e-6 |
| 0.4-0.6 | 91 | 30 / 30 | 1.0 | 1.1e-5 / 5.8e-6 |
| 0.6-0.8 | 198 | 142 / 144 | 4.1 | 4.5e-5 / 2.2e-5 |
| 0.8-1.0 | 389 | 376 / 378 | 27 | 3.0e-4 / 1.2e-4 |

- Chance places come in pairs when the images overlap: the same corners vote for the same false place.
- Without overlap the rate is still 14-34 times the uniform model. The false agreements of non-overlapping queries
  sit in a few map areas that attract hypotheses (most at about (-14, -17.5) km and (5, -17.5) km in the map frame,
  6-32 km from the true place; N = 1,000, 20 m). The local density of a query's own hypotheses around the
  agreement does not separate them from the true places (the flight area holds as many hypotheses; checked, not
  used).

## 4. Windows and independent views

**Windows at a fixed step** (`--mode window`; all n members must agree, k = n; 10 m, 5 deg; N = 100 / 300; oracle
motion, and the image motion with 10 m + 10%):

| Window (queries : step) | Span | Answerable | Oracle: found / wrong / control | Image: found / near / wrong / control |
|---|---|---|---|---|
| 3 : 1 | 5 s, 20 m | 196 | 129-136 / 35-43 / 95-152 | 130-137 / 1 / 36-43 / 97-151 |
| 5 : 1 | 10 s, 40 m | 188 | 116-130 / 11-17 / 17-51 | 119-133 / 0 / 12-18 / 18-57 |
| 9 : 1 | 20 s, 80 m | 172 | 86-108 / 6 / 7 | 87-108 / 0 / 6-7 / 7-11 |
| 3 : 8 | 40 s, 160 m | 140 | 97-108 / 1 / 2-5 | 95-106 / 1 / 1 / 2-6 |
| 5 : 4 | 40 s, 160 m | 140 | 84-100 / 0 / 0-4 | 82-98 / 0 / 0 / 0-4 |
| 9 : 2 | 40 s, 160 m | 140 | 68-89 / 0 / 0-2 | 67-88 / 0 / 0 / 0-2 |
| 3 : 16 | 80 s, 320 m | 76 | 42-52 / 0 / 0 | 41-52 / 1 / 0 / 0 |

Longer windows of overlapping images do not help: 9 consecutive queries that all agree still give 6-7 wrong places
and 7-11 control acceptances. What counts is the number of views that do not overlap.

**Independent views** (`--mode indep`): going back from q at most 40 steps, an earlier query is taken if its
footprint overlap with q and with every query already taken is at most `ov_max` (overlap from the motion in use, so
the image runs choose without truth). k = all views agree. Single images, 2,460 km2:

| Views (incl. q), overlap | Motion, tolerance | First answer after (median) | Answerable | Found, N = 100 / 300 / 1,000 | Near | Wrong place | Control |
|---|---|---|---|---|---|---|---|
| 2, 0 | oracle, 10 m, 5 deg | 14 steps, 35 s, 140 m | 135 | 92 / 101 / 111 | 0 | 0 / 1 / 1 | 1 / 3 / 11 |
| 2, 0 | image, 10 m + 10%, 5 deg | 15 steps | 125 | 81 / 90 / 97 | 2 | 1 / 2 / 6 | 1 / 11 / 38 |
| 3, 0 | oracle, 10 m, 5 deg | 32 steps, 80 s, 320 m | 34 | 21 / 23 / 26 | 0 | 0 | 0 |
| 3, 0.1 | oracle, 10 m, 5 deg | 26 steps, 65 s, 260 m | 75 | 46 / 49 / 57 | 0 | 0 | 0 |
| 3, 0 | image, 10 m + 10%, 5 deg | 32 steps | 32 | 23 / 26 / 27 | 1 | 0 | 0 |
| **3, 0.1** | **image, 10 m + 10%, 5 deg** | **27 steps, 68 s, 270 m** | **61** | **42 / 46 / 48** | 0 | **0** | **0** |
| 4, 0.1 | image, 10 m + 10%, 5 deg | 38 steps | 11 | 11 / 11 / 11 | 0 | 0 | 0 |

Delayed answer (later views allowed, `--direction both`; the answer of q waits for the later views):

| Views, overlap | Motion, tolerance | Delay (median) | Answerable | Found, N = 100 / 300 / 1,000 | Near | Wrong place | Control |
|---|---|---|---|---|---|---|---|
| 2, 0 | oracle, 10 m | 11 steps | 197 | 141 / 155 / 166 | 1 | 0 / 0 / 2 | 0 / 1 / 13 |
| 3, 0.1 | oracle, 10 m | 13 steps | 160 | 92 / 104 / 117 | 0 | 0 | 0 |
| 3, 0 | image, 10 m + 10%, 5 deg | 14 steps | 90 | 61 / 68 / 72 | 1 | 0 | 0 |
| **3, 0.1** | **image, 10 m + 10%, 5 deg** | **13 steps** | **153** | **84 / 99 / 108** | 0 | **0** | **0** |
| 4, 0.1 | image, 10 m + 10%, 5 deg | 24 steps | 52 | 34 / 37 / 43 | 0 | 0 | 0 |

- Robustness of the three-view rule over every setting run (tolerance 5 / 10 / 20 m, + 0 / 5 / 10% of the distance,
  5 / 8 deg, N = 100 / 300 / 1,000, overlap 0 / 0.1): oracle 0 of 18 settings with a wrong place or a control
  acceptance (causal) and 0 of 18 (delayed); image motion 0 wrong place in 216 settings, 1 control acceptance in 1
  of 108 causal and 2 in 1 of 108 delayed settings (both 20 m + 10%, N = 1,000, overlap 0.1, 8 deg).
- Two views (k = 2 of 2) fail in 88 of 108 image settings (wrong place) and in 96 (control); three views with
  "2 of 3" fail in 54 and 81.
- The halves threshold adds nothing to the three-view rule (no false answer to calibrate on); for two views it
  leaves 1-3 control acceptances.

## 5. What a flight computer would use (drift budget)

The image chain is good for one step but drifts 4-8% over an independent-view gap. ORACLE motion plus Gaussian
errors that grow with the distance (`--motion noisy`; position sigma = share x distance per axis, heading sigma in
deg per 100 m) gives the drift that the tolerance absorbs. Three views, overlap 0.1, N = 300, 5 deg (causal):

| Drift model (1 sigma) | Answerable | 5 m | 10 m | 10 m + 10% | 20 m |
|---|---|---|---|---|---|
| none (oracle) | 75 | 43 | 49 | not run | 49 |
| 1%, 0.5 deg / 100 m | 76 | 41 | 51 | 52 | 52 |
| 2%, 1 deg / 100 m | 76 | 18 | 51 | 51 | 51 |
| 5%, 2 deg / 100 m | 78 | 2 | 11 | 40 | 34 |
| image chain (measured, no truth) | 61 | 5 | 12 | 46 | 35 |

0 wrong place and 0 control acceptances in every cell above. The only failures of the three-view rule in the drift
runs (also 10%, 3 deg / 100 m) are at 20 m + 5% or 10% with overlap 0.1 (1-2 wrong, 1-5 control). A
visual-inertial odometry (the bag has an IMU; OKVIS2-X is in the repository) with at most 2% of the distance and
1 deg per 100 m over 300 m would keep the oracle counts with a fixed 10 m tolerance. The drift of OKVIS2-X on this
bag was not measured.

## 6. Strips of 7 and 625 km2

**Strips of 7** (`pc-hyp1000-pc-tk2460s-t12-g512-s3-ordnfa`; the footprint of a strip is that of its 7 images, so an
independent view lies about 20 steps back):

- Pairs at a fixed gap (oracle, 10 m, N = 100 / 300 / 1,000): gap 1: found 114, wrong 86, control 200 in every
  column; gap 8: found 134 / 141 / 149, wrong 11 / 18 / 19, control 34 / 79 / 143; gap 24: found 82 / 88 / 99,
  wrong 1 / 3 / 2, control 1 / 5 / 25; gap 32: found 49 / 55 / 66, wrong 0 / 1 / 0, control 0 / 7 / 18. Strips have
  more false agreements than single images at the same gap (neighbouring strips share 6 of 7 images).
- Independent views (10 m, 5 deg; image motion 10 m + 10%):

| Strips | Views, overlap | Motion | Answerable | Found, N = 100 / 300 / 1,000 | Near | Wrong place | Control |
|---|---|---|---|---|---|---|---|
| causal | 2, 0 | oracle | 87 | 75 / 78 / 78 | 0 | 0 | 1 / 2 / 12 |
| causal | 2, 0 | image | 79 | 72 / 75 / 74 | 1 | 1 / 0 / 3 | 4 / 15 / 50 |
| causal | 3, 0.1 | oracle | 15 | 12 / 15 / 15 | 0 | 0 | 0 |
| causal | 3, 0.1 | image | 14 | 11 / 14 / 14 | 0 | 0 | 0 |
| delayed | 3, 0.1 | oracle | 50 | 38 / 47 / 47 | 0 | 0 | 0 |
| delayed | 3, 0.1 | image | 51 | 40 / 49 / 49 | 0 | 0 | 0 |

  Three views: 0 wrong place in all 198 strip settings; 1 control acceptance in 1 setting (image, delayed, 20 m +
  10%, N = 1,000, 8 deg). The strip needs about 38 steps (95 s) back for two independent views, so few tune queries
  are answerable.

**625 km2** (single images, `pc-hyp1000-pc-tk625-t12-g512-s0-ordnfa`; size check):

| Rule | Motion | Answerable | Found, N = 100 / 300 / 1,000 | Near | Wrong place | Control |
|---|---|---|---|---|---|---|
| pair, gap 1 | oracle, 10 m | 200 | 142 / 141 / 141 | 1 | 54 / 58 / 58 | 194 / 200 / 200 |
| 2 views, 0, causal | oracle, 10 m | 135 | 109 / 111 / 111 | 0 | 0 / 2 / 6 | 4 / 15 / 49 |
| 3 views, 0.1, causal | oracle, 10 m | 75 | 56 / 57 / 57 | 0 | 0 | 0 |
| 3 views, 0.1, causal | image, 10 m + 10% | 61 | 46 / 48 / 52 | 0 / 0 / 1 | 0 | 0 / 0 / 1 |
| 3 views, 0.1, delayed | oracle, 10 m | 160 | 114 / 116 / 116 | 0 | 0 | 0 |
| 3 views, 0.1, delayed | image, 10 m + 10% | 153 | 103 / 108 / 112 | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 4 |

- At 625 km2 the three-view rule fails with N = 1,000 or 20 m: image motion, causal: 18 of 108 settings with a control
  acceptance (up to 12); delayed: 11 settings with a wrong place (up to 4) and 21 with a control acceptance (up to
  22). With N <= 300 and at most 10 m + 10% there is no failure at 625 km2, at 2,460 km2 and for strips.
- Reason: a chance agreement depends on the density of hypotheses on the map, N / area. 1,000 hypotheses on 625 km2
  are 4 times denser than on 2,460 km2. N should scale with the map area; N = 300 at 2,460 km2 keeps a margin.

## 7. Cost

- Agreement test of one query against two earlier lists: 0.11 / 0.29 / 0.97 ms at N = 100 / 300 / 1,000 (median,
  one thread, under load; `sq_timing.py`).
- Memory on board: the lists of the last 40 queries (1,000 x 4 numbers each): 1.3 MB. The map stays hashes only.
- Flight time until the first answer: 2 views 35 s (140 m), 3 views 65-80 s (260-320 m) at 4 m/s.

## 8. Not done, open

- The re-scored lists of the agent "geo2" were run later (section 10).
- No visual-inertial odometry was run on the bag; the drift budget of section 5 comes from a drift model on the
  oracle motion.
- The rule answers only after the second independent view (65-80 s of flight). Once a query is found, later
  queries could follow the track with the motion alone (a prior); that is tracking, not the single-query task, and
  was not tested.
- Comparison on the same tune queries: the image check of the best 300 finds 178 of 204 single images at 2,460 km2,
  the engine's geometry rule 54. The three-view rule finds 46 of the 61 queries it can answer (75%) at N = 300; on a
  long flight the share of answerable queries approaches 1 after the first 65-80 s (not measured: the tune blocks
  are 100-170 s long).
- Open decision for the user: whether a delay of 65-80 s of flight (causal) or a delayed answer (median 33 s) is
  acceptable, and whether N should be set per km2 of map: no failure up to 0.41-0.48 hypotheses per km2 (1,000 at
  2,460 km2, 300 at 625 km2, tolerance at most 10 m + 10%), failures at 1.6 per km2 (1,000 at 625 km2).

## 9. Files and commands

- Code: `src/ellipse_recog/aerial/seqcheck.py` (agreement, motion chain, footprint overlap; no truth),
  `scripts/aerial/sq_eval.py` (evaluation; any list of the form, `--score-key` for re-scored lists),
  `sq_motion.py`, `sq_overlap.py`, `sq_table.py`, `sq_timing.py`, `sq_runs.sh`, `sq_note.py`; tests
  `tests/test_seqcheck.py`.
- Per-query files: `results/sq-<list>-<motion>-<mode>[-both][-long].csv` and `-nim.csv` (columns: frame, partners,
  gaps, settings, accepted, hyp, hyp_partner, joint, te, re, found, near, wrong_place, true_rank, agreeing pairs);
  summaries `.json`.
- Reproduce: `scripts/aerial/sq_runs.sh motion s0 s3 s625 noisy g2`; tables
  `env -u PYTHONPATH uv run python scripts/aerial/sq_table.py <run> --where "..." --recount`.

## 10. Re-scored lists of the agent "geo2" (follow-up of the lead, 2026-11-25)

Lists: `results/pc-hyp1000-g2-tk2460-t12-s0-rts.npz` (single images) and `pc-hyp1000-g2-tk2460s-t12-s3-rts.npz`
(strips of 7), controls `-nim-rts`; 300 hypotheses per tune query, ordered by `score2` (the second geometric check),
refined poses in `t` and `head`, a fitted scale per pose (`scale`, 0.93-1.03, median 0.999). The true place is first
in 178 of 204 single images and 184 of 204 strips (recounted here with the same truth as above). Runs
`sq-g2-{s0,s3}-2460-{oracle,image}-{pair,pair-long,indep,indep-both}` (`.csv`, `-nim.csv`, `.json`); `score2` is
the joint score.

**Scale.** A refined pose maps a query point to `s R(head) q + t`. The image motion is in metres of the query frame
(scale of the measured height), so the predicted pose of the next query is `t + s R(head) d`
(`seqcheck.predict(..., scale)`, unit test `test_predict_with_the_scale_of_a_refined_pose`). The oracle motion is in
map metres and takes no scale.

Single images, 2,460 km2, image motion (no truth), 10 m + 10% of the distance, 5 deg; oracle motion (10 m) in
brackets; found / near / wrong place / control acceptances; "answerable" = queries with the needed views in their block:

| Rule | First answer after | Answerable | N = 1 | N = 3 | N = 10 | N = 30 | N = 300 |
|---|---|---|---|---|---|---|---|
| 2 views, neighbour (gap 1) | 2.5 s, 10 m | 200 | 165 / 1 / 0 / **7** (164 / 0 / 0 / 7) | 166 / 1 / 0 / 21 | 166 / 2 / 9 / 70 | 167 / 2 / 14 / 145 | |
| 2 views, gap 2 | 5 s, 20 m | 196 | 160 / 1 / 0 / **2** (159 / 0 / 0 / 2) | 161 / 1 / 0 / 7 | 161 / 2 / 3 / 34 | 162 / 2 / 11 / 84 | |
| 2 views, gap 4 | 10 s, 40 m | 188 | 152 / 1 / 0 / 0 (151 / 1 / 0 / 0) | 153 / 1 / 0 / 2 | 153 / 1 / 0 / 16 | 153 / 1 / 1 / 32 | |
| 2 views, gap 8 | 20 s, 80 m | 172 | 140 / 2 / 0 / 0 (140 / 0 / 0 / 0) | 141 / 2 / 0 / 2 | 142 / 2 / 0 / 7 | 143 / 2 / 0 / 16 | |
| 2 views, no overlap, causal | 15 steps (38 s, 150 m) | 125 | **90 / 2 / 0 / 0** (100 / 0 / 0 / 0 of 135) | 91 / 2 / 0 / 0 | 92 / 2 / 0 / 0 | 93 / 2 / 0 / 0 | 93 / 2 / 2 / 13 |
| 2 views, overlap <= 0.1, causal | 13 steps (33 s, 130 m) | 143 | 107 / 2 / 0 / 0 (111 of 142) | 108 / 2 / 0 / 0 | 110 / 2 / 0 / 0 | 112 / 2 / 0 / 0 | 112 / 2 / 4 / 17 |
| 2 views, no overlap, delayed | delay 13 steps | 195 | **146 / 2 / 0 / 0** (155 of 197) | 149 / 2 / 0 / 0 | 150 / 3 / 0 / 0 | 151 / 4 / 0 / 0 | 151 / 4 / 0 / 16 |
| 2 views, overlap <= 0.1, delayed | delay 9.5 steps | 204 | 151 / 2 / 0 / 0 (151 of 204) | 153 / 2 / 0 / 0 | 154 / 3 / 0 / 0 | 156 / 4 / 0 / 0 | 156 / 4 / 7 / 25 |
| 3 views, no overlap, causal | 32 steps (80 s) | 32 | 19 / 1 / 0 / 0 (26 of 34) | 19 / 1 / 0 / 0 | 25 / 1 / 0 / 0 | 26 / 1 / 0 / 0 | 26 / 1 / 0 / 0 |
| 3 views, overlap <= 0.1, causal | 27 steps (68 s) | 61 | 43 / 0 / 0 / 0 (49 of 75) | 43 / 0 / 0 / 0 | 44 / 0 / 0 / 0 | 46 / 0 / 0 / 0 | 46 / 0 / 0 / 0 |
| 3 views, overlap <= 0.1, delayed | delay 13 steps | 153 | 95 / 0 / 0 / 0 (103 of 160) | 96 / 0 / 0 / 0 | 98 / 1 / 0 / 0 | 102 / 2 / 0 / 0 | 102 / 2 / 0 / 0 |

Strips of 7 (image motion, same tolerance): neighbours at N = 1 give 173 / 1 / 0 / 9 of 200; gap 4: 156 / 1 / 0 / 1;
gap 8: 146 / 1 / 0 / 2; gap 12: 129 / 1 / 0 / 1; gap 16: 117 / 1 / 0 / 0. Two views without overlap, N = 1: causal
76 / 1 / 0 / 0 of 79 (21 steps, 53 s), delayed 126 / 1 / 0 / 0 of 136; overlap <= 0.1: 85 of 101 and 145 of 180,
0 / 0.

- **Two views without overlap need only their first hypotheses.** At N = 1, 3 and 10, none of 32 settings each
  (single images and strips, oracle and image motion, causal and delayed, overlap 0 and 0.1, tolerance 10 m and
  10 m + 10%) gives a wrong place or a control acceptance. N = 30 gives 1 control acceptance in 2 strip settings;
  N = 300 fails in 29 of 32 (up to 7 wrong, 25 control). Three views: no failure at any N (150 settings).
- **Neighbouring images still share their false first place.** At N = 1 the control accepts 7 of 200 neighbour pairs
  (strips 9), 2 at gap 2 (strips 9), and for strips 1-2 up to gap 12 (120 m). Single images give 0 at gaps 4 and 8,
  but with 2 at gap 2 and the strip results this is no margin: the overlap still links the false places after the
  second check. From gap 16 (no overlap) on: 0 in every case.
- **Delay.** The safe two-view rule answers after the first earlier query without overlap: median 15 steps (38 s,
  150 m) for single images, 21 steps (53 s) for strips; with overlap <= 0.1, 13 steps (33 s). Neighbours (2.5-10 s)
  are not safe. Against section 4 (tail-ordered lists of 1,000): two views were not safe at any N; with the second
  check they are, and they answer 90 of 125 (causal) and 146 of 195 (delayed) single images.
- A single-view rule of the agent "geo2" was not reported to this agent; no union is given.
