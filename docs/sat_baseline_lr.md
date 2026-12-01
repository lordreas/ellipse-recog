# Learned retrieval and a learned matcher on the satellite map: the baseline (agent "lrbase", 2026-11-26)

Brief: the user asked on 2026-11-26 for "the most relevant baselines to our problem". This is the baseline that a
robotics reviewer expects for drone-image place recognition on a satellite map: learned image retrieval over satellite
tiles, then a learned matcher for the pose. Branch `worktree-agent-a871f97b1e42c1c42` (from `satellite-recog` at
370d4b3). Tune part only (the 204 single images of MARS-LVIG AMtown01 of `run.part_frames`); no file of the held-out
("report") part was run or read. No file under `src/` was changed. ORACLE = a number that uses the ground truth
(evaluation and diagnosis only). VPR = visual place recognition. GeM = generalised mean pooling. RANSAC = random
sample consensus.

## 0. Summary

**Built:** MegaLoc (a trained VPR model: DINOv2 ViT-B/14 with a SALAD-type aggregation) and plain DINOv2 (GeM and
mean pooling) over 984,064 north-up satellite tiles of 100 m with a 50 m stride on the whole 2,460 km2 map; the query
described at 24 headings; exact retrieval on the GPU; the best K tiles matched with RoMa v2 or SuperPoint + LightGlue
(4 rotations), a similarity fitted with RANSAC, the tile with the most inliers answered; decision by the tail rule
1e-3 with a not-in-map control, thresholds from the other half of the tune queries (as our tune numbers). Same
knowledge as our method: known scale, levelled nadir view, no heading, no position prior.

**Result (tune part, 204 single images):** the learned baseline is strong. Its limit is the retrieval (MegaLoc R@20
falls from 171 at 25 km2 to 114 at 2,460 km2); the matcher turns almost every retrieved true place into a found pose
and refuses the look-alikes. With K = 100 it finds as many queries at 2,460 km2 as our method with the image check,
and more than our method without images; it needs 26 times more storage on the robot (descriptors and images).

| Map (km2) | MegaLoc R@1 / R@20 / R@300 (tile within 50 m) | Ours: true hypothesis in best 1 / 20 / 300 (10 m, 5 deg) | MegaLoc + LightGlue, K = 20: found / wrong / control | K = 100: found / wrong / control | MegaLoc + RoMa v2, K = 20 | K = 100 |
|---|---|---|---|---|---|---|
| 25 | 81 / 171 / 204 | 178 / 187 / 187 | 197 / 0 / 1 | 203 / 0 / 0 | 189 / 0 / 0 | 199 / 0 / 1 |
| 100 | 72 / 161 / 204 | 161 / 187 / 187 | 186 / 0 / 1 | 203 / 0 / 0 | 178 / 0 / 0 | 198 / 0 / 1 |
| 225 | 69 / 146 / 203 | 142 / 184 / 187 | 171 / 0 / 0 | 200 / 0 / 0 | 165 / 0 / 2 | 194 / 0 / 0 |
| 400 | 68 / 140 / 202 | 140 / 184 / 187 | 164 / 0 / 0 | 200 / 0 / 0 | 157 / 0 / 1 | 191 / 0 / 0 |
| 625 | 65 / 128 / 198 | 122 / 171 / 187 | 148 / 0 / 0 | 196 / 0 / 0 | 141 / 0 / 0 | 189 / 0 / 1 |
| 1,225 | 63 / 121 / 194 | 107 / 159 / 186 | 139 / 0 / 0 | 191 / 0 / 0 | 134 / 1 / 2 | 186 / 1 / 3 |
| 2,460 | 60 / 114 / 184 | 97 / 145 / 179 | 126 / 0 / 0 | 178 / 0 / 0 | 120 / 0 / 0 | 171 / 1 / 1 |

At 2,460 km2, the decisions side by side (found / near / wrong place / control answers of 204; time per query;
map on the robot):

| Method | Found | Near | Wrong | Control | Time per query | Map on the robot |
|---|---|---|---|---|---|---|
| Ours, one view, no image | 139 | 0 | 0 | 0 | 3.9 s | 1.0 GB |
| Ours, causal (an earlier view may confirm), no image | 163 | 2 | 0 | 0 | 3.9 s | 1.0 GB |
| Ours, a later view allowed, no image | 177 | 2 | 0 | 0 | 3.9 s + the wait for the view | 1.0 GB |
| Ours, image check (300 hypotheses) | 178 | - | 0 | 0 | about 4.2 s | 1.0 GB + 9.7 GB images |
| MegaLoc + LightGlue, K = 20 | 126 | 1 | 0 | 0 | 0.8 s | 26.3 GB |
| MegaLoc + LightGlue, K = 50 | 159 | 1 | 0 | 0 | 1.9 s | 26.3 GB |
| MegaLoc + LightGlue, K = 100 | **178** | 1 | **0** | **0** | 3.8 s | 26.3 GB |
| MegaLoc + LightGlue, K = 300 | **196** | 1 | **0** | **0** | 11.3 s | 26.3 GB |
| MegaLoc + RoMa v2, K = 20 | 120 | 1 | 0 | 0 | 2.5 s | 26.3 GB |
| MegaLoc + RoMa v2, K = 100 | 171 | 1 | 1 | 1 | 12.4 s | 26.3 GB |

(Times: ours from docs/sat_scaling.md (3.06 s vote, pieces in turn) and docs/sat_noimg_report.md (0.81 s second
check), image check 1.1 s per query at 300 hypotheses with the GPU scorer (docs/sat_imgcheck.md section 6.1); the
baseline measured under the exclusive GPU lock, section 6. 26.3 GB = 16.6 GB of MegaLoc descriptors + 9.7 GB of
satellite images.)

- **Where the baseline wins:** found answers at every map size once K is large enough (K = 100: 203 at 25 km2, 178 at
  2,460 km2; K = 300: 196 at 2,460 km2), with 0 wrong places and 0 control answers for LightGlue. A single image is
  enough; our single-view rule finds 139 at 2,460 km2.
- **Where our method wins:** the map is 26 times smaller (1.0 GB of corners against 16.6 GB of descriptors plus the
  9.7 GB of images that the matcher reads), it needs no image on the robot for the decision without images, and its
  hypothesis list is better ordered (true place first 97 against MegaLoc R@1 60 at 2,460 km2, with a stricter
  criterion). The time per query is about the same at K = 100 (3.8 s against 3.9 s); the baseline's GPU memory with
  the database resident is 17 GB (ours 15.2 GB with all pieces resident, 0.3-0.6 GB one piece at a time).
- **Complementary:** per query at 2,460 km2, MegaLoc + LightGlue K = 100 and our causal rule find 148 together, 30
  only the baseline, 15 only ours, 11 neither (union 193; section 5.3).
- **Plain DINOv2 is not a usable baseline** here (R@300 112-137 at 2,460 km2: a few generic village tiles attract
  many queries); MegaLoc is the reference. RoMa v2 is robust to any heading but slower than SuperPoint + LightGlue
  and has one wrong answer at 2,460 km2; LightGlue at 4 rotations is the better matcher here.
- **Held-out run** (section 11; 203 queries, everything frozen, pre-registered in commit 4bd1097): MegaLoc +
  LightGlue K = 100 finds **146**, 0 wrong place, 0 control answers (K = 20 / 50 / 300: 118 / 138 / 160). Ours on the
  same queries (stored): causal 85, a later view allowed 99, image check 106, true place in our best 300 107.
- **Caveats:** one flight area, settings chosen on the tune queries, no drone-to-satellite model tried;
  retrieval truth (50 m) is weaker than ours (section 7).

## 1. Set-up (same knowledge as our method)

Task: one levelled nadir drone image at a known ground scale (0.25 m per pixel from the measured height above
ground, the image cache `cache/img025/drone` of the image check), unknown position and heading, the satellite map of
2,460 km2 (zoom-19 tiles, 9.7 GB). No position prior, no heading prior. Code `scripts/aerial/lr_*.py`; outputs
`data/work/demos/aerial/baselines/lr/`, tables `data/work/demos/aerial/results/lr-*.csv`.

**B1. Reference database** (`lr_build.py`, `lr_common.py`). The map box of the piece runs (centre (285.4, 234.6),
half 24,800 m) in the map frame; the tiles are read at map + the calibration shift of the evaluation
(`sat/sat_shift.json`), as every satellite reader of the demo. Tiles: north-up squares of 100 m (the short side of
a drone image is 85-141 m, median 111 m), 322 x 322 pixels (0.3106 m per pixel, the input size of MegaLoc; the drone
crop has the same metres per pixel), centres on a grid of 50 m (half a tile) inside every 5 km piece: 100 x 100 tiles
per piece, 984,064 tiles in all. The raster is bilinear from the zoom-19 tiles with the exact ENU-to-tile mapping
(a cubic fit on a 17 x 17 grid per block, residual below 0.02 pixel; identical to `satellite.raster` on three test
boxes). Descriptors (float16, L2-normalised; float16 against float32 compute: cosine above 0.9999 on 100 tiles):

- (b) **MegaLoc** (Berton and Masone 2025; DINOv2 ViT-B/14 with a SALAD-type optimal-transport aggregation, trained
  for VPR on several large street-level and landmark datasets; torch.hub `gmberton/MegaLoc`, weights cached,
  8,448 dimensions). It stands for "a trained place-recognition head on DINOv2" (SALAD and its successors).
- (a) **DINOv2** ViT-B/14 (`facebook/dinov2-base`, not trained for VPR), last-layer patch tokens pooled by GeM
  (p = 3, values clamped at 1e-6) and by the mean (GeM with p = 1); 768 dimensions each.

**B2. Heading.** The query is described at 24 headings (every 15 deg): the drone image rotated about its nadir pixel
to north up for that heading, resampled to 0.3106 m, cut to 322 x 322 centred on the nadir pixel, pixels outside the
image black. The tiles are described once (north up). A tile's score is its best cosine similarity over the 24
headings; that heading goes to the matcher.

**B3. Retrieval** (`lr_query.py`). Exact: the cosine similarity of the 24 query descriptors to every tile (one matrix
product per piece on the GPU), best heading per tile, the best 300 tiles per piece, merged for each nested map (the
pieces of `sc_global.nested`: 1, 4, 9, 16, 25, 49, 100 pieces = 25, 100, 225, 400, 625, 1,225, 2,460 km2; the
database of a nested map is a subset of the full one). Retrieval truth (ORACLE): a tile is **true if its centre lies
within 50 m (half a tile) of the true nadir point**; the heading does not enter this rule. With a 50 m grid at least
one tile is always true (about 3 on average).

**B4. Pose and decision** (`lr_pairs.py`, `lr_match.py`, `lr_match_lg.py`, `lr_eval.py`). Each of the best K tiles is
matched against the drone image: image A = the drone image (0.25 m), image B = the colour satellite crop on the drone
pixel grid at the tile centre and the retrieval's heading, 32 m margin on every side (`imgcheck.SatSampler`, the
reader of the image check). Matchers:

- **RoMa v2** (setting `base`, 640 x 640, bidirectional, 5,000 sampled matches; the environment and weights of the
  image check);
- **SuperPoint + LightGlue** (at most 2,048 keypoints per image, native 0.25 m resolution; the drone image at 4
  rotations, 90 deg apart, the rotation with the most LightGlue matches kept).

A similarity is fitted with RANSAC to the matches (RoMa: certainty >= 0.5) (OpenCV `estimateAffinePartial2D`, 2 m =
8 pixel threshold, 5,000 iterations); its inliers are the score, and the pose (nadir point, heading) follows from the
fit. The answer of a query is the tile with the most inliers among the K (ties: the better retrieval rank). Found =
within 10 m and 5 deg of the truth; near = within 50 m, not found; wrong place = beyond 50 m (our criteria).

**Control** (not in the map): the same queries against the database without the tiles whose centre lies within 300 m
of the true nadir point; every answer there is false (a matcher crop reaches at most 178 m from its tile centre and a
drone image at most 133 m from its nadir point, so a tile 300 m away can touch the true footprint only in a corner
sliver of at most 11 m; no control answer has a pose within 136 m of the truth). **Decision:** accept the answer if its inlier count exceeds a
threshold; the threshold of a query comes from the other half of the queries (even / odd index, as `g2_eval.evaluate`
and the tune numbers of our method). Rule `tail`: the tail rule 1e-3 of `g2_eval.tail_threshold` (exponential tail
above the 99th percentile of the inlier counts of all false hypotheses among the K of every query of the half,
in-map and control; the larger of the two values); rule `maxctrl`: the largest inlier count of a control answer of
the half.

## 2. Small end-to-end pass on 25 km2 (piece 44; settles the choices; tune part)

Database of piece 44 (10,000 tiles; 22 s with both models, 524 tiles per second on the GPU). Queries at 72 headings
(every 5 deg) and two fills of the pixels outside the image (black, mean colour); the subsets of 12, 24, 36 and 72
headings come from the same descriptors (`results/lr-recall-test.csv`).

| Descriptor (fill black) | R@1 at 12 / 24 / 36 / 72 headings | R@20 at 12 / 24 / 36 / 72 | R@100 at 24 | R@300 at 24 |
|---|---|---|---|---|
| MegaLoc | 83 / 81 / 86 / 78 | 171 / 171 / 166 / 169 | 202 | 204 |
| MegaLoc, fill mean colour | 78 / 78 / 75 / 75 | 168 / 169 / 168 / 165 | 201 | 204 |
| DINOv2 GeM | 31 / 33 / 32 / 35 | 84 / 87 / 86 / 83 | 166 | 203 |
| DINOv2 mean | 17 / 17 / 10 / 15 | 103 / 111 / 105 / 111 | 188 | 204 |
| DINOv2 class token | 13 / 17 / 20 / 24 | 74 / 74 / 70 / 65 | 162 | 200 |

Choices: **MegaLoc**, black fill, **24 headings** (the counts at 12-72 headings differ by noise; 24 gives the
matcher a heading within 7.5 deg when the best heading is right, at half the cost of 36 or 72). DINOv2: GeM (better
R@1) and mean (better R@20-R@100) are both kept for the full map; the class token is dropped.

**The heading of the retrieval is often wrong** (ORACLE; MegaLoc, 24 headings, the first true tile of each query):
within 7.5 deg of the truth for 60 of 204, the next step (7.5-22.5 deg) for 63, 22.5-67.5 deg for 44, 67.5-112.5 deg
for 28, 112.5-180 deg for 9. The descriptor separates places better than headings (roads, field strips and rows of
houses look alike at 90 and 180 deg).

**Tolerance of the matchers to a wrong heading** (ORACLE test: 30 queries, the crop at the true place shifted by
25 m, the heading offset by 0-180 deg; found = the fitted pose within 10 m and 5 deg):

| Heading offset (deg) | 0 | 10 | 20 | 30 | 45 | 60 | 90 | 180 |
|---|---|---|---|---|---|---|---|---|
| RoMa v2, found of 30 (median inliers) | 28 (2,988) | 26 | 28 | 28 | 27 | 28 | 28 | 29 (3,258) |
| SuperPoint + LightGlue, one rotation, found of 30 (median inliers) | 30 (244) | 30 | 30 | 30 | 26 (190) | 4 | 0 | 0 |

RoMa v2 does not need the heading; SuperPoint + LightGlue does, so it runs at 4 rotations of the drone image (90 deg
apart: the residual is at most 45 deg). The pose of a true pair is accurate (median position error 0.5-0.8 m).

**Matching on 25 km2** (K = 5, 10, 20; 5,268 pairs, in-map and control; `results/lr-test-megaloc_black_r24-{out,lg}.csv`):

| Matcher | K | True in K (pose) | Best of K found | Found / near / wrong / no answer (tail rule) | Control answers | Threshold (inliers, even / odd half) |
|---|---|---|---|---|---|---|
| RoMa v2 | 5 | 146 | 146 | 142 / 1 / 2 / 59 (largest control score: tail fit not possible) | 1 | 256 / 304 |
| RoMa v2 | 10 | 178 | 177 | 174 / 1 / 0 / 29 | 1 | 389 / 528 |
| RoMa v2 | 20 | 192 | 192 | 189 / 1 / 0 / 14 | 0 | 600 / 772 |
| SuperPoint + LightGlue | 5 | 149 | 149 | 147 / 1 / 0 / 56 (largest control score) | 1 | 55 / 50 |
| SuperPoint + LightGlue | 20 | 199 | 198 | 197 / 1 / 0 / 6 | 1 | 57 / 52 |

The inlier threshold of 2 m against 1 m or 3 m changes the RoMa counts by at most one query (kept: 2 m). Inliers of
the found RoMa answers: 5th percentile 1,849, median 3,409; the best control answer of a query: median 78, largest
489. The 12 queries that RoMa misses at K = 20 (frames 6166, 10266, 10291, 10316, 10341, 10391, 10441, 12141, 12166,
12191, 12266, 12891) lie mostly in the two runs of frames where RoMa found few or no matches in the image check too
(docs/sat_imgcheck.md section 8).

## 3. The database of 2,460 km2

984,064 tiles (100 pieces; every tile fully covered by satellite images). Build (`lr_build_all.sh`, 5 raster workers,
both models in one pass, shared GPU under the load of other agents): 1.04 h of wall time summed over the pieces
(pauses for the GPU lock not counted), of it 0.87 h on the GPU (230-370 tiles per second under load; 524 tiles per
second for piece 44 with less load) and 2.37 h of raster time summed over the workers. On an idle GPU both models
would take about 31 minutes (524 tiles per second).

| Descriptor | Dimensions | Storage at 2,460 km2 (float16) | Per km2 |
|---|---|---|---|
| MegaLoc | 8,448 | 16.63 GB | 6.76 MB |
| DINOv2 GeM | 768 | 1.51 GB | 0.61 MB |
| DINOv2 mean | 768 | 1.51 GB | 0.61 MB |

The matcher needs the satellite images on the robot as well (9.7 GB at zoom 19). Our map: 1.0 GB of corners, no image.

## 4. Retrieval (B3; `results/lr-recall-full.csv`, ORACLE)

Recall@K: queries of 204 with a true tile (centre within 50 m of the true nadir point) among the best K tiles.

| Map (km2) | MegaLoc R@1 / 5 / 20 / 100 / 300 | DINOv2 GeM R@1 / 5 / 20 / 100 / 300 | DINOv2 mean R@1 / 5 / 20 / 100 / 300 |
|---|---|---|---|
| 25 | 81 / 129 / 171 / 202 / 204 | 33 / 47 / 87 / 166 / 203 | 17 / 49 / 111 / 188 / 204 |
| 100 | 72 / 117 / 161 / 201 / 204 | 33 / 46 / 82 / 154 / 198 | 17 / 47 / 97 / 184 / 202 |
| 225 | 69 / 109 / 146 / 188 / 203 | 31 / 45 / 67 / 144 / 188 | 14 / 42 / 85 / 175 / 198 |
| 400 | 68 / 104 / 140 / 186 / 202 | 31 / 45 / 65 / 139 / 184 | 14 / 42 / 81 / 173 / 198 |
| 625 | 65 / 101 / 128 / 177 / 198 | 24 / 39 / 60 / 124 / 175 | 10 / 38 / 70 / 152 / 194 |
| 1,225 | 63 / 97 / 121 / 169 / 194 | 23 / 35 / 54 / 105 / 163 | 8 / 37 / 57 / 131 / 186 |
| 2,460 | **60 / 85 / 114 / 156 / 184** | 6 / 26 / 38 / 66 / 112 | 3 / 30 / 44 / 77 / 137 |

For comparison, our method (`results/sc-s3-lists.csv` of the scaling study, ORACLE): a hypothesis within 10 m and
5 deg (a stricter criterion than a tile within 50 m) in the best 1 / 5 / 20 / 100 / 300 of the merged list, before
the second check: 25 km2 178 / 186 / 187 / 187 / 187; 625 km2 122 / 148 / 171 / 185 / 187; 2,460 km2 97 / 123 / 145
/ 172 / 179.

- MegaLoc is far better than plain DINOv2 at every size, and it falls more slowly with the map: R@1 81 to 60, R@20
  171 to 114, R@300 204 to 184 from 25 to 2,460 km2.
- DINOv2 collapses on the last ring of pieces (1,225 to 2,460 km2: R@300 163 to 112 with GeM): a few generic village
  tiles become the first answer of many queries ("hubs"; one tile of piece 8 is first for 20 queries with mean
  pooling). DINOv2 is not used for the pose stage.
- The heading of the best rotation at the first true tile is as unreliable on the full map as on 25 km2 (MegaLoc:
  within 15 deg for 54% of the queries; DINOv2 GeM 46%, mean 52-57%).
- Our list has the true place first far more often (178 against 81 at 25 km2, 97 against 60 at 2,460 km2) with a
  stricter criterion; at 300 the two are close (179 against 184 at 2,460 km2, ours 10 m / 5 deg, MegaLoc 50 m).

## 5. Pose and decision (B4)

### 5.1 K = 20, every map size (`results/lr-full-megaloc_black_r24-{out,lg}.csv`)

Found / near / wrong place / no answer with the tail rule (threshold from the other half), control answers (of
204), and ORACLE "true in K" (a fitted pose of the best K tiles within 10 m and 5 deg):

| Map (km2) | RoMa v2: true in 20; found / near / wrong / none; control | SuperPoint + LightGlue: true in 20; found / near / wrong / none; control |
|---|---|---|
| 25 | 192; 189 / 1 / 0 / 14; 0 | 199; 197 / 1 / 0 / 6; 1 |
| 100 | 182; 178 / 1 / 0 / 25; 0 | 191; 186 / 1 / 0 / 17; 1 |
| 225 | 170; 165 / 1 / 0 / 38; 2 | 173; 171 / 1 / 0 / 32; 0 |
| 400 | 164; 157 / 1 / 0 / 46; 1 | 167; 164 / 1 / 0 / 39; 0 |
| 625 | 145; 141 / 1 / 0 / 62; 0 | 148; 148 / 1 / 0 / 55; 0 |
| 1,225 | 137; 134 / 1 / 1 / 68; 2 | 139; 139 / 1 / 0 / 64; 0 |
| 2,460 | **122; 120 / 1 / 0 / 83; 0** | **126; 126 / 1 / 0 / 77; 0** |

With the rule "largest control score of the other half" (`maxctrl`): RoMa 189 / 179 / 165 / 157 / 142 / 135 / 121
found and 2 / 1 / 1 / 1 / 2 / 4 / 1 control answers; LightGlue 197 / 186 / 171 / 164 / 148 / 139 / 126 found and
1 / 1 / 1 / 1 / 0 / 0 / 0 control answers (25 to 2,460 km2). The tail rule is the one of our method and is kept.

- The matcher turns almost every retrieved true place into a found pose: the decision finds 120 of the 122 (RoMa)
  and 126 of the 126 (LightGlue) at 2,460 km2. True in 20 exceeds R@20 (122 against 114) because a crop with 32 m
  margin also covers true places whose tile centre is more than 50 m away.
- The baseline's limit is the retrieval: R@20 falls from 171 to 114 between 25 and 2,460 km2, and the found answers
  follow it (189 to 120 with RoMa, 197 to 126 with LightGlue).
- SuperPoint + LightGlue at 4 rotations is as good as or better than RoMa v2 here, at a third of the time (section 6).
- Inlier thresholds of the tail rule: RoMa 465-915 inliers (of 5,000 sampled matches), LightGlue 48-71 (of at most
  2,048 keypoints). Found answers (all sizes): median 3,332 inliers, 5th percentile 2,060 (RoMa); median 243, 5th
  percentile 125 (LightGlue). Best control answer: up to 946 (RoMa) and 55 (LightGlue) inliers: RoMa gives many
  coherent matches on look-alike fields and villages, so its threshold is high.

### 5.2 K = 50, 100 and 300 (`results/lr-full-megaloc_black_r24-{out,lg}.csv`)

Found with the tail rule (true in K in brackets); wrong places and control answers named where not 0:

| Map (km2) | LightGlue K = 20 | K = 50 | K = 100 | RoMa v2 K = 20 | K = 50 | K = 100 |
|---|---|---|---|---|---|---|
| 25 | 197 (199); control 1 | 201 (202) | 203 (204) | 189 (192) | 194 (202); control 1 | 199 (203); control 1 |
| 100 | 186 (191); control 1 | 201 (202) | 203 (204) | 178 (182) | 195 (202) | 198 (203); control 1 |
| 225 | 171 (173) | 197 (199) | 200 (202) | 165 (170); control 2 | 189 (195); control 1 | 194 (202) |
| 400 | 164 (167) | 195 (196) | 200 (202) | 157 (164); control 1 | 185 (191); control 1 | 191 (200) |
| 625 | 148 (148) | 183 (187) | 196 (199) | 141 (145) | 173 (179); wrong 1, control 1 | 189 (195); control 1 |
| 1,225 | 139 (139) | 171 (175) | 191 (195) | 134 (137); wrong 1, control 2 | 164 (169); wrong 1, control 1 | 186 (189); wrong 1, control 3 |
| 2,460 | 126 (126) | 159 (161) | 178 (182) | 120 (122) | 152 (156); wrong 1, control 1 | 171 (176); wrong 1, control 1 |

LightGlue with K = 300 at 2,460 km2: **196 found (199 true in 300), 1 near, 0 wrong, 0 control answers**, threshold
67 / 67 inliers; 11.3 s per query. Every row has 1 near answer (frame 12891, position within 1.1 m, heading error
5.6-6.0 deg).

- At 2,460 km2, **MegaLoc + SuperPoint + LightGlue with K = 100 finds 178 of 204, 0 wrong place, 0 control
  answers** (threshold 62 / 65 inliers); the true place is among the fitted poses of the 100 for 182. The found poses
  are accurate: median 0.76 m and 0.22 deg (90th percentile 1.55 m). The answer's tile has the median position 17.5 in the
  retrieval list (counted from 0; 90th percentile 77): the matcher, not the descriptor, picks the place. One answer is near
  (frame 12891: 0.6 m, heading error 6.0 deg); 4 best-of-K found answers stay below the threshold.
- RoMa v2 with K = 100: 171 found, 1 near, **1 wrong place and 1 control answer** (frame 10341: the same look-alike
  tile 16 km away with 829 inliers in the in-map and in the control list, threshold 793).
- More tiles help as long as the matcher's false matches stay below the threshold: true in K grows from 126 (K = 20)
  to 161 (50), 182 (100) and 199 (300) with LightGlue, while its threshold rises only from 59 / 48 to 62 / 65 inliers
  (K = 100) and 67 / 67 (K = 300). The tail of LightGlue's false inlier counts is short (largest control answer 55
  inliers against a median of 243 for the found answers); RoMa's is long (946), so RoMa needs a high threshold and
  still lets one look-alike through.

### 5.3 Per query at 2,460 km2 against our decisions (`lr_table.py`)

Found by both / by the baseline only / by ours only / by neither (of 204):

| Baseline | Ours, one view | Ours, causal | Ours, later view allowed | Ours, image check |
|---|---|---|---|---|
| MegaLoc + LightGlue K = 20 | 91 / 35 / 48 / 30 | 103 / 23 / 60 / 18 | 115 / 11 / 62 / 16 | 114 / 12 / 64 / 14 |
| MegaLoc + LightGlue K = 100 | 130 / 48 / 9 / 17 | 148 / 30 / 15 / 11 | 163 / 15 / 14 / 12 | 163 / 15 / 15 / 11 |
| MegaLoc + LightGlue K = 300 | 136 / 60 / 3 / 5 | 160 / 36 / 3 / 5 | 174 / 22 / 3 / 5 | 175 / 21 / 3 / 5 |
| MegaLoc + RoMa v2 K = 100 | 130 / 41 / 9 / 24 | 144 / 27 / 19 / 14 | 157 / 14 / 20 / 13 | 156 / 15 / 22 / 11 |

The two methods fail on partly different queries: with K = 100 the union of LightGlue and our causal rule is 193.

## 6. Cost (B5)

Measured under the exclusive GPU lock (`lr_time_all.sh`; RTX 5090; processor load average 40-47 from other agents
during the run): `results/lr-timing-megaloc.json` (20 queries, medians) and 100 pairs of the K = 20 list at
2,460 km2 per matcher (`baselines/lr/time/`).

| Step (per query) | Time |
|---|---|
| 24 rotated crops of the query (processor) | 18 ms |
| MegaLoc descriptors of the 24 crops (GPU, one batch) | 19 ms |
| Retrieval, database resident on the GPU, at 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2 | 0.22 / 0.50 / 1.03 / 1.74 / 2.71 / 5.14 / 10.2 ms |
| RoMa v2 per tile: satellite crop 22 ms + match and sample 102 ms + fit 0.2 ms | 124 ms |
| SuperPoint + LightGlue per tile: crop 8 ms + SuperPoint of the crop and 4 LightGlue matches 29 ms + fit 0.3 ms | 38 ms |

SuperPoint of the 4 query rotations runs once per query and was not timed apart. Per query at 2,460 km2:
**LightGlue K = 20: 0.8 s; K = 100: 3.8 s; RoMa K = 20: 2.5 s; K = 100: 12.4 s** (the matching is 95-99% of it).
Our method: 3.06 s (vote, pieces in turn) + 0.81 s (second geometric check of 300 hypotheses) = 3.9 s for the
decision without images; the image check of 300 hypotheses costs 1.1 s per query (GPU scorer,
docs/sat_imgcheck.md section 6.1). Under the shared load of the runs the matching itself was slower (median per
pair: RoMa 107-212 ms, 1.1-2.1 times; LightGlue 71-181 ms, 2.4-6.2 times).

| Resource | Baseline (MegaLoc + matcher) | Our method |
|---|---|---|
| Map on the robot | 16.63 GB descriptors (6.76 MB per km2) + 9.7 GB satellite images for the matcher = 26.3 GB | 1.0 GB of corners (no image) |
| GPU memory | 17.1 GB peak with the database resident (15.9 GiB of descriptors, 0.9 GB model); matcher 3.3 GB (RoMa) or 0.7 GB (LightGlue) | 15.2 GB with all pieces resident, 0.3-0.6 GB with one piece at a time |
| Build of the map | 1.04 h (GPU 0.87 h under load; about 31 min on an idle GPU) | (corners and triples: docs/sat_scaling.md) |
| Growth with the map | retrieval linear (4.2 microseconds per km2 resident); matching fixed by K, but K must grow to keep the true place in the list (R@20 171 to 114) | linear (1.25 ms per km2) |

## 7. Caveats

- **Domain gap.** Neither descriptor nor matcher was trained on drone-to-satellite pairs or on this area. MegaLoc was
  trained on ground-level VPR data (street view, landmarks, indoor; to our knowledge no overhead images, not
  verified); DINOv2 is a general self-supervised model; RoMa v2 and SuperPoint + LightGlue are general matchers. A
  model trained for drone-to-satellite retrieval (for example on University-1652, SUES-200, UAV-VisLoc or DenseUAV)
  could retrieve better; none was tried (public weights for nadir drone images at a known scale and an unknown
  heading were not looked for; that is the next baseline if a reviewer asks for one).
- **Same knowledge, other use of it.** The baseline gets the scale (tiles and crops at the same metres per pixel) and
  the levelled nadir view, as our method; it gets no heading (24 headings are tried) and no position prior.
- **Our criteria.** Found = 10 m and 5 deg; wrong place = beyond 50 m; the decision threshold from the other half of
  the tune queries with the same tail rule 1e-3 (`g2_eval.tail_threshold`) and the same kind of not-in-map control
  (here per query: the tiles within 300 m of the truth removed; our method removes the flight pieces). The worst
  case of a crop 300 m away touching the true footprint is a corner sliver of 11 m (largest reach of a drone image
  from its nadir point 133 m, crop margin 32 m); no control answer has a pose within 136 m (RoMa) or 246 m
  (LightGlue) of the truth.
- **Retrieval truth** is a tile centre within 50 m of the true nadir point: weaker than our "true hypothesis" (a pose
  within 10 m and 5 deg). The fair comparison at the pose level is "true in K" (a fitted pose of the best K found)
  and the decision.
- **One flight area** (AMtown01, 204 tune queries, one season of satellite images). The 2,460 km2 map is mostly
  fields, villages and hills around one town; other terrain may rank the methods differently.
- **Choices made on the tune part** (headings, fill, tile size kept at 100 m with a 50 m stride, crop margin 32 m,
  2 m inlier threshold, K): not held out. The held-out part was not run.
- **Times** were measured on the RTX 5090 of this machine shared with other agents (matching under load; the
  descriptor and retrieval times under the exclusive lock).

## 8. Commands

    G=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    # 25 km2 test (section 2)
    $G shared $M scripts/aerial/lr_build.py --pieces 44 --all-pool
    $G shared $M scripts/aerial/lr_query.py describe --tag test --nrot 72 --fills black,mean --all-pool
    $G shared $M scripts/aerial/lr_query.py retrieve --tag test --pieces 44 --sub 12,24,36,72
    $M scripts/aerial/lr_query.py recall --tag test --sizes 1
    $M scripts/aerial/lr_pairs.py --tag test --var megaloc_black_r24 --sizes 1 --K 20 --name k20
    $G shared scripts/tools/mem_run.sh 8 data/work/envs/romav2/.venv/bin/python -I scripts/aerial/lr_match.py \
        <store>/pairs_k20.npz <store>/out_k20.npz
    $G shared $M scripts/aerial/lr_match_lg.py <store>/pairs_k20.npz <store>/lg_k20.npz --nrot 4
    $M scripts/aerial/lr_eval.py --tag test --var megaloc_black_r24 [--matcher lg] --sizes 1 --Ks 5,10,20 \
        --scores inl,inl4,inl12
    # full map (sections 3-5)
    scripts/aerial/lr_build_all.sh
    $G shared $M scripts/aerial/lr_query.py describe --tag full --nrot 24 --fills black
    scripts/aerial/lr_full.sh retrieve all
    scripts/aerial/lr_full.sh recall
    # pair batches (a pair already in the store is not repeated): K = 20 at 25-225 / 400-1,225 / 2,460 km2,
    # K = 100 at 2,460 / 25 and 625 / the other sizes, K = 300 at 2,460 km2
    scripts/aerial/lr_full.sh pairs k20a 1,4,9 20;  scripts/aerial/lr_full.sh pairs k20b 16,25,49 20
    scripts/aerial/lr_full.sh pairs k20c 100 20;    scripts/aerial/lr_full.sh pairs k100a 100 100
    scripts/aerial/lr_full.sh pairs k100b 1,25 100; scripts/aerial/lr_full.sh pairs k100c 4,9,16,49 100
    scripts/aerial/lr_full.sh pairs k300a 100 300
    scripts/aerial/lr_full.sh chain roma k20a k20b k20c k100a k100b k100c
    scripts/aerial/lr_full.sh chain lg k20a k20b k20c k100a k100b k300a k100c
    $M scripts/aerial/lr_eval.py --tag full --var megaloc_black_r24 [--matcher lg] --sizes 1,4,9,16,25,49,100 \
        --Ks 1,5,20,50,100,300
    $M scripts/aerial/lr_pairs.py --tag full --var megaloc_black_r24 --sizes 100 --K 20 --no-control --every 41 \
        --name time --out data/work/demos/aerial/baselines/lr/time/pairs_time.npz
    $G exclusive scripts/aerial/lr_time_all.sh
    $M scripts/aerial/lr_table.py --tag full
    $M scripts/aerial/lr_plot.py

<store> = data/work/demos/aerial/baselines/lr/match/<tag>_megaloc_black_r24.

## 9. Files (per-query tables for every number)

Under `data/work/demos/aerial/` (20 GB in all, 19 GB of it the tile descriptors; the test descriptors of 72 headings
0.7 GB):

- `results/lr-recall-test.csv`, `results/lr-recall-full.csv`: per descriptor variant, map size and query: rank of the
  first true tile (`first_true`, -1 = none in 300), distance of the first tile, heading error of the best rotation at
  the first true tile, R@1 ... R@300 (section 2, 4).
- `results/lr-test-megaloc_black_r24-{out,lg}.csv` (25 km2 test) and `results/lr-full-megaloc_black_r24-{out,lg}.csv`
  (full map; `out` = RoMa v2, `lg` = SuperPoint + LightGlue): per map size, K, score, rule and query: threshold,
  answer (`chosen` = its rank in the retrieval list), inliers, position and heading error, accepted, found, near,
  wrong place, best of K found, true in K, first true tile, the control answer's score, acceptance and position error.
- `results/lr-summary-full.csv`: the counts of section 5; `results/lr-timing-{megaloc,dino_gem}.json`: section 6.
- `baselines/lr/db/<piece>.npz` (tile centres, valid share, build times) and `db/<model>/<piece>.npy` (descriptors);
  `baselines/lr/q/<tag>/` (query descriptors); `baselines/lr/lists/<tag>/<variant>/<piece>.npz` (best 300 tiles per
  piece, in-map and control); `baselines/lr/match/<tag>_megaloc_black_r24/{pairs,out,lg}_<batch>.npz` (every matched
  pair: inliers, fitted pose, times); `baselines/lr/time/` (timing pairs); `baselines/lr/logs/`.
- Figure `fig/baseline/lr_true_in_k.png` (`lr_plot.py`): true place in the best K against the map size, the
  baseline (MegaLoc + matcher, K = 20, 100; LightGlue also 300 at 2,460 km2) and our list (best 20, 100, 300).

Recount: `scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/lr_table.py --tag full` prints
every table of sections 3-6 from these files.

## 10. Not done, not verified

- **AnyLoc as published** (DINOv2 ViT-G/14, value facet of layer 31, VLAD with 32 clusters, 49,152 dimensions) was
  not built: about 13 times the parameters of ViT-B (several GPU hours for 984,064 tiles) and 97 GB of float16
  descriptors at 2,460 km2 (budget 30 GB). DINOv2 ViT-B with GeM and mean pooling stands in for it; both are far
  below MegaLoc.
- **No model trained for drone-to-satellite retrieval** (University-1652, SUES-200, DenseUAV, UAV-VisLoc families)
  and no fine-tuning on this area. ALIKED + LightGlue: the ALIKED LightGlue weights are not cached; not downloaded.
- **K = 300** only with LightGlue at 2,460 km2 (RoMa: K up to 100).
- **Strips and sequences**: the baseline answers single images only (no two-view rule, no strip of 7).
- **Tile size, stride, crop margin and the RANSAC model** were set once (100 m, 50 m, 32 m, similarity) and not
  varied; a homography was not tried (the images are levelled nadir views).
- **The decision of our method at the nested sizes** is not in the documents of this branch (only at 2,460 km2);
  the per-size comparison of section 0 uses our "true in best K" for the smaller maps.
- **Timing** of the matchers is from 100 pairs; SuperPoint of the 4 query rotations was not timed apart; the
  processor was loaded by other agents (load average 40-47) during the timing run.
- **MegaLoc's training data** (ground-level VPR data, no overhead images) is taken from its paper and README, not
  verified.
- **Held-out part:** sections 0-10 are tune numbers, with choices made on the same queries; the one held-out run is
  section 11.

## 11. Held-out run (pre-registration, written and committed 2026-11-26 16:35, before any held-out query was described or matched)

The user approved one run of the baseline on the held-out ("report") part of MARS-LVIG AMtown01 (coordinator's
message of 2026-11-26). Before this commit no held-out image was read, described or matched; the only held-out file
read was the frame column of `results/ni-report-s0-both.csv` (check of the frame list).

**Frozen from the tune part (no choice on the held-out part):**

- Map: the whole 2,460 km2 database of section 3 (984,064 tiles of 100 m, stride 50 m, 322 x 322 pixels at
  0.3106 m), MegaLoc descriptors (float16), as built; no rebuild.
- Query: the levelled drone image at 0.25 m (cache `img025`), 24 headings (15 deg), black fill, crop 322 x 322 centred
  on the nadir pixel.
- Retrieval: exact cosine similarity, best heading per tile, best 300 tiles per piece, merged over the 100 pieces.
- Matching: SuperPoint + LightGlue (at most 2,048 keypoints, 4 rotations of the drone image), satellite crop on the
  drone grid at the tile centre and the retrieval heading with 32 m margin, RANSAC similarity with a 2 m (8 pixel)
  inlier threshold and 5,000 iterations (`lr_match.fit`). Score = inlier count. Answer = the tile with the most
  inliers among the K (ties: better retrieval rank).
- K = **100 is the declared main variant**; K = 20, 50 and 300 are side rows of the same matching pass (prefixes of
  the K = 300 list).
- **Thresholds** (`scripts/aerial/lr_freeze.py`, from the stored tune files only; `results/lr-report-thresholds.json`):
  one per K, the tail rule 1e-3 (`g2_eval.tail_threshold`, N = K) on the inlier counts of all K hypotheses of the
  control list of ALL 204 tune queries at 2,460 km2 (not on halves). Accept if the inliers of the answer exceed it:

  | K | 20 | 50 | **100** | 300 |
  |---|---|---|---|---|
  | Threshold (inliers) | 54.05 | 59.03 | **62.91** | 67.34 |
  | Largest tune control score among the K | 41 | 50 | 55 | 55 |
  | Tail on the tune in-map false hypotheses (information, not used) | 56.08 | 59.50 | 63.68 | 67.07 |
  | Tune part with this threshold: found / near / wrong / control (information) | 126 / 1 / 0 / 0 | 159 / 1 / 0 / 0 | 178 / 1 / 0 / 0 | 196 / 1 / 0 / 0 |

- Queries: the 203 held-out single images of `run.part_frames(..., 'report', ...)`, the selection of our held-out
  runs. Checked: the list equals the frames of `results/ni-report-s0-both.csv` (203 of 203), none is a tune frame.
  `lr_query.py describe --check-frames` repeats the check before the first image is read.
- Control: the same queries against the database without the tiles whose centre lies within 300 m of the true nadir
  point; the same frozen thresholds; every acceptance there is false.
- Labels (evaluation only, ORACLE): found = within 10 m and 5 deg; near = within 50 m, not found; wrong place = beyond
  50 m; tile recall: a tile centre within 50 m of the true nadir point; true in K (pose): a fitted pose of the K found.
  The truth enters only the labels and the removal of the control tiles.

**Run:** `scripts/aerial/lr_report.sh` (describe with the frame check, retrieve, recall, pairs of K = 300 in-map
and control, SuperPoint + LightGlue under the shared GPU lock in jobs of 25 minutes, evaluation with the frozen
thresholds). One run. No re-run with other values; no change after a look at the failures. A re-run forced by a
technical fault (crash, wrong file) is reported here with what happened.

**Reported:** tile recall @1 / 5 / 20 / 100 / 300; per K: true tile in K, true in K (pose), pose found without the
decision, found / near / wrong place / no answer with the decision, control answers; time per query (the matching
times measured in the run under the shared load, and the estimate from the exclusive timing of section 6). Beside
it, our stored held-out numbers (not re-run): decision without images, causal 85 of 203 (`ni-report-s0-past.csv`),
a later view allowed 99 (`ni-report-s0-both.csv`), image check 106
(`ic-h1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv`), true place in our best
300: 107. Per-query overlap of the baseline at K = 100 with our causal decision and with our image check; found
queries per flight block. Files: `results/lr-recall-report.csv`, `results/lr-report-megaloc_black_r24-lg.csv` (one
row per K and query, with the control columns).

### 11.1 Result of the held-out run (2026-11-26 16:34-16:59, after the pre-registration commit 4bd1097)

The run went through once without a fault (`baselines/lr/logs/report.log`: no crash, no resume, no re-run). The frame
check passed (203 of 203). 62,372 pairs (K = 300, in-map and control) were matched in 24 minutes. Recount:
`scripts/aerial/lr_report_compare.py` (from `results/lr-report-megaloc_black_r24-lg.csv`,
`results/lr-recall-report.csv` and our stored files).

**Tile recall** (MegaLoc, 2,460 km2, of 203): R@1 / 5 / 20 / 100 / 300 = **58 / 91 / 115 / 151 / 166** (tune: 60 / 85 /
114 / 156 / 184 of 204).

| K | Threshold (frozen) | True tile in K | True in K (pose) | Pose found without the decision | Found | Near | Wrong place | No answer | Control answers | Matching time per query, median / 90th pct (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 54.05 | 115 | 121 | 121 | 118 | 0 | 0 | 85 | 0 | 0.42 / 0.56 |
| 50 | 59.03 | 139 | 142 | 142 | 138 | 0 | 0 | 65 | 0 | 1.04 / 1.41 |
| **100 (declared)** | **62.91** | **151** | **154** | **152** | **146** | **0** | **0** | **57** | **0** | **2.10 / 2.80** |
| 300 | 67.34 | 166 | 168 | 167 | 160 | 0 | 0 | 43 | 0 | 6.37 / 8.42 |

- Time per query: the matching times of this run (crop, SuperPoint and LightGlue, fit; GPU shared but quiet: 17 ms
  per pair median) plus about 0.05 s for the query descriptors and the retrieval (section 6). The estimate from the
  exclusive timing of section 6 (processor under load) is 0.8 / 1.9 / 3.8 / 11.3 s for K = 20 / 50 / 100 / 300.
- Found poses: median 0.67 m and 0.32 deg (90th percentile 1.4 m) at K = 100. Found answers have a median of 202
  inliers; the best control answer has at most 37 (K = 100) and 40 (K = 300) inliers against thresholds of 63 and
  67; no control answer has a pose within 285 m of the truth. At K = 100, 6 queries have a found best pose below the
  threshold (no answer).

**Our method on the same 203 queries** (stored files, not re-run; 2,460 km2): decision without images, causal **85**
(`ni-report-s0-past.csv`), a later view allowed **99** (`ni-report-s0-both.csv`), image check **106**
(`ic-h1000-r3-report-B24.8km-P5o200-t12-s0-g512-s0-ordnfa-gpu05-mean_z-thrall100-n300.csv`), 0 wrong place in each;
true place in our best 300: **107**.

**Per query at K = 100:**

| Against | Both | Baseline only | Ours only | Neither | Union |
|---|---|---|---|---|---|
| Ours, causal (85) | 80 | 66 | 5 | 52 | 151 |
| Ours, a later view allowed (99) | 93 | 53 | 6 | 51 | 152 |
| Ours, image check (106) | 100 | 46 | 6 | 51 | 152 |

**Along the flight** (`results/lr-report-blocks.csv`; block = a run of consecutive processed frames; position and
height above ground are block means from the truth and the rangefinder, evaluation only):

| Block | Frames | Mean east / north (m) | Height above ground (m) | Baseline K = 100 / 300 | Ours causal / later view / image check | True tile in best 100 |
|---|---|---|---|---|---|---|
| 0 (frames 2691-4816, northern) | 86 | 465 / 421 | 80 | 85 / 86 | 45 / 48 / 53 | 85 |
| 1 (frames 6941-9091) | 87 | 532 / 255 | 69 | 52 / 65 | 40 / 51 / 52 | 54 |
| 2 (frames 10916-11641, the south-east loop) | 30 | 453 / 52 | 48 | 9 / 9 | 0 / 0 / 1 | 12 |

Block 2 is the low south-east loop (41-54 m above ground, docs/scale_plan.md 10.24). Which lines of blocks 0 and 1 run
along the river and which over the built-up area was not checked (only block means are given).

- **The baseline beats our method on the held-out part:** 146 found at K = 100 against 85 (ours, causal), 99 (later
  view) and 106 (image check), with 0 wrong places and 0 control answers. Even K = 20 (118 found, 0.4 s of matching)
  finds more than our image check. On tune the gap was small (178 against 163 / 177 / 178). On the held-out part our
  method falls (107 true in our best 300 against 179 on tune); the baseline holds (154 true in 100 against 182).
- The difference lies in the northern block 0: the baseline finds 85 of 86, ours 45-53. In block 1 the baseline and
  our image check are equal (52 and 52). In the low loop (block 2) both fail (9 and 0-1).
- Ours finds only 5-6 queries that the baseline misses; the union with our image check is 152 of 203.

**Caveats of the held-out run:** one flight area and one season; the thresholds and every setting come from the tune
part of the same flight. The baseline needs 26 times the map storage of our method (section 6) and reads the
satellite images at query time. The matching times of the run were measured on a shared but quiet GPU; they are
lower than the estimate of section 6, whose processor was loaded by other agents.

## 7. Retrieval with a search index against the map area

Script `scripts/aerial/lr_index_timing.py`, output `results/lr-index-timing.json`, plot
`fig/scaling/s1_times_baseline.png` (`sc_analyze.py s1base`). Same 20 tune queries as section 6 (every 10th, one
warm-up), 24 rotated descriptors per query, best rotation per tile, best 300 tiles. Processor times: one thread
unless stated, minimum of 3 runs per query, median over the queries, quiet machine (16 threads). PCA fitted on
50,000 map tiles (500 per piece); the reduced descriptors are L2-normalised. KD tree: scipy `cKDTree`, exact
k = 300 per rotation. HNSW: faiss `IndexHNSWFlat`, inner product, M = 32, efConstruction = 200, efSearch = 512
(faiss-cpu through `uv run --with`, not a project dependency). The full descriptor fits in 10 GB of memory only up
to 400 km2 (5.4 GB float32 at 160,000 tiles), so the processor trace of the full descriptor stops there. Fit:
time = c A^p over the map sizes (log-log least squares), c in ms at 1 km2. Recall: share of the exact best
100 / 300 tiles (full descriptor) among the best 100 / 300 of the method.

| Trace | 25 km2 | 2,460 km2 | c (ms) | p | Recall 100 / 300 at 25 / 2,460 km2 | Build, size at 2,460 km2 |
|---|---|---|---|---|---|---|
| Exhaustive, full descriptor, GPU (section 6) | 0.22 ms | 10.2 ms | 0.0117 | 0.85 | 1 / 1 | - , 16.6 GB (float16) |
| Exhaustive, full descriptor, processor, 1 thread (25-400 km2) | 37 ms | 677 ms at 400 km2 | 1.26 | 1.05 | 1 / 1 | - |
| Exhaustive, full descriptor, processor, 16 threads (25-400 km2) | 9.8 ms | 177 ms at 400 km2 | 0.335 | 1.06 | 1 / 1 | - |
| Exhaustive, PCA 256, processor, 1 thread | 1.7 ms | 160 ms | 0.053 | 1.02 | 0.68 / 0.84, 0.36 / 0.43 | - , 1.0 GB |
| Exhaustive, PCA 256, processor, 16 threads | 0.40 ms | 42 ms | 0.0098 | 1.05 | as above | - |
| KD tree, PCA 32 | 1.7 ms | 28 ms | 0.193 | 0.61 | 0.41 / 0.72, 0.03 / 0.06 | 0.5 s, 0.39 GB |
| KD tree, PCA 128 | 4.3 ms | 1,431 ms | 0.0295 | 1.36 | 0.60 / 0.82, 0.20 / 0.28 | 2.1 s, 1.14 GB |
| HNSW, PCA 256 | 3.7 ms | 9.0 ms | 1.76 | 0.20 | 0.68 / 0.84, 0.36 / 0.43 | 67 s (16 threads), 1.28 GB |
| Baseline total, K = 100 (crops + descriptors + GPU retrieval + 100 x 38 ms) | 3.84 s | 3.85 s | 3,829 | 0.00 | - | - |
| Our method, total (S1, docs/sat_scaling.md) | 28 ms | 3.06 s | 1.02 | 1.02 | - | - |

- **The KD tree does not give a logarithmic law.** In 128 dimensions it is slower than a linear scan (p = 1.36;
  1.4 s at 2,460 km2 against 160 ms for the exhaustive scan of the same tiles in 256 dimensions). In 32 dimensions
  p = 0.61, but the PCA loses the neighbours: 3% of the exact best 100 at 2,460 km2.
- **The graph index (HNSW) is near logarithmic** (p = 0.20, 9 ms at 2,460 km2, one thread). It returns the same
  tiles as the exhaustive scan in its own 256-dimension space; all its loss comes from the PCA.
- **The PCA to 256 dimensions loses most of the exact list on the large map:** 36% of the exact best 100 and 43% of
  the best 300 at 2,460 km2 (60% of the variance of the sample is kept). Whether the true tile stays in the list was
  not measured (no truth read). An HNSW on the full descriptor (16.6 GB) does not fit in 10 GB of memory.
- The exhaustive GPU search costs 10 ms at 2,460 km2; the baseline total is fixed by the matching of 100 tiles
  (3.8 s). The retrieval is not the cost of the baseline at these map sizes; on the processor the full exhaustive
  scan grows linearly; extrapolated to 2,460 km2 it would take about 4.5 s with one thread and 1.3 s with 16 threads.
- Sizes: KD tree data, index order and nodes (nodes estimated at 128 bytes each); HNSW the serialised faiss index.
