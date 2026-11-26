# Learned retrieval and a learned matcher on the satellite map: the baseline (agent "lrbase", 2026-11-26)

Brief: the user asked on 2026-11-26 for "the most relevant baselines to our problem". This is the baseline that a
robotics reviewer expects for drone-image place recognition on a satellite map: learned image retrieval over satellite
tiles, then a learned matcher for the pose. Branch `worktree-agent-a871f97b1e42c1c42` (from `satellite-recog` at
370d4b3). Tune part only (the 204 single images of MARS-LVIG AMtown01 of `run.part_frames`); no file of the held-out
("report") part was run or read. No file under `src/` was changed. ORACLE = a number that uses the ground truth
(evaluation and diagnosis only). VPR = visual place recognition. GeM = generalised mean pooling. RANSAC = random
sample consensus.

SUMMARY_PLACEHOLDER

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
of the true nadir point (the matcher crop of such a tile reaches at most 130 m from its centre, so it never overlaps
the true footprint); every answer there is false. **Decision:** accept the answer if its inlier count exceeds a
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
second for piece 44 with less load) and 2.37 h of raster time summed over the workers. A single model on an idle GPU
would take about 31 minutes (524 tiles per second for both models).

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

K100_PLACEHOLDER


## 6. Caveats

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
  from its nadir point 133 m, crop margin 32 m); no control answer has a pose within 220 m of the truth.
- **Retrieval truth** is a tile centre within 50 m of the true nadir point: weaker than our "true hypothesis" (a pose
  within 10 m and 5 deg). The fair comparison at the pose level is "true in K" (a fitted pose of the best K found)
  and the decision.
- **One flight area** (AMtown01, 204 tune queries, one season of satellite images). The 2,460 km2 map is mostly
  fields, villages and hills around one town; other terrain may rank the methods differently.
- **Choices made on the tune part** (headings, fill, tile size kept at 100 m with a 50 m stride, crop margin 32 m,
  2 m inlier threshold, K): not held out. The held-out part was not run.
- **Times** were measured on the RTX 5090 of this machine shared with other agents (matching under load; the
  descriptor and retrieval times under the exclusive lock).

## 7. Commands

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
    scripts/aerial/lr_full.sh retrieve      # then pairs20, roma20, lg20, pairs100, roma100, eval
    $M scripts/aerial/lr_pairs.py --tag full --var megaloc_black_r24 --sizes 100 --K 20 --no-control --every 41 \
        --name time --out data/work/demos/aerial/baselines/lr/time/pairs_time.npz
    $G exclusive scripts/aerial/lr_time_all.sh
    $M scripts/aerial/lr_table.py --tag full

<store> = data/work/demos/aerial/baselines/lr/match/<tag>_megaloc_black_r24.

FILES_PLACEHOLDER
