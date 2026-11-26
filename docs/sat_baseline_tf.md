# Baseline: the geometric matcher of Terlizzi and Fathian on our data (agent "tfbase", 2026-11-26)

Paper: G. J. S. Terlizzi III, K. Fathian, "Large-Scale Geometric Map-Based Localization of UAVs in GNSS-Denied Urban
Environments", arXiv 2609.28225 (23 Sep 2026), accepted at IROS 2026 ("TF" below). Branch
`worktree-agent-a57531dbde00127c5` (from `satellite-recog` at 370d4b3). Tune part only (the 204 single images of
MARS-LVIG AMtown01 selected by `configs/aerial/split.toml`); no file of the held-out ("report") part was run or read.
ORACLE = a number that uses the ground truth (evaluation and diagnosis only; it never enters a step of a method).
Unmanned aerial vehicle = UAV; Global Navigation Satellite System = GNSS.

## 0. Summary

- **Paper (T1).** Building centroids from a segmentation network, stitched over the whole flight; Delaunay "stars"
  (a triangle and its three neighbours) with angles, perimeter and 4 building-shape numbers per triangle; votes in
  100 m bins; the 20 best candidates rescored by a mutual-nearest-neighbour Jaccard score; no rule to refuse an
  answer. 7 flights in Denver, maps of 113-452 km2 (18,711-277,091 buildings), success = within 100 m: 7/7, 7/7, 5/7.
  **Code and data are not public** (the repository holds only the web page); the earlier reading was wrong on the
  code and incomplete on the query unit (a whole flight, not an image).
- **Their matcher on our corners (T2, re-implemented, shape numbers left out, open values chosen on tune).** The
  identity check works (map corners as query: 204/204 found up to 2,460 km2). On the real query corners it finds
  21 / 8 / 6 / 3 of 204 at 25 / 100 / 625 / 2,460 km2 (10 m and 5 deg; within 100 m: 25 / 8 / 6 / 3), answers every
  control query (no refusal rule) and is wrong (beyond 50 m) for 180-201. Cause (ORACLE): only 31% of the query corners
  repeat within 2 m, so 3% of the query triangles (3.5 of 118 per image) and almost no whole star (0.16) exist in the
  map's Delaunay triangulation; the true 100 m bin gets 0-1 votes against chance maxima of 2-5. Time 12 ms (25 km2)
  to 437 ms (2,460 km2) per query, 0.85 MB of GPU memory per km2.
- **Their landmark type on our data (extra).** Microsoft building footprints as the map and the drone building
  patches of strips of up to 41 images (median 56 buildings, as many as their flight maps) as the query: 31 / 30 / 13
  / 2 found (50 / 49 / 15 / 3 within 100 m) at 25 / 100 / 625 / 2,460 km2, every control query answered. Same cause:
  31-46% of the drone buildings have a map building within 5 m, 1-2 query stars per strip have their true central
  triangle in the map, none the whole star.
- **T3 not possible** (their data is not public).
- **Same idea, different groups.** Both vote with poses from matched triangles of point landmarks. Their triangles
  come from one Delaunay triangulation, which breaks when landmarks are missing or extra; our triples (each anchor with
  pairs of its nearest neighbours) need only their own three points, so the true place keeps enough votes at 31%
  repeatability (ours: 178 first after the check, 163 found by the causal decision, 0 wrong, at 2,460 km2).

| Method | Landmarks | Data | Map | Prior | Recall@1 (10 m, 5 deg) | Found / wrong / no answer (decision) | Control answers | Time per query | Storage |
|---|---|---|---|---|---|---|---|---|---|
| TF, published | building centroids, 4 shape numbers | their 7 flights (1 query = 1 flight) | 113 / 254 / 452 km2 | map disc = search area | not reported; within 100 m: 7/7, 7/7, 5/7 | always answers | not tested | 0.4-1.5 s (RTX 5070, with segmentation, cached matches) | not reported |
| TF on our corners (faithful, no shape) | Harris corners, 4,810 per km2 | tune, 204 single images | 25 km2 | none | 21 (within 100 m: 25) | 21 / 180 / 0 (no rule) | 204 of 204 | 12 ms (RTX 5090) | 0.02 GB GPU |
| same | same | same | 625 km2 | none | 6 (6) | 6 / 198 / 0 | 204 | 104 ms | 0.53 GB |
| same | same | same | 2,460 km2 | none | 3 (3) | 3 / 201 / 0 | 204 | 437 ms | 2.08 GB GPU (0.85 MB per km2) |
| TF on buildings (their landmark type, no shape) | Microsoft footprints / drone building patches, strips of up to 41 images | tune, 204 strips (not causal) | 25 km2 | none | 31 (50) | 31 / 154 / 0 | 204 | not timed apart | 0.2 MB GPU |
| same | same | same | 2,460 km2 | none | 2 (3) | 2 / 201 / 0 | 204 | not timed apart | 13 MB GPU |
| Ours (reference, `docs/sat_noimg_report.md`, `docs/sat_scaling.md`) | Harris corners | tune, 204 single images | 25 km2 | none | 178 (first after vote and count) | decision not run at this size | - | 28 ms | 0.16 GB GPU |
| Ours | same | same | 2,460 km2 | none | 178 after the second check (97 before it) | 163 / 0 / 39, 2 near (causal union; 177 with a later view) | 0 of 204 | 3.06 s + 0.8 s check | 15.2 GB GPU resident (6.2 MB per km2), 2.9 MB per km2 disk |

"Found / wrong / no answer" of TF: the answer is the candidate with the largest J; found = within 10 m and 5 deg,
wrong = beyond 50 m; the rest (near) is 3 at 25 km2 and 0 at the other sizes (corners). Ours at 25 km2: the
decision without images was run only at 2,460 km2. Per-query tables: section 7.

## 1. The paper (T1)

Full text read (8 pages, `data/work/demos/aerial/baselines/tf/ext/paper/tf_2609.28225.pdf`, text `tf.txt`).

### 1.1 What the method does

| Item | What the paper says (section) |
|---|---|
| Input | Nadir images of a downward camera, altitude and gimbal attitude from telemetry; no compass for their method (III-B, IV-B). |
| Landmarks | Building centroids. Query side: every keyframe is segmented (SegFormer-B5 trained on the INRIA aerial set, binary building mask); keyframes are joined with LoFTR + RANSAC similarities, a pose graph (GTSAM, loop closures) and a fused mask with an observation count; centroids and shapes of the connected components of the fused mask (III-B, III-C). Map side: centroids of the Microsoft US Building Footprints (III-A). |
| Query unit | The stitched internal map of the flight so far. The benchmark answer is the one at the end of the flight: one query per flight, 7 flights, 30-133 detected buildings per flight (Table II). Section IV-D also reports prefixes of 1 to N keyframes. |
| Structure | Delaunay triangulation of the centroids; a star = a central triangle and its three neighbour triangles; boundary triangles (fewer than three neighbours) have no star (III-D, III-E). |
| Descriptor | Per triangle 8 numbers: the sorted interior angles (3), the perimeter (1, metres from the altitude), and the mean over the three vertex buildings of compactness 4 pi A / L^2, elongation w_min / w_max, rectangularity A / (w_min w_max) and convexity A / A_hull (4). Central triangle, then the three neighbours ordered by the distance of their centroid from the central centroid: 32 numbers (Table I). Ablation "w/o shape": the 8-number star of Li et al. (area and squared perimeter of the 4 triangles). |
| Index | "An indexed database that enables fast candidate retrieval"; the index structure is not described. Online the matches of each star are cached and only stars whose geometry changed are matched again (III-F). |
| Matching | Hard filter on the central triangle: reject if d_alpha = L1 of the sorted angles >= 15 deg, or perimeter ratio difference > 0.3, or mean shape difference > 0.3 (eq. 1). Score per triangle (2 s_alpha + s_P + s_S) / 4, star score = mean over the 4 triangles (eq. 2). "Only the top-ranked matches are retained" (the number is not given). |
| Pose and vote | A 2D similarity per match from the central triangles (vertex order from the sorted angles; scale from the edge-length ratios, rotation from one matched edge pair, translation from the centroids). The query-map centre is mapped by it; the vote goes to bins of b = 100 m (UTM), weight = star score (eq. 3). |
| Selection | Per bin ("cluster") a minimum number of votes inside an angular tolerance (neither value given); candidate pose = vote-weighted mean of the members (III-G). |
| Verification | The K = 20 candidates with the most weighted votes are scored by the MNN-Jaccard score J = \|M\| / (\|Q\| + \|R\| - \|M\|): M = mutual nearest neighbours closer than tau (not given) between the placed query buildings Q and the map buildings R inside the camera's observable region (eq. 4). |
| Decision | The candidate with the largest J. There is no rule that refuses an answer. |
| Refinement | The buildings of the last N = 20 raw frames, placed with the answer, 1-nearest map building within d_max = 50 m, one rigid fit (SVD), scale fixed from the altitude (III-H). |
| Prior | The reference map holds the footprints within the search radius R in {1, 3, 6, 9, 12} km (about 3, 28, 113, 254, 452 km2); the map disc is the search area (Fig. 1 shows it around the flight; the centre is not stated). No separate prior inside the map. |
| Data | 7 flights of a DJI Mini 4K near noon in four municipalities of the Denver area (USA), 97-116 m above ground, 0.39-3.18 km, 20-256 keyframes; flight 7 after snowfall. Truth from the consumer GPS log. Maps of 18,711-277,091 buildings (Table III), i.e. 165-800 buildings per km2. |
| Metrics | Recall@K (K = 1, 5, 10) over the 7 flights; correct = within 100 m of the truth (position only; chosen to match the 100 m bin). Coarse-stage and final errors per flight (Table III). Prefix study: first and stable rank-1 keyframe (38.6 / 48.6 at 6 km, 42.7 / 51.6 at 9 km, 64.2 / 75.4 at 12 km). |
| Results | Recall@1: 7/7 at 1, 3, 6 and 9 km, 5/7 at 12 km (19 of 21 over 6-12 km). Final errors 4.3-40.7 m, coarse-stage errors 22.8-156 m. W/o shape: 5, 5, 4, 3, 3 of 7. NetVLAD and BRM (building ratio map): 0/7 at 9 and 12 km. |
| Time, hardware | 0.4-1.2 s (6 km), 0.6-1.3 s (9 km), 0.7-1.5 s (12 km) per query on an NVIDIA RTX 5070 (consumer GPU), including segmentation, the incremental matching with cached matches and the refinement; the offline preparation of the map descriptors is not included. Map storage is not reported. |

### 1.2 Code and data

- **Code: not public.** The repository `ariarobotics/aerial_urban_localization` (in the GitHub organisation of the
  authors' ARIA lab, linked from the project page; last change 26 Sep 2026; read 2026-11-26) holds only the project
  web page, a video and three figures. Its README says:
  "we are not publicly releasing the research code"; "The research implementation, evaluation datasets, and
  manuscript PDF are not included in this repository"; access by e-mail to the first author, "case-by-case"; "All
  rights reserved". The project page has no data link. The paper has no code or data statement.
- **Data: not public.** The 7 flights (images, telemetry, GPS) are not released. Only the map source, the Microsoft
  US Building Footprints, is public; it does not cover our area.
- So everything below is a re-implementation from the paper, and T3 (our method on their data) cannot be done
  (section 4). The authors were not contacted (brief).

### 1.3 Where the earlier reading was wrong or incomplete

- "code public": wrong (section 1.2).
- "maps of 113-452 km2 searched inside a prior radius of 6-12 km": the map is the disc of radius R; there is no prior
  inside the map. R is also 1 and 3 km in Table IV.
- "0.4-1.5 s on a GPU": right, but per online query with matches cached from earlier keyframes, segmentation
  included, map preparation excluded, on a consumer RTX 5070.
- "19 of 21 runs within 100 m": right (R = 6, 9, 12 km); a run is a whole flight, not an image: 7 queries per map
  size. The query is the stitched map of the whole flight (30-133 buildings), not a single image.
- Not in the earlier reading: the descriptor has 4 shape numbers per triangle (and they matter: the ablation without
  them has 3/7 at 9 and 12 km); the K = 20 candidates are verified by the MNN-Jaccard score; the answer is refined
  with the last 20 frames; there is no rule that refuses an answer.

## 2. Their matcher on our corners (T2)

### 2.1 Implementation ("faithful" variant)

Re-implementation from the paper (`src/ellipse_recog/aerial/baseline_tf.py`; map side `scripts/aerial/tf_map.py`,
runs `scripts/aerial/tf_run.py`, evaluation `scripts/aerial/tf_eval.py`). Landmarks: our Harris corners, the same
files as the engine runs: map `landmarks_big_d_harris05_d5k_z19_h24800.npy` (11,838,151 corners, 4,810 per km2),
query `d_harris05_d5k_ow4_z19` at the rangefinder scale (71 corners per image on average; image footprint median
0.0147 km2). Every step as in section 1.1, with these differences, all forced by the corners or by a value the paper
does not give:

| Step | Paper | Here | Why |
|---|---|---|---|
| Descriptor | 32 numbers (angles, perimeter, 4 shape numbers per triangle) | 16 numbers (angles, perimeter per triangle) | a corner has no footprint; the shape term of eq. 1 and eq. 2 is left out, score = (2 s_alpha + s_P) / 3 per triangle |
| Query | stitched map of a whole flight | one image | our task (single images, no prior); section 3 has strips of buildings |
| Matches kept per query star | "top-ranked" (number not given) | k_top = 30 | tune grid (below) |
| Rotational consistency | minimum votes inside an angular tolerance (not given) | heading sectors of 10 deg, window of two sectors (20 deg), at least m_min = 1 hypothesis | tune grid |
| MNN-Jaccard distance tau | not given | 5 m | tune grid (2, 5 and 10 m differ by at most 1 found query) |
| Observable region R_c | camera footprint under c | the levelled image rectangle placed with c (`seqcheck.footprint_local`) | same idea |
| Refinement | last 20 raw frames | 1 frame (the query image), 1-NN within 50 m, one rigid SVD fit, scale 1 | single images |
| Index | not described | brute force on the GPU: every query star against every map star of the map, in chunks | correctness first; the time is ours, not theirs |
| Map triangulation | one Delaunay triangulation | tiles of 5 km with 300 m margin, a triangle kept by its circumcentre; equal to one triangulation for every triangle with a circumradius below 300 m (unit test); 3,092 of 23,672,769 triangles had a larger radius and were dropped | memory |

Kept as in the paper: the hard filter (15 deg, 0.3), the 2:1 weights of angle and perimeter, the neighbour order by
centroid distance, the pose from the sorted-angle vertex order (scale from the perimeters, rotation from the longest
edge, translation from the centroids), the vote position = the pose applied to the query centre (here the nadir point,
so the vote is the drone position), bins of 100 m with the star score as weight, K = 20, the MNN-Jaccard score, the
answer = largest J, no refusal. Map: 23,669,238 stars (triangles with three neighbours); a nested map keeps the stars
whose six vertices lie in its pieces (241,192 at 25 km2). Not-in-map control: the same query against the map without
the corners within 300 m of its true position (stars with one of their six vertices there are left out, and the
rescoring and the refinement do not see those corners).

Values chosen on the tune part (the paper does not give them): grid k_top in {3, 10, 30, 100}, m_min in {1, 2},
tau = 5 m on all seven map sizes (`grid2`), and k_top in {1, 3, 10, 30, 100, all}, m_min in {1, 2, 3}, tau in
{2, 5, 10} m on 25 and 100 km2 (`grid1`). Rule set after `grid1` and before any larger map was evaluated: the grid point with the most
found queries (10 m and 5 deg) summed over the seven map sizes, ties by the count within 100 m. Chosen: k_top = 30,
m_min = 1, tau = 5 m (55 found in all; k_top = 100: 53; 10: 49; 3: 37; all matches kept: 0-1 per size on 25 and
100 km2). The choice is in-sample, so it favours their method. The best grid point of each size separately
(an upper bound): 21 / 15 / 9 / 7 / 6 / 4 / 3 found at 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2.

### 2.2 Checks

- Unit tests (`tests/test_baseline_tf.py`): the tiled triangulation equals one Delaunay triangulation (30,000 random
  points); the neighbour table is symmetric; the star descriptor does not change under a rotation and shift and the
  pose of a matched star recovers the rotation, shift and scale; top-k per query star; the MNN-Jaccard score.
- **Identity check of the whole pipeline (ORACLE query):** the query corners replaced by the map corners inside the
  true image footprint, in the query frame, no noise (`--synth 1.0 0.0`). Found (10 m and 5 deg, refined answer):
  **204 of 204 at 25, 100, 625 and 2,460 km2** for every grid point; the true bin has the most votes in all 204
  queries (median votes 93-99 against a median of 0.7-1.1 per occupied bin). 106.6 of the 118.2 query stars have their
  central triangle in the map triangulation and 85.0 the whole star (6 vertices). The implementation finds the place
  when the landmarks repeat; what fails below is the input, not the code.

### 2.3 Results on the real query corners (tune part, 204 single images, k_top 30, m_min 1, tau 5 m)

Per-query files `results/tf-grid2-s<P>-k30-m1-t5.csv` (P = pieces: 1, 4, 9, 16, 25, 49, 100). "Found" = refined
answer within 10 m and 5 deg; "coarse" = the candidate before the refinement; "100 m" = their criterion (position
only); "wrong" = answer more than 50 m away; "true in 20 / 300" = a candidate of the ordered list (the 20 rescored by
J, then the others by vote weight) within 10 m and 5 deg (in brackets: within 100 m). The method answers every query;
there is no "no answer".

| Map | Found (recall@1) | Coarse found | Within 100 m | Wrong place | True in 20 | True in 300 | Control: answers (all wrong) | Time per query (2.5) |
|---|---|---|---|---|---|---|---|---|
| 25 km2 | 21 | 20 | 25 | 180 | 20 (28) | 32 (99) | 204 | 12 ms |
| 100 km2 | 8 | 8 | 8 | 196 | 8 (8) | 18 (35) | 204 | 22 ms |
| 225 km2 | 7 | 7 | 7 | 197 | 7 (7) | 17 (26) | 204 | 42 ms |
| 400 km2 | 6 | 6 | 6 | 198 | 6 (6) | 14 (21) | 204 | 70 ms |
| 625 km2 | 6 | 6 | 6 | 198 | 6 (6) | 9 (14) | 204 | 104 ms |
| 1,225 km2 | 4 | 4 | 4 | 200 | 4 (4) | 5 (10) | 204 | 194 ms |
| 2,460 km2 | 3 | 3 | 3 | 201 | 3 (3) | 4 (4) | 204 | 437 ms |

Our method on the same queries and nested maps (`docs/sat_scaling.md` 4.2, the merged list before the second check;
`docs/sat_noimg_report.md` 2): true place in the best 300: 187 / 187 / 187 / 187 / 187 / 186 / 179; true place
first: 178 / 161 / 142 / 140 / 122 / 107 / 97 (after the second geometric check of the best 300 at 2,460 km2: 178);
decision without images at 2,460 km2: 163 found (earlier views only; 177 with a later view allowed; 139 by one
view), 0 wrong place, 0 control answers.

**Adapted decision (not in the paper):** answer only if J is above the largest J of the control answers of the other
half of the queries (even / odd index). Accepted found / wrong / control: 21 / 1 / 1 (25 km2), 8 / 1 / 1, 7 / 1 / 1,
6 / 2 / 2, 6 / 5 / 5, 4 / 1 / 1, 3 / 2 / 2 (2,460 km2). The wrong in-map answers and the control answers are the
same far-away candidates with the same J, so a threshold on J cannot refuse them without losing the found ones.

### 2.4 Why it fails on corners (ORACLE)

The chain from corners to votes (means per query unless stated; a vote is weighted by the star score;
`results/tf-grid2-oracle.csv`, `tf-grid1-oracle.csv`, `tf-synth100-oracle.csv`):

| Stage | Real query corners | Identity check (map corners as query) |
|---|---|---|
| corners per image | 71.1 | 70.4 |
| of them with a map corner within 2 m of the true place | 22.2 (31%) | 70.4 |
| query stars | 118.5 | 118.2 |
| query stars whose central triangle is a triangle of the map | 3.5 (3.0%); none in 54 of 204 queries | 106.6 |
| query stars whose whole star (6 vertices) is a map star | 0.16; none in 189 of 204 queries | 85.0 |
| true matches that pass the hard filter (all matches kept, 25 km2) | 1.84 | at least 103.7 |
| matches that pass the hard filter, all stars (25 / 2,460 km2) | 0.77 M / 73.7 M (2.7% of all pairs) | 0.73 M / 70.7 M |
| true matches among the 30 best of their query star (25 / 2,460 km2) | 0.36 / 0.06 | 103.7 / 99.2 |
| votes of the true 100 m bin, median (25 / 2,460 km2) | 1.1 / 0 | 98.6 / 93.0 |
| most votes of any bin, median (25 / 2,460 km2) | 4.9 / 2.1 | the true bin |
| true bin has the most votes (25 / 2,460 km2) | 4 / 0 of 204 | 204 / 204 |

- A Delaunay triangle exists only if no other landmark lies inside its circumcircle, in the query and in the map.
  With 31% of the query corners repeated within 2 m (and 69% extra corners on each side), only 3% of the query
  triangles exist in the map, and a whole star (6 vertices, no intruder in 4 circumcircles) almost never: 0.16 per
  image. The loss happens before the descriptor is compared.
- The descriptor is not selective enough for 5,000 landmarks per km2: the hard filter keeps 2.7% of all map stars
  for each query star (0.77 million pairs per image at 25 km2, 74 million at 2,460 km2). The rank of a true match
  among the matches of its query star grows with the map, so a fixed k_top keeps fewer true matches as the map grows
  (0.36 to 0.06 per image), and keeping all matches drowns the true bin (25 km2, medians: vote weight 91 per
  occupied bin, 108 in the true bin, 237 in the best bin; the true bin is first for 0 queries).
- The true bin gets at most a few votes against chance maxima of 2-5: the vote cannot single it out, and the K = 20
  rescored candidates contain the truth for 20 images at 25 km2 and 3 at 2,460 km2.
- The check itself works: when the truth is among the 20, the MNN-Jaccard score picks it (found answers: J 0.31-0.49,
  median 0.38; wrong answers and control answers: median 0.22, control maximum 0.31 at 25 km2). A better check of a
  longer list cannot help much: even a perfect re-ranking and refinement of the best 300 candidates would find at most
  the 99 / 35 / 26 / 21 / 14 / 10 / 4 queries that have a candidate within 100 m (25 to 2,460 km2).

**Repeatability sweep (ORACLE query):** the map corners inside the true footprint, each kept with probability p (the
others replaced by random points of the footprint, so the count stays), Gaussian noise 0.5 m; same values
(k_top 30, m_min 1, tau 5 m); `results/tf-synth<p>s05-s<P>-k30-m1-t5.csv`. Found (10 m and 5 deg) at 25 / 100 /
625 / 2,460 km2, and the ORACLE chain per image:

| Kept share p | Corners within 2 m | Query stars with true central triangle / whole star | Found at 25 / 100 / 625 / 2,460 km2 | True bin first (25 km2) |
|---|---|---|---|---|
| 1.0, no noise (identity) | 70.4 | 106.6 / 85.0 | 204 / 204 / 204 / 204 | 204 |
| 0.7 | 50.0 | 23.3 / 2.89 | 69 / 54 / 30 / 15 | 18 |
| 0.5 | 36.9 | 7.9 / 0.24 | 5 / 5 / 1 / 0 | 2 |
| 0.3 | 24.0 | 1.8 / 0.01 | 2 / 0 / 1 / 0 | 1 |
| real query corners (31% within 2 m) | 22.2 | 3.5 / 0.16 | 21 / 8 / 6 / 3 | 4 |

The method needs most landmarks to repeat: at 70% repeated corners it finds a third of the images at 25 km2, 15% at
625 km2 and 7% at 2,460 km2; at 50% it is near zero. (The 2,460 km2 points of p = 0.7, 0.5, 0.3 were run again with a
GPU allocator cap of 6 GB after the first run stopped at the 4 GB cap; `logs/synth*_p100.log`.) By the true central triangles (3.5 per image) the real corners sit between
p = 0.3 and p = 0.5; their found count at 25 km2 (21) is above both (not examined; their position noise may be below
0.5 m, and their extra corners are not uniform). Our method works at this repeatability because a triple needs only
its own three corners.

### 2.5 Time and memory

Timing run (`--tag time`): every 4th tune query (51), three timed runs each, the fastest kept, medians over the 51;
the map resident on the GPU (upload not counted); GPU under the exclusive lock (RTX 5090), processor load average
14-28 from other agents. The answers and J equal those of `grid2` for all 51 queries at every size. Per-query file
`results/tf-time-times.csv`, medians `results/tf-time-times-summary.csv`.

| Map | Map stars | Total per query | Matching (GPU) | Query stars (host) | Vote and selection (GPU) | Rescoring and refinement (host) | GPU: map / peak |
|---|---|---|---|---|---|---|---|
| 25 km2 | 241,192 | 11.6 ms | 4.4 ms | 0.7 ms | 1.3 ms | 4.9 ms | 0.02 / 0.88 GB |
| 100 km2 | 970,039 | 21.9 ms | 15.7 ms | 0.7 ms | 1.2 ms | 4.3 ms | 0.09 / 1.18 GB |
| 225 km2 | 2,175,902 | 41.7 ms | 35.1 ms | 0.7 ms | 1.2 ms | 4.3 ms | 0.19 / 1.28 GB |
| 400 km2 | 3,880,291 | 69.9 ms | 62.7 ms | 0.7 ms | 1.2 ms | 4.3 ms | 0.34 / 1.44 GB |
| 625 km2 | 6,034,891 | 104 ms | 97.1 ms | 0.6 ms | 1.2 ms | 4.1 ms | 0.53 / 1.63 GB |
| 1,225 km2 | 11,803,687 | 194 ms | 188 ms | 0.8 ms | 1.4 ms | 4.7 ms | 1.04 / 2.13 GB |
| 2,460 km2 | 23,669,238 | 437 ms | 422 ms | 0.8 ms | 1.4 ms | 5.5 ms | 2.08 / 3.18 GB |

The matching (every query star against every map star, about 2.8 billion comparisons at 2,460 km2) is the cost and
grows linearly with the map from 225 km2 on (0.17 ms per km2). An index on the angles and the perimeter would cut it,
but the hard filter keeps 2.7% of all map stars per query star, so the passing pairs (74 million per image at 2,460
km2) set a floor. Storage: 88 bytes per map star on the GPU (16 descriptor numbers and the 3 central vertices,
float32), 0.85 MB per km2; on disk 2.46 GB for the star table (1.0 MB per km2, with vertex ids and centroids), plus
the corners and a KD-tree on the host for the rescoring and the refinement (host peak of the run process 5.5-7.4 GB;
this script loads the whole star table once). Ours: 3.06 s per query at 2,460 km2
(1.25 ms per km2) plus 0.8 s for the second check (one thread), 6.2 MB per km2 on the GPU with all pieces resident,
2.9 MB per km2 on disk. Their method on corners is 7 times faster per query and needs 7 times less GPU memory, and it
finds 3 of 204 at 2,460 km2 where ours finds 163-178.

## 3. Their landmark type on our data (extra; not asked in the brief)

The closest test of their method that our data allows: map = centroids of the Microsoft Global ML Building
Footprints inside the same 2,460 km2 box (73,136 buildings, 30 per km2; 1,163 in the 25 km2 piece of the flight;
their maps: 165-800 per km2), query = the building patches of the drone images (SegFormer-B5 trained on LoveDA,
connected components of 20-600 m2, agent "objects", `cache/det/drone/ob_bb_lv5`; 8.4 per image) of the processed frames
within +-k of the query frame, joined with the image motion chain (`queries.strip_points`, repeated patches within 6 m
merged) into a local map: their "internal map" without the mask fusion and the pose graph. Same matcher (16 numbers:
the query patches have no stored outline, so no shape numbers; their ablation "w/o shape" is the closest), control
radius 300 m + the radius of the strip. Values chosen with the same rule on the tune grid k_top in {3, 10, 30, 100,
all}, m_min in {1, 2}, tau in {5, 10, 20} m. Per-query files `results/tf-bld<k>-s<P>-k<k_top>-m<m>-t<tau>.csv`.

Strips with k = 10 (median 21 frames, 37 buildings per query; their flights: 30-133 buildings), chosen values
k_top = 100, m_min = 1, tau = 20 m (`results/tf-bld10-s<P>-k100-m1-t20.csv`):

| Map | Map buildings / stars | Found (recall@1) | Coarse found | Within 100 m | Wrong place | True in 20 (100 m) | True in 300 (100 m) | Control answers |
|---|---|---|---|---|---|---|---|---|
| 25 km2 | 1,163 / 2,221 | 27 | 19 | 48 | 160 | 20 (125) | 27 (204) | 204 |
| 100 km2 | 1,511 / 2,940 | 26 | 17 | 47 | 161 | 19 (125) | 26 (204) | 204 |
| 225 km2 | 5,850 / 11,388 | 15 | 15 | 24 | 180 | 17 (47) | 27 (189) | 204 |
| 400 km2 | 6,222 / 12,132 | 15 | 15 | 26 | 179 | 17 (49) | 26 (185) | 204 |
| 625 km2 | 20,459 / 40,540 | 7 | 5 | 13 | 191 | 6 (16) | 9 (76) | 204 |
| 1,225 km2 | 32,271 / 63,837 | 1 | 0 | 4 | 200 | 4 (10) | 10 (57) | 204 |
| 2,460 km2 | 73,136 / 146,218 | 1 | 0 | 1 | 203 | 0 (3) | 7 (27) | 204 |

The building map is small near the flight (2,221 stars in the 25 km2 piece), so at 25-100 km2 the best 20 bins of
100 m hold the true area for 125 queries by their sheer share of the built-up area; the MNN-Jaccard choice then picks
it for 47-48.

All three strip lengths, each with its own values chosen by the rule (per-query files
`results/tf-bld3-s<P>-k3-m1-t20.csv`, `tf-bld10-s<P>-k100-m1-t20.csv`, `tf-bld20-s<P>-k0-m1-t10.csv`; k_top 0 = all
matches kept); found (within 100 m) at 25 / 100 / 225 / 400 / 625 / 1,225 / 2,460 km2; every control query is answered:

| Strip | Frames / buildings per query (median) | Values (k_top, m_min, tau) | Found | Within 100 m | Repeated within 5 m | True central triangles / whole stars per query |
|---|---|---|---|---|---|---|
| +-3 | 7 / 18 | 3, 1, 20 m | 15 / 17 / 10 / 10 / 5 / 5 / 3 | 18 / 18 / 10 / 10 / 5 / 5 / 3 | 8.5 of 18.7 | 1.1 of 20.8 / 0 |
| +-10 | 21 / 37.5 | 100, 1, 20 m | 27 / 26 / 15 / 15 / 7 / 1 / 1 | 48 / 47 / 24 / 26 / 13 / 4 / 1 | 14.2 of 37.1 | 1.8 of 55.0 / 0 |
| +-20 | 33 / 56.5 | all, 1, 10 m | 31 / 30 / 16 / 16 / 13 / 12 / 2 | 50 / 49 / 26 / 26 / 15 / 13 / 3 | 17.9 of 58.4 | 1.8 of 96.5 / 0 |

With +-20 frames the query holds as many buildings as their flight maps (30-133), and the building map of 625 km2
(20,459 buildings) is as large as their 6 km maps of flights 1 and 3 (18,711 and 17,987): there they localise 7 of 7
flights within 100 m, here 15 of 204 strips are within 100 m. The cause is again the repeatability (31-46% of the
drone buildings have a map building within 5 m; 1-2 true central triangles per query, no whole star), made worse here
by single-frame patches without their mask fusion and pose graph, no shape numbers, another segmentation network and
the Global ML footprints of a rural area.

The same failure as with corners: of 37 buildings per strip (k = 10) 14 have a map building within 5 m of their true
place; 1.8 of 55 query stars have their central triangle in the map and none the whole star (82 of 204 queries have no
true central triangle). With the sparse map the true bin is among the 20 bins with the most votes for 59 / 54
queries at 25 / 100 km2 (first for 1), for 14-18 at 225-400 km2 and for 0-1 from 625 km2 on.

## 4. Our method on their data (T3): not possible

Their flights (images, telemetry, GPS) and their code are not public (section 1.2); only the Microsoft US Building
Footprints are, and without the queries they give no test. T3 was stopped; the authors were not contacted. Section 3
is the nearest substitute (their landmark type, our flights).

## 5. Same idea, different choices

Same: geometry first, point landmarks in a metric frame (scale from the height), no compass; descriptors of small
groups of landmarks that do not change under a similarity; each match gives a full pose; votes in a pose grid; a
check of the best candidates by counting landmark agreements (their MNN-Jaccard score is a count like our count);
appearance plays no part in the main path.

Different:

| | TF | Ours |
|---|---|---|
| Groups | Delaunay stars: one triangulation, a triangle exists only if its circumcircle is empty in both views | triples of each anchor with pairs of its 8-12 nearest neighbours: each corner is in about 66 query triples; a triple needs only its own three points |
| Lookup | hard filter on angles (15 deg) and perimeter (30%), then top-k by score: 2.7% of all map stars pass per query star | hashed descriptor lookup with 2.5 m tolerance and the three edge directions in the key |
| Vote | position bins of 100 m; heading checked afterwards per bin | cells of 5 m x 10 deg heading, two grids, 512 bins verified per piece |
| Check | 20 candidates, MNN-Jaccard | count with directions on the dense corner set, second geometric check of the best 300 |
| Decision | none (the best J is always the answer) | tail threshold of one view and the agreement of two views; 0 wrong, 0 control answers on tune and report |
| Query | stitched map of a whole flight (benchmark) | one image (strips of 7 as an option) |
| Landmarks | building centroids, 165-800 per km2, with 4 shape numbers | Harris corners, 4,810 per km2, with an edge direction |
| Target accuracy | 100 m | 10 m and 5 deg |
| Largest map | 452 km2, 277,091 buildings | 2,460 km2, 11.8 M corners (43 times more landmarks) |

In landmark count their largest map (277,091 buildings) equals our corners on about 58 km2; on 25 km2 (121,917
corners) their matcher finds 21 of 204 single images, ours puts the true place first for 178.

## 6. Caveats

- Re-implementation from the paper; their code is not public. The index, k_top, the rotational tolerance and tau are
  not in the paper and were chosen on the tune part in-sample (in their favour).
- The shape numbers are left out (corners have no footprint; the drone building patches have no stored outline). In
  their ablation the shape numbers lift recall@1 from 3/7 to 7/7 at 9 km. A corner analogue (the corner direction
  against the triangle edges) was not tried.
- Different query units: their benchmark query is a whole flight (30-133 buildings); ours is one image (71
  corners), and section 3 uses strips of up to 7, 21 or 41 images (k = 3, 10, 20), with later frames (not causal).
- Corners lie on a 0.5 m grid in the map: cocircular sets (for example the 4 corners of a rectangle) have no unique
  Delaunay triangulation; Qhull resolves them in one way, the query (not on that grid) in another.
- The refinement uses 1 frame instead of 20; it changes found by at most 1 against the coarse candidate.
- The time is that of this implementation (no index, nothing cached between images), not theirs.
- At 25 km2 "within 100 m among the best 300" is weak: 300 bins of 100 m cover 12% of the map.
- Their paper has no not-in-map control and no wrong-answer count; the control here is ours.

## 7. Files and commands

Code: `src/ellipse_recog/aerial/baseline_tf.py`, `scripts/aerial/tf_map.py`, `tf_run.py`, `tf_eval.py`,
`tests/test_baseline_tf.py`. No change under `src/ellipse_recog/core/`. Paper and the fetched pages:
`data/work/demos/aerial/baselines/tf/ext/paper/` (PDF `tf_2609.28225.pdf`, text `tf.txt`, arXiv page `abs.html`,
the repository README `repo_README.md`). Map stars:
`data/work/demos/aerial/baselines/tf/map/` (corners: `tri.npy` 284 MB, `stars.npz` 2.46 GB) and `map_buildings/`. Runs:
`data/work/demos/aerial/baselines/tf/runs/<tag>/s<P>[-nim].npz`, logs in `.../tf/logs/`. Tables (per query and
summaries) in `data/work/demos/aerial/results/tf-*.csv` (P = number of pieces: 1, 4, 9, 16, 25, 49, 100 = 25 to
2,460 km2):

| Numbers | Per-query file | Summary |
|---|---|---|
| TF on corners, chosen values (2.3), with control columns | `tf-grid2-s<P>-k30-m1-t5.csv` | `tf-grid2-summary.csv` (all grid points) |
| grid on 25 / 100 km2 | (npz only) | `tf-grid1-summary.csv`, `tf-grid1-oracle.csv` |
| ORACLE chain (2.4) | per-query counts in `runs/grid2/s<P>.npz` (`rep_corners`, `q_true_central`, `q_true_full`, `true_hyp`, `V_true`, `rank_true_bin`) | `tf-grid2-oracle.csv` |
| identity check (2.2) | `tf-synth100-s<P>-k30-m1-t5.csv` | `tf-synth100-summary.csv`, `-oracle.csv` |
| repeatability sweep | `tf-synth<p>s05-s<P>-k30-m1-t5.csv` | `tf-synth<p>s05-summary.csv` |
| timing (2.5) | `tf-time-times.csv` | `tf-time-times-summary.csv` |
| buildings (3) | `tf-bld<k>-s<P>-k<k_top>-m<m>-t<tau>.csv` | `tf-bld<k>-summary.csv`, `-oracle.csv` |
| ours, decision without images | `ni-tune-s0-past.csv`, `ni-tune-s0-both.csv` (+ `-nim`) | `docs/sat_noimg_report.md` |
| ours, lists on the nested maps | `sc-s3-lists.csv`, `sc-s3-ranks.csv` | `docs/sat_scaling.md` |

Columns of the TF per-query files: `frame, qidx, n_corners, n_qstars, n_pass` (pairs through the hard filter),
`n_kept, n_cands, J, M, nR` (score, mutual pairs and map landmarks of the answer), `best` (its rank by vote),
`npair` (refinement pairs), `time_s` (grid run, not the timing run), `tec, rec, foundc, wrongc, within100c` (coarse
candidate), `te, re, found, wrong, within100` (refined answer), `rank_true, rank_100` (first candidate of the list
within 10 m and 5 deg / within 100 m, -1 = none), `J_control, control_answer, thr_half, acc, acc_control` (control and
the adapted J threshold).

    M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python"
    LOCK=/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh
    $M scripts/aerial/tf_map.py                                   # corner map stars (186 s, host peak 6.3 GB)
    $M scripts/aerial/tf_map.py --landmarks buildings            # building map stars
    $LOCK shared $M scripts/aerial/tf_run.py --tag grid1 --sizes 1 4 --k-top 1 3 10 30 100 0 --m-min 1 2 3 \
        --tau 2 5 10 --control
    $LOCK shared $M scripts/aerial/tf_run.py --tag grid2 --sizes 1 4 9 16 25 49 100 --k-top 3 10 30 100 \
        --m-min 1 2 --tau 5 --control
    $LOCK shared $M scripts/aerial/tf_run.py --tag synth100 --synth 1.0 0.0 --sizes 1 4 25 100 \
        --k-top 3 10 30 100 --m-min 1 2 --tau 5                  # identity check (ORACLE query)
    $LOCK shared $M scripts/aerial/tf_run.py --tag synth05s05 --synth 0.5 0.5 --sizes 1 4 25 100 \
        --k-top 3 10 30 100 --m-min 1 2 --tau 5 [--gpu-gb 6]     # sweep, also 0.7 and 0.3
    $LOCK shared $M scripts/aerial/tf_run.py --tag bld10 --landmarks buildings --strip 10 --oracle-r 5 \
        --sizes 1 4 9 16 25 49 100 --k-top 3 10 30 100 0 --m-min 1 2 --tau 5 10 20 --control --gpu-gb 2
    $LOCK exclusive $M scripts/aerial/tf_run.py --tag time --sizes 1 4 9 16 25 49 100 --k-top 30 --m-min 1 \
        --tau 5 --every 4 --reps 3
    env -u PYTHONPATH uv run python scripts/aerial/tf_eval.py --tag grid2 --csv 30 1 5
    env -u PYTHONPATH uv run python scripts/aerial/tf_eval.py --tag time --timing
    env -u PYTHONPATH uv run pytest -q tests/test_baseline_tf.py

## 8. Not done, not verified

- T3 (their data is not public).
- Their full descriptor with shape numbers (no outlines for corners or for the stored drone building patches); the
  8-number star of Li et al. (their ablation) was not implemented.
- A corner analogue of the shape numbers (edge directions) and any other change of their method to make it work on
  corners: the loss is in the triangulation (3% of the query triangles exist in the map), before any step that such a
  change would touch; replacing the Delaunay stars by all-neighbour triples is our method.
- Strips of 7 images with corners; their whole-flight protocol (one query per flight block).
- Their mask fusion and pose graph for the building strips; the map buildings are the Microsoft Global ML footprints,
  not the US set they used.
- The timing ran with a processor load from other agents (load average 14-28); the host stages (Delaunay, rescoring,
  refinement) are single-threaded Python. Their published times include a building segmentation network and use
  cached matches from earlier keyframes; ours do not; the two are not comparable beyond the order of magnitude.
- Their numbers (section 1.1) are copied from the paper, not reproduced (no code, no data).
