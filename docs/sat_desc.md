# A compact learned descriptor per landmark after the geometric lookup (agent "desc", 2026-11-26)

Branch `worktree-agent-aa48bfc6e544ad9cc` (from `satellite-recog` at a2affe8). Tune part only (the 204 single images
of MARS-LVIG AMtown01); no file of the held-out ("report") part was run or read. No file under `src/` was changed:
every new step is a script (`scripts/aerial/ds_*`). ORACLE = a number that uses the ground truth (evaluation and
diagnosis only). SP = SuperPoint. PCA = principal component analysis. Found = within 10 m and 5 deg; wrong place =
beyond 50 m; near = the other answers. Counts are of the 204 tune queries unless stated.

The user's idea (2026-11-26): invert "feature lookup, then geometry check" into "geometric lookup, then feature
check". The question of this study: can a compact learned descriptor per landmark raise the number of drone images
whose true place reaches the top of the geometric hash vote on the 2,460 km2 map, without a retrieval network and
without a matcher network?

## 0. Summary

**Main result (tune part, 204 single images, 2,460 km2).** A 32-byte code per corner (the SuperPoint dense
descriptor at 0.5 m per pixel, sampled at the Harris corner, reduced by a PCA of map descriptors) is compared only
for the corner pairs that a geometric hypothesis predicts, in the rotation bank that its heading selects. Used twice
it removes both losses of the hash vote at 2,460 km2: (A) as a test of the vote candidates it makes the dense corners
(12,000 per km2) usable as triples, so the true bin is verified for 204 of 204 queries and the merged list holds the
true place for 203 (reference 187); (B) as the count of confirmed pairs of each hypothesis it orders the list: the true
place is first for **203 of 204 at 100, 625 and 2,460 km2** (reference after the vote and count 161 / 122 / 97; after
the second geometric check 186 / 185 / 178). Decision without images on this order (tail rule 1e-3, threshold from the
not-in-map control of the same size): one view 170 (reference 139), **causal 184 (164)**, a later view allowed **202
(177)**; **0 wrong place and 0 control answers**, with thresholds from all tune queries and from the other half alike.

| 2,460 km2, tune | True in the list | True first | One view | Causal | Later view | Map on disk | Voting candidates per query |
|---|---|---|---|---|---|---|---|
| reference: vote + count | 187 | 97 | | | | 7.7 GB | 145.5 M |
| reference + second geometric check | 187 | 178 | 139 / 0 / 0 / 0 | 164 / 2 / 0 / 0 | 177 / 2 / 0 / 0 | 7.7 GB | 145.5 M |
| reference vote + descriptor count (B) | 187 | 186 | 176 / 1 / 0 / 1 | 181 / 2 / 0 / 1 | 183 / 2 / 0 / 1 | 8.6 GB | 145.5 M |
| **dense corners, vote with the code test (A), descriptor count (B)** | **203** | **203** | **170 / 1 / 0 / 0** | **184 / 1 / 0 / 0** | **202 / 1 / 0 / 0** | 13.6 GB | 13.7 M |
| learned baseline MegaLoc + LightGlue (`docs/sat_baseline_lr.md`), K = 100 / 300 tiles | 182 / 199 (pose in K) | 60 (tile at rank 1) | 178 / 196, 1 near, 0 wrong, 0 control | | | 26.3 GB | |

(found / near / wrong place / control answers. Map on disk: pieces with triples, dense corners and codes; the
reference's robot map of `docs/sat_baseline_lr.md` counts 1.0 GB of corners. The near answer is frame 12891, a pose
with a heading error above 5 deg.)

- **D1.** Repeated corners per image grow almost linearly with the density (17 / 54 / 143 / 447 above chance with the
  direction test at 5,000 / 12,000 / 30,000 / 100,000 per km2), but chance grows faster. SuperPoint key points repeat
  worse than Harris (detector stays Harris).
- **D2.** Sampled at the Harris corners, the SuperPoint dense descriptor at 0.5 m is strongly selective across drone
  and satellite without a matcher's context: after the direction test a 32-byte code keeps 92% of the true pairs at
  1/16 and 86% at 1/64 of the chance pairs (7.5 bits at 80% kept). DINOv2 and MegaLoc patch features are weak (2.5-3.5
  bits raw, under 2 bits as 32-byte codes). Without rotation handling the SuperPoint code is useless (0.8 bits); 12
  rotation banks chosen by the hypothesis heading come within 0.7 bits of the exact heading.
- **D3.** In the vote model the test removes the chance competition of the vote (the 512th chance bin falls from 9 to
  0-1 votes; 201-204 of 204 true bins verified for every construction): the model saturates and cannot say what
  matters at 2,460 km2, the order of the verified hypotheses.
- **D4 (B).** The order of the merged list is the main loss of the vote and count (true first 161 / 122 / 97 at 100
  / 625 / 2,460 km2); the second geometric check repairs most of it (186 / 185 / 178); the descriptor count of the
  hypotheses repairs all of it at every size (186 / 186 / 186 = every query whose true place is in the list but one,
  which is in the best 5) and gives a score that separates better for the decision (one view 176 against 139 at
  2,460 km2). The other 17 queries are lost in the vote (their true bin is not verified): the low-repeat images (7
  repeated 5,000-per-km2 corners with direction against 19), which still have 36 repeated dense corners against 4.8
  by chance.
- **D4 (A).** The same codes as a test of the vote candidates (every corner pair of a candidate within 1/8 of the
  chance pairs; after the direction test) keep 1% of the candidates and 94% of the true votes. At 100 km2 the true
  bin is verified for 203 queries instead of 191 and the list holds the true place for 200 instead of 187 (13 of the
  17 lost queries recovered); with the dense corners (12,000 per km2) as triples, which the test makes usable, for
  204 and 203, and the descriptor count then puts the true place first for 203 of 204 (reference vote: 186).
  At 2,460 km2 (all 100 pieces): the dense vote with the test verifies the true bin for 204 and holds the true place in
  the list for 203 (reference 187) with 13.7 M voting candidates per query (reference 145.5 M); with today's corners
  the test gives 203 / 200 with 1.9 M.

## 1. D1: repeated points per image (ORACLE)

`scripts/aerial/ds_points.py` (new point sets), `scripts/aerial/ds_d1.py`; per query `results/ds-d1-queries.csv`,
summary `results/ds-d1-summary.csv`, per flight line `results/ds-d1-lines.csv`; plot `fig/desc/d1_repeated_points.png`.

Point sets on the tune drone images and the flight-area satellite chunks of the image cache (0.25 m per pixel): Harris
corners (0.5 m) with the o4 edge direction (window 4 m) at 5,000 / 12,000 per km2 (the cached detectors
`harris05_d5k_ow4`, `harris05_d12k_ow4`) and at 30,000 / 100,000 per km2 (the same function `detectors.corners` with
NMS radius 1.0 / 0.5 m; `desc/det/*/harris05_d30k_ow4`, `harris05_d100k_ow4`); SP key points (detection only, 0.25 m,
radius NMS 3 / 1.5 m, the strongest 5,000 / 12,000 per km2; comparison only). A point is repeated if a map point lies
within 2 m at the true pose; "with direction": a map point within 2 m whose o4 direction agrees within 10 deg after
the true heading. Chance: the same at 10 random poses per image (random heading, the query centroid on a random map
point at least 200 m from the true nadir point). Medians per image:

| Point set | Points per image | Repeated (2 m) | Chance (2 m) | Excess | Repeated with direction | Chance with direction | Excess with direction | Share repeated (3 m) / chance (3 m) |
|---|---|---|---|---|---|---|---|---|
| Harris 5,000 per km2 | 72 | 21 | 4.9 | 16.1 | 19 (q25-q75 12-25) | 1.1 | 17.5 | 0.49 / 0.14 |
| Harris 12,000 | 174 | 71 | 23.9 | 49.0 | 59 (50-81) | 5.4 | 53.5 | 0.63 / 0.25 |
| Harris 30,000 | 434 | 223 | 115.7 | 103.9 | 168 (141-215) | 26.6 | 143.0 | 0.74 / 0.44 |
| Harris 100,000 | 1,445 | 1,109 | 908.3 | 203.1 | 675 (601-760) | 221.6 | 446.8 | 0.93 / 0.80 |
| SP key points 5,000 | 72 | 12 | 4.9 | 7.1 | 10 | 1.0 | 9.0 | 0.30 / 0.15 |
| SP key points 12,000 | 174 | 54 | 26.4 | 27.9 | 44 | 5.6 | 38.1 | 0.53 / 0.30 |

- **The number of repeated points grows almost linearly with the density** (with direction: 17.5 -> 53.5 -> 143 ->
  447 above chance per image from 5,000 to 100,000 per km2), while the share repeated grows slowly (0.49 -> 0.93 at
  3 m) and the chance share faster (0.14 -> 0.80). The evidence per image is not capped by the corners; it is capped
  by the chance coincidences, which a denser set brings in faster than true ones (chance with direction: 1.1 -> 222).
- The direction test removes 76-78% of the chance points at every density and keeps 90 / 83 / 75 / 61% of the true
  ones at 5,000 / 12,000 / 30,000 / 100,000 per km2 (the corners of a dense set lie on weaker edges).
- SP key points repeat worse than Harris at the same density (12 against 21 at 5,000 per km2; as the learned
  detectors of `docs/sat_features.md` B.1). The detector stays Harris (H2).
- Per flight line (15 lines of 2-50 images, a new line at a turn of the travel direction above 30 deg): Harris 5,000
  repeats 7.5-24 points with direction per image (line medians), 12,000 repeats 38.5-78.5; the short lines with few
  points are the turns.

## 2. D2: selectivity of descriptors sampled at the corners (ORACLE)

`scripts/aerial/ds_d2.py` (pairs and descriptors), `scripts/aerial/ds_d2_eval.py` (statistics),
`scripts/aerial/ds_d2_runs.sh`; table `results/ds-d2-table.csv` (one row per model, point set, compression, mode,
filter), per-pair similarities `desc/d2/sims_<model>_<pset>.npz`; plot `fig/desc/d2_selectivity.png`.

**Pairs.** True: a drone corner and its nearest map corner within 2 m at the true pose (D1; 4,527 pairs at 5,000 per
km2, 3,963 of them pass the direction test; 15,344 / 13,055 at 12,000). Chance: the same at 12 random poses per image
(random heading psi; a fixed subsample of 30,000 at 12,000 per km2): 12,495 / 2,767 after the direction test at 5,000
per km2. The pairs that pass the direction test are the null that matters: the vote already applies that test.

**Descriptors**, sampled bilinearly at the corner from a dense feature map and L2-normalised; no learned detector:
- SP: the dense 256-d descriptor map of SuperPoint (`lightglue` weights; stride 8 pixels), at 0.25 / 0.5 / 1.0 m per
  pixel;
- DINOv2 ViT-S/14 and ViT-B/14: last-layer patch tokens (384 / 768 numbers, patches of 3.5 / 7 m);
- MegaLoc: the patch tokens of its fine-tuned DINOv2 ViT-B/14 backbone (768), and the local features of its
  aggregator (`cluster_features`, 256).
Query side: the drone image is resampled north-up for a heading hypothesis on a square canvas centred on the nadir
pixel; the feature map of the canvas is sampled at the corners. Map side: north-up satellite windows (chunks of 140 m
with 120 m cores, or raster windows of 512 m with 32 m margins: model names ending in `r`).

**Rotation modes** (H3): `exact` = the canvas of the true heading (or psi for a chance pair); `R4` ... `R24` = the
canvas of the bank nearest to that heading (banks every 360 / R deg); `none` = the drone image as it is (no rotation
handling). In the method the heading of every geometric candidate selects the bank.

**Compression** (no truth): `raw` (float, 2 bytes per number); `pca16` / `pca32` (PCA of both domains, each centred
on its own mean, 8-bit codes); `pcam32` (PCA mean and basis of MAP descriptors only, 8-bit codes, 32 bytes: the codes
of the stores below); `bin64` / `bin128` (signs of the first 64 / 128 PCA numbers, Hamming similarity).

Share of the true pairs kept at a threshold that keeps 1/2, 1/4, 1/16, 1/64 of the chance pairs, and the bits
(-log2 of the chance share kept) at 90 / 80 / 70% of the true pairs kept; after the direction test, 5,000 per km2,
12 banks:

| Descriptor (model, map side, compression) | Bytes per point | True kept at 1/2 / 1/4 / 1/16 / 1/64 of chance | Bits at 90 / 80 / 70% true kept | AUC |
|---|---|---|---|---|
| **SP 0.5 m, raster map, 32-byte code of the map PCA (`sp50r pcam32`)** | **32** | 0.99 / 0.98 / **0.92** / **0.86** | **4.8 / 7.5 / 9.8** | 0.978 |
| SP 0.5 m, raster map, raw | 512 | 0.99 / 0.98 / 0.93 / 0.87 | 5.1 / 8.4 / 10.4 | 0.981 |
| SP 0.5 m, raster map, pca32 (both domains) | 32 | 0.99 / 0.96 / 0.90 / 0.82 | 4.0 / 6.5 / 9.1 | 0.971 |
| SP 0.5 m, raster map, pca16 | 16 | 0.98 / 0.94 / 0.87 / 0.74 | 3.2 / 5.1 / 6.7 | 0.958 |
| SP 0.5 m, raster map, bin128 | 16 | 0.97 / 0.93 / 0.82 / 0.69 | 2.5 / 4.4 / 5.9 | 0.944 |
| SP 0.5 m, raster map, bin64 | 8 | 0.97 / 0.93 / 0.81 / 0.68 | 2.6 / 4.2 / 5.7 | 0.945 |
| SP 0.5 m, chunk map, raw | 512 | 0.99 / 0.98 / 0.93 / 0.87 | 4.9 / 8.0 / 10.4 | 0.981 |
| SP 1.0 m, raster map, raw | 512 | 0.99 / 0.96 / 0.89 / 0.81 | 3.8 / 6.2 / 8.6 | 0.971 |
| SP 0.25 m, chunk map, raw | 512 | 0.99 / 0.95 / 0.89 / 0.80 | 3.7 / 5.9 / 7.7 | 0.966 |
| MegaLoc backbone 0.5 m, raw | 1,536 | 1.00 / 0.95 / 0.68 / 0.39 | 2.5 / 3.2 / 3.9 | 0.937 |
| MegaLoc local features 0.25 m, raw | 512 | 0.99 / 0.95 / 0.74 / 0.46 | 2.6 / 3.4 / 4.2 | 0.941 |
| MegaLoc local features 0.5 m, raw | 512 | 0.98 / 0.92 / 0.66 / 0.40 | 2.2 / 3.1 / 3.7 | 0.923 |
| DINOv2 ViT-B 0.5 m, raw | 1,536 | 0.97 / 0.89 / 0.60 / 0.32 | 1.9 / 2.7 / 3.3 | 0.904 |
| DINOv2 ViT-S 0.5 m, raw | 768 | 0.97 / 0.89 / 0.61 / 0.39 | 1.9 / 2.6 / 3.4 | 0.904 |
| DINOv2 ViT-S 0.25 m, raw | 768 | 0.99 / 0.90 / 0.58 / 0.30 | 2.0 / 2.6 / 3.2 | 0.908 |
| MegaLoc backbone 0.5 m, pcam32 | 32 | 0.90 / 0.77 / 0.50 / 0.32 | 1.0 / 1.8 / 2.5 | 0.839 |
| DINOv2 ViT-S 0.5 m, pcam32 | 32 | 0.88 / 0.77 / 0.51 / 0.31 | 0.9 / 1.7 / 2.5 | 0.832 |

Rotation handling (SP 0.5 m raster, raw, bits at 80%): exact 9.1, R24 8.4, R12 8.4, R8 6.4, R4 5.8, **none 0.8**.
DINOv2 and MegaLoc depend little on the rotation (none 2.4-2.8 against 2.6-3.3 bits).

- **The SP dense descriptor sampled at the Harris corners is strongly selective across drone and satellite without a
  matcher's context**: after the direction test a 32-byte code keeps 92% of the true pairs at 1/16 of the chance pairs
  and 86% at 1/64 (7.5 bits at 80% kept). This is well above the stop rule of the brief (2 bits at 80%).
- The best resolution is 0.5 m per pixel (receptive field about 38 m); 0.25 m (about 19 m) and 1.0 m are worse.
- The ViT patch features (DINOv2, MegaLoc) are weak here: 2.5-3.5 bits at 80% raw, under 2 bits as 32-byte codes.
  They describe the class of the area (roof, road, field) more than the corner.
- **Rotation: geometry must select the bank (H3).** Without rotation handling the SP code is useless (0.8 bits); 12
  banks (30 deg) reach the exact heading within 0.7 bits; 8 banks lose 2 bits.
- A PCA of the map descriptors alone gives better 32-byte codes than a PCA of both domains (7.5 against 6.5 bits):
  no query descriptor is needed to build the codes.
- The descriptor bits add to the direction bits: on all pairs (without the direction test) the SP 0.5 m code gives
  7.7 bits at 80% (`filter = all` rows), as after it.

**Thresholds of the stores** (`scripts/aerial/ds_thr.py`, `desc/thr_sp50_m32.json`, `results/ds-thr.csv`): cosine of
the 8-bit codes, 12 banks, after the direction test. A threshold is a quantile of the CHANCE pairs only (corners at
random poses on the map), so in principle it needs no truth: the truth enters only the share of true pairs kept and
the exclusion of random poses within 200 m of the true place (D2 draws the random poses on the 1.2 km2 flight-area
map; on the 2,460 km2 map a random pose falls that near with a probability of about 5e-5). The strength 1/k is the one
choice, made on tune.

| Chance pairs kept | 1/2 | 1/4 | 1/8 | 1/16 | 1/32 | 1/64 |
|---|---|---|---|---|---|---|
| threshold (5,000 per km2) | -0.008 | 0.112 | 0.199 | 0.273 | 0.330 | 0.395 |
| true pairs kept (5,000) | 0.99 | 0.98 | 0.95 | 0.92 | 0.90 | 0.86 |
| threshold (12,000 per km2) | -0.010 | 0.116 | 0.204 | 0.273 | 0.335 | 0.393 |
| true pairs kept (12,000) | 0.99 | 0.97 | 0.95 | 0.92 | 0.89 | 0.85 |

## 3. D3: prediction with the vote model

`scripts/aerial/ds_d3.py`; `results/ds-d3-model.csv`, per query `results/ds-d3-queries.csv`.

The vote model of `docs/sat_dims.md` (true-bin votes from the ORACLE true pass; chance bins of 4 sample blocks of
1 km2 scaled to a piece of 5.4 x 5.4 km; "verified" = fewer than 512 chosen chance bins of the piece with at least the
votes of the true bin), thinned by the descriptor test (every corner pair of a candidate must pass; per pair the true
share s_t and the chance share s_c of the thresholds above). True bin: votes x s_t^k (k = 3 corners of a triple, 2
of a pair). Chance bins: `indep` = each candidate passes alone with s_c^k (all bins of the blocks, no suppression);
`clump` = a chance bin of v votes is a clump of m coincident corners (C(m, k) >= v), each corner passes with s_c.

| Construction (the model's own map tuples, no stop list) | Test per pair (chance kept) | True tuples kept | Chance candidates kept | Votes of the true bin (median) | 512th chance bin | Verified (of 204) | Candidates per query at 2,460 km2 |
|---|---|---|---|---|---|---|---|
| triples, take 8, cap 1,024, 2.5 m 10 deg (today's key) | none | 1 | 1 | 24 | 9 | 172 | 91 M |
| same | 1/4 | 0.93 | 1/64 | 22.4 | 1 / 0 | 201 / 202 | 1.4 M |
| same | 1/8 | 0.86 | 1/512 | 20.6 | 1 / 0 | 201 / 203 | 0.18 M |
| same | 1/16 | 0.79 | 1/4,096 | 18.8 | 1 / 0 | 203 / 203 | 22,000 |
| triples, 3.0 m 15 deg | none / 1/8 | 1 / 0.86 | 1 / 1/512 | 37 / 31.8 | 16.5 / 1-0 | 170 / 204 | 367 M / 0.72 M |
| triples, 3.5 m 10 deg | none / 1/8 | | | 39.5 / 34.0 | 16 / 1-0 | 165 / 204 | 228 M / 0.45 M |
| triples, take 12 both sides, no cap | none / 1/8 | | | 70.5 / 60.6 | 28 / 1-0 | 174 / 204 | 322 M / 0.63 M |
| triples, take 16 both sides, no cap | none / 1/8 | | | 139 / 119.6 | 55 / 1-0 | 167 / 204 | 760 M / 1.5 M |
| pairs + 2 directions, 2.5 m 10 deg | none / 1/8 | 1 / 0.90 | 1 / 1/64 | 9 / 8.1 | 5 / 1-0 | 163 / 200-204 | 156 M / 2.4 M |
| pairs + 2 directions, 3.0 m 15 deg | none / 1/8 | | | 12 / 10.9 | 7 / 1-0 | 167 / 204 | 380 M / 5.9 M |

(Two values: `indep` / `clump`.)

- In the model the test removes the chance competition of the vote almost completely: from 1/4 per pair on, the 512th
  chance bin of a piece falls to 0-2 votes and 196-204 true bins are verified in every construction. **The model
  saturates: it cannot rank the constructions** once the test is on, and it cannot say how the descriptor test changes
  what matters at 2,460 km2.
- The three most promising forms, chosen from the model and the cost: (1) **today's vote plus the test** (the cheapest:
  the vote candidates fall from 91 M to about 0.2 M per query at 1/8), (2) **today's vote plus the test with a wider
  lookup** (3.0 m, 15 deg; the true votes rise from 24 to 32 after the test at 0.7 M candidates), (3) **more query
  neighbours without the query cap** (take 16, cap 16,384: true votes 120). Pairs gain least (9 true votes) and need
  another engine form.
- What the model cannot know: (a) the order of the verified groups in the merged list (the count stage, the main loss
  at 2,460 km2: the true place is first for 97 and in the best 300 for 179 although the vote verifies its bin for 191);
  (b) look-alike places whose corners agree in descriptor too (the chance pairs of D2 are corners of random poses; a
  repeated block of houses is not random), so the independence of the corner tests is an assumption; (c) the stop list
  of the engine (on the pair key it removed the crowded chance pairs, `docs/sat_dims.md` section 8); (d) the decision.

## 4. D4: the descriptor in the real pipeline

Two places for the test, both on the 2,460 km2 map of the standard variant (`configs/aerial/standard/single.toml`:
triples with 12 query neighbours, query cap 4,096, 2.5 m and the three directions in the key, stop list 20%, pieces
of 5 km with 200 m overlap, 512 bins per piece, dense count set, merged list of 1,000 in tail order), against the
reference run `ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512` on the same nested maps (`sc_global.nested`: 4 pieces
= 100 km2, 25 = 625 km2, 100 = 2,460 km2).

**Stores** (`scripts/aerial/ds_mapdesc.py`; no truth, no query image): SP 0.5 m dense descriptors of the satellite
raster (windows of 512 m plus 32 m, read at map + the calibration shift as every satellite reader of the demo),
sampled at every corner of the 5,000 per km2 vote set (11,838,151) and of the 12,000 per km2 count set (28,594,731),
32-byte codes of the map PCA. Size: 0.38 GB + 0.92 GB for 2,460 km2 (0.15 + 0.37 MB per km2; the corners themselves
are 1.0 GB). Build on the processor (9 threads, other agents' jobs running; the GPU was held by other agents): 69
minutes for 2,460 km2. The raster alone takes about 0.6 s per km2; on a GPU the network would be a small part. Query codes: 12 rotation banks
(30 deg) of the drone image at 0.5 m, sampled at the query corners: 1.3 s per query on 2 processor threads, about
50 ms on the GPU (D2 timing: 4.2 ms per canvas).

**Map size on disk at 2,460 km2** (per km2 in brackets): reference pieces (5,000-per-km2 corners, triples with 200 m
overlap) 7.0 GB (2.85 MB), dense count set 0.69 GB (0.28 MB); codes of the dense corners 0.92 GB (0.37 MB), codes of
the vote corners 0.38 GB (0.15 MB). Variant (B) adds the dense codes (+0.37 MB per km2); (A) `f8` adds the vote
codes (+0.15 MB); `d12f8` replaces the pieces by those of the dense corners (373.6 million triples with overlap
against 220 million; 12 GB, 4.9 MB per km2) and needs only the dense codes (the vote corners are then the count
corners).

### 4.1 (B) The descriptor count orders the hypotheses

`scripts/aerial/ds_rescore.py`, `ds_decide.py`, `ds_rs_runs.sh`, `ds_rs_sweep.sh`. The vote is unchanged; every
hypothesis of the merged list of 1,000 is counted again at its pose: the dense query corners placed by the pose, each
on its nearest dense map corner within 2 m (a map corner keeps its closest query corner), direction within 10 deg
(`c_geo`: the engine's count, recomputed), and of these the pairs whose codes agree (cosine >= the threshold of 1/k of
the chance pairs; the query code of the bank nearest the hypothesis heading): `c_desc`. Score: the binomial tail of
`c_desc` at the chance rate p s_c (p of `pc_order`: the density of dense corners within 40 m, 2 m, direction share
20/90; s_c = 1/k). The list is re-ordered by this score. Decision: `ni_decide.py` unchanged on the re-ordered list
(one view: the first hypothesis above the threshold; two views: the partner's first hypothesis agrees, earlier views
only = causal, or also later views), the threshold by the tail rule 1e-3 on the not-in-map control (the lists of the
control map of the same size, `sc-r1-hyp-b512-P<P>-nim`) and the in-map false hypotheses, from all tune queries
("all", in-sample as the per-size threshold B of `docs/sat_scaling.md` section 8) or from the other half
("halves", out of sample). Check: `c_geo` reproduces the stored order (true first 160 against 161 at 100 km2, 126
against 122 at 625 km2).

Results (tune, 204 single images; found / near / wrong place / control answers; "h" = thresholds from the other half;
reference rows: `docs/sat_scaling.md` section 8, 512 bins, the second geometric check of the best 300 and the
threshold B fitted on the control of each size, in-sample):

| Map | List order | True first | In the best 20 | In the best 300 | One view | Causal (one view or two earlier views) | A later view allowed |
|---|---|---|---|---|---|---|---|
| 100 km2 | reference: tail of the count | 161 | 187 | 187 | | | |
| 100 km2 | reference + second check | 186 (after the check) | | 187 | 165 / 0 / 0 / 0 | 181 / 2 / 0 / 0 | 186 / 4 / 0 / 0 |
| 100 km2 | descriptor count, 1/8 of chance per pair | 186 | 187 | 187 | 166 / 1 / 0 / 0 (h 165 / 1 / 0 / 0) | 172 / 2 / 0 / 0 (h 172) | 183 / 3 / 0 / 0 (h 182) |
| 100 km2 | descriptor count, 1/16 | 186 | 187 | 187 | 181 / 1 / 0 / 0 (h 182 / 1 / 0 / 1) | 182 / 2 / 0 / 0 (h 182 / 2 / 0 / 1) | 185 / 3 / 0 / 0 |
| 100 km2 | descriptor count, 1/32 | 186 | 187 | 187 | 184 / 1 / 0 / 0 (h same) | 184 / 2 / 0 / 0 (h same) | 185 / 3 / 0 / 0 |
| 100 km2 | **descriptor count, 1/64** | **186** | 187 | 187 | **185 / 1 / 0 / 0** (h same) | **185 / 2 / 0 / 0** (h same) | 185 / 3 / 0 / 0 |
| 625 km2 | reference: tail of the count | 122 | 171 | 187 | | | |
| 625 km2 | reference + second check | 185 (after the check) | | 187 | 146 / 0 / 0 / 0 | 173 / 2 / 0 / 0 | 185 / 2 / 0 / 0 |
| 625 km2 | descriptor count, 1/16 | 186 | 187 | 187 | 171 / 1 / 0 / 0 (h 167 / 1 / 0 / 0) | 177 / 2 / 0 / 0 (h 174) | 184 / 2 / 0 / 0 (h 181) |
| 625 km2 | descriptor count, 1/32 | 186 | 187 | 187 | 179 / 1 / 0 / 0 (h 178 / 1 / 0 / 1) | 182 / 2 / 0 / 0 (h 182 / 2 / 0 / 1) | 184 / 2 / 0 / 0 (h 183 / 2 / 0 / 1) |
| 625 km2 | **descriptor count, 1/64** | **186** | 187 | 187 | **185 / 1 / 0 / 1** (h same) | **185 / 2 / 0 / 1** (h same) | 185 / 2 / 0 / 1 |
| 2,460 km2 | reference: tail of the count | **97** | 145 | **179** | | | |
| 2,460 km2 | reference + second check | 178 (after the check) | | 179 | **139 / 0 / 0 / 0** | **164 / 2 / 0 / 0** | **177 / 2 / 0 / 0** |
| 2,460 km2 | descriptor count, 1/16 | 186 | 186 | 187 | 144 / 1 / 0 / 1 (h 143 / 1 / 0 / 1) | 157 / 2 / 0 / 1 (h 156) | 178 / 2 / 0 / 1 (h 177) |
| 2,460 km2 | descriptor count, 1/32 | 186 | 187 | 187 | 170 / 1 / 0 / 1 (h 168 / 1 / 0 / 1) | 177 / 2 / 0 / 1 (h 175) | 182 / 2 / 0 / 1 (h 182) |
| 2,460 km2 | **descriptor count, 1/64** | **186** | **187** | **187** | **176 / 1 / 0 / 1** (h 175 / 1 / 0 / 1) | **181 / 2 / 0 / 1** (h 180 / 2 / 0 / 1) | **183 / 2 / 0 / 1** (h 183) |
| 2,460 km2 | descriptor count, 1/64, threshold above the largest control score (in-sample) | | | | 171 / 1 / 0 / 0 | 177 / 2 / 0 / 0 | 182 / 2 / 0 / 0 |

Thresholds (tail rule, all tune queries): 100 km2 54.8 / 52.7 / 51.6 / 45.7 (1/8 ... 1/64), 625 km2 60.1 / 57.3 / 52.0
(1/16 ... 1/64), 2,460 km2 74.1 / 68.5 / 61.9. The test strength 1/64 was chosen at 100 km2 (the best decision with 0
control answers there) before the 625 and 2,460 km2 runs.

- **The descriptor count puts the true place first for every query whose true place is in the list, at every map
  size** (186 of 187; the one other, frame 12091, is third at 625 km2 and in the best 5 at 2,460 km2). At 2,460 km2
  the true place is first for 186 queries instead of 97 after the vote, and 178 after the second geometric check;
  in the best 300 for 187 instead of 179. The first place no longer falls with the map size: what the area still costs
  is the decision threshold (45.7 at 100 km2, 61.9 at 2,460 km2), not the order.
- Margin at 2,460 km2 (1/64; medians over the 187 queries with the true place in the list): the true place counts 57
  pairs, 48 of them confirmed by the codes (86%), tail 118 (10th percentile 71); the best hypothesis more than 50 m
  away counts 32 pairs, 12 confirmed (38%), tail 24 (90th percentile 36, largest 68).
- The geometric count alone at the same poses (`c_geo`, the engine's count recomputed) orders as the stored list (96 /
  126 / 160 first): the gain is the descriptor test of each counted pair, not a new count.
- **Decision without images at 2,460 km2 (1/64): one view 176 (reference 139), causal 181 (164), a later view 183
  (177); 0 wrong place; 1 control answer of 204** in every row at 2,460 km2: frame 1391, whose control list's best
  hypothesis lies 17 km from the flight (-17,430, -1,787) with 29 of 53 counted pairs confirmed by the codes (the
  true place of the same query: 72 of 91). It is a look-alike that the codes do not separate; its score (68.3) is
  just above the threshold (61.9) and far below the true place's (206.5). With the threshold set above the largest
  control score the counts are 171 / 177 / 182 with 0 control answers (in-sample by construction).
- Per query at 2,460 km2 (causal rule): the reference and the descriptor count find 162 queries both, the reference
  alone 2 (frames 10016, 10166), the descriptor count alone 19 (`results/ni-ds-rs-P100-k64-all-past.csv` against
  `results/ni-sc-r1-b512-P100-B-past.csv`).
- A stronger test is better for the decision at every size (1/8 < 1/16 < 1/32 < 1/64): the true place keeps most of
  its pairs (D2: 86% at 1/64), while the chance hypotheses lose almost all of theirs.
- Cost: 85 ms per query for 1,000 hypotheses on one processor thread (KD-tree over the 28.6 million dense corners,
  built once in 6 s), plus the query codes (about 50 ms on the GPU); the second geometric check of the reference costs
  0.81 s per query. Map: 32 bytes per dense corner, 0.92 GB for 2,460 km2 (0.37 MB per km2).

### 4.2 (A) The descriptor test in the vote

`scripts/aerial/ds_run.py` (pc_run with the test after the direction test), `ds_d4_runs.sh`, `ds_eval.py`. Identity:
with the test off the wrapper reproduces the reference run on piece 44 in all 204 queries (all group arrays equal:
counts, votes, bin keys, poses, candidates, true-bin votes and ranks).

Variants (test rule `min`: every corner pair of a candidate must pass; threshold of 1/k of the chance pairs per pair,
`desc/thr_sp50_m32.json`): `f8` / `f16` = the standard vote plus the test at 1/8 / 1/16; `f8h30` = plus a wider
lookup (3.0 m, candidate direction test 15 deg); `f8t16` = plus 16 query neighbours and a query cap of 16,384;
`d12f8` = the dense corners (12,000 per km2) as the landmarks of the triples (map pieces of
`big_d_harris05_d12k_ow4_z19` built with the same rules: 4.0-4.2 million triples per piece against 1.85 million), the
dense query corners, the test at 1/8; `d12off` = the same without the test. The lists are then ordered as before
(tail of the count) and by the descriptor count of 4.1 (1/64). 100 km2 (pieces 44, 45, 54, 55), tune, 204 queries:

| Variant | Candidates after the direction test (per query, 4 pieces) | Voting candidates | Votes of the true bin (median) | True bin verified (flight piece) | True place in the list of 1,000 | Tail order: first / best 20 | Descriptor count order: first / best 20 | Time per query (4 pieces, ms, shared GPU) |
|---|---|---|---|---|---|---|---|---|
| reference (stored run) | 4.64 M | 4.64 M | 32 | 191 | 187 | 161 / 187 | 186 / 187 | 390 (piece 44: 97.5 ms, wrapper with the test off) |
| **f8** | 4.64 M | **0.045 M** | 30 | **203** | **200** | **185 / 200** | **197 / 200** | 380 (test: 8 ms) |
| f16 | 4.64 M | 0.011 M | 29 | 203 | 200 | 182 / 199 | 197 / 200 | 182 (test: 3 ms) |
| f8h30 | 20.2 M | 0.17 M | 46 | 203 | 202 | 189 / 201 | 201 / 202 | 302 (test: 9 ms) |
| f8t16 | 5.43 M | 0.048 M | 33 | 203 | 201 | 186 / 200 | 199 / 201 | 804 (test: 13 ms; 6 jobs on the GPU) |
| d12off (dense, no test) | 39.9 M | 39.9 M | 73 | 194 | 195 | 169 / 193 | 194 / 194 | 1,174 (6 jobs on the GPU) |
| **d12f8** | 39.9 M | 0.36 M | 66 | **204** | **203** | **196 / 203** | **203 / 203** | 552 (test: 19 ms) |

- **The test in the vote recovers the true places that the vote lost** (H1): with f8 the true bin of the flight piece
  is verified for 203 queries instead of 191, and the true place enters the list for 200 instead of 187 (13 gained,
  none lost: frames 9541, 9566, 9641, 9666, 10366, 10416, 12066, 12141, 12166, 12216, 12241, 12791, 12891; still
  missing 9516, 9591, 10391, 12191). The chance bins no longer crowd the 512 verified bins of a piece; the true
  bin keeps 30 of its 32 votes.
- The test keeps about 1% of the candidates after the direction test (4.64 M -> 45,000 at 1/8; 11,000 at 1/16), less
  than an independent test of three pairs would (1/512 at 1/8): the corner tests of one chance candidate are
  correlated (look-alike structure), as D3 assumed possible.
- **The dense corners become usable as triples** (H1 (a)): without the test the dense triples verify the true bin for
  194 and hold it in the list for 195 (their chance bins crowd the verified bins, as D1 predicts); with the test, triples of the 12,000 per km2 corners have
  66 true votes (5,000 per km2: 30) and verify the true bin for all 204 queries; the list holds the true place for
  203 and the descriptor count puts it first for 203 (the 204th, frame 12891, is the known near answer with a heading
  error above 5 deg). Cost: about 9 times the candidates of the lookup and of the direction test of today (39.9 M
  against 4.64 M per query at 100 km2), but 13 times fewer voting candidates than today (0.36 M against 4.64 M);
  2.2 times the map triples near the flight (1.7 times over the whole map).
- The time per query hardly changes with f8 (the lookup of all candidates dominates the stage; the test itself costs
  8 ms per query for 4 pieces); the descriptor in the lookup key (H4) would remove that work, not built.

### 4.3 (A) and (B) together, by map size

The two best votes (`f8`: today's corners; `d12f8`: the dense corners) on nested maps of the 2,460 km2 run (the
pieces of each size, `sc_global.nested`), the merged list ordered by the descriptor count (1/64), the decision of
4.1; the not-in-map control of a size is the same number of pieces nearest the flight area outside it
(`sc_r1_check.control_pieces`; at 2,460 km2 the 96 other pieces). found / near / wrong place / control answers; "h"
= thresholds from the other half. Reference = `docs/sat_scaling.md` section 8 (vote, count, second check, threshold
B).

| Map | Vote | Voting candidates per query | True place in the list | True first (tail order) | True first (descriptor count) | One view | Causal | A later view allowed |
|---|---|---|---|---|---|---|---|---|
| 100 km2 | reference | 4.64 M | 187 | 161 | 186 after the second check | 165 / 0 / 0 / 0 | 181 / 2 / 0 / 0 | 186 / 4 / 0 / 0 |
| 100 km2 | reference vote + (B) | 4.64 M | 187 | 161 | 186 | 185 / 1 / 0 / 0 | 185 / 2 / 0 / 0 | 185 / 3 / 0 / 0 |
| 100 km2 | f8 + (B) | 0.045 M | 200 | 185 | 197 | 187 / 1 / 0 / 0 (h same) | 190 / 1 / 0 / 0 (h same) | 197 / 1 / 0 / 0 |
| 100 km2 | **d12f8 + (B)** | 0.36 M | **203** | 196 | **203** | 185 / 1 / 0 / 0 (h same) | **192 / 1 / 0 / 0** (h same) | **202 / 1 / 0 / 0** |
| 625 km2 | reference | 35.4 M | 187 | 122 | 185 after the second check | 146 / 0 / 0 / 0 | 173 / 2 / 0 / 0 | 185 / 2 / 0 / 0 |
| 625 km2 | reference vote + (B) | 35.4 M | 187 | 122 | 186 | 185 / 1 / 0 / 1 | 185 / 2 / 0 / 1 | 185 / 2 / 0 / 1 |
| 625 km2 | f8 + (B) | 0.45 M | 200 | 133 | 197 | 180 / 1 / 0 / 0 (h 178) | 188 / 1 / 0 / 0 (h 186) | 197 / 1 / 0 / 0 |
| 625 km2 | **d12f8 + (B)** | 3.49 M | **203** | 175 | **203** | 182 / 1 / 0 / 0 (h 181) | **190 / 1 / 0 / 0** (h same) | **202 / 1 / 0 / 0** |
| 2,460 km2 | reference | 145.5 M | 187 | 97 | 178 after the second check | 139 / 0 / 0 / 0 | 164 / 2 / 0 / 0 | 177 / 2 / 0 / 0 |
| 2,460 km2 | reference vote + (B) | 145.5 M | 187 | 97 | 186 | 176 / 1 / 0 / 1 (h 175) | 181 / 2 / 0 / 1 (h 180) | 183 / 2 / 0 / 1 |
| 2,460 km2 | f8 + (B) | 1.90 M | 200 | 101 | 196 | 165 / 1 / 0 / 1 (h 164) | 178 / 1 / 0 / 1 (h 177) | 196 / 1 / 0 / 1 |
| 2,460 km2 | **d12f8 + (B)** | 13.7 M | **203** | 137 | **203** | **170 / 1 / 0 / 0** (h same) | **184 / 1 / 0 / 0** (h same) | **202 / 1 / 0 / 0** (h same) |

Time per query at 2,460 km2 (sum over the 100 pieces; median; measured with 4 to 6 jobs on the GPU at once, so not
comparable with the exclusive timing of 3.06 s of `docs/sat_scaling.md`): f8 16.3 s, d12f8 19.3 s, the stored
reference run 28.5 s (another load); the code test itself 0.28 s (f8) and 0.67 s (d12f8). The cost that does not
depend on the load: the voting candidates (145.5 M -> 1.9 M / 13.7 M) and the candidates of the lookup (d12f8 about 9
times today's).

- **With the dense vote and the descriptor count the true place is first for 203 of 204 queries at 100, 625 and
  2,460 km2**; the one other (frame 12891) is the known near pose. The order no longer depends on the map size. At
  2,460 km2 the causal decision finds 184 (reference 164) and with a later view 202 (177), one view 170 (139); 0
  wrong place and 0 control answers at every size, thresholds from all queries or from the other half alike.
- Per query at 2,460 km2: the reference's causal answers are all found by d12f8 + (B) but one (frame 12266); d12f8 +
  (B) finds 21 more (with a later view: 25 more, none lost).
- f8 (today's corners with the test) gains in the list (200 against 187) and with a later view (196), but its one-view
  threshold rises (71.8 against 61.9 for the reference vote): the test in the vote verifies chance groups that already
  agree in code, so the best chance scores of the control rise; and the look-alike of frame 1391 (section 4.1) is found
  better aligned (score 85).
- The one-view rule gains less than the order (185 / 182 / 170 against 203 first): the decision threshold rises with
  the map (62.3 / 65.3 / 74.8 for d12f8) because the best chance score grows with the number of places tested; the
  causal rule and a later view recover most of the rest.

## 5. D5: verdict

**What works (tune part).**
- A 32-byte code per corner, the SuperPoint dense descriptor at 0.5 m sampled at the Harris corner (no learned
  detector), compared only for corner pairs that a geometric hypothesis predicts, in the rotation bank of its heading.
- Used in the count of each hypothesis of the merged list (4.1), it fixes the order of the list at every map size: the
  true place is first for 186 of 204 at 100, 625 and 2,460 km2 (reference after the vote 161 / 122 / 97; after the
  second geometric check 186 / 185 / 178), and the decision without images finds more at 2,460 km2 (one view 176
  against 139, causal 181 against 164) with 0 wrong place and 1 control answer.
- Used as a test of the candidates in the vote (4.2), it removes the chance bins that crowd the verified bins of a
  piece: the true bin is verified for 203 (reference 191) and the list holds the true place for 200 (187) at 100 and
  2,460 km2; with the dense corners as triples, for 204 and 203.
- Together (dense vote with the test, then the descriptor count): at 2,460 km2 the true place is first for 203 of 204
  (the 204th is the known near pose), and the decision without images finds 170 (one view), 184 (causal) and 202 (a
  later view allowed) against 139 / 164 / 177, with 0 wrong place and 0 control answers. On the same tune queries the
  learned baseline finds 178 (K = 100) and 196 (K = 300) from one image; our causal rule (184) uses an earlier second
  view where one view is not enough, our one-view rule finds 170. Map on disk about half of the baseline's.

**What does not work, or not here.**
- ViT patch features (DINOv2 ViT-S / ViT-B, MegaLoc backbone and its local features) sampled at the corners: 2.5-3.5
  bits at 80% raw, under 2 bits as 32-byte codes; they describe the area, not the corner.
- SuperPoint without rotation handling (0.8 bits), SuperPoint at 0.25 m (5.9 bits against 8.0 at 0.5 m), binary codes
  (4.4 bits for 16 bytes against 7.5 for the 32-byte PCA codes), a PCA of both domains (6.5 bits).
- SuperPoint key points as the detector: they repeat worse than Harris (D1; as the learned detectors of
  `docs/sat_features.md` B.1).
- The time of the vote does not fall with the test after the lookup: the lookup enumerates every candidate first.
- One look-alike place (frame 1391's control, 17 km away) passes the code test on 29 of 53 pairs: the codes do not
  separate every repeated structure.

**Hypotheses.**
- H1 (the descriptor buys selectivity, spend it on coverage): **held**. The test keeps about 1% of the chance
  candidates and 94% of the true votes. Spent on (a) the dense corners it verifies the true bin for every query (204
  at 100 and 2,460 km2; without the test the dense triples reach only 194); on (c) a wider lookup (3.0 m, 15 deg) 202
  in the list at 100 km2, on more query neighbours (16, cap 16,384) 201 (today's corners with the test: 200); (b) pairs
  were not built. (d) The descriptor evidence in the score: not as vote weights but as the count of confirmed pairs of
  each hypothesis, the largest single gain of the study.
- H2 (keep Harris, sample a dense descriptor map): **held**. Harris repeats best; the SuperPoint dense map sampled at
  Harris corners is the selective descriptor; no learned detector is needed.
- H3 (geometry selects the rotation bank): **held**. 12 banks chosen by the hypothesis heading come within 0.7 bits
  of the exact heading; without banks the code is useless.
- H4 (soft test after the lookup first; quantised descriptor bits in the key later): the soft test **works** and is
  safe (no true candidate needs an exact code match); the key form was not built, so the cost per km2 of the lookup is
  unchanged.

**Contribution (one paragraph).** The method stays geometry-first: corners (not learned key points) are hashed in
triples with their edge directions and looked up without any appearance; the hypotheses of the vote (a pose each)
predict, for every query corner, the one map corner it should fall on. A compact learned code per corner (32 bytes,
the SuperPoint dense descriptor sampled at the Harris corner, reduced by a PCA of map descriptors) then confirms or
rejects each predicted correspondence, with the rotation bank chosen by the hypothesis' own heading; the same per-pair
test on the three corner pairs of every vote candidate (after its own triple fit) removes the chance coincidences of
the vote, which makes denser corner sets usable. The descriptor is never searched and never indexed: there is no global image descriptor and no retrieval step, no nearest-neighbour
search in descriptor space, no ratio test and no learned matcher; it is a per-pair test of a correspondence that the
geometry has already fixed, so a weak, low-dimensional, rotation-banked code is enough. Against "retrieval network
plus matcher network" (MegaLoc + LightGlue, `docs/sat_baseline_lr.md`) the map holds no image and no image-level
descriptor, only corners with 32-byte codes, and the cost grows with the map through the geometric vote alone.
Against camera pose voting (Zeisl, Sattler and Pollefeys, ICCV 2015), where descriptor matching proposes the
correspondences (with a relaxed ratio test) and geometry votes over the pose, the roles are inverted: geometry
proposes, the descriptor only verifies.

**Caveats.**
- Tune part only, one flight area and one season; every choice (model, resolution, 12 banks, 32-byte code, the test
  strength 1/k) was made on the tune queries; the thresholds of the test are quantiles of chance pairs of the
  flight-area map (D2). The
  held-out part was not run; the held-out run of our method fell from 179 to 107 true places in the best 300
  (`docs/sat_baseline_lr.md` section 11), so a tune gain says nothing yet about the held-out part.
- No query statistic enters the codes, but the PCA of the codes comes from the flight-area map (map side only):
  the same map region that the tune queries see. A PCA from map regions away from the flight was not tried.
- The chance pairs of D2 and the threshold calibration are flight-area pairs (a town); the 2,460 km2 map is mostly
  fields, villages and forest, where the codes may be more or less selective.
- The decision thresholds "all" are in-sample (as the per-size threshold B of `docs/sat_scaling.md`); "halves" are
  out of sample within tune. 0 control answers of 204 bounds the rate of false answers only below 1.5% (95%).
- The descriptor count re-orders the 1,000 hypotheses of the vote; alone it cannot recover a true place that the vote
  does not verify (17 of 204 with today's vote); the dense vote with the test leaves 1 (frame 12891, a pose with a
  heading error above 5 deg).
- The test thresholds, the code PCA and the strength 1/64 were set before the 2,460 km2 runs, but every number is on
  the 204 tune queries that also served the choices of the reference variant.
- One look-alike place (control of frame 1391, 17 km from the flight) passes the code test on 29 of 53 pairs; it is
  the one control answer of the reference vote with the descriptor count and of f8 at 2,460 km2.
- Times on a shared machine (other agents' processor and GPU jobs; the GPU was held by another agent's exclusive
  timing jobs for most of the session, so the map codes were built on the processor).
- SuperPoint (Magic Leap licence of the weights: non-commercial research) is used as a frozen feature extractor; no
  network was trained or fine-tuned.

**Not done.**
- Pairs (two corners and two directions) with the code test: the pieces pipeline has no pair form with a per-corner
  test; the model (D3) gave pairs the fewest true votes.
- Code bits in the lookup key (H4, second form) and vote weights from the code similarity (H1 (d) as weights): not
  built; the count of confirmed pairs took that role.
- The second geometric check on the descriptor-ordered list (the descriptor count already puts 186 of 187 first);
  strips; the held-out part; timing under the exclusive GPU lock; a PCA of map descriptors away from the flight; a
  learned projection of the descriptors (fine-tuning on true pairs).

## 6. Commands

From the worktree root; `export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work`;
`M="scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python"`; GPU jobs through
`/home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared`; `DS_DEVICE=cpu` runs the networks on the processor.

    $M scripts/aerial/ds_points.py --harris; $LOCK $M scripts/aerial/ds_points.py --sp      # D1 point sets
    $M scripts/aerial/ds_d1.py                                                               # D1 counts
    bash scripts/aerial/ds_d2_runs.sh gpu; bash scripts/aerial/ds_d2_runs.sh cpu              # D2 pairs and descriptors
    bash scripts/aerial/ds_d2_runs.sh eval                                                   # D2 table
    $M scripts/aerial/ds_mapdesc.py pca                                                      # map PCA of the codes
    $M scripts/aerial/ds_thr.py                                                              # test thresholds
    DS_DEVICE=cpu OMP_NUM_THREADS=3 $M scripts/aerial/ds_mapdesc.py map --half 24800 --workers 3   # map codes
    DS_DEVICE=cpu $M scripts/aerial/ds_mapdesc.py query --R 12 --psets h5k h12k               # query codes
    $M scripts/aerial/ds_d3.py                                                               # D3 model
    bash scripts/aerial/ds_rs_sweep.sh sc-r1-hyp-b512-P100 ds-rs-P100 16 32 64              # descriptor count + decision
    P=1 bash scripts/aerial/ds_d4_runs.sh off; P=4 bash scripts/aerial/ds_d4_runs.sh f8 f16 f8h30   # D4 votes, 100 km2
    $M scripts/aerial/pc_run.py --tag ds-build12k --map big_d_harris05_d12k_ow4_z19 --half 24800 --size 5000 \
        --overlap 200 --config configs/aerial/standard/single.toml --build-only           # dense-corner pieces
    $M scripts/aerial/ds_box12k.py                                                         # dense codes, piece order
    bash scripts/aerial/ds_d4_window.sh f8:0 f8:1 d12f8:0 d12f8:1 d12off f8t16              # whole map, one GPU window
    bash scripts/aerial/ds_d4_window.sh f8:2 f8:3 d12f8:2 d12f8:3
    bash scripts/aerial/ds_d4_chain.sh ds-d12f8 100 64                                     # lists, descriptor count,
                                                                                           # decision at 2,460 km2
    $M scripts/aerial/ds_eval.py --tag ds-f8 --P 4 [--write]                                 # D4 lists
    $M scripts/aerial/ds_table.py; $M scripts/aerial/ds_plots.py                             # tables, plots

## 7. Files (per-query tables for every count)

All under `data/work/demos/aerial/` (not in git):
- D1: `results/ds-d1-queries.csv` (one row per image and point set: points, repeated and chance at 2 / 3 m, with and
  without direction, flight line), `results/ds-d1-summary.csv`, `results/ds-d1-lines.csv`; point sets
  `desc/det/{drone,sat_z19}/<detector>/`.
- D2: `desc/d2/<model>_<pset>.npz` (pairs: frame index, query and map corner, distance, direction flag, random pose;
  query descriptors per mode, map descriptors), `desc/d2/sims_<model>_<pset>.npz` (per-pair similarities of every
  compression and mode), `results/ds-d2-table.csv`; thresholds `desc/thr_sp50_m32.json`, `results/ds-thr.csv`.
- Stores: `desc/pca_sp50_m32.npz` (map PCA), `desc/map/sp50_m32_h5k.npy` (11,838,151 x 32 int8, rows = the box
  landmarks of the piece files), `desc/map/sp50_m32_h12k.npy` (28,594,731 x 32, rows = the dense count set),
  `desc/map/sp50_m32_done.npy`, `desc/query/sp50_m32_R12_<h5k|h12k>.npz` (per frame (12, n, 32)).
- D3: `results/ds-d3-model.csv`, `results/ds-d3-queries.csv` (per construction, test, model and query: true-bin votes
  before / after, 512th chance bin, verified).
- D4: descriptor counts `results/ds-rs-<list>-k<keep>.npz` (per query and hypothesis: c_geo, c_desc, p, tail_geo,
  tail_desc) and `.csv` (ORACLE ranks per order); re-ordered lists `results/ds-hyp1000-<tag>[-nim]-rts.npz`;
  decisions `results/ni-<tag>-{all,halves,even-thr,odd-thr}-{past,both}[-nim].csv` (one row per query, the columns of
  `ni_decide.py`), `results/ds-decide-<tag>.json`, summary `results/ds-decide-summary.csv`; vote runs
  `pieces_runs/ds-{off,f8,f16,f8h30,f8t16,d12f8,d12off}/s0/<piece>.npz` (pc_run format plus `cand_dironly`,
  `cand_desc`, `ms_desc`), their groups with tail scores `desc/groups/<tag>/`, per query `results/ds-d4-<tag>-P<P>.csv`
  (ranks of the reference and the variant, true-bin votes and ranks, candidates, times), their lists
  `results/ds-hyp1000-<tag>-P<P>[-nim].npz`, the descriptor counts of those lists
  `results/ds-rs-ds-hyp1000-<tag>-P<P>[-nim]-k64.{npz,csv}` and decisions `results/ni-ds-rs-<tag>-P<P>-k64-*`; dense
  pieces `pieces/big_d_harris05_d12k_ow4_z19_h24800_s5000_m400_2379da567524_o200/`, dense codes in piece order
  `desc/map/sp50_m32_h12kbox.npy`; logs `desc/logs/`.
- Plots: `fig/desc/d1_repeated_points.png`, `fig/desc/d2_selectivity.png`, `fig/desc/d4_first_by_area.png` (true place
  first against the map area for the reference and the descriptor variants).

## 8. New flights (development flights AMtown02 and AMvalley01; round of 2026-11-26)

### 8.1 Pre-registration (written and committed before the first query of a new flight was described or run)

Coordinator's brief (2026-11-26): run the best variant of this study, FROZEN, on two flights that it has never seen.
Split approved by the user (docs/aerial_datasets.md section 6, proposal A). Allowed: AMtown02 (240 queries),
AMvalley01 (405 queries). Locked (not run, not described, no image opened): every HKairport run, AMtown03,
AMvalley02, AMvalley03, HKisland02, HKisland03, HKisland_GNSS02, HKisland_GNSS03, HKisland_GNSS_Evening, the odd VPAIR
segments, the held-out part of AMtown01. `scripts/aerial/ds_devio.py` refuses every flight but AMtown02 and
AMvalley01 (and the AMtown01 tune part for identity checks).

**The frozen variant** (`d12f8` + descriptor count at 1/64, sections 4.2-4.3; nothing changed for the new flights):

- Map: the stored 2,460 km2 map as built: the dense-corner pieces
  `pieces/big_d_harris05_d12k_ow4_z19_h24800_s5000_m400_2379da567524_o200` (100 pieces of 5 km, 200 m overlap, stop
  list `cap_random` 20%), map directions `harris05_d12k_ow4` per piece, the dense count set; the code store
  `desc/map/sp50_m32_h12kbox.npy` (piece order) and `desc/map/sp50_m32_h12k.npy` (count-set order), PCA
  `desc/pca_sp50_m32.npz` (sha1 49a4a60e7e94b484...), thresholds `desc/thr_sp50_m32.json` (sha1 3661a21a3027487d...);
  all built from AMtown01 map descriptors only.
- Vote: `scripts/aerial/ds_run.py` (pc_run with the code test): config `configs/aerial/standard/single.toml` (triples
  of the query's dense corners with 12 neighbours, cap 4,096, lookup 2.5 m with the three directions in the key,
  direction test 10 deg), 512 bins per piece, stable order; code test after the direction test, rule `min`, threshold
  0.20449131887372435 (1/8 of the chance pairs, h12k); 12 rotation banks chosen by the candidate's fitted heading.
- Query codes: SuperPoint dense descriptors (the `lightglue` weights) at 0.5 m per pixel on 12 north-up canvases of the
  levelled query image (heading 30 deg x b), sampled at the query's dense corners, 32-byte codes of the AMtown01 map
  PCA (`ds_dev.py codes`, the code of `ds_mapdesc.build_query`).
- List: groups of all 100 pieces with the tail score (density of the dense count corners within 40 m, radius 2 m,
  direction share 20/90, n = the query's dense corners), merged in tail order (`pc_order.merged_rank`, 1,000 kept).
- Descriptor count (B): every hypothesis of the list counted at its pose on the dense corners (2 m, one map corner per
  query corner, direction 10 deg) with the code test at 1/64 (threshold 0.39282319740376853, h12k), tail at p / 64;
  the list re-ordered by it; the best 300 kept.
- Decision without images (`ni_decide.cmd_decide` unchanged): one view = the first hypothesis above the FROZEN
  threshold **74.75394213623343** (the tail-rule threshold of this variant at 2,460 km2 on the AMtown01 tune part,
  `results/ds-decide-ds-rs-ds-d12f8-P100-k64.json`); two views = the first hypotheses of the query and of its partner
  agree (10 m + 10% of the distance, 5 deg), partner as on tune (`ni_decide.TWO`); causal = one view or an earlier
  partner; later view allowed = one view or an earlier or later partner.

**Inputs reused from the agent "devrun"** (read only, never written; `docs/aerial_dev.md` of branch
`worktree-agent-ab6de6a86aeedabc6`): the query lists (`SeqFrames.queries()`: every 5th cruise frame, 2.5 s), the
front-end caches `data/work/demos/aerial_dev/cache/<seq>/` made by its `dv_frontend.py` with the AMtown01 code
(levelled images `img025` at 0.25 m with the measured height above ground; Harris corners `harris05_d12k_ow4` and
`harris05_d5k_ow4` with o4 directions; the SIFT image motion chain `motion.npz`, `mot/`), the evaluation offsets
`data/work/demos/aerial_dev/oracle/<seq>_offset.json` (`shift_eval`: AMtown02 (-0.22, -1.63) m, AMvalley01 (+2.34,
-0.16) m; ORACLE), the control rule (`dv_common.flight_pieces`: AMtown02 pieces 44, 45, 54, 55; AMvalley01 55, 65).
Code adapted from its `dv_common.py` into `scripts/aerial/ds_devio.py` (flight reader, truth with the offset, control
pieces, the motion chain and the labels for `ni_decide`).

**Differences forced by the loader** (as in `docs/aerial_dev.md` 1.2): the UAVScenes release has 2 Hz frames (the
query step stays 2.5 s); the levelling uses the UAVScenes camera pose, which holds the mount tilt (about 1.3 deg more
than on AMtown01, so the nadir pixel is the true nadir point); the height above ground follows the AMtown01 rule on the
UAVScenes LiDAR scans; the image motion is the same SIFT rule. AMvalley01 has relief (40-150 m above ground within the
run): one scale per image, no orthorectification. AMtown02 flies at 8 m/s with 8.4 deg tilt (AMtown01: 4 m/s, 5.1 deg).

**Checks before the first new query** (AMtown01 tune part): (1) the flight reader of `ds_devio` gives the same query
rows as `pc_run.queries` for the dense corners (204 of 204 queries, every array equal; `q`, directions, count
corners, truth); (2) the chain `ds_dev.py lists / rescore / decide / table` on the stored tune run `ds-d12f8`
reproduces section 4.3 with the frozen threshold (true place in the list 203, first in tail order 137, first by the
code count 203; one view 170 / 1 / 0 / 0, causal 184 / 1 / 0 / 0, a later view 202 / 1 / 0 / 0; 0 control answers;
run id `chk-tune-d12f8`).

**Evaluation** (ORACLE): truth = UAVScenes camera centre + `shift_eval`, heading of the camera x axis; found = 10 m
and 5 deg; near = answered within 50 m, not found; wrong place = beyond 50 m; no answer. Control = the same queries on
the map without the pieces of the flight area (same vote run; lists without those pieces; same decision and partners);
every answer there is false. Reported per flight: true place in the list of 1,000, first in tail order, first by the
code count; one view, causal, a later view allowed (found / near / wrong / no answer); control answers; AMvalley01 per
band of the height above ground (below 60, 60-90, 90-120, 120-150, 150 m and more). One run per flight; a re-run forced
by a technical fault is reported. Beside it: this variant on AMtown01 tune (section 4.3), the reference variant on the
new flights from the devrun tables, the learned baseline if devrun has it. After the frozen run: an ORACLE transfer
check (repeated corners at 5,000 / 12,000 per km2; share of true pairs kept by the code at 1/8 and 1/64, and the share
of chance pairs kept on the new area) and, when the GPU queue allows, one timing under the exclusive lock.

### 8.2 Results of the frozen run (one run per flight, 2026-11-26/27)

Votes: `pieces_runs/ds-dev-<seq>-d12f8` (100 pieces each, all jobs finished without a fault; the only technical
re-run: the processor job of the AMvalley01 query codes was killed for memory after 350 of 405 queries and run again
with the 12 banks in batches of 4, commit 4ff1ec7; the codes do not depend on the batch). Chain: `ds_dev_runs.sh chain
<seq>`. found / near / wrong place / no answer; control = answers on the not-in-map control.

| Flight (queries) | Variant | True place in the list | First (tail order) | First (code count) | One view | Causal | A later view allowed | Control answers |
|---|---|---|---|---|---|---|---|---|
| AMtown01 tune (204) | this variant (frozen; section 4.3) | 203 | 137 | 203 | 170 / 1 / 0 / 33 | 184 / 1 / 0 / 19 | 202 / 1 / 0 / 1 | 0 |
| **AMtown02 (240)** | **this variant, frozen** | **215** | 108 | **208** | **169 / 0 / 0 / 71** | **195 / 0 / 0 / 45** | **191 / 0 / 0 / 49** | **1** |
| AMtown02 (240) | reference (devrun: 5,000 corners, count, second check, threshold 88.57) | 171 (best 300) | 67 | 165 (after the check) | 141 / 0 / 0 / 99 | 152 / 0 / 0 / 88 | 152 / 0 / 0 / 88 | 0 |
| **AMvalley01 (405)** | **this variant, frozen** | **117** | 4 | **109** | **53 / 0 / 1 / 351** | **59 / 0 / 1 / 345** | **62 / 0 / 1 / 342** | **1** |
| AMvalley01 (405) | reference (devrun) | 62 (best 300) | 3 | 60 (after the check) | 12 / 0 / 0 / 393 | 19 / 0 / 0 / 386 | 15 / 0 / 0 / 390 | 0 |

The learned baseline of devrun was not in its tables when this was written.

AMvalley01 per band of the height above ground (this variant):

| AGL band | Queries | True place in the list | First (code count) | One view | Causal | Later view |
|---|---|---|---|---|---|---|
| below 60 m | 46 | 0 | 0 | 0 / 0 / 0 / 46 | 0 / 0 / 0 / 46 | 0 / 0 / 0 / 46 |
| 60-90 m | 45 | 15 | 15 | 1 / 0 / 0 / 44 | 1 / 0 / 0 / 44 | 4 / 0 / 0 / 41 |
| 90-120 m | 117 | 17 | 16 | 5 / 0 / 1 / 111 | 5 / 0 / 1 / 111 | 6 / 0 / 1 / 110 |
| 120-150 m | 184 | 72 | 65 | 34 / 0 / 0 / 150 | 40 / 0 / 0 / 144 | 39 / 0 / 0 / 145 |
| 150 m and more | 13 | 13 | 13 | 13 / 0 / 0 / 0 | 13 / 0 / 0 / 0 | 13 / 0 / 0 / 0 |

- **The order transfers.** On both new flights the code count puts the true place first for almost every query whose
  true place is in the list (AMtown02 208 of 215, AMvalley01 109 of 117), as on AMtown01 (203 of 203).
- **AMtown02 (village, another RTK session, 8 m/s):** more than the reference in every row: in the list 215 against
  171, causal 195 against 152 (+43), one view 169 against 141; 0 wrong place; 1 control answer (frame 138, score
  76.5 against the frozen threshold 74.75).
- **AMvalley01 (valley, relief):** the list holds the true place for 117 of 405 (reference 62 in the best 300), the
  causal rule finds 59 (19); 1 wrong place and 1 control answer, the same hypothesis (frame 1113, 14.3 km away, score
  97.8). The losses are the vote: below 120 m above ground the true place is almost never in the list (32 of 208);
  above 150 m all 13 are found.
- Two views help less than on AMtown01: on AMtown02 the later-view rule finds fewer than the causal one (191 against
  195), because the union takes the partner of another direction.

### 8.3 Transfer check (ORACLE; `scripts/aerial/ds_dev_transfer.py`, `results/ds-dev-transfer-<seq>.csv`)

Medians per query; repeated = a map corner within 2 m at the true pose with the direction within 10 deg; chance = the
same at 10 random poses within 2 km; code kept = share of the pairs at or above the thresholds of 1/8 and 1/64 of
AMtown01 (dense corners, 12 banks).

| Flight | Repeated 5,000 / chance | Repeated 12,000 / chance | True pairs kept at 1/8 / 1/64 | Chance pairs kept at 1/8 / 1/64 |
|---|---|---|---|---|
| AMtown01 tune | 19 / 1.2 | 59 / 5.8 | 0.948 / 0.846 | 0.114 / 0.011 |
| AMtown02 | 19 / 1.2 | 59 / 5.4 | 0.956 / 0.859 | 0.110 / 0.009 |
| AMvalley01 | **8 / 2.2** | **34 / 11.3** | 0.875 / 0.742 | **0.163 / 0.023** |

- AMtown02: corners and code transfer unchanged.
- AMvalley01: **the corners are the weak part** (repeated 8 instead of 19 at 5,000 per km2, chance twice as high:
  fields and slopes, one scale for a relief image); the code is weaker too (true kept 0.87 / 0.74) and its thresholds
  keep 1.3 / 1.5 times the intended chance share there. The code thresholds come from the town; a valley needs
  thresholds of its own ground or a scale per image part.

### 8.4 Timing under the exclusive GPU lock (`scripts/aerial/ds_time.py`, `results/ds-time.csv`, log `desc/logs/ds-time.log`)

Run 2026-11-27 01:20-02:02, GPU held exclusively, the same machine state for the three variants: the 25 pieces of the
625 km2 square around the flight area, 20 AMtown01 tune queries (every 10th), 3 runs after one warm-up query per
piece; stage timers of `sc_run.timed_piece` (synchronised). Per query: the sum over the 25 pieces of the per-piece
minimum over the runs; median query; ms.

| Stage | reference (5,000 corners, no code) | f8 (5,000 corners, code test) | d12f8 (dense corners, code test) |
|---|---|---|---|
| query triples (pool, descriptors, key ranges) | 69 | 68 | 130 |
| lookup | 106 | 106 | **783** |
| direction test (+ code test) | 38 | 49 (code test 12) | **491** (code test 100) |
| fit and vote (2 grids) | 32 | 7 | 10 |
| choice of 512 bins, member lists | 48 | 35 | 38 |
| verification (members, pooled fit, regroup, solve) | 209 | 143 | 160 |
| dense count | 81 | 79 | 79 |
| decision terms of today's rule (not used by the variant) | 150 | 144 | 151 |
| **total** | **733** | **632** | **1,842** |
| candidates of the lookup / voting candidates per query | 150 M / 31.7 M | 150 M / 0.48 M | 1,641 M / 3.7 M |

- The code test itself is cheap (12 / 100 ms per query at 625 km2). With today's corners it makes the vote 14% faster
  (fewer voting candidates: the vote, the verification and the regroup shrink).
- With the dense corners the time goes to the lookup (783 ms) and the direction test (391 ms without the code test):
  together 1.17 s of 1.84 s, to enumerate and test 1.64 G candidates of which 3.7 M vote. The dense variant costs 2.5
  times the reference per query (at 2,460 km2 about 7.5 s instead of 3.0 s by the linear scaling of
  `docs/sat_scaling.md`).
- A code in the lookup key (not built): the direction test stage scales with the candidates the lookup returns;
  a key that rejects 7 of 8 codes before a candidate is written would remove up to about 340 ms of the 391 ms and the
  output part of the lookup; the scan of the grid cells stays (`docs/sat_key.md`: the scan, not the hits, sets the
  lookup time). Estimate: 0.4-0.6 s of 1.84 s (20-30%) at 625 km2, still linear in the map.

## 9. Code size (AMtown01 tune part; `scripts/aerial/ds_size.py`, `ds_size_eval.py`, `ds_size_runs.sh`, `ds_size_report.py`)

Question of the user (2026-11-27): can the code be smaller than 32 bytes per corner, and what does a smaller code cost?

Method:
- All codes come from the same raw SuperPoint descriptor (256 numbers, sampled at the dense corners of the map and of
  the 12 rotation banks of each query). Raw stores: `desc/size/raw_h12k.npy` (map, the 30 pieces of the 625 km2 map
  and its control) and `desc/size/raw_query_R12_h12k.npz` (204 tune queries).
- PCA codes: the first k components of a PCA fitted on map descriptors only (the 32-component basis is the one of
  section 4; the larger basis agrees with it on the first 32 components), 8 bits per component; k = 64, 32, 16, 8, 4,
  2 bytes. Binary codes: the signs of the first 128, 64, 32 or 16 PCA components (16, 8, 4, 2 bytes). Two compact
  codes of 8 bytes: 16 PCA components at 4 bits each (`q4x16`), and product quantisation of the first 32 PCA
  components in 8 parts of 256 code words each (`pq8`). `raw` = the 256 numbers (512 bytes as float16), the upper
  bound.
- Similarity: the cosine of the decoded vectors (binary: the share of equal signs, as a cosine of +-1 vectors).
- Each code has its own thresholds from chance pairs (map corners at random poses): the test in the vote at 1/8, the
  code count at 1/64 (`desc/size/thr.json`). No truth in the thresholds.
- Pipeline per code: the frozen variant of section 8 (dense corners as triple corners, code test in the vote, code
  count, merged list), on the 25 pieces of the 625 km2 map (`sc_global.nested(25)`) and the 25 control pieces
  (`sc_r1_check.control_pieces(25)`), 30 pieces in total; the one-view threshold of each code is the tail rule 1e-3
  on its own control and in-map false hypotheses (in-sample, as in section 4.3); then the decision rules of section 6.
- Map to carry for 2,460 km2: the dense corners with directions (0.69 GB) plus 28.6 M corners times the bytes per
  corner.

### 9.1 Results at 625 km2 (`results/ds-size-summary.csv`, per query `results/ds-size-<code>-queries.csv`, selectivity `results/ds-size-select.csv`)

True kept = share of the true pairs (map corner within 2 m at the true pose) at or above the threshold of 1/8 or 1/64
of the chance pairs (13,055 true pairs, 6,500 chance pairs). Bits at 80% = -log2 of the chance share kept at the
threshold that keeps 80% of the true pairs. Voting candidates = median per query, sum over the 25 in-map pieces.
found / near / wrong place / no answer. Threshold = one-view threshold of that code. Map = 0.69 GB of corners plus
28.6 M times the bytes per corner.

| Code | Bytes per corner | True kept at 1/8 / 1/64 | Bits at 80% | Voting candidates (M) | True place in the list | First (tail / code count) | One view | Causal | Later view | Control (one / causal / later) | Threshold | Map 2,460 km2 (GB) | MB per km2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| raw | 512 | 0.953 / 0.862 | 7.3 | 2.73 | 202 | 170 / 202 | 187 / 1 / 0 / 16 | 192 / 1 / 0 / 11 | 201 / 2 / 0 / 1 | 0 / 0 / 0 | 65.5 | 15.33 | 6.23 |
| pca64 | 64 | 0.944 / 0.845 | 7.0 | 3.30 | 203 | 160 / 202 | 184 / 1 / 0 / 19 | 191 / 1 / 0 / 12 | 202 / 1 / 0 / 1 | 0 / 0 / 0 | 68.0 | 2.52 | 1.02 |
| **pca32 (today)** | 32 | 0.948 / 0.846 | 7.0 | 3.48 | 203 | 175 / 203 | 181 / 1 / 0 / 22 | 190 / 1 / 0 / 13 | 202 / 1 / 0 / 1 | 0 / 0 / 0 | 65.1 | 1.61 | 0.65 |
| pca16 | 16 | 0.924 / 0.763 | 5.3 | 2.35 | 203 | 165 / 201 | 190 / 1 / 0 / 13 | 194 / 1 / 0 / 9 | 201 / 1 / 0 / 2 | 0 / 0 / 0 | 49.1 | 1.15 | 0.47 |
| pca8 | 8 | 0.884 / 0.621 | 4.0 | 2.10 | 203 | 167 / 201 | 180 / 1 / 0 / 23 | 186 / 1 / 0 / 17 | 199 / 1 / 0 / 4 | 0 / 0 / 0 | 43.7 | 0.92 | 0.37 |
| pca4 | 4 | 0.753 / 0.288 | 2.7 | 1.23 | 202 | 166 / 179 | 115 / 1 / 0 / 88 | 145 / 1 / 0 / 58 | 172 / 1 / 0 / 31 | 1 / 1 / 1 | 28.5 | 0.80 | 0.33 |
| pca2 | 2 | 0.437 / 0.067 | n/a (ties) | 0.64 | 144 | 112 / 36 | 4 / 0 / 1 / 199 | 6 / 0 / 1 / 197 | 8 / 0 / 1 / 195 | 0 / 0 / 0 | 19.7 | 0.75 | 0.30 |
| bin128 | 16 | 0.866 / 0.695 | 4.3 | 1.74 | 203 | 161 / 202 | 185 / 1 / 0 / 18 | 190 / 1 / 0 / 13 | 202 / 1 / 0 / 1 | 0 / 0 / 0 | 52.9 | 1.15 | 0.47 |
| **bin64** | 8 | 0.854 / 0.641 | 4.2 | 0.75 | 203 | 166 / 201 | 190 / 1 / 0 / 13 | 195 / 1 / 0 / 8 | 201 / 1 / 0 / 2 | 0 / 0 / 0 | 44.2 | 0.92 | 0.37 |
| bin32 | 4 | 0.837 / 0.531 | 3.2 | 1.42 | 203 | 173 / 202 | 179 / 1 / 0 / 24 | 189 / 1 / 0 / 14 | 202 / 1 / 0 / 1 | 0 / 0 / 0 | 39.1 | 0.80 | 0.33 |
| bin16 | 2 | 0.746 / 0.374 | 2.1 | 0.77 | 203 | 169 / 193 | 160 / 1 / 1 / 42 | 175 / 1 / 1 / 27 | 190 / 1 / 1 / 12 | 1 / 1 / 1 | 29.5 | 0.75 | 0.30 |
| q4x16 | 8 | 0.918 / 0.747 | 5.2 | 2.15 | 203 | 169 / 202 | 191 / 1 / 0 / 12 | 196 / 1 / 0 / 7 | 201 / 1 / 0 / 2 | 1 / 1 / 1 | 46.1 | 0.92 | 0.37 |
| **pq8** | 8 | 0.942 / 0.805 | 6.1 | 2.47 | 203 | 170 / 202 | 186 / 1 / 0 / 17 | 192 / 1 / 0 / 11 | 201 / 1 / 0 / 2 | 0 / 0 / 0 | 57.6 | 0.92 | 0.37 |

Plot: `fig/desc/size_first_causal.png` (true place first by code count and causal found against the bytes per corner).

- **Plateau down to 8 bytes.** From 512 bytes down to 8 bytes the result does not change by more than the noise of the
  in-sample threshold: true place first 201-203, causal found 186-196, one view 180-191, 0 or 1 control answer. The
  raw descriptor gives nothing over 32 bytes.
- **4 bytes:** binary 32 bits still hold (causal 189, first 202); PCA at 4 bytes falls (causal 145, first 179). At 2
  bytes both fall (binary 175 causal; PCA 6). At the same size a binary code spans more components (bin32: 32
  components at 1 bit; pca4: 4 components at 8 bits) and degrades more slowly.
- **The corners dominate the map from 8 bytes down:** 0.69 GB of 0.92 GB at 8 bytes. A code below 8 bytes saves at
  most 0.17 GB (18%) at 2,460 km2. To make the map smaller still, the corners (position and direction) are the part
  to compress, not the code.
- Binary codes have few similarity values; their thresholds keep less than the nominal 1/8 and 1/64 of the chance
  pairs (bin64: 0.087 / 0.013). This is why bin64 has the fewest voting candidates (0.75 M against 3.48 M of pca32),
  which makes the vote faster.
- pca32 uses the frozen thresholds of section 8 (the 1/8 threshold is 0.2045 in both); at 625 km2 its in-sample
  one-view threshold is 65.1 instead of 74.75 at 2,460 km2, so its row is above the frozen 2,460 km2 row (causal 190
  against 184).

### 9.2 Recommendation

**8 bytes per corner, as 64 sign bits of the PCA (bin64).** Same result as 32 bytes on the tune part (causal 195
against 190, 0 control answers); the map at 2,460 km2 is 0.92 GB instead of 1.61 GB (0.37 MB per km2 instead of
0.65); the test is a Hamming distance (one 64-bit word, popcount), without a code book; and it gives the fewest
voting candidates. If a larger margin is needed (valleys, section 8.3: the code is weaker there), pq8 at the same 8
bytes keeps the most true pairs (0.80 at 1/64, near raw 0.86) and gives the raw result, but it needs 8 code books
and a table look-up per test. Do not go below 8 bytes without a check on the development flights: 4-byte binary
holds on the town, but its true kept at 1/64 is 0.53 and the saving is at most 0.12 GB.

### 9.3 Caveats

- 625 km2 only (the 25 pieces of `nested(25)` plus 25 control pieces). The runs at 2,460 km2 for the three most
  interesting sizes (bin64, pq8, bin32) are **not done** (budget). At 2,460 km2 the false hypotheses grow and the
  thresholds rise; codes with a smaller margin (4 bytes and less) can fall earlier there.
- One flight (AMtown01 tune, 204 queries), in-sample one-view threshold per code; differences of up to about 5 queries
  between the codes of 8 to 64 bytes are noise.
- Technical re-runs: the votes of raw and bin32 stopped on GPU memory (7 and 6 jobs on the GPU at the same time), the
  vote of pq8 on the host limit of 6 GB (peak 6.5 GB); all three were resumed from the finished pieces (pq8 with 8 GB).
  The first logs are kept as `desc/logs/size-vote-raw-oom.log`, `size-vote-bin32-first.log`,
  `size-vote-pq8-first.log`.

## 10. Round 3 (2026-11-27): density, the 8-byte code in the vote, rules for new ground

Data: AMtown01 tune part (204 queries), AMtown02 (240), AMvalley01 (405); tuning on them is allowed in this round.
Nothing under `src/` changed: the denser detectors and this study's own map folders are registered at run time
(`scripts/aerial/ds_r3_reg.py`; map variants in `configs/aerial/variants.toml`; products in `desc/r3/amtown/`).
Scripts: `ds_r3_density.py` and `ds_r3_density_table.py` (S1), `ds_r3_s2.sh` with `ds_r3.py` and `ds_r3_tool.py`
(S2), `ds_r3_s3.sh` and `ds_r3_rules.py` (S3). Reader changes: `ds_devio.own_det` (the round-3 point sets),
`ds_dev.COUNT_DET`, `ds_run.py --desc-packed` (packed 64-bit codes).

### 10.1 S1: evidence per image against the density (ORACLE; `results/ds-r3-density-<seq>.csv`, `results/ds-r3-density-summary.csv`, plot `fig/desc/r3_density.png`)

Per query, medians. Points: Harris corners (`hNk`: the settings of `harris05_d12k_ow4` at N thousand per km2,
radius NMS 1.5 / 1.0 / 0.7 / 0.5 m; map rastered at 0.25 m as the map front-end, query on the 0.25 m image) and
SuperPoint key points (`spNk`: detection on 0.5 m rasters, the same densities and radii; o4 direction of the same
structure tensor). Repeated = query points with the nearest map point within 2 m at the true pose and the direction
within 10 deg; chance = the same at 10 random poses 200-1,000 m from the true place. With code = the pair also
passes the 8-byte binary code (64 sign bits) at the AMtown01 thresholds of 1/8 and 1/64 of the chance pairs. Above
= repeated minus chance (median of the per-query difference).

| Flight | Points | Per image | Repeated / chance | Above chance | With code 1/8: above (chance) | With code 1/64: above (chance) |
|---|---|---|---|---|---|---|
| AMvalley01 | h12k | 367 | 31 / 10.1 | 20 | 22 (1.0) | 17 (0.10) |
| AMvalley01 | **h30k** | 918 | 130 / 55.2 | **79** | 92 (5.5) | **70 (0.70)** |
| AMvalley01 | h60k | 1837 | 329 / 186.7 | 169 | 216 (20.5) | 169 (2.80) |
| AMvalley01 | h100k | 3061 | 675 / 459.0 | 250 | 382 (55.2) | 293 (8.00) |
| AMvalley01 | sp12k | 368 | 25 / 11.3 | 15 | 14 (1.2) | 12 (0.10) |
| AMvalley01 | sp30k | 919 | 100 / 48.1 | 54 | 53 (5.2) | 42 (0.70) |
| AMvalley01 | sp60k | 1838 | 242 / 123.2 | 127 | 131 (13.4) | 106 (1.80) |
| AMvalley01 | sp100k | 3064 | 532 / 292.5 | 241 | 262 (32.5) | 210 (4.70) |
| AMtown02 | **h12k** | 174 | 68 / 4.3 | **64** | 59 (0.3) | **45 (0.00)** |
| AMtown02 | h30k | 434 | 190 / 23.8 | 162 | 155 (2.0) | 113 (0.20) |
| AMtown02 | h60k | 868 | 402 / 80.0 | 308 | 317 (7.1) | 233 (0.80) |
| AMtown02 | h100k | 1446 | 694 / 198.9 | 479 | 533 (19.1) | 398 (2.30) |
| AMtown02 | sp12k | 174 | 49 / 5.1 | 43 | 43 (0.4) | 33 (0.00) |
| AMtown02 | sp30k | 434 | 150 / 22.1 | 126 | 128 (2.1) | 100 (0.20) |
| AMtown02 | sp60k | 869 | 368 / 56.8 | 304 | 313 (5.4) | 244 (0.60) |
| AMtown02 | sp100k | 1448 | 691 / 135.3 | 546 | 581 (12.4) | 449 (1.50) |
| AMtown01 tune | h12k | 174 | 68 / 4.2 | 63 | 58 (0.3) | 45 (0.00) |
| AMtown01 tune | h30k | 434 | 182 / 23.1 | 155 | 146 (1.9) | 111 (0.20) |
| AMtown01 tune | h60k | 867 | 380 / 80.1 | 296 | 301 (6.8) | 214 (0.70) |
| AMtown01 tune | h100k | 1445 | 680 / 197.8 | 472 | 509 (18.5) | 352 (2.30) |
| AMtown01 tune | sp12k | 174 | 43 / 5.2 | 39 | 38 (0.5) | 30 (0.05) |
| AMtown01 tune | sp30k | 434 | 148 / 22.3 | 128 | 127 (2.0) | 99 (0.20) |
| AMtown01 tune | sp60k | 868 | 346 / 56.8 | 298 | 296 (5.2) | 229 (0.60) |
| AMtown01 tune | sp100k | 1446 | 680 / 131.6 | 549 | 567 (12.1) | 430 (1.40) |

Above chance (direction test, median) per band of the height above ground:

| Flight | Band | Queries | h12k | h30k | h60k | h100k | sp12k | sp30k | sp60k | sp100k |
|---|---|---|---|---|---|---|---|---|---|---|
| AMvalley01 | below 60 m | 46 | 0 | 1 | 5 | 12 | 0 | -1 | -2 | -2 |
| AMvalley01 | 60-90 m | 45 | 10 | 33 | 78 | 107 | 4 | 18 | 49 | 112 |
| AMvalley01 | 90-120 m | 117 | 12 | 40 | 90 | 162 | 9 | 33 | 77 | 139 |
| AMvalley01 | 120-150 m | 184 | 43 | 132 | 286 | 539 | 48 | 165 | 396 | 709 |
| AMvalley01 | 150 m and more | 13 | 89 | 163 | 318 | 689 | 109 | 327 | 760 | 1368 |
| AMtown02 | below 60 m | 28 | 5 | 24 | 59 | 94 | 5 | 21 | 47 | 64 |
| AMtown02 | 60-90 m | 209 | 70 | 170 | 316 | 506 | 46 | 135 | 319 | 584 |
| AMtown02 | 90-120 m | 3 | 97 | 224 | 472 | 668 | 64 | 189 | 472 | 827 |
| AMtown01 tune | 60-90 m | 204 | 63 | 155 | 296 | 472 | 39 | 128 | 298 | 549 |

- **The valley needs about 30,000 Harris corners per km2 for the evidence that the town has at 12,000.** Town at
  12,000: 63-64 above chance (45 with the code at 1/64, chance 0.00). Valley at 12,000: 20 (17); at 30,000: 79 (70
  with the code, chance 0.7); at 60,000: 169 (169, chance 2.8).
- The chance level grows faster on the valley (55 at 30,000 against 24 on the town): its corners are less specific
  (fields, slopes), and the code matters more there (with the code at 1/64 the chance falls from 55 to 0.7).
- The evidence grows almost linearly with the density on every flight and every band from 60 m up.
- **SuperPoint key points do not help the valley:** 54 above chance at 30,000 against 79 for Harris (127 against
  169 at 60,000). On the town they are close to Harris (546 against 479 at 100,000). Harris stays.
- Below 60 m above ground nothing is repeated on the valley at any density (0-12 above chance); see 10.5.

### 10.2 S2: the vote with denser corners and the 8-byte code (`scripts/aerial/ds_r3_s2.sh`; runs `pieces_runs/ds-r3-<seq>-<k>k-h<half>`, per-query tables `results/ds-r3-<seq>-<k>k-h<half>-queries.csv`)

Variant: the d12f8 vote of section 4 with the Harris corners of S1 (12,000 or 30,000 per km2) as triple corners and
as count corners, the 8-byte binary code (64 sign bits) in the vote test (1/8, rule min) and in the code count
(1/64, AMtown01 thresholds), the list ordered by the code count, and the decision rule of 10.3 (per-query tail rule,
p = 1e-7). Maps: the 625 km2 square of +-12.5 km around the map centre (it holds all three flights: the valley lies
5.4-6.2 km east and 2.4-2.9 km north of the centre) and the 2,460 km2 map of section 8 (+-24.8 km). Control = the
pieces that do not meet the flight (`ds_devio.flight_pieces`), as in section 8.

Map build (this machine; products in `desc/r3/amtown/`):

| Map | Front-end (corner chunks) | Pieces (triples) | Codes (GPU) | Corners and directions | Triples | Codes | Map per km2 |
|---|---|---|---|---|---|---|---|
| 12,000 per km2, 625 km2 | chunks of the 2,460 km2 map | 169 s | 133 s | 7.3 M, 168 MB | 3.2 GB | 59 MB | 5.5 MB |
| 30,000 per km2, 625 km2 | 35 min, 6 processes (1,060 km2/h) | 275 s | 184 s | 18.5 M, 423 MB | 4.3 GB | 148 MB | 7.8 MB |
| 30,000 per km2, 2,460 km2 | + 50 min for the rest, 12 processes (2,050 km2/h) | 731 s (6.2 GB) | 423 s | 72.4 M, 1.65 GB | 17 GB | 579 MB | 7.8 MB |

Vote and decision. Candidates: median per query, summed over the pieces. Time: median wall time per query with 2-3
jobs on the GPU at the same time (not exclusive). Decision: found / near / wrong place / control answers.

| Map | Flight | Corners per km2 | Lookup candidates | After the direction test | Voting candidates | Time per query | True place in the list | First (tail / code count) | One view | Causal |
|---|---|---|---|---|---|---|---|---|---|---|
| 625 km2 | AMtown01 tune | 12,000 | 1.49 G | 256 M | 0.50 M | 4.1 s | 203 | 172 / 203 | 161 / 1 / 0 / 0 | 184 / 1 / 0 / 0 |
| 625 km2 | AMtown01 tune | 30,000 | 5.35 G | 791 M | 1.64 M | 12.6 s | 203 | 133 / 202 | 200 / 1 / 0 / 0 | 200 / 1 / 0 / 0 |
| 625 km2 | AMtown02 | 12,000 | 1.50 G | 233 M | 0.56 M | 3.8 s | 220 | 150 / 213 | 163 / 0 / 0 / 0 | 202 / 1 / 0 / 0 |
| 625 km2 | AMtown02 | 30,000 | 5.27 G | 733 M | 1.96 M | 11.8 s | 214 | 108 / 213 | 183 / 2 / 0 / 0 | 205 / 2 / 0 / 0 |
| 625 km2 | AMvalley01 | 12,000 | 0.25 G | 41 M | 0.24 M | 2.6 s | 161 | 6 / 140 | 70 / 0 / 0 / 0 | 82 / 0 / 0 / 0 |
| 625 km2 | AMvalley01 | 30,000 | 0.87 G | 118 M | 0.95 M | 7.4 s | 143 | 4 / 136 | 108 / 9 / 0 / 0 | 112 / 9 / 0 / 0 |
| **2,460 km2** | **AMtown01 tune** | 30,000 | 20.4 G | 3.24 G | 8.7 M | 38.9 s | 203 | 74 / 202 | **185 / 1 / 0 / 0** | **193 / 1 / 0 / 0** |
| **2,460 km2** | **AMtown02** | 30,000 | 20.1 G | 2.98 G | 10.4 M | 36.0 s | 215 | 68 / 212 | **169 / 0 / 0 / 0** | **199 / 0 / 0 / 0** |
| **2,460 km2** | **AMvalley01** | 30,000 | 3.30 G | 0.46 G | 3.8 M | 12.0 s | 132 | 0 / 128 | **98 / 6 / 0 / 0** | **103 / 7 / 0 / 0** |

Against the frozen run of section 8 and the learned baseline (causal found; 2,460 km2):

| Flight | Frozen d12f8 (32-byte code, fixed threshold 74.75) | Frozen d12f8 with the per-query rule 1e-7 | **30,000 corners, 8-byte code, per-query rule 1e-7** | Learned baseline (docs/aerial_dev.md) |
|---|---|---|---|---|
| AMtown01 tune (204) | 184 / 1 / 0 / 0 | 176 / 1 / 0 / 0 | **193 / 1 / 0 / 0** | 178 |
| AMtown02 (240) | 195 / 0 / 0 / 1 | 188 / 0 / 0 / 0 | **199 / 0 / 0 / 0** | 192 |
| AMvalley01 (405) | 59 / 0 / 1 / 1 | 49 / 0 / 0 / 0 | **103 / 7 / 0 / 0** | 320 (at 100 tiles) |

AMvalley01 at 2,460 km2 per band (30,000 corners; true place in the best 300 / first / causal found): below 60 m
2 / 0 / 0 of 46; 60-90 m 13 / 12 / 11 of 45; 90-120 m 23 / 22 / 10 of 117; 120-150 m 85 / 85 / 73 of 184; 150 m and
more 9 / 9 / 9 of 13.

- **30,000 corners per km2 raise the answers on every flight**, with 0 wrong and 0 control answers: at 2,460 km2 the
  valley finds 103 (frozen variant 59 with 1 wrong and 1 control answer), AMtown02 199 (195), the tune part 193
  (184). The towns are above the learned baseline (199 against 192, 193 against 178); the valley stays far below it
  (103 against 320).
- The gain comes from the code count: once the true place is in the list it is first (valley 128 of 132) and clears
  the per-query rule more often (S1: 3.5 times the evidence of 12,000).
- **The vote itself does not gain on the valley:** at 625 km2 the true place is in the list for 143 queries at
  30,000 against 161 at 12,000; at 2,460 km2 for 132. In the tail order it is almost never first (0-6). The denser
  triples give more chance bins, and the 512 bins per piece hold the true bin less often. The valley's limit is now
  the list (132 of 405; 46 queries are below 60 m, 10.5; 90-120 m: 23 of 117).
- 6-9 near answers on the valley at 30,000 (2-15 m from the truth; 0 at 12,000): the denser count set lets a pose a
  few metres off collect almost the same count. They are not wrong places.
- **Candidates and time:** 30,000 gives 3.5 times the lookup candidates of 12,000 (5.3 G per query on the town at
  625 km2, 20 G at 2,460 km2); the direction test keeps 15% and the code test (all three corners at 1/8) 0.2-0.3% of
  those. The time per query is about 3 times that of 12,000 and grows linearly with the map: 36-39 s per query on
  the town at 2,460 km2 with two jobs on the GPU (about 20 s alone, estimate), 12 s on the valley. This is the cost
  of the density; see 10.4.

### 10.3 S3: decision rules without truth and without a control flight (`scripts/aerial/ds_r3_s3.sh`, `ds_r3_rules.py`, `results/ds-r3-rules.csv`)

The rules, on the lists of each run (no truth, no other flight):
- (a) local code thresholds: the threshold of 1/64 of the code count from chance pairs of the query itself at 40
  random poses (random heading and position) in the 5 km piece of each hypothesis; the tail of the count uses the
  realised share. Map and query only; the code test in the vote (1/8) keeps the AMtown01 value.
- (b) per-query tail rule: the first hypothesis is accepted (one view) if its score is beyond the tail of level p
  fitted on the rest of its own list (the other hypotheses of the best 300 more than 50 m from the first;
  exponential tail above their 0.9 quantile; threshold u + beta ln(0.1 n / p)). The control lists get their
  thresholds from themselves in the same way.
- (c) both.
The causal rule = one view, or two views with an earlier partner (the two-view part uses no threshold).

On the frozen 2,460 km2 runs of section 8 (d12f8, 32-byte code; found / near / wrong place / control answers):

| Rule | AMtown01 tune: one view | causal | AMtown02: one view | causal | AMvalley01: one view | causal |
|---|---|---|---|---|---|---|
| today: fixed threshold 74.75 (AMtown01 tune and control) | 170 / 1 / 0 / 0 | 184 / 1 / 0 / 0 | 169 / 0 / 0 / 1 | 195 / 0 / 0 / 1 | 53 / 0 / 1 / 1 | 59 / 0 / 1 / 1 |
| (a) local code thresholds, threshold 74.75 | 170 / 1 / 0 / 0 | 184 / 1 / 0 / 0 | 169 / 0 / 0 / 1 | 195 / 0 / 0 / 1 | 52 / 0 / 2 / 1 | 58 / 0 / 2 / 1 |
| (b) per-query tail, p = 1e-3 | 194 / 1 / 0 / 1 | 198 / 1 / 0 / 1 | 190 / 0 / 0 / 0 | 201 / 0 / 0 / 0 | 82 / 0 / 2 / 2 | 84 / 0 / 2 / 2 |
| (b) p = 1e-5 | 168 / 1 / 0 / 0 | 186 / 1 / 0 / 0 | 167 / 0 / 0 / 0 | 195 / 0 / 0 / 0 | 62 / 0 / 0 / 0 | 70 / 0 / 0 / 0 |
| **(b) p = 1e-7** | 146 / 1 / 0 / 0 | 176 / 1 / 0 / 0 | 146 / 0 / 0 / 0 | 188 / 0 / 0 / 0 | 37 / 0 / 0 / 0 | 49 / 0 / 0 / 0 |
| (c) local + per-query, p = 1e-3 | 194 / 1 / 0 / 2 | 198 / 1 / 0 / 2 | 190 / 0 / 0 / 0 | 201 / 0 / 0 / 0 | 86 / 0 / 0 / 5 | 87 / 0 / 0 / 5 |
| (c) p = 1e-5 | 168 / 1 / 0 / 0 | 186 / 1 / 0 / 0 | 167 / 0 / 0 / 0 | 195 / 0 / 0 / 0 | 70 / 0 / 0 / 0 | 75 / 0 / 0 / 0 |

Rule (b) on every run of this round (causal found, and in brackets wrong + control answers):

| Run | p = 1e-5 | p = 1e-6 | **p = 1e-7** | p = 1e-8 |
|---|---|---|---|---|
| frozen d12f8, 2,460 km2: tune / AMtown02 / AMvalley01 | 186 (0) / 195 (0) / 70 (0) | 183 (0) / 191 (0) / 57 (0) | 176 (0) / 188 (0) / 49 (0) | 165 (0) / 188 (0) / 41 (0) |
| 12,000 + 8-byte code, 625 km2 | 193 (0) / 204 (0) / 98 (0) | 187 (0) / 203 (0) / 89 (0) | 184 (0) / 202 (0) / 82 (0) | 182 (0) / 198 (0) / 73 (0) |
| 30,000 + 8-byte code, 625 km2 | 201 (0) / 209 (0) / 122 (**2**) | 201 (0) / 208 (0) / 118 (0) | 200 (0) / 205 (0) / 112 (0) | 199 (0) / 203 (0) / 105 (0) |
| 30,000 + 8-byte code, 2,460 km2 | 201 (0) / 202 (0) / 107 (0) | 197 (0) / 200 (0) / 105 (0) | 193 (0) / 199 (0) / 103 (0) | 188 (0) / 198 (0) / 98 (0) |

- **The per-query tail rule removes the dependence on the town.** It needs no truth and no control flight, and its
  threshold follows the score level of each list. The fixed town threshold does not fit the valley's score level
  (1 wrong and 1 control answer, and fewer found than the per-query rule at 1e-5).
- The nominal level is not calibrated: at p = 1e-3 the rule gives 0-10 control answers per run (expected about
  0.2-0.4); the fitted exponential tail is lighter than the real one (the hypotheses of a list are not independent).
  p = 1e-5 fails once (valley, 30,000, 625 km2: 1 wrong, 1 control answer); 1e-6 is the first level with 0 wrong and
  0 control answers on all 12 runs; **1e-7 keeps one decade of margin** and costs 2-8 answers per run.
- The local code thresholds (a, c) add answers at 12,000 (valley +5 to +7) but give 1 wrong answer on the valley at
  30,000 and 2,460 km2 that no level removes, and they cost 1.4 s per query on the processor. Not recommended.
- **Recommended frozen rule: (b), the per-query tail rule at p = 1e-7 on the code-count score, with the AMtown01
  code thresholds;** causal = that one-view rule or the two-view agreement with an earlier partner. On all three
  flights and all variants of this round: 0 wrong and 0 control answers. The level is chosen on these flights; the
  next frozen test (HKisland01, HKisland_GNSS01, even VPAIR segments) must confirm it.

### 10.4 S4: code bits in the lookup key (estimate only; not built)

The time is dominated by candidates that the code rejects: at 30,000 the lookup returns 5.3 G candidates per query
(town, 625 km2; 20 G at 2,460 km2), the direction test keeps 15% and the code test 0.2-0.3% of those. But a code bit in the key cannot keep
the results equal:
- A bit in the key keeps a triple only if that bit agrees for all three corners. True pairs agree on a sign bit with
  a probability of about (1 + cos) / 2; the 1/8 threshold of the true pairs lies at a cosine of only 0.16 (85% of
  the true pairs above it), so the agreement of a true pair is well below 1. With one bit per corner a chance triple
  passes with 1/8, a true triple with (agreement)^3, roughly 0.3-0.5: the vote loses half or more of its true votes.
- Probing the neighbouring keys (one flipped bit per corner) to keep the true triples multiplies the lookups by 4-8
  and gives back most of the saving.
- The ceiling from the timing of 8.4: the lookup and the direction test are 1.27 s of 1.84 s at 12,000; a key that
  removes 7 of 8 candidates before they are written saves the output part of the lookup and 7/8 of the direction
  test, about 40% of the time, still not half; the scan of the grid cells stays.
Estimate: less than half of the time at equal results, so S4 is not built.

### 10.5 S5: why the low flight heights fail (no new experiment)

AMvalley01 per band (S1 tables; footprint = the valid area of the levelled 0.25 m image at the true height):

| Band | Queries | Median height | Footprint (km2) | Corners per image, 12,000 / 100,000 | Repeated / chance at 12,000 | at 100,000 |
|---|---|---|---|---|---|---|
| below 60 m | 46 | 40 m | 0.0037 | 45 / 374 | 1.5 / 1.4 | 65 / 56 |
| 60-90 m | 45 | 83 m | 0.0157 | 188 / 1,566 | 15 / 5.5 | 317 / 229 |
| 90-120 m | 117 | 106 m | 0.0251 | 301 / 2,512 | 20 / 8.4 | 519 / 370 |
| 120-150 m | 184 | 134 m | 0.0385 | 462 / 3,847 | 57 / 13.2 | 1,107 / 575 |
| 150 m and more | 13 | 155 m | 0.0542 | 650 / 5,418 | 106 / 16.6 | 1,478 / 814 |

- **Footprint:** at 40 m the image covers about 60 x 60 m (0.0037 km2), 10 times less than at 134 m; at the same
  density it holds 10 times fewer corners (45 against 462 at 12,000 per km2). Even at 100,000 per km2 it has fewer
  corners than a 134 m image at 12,000.
- **Repeatability falls with the height:** repeated share at 12,000: 3% below 60 m (equal to chance), 8% at 60-90 m,
  12% at 120-150 m, 16% above 150 m. At 100,000 below 60 m: 65 repeated against 56 by chance (+9).
- **Relief (estimate):** the levelled image assumes flat ground at the measured height. A height difference dh in
  the footprint changes the local scale by dh / height: 5 m of relief at 40 m gives 12%, 3.7 m of error at 30 m from
  the image centre, more than the 2 m radius of every test; at 134 m the same relief gives 1.1 m. On the valley
  (slopes) a 60 m footprint easily holds 5 m; on the flat town the low images still give 5-24 above chance (AMtown02
  below 60 m, 28 queries).
- **Resolution and parallax:** at 40 m the drone sees the ground at a few cm and every tree, bush and wall in
  perspective (parallax = object height x distance from the nadir / flight height, 3 m for a 4 m object 30 m off
  the nadir at 40 m); after resampling to 0.25 m (corners) and 0.5 m (code) the corners lie on objects that the
  satellite tile (about 0.25 m, seen from above) shows differently. The learned baseline fails there too, so it is not specific
  to corners.
- Consequence: below about 60 m above ground (valley) a single image does not carry enough repeatable ground
  structure; such queries need a longer stretch of the flight (a mosaic of several images, as the two-view rule
  partly does) or a relief model in the levelling.

### 10.6 Summary, caveats, files

- Best variant per flight (all three the same, frozen: 30,000 Harris corners per km2 as triple and count corners,
  8-byte binary code in the vote and the count, per-query tail rule at 1e-7), causal found at 2,460 km2: AMtown01 tune
  193, AMtown02 199, AMvalley01 103; 0 wrong, 0 control answers. Learned baseline: 178, 192, 320.
- The plot `fig/desc/r3_found_density.png`: causal found against the corner density at 625 km2 per flight (rule
  1e-7), the learned baseline as dashed lines.
- Caveats: the level 1e-7 and the density are chosen on these three flights (allowed in this round); the times are
  wall times with 2-3 jobs on the GPU, not exclusive; the valley's remaining limit is the vote (true place in the list
  132 of 405) and the low flight heights (10.5), not the decision; at 2,460 km2 the 30,000 variant costs about 20 s
  per query on the town (estimate alone on the GPU) and 19 GB of map (7.8 MB per km2), against about 7.5 s (section 8.4,
  linear scaling) and 5.5 MB per km2 for 12,000.
- Per-query tables: `results/ds-r3-density-<seq>.csv` (S1), `results/ds-r3-<seq>-<k>k-h<half>-queries.csv` (S2),
  `results/ds-r3-<run>-queries.csv` for the frozen runs with rule (b) (`<seq>-d12f8`, `chk-tune-d12f8`) and rule (c)
  (`...-loc`), `results/ds-r3-rules.csv` (every rule and level).

## 11. Round 4, part A: frozen test on HKisland01, HKisland_GNSS01 and the even VPAIR segments

### 11.1 Pre-registration (written and committed before the first query of these flights is described or run by this agent)

Variant (the best of round 3, frozen; nothing is fitted on these flights or maps):
- Corners: Harris at 30,000 per km2 (`harris05_d30k_ow4`: the settings of `harris05_d12k_ow4` with radius NMS 1.0 m;
  o4 direction, window 4 m), the same set as triple corners and as count corners, in the map and in the query.
- Engine: `configs/aerial/standard/single.toml` (triples, 8 map and 12 query neighbours, query cap 4,096), pieces of
  5 km with 200 m overlap, 512 bins per piece, stable order, map directions per piece, `--no-terms`.
- Code: 8 bytes (64 sign bits of the PCA of the AMtown01 map descriptors; SuperPoint dense at 0.5 m; query on 12
  heading banks), AMtown01 thresholds: vote test at 1/8 (cosine 0.15625, every corner pair of a triple), code count at
  1/64 (cosine 0.28125, tail with the chance share 0.0128).
- List: the best 1,000 of the merged pieces, ordered by the code-count tail.
- One view: the per-query tail rule at p = 1e-7 (exponential tail above the 0.9 quantile of the other hypotheses of
  the best 300 more than 50 m from the first). Causal: one view, or the two-view agreement with an earlier partner
  (`ni_decide`, as in rounds 2-3; VPAIR: one flight block per even segment).

Maps (the same boxes as the old-variant runs of `docs/aerial_dev.md` section 11, built from tiles only with the map
tools for the 30,000 detector, in this study's own folders `desc/r3/<area>/`):
- `hkisland`: square of half width 11,000 m around the fetch centre (484 km2, 25 pieces; open sea has no corners).
- `vpair`: the fixed box (1,018 km2, 48 pieces), map points with the stored shift of the even segments.

Queries: the frozen front-end caches of the devrun agent (`data/work/demos/aerial_dev/cache/<flight>/`, levelled
0.25 m images, height above ground as there); the 30,000 corners and the codes are computed on these images with the
settings above. VPAIR (300-400 m above ground, images upsampled to 0.25 m): a footprint of about 0.08 km2 gives about
2,400 corners per query at 30,000 per km2 (AMtown01: 434), and the cap of 4,096 query triples keeps a much smaller
share of the query's triples than on AMtown. Nothing is changed for that.

Control and truth as `docs/aerial_dev.md` section 11: the map without the pieces whose landmark box (core + 400 m)
meets the flight box (HKisland: camera positions +- 150 m) or, for VPAIR, each query's camera +- 400 m (per query);
evaluation offsets of the devrun agent (`oracle/<flight>_offset.json`; VPAIR none). Labels: found within 10 m and 5
deg; wrong place beyond 50 m (`sq_eval`); near between. Main number: HKisland causal; VPAIR one view (the motion chain
breaks in segments 2, 6 and 10, `docs/aerial_dev.md` section 12).

Runs: one per flight (HKisland01 212 queries, HKisland_GNSS01 211, VPAIR even segments 156); a re-run only after a
technical fault, reported. Reported: true place in the list and first; one view and causal (found / near / wrong / no
answer); control answers; beside them the old variant (found 0, 0, 23) and the learned baseline at K = 100 (95, 113,
85); the per-query overlap with the baseline (`results/dv-<flight>-perquery.csv` of the devrun agent); HKisland by
land share band, VPAIR per segment; time per query. Locked and not opened: every HKairport run, AMtown03,
AMvalley02, AMvalley03, HKisland02, HKisland03, HKisland_GNSS02, HKisland_GNSS03, HKisland_GNSS_Evening, the odd VPAIR
segments, the AMtown01 held-out part.

### 11.2 Results (one run per flight, 2026-11-27/28; `scripts/aerial/ds_r4_a.sh`, `ds_r4_report.py`; per-query tables `results/ds-r4-<flight>-queries.csv`, `results/ds-r4-summary.csv`, `results/ds-r4-bands.csv`)

Technical faults, reported exactly:
1. HKisland01 and HKisland_GNSS01: the votes stopped on GPU memory at the cap of 8 GB per job (three jobs at the same
   time); resumed with 13 GB from the finished pieces. No setting changed.
2. VPAIR: the vote stopped at an engine limit: the verification kernel `group_solve3` takes at most 2,144 query
   corners (shared memory), and the frozen front-end gives a median of 2,671 corners per VPAIR image at 30,000 per
   km2. **Deviation forced by the limit (post hoc):** the query corners of an image are capped at 2,144, the strongest
   by the detector's own selection (the same detector, its density scaled down for that image; median 2,101 corners
   per image after the cap). The map is unchanged. No other setting changed.
3. HKisland01: the evaluation chain stopped on a race (the two HKisland chains wrote the same cache file of the map
   directions at the same time); run again, no change.

Found / near / wrong place (beyond 50 m) / no answer; control = answers on the not-in-map control:

| | **HKisland01** | **HKisland_GNSS01** | **VPAIR even segments** |
|---|---|---|---|
| Queries; map | 212; hkisland 484 km2 | 211; hkisland 484 km2 | 156; vpair 1,018 km2 |
| True place in the list (best 1,000) / best 300 / first (code count) | 20 / 19 / 13 | 6 / 6 / 4 | 30 / 30 / 28 |
| One view | 4 / 0 / 0 / 208 | 1 / 0 / **1** / 209 | **22 / 0 / 0 / 134 (main)** |
| Causal | **4 / 0 / 0 / 208 (main)** | **1 / 0 / 1 / 209 (main)** | 25 / 0 / 0 / 131 |
| Control answers (one view, causal) | 0, 0 | **1, 1** | 0, 0 |
| Old variant (devrun), main rule | 0 found | 0 found | 23 found |
| Learned baseline K = 100 (devrun) | 95 found | 113 found | 85 found |
| Overlap with the baseline: both / baseline only / ours only / neither | 4 / 91 / 0 / 117 | 1 / 112 / 0 / 98 | 20 / 65 / 2 / 69 |
| Lookup candidates / voting candidates per query (median) | 5.3 G / 2.8 M | 4.8 G / 2.4 M | 0.20 G / 0.42 M |
| Time per query (median, engine, 2-3 jobs on the GPU) | 7.9 s | 7.9 s | 3.6 s |

Bands (queries; ours, main rule; baseline K = 100; ours true in the best 300):
- HKisland01 by land share: below 0.25: 5; 0; 0; 0 - 0.25-0.5: 54; 2; 36; 7 - 0.5-0.75: 152; 2; 59; 12 - 0.75 and
  more: 1; 0; 0; 0.
- HKisland_GNSS01: below 0.25: 4; 0; 0; 0 - 0.25-0.5: 61; 0; 35; 1 - 0.5-0.75: 146; 1; 78; 5.
- VPAIR per even segment: 0: 25; 3; 21; 8 - 2: 29; 6; 24; 7 - 4: 27; 0; 2; 0 - 6: 30; 9; 23; 9 - 8: 28; 2; 8; 3 -
  10: 17; 2; 7; 3.

- **The frozen rule fails once:** HKisland_GNSS01 frame 242 is answered 9.8 km from the truth with p* = 2e-12, and the
  same query is answered on the control (p* = 4e-12): one strong chance hypothesis that clears every level down to
  1e-11. The per-query tail rule does not hold on this flight; 0 wrong / 0 control is not met.
- **The vote is the limit on all three flights:** the true place reaches the list for 20, 6 and 30 queries. When it
  does, the code count puts it first (13 of 19, 4 of 6, 28 of 30).
- HKisland: 4 and 1 found against 0 and 0 for the old variant; the baseline finds 95 and 113. VPAIR: 22 (one view)
  against 23 for the old variant; the corner cap and the query-triple cap (4,096 of about 2,100 corners) leave
  little of each image to the vote; segments 4 and 8 give almost nothing to either method.

## 12. Round 4, part B: pairs for the valley? (AMtown01 tune, AMtown02, AMvalley01; after part A was committed)

### 12.1 B1: true tuples against chance candidates (ORACLE; `scripts/aerial/ds_r4_b1.py`, `ds_r4_b1_table.py`, `ds_r4_b.sh b1`; per query `results/ds-r4-b1-<seq>-<k>k.csv`, summary `results/ds-r4-b1-summary.csv`)

True tuples (all queries): query tuples by the engine's rule (`core.levels.anchor_triples` / `anchor_pairs`: each
corner with its 12 nearest within 80 m, span 10-150 m; triples capped at the 4,096 of largest span, as the engine)
whose corners all repeat (map corner within 2 m at the true pose, direction within 10 deg) and whose map counterpart
is a map tuple by the same rule with the map's 8 nearest (today) or 16 nearest (looser rule); with the 8-byte code at
1/8 and 1/64 on every corner. Chance (every 10th query): the candidates of the query tuples in a 1 km2 map window 1.5
km from the truth that pass the key (triple sides within 2.5 m; pair distance within 2.5 m, both orders), the
direction test and the code test; times 625 for the 625 km2 map. Check against the measured vote (section 10.2,
30,000, triples): measured 118-791 M after the direction test and 0.95-1.96 M voting candidates; this count 283-1,965
M and 1.24-3.87 M (1.3-2.4 times higher: L-infinity sides, every orientation).

Medians per query (share of queries with at least 3 true tuples):

| Corners per km2 | Flight | Corners / repeated | Tuples (map neighbours) | True | True, code 1/8 | True, code 1/64 | Chance at 625 km2: direction / 1/8 / 1/64 | True per million chance (1/8) |
|---|---|---|---|---|---|---|---|---|
| 12,000 | AMtown01 tune | 174 / 59 | triples (8) | 56 (0.97) | 46 (0.95) | 25 (0.92) | 848 M / 1.12 M / 11.9 k | 41.7 |
| 12,000 | AMtown01 tune | | pairs (8) | 23 (1.00) | 20 (0.98) | 11 (0.94) | 396 M / 2.79 M / 49.4 k | 7.0 |
| 12,000 | AMtown02 | 174 / 59 | triples (8) | 48 (0.93) | 40 (0.91) | 26 (0.86) | 794 M / 1.43 M / 30.0 k | 27.7 |
| 12,000 | AMtown02 | | pairs (8) | 22 (0.88) | 18 (0.86) | 11 (0.81) | 374 M / 2.73 M / 71.2 k | 6.4 |
| 12,000 | **AMvalley01** | 367 / 34 | **triples (8)** | **0 (0.17)** | 0 (0.15) | 0 (0.12) | 121 M / 0.35 M / 4.4 k | 0.0 |
| 12,000 | **AMvalley01** | | **pairs (8)** | **4 (0.54)** | 2 (0.47) | 1 (0.42) | 796 M / 10.57 M / 349 k | 0.2 |
| 12,000 | AMvalley01 | | triples (16) | 1 (0.40) | 0 (0.36) | 0 (0.29) | 839 M / 2.25 M / 19.4 k | 0.0 |
| 12,000 | AMvalley01 | | pairs (16) | 7 (0.69) | 5 (0.59) | 3 (0.53) | 2,057 M / 25.0 M / 711 k | 0.2 |
| 30,000 | AMtown01 tune | 434 / 165 | triples (8) | 31 (0.98) | 26 (0.95) | 13 (0.90) | 1,965 M / 3.08 M / 33.8 k | 8.3 |
| 30,000 | AMtown01 tune | | pairs (8) | 5 (0.69) | 3 (0.59) | 2 (0.43) | 369 M / 3.17 M / 59.4 k | 0.9 |
| 30,000 | AMtown02 | 434 / 168 | triples (8) | 31 (0.90) | 25 (0.88) | 14 (0.80) | 1,634 M / 3.87 M / 115 k | 6.5 |
| 30,000 | AMtown02 | | pairs (8) | 5 (0.70) | 4 (0.63) | 2 (0.49) | 333 M / 3.68 M / 99.1 k | 1.1 |
| 30,000 | **AMvalley01** | 918 / 136 | **triples (8)** | **0 (0.19)** | 0 (0.18) | 0 (0.15) | 283 M / 1.24 M / 20.0 k | 0.0 |
| 30,000 | **AMvalley01** | | **pairs (8)** | **2 (0.47)** | 2 (0.42) | 1 (0.36) | 766 M / 12.8 M / 498 k | 0.2 |
| 30,000 | AMvalley01 | | triples (16) | 3 (0.54) | 2 (0.48) | 1 (0.40) | 3,102 M / 10.7 M / 173 k | 0.2 |
| 30,000 | AMvalley01 | | pairs (16) | 8 (0.72) | 5 (0.62) | 3 (0.56) | 4,095 M / 61.3 M / 1,967 k | 0.1 |

**Verdict: no.** The lead's hypothesis holds for triples: on the valley the median query has 0 true triples (at least
3 in only 17-19% of the queries) against 31-56 on the town. Pairs and looser neighbour rules raise the true tuples
(median 2-8; at least 3 in 42-72% of the queries), but the chance candidates grow faster: pairs have 10-30 times the
chance of triples after the code at 1/8 (10.6-12.8 M against 0.35-1.24 M at 625 km2), and 16 neighbours multiply
the chance by 2-9. The true votes per chance vote stay at 0.1-0.2 per million on the valley for every rule, 30-400 times
below the town's triples (6.5-42). A pair vote would add many chance bins for every true vote it gains; B2 is not
run.

What else limits the vote on the valley:
- **The repeat share, not the tuple size.** On the valley 9-15% of the corners repeat (34 of 367 at 12,000; 136 of
  918 at 30,000); on the town 34-39% (59 of 174; 165 of 434). A tuple needs all its corners repeated among near
  neighbours: about p squared = 1-2% of the neighbour pairs and p cubed = 0.1-0.3% of the neighbour triples on the
  valley, against 12-15% and 4-6% on the town. The chance level of any tuple rule is set by all corners, 85-91% of
  which have no partner on the valley; more tuples per corner therefore add chance faster than true votes.
- The S1 evidence (79 corners above chance per image at 30,000) is spread over the image: it is enough for the count
  at a given pose (the decision works once the true place is in the list), not for local tuples in the vote.
- What would help is a higher repeat share of the corners that form the tuples: a corner detector or scale that
  repeats on fields and slopes (relief, section 10.5), or tuples made only from the most repeatable corners (by a
  learned repeatability score or the code's agreement), with the dense set kept for the count. Not tried in this
  round.

### 12.2 B3: time per query with the exact speed options

The best variant (30,000 corners, 8-byte code) ran with `--no-terms` (no decision terms, no chance table) and without
`--shared-query`. Scaled from the exclusive stage times of section 8.4 (12,000 corners, 625 km2) by the candidates
and pieces of the 2,460 km2 runs (town: 20.4 G lookup candidates per query, 12.4 times those of 8.4; 100 pieces): the
lookup about 9.7 s, the direction and code test about 6.1 s, the query side 1.3 s, the verification 1.3 s, the
dense count 0.8 s, the choice of bins 0.2 s; about 19 s per query alone on the GPU (measured: 36-39 s with two jobs
on the GPU). `--shared-query` removes most of the query side (1.3 s to about 0.05 s; exact, section 9 of
`docs/sat_scaling.md`), so about 18 s per query; `--no-terms` is already in. **The lookup and the direction test
dominate (about 87% of the time)**: the time scales with the 20 G lookup candidates per query, of which the code
keeps 0.3%. Only fewer candidates help (smaller neighbourhoods, a code in the key with its losses (section 10.4),
fewer bins or pieces); the valley needs about a third of the town's time (3.3 G candidates per query).

## 13. Round 5: would a vote from single corners work? (ORACLE count; `scripts/aerial/ds_r5_single.py`, `ds_r5.sh`; `results/ds-r5-single.csv`)

Each query corner matched to every map corner of the box whose 8-byte code is within a Hamming threshold; the o4
direction gives 4 headings per pair, each with its rotation bank; one vote per match in a pose bin of 5 m and 10 deg.
Thresholds from random pairs of the AMtown01 tune part: Hamming <= 23 / 21 / 19 for 1/64 / 1/256 / 1/1024 (each
flight's own chance share in the table). True votes: query corners with a map corner within 2 m at the true pose
(direction within 10 deg) whose code (bank of the true heading) passes. Chance: query corners x map corners x 4 x share
over the bins of the occupied map area (100 m cells with a corner) x 36 headings; best chance bin = the smallest k with
bins x P(Poisson >= k) < 0.5. Medians per query; level 1/1024 (1/64 and 1/256 in the CSV):

| Flight | Corners per km2; map | Chance share here | True votes | Chance votes per bin | Best chance bin | Queries with true votes above it | Code matches per query |
|---|---|---|---|---|---|---|---|
| AMtown01 tune | 12,000; 625 km2 | 0.0006 | 25 | 0.003 | 4 | 0.99 | 3.1 M |
| AMtown02 | 12,000; 625 km2 | 0.0007 | 26 | 0.004 | 4 | 0.91 | 3.7 M |
| AMvalley01 | 12,000; 625 km2 | 0.0021 | 13 | 0.025 | 5 | 0.68 | 22 M |
| AMtown01 tune | 30,000; 2,460 km2 | 0.0008 | 63 | 0.029 | 6 | 1.00 | 104 M |
| AMtown02 | 30,000; 2,460 km2 | 0.0010 | 69 | 0.034 | 6 | 0.96 | 121 M |
| AMvalley01 | 30,000; 2,460 km2 | 0.0023 | 47 | 0.175 | 8 | 0.80 | 622 M |
| HKisland01 | 30,000; hkisland (306 km2 of land) | 0.0014 | 9 | 0.061 | 6 | 0.53 | 27 M |
| HKisland_GNSS01 | 30,000; hkisland | 0.0015 | 14 | 0.065 | 6 | 0.68 | 28 M |
| VPAIR even | 30,000 (cap 2,144); 1,018 km2 | 0.0018 | 107 | 0.305 | 9 | 0.87 | 448 M |

- By this count single corners would put the true bin above the best chance bin for 53-80% of the queries on the
  valley and HKisland (today's vote: the true place in the list for 33%, 9% and 3%) and for 87-100% elsewhere.
- The count is optimistic: round 1 of the scaling study found chance votes clumped (structures repeat), so the best
  chance bin is higher than the Poisson number; true votes are counted per matched corner, but a heading error of 5
  deg moves a corner 50 m from the centre by 4.4 m, so they spread over neighbouring bins; the chance share on new
  ground is 2-4 times the town's at the same Hamming threshold.
- Cost: 3 M to 0.6 G code matches per query after the threshold, 1.3 to 2.7 x 10^11 code comparisons per query
  at 2,460 km2 without an index; a Hamming index (multi-index hashing of the 64 bits) is needed, which is the usual
  feature-lookup design.

## 14. Round 6: feature-based tuple selection (part T) and the vote from single corners (part S)

### 14.1 Part T: tuple selection by corner features (ORACLE as section 12.1; `scripts/aerial/ds_r6_t.py`, `ds_r6_t_table.py`, `ds_r4_b.sh t`; per query `results/ds-r6-t-<flight>.csv`, summary `results/ds-r6-t-summary.csv`)

30,000 corners per km2. The same rule on the map and the query side, from the corner's own data (query codes of the
bank of the true heading). T0 nearest neighbours (map 8, query 12); T1-R the k nearest in Hamming distance among the
corners within R m; T2-30 the k farthest; T3 only the rarest 30% of codes (fewest of 4,096 sampled map codes within
Hamming 19), then nearest; T4 only the strongest 30% by Harris strength, then nearest; T6 = T4, then T1-30. T5 (the
self-test of repeatability) was not done. Chance on every 20th query; the ratio to T0 uses the means (the median of
the true tuples is 0 for most rules on the valley, HKisland and VPAIR).

| Flight | Tuples | Rule | Selected corners (repeat share) | True, code 1/8 (share >= 3) | Chance at 625 km2 | True per million chance (median; mean) | Mean ratio to T0 |
|---|---|---|---|---|---|---|---|
| AMvalley01 | triples | T0 | 918 (0.16) | 0 (0.18) | 1.22 M | 0.00; 0.84 | 1.0 |
| AMvalley01 | triples | T1-15 | 918 (0.16) | 1 (0.32) | 3.49 M | 0.29; 0.83 | 1.0 |
| AMvalley01 | triples | T1-30 | 918 (0.16) | 0 (0.11) | 0.66 M | 0.00; 0.65 | 0.8 |
| AMvalley01 | triples | T2-30 | 918 (0.16) | 0 (0.05) | 0.54 M | 0.00; 0.57 | 0.7 |
| AMvalley01 | triples | T3 | 391 (0.17) | 0 (0.13) | 0.36 M | 0.00; 1.77 | 2.1 |
| AMvalley01 | triples | T4 | 276 (0.20) | 0 (0.10) | 0.24 M | 0.00; 1.48 | 1.8 |
| AMvalley01 | triples | T6 | 276 (0.20) | 0 (0.07) | 0.50 M | 0.00; 1.05 | 1.2 |
| AMvalley01 | pairs | T0 | 918 (0.16) | 2 (0.42) | 12.27 M | 0.16; 0.29 | 1.0 |
| AMvalley01 | pairs | T1-15 | 918 (0.16) | 5 (0.64) | 47.31 M | 0.11; 0.23 | 0.8 |
| AMvalley01 | pairs | T1-30 | 918 (0.16) | 5 (0.61) | 44.38 M | 0.11; 0.33 | 1.2 |
| AMvalley01 | pairs | T2-30 | 918 (0.16) | 21 (0.79) | 243.50 M | 0.09; 0.17 | 0.6 |
| AMvalley01 | pairs | T3 | 391 (0.17) | 0 (0.35) | 6.21 M | 0.00; 0.61 | 2.1 |
| AMvalley01 | pairs | T4 | 276 (0.20) | 1 (0.32) | 4.63 M | 0.22; 0.69 | 2.4 |
| AMvalley01 | pairs | T6 | 276 (0.20) | 1 (0.33) | 5.57 M | 0.18; 0.65 | 2.3 |
| HKisland01 | triples | T0 | 576 (0.16) | 0 (0.17) | 8.02 M | 0.00; 0.11 | 1.0 |
| HKisland01 | triples | T1-15 | 576 (0.16) | 0 (0.15) | 12.53 M | 0.00; 0.11 | 1.0 |
| HKisland01 | triples | T1-30 | 576 (0.16) | 0 (0.06) | 4.92 M | 0.00; 0.07 | 0.6 |
| HKisland01 | triples | T2-30 | 576 (0.16) | 0 (0.00) | 0.31 M | 0.00; 0.22 | 2.0 |
| HKisland01 | triples | T3 | 555 (0.16) | 0 (0.17) | 0.01 M | 0.00; 0.39 | 3.4 |
| HKisland01 | triples | T4 | 173 (0.19) | 0 (0.08) | 1.10 M | 0.00; 0.71 | 6.3 |
| HKisland01 | triples | T6 | 173 (0.19) | 0 (0.03) | 0.73 M | 0.00; 0.19 | 1.7 |
| HKisland01 | pairs | T0 | 576 (0.16) | 0 (0.01) | 1.83 M | 0.00; 0.04 | 1.0 |
| HKisland01 | pairs | T1-15 | 576 (0.16) | 0 (0.09) | 15.13 M | 0.00; 0.05 | 1.2 |
| HKisland01 | pairs | T1-30 | 576 (0.16) | 0 (0.08) | 14.21 M | 0.00; 0.04 | 1.0 |
| HKisland01 | pairs | T2-30 | 576 (0.16) | 2 (0.50) | 109.08 M | 0.02; 0.06 | 1.3 |
| HKisland01 | pairs | T3 | 555 (0.16) | 0 (0.00) | 0.05 M | 0.00; 0.03 | 0.8 |
| HKisland01 | pairs | T4 | 173 (0.19) | 0 (0.05) | 1.00 M | 0.00; 0.36 | 8.4 |
| HKisland01 | pairs | T6 | 173 (0.19) | 0 (0.03) | 2.58 M | 0.00; 0.16 | 3.8 |
| VPAIR-even | triples | T0 | 2101 (0.29) | 0 (0.12) | 0.26 M | 0.00; 0.07 | 1.0 |
| VPAIR-even | triples | T1-15 | 2101 (0.29) | 3 (0.53) | 11.12 M | 0.27; 0.03 | 0.5 |
| VPAIR-even | triples | T1-30 | 2101 (0.29) | 0 (0.22) | 1.41 M | 0.00; 0.03 | 0.4 |
| VPAIR-even | triples | T2-30 | 2101 (0.29) | 0 (0.08) | 1.30 M | 0.00; 0.05 | 0.7 |
| VPAIR-even | triples | T3 | 1482 (0.29) | 0 (0.06) | 0.12 M | 0.00; 0.89 | 12.6 |
| VPAIR-even | triples | T4 | 631 (0.35) | 0 (0.06) | 0.17 M | 0.00; 0.10 | 1.5 |
| VPAIR-even | triples | T6 | 631 (0.35) | 0 (0.13) | 0.97 M | 0.00; 0.13 | 1.8 |
| VPAIR-even | pairs | T0 | 2101 (0.29) | 5 (0.65) | 46.55 M | 0.11; 0.14 | 1.0 |
| VPAIR-even | pairs | T1-15 | 2101 (0.29) | 48 (0.86) | 242.72 M | 0.20; 0.07 | 0.5 |
| VPAIR-even | pairs | T1-30 | 2101 (0.29) | 68 (0.87) | 263.10 M | 0.26; 0.07 | 0.5 |
| VPAIR-even | pairs | T2-30 | 2101 (0.29) | 130 (0.90) | 884.77 M | 0.15; 0.07 | 0.5 |
| VPAIR-even | pairs | T3 | 1482 (0.29) | 4 (0.61) | 25.97 M | 0.15; 0.41 | 2.9 |
| VPAIR-even | pairs | T4 | 631 (0.35) | 6 (0.60) | 24.25 M | 0.23; 0.50 | 3.6 |
| VPAIR-even | pairs | T6 | 631 (0.35) | 13 (0.71) | 47.50 M | 0.27; 0.28 | 2.0 |
| AMtown02 | triples | T0 | 434 (0.40) | 25 (0.88) | 5.38 M | 4.64; 4.81 | 1.0 |
| AMtown02 | triples | T1-15 | 434 (0.40) | 26 (0.90) | 11.30 M | 2.30; 2.02 | 0.4 |
| AMtown02 | triples | T1-30 | 434 (0.40) | 8 (0.71) | 2.27 M | 3.53; 3.89 | 0.8 |
| AMtown02 | triples | T2-30 | 434 (0.40) | 2 (0.40) | 0.38 M | 5.25; 7.44 | 1.5 |
| AMtown02 | triples | T3 | 396 (0.41) | 25 (0.85) | 3.37 M | 7.42; 8.29 | 1.7 |
| AMtown02 | triples | T4 | 130 (0.55) | 30 (0.84) | 0.90 M | 33.33; 36.19 | 7.5 |
| AMtown02 | triples | T6 | 130 (0.55) | 14 (0.80) | 0.69 M | 20.94; 22.80 | 4.7 |
| AMtown02 | pairs | T0 | 434 (0.40) | 4 (0.63) | 3.96 M | 1.01; 1.36 | 1.0 |
| AMtown02 | pairs | T1-15 | 434 (0.40) | 20 (0.90) | 20.10 M | 0.99; 1.08 | 0.8 |
| AMtown02 | pairs | T1-30 | 434 (0.40) | 22 (0.91) | 19.57 M | 1.15; 1.29 | 1.0 |
| AMtown02 | pairs | T2-30 | 434 (0.40) | 69 (0.95) | 89.54 M | 0.77; 0.92 | 0.7 |
| AMtown02 | pairs | T3 | 396 (0.41) | 4 (0.60) | 2.66 M | 1.50; 2.00 | 1.5 |
| AMtown02 | pairs | T4 | 130 (0.55) | 12 (0.80) | 1.39 M | 8.65; 10.34 | 7.6 |
| AMtown02 | pairs | T6 | 130 (0.55) | 12 (0.82) | 2.20 M | 5.44; 6.84 | 5.0 |

- **No rule reaches 3 times T0 on the valley.** The best are T4 (strong corners, 2.4 times for pairs) and T3 (rare
  codes, 2.1 times for triples); the median query still has 0-1 true tuples with the code. On HKisland T4 reaches 6-8
  times, but from a median of 0 true tuples (3 or more in 5-8% of the queries). No rule gives 10 times on the valley
  and on HKisland: part S follows.
- Strong corners repeat a little more (valley 0.20 against 0.16; town 0.55 against 0.40) and cut the chance by about
  5 times; on the town T4 raises true per chance 7.5 times (triples: 33 against 4.6 per million). Similar, dissimilar
  or rare codes do not help.

### 14.2 Part S: the vote from single corners (`scripts/aerial/ds_r6_s.py`, `ds_r6_s_table.py`; lists `results/ds-dev-hyp1000-r6s-<seq>[-nim].npz`, per query `results/ds-r6-r6s-<seq>-queries.csv`, summary `results/ds-r6-s-summary.csv`)

Every query corner (30,000 per km2) against every map corner of the 625 km2 box with Hamming distance at most 19
(brute force on the GPU, tiles of 2.5 km with a 200 m margin); 4 headings per pair from the o4 directions, the code
of each heading's bank; bins of 5 m and 10 deg on two grids (the second shifted by half a bin); the best 40 bins of
every tile and grid, pose = the mean of the votes; the best 1,000 bins by votes; control without the map corners of
the flight pieces; then the code count and the per-query rule (1e-7) of round 3 unchanged. **Every 5th query only**:
the first full run needed about 100 s per valley query with three jobs on the GPU and was stopped. Technical faults:
a dtype error in the bin sums (fixed, run again); the first full run stopped for time. Beside it: the round-3 tuple
vote on the same map and the same queries (its causal column uses the partners of the full run, so only one view
compares).

| Flight | Vote | Queries | True in the best 300 / first | One view | Causal | Control (one view / causal) | Time per query |
|---|---|---|---|---|---|---|---|
| AMvalley01 | single corners | 81 | 61 / 57 | 24 / 1 / 0 / 56 | 24 / 1 / 0 / 56 | 0 / 0 | 28 s |
| AMvalley01 | tuple vote (round 3) | 81 | 29 / 28 | 22 / 1 / 0 / 58 | 22 / 1 / 0 / 58 | 0 / 0 |  |
| AMtown02 | single corners | 48 | 43 / 43 | 33 / 0 / 0 / 15 | 33 / 0 / 0 / 15 | 0 / 0 | 39 s |
| AMtown02 | tuple vote (round 3) | 48 | 42 / 42 | 36 / 0 / 0 / 12 | 40 / 0 / 0 / 8 | 0 / 0 |  |
| AMtown01-tune | single corners | 41 | 41 / 40 | 36 / 1 / 0 / 4 | 36 / 1 / 0 / 4 | 0 / 0 | 38 s |
| AMtown01-tune | tuple vote (round 3) | 41 | 41 / 41 | 40 / 0 / 0 / 1 | 40 / 0 / 0 / 1 | 0 / 0 |  |

- **Single corners double the list on the valley** (true place in the best 300: 61 of 81 against 29), and the code
  count puts it first for 57. **But the per-query rule accepts only 24** (tuple vote 22): the other bins of a
  single-corner list are chosen by the same code matches that the code count measures, so the tail fitted on them is
  higher and the true place clears it less often. 0 wrong and 0 control answers.
- On the town both votes hold the true place for almost every query; single corners accept slightly fewer (33
  against 36, and 36 against 40).
- Time: 28-39 s per query at 625 km2 by brute force (three jobs on the GPU), 3-4 times the tuple vote; larger maps
  need an index of the codes.
- Not a clear gain on the valley: no pre-registration and no frozen run on HKisland and VPAIR. What would use the
  doubled list: a decision whose chance level does not come from the list itself (for example the tail of the code
  count at random poses in the same piece, as the local thresholds of 10.3).

## 15. Round 7: a chance level from outside the list for the single-corner vote (`scripts/aerial/ds_r7_d1.py`, `ds_r7_table.py`, `ds_r7.sh`; per query `results/ds-r7-d1-<seq>.csv`, rules `results/ds-r7-rules.csv`)

On the stored round-6 lists (every 5th query, 625 km2, with control). First hypothesis of the code-count order. (a)
its binomial code-count score against the tail of 2,000 random poses (random position in its 5 km piece, random
heading), exponential above their 0.9 quantile, extended to the B = 9 x 10^8 pose bins of the box at 1e-3; (b) the
binomial model of its code count with the code's chance share measured at those random poses, accepted if B x P <
alpha; (c) the two-view agreement alone; (d) the second check of `check2.py` was not tried. Found / near / wrong
place / no answer; control = answers on the control list:

| Flight | Rule | One view | Causal |
|---|---|---|---|
| AMvalley01 (81) | (a) random-pose tail | 57 / 1 / **19** / 4; control **77** | the same |
| AMvalley01 (81) | (b) binomial, alpha 1e-3 / 1e-6 | 57 / 1 / 23 / 0; control 81 / 57 / 1 / 22 / 1; control 78 | the same |
| AMvalley01 (81) | (c) two views only | - | 0 / 0 / 0 / 81; control 0 |
| AMtown02 (48) | (a) and (b) | 43 / 0 / 5 / 0; control 48 | the same |
| AMtown02 (48) | (c) | - | 0 / 0 / 0 / 48; control 0 |
| AMtown01 tune (41) | (a) and (b) | 40 / 1 / 0 / 0; control 41 | the same |
| AMtown01 tune (41) | (c) | - | 0 / 0 / 0 / 41; control 0 |

- **No rule works.** Random poses and the binomial model do not describe the best chance bin of a single-corner
  vote: the vote searches 10^9 bins for coinciding code matches, and chance matches clump (repeated structures with
  similar codes), so the first hypothesis of every control list scores like a true place (control answers on almost
  every query). (c) accepts nothing on the subsample (no partner meets the motion check every 5th query).
- The per-query rule of round 3 (fitted on the list) stays the only one with 0 wrong and 0 control answers; with it
  the single-corner vote finds 24 of 81 on the valley (section 14.2). D2 (all valley queries, frozen test) is not run.
- Cost (D3): the single-corner vote makes about 23-27 M code matches per query on the town and 158 M on the valley at
  625 km2 (Hamming 19; section 13), from 1.6-6.8 x 10^10 comparisons. A multi-index hash of the 64 bits helps only
  for small radii: at radius 19 (30% of the bits) 4 blocks of 16 bits need about 10,000 probes per code and bank and
  return about 280 map codes per probe at 625 km2, no better than the brute force; an index needs a radius of about 8
  bits or less, that is a longer or more specific code.

## 16. Round 8: tighter tolerances and two cheap checks (AMtown01 tune, AMtown02, AMvalley01; 625 km2)

User (2026-11-30): "Try tighter query bounds, perhaps we have been too lenient on the thresholds that we chose on lidar data. And you can also do the two cheap checks." Every 5th query as in rounds 6-7 (`DS_EVERY=5`), except B1. Scripts: `ds_r8.sh`, `ds_r8_err.py`, `ds_r8_table.py`, `ds_r8_check2.py`, `ds_r8_b1.sh`, `ds_r8_doc.py`; config variants `configs/aerial/ds/r8_<name>.toml` (one value changed in `configs/aerial/standard/single.toml`; defaults and the LiDAR configs unchanged).

### 16.1 Reference: position error of true corner matches (ORACLE; `results/ds-r8-err.csv`)

Nearest map corner within 3 m at the true pose, direction within 10 deg, code within Hamming 23 (30,000 corners per km2):

| Flight | Matches | Median | 90% | 95% | Share within 1 m |
|---|---|---|---|---|---|
| AMtown01-tune | 6,367 | 1.31 m | 2.48 m | 2.73 m | 0.33 |
| AMtown02 | 7,078 | 1.33 m | 2.47 m | 2.69 m | 0.33 |
| AMvalley01 | 9,981 | 1.47 m | 2.58 m | 2.77 m | 0.28 |

The true matches spread to about 2.7 m (95%; the 3 m search limit cuts the tail); half of them are more than 1.3-1.5 m off. The error of a side length of a triple is about 1.4 times that of a corner.

### 16.2 Part A: one tolerance at a time on the 8-byte-code tuple variant (30,000 corners per km2; `results/ds-r8-sweep.csv`, per query `results/ds-r8-r8-<setting>-<seq>-queries.csv`)

Signal / chance = votes of the best true bin over the votes of the best bin more than 50 m away (median). One view: per-query rule p = 1e-7; found / near / wrong place / no answer. Time = wall time per query with 2-4 jobs on the GPU.

| Setting | Flight | Lookup candidates | Time per query | Signal / chance | True in 300 / first | One view | Control |
|---|---|---|---|---|---|---|---|
| today (side 2.5 m, direction 10 deg, bin 5 m / 10 deg, Hamming 27, count 2 m) | AMvalley01 (81) | 848 M | 13.6 s | 0.30 | 29 / 28 | 22 / 1 / 0 / 58 | 0 |
|  | AMtown02 (48) | 5,085 M | 21.6 s | 1.05 | 42 / 42 | 36 / 0 / 0 / 12 | 0 |
|  | AMtown01-tune (41) | 5,685 M | 22.6 s | 1.11 | 41 / 41 | 40 / 0 / 0 / 1 | 0 |
| side tolerance 1.5 m | AMvalley01 (81) | 115 M | 7.6 s | 0.31 | 26 / 26 | 20 / 1 / 0 / 60 | 0 |
|  | AMtown02 (48) | 743 M | 9.0 s | 1.06 | 41 / 41 | 33 / 0 / 0 / 15 | 0 |
|  | AMtown01-tune (41) | 830 M | 9.3 s | 0.98 | 40 / 40 | 40 / 0 / 0 / 1 | 0 |
| side tolerance 1.0 m | AMvalley01 (81) | 26 M | 6.4 s | 0.36 | 18 / 17 | 13 / 0 / 0 / 68 | 0 |
|  | AMtown02 (48) | 163 M | 6.8 s | 1.19 | 38 / 37 | 31 / 1 / 0 / 16 | 0 |
|  | AMtown01-tune (41) | 180 M | 6.9 s | 0.73 | 39 / 39 | 38 / 0 / 0 / 3 | 0 |
| side tolerance 0.75 m | AMvalley01 (81) | 9 M | 5.9 s | 0.40 | 17 / 17 | 11 / 0 / 0 / 70 | 0 |
|  | AMtown02 (48) | 51 M | 6.0 s | 0.83 | 34 / 33 | 28 / 0 / 0 / 20 | 0 |
|  | AMtown01-tune (41) | 56 M | 6.1 s | 0.71 | 29 / 29 | 26 / 0 / 0 / 15 | 0 |
| direction 7 deg | AMvalley01 (81) | 563 M | 11.9 s | 0.26 | 23 / 23 | 19 / 1 / 0 / 61 | 0 |
|  | AMtown02 (48) | 3,812 M | 18.4 s | 0.70 | 41 / 39 | 35 / 0 / 0 / 13 | 0 |
|  | AMtown01-tune (41) | 4,263 M | 18.9 s | 1.00 | 40 / 40 | 39 / 0 / 0 / 2 | 0 |
| direction 5 deg | AMvalley01 (81) | 411 M | 9.6 s | 0.33 | 16 / 16 | 15 / 1 / 0 / 65 | 0 |
|  | AMtown02 (48) | 3,076 M | 13.8 s | 0.74 | 41 / 40 | 33 / 0 / 0 / 15 | 0 |
|  | AMtown01-tune (41) | 3,424 M | 14.4 s | 0.86 | 40 / 40 | 39 / 0 / 0 / 2 | 0 |
| vote bin 3 m / 6 deg | AMvalley01 (81) | 848 M | 11.2 s | 0.35 | 24 / 23 | 19 / 2 / 0 / 60 | 0 |
|  | AMtown02 (48) | 5,085 M | 15.4 s | 1.01 | 40 / 40 | 37 / 0 / 0 / 11 | 0 |
|  | AMtown01-tune (41) | 5,685 M | 18.1 s | 0.86 | 41 / 41 | 40 / 0 / 0 / 1 | 0 |
| vote bin 2 m / 4 deg | AMvalley01 (81) | 848 M | 10.9 s | 0.23 | 21 / 21 | 16 / 0 / 0 / 65 | 0 |
|  | AMtown02 (48) | 5,085 M | 14.7 s | 0.96 | 40 / 40 | 34 / 0 / 0 / 14 | 0 |
|  | AMtown01-tune (41) | 5,685 M | 18.2 s | 1.01 | 39 / 39 | 39 / 0 / 0 / 2 | 0 |
| code test Hamming 25 | AMvalley01 (81) | 848 M | 10.9 s | 0.32 | 31 / 30 | 23 / 0 / 1 / 57 | 1 |
|  | AMtown02 (48) | 5,085 M | 12.8 s | 1.01 | 44 / 44 | 37 / 0 / 0 / 11 | 0 |
|  | AMtown01-tune (41) | 5,685 M | 17.9 s | 1.26 | 41 / 41 | 40 / 0 / 0 / 1 | 0 |
| count radius 1.5 m | AMvalley01 (81) | 848 M | 13.6 s | 0.30 | 29 / 28 | 22 / 0 / 0 / 59 | 0 |
|  | AMtown02 (48) | 5,085 M | 21.6 s | 1.05 | 42 / 42 | 35 / 0 / 0 / 13 | 0 |
|  | AMtown01-tune (41) | 5,685 M | 22.6 s | 1.11 | 41 / 41 | 40 / 0 / 0 / 1 | 0 |

- **No tighter bound gives more answers.** Valley found: today 22; side 1.5 / 1.0 / 0.75 m: 20, 13, 11; direction 7 / 5 deg: 19, 15; bins 3 m / 6 deg and 2 m / 4 deg: 19, 16; count radius 1.5 m: 22. The bounds sit at the corner error of 16.1: a tighter bound removes true votes as fast as chance votes (signal / chance stays 0.2-0.4 on the valley).
- Hamming 25 in the code test: valley 31 in the best 300 (today 29) and 23 found, but 1 wrong place and 1 control answer: not safe.
- **Time:** side 1.5 m cuts the lookup candidates 7 times and the time per query about 2 times (13.6 to 7.6 s on the valley) for 2-3 answers fewer per flight. No combination was run: no single step adds answers. The second geometric check is not part of this variant; it is tested in 16.3.

### 16.3 Part B: the two cheap checks on the single-corner vote

**B1. Two-view agreement on the full valley sequence** (all 405 queries, single-corner vote of 14.2 (run `r8s-AMvalley01`), code count, partner = an earlier query of the image motion chain; found / near / wrong / no answer; control = answers on the control lists):

| Rule | AMvalley01 | Control answers |
|---|---|---|
| per-query rule p = 1e-7 (one view) | 149 / 3 / 0 / 253 | 0 |
| two views alone (no score threshold) | 81 / 1 / 0 / 323 | 0 |
| union (causal) | 185 / 4 / 0 / 216 | 0 |

True place in the best 300: 311 of 405; first: 277.

**B2. Second geometric check** (`aerial/check2.py`, defaults; score = binomial tail of its count at 1 m, `t1`) on the first and the best 10 hypotheses of the single-corner lists of 14.2 (every 5th query); threshold from the control lists only (tail rule 1e-3); `results/ds-r8-check2.csv`, `results/ds-r8-check2-summary.csv`:

| Flight | Hypotheses checked | Threshold | Found / near / wrong | Control answers |
|---|---|---|---|---|
| AMvalley01 (81) | best 1 | 18.5 | 27 / 0 / 0 | 0 |
| AMvalley01 (81) | best 10 | 18.6 | 30 / 0 / 0 | 0 |
| AMtown02 (48) | best 1 | 23.6 | 34 / 0 / 0 | 0 |
| AMtown02 (48) | best 10 | 32.3 | 30 / 0 / 0 | 0 |
| AMtown01-tune (41) | best 1 | 28.2 | 32 / 0 / 0 | 0 |
| AMtown01-tune (41) | best 10 | 31.8 | 31 / 0 / 0 | 0 |

- **B1 gives a clear gain on the valley:** the single-corner vote on all 405 queries finds 149 with one view and 185 with the causal union, 0 wrong and 0 control answers; the tuple vote of round 3 on the same map and queries finds 108 and 112 (learned baseline at 2,460 km2: 320). The two-view agreement adds answers that the per-query rule refuses: on the full sequence the earlier partner exists (it did not on every 5th query, section 15).
- B2: the second check on the single-corner lists finds a little more than the per-query rule on the same every-5th queries (valley 27 / 30 against 24), with 0 wrong and 0 control answers; on the town it finds about the same or fewer. Its threshold comes from the control lists of the same flight.
- By the instruction of this round, the frozen test on HKisland and VPAIR is not run: B1 is the candidate for it (single-corner vote, code count, per-query rule 1e-7 or two views). Cost: about 29 s per valley query by brute force at 625 km2 (GPU shared).


## 17. Round 9: frozen test of the single-corner vote on the other development flights

### 17.0 Protocol (written and committed before the runs of this round)

User (2026-11-30): "please run on the other datasets as well with the single corner method. on the dev sets you
proposed". Method frozen as section 16.3 B1 (`scripts/aerial/ds_r6_s.py`, unchanged; driver `ds_r9_s.py` for the map
areas): every query corner (Harris, 30,000 per km2) against every map corner of the box with Hamming distance at most
19 of the 8-byte code, 4 headings per pair with the bank of each heading, bins of 5 m and 10 deg on two grids, tiles of
2.5 km with 200 m margin, the best 1,000 bins; then the code count (1/64, AMtown01 thresholds), the per-query rule p =
1e-7 (one view), the two-view rule with an earlier partner, the causal union. No parameter change, no threshold refit.

| Flight | Queries | Map | Control |
|---|---|---|---|
| HKisland01 | 212 | `hkisland`, half 11,000 m (484 km2; the box of round 4) | the pieces that meet the flight box (round 4) |
| HKisland_GNSS01 | 211 | the same | the same |
| VPAIR even segments | 156 | `vpair`, fixed box (1,018 km2) | per query, the pieces within 400 m of the camera (round 4); two views only inside a segment |
| AMtown02 | 240 (all) | AMtown 625 km2 (h12500) | the pieces that meet the flight box |
| AMtown01 tune part | 204 (all) | the same | the same |

Query corners: those of rounds 3-4 (VPAIR: the set capped at 2,144 per image of round 4). Labels: found 10 m and 5
deg, wrong place beyond 50 m. Reported beside: the tuple vote of rounds 3-4 and the learned baseline where they exist.
Optional, last: AMvalley01 on the 2,460 km2 map, every 5th query, vote and list only. Locked flights stay closed.

### 17.1 Results (`scripts/aerial/ds_r9_s.py`, `ds_r9.sh`, `ds_r9_doc.py`; per query `results/ds-r9-r9s-<flight>-queries.csv`)

Found / near / wrong place (beyond 50 m) / no answer; control = answers on the control lists (one view, two views, causal). AMvalley01: the full-sequence run of section 16.3 (`r8s`). Time = median wall time per query (the GPU shared with other jobs).

| Flight | True in 300 / first | One view (p 1e-7) | Two views alone | Causal union | Control | Time per query | Tuple vote, causal (round 3/4) | Learned baseline K = 100 |
|---|---|---|---|---|---|---|---|---|
| HKisland01 (212) | 101 / 68 | 2 / 0 / 1 / 209 | 21 / 0 / 0 / 191 | 23 / 0 / 1 / 188 | 0, 0, 0 | 17 s | 4 | 95 |
| HKisland_GNSS01 (211) | 109 / 51 | 2 / 0 / 0 / 209 | 3 / 0 / 0 / 208 | 5 / 0 / 0 / 206 | 0, 0, 0 | 7 s | 1 | 113 |
| VPAIR-even (156) | 107 / 87 | 39 / 0 / 0 / 117 | 68 / 0 / 0 / 88 | 73 / 0 / 0 / 83 | 0, 0, 0 | 86 s | 25 | 85 |
| AMtown02 (240) | 217 / 213 | 164 / 0 / 0 / 76 | 179 / 0 / 0 / 61 | 199 / 0 / 0 / 41 | 0, 0, 0 | 24 s | 205 | 192 |
| AMtown01-tune (204) | 204 / 202 | 180 / 2 / 0 / 22 | 131 / 1 / 0 / 72 | 190 / 2 / 0 / 12 | 0, 0, 0 | 24 s | 200 | - |
| AMvalley01 (405) | 311 / 277 | 149 / 3 / 0 / 253 | 81 / 1 / 0 / 323 | 185 / 4 / 0 / 216 | 0, 0, 0 | 29 s | 112 | 320 |

- **The list improves on every flight**; on HKisland the true place is in the best 300 for 101 and 109 queries (tuple
  vote of round 4: 19 and 6), on VPAIR for 107 (30).
- **The decision is the limit on HKisland:** the per-query rule accepts 2 and 2; the two-view rule adds 21 and 3. One
  wrong place on HKisland01 (one view, so also causal): the frozen rule does not hold 0 wrong there. No control
  answer on any flight.
- VPAIR: 39 one view (tuple vote 22) and 73 causal (two views inside a segment), against 85 of the learned baseline.
- Built-up ground on all queries: AMtown02 199 causal (tuple vote 205, baseline 192), AMtown01 tune 190 (tuple vote
  200); the single-corner vote finds a little less than the tuple vote there.
- Time: 7-29 s per query, VPAIR 86 s (2,100 corners per image against 29 M map corners), by brute force with the GPU
  shared. The optional run of AMvalley01 at 2,460 km2 was not done (GPU time).
