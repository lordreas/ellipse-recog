# BEVPlace++ trained on forest data: the retrained forest rows

Branch `next/bevforest` (from `devel` at `3881f61`), 2026-12-10. Code:
[bev_forest_train.py](../scripts/baseline_scale/bev_forest_train.py) (training, validation, freeze),
[bev_forest_chain.sh](../scripts/baseline_scale/bev_forest_chain.sh) (training in pieces),
[forest.py](../scripts/baseline_scale/forest.py) (the stored forest protocol, methods `bevplace_rt` and
`bevplace_map`), [bev_forest_table.py](../scripts/baseline_scale/bev_forest_table.py) (tables). Outputs:
`data/work/demos/baseline_scale/bevforest/` (image caches, runs, `validation.md`, `tables.md`) and the per-query files
in `data/work/demos/baseline_scale/forest/`. Weights: `data/work/models/bevplace_forest/` (checksums in section 4 and
in [configs/forest/bevplace_frozen.json](../configs/forest/bevplace_frozen.json)).

**Summary.** BEVPlace++ trained with the authors' code on other forest places (Wild-Places: Karawatha; DigiForests:
plots m1, m3, m4) retrieves the right place much more often than with its public KITTI weights: recall@1 at 5 m 96.4%
against 24.1% on Venman (11 report pairs, 5,520 in-map queries) and 68.6% against 35.1% on DigiForests (5 test
sessions, 1,243 in-map queries). At the threshold of the stored rule (development pair, no answer outside 1 m and
5 deg) it accepts 311 of 5,583 Venman queries (public weights 41; ours 5,565) and 313 of the 1,243 in-map DigiForests
queries (public 227; ours 677). It has 17 and 30 answers outside 1 m and 5 deg, all at the right place (0 wrong places
beyond 15 m). Recall at 100% precision over all queries (found 2 m and 5 deg; false = beyond 15 m): 60.1% and 55.0%
(public 14.4% and 27.6%; ours 99.7% and 74.0%). The pose step limits the accepted answers:
BEVPlace++ estimates x, y and yaw, and many right places are tilted by 5-10 deg in 3D. Training on the map session
(stage 2) does not do better (96 / 4 and 248 / 26). Graphics processor (GPU) time: 7.7 h (stage 1) and 6.8 h
(stage 2).

## 1. Task

The forest rows of BEVPlace++ in [baseline_scale.md](baseline_scale.md) section 2 use the public weights, which the
authors trained on KITTI sequence 00 (a road). Published re-trainings do better in the forest (BEV-SLD, arXiv
2603.17159, Table 4; TreeLoc++, arXiv 2603.03695). Here BEVPlace++ is trained on forest data with the authors'
training code and values, and the stored forest protocol runs once more with the new weights. Two rows:

- `bevplace_rt`, "retrained on other forest places" (stage 1, the main row): Wild-Places weights trained on Karawatha,
  DigiForests weights trained on the plots that are not test plots. No test scan is used for training or for a choice.
- `bevplace_map`, "trained on the map session" (stage 2, meant as an upper bound for the baseline; the variant
  "retrained on the map" of BEV-SLD): for each map session, weights trained on the scans of that session only, with the settings frozen
  in stage 1. The queries come from other sessions, so no query scan is seen in training; the places are.

The test protocol is unchanged (section 2.1 of baseline_scale.md): Wild-Places Venman, the 12 session pairs of
TreeLoc++ (development pair q04_m03, 11 report pairs); DigiForests plots C1, D2, M2 (map 2023-03, queries 2023-10 and
2024-07; development session C1 2023-10). Threshold of each row: the lowest score with no wrong answer on its
development pair. Limits: found = within 1 m and 5 deg in 3D. In the tables of this document "answered, outside
1 m and 5 deg" is the wrong count of that form (an answer near the right place counts there); the wrong places
(beyond 15 m) are given beside it.

Thresholds are frozen like the weights: the development pair runs alone, its threshold (the stored rule, from the
development file alone) goes into `configs/forest/bevplace_frozen.json` and is committed, then the report pairs run
once. Exception: the DigiForests stage-1 threshold (74) was committed after the report sessions had run (the
development session ran alone first and its value was written into the progress file before them); it follows from
the development file alone, so the counts do not depend on the order.

## 2. Training data and the held-out parts

| Weights | Data | Images | Training pool | Held-out part (model selection) |
|---|---|---|---|---|
| Wild-Places | Karawatha K-01..K-04 (submaps of `Clouds_downsampled`) | one per 1 m of travel: 15,688 | 10,402 images more than 30 m outside every Karawatha test region (K-01 2,664, K-02 2,981, K-03 3,436, K-04 1,321) | 3,949 images inside the test regions (973 / 987 / 1,290 / 699); queries of session a against the map of session b, all 12 ordered pairs, 10,978 queries with a map image within 5 m |
| DigiForests | plots m1, m3, m4, m5 (one session each, 2023-03; poses of the simultaneous localisation and mapping of the data set) | every scan: 1,307 | m1 330, m3 408, m4 354 = 1,092 | plot m5 (215 scans): a scan against the scans of m5 more than 60 s apart in time; 183 queries with such a scan within 5 m |

- **Test data is never read in stage 1**: no Venman scan, no scan of the plots C1, D2, M2. The held-out regions of
  Karawatha are the Wild-Places test regions (the polygons of TreeLoc++ `eval.cpp`, `treeloc_data.WILD_K_POLYGONS`); the
  30 m margin keeps the training submaps (radius about 30 m) out of the validation places (the 1,337 images in the
  margin are not used).
- **Positives and negatives** (upstream values): positives within 5 m (3D), negatives beyond 7 m. Every Wild-Places
  anchor has a positive (median 27; 66% from another session); every DigiForests anchor has one (median 14, same plot
  only: each plot has its own frame, so a scan of another plot is always a negative).
- **Session poses of Karawatha** (needed for pairs across sessions): for each pair of sessions, 40 submaps of the
  training region and the nearest submap of the other session (within 2 m) were aligned by a point-to-point iterative closest
  point (ICP) alignment in the world frame (a check of the training labels only; no method uses it). The constant offset between two sessions (the
  component-wise median of the corrections) is 0.10-0.23 m for the 6 session pairs (within a session: 0.002-0.006 m;
  median correction of a single pair 0.20-0.60 m). The rule set before the check (offset below 1 m, a fifth of the 5 m
  positive radius) holds, so pairs across sessions are used. The Venman offsets of our rows (measured on the trees) are
  0.02-0.48 m. File: `bevforest/posecheck.json`.
- The DigiForests plots that are not test plots have one session each; the held-out task (revisits within one walk) is
  easier than the test task (sessions 7 and 16 months apart). Section 4 shows that it saturates.

## 3. Training settings

The authors' training (`external/bevplace2` at `2d0636d`: `main.py --mode=train`, `kitti_dataset.TrainingDataset`,
`REIN.py`), run by `bev_forest_train.py` with these values:

| Item | Upstream (KITTI 00) | Here |
|---|---|---|
| Input image | 40 m crop, 0.4 m cells, 201 x 201, pixel / 256, three equal channels | same; the image of inference in `forest.py`: training and map images from the cloud levelled with the roll and pitch of its pose, validation queries levelled from their own ground (no pose) |
| Loss | triplet on the 8,192-D global descriptor, margin 0.3, distances not squared; per anchor the maximum over 10 negatives; sum over 4 anchors / 4 | same |
| Mining | negatives beyond 7 m: the 10 nearest in descriptor space, from a cache of the whole pool rebuilt at the start of every epoch; positive: one at random within 5 m | same |
| Augmentation | random rotation of every image (integer degrees) | same |
| Optimiser | Adam, learning rate 1e-4, no weight decay, no decay of the learning rate (the flags exist but are not used) | Adam; learning rate 1e-4 or 1e-5 (grid) |
| Schedule | 40 epochs over 3,000 anchors, batch 4, seed 1024 | 40 epochs; an epoch = 3,000 anchors drawn without replacement from the pool (Wild-Places), the whole pool (DigiForests, 1,092) |
| Start | ImageNet ResNet34 stages + NetVLAD from k-means of the local features | "kitti": the released weights; "random": PyTorch default initialisation of the ResNet34 stages + NetVLAD from k-means as upstream |
| Model selection | KITTI and NCLT recall after every epoch | recall@1 at 5 m (horizontal) of the held-out part after every epoch (epoch 0 = start) |

Deviations, each forced by a limit: (1) the batch of 4 anchors (48 images) runs as two passes of 2 anchors with
summed gradients, so BatchNorm sees 24 images instead of 48 (48 images need about 14 GB of GPU memory; the limit was
12 GB); (2) the "random" start has no ImageNet weights (not on disk, no download); (3) the k-means of the NetVLAD
start is written in PyTorch (faiss is not installed; same algorithm: 10,000 local features of 400 images, 64 clusters,
100 Lloyd iterations); (4) the Wild-Places pool (10,402) is larger than the upstream training set, so an epoch draws
3,000 anchors: the same number of gradient steps and cache rebuilds as upstream. Training runs in pieces of at most
13 minutes under the shared GPU lock: each piece saves the network, the optimiser, the random state, the epoch
position and the mining cache, and the next piece continues from them.

Grid (as small as the brief asks): start "kitti" with learning rate 1e-5 and 1e-4, start "random" with 1e-4 (the
upstream schedule), each 40 epochs; per weights the run and epoch with the highest held-out recall@1 (a tie goes to
the earlier epoch).

## 4. Validation and the frozen choice

Recall@1 at 5 m (horizontal) on the held-out parts of the training forests (section 2), before any test run. Epoch 0 is
the start (for "kitti" the public weights).

| Weights | Run (start, learning rate) | Epoch 0 | Epoch 10 | Epoch 20 | Epoch 40 | Best (epoch) | Range of epochs 31-40 |
|---|---|---|---|---|---|---|---|
| Wild-Places (10,978 queries) | kitti, 1e-5 | 3,966 (36.1%) | 8,637 | 9,490 | 9,444 | 9,828 = 89.5% (39) | 9,357-9,828 |
| Wild-Places | **kitti, 1e-4** | 3,966 (36.1%) | 9,528 | 10,091 | 10,184 | **10,297 = 93.8% (39)** | 9,971-10,297 |
| Wild-Places | random, 1e-4 | 2,715 (24.7%) | 3,607 | 7,269 | 9,305 | 9,612 = 87.6% (39) | 6,495-9,612 |
| DigiForests (183 queries) | kitti, 1e-5 | 151 (82.5%) | 174 | 171 | 171 | 174 = 95.1% (6) | 169-173 |
| DigiForests | **kitti, 1e-4** | 151 (82.5%) | 173 | 176 | 172 | **176 = 96.2% (20)** | 171-174 |
| DigiForests | random, 1e-4 | 145 (79.2%) | 128 | 141 | 162 | 162 = 88.5% (39) | 155-162 |

- Wild-Places: the start from the public weights with the upstream learning rate is best at every epoch after the
  first; per session pair the frozen epoch reaches 88.5-98.2% (public weights 18.5-56.9%). The random start (no
  ImageNet weights) is still rising at epoch 40 and stays below.
- DigiForests: both starts from the public weights saturate after a few epochs (170-176 of 183, a spread of about
  3 queries between epochs); the choice of epoch 20 is within that spread. The held-out task (revisits within one
  walk) does not separate the settings well; it is the only held-out data without the test plots.
- Frozen (commits `7ad582b` DigiForests, `dea44fc` Wild-Places; record in `configs/forest/bevplace_frozen.json`,
  validation table in `configs/forest/bevplace_validation.md`):

| Name | Weights file (`data/work/models/bevplace_forest/`) | Run, epoch | SHA-256 |
|---|---|---|---|
| `rt_wildplaces` | `rt_wildplaces.pth.tar` | wp_kitti_1e-4, 39 | `992d63410c59a010a3c898310db4f95f159e13bc4a538b0a98f21135bfe06498` |
| `rt_digiforests` | `rt_digiforests.pth.tar` | df_kitti_1e-4, 20 | `4a3dbd91c83bd0ac3708fda3f072e4e6b1d42cadbef851486299443f55ecd334` |

- Thresholds (inliers of the random sample consensus (RANSAC) of the local features; the stored rule on the development pair):
  Wild-Places 186 (commit `274c018`, before the report pairs; public weights 144), DigiForests 74 (public 53).

## 5. Results, stage 1: retrained on other forest places

Wild-Places Venman, 11 report pairs, 5,583 queries (5,520 in map). Columns: found within 1 m and 5 deg in 3D /
answered outside 1 m and 5 deg (all queries); R@1 = first candidate within 5 m, before the threshold, over the
in-map queries; form (a), the papers' rule: place 5 m / pose 2 m and 5 deg over the in-map queries (A = answers,
W = answers beyond 5 m); form (b), all queries: found 2 m and 5 deg / near / wrong place beyond 15 m; R100 = recall at
100% precision by a full sweep of the score.

| Row | Threshold | Found 1 m / answered outside 1 m, 5 deg | R@1 5 m | (a) place / pose (A, W) | (b) found / near / wrong place | R100 (a) / (b) % | ms per query |
|---|---|---|---|---|---|---|---|
| Ours, final design | - | 5,565 / 18 | - | 5,520 / 5,504 (5,520, 0) | 5,567 / 16 / 0 | 100.0 / 99.7 | - |
| Ours, stored row | - | 5,534 / 34 | - | 5,507 / 5,491 (5,507, 0) | 5,552 / 16 / 0 | 99.8 / 99.4 | - |
| TreeLoc++ first answer | - | 5,278 / 305 | - | 5,263 / 5,237 (5,517, 254) | 5,290 / 35 / 258 | 93.8 / 92.7 | - |
| BEVPlace++, public KITTI weights | 144 | 41 / 0 | 24.1% (1,331) | 41 / 41 (41, 0) | 41 / 0 / 0 | 20.8 / 14.4 | 69 |
| **BEVPlace++, retrained on other forest places** | 186 | **311 / 17** | **96.4% (5,320)** | 328 / 311 (328, 0) | 311 / 17 / 0 | 95.7 / 60.1 | 20 |
| Scan Context | 0.971 | 53 / 71 | 26.4% (1,460) | 98 / 80 (124, 26) | 80 / 19 / 25 | 0.4 / 0.3 | 10 |

DigiForests across sessions, 5 test sessions, 1,441 queries (1,243 in map). Found / answered outside 1 m and 5 deg
over the in-map queries (in brackets: found in 2D, 1 m and 5 deg of yaw):

| Row | Threshold | Found 1 m / answered outside 1 m, 5 deg (2D found) | R@1 5 m | (a) place / pose (A, W) | (b) found / near / wrong place | R100 (a) / (b) % | ms per query |
|---|---|---|---|---|---|---|---|
| Ours, final design | - | 677 / 31 | - | 708 / 699 (708, 0) | 784 / 9 / 0 | 79.7 / 74.0 | - |
| Ours, stored row | - | 413 / 14 | - | 427 / 425 (427, 0) | 451 / 2 / 0 | 24.9 / 26.0 | - |
| BEVPlace++, public KITTI weights | 53 | 227 / 26 (253) | 35.1% (436) | 253 / 227 (253, 0) | 227 / 26 / 0 | 38.1 / 27.6 | 110 |
| **BEVPlace++, retrained on other forest places** | 74 | **313 / 30 (341)** | **68.6% (853)** | 343 / 315 (343, 0) | 315 / 28 / 0 | 67.7 / 55.0 | 89 |
| Scan Context | 0.869 | 0 / 2 (0) | 21.1% (262) | 2 / 2 (2, 0) | 2 / 0 / 0 | 1.3 / 1.0 | 31 |

No answer of the retrained row lies beyond 15 m (0 wrong places in both data sets); its answers outside 1 m and 5 deg
are at the right place (DigiForests: 28 within 2-15 m, 2 within 2 m).

Per pair (Wild-Places) and session (DigiForests), retrained row, at the frozen threshold:

| Pair / session | Queries | In map | Answered | Found 1 m | Answered outside 1 m, 5 deg | Wrong place (> 15 m) | R@1 5 m % |
|---|---|---|---|---|---|---|---|
| q01_m02 | 480 | 480 | 112 | 101 | 11 | 0 | 100.0 |
| q01_m03 | 480 | 480 | 24 | 23 | 1 | 0 | 96.9 |
| q01_m04 | 480 | 480 | 29 | 29 | 0 | 0 | 97.9 |
| q02_m01 | 465 | 465 | 98 | 95 | 3 | 0 | 99.8 |
| q02_m03 | 465 | 465 | 11 | 11 | 0 | 0 | 91.6 |
| q02_m04 | 465 | 465 | 3 | 3 | 0 | 0 | 97.0 |
| q03_m01 | 558 | 541 | 21 | 21 | 0 | 0 | 95.2 |
| q03_m02 | 558 | 541 | 6 | 6 | 0 | 0 | 94.1 |
| q03_m04 | 558 | 543 | 7 | 5 | 2 | 0 | 95.0 |
| q04_m01 | 537 | 529 | 16 | 16 | 0 | 0 | 97.7 |
| q04_m02 | 537 | 531 | 1 | 1 | 0 | 0 | 95.5 |
| q04_m03 (development) | 537 | 537 | 18 | 18 | 0 | 0 | 94.0 |
| C1 2024-07 | 294 | 280 | 0 | 0 | 0 | 0 | 39.6 |
| D2 2023-10 | 404 | 343 | 151 | 146 | 5 | 0 | 72.0 |
| D2 2024-07 | 302 | 248 | 39 | 37 | 2 | 0 | 71.0 |
| M2 2023-10 | 249 | 213 | 118 | 100 | 18 | 0 | 84.5 |
| M2 2024-07 | 192 | 159 | 35 | 30 | 5 | 0 | 87.4 |
| C1 2023-10 (development) | 545 | 449 | 55 | 55 | 0 | 0 | 61.5 |

Reading: training on other forest places makes the retrieval of BEVPlace++ work in the forest. On Venman its first
candidate is within 5 m for 96.4% of the in-map queries (public weights 24.1%), on DigiForests for 68.6% (35.1%). The
accepted answers grow from 41 to 311 (Venman) and from 227 to 313 (DigiForests), with no wrong place. At the thresholds
of the stored rule it still finds far fewer places than ours (311 against 5,565 on Venman; 313 against 677 on
DigiForests). The reason is the pose, not the retrieval: section 8.

## 6. Results, stage 2: trained on the map session

For each map session (Venman V-01..V-04: one image per 1 m, 2,013-3,465 images; DigiForests 2023-03 of C1, D2, M2:
477 / 256 / 784 scans) one training on that session only, with the settings frozen in stage 1 (start from the public
weights, learning rate 1e-4, 39 epochs for Wild-Places and 20 for DigiForests, the weights of the last epoch; no
search). Pairs within the session only. Weights frozen in commit `129f3d3` (checksums in
`configs/forest/bevplace_frozen.json`). One threshold per data set from its development pair with the weights of its
map (Venman q04_m03 with V-03: 174 inliers; DigiForests C1 2023-10 with C1: 70), committed in `70f25fd` before the
report pairs; it holds for all maps of the data set.

| Data (report set) | Row | Threshold | Found 1 m / answered outside 1 m, 5 deg | R@1 5 m | (a) place / pose (A, W) | (b) found / near / wrong place | R100 (a) / (b) % | ms per query |
|---|---|---|---|---|---|---|---|---|
| Venman, 11 pairs | public KITTI weights | 144 | 41 / 0 | 24.1% (1,331) | 41 / 41 (41, 0) | 41 / 0 / 0 | 20.8 / 14.4 | 69 |
| Venman, 11 pairs | retrained on other forest places | 186 | 311 / 17 | 96.4% (5,320) | 328 / 311 (328, 0) | 311 / 17 / 0 | 95.7 / 60.1 | 20 |
| Venman, 11 pairs | **trained on the map session** | 174 | **96 / 4** | **95.7% (5,282)** | 100 / 100 (100, 0) | 100 / 0 / 0 | 90.7 / 56.2 | 20 |
| DigiForests, 5 sessions (in map) | public KITTI weights | 53 | 227 / 26 | 35.1% (436) | 253 / 227 (253, 0) | 227 / 26 / 0 | 38.1 / 27.6 | 110 |
| DigiForests, 5 sessions (in map) | retrained on other forest places | 74 | 313 / 30 | 68.6% (853) | 343 / 315 (343, 0) | 315 / 28 / 0 | 67.7 / 55.0 | 89 |
| DigiForests, 5 sessions (in map) | **trained on the map session** | 70 | **248 / 26** | **63.2% (785)** | 274 / 248 (274, 0) | 248 / 26 / 0 | 55.8 / 45.7 | 40 |

Per pair, trained on the map session (found 1 m / answered outside 1 m, 5 deg; R@1 5 m): Venman q01_m02 15 / 0
(98.8%), q01_m03 21 / 1 (99.8%), q01_m04 10 / 0 (96.5%), q02_m01 8 / 0 (98.7%), q02_m03 3 / 3 (96.1%), q02_m04 0 / 0
(92.7%), q03_m01 13 / 0 (97.2%), q03_m02 0 / 0 (91.5%), q03_m04 17 / 0 (96.1%), q04_m01 9 / 0 (97.2%), q04_m02 0 / 0
(88.9%); development q04_m03 16 / 0 (97.6%). DigiForests C1 2024-07 2 / 0 (60.7%), D2 2023-10 115 / 0 (65.0%), D2
2024-07 9 / 2 (34.3%), M2 2023-10 98 / 19 (85.4%), M2 2024-07 24 / 5 (78.6%); development C1 2023-10 76 / 0 (70.8%).
No answer lies beyond 15 m.

Reading: training on the map session is not an upper bound here. It gives about the same retrieval as the weights of
stage 1 (R@1 95.7% against 96.4% on Venman, 63.2% against 68.6% on DigiForests) and fewer accepted answers (96 against
311; 248 against 313). A map session has no pairs across sessions (stage 1 on Karawatha had 66% of its positives from
other sessions), and the accepted answers are again limited by the pose (section 8): without a threshold 2,792 of the
5,583 Venman first answers are within 1 m and 5 deg in 3D, 3,948 in 2D (oracle diagnosis); the development threshold
174 is set by an answer at 0.81 m, 6.2 deg in 3D and 0.2 deg of yaw. The times per query differ between runs because
the GPU was shared (the stage-1 DigiForests run ran beside a training).

## 7. Training time

Sum of the wall times of the training pieces (one GPU, 32 GB, shared with the jobs of two other agents; about 8.4 GB of
GPU memory per piece; 97% utilisation when alone). An epoch of 3,000 anchors takes 2.9-3.3 minutes.

| Stage | Runs | GPU minutes |
|---|---|---|
| 1, Wild-Places | kitti 1e-5 / kitti 1e-4 / random 1e-4, 40 epochs each | 117 / 117 / 116 = 350 |
| 1, DigiForests | kitti 1e-5 / kitti 1e-4 / random 1e-4, 40 epochs each | 39 / 37 / 37 = 113 |
| 2, Wild-Places maps | V-01 / V-02 / V-03 / V-04, 39 epochs each | 87 / 91 / 114 / 88 = 380 |
| 2, DigiForests maps | C1 / D2 / M2 2023-03, 20 epochs each | 8 / 4 / 13 = 25 |
| Sum | | 868 (14.5 h; budgets 10 h and 8 h) |

The image caches (8-bit, 201 x 201) take 0.74 GB (Wild-Places stage 1), 0.06 GB (DigiForests) and 0.46 GB (stage 2);
the weights 5.5 MB per file. The map parts of the test runs (global descriptors and local features) take 2.3 GB per
row, the per-epoch weights of all runs 2.7 GB (`bevforest/runs`).

## 8. What did not work

- **The pose limits the row, not the retrieval.** On Venman the retrained first candidate is within 5 m for 96.4% of the
  in-map queries, but the accepted answers are 311 of 5,583. Diagnosis (oracle: it reads the ground truth), the first
  answers of the 11 report pairs without a threshold: 3,075 within 1 m and 5 deg in 3D, 4,376 within 1 m and 5 deg of
  yaw; 1,301 are right in 2D and tilted by 5-10 deg in 3D (BEVPlace++ estimates x, y and yaw; roll and pitch come from
  the query levelled from its own ground and from the map keyframe; on the slopes of Venman the ground plane is not
  horizontal). The development threshold is set by such answers: the highest-scoring answer outside the limits of
  q04_m03 has 186 inliers, 0.79 m, 6.2 deg in 3D and 0.3 deg of yaw. With a yaw-only check on the development pair the
  threshold would be 146 and the report pairs would give 1,176 found in 2D, 42 answers outside the 2D limits and none
  beyond 15 m (diagnosis only, not a row: the stored protocol counts in 3D for every row). The public-weights row has
  the same limit (its development threshold 144 is set by an answer at 0.86 m, 5.8 deg in 3D, 0.8 deg of yaw).
- On DigiForests the development threshold (74) is set by an answer at 1.14 m; without a threshold 197 of the 1,243
  in-map first answers of the report sessions lie beyond 15 m, so the threshold must stay high. Session C1 2024-07
  gets no answer (R@1 39.6%).
- The start from random weights (no ImageNet weights on disk) stays below the start from the public weights on both
  forests (Wild-Places 87.6% against 93.8%; DigiForests 88.5% against 96.2%) and is still rising after 40 epochs.
- The held-out part of DigiForests (revisits within one walk of plot m5) saturates (170-176 of 183 for both starts from
  the public weights), so it separates the settings and epochs only weakly.
- The first version of the session-pose check kept an ICP sample only if more than half of its points lay within
  0.3 m after alignment; the sparse submaps rarely reach that, also within a session (9 of 40). The criterion was
  replaced by every ICP with at least 50 correspondences before any training ran.

## 8a. Row checked on x, y and yaw (user request of 2026-12-11)

BEVPlace++ estimates x, y and yaw; roll and pitch of its answer come from the levelled scans (section 8). This row
checks its answers on these three numbers only: position error = horizontal distance, rotation error = yaw error. The
threshold comes from the development pair by the stored rule with the same check (no answer outside 1 m and 5 deg of
yaw). Counts of the report pairs, form (b): found within 2 m and 5 deg of yaw / near / wrong place beyond 15 m; R100 =
recall at 100% precision by a full sweep of the score, all queries. Script:
[bev_forest_se2.py](../scripts/baseline_scale/bev_forest_se2.py) (lead recount from the stored per-query files; its
3D lines reproduce the rows of sections 5 and 6). The rows of ours are checked in 3D.

| Row | Venman threshold | Venman (b) found / near / wrong | Venman R100 (b) % | DigiForests threshold | DigiForests (b) found / near / wrong | DigiForests R100 (b) % |
|---|---|---|---|---|---|---|
| Ours, final design (3D check) | - | 5,567 / 16 / 0 | 99.7 | - | 784 / 9 / 0 | 74.0 |
| BEVPlace++, retrained on other forest places, 3D check | 186 | 311 / 17 / 0 | 60.1 | 74 | 315 / 28 / 0 | 55.0 |
| **BEVPlace++, retrained on other forest places, x, y, yaw** | 146 | 1,218 / 0 / 0 | 93.5 | 74 | 343 / 0 / 0 | 61.7 |
| BEVPlace++, trained on the map session, 3D check | 174 | 100 / 0 / 0 | 56.2 | 70 | 248 / 26 / 0 | 45.7 |
| BEVPlace++, trained on the map session, x, y, yaw | 162 | 179 / 0 / 0 | 87.1 | 70 | 274 / 0 / 0 | 52.0 |
| BEVPlace++, public KITTI weights, 3D check | 144 | 41 / 0 / 0 | 14.4 | 53 | 227 / 26 / 0 | 27.6 |
| BEVPlace++, public KITTI weights, x, y, yaw | 135 | 59 / 0 / 0 | 20.2 | 53 | 253 / 0 / 0 | 32.3 |

Without a threshold, the first answers of the retrained row within 2 m and 5 deg of yaw: 5,264 of 5,583 (Venman) and
941 of 1,441 (DigiForests); beyond 15 m: 200 and 321. The fixed threshold of the row is set by one development answer,
so the accepted answers (1,218) stay far below the answers that a full sweep of the score reaches (93.5% of 5,583).

## 9. Commands

From the repository root; every job under `scripts/tools/mem_run.sh` (at most 10 GB), GPU jobs under
`scripts/tools/gpu_lock.sh shared`.

```bash
bash scripts/baseline_scale/bev_forest_prep.sh                       # image caches wp, df; Karawatha pose check
bash scripts/baseline_scale/bev_forest_chain.sh 0 df_kitti_1e-5:df:kitti:1e-5:40 df_kitti_1e-4:df:kitti:1e-4:40 \
     df_random_1e-4:df:random:1e-4:40
bash scripts/baseline_scale/bev_forest_chain.sh 1 wp_kitti_1e-5:wp:kitti:1e-5:40 wp_kitti_1e-4:wp:kitti:1e-4:40 \
     wp_random_1e-4:wp:random:1e-4:40
uv run python scripts/baseline_scale/bev_forest_train.py summary     # validation.md and the choice
uv run python scripts/baseline_scale/bev_forest_train.py freeze --name rt_digiforests --run df_kitti_1e-4 --epoch 20
uv run python scripts/baseline_scale/bev_forest_train.py freeze --name rt_wildplaces --run wp_kitti_1e-4 --epoch 39
uv run python scripts/baseline_scale/forest.py wp --method bevplace_rt --only q04_m03      # development pair alone
uv run python scripts/baseline_scale/bev_forest_train.py threshold --method bevplace_rt --data wp   # then commit
uv run python scripts/baseline_scale/forest.py wp --method bevplace_rt                    # report pairs once
uv run python scripts/baseline_scale/forest.py df --method bevplace_rt --only c1_2023-10
uv run python scripts/baseline_scale/bev_forest_train.py threshold --method bevplace_rt --data df
uv run python scripts/baseline_scale/forest.py df --method bevplace_rt
bash scripts/baseline_scale/bev_forest_stage2.sh                     # stage 2: caches and the seven trainings
bash scripts/baseline_scale/bev_forest_freeze2.sh
# then the same development / threshold / report sequence with --method bevplace_map
uv run python scripts/baseline_scale/bev_forest_table.py             # tables.md (all rows, both count forms)
uv run python scripts/baseline_scale/forest.py table                 # forest.md (per pair, every method)
uv run python scripts/baseline_scale/bev_forest_se2.py               # section 8a: rows checked on x, y and yaw
```

(`uv run` stands for `env -u PYTHONPATH uv run`; `export WORK_ROOT=... BOREAS_ROOT=...` as in the rules.)
