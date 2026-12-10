# BEVPlace++ trained on forest data: the retrained forest rows

Branch `next/bevforest` (from `devel` at `3881f61`), 2026-12-10. Code:
[bev_forest_train.py](../scripts/baseline_scale/bev_forest_train.py) (training, validation, freeze),
[bev_forest_chain.sh](../scripts/baseline_scale/bev_forest_chain.sh) (training in pieces),
[forest.py](../scripts/baseline_scale/forest.py) (the stored forest protocol, methods `bevplace_rt` and
`bevplace_map`), [bev_forest_table.py](../scripts/baseline_scale/bev_forest_table.py) (tables). Outputs:
`data/work/demos/baseline_scale/bevforest/` (image caches, runs, `validation.md`, `tables.md`) and the per-query files
in `data/work/demos/baseline_scale/forest/`. Weights: `data/work/models/bevplace_forest/` (checksums in section 4 and
in [configs/forest/bevplace_frozen.json](../configs/forest/bevplace_frozen.json)).

**Summary.** (pending)

## 1. Task

The forest rows of BEVPlace++ in [baseline_scale.md](baseline_scale.md) section 2 use the public weights, which the
authors trained on KITTI sequence 00 (a road). Published re-trainings do better in the forest (BEV-SLD, arXiv
2603.17159, Table 4; TreeLoc++, arXiv 2603.03695). Here BEVPlace++ is trained on forest data with the authors'
training code and values, and the stored forest protocol runs once more with the new weights. Two rows:

- `bevplace_rt`, "retrained on other forest places" (stage 1, the main row): Wild-Places weights trained on Karawatha,
  DigiForests weights trained on the plots that are not test plots. No test scan is used for training or for a choice.
- `bevplace_map`, "trained on the map session" (stage 2, an upper bound for the baseline; the variant "retrained on the
  map" of BEV-SLD): for each map session, weights trained on the scans of that session only, with the settings frozen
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
| DigiForests | plots m1, m3, m4, m5 (one session each, 2023-03; SLAM poses) | every scan: 1,307 | m1 330, m3 408, m4 354 = 1,092 | plot m5 (215 scans): a scan against the scans of m5 more than 60 s apart in time; 183 queries with such a scan within 5 m |

- **Test data is never read in stage 1**: no Venman scan, no scan of the plots C1, D2, M2. The held-out regions of
  Karawatha are the Wild-Places test regions (the polygons of TreeLoc++ `eval.cpp`, `treeloc_data.WILD_K_POLYGONS`); the
  30 m margin keeps the training submaps (radius about 30 m) out of the validation places.
- **Positives and negatives** (upstream values): positives within 5 m (3D), negatives beyond 7 m. Every Wild-Places
  anchor has a positive (median 27; 66% from another session); every DigiForests anchor has one (median 14, same plot
  only: each plot has its own frame, so a scan of another plot is always a negative).
- **Session poses of Karawatha** (needed for pairs across sessions): for each pair of sessions, 40 submaps of the
  training region and the nearest submap of the other session (within 2 m) were aligned by a point-to-point ICP in the
  world frame (a check of the training labels only; no method uses it). The constant offset between two sessions (the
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
- Frozen (commits `83e1d46` DigiForests, `5767a2f` Wild-Places; record in `configs/forest/bevplace_frozen.json`,
  validation table in `configs/forest/bevplace_validation.md`):

| Name | Weights file (`data/work/models/bevplace_forest/`) | Run, epoch | SHA-256 |
|---|---|---|---|
| `rt_wildplaces` | `rt_wildplaces.pth.tar` | wp_kitti_1e-4, 39 | `992d63410c59a010a3c898310db4f95f159e13bc4a538b0a98f21135bfe06498` |
| `rt_digiforests` | `rt_digiforests.pth.tar` | df_kitti_1e-4, 20 | `4a3dbd91c83bd0ac3708fda3f072e4e6b1d42cadbef851486299443f55ecd334` |

- Thresholds (inliers of the RANSAC of the local features; the stored rule on the development pair):
  Wild-Places 186 (commit `9622a61`, before the report pairs; public weights 144), DigiForests 74 (public 53).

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

(pending)

## 7. Training time

(pending)

## 8. What did not work

(pending)

## 9. Commands

(pending)
