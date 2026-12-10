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

(pending)

## 5. Results, stage 1: retrained on other forest places

(pending)

## 6. Results, stage 2: trained on the map session

(pending)

## 7. Training time

(pending)

## 8. What did not work

(pending)

## 9. Commands

(pending)
