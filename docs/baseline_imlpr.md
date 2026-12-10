# ImLPR as a baseline on the six LiDAR test sets

Agent "imlpr", 2026-12-10, branch `next/imlpr` (from `devel` at 3881f61). ImLPR (Jung, Fu, Fallon, Kim, Conference on
Robot Learning (CoRL) 2025, arXiv 2505.18364) is a learned retrieval method: a range image of the scan with three
channels goes into a DINOv2 vision transformer (ViT-S/14) with convolutional adapters; SALAD aggregation gives one
descriptor per scan (8,448 values, unit length). It gives no pose. Code: `scripts/imlpr/`; outputs
`data/work/demos/imlpr/` and the stored layout of the other baselines (method name `imlpr`).

## 1. Set-up

| Item | Value |
|---|---|
| Code | github.com/minwoo0611/ImLPR, commit 97368e0182f0b3395a6dbd0f98121c32b6f72d25 (2025-09-25 release), GitHub tar archive, SHA-256 10e87f09...a91da2; unpacked to `data/work/envs/imlpr/src`, used unchanged |
| Licence | the repository has no licence file and the README states none (used for evaluation only, not redistributed) |
| DINOv2 code | the authors' model calls `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`; the same hub code from github.com/facebookresearch/dinov2 commit 7764ea0f (Apache-2.0, SHA-256 c27dcdaf...4aed4b), loaded locally without its pretrained weights: every weight comes from the ImLPR checkpoint (loading checks that no key is missing or unexpected) |
| Checkpoint | `ImLPR_default.pth` (trained by the authors on HeLiPR Ouster DCC04-06, KAIST04-06, Riverside04-06), the Google Drive link of the README |
| Environment | `data/work/envs/imlpr/venv`: Python 3.11, torch 2.15.0 (CUDA 13), NumPy 2.4.4, SciPy 1.17.1, OpenCV 5.0.0.93, scikit-learn 1.9.1; no xFormers (the DINOv2 code then uses the attention of torch) |
| Repeat | `scripts/imlpr/setup.sh all` |

## 2. Input settings per sensor

The range image ("RIV", H x W x 3: reflectivity, range, normal ratio) is a vectorised port of the authors'
`preprocess/generate_riv_images.py` (`scripts/imlpr/riv.py`). On one scan per sensor the port gives the authors' image
(largest difference 1.5e-5 of 255 on MulRan and KITTI; NCLT: 10 of 32,000 normal-ratio pixels differ, from ties of
equally distant neighbours at the 5 mm resolution of the NCLT points). The network input follows the authors'
`eval/evaluate.py`: 28 columns of the other side added at each side, the height resized to 126 rows by linear
interpolation (the authors' setting for MulRan), divided by 255.

| Setting | MulRan (Ouster OS1-64) | KITTI (Velodyne HDL-64E) | NCLT (Velodyne HDL-32E) |
|---|---|---|---|
| Points | every point of the file, also the 40% without return (the authors' reader) | every point | every valid point; moved to the beam centre (body frame offset (0.002, -0.004, -0.957) m, checked on the data: the elevation of each laser is then constant to 0.07 deg); axes x forward, y left, z up; not levelled |
| Rows | ring index = point index mod 64 (the authors' reader); 64 rows | elevation over the data sheet field +2 to -24.8 deg; 64 rows | laser id ordered by elevation; 32 rows (the sensor hangs upside down: the even ids look up, +30.9 to +10.9 deg) |
| Columns | 1,022 (azimuth) | 1,022 | 1,022 |
| Range scale | 120 m (authors) | 120 m (data sheet) | 100 m (data sheet) |
| Reflectivity channel | min(i, 4,096) / 4,096 x 255 (authors' reader) | reflectance (0..1) x 255 | intensity (0..255): choice on development data (section 4) |
| Normal ratio | k = 25 neighbours (paper, appendix A), 15 m limit (authors' script) | as MulRan | as MulRan |

Our readers (`scripts/lidar_benchmarks/data.py`, `kitti.py`) drop the intensity and, for MulRan, the points within
1 m (which breaks the ring order); ImLPR therefore reads the raw files itself (`riv.load_raw`, `riv.parse`).

## 3. State on 2026-12-10: no result, the checkpoint could not be fetched

The released checkpoint is only on Google Drive (README link, file id `1GQ6acDDXuKtLAEIY8kwoNvEwAcKK0xv8`; the data
folder of the README holds the same file id). Every request from 08:24 to 15:43 (ten attempts, eight of them hourly by
`scripts/imlpr/chain.sh weights`) was answered with "Google Drive - Quota exceeded" ("too many users have viewed or
downloaded this file recently ... up to 24 hours"). No mirror and no login were used (rule 10). Therefore no descriptor
was computed with the released weights, no development or test sequence was evaluated, and sections 4 to 8 are empty.
Everything else is in place: `scripts/imlpr/all.sh dev` starts the whole development phase as soon as
`scripts/imlpr/setup.sh weights` gets the file (or as soon as the file is placed at
`data/work/envs/imlpr/weights/ImLPR_default.pth`; a torch checkpoint starts with the bytes "PK", an HTML answer is
refused).

Checked without the weights (random weights or random stand-in descriptors; nothing of it is a result):
- the range image port against the authors' loops (section 2);
- network build and speed: ViT-S/14 with adapters and SALAD, input 3 x 126 x 1,078, 25.7 M parameters, 10.5 ms per
  scan at batch 1 on the RTX 5090 (the paper: 18.1 ms on an RTX 3090), 0.17 GB of GPU memory; batch 16 against batch 1:
  largest difference 7e-7;
- descriptor job, result rows in the lc.py layout and `lc_eval.py show` on KITTI 04 (271 scans; rows deleted after);
- `eval.py sanity` and `eval.py nclt_variant` on stand-in descriptors (the 3 m sampling of the paper's protocol gives
  4,153 DCC scans against the paper's 4,328);
- `eval.py tables` on the stored rows of ours and BEVPlace++ reproduces the stored counts of every set (form (b):
  docs/map_null.md 13.1 and 15.1, docs/baseline_scale.md 5; form (d) and its full sweep: docs/eval_overlap.md 3 and 4).

Time of the range image on one processor thread (from the file content in memory to the network input, median of the
pipeline test): KITTI 0.55-0.67 s, MulRan 0.19 s, NCLT 0.08-0.12 s per scan; most of it is the normal ratio (k nearest
neighbours of every point and a singular value decomposition per point). With 5 threads one KITTI scan takes about
0.18 s (neighbours 57 ms, singular values 36 ms). The full chain of section 7 is therefore dominated by the range image
on the processor, not by the network.

## 4. Protocol of the runs (prepared, fixed before any evaluation)

- **Method rule**: the authors' code and checkpoint unchanged; one descriptor per scan; the answer is the stored pose
  of the map entry with the largest descriptor similarity (dot product of unit vectors, the order of the authors' L2
  search), without a yaw offset and without registration. Score = that similarity; also stored: the second largest,
  the map frame of the answer, the times (range image, network, search).
- **Map entries and queries** as the stored learned baselines (`scripts/imlpr/rows.py`): KITTI global localisation
  every frame of the map range, queries of the split (`kitti.py`); KITTI loop closure every frame, query i sees the
  frames j < i - 100; MulRan loop closure entries and queries one per 1 m, entries older than 90 s; across sessions
  map one per 1 m of the map session, queries one per 1 m; NCLT map 2012-01-15 one per 1 m, queries one per 1 m;
  control queries every 10th query (KITTI loop closure every 10th frame) against the map of another place (KITTI
  global localisation: every query); Sejong as docs/baseline_scale.md section 5.
- **Development data**: as the protocol documents (KITTI 07, 09, 13, 15, 16, 18 and the negatives 03, 04, 10; MulRan
  Riverside03 and Riverside01 -> 03; NCLT 2012-05-26 and 2012-08-20; Sejong takes the MulRan across-sessions value).
- **Free choices on development data**: only the NCLT intensity channel: as stored or inverted (255 - i; the paper
  inverts and rescales it without a formula), the larger recall@1 at 5 m on the NCLT development sessions decides
  (`eval.py nclt_variant`). The KITTI projection is the data-sheet field as the brief sets it; a ring index from the
  point order is not reliable in KITTI (64 azimuth wraps in 07, 13, 05 but 115 in 00), so it was not tried.
- **Thresholds**: per task, the largest score of a wrong place (beyond 15 m) or control answer on development
  (`common_thr` convention: answer if the score is above it), written to the task's `thresholds.json` under `imlpr`
  and to `data/work/demos/imlpr/frozen.json`; committed as `configs/lidar_benchmarks/imlpr_frozen.json` before the
  test phase (`all.sh test` refuses otherwise).
- **Sanity check before development**: `eval.py sanity`, the paper's MulRan DCC protocol (intra-session, frames every
  3 m, queries from 90 s on, entries older by 60 s, positives within 10 m; paper: recall@1 0.909 / 0.861 / 0.825,
  mean 0.865). It reads DCC02 and DCC03 (test queries of our MulRan sets) only in the paper's retrieval form; no value is
  chosen on it.
- **Count forms** (`eval.py tables`): (a) the papers' rule, (b) all queries with the full check (2 m and 5 deg), (c)
  all queries with the position check only ("position only": found within 2 m, wrong beyond 15 m), (d) queries with a
  scan overlap of at least 20%; recall at 100% precision by a full sweep for each; beside the stored rows of ours
  (single scan, accumulation) and BEVPlace++.
- **Run time** (`timing.py`, `all.sh time`): median full chain per query on the development sets of
  docs/runtime_cuda.md section 10.5 (KITTI 13, NCLT 2012-05-26, MulRan Riverside03; 400 evenly spread queries, 1
  warm-up and 3 timed runs each, exclusive lock): parse, range image (5 threads), network input, network, search on the
  GPU; GPU memory; a check that the timed descriptors equal the stored ones.
- **Map size**: 8,448 float32 values = 33,792 bytes per map entry (pose apart); per km from the entries and the path of
  each test map (`eval.py mapsize`).

## 5. Sanity check

Not run (section 3).

## 6. Development results and frozen thresholds

Not run (section 3).

## 7. Results of the six test sets

Not run (section 3).

## 8. Run time and map size

Not run (section 3). Map size follows from the descriptor alone: 33.8 kB per map entry, about 34 MB per km of map at
one entry per metre (the MulRan and NCLT maps), against 32 kB of global descriptor plus the local features for
BEVPlace++ (docs/baseline_scale.md section 3).

## 9. Commands

    scripts/imlpr/setup.sh all            # code, environment, checkpoint (refused while Google Drive answers "Quota exceeded")
    scripts/imlpr/all.sh dev              # sanity check, development runs, NCLT choice, thresholds, timing lists
    cp data/work/demos/imlpr/frozen.json configs/lidar_benchmarks/imlpr_frozen.json   # then commit
    scripts/imlpr/all.sh test             # test descriptors and rows (each test sequence once), tables, map size
    scripts/imlpr/all.sh time             # full-chain timed runs (exclusive lock)
    # readers: overlap.py table|sweep, map_null.py final, u_test_eval.py, sejong_eval.py, scripts/viz/ablations_pr.py,
    # ablations_matrix.py plot list the method 'imlpr'; lc_eval.py / xs_eval.py / eval_kitti.py tables print it
