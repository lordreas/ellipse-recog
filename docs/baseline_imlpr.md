# ImLPR as a baseline on the six LiDAR test sets

Agent "imlpr", 2026-12-10, branch `next/imlpr` (from `devel` at 3881f61). ImLPR (Jung, Fu, Fallon, Kim, Conference on
Robot Learning (CoRL) 2025, arXiv 2505.18364) is a learned retrieval method. A range image of the scan with three
channels goes into a DINOv2 vision transformer (ViT-S/14) with convolutional adapters. SALAD aggregation gives one
descriptor per scan (8,448 values, unit length). The method gives no pose. Code: `scripts/imlpr/`. Outputs:
`data/work/demos/imlpr/` and the stored layout of the other baselines (method name `imlpr`).

## Summary

- **Count form (b)** (all queries, found within 2 m and 5 deg) at the frozen thresholds, KITTI global localisation /
  KITTI loop closure / MulRan loop closure / MulRan across sessions / NCLT / MulRan Sejong:
  - ImLPR found 1,367 / 1,420 / 4,908 / 1,458 / 913 / 6,471, with 55 / 56 / 0 / 60 / 5 / 189 wrong places and
    0 control answers.
  - BEVPlace++ found 2,102 / 2,242 / 6,963 / 2,823 / 19,872 / 9,561.
  - Ours (single scan) found 2,466 / 2,958 / 9,890 / 2,886 / 20,858 / 9,579.
  - ImLPR finds the least of the three rows on every set and has 365 false answers in total (BEVPlace++ 522, ours 1).
- **Retrieval alone is strong on MulRan.** Recall@1 without a threshold (the papers' metric), ImLPR against BEVPlace++:
  MulRan loop closure 94.8 against 91.6%, across sessions 83.0 against 73.8%, Sejong 83.4 against 77.9%. On KITTI it is
  94.2 against 99.4% (BEVPlace++ is trained on KITTI 00); on NCLT 76.2 against 92.2%.
- **The decision is weak.** The only score is the descriptor similarity of the first candidate. Wrong places reach
  similarities of 0.91-0.96 on development, so the thresholds at zero wrong places remove most right answers. On NCLT
  only 913 queries remain found. Recall at 100% precision (full sweep, form (b)) is 0.1-29.6%.
- **No pose.** The answer is the pose of the retrieved map entry. Many right places therefore land 2-15 m off (near)
  or fail the 5-degree check (NCLT: 1,261 within 2 m, 913 within 2 m and 5 deg).
- **Run time** (full chain, median, development sets): KITTI 136.2 ms, NCLT 60.3 ms, MulRan 50.2 ms. The range image on
  the processor takes 44-130 ms of it, the network 5.0-5.2 ms. BEVPlace++ needs 12.9-16.5 ms and ours (single scan)
  6.6-7.5 ms on the same sets.
- **Map size**: 33,792 bytes per map entry, 23-47 MB per km of map path.
- **Sanity check** (the paper's MulRan DCC protocol): recall@1 0.892 on average against the paper's 0.865.

## 1. Set-up

| Item | Value |
|---|---|
| Code | github.com/minwoo0611/ImLPR, commit 97368e0182f0b3395a6dbd0f98121c32b6f72d25 (2025-09-25 release), GitHub tar archive, SHA-256 10e87f0901e58bc2bbddfe209dcb7803618e57b874132c4d20f14d3130a91da2; unpacked to `data/work/envs/imlpr/src`, used unchanged |
| Licence | the repository has no licence file and the README states none (used for evaluation only, not redistributed) |
| Checkpoint | `ImLPR_default.pth`, the README link (Google Drive file 1GQ6acDDXuKtLAEIY8kwoNvEwAcKK0xv8), fetched by the user in a browser: 102,894,266 bytes, SHA-256 1f70df7774f0cc5fef5261371abe266b84757db9e29c900f65c534cac7528df5. Trained by the authors on HeLiPR Ouster DCC04-06, KAIST04-06, Riverside04-06; no training or fine-tuning here |
| DINOv2 code | the authors' model calls `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`; the same hub code from github.com/facebookresearch/dinov2 commit 7764ea0f912e53c92e82eb78a2a1631e92725fc8 (Apache-2.0, SHA-256 c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b), loaded locally without its pretrained weights; every weight comes from the checkpoint (checked: no missing and no unexpected key) |
| Environment | `data/work/envs/imlpr/venv`: Python 3.11, torch 2.15.0 (CUDA 13), NumPy 2.4.4, SciPy 1.17.1, OpenCV 5.0.0.93, scikit-learn 1.9.1; no xFormers (the DINOv2 code then uses the attention of torch) |
| Repeat | `scripts/imlpr/setup.sh all` (the checkpoint step needs a Google Drive answer without "Quota exceeded") |

## 2. Input settings per sensor

The range image ("RIV", H x W x 3: reflectivity, range, normal ratio) is a vectorised port of the authors'
`preprocess/generate_riv_images.py` (`scripts/imlpr/riv.py`). On one scan per sensor the port gives the authors' image.
The largest difference is 1.5e-5 of 255 on MulRan and KITTI. On NCLT, 10 of 32,000 normal-ratio pixels differ: the
cause is ties of equally distant neighbours at the 5 mm resolution of the NCLT points. The network input follows the
authors' `eval/evaluate.py`: 28 columns of the other side are added at each side, the height is resized to 126 rows by
linear interpolation (the authors' setting for MulRan), and the values are divided by 255.

| Setting | MulRan (Ouster OS1-64) | KITTI (Velodyne HDL-64E) | NCLT (Velodyne HDL-32E) |
|---|---|---|---|
| Points | every point of the file, also the 40% without return (the authors' reader) | every point | every valid point; moved to the beam centre (body frame offset (0.002, -0.004, -0.957) m, checked on the data: the elevation of each laser is then constant to 0.07 deg); axes x forward, y left, z up; not levelled |
| Rows | ring index = point index mod 64 (the authors' reader); 64 rows | **linear over the data sheet field +2 to -24.8 deg** (development choice, section 4); 64 rows | laser id ordered by elevation; 32 rows (the sensor hangs upside down: the even ids look up, +30.9 to +10.9 deg) |
| Columns | 1,022 (azimuth) | 1,022 | 1,022 |
| Range scale | 120 m (authors) | 120 m (data sheet) | 100 m (data sheet) |
| Reflectivity channel | min(i, 4,096) / 4,096 x 255 (authors' reader) | reflectance (0..1) x 255 | **255 - intensity** (development choice, section 4) |
| Normal ratio | k = 25 neighbours (paper, appendix A), 15 m limit (authors' script) | as MulRan | as MulRan |

Our readers (`scripts/lidar_benchmarks/data.py`, `kitti.py`) drop the intensity. For MulRan they also drop the points
within 1 m, which breaks the ring order. ImLPR therefore reads the raw files itself (`riv.load_raw`, `riv.parse`). The
linear KITTI rows leave empty rows where the real beams are more than 0.42 deg apart (the lower block of the HDL-64E).

## 3. Sanity check (the paper's MulRan DCC protocol)

Intra-session retrieval on DCC01, DCC02 and DCC03 (`eval.py sanity`), as the authors' `eval/evaluate.py` with
`preprocess/generate_test_sets_img.py`: frames every 3 m, queries from 90 s after the first frame on, database entries
older than the query by more than 60 s, true neighbours within 10 m. The paper's numbers are from its Table 7.

| Sequence | scans (3 m) | queries | recall@1, here | recall@1, paper | max F1, here | max F1, paper |
|---|---|---|---|---|---|---|
| DCC01 | 1,389 | 755 | 0.938 | 0.909 | 0.970 | 0.965 |
| DCC02 | 1,216 | 619 | 0.864 | 0.861 | 0.942 | 0.945 |
| DCC03 | 1,548 | 879 | 0.874 | 0.825 | 0.936 | 0.918 |
| Mean | 4,153 (paper 4,328) | | **0.892** | **0.865** | 0.949 | 0.943 |

The value is 2.7 points above the paper's. The input pipeline reproduces the paper. No value was changed after this
check, and it was used for no choice (lead's rule). DCC02 and DCC03 are test queries of our MulRan sets; they were
read here in the paper's retrieval form only.

## 4. Development: input choices and frozen thresholds

Development data as the protocol documents (KITTI 07, 09, 13, 15, 16, 18 and the negatives 03, 04, 10; MulRan
Riverside03 and Riverside01 -> 03; NCLT 2012-05-26 and 2012-08-20). Two input choices (lead's grid), each decided by
recall@1 of the papers' rule (first candidate within 5 m, over the queries with a map entry within 5 m):

| Choice | Option | Recall@1 on development | Chosen |
|---|---|---|---|
| KITTI rows (both KITTI tasks pooled: global localisation 1,308 positives, loop closure 1,332) | linear over +2 to -24.8 deg | 95.61% (global 96.56, loop closure 94.67) | **yes** |
| | nearest beam of the nominal HDL-64E table | 95.15% (global 95.80, loop closure 94.52) | |
| NCLT intensity (9,802 positives) | as stored (0..255; median 255) | 76.09% | |
| | 255 - intensity | 88.77% | **yes** |

Thresholds: the largest similarity of a wrong place (beyond 15 m) or a control answer on development. The rule
answers if the score is above it, the rule of the stored baselines. The values are written to each task's
`thresholds.json` under `imlpr`. Frozen with the two choices in commit bd00145
(`configs/lidar_benchmarks/imlpr_frozen.json`) before the first test run.

| Task | Threshold (cosine similarity) | Development at the threshold: found / near / wrong; control answers | Without a threshold: found / within 2 m | Median similarity of the found answers |
|---|---|---|---|---|
| KITTI global localisation | 0.9279 | 963 / 71 / 0; 0 (3,018 queries) | 980 / 1,071 | 0.982 |
| KITTI loop closure | 0.9377 | 969 / 49 / 0; 0 (13,679) | 992 / 1,101 | 0.983 |
| MulRan loop closure | 0.9641 | 1,110 / 6 / 0; 0 (5,301) | 1,968 / 1,981 | 0.969 |
| MulRan across sessions (also Sejong) | 0.9146 | 0 / 0 / 0; 0 (5,301) | 0 / 0 | - |
| NCLT | 0.9362 | 59 / 67 / 0; 0 (11,012) | 2,885 / 5,935 | 0.871 |

On NCLT development the largest wrong-place similarity (0.936) lies above the median similarity of the found answers
(0.871). The rule of zero wrong places therefore keeps 59 found answers. The MulRan across-sessions development pair
has no answer within 2 m at any threshold (113 queries with an entry within 5 m; the same for every stored baseline).

## 5. Results of the six test sets

Each test sequence ran once (2026-12-10, 20:00-21:33), at the frozen values. Map entries, queries, exclusions and
control queries are those of the stored learned baselines (`scripts/imlpr/rows.py`). Rows of ours (final design:
single scan and accumulation, thresholds from the map) and BEVPlace++ are the stored test rows. All counts come from
`eval.py tables` (`data/work/demos/imlpr/tables.json`).

Queries per set: 7,135 / 17,135 / 21,421 / 8,140 / 27,970 / 18,235. Positives of the papers' rule (a map entry within
5 m; MulRan loop closure 3 m): 2,040 / 2,181 / 7,648 / 6,520 / 24,168 / 16,899. Queries with overlap of at least 20%:
2,983 / 4,363 / 11,033 / 5,341 / 26,768 / 15,493.

**Form (a), the papers' rule: true by place (within R) / by pose (2 m, 5 deg); answers (of them beyond R)**

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 1,506 / 1,367; 1,506 (0) | 1,566 / 1,420; 1,566 (0) | 4,931 / 4,908; 4,931 (0) | 2,982 / 1,458; 3,412 (430) | 1,370 / 913; 1,406 (36) | 7,469 / 6,471; 7,787 (318) |
| Ours, single scan | 1,963 / 1,963; 1,963 (0) | 2,056 / 2,056; 2,056 (0) | 7,379 / 7,352; 7,379 (0) | 4,532 / 2,779; 5,403 (871) | 19,812 / 19,565; 19,812 (0) | 10,419 / 9,577; 10,544 (125) |
| Ours, accumulation | 1,958 / 1,944; 1,958 (0) | 2,050 / 2,035; 2,050 (0) | 7,325 / 7,276; 7,340 (15) | 4,467 / 2,710; 5,353 (886) | 21,889 / 20,488; 21,909 (20) | 11,366 / 10,406; 11,473 (107) |
| BEVPlace++ | 1,996 / 1,983; 1,996 (0) | 2,135 / 2,119; 2,135 (0) | 6,736 / 6,732; 6,736 (0) | 4,265 / 2,821; 4,992 (727) | 19,742 / 19,405; 19,760 (18) | 10,418 / 9,561; 11,036 (618) |

**Form (b), all queries, full check: found / near / wrong; control answers**

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 1,367 / 139 / 55; 0 | 1,420 / 146 / 56; 0 | 4,908 / 23 / 0; 0 | 1,458 / 1,995 / 60; 0 | 913 / 489 / 5; 0 | 6,471 / 1,855 / 189; 0 |
| Ours, single scan | 2,466 / 0 / 0; 0 | 2,958 / 0 / 0; 0 | 9,890 / 27 / 1; 0 | 2,886 / 3,422 / 0; 0 | 20,858 / 268 / 0; 0 | 9,579 / 1,942 / 0; 0 |
| Ours, accumulation | 2,709 / 14 / 0; 0 | 3,282 / 15 / 1; 0 | 10,057 / 121 / 0; 0 | 2,861 / 3,488 / 0; 0 | 22,105 / 1,567 / 0; 0 | 10,413 / 2,107 / 0; 0 |
| BEVPlace++ | 2,102 / 13 / 0; 0 | 2,242 / 16 / 2; 0 | 6,963 / 4 / 0; 0 | 2,823 / 2,586 / 47; 0 | 19,872 / 355 / 9; 0 | 9,561 / 2,124 / 464; 0 |

**Form (c), all queries, position only: found within 2 m / near / wrong beyond 15 m; control answers**

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 1,493 / 13 / 55; 0 | 1,556 / 10 / 56; 0 | 4,926 / 5 / 0; 0 | 1,473 / 1,980 / 60; 0 | 1,261 / 141 / 5; 0 | 6,478 / 1,848 / 189; 0 |
| Ours, single scan | 2,466 / 0 / 0; 0 | 2,958 / 0 / 0; 0 | 9,890 / 27 / 1; 0 | 2,886 / 3,422 / 0; 0 | 21,101 / 25 / 0; 0 | 9,579 / 1,942 / 0; 0 |
| Ours, accumulation | 2,719 / 4 / 0; 0 | 3,294 / 3 / 1; 0 | 10,057 / 121 / 0; 0 | 2,861 / 3,488 / 0; 0 | 23,353 / 319 / 0; 0 | 10,413 / 2,107 / 0; 0 |
| BEVPlace++ | 2,102 / 13 / 0; 0 | 2,245 / 13 / 2; 0 | 6,963 / 4 / 0; 0 | 2,823 / 2,586 / 47; 0 | 20,122 / 105 / 9; 0 | 9,561 / 2,124 / 464; 0 |

**Form (d), queries with a scan overlap of at least 20% (docs/eval_overlap.md), full check: found / near / wrong;
recall %**

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 1,352 / 139 / 37; 45.3 | 1,405 / 146 / 23; 32.2 | 4,908 / 23 / 0; 44.5 | 1,457 / 1,097 / 60; 27.3 | 913 / 489 / 5; 3.4 | 6,385 / 613 / 189; 41.2 |
| Ours, single scan | 2,460 / 0 / 0; 82.5 | 2,957 / 0 / 0; 67.8 | 9,889 / 27 / 0; 89.6 | 2,886 / 1,158 / 0; 54.0 | 20,858 / 261 / 0; 77.9 | 9,408 / 26 / 0; 60.7 |
| Ours, accumulation | 2,609 / 14 / 0; 87.5 | 3,159 / 15 / 0; 72.4 | 9,952 / 120 / 0; 90.2 | 2,861 / 1,165 / 0; 53.6 | 22,084 / 1,528 / 0; 82.5 | 10,237 / 57 / 0; 66.1 |
| BEVPlace++ | 2,093 / 7 / 0; 70.2 | 2,233 / 10 / 2; 51.2 | 6,963 / 4 / 0; 63.1 | 2,823 / 1,082 / 47; 52.9 | 19,872 / 351 / 9; 74.2 | 9,429 / 233 / 410; 60.9 |

**Recall at 100% precision (%), full sweep of the score over all rows (control answers false): forms (a) / (b) / (c)
/ (d)**

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 77.2 / 18.9 / 20.2 / 44.7 | 75.6 / 8.2 / 8.8 / 31.9 | 71.4 / 29.6 / 30.1 / 57.4 | 0.1 / 4.2 / 4.2 / 6.4 | 0.1 / 0.8 / 1.0 / 0.9 | 0.1 / 0.1 / 0.1 / 0.1 |
| Ours, single scan | 96.3 / 34.7 / 34.7 / 82.8 | 94.7 / 17.7 / 17.7 / 69.6 | 99.4 / 45.9 / 45.9 / 89.2 | 0.0 / 38.3 / 38.3 / 58.3 | 82.5 / 76.8 / 77.7 / 80.2 | 1.8 / 78.5 / 78.5 / 91.0 |
| Ours, accumulation | 96.1 / 38.7 / 38.8 / 88.7 | 94.2 / 18.3 / 18.4 / 69.5 | 61.0 / 48.1 / 48.1 / 92.1 | 0.0 / 39.9 / 39.9 / 60.5 | 45.8 / 82.7 / 87.6 / 86.3 | 5.2 / 75.1 / 75.1 / 87.1 |
| BEVPlace++ | 99.7 / 29.7 / 29.7 / 70.6 | 99.7 / 12.0 / 12.0 / 46.8 | 90.4 / 33.6 / 33.6 / 65.3 | 0.0 / 16.8 / 16.8 / 25.6 | 64.6 / 61.5 / 62.2 / 64.3 | 1.1 / 11.9 / 11.9 / 13.7 |

**Recall@1 without a threshold (%), the papers' retrieval metric** (`recall.py`; ours has no ranked list)

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| ImLPR | 94.2 (1,921 of 2,040) | 92.6 (2,020 of 2,181) | 94.8 (7,250 of 7,648) | 83.0 (5,414 of 6,520) | 76.2 (18,405 of 24,168) | 83.4 (14,101 of 16,899) |
| BEVPlace++ | 99.4 (2,028 of 2,040) | 99.4 (2,167 of 2,181) | 91.6 (7,003 of 7,648) | 73.8 (4,809 of 6,520) | 92.2 (22,286 of 24,168) | 77.9 (13,166 of 16,899) |

**ImLPR per test sequence, form (b), found / near / wrong** (`data/work/demos/imlpr/per_seq.json`):
- KITTI global localisation 00 594 / 40 / 0, 02 213 / 27 / 42, 05 306 / 59 / 12, 06 254 / 10 / 1, 08 0 / 3 / 0.
- KITTI loop closure 00 654 / 61 / 20, 02 213 / 22 / 28, 05 299 / 55 / 7, 06 254 / 8 / 1, 08 0 / 0 / 0.
- MulRan loop closure KAIST01 1,023 / 5 / 0, KAIST02 793 / 3 / 0, KAIST03 1,685 / 8 / 0, DCC03 550 / 5 / 0,
  Riverside02 857 / 2 / 0.
- MulRan across sessions DCC02 277 / 1,233 / 0, Riverside02 1,181 / 762 / 60.
- NCLT 2012-02-04 561 / 305 / 1, 03-17 279 / 127 / 0, 06-15 23 / 11 / 0, 09-28 5 / 13 / 1, 11-16 45 / 33 / 3,
  2013-02-23 0 / 0 / 0.
- Sejong02 6,471 / 1,855 / 189.

KITTI 08 is driven against the direction of its map. ImLPR answers 3 of its queries above the threshold (global
localisation) and finds none.

## 6. Reading

- ImLPR finds fewer queries than BEVPlace++ and ours on all six sets, in every count form. Its false answers (365 over
  the six sets: 55 / 56 / 0 / 60 / 5 / 189 wrong places, 0 control answers) are fewer than those of BEVPlace++ (522).
  Ours has 1 (single scan) and 1 (accumulation).
- The decision step limits the row. Without a threshold, ImLPR ranks the right place first more often than
  BEVPlace++ on the three MulRan sets (94.8 / 83.0 / 83.4% against 91.6 / 73.8 / 77.9%). This agrees with the paper's
  MulRan claim. Its only score, the descriptor similarity, does not separate right from wrong places. Wrong places reach
  0.91-0.96 on development, against a median of 0.87-0.98 for the found answers. BEVPlace++ verifies the first
  candidate with local features (RANSAC inliers); ours verifies with landmark geometry.
- Without a pose step the answer carries the error of the map entry spacing and the heading of the map drive. On NCLT
  (a Segway on campus paths in both directions) 1,261 answers lie within 2 m but only 913 also within 5 deg. The near
  answers of MulRan across sessions (1,995) are largely right places 2-15 m off, as for every method on that set.
- NCLT is the weakest set: retrieval recall@1 76.2% (development 88.8%), and the development threshold keeps 3.4% of
  the counted queries.

## 7. Run time

Full chain per query, from the scan file's content in host memory to the answer (`timing.py`, `all.sh time`). Stages:
- parse: points, intensity, ring;
- range image: k nearest neighbours of every point on 5 processor threads (SciPy kd-tree), singular values of the
  neighbours in 5 slices on threads (NumPy), projection of the three channels;
- network input: padding, resize, scaling;
- network: upload and network, with the wait;
- search: one matrix product with all map descriptors on the GPU, the largest similarity, index and score to the host.

Not included: reading the file, loading the map. Development sets of docs/runtime_cuda.md section 10.5, 400 evenly
spread queries each, 1 warm-up and 3 timed runs per query, the median per query. The table gives median / 90% value
over the queries. Exclusive GPU lock, 2026-12-10 23:33-23:42, RTX 5090 and Ryzen 7 9800X3D, no other job on the
machine (processor 92% idle outside the run; the load average of 7-8 comes from blocked kernel threads of a network
mount). A first round at 21:44-22:07, while other agents' processor jobs ran, gave 135.8 / 59.4 / 50.2 ms
(`data/work/demos/imlpr/timing_under_load/`). The timed descriptors equal the stored ones (largest difference 0.0).

| Set (map entries) | Total | Parse | Range image | Network input | Network | Search | GPU memory (peak; map descriptors) |
|---|---|---|---|---|---|---|---|
| KITTI 13, stage-1 form (1,417) | **136.2** / 151.9 | 0.35 | 129.9 / 146.1 | 0.66 | 5.23 | 0.09 | 0.22 GB; 0.05 GB |
| NCLT 2012-05-26 -> 2012-01-15 (6,749) | **60.3** / 79.8 | 1.36 | 53.4 / 72.4 | 0.19 | 5.18 | 0.20 | 0.40 GB; 0.23 GB |
| MulRan Riverside03 -> Riverside01 (4,547) | **50.2** / 57.3 | 0.39 | 44.0 / 51.0 | 0.61 | 4.99 | 0.16 | 0.33 GB; 0.15 GB |

Same sets, docs/runtime_cuda.md table 10.5a (median): BEVPlace++ 16.51 / 13.84 / 12.94 ms; ours single scan (A)
6.57 / 7.45 / 6.65 ms. The network of ImLPR alone (5.0-5.2 ms) is faster than that of BEVPlace++ (10.1-10.4 ms); the
range image step, the authors' normal ratio with k = 25 neighbours per point, makes the chain 3-8 times slower than
BEVPlace++. The test rows store per-query times from the descriptor jobs: range image on one thread, network under
shared GPU use. Their medians (wall_s 155-595 ms) are not the run time of this section.

## 8. Map size

One float32 descriptor of 8,448 values per map entry: 33,792 bytes (the pose apart). Per km of map path
(`eval.py mapsize`, `data/work/demos/imlpr/mapsize.json`):

| Map | Entries | km | MB | MB per km |
|---|---|---|---|---|
| KITTI 00 / 02 / 05 / 06 / 08, global localisation (every frame of the map range) | 3,000 / 3,400 / 1,000 / 600 / 1,000 | 2.29 / 3.62 / 0.72 / 0.66 / 0.87 | 101 / 115 / 34 / 20 / 34 | 44.2 / 31.7 / 47.1 / 30.6 / 38.7 |
| KITTI loop closure (every frame) | 4,541 / 4,661 / 2,761 / 1,101 / 4,071 | 3.71 / 5.07 / 2.20 / 1.23 / 3.21 | 153 / 158 / 93 / 37 / 138 | 30.1-42.8 |
| MulRan, one entry per 1 m (DCC01, Riverside01, Sejong01, loop-closure sequences) | 3,645-17,536 | 4.9-23.2 | 123-593 | 22.8-25.5 |
| NCLT 2012-01-15, one entry per 1 m | 6,749 | 7.54 | 228 | 30.3 |

## 9. What did not work

- The released checkpoint could not be fetched by script: Google Drive answered "Quota exceeded" to 14 requests from
  08:24 to 15:43 on 2026-12-10. The user fetched it in a browser.
- Wrong places at similarities above most right answers (NCLT development: the largest wrong place 0.936, the median
  found answer 0.871). No threshold of this score gives many answers without a wrong place.
- The nominal HDL-64E beam table as KITTI rows gave a slightly lower development recall@1 than linear rows (95.15
  against 95.61%). Ring indices from the KITTI point order are not reliable (115 azimuth wraps in 00 against 64 in
  05, 07, 13) and were not tried.

## 9a. First answer of every method without a threshold (user request of 2026-12-11)

Share of the positives of the papers' rule (a map scan within 5 m; 3 m for the MulRan loop closure) whose first answer
lies within that distance, with no acceptance threshold. The answer is what the method gives: the pose of ours, of
BEVPlace++ (after its pose step), UniLGL, EgoNN, Scan Context, STD and BTC, and the pose of the retrieved map scan for
ImLPR. Lead recount from the stored test rows with the loader of the stored tables
([first_answer_table.py](../scripts/lidar_benchmarks/first_answer_table.py)); at the thresholds the same script gives
the stored counts of the papers' rule table. Values in % (count).

| Method | KITTI global (2,040) | KITTI loop (2,181) | MulRan loop (7,648) | MulRan sessions (6,520) | NCLT (24,168) | MulRan Sejong (16,899) |
|---|---|---|---|---|---|---|
| Ours, accumulation | 96.3 (1,964) | 94.7 (2,065) | 98.6 (7,543) | 81.3 (5,300) | **98.5** (23,805) | **97.1** (16,415) |
| Ours, single scan | 96.4 (1,966) | 94.7 (2,066) | **99.7** (7,623) | **83.1** (5,415) | 93.5 (22,587) | 96.5 (16,303) |
| BEVPlace++ | **99.7** (2,034) | **99.7** (2,175) | 96.3 (7,366) | 73.2 (4,773) | 95.4 (23,056) | 79.3 (13,402) |
| UniLGL | 95.6 (1,950) | 95.5 (2,083) | 90.0 (6,884) | 65.0 (4,240) | 80.6 (19,470) | 56.1 (9,472) |
| ImLPR | 94.2 (1,921) | 92.6 (2,020) | 94.8 (7,250) | 83.0 (5,414) | 76.2 (18,405) | 83.4 (14,101) |
| EgoNN | 96.8 (1,975) | 95.8 (2,090) | 97.4 (7,451) | 80.0 (5,214) | 84.1 (20,321) | 96.0 (16,231) |
| Scan Context | 94.9 (1,935) | 94.1 (2,052) | 93.2 (7,128) | 68.2 (4,449) | 61.6 (14,883) | 72.3 (12,219) |
| STD | 76.9 (1,569) | 67.0 (138 of 206) | 56.1 (4,288) | 21.6 (1,410) | 10.3 (2,492) | not run |
| BTC | 48.3 (986) | 37.9 (78 of 206) | 72.3 (5,531) | 64.6 (4,214) | 6.9 (1,663) | 57.2 (9,664) |

STD and BTC answer only for key frames in the KITTI loop closure set (206 positives). BEVPlace++: the first retrieved
map scan alone (before the pose step) is within the distance for 99.4 / 99.4 / 91.6 / 73.8 / 92.2 / 77.9% (section 5).
The same first answers within 2 m and 5 deg, % of the positives: ours with accumulation 95.5 / 93.9 / 97.6 / 51.9 /
91.3 / 89.4; ours single scan 96.4 / 94.7 / 99.3 / 55.6 / 92.0 / 90.1; BEVPlace++ 99.0 / 98.9 / 95.6 / 47.8 / 91.7 /
70.9; UniLGL 87.1 / 87.5 / 86.3 / 31.3 / 56.3 / 36.1; EgoNN 96.1 / 95.1 / 97.0 / 56.7 / 81.9 / 89.5; Scan Context
86.1 / 85.5 / 88.2 / 32.3 / 49.0 / 56.3; ImLPR 67.6 / 66.1 / 84.5 / 30.5 / 25.5 / 54.8 (the pose of its retrieved map
scan).

## 10. Commands

    scripts/imlpr/setup.sh all            # code, environment, checkpoint
    scripts/imlpr/all.sh sanity           # DCC descriptors, the paper's protocol (check of the port only)
    scripts/imlpr/all.sh dev              # development descriptors, input choices, rows, thresholds, timing lists
    cp data/work/demos/imlpr/frozen.json configs/lidar_benchmarks/imlpr_frozen.json   # commit (done: bd00145)
    scripts/imlpr/all.sh test             # each test sequence once; eval.py tables and mapsize
    scripts/imlpr/all.sh time             # full-chain timed runs (exclusive lock)
    env KITTI_POSES=semantic python scripts/imlpr/recall.py      # recall@1 without a threshold
    # readers: overlap.py table|sweep, map_null.py final, u_test_eval.py, sejong_eval.py, common_thr.py,
    # scripts/viz/ablations_{results,pr,matrix}.py list 'imlpr'; lc_eval.py / xs_eval.py / eval_kitti.py tables print it
