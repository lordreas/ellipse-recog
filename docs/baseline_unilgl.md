# UniLGL as a baseline row on the six LiDAR test sets

Agent "unilgl", 2026-12-10, branch `next/unilgl` (from `devel` at 3881f61). Brief:
`data/work/demos/_status/brief_unilgl.md`; rules: `agent_rules_v6.md`. Code: [scripts/unilgl/](../scripts/unilgl/).
Outputs: `data/work/demos/unilgl/` and the stored layout of the baselines (method name `unilgl`).

**Summary.** UniLGL ran with the released weights (fetched by the user through the data repository's form) on the
six test sets, each test sequence once, with the protocol, the count forms and the run-time rules of the stored
baselines; score, thresholds and input factors were frozen on development data before the first test run (commit
e667717). With a single scan per query and per map entry (the main row of every stored method) UniLGL finds 1,175 /
1,020 / 3,278 / 962 / 7,692 / 1,500 queries (KITTI global localisation / KITTI loop closure / MulRan loop closure /
MulRan across sessions / NCLT / MulRan Sejong; all queries, within 2 m and 5 deg), with 1 / 0 / 0 / 1 / 26 / 99 false
answers. That is 16-56% of the found answers of BEVPlace++ and 16-48% of our single-scan row, on every set. Its retrieval works better than
its decision: the first candidate lies within 5 m for 72-98% of the KITTI stage-1 positives and 68-83% of the NCLT
positives, but the GNC inlier count also reaches 600-1,000 on wrong places of the development data, so the frozen
thresholds (195-1,044 inliers) remove most right answers. Full chain 23-28 ms per query (median), against 13-17 ms for
BEVPlace++ and 6-7 ms for ours (single scan); stored map in the authors' form 197-457 MB per km. On KITTI 07 the
authors' input form (10 scans joined with the ground-truth poses, an oracle input) raises the success from 66% to 80%.

UniLGL (Shen et al., IEEE Transactions on Robotics 2026, arXiv 2507.12194): a top-view image pair (point count and
intensity) of one scan goes into a vision transformer initialised from DINO (a self-supervised vision foundation
model) and fine-tuned; the class token is the global descriptor; the patch tokens of both images match the pixels of
the query to those of the retrieved map scan; the matched cells give 3-D point pairs; a robust solver (graduated
non-convexity with a truncated least-squares cost, GNC-TLS) gives a pose with 6 degrees of freedom (DoF).

## 1. Set-up

### 1.1 Code

- `github.com/shenhm516/UniLGL`, commit `5ef85a8c3ec028edf3eca28d8e48c146c70df48a` (the only commit of `main` on
  2026-12-10), fetched as the archive of GitHub (`codeload.github.com/.../tar.gz/<commit>`), SHA-256
  `81481ab500b973fab314ea85c044fff24c44f1960c28c4915d9d07ddba90b9b9`, unpacked in
  `data/work/envs/unilgl/code/src/` and used read only.
- Licence: the code repository has no licence file. The data repository (DR-NTU (Data), doi:10.21979/N9/RYZYRN,
  unpublished draft opened by the preview link of the README) states CC BY-NC 4.0.
- Training data of the released weights (`train.py`): MCD (ntu_night_08 against ntu_day_01, both scanners), Snail and
  Garden. KITTI, MulRan and NCLT are not in the training data: every test set here is held out for UniLGL.

### 1.2 Environment

`scripts/unilgl/setup_env.sh` (run once; it repeats the download, checks the SHA-256 and builds):

- `data/work/envs/unilgl/venv`: Python 3.12, torch 2.9.1 with CUDA 12.8 (the README's index; the RTX 5090 needs CUDA
  12.8 or newer), numpy 2.2.6, scipy 1.16.3, laspy 2.6.1, lazrs 0.7.0 (the versions of `requirements.txt`). 7.1 GB on
  disk; the files are hard links of the uv cache.
- The C++ module `pcd_utils` of the repository (`utils/`: voxel filter, top-view images, match filter, 3-D matches,
  GNC-TLS) built unchanged with scikit-build-core against the system Eigen 3, OpenCV 4.6, TBB, BLAS and LAPACK.
- Not installed: faiss-gpu (the README installs it from conda). The two exhaustive searches of the authors' evaluation
  are torch matrix products in the wrapper (section 3).
- DINO weights (`dino_deitsmall8_pretrain.pth`) are not needed: `eval.py` loads them and then replaces every parameter
  with the checkpoint (`strict=True`).

### 1.3 Weights

The README links one data repository for the data, the DINO weights and the checkpoint
(`researchdata.ntu.edu.sg/privateurl.xhtml?token=...`). The dataset page lists `checkpoint_epoch_19.pth.tar` (TAR
archive, 249.0 MB, MD5 `8290e35f6a6d854e5cd2396fe23e7650`) behind a guestbook (a web form: name, e-mail,
institution). By rule 10 the agent did not fetch it; the user fetched it through the form on 2026-12-10 and put it at
`data/work/envs/unilgl/ckpt/checkpoint_epoch_19.pth.tar`: 261,129,559 bytes, MD5
`8290e35f6a6d854e5cd2396fe23e7650` (equal to the repository page), SHA-256
`97892fcc4065b4a5ee2d5b839732548ac2a1ee3eb58a2b969e753b8e3b324adc`; epoch 19; it loads into `LDModel_CLS` with
`strict=True` (21.7 million parameters).

## 2. Input per sensor

The input of every query and map scan is the scan as the stored baselines get it in each task, with its intensity:
`scripts/unilgl/readers.py` reads the same files and points as `scripts/lidar_benchmarks/data.py` (KITTI: every point
of `velodyne/<i>.bin`; MulRan: points within 1 m removed; NCLT: invalid and near points removed, levelled with the IMU
roll and pitch, z up, part C.1) and keeps the intensity column. Check: x, y, z equal `D.scan` bit for bit on 3 of 3
scans of a development sequence of each data set (`run_unilgl.py check`).

Pre-processing of the authors, unchanged (`dataset/gen_bev.py`, `eval.py`): crop |x|, |y|, |z| < 40 m; voxel filter
0.1 m (the stored cloud of the pose step, written and read as LAZ: coordinates to 0.1 mm, intensity cast to uint16;
emulated in NumPy, equal to the laspy round trip bit for bit); voxel filter 0.4 m; `getBEV` (range 40 m, cells 0.4 m,
blur 25, median 3, bright-pixel quantile 0.995): a 201 x 201 point-count image and a 201 x 201 intensity image
(maximum intensity over the blurred mean intensity of each cell, intensity capped at 255).

| Sensor | Intensity as stored | Free choice (development data) | Candidates |
|---|---|---|---|
| KITTI, Velodyne HDL-64E | reflectance 0-0.99 (median 0.31) | factor before `getBEV` | 255 (the 0-255 range of the authors' sensors), 1 (as stored) |
| MulRan, Ouster OS1-64 | raw intensity, median 125-250, 99% value 730-1,820, maximum 3,600-4,500 | factor | 1 (raw, as the authors' Ouster scanner of MCD-OS; capped at 255 in `getBEV`), 1/8 |
| NCLT, Velodyne HDL-32E | uint8, 1% value 155-175, median 255 | none | 1 |

The range (40 m) and the cell size (0.4 m) fix the network input (201 x 201 pixels); they are not free. The factor is
chosen per sensor on development data by the number of top-1 answers within 2 m and 5 deg, no threshold (recall@1 at
5 m as the tie break); `run_all.sh choice`, rows `data/work/demos/unilgl/choice_{a,b}/`, summary `choice.json`:

| Sensor, development set | Factor | Top-1 found | Recall@1 at 5 m | Frozen |
|---|---|---|---|---|
| KITTI, stage-1 queries of 07, 09, 13, 15, 16, 18 (3,019; 1,309 with a map frame within 5 m) | 255 | 1,167 | 90.0% | **255** |
| | 1 | 1,165 | 89.4% | |
| MulRan, Riverside01 -> Riverside03 (5,301; 113 with an entry within 5 m) | 1 | 6 | 1.8% | |
| | 1/8 | 12 | 7.1% | **1/8** |
| NCLT | 1 | - | - | **1** |

Frozen in `configs/lidar_benchmarks/unilgl_frozen.json` (commit 701c20e). With the SemanticKITTI poses the split rule
of the development sequence 09 gives map frames 0-1371 and 19 queries (the stored stage-1 rows of the other baselines:
KITTI poses, 0-1372 and 18 queries); the other development splits are equal.

One difference to the authors' data is not a free choice: their images are made from 10 consecutive scans joined with
the ground-truth poses (`gen_bev.sh`, `--bach_size=10`). Here every query is one scan (the protocol of the stored
baselines; no ground truth reaches a query).

## 3. Method and deviations

As the authors' evaluation (`eval_utils/utils_3dof.py`, `utils_6dof.py`), imported from the clone unchanged where
possible (network `LDModel_CLS` with `cls_token_proj=False`; C++ `voxel_filter`, `getBEV`, `filter_matches`,
`localization_gnc_3d_with_all_2d_matches`):

- Global descriptor: the class token (384 values, unit length). Retrieval: the map entry with the largest dot product
  (the order of the L2 distance of `faiss.IndexFlatL2` for unit vectors). Only the first candidate is checked
  (`predictions[query_id][0]`).
- Pose: the network runs again on the candidate's images (as the authors' evaluation); the patch tokens of both
  images (2 x 384 x 28 x 28) are upsampled to 201 x 201 (`interpolate`, bicubic, unit length per pixel); every query
  pixel > 0 of each image is matched to its nearest candidate pixel > 0 by the squared L2 distance of the features and
  kept at a distance of at most 0.2; the matched cells give 3-D points (count image: the point nearest 0.5 m above the
  plane z = 0 in a 3 x 3 cell window; intensity image: the brightest point); GNC-TLS (100 iterations, 1.0 m, weight >
  0.5 for an inlier) gives T_entry_query; Patchwork++ off (`use_patchwork=False` of `eval.py`); fewer than 3 matches:
  no answer. Answer: T_map_query = T_map_entry T_entry_query (no added registration).
- Scores stored per query: `sim` (dot product of the global descriptors of the query and the first candidate) and
  `inliers` (number of GNC-TLS inliers); `score` = the field chosen on development data (section 5).

Deviations, each without an effect on the answer except rounding:

| Upstream | Here | Reason |
|---|---|---|
| `faiss.IndexFlatL2` (global), `faiss.GpuIndexFlatL2` (local) | torch matrix products, the same squared L2 distance, nearest neighbour | faiss-gpu is a conda package |
| `eval_utils.utils.interpolate` imported | the same function copied into the wrapper | its module imports faiss |
| images and LAZ clouds stored per map scan | the map stores the global descriptors; the first candidate's images and cloud are made again from its raw scan at query time (the same functions; the LAZ round trip emulated bit for bit) | disk: 270-390 KB per entry in the authors' form (section 6), about 100,000 entries in all runs |
| run time measured on the stored map form | `run_unilgl.py time` keeps the candidates' images and clouds in host memory | the run time of a stored map |

## 4. Sanity check

No pair of the paper's MCD table is on disk. The paper's pairs (`eval.py`, supplementary Table II): database
`ntu_night_08` against `ntu_day_02`, `ntu_day_10`, `ntu_night_13`. On the T9 drive (`datasets/mcd`): `ntu_day_01` (a
training session of the released weights), `ntu_day_02`, `ntu_day_10`, Livox Mid-70 bags only, no `ntu_night_08`. By
the brief the check moves to KITTI development sequence 07 (stage-1 form: map frames 0-844, 56 queries, all with a map
frame within 5 m; SemanticKITTI poses). Lead decision: the authors' input form, 10 scans joined with the ground-truth
poses, runs beside it as **ORACLE input** (development only; no choice uses it). `run_unilgl.py sanity`,
`eval_unilgl.py sanity`; `data/work/demos/unilgl/sanity_07.json`.

| KITTI 07, 56 queries | Recall@1 at 5 m | Success (top-1 within 2 m and 5 deg) | Median error of the found | ms per query (bulk) |
|---|---|---|---|---|
| UniLGL, single scan (main row) | 64.3% | 66.1% (37) | 0.48 m, 1.17 deg | 82 |
| UniLGL, ORACLE input (10 scans joined with the ground truth) | 69.6% | 80.4% (45) | 0.47 m, 0.86 deg | 228 |
| BEVPlace++ (stored row; answers re-anchored to the SemanticKITTI poses) | 92.9% | 100% (56) | 0.11 m, 0.91 deg | 18 |

The pipeline gives poses within 0.5 m on KITTI; the joined input raises the success by 14 points on this sequence. The
paper's values (MCD, 10 scans joined: recall@1 95-98%, success 71-89%, supplementary Table II) are on other data; on
the six KITTI development sequences the single-scan recall@1 is 90.0% (section 2).

### 4.1 MulRan development pair (check of the lead, 2026-12-10)

The MulRan development numbers (113 positives of 5,301, 6-12 top-1 found) were checked for a fault before any MulRan
threshold was frozen (progress file, 18:15-19:05):

1. Positives: the stored `xs_eval.score_rows` for UniLGL and the stored BEVPlace++ rows alike (entries one per 1 m of
   Riverside01, poses of `data.Mulran`): 113 queries within 5 m, 4,490 within 20 m; distance of a query to its nearest
   entry 5% / 25% / 50% / 75%: 6.5 / 9.0 / 10.9 / 17.5 m (docs/lidar_benchmarks.md B.2: "the two drives share few
   lanes").
2. Candidates: frame ids of the same entry list as the BEVPlace++ rows; the answer is the pose of that entry times the
   relative pose. Riverside03 drives the route against the direction of Riverside01: for first candidates 5-20 m from
   the truth the rotation error of the answer has a median of 168-176 deg for both methods; no nearest-entry pair
   within 12 m has the same direction.
3. Input and pose step (`scripts/unilgl/pose_diag.py`, pairs with a known relative pose): same-direction pairs 2-6 m
   apart inside Riverside01: 13 of 30 within 2 m and 5 deg (KITTI 07: 21 of 30), translation error median 2.0 m (KITTI
   0.6 m); the translation along the road comes out too short, and 10-23% of the pixel matches sit at the same pixel in
   both scans (KITTI: none in 7 of 8 pairs). Inside one session (development loop closure of Riverside03, 2,269
   positives at 3 m): recall@1 71.3%, success 72.9% (BEVPlace++ 84.5%, 85.9%).
4. ORACLE input on the pair (1,500 evenly spread queries):

| Riverside01 -> Riverside03, 1,500 queries | Recall@1 at 5 m (32 pos.) | at 20 m (1,268 pos.) | Top-1 found | Answers within 15 m | Rotation error, median of those |
|---|---|---|---|---|---|
| UniLGL, single scan | 9.4% | 24.8% | 2 | 273 | 164 deg |
| UniLGL, ORACLE input | 18.8% | 41.6% | 27 | 549 | 23 deg |
| BEVPlace++ (stored row) | 12.5% | 14.0% | 26 | 150 | 17 deg |

Reading: no fault in the pipeline. The pair is hard (few queries near an entry, opposite directions), and the single
OS1-64 scan is a weak input for UniLGL: joined scans give 13 times more found answers. The main row stays single scan
(lead decision); no development run was repeated, nothing was changed.

## 5. Development and frozen values

Procedure (`run_all.sh dev`, 2026-12-10 17:44-18:49, 0 failed jobs):

1. Intensity factor per sensor (section 2), frozen in `configs/lidar_benchmarks/unilgl_frozen.json`.
2. All development runs of the stored protocol: stage 1 (KITTI 07, 09, 13, 15, 16, 18 own and control, negatives 03,
   04, 10), part A (loop closure of the same nine sequences, control of 07-18), part B (Riverside03 loop closure,
   Riverside01 -> 03, control of Riverside03 against DCC01), part C (2012-05-26 and 2012-08-20 against 2012-01-15,
   control against KITTI 00).
3. Score: for each development set the threshold by the stored rule (the largest score of a wrong place beyond 15 m or
   of a control or negative answer; accept above it) with each score, and the found answers at it
   (`eval_unilgl.py devscore`). The score with more found answers summed over the five development sets is the
   score of every task (ties: the inlier count, the score of BEVPlace++).
4. One threshold per task by the stored rule (`eval_kitti` rule for stage 1, `lc_eval.py thresholds` for parts A and
   B loop closure, `xs_eval.py thresholds` for MulRan across sessions and NCLT); written under `unilgl` into each
   task's `thresholds.json` (other keys untouched); MulRan Sejong uses the MulRan across-sessions threshold.
5. Commit of `unilgl_frozen.json` and the threshold files before the first test run; then each test sequence once.

Stage 1 runs with the SemanticKITTI poses (the primary pose file since 2026-12-03; lead decision) on development and
test data; the stored stage-1 thresholds of the other baselines came from development runs with the KITTI poses
(section 2R of docs/kitti_baselines.md).

**Score** (found at 0 wrong places and 0 control answers, the threshold by the stored rule with each score):

| Development set | Queries | Inlier count: threshold, found / near / wrong | Descriptor similarity: threshold, found / near / wrong |
|---|---|---|---|
| Stage 1, KITTI 07-18 (+ control, negatives 03, 04, 10) | 3,019 | 674; 625 / 5 / 0 | 0.9759; 400 / 11 / 0 |
| KITTI loop closure 07-18, 03, 04, 10 (+ control) | 13,679 | 846; 523 / 1 / 0 | 0.9759; 421 / 10 / 0 |
| MulRan loop closure Riverside03 (+ control) | 5,301 | 1,044; 773 / 4 / 0 | 0.9842; 162 / 4 / 0 |
| MulRan across sessions Riverside01 -> 03 (+ control) | 5,301 | 508; 0 / 0 / 0 | 0.9709; 0 / 0 / 0 |
| NCLT 2012-05-26, 2012-08-20 (+ control) | 11,012 | 195; 2,292 / 313 / 0 | 0.9629; 252 / 54 / 0 |
| Sum of found | | **4,213** | 1,235 |

Frozen (commit e667717, before the first test run): score = GNC inlier count; accept if the count is above the
threshold of the task: stage 1 674, KITTI loop closure 846, MulRan loop closure 1,044, MulRan across sessions 508
(also MulRan Sejong), NCLT 195. The highest-scoring false answers on development data: stage-1 control queries of KITTI
13 frames 1676-1680 against the map of 15 (642-674 inliers); KITTI 15 loop closure frames 431-441 (626-846 inliers,
66-73 m off); MulRan Riverside03 frames 7031-7077 (786-1,044 inliers). On MulRan across sessions every development
answer within 2 m scores below the highest wrong place (0 found at the threshold), as for every stored baseline
(docs/lidar_benchmarks.md B.2).

## 6. Stored map size

Authors' form of a map entry: global descriptor (384 x float32 = 1,536 B), the two images (2 x 201 x 201 uint8 =
80,802 B; the authors store PNG files) and the 0.1 m cloud as LAZ. Measured on 200 evenly spread entries of the maps of
the timing sets (`run_unilgl.py size`; frozen intensity factors; the bytes do not depend on the weights):

| Map | Entries (per km) | Cloud: points, LAZ bytes (mean) | Bytes per entry | MB per km | Descriptors alone, MB per km |
|---|---|---|---|---|---|
| KITTI 13, frames 0-1416 (1.21 km) | 1,417 (1,169) | 46,292, 308,332 | 390,670 | 456.8 | 1.80 |
| NCLT 2012-01-15, one per 1 m (7.54 km) | 6,749 (896) | 25,100, 188,135 | 270,473 | 242.2 | 1.38 |
| MulRan Riverside01, one per 1 m (6.43 km) | 4,547 (707) | 25,559, 195,924 | 278,262 | 196.8 | 1.09 |

For comparison (docs/baseline_scale.md section 4.6): BEVPlace++ 96-103 MB per km in full, ours 1.2 MB per km.
Storing the patch tokens instead of the images (2 x 384 x 28 x 28 in half precision, 1.2 MB per entry) would save the
second network pass but needs about four times the bytes.

## 7. Pipeline checks with random weights (`--dry`, before the weights were on disk)

The whole chain ran with a seeded random initialisation of the same network (`scripts/unilgl/chain.sh dry --dry
--limit 20`; outputs `data/work/demos/unilgl/dry/`, not results):

- 24 of 24 jobs ended with exit 0 (log `data/work/demos/unilgl/logs/chain_dry_*.log`), 2026-12-10 08:34-08:43.
- Descriptor tables of every entry: KITTI 07, 09, 13, 00; MulRan Riverside03, Riverside01, DCC01; NCLT 2012-01-15
  (about 34,000 entries); 19-20 ms per KITTI entry, 14-15 ms per MulRan entry, the reading from the T9 drive included.
  Deleted after the check (random weights).
- 20 queries of every task form: stage 1 own, control, negative; part A loop closure (the first 100 frames have no
  answer, as the stored rows) and control; part B loop closure (2 query chunks, merged), across sessions, control;
  part C own and control against the KITTI 00 table. Median 76-97 ms per query in these bulk runs (two network passes,
  the candidate's scan read from the T9 drive); GPU peak 0.62-1.12 GB per job (limit 8 GB).
- The rows have the fields of the stored BEVPlace++ rows of each task, plus `sim`, `inliers`, `inlier_ratio`, the
  match counts and the stage times. With the output roots pointed at the dry folder, the readers of the stored runs
  read them: the scoring and labels of `eval_kitti`, `lc_eval`, `xs_eval`, their threshold rule (files of the dry
  folder only), `u_test_eval.frames` and `map_null.test_table` (`eval_unilgl.py drycheck`). No stored threshold file
  was touched.
- `run_unilgl.py time` ran on 10 KITTI 13 queries (stage times recorded; not a run time: random weights change the
  match count, and the lock was shared).
- The table code (`eval_unilgl.py tables`) gives every stored value of ours (single scan, accumulation) and
  BEVPlace++ in forms (a) and (b) of docs/map_null.md sections 13.1 and 15.1 and docs/baseline_scale.md section 5,
  and in form (c) with the full sweep of docs/eval_overlap.md sections 3 and 4 (section 9).

## 8. Commands (in this order)

    scripts/unilgl/run_all.sh setup      # prints the checkpoint MD5 (expected 8290e35f6a6d854e5cd2396fe23e7650)
    scripts/unilgl/run_all.sh choice     # intensity candidates; then eval_unilgl.py freeze --intensity ...; commit
    scripts/unilgl/run_all.sh dev        # development runs, devscore; then rescore, thresholds,
                                         # freeze --score ... --with-thresholds; commit before the test runs
    scripts/unilgl/run_all.sh sanity     # KITTI 07: single scan and ORACLE input; sanity_mulran: Riverside01 -> 03
    python scripts/unilgl/pose_diag.py   # pairs with a known relative pose (venv of UniLGL, GPU lock)
    scripts/unilgl/run_all.sh test       # each test sequence once (shared GPU lock, chunks of at most 3,000 queries)
    scripts/unilgl/run_all.sh time       # 400 queries per sensor, exclusive lock
    scripts/unilgl/run_all.sh tables     # data/work/demos/unilgl/tables.md, counts_b.json
    python scripts/unilgl/eval_unilgl.py perseq      # per test sequence (repository environment)
    python scripts/unilgl/run_unilgl.py size         # stored map bytes (venv of UniLGL)

Machine time used: intensity choice 31 minutes, development 65 minutes, sanity checks 15 minutes, test 3 h 30 min,
timing 19 minutes (exclusive lock).

## 9. Results (test sets, each test sequence once, 2026-12-10 19:05-22:34)

`run_all.sh test`: 101 jobs, 0 failed, no per-query error. Rows in the stored layout, method `unilgl` (section 12).
Tables: `eval_unilgl.py tables` (`data/work/demos/unilgl/tables.md`, `tables.json`, `counts_b.json`); per sequence:
`eval_unilgl.py perseq` (`perseq.json`). Test sets: KITTI global localisation (stage 1, SemanticKITTI poses; 00, 02, 05,
06, 08), KITTI loop closure (part A, the same sequences), MulRan loop closure (KAIST01-03, DCC03, Riverside02), MulRan
across sessions (DCC01 -> 02, Riverside01 -> 02), NCLT (six sessions against 2012-01-15), MulRan Sejong (Sejong01 ->
02, two control sets). R = 5 m (MulRan loop closure 3 m). Ours: the final design with the thresholds from the map;
BEVPlace++ and UniLGL: their frozen development thresholds. R100 = recall at 100% precision by the full sweep of the
score over all rows (control rows count as false answers).

**Form (a), papers' rule**: TP by place / by pose (answers on positives, of them beyond R); R100 (a) %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 1,958 / 1,944 (1,958, 0); 96.1 | 2,050 / 2,035 (2,050, 0); 94.2 | 7,325 / 7,276 (7,340, 15); 61.0 | 4,467 / 2,710 (5,353, 886); 0.0 | 21,889 / 20,488 (21,909, 20); 45.8 | 11,366 / 10,406 (11,473, 107); 5.2 |
| Ours, single scan (final design) | 1,963 / 1,963 (1,963, 0); 96.3 | 2,056 / 2,056 (2,056, 0); 94.7 | 7,379 / 7,352 (7,379, 0); 99.4 | 4,532 / 2,779 (5,403, 871); 0.0 | 19,812 / 19,565 (19,812, 0); 82.5 | 10,419 / 9,577 (10,544, 125); 1.8 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 | 10,418 / 9,561 (11,036, 618); 1.1 |
| **UniLGL** | 1,219 / 1,167 (1,224, 5); 46.1 | 1,051 / 1,016 (1,052, 1); 45.4 | 3,271 / 3,269 (3,272, 1); 42.5 | 2,068 / 961 (2,360, 292); 0.0 | 8,457 / 7,585 (8,563, 106); 1.3 | 1,911 / 1,500 (2,072, 161); 0.4 |

Positives: 2,040 / 2,181 / 7,648 / 6,520 / 24,168 / 16,899.

**Form (b), all queries**: found / near / wrong, c = control answers; R100 (b) %.

| Method | KITTI global localisation (7,135) | KITTI loop closure (17,135) | MulRan loop closure (21,421) | MulRan across sessions (8,140) | NCLT (27,970) | MulRan Sejong (18,235) |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / 1, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | 10,413 / 2,107 / 0, c 0; 75.1 |
| Ours, single scan (final design) | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 9,579 / 1,942 / 0, c 0; 78.5 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 9,561 / 2,124 / 464, c 0; 11.9 |
| **UniLGL** | 1,175 / 57 / 1, c 0; 15.8 | 1,020 / 36 / 0, c 0; 6.9 | 3,278 / 3 / 0, c 0; 22.7 | 962 / 1,446 / 1, c 0; 11.2 | 7,692 / 990 / 22, c 4; 13.4 | 1,500 / 946 / 99, c 0; 1.3 |

Control queries: 7,135 / 1,718 / 2,145 / 815 / 2,799 / 2,146. False answers of UniLGL (wrong places + control
answers): 1 / 0 / 0 / 1 / 26 / 99 (127 in all; BEVPlace++ 522, ours single scan 1, accumulation 1).

**Form (c), scan overlap of at least 20%**: found / near (2-15 m) / wrong among the counted queries; recall %; false
answers over all queries; R100 by the full sweep %.

| Method | KITTI global localisation (2,983) | KITTI loop closure (4,363) | MulRan loop closure (11,033) | MulRan across sessions (5,341) | NCLT (26,768) | MulRan Sejong (15,493) |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,609 / 4 / 0; 87.5; 0; 88.7 | 3,159 / 3 / 0; 72.4; 1; 69.5 | 9,952 / 120 / 0; 90.2; 0; 92.1 | 2,861 / 1,165 / 0; 53.6; 0; 60.5 | 22,084 / 298 / 0; 82.5; 0; 86.3 | 10,237 / 57 / 0; 66.1; 0; 87.1 |
| Ours, single scan (final design) | 2,460 / 0 / 0; 82.5; 0; 82.8 | 2,957 / 0 / 0; 67.8; 0; 69.6 | 9,889 / 27 / 0; 89.6; 1; 89.2 | 2,886 / 1,158 / 0; 54.0; 0; 58.3 | 20,858 / 20 / 0; 77.9; 0; 80.2 | 9,408 / 26 / 0; 60.7; 0; 91.0 |
| BEVPlace++ | 2,093 / 7 / 0; 70.2; 0; 70.6 | 2,233 / 7 / 2; 51.2; 2; 46.8 | 6,963 / 4 / 0; 63.1; 0; 65.3 | 2,823 / 1,082 / 47; 52.9; 47; 25.6 | 19,872 / 103 / 9; 74.2; 9; 64.3 | 9,429 / 233 / 410; 60.9; 464; 13.7 |
| **UniLGL** | 1,170 / 51 / 0; 39.2; 1; 37.6 | 1,015 / 32 / 0; 23.3; 0; 27.0 | 3,278 / 3 / 0; 29.7; 0; 44.0 | 962 / 766 / 1; 18.0; 1; 17.1 | 7,692 / 573 / 22; 28.7; 26; 14.0 | 1,455 / 122 / 69; 9.4; 99; 1.4 |

Form (b) counts as near every answer within 15 m that is not found (also within 2 m with more than 5 deg); form (c)
counts 2-15 m, as `overlap.py table`.

**Per test sequence (UniLGL, form (b) at the frozen threshold; top-1 within 2 m and 5 deg without a threshold;
retrieval recall@1 at 5 m over the queries with a map entry within 5 m, the papers' metric):**

| Set | Sequence: queries, found / near / wrong, top-1 found without threshold, recall@1 at 5 m |
|---|---|
| KITTI global loc. | 00: 1,341, 457 / 1 / 0, 682, 97.9%; 02: 1,061, 157 / 30 / 0, 251, 86.1%; 05: 1,561, 259 / 1 / 0, 520, 94.6%; 06: 301, 187 / 1 / 0, 274, 97.4%; 08: 2,871, 115 / 24 / 1, 251, 72.1% |
| KITTI loop closure | 00: 4,541, 442 / 1 / 0, 825; 02: 4,661, 130 / 20 / 0, 251; 05: 2,761, 206 / 0 / 0, 527; 06: 1,101, 163 / 1 / 0, 304; 08: 4,071, 79 / 14 / 0, 265 |
| MulRan loop closure | KAIST01: 4,226, 671 / 1 / 0, 1,313; KAIST02: 4,216, 544 / 0 / 0, 1,402; KAIST03: 4,222, 1,103 / 0 / 0, 1,972; DCC03: 3,831, 533 / 2 / 0, 978; Riverside02: 4,926, 427 / 0 / 0, 1,360 |
| MulRan across sessions | DCC02: 3,214, 252 / 1,188 / 0, 482, 61.0%; Riverside02: 4,926, 710 / 258 / 1, 1,574, 61.1% |
| NCLT | 2012-02-04: 4,976, 2,099 / 145 / 0, 3,301, 82.7%; 03-17: 5,228, 2,105 / 224 / 11, 3,288, 80.8%; 06-15: 3,635, 681 / 115 / 1, 1,517, 68.1%; 09-28: 5,000, 930 / 175 / 2, 2,053, 70.1%; 11-16: 4,392, 877 / 219 / 0, 1,666, 71.6%; 2013-02-23: 4,739, 1,000 / 112 / 8, 2,162, 68.9% |
| MulRan Sejong | Sejong02: 18,235, 1,500 / 946 / 99, 6,106, 52.3% |

For reference, BEVPlace++ recall@1 at 5 m: KITTI stage 1 100.0 / 99.4 / 98.2 / 100.0 / 99.4 (docs/kitti_baselines.md
2R), NCLT 95.6 / 93.3 / 92.2 / 90.0 / 91.0 / 90.3 (docs/lidar_benchmarks.md C.3).

**Run time** (full chain per query, `run_unilgl.py time`; exclusive GPU lock; 400 evenly spread development queries per
sensor, the sets of docs/runtime_cuda.md section 10.5; 1 warm-up and 3 timed runs per query, the median per query;
median / 90% value over the queries, ms). The time runs from the raw scan in host memory to the answer: top-view images
of the query (processor, C++ of the authors), network of the query (GPU), retrieval (GPU, all map descriptors), the
first candidate's stored images and 0.1 m cloud (host memory, the authors' stored map form, read from memory: about 0
ms), network of the candidate (GPU), feature upsampling and pixel matching (GPU), 3-D matches and GNC-TLS (processor,
C++ of the authors). Not included: reading the scan from disk, the map load. 2026-12-10 23:42-23:45; GPU: RTX 5090,
only two idle desktop programs besides the run; no other job on the machine (processor 92% idle outside the run; the
load average of 7-8 comes from blocked kernel threads of a network mount). A first round at 19:07-19:32, while other
agents' processor jobs ran, gave 28.2 / 23.3 / 24.1 ms (`data/work/demos/unilgl/runtime_under_load/`).

| Set (map) | Total | Images | Network, query | Retrieval | Network, candidate | Matching | 3-D matches and GNC-TLS | GPU peak |
|---|---|---|---|---|---|---|---|---|
| KITTI 13 (1,417 entries) | **27.5** / 35.3 | 7.9 | 5.0 | 0.08 | 4.8 | 3.9 | 4.4 | 0.90 GB |
| NCLT 2012-05-26 -> 2012-01-15 (6,749) | **23.0** / 28.0 | 4.9 | 5.4 | 0.08 | 5.3 | 4.0 | 3.3 | 0.73 GB |
| MulRan Riverside03 -> Riverside01 (4,547) | **24.3** / 28.0 | 6.0 | 5.4 | 0.08 | 5.3 | 4.5 | 3.3 | 0.84 GB |

Same sets in docs/runtime_cuda.md table 10.5a: BEVPlace++ 16.5 / 13.8 / 12.9 ms, ours single scan (A) 6.6 / 7.5 /
6.7 ms. The bulk test runs took 67-80 ms per query (median), because there the first candidate's images and cloud were
made again from its raw scan on the T9 drive (section 3).

**Stored map size**: section 6 (197-457 MB per km in the authors' form, 1.1-1.8 MB per km for the global descriptors
alone).

Reading:
- UniLGL finds fewer queries than BEVPlace++ and ours on every set in every count form, and has more false answers than
  ours (127 against 1-2 over the six sets) and fewer than BEVPlace++ (522).
- The retrieval is close to BEVPlace++ on KITTI 00, 05, 06 (recall@1 95-98%), lower on 02, 08 and NCLT; the top-1
  pose within 2 m and 5 deg without a threshold is about twice the count at the threshold (KITTI stage 1: 1,978
  against 1,175). The decision on the inlier count costs half the right answers: wrong places reach 600-1,000 inliers
  on development data.
- The single scan is not the authors' input form (10 scans joined with ground-truth poses); on KITTI 07 the joined
  oracle input raises the success from 66% to 80%, on the MulRan development pair the top-1 found from 2 to 27 of
  1,500 (section 4).

## 10. Reader lines added

`overlap.py` (METHODS), `u_test_eval.py` (BASE), `map_null.py` (`cmd_final` list), `lc_eval.py`, `xs_eval.py`,
`eval_kitti.py` (METHODS, NAMES), `sejong_eval.py` (METHODS, NAMES; a method without Sejong rows returns no frame; the
route figure gets a third row of panels when a seventh method has rows), `scripts/viz/ablations_pr.py` (curve),
`ablations_results.py` (row from `data/work/demos/unilgl/counts_b.json` when it exists), `ablations_matrix.py`
(panel from the UniLGL descriptor table of KITTI 00 when it exists). No figure of the Notion page was made again.

## 11. What did not work

- The released weights could not be fetched within the rules; the user fetched them (section 1.3).
- The MCD sanity check: no pair of the paper's table is on disk (section 4); KITTI 07 instead.
- A first run of the sanity command stopped with an error in the row builder (a duplicate field); fixed and run again
  (development data only).

## 12. Files

- Per-query rows (method `unilgl`): `data/work/demos/kitti_baselines/sem/runs/unilgl/<00|02|05|06|08>_<own|control>.jsonl`
  (stage 1; development 07-18 own and control, 03, 04, 10 neg); `data/work/demos/lidar_benchmarks/kitti_lc/runs/unilgl/
  <seq>_<lc|control>_main.jsonl`; `.../mulran_lc/runs/unilgl/<seq>_lc_main.jsonl`; `.../mulran_xs/runs/unilgl/
  <DCC02|Riverside02|Sejong02|Riverside03>_own.jsonl`, `<seq>_control.jsonl`, `DCC02_own_ctlSejong01.jsonl`;
  `.../nclt_xs/runs/unilgl/<session>_<own|control>.jsonl`. Each with `.meta.json` (load, GPU peak, factors, score).
- Frozen values: `configs/lidar_benchmarks/unilgl_frozen.json`; thresholds also under `unilgl` in the five
  `thresholds.json` of the tasks.
- Descriptor tables: `data/work/demos/unilgl/desc/release/`; choice rows `choice_{a,b}/`; sanity rows `sanity/`;
  run time `runtime/`; pose diagnosis `pose_diag.json`; logs `logs/`.
