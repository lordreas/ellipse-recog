# UniLGL as a baseline row on the six LiDAR test sets

Agent "unilgl", 2026-12-10, branch `next/unilgl` (from `devel` at 3881f61). Brief:
`data/work/demos/_status/brief_unilgl.md`; rules: `agent_rules_v6.md`. Code: [scripts/unilgl/](../scripts/unilgl/).
Outputs: `data/work/demos/unilgl/` and the stored layout of the baselines (method name `unilgl`).

**State.** No result of UniLGL exists yet. The released weights (`checkpoint_epoch_19.pth.tar`) are on the data
repository of Nanyang Technological University (NTU) behind a guestbook form; by rule 10 they were not fetched
(section 1.3). Everything else is ready and was run end to end with random weights (section 7): the set-up, the input
readers with intensity, the wrapper, the runners of all six test sets in the stored layout, the development steps, the
threshold rule, the tables in the three count forms, the run-time measurement and the reader lines. When the file is
in place, `scripts/unilgl/run_all.sh` runs the steps in order (section 8).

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

### 1.3 Weights: blocker

The README links one data repository for the data, the DINO weights and the checkpoint
(`researchdata.ntu.edu.sg/privateurl.xhtml?token=...`). The dataset page lists `checkpoint_epoch_19.pth.tar` (TAR
archive, 249.0 MB, MD5 `8290e35f6a6d854e5cd2396fe23e7650`, "File Access: Public") and states: "Upon downloading files
the guestbook asks for the following information ... Account Information". The guestbook is a web form (name, e-mail,
institution); rule 10 excludes it, and the brief forbids another copy. Nothing was downloaded from the data
repository. **The user fetches the file and puts it at `data/work/envs/unilgl/ckpt/checkpoint_epoch_19.pth.tar`**;
`setup_env.sh` then prints its MD5 for the check against the value above.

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
chosen per sensor on development data by the number of top-1 answers within 2 m and 5 deg (recall@1 at 5 m as the
tie break): KITTI on the stage-1 development queries (07, 09, 13, 15, 16, 18; 3,018 queries), MulRan on Riverside01 ->
Riverside03 (5,301 queries); `run_all.sh choice`. **Not run (weights missing).**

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
`ntu_night_08` against `ntu_day_02`, `ntu_day_10`, `ntu_night_13`. On the T9 drive
(`datasets/mcd`): `ntu_day_01` (a training session of the released weights), `ntu_day_02`, `ntu_day_10`, Livox Mid-70
bags only, no `ntu_night_08`. By the brief the check moves to a KITTI development sequence: recall@1 and pose error of
UniLGL on the stage-1 queries of KITTI 13 against the BEVPlace++ row. **Not run (weights missing).**

## 5. Development and frozen values

Procedure (prepared, `run_all.sh dev`; nothing of it ran with the released weights):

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

Stage 1 runs with the SemanticKITTI poses (the primary pose file since 2026-12-03) on development and test data; the
stored stage-1 thresholds of the other baselines came from development runs with the KITTI poses (section 2R of
docs/kitti_baselines.md).

## 6. Stored map size

Authors' form of a map entry: global descriptor (384 x float32 = 1,536 B), the two images (2 x 201 x 201 uint8 =
80,802 B; the authors store PNG files) and the 0.1 m cloud as LAZ. Measured on 200 evenly spread entries of the maps of
the timing sets (`run_unilgl.py size`; intensity factors of candidate set a; the bytes do not depend on the weights):

| Map | Entries (per km) | Cloud: points, LAZ bytes (mean) | Bytes per entry | MB per km | Descriptors alone, MB per km |
|---|---|---|---|---|---|
| KITTI 13, frames 0-1416 (1.21 km) | 1,417 (1,169) | 46,292, 308,332 | 390,670 | 456.8 | 1.80 |
| NCLT 2012-01-15, one per 1 m (7.54 km) | 6,749 (896) | 25,100, 188,135 | 270,473 | 242.2 | 1.38 |
| MulRan Riverside01, one per 1 m (6.43 km) | 4,547 (707) | 25,559, 205,651 | 287,989 | 203.7 | 1.09 |

For comparison (docs/baseline_scale.md section 4.6): BEVPlace++ 96-103 MB per km in full, ours 1.2 MB per km.
Storing the patch tokens instead of the images (2 x 384 x 28 x 28 in half precision, 1.2 MB per entry) would save the
second network pass but needs about four times the bytes.

## 7. What was verified without the weights (random weights, `--dry`)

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

## 8. Commands (in this order, once the checkpoint is in place)

    scripts/unilgl/run_all.sh setup      # prints the checkpoint MD5 (expected 8290e35f6a6d854e5cd2396fe23e7650)
    scripts/unilgl/run_all.sh choice     # intensity candidates; then eval_unilgl.py freeze --intensity ...; commit
    scripts/unilgl/run_all.sh dev        # development runs, devscore; then rescore, thresholds,
                                         # freeze --score ... --with-thresholds; commit before the test runs
    scripts/unilgl/run_all.sh test       # each test sequence once (shared GPU lock, chunks of at most 3,000 queries)
    scripts/unilgl/run_all.sh time       # 400 queries per sensor, exclusive lock
    scripts/unilgl/run_all.sh tables     # data/work/demos/unilgl/tables.md, counts_b.json

Estimated machine time: descriptor tables of about 100,000 entries, 25 minutes; about 160,000 queries at 80-100 ms,
4-5 hours; intensity choice 25 minutes.

## 9. Results

UniLGL: not run, the weights are missing (section 1.3). The tables below are the output of `eval_unilgl.py tables`
on the stored rows (`data/work/demos/unilgl/tables_stored_check.md`); the UniLGL row fills from its runs. Test sets:
KITTI global localisation (stage 1, SemanticKITTI poses; 00, 02, 05, 06, 08), KITTI loop closure (part A, the same
sequences), MulRan loop closure (KAIST01-03, DCC03, Riverside02), MulRan across sessions (DCC01 -> 02, Riverside01 ->
02), NCLT (six sessions against 2012-01-15), MulRan Sejong (Sejong01 -> 02, two control sets). R = 5 m (MulRan loop
closure 3 m). Ours: the final design with the thresholds from the map; BEVPlace++: its frozen development thresholds.

**Form (a), papers' rule**: TP by place / by pose (answers on positives, of them beyond R); R100 (a) %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 1,958 / 1,944 (1,958, 0); 96.1 | 2,050 / 2,035 (2,050, 0); 94.2 | 7,325 / 7,276 (7,340, 15); 61.0 | 4,467 / 2,710 (5,353, 886); 0.0 | 21,889 / 20,488 (21,909, 20); 45.8 | 11,366 / 10,406 (11,473, 107); 5.2 |
| Ours, single scan (final design) | 1,963 / 1,963 (1,963, 0); 96.3 | 2,056 / 2,056 (2,056, 0); 94.7 | 7,379 / 7,352 (7,379, 0); 99.4 | 4,532 / 2,779 (5,403, 871); 0.0 | 19,812 / 19,565 (19,812, 0); 82.5 | 10,419 / 9,577 (10,544, 125); 1.8 |
| BEVPlace++ | 1,996 / 1,983 (1,996, 0); 99.7 | 2,135 / 2,119 (2,135, 0); 99.7 | 6,736 / 6,732 (6,736, 0); 90.4 | 4,265 / 2,821 (4,992, 727); 0.0 | 19,742 / 19,405 (19,760, 18); 64.6 | 10,418 / 9,561 (11,036, 618); 1.1 |
| UniLGL | not run | not run | not run | not run | not run | not run |

**Form (b), all queries**: found / near / wrong, c = control answers; R100 (b) %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,709 / 14 / 0, c 0; 38.7 | 3,282 / 15 / 1, c 0; 18.3 | 10,057 / 121 / 0, c 0; 48.1 | 2,861 / 3,488 / 0, c 0; 39.9 | 22,105 / 1,567 / 0, c 0; 82.7 | 10,413 / 2,107 / 0, c 0; 75.1 |
| Ours, single scan (final design) | 2,466 / 0 / 0, c 0; 34.7 | 2,958 / 0 / 0, c 0; 17.7 | 9,890 / 27 / 1, c 0; 45.9 | 2,886 / 3,422 / 0, c 0; 38.3 | 20,858 / 268 / 0, c 0; 76.8 | 9,579 / 1,942 / 0, c 0; 78.5 |
| BEVPlace++ | 2,102 / 13 / 0, c 0; 29.7 | 2,242 / 16 / 2, c 0; 12.0 | 6,963 / 4 / 0, c 0; 33.6 | 2,823 / 2,586 / 47, c 0; 16.8 | 19,872 / 355 / 9, c 0; 61.5 | 9,561 / 2,124 / 464, c 0; 11.9 |
| UniLGL | not run | not run | not run | not run | not run | not run |

**Form (c), scan overlap of at least 20%**: found / near (2-15 m) / wrong among the counted queries; recall %; false
answers over all queries; R100 by the full sweep %.

| Method | KITTI global localisation | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | MulRan Sejong |
|---|---|---|---|---|---|---|
| Ours, accumulation (final design) | 2,609 / 4 / 0; 87.5; 0; 88.7 | 3,159 / 3 / 0; 72.4; 1; 69.5 | 9,952 / 120 / 0; 90.2; 0; 92.1 | 2,861 / 1,165 / 0; 53.6; 0; 60.5 | 22,084 / 298 / 0; 82.5; 0; 86.3 | 10,237 / 57 / 0; 66.1; 0; 87.1 |
| Ours, single scan (final design) | 2,460 / 0 / 0; 82.5; 0; 82.8 | 2,957 / 0 / 0; 67.8; 0; 69.6 | 9,889 / 27 / 0; 89.6; 1; 89.2 | 2,886 / 1,158 / 0; 54.0; 0; 58.3 | 20,858 / 20 / 0; 77.9; 0; 80.2 | 9,408 / 26 / 0; 60.7; 0; 91.0 |
| BEVPlace++ | 2,093 / 7 / 0; 70.2; 0; 70.6 | 2,233 / 7 / 2; 51.2; 2; 46.8 | 6,963 / 4 / 0; 63.1; 0; 65.3 | 2,823 / 1,082 / 47; 52.9; 47; 25.6 | 19,872 / 103 / 9; 74.2; 9; 64.3 | 9,429 / 233 / 410; 60.9; 464; 13.7 |
| UniLGL | not run | not run | not run | not run | not run | not run |

Form (b) counts as near every answer within 15 m that is not found (also within 2 m with more than 5 deg); form (c)
counts 2-15 m, as `overlap.py table`. Run time (section 8 step `time`): not measured.

## 10. Reader lines added

`overlap.py` (METHODS), `u_test_eval.py` (BASE), `map_null.py` (`cmd_final` list), `lc_eval.py`, `xs_eval.py`,
`eval_kitti.py` (METHODS, NAMES), `sejong_eval.py` (METHODS, NAMES; a method without Sejong rows returns no frame; the
route figure gets a third row of panels when a seventh method has rows), `scripts/viz/ablations_pr.py` (curve),
`ablations_results.py` (row from `data/work/demos/unilgl/counts_b.json` when it exists), `ablations_matrix.py`
(panel from the UniLGL descriptor table of KITTI 00 when it exists). No figure of the Notion page was made again.

## 11. What did not work

- The released weights could not be fetched within the rules (section 1.3).
- The MCD sanity check: no pair of the paper's table is on disk (section 4).
