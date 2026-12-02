# Baselines on the Oxford Spires TLS task

Agent "spires-baselines", 2026-12-02, branch `spires-baselines` (from `spires-tls-bench` at cf02dce). Task of the
lead: survey the state of the art in LiDAR (light detection and ranging) place recognition, fix a protocol, and run
the strongest methods with public code against our method on the task of
[spires_tls_bench.md](spires_tls_bench.md) (sections 12 and 15). Our rows are quoted from that report, not run
again.

## Summary

(Written after the runs.)

## 1. State of the art

(Written after the survey.)

## 2. Protocol (fixed on 2026-12-02 before any baseline run)

### 2.1 Task, queries, map

- **Queries**: the queries of the TLS bench (one per 2 m of travel; `items.csv` of `data/work/demos/spires_tls/`).
  Tuning: 1,294 queries (321 indoor, 973 outdoor) of Christ Church 02 and 03, Keble College 02, 03 and 04,
  Observatory Quarter 01. Validation: 928 queries (309 indoor, 619 outdoor) of Christ Church 05, Keble College 05,
  Observatory Quarter 02, run once per method with frozen values. Indoor label as in the bench (`labels.csv`).
  The LOCKED sites (Blenheim Palace, Bodleian Library, New College) are not read.
- **Two query clouds**, as in the report: one scan (de-skewed with the gyro) and the 1 s submap (the scans of the
  last second joined by the scan-to-scan GICP of the bench). Same input for every method: points within 1 m of the
  sensor removed (the operator; the hand-held minimum range of the bench), the cloud levelled with the IMU gravity
  (as our method gets it), the answer turned back into the scan frame. Submaps are stored as 0.05 m voxel centroids
  (the TLS map is made from the same 0.05 m thinning); single scans as recorded. Each method then applies its own
  pre-processing (voxel size, crop) with its published values.
- **Map**: the TLS map as virtual views on the 5 m grid of round 2 (359 / 217 / 134 viewpoints at Christ Church /
  Keble College / Observatory Quarter, 1.6 m above a floor). Single-scan queries use virtual scans (QT64 beam
  pattern, 60 m, from the 0.05 m TLS cloud), submap queries virtual 1 s submaps (5 virtual scans on a 1 m line), the
  same function and viewpoints as our map of form B. The pose of a view is the viewpoint with the site axes (z up).
  The views are computed once and cached (`prepare.py vmap`; median 41,800-49,000 points per virtual scan and
  208,800-244,700 per virtual submap, as in the report).
- **Control**: every query against the map of another development site (Christ Church to Keble College, Keble
  College to Observatory Quarter, Observatory Quarter to Christ Church), as in the report. Every answer there is a
  false positive.
- **Distance of the queries to the grid** (evaluation side): the nearest viewpoint is 2.47 m (tuning) and 2.46 m
  (validation) away (median, 3D); a viewpoint lies within 2 m of 34.0% / 35.8% of the queries and within 5 m of
  86.4% / 86.4%. A method that answers with the pose of a view (place only) can be "found" (2 m) for at most
  about 35% of the queries.

### 2.2 Methods

Selection (reasons in section 1): two classical methods with a 6-degree-of-freedom (DoF) pose and triangle
descriptors (the closest to ours), one classical place descriptor, two learned methods with a pose output.

| Row | Method | Output | Code used |
|---|---|---|---|
| sc | Scan Context (Kim and Kim, IROS 2018) | view + yaw | re-implementation of the repository (`methods/scan_context.py`; 20 rings x 60 sectors, 80 m, ring key, 10 candidates) |
| std | STD, stable triangle descriptor (Yuan et al., ICRA 2023) | 6-DoF | released core (hku-mars/STD 6e5903c), upstream outdoor configuration, served by `scripts/native/runner.cpp` |
| btc | BTC, binary triangle combined descriptor (Yuan et al., T-RO 2024) | 6-DoF | released core (hku-mars/btc_descriptor 742af15), upstream outdoor configuration, same runner |
| bevplace | BEVPlace++ (Luo et al., T-RO 2025) | x, y, yaw (+ z, roll, pitch of the view) | official network (zjuluolun/BEVPlace2 2d0636d), released KITTI weights, first candidate as upstream |
| egonn | EgoNN (Komorowski et al., RA-L 2022) | 6-DoF | official code (jac99/Egonn 84d5cc2), released weights (MulRan and Apollo-SouthBay); needs MinkowskiEngine |

If EgoNN cannot be built for this graphics processor in reasonable time, the reason is recorded and a learned
retrieval network in pure PyTorch with released weights takes its row.

**Amendments of 2026-12-02, written before the first run of the rows they concern:**

- **kiss** (added): KISS-Matcher (Lim et al., ICRA 2025; MIT-SPARK/KISS-Matcher, MIT licence; PyPI `kiss-matcher`
  1.0.2), the training-free global registration that the survey recommends first. The query is registered against
  the whole site map: the views of the 5 m grid joined in the site frame and thinned to 0.1 m (scans for single-scan
  queries, submaps for submap queries); default configuration (voxel 0.3 m, Faster-PFH, graph pruning, GNC solver).
  Output 6-DoF; score = number of final inliers; no ranked views (no recall@N). The released Python interface
  computes the features of both clouds in every call, so the map features are computed again for every query.
- **EgoNN runs on the processor**: MinkowskiEngine 0.5.4 (master 02fc608) does not compile for CUDA 12 with g++ 13,
  the only C++ host compiler of this workstation ("std::__to_address" is ambiguous between libstdc++ and the CUDA C++
  library in `coordinate_map_gpu.cu`, after the include and profiling patches in
  `third_party/MinkowskiEngine/PATCHES_spires_baselines.txt`); the processor build works. EgoNN times are processor
  times (8 threads).
- **STD and BTC keep the upstream outdoor configuration.** The other published configurations (STD
  `config_livox.yaml`, BTC `config_indoor.yaml`) were tried once on a tuning check (below) and were worse. Settings of STD and BTC as in the Boreas runs
of the repository ([boreas_results.md](boreas_results.md)): every view is a candidate (`skip_near_num` off), the best
candidate and its score are always returned (`icp_threshold` 0, the evaluator applies the threshold), plane ICP off
(not part of the place recognition step; a row with it would be named separately).
No method gets an ICP or another registration that it does not have. Learned methods use their public weights as
released; no fine-tuning (a fine-tuning on the development sites is an open decision for the user, section 4).
No baseline has a sequence variant in its release: the baselines are single-view rows. Our rolling-window vote
(section 15 of the report) is shown as a separate, labelled sequence row.

### 2.3 Metrics

- **Place (retrieval)**: a retrieved view is correct if its viewpoint is within **5 m** (3D) of the true sensor
  position (the grid spacing; 5 m is also the KITTI criterion of BEVPlace++). Recall@1 and recall@5 over all
  queries (methods with a ranked list), with the share of queries that have a viewpoint within 5 m as the upper
  bound.
- **Pose**: the method's own pose. Found = within 2 m and 5 deg of the truth; near = answered, not found, within
  15 m; wrong place = beyond 15 m (our criterion). Median error of the found answers.
- **Accept threshold**: each method has its own score: Scan Context 1 - cosine distance; STD and BTC the plane
  verification score; BEVPlace++ and EgoNN the RANSAC inlier count. The threshold is chosen on tuning only: the
  lowest threshold with 0 wrong places on the tuning queries and 0 answers on the tuning control queries (an answer
  is accepted if its score is above the highest score of a wrong or control answer). It is frozen and applied to
  validation and to the validation control. Reported at the threshold: found / near / wrong place, control answers,
  split indoor / outdoor. Also reported: the same counts with every answer accepted (no threshold).
- **Precision-recall**, validation, own and control queries: a query is answered if its score is at least the
  threshold; true positive = answered with a position within 5 m of the truth (place level, the same for every
  method); every answered control query is a false positive; recall = true positives / own queries. From the curve:
  maximum F1 score, average precision (area under the curve), recall at 100% precision. Our curve comes from the
  stored result files of the report (`e2e/val/ss_tsdf@D030_sub_B_ours_gpu_tri_comb.jsonl` and its control `Bc`):
  score = count / max(count of the best rival more than 5 m away, 1) of the first hypothesis where the bound of the
  decision holds (log10 NFA < -2), else not answered; position = the first hypothesis (horizontal distance, as
  stored). At the score 3 this is our decision.
- **Run time** on this workstation (NVIDIA GeForce RTX 5090, AMD Ryzen 7 9800X3D): median per query, split into
  descriptor (front-end), retrieval and pose where the code allows; graphics-processor runs under the exclusive lock.
  Map build time per site and map memory (the stored database: descriptors, key points).
- **Ground truth** is read only by `evaluate.py`. The query cloud, the IMU gravity and the views with their
  viewpoints are the only inputs of a method.

### 2.4 Order

1. Tuning runs (own and control) of every method and cloud; threshold per method and cloud from the tuning runs;
   values written into section 3.0 and committed.
2. Validation and validation control, once per method with the frozen values.

## 3. Results

(Written after the runs.)

## 4. Open decisions

(Written after the runs.)

## Code

- [scripts/spires_baselines/](../scripts/spires_baselines/): `common.py` (paths, queries, views, levelling),
  `prepare.py` (virtual views of the 5 m grid, query cloud cache), `run.py` (method adapters and driver),
  `evaluate.py` (ground truth, metrics, tables, figure), `job.sh` (memory limit and the graphics-processor lock of
  the main checkout), `fetch_code.sh` (third-party code as a tarball of one commit), `env_me.sh` (separate
  environment for MinkowskiEngine). No change to `src/` or to the engine.

## Commands

    J=scripts/spires_baselines/job.sh
    $J vmap shared prepare.py vmap
    $J queries_tune cpu prepare.py queries --split tune --workers 5     # then --split val
    $J sc_tune cpu run.py --method sc --split tune --cloud sub          # also --control, --cloud scan
    scripts/spires_baselines/chain.sh tune cpu sc std btc                # both clouds, own and control
    scripts/spires_baselines/chain.sh tune exclusive bevplace
    scripts/spires_baselines/env_me.sh                                   # ME_CPU=1: processor build
    PY=<WORK_ROOT>/demos/spires_baselines/env/me/bin/python OMP_NUM_THREADS=8 \
        scripts/spires_baselines/chain.sh tune cpu egonn
    scripts/spires_baselines/env_kiss.sh
    PY=<WORK_ROOT>/demos/spires_baselines/env/kiss/bin/python CLOUDS=sub scripts/spires_baselines/chain.sh tune cpu kiss
    env -u PYTHONPATH <main checkout>/.venv/bin/python scripts/spires_baselines/evaluate.py thresholds
    # validation once, with the frozen thresholds: chain.sh val ...; then evaluate.py tables
