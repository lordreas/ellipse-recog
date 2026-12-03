# Baselines on the Oxford Spires TLS task

Agent "spires-baselines", 2026-12-02, branch `spires-baselines` (from `spires-tls-bench` at cf02dce). Task of the
lead: survey the state of the art in LiDAR (light detection and ranging) place recognition, fix a protocol, and run
the strongest methods with public code against our method on the task of
[spires_tls_bench.md](spires_tls_bench.md) (sections 12 and 15). Our rows are quoted from that report, not run
again.

## Summary

Final values after round 2 (2026-12-02). Our rows are the objects front-end (lead decision; the selective scale space
is dropped): single view and growing horizon of [spires_tls_bench.md](spires_tls_bench.md) (sections 12, 16). Every
baseline threshold was set on tuning (0 wrong places, 0 control answers; for fine-tuned rows on the held-out 30% of
the tuning walks) and frozen before its one validation run.

- **Single view, 1 s submaps, validation (found / near / wrong place of 928): ours 298 / 0 / 0; BEVPlace++
  fine-tuned 601 / 36 / 5 (1 control answer); KISS-Matcher 295 / 3 / 0; EgoNN fine-tuned 164 / 3 / 0; BTC after the
  search 141 / 3 / 1; BEVPlace++ public 115 / 1 / 0; EgoNN public 43 / 1 / 0; STD after the search 33 / 0 / 1; Scan
  Context 10 / 21 / 0.** Tuning: ours 440, KISS-Matcher 501, BTC 189, BEVPlace++ public 152.
- **Sequence rows, submaps, validation: ours, growing horizon 567 / 6 / 0; KISS-Matcher on the accumulated cloud
  (submaps every 1 m over 20 m) 161 / 0 / 0; BEVPlace++ accumulated 26 / 2 / 0; Scan Context accumulated 1 / 2 / 10.**
  Precision-recall: maximum F1 0.905 (ours) and 0.898 (KISS-Matcher accumulated), recall at 100% precision 76.4%
  against 24.4%.
- **Where a baseline is better than ours:**
  1. **BEVPlace++ fine-tuned on the development data**: about twice our found answers with one view (601 against 298
     on submaps; 557 against 55 on single scans) and more than our growing horizon (567); maximum F1 0.844 against
     0.643, recall at 100% precision 55.7% against 39.2% (single view, submaps). Its frozen threshold gives 5 and 16
     wrong places and 1 and 3 control answers on validation; ours 0.
  2. **KISS-Matcher indoors and far from the grid**: single view 119 against our 23 indoors on validation (128 against
     3 on tuning), 24% against 6% of the queries more than 5 m from a viewpoint, maximum F1 0.786 against 0.643; it
     finds more on tuning (501 against 440) and as many on validation (295 against 298).
  3. **Single scans**: BEVPlace++ public (224), KISS-Matcher (114) and EgoNN fine-tuned (324, 4 wrong) find more than
     our single view (55).
  4. KISS-Matcher on the accumulated cloud matches our growing horizon on the precision-recall curve (average
     precision 0.846 against 0.843) and finds 778 of 928 with every answer accepted.
- **Ours is better** at zero wrong places and zero control answers: no baseline row reaches our growing horizon (567)
  without a wrong place or a control answer on validation, and ours has the highest recall at 100% precision of the
  sequence rows (76.4%).
- **Time per query** (idle; section 3.6): ours 196 ms on a submap (object detection 194 ms on the processor,
  engine 2.0 ms), 201 ms with the growing horizon (engine 2.8 ms); BEVPlace++ 25 ms, EgoNN on the graphics processor
  30 ms, KISS-Matcher with stored map features 232 ms (1,132 ms on the accumulated cloud), BTC 63 ms, STD 83 ms, Scan
  Context 11 ms; plus the common submap build (157 ms). On single scans ours takes 23 ms. **The learned baselines
  are 6-8 times faster per submap than our front-end; our engine (2-3 ms) is not the cost.**
- **Also in round 2**: KISS-Matcher with the map features computed once (C++ server; the answers agree with the Python
  package within its own run-to-run variation); a bounded search for STD (27 configurations; 7 to 66 found on
  tuning) and BTC (1 to 189); fine-tuning of BEVPlace++ (held-out recall@1 0.47 to 0.74, 3.3 h GPU) and EgoNN (0.23
  to 0.69, 4.6 h GPU, after a user-space g++ 12 build of MinkowskiEngine for the GPU).
- Not run: MinkLoc3Dv2, CASSPR, CrossLoc3D, LoGG3D-Net, HOTFormerLoc / HOTFLoc++, RING++, OverlapTransformer
  (section 1.5). No public checkpoint was trained on Oxford Spires.

## 1. State of the art

Survey of 2026-12-02 (web; licences from the repository licence files, weights from the README files). "nv" = not
verified on the page. Licence "none" = no licence file in the repository.

### 1.1 Classical (handcrafted) methods

| Method | Year, venue | Code | Licence | Output | Principle |
|---|---|---|---|---|---|
| Scan Context | 2018, IROS | gisbi-kim/scancontext | CC BY-NC-SA 4.0 | place + yaw | polar grid of maximum heights; column shift gives the yaw |
| Scan Context++ (with Cart Context) | 2021, T-RO | gisbi-kim/scancontext_tro (Matlab), scancontext-pybind | CC BY-NC-SA 4.0 | place + yaw or lateral shift | polar and Cartesian contexts, augmentation |
| M2DP | 2016, IROS (nv) | LiHeUA/M2DP (Matlab) | none | place | density signatures of 2D projections, SVD |
| LiDAR-Iris | 2020, IROS | BigMoWangying/LiDAR-Iris | MIT | place + yaw | binary image of the bird's-eye view (BEV), Fourier yaw |
| STD | 2023, ICRA | hku-mars/STD | GPL-2.0 | 6-DoF | triangles of plane-boundary key points, side lengths hashed, voting, plane verification |
| BTC | 2024, T-RO | hku-mars/btc_descriptor | none | 6-DoF | STD triangles plus a binary local descriptor per key point |
| RING / RING++ | 2022, IROS / 2023, T-RO | lus6-Jenny/RING | MIT | x, y, yaw | Radon sinogram and Fourier transform of the BEV |
| SOLiD | 2024, RA-L | sparolab/SOLiD | BSD-3-Clause | place + yaw | range and azimuth signatures, field-of-view aware |
| Contour Context | 2023, ICRA | lewisjiang/contour-context | GPL-3.0 | x, y, yaw | contours of BEV height slices |
| BoW3D (LinK3D) | 2023, RA-L | YungeCui/BoW3D | none | 6-DoF (nv) | bag of words of edge key points |
| Outram | 2024, ICRA | Pamphlett/Outram | Apache-2.0 | 6-DoF | triangulated semantic scene graph against a map (needs semantics) |
| FPFH + TEASER++ | 2020, T-RO | MIT-SPARK/TEASER-plusplus | MIT | 6-DoF | certifiable robust registration of feature matches |
| Quatro / Quatro++ | 2022, ICRA / 2024, IJRR | url-kaist/Quatro | GPL-3.0 | yaw + 3D translation | FPFH matches, gravity-aligned solver, ground segmentation |
| KISS-Matcher | 2025, ICRA | MIT-SPARK/KISS-Matcher (PyPI `kiss-matcher`) | MIT | 6-DoF | Faster-PFH, graph pruning, GNC solver; made for large clouds |
| G3Reg | 2024, T-ASE | HKUST-Aerial-Robotics/G3Reg | MIT | 6-DoF | planes, clusters, lines as Gaussian ellipsoids, compatibility graph, maximum cliques |
| TreeLoc | 2026, arXiv 2602.01501 | minwoo0611/TreeLoc | nv | 6-DoF | forests: stem descriptor and 2D stem triangles |
| InLiER | 2026, RA-L (arXiv 2607.16862) | not found | - | 6-DoF | learning-free heterogeneous-LiDAR recognition with key-point tokens |

### 1.2 Learned methods

| Method | Year, venue | Code | Licence | Public weights (training data) | Library | Output |
|---|---|---|---|---|---|---|
| PointNetVLAD | 2018, CVPR | mikacuy/pointnetvlad | MIT | yes (Oxford RobotCar submaps) | TensorFlow 1 | place |
| MinkLoc3D / MinkLoc3Dv2 | 2021, WACV / 2022, ICPR (nv) | jac99/MinkLoc3D(v2) | MIT | yes (Oxford RobotCar submaps) | MinkowskiEngine | place |
| LoGG3D-Net | 2022, ICRA | csiro-robotics/LoGG3D-Net | CSIRO (BSD/MIT variant) | yes (KITTI, MulRan) | torchsparse 1.4 | place |
| EgoNN | 2022, RA-L | jac99/Egonn | MIT | yes (MulRan, Apollo-SouthBay) | MinkowskiEngine | 6-DoF |
| OverlapTransformer | 2022, RA-L | haomo-ai/OverlapTransformer | GPL-3.0 | yes (KITTI, Haomo) | PyTorch | place |
| CVTNet | 2023, T-II | BIT-MJY/CVTNet | MIT | yes (KITTI) | PyTorch | place |
| CASSPR | 2023, ICCV | Yan-Xia/CASSPR | none | yes (Oxford, USyd) | MinkowskiEngine | place |
| LCDNet | 2022, T-RO | robot-learning-freiburg/LCDNet | GPL-3.0 | yes (KITTI, KITTI-360) | spconv <= 2.1.25 | 6-DoF |
| BEVPlace / BEVPlace++ | 2023, ICCV / 2025, T-RO | zjuluolun/BEVPlace2 | MIT | yes (KITTI 00) | PyTorch | x, y, yaw |
| SALSA | 2024, RA-L | raktimgg/SALSA | none | yes (MulRan, Apollo-SouthBay) | PyTorch + torch-scatter | place |
| SpectralGV | 2023, RA-L | csiro-robotics/SpectralGV | CSIRO | uses LoGG3D-Net / EgoNN weights | torchsparse, MinkowskiEngine | re-ranking + pose of the base model |
| CrossLoc3D | 2023, ICCV | rayguan97/crossloc3d | MIT | yes (Oxford; CS-Campus3D aerial-ground) | MinkowskiEngine | place |
| HOTFormerLoc | 2025, CVPR | csiro-robotics/HOTFormerLoc | CSIRO non-commercial | yes (CS-Wild-Places, CS-Campus3D, Wild-Places, Oxford) | ocnn (octree, PyTorch) | place |
| HOTFLoc++ | 2026, RA-L | csiro-robotics/HOTFLoc | CSIRO non-commercial | yes (CS-Wild-Places, Wild-Places, MulRan) | ocnn (nv) | 6-DoF |
| ForestLPR | 2025, CVPR | shenyanqing1105/ForestLPR-CVPR2025 | none | yes (Wild-Places) | PyTorch | place |
| HeLiOS | 2025, ICRA | minwoo0611/HeLiOS | none | yes (HeLiPR, four LiDAR types) | nv | place |
| ImLPR | 2025, CoRL | minwoo0611/ImLPR | nv | yes (HeLiPR) | PyTorch + DINOv2 | place |
| RING# | 2025, T-RO | lus6-Jenny/RINGSharp | MIT | not found | PyTorch + torch-radon | x, y, yaw |
| BUFFER-X (registration) | 2025, ICCV | MIT-SPARK/BUFFER-X | MIT | yes (3DMatch; others nv) | nv | 6-DoF |

Methods for cross-sensor or prior-map localisation: CrossLoc3D, HOTFormerLoc / HOTFLoc++ (aerial against ground
LiDAR), HeLiOS / ImLPR / InLiER (heterogeneous LiDAR types), BUFFER-X (zero-shot registration across sensors), and a
learned method trained on LiDAR simulated in a scanned building mesh (Krummenacher et al., ICRA 2025, arXiv
2504.12412; code not found). **No paper was found that localises a mobile LiDAR scan without a prior in a TLS map of
a building-scale site.**

### 1.3 Oxford Spires

- Paper: Tao et al., "The Oxford Spires Dataset", arXiv 2411.10546; IJRR (DOI 10.1177/02783649251369905).
- The paper benchmarks SLAM / odometry (VILENS-SLAM, Fast-LIO-SLAM, SC-LIO-SAM, ImMesh, Fast-LIVO2, HBA, COLMAP;
  absolute trajectory error after alignment), 3D reconstruction (precision, recall, F-score at 5 and 10 cm) and
  novel-view synthesis. **It has no place recognition or global localisation benchmark**; Scan Context appears only
  as the loop-closure module of SC-LIO-SAM and Fast-LIO-SLAM. Ground truth: ICP of the Hesai QT64 scans to the TLS
  map.
- No place recognition paper with results on Oxford Spires was found (2024-2026), and **no public place recognition
  checkpoint trained on Oxford Spires data** was found. The weights used here were trained on KITTI (BEVPlace++) and
  on MulRan and Apollo-SouthBay (EgoNN); they saw no Oxford Spires sequence.

### 1.4 Metrics in the field and the set for our paper

Used in recent papers: recall@N and recall@1% (PointNetVLAD, MinkLoc3D, HOTFormerLoc; correct within 25 m on Oxford
RobotCar), precision-recall curve (STD, BEVPlace++), maximum F1 (LoGG3D-Net, BEVPlace++, OverlapTransformer),
average precision (BEVPlace++), extended precision (BoW3D), recall at 100% precision (BEVPlace++), pose error of the
answers and success within 2 m and 5 deg (BEVPlace++, HOTFLoc++; Quatro++ uses 2 m and 10 deg), descriptor size and
map memory (HOTFormerLoc, CASSPR, TreeLoc), run time per stage (STD, HOTFLoc++). Distance for a correct retrieval:
3 m (Wild-Places), 4 m indoor and 20 m outdoor (STD), 5 m (BEVPlace++ on KITTI), 25 m (Oxford RobotCar), 30 m
(CS-Wild-Places).

Recommended set for the paper:

| Metric | Reason |
|---|---|
| Found / near / wrong place at each method's own zero-wrong threshold (2 m and 5 deg; beyond 15 m) | the operating point of a robot; compares the methods at the same safety |
| Answers on control queries (map of another site) | false positives when the robot is not in the map; our main claim |
| Recall@1 and @5 at 5 m (retrieval methods) | the standard number of the field; places the retrieval baselines fairly |
| Precision-recall curve, maximum F1, recall at 100% precision | threshold-free comparison that reviewers expect |
| Median pose error of the found answers | accuracy of the metric localisation |
| Time per query split into descriptor / retrieval / pose, on stated hardware | the run-time claim of the paper |
| Map memory and map build time | the scaling claim (large maps) |

Not recommended: recall@1% (depends on the size of the database; 1% of 134-359 views is 1-4 views), extended
precision (rarely used).

### 1.5 Selection

Run (section 2.2): Scan Context (classical, the most cited, place and yaw), STD and BTC (classical, 6-DoF, triangle
hashing with votes: the closest to ours), BEVPlace++ (learned, public KITTI weights, pose), EgoNN (learned, public
weights, 6-DoF), KISS-Matcher (classical global registration, 6-DoF, the survey's first recommendation for a
cross-sensor, prior-free setting). Not run: MinkLoc3Dv2, CASSPR, CrossLoc3D (trained on 4,096-point submaps of
Oxford RobotCar or campus data, retrieval only), LoGG3D-Net (torchsparse 1.4 build), HOTFormerLoc / HOTFLoc++
(non-commercial licence, forest weights), RING++ (torch-radon build), OverlapTransformer (retrieval only, KITTI range
image of 64 x 900 with a 28 deg vertical field).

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
retrieval network in pure PyTorch with released weights takes its row. Settings of STD and BTC as in the Boreas
runs of the repository ([boreas_results.md](boreas_results.md)): every view is a candidate (`skip_near_num` off), the
best candidate and its score are always returned (`icp_threshold` 0, the evaluator applies the threshold), plane ICP
off (not part of the place recognition step; a row with it would be named separately). No method gets an ICP or
another registration that it does not have. Learned methods use their public weights as released; no fine-tuning (a
fine-tuning on the development sites is an open decision for the user, section 4). No baseline has a sequence
variant in its release: the baselines are single-view rows. Our rolling-window vote (section 15 of the report) is
shown as a separate, labelled sequence row.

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
  `config_livox.yaml`, BTC `config_indoor.yaml`) were tried once on a tuning check (section 3.6) and were worse.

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

### 2.5 Round 2 (user decisions of 2026-12-02; written before the first run of each item)

Our sequence row from now on is the growing horizon of [spires_tls_bench.md](spires_tls_bench.md) section 16 (L_max =
60 m, d = 10 m; scale space: tuning 780 / 23 / 0, validation 537 / 13 / 0; objects 764 / 6 / 0 and 567 / 6 / 0). The
rules of sections 2.1-2.4 hold for every new row (threshold on tuning own and control, frozen, validation once).

1. **KISS-Matcher with the map features computed once** (`kiss_cpp`): the C++ library of MIT-SPARK/KISS-Matcher
   (commit and build recorded in the code table) behind a small server of our own: the map (the same joined and
   thinned views as the Python row) is voxelised and its Faster-PFH features are computed once at start; per query
   only the query features, the matching, the pruning and the solver run, with the default configuration of the
   Python package. Check: the answers against the Python rows on the same queries (share with the same class, pose
   difference). The row replaces the Python row for run time; if the answers differ, both rows are kept.
2. **Accumulated query for the baselines (sequence partner of our growing horizon).** The query cloud joined with the
   1 s submaps of earlier views, moved by the walk odometry of the bench (scan-to-scan GICP; no ground truth) into the
   scan frame of the query, levelled with the query's IMU gravity, voxelised at 0.05 m. Variants:
   - `acc60`: the views of our growing horizon (`tls_e2e._horizon_grow`, L_max = 60 m, d = 10 m: the views at
     s_q - 10 i m as far back as the walk goes, at most 60 m; a query at the start of a walk uses what exists);
   - `dense10`, `dense20`: the views every 1 m over the last 10 m or 20 m of path (the view of the 0.5 m grid nearest
     to s_q - i m), a dense cloud of the recent walk.
   Methods: KISS-Matcher (`kiss_cpp` if it works, else the Python row), BEVPlace++ (public weights) and Scan Context.
   The map is unchanged (virtual submaps of the 5 m grid; the whole site map for KISS-Matcher). For each method the
   variant with the most found answers at zero wrong places and zero control answers on tuning is chosen, frozen and
   run once on validation. Submaps are the main row; the chosen variant is run with single scans if time allows.
   The accumulation (loading excluded, transform, join, voxel grid) is timed as its own number.
3. **Bounded parameter search for STD and BTC** on the tuning submaps, at most about 30 configurations per method,
   over the values the authors change between their own configurations (STD `config_kitti.yaml` / `config_livox.yaml`,
   BTC `config_outdoor.yaml` / `config_indoor.yaml`): plane voxel size (0.5, 1, 2 m), input voxel `ds_size` (0.1,
   0.25 m), number of corners (100, 500), descriptor side lengths (2-50 m, 1-30 m), and on the best of these the
   candidate count (50, 100) and the rough verification threshold (`rough_dis_threshold` 0.01, 0.03). The best
   configuration (most found at zero wrong and zero control answers on tuning) is frozen and run on tuning single
   scans (threshold) and once on validation (both clouds).
4. **Fine-tuning of the learned methods on the development data** (BEVPlace++ first, then EgoNN):
   - Split of the tuning queries: per tuning sequence, the queries of the first 70% of its path (in time order) are
     training data; the last 30% (a whole stretch of each walk) are held out for model selection and the accept
     threshold. The validation sequences are not used for training or selection.
   - Training pairs, as each method's own training defines them: anchor = a training query (single scan or 1 s
     submap), positives = the TLS virtual views of the same cloud kind within 5 m of its true position, negatives =
     virtual views beyond 7 m (BEVPlace++: its values 5 m / 7 m, triplet loss on the global descriptor, hard
     negatives, random rotation; EgoNN: its own positive / negative rules and its local-descriptor loss with the true
     relative pose). No hand-held to hand-held pairs unless the training needs them (stated if added).
   - Start from the public weights; the authors' settings with a learning rate one tenth of theirs; at most about 8 h
     of graphics processor per run (lock `shared`). Model selection: the epoch with the highest recall@1 (5 m) on the
     held-out queries. Threshold: zero wrong places and zero control answers on the held-out queries and their
     control queries. Public and fine-tuned rows side by side; **the tuning numbers of a fine-tuned row are those of
     the held-out part only and do not compare with the other tuning numbers; validation is the comparison.**
   - EgoNN needs the graphics-processor build of MinkowskiEngine: a C++ compiler g++ 11 or 12 in user space
     (conda-forge through micromamba under `env/`), built against the CUDA of this machine. If the build fails after
     a reasonable attempt, the error is recorded and EgoNN stays on the processor with public weights.
5. **Idle timings** (last step): one process at a time, graphics-processor rows under the exclusive lock, started when
   the load average is below 1 and no other job of ours runs (checked once; if busy, one wait of up to 3 h, then the
   measurement with the load stated). The same 120 tuning queries (the first 40 of each site) for every method,
   three runs, the run with the median total reported. Stages: submap build (GICP chain of 10 scans; the same input
   for every submap row), accumulation (sequence rows), descriptor / front-end, retrieval, pose / engine, total. Ours:
   front-end (submap build, landmark detection) and engine separately and in sum, single view and growing horizon.
   Map build time and map memory as in section 3.5.

### 2.6 Round 3 (user decisions of 2026-12-03; written before the runs)

1. **Spread of KISS-Matcher**: the frozen C++ row (validation, 1 s submaps, own and control, threshold 43) run three
   times more with the same settings and queries; found / near / wrong of each run and the range.
2. **Fair test on one opened site, Bodleian Library 02** (sequence 2024-05-20-bodleian-library-02; prepared by the
   bench, section 22 of the bench report; 333 queries, 291 outdoor, 42 indoor). The frozen round-2 rows run once, no
   value changed, no threshold chosen again: Scan Context, BEVPlace++ public and fine-tuned, EgoNN public and
   fine-tuned (graphics processor), STD `s3`, BTC `g03`, KISS-Matcher C++; single scans and 1 s submaps; map = the
   virtual views of the Bodleian 5 m grid (538 viewpoints) as on the development sites. Control both ways: the
   Bodleian queries against the maps of the three development sites, and the 1,294 development tuning queries
   against the Bodleian map. Reported: found / near / wrong, control answers, maximum F1, recall at 100% precision
   (own and control queries), pose error, time per query. Blenheim Palace and New College stay locked.

## 3. Results

### 3.0 Frozen thresholds (from the tuning runs; written before the validation run of each method)

Accept if the score is above the value (the highest score of a wrong place on the tuning queries or of a tuning
control answer; `runs/thresholds.json`). "-inf": no wrong place and no control answer on tuning, every answer is
accepted. Written on 2026-12-02 for the first four methods:

| Method | single scan | 1 s submap | found / near / wrong place on tuning at the threshold (scan; submap) |
|---|---|---|---|
| Scan Context (1 - cosine distance) | 0.8587 | 0.8284 | 3 / 18 / 0; 8 / 33 / 0 |
| STD (plane verification score) | 0.4788 | 0.2078 | 2 / 0 / 0; 7 / 10 / 0 |
| BTC (plane verification score) | -inf | -inf | 0 / 0 / 0; 1 / 0 / 0 |
| BEVPlace++ (RANSAC inliers) | 34 | 34 | 333 / 4 / 0; 152 / 4 / 0 |
| EgoNN (RANSAC inliers; submaps written 11:50, single scans 13:37) | 76 | 57 | 25 / 2 / 0; 75 / 4 / 0 |
| KISS-Matcher (final inliers; submaps written 12:27, single scans 14:06) | 41 | 44 | 194 / 2 / 0; 474 / 2 / 0 |

**Round 2, frozen on tuning before the validation runs** (written 2026-12-02, 17:40):

| Row | Choice | single scan | 1 s submap | tuning at the threshold (scan; submap) |
|---|---|---|---|---|
| KISS-Matcher C++ (`kiss_cpp`) | - | 40 | 43 | 196 / 0 / 0; 501 / 2 / 0 |
| STD, best configuration of the search | `std@s3` = `g22` (plane voxel 2 m, ds 0.25 m, 500 corners, sides 2-50 m) with candidate count 100 and rough threshold 0.03 (tie with `s2` at 66 found; fewer near answers) | 0.8704 | 0.4898 | 4 / 0 / 0; 66 / 0 / 0 |
| BTC, best configuration of the search | `btc@g03` (plane voxel 0.5 m, ds 0.1 m, 500 corners, sides 1-30 m; `s1` ties at 189, the stage-1 configuration kept) | -inf | 0.3506 | 8 / 5 / 0; 189 / 2 / 0 |

Accumulated queries, submaps (written 2026-12-02, 18:15; found / near / wrong place on tuning at each variant's own
threshold):

| Method | acc60 | dense10 | dense20 | chosen | threshold |
|---|---|---|---|---|---|
| Scan Context | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | acc60 (all equal; the horizon of ours) | 0.8634 |
| BEVPlace++ | 10 / 0 / 0 | 19 / 2 / 0 | 8 / 2 / 0 | dense10 | 24 |
| KISS-Matcher C++ (written 20:19) | 113 / 0 / 0 | 179 / 0 / 0 | 186 / 0 / 0 | dense20 | 97 |

BEVPlace++ fine-tuned (written 2026-12-02, 19:47): training 40 epochs (the upstream count), learning rate 1e-5,
best epoch 36 by held-out recall@1 (0.736; released weights 0.473), 2.4 h of graphics processor (a first run of 20
epochs ended at its last epoch, 0.730, and was replaced by the 40-epoch run). Thresholds from the held-out part (390
tuning queries and their control queries): single scan 21 inliers, submap 18; held-out at the threshold 249 / 9 / 0
and 257 / 11 / 0 (released weights on the same 390 queries at their own thresholds: 106 / 1 / 0 and 65 / 1 / 0).

EgoNN fine-tuned (written 2026-12-02, 22:25): graphics-processor build of MinkowskiEngine (user-space g++ 12.4 from
conda-forge, one-line patch of `coordinate_map_gpu.cuh`; GPU and processor descriptors agree within 3e-7), 160 epochs
(the authors' count), learning rate 1e-4 (authors 1e-3), EgoNN's own pairs (positive view within 2 m, negative beyond
10 m; 301 of 904 training queries per cloud have a view within 2 m), global and local losses; best epoch 133 by
held-out recall@1 (0.690; public weights 0.231); 4.6 h of graphics processor. Thresholds from the held-out part:
single scan 66 inliers, submap 73; held-out at the threshold 157 / 11 / 0 and 63 / 2 / 0 (public weights on the same
390 queries: 12 / 2 / 0 and 13 / 0 / 0).

### 3.1 Single-view rows: found / near / wrong place at the frozen threshold

Found = within 2 m and 5 deg; wrong place = beyond 15 m; near = between. **Our rows are those of the objects
front-end** (clustering; lead decision of 2026-12-02 evening: the selective scale space is dropped), quoted from
[spires_tls_bench.md](spires_tls_bench.md) section 12.2 (form B, triples `ours_gpu_tri_comb`, unchanged decision).
Tables `runs/tables_<split>_single.md` and `_seq.md`. Rows marked *replaced* are kept for the record; the row below
them takes their place.

| method | cloud | tuning, all (1,294) | indoor (321) | outdoor (973) | validation, all (928) | indoor (309) | outdoor (619) | control answers (tuning + validation) |
|---|---|---|---|---|---|---|---|---|
| **ours, objects, single view** | sub | **440 / 1 / 0** | 3 / 0 / 0 | 437 / 1 / 0 | **298 / 0 / 0** | 23 / 0 / 0 | 275 / 0 / 0 | 0 of 2,222 |
| BEVPlace++, fine-tuned (tuning: held-out 390 only) | sub | 257 / 11 / 0 (390) | 16 / 2 / 0 | 241 / 9 / 0 | **601 / 36 / 5** | 78 / 13 / 0 | 523 / 23 / 5 | 1 of 1,318 |
| KISS-Matcher, C++ with stored map features | sub | 501 / 2 / 0 | 128 / 2 / 0 | 373 / 0 / 0 | 295 / 3 / 0 | 119 / 2 / 0 | 176 / 1 / 0 | 0 of 2,222 |
| *KISS-Matcher, Python (replaced for run time)* | sub | 474 / 2 / 0 | 122 / 2 / 0 | 352 / 0 / 0 | 287 / 3 / 0 | 117 / 3 / 0 | 170 / 0 / 0 | 0 of 2,222 |
| BTC, best configuration of the search (`g03`) | sub | 189 / 2 / 0 | 8 / 0 / 0 | 181 / 2 / 0 | 141 / 3 / 1 | 23 / 0 / 0 | 118 / 3 / 1 | 0 of 2,222 |
| *BTC, upstream configuration (replaced)* | sub | 1 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 of 2,222 |
| BEVPlace++, public weights | sub | 152 / 4 / 0 | 7 / 1 / 0 | 145 / 3 / 0 | 115 / 1 / 0 | 6 / 0 / 0 | 109 / 1 / 0 | 0 of 2,222 |
| EgoNN, public weights | sub | 75 / 4 / 0 | 13 / 4 / 0 | 62 / 0 / 0 | 43 / 1 / 0 | 14 / 1 / 0 | 29 / 0 / 0 | 0 of 2,222 |
| EgoNN, fine-tuned (tuning: held-out 390 only) | sub | 63 / 2 / 0 (390) | 6 / 1 / 0 | 57 / 1 / 0 | 164 / 3 / 0 | 21 / 0 / 0 | 143 / 3 / 0 | 0 of 1,318 |
| STD, best configuration of the search (`s3`) | sub | 66 / 0 / 0 | 2 / 0 / 0 | 64 / 0 / 0 | 33 / 0 / 1 | 4 / 0 / 0 | 29 / 0 / 1 | 0 of 2,222 |
| *STD, upstream configuration (replaced)* | sub | 7 / 10 / 0 | 1 / 0 / 0 | 6 / 10 / 0 | 3 / 7 / 4 | 0 / 0 / 0 | 3 / 7 / 4 | 0 of 2,222 |
| Scan Context | sub | 8 / 33 / 0 | 2 / 32 / 0 | 6 / 1 / 0 | 10 / 21 / 0 | 6 / 21 / 0 | 4 / 0 / 0 | 0 of 2,222 |
| **ours, objects, single view** | scan | **54 / 0 / 0** | 3 / 0 / 0 | 51 / 0 / 0 | **55 / 0 / 0** | 18 / 0 / 0 | 37 / 0 / 0 | 0 of 2,222 |
| BEVPlace++, fine-tuned (tuning: held-out 390 only) | scan | 249 / 9 / 0 (390) | 16 / 2 / 0 | 233 / 7 / 0 | **557 / 32 / 16** | 52 / 5 / 2 | 505 / 27 / 14 | 3 of 1,318 |
| BEVPlace++, public weights | scan | 333 / 4 / 0 | 8 / 1 / 0 | 325 / 3 / 0 | 224 / 2 / 0 | 13 / 0 / 0 | 211 / 2 / 0 | 0 of 2,222 |
| KISS-Matcher, C++ with stored map features | scan | 196 / 0 / 0 | 30 / 0 / 0 | 166 / 0 / 0 | 114 / 3 / 0 | 38 / 0 / 0 | 76 / 3 / 0 | 0 of 2,222 |
| *KISS-Matcher, Python (replaced for run time)* | scan | 194 / 2 / 0 | 27 / 1 / 0 | 167 / 1 / 0 | 113 / 1 / 0 | 38 / 0 / 0 | 75 / 1 / 0 | 0 of 2,222 |
| EgoNN, public weights | scan | 25 / 2 / 0 | 1 / 1 / 0 | 24 / 1 / 0 | 23 / 0 / 0 | 7 / 0 / 0 | 16 / 0 / 0 | 0 of 2,222 |
| EgoNN, fine-tuned (tuning: held-out 390 only) | scan | 157 / 11 / 0 (390) | 9 / 8 / 0 | 148 / 3 / 0 | 324 / 25 / 4 | 42 / 6 / 0 | 282 / 19 / 4 | 3 of 1,318 |
| BTC, best configuration (`g03`) | scan | 8 / 5 / 0 | 3 / 3 / 0 | 5 / 2 / 0 | 16 / 3 / 4 | 12 / 3 / 4 | 4 / 0 / 0 | 1 of 2,222 |
| STD, best configuration (`s3`) | scan | 4 / 0 / 0 | 0 / 0 / 0 | 4 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 0 | 0 of 2,222 |
| Scan Context | scan | 3 / 18 / 0 | 2 / 18 / 0 | 1 / 0 / 0 | 3 / 11 / 0 | 3 / 11 / 0 | 0 / 0 / 0 | 0 of 2,222 |

Upstream STD / BTC rows on single scans (replaced): 2 / 0 / 0 and 0 on tuning, 1 / 2 / 0 and 0 on validation. **The
fine-tuned rows have their tuning numbers on the 390 held-out queries only; they do not compare with the other tuning
numbers. Validation is the comparison.** Their control count is held-out (390) plus validation (928). The scale-space
rows of the first version of this report (single view 430 / 317) belong to the dropped front-end.

### 3.2 Sequence rows (the query and earlier views of the same walk; found / near / wrong place)

| method | cloud | tuning, all (1,294) | indoor | outdoor | validation, all (928) | indoor | outdoor | control answers (tuning + validation) |
|---|---|---|---|---|---|---|---|---|
| **ours, objects, growing horizon (60 m, views every 10 m)** | sub | **764 / 6 / 0** | 69 / 1 / 0 | 695 / 5 / 0 | **567 / 6 / 0** | 163 / 3 / 0 | 404 / 3 / 0 | 0 of 2,222 |
| KISS-Matcher C++, accumulated `dense20` (submaps every 1 m over 20 m) | sub | 186 / 0 / 0 | 106 / 0 / 0 | 80 / 0 / 0 | 161 / 0 / 0 | 129 / 0 / 0 | 32 / 0 / 0 | 0 of 2,222 |
| BEVPlace++ (public weights), accumulated `dense10` | sub | 19 / 2 / 0 | 3 / 1 / 0 | 16 / 1 / 0 | 26 / 2 / 0 | 9 / 0 / 0 | 17 / 2 / 0 | 0 of 2,222 |
| Scan Context, accumulated `acc60` | sub | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 2 / **10** | 1 / 2 / 10 | 0 / 0 / 0 | 0 of 2,222 |
| *ours, objects, rolling window 40 m, 4 views (replaced by the growing horizon)* | sub | 652 / 3 / 0 | 35 / 0 / 0 | 617 / 3 / 0 | 497 / 1 / 0 | 125 / 0 / 0 | 372 / 1 / 0 | 0 of 2,222 |
| **ours, objects, growing horizon** | scan | **548 / 5 / 0** | 55 / 0 / 0 | 493 / 5 / 0 | **410 / 9 / 2** | 134 / 1 / 0 | 276 / 8 / 2 | 0 of 2,222 |

Choice of the accumulated variant on tuning (found at each variant's zero-wrong threshold): KISS-Matcher acc60 113,
dense10 179, **dense20 186**; BEVPlace++ 10, **19**, 8; Scan Context 0, 0, 0 (acc60 kept). The accumulated
variants were run with 1 s submaps only (the main row); single scans were not accumulated (time).

### 3.3 Retrieval, every answer, pose error (no threshold; validation)

Recall@N: a ranked view within 5 m (3D); 86.4% of the queries have a viewpoint within 5 m (upper bound). Every
answer: found / near / wrong place if every first answer is accepted. Error: median of the found answers.

| method | cloud | recall@1 / @5 | every answer | found: median error (m, deg) |
|---|---|---|---|---|
| ours, objects, single view | sub | - | - | 0.16, 0.52 (tuning and validation) |
| BEVPlace++, fine-tuned | sub | 74.7 / 82.9 | 699 / 123 / 106 | 0.40, 1.87 |
| KISS-Matcher C++ | sub | - | 639 / 61 / 64 | 0.11, 0.82 |
| BTC `g03` | sub | 15.2 / - | 224 / 65 / 84 | 0.16, 1.82 |
| BEVPlace++, public | sub | 32.5 / 57.3 | 444 / 99 / 385 | 0.42, 1.84 |
| EgoNN, public | sub | 21.6 / 44.1 | 289 / 91 / 548 | 0.38, 1.64 |
| EgoNN, fine-tuned | sub | 70.5 / 77.0 | 621 / 108 / 199 | 0.34, 1.65 |
| STD `s3` | sub | 11.6 / - | 77 / 234 / 617 | 0.60, 3.35 |
| Scan Context | sub | 28.1 / 36.4 | 111 / 271 / 546 | 1.29, 2.82 |
| ours, objects, single view | scan | - | - | 0.19, 0.96 (tuning and validation) |
| BEVPlace++, fine-tuned | scan | 75.1 / 81.5 | 668 / 131 / 129 | 0.38, 1.87 |
| BEVPlace++, public | scan | 57.3 / 74.1 | 536 / 147 / 245 | 0.38, 1.92 |
| KISS-Matcher C++ | scan | - | 463 / 159 / 160 | 0.14, 1.62 |
| EgoNN, fine-tuned | scan | 67.5 / 77.4 | 578 / 136 / 214 | 0.32, 1.71 |
| ours, objects, growing horizon | sub | - | - | 0.25, 1.25 |
| KISS-Matcher C++, accumulated dense20 | sub | - | **778 / 17 / 16** | 0.14, 1.00 |
| BEVPlace++, accumulated dense10 | sub | 8.5 / 22.0 | 196 / 106 / 626 | 0.74, 2.28 |
| Scan Context, accumulated acc60 | sub | 43.1 / 55.5 | 168 / 355 / 405 | 1.28, 2.73 |

### 3.4 Precision-recall (place within 5 m; own and control queries; tuning / validation)

| method | cloud | maximum F1 | average precision | recall at 100% precision |
|---|---|---|---|---|
| ours, objects, single view | sub | 0.638 / 0.643 | 0.483 / 0.490 | 42.7% / 39.2% |
| BEVPlace++, fine-tuned (tuning: held-out) | sub | 0.858 / **0.844** | 0.872 / **0.829** | 62.3% / **55.7%** |
| KISS-Matcher C++ | sub | 0.819 / 0.786 | 0.766 / 0.716 | 30.1% / 20.2% |
| BEVPlace++, public | sub | 0.600 / 0.629 | 0.479 / 0.513 | 12.1% / 21.0% |
| EgoNN, public | sub | 0.420 / 0.446 | 0.281 / 0.310 | 2.9% / 6.8% |
| EgoNN, fine-tuned (tuning: held-out) | sub | 0.749 / 0.747 | 0.708 / 0.697 | 16.7% / 1.7% |
| BTC `g03` | sub | 0.333 / 0.407 | 0.213 / 0.273 | 14.8% / 13.8% |
| STD `s3` | sub | 0.317 / 0.255 | 0.218 / 0.157 | 5.1% / 0.1% |
| Scan Context | sub | 0.315 / 0.306 | 0.130 / 0.134 | 0.0% / 0.1% |
| ours, objects, single view | scan | 0.466 / 0.471 | 0.319 / 0.325 | 12.1% / 8.7% |
| BEVPlace++, fine-tuned (tuning: held-out) | scan | 0.830 / 0.796 | 0.831 / 0.781 | 63.6% / 35.1% |
| BEVPlace++, public | scan | 0.722 / 0.688 | 0.660 / 0.625 | 23.6% / 32.1% |
| KISS-Matcher C++ | scan | 0.696 / 0.631 | 0.621 / 0.548 | 15.1% / 21.6% |
| EgoNN, fine-tuned (tuning: held-out) | scan | 0.708 / 0.686 | 0.662 / 0.637 | 13.8% / 16.5% |
| **ours, objects, growing horizon** | sub | 0.852 / **0.905** | 0.765 / 0.843 | 63.2% / **76.4%** |
| KISS-Matcher C++, accumulated dense20 | sub | **0.905** / 0.898 | **0.840 / 0.846** | 14.4% / 24.4% |
| BEVPlace++, accumulated dense10 | sub | 0.221 / 0.347 | 0.120 / 0.226 | 0.7% / 3.4% |
| Scan Context, accumulated acc60 | sub | 0.381 / 0.389 | 0.173 / 0.177 | 0.0% / 0.0% |

Our curves use the ratio of our decision as the score (section 2.3), from the stored objects result files (single
view: `e2e/<split>/objects_<cloud>_B|Bc_ours_gpu_tri_comb.jsonl`; growing horizon: `e2e/seq/<split>_objects_<cloud>_
B|Bc_win_r7grow.pkl`, L_max 60 m, d 10 m, first hypothesis within 5 m in 3D). At the ratio 3 they give our decision
(441, 298; 770, 573 answers, all within 5 m).

![Precision-recall, single view, validation](../data/work/demos/spires_baselines/runs/pr_val_sub_single.png)

![Precision-recall, sequence rows, validation](../data/work/demos/spires_baselines/runs/pr_val_sub_seq.png)

[pr_val_sub_single.png](../data/work/demos/spires_baselines/runs/pr_val_sub_single.png),
[pr_val_sub_seq.png](../data/work/demos/spires_baselines/runs/pr_val_sub_seq.png): precision against recall,
validation, 1 s submaps, own and control queries.

### 3.5 Found by distance to the grid (validation, at the frozen threshold, % of the queries in the bin)

| method | cloud | nearest viewpoint 0-2 m (332 queries) | 2-5 m (470) | more than 5 m (126) |
|---|---|---|---|---|
| ours, objects, single view | sub | 42.8 | 31.7 | 5.6 |
| BEVPlace++, fine-tuned | sub | 80.4 | 66.8 | 15.9 |
| KISS-Matcher C++ | sub | 33.4 | 32.8 | 23.8 |
| BTC `g03` | sub | 19.9 | 16.0 | 0.0 |
| BEVPlace++, public | sub | 16.9 | 11.7 | 3.2 |
| EgoNN, public | sub | 6.9 | 4.3 | 0.0 |
| EgoNN, fine-tuned | sub | 32.2 | 12.1 | 0.0 |
| STD `s3` | sub | 4.8 | 3.6 | 0.0 |
| Scan Context | sub | 3.0 | 0.0 | 0.0 |
| KISS-Matcher C++, accumulated dense20 | sub | 12.7 | 17.7 | 28.6 |
| ours, objects, single view | scan | 6.9 | 6.6 | 0.8 |
| BEVPlace++, fine-tuned | scan | 76.8 | 61.3 | 11.1 |
| BEVPlace++, public | scan | 39.8 | 19.6 | 0.0 |
| KISS-Matcher C++ | scan | 14.5 | 13.0 | 4.0 |
| EgoNN, fine-tuned | scan | 61.4 | 25.5 | 0.0 |

### 3.6 Time per query and map cost

Idle timings (section 2.5 item 5; `timing.py`, `timing_all.sh`; summary `runs/timing/summary.md`). Workstation: NVIDIA
GeForce RTX 5090, AMD Ryzen 7 9800X3D (8 cores, 16 threads). The same 120 tuning queries (the first 40 of each site),
three runs, the run with the median total; median per query in ms. First pass started on 2026-12-02 at 23:20 at a
load average of 0.86 (submap build and our rows, measured at a 1-minute load of 2.2-2.9 including the job itself);
other jobs on the machine raised the load to 10-52 during its baseline rows, so the baseline rows were measured
again in a second pass (start 23:49, load 0.61, no other job; the 1-minute load at the end of a row, 1-14, includes
the decay of the previous row, because KISS-Matcher uses all 16 threads). The first pass is kept in
`runs/timing_pass1/`. Graphics-processor rows under the exclusive lock. Fine-tuned rows have the same network and the
same time as the public ones.

| row | cloud | accumulation | descriptor / front-end | retrieval | pose / engine | total per query | map build per site, CC / KC / OQ (s) | map kept for localisation, CC / KC / OQ |
|---|---|---|---|---|---|---|---|---|
| ours, objects, single view | sub | - | 193.6 (object detection, processor) | engine 2.0 (vote, groups, decision; graphics processor) | in the engine | **195.6** | 24 / 15 / 11 | 0.37 / 0.35 / 0.34 MB landmarks; 16.8 / 22.4 / 19.5 MB engine files |
| ours, objects, growing horizon | sub | - | 197.9 (the query's own detection; earlier views were detected as the walk went) | engine 2.8 | in the engine | **200.7** | as above | as above |
| BEVPlace++ (public or fine-tuned) | sub | - | 20.3 | 0.06 | 0.49 | 24.5 | 8.2 / 3.4 / 2.2 | 54.1 / 38.5 / 23.5 MB |
| EgoNN, graphics processor (public or fine-tuned) | sub | - | 23.4 | 0.05 | 3.1 | 30.2 | 8.9 / 5.4 / 3.4 | 24.5 / 14.8 / 9.1 MB |
| KISS-Matcher C++ | sub | - | 39.1 (query features) | 162.9 (matching against the stored map features) | 19.2 (pruning, solver) | 231.8 | 27 / 17 / 5 (join, thin) + 3.4 / 2.0 / 1.9 (map features at start) | 46.6 / 28.4 / 27.6 MB map points |
| BTC `g03` | sub | - | - | - | - | 63.2 (native 47.8) | 13.8 + 19.8 / 8.7 + 11.9 / 2.5 + 5.8 | 205,421 / 102,131 / 143,911 descriptors |
| STD `s3` | sub | - | - | - | - | 83.1 (native 68.5) | 10.1 + 3.8 / 7.2 + 2.4 / 4.5 + 1.1 | 483,206 / 362,008 / 367,836 descriptors |
| Scan Context | sub | - | 4.7 | 0.04 | 2.8 | 11.1 | 3.2 / 1.6 / 1.4 | 1.7 / 1.0 / 0.6 MB |
| KISS-Matcher C++, accumulated dense20 | sub | 320.6 | 160.6 | 609.8 | 22.1 | 1,132 | as KISS-Matcher | as KISS-Matcher |
| BEVPlace++, accumulated dense10 | sub | 161.4 | 58.0 | 0.11 | 0.63 | 231.8 | as BEVPlace++ | as BEVPlace++ |
| Scan Context, accumulated acc60 | sub | 68.3 | 19.6 | 0.12 | 2.9 | 97.2 | as Scan Context | as Scan Context |
| ours, objects, single view | scan | - | 21.6 | engine 1.5 | in the engine | **23.1** | 8 / 5 / 4 | 0.35 / 0.30 / 0.26 MB; 14.8 / 18.7 / 13.8 MB |
| ours, objects, growing horizon | scan | - | 21.6 | engine 2.0 | in the engine | **23.6** | as above | as above |
| BEVPlace++ | scan | - | 13.5 | 0.06 | 0.48 | 15.3 | 9.8 / 2.0 / 1.1 | 48.7 / 34.7 / 20.7 MB |
| EgoNN, graphics processor | scan | - | 16.6 | 0.05 | 2.6 | 20.7 | 6.7 / 3.6 / 2.2 | 24.5 / 14.8 / 9.1 MB |
| KISS-Matcher C++ | scan | - | 8.9 | 86.1 | 4.9 | 101.8 | 14 / 2.4 / 1.9 + start | 36.7 / 22.3 / 20.3 MB |
| BTC `g03` | scan | - | - | - | - | 9.5 | 2.8 + 21.2 / 1.6 + 2.4 / 0.5 + 3.0 | 93,514 / 39,040 / 63,802 descriptors |
| STD `s3` | scan | - | - | - | - | 9.8 | 2.5 + 2.6 / 2.7 + 1.0 / 0.8 + 0.8 | 167,450 / 85,568 / 153,375 descriptors |
| Scan Context | scan | - | 1.3 | 0.03 | 2.8 | 5.2 | 1.8 / 1.4 / 0.7 | 1.7 / 1.0 / 0.6 MB |

Common to every submap row and not in the totals: **the submap build, 157.4 ms** (the GICP chain of the 10 scans of
1 s, scans already in memory; in a stream only one registration per new scan is needed), and for the baselines the
0.05 m voxel grid of the submap (33.2 ms). Totals of the baselines include their input preparation (levelling,
operator removal: 1-4 ms). EgoNN on the processor (public weights, first round): 0.25-1.2 s per query under load.
Our map build: the virtual views (graphics processor) and the detector on each, one process (section 12.2 of the
bench report); engine files hold the map tuples of both methods (quads and triples).


### 3.7 Checks of the set-up and the search (tuning data only)

- **Scan Context**: a map view turned by 30 deg and moved by 1.12 m, given as a query: the right view first and the
  yaw within 0.1 deg (3 of 3 views).
- **STD and BTC**: a map view given as its own query is found with score 1.000 and the right pose (3 of 3, both).
  Moved by whole multiples of their 2 m plane voxels (2 m, 4 m): found, score 1.000. Moved by 0.05 m: STD 3 of 3
  (score 0.80-0.98), BTC 0 of 3; moved by (0.3, 0.2) m: STD 1 of 3, BTC 0 of 3. **Hand-held against hand-held** (no
  TLS): 30 submaps of Keble College 04, 4 m apart, as the map, the 30 submaps between them as queries: a neighbouring
  map submap is returned for STD 5 of 30, BTC 0 of 30 (single scans 0 and 0; with the other published configurations
  0 and 0). The pipeline works (an identical cloud is found with the right pose), but the released configurations do
  not recognise hand-held QT64 clouds a few metres apart, even from the same sensor.
- **STD / BTC search** (round 2; tuning submaps, 27 configurations per method; all rows in `runs/search_tune.md`; found
  / near / wrong at each configuration's zero-wrong threshold). STD: upstream 7 / 10 / 0; best of stage 1 `g22`
  (plane voxel 2 m, ds 0.25 m, 500 corners, sides 2-50 m) 45 / 8 / 0; stage 2 on it `s3` (candidates 100, rough
  threshold 0.03) 66 / 0 / 0 (`s2` 66 / 9 / 0); 12 configurations with plane voxel 0.5 m or 1 m found 0-12. BTC:
  upstream 1 / 0 / 0; `g03` (plane voxel 0.5 m, ds 0.1 m, 500 corners, sides 1-30 m) 189 / 2 / 0, `g18` (voxel 2 m,
  ds 0.1 m, 100 corners, sides 2-50 m) 176 / 0 / 0, `g02` 148 / 0 / 0; stage 2 adds nothing (`s1` 189, `s2` 73,
  `s3` 77). The fine input voxel (0.1 m) is the main gain for BTC.
- **BEVPlace++ fine-tuning** (held-out recall@1 within 5 m, 390 queries x 2 clouds): released weights 0.473; epoch 1
  0.610, 7 0.685, 20 0.730, **36 0.736 (kept)**, 40 0.724. Training anchors with a positive view within 5 m: 1,568
  of 1,808 (both clouds); GPU 0.9 h (20-epoch run) + 2.4 h (40-epoch run).
- **EgoNN fine-tuning** (held-out recall@1, both clouds): public 0.231; epoch 1 0.442, 10 0.615, 46 0.671, **133
  0.690 (kept)**, 160 0.660; from epoch 30 on between 0.63 and 0.69 (the best of 160 epochs is a little optimistic,
  spread about 0.02). Batch 128 mined at once, forward and backward in chunks of 16 (the GPU was shared; exact
  gradient, batch-norm per chunk); the true relative pose replaces the upstream ICP refinement of the pairs.

### 3.8 Reading

1. **Single view, 1 s submaps, validation, at each method's frozen zero-wrong threshold: the fine-tuned BEVPlace++
   finds about twice as many as ours** (601 / 36 / 5 against our 298 / 0 / 0), **but with 5 wrong places and 1
   control answer**: the threshold chosen on the held-out tuning part (0 wrong there) did not hold on the validation
   walks. Its precision-recall curve lies above ours (maximum F1 0.844 against 0.643, recall at 100% precision 55.7%
   against 39.2%). Its found poses are less precise (0.40 m, 1.9 deg against 0.16 m, 0.5 deg). With public weights it
   finds 115.
2. **KISS-Matcher (C++, stored map features) finds as many as ours on validation submaps** (295 / 3 / 0 against
   298 / 0 / 0) and more on tuning (501 against 440). It is better **indoors** (119 against 23 on validation; 128
   against 3 on tuning) and far from the grid (24% found beyond 5 m from a viewpoint against 6%); ours is better
   outdoors (275 against 176). Its maximum F1 is higher (0.786 against 0.643), its recall at 100% precision lower
   (20.2% against 39.2%). Its answers with the stored map features agree with the Python package within the
   package's own run-to-run variation (section 3.7).
3. **Single scans: three baselines are better than ours** (validation 55): BEVPlace++ fine-tuned 557 (16 wrong, 3
   control answers), BEVPlace++ public 224 (0 wrong), KISS-Matcher 114 (0 wrong).
4. **Sequence rows (submaps): our growing horizon finds the most at zero wrong** (567 / 6 / 0 against KISS-Matcher
   accumulated 161 / 0 / 0, BEVPlace++ accumulated 26, Scan Context accumulated 1 with 10 wrong places), and has the
   highest recall at 100% precision (76.4% against 24.4%). **KISS-Matcher on the accumulated cloud is close to ours on
   the curve** (maximum F1 0.898 against 0.905, average precision 0.846 against 0.843 on validation; on tuning its F1
   is higher, 0.905 against 0.852) and finds 778 of 928 with every answer accepted, but its inlier count gives
   confident wrong answers (a threshold of 97 inliers is needed for zero wrong on tuning). Accumulation helps neither
   BEVPlace++ nor Scan Context: their descriptors of the map views do not match a 20-60 m accumulated cloud.
5. **The fine-tuned BEVPlace++ single view (601, 5 wrong) finds more than our growing horizon (567, 0 wrong)**; at
   zero wrong places and zero control answers on validation, ours stays ahead.
6. **The STD / BTC search helps BTC** (validation submaps 0 to 141 / 3 / 1; tuning 1 to 189) through a finer input
   voxel (0.1 m), and STD a little (3 to 33 / 0 / 1). Both give a wrong place on validation with their frozen
   thresholds. They stay below ours, KISS-Matcher and the fine-tuned BEVPlace++.
7. **Fine-tuning helps EgoNN as well** (validation submaps 43 to 164 / 3 / 0, single scans 23 to 324 / 25 / 4 with
   3 control answers); it stays below the fine-tuned BEVPlace++ on submaps and finds more than our single view on
   single scans (324 against 55) but with wrong places. On the GPU it takes about 25 ms per query (processor: 0.3-1.2
   s).
8. **Run time**: our cost is the object detection (194 ms per submap on the processor); the engine needs 2.0 ms
   (single view) and 2.8 ms (growing horizon). BEVPlace++ (25 ms) and EgoNN on the graphics processor (30 ms) are
   faster per submap, KISS-Matcher with stored map features takes about as long as ours (232 ms) and 1.1 s on the
   accumulated cloud. On single scans ours (23 ms) is in the range of BEVPlace++ (15 ms) and EgoNN (21 ms).

### 3.9 Round 3: KISS-Matcher spread and the fair test on Bodleian Library 02 (2026-12-03)

Every row with the settings and thresholds frozen in rounds 1 and 2; each fair-test row run once; one job at a time,
at most 6 cores. Our rows for comparison are quoted from the bench report (section 22.2, objects front-end): present
vote rule, objects + top-view corners 126 / 0 / 0; round 11 likelihood-ratio rule 251 / 0 / 0 (single view) and
319 / 3 / 0 (growing horizon); 0 control answers in both directions for every row of ours.

#### KISS-Matcher C++, validation, 1 s submaps, threshold 43 (found / near / wrong; control answers)

| run | own (928) | control (928) |
|---|---|---|
| round 2 | 295 / 3 / 0 | 0 |
| r1 | 300 / 1 / 0 | 0 |
| r2 | 292 / 2 / 0 | 0 |
| r3 | 296 / 2 / 0 | 0 |

#### Fair test, Bodleian Library 02 (333 queries; frozen thresholds)

| row | cloud | found / near / wrong | indoor / outdoor found | control: Bodleian queries on the 3 development maps (999) | control: tuning queries on the Bodleian map (1,294) | maximum F1 | recall at 100% precision | found: median error (m, deg) | ms per query |
|---|---|---|---|---|---|---|---|---|---|
| Scan Context | sub | 1 / 0 / 0 | 0 / 1 | 0 | 0 | 0.214 | 0.6% | 0.93, 2.04 | 7.8 |
| Scan Context | scan | 0 / 0 / 0 | 0 / 0 | 0 | 0 | 0.179 | 0.9% | - | 3.6 |
| BEVPlace++ | sub | 71 / 0 / 0 | 3 / 68 | 0 | 0 | 0.778 | 51.4% | 0.41, 1.35 | 21.3 |
| BEVPlace++ | scan | 85 / 1 / 0 | 1 / 84 | 0 | 0 | 0.803 | 53.2% | 0.40, 1.38 | 12.7 |
| BEVPlace++ (fine-tuned) | sub | 260 / 7 / 0 | 25 / 235 | 0 | 1 | 0.904 | 80.8% | 0.42, 1.49 | 21.1 |
| BEVPlace++ (fine-tuned) | scan | 228 / 13 / 0 | 17 / 211 | 1 | 5 | 0.870 | 70.3% | 0.42, 1.50 | 12.5 |
| EgoNN | sub | 21 / 0 / 0 | 2 / 19 | 0 | 0 | 0.337 | 14.4% | 0.37, 1.19 | 77.5 |
| EgoNN | scan | 1 / 0 / 0 | 0 / 1 | 0 | 0 | 0.329 | 12.3% | 0.32, 1.72 | 20.8 |
| EgoNN (fine-tuned) | sub | 41 / 4 / 1 | 6 / 35 | 0 | 0 | 0.746 | 3.3% | 0.34, 1.08 | 76.8 |
| EgoNN (fine-tuned) | scan | 85 / 13 / 1 | 10 / 75 | 1 | 12 | 0.668 | 7.2% | 0.37, 1.56 | 19.8 |
| STD [s3] | sub | 15 / 5 / 3 | 2 / 13 | 0 | 0 | 0.162 | 0.0% | 0.48, 2.06 | 121.5 |
| STD [s3] | scan | 5 / 3 / 0 | 1 / 4 | 0 | 0 | 0.177 | 1.5% | 0.22, 1.75 | 11.7 |
| BTC [g03] | sub | 130 / 5 / 3 | 8 / 122 | 2 | 1 | 0.570 | 37.5% | 0.14, 1.34 | 88.0 |
| BTC [g03] | scan | 3 / 5 / 12 | 0 / 3 | 2 | 3 | 0.023 | 0.6% | 0.78, 2.14 | 8.3 |
| KISS-Matcher (C++, stored map features) | sub | 3 / 0 / 0 | 0 / 3 | 0 | 0 | 0.475 | 7.5% | 0.12, 0.40 | 817.2 |
| KISS-Matcher (C++, stored map features) | scan | 4 / 0 / 0 | 1 / 3 | 0 | 0 | 0.282 | 6.6% | 0.12, 1.56 | 353.0 |

- **Spread of KISS-Matcher** (the library is not deterministic): 292-300 found of 928 in four runs of the same row
  (range 8), 0 wrong places and 0 control answers in every run.
- **Fair test**: the fine-tuned BEVPlace++ finds 260 / 7 / 0 (submaps) and 228 / 13 / 0 (single scans) on the opened
  site, with 1 and 6 control answers; our single view finds 251 / 0 / 0 (round 11 rule; 126 with the present rule) and
  our growing horizon 319 / 3 / 0, with 0 control answers. The other baselines find less: BTC 130 (3 wrong, 3 control
  answers), BEVPlace++ public 71-85, fine-tuned EgoNN 41-85 (1 wrong each, up to 13 control answers), EgoNN public
  1-21, STD 5-15, KISS-Matcher 3-4, Scan Context 0-1.
- **Where a baseline is better than ours on this site**: the fine-tuned BEVPlace++ finds more than our single view
  with the present rule (260 against 126) and about as many as with the round-11 rule (251); its maximum F1 0.904.
  Our growing horizon finds the most (319). KISS-Matcher, which led indoors on the development sites, finds 3-4 here.

## 4. Open decisions

Done in round 2 (items 1-4 of the first version): fine-tuning of BEVPlace++ and EgoNN, the GPU build of
MinkowskiEngine, KISS-Matcher with stored map features, the STD / BTC search, idle timings. Open:

1. **The fine-tuned BEVPlace++ is now the strongest single-view baseline** (validation 601 found against our 298),
   but its held-out threshold gave 5 wrong places and 1 control answer on validation. Options for the paper: report
   it as frozen (as here); add its curve only; or give it more held-out data for the threshold (for example a whole
   tuning walk instead of the last 30% of each walk). Our reading: report it as frozen, with the curve.
2. **Fine-tuning of our method on the same data**: the baselines now use the development walks for training; our
   front-end and engine values were set on the same sites by hand. A fine-tuning of the BEVPlace++ network with more
   training queries (the map keyframes of the tuning walks, hand-held to hand-held pairs) was not tried.
3. **Accumulated queries with fine-tuned weights** (BEVPlace++, EgoNN) were not run: round 2 item 2 used the public
   weights. KISS-Matcher on the accumulated cloud has the best every-answer count (778 of 928) but needs a high
   threshold for zero wrong places; a better score (for example inliers per keypoint) was not tried, because it
   would be our change to the method.
4. **KISS-Matcher is not deterministic** (voxel grid with an atomic counter); one run per row is reported. Repeated
   runs would give its spread.
5. More baselines if reviewers ask: LoGG3D-Net, HOTFLoc++ (non-commercial licence), RING++, TEASER++ / Quatro++.

## Code

- [scripts/spires_baselines/](../scripts/spires_baselines/): `common.py` (paths, queries, views, levelling),
  `prepare.py` (virtual views of the 5 m grid, query cloud cache), `run.py` (method adapters and driver),
  `evaluate.py` (ground truth, metrics, tables, figure), `job.sh` (memory limit and the graphics-processor lock of
  the main checkout), `fetch_code.sh` (third-party code as a tarball of one commit), `env_me.sh` (separate
  environment for MinkowskiEngine), `env_kiss.sh` (separate environment for KISS-Matcher), `chain.sh` (runs of one
  split), `egonn_adapter.py`. Round 2: `accum.py` (accumulated queries), `bev_finetune.py` (BEVPlace++ fine-tuning),
  `egonn_finetune.py`, `env_me_gpu.sh`, `kiss_server.cpp`, `env_kiss_cpp.sh`, `kiss_cpp_adapter.py`, `search.sh`
  (STD / BTC search), `par.sh`, `timing.py` and `timing_all.sh` (idle timings); `common.ft_split` (fine-tuning
  split). No change to `src/`, to the engine, to `pyproject.toml` or to the lock file.
- Third-party code (outside git, `data/work/demos/spires_baselines/third_party/` and `env/`), read before it was run;
  no network access at run time:

| Code | Repository and commit | Licence | Use |
|---|---|---|---|
| BEVPlace++ | zjuluolun/BEVPlace2 2d0636d (submodule `external/bevplace2` of the main checkout), weights `runs/Aug08_10-17-29/model_best.pth.tar` (KITTI 00) | MIT | network and weights; wrapper `methods/bevplace.py` |
| STD | hku-mars/STD 6e5903c (`external/standalone/std`, built runner) | GPL-2.0 | released core, served by `scripts/native/runner.cpp` |
| BTC | hku-mars/btc_descriptor 742af15 (`external/standalone/btc`) | no licence file | released core, same runner |
| EgoNN | jac99/Egonn 84d5cc2, weights `weights/model_egonn_20210916_1104.pth` (MulRan, Apollo-SouthBay) | MIT | model, quantiser; the RANSAC call copied with the same values (`egonn_adapter.py`); `wandb` only in training (not imported) |
| MinkowskiEngine | NVIDIA/MinkowskiEngine 02fc608 (0.5.4), processor build, patches in `PATCHES_spires_baselines.txt` | MIT (LICENSE file) | sparse convolutions of EgoNN |
| KISS-Matcher | PyPI `kiss-matcher` 1.0.2 (MIT-SPARK/KISS-Matcher), binary wheel | MIT | global registration; the Python wrapper was read, the compiled library was not |
| MinkLoc3Dv2 | jac99/MinkLoc3Dv2 2413a5d | MIT | downloaded, not run |
| Scan Context | re-implementation of the repository (`methods/scan_context.py`) | - | descriptor, ring key, column shift |
| KISS-Matcher C++ (round 2) | MIT-SPARK/KISS-Matcher tag v1.0.2, commit e3440b6 (the PyPI 1.0.2 release); CMake fetches ROBIN v.1.2.7, MIT-SPARK/pmc 4bbd40a, xenium (branch main, not pinned); system Eigen 3.4, oneTBB 2021.11, FLANN 1.9.2 | MIT | `kiss_server.cpp` (ours): map voxel grid and Faster-PFH once, per query the library's steps (`env_kiss_cpp.sh`, `kiss_cpp_adapter.py`) |
| MinkowskiEngine GPU build (round 2) | build copy of 02fc608 with one more patch (`coordinate_map_gpu.cuh`, `reserve()`), g++ 12.4.0 from conda-forge through micromamba 2.10.0 (user space), CUDA 12.9 | MIT | EgoNN on the graphics processor and its fine-tuning (`env_me_gpu.sh`, `egonn_finetune.py`) |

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
    # round 2
    scripts/spires_baselines/env_kiss_cpp.sh; scripts/spires_baselines/env_me_gpu.sh
    $J views_tune cpu prepare.py views --split tune --workers 5                     # then --split val
    scripts/spires_baselines/search.sh "$(printf 'g%02d ' $(seq 0 23))"             # then NATIVE_BEST_STD=g22 ... "s1 s2 s3" std
    CLOUDS=sub ACCS="acc60 dense10 dense20" scripts/spires_baselines/chain.sh tune cpu sc   # also bevplace (shared), kiss_cpp
    $J bev_finetune40 shared bev_finetune.py --epochs 40 --lr 1e-5
    PY=<env/me_gpu python> EGONN_DEVICE=cuda EGONN_WEIGHTS=<egonn_ft/model_best.pth> scripts/spires_baselines/chain.sh tune shared egonn_ft
    evaluate.py thresholds --rows kiss_cpp std@s3 btc@g03 bevplace_ft egonn_ft sc:acc60 bevplace:dense10 kiss_cpp:dense20
    evaluate.py tables --rows kiss_cpp bevplace bevplace_ft egonn egonn_ft sc std@s3 btc@g03 --out _single
    evaluate.py tables --rows kiss_cpp:dense20 bevplace:dense10 sc:acc60 --out _seq --ours grow
    scripts/spires_baselines/timing_all.sh                                           # BASE_ONLY=1: baseline rows again
