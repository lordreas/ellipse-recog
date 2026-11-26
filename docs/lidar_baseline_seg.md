# SegMatch as a baseline on the Boreas RT freeway (agent "segbase", 2026-11-26)

User request (2026-11-26): "another baseline would be segmap or segmatch on the boreas rt dataset". SegMatch (Dube,
Dugas, Stumm, Nieto, Siegwart, Cadena, ICRA 2017) runs here as a re-implementation with the released source as the
reference. SegMap (RSS 2018) was not run: its trained descriptor cannot be downloaded (section 2). Every count below
can be recounted from the per-scan tables `data/work/demos/limits/tables/sg-*.csv` (section 9).

## Summary

Map: southbound drive `boreas-2025-07-18-16-24` (57.4 km). Found = within 2 m and 5 deg of the truth; near = other
answers within 15 m; wrong place = beyond 15 m; none = no answer. Reference = `ours_gpu_tri_comb`. Single scan: with
the object check, column `obj` of `tables/fw-direction-perscan.csv`. Submap: run `runs/scale-s-k-fw` (40 m before
the query, scans 4 m apart, oracle odometry, no object check). Distance bands in metres from the map drive.

| Query | Method, setting | same direction: found | opposite direction: found (0-15 / 15-30 / 30-50 / over 50) | near / wrong place | Glen Shields set E against the freeway map: answers of 615 | time per query, median | map |
|---|---|---|---|---|---|---|---|
| one scan, all 5,679 + 5,790 scans | reference | 5,520 (97.2%) | 2,938 (50.7%): 559 of 588 / 762 of 954 / 1,587 of 4,001 / 30 of 247 | 6 / 0 | 0 | 7.2 ms, GPU (back-end) | 357 MB |
| one scan | SegMatch, published values | 0 | 0 | 0 / 0 | 0 | 0.009 s, processor | 1.9 MB |
| one scan | SegMatch, setting chosen on Glen Shields | 5 (0.1%) | 0 | 0 / 0 | 0 | 0.080 s, processor | 1.9 MB |
| submap, every 10th query (568 + 555) | reference | 565 (99.5%) | 394 (71.0%): 57 of 59 / 86 of 96 / 251 of 400 / - | 0 / 0 | not run | | |
| submap | SegMatch, published values | 2 (0.4%) | 0 | 0 / 0 | 0 | 0.096 s, processor | 1.9 MB |
| submap | SegMatch, setting chosen on Glen Shields | 3 (0.5%) | 0 | 0 / 1 | 0 | 0.33 s, processor | 1.9 MB |

"Setting chosen on Glen Shields": every point of the scan and 1 point per voxel on the query side (published: every
second point, 2 points per voxel); least cluster size 5 for the submap, 4 for one scan (section 4).

- **SegMatch does not localise on the 57 km freeway map.** In the form it is published for (a local cloud of 40 m of
  scans) it finds 2-3 of 568 same-direction queries and none of 555 in the opposite direction; with one scan it
  finds 0-5 of 11,469. On Glen Shields validation (a 4.5 km map) the same code finds 78 of 414 (published values)
  and 156 of 414 (chosen setting), with no wrong place; the reference finds 410 there.
- **Why (ORACLE funnel, section 6).** The segments are there: 23% of the same-direction query segments have a map
  segment within 1 m at the true pose (Glen Shields: 28%). The 7 eigenvalue features do not retrieve them. The true
  map segment ranks at a median of 14% of the map in feature distance (Glen Shields: 12%), so it is among the 200
  nearest for 7.6% of them on the freeway map (45,233 segments) against 28.8% on the Glen Shields map (4,747
  segments). Only 4 of 568 same-direction queries keep the 4 true matches that the geometric check needs (Glen
  Shields: 132 of 414).
- **Map size is the larger cause, the scene the smaller.** With the freeway map cut to 2.5 km around the true
  position (an ORACLE input; about 4,000 segments, the size of the Glen Shields map) the true segment is among the
  200 nearest for 29% again, and the published setting finds 19 of 568 same-direction queries (2 near, 2 wrong
  place); the chosen setting finds 61 of 568 and 5 of 555 with no wrong place. Glen Shields finds 78 of 414 at the
  same map size: a freeway local cloud has a third of the voxels (36,000 against 105,000) and half the segments
  (24 against 47).
- **Wrong places.** The guard (615 scans of Glen Shields set E) gets no answer at a least cluster size of 4 or more
  in any setting; at 3 it gets 1-139 answers. The chosen setting gives one wrong place on the freeway (a cluster of
  5 false matches, 15.4 km away; opposite direction, 38 m from the map drive). The published setting gives none,
  because it gives almost no answer.
- **Run time and storage.** Everything runs on the processor (no step on the GPU). The map is small: 45,233
  segments, 1.9 MB as float32 (centroid, 7 features, point count) against 357 MB for the reference. Map build: 701 s
  wall with 6 processes (4,186 s summed), of which 410 s are the input filter of the 22,003 map scans.

## 1. What runs here, and what is faithful (G1)

**Code read.** SegMatch is the package `segmatch` of github.com/ethz-asl/segmap (the old repository
ethz-asl/segmatch redirects there). Three versions were read: the first public commit `78429432` (November 2016,
the version of the paper), `3bdff9f` (February 2017, the release at ICRA 2017) and `master` `7b9b258` (March
2021). Copies (GitHub tarballs, read, not built): `data/work/demos/boreas/baselines/seg/ext/`. Paper text: arXiv
1609.07720.

**Why not the original binary.** Docker works for this user, so a container build was allowed. It was not done:
- The version of the paper needs ROS (Indigo/Kinetic), catkin, `laser_slam` (gtsam, libpointmatcher, libnabo,
  minkindr) and the OpenCV 2 C interface of the random forest (`CvRTrees`). It runs as ROS nodes on a bag file, so
  57 km of Boreas scans would need a bag or a new driver in any case.
- The version that builds with newer OpenCV (2018 and later) has no random forest
  (`OpenCvRandomForest::findCandidates`: "RF is not implemented anymore"). It matches by k nearest neighbours and a
  hard threshold on the feature distance, and verifies with a maximum clique (the recognizer of RA-L 2018). That is
  not the SegMatch of the paper.
- The trained KITTI forest (`random_forest_eigen_25trees.xml`) and the KITTI target maps are on the server of the
  SegMap weights, which cannot be reached (section 2). The forest has to be trained again in any case.

**What was done instead (option b).** A re-implementation in Python, `src/ellipse_recog/methods/segmatch.py`, that
follows the released source step by step. The two steps that are library code in the release call the same
libraries here, through `scripts/native/segmatch_native.cpp` (g++ against the system PCL 1.14 and OpenCV 4.6; no
ROS, no container):
- the random forest: OpenCV ml `RTrees` (the successor of `CvRTrees`); probability = share of the 25 trees that vote
  "match", as `CvRTrees::predict_prob`;
- the geometric verification: `pcl::GeometricConsistencyGrouping` with its RANSAC rejector, called as
  `SegMatch::filterMatches` (3bdff9f) calls it.

**Steps and values.** Paper = section IV-A and Table I; release = `kitti_localization.yaml` and the source of 3bdff9f.

| Step | Paper | Release | Here |
|---|---|---|---|
| input filter | uniform subsampling to half; ground removed by a minimum height | every 12th point; zMin -1.2 m (KITTI sensor at 1.73 m); range 50 m | every 2nd point; z > -1.60 m in the LiDAR frame (0.53 m above the road; Boreas LiDAR at 2.13 m, measured on scans of three drives); range 50 m |
| local cloud | a scan every 1 m of travel; cylinder R = 60 m; voxel 0.1 m, at least 2 points | laser_slam local map (scans within 80 m, ICP odometry); voxel 0.1 m, 1 point | scans of the 40 m before the query, at least 4 m apart (the reference's submap rule; on the freeway only these scans are on disk); oracle odometry (the motion of the pose file inside the window); cylinder 60 m; voxel 0.1 m, at least 2 points |
| segmentation | Euclidean clustering 0.2 m; 100 to 15,000 points | same; 200 to 15,000 | 0.2 m; 100 to 15,000 (connected components of the 0.2 m ball graph, as `pcl::EuclideanClusterExtraction`) |
| filters | - | segments that reach the cylinder (R - 1 m) removed; of two segments with centroids within 2 m, one removed | same |
| features | 7 eigenvalue features (Weinmann) | 7 values from the normalised eigenvalues sorted ascending, divided by fixed constants (`eigenvalue_based.cpp`) | the formulas of 3bdff9f, with their quirks (the smallest eigenvalue in the denominators; only the last term of the eigen-entropy divided) |
| retrieval | k-d tree, 200 nearest | libnabo, 200 nearest, unscaled features | exact k-d tree (SciPy), 200 nearest, unscaled features |
| classifier | random forest, 25 trees, on (difference, f_i, f_j), 21 values; threshold at a false positive rate of 0.2 (0.81 on KITTI) | 35 values: abs. difference, difference / abs(f_map), difference / abs(f_query), abs(f_query) twice | the release's 35 values; 25 trees trained on Glen Shields (section 4) |
| verification | RANSAC on centroids, resolution 0.4 m, at least 4 segments | PCL geometric consistency grouping (0.4 m), largest cluster | same; the cluster keeps at least 4 matches (the off-by-one of the PCL threshold in 3bdff9f, fixed in 2018, is not copied) |
| pose | 6-DoF transform of the cluster | the RANSAC model of the cluster | the RANSAC model (3 centroids); see deviation 6 |

**Deviations, in full:**
1. Map scans: the 22,003 map keyframes of the split (about 2.6 m apart; Glen Shields 2 m), not a scan every 1 m.
   The map is segmented in tiles of 200 m with a margin of 60 m (a cluster belongs to the tile of its centroid; 30
   clusters that reached the edge of a tile's cloud were dropped); then the duplicate filter over the whole map.
2. Query local cloud: 40 m of scans at least 4 m apart (median 7 scans on the freeway, 10 on Glen Shields) placed
   with the oracle odometry, instead of the laser_slam local map with ICP odometry (a scan every 1 m, up to 80 m
   back). Same window and motion as the reference's submap row.
3. Ground removal: the KITTI height threshold moved to the Boreas sensor height (0.53 m above the road).
4. Forest: trained on Glen Shields instead of KITTI sequence 06. Its training values (depth 25, at least 10 samples
   per node, square root of the 35 inputs per split) are not published and were not searched.
5. Operating point: a false positive rate of 0.2 cannot be reached, because 84% of the held-out false pairs get no
   vote. The threshold is "at least one of 25 trees" (false positive rate 0.156, true positive rate 0.69 on the
   held-out pairs), the closest point at or below 0.2.
6. If PCL's RANSAC finds no sample of 3 centroids that are farther apart than its spread threshold, PCL returns the
   identity with the whole consensus set, and the release would answer with the identity. Here that cluster is
   fitted (Kabsch) and answered. It happened for the chosen answer in no run with the full freeway map, in 1 Glen
   Shields validation answer and in 1-9 answers per ORACLE window run; every one of them was a wrong place (a tight
   group of false matches). Column `ransac_failed`.
7. The duplicate filter visits the segments in index order (the release: hash-map order).
8. Run time: Python and NumPy/SciPy with the native forest and grouping; one thread per query, 6 queries in
   parallel on a machine shared with other agents. The release is C++; the paper gives 796 ms per local cloud
   (RF_eigen, i7-4900MQ), of which 429 ms segmentation.
9. Single scan: not a use of SegMatch in the paper. It runs with the same code and the scan as the local cloud.

## 2. SegMap: not run

SegMap's descriptor is a 3D CNN trained on KITTI (TensorFlow 1.8). The weights are only published at
`http://robotics.ethz.ch/~asl-datasets/segmap/segmap_data/trained_models/segmap64/` (files `checkpoint`,
`graph.pb`, `model.ckpt.index`, `model.ckpt.data-00000-of-00001`, `model.ckpt.meta`). Evidence (2026-11-26):
- the server redirects to `https://wiki.asl.ethz.ch/~asl-datasets/segmap/segmap_data/`, whose TLS certificate has
  expired (curl: error 60, "certificate has expired"; the web fetch tool: "certificate has expired");
- a download with the certificate check turned off was refused by the permission system of this session;
- the web archive holds only the directory listings of 2019-01-20, not the files (CDX query of
  `robotics.ethz.ch/~asl-datasets/segmap/segmap_data/*`); a web search found no mirror.

If the user allows the download (or places the five files under `data/work/demos/boreas/baselines/seg/ext/`), the
variables can be read from the checkpoint without running its graph (`tf.train.load_checkpoint` in a separate
environment) and the network of `segmappy/models/model_groups_tf.py` rebuilt. The SegMap pipeline then uses the
2018 recognizer (maximum clique) instead of the forest. Not done.

## 3. Maps (G2)

| | Glen Shields outbound | Freeway |
|---|---:|---:|
| map scans (keyframes) | 2,237 | 22,003 |
| tiles of 200 m | 41 | 551 |
| voxels in the tile clouds (with overlap) | 47.0 M | 300.8 M |
| segments kept by the tiles | 5,352 | 53,453 |
| removed as duplicates (2 m) | 605 | 8,220 |
| **segments in the map** | **4,747** (1,050 per km) | **45,233** (790 per km) |
| storage for matching (float32 centroid and 7 features, uint16 point count) | 0.2 MB | 1.9 MB |
| file `segments.npz` (float64) | 0.4 MB | 4.0 MB |
| build: input filter of the scans, wall / summed over 6 processes | 59 s / 349 s | 410 s / 2,451 s |
| build: tiles, wall / summed | 51 s / 291 s | 291 s / 1,735 s |

Same poses as the reference's map builder (`MapFrame.T_map_lidar` of the split's keyframes). The release also keeps
the points of every segment (for display); they are not needed for matching and are not counted. The filtered map
scans are cached (8.3 GB for the freeway, 1.7 GB for Glen Shields, `seg/cache/`); the cache is an intermediate, not
the map. A denser map (every point, 1 point per voxel) was tried on Glen Shields and stopped: its tiles exceed the
10 GB limit in the clustering step. Not pursued.

## 4. Forest and tuning on Glen Shields (G4)

Nothing was chosen on the freeway. Data: the validation region of boreas_plan.md section 9 (first 15% of the
outbound arc length).

**Forest** (`scripts/boreas/sg_train.py`, `seg/forest/gs-val/forest.json`). Local clouds (the query form above),
one every 5 m in the validation region of `2020-12-01`, `2021-01-26`, `2021-04-29` (training, 1,026 clouds) and of
`2021-07-20`, `2021-09-14` (held out, 617 clouds); the map drive is in neither. Each query segment takes its 200
nearest map segments in feature space; the truth labels a pair true if the centroids are within 1 m. Training: 5,092
true and 254,600 false pairs (1:50, as the paper). Held out: 7.4 M pairs, 2,599 true. ROC on the held-out pairs: at
least 1 vote of 25: false positive rate 0.156, true positive rate 0.69; at least 2 votes: 0.058 and 0.55; at least
4: 0.017 and 0.36. Pairs: 280 s; training: 54 s.

**Least cluster size and query input filter** (`scripts/boreas/sg_val.py`, `seg/sg-gs-val.md`). Rule written before
the validation rows were read: the smallest least cluster size with no wrong place among the 414 in-map validation
queries (sets A, B, B2, C, D) and no answer to the 109 not-in-map ones (set E). Found / near / wrong place / none of
414; set E answers:

| Query | least cluster size 3 | 4 (published) | 5 | 6 | rule's choice |
|---|---|---|---|---|---|
| submap, published input filter | 94 / 18 / 182 / 120; 61 | **78 / 14 / 0 / 322; 0** | 39 / 1 / 0 / 374; 0 | 18 / 0 / 0 / 396; 0 | 4 |
| submap, every point, 1 point per voxel | 200 / 11 / 193 / 10; 93 | 198 / 11 / 0 / 205; 1 | **156 / 6 / 0 / 252; 0** | 105 / 1 / 0 / 308; 0 | 5 |
| one scan, published input filter | 0 / 0 / 1 / 413; 0 | **0 / 0 / 0 / 414; 0** | 0 found | 0 found | 4 |
| one scan, every point, 1 point per voxel | 25 / 9 / 259 / 121; 56 | **17 / 5 / 0 / 392; 0** | 5 / 0 / 0 / 409; 0 | 1 / 0 / 0 / 413; 0 | 4 |

The denser query input filter doubles the found count of the submap on Glen Shields; it is the "chosen setting". The
map stays the published one. The one set E answer at size 4 of the dense submap is a degenerate cluster (deviation 6).
Reference on the same 414 queries: 391 (one scan) and 410 (submap) found, no wrong place.

## 5. Freeway results (G5)

Found / near / wrong place per direction and distance band (m from the map drive). "Chosen" = the setting chosen on
Glen Shields. Full tables with every least cluster size from 3 to 6: `seg/sg-scan.md`, `sg-scan-dense.md`,
`sg-submap.md`, `sg-submap-dense.md`.

**One scan, every scan of both query drives** (`sg-scan.csv`, `sg-scan-dense.csv`):

| direction | band | scans | reference found (near) | SegMatch published, size 4 | SegMatch chosen, size 4 |
|---|---|---:|---|---|---|
| same | 0-5 | 5,679 | 5,520 (1) | 0 / 0 / 0 | 5 / 0 / 0 |
| opposite | 0-15 | 588 | 559 (1) | 0 / 0 / 0 | 0 / 0 / 0 |
| opposite | 15-30 | 954 | 762 (0) | 0 / 0 / 0 | 0 / 0 / 0 |
| opposite | 30-50 | 4,001 | 1,587 (4) | 0 / 0 / 0 | 0 / 0 / 0 |
| opposite | over 50 | 247 | 30 (0) | 0 / 0 / 0 | 0 / 0 / 0 |
| opposite | total | 5,790 | 2,938 (5) | 0 / 0 / 0 | 0 / 0 / 0 |

**Submap, every 10th query** (the subsample of the reference's submap runs; `sg-submap.csv`, `sg-submap-dense.csv`):

| direction | band | queries | reference found | SegMatch published, size 4 | SegMatch chosen, size 5 | SegMatch dense, size 4 |
|---|---|---:|---:|---|---|---|
| same | 0-5 | 568 | 565 | 2 / 0 / 0 | 3 / 0 / 0 | 14 / 0 / 0 |
| opposite | 0-15 | 59 | 57 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| opposite | 15-30 | 96 | 86 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| opposite | 30-50 | 400 | 251 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 1 |
| opposite | total | 555 | 394 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 1 / 1 |

The subsample holds no query beyond 50 m. Every SegMatch query without an answer is "none". At least cluster size 3
(below the published value) the wrong places dominate the answers: submap published 7 found and 62 wrong of 1,123,
chosen 26 found and 242 wrong; one scan published 0 found and 7 wrong of 11,469, chosen 26 found and 582 wrong.

**Guard** (Glen Shields set E, test, 615 scans, 7-18 km from the freeway; every answer is a wrong place). Answers at
least cluster size 3 / 4 / 5 / 6: one scan published 1 / 0 / 0 / 0; one scan chosen 89 / 0 / 0 / 0; submap
published 42 / 0 / 0 / 0; submap chosen 139 / 0 / 0 / 0. Tables `sg-*-guard.csv`.

**Time per query** (seconds, median / p95, processor; one thread per query, 6 queries in parallel on a shared
machine; one decision, i.e. one call of the consistency grouping). No step runs on the GPU.

| Step | one scan, published | one scan, chosen | submap, published | submap, chosen |
|---|---|---|---|---|
| local cloud: input filter, placing, voxel grid | 0.006 / 0.015 | 0.013 / 0.033 | 0.045 / 0.189 | 0.088 / 0.478 |
| segmentation | 0.001 / 0.006 | 0.026 / 0.060 | 0.020 / 0.064 | 0.131 / 0.337 |
| description | 0.000 / 0.001 | 0.002 / 0.006 | 0.002 / 0.006 | 0.006 / 0.017 |
| k nearest in feature space | 0.000 / 0.001 | 0.002 / 0.005 | 0.001 / 0.003 | 0.002 / 0.006 |
| forest | 0.001 / 0.006 | 0.020 / 0.049 | 0.015 / 0.045 | 0.036 / 0.090 |
| geometric consistency | 0.000 / 0.002 | 0.013 / 0.096 | 0.007 / 0.083 | 0.044 / 0.307 |
| **total of the method** | **0.009 / 0.029** | **0.080 / 0.234** | **0.096 / 0.380** | **0.329 / 1.146** |
| reading and de-skewing the scans (data layer) | 0.034 / 0.106 | 0.028 / 0.088 | 0.162 / 0.361 | 0.138 / 0.356 |

The reference's 7.2 ms is its back-end on the GPU (scan objects to pose); its object extraction is not in that
number. SegMatch's times grow with the segments and candidates, not with the map (the k-d tree search is about
1 ms).

## 6. Why SegMatch loses here

ORACLE funnel (sums over the queries; the truth is read after the method answered): query segments, those with a map
segment within 1 m of the centroid at the true pose, those whose true map segment is among the 200 nearest in
feature space, those whose true pair passes the forest, and the queries left with at least 4 true pairs.

| Data, setting | queries | segments (median per query) | with a true map segment | true among the 200 nearest | true pair passes the forest | queries with 4 true pairs | found |
|---|---:|---|---|---|---|---:|---:|
| Glen Shields validation, submap, published | 414 | 19,003 (47) | 5,352 (28.2%) | 1,543 (28.8%) | 1,127 (73.0%) | 132 | 78 |
| freeway same direction, submap, published | 568 | 16,870 (25) | 3,862 (22.9%) | 292 (7.6%) | 150 (51.4%) | 4 | 2 |
| freeway opposite direction, submap, published | 555 | 15,336 (22) | 1,575 (10.3%) | 68 (4.3%) | 38 (55.9%) | 0 | 0 |
| freeway same, published, map cut to 2.5 km (ORACLE) | 568 | 16,870 (25) | 3,862 (22.9%) | 1,136 (29.4%) | 489 (43.0%) | 34 | 19 |
| Glen Shields validation, submap, dense | 414 | 39,146 (96) | 11,959 (30.5%) | 3,999 (33.4%) | 1,948 (48.7%) | 224 | 156 (size 5) |
| freeway same direction, submap, dense | 568 | 41,102 (66) | 11,325 (27.6%) | 827 (7.3%) | 396 (47.9%) | 15 | 3 (size 5) |
| freeway same, dense, map cut to 2.5 km (ORACLE) | 568 | 41,102 (66) | 11,325 (27.6%) | 3,496 (30.9%) | 1,223 (35.0%) | 123 | 61 (size 5) |
| freeway same direction, one scan, chosen | 5,679 | 182,800 (30) | 44,028 (24.1%) | 2,336 (5.3%) | 1,196 (51.2%) | 11 | 5 |

- **The segments are found again.** About a quarter of the query segments have a map segment within 1 m at the true
  pose, on the freeway (same direction) as on Glen Shields. In the opposite direction it is 8-10%: the map drive
  sees the other carriageway from 30-50 m.
- **Retrieval is the loss.** The rank of the true map segment by feature distance, as a share of the map, is about
  the same on both maps: median 14% of 45,233 on the freeway, 12% of 4,747 on Glen Shields; within the nearest 5%:
  33% and 31% (`sg-rank-*.json`, `tables/sg-rank-*.csv`). The 7 eigenvalue features place the true segment among a
  tenth of the map, not among a few. With a fixed k of 200 the share retrieved falls with the map: 7.6% against
  28.8%; cut to the size of the Glen Shields map, the freeway gives 29.4% again.
- **True matches against chance.** The check needs 4 consistent matches. On the full freeway map 4 of 568
  same-direction queries keep 4 true pairs after the forest (Glen Shields: 132 of 414), while each query passes
  about 1,100 pairs (median) to the check, almost all false. A least cluster size of 3 lets false clusters through
  (35 wrong places of 568); at 4 almost nothing is left.
- **The scene.** At the same map size (window of 2.5 km) the freeway finds 19 of 568 against 78 of 414 on Glen
  Shields. A freeway local cloud has a third of the voxels above 0.53 m (median 36,000 against 105,000; 100
  queries each, `scripts/boreas/sg_clusters.py`, `seg/sg-clusters.json`) and 37% of its voxels in clusters below 100
  points (Glen Shields 24%): open roadsides with few distinct objects.
- **The reference** does not describe single objects. It hashes the geometry of tuples of objects; the map size
  enters only through chance coincidences of tuples, which its vote and checks control.

## 7. Caveats

- A re-implementation, not the release binary. The steps follow the source; the forest and the grouping are the
  same libraries; the rest is NumPy/SciPy. No result of the release on Boreas exists to compare with.
- The forest is trained on Glen Shields (4.5 km map). Its false pairs come from the 200 nearest neighbours in a map
  ten times smaller than the freeway map. A forest trained at freeway scale might separate better, but the main loss
  is before the forest (retrieval).
- Odometry inside the window is the oracle (as in the reference's submap row). ICP odometry would not make the local
  cloud better.
- The window is 40 m with scans 4 m apart (7 scans on the freeway), shorter than the laser_slam local map of the
  paper (a scan every 1 m). On the freeway (26 m/s, a scan every 2.6 m) only these scans are on disk. On Glen
  Shields a denser input filter doubled the found count; a denser local cloud would help, but not against the
  retrieval loss of the large map (the dense setting finds 3 of 568 on the full map).
- Times are of Python on a shared machine. The release in C++ would be faster in segmentation and description; the
  run-time comparison (processor, 0.1-0.3 s per submap against 7.2 ms on the GPU) does not depend on that.
- The ORACLE window runs put the truth into the method's input. They are diagnosis only, never results.
- Glen Shields validation was used for the forest (three sessions), its threshold (two other sessions) and the two
  free choices (all validation queries). The validation numbers are therefore optimistic for SegMatch.

## 8. Not done, not verified

- SegMap (section 2); the 2018 recognizer (maximum clique) and the hard-threshold matcher of the later release.
- The ensemble of shape functions (the paper's RF_eigen+shapes variant).
- A dense map; a forest trained on maps of freeway size (that would use the freeway for training).
- The submap form on every query of the drives: only every 10th query has its 40 m of scans on disk; the rest needs
  about 150 GB of downloads.
- The common ICP after SegMatch's pose (not run, by the user's rule of 2026-11-18).

## 9. Files and commands

Code: `src/ellipse_recog/methods/segmatch.py` (method `segmatch`), `scripts/native/segmatch_native.cpp` and
`build_segmatch.sh` (native forest and grouping), `scripts/boreas/sg_build_map.py` (map), `sg_train.py` (forest),
`sg_run.py` (queries; one JSON line per query with the runner's errors), `sg_lib.py` (query clouds, ORACLE
numbers), `sg_val.py` (Glen Shields choice), `sg_table.py` (freeway tables), `sg_rank.py` (feature-space rank),
`sg_clusters.py` (where the voxels go), `sg_runs.sh` (every run), `tests/test_segmatch.py`.

Data, `data/work/demos/boreas/baselines/seg/`: `runs/<run id>/rows.jsonl` (one row per query: class, errors, times,
segments, ORACLE numbers, for every least cluster size 3-20), `forest/gs-val/`, `sg-*.md`, `sg-rank-*.json`,
`sg-clusters.json`, `logs/`, `cache/` (filtered map scans, 10 GB, can be deleted), `ext/` (downloaded source, read
only). Maps: `data/work/maps/outbound/segmatch-bec4ad7ef1ee/`, `data/work/maps/freeway/segmatch-bec4ad7ef1ee/`.

Per-scan tables, `data/work/demos/limits/tables/`: `sg-scan.csv`, `sg-scan-dense.csv`, `sg-submap.csv`,
`sg-submap-dense.csv` (freeway; columns `direction`, `near_map_m`, `band`, `ref` = reference class on the same scan,
`gc<k>_cls`/`_te`/`_re` = SegMatch at least cluster size k, times, ORACLE numbers), `sg-*-guard.csv` (set E),
`sg-submap-win2500.csv`, `sg-submap-dense-win2500.csv` (ORACLE window), `sg-gs-val-*.csv` (Glen Shields
validation), `sg-rank-*.csv` (rank of every true segment).

Commands (from the repository root; `sg_runs.sh` sets `BOREAS_ROOT`, `WORK_ROOT` and one thread per process):

    bash scripts/native/build_segmatch.sh
    scripts/tools/mem_run.sh 10 scripts/boreas/sg_runs.sh maps 6
    scripts/tools/mem_run.sh 10 scripts/boreas/sg_runs.sh forest 5
    scripts/tools/mem_run.sh 10 scripts/boreas/sg_runs.sh val 6
    scripts/tools/mem_run.sh 10 scripts/boreas/sg_runs.sh smoke 6
    scripts/tools/mem_run.sh 10 bash -c "scripts/boreas/sg_runs.sh fw-sub 6 && scripts/boreas/sg_runs.sh guards 6 && scripts/boreas/sg_runs.sh fw-scan 6"
    scripts/tools/mem_run.sh 8 bash -c "scripts/boreas/sg_runs.sh oracle 3 && scripts/boreas/sg_runs.sh rank 3"
    scripts/boreas/sg_runs.sh tables
    env -u PYTHONPATH uv run python scripts/boreas/sg_clusters.py --runs sg-gs-val-sub sg-fw-sub-FA sg-fw-sub-NB --limit 100
