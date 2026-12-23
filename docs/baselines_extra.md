# Three more baseline rows: EgoNN + SpectralGV, STD on Sejong, Outram (2026-12-23)

Car test sets and labels as [lidar_benchmarks.md](lidar_benchmarks.md) and [map_null.md](map_null.md) section 13.1:
found = within 2 m and 5 deg, wrong = beyond 15 m, near = the other answers, c = answers to control queries (a query
set against the map of another place); every query is scored. Form (a) = the papers' rule (queries with a map entry
within 5 m; MulRan loop closure 3 m). R100 = recall at 100% precision when the score is swept over all answers of the
test set (an oracle: it uses the test labels). Ours = the final design of map_null.md section 13 (thresholds from
the map, no value per data set); Sejong: docs/baseline_scale.md section 5. Code: `scripts/baselines_extra/`. Results:
`data/work/demos/lidar_benchmarks/baselines_extra/sgv_eval.json`; run files beside the other methods
(`.../runs/egonn_sgv*/`, `.../mulran_xs/runs/std/Sejong02_own.jsonl`).

## 1. EgoNN + SpectralGV

**How run.** SpectralGV release (csiro-robotics/SpectralGV 942dd14, `evaluation/EgoNN/SGV_EgoNN`) on the EgoNN
release weights (trained on MulRan Sejong and Apollo-SouthBay). Per query: EgoNN global descriptor, the 20 nearest map
entries by L2 distance (n_topk = 20, the paper's tables), SpectralGV score of each (128 key points, nearest-neighbour
matching of the local descriptors, pairwise-distance graph with d_thresh 0.4 m, leading eigenvector by power
iteration), re-ranked by that score; pose by the RANSAC of the EgoNN evaluation against the new first candidate.
The maths of `sgv_utils.py` is unchanged; scans with fewer than 128 key points (NCLT) form their own batch.

- Queries, maps, exclusions and map poses are those of every stored EgoNN run (each file answered again, query for
  query). EgoNN features: the stored EgoNN tables; new only for DCC02, Sejong02 and the eight NCLT query sessions
  (same adapter, same ground cut per data set). Check: the first candidate before re-ranking equals the one of the
  stored EgoNN run in every query that has a map (all files).
- Three accept scores, one answer: the spectral score of the chosen candidate (`egonn_sgv`), minus its descriptor
  distance (`egonn_sgvd`), its RANSAC inliers (`egonn_sgvi`, the EgoNN score).
- Thresholds: per data set and score, the largest score of a false development answer (wrong place, control or
  negative answer); accept above it. Development sets as the EgoNN rows (KITTI 07, 09, 13, 15, 16, 18 + negatives
  03, 04, 10; MulRan Riverside03 and Riverside01 -> 03; NCLT 2012-05-26 and 08-20); Sejong takes the MulRan
  across-sessions value. Frozen before the test tables were computed (one evaluation pass,
  `sgv_eval.py`). The EgoNN rows recomputed by the same script give the stored numbers of section 13.1 exactly.
- Training data overlap: the EgoNN weights were trained on MulRan Sejong; Sejong02 is not a held-out test for EgoNN
  or EgoNN + SpectralGV. No other test set is in the training data.

**Thresholds (development: found / near / wrong at the threshold; 0 control answers in every row):**

| Data set | Spectral score | Descriptor distance | Inliers (EgoNN alone) |
|---|---|---|---|
| KITTI global loc. | 0.217 (1,236 / 18 / 0) | 2.320 (1,025 / 9 / 0) | 83 (1,108 / 18 / 0); EgoNN 75 |
| KITTI loop closure | 0.247 (1,260 / 0 / 0) | 2.269 (1,040 / 0 / 0) | 91 (1,026 / 0 / 0); EgoNN 87 |
| MulRan loop closure | 0.582 (1,360 / 0 / 0) | 2.552 (1,709 / 0 / 0) | 91 (1,613 / 0 / 0); EgoNN 74 |
| MulRan across sessions (and Sejong) | 0.473 (0 / 1 / 0) | 3.376 (0 / 0 / 0) | 99 (0 / 0 / 0); EgoNN 99 |
| NCLT | 0.554 (116 / 1 / 0) | 2.345 (278 / 25 / 0) | 93 (288 / 4 / 0); EgoNN 77 |

Descriptor distance: accept if the distance is below the value.

**Test, form (b): found / near / wrong, c; R100 (b) %.** Queries: 7,135 / 17,135 / 21,421 / 8,140 / 27,970 / 18,235.

| Method | KITTI global loc. | KITTI loop closure | MulRan loop closure | MulRan across sessions | NCLT | Sejong |
|---|---|---|---|---|---|---|
| **Ours, final design** | **2,466** / 0 / 0, c 0; **34.7** | **2,958** / 0 / 0, c 0; **17.7** | **9,890** / 27 / 1, c 0; **45.9** | **2,886** / 3,422 / 0, c 0; **38.3** | **20,858** / 268 / 0, c 0; **76.8** | 9,579 / 1,942 / 0, c 0; **78.5** (accumulation **10,413** / 2,107 / 0; 75.1) |
| EgoNN | 1,831 / 14 / 18, c 0; 20.3 | 1,755 / 15 / 20, c 0; 4.2 | 6,973 / 0 / 0, c 0; 34.2 | 593 / 644 / 0, c 0; 8.1 | 5,202 / 79 / 2, c 0; 9.2 | 2,014 / 655 / 4, c 0; 2.3 |
| EgoNN + SGV, spectral score | 2,046 / 15 / 26, c 0; 23.9 | 2,129 / 15 / 18, c 0; 10.6 | 4,525 / 0 / 0, c 0; 27.1 | 2,016 / 1,841 / 53, c 0; 9.9 | 868 / 15 / 1, c 0; 0.8 | 8,905 / 1,621 / 177, c 0; 3.3 |
| EgoNN + SGV, descriptor distance | 1,583 / 15 / 0, c 0; 22.9 | 1,624 / 15 / 1, c 0; 9.4 | 5,684 / 0 / 0, c 0; 32.2 | 2,623 / 1,929 / 37, c 0; 10.4 | 1,009 / 96 / 4, c 0; 2.8 | 10,021 / 1,733 / 122, c 0; 4.0 |
| EgoNN + SGV, inliers | 1,791 / 15 / 27, c 0; 14.7 | 1,701 / 15 / 31, c 0; 5.3 | 5,525 / 0 / 1, c 0; 22.2 | 783 / 797 / 0, c 0; 9.6 | 1,463 / 27 / 0, c 0; 8.0 | 2,389 / 751 / 28, c 0; 0.6 |

**Test, form (a): true by pose / positives (wrong beyond the radius); R100 (a) %.**

| Method | KITTI global loc. (2,040) | KITTI loop closure (2,181) | MulRan loop closure (7,648) | MulRan across sessions (6,520) | NCLT (24,168) | Sejong (16,899) |
|---|---|---|---|---|---|---|
| **Ours, final design** | 1,963 (0); 96.3 | 2,056 (0); 94.7 | **7,352** (0); **99.4** | **2,779** (871); 0.0 | **19,565** (0); **82.5** | 9,577 (125); **1.8**; accumulation **10,406** (107); **5.2** |
| EgoNN | 1,824 (0); 95.0 | 1,755 (0); 94.0 | 6,880 (0); 93.7 | 593 (62); 0.6 | 5,202 (9); 10.8 | 2,014 (16); 0.9 |
| EgoNN + SGV, spectral score | **1,985** (0); **99.7** | **2,096** (0); **99.4** | 4,525 (0); 76.0 | 2,016 (435); **2.7** | 868 (1); 1.0 | 8,905 (217); 0.1 |
| EgoNN + SGV, descriptor distance | 1,583 (0); 91.7 | 1,624 (0); 91.1 | 5,684 (0); 89.3 | 2,623 (464); 0.2 | 1,009 (23); 1.3 | 10,020 (164); 0.0 |
| EgoNN + SGV, inliers | 1,785 (0); 99.7 | 1,700 (0); 99.3 | 5,520 (1); 62.0 | 783 (88); 0.7 | 1,463 (0); 9.4 | 2,387 (51); 0.4 |

Ours in form (a) counts "by pose" here (section 13.1 also gives "by place"). Recall over all queries / over queries
with a map entry within 5 m = found / queries and the form (a) pose count / positives of the tables.

**Time per query** (median, full chain from the scan, 400 evenly spread queries under the exclusive GPU lock):
MulRan DCC02 -> DCC01 30.7 ms (EgoNN descriptor 24.2, retrieval 2.2, SpectralGV 1.8, RANSAC 1.2); NCLT 2012-02-04
30.9 ms (23.7 / 2.5 / 1.6 / 1.2). The stage medians of the test runs (stored EgoNN descriptor time plus the measured
stages, shared GPU lock) are 20.9-28.6 ms. Ours: 5.1-9.5 ms on KITTI and MulRan, 37.2 ms on NCLT (section 13.1).

**Map memory.** EgoNN entry (global descriptor, 128 key points and descriptors): 67,072 bytes; SpectralGV adds
nothing. KITTI 00 map (3,000 entries) 201 MB, DCC01 244 MB, Riverside01 305 MB, NCLT 2012-01-15 453 MB, Sejong01
1,176 MB. Ours: landmark map 9.6-13.1 MB for DCC01, Riverside01 and NCLT (engine cache built at load 215-310 MB).

**Reading.** Re-ranking raises the found count of EgoNN where the first retrieval was wrong (MulRan across sessions
593 -> 2,016-2,623, Sejong 2,014 -> 8,905-10,021, KITTI loop closure 1,755 -> 2,129), but none of its three scores
separates right from wrong answers across data sets: with thresholds from development the test sets still get wrong
places (KITTI 26 and 18, MulRan across sessions 37-53, Sejong 122-177), and on NCLT and MulRan loop closure the
development thresholds are so high that it finds less than EgoNN alone.

## 2. STD on MulRan Sejong

**How run.** The STD wrapper of the other MulRan rows (`xs.py`: key frames of 10 scans joined by scan-to-scan GICP
odometry, voxels 0.25 m, serve mode of `scripts/native/runner.cpp`, map entries every 1 m: 17,536 key frames of
Sejong01; queries every 1 m of Sejong02: 18,235). Threshold: the frozen MulRan across-sessions value 0.8289 (as every
other Sejong row). Control: Sejong02 -> DCC01 (stored run) and every 10th DCC02 query -> Sejong01.

**Deviation.** The whole Sejong01 map does not fit the memory limit (docs/baseline_scale.md section 5). The map is
split into 5 shards of 3,507 consecutive key frames (3.4-5.0 GB at ready); each shard answers every query (runner
restarted with the same shard above 6.5 GB); the answer is the shard answer with the highest STD score. STD thus
verifies its top candidates in every shard, not over the whole map. `std_sejong.py`, `std_chain.sh`.

| | Form (b) found / near / wrong, c | R100 (b) | Form (a) pose / 16,899 (wrong) | R100 (a) | ms per query |
|---|---|---|---|---|---|
| **Ours, accumulation / single scan** | **10,413** / 2,107 / 0 / **9,579** / 1,942 / 0, c 0 | 75.1 / 78.5 | 10,406 (107) / 9,577 (125) | 5.2 / 1.8 | 29.4 / 6.4 |
| STD (key frames, 5 shards) | 967 / 468 / 292, c 0 of 2,146 | 0.0 | 967 (369) | 0.0 | 705 (sum of the 5 shard calls; one call about 140) |

The two STD control runs give 0 answers above the threshold (largest score against Sejong01: 0.548).

## 3. Outram: not run

The release (Pamphlett/Outram 54a3419) cannot be run on our data without a substitute. What blocks it:

1. **Its nodes need semantic labels.** The query nodes come from `clusterManager::segmentPointCloud`, which keeps only
   points of the label ids car (0), trunk (9) and pole (10) read from a per-point `.label` file (the output of a
   segmentation network) and clusters each class. Without labels there are no nodes. `use_semantic: false` only drops
   the label check in the matching (`SearchCorresGeoSTD`); the nodes stay semantic clusters.
2. **No map builder in the release.** The map is an input file (`cluster_map.pcd` with labels and normals, and
   `covariances.bin`); the release has no code that builds it (the option `gen_cluster_map` is read nowhere).
3. **ROS 1 program.** `examples/global_localization.cpp` and `include/desc/STDesc.h` need roscpp and
   visualization_msgs (catkin); this workstation has ROS 2 Jazzy. The core (STDesc.cpp, TEASER++ with PMC) could be
   compiled with stub headers, but no tool of the release runs without ROS.
4. **With our object landmarks as nodes the maximum-clique input explodes.** Counted with the release's rules
   (`outram_check.py`: 9 nearest nodes, sides 0.5-50 m, key = sides at 1 m, side difference below 3%, zero normals):
   KITTI 00 map 12,608 object nodes, 262,541 triangles; 20 queries of 00 with a median of 76 object nodes give
   19,000-200,000 matching triangle pairs, that is up to 58,000-602,000 vertex correspondences per query (median
   183,000) into an exact maximum-clique search (TEASER++, PMC_EXACT, time limit 3,600 s). The paper's run had a few
   tens of semantic clusters per scan and reports that its all-to-all form ran out of 32 GB at about 5,100 map
   clusters. A run would need a pruning that the release does not have, i.e. a substitute.

## Limits

- SpectralGV on LoGG3D-Net was not run: its release needs torchsparse 1.4.0 (not built for this GPU and PyTorch), and
  per-point local features without batching (2.7-2.8 s per query reported by UniLGL, Table IV), about 80 h for the
  six test sets and their development sets.
- EgoNN + SpectralGV times of the test runs use the stored EgoNN descriptor times; the full-chain times above come
  from separate timing runs.
- The STD Sejong row searches 5 map shards (section 2).
- R100 is an oracle over the test labels; the found / near / wrong counts use the development thresholds.
