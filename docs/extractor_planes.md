# Landmarks without a vertical: plane-removal clusters and three-plane corners

code removed on 2026-12-23, see tag before-cleanup-2026-12-23

Agent "planes", 2026-11-19. An investigation of two LiDAR landmark extractors that need no "up": nothing here is a
default, and the engine, the kernels and today's extractor are not changed. Today's extractor
([objects_gpu.py](../src/ellipse_recog/landmarks/objects_gpu.py), processor twin
[objects.py](../src/ellipse_recog/landmarks/objects.py)) removes the ground by height and needs a level sensor.

Every number in this document is measured in this session, unless it is marked otherwise. Found = within 2 m and
5 deg (no end-to-end run was made, see section 7). Ground truth is read only by the evaluation scripts.

## Summary

- **Plane-removal clusters are usable landmarks, but not better than today's objects relative to chance.** At
  the true pose they repeat as often as today's objects in the town (60.0% within 0.8 m) and less indoors (one
  scan 66% against 84%, 1 s submap 79% against 81%); they need no "up" (rotation invariant). Their chance level
  under a random 3D pose is about twice as high, so the ratio repeatability / chance is lower in every setting
  (town 47 against 83; indoors 22 against 25, submap 24 against 49). Against a random turn about the vertical
  (the false poses of a level sensor) they are better indoors (9.9 against 5.5) and worse in the town (8.9
  against 11.0). They are slightly less precise (within 0.2 m: town 12.2% against 14.9%).
- **Three-plane corners are precise but too rare to be landmarks.** The median query scan has 0 corners in the
  town, indoors and on the indoor submaps; no query has a quad of corners (median). Matched corners are 3-9 cm
  from their map corner (median); 88-100% of them lie within 0.2 m (today's objects: 25-47%). Three planes with
  measured points near a common point are rare: building bases are hidden by cars and hedges, and the old
  interior of Christ Church has arches, doorways, vaults and mouldings at its corners.
- **Today's objects work on the hand-held data when an IMU gives gravity.** Levelled with the IMU (tilt error
  1.9 deg median, 4.1 deg p90 against the truth), they repeat as well as when levelled with the ground truth
  (83.8% against 84.4% within 0.8 m).
- **The optional end-to-end run was not made**: no extractor reaches today's repeatability relative to the 3D
  chance level with landmarks enough for quads (section 7).
- **Time (processor prototypes, one thread, load average 25):** town 1.08 s (clusters) and 0.89 s (corners) per
  scan against 0.45 s for today's processor extractor; hand-held 0.23 s and 0.22 s against 0.07 s. Today's
  extractor on the GPU takes 0.8 ms per town scan (not measured here; [boreas_log.md](boreas_log.md), R3).

Main table (pooled shares over all landmarks of all queries; "matched quads" = quads of span 4-40 m whose four
landmarks all have a map landmark within 0.8 m at the true pose):

| Setting | Extractor | landmarks per scan, median | matched quads per scan, median | within 0.8 m | chance 3D | ratio | chance yaw | ratio yaw | within 0.2 m | error of matched, median |
|---|---|---|---|---|---|---|---|---|---|---|
| Town (Glen Shields val., 414) | today's objects | 187 | 262 | 60.0% | 0.7% | 82.6 | 5.4% | 11.0 | 14.9% | 0.33 m |
| | plane clusters | 302 | 399 | 60.0% | 1.3% | 47.0 | 6.8% | 8.9 | 12.2% | 0.36 m |
| | corners (support 0.8 m) | 0 | 0 | 69.4% (62 landmarks) | 0.0% | - | 0.2% | - | 69.4% | 0.05 m |
| | corners (support 1.6 m) | 0 | 0 | 88.4% (525 landmarks) | 0.0% | - | 0.6% | - | 80.6% | 0.09 m |
| Indoor, one scan (Spires, 252) | today's objects, IMU level | 32 | 96 | 83.8% | 3.3% | 25.3 | 15.3% | 5.5 | 23.7% | 0.31 m |
| | plane clusters | 19 | 20 | 66.3% | 3.0% | 22.0 | 6.7% | 9.9 | 20.3% | 0.30 m |
| | corners (0.8 m / 1.6 m) | 0 / 0 | 0 / 0 | 70.0% / 85.4% (10 / 151 landmarks) | 0.0% / 0.1% | - | 0.5% / 0.8% | - | 70.0% / 75.5% | 0.04 / 0.08 m |
| Indoor, submap of 1 s (252) | today's objects, IMU level | 34 | 90 | 81.2% | 1.7% | 48.5 | 9.8% | 8.3 | 37.9% | 0.22 m |
| | plane clusters | 42 | 122 | 78.5% | 3.3% | 23.6 | 7.6% | 10.3 | 31.7% | 0.24 m |
| | corners (0.8 m / 1.6 m) | 0 / 1 | 0 / 0 | 89.1% / 88.4% (101 / 526 landmarks) | 0.2% / 0.3% | - / 310 | 1.2% / 1.0% | - / 89 | 88.1% / 80.4% | 0.03 / 0.07 m |

## 1. Data

**Oxford Spires** (Oxford Robotics Institute; Hugging Face repository `ori-drs/oxford_spires_dataset`; licence
CC BY-NC-SA 4.0, non-commercial academic use; files in `data/datasets/oxford_spires/` of the main checkout).
Hand-held unit with a Hesai QT64 (64 beams, 104 deg vertical field of view, 10 Hz, 60 m, +-3 cm) and an
Alphasense IMU (400 Hz). Ground truth: the LiDAR clouds registered to a terrestrial laser scan of the site; all
sequences of a site share its frame.

- Choice of the pair. Ground truth exists for 13 of 24 sequences (`gt-tum.txt` of all 13 downloaded, 15 MB).
  Christ Church has "proper indoor" parts; its sequence 01 has no ground truth (removed by the authors on
  2026-05-09), 04 and 06 have no trajectory folder. Pair: **`2024-03-18-christ-church-02` as the map** (outdoor
  quads and indoor, 642 m, 561 s, height of the sensor -0.7 to 5.7 m) and **`2024-03-18-christ-church-03` as the
  queries** (indoor only: the hall level and the staircase below it, 266 m, 312 s, height 1.4 to 6.1 m). 72% of
  the path of 03 lies within 2 m of the path of 02, 100% within 5 m.
- Downloaded with [spires_download.py](../scripts/study/spires_download.py) (anonymous,
  `huggingface_hub.snapshot_download(..., token=False)`, file patterns as in the dataset's download script; no
  login was asked for): `raw/lidar-clouds.zip` (02: 4.69 GB, 03: 2.86 GB),
  `raw/imu.csv` (32 and 17 MB), `processed/trajectory/*`, `processed/vilens-slam/slam-poses.csv`,
  `calibration/*.yaml`, README, LICENSE and CHANGELOG. Total 7.62 GB. No camera images, no ROS bags.
- Facts measured: about 75,500 points per scan; per-point times from 0 to 0.1 s after the file stamp (the stamp
  is the start of the sweep); rings 0-63; ground truth at 20 Hz, pose of the base frame (`T_base_lidar`:
  0.124 m up, 180 deg about z; calibration/README.md).
- Reader: [spires.py](../src/ellipse_recog/spires.py). De-skew without ground truth: each point is turned to the
  middle of its sweep with the mean gyro rate of the sweep; the translation within the sweep (at most about 5 cm
  at walking speed) is not compensated.
- **Accuracy of the yardstick** (`gtcheck`, 40 queries against the nearest map keyframe scan, GICP started at the
  ground-truth relative pose, 0.1 m voxels): correction 0.8 cm and 0.13 deg median, 1.8 cm and 0.25 deg at the
  95th percentile. With the sweep start as the reference time the correction was 10 cm (the uncompensated
  translation of the sweep); the reference time is therefore the sweep middle (a test with the truth read 0.05 s
  later gave 1.1 cm).
- Map keyframes: one per metre of travel of 02 (607); queries: one per metre of travel of 03 (252). Of the
  queries, 162 are within 1 m of a map keyframe, 19 at 1-2 m, 70 at 2-5 m, 1 at 5-10 m. 37 queries are on the
  staircase (sensor below 5.3 m in the site frame), 215 on the hall level.

**Glen Shields** (Boreas, scans on disk): the 523 validation queries (map split `outbound`, sets A, B, B2, C, D,
E); repeatability on the 414 queries in the map (E is not in the map). Map: the 447 outbound keyframes within
120 m of an in-map validation query (of 2,237). Today's objects are read from the landmark cache
`objects-ec9a8b6d43` (the frozen values of the quad and triple methods, processor code; identical to the GPU
extractor, [boreas_log.md](boreas_log.md) R3). The median query is 0.8 m from a map keyframe (276 within 1 m, 109
at 1-2 m, 23 at 2-5 m, 6 at 5-10 m; in this region the outbound leg passes the roads in both directions).

## 2. The extractors

Code: [planes.py](../src/ellipse_recog/landmarks/planes.py) (shared plane stage),
[plane_clusters.py](../src/ellipse_recog/landmarks/plane_clusters.py),
[plane_corners.py](../src/ellipse_recog/landmarks/plane_corners.py); kinds `plane_clusters` and `plane_corners` of
`make_extractor`. Processor code (NumPy, SciPy). No step reads the z axis of the sensor frame; a test turns a
synthetic room by a random rotation and gets the turned landmarks
([test_plane_extractors.py](../tests/test_plane_extractors.py)).

**Plane stage.**

1. Range filter (3D range) and voxel centroids.
2. Normals from the 16 nearest voxel points within 1 m. A point is planar if its thickness (square root of the
   smallest eigenvalue) is at most 5 cm and its spread in the second direction at least 10 cm. A thin
   neighbourhood on one scan line (the sparse rings of the ground) takes a second neighbourhood (32 points within
   3 m) that spans several scan lines. Without it the ground around a car LiDAR was not planar.
3. Region growing: connected components of the neighbour graph, restricted to pairs of planar points whose
   normals agree within 15 deg and that lie near each other's tangent plane. A component is a smooth surface.
4. A surface is large if it extends at least 1.6 m in both in-plane directions (30 voxels at least). A large
   surface that is not planar (RMS above 5 cm) is cut into planar pieces by RANSAC with normals inside the
   surface (one point and its normal per hypothesis; consensus within 0.1 m with agreeing normals; connected
   parts). Without the cut two walls joined through a vault were one "plane". The large pieces are the planes of
   the corners.
5. Removal: every point of a large surface, and every point within 0.3 m of the tangent plane of a large-surface
   point less than 1 m away (the general form of "lower than 0.3 m above the ground").

**Extractor 1, clusters.** The remaining voxel points are clustered with the range-adaptive link of
`objects.cluster` (range in 3D). A cluster with at least 6 voxels and a largest extent (principal axes) of
0.25-4 m is one landmark at its centroid.

**Extractor 2, corners.** Two large planes are adjacent if they have points within 0.8 m of each other (cells of
0.8 m). For three pairwise adjacent planes with normals at least 30 deg apart and |det| >= 0.5: the intersection
point of the whole planes, then the three planes are fitted again from their points within 2 m of it and the
point is solved again (twice). The corner is kept if each plane has at least 3 voxel points within 0.8 m of it
(support: the corner is real, not an intersection in empty space). Corners closer than 0.4 m are merged.
By-product: lines of two adjacent planes (at least 30 deg apart) where both planes are within 0.8 m of the line
over at least 0.8 m (recorded and drawn, not evaluated).

### Parameters and their origin

| Parameter | Town (Boreas, 128 beams) | Hand-held (Hesai QT64) | Origin |
|---|---|---|---|
| voxel | 0.15 m | 0.15 m | today's object voxel |
| range | 2.5-100 m | 1-60 m | town: today's frozen values (vehicle body, range); hand-held: operator within arm's length, sensor specification |
| normal neighbourhood | 16 points within 1 m | same | about 0.3-0.5 m at the voxel size |
| second neighbourhood | 32 points within 3 m | same | ground ring spacing of the car LiDAR at 20-30 m |
| thickness | 0.05 m | same | range noise of both sensors (+-3 cm, specification) |
| spread | 0.10 m | same | more than one scan line (one voxel) |
| normal agreement; tangent-plane distance | 15 deg; 0.08 m + sin 5 deg per metre | same | generic region-growing values |
| large surface | 1.6 m x 1.6 m, 30 voxels | same | 2 x the match radius of 0.8 m: the centroid of a larger plane moves with its visible part by more than the match radius |
| RANSAC distance | 0.1 m | same | 2 x thickness |
| removal | 0.3 m within 1 m | same | today's `min_height` |
| cluster link | 0.3 + 0.012 r, at most 0.9 m | 0.3 + 0.06 r, at most 0.9 m | `objects.cluster`; slope = 2.2 x the vertical beam spacing (Boreas 0.31 deg, QT64 1.63 deg) |
| cluster size | 6 voxels, extent 0.25-4 m | same | today's frozen `min_points`, `min_extent_z`, `max_footprint` (here on the largest extent) |
| corner adjacency, support | 0.8 m, 3 voxels per plane | same | the match radius |
| corner angles | 30 deg pairwise, det 0.5 | same | corner error at most about 2 x the plane error |
| local fit, merge | 2 m, 0.4 m | same | local plane; half the match radius |
| second corner row | support and adjacency 1.6 m | same | 2 x the match radius (see below) |

No value was chosen on repeatability or on any result of section 3-5. While the code was written, a few scans were
looked at (3 Boreas map keyframes, 11 Spires queries, figures): this led to the second neighbourhood, the cut of
curved surfaces, the local fit before the support test, and the second corner row (counts of the stages: with a
support of 0.8 m one of the three planes had no point near the corner in most candidates, often an opening at the
corner). Today's objects use the frozen values unchanged (on Spires their hard-coded 2.5 m minimum range
applies too).

## 3. Measurements

Per query scan: its landmarks (scan frame) are moved into the map with the true pose; share within 0.8, 0.4 and
0.2 m of the nearest map landmark; error = distance of the matched ones (median). **Map** = landmarks of the map
keyframes moved with their true poses and merged as the map builder does (`landmarks.map.merge`, 0.6 m, seen in
at least 2 keyframes). **Chance** = the same share at 20 wrong poses per query: (3D) a uniform random rotation
about the sensor and a shift of 3-20 m in a random 3D direction; (yaw) a uniform turn about the vertical of the
map and a horizontal shift of 3-20 m. Ratio = within 0.8 m / chance at 0.8 m. Shares are pooled over all
landmarks of all queries (medians over queries are in the result files). Matched quads: quads of the map rule of
the quad methods (anchor and 3 of its 5 nearest, span 4-40 m, neighbourhood 25 m, before the query cap) whose four
landmarks all have a map landmark within 0.8 m (an upper bound of the quads that can give a true hit).

Script: [extractor_planes.py](../scripts/study/extractor_planes.py); extra statistics:
[extractor_planes_stats.py](../scripts/study/extractor_planes_stats.py); outputs in
`data/work/demos/extractors/<gs|spires|spires_sub>/` (`summary.md`, `stats.txt`, `queries_<extractor>.csv`,
`timing.txt`, `gtcheck.txt`).

## 4. Town: Glen Shields validation (414 queries in the map)

| Extractor | landmarks per scan: median (min-max) | extent, median | queries with >= 4 | quads, median | matched quads, median | map landmarks | within 0.8 / 0.4 / 0.2 m | chance 3D 0.8 / 0.4 | chance yaw 0.8 | error of matched, median (p90 of the per-query medians) |
|---|---|---|---|---|---|---|---|---|---|---|
| today's objects | 187 (45-377) | 1.59 m | 414 | 1,090 | 262 | 14,035 | 60.0 / 36.6 / 14.9% | 0.7 / 0.1% | 5.4% | 0.33 (0.42) m |
| plane clusters | 302 (89-519) | 1.51 m | 414 | 1,779 | 399 | 24,598 | 60.0 / 33.2 / 12.2% | 1.3 / 0.2% | 6.8% | 0.36 (0.45) m |
| corners, support 0.8 m | 0 (0-4) | - | 2 | 0 | 0 | 13 | 69.4 / 69.4 / 69.4% | 0.0% | 0.2% | 0.05 (0.09) m |
| corners, support 1.6 m | 0 (0-10) | - | 55 | 0 | 0 | 51 | 88.4 / 87.2 / 80.6% | 0.0% | 0.6% | 0.09 (0.17) m |

Corners: 47 of 414 queries have at least one (0.8 m), 183 with the 1.6 m support. Plane stage per query scan
(all 523 validation queries; median, p10-p90): 101,600 voxels, 41% planar, 48 (29-80) large planes, 43%
(21-67%) of the voxels removed, 2 (0-18) lines.

Per set (landmarks per scan, median; within 0.8 m / chance 3D / chance yaw, pooled):

| Set | queries | today's objects | plane clusters |
|---|---|---|---|
| A (same direction) | 69 | 186; 67.3 / 0.6 / 4.6% | 278; 67.8 / 1.1 / 6.4% |
| B (opposite, same session) | 21 | 265; 75.0 / 0.8 / 6.5% | 390; 70.9 / 1.3 / 7.6% |
| B2 (opposite) | 21 | 275; 70.8 / 0.8 / 6.3% | 406; 68.1 / 1.3 / 7.4% |
| C (conditions) | 217 | 170; 54.9 / 0.7 / 4.9% | 290; 56.3 / 1.2 / 6.4% |
| D (opposite, conditions) | 86 | 200; 57.9 / 0.9 / 6.6% | 332; 57.1 / 1.5 / 7.5% |

Fall-off with the distance to the nearest map keyframe (within 0.8 m, pooled): 0-1 m (276 queries): objects
59.4%, clusters 60.1%; 1-2 m (109): 62.7%, 61.3%; 2-5 m (23): 56.0%, 54.8%; 5-10 m (6): 52.0%, 55.1%. The
validation region has no query farther than 10 m from the map drive.

Today's objects in this run: 61.5% median per query within 0.8 m, as in the stored object study (61%,
[scale_submap.md](scale_submap.md) section 1). The clusters keep what stands on the road and on facades,
including tree crowns and parts of buildings above 6 m: about 60% more landmarks, the same share at the true pose,
a higher chance level (landmarks spread in height are hit more often by a random 3D pose).

## 5. Indoors: Oxford Spires, Christ Church 03 against 02

### 5.1 One scan (252 queries)

| Extractor | landmarks per scan: median (min-max) | extent | quads, median | matched quads, median | map landmarks | within 0.8 / 0.4 / 0.2 m | chance 3D 0.8 | chance yaw 0.8 | error of matched, median |
|---|---|---|---|---|---|---|---|---|---|
| today's objects, IMU level | 32 (11-73) | 1.37 m | 161 | 96 | 2,776 | 83.8 / 55.3 / 23.7% | 3.3% | 15.3% | 0.31 m |
| the same, levelled with the truth (diagnosis) | 33 (11-74) | 1.36 m | 164 | 99 | 2,799 | 84.4 / 57.1 / 23.9% | 3.3% | 15.4% | 0.31 m |
| plane clusters | 19 (5-54) | 1.92 m | 108 | 20 | 3,517 | 66.3 / 44.6 / 20.3% | 3.0% | 6.7% | 0.30 m |
| corners, support 0.8 m | 0 (0-1) | - | 0 | 0 | 11 | 70.0 / 70.0 / 70.0% | 0.0% | 0.5% | 0.04 m |
| corners, support 1.6 m | 0 (0-5) | - | 0 | 0 | 32 | 85.4 / 84.8 / 75.5% | 0.1% | 0.8% | 0.08 m |

Plane stage (median, p10-p90): 20,200 voxels, 45% planar, 16 (12-21) large planes, 52% (45-84%) removed, 2 (0-10)
lines; 10 of 252 queries have a corner (0.8 m), 85 with the 1.6 m support.

| Part | queries | today's objects | plane clusters |
|---|---|---|---|
| staircase | 37 | 16; 74.7 / 4.1 / 8.9% | 24; 72.0 / 5.0 / 8.9% |
| hall level | 215 | 34; 84.5 / 3.2 / 15.8% | 18; 65.2 / 2.6 / 6.2% |

Fall-off (within 0.8 m, pooled): 0-1 m (162): objects 87.1%, clusters 72.1%; 1-2 m (19): 83.3%, 64.7%; 2-5 m
(70): 77.9%, 50.3%.

A single hand-held scan gives stable planes on walls but not on cluttered floors: 45% of the voxels are planar
(town: 41%), and on the hall level the floor between the long tables is not a large plane; the tables and benches
join into clusters longer than 4 m and are dropped. Today's objects keep table and bench parts that stand on the
floor. Hence the second row on submaps.

### 5.2 Submap of 1 s (11 scans, 252 queries)

Each map keyframe and each query is replaced by the scans of the last second joined with scan-to-scan GICP
odometry (`small_gicp`, initial guess from the IMU rotation; no ground truth;
[spires_submap.py](../src/ellipse_recog/spires_submap.py)). Odometry error over the second against the truth
(`odocheck`, 20 windows, evaluation only): 0.9 cm and 0.15 deg median, 3.6 cm and 0.37 deg largest, over 1.05 m
of walking (median). The submap is in the frame of its last scan; about 830,000 points, 65,000 voxels.

| Extractor | landmarks per scan: median (min-max) | extent | quads, median | matched quads, median | map landmarks | within 0.8 / 0.4 / 0.2 m | chance 3D 0.8 | chance yaw 0.8 | error of matched, median |
|---|---|---|---|---|---|---|---|---|---|
| today's objects, IMU level | 34 (10-69) | 0.99 m | 164 | 90 | 2,498 | 81.2 / 65.0 / 37.9% | 1.7% | 9.8% | 0.22 m |
| the same, levelled with the truth (diagnosis) | 34 (10-68) | 0.99 m | 162 | 89 | 2,466 | 81.1 / 64.1 / 37.4% | 1.7% | 9.9% | 0.22 m |
| plane clusters | 42 (19-64) | 1.40 m | 278 | 122 | 4,551 | 78.5 / 58.2 / 31.7% | 3.3% | 7.6% | 0.24 m |
| corners, support 0.8 m | 0 (0-4) | - | 0 | 0 | 26 | 89.1 / 89.1 / 88.1% | 0.2% | 1.2% | 0.03 m |
| corners, support 1.6 m | 1 (0-9) | - | 0 | 0 | 83 | 88.4 / 86.1 / 80.4% | 0.3% | 1.0% | 0.07 m |

Plane stage (median): 71% planar, 44 (28-54) large planes, 82% (78-92%) removed, 10 (6-20) lines; 59 of 252
queries have a corner (0.8 m), 200 with the 1.6 m support; 5 and 60 have at least 4.

| Part | queries | today's objects | plane clusters |
|---|---|---|---|
| staircase | 37 | 19; 72.7 / 2.3 / 6.0% | 30; 78.7 / 4.9 / 10.3% |
| hall level | 215 | 37; 82.0 / 1.6 / 10.2% | 45; 78.4 / 3.1 / 7.3% |

Fall-off (within 0.8 m, pooled): 0-1 m: objects 86.0%, clusters 82.7%; 1-2 m: 81.1%, 76.3%; 2-5 m: 72.0%, 70.5%.

On the submaps the planes are stable (71% planar, 82% removed) and the clusters come close to today's objects at
the true pose (78.5% against 81.2%; on the staircase 78.7% against 72.7%), with more matched quads (122 against
90). Corners stay rare: more planes, but still few points of three planes near one point.

## 6. Time per scan

One process, one thread (`OMP_NUM_THREADS=1`, k-d trees with one worker), 40 queries each, in sequence; the
machine was shared with other agents (load average 25). Medians:

| | today's objects (processor) | plane stage | + clusters | + corners | clusters total | corners total |
|---|---|---|---|---|---|---|
| Town (211,000 points) | 0.45 s | 0.82 s | 0.26 s | 0.06 s | 1.08 s | 0.89 s |
| Hand-held scan (75,500 points) | 0.066 s | 0.20 s | 0.029 s | 0.010 s | 0.23 s | 0.22 s |
| Hand-held submap (830,000 points; extraction run, 4 processes) | 0.38 s | 1.02 s | 0.07 s | 0.04 s | 1.09 s | 1.06 s |

The submap itself (10 GICP registrations) takes 0.98 s median (0.58-1.41 s) with 4 threads (`odocheck`, 20 windows). Today's extractor on the GPU:
0.8 ms per town scan ([boreas_log.md](boreas_log.md), R3; not measured here). The plane stage is the cost: two
k-d tree queries and 3 x 3 eigen decompositions per voxel; a GPU port would follow the pattern of `objects_gpu`.

## 7. End-to-end run: not made

The condition of the task: an extractor reaches today's repeatability relative to chance on a dataset.

- Plane clusters: below today's objects on every setting against the 3D chance level (town 47.0 against 82.6;
  one scan 22.0 against 25.3; submap 23.6 against 48.5). Against the yaw chance they are above today's on
  Spires (9.9 against 5.5; 10.3 against 8.3), below in the town (8.9 against 11.0).
- Corners: the ratio is formally high (chance near 0), but no query has a quad of corners (median 0 quads; the
  1.6 m row has at least 10 matched quads in 3 of 414 town queries and 18 of 252 submaps). A quad run can only
  answer "not found": a query needs about 10-20 true hits ([scale_map.md](scale_map.md) 1.1).

What a run on the hand-held pair would need beyond a map builder for Spires: the vote bins, group choice, chance
table and local term of the quad pipeline assume a near-level sensor ([scale_quads.md](scale_quads.md), "Parts of
the quad pipeline that assume a near-level sensor"): bins of (x, y, yaw) would have to become 6-DoF (3D
translation and a rotation vector), the chance table and the local term would need 3D rotations and shifts. With
an IMU a hand-held unit gives gravity to about 2 deg (1.9 deg median, 4.1 deg p90 on this pair), so a gravity-
aligned frame with a tolerance for tilt is the smaller change. The map views are per keyframe (here one per metre
of walking).

## 8. Figures

Files in `data/work/demos/extractors/figures/` (main checkout), made by
[extractor_planes_fig.py](../scripts/study/extractor_planes_fig.py). Left: top view; right: a slab |y| < 2.5-6 m
seen from the side. Colours: large planes; light grey: removed; dark grey: kept but not in a kept cluster;
black: points of kept clusters; red x: cluster landmarks; green circles: today's objects; stars and diamonds:
corners with support 0.8 m and 1.6 m; blue lines: lines of two planes. The scan is drawn turned by the true
rotation (display only).

- [gs_town_A.png](../data/work/demos/extractors/figures/gs_town_A.png): a set-A query in Glen Shields (97 large
  planes, 221 clusters, 127 objects, 2 + 8 corners at building corners and the road).
- [spires_staircase.png](../data/work/demos/extractors/figures/spires_staircase.png): one scan on the staircase
  of Christ Church (walls and floor found, 9 lines; no corner with the 0.8 m support, one with 1.6 m: at the
  nearest room corner one wall has a doorway down to the floor).
- [spires_hall.png](../data/work/demos/extractors/figures/spires_hall.png): one scan on the hall level (floor
  between the tables not found; tables and benches dropped as clusters longer than 4 m; 1 line, no corner).
- [spires_sub_staircase.png](../data/work/demos/extractors/figures/spires_sub_staircase.png) and
  [spires_sub_hall.png](../data/work/demos/extractors/figures/spires_sub_hall.png): the same places on 1 s
  submaps (more planes, corners at the room corners with the 1.6 m support).

## 9. Not done, caveats

- One site pair (Christ Church 02 and 03, same day, 252 queries); most queries are within 1 m of the map path, so
  the indoor shares are high for every extractor. No multi-floor revisit from other directions beyond this pair.
  Not tested: other Spires sites, other sensors, a second town.
- The 1.6 m corner row was added after the counts of the corner stages on a few scans; it is a sensitivity row,
  not a chosen value.
- Chance levels are random wrong poses, not the engine's false candidates; the matched quads are an upper bound
  (the map must also hold the quad, and the cap and the decision are not modelled).
- The Spires map uses one keyframe per metre (my choice for walking; Boreas: 2 m). The Glen Shields map is the
  outbound keyframes within 120 m of the in-map validation queries (not the whole map; border effects only beyond
  that).
- Spires de-skew: rotation from the gyro only; the translation within a sweep (up to about 5 cm) stays. Today's
  extractor on Spires uses its hard-coded 2.5 m minimum horizontal range, which removes much of a small room.
- Times are from processor prototypes under load (load average 25); the GPU time of today's extractor is from
  the log, not measured here. Extraction runs used 4 processes; their stage times (`stats.txt`) are under that
  load and are not the reported times except for the submap row.
- No end-to-end run (section 7); no combination of extractors; no change of the engine or of any default.

## Commands

    export BOREAS_ROOT=<main checkout>/data/boreas WORK_ROOT=<main checkout>/data/work \
           SPIRES_ROOT=<main checkout>/data/datasets/oxford_spires
    # landmarks (cached per scan), 4 processes of one thread
    scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/study/extractor_planes.py \
        extract --dataset gs --workers 4            # also: spires, spires_sub
    env -u PYTHONPATH uv run python scripts/study/extractor_planes.py evaluate --dataset gs
    env -u PYTHONPATH uv run python scripts/study/extractor_planes_stats.py --dataset gs
    env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/study/extractor_planes.py timing --dataset gs --n 40
    env -u PYTHONPATH uv run python scripts/study/extractor_planes.py gtcheck --dataset spires --n 40
    env -u PYTHONPATH uv run python scripts/study/extractor_planes.py odocheck --dataset spires_sub --n 20
    env -u PYTHONPATH uv run python scripts/study/extractor_planes_fig.py --dataset spires_sub \
        --uid 71fc005628c10d96 --half 12 --slab 2.5 --out spires_sub_staircase.png

Tests: [test_plane_extractors.py](../tests/test_plane_extractors.py) (synthetic room: 6 planes, 8 corners within
5 cm, the pole as a cluster; rotation invariance), [test_spires_reader.py](../tests/test_spires_reader.py).
