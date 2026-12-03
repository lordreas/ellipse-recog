# Landmarks found again between a hand-held LiDAR and the survey scanner map (Oxford Spires)

Agent "spires-tls", 2026-12-01. User decision of 2026-12-01: a measurement bench for the share of landmarks that a
detector finds again between a hand-held LiDAR (light detection and ranging) scan and the map of a terrestrial laser scanner (TLS, the survey
scanner of each site), and five detectors measured on it. The purpose is a landmark that does not depend on the
LiDAR type. No end-to-end localisation. Every number is measured in this session and recounted from the stored
files (`data/work/demos/spires_tls/`, main checkout) by
[tls_bench_tables.py](../scripts/spires/tls_bench_tables.py) before the commit.

**ORACLE measurement.** The bench moves the landmarks of a query into the site frame with the true pose. No detector
reads a pose. The true poses are read only by the bench (evaluation, chance poses, indoor label) and by the map
builder of the mobile map.

## Summary

**Fair test (section 22), in short.** Bodleian Library (bodleian-library-02, 333 queries), frozen rows 1-10 run
once: no row gives a wrong place or a control answer in either direction (999 Bodleian queries on the development
maps, 1,294 development queries on the Bodleian map). Best found: top-view corners alone 243 (round 12), objects +
top-view corners 251 (round 11), growing horizon 319 of 333 (round 11, 96%); present vote rule 11 / 126 / 145.

**Round 12 (section 21), in short.** The look-alike place as the null of the likelihood-ratio rule, with its
statistics (p_L, sigma_L per landmark type) from the map alone (virtual scans of the viewpoints against their own
and the other maps; 16 bytes per site). It removes the cross-site false answers (objects + top-view corners: 0
control answers) but not the Christ Church turns (4-9 wrong places; the turned corners match with p_L 0.40). Frozen
rows 8-10 (rule a, eps 1e-4): top-view corners alone 907 / 0 / 1 (passes leave-one-out), objects + top-view 939 /
1 / 4, growing horizon 857 / 4 / 0 (passes; fewer found than round 11). Per-viewpoint p_L and partner poses do not
help.

**Round 11 (section 20), in short.** A likelihood-ratio rule from the landmark map and the hypothesis list
(inlier offsets N(0, sigma^2), clutter at the local map density, posterior against the other places of the top 5
and the H tests of the present bound; one value eps). Tuning only. With the corners in their 2-D form it passes
the leave-one-out check for the top-view corners alone (847 / 0 / 0 at eps 1e-4) and, in 3-D with structure cells,
for the growing horizon (1,110 / 8 / 0); objects + top-view corners keep 1 own-site turn in the Christ Church
quadrangle (960 / 0 / 1). The 3-D model with independent landmarks is over-confident for single views (false
places are structure, not clutter: their counts are 1.8-12 times the chance). Frozen rows for the fair test: 20.5.

**Round 10 (section 19), in short.** Rules from the landmark map and the hypothesis list only (no TLS points),
tuning only. The vote count at the engine radius (test 1) never passes the leave-one-out check. The landmark count
at a tight radius at the top 5 engine poses, re-ranked, with a margin to the best other place (test 2) passes it
for every variant (0 wrong places, 0 control answers in every fold): objects 466 / 5 / 0 (vote rule 440),
top-view corners alone 891 / 0 / 0, objects + top-view corners 953 / 1 / 0 (vote rule 164), growing horizon
1,086 / 4 / 0 (vote rule 135); as good as the scan-point check of round 9 (967 and 1,052). Not validated.

**Round 9 (section 18), in short.** Check of the top hypotheses with the query points against the TLS cloud
(offline; no engine change). The share of query points within 0.3 m of the TLS cloud separates true and false
hypotheses well (median 0.88-0.96 against 0.09-0.18). Validation (once, six frozen rows, closed since), single view,
objects + top-view corners: **771 / 1 / 0 with 0 control answers** (BEVPlace++ fine-tuned 601 / 36 / 5), but 4
rows gave 1-2 wrong places or 4 control answers. On tuning, the look-alike places are poses turned in the symmetric
quadrangle of Christ Church and, for control queries, a similar quadrangle of Keble College. Symmetry partners
from the map alone find the Christ Church quadrangle; a margin to the best other place removes the own-site turns,
but the single view still fails the leave-one-out check by control answers. **The growing horizon with s1 at
0.15 m and a margin of 0.20 passes the leave-one-out check with 0 wrong places and 0 control answers in every fold
(1,052 of 1,294 found on tuning, 81%)**; it is not validated. Top-view corners alone reach 94-98% of objects +
top-view. Check on the graphics processor: about 0.2 ms per query.

**Round 8 (section 17), in short.** The refused correct first hypotheses of the round-7 row (276 scale space, 214
objects on tuning) fail the ratio, not the bound (272 and 210 by the ratio only). The group that refuses them is the
same place 5-10 m away in 11% and 27% of them, and another place 15 m or more away in 86% and 70%. Of four candidate
rules (merge distance, view support, verified fraction, ratio), only the verified fraction (f = 0.30) passes the
leave-one-sequence-out check on tuning, with a thin margin (first false answer at 0.274 and 0.263). On validation it
finds 637 and 698 (reference 537 and 567) but gives **2 wrong places with the objects**: no candidate is safe.

**Round 7 (section 16), in short.** Growing horizon of the rolling-window vote (TLS virtual scans, triples, 1 s
submaps; views every d = 10 m of odometry path behind the query, up to L_max = 60 m; one rule for every query, a
query at the start of a walk is the single view): scale space 780 of 1,294 found on tuning and 537 of 928 on
validation (round 6, fixed L = 40 m: 700 and 498; single view 430 and 317), objects 764 and 567 (652 and 497; 440 and
298), 0 wrong places and 0 control answers on both sets. Fixed horizons of 60 and 80 m find at most 7 more than
40 m (scale space; objects fewer) and give more near answers (odometry drift 0.74 and 1.14 m median over 60 and 80 m). Single scans at the frozen values:
scale space 606 / 402, objects 548 / 410 (2 wrong places on validation).

**Round 6 (section 15), in short.** Rolling-window vote (TLS virtual scans, triples, 1 s submaps, L = 40 m, N = 4 views moved by the walk odometry, one vote, unchanged decision): scale space 700 of 1,294 found on tuning and 498 of 928 on validation (single view 430 and 317), objects 652 and 497 (440 and 298), 0 wrong places and 0 control answers on both sets; 116 / 57 queries without a full horizon are not answered. Two-view agreement (gap 20 m): scale space 754 and 555, but 4 and 2 wrong places. Odometry drift over 40 m: 0.43 m and 2.1 deg (median).

**Round 5 (section 14), in short.** The near-vertical edges do not localise well against the TLS map with the unchanged engine: best edge row 118 of 1,294 (tuning) and 87 of 928 (validation) found, with 5 and 7 wrong places (both kinds, submaps, quads); with triples 0-16. Combined with the selective scale space (quads, submaps): 325 and 240 found (+15, +31 on the scale space alone) but 3 and 2 wrong places and 11 control answers. The round-3 rows stay the best (scale space 430 / 317, objects 440 / 298, triples, 0 wrong). Edge tuples are flat (positions at the ground height) and repeat along facades.

**Round 4 (section 13), in short.** (1) The round-3 miss counts 768 / 37 / 670 were tuning plus validation;
tuning alone: 864 missed = 433 refused with the true place on top + 17 lower + 414 not in the list. The ratio rule
refuses them (true first hypotheses: ratio median 2.94; false and control: 1.47 or less at p90). The existing line
rule with accept_count 16 finds 549 instead of 430 on tuning at 0 wrong, but gives 6 wrong places on validation (453
found): no existing setting is safe on both sets. (2) Whole-cloud landmarks with views by visibility (0.2-0.5 s per
site) equal form A for objects and the scale space and help only the ellipsoids (34 to 109); form B stays ahead.
(3) **Near-vertical edges of the range image are the best found-again landmark so far: curvature edges on single
scans 69.9% within 1 m of the TLS virtual-scan map at 7.0% chance (ratio 10.0, 23 per scan), outdoors 93.3% / 10.6
(validation 73.5% / 7.7 and 92.0% / 10.4)**; weak indoors on the tuning set (14.2%). No end-to-end run for the edges
(user's correction).

**Round 3 (section 12), in short: end-to-end against the TLS map, engine unchanged.** Best row: selective scale
space, 1 s submaps, triples, TLS map from virtual scans: **430 of 1,294 tuning queries found (33%), 317 of 928 on
validation (34%), 0 wrong places, 0 answers against another site.** On the same queries this is more than the mobile
map with the same front-end and method (323 against 270; 317 against 268) and less than the best mobile row (481,
505). The whole TLS cloud without virtual scans (form A) finds 163 and 102 with the scale space (38% and 32% of
form B), 44 / 38 with the objects and 34 / 9 with the ellipsoids. Indoors the TLS maps find little (at most 23 of
321 tuning queries; 54 of 309 on validation). Engine 1.0-1.9 ms per query.

**Round 2 (section 11), in short.** TLS map from virtual scans on a 5 m grid; selective scale space (determinant of
the Hessian, 59 key points per submap). **Outdoors, the selective scale space reaches about 50% found at a ratio of
about 10 at 1 m against the TLS map: 50.4% / 10.0 (submaps) and 50.1% / 12.2 (single scans) on the tuning set,
50.8% / 9.4 and 50.6% / 11.5 on the validation set.** Ellipsoids on single scans come close outdoors (59.5% / 9.3
and 60.3% / 8.7). Indoors no detector reaches it (selective scale space 14-40% found). The end-to-end localisation
was not started (the lead decides).

Numbers: development queries that are not validation (1,294 queries; 1,102 with a mobile map), 1 s submaps, 1 m,
pooled. Found = share of the query landmarks with a map landmark within 1 m at the true pose; chance = the same at
false poses; ratio = found / chance. The validation sequences (928 queries, run once at the end) give the same
order of the detectors; their TLS ratios are 9-14% lower (corners 22%) (section 7).

- **Relative to chance, the TLS map is as good as a mobile map for every detector.** On the same queries (within
  2 m of the mobile map path) the TLS ratio divided by the mobile ratio is 0.99 (objects), 1.01 (corners), 1.27
  (top-view corners), 1.60 (scale space, distance), 1.59 (scale space, occupancy), 1.16 (ellipsoids). **But fewer
  landmarks are found again:** for example objects 22.5% against 89.9%, ellipsoids 26.8% against 86.9%. The TLS
  map holds fewer landmarks near the queries, so its chance level drops by the same factor.
- **Today's objects need a scan-like TLS input.** On TLS tiles they are found 20.6% (ratio 8.3), indoors only 4.7%
  (the ground is the lowest point of the column, which is a lower floor under the Christ Church hall). On virtual
  scans of the TLS cloud they are found 51.2% (ratio 8.4); the mobile map gives 54.4% (ratio 12.3).
- **Best ratio against the TLS map: ellipsoids (lines and compact) 9.5** (26.6% found, 2.8% chance, 96 per
  query), then objects 8.3 (20.6%, 2.5%, 46). Three-plane corners have a ratio of 70 and an error of 0.09 m but
  a median of 0 per query (as on mobile maps, [extractor_planes.md](extractor_planes.md)).
- **The dense detectors are found most often but are not selective.** Top-view corners 48.9% found at 10.7%
  chance (ratio 4.6, 128 per query); scale space 40.0% at 8.1% (ratio 5.0, distance field) and 55.2% at 10.0%
  (ratio 5.5, occupancy), at the cap of 600 per query. The distance field (the user's main idea) transfers best
  between the sensors (TLS ratio / mobile ratio 1.6) but its absolute ratio stays at 5; no threshold made it
  selective (section 4).
- **Ellipsoids (items f and g).** The centre errors line up partly with the long axis: 43-61% of the error energy
  lies along axis 1 (33% if isotropic). The fit "error^2 along an axis = alpha^2 s^2 + noise^2" gives alpha =
  0.31-0.33 and noise 0.31-0.33 m against the TLS map, alpha = 0.36-0.38 and noise 0.22-0.29 m against a mobile
  keyframe. The class does not survive the sensor change: mutual information of the class 0.03 bits (TLS) against
  0.09-0.24 bits (mobile); 70-75% of the line and compact query landmarks have another class on the TLS side
  (40-62% mobile). Rough usable bits per landmark: lines 1.3-2.6 bits against the TLS map (mostly the axis
  direction, 5.5 deg median error), 5.4-7.4 bits between two mobile scans; compact ellipsoids and plane patches
  below 1 bit (TLS).
- **Time per scan** (one processor thread; graphics processor for d): objects 23 / 160 ms (scan / submap),
  corners 93 / 467 ms, top-view corners 9 / 82 ms, ellipsoids 19 / 116 ms, scale space 55 / 82 ms (distance) and
  41 / 71 ms (occupancy).

Main table, submaps at 1 m (found % / chance % / ratio). **All columns use one query set** (corrected in round 2,
section 11.3): the 568 tuning queries within 2 m of the path of their mobile map (215 indoor, 353 outdoor).

| Detector | TLS map, tiles (round 1) | TLS map, virtual scans 5 m (round 2) | mobile map |
|---|---|---|---|
| a. objects (baseline) | 22.5 / 1.6 / 14.0 | 57.8 / 4.6 / 12.5 | 89.9 / 6.4 / 14.1 |
| b. three-plane corners | 71.9 / 1.1 / 63.6 | 32.4 / 0.6 / 54.4 | 87.1 / 1.4 / 63.2 |
| c. top-view corners | 44.1 / 7.6 / 5.8 | 65.5 / 11.6 / 5.6 | 96.6 / 21.1 / 4.6 |
| d. scale space, distance (round 1) | 40.4 / 6.4 / 6.3 | 89.7 / 22.1 / 4.1 | 98.8 / 25.1 / 3.9 |
| d. scale space, occupancy (round 1) | 53.6 / 8.1 / 6.6 | 91.3 / 22.3 / 4.1 | 99.3 / 24.1 / 4.1 |
| d. selective scale space (round 2) | 33.2 / 3.2 / 10.5 | 37.2 / 3.0 / 12.3 | 92.8 / 10.1 / 9.2 |
| e. ellipsoids, lines and compact | 26.8 / 2.2 / 12.1 | 67.2 / 8.0 / 8.4 | 86.9 / 8.3 / 10.4 |
| e. ellipsoids, plane patches (separate row) | 39.9 / 5.1 / 7.9 | 84.8 / 13.3 / 6.4 | 98.6 / 16.0 / 6.2 |

Indoor and outdoor on the same queries: section 11.3. Sections 5.1 and 5.2 give all 1,294 queries for the TLS maps;
their mobile columns use the 1,102 queries that have a mobile map (not Observatory Quarter 01), near the map path or
not.

## 1. Data

**Source.** Oxford Spires (Oxford Dynamic Robot Systems group; Hugging Face repository
`ori-drs/oxford_spires_dataset`; licence CC BY-NC-SA 4.0). Hand-held unit with a Hesai QT64 LiDAR (64 beams,
104 deg vertical field of view, 10 Hz) and an inertial measurement unit (IMU). The TLS map of each site is a Leica
RTC360 survey (registration reports: 44 set-ups at Christ Church, bundle error 5 mm). The ground-truth trajectories
(`processed/trajectory/gt-tum.txt`) are in the frame of the TLS map of their site.

**Download** ([download_tls.py](../scripts/spires/download_tls.py); anonymous, no token, generic client, 2 parallel
files, resumable; 28.5 GB in about 10 min, to the external drive; nothing was refused, no login was asked for):

| File | Size |
|---|---|
| TLS cloud, Christ Church (`ground_truth_map/christ-church/merged-cloud-1cm.pcd`, 114.0 million points) | 2.74 GB |
| TLS cloud, Keble College (`merged-cloud-1cm.pcd`, 64.6 million points) | 1.55 GB |
| TLS cloud, Observatory Quarter (`merged-clouds-1cm-no-colour.pcd`, 122.1 million points) | 1.95 GB |
| Registration reports of the three sites (`FinalizeReport.pdf`) | 1.4 MB |
| Raw LiDAR clouds (`raw/lidar-clouds.zip`): Christ Church 05, Keble College 02, 03, 04, 05, Observatory Quarter 01, 02 | 4.97, 2.17, 2.03, 4.62, 4.15, 2.14, 2.03 GB (22.1 GB) |
| IMU (`raw/imu.csv`) of the same 7 sequences | 0.17 GB |

Christ Church 02 and 03 were on disk (2026-11-19). The LOCKED sites (Blenheim Palace, Bodleian Library, New College)
were not downloaded, not opened and not run. The registration reports hold no set-up positions; the individual
set-up clouds (`individual_cloud_e57.zip`, 6-19 GB per site) were not downloaded.

**Sites and sequences.** Environment from the dataset's project page; "indoor queries" from the bench label
(section 2). Development sequences without ground truth: Christ Church 01 (removed by the authors), 04 and 06 (no
trajectory), Keble College 01 (no ground truth). They are not used. Every development site has a TLS cloud.

| Site | Sequence | Environment (project page) | Length | Role | Queries (indoor / outdoor) | Map keyframes |
|---|---|---|---|---|---|---|
| Christ Church | 2024-03-18-christ-church-02 | outdoor + indoor (proper) | 642 m | tuning | 312 (132 / 180) | 607 |
| | 2024-03-18-christ-church-03 | indoor (proper) | 266 m | tuning | 129 (129 / 0) | 252 |
| | 2024-03-20-christ-church-05 | outdoor + indoor (proper) | 816 m | **validation** | 397 (253 / 144) | - |
| Keble College | 2024-03-12-keble-college-02 | outdoor + indoor (limited) | 294 m | tuning | 143 (30 / 113) | 280 |
| | 2024-03-12-keble-college-03 | outdoor + indoor (limited) | 283 m | tuning | 138 (30 / 108) | 269 |
| | 2024-03-12-keble-college-04 | outdoor | 783 m | tuning | 380 (0 / 380) | 739 |
| | 2024-03-12-keble-college-05 | outdoor + indoor (limited) | 706 m | **validation** | 342 (56 / 286) | - |
| Observatory Quarter | 2024-03-13-observatory-quarter-01 | outdoor | 397 m | tuning | 192 (0 / 192) | 375 |
| | 2024-03-13-observatory-quarter-02 | outdoor | 393 m | **validation** | 189 (0 / 189) | - |

Validation choice: per site the sequence that is not needed as a mobile map and, at Christ Church, the one of
another day (2024-03-20). No parameter is tuned on a validation sequence; they were run once, at the end.

**Checks of the frame** (bench side). At the true pose the sensor is 1.93 / 1.82 / 1.82 m (median) above the
nearest TLS point below it (Christ Church / Keble College / Observatory Quarter); the TLS frame is the frame of the
trajectories at all three sites, with z up. (The Observatory Quarter file has a rotated `VIEWPOINT` entry in its
header; the points are not turned by it.)

## 2. The bench

Code: [tls_bench.py](../scripts/spires/tls_bench.py), [spires_tls.py](../src/ellipse_recog/spires_tls.py).

- **Queries:** one per 2 m of travel of every sequence (true positions; the first and last second are skipped).
  Two clouds per query: **one scan** (de-skewed with the gyro, `SpiresSequence.points`) and **a 1 s submap** (the
  scans of the last second joined with scan-to-scan odometry by generalised iterative closest point (GICP), `spires_submap.chain`, as
  [extractor_planes.md](extractor_planes.md)). Detectors that need a vertical get the cloud levelled with the IMU
  gravity; their landmarks are turned back into the scan frame.
- **TLS map, tiles (main TLS variant):** the TLS cloud is read in chunks through a memory map and thinned to 0.05 m
  voxel centroids (Christ Church 17.2 million voxels in 39 s), then to 0.1 m (5.0 / 3.3 / 3.4 million points).
  The detectors voxelise further (0.15 m), so per occupied voxel they see what a dense mobile cloud gives. The
  0.1 m cloud is cut into tiles of 20 m with a margin of 6 m. A detector sees one tile; the landmarks inside the
  20 m core are kept (each place of the site belongs to one core). There is no sensor in a tile: no range filter,
  and the range slope of the object link is 0 (new option `Objects(link_slope=0)`).
- **TLS map, virtual scans (variant):** a detector that needs a viewpoint (a ground below the sensor, a range link)
  can see the TLS as a scan. Viewpoints: a 6 m grid; in a column of 0.5 m radius every flat surface with 2.2 m of
  free space above it is a floor, the viewpoint is 1.2 m above it (259 / 154 / 104 viewpoints; the median query is
  2.7-4.7 m from the nearest one). Virtual scan: the nearest TLS point in every beam cell of the QT64 pattern (64
  rows over 104 deg, 0.3 deg in azimuth, 40 m). The detector runs with the mobile parameters; the landmarks of all
  virtual scans are merged as the mobile map (below).
- **Mobile map (reference):** the map keyframes (one per metre) of another development sequence of the site, each
  processed as a query (same cloud kind), moved with their true poses and merged with the map builder of the
  repository (`landmarks.map.merge`: 0.6 m, seen in at least 2 keyframes). Pairs: Christ Church 02 and 03 against
  each other, Keble College 02 and 03 against each other, Keble 04 against 02; validation: Christ Church 05
  against 02, Keble 05 against 04, Observatory Quarter 02 against 01. Observatory Quarter 01 has no mobile map in
  the tuning set.
- **Found:** share of the query landmarks with a map landmark within 0.5 / 1 / 2 m at the true pose (pooled over
  all landmarks of the queries). **Chance:** the same share at 20 wrong poses per query, turned about the vertical
  (uniform) and shifted horizontally by 3-20 m (a gravity-aware false pose; a 3D variant with a random rotation and
  a 3D shift is in the stored tables). **Ratio = found / chance at 1 m (the main number).** Error: median distance
  of the landmarks matched within 1 m.
- **Indoor label:** a query is indoor if the TLS has at least 20 points (0.1 m cloud) in the vertical cylinder of
  0.75 m radius from 1 to 30 m above the true sensor position, in sequences that the project page lists with indoor
  parts; sequences listed as outdoor only, or indoor only, take that label. At Keble College the label also catches
  arches and passages.

## 3. The detectors

Each detector is a front-end: it returns landmarks (`Landmarks`, and `landmark_set` gives the `LandmarkSet` of
`core/types.py`), with no matching logic. New modules are not used by any method; every option is off by default.
The same values are used on both sides; on the TLS side only the sensor terms are off (no range filter, link slope
0).

| Detector | Code | Input | Landmark |
|---|---|---|---|
| a. objects (baseline) | [objects.py](../src/ellipse_recog/landmarks/objects.py), frozen values of the quad and triple methods (footprint 4 m, extent 0.25 m, 6 voxels) | levelled | centroid of a compact cluster of non-ground points (ground: lowest point of 3 x 3 cells of 2 m) |
| b. three-plane corners | [plane_corners.py](../src/ellipse_recog/landmarks/plane_corners.py), support and adjacency 1.6 m (`corners16`), hand-held range 1-60 m | scan frame (no vertical) | intersection of three large planes |
| c. top-view corners | [topview_corners.py](../src/ellipse_recog/landmarks/topview_corners.py) (new) | levelled | Harris corner of an occupancy image of a height band |
| d. 3D Gaussian scale space | [scale_space.py](../src/ellipse_recog/landmarks/scale_space.py) (new; graphics processor) | levelled | maximum of the normalised Laplacian over space and scale of a distance volume (`ss_tsdf`) or of the occupancy (`ss_occ`) |
| e. ellipsoids | [ellipsoids.py](../src/ellipse_recog/landmarks/ellipsoids.py) (new) | scan frame (no vertical) | centre of a line or compact ellipsoid (`ell`); plane patches in a separate row (`ellplane`) |

**c. Top-view corners.** Height above the local ground (the rule of today's objects). One occupancy image per band
(0.5-2.0 m and 2.0-5.0 m above the ground) at 0.15 m per pixel; a pixel is 1 if a point falls into it (the point
count is not used). Gaussian blur of 0.15 m. Harris response (OpenCV, window 5 pixels, aperture 3, k 0.04, as in
the drone demo), divided by the response of an ideal corner (two walls of 0.3 m at a right angle). Local maxima
above 0.3 (tuned; start value 0.1), radius suppression 1 m per band. Landmark: (x, y) of the pixel; z = ground under it + middle of the band.
Range 1-40 m (hand-held).

**d. 3D Gaussian scale space.** Occupancy volume at 0.15 m voxels (60 x 60 x 20 m around the sensor; the tile box
on the TLS side). Field: the distance to the nearest occupied voxel, truncated at 0.5 m (tuned; start value 1 m; exact
Euclidean distance by a separable transform over +-the truncation; not the point density, which differs strongly between the sensors), or the
occupancy (0 / 1) for comparison. Gaussian scale space with 5 levels, sigma = 0.3, 0.42, 0.6, 0.85, 1.2 m. Response
= Laplacian x sigma (distance; it has units of length) or - Laplacian x sigma^2 (occupancy): positive at surfaces.
Key points: maxima over 3 x 3 x 3 voxels and the neighbouring levels (the first and the last level compare with
their one neighbour: a thin pole has its strongest response at the finest level). Only surface points: the
truncation itself makes maxima of the distance in free space (a shell at the truncation distance around every surface), so these are
not used. At each key point the Hessian and its eigenvalues e1, e2, e3 (by magnitude): plane-like points
(|e2| < 0.25 |e1|) are rejected; type blob (all three significant, one sign), line (|e3| < 0.25 |e1|; axis = the
eigenvector of e3), junction (all three significant, mixed signs). Position refined by a quadratic fit per axis;
characteristic size sigma x sqrt(3). Radius suppression 0.5 m, at most 600 points. On a synthetic pole of 3 m on a
floor (test): with the distance field the key points are the top and the foot of the pole (blobs); with the
occupancy they are line points along the pole (vertical axis) and a blob at the foot. Junctions did not occur on
the real data (no mixed-sign Hessian at a surface maximum).

**e. Ellipsoids** (segment ellipsoids of G3Reg, Qiao et al. 2023). Voxel centroids of 0.15 m (the covariances are
then not weighted by the point density). Cells of 1 m: a cell with at least 8 centroids is planar if its thickness
(square root of the smallest eigenvalue) is at most 0.05 m and its second spread at least 0.15 m. Plane segments:
connected neighbouring planar cells with normals within 15 deg and centres within 0.1 m of each other's plane;
bounded size: a segment is cut by cells of 4 m. Objects: the other centroids, without those within 0.1 m of the
plane of a neighbouring planar cell, clustered with the present link (`planes.cluster3d`; 0.3 m + 0.06 m per metre
of range on the hand-held side, 0 slope on the TLS side), 6 centroids at least, largest extent (4 standard
deviations) 0.25-6 m. Every patch and object gives an ellipsoid (mean, covariance of its centroids). Class from
the axis standard deviations s1 >= s2 >= s3: line if s2 < 0.35 s1, plane patch if s3 < 0.35 s2, compact otherwise.

## 4. Tuning (development sequences that are not validation)

Rule: the highest ratio at 1 m against the TLS map (tiles) on the 1 s submaps, the single scan as the tie-break,
with a median of at least 20 landmarks per scan. Queries: the 1,294 tuning queries. One value changed at a time.
Objects and corners keep their frozen values (they are the references).

| Detector | Variant | landmarks per query, median (scan / submap) | ratio at 1 m (scan / submap) |
|---|---|---|---|
| c. top-view corners | start: min. response 0.1, 0.15 m pixels, 2 bands | 68 / 192 | 3.8 / 4.2 |
| | **min. response 0.3 (chosen)** | 32 / 128 | **4.3 / 4.6** |
| | min. response 0.05 | 95 / 220 | 3.6 / 4.0 |
| | pixel 0.10 m / 0.20 m | 38 / 164; 143 / 220 | 3.9 / 4.2; 3.8 / 4.0 |
| | 3 bands (0.5-1.5, 1.5-3, 3-6 m) | 80 / 247 | 3.9 / 4.4 |
| d. scale space, distance | start: min. response 0.3, voxel 0.15 m, truncation 1 m | 600 / 600 | 3.8 / 4.4 |
| | min. response 0.6 / 1.0 / 1.4 | 600 / 600; 385 / 210; 16 / 13 | 3.8 / 4.4; 3.3 / 4.6; 4.4 / 4.0 |
| | voxel 0.10 m / 0.20 m | 600 / 600; 600 / 600 | 3.7 / 4.3; 3.9 / 4.4 |
| | **truncation 0.5 m (chosen)** | 600 / 600 | **3.9 / 5.0** |
| | truncation 2.0 m | 600 / 600 | 3.8 / 4.3 |
| d. scale space, occupancy | **start: min. response 0.1 (kept)** | 114 / 600 | **4.6 / 5.5** |
| | min. response 0.2 / 0.3 | 38 / 331; 9 / 111 | 4.4 / 5.5; 4.4 / 5.5 |
| e. ellipsoids (line, compact) | **start: cells of 1 m (kept)** | 50 / 96 | **7.5 / 9.5** |
| | cells of 0.5 m / 2 m | 56 / 172; 146 / 246 | 4.8 / 4.3; 4.5 / 5.3 |

The chosen values raise the submap ratio by 10% (top view) and 14% (distance field); other cell sizes of the
ellipsoids lower it by 44-55%. The detectors differ more than their tuned variants. The
distance-field detector stays at the cap of 600 points in most queries: its responses are dense (every edge of the
voxel surface), and a higher threshold removes good and bad points alike.

## 5. Results on the development sequences (tuning set, 1,294 queries)

Tables from `tables_tune.md`; per-query tables `eval/tune_<detector>_<cloud>_<map>.csv`. Detector names in the
files: `objects`, `corners16`, `topview@r03`, `ss_tsdf@t05`, `ss_occ`, `ell`, `ellplane`.

### 5.1 All queries (found % / chance % / ratio at 1 m)

| Detector | cloud | landmarks per query, median | TLS map (tiles) | TLS map (virtual scans) | mobile map |
|---|---|---|---|---|---|
| a. objects | scan | 28 | 11.9 / 2.7 / 4.5 | 49.6 / 7.7 / 6.4 | 50.5 / 7.0 / 7.2 |
| | submap | 46 | 20.6 / 2.5 / 8.3 | 51.2 / 6.1 / 8.4 | 54.4 / 4.4 / 12.3 |
| b. corners | scan | 0 | 78.3 / 1.4 / 57.4 | 22.4 / 0.4 / 60.0 | 64.4 / 1.0 / 63.5 |
| | submap | 0 | 66.4 / 0.9 / 69.9 | 15.8 / 0.2 / 73.3 | 66.1 / 1.0 / 64.0 |
| c. top-view corners | scan | 32 | 53.4 / 12.5 / 4.3 | 52.2 / 8.6 / 6.1 | 60.9 / 11.0 / 5.5 |
| | submap | 128 | 48.9 / 10.7 / 4.6 | 45.6 / 7.4 / 6.2 | 63.9 / 14.5 / 4.4 |
| d. scale space, distance | scan | 600 | 31.6 / 8.1 / 3.9 | 88.8 / 30.8 / 2.9 | 67.4 / 21.2 / 3.2 |
| | submap | 600 | 40.0 / 8.1 / 5.0 | 86.0 / 25.3 / 3.4 | 68.5 / 18.8 / 3.6 |
| d. scale space, occupancy | scan | 114 | 63.9 / 14.0 / 4.6 | 83.3 / 25.2 / 3.3 | 64.4 / 16.0 / 4.0 |
| | submap | 600 | 55.2 / 10.0 / 5.5 | 81.2 / 22.6 / 3.6 | 68.5 / 18.1 / 3.8 |
| e. ellipsoids, lines and compact | scan | 50 | 21.5 / 2.9 / 7.5 | 36.6 / 4.3 / 8.5 | 53.2 / 5.6 / 9.6 |
| | submap | 96 | 26.6 / 2.8 / 9.5 | 40.2 / 3.9 / 10.3 | 56.1 / 6.0 / 9.3 |
| e. ellipsoids, plane patches | scan | 118 | 40.6 / 7.6 / 5.3 | 70.0 / 12.0 / 5.8 | 66.3 / 12.3 / 5.4 |
| | submap | 353 | 39.7 / 6.1 / 6.5 | 69.9 / 9.7 / 7.2 | 67.8 / 12.0 / 5.7 |

Map landmarks (tiles, Keble College): objects 1,238, corners 66, top-view corners 1,738, scale space 10,043 /
8,795, ellipsoids 2,487 (plus 4,270 plane patches).

### 5.2 Indoor and outdoor (submaps; found % / chance % / ratio at 1 m)

321 indoor and 973 outdoor queries; with a mobile map 321 and 781.

| Detector | env | landmarks per query | TLS map (tiles) | TLS map (virtual scans) | mobile map |
|---|---|---|---|---|---|
| a. objects | indoor | 28 | 4.7 / 0.9 / 5.5 | 31.7 / 5.3 / 5.9 | 72.9 / 10.5 / 6.9 |
| | outdoor | 52 | 23.2 / 2.7 / 8.4 | 54.3 / 6.2 / 8.7 | 50.2 / 3.0 / 16.5 |
| b. corners | indoor | 2 | 73.8 / 1.1 / 65.6 | 10.2 / 0.1 / 82.0 | 82.6 / 1.4 / 60.5 |
| | outdoor | 0 | 56.1 / 0.7 / 79.3 | 23.5 / 0.3 / 69.0 | 30.8 / 0.3 / 96.7 |
| c. top-view corners | indoor | 101 | 36.6 / 8.7 / 4.2 | 23.2 / 4.9 / 4.7 | 82.5 / 23.1 / 3.6 |
| | outdoor | 144 | 51.4 / 11.1 / 4.6 | 50.3 / 7.9 / 6.4 | 58.7 / 12.2 / 4.8 |
| d. scale space, distance | indoor | 548 | 36.7 / 8.0 / 4.6 | 82.0 / 21.6 / 3.8 | 85.9 / 24.9 / 3.5 |
| | outdoor | 600 | 40.9 / 8.1 / 5.1 | 87.1 / 26.3 / 3.3 | 62.6 / 16.8 / 3.7 |
| d. scale space, occupancy | indoor | 383 | 61.5 / 12.5 / 4.9 | 72.9 / 17.7 / 4.1 | 88.4 / 23.9 / 3.7 |
| | outdoor | 600 | 53.6 / 9.4 / 5.7 | 83.2 / 23.7 / 3.5 | 62.4 / 16.4 / 3.8 |
| e. ellipsoids | indoor | 49 | 18.6 / 2.8 / 6.6 | 19.3 / 3.1 / 6.2 | 73.4 / 11.9 / 6.2 |
| | outdoor | 105 | 27.8 / 2.8 / 9.9 | 43.4 / 4.0 / 10.8 | 52.8 / 4.9 / 10.8 |
| e. plane patches | indoor | 214 | 41.1 / 6.9 / 5.9 | 58.0 / 10.6 / 5.5 | 88.5 / 18.1 / 4.9 |
| | outdoor | 382 | 39.4 / 5.9 / 6.6 | 72.3 / 9.5 / 7.6 | 62.7 / 10.5 / 6.0 |

Single scans: `tables_tune.md`. Indoors the mobile maps are found more often (the indoor pairs are the Christ Church
hall, walked twice on one day), and the TLS tiles fail for the objects (4.7%): their ground is the lowest TLS point of
each 2 m column, which lies on a lower floor under the hall. The virtual scans see only the floor below the
viewpoint (31.7%).

### 5.3 Same queries: within 2 m of the mobile map path (568 queries; found % / chance % / ratio at 1 m)

| Detector | cloud | TLS map (tiles) | TLS map (virtual scans) | mobile map | TLS ratio / mobile ratio |
|---|---|---|---|---|---|
| a. objects | scan | 12.7 / 1.9 / 6.9 | 44.2 / 5.9 / 7.5 | 85.5 / 10.9 / 7.8 | 0.88 |
| | submap | 22.5 / 1.6 / 14.0 | 50.7 / 4.2 / 12.0 | 89.9 / 6.4 / 14.1 | 0.99 |
| b. corners | scan | 82.0 / 1.6 / 50.6 | 16.0 / 0.4 / 45.6 | 82.8 / 1.4 / 60.6 | 0.84 |
| | submap | 71.9 / 1.1 / 63.6 | 10.0 / 0.2 / 50.0 | 87.1 / 1.4 / 63.2 | 1.01 |
| c. top-view corners | scan | 47.6 / 8.8 / 5.4 | 46.8 / 6.0 / 7.8 | 93.3 / 16.2 / 5.8 | 0.93 |
| | submap | 44.1 / 7.6 / 5.8 | 41.6 / 5.4 / 7.8 | 96.6 / 21.1 / 4.6 | 1.27 |
| d. scale space, distance | scan | 31.1 / 6.2 / 5.0 | 90.9 / 26.0 / 3.5 | 99.2 / 28.4 / 3.5 | 1.44 |
| | submap | 40.4 / 6.4 / 6.3 | 88.2 / 21.5 / 4.1 | 98.8 / 25.1 / 3.9 | 1.60 |
| d. scale space, occupancy | scan | 65.3 / 12.6 / 5.2 | 82.5 / 20.9 / 4.0 | 95.7 / 22.8 / 4.2 | 1.24 |
| | submap | 53.6 / 8.1 / 6.6 | 79.9 / 18.7 / 4.3 | 99.3 / 24.1 / 4.1 | 1.59 |
| e. ellipsoids | scan | 22.2 / 2.3 / 9.6 | 33.6 / 3.3 / 10.1 | 81.3 / 7.7 / 10.6 | 0.91 |
| | submap | 26.8 / 2.2 / 12.1 | 38.2 / 3.1 / 12.5 | 86.9 / 8.3 / 10.4 | 1.16 |
| e. plane patches | scan | 41.8 / 6.7 / 6.2 | 69.3 / 10.9 / 6.3 | 95.6 / 16.9 / 5.6 | 1.10 |
| | submap | 39.9 / 5.1 / 7.9 | 69.0 / 8.4 / 8.2 | 98.6 / 16.0 / 6.2 | 1.28 |

![Found / chance at 1 m, submaps, same queries](../data/work/demos/spires_tls/figures/ratio_tune.png)

[ratio_tune.png](../data/work/demos/spires_tls/figures/ratio_tune.png): the ratio of the table above (submaps) per
detector, TLS map (tiles) against mobile map, logarithmic axis.

### 5.4 Radii and position error (TLS map, tiles; submaps)

| Detector | found 0.5 / 1 / 2 m (%) | chance 0.5 / 1 / 2 m (%) | error of the matched landmarks (within 1 m), median |
|---|---|---|---|
| a. objects | 11.2 / 20.6 / 36.2 | 0.4 / 2.5 / 11.2 | 0.47 m |
| b. corners | 61.8 / 66.4 / 70.5 | 0.1 / 0.9 / 4.7 | 0.09 m |
| c. top-view corners | 24.1 / 48.9 / 75.6 | 2.2 / 10.7 / 31.7 | 0.51 m |
| d. scale space, distance | 24.1 / 40.0 / 67.0 | 1.4 / 8.1 / 27.9 | 0.40 m |
| d. scale space, occupancy | 29.7 / 55.2 / 77.3 | 1.9 / 10.0 / 30.0 | 0.47 m |
| e. ellipsoids | 11.5 / 26.6 / 57.7 | 0.4 / 2.8 / 14.5 | 0.56 m |
| e. plane patches | 12.5 / 39.7 / 86.8 | 1.0 / 6.1 / 28.0 | 0.65 m |

At 0.5 m the ratios are higher (objects 27, ellipsoids 28, scale space 17 and 16, top-view corners 11, plane
patches 13), at 2 m lower (2.4-4.0; corners 15). Except for the corners, the matched landmarks are 0.4-0.65 m from their TLS
landmark: a centroid of a partly seen object, or a corner of a one-sided wall, moves with what each sensor sees.

## 6. Ellipsoids: centre error along the axes (f) and attribute agreement (g)

ORACLE. Pairs: mutual nearest ellipsoids (all classes) within 1 m at the true pose. Maps: the TLS tiles, and the
nearest map keyframe of the mobile map sequence (one view, with its own shape covariances; "mobile"). Tables
`ell_tune.md`, pairs `ell/tune_<cloud>_<map>.npz`. Axes 1-3 of the map ellipsoid, longest first; s = its axis
standard deviation; e = centre error along an axis.

### 6.1 Centre error along the axes (f; submaps)

| Map | class (map) | pairs | median abs e1 / e2 / e3 (m) | p95 (95th percentile) abs e1 / e2 / e3 (m) | median e / s, axes 1 / 2 / 3 | p95 e / s | error energy on axis 1 | alpha | noise (m) |
|---|---|---|---|---|---|---|---|---|---|
| TLS | line | 52,160 | 0.31 / 0.25 / 0.09 | 0.80 / 0.74 / 0.57 | 0.48 / 1.75 / 3.63 | 2.0 / 15.4 / 92 | 0.48 | 0.31 | 0.33 |
| | plane | 176,377 | 0.32 / 0.30 / 0.07 | 0.81 / 0.78 / 0.45 | 0.63 / 0.91 / 2.36 | 2.5 / 3.6 / 32 | 0.47 | 0.33 | 0.33 |
| | compact | 24,690 | 0.26 / 0.22 / 0.16 | 0.75 / 0.68 / 0.57 | 0.57 / 0.88 / 1.17 | 2.8 / 4.7 / 8.0 | 0.43 | 0.33 | 0.31 |
| mobile | line | 23,258 | 0.29 / 0.16 / 0.04 | 0.83 / 0.68 / 0.29 | 0.39 / 0.89 / 1.04 | 1.2 / 4.1 / 8.9 | 0.61 | 0.38 | 0.25 |
| | plane | 114,072 | 0.30 / 0.26 / 0.04 | 0.79 / 0.75 / 0.24 | 0.61 / 0.81 / 1.09 | 2.3 / 3.1 / 7.4 | 0.52 | 0.37 | 0.29 |
| | compact | 8,077 | 0.20 / 0.14 / 0.08 | 0.71 / 0.59 / 0.43 | 0.39 / 0.50 / 0.57 | 1.5 / 2.5 / 3.7 | 0.52 | 0.36 | 0.22 |

alpha and noise: least squares of e_i^2 = alpha^2 s_i^2 + noise^2 over all pairs and the three axes. Single scans:
alpha 0.29-0.33 and noise 0.32-0.33 m (TLS), alpha 0.27-0.36 and noise 0.23-0.29 m (mobile).

![Centre error against axis size](../data/work/demos/spires_tls/figures/ellerr_tune.png)

[ellerr_tune.png](../data/work/demos/spires_tls/figures/ellerr_tune.png): root mean square (RMS) centre error along an axis against
the axis standard deviation of the map ellipsoid (submaps, TLS map), per class.

**Reading.** The errors line up partly with the long axes: the share of the error energy on axis 1 is 0.43-0.48
against the TLS and 0.52-0.61 against a mobile keyframe (0.33 if isotropic; for a line whose s1 is 3 times s2 the
shape alone would give about 0.85). Along the short axes the errors (median 0.09-0.25 m against the TLS) are
larger than the axis size (median e / s of 1.7-3.6 on axes 2 and 3 of lines). The RMS error grows with the axis size from about
0.2-0.3 m at s = 0.03 m to 0.5 m at s = 1 m (figure). So a model "centre covariance = alpha^2 x shape covariance +
noise" fits with **alpha of about 0.3 (0.31-0.33 TLS, 0.36-0.38 mobile) and an isotropic noise of 0.2-0.33 m**.
The 1 m pair radius cuts the largest errors: alpha is a lower bound.

### 6.2 Attribute agreement (g; submaps)

Class confusion, rows = query class, columns = map class (pairs):

| TLS map | line | plane | compact | | mobile map | line | plane | compact |
|---|---|---|---|---|---|---|---|---|
| line | 12,507 | 26,272 | 5,362 | | line | 8,483 | 13,449 | 1,302 |
| plane | 36,620 | 142,788 | 14,273 | | plane | 13,620 | 97,037 | 3,499 |
| compact | 3,033 | 7,317 | 5,055 | | compact | 1,155 | 3,586 | 3,276 |

Agreement 63.3% (TLS) and 74.8% (mobile), dominated by plane patches; mutual information of the class 0.03 bits
(TLS) and 0.09 bits (mobile; single scans 0.03 and 0.24). **Line and compact query landmarks with another class on
the map side: 70.5% (TLS), 62.4% (mobile); single scans 74.7% and 39.7%.** A hash key that contains the class loses
these landmarks.

Pairs of the same class (ratio = query / map axis standard deviation, median and 10th-90th percentile; angle errors of the
longest axis, median):

| Map | class | pairs | ratio s1 | ratio s2 | ratio s3 | axis 1 angle | against the vertical | horizontal direction (pairs) | rough bits |
|---|---|---|---|---|---|---|---|---|---|
| TLS | line | 12,507 | 1.04 (0.61-2.61) | 1.12 (0.53-4.37) | 1.31 (0.43-9.65) | 5.5 deg | 3.3 deg | 2.5 deg (2,730) | 2.6 |
| | plane | 142,788 | 1.00 (0.43-2.31) | 0.97 (0.43-2.09) | 1.18 (0.52-5.55) | 38.7 deg | 18.2 deg | 11.1 deg | 0.3 |
| | compact | 5,055 | 1.01 (0.55-2.20) | 0.98 (0.50-2.16) | 0.88 (0.43-2.11) | 30.4 deg | 12.4 deg | 22.7 deg | 0.3 |
| mobile | line | 8,483 | 1.00 (0.67-1.47) | 1.00 (0.60-1.66) | 1.00 (0.50-1.94) | 4.6 deg | 2.2 deg | 2.0 deg (2,604) | 5.4 |
| | plane | 97,037 | 1.00 (0.51-1.99) | 1.00 (0.57-1.77) | 1.00 (0.54-1.84) | 33.4 deg | 14.2 deg | 9.7 deg | 0.6 |
| | compact | 3,276 | 1.00 (0.65-1.52) | 1.00 (0.65-1.47) | 0.99 (0.58-1.61) | 20.1 deg | 9.9 deg | 8.5 deg | 1.7 |

Rough bits: for each attribute, log2 of the spread of the map values (5th to 95th percentile) divided by twice the
90th percentile of the disagreement, at least 0, summed over the three log axis sizes and, for lines and plane
patches, the angle to the vertical and the horizontal direction (pairs with both axes at least 45 deg from the
vertical). Single scans: lines 1.3 bits (TLS) and 7.4 bits (mobile), compact 0.6 and 2.1, plane patches 0.3 and 0.7.

**Reading.** Between the two sensors, only the direction of a line is a usable attribute (axis error 5.5 deg,
2-3 bits); its sizes spread by a factor of 2-10 (90th percentile), the class flips for 70% of the landmarks and gives 0.03 bits.
Between two mobile scans the same attributes give 5-7 bits per line. For a sensor-independent hash key the shape
class and the axis sizes are not usable; the line direction is.

## 7. Validation (run once, at the end; 928 queries; submaps)

Christ Church 05, Keble College 05, Observatory Quarter 02; frozen values. Tables `tables_val.md`, `ell_val.md`.

| Detector | landmarks per query | TLS map (tiles) | TLS map (virtual scans) | mobile map | same queries (659): TLS ratio / mobile ratio |
|---|---|---|---|---|---|
| a. objects | 48 | 19.7 / 2.6 / 7.5 | 51.1 / 6.9 / 7.4 | 80.2 / 11.0 / 7.3 | 1.03 |
| b. corners | 0 | 59.3 / 1.1 / 54.6 | 18.5 / 0.3 / 70.0 | 69.4 / 1.2 / 58.2 | 0.97 |
| c. top-view corners | 131 | 53.2 / 13.1 / 4.1 | 46.3 / 8.3 / 5.6 | 83.8 / 27.9 / 3.0 | 1.36 |
| d. scale space, distance | 600 | 38.7 / 8.9 / 4.3 | 85.1 / 27.6 / 3.1 | 83.6 / 30.7 / 2.7 | 1.58 |
| d. scale space, occupancy | 582 | 55.5 / 11.3 / 4.9 | 80.6 / 24.4 / 3.3 | 85.3 / 29.0 / 2.9 | 1.74 |
| e. ellipsoids | 93 | 26.1 / 3.1 / 8.3 | 39.0 / 4.1 / 9.4 | 82.6 / 12.2 / 6.8 | 1.22 |
| e. plane patches | 342 | 40.3 / 6.9 / 5.9 | 69.6 / 10.6 / 6.6 | 87.5 / 19.5 / 4.5 | 1.33 |

Indoor / outdoor (309 / 619 queries; TLS tiles, found % / chance % / ratio): objects 11.6 / 1.4 / 8.5 and 22.3 /
3.0 / 7.4; top-view corners 54.1 / 15.1 / 3.6 and 52.8 / 12.3 / 4.3; scale space (distance) 34.5 / 9.0 / 3.8 and
40.5 / 8.9 / 4.6; scale space (occupancy) 54.4 / 13.4 / 4.1 and 55.9 / 10.5 / 5.3; ellipsoids 19.4 / 3.3 / 5.8 and
27.7 / 3.1 / 9.0. Mobile map indoors (Christ Church 05 against 02, another day): objects 42.6 / 7.1 / 6.0,
ellipsoids 47.4 / 9.7 / 4.9.

Ellipsoids (submaps): alpha 0.31-0.33, noise 0.31-0.33 m (TLS); alpha 0.34-0.38, noise 0.20-0.28 m (mobile);
error energy on axis 1 0.44-0.48 (TLS), 0.54-0.64 (mobile); class mutual information 0.03 bits (TLS), 0.12 bits
(mobile); line and compact landmarks with another map class 71.5% (TLS), 57.6% (mobile); rough bits of a line 2.4
(TLS) and 6.1 (mobile).

The validation keeps the order of the detectors by the TLS ratio (corners, ellipsoids, objects, plane patches,
occupancy, distance, top view); the ratios are 9-14% lower than on the tuning set (corners 22%).

## 8. Time per scan

40 tuning queries, one after the other in one process. Processor detectors: one thread (`OMP_NUM_THREADS=1`),
load average 4.7; scale space: graphics processor (RTX 5090, exclusive lock; warm-up run first; time includes the
upload, the volume and the suppression on the processor). Medians (90th percentile):

| Detector | one scan (median 60,000 points) | 1 s submap (median 663,000 points) |
|---|---|---|
| a. objects (processor) | 23 ms (31) | 160 ms (216) |
| b. corners (processor) | 93 ms (105) | 467 ms (574) |
| c. top-view corners (processor) | 9 ms (11) | 82 ms (109) |
| d. scale space, distance (graphics processor) | 55 ms (57) | 82 ms (88) |
| d. scale space, occupancy (graphics processor) | 41 ms (43) | 71 ms (77) |
| e. ellipsoids (processor) | 19 ms (31) | 116 ms (190) |

TLS side (tiles of 20 m plus 6 m margin, 0.1 m input; 99-135 tiles per site): median per tile 0.00-0.29 s; a
whole site in 2-27 s per detector. Virtual scans: 517 in 69 s (2 processes).

## 9. Reading

1. **The sensor type is not the first problem; the input form is.** Relative to chance, every detector is found
   again in the TLS map as well as in a mobile map (TLS ratio / mobile ratio 0.84-1.60 on the same queries;
   validation 0.65-1.74). Detectors that assume a sensor (today's objects: a ground below, a range link) lose most
   on the whole TLS cloud and recover on virtual scans (objects 20.6% to 51.2% found, ratio 8.3 to 8.4; indoors
   4.7% to 31.7%).
2. **The found fraction is the weak point.** Against the TLS tiles, the selective detectors are found 22-27% at 1 m
   (objects, ellipsoids; submaps), against 87-90% on the same queries with a mobile map. A quad needs all four landmarks:
   0.25^4 = 0.4% against 0.9^4 = 66%. The TLS map is not missing the places; it holds different landmarks (lower
   chance by the same factor).
3. **Ellipsoids (lines and compact) are the best new detector by ratio** (9.5 tiles, 10.3 virtual scans; validation
   8.3 and 9.4), close to today's objects, with no vertical. Their attributes do not transfer: the class flips for
   70% and the sizes spread by 2-10 x; only the line direction (5.5 deg) carries information.
4. **The 3D Gaussian scale space (the main idea) transfers best but is not selective.** It is found again most
   often among the non-corner detectors on the TLS tiles in occupancy form (55%), and its ratio against the TLS
   is 1.6 times the mobile one; but at the cap of 600 points per query its chance level is 8-11%, so the ratio
   stays at 5-5.5. The Laplacian of a voxelised field fires along every surface edge; the threshold removes good
   and bad points alike (section 4). Not tried: the determinant of the Hessian (rejects edges), a pyramid with
   larger scales, a minimum characteristic size.
5. **Three-plane corners stay the most precise and selective landmark** (0.09 m error, ratio 55-70 against the
   TLS) but remain too rare for tuples (median 0 per query).

## 10. Not done, caveats

- Validation and tuning are on three sites of one city, 2024-03; the LOCKED sites were not touched.
- Chance poses are random wrong poses (turn about the vertical, 3-20 m shift), not the false candidates of the
  engine. Ratios favour sparse detectors; the found fraction and the count matter for tuples too.
- Pooled shares weight each query by its landmark count; the detectors at the cap of 600 points weight all queries
  alike.
- The indoor label counts arches and tree crowns over the sensor in mixed sequences (Keble College 02, 03, 05:
  16-22% of the queries "indoor").
- The mobile map pairs are on the same day except Christ Church 05 (validation); the TLS was not scanned during
  the sequences (its registration report is dated 2024-08-07). Moved furniture and parked cars count as losses for
  every map.
- Viewpoints of the virtual scans come from a floor rule (259 / 154 / 104); 56-92% of the queries have one within
  5 m. The TLS set-up positions were not used (only in the individual set-up files, not downloaded).
- The ellipsoid pairs come from a 1 m mutual-nearest rule: errors above 1 m are cut (alpha is a lower bound), and
  chance pairs (3-6% of the landmarks at 1 m) are included.
- No end-to-end run (not asked). No change of the engine or of any default; the new detectors are not used by any
  method.

## 11. Round 2

Requests of the lead (2026-12-01): a TLS map from virtual scans for all detectors (11.1), a selective scale space
(11.2), one query set for every column (11.3), and a clear statement if a detector reaches about 50% found at a ratio
near 10 (11.5). Tuning on the tuning set; the validation set was run once, at the end (11.4). Tables
`tables_round2_<split>.md` and `tables_round2doc_<split>.md` (from
[tls_bench_tables.py](../scripts/spires/tls_bench_tables.py) `--round2`).

### 11.1 TLS map from virtual scans

- **Set-up positions are not available cheaply.** The registration reports hold none. The merged clouds have one
  `VIEWPOINT` entry for the whole file. The set-up poses are only in the individual set-up files
  (`individual_cloud_e57.zip`, 6-19 GB per site). Its zip directory, read by range requests, shows 45
  deflate-compressed files at Christ Church: a pose needs the whole file. Not downloaded.
- **Viewpoints: a regular grid in free space, from the TLS cloud only.** In every column of 0.5 m radius on a grid
  of 3 m or 5 m, each flat surface with 2.2 m of free space above it is a floor; the viewpoint is 1.6 m above it
  (about the height of the TLS set-ups). 5 m: 359 / 217 / 134 viewpoints (Christ Church / Keble College /
  Observatory Quarter); 3 m: 995 / 613 / 374.
- **Virtual scan** (graphics processor, [spires_tls.py](../src/ellipse_recog/spires_tls.py)
  `virtual_scan_torch`): the 0.05 m TLS cloud within 60 m (the QT64 range); the nearest point of each beam cell of
  the QT64 pattern (64 rows over 104 deg, 0.3 deg in azimuth). One point per beam is the density of a QT64 scan:
  median 42,000-48,500 points (a real scan: 60,000). **Virtual 1 s submap**: 5 virtual scans on a 1 m line along the
  site x axis that ends at the viewpoint, joined in its frame (211,000-242,000 points; a real submap: 663,000).
  Single-scan queries use the map of virtual scans, submap queries the map of virtual submaps.
- **Map:** every detector with its hand-held values on every virtual scan (levelled: site z), landmarks merged by
  the map builder of the mobile maps (0.6 m, seen in at least 2 views). Time: 995 virtual scans and four processor
  detectors in 47 s (Christ Church, 5 processes).
- **Spacing (swept once):** 3 m finds more but its chance level rises faster; 5 m has the higher ratio for all 16
  detector and cloud rows (table below). **5 m is the main grid.**

Main table, tuning set, all 1,294 queries, at 1 m (found % / chance % / ratio):

| Detector | cloud | landmarks per query | TLS tiles (round 1) | TLS virtual, 5 m | TLS virtual, 3 m |
|---|---|---|---|---|---|
| a. objects | scan | 28 | 11.9 / 2.7 / 4.5 | 55.9 / 8.7 / 6.5 | 74.4 / 13.8 / 5.4 |
| | submap | 46 | 20.6 / 2.5 / 8.3 | 59.0 / 7.4 / 7.9 | 72.9 / 11.4 / 6.4 |
| b. corners | scan | 0 | 78.3 / 1.4 / 57.4 | 31.9 / 0.5 / 68.5 | 46.2 / 0.8 / 60.0 |
| | submap | 0 | 66.4 / 0.9 / 69.9 | 39.6 / 0.5 / 73.0 | 54.5 / 0.9 / 57.6 |
| c. top-view corners | scan | 32 | 53.4 / 12.5 / 4.3 | 59.2 / 9.6 / 6.2 | 72.3 / 15.1 / 4.8 |
| | submap | 128 | 48.9 / 10.7 / 4.6 | 68.3 / 14.1 / 4.9 | 78.7 / 19.5 / 4.0 |
| d. scale space, distance (round 1) | scan | 600 | 31.6 / 8.1 / 3.9 | 91.0 / 32.1 / 2.8 | 95.9 / 34.8 / 2.8 |
| | submap | 600 | 40.0 / 8.1 / 5.0 | 88.2 / 26.2 / 3.4 | 93.6 / 29.1 / 3.2 |
| d. scale space, occupancy (round 1) | scan | 114 | 63.9 / 14.0 / 4.6 | 81.4 / 25.3 / 3.2 | 92.4 / 31.3 / 3.0 |
| | submap | 600 | 55.2 / 10.0 / 5.5 | 91.5 / 26.6 / 3.4 | 95.7 / 29.3 / 3.3 |
| d. selective scale space (11.2) | scan | 17 | 36.9 / 4.9 / 7.6 | 39.4 / 3.5 / 11.3 | 56.4 / 6.9 / 8.2 |
| | submap | 59 | 34.5 / 3.9 / 8.9 | 43.5 / 4.6 / 9.5 | 61.8 / 8.5 / 7.3 |
| e. ellipsoids | scan | 50 | 21.5 / 2.9 / 7.5 | 53.4 / 6.2 / 8.6 | 74.9 / 12.7 / 5.9 |
| | submap | 96 | 26.6 / 2.8 / 9.5 | 67.2 / 9.6 / 7.0 | 82.7 / 15.0 / 5.5 |
| e. plane patches | scan | 118 | 40.6 / 7.6 / 5.3 | 70.4 / 12.8 / 5.5 | 87.1 / 20.0 / 4.3 |
| | submap | 353 | 39.7 / 6.1 / 6.5 | 85.6 / 15.9 / 5.4 | 93.5 / 19.7 / 4.7 |

Radii, TLS virtual 5 m (found % / chance % / ratio at 0.5 | 1 | 2 m):

| Detector | cloud | 0.5 m | 1 m | 2 m |
|---|---|---|---|---|
| a. objects | scan | 30.0 / 1.6 / 18.6 | 55.9 / 8.7 / 6.5 | 79.4 / 29.4 / 2.7 |
| | submap | 33.0 / 1.3 / 24.6 | 59.0 / 7.4 / 7.9 | 80.0 / 25.4 / 3.1 |
| c. top-view corners | submap | 46.3 / 3.4 / 13.7 | 68.3 / 14.1 / 4.9 | 84.8 / 34.5 / 2.5 |
| d. selective scale space | scan | 23.4 / 0.6 / 41.9 | 39.4 / 3.5 / 11.3 | 56.2 / 16.9 / 3.3 |
| | submap | 24.4 / 0.7 / 33.8 | 43.5 / 4.6 / 9.5 | 66.7 / 20.5 / 3.2 |
| e. ellipsoids | scan | 25.4 / 1.1 / 23.3 | 53.4 / 6.2 / 8.6 | 80.3 / 24.5 / 3.3 |
| | submap | 35.7 / 2.0 / 18.2 | 67.2 / 9.6 / 7.0 | 88.5 / 29.6 / 3.0 |

Other rows: `tables_round2doc_tune.md`.

Indoor and outdoor, at 1 m (321 indoor, 973 outdoor queries):

| Detector | cloud | TLS tiles, indoor | TLS tiles, outdoor | TLS virtual 5 m, indoor | TLS virtual 5 m, outdoor |
|---|---|---|---|---|---|
| a. objects | scan | 3.6 / 1.1 / 3.3 | 14.1 / 3.1 / 4.6 | 21.5 / 5.8 / 3.7 | 65.4 / 9.4 / 6.9 |
| | submap | 4.7 / 0.9 / 5.5 | 23.2 / 2.7 / 8.4 | 27.6 / 4.7 / 5.9 | 64.0 / 7.9 / 8.1 |
| c. top-view corners | submap | 36.6 / 8.7 / 4.2 | 51.4 / 11.1 / 4.6 | 36.3 / 8.9 / 4.1 | 75.0 / 15.2 / 4.9 |
| d. selective scale space | scan | 30.4 / 4.9 / 6.2 | 39.7 / 4.9 / 8.2 | 14.4 / 2.1 / 6.9 | **50.1 / 4.1 / 12.2** |
| | submap | 30.0 / 4.0 / 7.6 | 35.7 / 3.9 / 9.2 | 19.2 / 2.9 / 6.6 | **50.4 / 5.0 / 10.0** |
| e. ellipsoids | scan | 18.4 / 3.3 / 5.6 | 22.0 / 2.8 / 7.9 | 19.6 / 5.1 / 3.9 | 59.5 / 6.4 / 9.3 |
| | submap | 18.6 / 2.8 / 6.6 | 27.8 / 2.8 / 9.9 | 30.0 / 6.8 / 4.4 | 72.9 / 10.0 / 7.3 |

Map size, landmarks per site after the merge (Christ Church / Keble College / Observatory Quarter):

| Detector | tiles | virtual 5 m, scans | virtual 5 m, submaps | virtual 3 m, scans | virtual 3 m, submaps |
|---|---|---|---|---|---|
| a. objects | 652 / 1,238 / 1,880 | 3,340 / 2,814 / 2,746 | 3,558 / 3,420 / 3,510 | 7,265 / 5,296 / 6,127 | 7,848 / 6,286 / 7,523 |
| b. corners | 81 / 66 / 68 | 16 / 8 / 19 | 39 / 18 / 38 | 43 / 15 / 43 | 70 / 37 / 69 |
| c. top-view corners | 2,147 / 1,738 / 2,525 | 1,544 / 1,227 / 1,052 | 3,277 / 2,747 / 2,237 | 3,005 / 2,407 / 2,352 | 6,126 / 5,161 / 4,292 |
| d. scale space, distance (round 1) | 9,196 / 10,043 / 12,487 | 28,833 / 17,107 / 14,721 | 28,161 / 17,280 / 13,919 | 39,966 / 24,991 / 24,265 | 38,947 / 24,673 / 22,678 |
| d. scale space, occupancy (round 1) | 8,911 / 8,795 / 10,362 | 19,361 / 10,969 / 9,347 | 27,805 / 17,024 / 14,451 | 29,562 / 17,412 / 16,539 | 37,244 / 23,121 / 22,152 |
| d. selective scale space | 1,850 / 1,573 / 2,018 | 1,076 / 677 / 841 | 2,046 / 1,377 / 1,660 | 2,550 / 1,565 / 2,002 | 4,707 / 2,967 / 3,542 |
| e. ellipsoids | 2,441 / 2,487 / 3,286 | 5,646 / 4,342 / 3,131 | 11,060 / 8,328 / 5,077 | 13,216 / 9,547 / 8,546 | 21,688 / 16,326 / 12,321 |
| e. plane patches | 5,617 / 4,270 / 4,877 | 12,725 / 7,054 / 6,021 | 21,713 / 13,320 / 9,924 | 23,372 / 13,130 / 13,061 | 34,010 / 21,691 / 18,642 |

**Reading.** The virtual scans raise the found fraction of every detector except the corners (objects 20.6% to
59.0%, ellipsoids 26.6% to 67.2%, submaps), but their chance level rises too: the ratio changes little (objects 8.3
to 7.9; ellipsoids 9.5 to 7.0; single scans gain: objects 4.5 to 6.5, ellipsoids 7.5 to 8.6). Outdoors the virtual
map works; indoors it stays weak on the tuning set (objects 27.6%, ellipsoids 30.0%; the cause was not measured),
but not on the validation set (objects 54.0%, section 11.4). The corners lose (66% to 40%): a virtual scan does not see both sides of a corner that the whole
cloud holds.

### 11.2 Selective scale space

Options of [scale_space.py](../src/ellipse_recog/landmarks/scale_space.py) (off by default): (i) `response='doh'`:
the signed cube root of the normalised determinant of the Hessian in place of the Laplacian (near zero on planes and
edges); (ii) `min_scale`: no key points from levels finer than this sigma; (iii) `nms_scale`: suppression radius =
nms_scale x sigma; (iv) `max_points=None`: a threshold in place of the cap of 600. With the round-1 normalisation
(sigma per derivative for the distance) 98% of the determinant key points sit at the finest level, and a minimum
scale of 0.6 m leaves 0-6 key points per submap for both responses (probe of 8 queries): the response falls with
sigma. **A stronger normalisation lets the
coarse levels win:** sigma^3 per derivative (distance), sigma^4 (occupancy) (option `gamma`); then the levels hold
29 / 24 / 16 / 12 / 19% of the key points (distance; all key points above a small threshold). Sweep: minimum scale 0.6 m, suppression 2 sigma, no cap,
truncation 0.5 m, four thresholds per field; two rows without the minimum scale. Submaps, tuning set:

| Variant | landmarks per query | TLS tiles | TLS virtual submaps, 5 m |
|---|---|---|---|
| distance, threshold 0.010 | 211 | 27.8 / 5.8 / 4.8 | 67.2 / 19.8 / 3.4 |
| distance, 0.015 | 165 | 29.4 / 5.4 / 5.5 | 64.7 / 16.6 / 3.9 |
| distance, 0.022 | 108 | 32.7 / 4.7 / 6.9 | 55.9 / 10.0 / 5.6 |
| **distance, 0.030 (chosen)** | 59 | **34.5 / 3.9 / 8.9** | **43.5 / 4.6 / 9.5** |
| occupancy, 0.004 | 172 | 22.5 / 4.8 / 4.7 | 54.8 / 15.6 / 3.5 |
| occupancy, 0.006 | 136 | 24.6 / 4.7 / 5.2 | 47.7 / 11.4 / 4.2 |
| occupancy, 0.010 | 86 | 27.8 / 4.6 / 6.1 | 34.9 / 4.6 / 7.6 |
| occupancy, 0.016 | 51 | 30.0 / 4.2 / 7.2 | 24.6 / 2.4 / 10.3 |
| distance, 0.022, all levels | 129 | 30.6 / 5.1 / 6.0 | 60.7 / 13.1 / 4.6 |
| occupancy, 0.010, all levels | 86 | 28.1 / 4.7 / 6.0 | 34.7 / 4.6 / 7.5 |
| round 1: distance, Laplacian, cap 600 | 600 | 40.0 / 8.1 / 5.0 | 88.2 / 26.2 / 3.4 |

![Ratio against count](../data/work/demos/spires_tls/figures/sweep_tune.png)

[sweep_tune.png](../data/work/demos/spires_tls/figures/sweep_tune.png): ratio at 1 m against the landmarks per
query, distance and occupancy input, TLS tiles and virtual submaps (5 m).

**Reading.** Selection works: with 59 key points per submap the ratio rises from 5.0 to 8.9 (tiles) and from 3.4 to
9.5 (virtual submaps); the found fraction falls from 40% to 34.5% (tiles). The minimum scale adds 15-22% to the
ratio (6.9 against 6.0; 5.6 against 4.6); for the occupancy it changes nothing. At the same count the distance field
beats the occupancy on the tiles (8.9 at 59 against 7.2 at 51) and keeps more found on the virtual map (43.5%
against 24.6%). Chosen: distance, threshold 0.030 (`ss_tsdf@D030`); single scans then give 17 key points (median).
Time on the graphics processor not measured again (one more determinant per level than round 1).

### 11.3 One query set for every column (correction of the round-1 report to the lead)

The table of the round-1 report to the lead mixed query sets: its "mobile, same queries" column used the 568 queries
within 2 m of the mobile map path, but its "mobile in" and "mobile out" columns used all 1,102 queries that have a
mobile map (section 5.2), and its TLS columns all 1,294 queries. The report sections were labelled (5.1, 5.2: all
queries; 5.3: the 568), but the main table of the summary set the TLS map (1,294 queries) beside the mobile map
(1,102 queries); it is corrected above. Here every column uses the same queries: the 568 within 2 m of the mobile
map path, split by environment. Submaps, at 1 m (single scans: `tables_round2_tune.md`):

| Detector | env | queries | TLS tiles | TLS virtual 5 m | TLS virtual 3 m | mobile map |
|---|---|---|---|---|---|---|
| a. objects | indoor | 215 | 4.7 / 0.9 / 5.1 | 23.5 / 4.4 / 5.3 | 45.2 / 10.6 / 4.3 | 88.2 / 12.5 / 7.1 |
| | outdoor | 353 | 29.1 / 1.9 / 15.6 | 70.8 / 4.7 / 15.0 | 81.7 / 6.6 / 12.5 | 90.5 / 4.1 / 22.1 |
| b. corners | indoor | 215 | 76.3 / 1.2 / 62.6 | 33.9 / 0.6 / 56.9 | 53.8 / 1.2 / 45.7 | 91.8 / 1.5 / 59.7 |
| | outdoor | 353 | 54.6 / 0.8 / 69.2 | 26.3 / 0.6 / 44.4 | 41.4 / 0.8 / 52.5 | 69.1 / 0.8 / 91.3 |
| c. top-view corners | indoor | 215 | 32.4 / 7.9 / 4.1 | 28.7 / 7.6 / 3.8 | 51.1 / 13.1 / 3.9 | 97.6 / 27.7 / 3.5 |
| | outdoor | 353 | 48.9 / 7.5 / 6.5 | 80.6 / 13.2 / 6.1 | 87.3 / 17.6 / 5.0 | 96.1 / 18.4 / 5.2 |
| d. scale space, distance (round 1) | indoor | 215 | 36.0 / 8.1 / 4.5 | 78.5 / 21.2 / 3.7 | 89.2 / 24.9 / 3.6 | 98.7 / 29.3 / 3.4 |
| | outdoor | 353 | 42.6 / 5.7 / 7.5 | 95.0 / 22.6 / 4.2 | 97.2 / 23.9 / 4.1 | 98.8 / 23.1 / 4.3 |
| d. scale space, occupancy (round 1) | indoor | 215 | 63.3 / 12.9 / 4.9 | 80.2 / 21.2 / 3.8 | 92.1 / 25.3 / 3.6 | 99.2 / 27.5 / 3.6 |
| | outdoor | 353 | 49.3 / 6.0 / 8.2 | 96.2 / 22.8 / 4.2 | 97.8 / 24.1 / 4.1 | 99.3 / 22.6 / 4.4 |
| d. selective scale space | indoor | 215 | 29.5 / 3.8 / 7.7 | 15.3 / 2.3 / 6.8 | 36.2 / 5.4 / 6.7 | 94.7 / 15.5 / 6.1 |
| | outdoor | 353 | 35.6 / 2.7 / 13.1 | 51.3 / 3.5 / 14.6 | 69.0 / 6.0 / 11.6 | 91.6 / 6.6 / 13.9 |
| e. ellipsoids | indoor | 215 | 18.0 / 2.9 / 6.3 | 26.0 / 6.8 / 3.8 | 49.1 / 11.6 / 4.2 | 86.6 / 14.1 / 6.2 |
| | outdoor | 353 | 29.4 / 2.0 / 14.5 | 79.2 / 8.4 / 9.5 | 90.8 / 12.0 / 7.6 | 87.0 / 6.7 / 13.0 |
| e. plane patches | indoor | 215 | 40.6 / 6.8 / 5.9 | 61.9 / 13.1 / 4.7 | 83.9 / 17.8 / 4.7 | 98.7 / 20.5 / 4.8 |
| | outdoor | 353 | 39.7 / 4.4 / 9.0 | 93.5 / 13.4 / 7.0 | 97.4 / 15.8 / 6.2 | 98.6 / 14.3 / 6.9 |

On the same queries, outdoors, the 5 m virtual map gives the selective scale space a higher ratio than the mobile
map (14.6 against 13.9) at 51.3% found against 91.6%; objects 70.8% / 15.0 against 90.5% / 22.1.

### 11.4 Validation (run once, at the end; 928 queries; 309 indoor, 619 outdoor)

All queries, at 1 m (found % / chance % / ratio):

| Detector | cloud | landmarks per query | TLS tiles | TLS virtual 5 m | TLS virtual 5 m, indoor | TLS virtual 5 m, outdoor |
|---|---|---|---|---|---|---|
| a. objects | scan | 30 | 11.2 / 2.9 / 3.9 | 60.1 / 10.6 / 5.7 | 50.3 / 10.8 / 4.7 | 65.3 / 10.4 / 6.3 |
| | submap | 48 | 19.7 / 2.6 / 7.5 | 61.0 / 8.8 / 6.9 | 54.0 / 9.0 / 6.0 | 63.3 / 8.7 / 7.3 |
| d. selective scale space | scan | 19 | 37.5 / 6.3 / 6.0 | 41.5 / 4.5 / 9.2 | 32.5 / 4.6 / 7.1 | **50.6 / 4.4 / 11.5** |
| | submap | 66 | 34.5 / 4.9 / 7.1 | 46.9 / 5.9 / 8.0 | 39.9 / 6.7 / 6.0 | **50.8 / 5.4 / 9.4** |
| e. ellipsoids | scan | 49 | 20.5 / 3.2 / 6.4 | 53.0 / 6.6 / 8.0 | 27.0 / 5.7 / 4.7 | 60.3 / 6.9 / 8.7 |
| | submap | 93 | 26.1 / 3.1 / 8.3 | 66.0 / 10.2 / 6.5 | 39.5 / 7.7 / 5.1 | 72.5 / 10.8 / 6.7 |

All detectors, both grids and the radii: `tables_round2doc_val.md`. The validation ratios on the 5 m map are 7-19%
lower than on the tuning set; indoors (Christ Church 05, another day) the virtual map works better than on the tuning set
(objects 54.0% against 27.6%).

### 11.5 Statement on the target "about 50% found at a ratio near 10"

**Reached outdoors by the selective scale space (distance field, determinant of the Hessian, threshold 0.030)
against the TLS map from virtual scans on a 5 m grid: tuning 50.4% / 10.0 (submaps) and 50.1% / 12.2 (single
scans); validation 50.8% / 9.4 and 50.6% / 11.5.** Ellipsoids on single scans come close outdoors (59.5% / 9.3,
validation 60.3% / 8.7). Not reached indoors (selective scale space 14-40% found) and not on all queries together
(39-47% at 8.0-11.3). As asked, the end-to-end localisation was not started; the lead decides.

## 12. Round 3: end-to-end localisation against the TLS map

Request of the lead (2026-12-01): place recognition of a hand-held query (one scan, a 1 s submap) in the TLS map of
its site, with no position prior and the unchanged engine. Code: [tls_e2e.py](../scripts/spires/tls_e2e.py); results
`data/work/demos/spires_tls/e2e/<split>/<front-end>_<cloud>_<form>_<method>.jsonl`; tables `doctables.md` and
`report_<split>.md` (recounted from the result files).

### 12.1 Set-up

- **Engine and methods unchanged**: configs/spires/e2e.toml as in [spires_e2e.md](spires_e2e.md): the upright-free
  quads `v3_quat_nb_q` (the quad reference) and the triples `ours_gpu_tri_comb`; CUDA kernels; exclusive GPU lock.
  **No tolerance changed.** The bench gives a median distance of 0.40-0.56 m between matched TLS and query landmarks
  (section 5.4) against 0.25-0.47 m for mobile maps; the hash and verification radii (0.8 m) stay above it. The fit
  radius (0.5 m) is the one tolerance that would follow the landmark error; it was kept so that the rows compare with
  docs/spires_e2e.md.
- **Front-ends** (landmarks of the bench caches): clustering (`objects`, baseline), ellipsoids (`ell`, line and
  compact classes), selective scale space (`ss_tsdf@D030`, section 11.2). The query landmarks go to the method
  levelled with the IMU gravity; the answer is turned back (as docs/spires_e2e.md does for the object sets).
- **Map forms**: (A) the detector on the whole TLS cloud (tiles of round 1); the whole site is one view, so the map
  tuples come from the nearest landmarks of the whole cloud (no viewpoint, no virtual scan: the leanest form). (B) the
  detector on virtual scans of the 5 m grid (round 2); one view per virtual scan (single-scan queries) or per virtual
  1 s submap (submap queries); the map builder merges (0.6 m, seen in at least 2 views). Reference: the mobile map of
  round 1 (keyframes of another development sequence, true poses, the same map builder). Control: every query
  against the map of form A or B of another development site (Christ Church to Keble College, Keble College to
  Observatory Quarter, Observatory Quarter to Christ Church); every answer there is false.
- **Queries**: tuning 1,294 (1,102 with a mobile map; 321 indoor, 973 outdoor), validation 928 (all with a mobile
  map; 309 indoor, 619 outdoor), run once at the end. No choice was made on the results (the engine has no tuned
  value here). Found = within 2 m and 5 deg of the truth; wrong place = beyond 15 m; near = between. No ICP.

### 12.2 Results

**Form A**, the detector on the whole TLS cloud (found / near / wrong place; queries in brackets):

| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | control: answered (tuning + validation) | engine ms |
|---|---|---|---|---|---|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | 0 / 0 / 5 (1294) | 0 / 0 / 0 | 0 / 0 / 5 | 0 / 0 / 6 (928) | 0 / 0 / 2 | 0 / 0 / 4 | 5 of 2222 | 1.29 |
| objects | scan | ours_gpu_tri_comb | 3 / 1 / 0 (1294) | 0 / 0 / 0 | 3 / 1 / 0 | 1 / 0 / 2 (928) | 0 / 0 / 0 | 1 / 0 / 2 | 1 of 2222 | 1.04 |
| objects | sub | v3_quat_nb_q | 18 / 0 / 2 (1294) | 0 / 0 / 2 | 18 / 0 / 0 | 8 / 0 / 2 (928) | 1 / 0 / 0 | 7 / 0 / 2 | 8 of 2222 | 1.34 |
| objects | sub | ours_gpu_tri_comb | 44 / 0 / 0 (1294) | 0 / 0 / 0 | 44 / 0 / 0 | 38 / 0 / 0 (928) | 4 / 0 / 0 | 34 / 0 / 0 | 0 of 2222 | 1.08 |
| ell | scan | v3_quat_nb_q | 0 / 0 / 0 (1294) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 (928) | 0 / 0 / 1 | 0 / 0 / 0 | 0 of 2222 | 1.43 |
| ell | scan | ours_gpu_tri_comb | 5 / 0 / 0 (1294) | 0 / 0 / 0 | 5 / 0 / 0 | 1 / 0 / 0 (928) | 0 / 0 / 0 | 1 / 0 / 0 | 0 of 2222 | 1.13 |
| ell | sub | v3_quat_nb_q | 3 / 0 / 0 (1294) | 0 / 0 / 0 | 3 / 0 / 0 | 2 / 0 / 1 (928) | 0 / 0 / 0 | 2 / 0 / 1 | 0 of 2222 | 1.63 |
| ell | sub | ours_gpu_tri_comb | 34 / 0 / 0 (1294) | 0 / 0 / 0 | 34 / 0 / 0 | 9 / 0 / 0 (928) | 0 / 0 / 0 | 9 / 0 / 0 | 0 of 2222 | 1.15 |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 3 / 0 / 6 (1294) | 0 / 0 / 2 | 3 / 0 / 4 | 0 / 1 / 4 (928) | 0 / 1 / 2 | 0 / 0 / 2 | 6 of 2222 | 1.29 |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 5 / 0 / 0 (1294) | 0 / 0 / 0 | 5 / 0 / 0 | 8 / 0 / 0 (928) | 6 / 0 / 0 | 2 / 0 / 0 | 0 of 2222 | 0.99 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 59 / 0 / 1 (1294) | 5 / 0 / 1 | 54 / 0 / 0 | 42 / 0 / 3 (928) | 16 / 0 / 3 | 26 / 0 / 0 | 2 of 2222 | 1.67 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 163 / 0 / 0 (1294) | 23 / 0 / 0 | 140 / 0 / 0 | 102 / 1 / 0 (928) | 25 / 1 / 0 | 77 / 0 / 0 | 0 of 2222 | 1.22 |

**Form B**, the detector on virtual scans of the 5 m grid (found / near / wrong place):

| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | control: answered (tuning + validation) | engine ms |
|---|---|---|---|---|---|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | 31 / 4 / 2 (1294) | 0 / 0 / 0 | 31 / 4 / 2 | 32 / 1 / 1 (928) | 8 / 0 / 0 | 24 / 1 / 1 | 0 of 2222 | 1.39 |
| objects | scan | ours_gpu_tri_comb | 54 / 0 / 0 (1294) | 3 / 0 / 0 | 51 / 0 / 0 | 55 / 0 / 0 (928) | 18 / 0 / 0 | 37 / 0 / 0 | 0 of 2222 | 1.09 |
| objects | sub | v3_quat_nb_q | 150 / 2 / 0 (1294) | 1 / 0 / 0 | 149 / 2 / 0 | 97 / 3 / 0 (928) | 15 / 1 / 0 | 82 / 2 / 0 | 1 of 2222 | 1.47 |
| objects | sub | ours_gpu_tri_comb | 440 / 1 / 0 (1294) | 3 / 0 / 0 | 437 / 1 / 0 | 298 / 0 / 0 (928) | 23 / 0 / 0 | 275 / 0 / 0 | 0 of 2222 | 1.19 |
| ell | scan | v3_quat_nb_q | 13 / 3 / 14 (1294) | 0 / 0 / 3 | 13 / 3 / 11 | 4 / 3 / 7 (928) | 1 / 0 / 1 | 3 / 3 / 6 | 9 of 2222 | 1.52 |
| ell | scan | ours_gpu_tri_comb | 137 / 3 / 0 (1294) | 0 / 0 / 0 | 137 / 3 / 0 | 99 / 0 / 0 (928) | 3 / 0 / 0 | 96 / 0 / 0 | 0 of 2222 | 1.21 |
| ell | sub | v3_quat_nb_q | 44 / 8 / 2 (1294) | 0 / 0 / 0 | 44 / 8 / 2 | 27 / 5 / 3 (928) | 0 / 0 / 0 | 27 / 5 / 3 | 1 of 2222 | 1.86 |
| ell | sub | ours_gpu_tri_comb | 376 / 2 / 0 (1294) | 0 / 0 / 0 | 376 / 2 / 0 | 216 / 4 / 0 (928) | 4 / 0 / 0 | 212 / 4 / 0 | 1 of 2222 | 1.38 |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 37 / 0 / 1 (1294) | 0 / 0 / 0 | 37 / 0 / 1 | 33 / 3 / 1 (928) | 14 / 3 / 0 | 19 / 0 / 1 | 1 of 2222 | 1.24 |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 58 / 0 / 0 (1294) | 0 / 0 / 0 | 58 / 0 / 0 | 45 / 0 / 0 (928) | 11 / 0 / 0 | 34 / 0 / 0 | 0 of 2222 | 1.00 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 310 / 0 / 0 (1294) | 2 / 0 / 0 | 308 / 0 / 0 | 209 / 3 / 2 (928) | 35 / 1 / 2 | 174 / 2 / 0 | 0 of 2222 | 1.63 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 430 / 0 / 0 (1294) | 4 / 0 / 0 | 426 / 0 / 0 | 317 / 0 / 0 (928) | 54 / 0 / 0 | 263 / 0 / 0 | 0 of 2222 | 1.25 |

Reference on the queries with a mobile map:

| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | control: answered (tuning + validation) | engine ms |
|---|---|---|---|---|---|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | 195 / 0 / 0 (1102) | 32 / 0 / 0 | 163 / 0 / 0 | 286 / 0 / 1 (928) | 28 / 0 / 0 | 258 / 0 / 1 | - | 1.40 |
| objects | scan | ours_gpu_tri_comb | 166 / 0 / 1 (1102) | 7 / 0 / 0 | 159 / 0 / 1 | 170 / 0 / 0 (928) | 25 / 0 / 0 | 145 / 0 / 0 | - | 1.10 |
| objects | sub | v3_quat_nb_q | 481 / 0 / 0 (1102) | 59 / 0 / 0 | 422 / 0 / 0 | 505 / 0 / 0 (928) | 42 / 0 / 0 | 463 / 0 / 0 | - | 1.53 |
| objects | sub | ours_gpu_tri_comb | 449 / 0 / 0 (1102) | 32 / 0 / 0 | 417 / 0 / 0 | 455 / 0 / 0 (928) | 39 / 0 / 0 | 416 / 0 / 0 | - | 1.19 |
| ell | scan | v3_quat_nb_q | 232 / 8 / 0 (1102) | 20 / 2 / 0 | 212 / 6 / 0 | 329 / 3 / 1 (928) | 16 / 1 / 0 | 313 / 2 / 1 | - | 1.56 |
| ell | scan | ours_gpu_tri_comb | 348 / 1 / 0 (1102) | 30 / 0 / 0 | 318 / 1 / 0 | 400 / 1 / 0 (928) | 44 / 1 / 0 | 356 / 0 / 0 | - | 1.25 |
| ell | sub | v3_quat_nb_q | 404 / 16 / 3 (1102) | 27 / 8 / 3 | 377 / 8 / 0 | 521 / 7 / 1 (928) | 41 / 2 / 0 | 480 / 5 / 1 | - | 1.87 |
| ell | sub | ours_gpu_tri_comb | 419 / 1 / 1 (1102) | 44 / 1 / 0 | 375 / 0 / 1 | 408 / 1 / 0 (928) | 41 / 1 / 0 | 367 / 0 / 0 | - | 1.40 |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 130 / 1 / 0 (1102) | 83 / 1 / 0 | 47 / 0 / 0 | 156 / 0 / 0 (928) | 36 / 0 / 0 | 120 / 0 / 0 | - | 1.31 |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 60 / 0 / 0 (1102) | 46 / 0 / 0 | 14 / 0 / 0 | 79 / 0 / 0 (928) | 27 / 0 / 0 | 52 / 0 / 0 | - | 1.03 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 438 / 2 / 0 (1102) | 120 / 2 / 0 | 318 / 0 / 0 | 451 / 0 / 1 (928) | 70 / 0 / 0 | 381 / 0 / 1 | - | 1.91 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 270 / 0 / 0 (1102) | 71 / 0 / 0 | 199 / 0 / 0 | 268 / 0 / 0 (928) | 40 / 0 / 0 | 228 / 0 / 0 | - | 1.48 |

The same queries (all queries with a mobile map), found:

| front-end | cloud | method | tuning: A / B / M | validation: A / B / M |
|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | 0 / 26 / 195 | 0 / 32 / 286 |
| objects | scan | ours_gpu_tri_comb | 3 / 45 / 166 | 1 / 55 / 170 |
| objects | sub | v3_quat_nb_q | 18 / 129 / 481 | 8 / 97 / 505 |
| objects | sub | ours_gpu_tri_comb | 43 / 362 / 449 | 38 / 298 / 455 |
| ell | scan | v3_quat_nb_q | 0 / 12 / 232 | 0 / 4 / 329 |
| ell | scan | ours_gpu_tri_comb | 5 / 106 / 348 | 1 / 99 / 400 |
| ell | sub | v3_quat_nb_q | 3 / 35 / 404 | 2 / 27 / 521 |
| ell | sub | ours_gpu_tri_comb | 34 / 310 / 419 | 9 / 216 / 408 |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 3 / 30 / 130 | 0 / 33 / 156 |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 5 / 43 / 60 | 8 / 45 / 79 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 54 / 252 / 438 | 42 / 209 / 451 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 135 / 323 / 270 | 102 / 317 / 268 |

Misses (ORACLE diagnosis of the unanswered queries, tuning and validation together; the true place = a hypothesis
group within 2 m of the truth): on top but refused by the decision / lower in the list / not in the list:

| front-end | cloud | method | form A | form B | mobile map |
|---|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | 6 / 10 / 2195 | 140 / 36 / 1975 | 466 / 29 / 1053 |
| objects | scan | ours_gpu_tri_comb | 60 / 26 / 2129 | 721 / 58 / 1334 | 921 / 38 / 734 |
| objects | sub | v3_quat_nb_q | 40 / 8 / 2144 | 179 / 26 / 1765 | 324 / 18 / 702 |
| objects | sub | ours_gpu_tri_comb | 199 / 22 / 1919 | 422 / 40 / 1021 | 524 / 10 / 592 |
| ell | scan | v3_quat_nb_q | 14 / 17 / 2190 | 46 / 21 / 2111 | 141 / 23 / 1293 |
| ell | scan | ours_gpu_tri_comb | 101 / 34 / 2081 | 403 / 61 / 1519 | 548 / 26 / 706 |
| ell | sub | v3_quat_nb_q | 30 / 11 / 2175 | 51 / 25 / 2057 | 121 / 13 / 944 |
| ell | sub | ours_gpu_tri_comb | 88 / 29 / 2062 | 547 / 41 / 1036 | 619 / 17 / 564 |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 36 / 23 / 2149 | 383 / 45 / 1719 | 844 / 15 / 884 |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 237 / 63 / 1909 | 832 / 90 / 1197 | 1086 / 24 / 781 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 130 / 37 / 1950 | 233 / 30 / 1435 | 497 / 10 / 631 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 638 / 62 / 1256 | 768 / 37 / 670 | 933 / 12 / 547 |

Error of the found answers (tuning and validation; median m, deg; number found):

| front-end | cloud | method | form A | form B | mobile map |
|---|---|---|---|---|---|
| objects | scan | v3_quat_nb_q | - | 0.28, 1.53 (63) | 0.09, 0.49 (481) |
| objects | scan | ours_gpu_tri_comb | 0.20, 1.65 (4) | 0.19, 0.96 (109) | 0.09, 0.48 (336) |
| objects | sub | v3_quat_nb_q | 0.13, 0.52 (26) | 0.22, 0.76 (247) | 0.06, 0.29 (986) |
| objects | sub | ours_gpu_tri_comb | 0.18, 0.83 (82) | 0.16, 0.52 (738) | 0.06, 0.28 (904) |
| ell | scan | v3_quat_nb_q | - | 0.39, 1.94 (17) | 0.12, 0.60 (561) |
| ell | scan | ours_gpu_tri_comb | 0.36, 2.06 (6) | 0.28, 1.10 (236) | 0.10, 0.47 (748) |
| ell | sub | v3_quat_nb_q | 0.17, 1.23 (5) | 0.40, 1.62 (71) | 0.08, 0.41 (925) |
| ell | sub | ours_gpu_tri_comb | 0.27, 1.18 (43) | 0.20, 0.75 (592) | 0.07, 0.34 (827) |
| ss_tsdf@D030 | scan | v3_quat_nb_q | 0.24, 1.62 (3) | 0.19, 0.91 (70) | 0.07, 0.57 (286) |
| ss_tsdf@D030 | scan | ours_gpu_tri_comb | 0.19, 0.95 (13) | 0.18, 1.04 (103) | 0.07, 0.50 (139) |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 0.21, 0.95 (101) | 0.16, 0.68 (519) | 0.05, 0.33 (889) |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 0.21, 0.87 (265) | 0.14, 0.61 (747) | 0.05, 0.32 (538) |

Time per query: the engine needs 0.99-1.91 ms (median per row, tables above); the whole call of the method
(`localize`, query landmarks given) 1.1-2.0 ms. The front-end times are in section 8 and 11.2.

#### TLS map cost per site (Christ Church / Keble College / Observatory Quarter)

| front-end | form | landmarks | views | landmarks.npz (kB) | engine files, quads + triples (MB) | build time (s) |
|---|---|---|---|---|---|---|
| objects | tiles | 652 / 1,238 / 1,880 | 1 / 1 / 1 | 39 / 71 / 107 | 1.0 / 1.4 / 2.6 | 14 / 7 / 12 |
| objects | v5scan | 3,340 / 2,814 / 2,746 | 359 / 217 / 134 | 348 / 297 / 260 | 14.8 / 18.7 / 13.8 | 8 / 5 / 4 |
| objects | v5sub | 3,558 / 3,420 / 3,510 | 359 / 217 / 134 | 372 / 348 / 337 | 16.8 / 22.4 / 19.5 | 24 / 15 / 11 |
| ell | tiles | 2,441 / 2,487 / 3,286 | 1 / 1 / 1 | 139 / 141 / 186 | 3.6 / 3.0 / 4.7 | 17 / 10 / 11 |
| ell | v5scan | 5,646 / 4,342 / 3,131 | 359 / 217 / 134 | 584 / 434 / 294 | 37.1 / 29.7 / 16.5 | 10 / 7 / 4 |
| ell | v5sub | 11,060 / 8,328 / 5,077 | 359 / 217 / 134 | 1042 / 764 / 460 | 77.7 / 56.5 / 29.4 | 27 / 18 / 11 |
| ss_tsdf@D030 | tiles | 1,850 / 1,573 / 2,018 | 1 / 1 / 1 | 106 / 90 / 115 | 3.5 / 2.9 / 3.8 | 5 / 4 / 5 |
| ss_tsdf@D030 | v5scan | 1,076 / 677 / 841 | 359 / 217 / 134 | 149 / 92 / 94 | 4.6 / 3.1 / 4.3 | 27 / 18 / 11 |
| ss_tsdf@D030 | v5sub | 2,046 / 1,377 / 1,660 | 359 / 217 / 134 | 239 / 156 / 168 | 11.2 / 8.2 / 9.8 | 33 / 21 / 14 |

Build time: one process; form A = the detector on every tile (processor; scale space on the graphics processor);
form B = the virtual scans (graphics processor) and the detector on each. Engine files: the map tuples and layouts of
both methods (`data/work/demos/boreas/engine/spires_tls-*`). Form B also needs the viewpoint grid (one file per site).

### 12.3 Reading

1. **Best TLS row: selective scale space, 1 s submaps, triples, form B: 430 of 1,294 found (33%), 0 wrong place,
   0 control answers; validation 317 of 928 (34%), 0 wrong.** On the same queries it finds more than the mobile map
   with the same front-end and method (323 against 270; validation 317 against 268), but less than the best mobile
   row (objects, quads: 481 and 505).
2. **What form B gains over form A** (submaps, triples; tuning / validation): objects 44 / 38 to 440 / 298,
   ellipsoids 34 / 9 to 376 / 216, selective scale space 163 / 102 to 430 / 317. **The scale space on form A is not
   close to form B** (38% and 32% of it), but it is the only front-end that form A does not nearly lose (objects 10%
   and 13%, ellipsoids 9% and 4% of form B). In form A the tuples of the whole cloud mix landmarks that one scan
   cannot see together (other side of a wall, other floor); the misses are then mostly "not in the list".
3. **Form B costs little**: 4-33 s of build time and 3-78 MB of engine files per site against 4-17 s and 1-5 MB for
   form A, plus a viewpoint grid; the engine time per query is the same (1.0-1.9 ms).
4. **Single scans are weak against the TLS** (form B: 13-137 found of 1,294 against 60-348 with the mobile map);
   the 1 s submap is needed.
5. **Indoors the TLS maps find little** on the tuning set (at most 23 of 321, form A, scale space); on the validation
   set the scale space finds 54 of 309 (form B, triples). The mobile map finds 7-120 of 321 indoors.
6. **The decision stays safe**: at most 14 wrong places in a row (ellipsoids, single scans, quads, form B); the
   control against another site gets at most 9 answers of 2,222 queries per row, 0 in 14 of 24 rows.
7. **The triples lose most queries in the decision**: with form B and the scale space, the true place is on top but
   refused in 768 queries (tuning and validation), not in the list in 670.
8. Found answers against the TLS are less precise than against a mobile map (0.13-0.40 m and 0.5-2.1 deg median,
   against 0.05-0.12 m and 0.3-0.6 deg): the TLS landmarks lie 0.4-0.6 m from the query landmarks (section 5.4).

The end-to-end run answers the lead's question; no engine value was changed and nothing was tuned on its results.

## 13. Round 4

Requests of the lead (2026-12-01): (1) the miss counts and the decision rule, (2) a lean variant: landmarks of the
whole TLS cloud, map tuples only from landmarks that can be seen together, (3) edge landmarks of the range image,
measured on the bench only (user's correction: no end-to-end run for the edges). Code: `tls_e2e.py` (`decision`,
`visviews`, `doctables4`, `--patch`), [range_edges.py](../src/ellipse_recog/landmarks/range_edges.py), `tls_bench.py`
(edge detector `edges`), `tls_bench_tables.py --edges`. Tables `e2e/decision_<split>.md`, `e2e/doctables4.md`,
`tables_edges_doc_<split>.md`.

### 13.1 Miss counts and the decision (item 1)

**Correction.** The round-3 counts of the best row (768 / 37 / 670) were the sum of the tuning and the validation
set (2,222 queries, 747 found, 1,475 missed), not of the tuning set alone. Per split:

| split | queries | found | missed | on top, refused | lower in the list | not in the list |
|---|---|---|---|---|---|---|
| tune | 1294 | 430 | 864 | 433 | 17 | 414 |
| val | 928 | 317 | 611 | 335 | 20 | 256 |

Counted (ORACLE, evaluation side; unanswered queries only): "on top, refused" = the first hypothesis of the
decision order (highest count) lies within 2 m (horizontal) of the truth; "lower in the list" = a hypothesis group
within 2 m exists, but not first; "not in the list" = no reported group within 2 m.

**Decision quantities** of the first hypothesis (best row, tuning). True = within 2 m of the truth; other = 2-15 m;
false = beyond 15 m; control = the first hypothesis against the map of another site. The decision (`decide_nfa`)
answers if count >= 3 x the best rival more than 5 m away (ratio) and log10 NFA < -2 (bound):

| first hypothesis | queries | accepted | ratio count / count far: p10 / p50 / p90 | log10 NFA: p10 / p50 / p90 | refused by: ratio only / bound only / both |
|---|---|---|---|---|---|
| true | 863 | 430 | 1.50 / 2.94 / 5.29 | -24.75 / -11.58 / -4.12 | 419 / 0 / 14 |
| other | 30 | 0 | 1.00 / 1.17 / 1.43 | -3.04 / -1.07 / 0.26 | 6 / 0 / 24 |
| false | 397 | 0 | 1.00 / 1.14 / 1.47 | -2.33 / -0.54 / 1.05 | 50 / 0 / 347 |
| control | 1290 | 0 | 1.00 / 1.14 / 1.44 | -1.34 / -0.21 / 1.13 | 33 / 0 / 1257 |
| no group | 8 | 0 | - | - | 0 / 0 / 0 |

The bound never refuses a true first hypothesis; the ratio rule refuses 433 of them (419 alone): their ratio has
a median of 2.94 (just below 3), while false and control first hypotheses stay at 1.47 or less (90th percentile)
and are refused by both rules. The true places are not separated from the false ones by the bound alone (log10 NFA of
false first hypotheses: p10 -2.33).

**Existing decision settings, offline** (the stored inputs of the decision; exact for the decision, the class of the
answer from the first hypothesis' horizontal distance). `nfa_ratio` and `nfa_eps` are options of
core/decision.py but the kernel method calls it with the defaults; the `line` rule (count >= accept_count +
accept_slope x query landmarks) is an option of the method (`engine.decision`):

| existing setting (offline) | accepted, first hypothesis within 2 m / 2-15 m / beyond 15 m | control answers |
|---|---|---|
| nfa_ratio 3, nfa_eps 0.01 | 430 / 0 / 0 | 0 |
| nfa_ratio 2.5, nfa_eps 0.01 | 543 / 0 / 0 | 1 |
| nfa_ratio 2, nfa_eps 0.01 | 671 / 0 / 3 | 2 |
| nfa_ratio 1.5, nfa_eps 0.01 | 776 / 0 / 13 | 11 |
| nfa_ratio 3, nfa_eps 0.1 | 430 / 0 / 0 | 0 |
| nfa_ratio 3, nfa_eps 1 | 430 / 0 / 0 | 0 |
| nfa_ratio 2, nfa_eps 0.1 | 672 / 0 / 4 | 3 |
| nfa_ratio 2, nfa_eps 1 | 672 / 0 / 6 | 4 |
| nfa_ratio 1.5, nfa_eps 1 | 781 / 2 / 32 | 101 |
| nfa_ratio 1.2, nfa_eps 1 | 842 / 12 / 112 | 344 |
| line: accept_count 24, slope 0.13 | 329 / 0 / 0 | 0 |
| line: accept_count 20, slope 0.13 | 422 / 0 / 0 | 0 |
| line: accept_count 16, slope 0.13 | 549 / 0 / 0 | 0 |
| line: accept_count 12, slope 0.13 | 701 / 0 / 7 | 0 |
| line: accept_count 8, slope 0.13 | 822 / 1 / 29 | 6 |

On the tuning set the loosest setting with 0 wrong places and 0 control answers is the line rule with accept_count
16 (accept_slope 0.13, the triples' value): 549 found against 430 (+119). Run with the engine (`--patch`), tuning,
then validation once:

| split | decision | found / near / wrong place | control answers |
|---|---|---|---|
| tune | nfa (reference) | 430 / 0 / 0 | 0 of 1294 |
| tune | line, accept_count 16, slope 0.13 | 549 / 0 / 0 | 0 of 1294 |
| val | nfa (reference) | 317 / 0 / 0 | 0 of 928 |
| val | line, accept_count 16, slope 0.13 | 453 / 0 / 6 | 0 of 928 |

**Reading.** The line rule with accept_count 16 gives +119 on tuning (0 wrong) but **6 wrong places on validation**
(+136 found). The reference decision (ratio 3) has 0 wrong places on both sets. No existing setting is safe on both;
the reference stays.

### 13.2 Lean variant: whole-cloud landmarks, views by visibility (item 2)

Map landmarks of form A (the detector on the whole TLS cloud, no virtual scan). Views by common visibility from the
viewpoints of the 5 m grid: a landmark belongs to the view of a viewpoint if the segment between them is free in an
occupancy grid of the TLS cloud (0.25 m voxels, graphics processor), within 60 m; the last part of the segment
(half the landmark size, 0.5-2 m) is not tested (the landmark sits on or in its object). The engine forms its tuples
inside the views (its existing view rule): no engine option, no new map-builder option.

Submaps, found / near / wrong place:

| front-end | method | tuning: A | V | B | validation: A | V | B | control answers of V (both splits) |
|---|---|---|---|---|---|---|---|---|
| objects | v3_quat_nb_q | 18 / 0 / 2 | 5 / 0 / 2 | 150 / 2 / 0 | 8 / 0 / 2 | 6 / 2 / 1 | 97 / 3 / 0 | 1 of 2222 |
| objects | ours_gpu_tri_comb | 44 / 0 / 0 | 42 / 0 / 0 | 440 / 1 / 0 | 38 / 0 / 0 | 32 / 0 / 0 | 298 / 0 / 0 | 0 of 2222 |
| ell | v3_quat_nb_q | 3 / 0 / 0 | 13 / 1 / 0 | 44 / 8 / 2 | 2 / 0 / 1 | 19 / 0 / 0 | 27 / 5 / 3 | 0 of 2222 |
| ell | ours_gpu_tri_comb | 34 / 0 / 0 | 109 / 1 / 0 | 376 / 2 / 0 | 9 / 0 / 0 | 58 / 1 / 0 | 216 / 4 / 0 | 0 of 2222 |
| ss_tsdf@D030 | v3_quat_nb_q | 59 / 0 / 1 | 63 / 1 / 2 | 310 / 0 / 0 | 42 / 0 / 3 | 47 / 0 / 1 | 209 / 3 / 2 | 0 of 2222 |
| ss_tsdf@D030 | ours_gpu_tri_comb | 163 / 0 / 0 | 157 / 1 / 0 | 430 / 0 / 0 | 102 / 1 / 0 | 118 / 1 / 1 | 317 / 0 / 0 | 0 of 2222 |

Triples by environment, found:

| front-end | split | indoor A / V / B | outdoor A / V / B |
|---|---|---|---|
| objects | tune | 0 / 0 / 3 | 44 / 42 / 437 |
| objects | val | 4 / 9 / 23 | 34 / 23 / 275 |
| ell | tune | 0 / 0 / 0 | 34 / 109 / 376 |
| ell | val | 0 / 1 / 4 | 9 / 57 / 212 |
| ss_tsdf@D030 | tune | 23 / 5 / 4 | 140 / 152 / 426 |
| ss_tsdf@D030 | val | 25 / 25 / 54 | 77 / 93 / 263 |

Build of form V per site (graphics processor):

| site | front-end | landmarks | seen from a viewpoint | landmarks per view (median) | grid build s | visibility s | grid MB |
|---|---|---|---|---|---|---|---|
| christ-church | objects | 652 | 538 | 14 | 0.37 | 0.15 | 414 |
| christ-church | ell | 2441 | 2201 | 192 | 0.37 | 0.07 | 414 |
| christ-church | ss_tsdf@D030 | 1850 | 1692 | 78 | 0.37 | 0.06 | 414 |
| keble-college | objects | 1238 | 715 | 15 | 0.16 | 0.04 | 452 |
| keble-college | ell | 2487 | 1714 | 185 | 0.16 | 0.04 | 452 |
| keble-college | ss_tsdf@D030 | 1573 | 1147 | 161 | 0.16 | 0.04 | 452 |
| observatory-quarter | objects | 1880 | 1237 | 30 | 0.17 | 0.03 | 743 |
| observatory-quarter | ell | 3286 | 2486 | 144 | 0.17 | 0.03 | 743 |
| observatory-quarter | ss_tsdf@D030 | 2018 | 1607 | 96 | 0.17 | 0.02 | 743 |

**Reading.** Visibility views are cheap (grid 0.16-0.37 s, visibility 0.02-0.15 s per site and front-end) but help
only the ellipsoids (triples 34 to 109 tuning, 9 to 58 validation); for the objects and the scale space form V
equals form A (42 / 44, 157 / 163 on tuning). The visibility of the tuple members is not what limits form A: the
landmarks detected on the whole cloud are. Form B (the detector on virtual scans, 4-33 s per site) stays far ahead
(376-440 on tuning).

### 13.3 Edges of the range image (item 3; bench only)

Detector [range_edges.py](../src/ellipse_recog/landmarks/range_edges.py) (module docstring): range image per scan
(rows = the 64 rings of the Hesai, 1,200 azimuth columns; virtual scans: the 64 beam rows of the QT64 pattern);
occlusion edges = range jumps between ring neighbours or between rows (more than 0.5 m + 10% of the nearer range),
FOREGROUND point only; curvature edges = LOAM curvature along the ring (5 points on each side, divided by the range;
threshold 0.01, about a 90 deg crease at 10 m); edge points linked over neighbouring cells (3D distance 0.3 m + 2% of
the range) into components; a line component (at least 4 points, 0.5 m) is a segment; near-vertical (within 20 deg)
gives its horizontal position at the ground height, other segments their mean point; submaps: the segments of the 11
scans merged (0.5 m). Time (smoke test of 5 queries, one processor thread, shared machine): 10-20 ms per scan,
0.12-0.22 s per 1 s submap. The direction of
each segment is stored with the landmark (not evaluated here).

Maps: the TLS virtual scans of the 5 m grid (the same detector on the virtual range images: the direct TLS route),
the mobile map of round 1. A whole-cloud equivalent of the curvature edges (crease points from local normals) was
not built; the line class of the ellipsoids (section 5) is the nearest measured equivalent.

Curvature threshold (near-vertical curvature edges, tuning; found % / chance % / ratio at 1 m):

| threshold | cloud | landmarks per query | TLS virtual 5 m | mobile map |
|---|---|---|---|---|
| 0.005 | scan | 12 | 61.7 / 5.5 / 11.3 | 63.6 / 5.7 / 11.1 |
| 0.005 | sub | 33 | 71.7 / 7.6 / 9.4 | 67.2 / 8.5 / 7.9 |
| 0.01 | scan | 23 | 69.9 / 7.0 / 10.0 | 72.3 / 7.9 / 9.1 |
| 0.01 | sub | 40 | 76.7 / 9.2 / 8.4 | 70.3 / 10.2 / 6.9 |
| 0.02 | scan | 26 | 69.9 / 6.9 / 10.1 | 69.4 / 8.0 / 8.7 |
| 0.02 | sub | 36 | 72.1 / 8.5 / 8.4 | 68.8 / 10.4 / 6.6 |

Edges with the threshold 0.01, tuning (found % / chance % / ratio; error = median distance of the matched within 1 m):

| part | cloud | landmarks per query | TLS virtual 5 m: 0.5 m | 1 m | 2 m | error (m) | TLS virtual 1 m, indoor | outdoor | mobile map 1 m | error (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| occlusion, near-vertical | scan | 12 | 52.4 / 2.0 / 25.7 | 66.6 / 7.5 / 8.9 | 76.5 / 20.5 / 3.7 | 0.31 | 36.2 / 5.2 / 7.0 | 77.1 / 8.2 / 9.4 | 66.2 / 6.1 / 10.9 | 0.26 |
| occlusion, near-vertical | sub | 24 | 49.3 / 2.8 / 17.8 | 63.7 / 9.8 / 6.5 | 74.9 / 24.8 / 3.0 | 0.32 | 29.5 / 5.4 / 5.5 | 76.0 / 11.4 / 6.7 | 63.4 / 9.4 / 6.8 | 0.25 |
| curvature, near-vertical | scan | 23 | 54.6 / 2.2 / 25.1 | 69.9 / 7.0 / 10.0 | 77.1 / 17.5 / 4.4 | 0.35 | 14.2 / 2.6 / 5.6 | 93.3 / 8.8 / 10.6 | 72.3 / 7.9 / 9.1 | 0.28 |
| curvature, near-vertical | sub | 40 | 57.2 / 2.7 / 20.9 | 76.7 / 9.2 / 8.4 | 84.2 / 22.8 / 3.7 | 0.37 | 32.8 / 5.5 / 6.0 | 93.7 / 10.6 / 8.8 | 70.3 / 10.2 / 6.9 | 0.29 |
| both near-vertical | scan | 36 | 61.3 / 3.1 / 20.0 | 74.7 / 9.7 / 7.7 | 81.8 / 23.9 / 3.4 | 0.32 | 29.1 / 5.3 / 5.5 | 92.6 / 11.4 / 8.1 | 71.8 / 10.4 / 6.9 | 0.28 |
| both near-vertical | sub | 64 | 60.0 / 3.8 / 15.8 | 77.0 / 12.6 / 6.1 | 85.1 / 29.8 / 2.9 | 0.35 | 37.8 / 8.0 / 4.7 | 91.8 / 14.3 / 6.4 | 69.0 / 13.2 / 5.2 | 0.28 |
| occlusion, other | scan | 45 | 32.6 / 6.1 / 5.4 | 64.2 / 22.2 / 2.9 | 89.8 / 50.3 / 1.8 | 0.49 | 35.7 / 7.3 / 4.9 | 69.6 / 25.1 / 2.8 | 59.7 / 17.8 / 3.3 | 0.38 |
| occlusion, other | sub | 216 | 49.3 / 12.4 / 4.0 | 84.5 / 33.9 / 2.5 | 96.8 / 58.5 / 1.7 | 0.45 | 65.3 / 15.6 / 4.2 | 87.1 / 36.4 / 2.4 | 62.5 / 22.2 / 2.8 | 0.32 |
| curvature, other | scan | 34 | 17.3 / 1.8 / 9.8 | 44.5 / 9.2 / 4.8 | 74.0 / 30.4 / 2.4 | 0.59 | 12.0 / 4.8 / 2.5 | 54.7 / 10.6 / 5.1 | 62.6 / 12.0 / 5.2 | 0.37 |
| curvature, other | sub | 167 | 38.5 / 4.8 / 8.1 | 72.7 / 18.7 / 3.9 | 91.7 / 43.7 / 2.1 | 0.48 | 36.3 / 10.4 / 3.5 | 84.2 / 21.3 / 4.0 | 66.4 / 15.1 / 4.4 | 0.32 |
| all edges | scan | 118 | 45.3 / 9.3 / 4.9 | 74.7 / 31.2 / 2.4 | 93.3 / 59.9 / 1.6 | 0.43 | 40.8 / 14.5 / 2.8 | 84.4 / 36.0 / 2.3 | 66.9 / 24.0 / 2.8 | 0.33 |
| all edges | sub | 465 | 58.2 / 15.9 / 3.7 | 89.3 / 39.7 / 2.2 | 98.3 / 63.2 / 1.6 | 0.41 | 66.2 / 22.4 / 3.0 | 94.6 / 43.7 / 2.2 | 66.6 / 25.9 / 2.6 | 0.32 |

Validation (run once, threshold 0.01):

| part | cloud | landmarks per query | TLS virtual 5 m: 0.5 m | 1 m | 2 m | error (m) | TLS virtual 1 m, indoor | outdoor | mobile map 1 m | error (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| occlusion, near-vertical | scan | 13 | 53.0 / 3.5 / 15.3 | 71.7 / 12.0 / 6.0 | 84.5 / 31.7 / 2.7 | 0.34 | 68.3 / 14.9 / 4.6 | 74.9 / 9.3 / 8.1 | 62.9 / 7.6 / 8.2 | 0.22 |
| occlusion, near-vertical | sub | 26 | 52.8 / 4.9 / 10.8 | 71.9 / 15.7 / 4.6 | 85.2 / 36.8 / 2.3 | 0.34 | 68.3 / 19.4 / 3.5 | 75.0 / 12.4 / 6.0 | 68.5 / 13.4 / 5.1 | 0.23 |
| curvature, near-vertical | scan | 21 | 53.9 / 2.9 / 18.8 | 73.5 / 9.5 / 7.7 | 84.3 / 24.9 / 3.4 | 0.36 | 46.6 / 10.4 / 4.5 | 92.0 / 8.9 / 10.4 | 73.4 / 8.3 / 8.9 | 0.27 |
| curvature, near-vertical | sub | 39 | 58.4 / 4.1 / 14.1 | 81.3 / 13.1 / 6.2 | 90.2 / 31.4 / 2.9 | 0.38 | 62.9 / 17.0 / 3.7 | 92.6 / 10.8 / 8.6 | 75.9 / 11.0 / 6.9 | 0.27 |
| both near-vertical | scan | 36 | 63.0 / 4.8 / 13.0 | 81.2 / 14.9 / 5.4 | 89.8 / 35.5 / 2.5 | 0.34 | 68.5 / 18.5 / 3.7 | 91.1 / 12.2 / 7.5 | 70.0 / 10.8 / 6.5 | 0.26 |
| both near-vertical | sub | 65 | 63.4 / 6.3 / 10.0 | 83.5 / 18.9 / 4.4 | 92.0 / 41.0 / 2.2 | 0.35 | 73.4 / 24.5 / 3.0 | 90.7 / 15.0 / 6.1 | 73.6 / 16.1 / 4.6 | 0.26 |
| occlusion, other | scan | 41 | 32.1 / 6.6 / 4.9 | 62.6 / 24.2 / 2.6 | 88.4 / 52.8 / 1.7 | 0.49 | 41.0 / 9.9 / 4.1 | 69.0 / 28.3 / 2.4 | 83.2 / 33.3 / 2.5 | 0.36 |
| occlusion, other | sub | 187 | 48.9 / 13.4 / 3.7 | 83.4 / 36.8 / 2.3 | 96.6 / 61.9 / 1.6 | 0.44 | 68.4 / 18.8 / 3.6 | 87.0 / 41.1 / 2.1 | 89.0 / 41.3 / 2.2 | 0.31 |
| curvature, other | scan | 33 | 16.6 / 1.9 / 8.8 | 41.8 / 9.2 / 4.5 | 70.6 / 29.7 / 2.4 | 0.58 | 19.2 / 5.5 / 3.5 | 53.3 / 11.1 / 4.8 | 69.6 / 14.0 / 5.0 | 0.36 |
| curvature, other | sub | 165 | 37.4 / 5.4 / 6.9 | 71.5 / 19.9 / 3.6 | 91.4 / 45.3 / 2.0 | 0.48 | 49.8 / 15.0 / 3.3 | 82.4 / 22.4 / 3.7 | 79.8 / 22.9 / 3.5 | 0.31 |
| all edges | scan | 116 | 45.8 / 10.0 / 4.6 | 76.0 / 33.2 / 2.3 | 94.3 / 62.4 / 1.5 | 0.43 | 61.2 / 22.8 / 2.7 | 83.4 / 38.4 / 2.2 | 77.8 / 35.0 / 2.2 | 0.32 |
| all edges | sub | 461 | 58.4 / 17.1 / 3.4 | 89.9 / 42.8 / 2.1 | 98.5 / 66.4 / 1.5 | 0.41 | 79.0 / 31.6 / 2.5 | 94.1 / 47.2 / 2.0 | 84.3 / 40.6 / 2.1 | 0.31 |

**Reading.**
- **Near-vertical edges are found again across the sensors.** Curvature edges on single scans: 69.9% within 1 m of a
  TLS virtual-scan landmark at 7.0% chance (ratio 10.0, 23 per scan; validation 73.5% / 9.5% / 7.7); outdoors
  93.3% / 8.8% / 10.6 (validation 92.0% / 8.9% / 10.4). At 0.5 m: 54.6% at 2.2% (ratio 25). Occlusion edges
  (foreground side): 66.6% / 7.5% / 8.9 (12 per scan). Position error of the matched 0.31-0.38 m (TLS), 0.22-0.29 m
  (mobile).
- Against the TLS they do as well as against the mobile map (curvature, single scans: 69.9% / 10.0 against 72.3% /
  9.1).
- **Indoors they are weak against the TLS** on the tuning set (curvature 14.2% on single scans, the Christ Church
  hall), better on the validation set (46.6%).
- Other (non-vertical) edges are numerous but not selective: ratio 2.1-4.8 at 1 m.
- By the bench numbers the near-vertical edges are the best found-again landmark so far (single scans: about 70% at a
  ratio of about 10, against 39-59% for the round-2 detectors at ratios 6.2-11.3). The end-to-end run was not made
  (user's correction).

**Livox-type sensor (non-repetitive pattern), from the data format.** The MCD NTU Mid-70 bags hold the Livox scans
without rings: one prism-scanned beam traces a rosette, so a ring neighbour does not exist, but the points of one
petal arrive in time order and are spatial neighbours along it (as Livox-LOAM uses). The same detector would run on
a range image made by projecting the points of 0.1-1 s into a fixed angular grid (the method of the virtual scans:
nearest point per cell; the Mid-70 fills its 70 deg field of view more densely with time); occlusion and curvature
edges then come from neighbours in the image (or along the petal in time order), and the linking and the landmark
rule stay the same.

## 14. Round 5: end-to-end with the near-vertical edges

Request of the lead (2026-12-01): the protocol of round 3 with the near-vertical edges of round 4. Front-ends:
near-vertical curvature edges (`edges:curv`), near-vertical occlusion edges (`edges:occv`), both (`edges:vert`), and
one combined front-end: curvature edges and the selective scale space as two landmark types in one map and one query
(`comb:curv+ss`). The combination uses the existing type handling: `Landmarks.tag` (0 scale space, 1 edges), the map
builder merges each type on its own (as for objects and corners in docs/spires_e2e.md) and the matching treats both
types alike (tag weight 1); no new matching logic. Maps: the TLS virtual scans of the 5 m grid (virtual scans for
single-scan queries, virtual 1 s submaps for submap queries), the mobile map as reference, the virtual-scan map of
another site as control. Engine and methods unchanged (configs/spires/e2e.toml: `v3_quat_nb_q`, `ours_gpu_tri_comb`).

- **No tolerance changed.** The bench error of the matched edges (0.31-0.38 m against the TLS, section 13.3) is
  below that of the round-3 front-ends (0.40-0.56 m), and the hash and verification radii (0.8 m) and the fit radius
  (0.5 m) were kept for them.
- **The line direction is not used.** The kernel method has no attribute or feature check of landmark pairs (the
  `feat` verification of core/types.py is not in the kernel path), and near-vertical segments differ by at most
  20 deg in direction.
- Queries, found / near / wrong place, control and misses as in round 3, misses per split as corrected in round 4.
  Results `e2e/<split>/<front-end>_<cloud>_<form>_<method>.jsonl`; tables `e2e/doctables5.md` (`tls_e2e.py
  doctables5`).

TLS virtual scans, with the best rows of round 3 (submaps) beside them:

| front-end | cloud | method | tuning, all | indoor | outdoor | validation, all | indoor | outdoor | control answers (tuning + validation) | engine ms |
|---|---|---|---|---|---|---|---|---|---|---|
| edges:curv | scan | v3_quat_nb_q | 8 / 2 / 6 (1294) | 0 / 1 / 3 | 8 / 1 / 3 | 4 / 1 / 3 (928) | 0 / 1 / 0 | 4 / 0 / 3 | 7 of 2222 | 1.58 |
| edges:curv | scan | ours_gpu_tri_comb | 2 / 0 / 0 (1294) | 0 / 0 / 0 | 2 / 0 / 0 | 1 / 0 / 0 (928) | 0 / 0 / 0 | 1 / 0 / 0 | 1 of 2222 | 1.32 |
| edges:curv | sub | v3_quat_nb_q | 53 / 2 / 19 (1294) | 0 / 2 / 6 | 53 / 0 / 13 | 38 / 4 / 6 (928) | 5 / 1 / 4 | 33 / 3 / 2 | 25 of 2222 | 1.95 |
| edges:curv | sub | ours_gpu_tri_comb | 6 / 0 / 0 (1294) | 0 / 0 / 0 | 6 / 0 / 0 | 7 / 0 / 0 (928) | 0 / 0 / 0 | 7 / 0 / 0 | 0 of 2222 | 4.02 |
| edges:occv | scan | v3_quat_nb_q | 1 / 1 / 0 (1294) | 0 / 0 / 0 | 1 / 1 / 0 | 6 / 1 / 1 (928) | 6 / 1 / 1 | 0 / 0 / 0 | 2 of 2222 | 1.44 |
| edges:occv | scan | ours_gpu_tri_comb | 0 / 0 / 0 (1294) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 (928) | 0 / 0 / 0 | 0 / 0 / 0 | 0 of 2222 | 1.08 |
| edges:occv | sub | v3_quat_nb_q | 24 / 0 / 1 (1294) | 1 / 0 / 1 | 23 / 0 / 0 | 14 / 4 / 1 (928) | 7 / 3 / 0 | 7 / 1 / 1 | 8 of 2222 | 1.52 |
| edges:occv | sub | ours_gpu_tri_comb | 9 / 0 / 0 (1294) | 0 / 0 / 0 | 9 / 0 / 0 | 5 / 0 / 0 (928) | 1 / 0 / 0 | 4 / 0 / 0 | 0 of 2222 | 1.40 |
| edges:vert | scan | v3_quat_nb_q | 44 / 2 / 1 (1294) | 0 / 0 / 0 | 44 / 2 / 1 | 25 / 6 / 0 (928) | 6 / 5 / 0 | 19 / 1 / 0 | 8 of 2222 | 1.69 |
| edges:vert | scan | ours_gpu_tri_comb | 10 / 0 / 0 (1294) | 1 / 0 / 0 | 9 / 0 / 0 | 7 / 0 / 0 (928) | 2 / 0 / 0 | 5 / 0 / 0 | 0 of 2222 | 1.70 |
| edges:vert | sub | v3_quat_nb_q | 118 / 8 / 5 (1294) | 3 / 2 / 0 | 115 / 6 / 5 | 87 / 6 / 7 (928) | 14 / 4 / 3 | 73 / 2 / 4 | 7 of 2222 | 2.12 |
| edges:vert | sub | ours_gpu_tri_comb | 16 / 0 / 1 (1294) | 1 / 0 / 0 | 15 / 0 / 1 | 7 / 0 / 0 (928) | 3 / 0 / 0 | 4 / 0 / 0 | 0 of 2222 | 5.69 |
| comb:curv+ss | scan | v3_quat_nb_q | 132 / 3 / 1 (1294) | 1 / 0 / 0 | 131 / 3 / 1 | 83 / 3 / 4 (928) | 23 / 3 / 1 | 60 / 0 / 3 | 2 of 2222 | 1.58 |
| comb:curv+ss | scan | ours_gpu_tri_comb | 58 / 0 / 0 (1294) | 2 / 0 / 0 | 56 / 0 / 0 | 54 / 0 / 0 (928) | 14 / 0 / 0 | 40 / 0 / 0 | 0 of 2222 | 1.34 |
| comb:curv+ss | sub | v3_quat_nb_q | 325 / 6 / 3 (1294) | 5 / 0 / 1 | 320 / 6 / 2 | 240 / 3 / 2 (928) | 47 / 1 / 1 | 193 / 2 / 1 | 11 of 2222 | 2.21 |
| comb:curv+ss | sub | ours_gpu_tri_comb | 235 / 0 / 2 (1294) | 3 / 0 / 2 | 232 / 0 / 0 | 206 / 1 / 0 (928) | 44 / 1 / 0 | 162 / 0 / 0 | 1 of 2222 | 1.79 |
| ss_tsdf@D030 (round 3) | sub | v3_quat_nb_q | 310 / 0 / 0 (1294) | 2 / 0 / 0 | 308 / 0 / 0 | 209 / 3 / 2 (928) | 35 / 1 / 2 | 174 / 2 / 0 | 0 of 2222 | 1.63 |
| ss_tsdf@D030 (round 3) | sub | ours_gpu_tri_comb | 430 / 0 / 0 (1294) | 4 / 0 / 0 | 426 / 0 / 0 | 317 / 0 / 0 (928) | 54 / 0 / 0 | 263 / 0 / 0 | 0 of 2222 | 1.25 |
| objects (round 3) | sub | v3_quat_nb_q | 150 / 2 / 0 (1294) | 1 / 0 / 0 | 149 / 2 / 0 | 97 / 3 / 0 (928) | 15 / 1 / 0 | 82 / 2 / 0 | 1 of 2222 | 1.47 |
| objects (round 3) | sub | ours_gpu_tri_comb | 440 / 1 / 0 (1294) | 3 / 0 / 0 | 437 / 1 / 0 | 298 / 0 / 0 (928) | 23 / 0 / 0 | 275 / 0 / 0 | 0 of 2222 | 1.19 |

The same queries against the mobile map (found: TLS virtual scans / mobile map):

| front-end | cloud | method | tuning | validation |
|---|---|---|---|---|
| edges:curv | scan | v3_quat_nb_q | 8 / 38 | 4 / 27 |
| edges:curv | scan | ours_gpu_tri_comb | 2 / 10 | 1 / 1 |
| edges:curv | sub | v3_quat_nb_q | 48 / 91 | 38 / 73 |
| edges:curv | sub | ours_gpu_tri_comb | 4 / 12 | 7 / 13 |
| edges:occv | scan | v3_quat_nb_q | 1 / 30 | 6 / 36 |
| edges:occv | scan | ours_gpu_tri_comb | 0 / 14 | 0 / 9 |
| edges:occv | sub | v3_quat_nb_q | 20 / 119 | 14 / 109 |
| edges:occv | sub | ours_gpu_tri_comb | 8 / 9 | 5 / 10 |
| edges:vert | scan | v3_quat_nb_q | 44 / 81 | 25 / 95 |
| edges:vert | scan | ours_gpu_tri_comb | 10 / 15 | 7 / 10 |
| edges:vert | sub | v3_quat_nb_q | 109 / 157 | 87 / 162 |
| edges:vert | sub | ours_gpu_tri_comb | 13 / 15 | 7 / 10 |
| comb:curv+ss | scan | v3_quat_nb_q | 120 / 235 | 83 / 241 |
| comb:curv+ss | scan | ours_gpu_tri_comb | 40 / 55 | 54 / 65 |
| comb:curv+ss | sub | v3_quat_nb_q | 271 / 311 | 240 / 360 |
| comb:curv+ss | sub | ours_gpu_tri_comb | 146 / 117 | 206 / 161 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 252 / 438 | 209 / 451 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 323 / 270 | 317 / 268 |
| objects | sub | v3_quat_nb_q | 129 / 481 | 97 / 505 |
| objects | sub | ours_gpu_tri_comb | 362 / 449 | 298 / 455 |

Misses per split (unanswered queries; true place on top but refused / lower in the list / not in the list):

| front-end | cloud | method | tuning | validation |
|---|---|---|---|---|
| edges:curv | scan | v3_quat_nb_q | 133 / 47 / 1098 | 95 / 26 / 799 |
| edges:curv | scan | ours_gpu_tri_comb | 376 / 46 / 870 | 247 / 40 / 640 |
| edges:curv | sub | v3_quat_nb_q | 229 / 36 / 955 | 138 / 32 / 710 |
| edges:curv | sub | ours_gpu_tri_comb | 635 / 51 / 602 | 436 / 32 / 453 |
| edges:occv | scan | v3_quat_nb_q | 128 / 37 / 1127 | 93 / 21 / 806 |
| edges:occv | scan | ours_gpu_tri_comb | 352 / 59 / 883 | 256 / 34 / 638 |
| edges:occv | sub | v3_quat_nb_q | 229 / 30 / 1010 | 159 / 26 / 724 |
| edges:occv | sub | ours_gpu_tri_comb | 570 / 50 / 665 | 444 / 25 / 454 |
| edges:vert | scan | v3_quat_nb_q | 231 / 31 / 985 | 144 / 30 / 723 |
| edges:vert | scan | ours_gpu_tri_comb | 630 / 46 / 608 | 444 / 24 / 453 |
| edges:vert | sub | v3_quat_nb_q | 314 / 28 / 821 | 211 / 24 / 593 |
| edges:vert | sub | ours_gpu_tri_comb | 779 / 33 / 465 | 584 / 15 / 322 |
| comb:curv+ss | scan | v3_quat_nb_q | 216 / 49 / 893 | 149 / 30 / 659 |
| comb:curv+ss | scan | ours_gpu_tri_comb | 624 / 38 / 574 | 425 / 37 / 412 |
| comb:curv+ss | sub | v3_quat_nb_q | 191 / 23 / 746 | 130 / 12 / 541 |
| comb:curv+ss | sub | ours_gpu_tri_comb | 629 / 18 / 410 | 416 / 16 / 289 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 125 / 18 / 841 | 108 / 12 / 594 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 433 / 17 / 414 | 335 / 20 / 256 |
| objects | sub | v3_quat_nb_q | 107 / 20 / 1015 | 72 / 6 / 750 |
| objects | sub | ours_gpu_tri_comb | 227 / 21 / 605 | 195 / 19 / 416 |

Error of the found answers and landmarks per query:

| front-end | cloud | method | error | landmarks per query |
|---|---|---|---|---|
| edges:curv | scan | v3_quat_nb_q | 0.34, 1.10 (12) | 22 |
| edges:curv | scan | ours_gpu_tri_comb | 0.22, 0.60 (3) | 22 |
| edges:curv | sub | v3_quat_nb_q | 0.29, 0.63 (91) | 40 |
| edges:curv | sub | ours_gpu_tri_comb | 0.35, 0.70 (13) | 40 |
| edges:occv | scan | v3_quat_nb_q | 0.17, 0.69 (7) | 12 |
| edges:occv | scan | ours_gpu_tri_comb | - | 12 |
| edges:occv | sub | v3_quat_nb_q | 0.18, 0.61 (38) | 25 |
| edges:occv | sub | ours_gpu_tri_comb | 0.17, 0.46 (14) | 25 |
| edges:vert | scan | v3_quat_nb_q | 0.17, 0.62 (69) | 36 |
| edges:vert | scan | ours_gpu_tri_comb | 0.17, 0.67 (17) | 36 |
| edges:vert | sub | v3_quat_nb_q | 0.23, 0.60 (205) | 64 |
| edges:vert | sub | ours_gpu_tri_comb | 0.22, 0.52 (23) | 64 |
| comb:curv+ss | scan | v3_quat_nb_q | 0.19, 0.80 (215) | 41 |
| comb:curv+ss | scan | ours_gpu_tri_comb | 0.14, 0.55 (112) | 41 |
| comb:curv+ss | sub | v3_quat_nb_q | 0.19, 0.55 (565) | 103 |
| comb:curv+ss | sub | ours_gpu_tri_comb | 0.16, 0.50 (441) | 103 |
| ss_tsdf@D030 | sub | v3_quat_nb_q | 0.16, 0.68 (519) | 61 |
| ss_tsdf@D030 | sub | ours_gpu_tri_comb | 0.14, 0.61 (747) | 61 |
| objects | sub | v3_quat_nb_q | 0.22, 0.76 (247) | 47 |
| objects | sub | ours_gpu_tri_comb | 0.16, 0.52 (738) | 47 |

Map size per site:

| front-end | map | landmarks | engine files (MB) |
|---|---|---|---|
| edges:curv | v5scan | 1,054 / 834 / 629 | 4.7 / 4.7 / 2.5 |
| edges:curv | v5sub | 1,949 / 1,226 / 1,206 | 11.2 / 8.3 / 5.5 |
| edges:occv | v5scan | 922 / 508 / 803 | 3.4 / 1.6 / 3.2 |
| edges:occv | v5sub | 1,521 / 809 / 1,330 | 5.7 / 3.1 / 5.5 |
| edges:vert | v5scan | 1,697 / 1,086 / 1,230 | 7.9 / 6.0 / 5.4 |
| edges:vert | v5sub | 2,716 / 1,588 / 1,987 | 13.8 / 9.7 / 8.7 |
| comb:curv+ss | v5scan | 2,130 / 1,511 / 1,470 | 10.9 / 8.7 / 7.4 |
| comb:curv+ss | v5sub | 3,995 / 2,603 / 2,866 | 23.3 / 16.7 / 15.4 |

**Reading.**
1. **The edges alone localise poorly although the bench found them again well.** Best edge row: both near-vertical
   kinds, submaps, quads: 118 of 1,294 found on tuning with 5 wrong places, 87 of 928 on validation with 7 wrong
   (against 310 / 209 with 0 / 2 wrong for the selective scale space, and 440 / 298 with 0 wrong for objects with
   triples). With triples the edges find 0-16. The curvature edges alone give up to 19 wrong places and 25 control
   answers in a row (submaps, quads): the decision is no longer safe with them.
2. **The true place is often on top but refused** (triples, submaps, both kinds: 779 of 1,277 missed queries on
   tuning). A near-vertical edge gives its position at the ground height: the edges of a site lie near one surface
   and many along straight facades (collinear, repeated window and door edges), so tuples of edges are flat and
   repeat along a facade; true and false places get similar counts. The bench measures single landmarks; it does not
   see this.
3. **Combined with the scale space** (two types in one map, quads, submaps): 325 of 1,294 (+15 on the scale space
   alone) and 240 of 928 (+31), but 3 and 2 wrong places and 11 control answers in 2,222 (scale space alone: 0, 2 and
   0). With triples the combination loses (235 against 430; 206 against 317).
4. The best TLS rows stay those of round 3: the selective scale space and the objects on the TLS virtual scans with
   triples (430 / 317 and 440 / 298 found, 0 wrong places on tuning and validation).
5. Time: 1.1-5.7 ms per query (engine, median); the slowest rows are edges on submaps with triples (4.0 and 5.7
   ms).

## 15. Round 6: two-view agreement and rolling-window vote

### 15.0 Frozen values (written on 2026-12-01 after the tuning runs, before the validation run)

Chosen on the 1,294 tuning queries only (TLS virtual-scan map, triples `ours_gpu_tri_comb`, both front-ends):

- **Part A (two-view agreement): gap 20 m** (the partner is the latest earlier view at a straight-line odometry
  distance of 20-25 m); agreement within 2 m + 2% of the motion and 5 deg (the declared values of the existing rule,
  `limits/scanpair.agree`). Reason: the fewest wrong places (scale space, submaps: 4; objects, submaps: 0) and at most
  1 control answer; shorter gaps give more wrong places and control answers.
- **Part B (rolling-window vote): 1 s submaps, L = 40 m, N = 4 views.** Reason: the most found answers with 0 wrong
  places and 0 control answers for both front-ends on tuning (scale space 700 / 11 / 0, objects 652 / 3 / 0;
  116 queries without a full horizon).
- Relative motion: the walk odometry (scan-to-scan GICP of the 1 s submaps over the whole sequence); no ground truth.


### 15.1 Set-up

Request of the lead (user approval of 2026-12-01): accept correct first hypotheses that the ratio rule refuses, with
two causal rules that use the walk. Map: the TLS virtual scans of the 5 m grid; front-ends: the selective scale
space (`ss_tsdf@D030`) and the objects; method: the triples `ours_gpu_tri_comb` (configs/spires/e2e.toml, unchanged).
Single views as in round 3: single scans and 1 s submaps.

- **Relative motion: the walk odometry**, the scan-to-scan GICP that builds the 1 s submaps
  (`spires_submap.chain`: 0.25 m down-sampling, correspondences within 1 m, initial guess = IMU rotation and the
  previous translation), run over every scan of each sequence (`tls_bench.py odo`, 244 s for the 9 sequences, 5
  processes). No ground truth; no "oracle motion" result in this section. Drift against the truth (evaluation only,
  `tls_e2e.py drift`):

| split | L (m) | pairs | position error, median / p90 (m) | rotation error, median / p90 (deg) |
|---|---|---|---|---|
| tune | 5 | 1277 | 0.060 / 0.131 | 0.625 / 1.352 |
| tune | 10 | 1264 | 0.101 / 0.218 | 0.842 / 2.031 |
| tune | 20 | 1234 | 0.196 / 0.444 | 1.328 / 3.014 |
| tune | 40 | 1177 | 0.433 / 1.080 | 2.146 / 4.698 |
| val | 5 | 920 | 0.051 / 0.107 | 0.559 / 1.174 |
| val | 10 | 914 | 0.094 / 0.183 | 0.855 / 1.807 |
| val | 20 | 899 | 0.194 / 0.411 | 1.307 / 2.678 |
| val | 40 | 870 | 0.426 / 1.077 | 2.121 / 4.064 |

- **Views**: every 0.5 m of odometry path of each sequence (`tls_bench.py views`: 8,279 views); their 1 s submaps
  from the walk odometry (the same GICP). The landmarks of every view come from the same detectors as the queries.
- **Single-view reference** (round 3, reproduced exactly by the runs of this round: the first hypotheses of every
  query and view, `tls_e2e.py seqfirst`; found / near / wrong place):

| front-end | cloud | tuning | validation |
|---|---|---|---|
| scale space | sub | 430 / 0 / 0 | 317 / 0 / 0 |
| objects | sub | 440 / 1 / 0 | 298 / 0 / 0 |
| scale space | scan | 58 / 0 / 0 | 45 / 0 / 0 |
| objects | scan | 54 / 0 / 0 | 55 / 0 / 0 |

- **Part A, two-view agreement** (`tls_e2e.py seqreport`): the rule of the freeway and the drone flights
  (`limits/scanpair.py`, branch satellite-recog): a query that the single-view rule refuses is answered with its first
  hypothesis if the first hypothesis of the partner view, moved by the odometry between the two views, lies within 2 m
  + 2% of the motion and 5 deg of it (planar pose x, y, heading of the levelled frames). Partner = the latest earlier
  view at a straight-line odometry distance of the gap to the gap + 5 m. Causal union = the single-view answer if it
  is accepted, else the two-view answer.
- **Part B, rolling-window vote** (`tls_e2e.py seqwin`): horizon = the odometry path of length L that ends at the
  query; N views at even spacing (the query and the views nearest to s - i L / (N - 1)). The landmarks of every view
  are moved by the odometry into the levelled frame of the query; the triples are formed inside each view only; all
  views vote into one vote table; groups, the count and the unchanged decision (ratio 3, bound, local term) work on
  the joined query. **Count verification uses the landmarks of all N views** (moved by the odometry). Queries without
  a full horizon behind them are not answered by this variant (column "no horizon"); the totals stay 1,294 / 928.
  The control queries get the same horizons against the map of another site.
- **Core code changes** (both off by default; the references are unchanged with them off):
  `gpu/backend_tri.py`: `TripleBackend.run_compact(..., views=None)` and `_pool_views`: with `views` (rows of each
  view in the joined query) the triples are pooled per view (each with its own cap) and the pools joined; every later
  stage is unchanged. `methods/ours_gpu.py`: attribute `query_views` (default None), passed to `run_compact` by
  `run_backend`. Check: with one view (`views = [(0, N)]`) the groups, counts and poses equal the reference path in
  100 of 100 queries.

### 15.2 Part A: two-view agreement (found / near / wrong place)

Gaps 2, 5, 10 and 20 m on tuning for submaps; single scans at the frozen gap; validation once at the frozen gap
(20 m):

| front-end | cloud | split | gap | all (union) | indoor | outdoor | new answers of the two-view rule | queries with a partner | control answers | misses: first refused / lower / not in list |
|---|---|---|---|---|---|---|---|---|---|---|
| scale space | sub | tuning | 2 m | 787 / 9 / 17 | 25 / 3 / 3 | 762 / 6 / 14 | 357 / 9 / 17 | 1285 | 19 of 1294 | 67 / 14 / 400 |
| scale space | sub | tuning | 5 m | 780 / 8 / 10 | 29 / 2 / 1 | 751 / 6 / 9 | 350 / 8 / 10 | 1276 | 7 of 1294 | 75 / 17 / 404 |
| scale space | sub | tuning | 10 m | 760 / 8 / 7 | 26 / 3 / 0 | 734 / 5 / 7 | 330 / 8 / 7 | 1261 | 0 of 1294 | 96 / 15 / 408 |
| scale space | sub | tuning | 20 m | 754 / 7 / 4 | 25 / 2 / 0 | 729 / 5 / 4 | 324 / 7 / 4 | 1228 | 0 of 1294 | 102 / 15 / 412 |
| scale space | sub | **validation** | 20 m | 555 / 4 / 2 | 112 / 1 / 0 | 443 / 3 / 2 | 238 / 4 / 2 | 892 | 1 of 928 | 93 / 20 / 254 |
| scale space | scan | tuning | 20 m | 273 / 28 / 0 | 0 / 0 / 0 | 273 / 28 / 0 | 215 / 28 / 0 | 1228 | 1 of 1294 | 240 / 52 / 701 |
| scale space | scan | **validation** | 20 m | 226 / 14 / 0 | 58 / 2 / 0 | 168 / 12 / 0 | 181 / 14 / 0 | 892 | 0 of 928 | 154 / 38 / 496 |
| objects | sub | tuning | 2 m | 584 / 13 / 17 | 8 / 0 / 3 | 576 / 13 / 14 | 144 / 12 / 17 | 1285 | 29 of 1294 | 71 / 21 / 588 |
| objects | sub | tuning | 5 m | 570 / 15 / 10 | 6 / 1 / 2 | 564 / 14 / 8 | 130 / 14 / 10 | 1276 | 18 of 1294 | 84 / 21 / 594 |
| objects | sub | tuning | 10 m | 571 / 16 / 3 | 9 / 0 / 0 | 562 / 16 / 3 | 131 / 15 / 3 | 1261 | 2 of 1294 | 81 / 21 / 602 |
| objects | sub | tuning | 20 m | 565 / 15 / 0 | 9 / 0 / 0 | 556 / 15 / 0 | 125 / 14 / 0 | 1228 | 1 of 1294 | 88 / 21 / 605 |
| objects | sub | **validation** | 20 m | 405 / 6 / 0 | 56 / 2 / 0 | 349 / 4 / 0 | 107 / 6 / 0 | 892 | 1 of 928 | 83 / 19 / 415 |
| objects | scan | tuning | 20 m | 254 / 11 / 1 | 5 / 0 / 0 | 249 / 11 / 1 | 200 / 11 / 1 | 1228 | 0 of 1294 | 211 / 30 / 787 |
| objects | scan | **validation** | 20 m | 195 / 8 / 1 | 37 / 1 / 0 | 158 / 7 / 1 | 140 / 8 / 1 | 892 | 1 of 928 | 152 / 27 / 545 |

### 15.3 Part B: rolling-window vote (found / near / wrong place)

Ablation on tuning: L = 5, 10, 20, 40 m and N = 2, 4, 8 for submaps (all rows) and single scans (frozen row
only; all rows in `e2e/seqreport_tune.md`); validation once with the frozen values (submaps, L = 40 m, N = 4):

| front-end | cloud | split | L | N | all | indoor | outdoor | no horizon | union with the single view | control answers | misses: first refused / lower / not in list | error of found (m, deg) | ms per query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale space | sub | tuning | 5 | 2 | 510 / 0 / 1 | 12 / 0 / 1 | 498 / 0 / 0 | 16 | 565 / 0 / 1 | 0 of 1294 | 418 / 16 / 333 | 0.15, 0.72 | 1.7 |
| scale space | sub | tuning | 5 | 4 | 489 / 0 / 1 | 11 / 0 / 0 | 478 / 0 / 1 | 16 | 554 / 0 / 1 | 0 of 1294 | 461 / 18 / 309 | 0.15, 0.70 | 2.4 |
| scale space | sub | tuning | 5 | 8 | 486 / 0 / 0 | 8 / 0 / 0 | 478 / 0 / 0 | 16 | 562 / 0 / 0 | 0 of 1294 | 462 / 17 / 313 | 0.15, 0.67 | 3.8 |
| scale space | sub | tuning | 10 | 2 | 548 / 0 / 0 | 14 / 0 / 0 | 534 / 0 / 0 | 30 | 610 / 0 / 0 | 0 of 1294 | 393 / 15 / 308 | 0.17, 0.80 | 1.7 |
| scale space | sub | tuning | 10 | 4 | 527 / 0 / 0 | 15 / 0 / 0 | 512 / 0 / 0 | 30 | 598 / 0 / 0 | 0 of 1294 | 432 / 11 / 294 | 0.16, 0.77 | 2.4 |
| scale space | sub | tuning | 10 | 8 | 494 / 0 / 0 | 14 / 0 / 0 | 480 / 0 / 0 | 30 | 581 / 0 / 0 | 0 of 1294 | 476 / 11 / 283 | 0.15, 0.76 | 3.7 |
| scale space | sub | tuning | 20 | 2 | 641 / 2 / 0 | 26 / 1 / 0 | 615 / 1 / 0 | 59 | 698 / 2 / 0 | 0 of 1294 | 297 / 16 / 279 | 0.20, 0.97 | 1.7 |
| scale space | sub | tuning | 20 | 4 | 607 / 0 / 0 | 23 / 0 / 0 | 584 / 0 / 0 | 59 | 680 / 0 / 0 | 0 of 1294 | 357 / 13 / 258 | 0.19, 1.03 | 2.4 |
| scale space | sub | tuning | 20 | 8 | 573 / 0 / 1 | 19 / 0 / 1 | 554 / 0 / 0 | 59 | 652 / 0 / 1 | 0 of 1294 | 402 / 13 / 246 | 0.18, 1.01 | 3.7 |
| scale space | sub | tuning | 40 | 2 | 648 / 7 / 1 | 50 / 0 / 1 | 598 / 7 / 0 | 116 | 699 / 5 / 1 | 0 of 1294 | 251 / 17 / 254 | 0.21, 1.19 | 1.7 |
| scale space | sub | tuning | 40 | 4 | 700 / 11 / 0 | 60 / 0 / 0 | 640 / 11 / 0 | 116 | 762 / 9 / 0 | 0 of 1294 | 237 / 12 / 218 | 0.21, 1.32 | 2.3 |
| scale space | sub | tuning | 40 | 8 | 671 / 10 / 0 | 46 / 0 / 0 | 625 / 10 / 0 | 116 | 739 / 9 / 0 | 0 of 1294 | 284 / 13 / 200 | 0.21, 1.32 | 3.6 |
| scale space | sub | **validation** | 40 | 4 | 498 / 3 / 0 | 110 / 1 / 0 | 388 / 2 / 0 | 57 | 553 / 3 / 0 | 0 of 928 | 304 / 6 / 60 | 0.20, 1.08 | 2.5 |
| scale space | scan | tuning | 40 | 4 | 459 / 8 / 0 | 30 / 0 / 0 | 429 / 8 / 0 | 116 | 468 / 8 / 0 | 0 of 1294 | 368 / 29 / 314 | 0.24, 1.38 | 1.5 |
| scale space | scan | **validation** | 40 | 4 | 316 / 1 / 0 | 52 / 0 / 0 | 264 / 1 / 0 | 57 | 326 / 1 / 0 | 0 of 928 | 329 / 16 / 209 | 0.21, 1.09 | 1.6 |
| objects | sub | tuning | 5 | 2 | 550 / 0 / 0 | 9 / 0 / 0 | 541 / 0 / 0 | 16 | 589 / 1 / 0 | 0 of 1294 | 210 / 19 / 499 | 0.16, 0.68 | 1.6 |
| objects | sub | tuning | 5 | 4 | 564 / 0 / 0 | 14 / 0 / 0 | 550 / 0 / 0 | 16 | 610 / 1 / 0 | 0 of 1294 | 230 / 13 / 471 | 0.14, 0.64 | 2.0 |
| objects | sub | tuning | 5 | 8 | 602 / 0 / 1 | 23 / 0 / 0 | 579 / 0 / 1 | 16 | 639 / 1 / 1 | 0 of 1294 | 211 / 11 / 453 | 0.14, 0.66 | 3.0 |
| objects | sub | tuning | 10 | 2 | 585 / 0 / 0 | 12 / 0 / 0 | 573 / 0 / 0 | 30 | 622 / 1 / 0 | 0 of 1294 | 188 / 10 / 481 | 0.17, 0.72 | 1.5 |
| objects | sub | tuning | 10 | 4 | 614 / 0 / 0 | 25 / 0 / 0 | 589 / 0 / 0 | 30 | 666 / 1 / 0 | 0 of 1294 | 207 / 6 / 437 | 0.15, 0.74 | 2.0 |
| objects | sub | tuning | 10 | 8 | 634 / 0 / 0 | 27 / 0 / 0 | 607 / 0 / 0 | 30 | 683 / 1 / 0 | 0 of 1294 | 203 / 8 / 419 | 0.14, 0.74 | 2.9 |
| objects | sub | tuning | 20 | 2 | 585 / 2 / 0 | 15 / 1 / 0 | 570 / 1 / 0 | 59 | 645 / 2 / 0 | 0 of 1294 | 202 / 17 / 429 | 0.20, 0.85 | 1.5 |
| objects | sub | tuning | 20 | 4 | 640 / 0 / 0 | 30 / 0 / 0 | 610 / 0 / 0 | 59 | 703 / 1 / 0 | 0 of 1294 | 208 / 11 / 376 | 0.17, 0.91 | 2.0 |
| objects | sub | tuning | 20 | 8 | 669 / 0 / 1 | 37 / 0 / 0 | 632 / 0 / 1 | 59 | 717 / 1 / 1 | 0 of 1294 | 194 / 8 / 363 | 0.16, 0.92 | 2.9 |
| objects | sub | tuning | 40 | 2 | 548 / 5 / 1 | 15 / 0 / 0 | 533 / 5 / 1 | 116 | 633 / 5 / 1 | 0 of 1294 | 208 / 15 / 401 | 0.22, 0.99 | 1.5 |
| objects | sub | tuning | 40 | 4 | 652 / 3 / 0 | 35 / 0 / 0 | 617 / 3 / 0 | 116 | 733 / 2 / 0 | 0 of 1294 | 180 / 11 / 332 | 0.22, 1.22 | 2.0 |
| objects | sub | tuning | 40 | 8 | 658 / 2 / 0 | 54 / 0 / 0 | 604 / 2 / 0 | 116 | 749 / 3 / 0 | 0 of 1294 | 201 / 6 / 311 | 0.20, 1.20 | 3.0 |
| objects | sub | **validation** | 40 | 4 | 497 / 1 / 0 | 125 / 0 / 0 | 372 / 1 / 0 | 57 | 551 / 0 / 0 | 0 of 928 | 190 / 6 / 177 | 0.22, 1.19 | 2.1 |
| objects | scan | tuning | 40 | 4 | 420 / 2 / 1 | 31 / 0 / 0 | 389 / 2 / 1 | 116 | 433 / 2 / 1 | 1 of 1294 | 344 / 20 / 391 | 0.24, 1.42 | 1.7 |
| objects | scan | **validation** | 40 | 4 | 316 / 4 / 4 | 102 / 1 / 0 | 214 / 3 / 4 | 57 | 333 / 4 / 4 | 0 of 928 | 285 / 7 / 255 | 0.21, 1.18 | 1.9 |

Time: the engine part per query (joined query of N views), median; the odometry and the landmarks of the views come
from the walk (the views are detected once, as they are walked).

### 15.4 Reading

1. **The rolling-window vote is the larger and the safer gain.** Submaps, L = 40 m, N = 4: scale space 700 found on
   tuning (single view 430) and 498 on validation (317), 0 wrong places and 0 control answers on both sets; objects
   652 and 497 (440 and 298), 0 wrong and 0 control answers. With the single-view answers kept (causal union): scale
   space 762 and 553, objects 733 and 551. Indoors (the hall) on validation: 110 and 125 found against 54 and 23 with
   one view.
2. **The two-view agreement gains too, but is not clean.** Gap 20 m, submaps: scale space 754 on tuning (+324) and
   555 on validation (+238), with 4 and 2 wrong places and 0 and 1 control answers; objects 565 and 405, 0 wrong,
   1 and 1 control answers. Short gaps (2-5 m) give more wrong places and control answers (up to 17 and 29): the two
   views see nearly the same landmarks, so a wrong first hypothesis repeats.
3. **Longer horizons find more**, up to L = 40 m (scale space, submaps, N = 4: 489-700 found from L = 5 to 40 m),
   but leave more queries without a full horizon (16 at 5 m, 116 at 40 m on tuning). N = 4 is the middle choice: at
   L = 40 m N = 2 loses (scale space 648, objects 548) and N = 8 changes little (671, 658).
4. **Odometry drift is small against the tolerance of the vote**: 0.43 m and 2.1 deg (median) over 40 m. The error
   of the found answers grows with L from 0.15 m and 0.7 deg (L = 5 m) to 0.21 m and 1.3 deg (L = 40 m), scale space
   submaps: the drift moves the earlier views, and the pooled pose follows them a little.
5. **Single scans** gain as well but stay below submaps (scale space, L = 40 m, N = 4: 459 tuning, 316 validation;
   objects 420 and 316 with 1 and 4 wrong places).
6. Misses of the frozen rows (validation, submaps): scale space 304 first refused / 6 lower / 60 not in the list;
   objects 190 / 6 / 177. The refusals by the ratio rule remain the largest group.

## 16. Round 7: longer horizons and a growing horizon of the rolling-window vote

User decision of 2026-12-02: longer horizons and a growing horizon for the rolling-window vote; the two-view
agreement is dropped (no further work on it).

### 16.0 Frozen values (written on 2026-12-02 after the tuning runs, before the validation run)

Chosen on the 1,294 tuning queries only (TLS virtual-scan map, triples `ours_gpu_tri_comb`, 1 s submaps, both
front-ends, walk odometry):

- **Growing horizon: L_max = 60 m, d = 10 m.** A query uses the views at 10, 20, ... m of odometry path behind it,
  as far back as the walk goes and at most 60 m (at most 7 views with the query); a query at the start of a walk is
  the single view.
- Reason: the most found answers (both front-ends together: scale space 780 / 23 / 0, objects 764 / 6 / 0) among the
  settings at an L_max at which every spacing (d = 7, 10, 13, 20 m) gives 0 wrong places and 0 control answers for
  both front-ends; that is true at L_max = 60 m only. L_max = 80 m, d = 13 m finds 17 more (802 + 759, 0
  wrong), but at L_max = 80 m the objects give wrong places at three of the four spacings (3, 1, 1) and the near
  answers double (65 against 29). L_max = 40 m finds less (at most 750 + 722).
  *Correction after the validation run (text only; the values are unchanged):* the commit before the validation run
  said "true at L_max = 40 m and 60 m"; at 40 m the objects give 1 control answer (d = 13 m) and 1 wrong place
  (d = 20 m).
- Single scans: the same values (one row on tuning and one on validation).

### 16.1 Set-up

- Map, front-ends, method, views and walk odometry as in section 15.1. The engine, the method and the decision are
  unchanged; no core code change in this round (the option `views` of round 6 does the vote).
- **Fixed horizon (step 1):** the rule of section 15.1 with L = 60 and 80 m and N = 4, 6, 8 (N = 12 at 80 m only).
  Queries without a full horizon are not answered (column "no horizon").
- **Growing horizon (step 2):** path available a = odometry path from the first view of the walk to the query. The
  query uses the views at s_q - i d, i = 1 ... floor((min(L_max, a) + 0.25 m) / d) (the nearest view of the 0.5 m
  grid). A query with a < d - 0.25 m is the single view. Every query is answered by this one rule: no "no horizon"
  column, no union with the single view. Ablation on tuning: L_max = 40, 60, 80 m and d = 7, 10, 13, 20 m (the
  spacings L / (N - 1) of the best fixed rows: 13-20 m for the scale space, 7-9 m for the objects).
- Control answers: the same horizons against the map of the other development site (form Bc).
- Odometry drift against the truth (evaluation only; 40 m from section 15.1 for reference):

| split | L (m) | pairs | position error, median / p90 (m) | rotation error, median / p90 (deg) |
|---|---|---|---|---|
| tune | 40 | 1177 | 0.433 / 1.080 | 2.146 / 4.698 |
| tune | 60 | 1119 | 0.739 / 1.994 | 2.776 / 5.737 |
| tune | 80 | 1063 | 1.142 / 3.038 | 3.338 / 6.646 |
| val | 40 | 870 | 0.426 / 1.077 | 2.121 / 4.064 |
| val | 60 | 841 | 0.737 / 1.950 | 2.692 / 5.316 |
| val | 80 | 813 | 1.100 / 3.007 | 3.138 / 6.232 |

- Tables: `tls_e2e.py r7report` from the stored runs (`e2e/seq/*_win_r7fix.pkl`, `*_win_r7grow.pkl`); full output in
  `e2e/r7report_fix.md`, `r7report_grow.md` and `r7report_final.md`. Found / near / wrong place as in section 12
  (found: within 2 m and 5 deg; wrong place: more than 15 m).

### 16.2 Fixed horizons of 60 and 80 m (tuning, submaps; found / near / wrong place)

The round-6 row (L = 40 m, N = 4) for reference:

| front-end | L | N | all | indoor | outdoor | no horizon | control answers | misses: first refused / lower / not in list | error of found (m, deg) | ms per query |
|---|---|---|---|---|---|---|---|---|---|---|
| scale space | 40 | 4 | 700 / 11 / 0 | 60 / 0 / 0 | 640 / 11 / 0 | 116 | 0 of 1294 | 237 / 12 / 218 | 0.21, 1.32 | 2.3 |
| scale space | 60 | 4 | 707 / 19 / 0 | 76 / 0 / 0 | 631 / 19 / 0 | 175 | 0 of 1294 | 210 / 13 / 170 | 0.23, 1.53 | 2.5 |
| scale space | 60 | 6 | 700 / 20 / 0 | 72 / 0 / 0 | 628 / 20 / 0 | 175 | 0 of 1294 | 228 / 12 / 159 | 0.24, 1.54 | 3.2 |
| scale space | 60 | 8 | 694 / 23 / 0 | 66 / 0 / 0 | 628 / 23 / 0 | 175 | 0 of 1294 | 236 / 16 / 150 | 0.23, 1.52 | 4.0 |
| scale space | 80 | 4 | 666 / 34 / 0 | 69 / 4 / 0 | 597 / 30 / 0 | 231 | 0 of 1294 | 187 / 26 / 150 | 0.26, 1.71 | 2.5 |
| scale space | 80 | 6 | 678 / 32 / 0 | 84 / 2 / 0 | 594 / 30 / 0 | 231 | 0 of 1294 | 202 / 18 / 133 | 0.26, 1.70 | 3.1 |
| scale space | 80 | 8 | 663 / 33 / 0 | 75 / 2 / 0 | 588 / 31 / 0 | 231 | 0 of 1294 | 226 / 13 / 128 | 0.26, 1.75 | 3.9 |
| scale space | 80 | 12 | 644 / 35 / 1 | 66 / 2 / 0 | 578 / 33 / 1 | 231 | 0 of 1294 | 238 / 13 / 132 | 0.26, 1.75 | 5.3 |
| objects | 40 | 4 | 652 / 3 / 0 | 35 / 0 / 0 | 617 / 3 / 0 | 116 | 0 of 1294 | 180 / 11 / 332 | 0.22, 1.22 | 2.0 |
| objects | 60 | 4 | 630 / 12 / 0 | 46 / 1 / 0 | 584 / 11 / 0 | 175 | 0 of 1294 | 179 / 7 / 291 | 0.26, 1.33 | 2.2 |
| objects | 60 | 6 | 643 / 5 / 2 | 51 / 2 / 0 | 592 / 3 / 2 | 175 | 0 of 1294 | 209 / 4 / 256 | 0.24, 1.41 | 2.7 |
| objects | 60 | 8 | 652 / 8 / 1 | 55 / 2 / 0 | 597 / 6 / 1 | 175 | 0 of 1294 | 211 / 9 / 238 | 0.24, 1.37 | 3.2 |
| objects | 80 | 4 | 593 / 28 / 1 | 48 / 2 / 0 | 545 / 26 / 1 | 231 | 0 of 1294 | 163 / 7 / 271 | 0.29, 1.42 | 2.1 |
| objects | 80 | 6 | 613 / 24 / 1 | 65 / 1 / 0 | 548 / 23 / 1 | 231 | 1 of 1294 | 173 / 10 / 242 | 0.27, 1.48 | 2.6 |
| objects | 80 | 8 | 625 / 22 / 0 | 67 / 2 / 0 | 558 / 20 / 0 | 231 | 0 of 1294 | 195 / 7 / 214 | 0.26, 1.49 | 3.2 |
| objects | 80 | 12 | 643 / 16 / 0 | 79 / 2 / 0 | 564 / 14 / 0 | 231 | 0 of 1294 | 188 / 7 / 209 | 0.26, 1.53 | 4.2 |

Misses count the queries with a horizon only. Time: engine part per query, median.

### 16.3 Growing horizon (found / near / wrong place)

Ablation on tuning (submaps); validation once with the frozen values (L_max = 60 m, d = 10 m); single scans at the
frozen values:

| front-end | cloud | split | L_max | d | all | indoor | outdoor | control answers | misses: first refused / lower / not in list | error of found (m, deg) | views per query, median | ms per query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale space | sub | tuning | 40 | 7 | 707 / 7 / 0 | 40 / 0 / 0 | 667 / 7 / 0 | 0 of 1294 | 334 / 16 / 230 | 0.21, 1.27 | 6 | 3.2 |
| scale space | sub | tuning | 40 | 10 | 750 / 10 / 0 | 53 / 1 / 0 | 697 / 9 / 0 | 0 of 1294 | 283 / 17 / 234 | 0.21, 1.32 | 5 | 2.9 |
| scale space | sub | tuning | 40 | 13 | 762 / 12 / 0 | 61 / 0 / 0 | 701 / 12 / 0 | 0 of 1294 | 266 / 16 / 238 | 0.21, 1.26 | 4 | 2.5 |
| scale space | sub | tuning | 40 | 20 | 761 / 12 / 0 | 69 / 1 / 0 | 692 / 11 / 0 | 0 of 1294 | 261 / 17 / 243 | 0.21, 1.25 | 3 | 2.1 |
| scale space | sub | tuning | 60 | 7 | 746 / 21 / 0 | 59 / 0 / 0 | 687 / 21 / 0 | 0 of 1294 | 315 / 14 / 198 | 0.22, 1.52 | 9 | 4.1 |
| scale space | sub | tuning | **60** | **10** | **780 / 23 / 0** | 78 / 1 / 0 | 702 / 22 / 0 | 0 of 1294 | 280 / 14 / 197 | 0.23, 1.54 | 7 | 3.5 |
| scale space | sub | tuning | 60 | 13 | 778 / 19 / 0 | 70 / 0 / 0 | 708 / 19 / 0 | 0 of 1294 | 265 / 14 / 218 | 0.22, 1.40 | 5 | 2.8 |
| scale space | sub | tuning | 60 | 20 | 788 / 21 / 0 | 83 / 1 / 0 | 705 / 20 / 0 | 0 of 1294 | 265 / 14 / 206 | 0.23, 1.51 | 4 | 2.4 |
| scale space | sub | tuning | 80 | 7 | 778 / 27 / 0 | 89 / 0 / 0 | 689 / 27 / 0 | 0 of 1294 | 301 / 13 / 175 | 0.25, 1.71 | 12 | 5.1 |
| scale space | sub | tuning | 80 | 10 | 797 / 36 / 0 | 96 / 2 / 0 | 701 / 34 / 0 | 0 of 1294 | 283 / 12 / 166 | 0.25, 1.68 | 9 | 4.1 |
| scale space | sub | tuning | 80 | 13 | 802 / 40 / 0 | 96 / 2 / 0 | 706 / 38 / 0 | 0 of 1294 | 259 / 16 / 177 | 0.25, 1.65 | 7 | 3.4 |
| scale space | sub | tuning | 80 | 20 | 791 / 36 / 0 | 88 / 4 / 0 | 703 / 32 / 0 | 0 of 1294 | 270 / 13 / 184 | 0.25, 1.64 | 5 | 2.8 |
| scale space | sub | **validation** | 60 | 10 | **537 / 13 / 0** | 123 / 1 / 0 | 414 / 12 / 0 | 0 of 928 | 321 / 3 / 54 | 0.25, 1.37 | 7 | 3.7 |
| scale space | scan | tuning | 60 | 10 | 606 / 14 / 0 | 42 / 2 / 0 | 564 / 12 / 0 | 0 of 1294 | 351 / 30 / 293 | 0.25, 1.68 | 7 | 2.1 |
| scale space | scan | **validation** | 60 | 10 | 402 / 12 / 0 | 63 / 0 / 0 | 339 / 12 / 0 | 0 of 928 | 345 / 16 / 153 | 0.23, 1.21 | 7 | 2.2 |
| objects | sub | tuning | 40 | 7 | 706 / 1 / 0 | 39 / 1 / 0 | 667 / 0 / 0 | 0 of 1294 | 237 / 6 / 344 | 0.20, 1.13 | 6 | 2.6 |
| objects | sub | tuning | 40 | 10 | 722 / 2 / 0 | 44 / 0 / 0 | 678 / 2 / 0 | 0 of 1294 | 213 / 11 / 346 | 0.21, 1.14 | 5 | 2.3 |
| objects | sub | tuning | 40 | 13 | 716 / 1 / 0 | 41 / 0 / 0 | 675 / 1 / 0 | 1 of 1294 | 213 / 11 / 353 | 0.22, 1.11 | 4 | 2.1 |
| objects | sub | tuning | 40 | 20 | 680 / 6 / 1 | 31 / 0 / 0 | 649 / 6 / 1 | 0 of 1294 | 211 / 14 / 382 | 0.23, 1.06 | 3 | 1.8 |
| objects | sub | tuning | 60 | 7 | 753 / 5 / 0 | 68 / 1 / 0 | 685 / 4 / 0 | 0 of 1294 | 243 / 4 / 289 | 0.23, 1.38 | 9 | 3.2 |
| objects | sub | tuning | **60** | **10** | **764 / 6 / 0** | 69 / 1 / 0 | 695 / 5 / 0 | 0 of 1294 | 226 / 8 / 290 | 0.24, 1.38 | 7 | 2.8 |
| objects | sub | tuning | 60 | 13 | 739 / 5 / 0 | 50 / 0 / 0 | 689 / 5 / 0 | 0 of 1294 | 224 / 8 / 318 | 0.23, 1.25 | 5 | 2.3 |
| objects | sub | tuning | 60 | 20 | 720 / 12 / 0 | 54 / 1 / 0 | 666 / 11 / 0 | 0 of 1294 | 208 / 9 / 345 | 0.26, 1.29 | 4 | 2.0 |
| objects | sub | tuning | 80 | 7 | 770 / 12 / 3 | 95 / 1 / 1 | 675 / 11 / 2 | 0 of 1294 | 242 / 4 / 263 | 0.26, 1.56 | 12 | 3.9 |
| objects | sub | tuning | 80 | 10 | 758 / 17 / 1 | 77 / 3 / 0 | 681 / 14 / 1 | 0 of 1294 | 239 / 10 / 269 | 0.26, 1.55 | 9 | 3.2 |
| objects | sub | tuning | 80 | 13 | 759 / 25 / 0 | 76 / 3 / 0 | 683 / 22 / 0 | 0 of 1294 | 213 / 7 / 290 | 0.26, 1.47 | 7 | 2.8 |
| objects | sub | tuning | 80 | 20 | 730 / 28 / 1 | 68 / 0 / 0 | 662 / 28 / 1 | 0 of 1294 | 204 / 7 / 324 | 0.28, 1.38 | 5 | 2.3 |
| objects | sub | **validation** | 60 | 10 | **567 / 6 / 0** | 163 / 3 / 0 | 404 / 3 / 0 | 0 of 928 | 212 / 3 / 140 | 0.25, 1.25 | 7 | 3.1 |
| objects | scan | tuning | 60 | 10 | 548 / 5 / 0 | 55 / 0 / 0 | 493 / 5 / 0 | 0 of 1294 | 366 / 19 / 356 | 0.26, 1.57 | 7 | 2.5 |
| objects | scan | **validation** | 60 | 10 | 410 / 9 / 2 | 134 / 1 / 0 | 276 / 8 / 2 | 0 of 928 | 304 / 8 / 195 | 0.24, 1.27 | 7 | 2.7 |

Views per query: the query and the earlier views. Time: engine part per query (joined query), median.

### 16.4 By the path available behind the query (frozen values, submaps; found / near / wrong place)

| path available | tuning queries | scale space | objects | validation queries | scale space | objects |
|---|---|---|---|---|---|---|
| 0-10 m | 30 | 13 / 0 / 0 | 14 / 0 / 0 | 14 | 2 / 0 / 0 | 5 / 0 / 0 |
| 10-20 m | 30 | 12 / 0 / 0 | 16 / 0 / 0 | 15 | 3 / 0 / 0 | 6 / 0 / 0 |
| 20-40 m | 57 | 27 / 0 / 0 | 30 / 0 / 0 | 29 | 12 / 0 / 0 | 10 / 0 / 0 |
| 40-60 m | 58 | 34 / 1 / 0 | 32 / 2 / 0 | 29 | 17 / 0 / 0 | 14 / 0 / 0 |
| 60 m or more (full horizon) | 1119 | 694 / 22 / 0 | 672 / 4 / 0 | 841 | 503 / 13 / 0 | 532 / 6 / 0 |

Below 9.75 m of path the query is the single view. The 20 indoor queries with less than 40 m of path (tuning; 20 on
validation) give no answer with either front-end. Single scans by path: `e2e/r7report_final.md`.

### 16.5 Reading

1. **The growing horizon finds the most so far, with one rule for every query.** Frozen values (L_max = 60 m,
   d = 10 m, submaps): scale space 780 of 1,294 found on tuning (60%) and 537 of 928 on validation (58%), objects
   764 (59%) and 567 (61%); 0 wrong places and 0 control answers on both sets. Round 6 (L = 40 m, N = 4, no answer
   without a full horizon): 700 / 498 and 652 / 497; single view: 430 / 317 and 440 / 298.
2. **Queries with a short path behind them are answered too.** The 175 tuning queries with less than 60 m of path
   give 86 (scale space) and 92 (objects) found answers and 0 wrong places; validation 34 and 35 of 87. The found
   share is lower at the start of a walk (scale space, tuning: 13 of 30 below 10 m, 694 of 1,119 with the full
   horizon; objects 14 of 30 and 672 of 1,119).
3. **Fixed horizons longer than 40 m do not help.** Scale space: 694-707 found at 60 m and 644-678 at 80 m (40 m:
   700), with 19-35 near answers (40 m: 11) and more queries without a horizon (175 and 231 against 116). Objects:
   593-652 found, wrong places in four of seven rows (up to 2) and 1 control answer. The drift grows from 0.43 m
   (40 m) to 0.74 m (60 m) and 1.14 m (80 m) median, p90 1.08, 1.99 and 3.04 m, near the 2 m tolerance of a found
   answer; the near answers and the error of the found answers grow with it (0.21 m, 1.3 deg at 40 m; 0.26 m, 1.7
   deg at 80 m, scale space).
4. **Spacing.** At L_max = 60 m the found answers change little with d (scale space 746-788, objects 720-764), all
   at 0 wrong places and 0 control answers. d = 7 m uses 9 views and is the slowest (4.1 and 3.2 ms) without a gain.
   L_max = 80 m gives the most found answers with the scale space (802 at d = 13 m) but 27-40 near answers, and
   wrong places with the objects at three of four spacings.
5. **Indoors** (the hall; 321 tuning and 309 validation queries): 78 and 123 found (scale space), 69 and 163
   (objects), against 60 / 110 and 35 / 125 in round 6.
6. **Single scans** at the frozen values: scale space 606 tuning and 402 validation, 0 wrong; objects 548 and 410,
   with 2 wrong places on validation (round 6, L = 40 m, N = 4: 459 / 316 and 420 / 316 with 1 and 4 wrong).
   Submaps stay ahead.
7. **Misses** of the frozen rows (validation, submaps): scale space 321 first refused / 3 lower / 54 not in the list;
   objects 212 / 3 / 140. The refusals by the ratio rule remain the largest group.
8. **Pose error and time** (frozen rows, submaps): found answers 0.23-0.25 m and 1.25-1.54 deg (median); engine
   3.5 / 3.7 ms per query (scale space, tuning / validation) and 2.8 / 3.1 ms (objects), with a median of 7 views.

## 17. Round 8: correct first hypotheses that the decision rule refuses

User decision of 2026-12-02: analysis only (no engine change, no new rule in the engine). Scope: the frozen row of
round 7 (growing horizon, L_max = 60 m, d = 10 m, 1 s submaps, triples, TLS virtual-scan map), both front-ends.

### 17.0 Frozen rule (written on 2026-12-02 after the tuning analysis, before the validation run)

- **Rule "fraction", f = 0.30**, applied to the stored quantities: accept the first hypothesis if the reference rule
  accepts it, or if the bound of the reference rule holds (log10 NFA with the local term < -2) and the verified
  count is at least 0.30 of the landmarks of the joined query. One value for both front-ends.
- Reason for the choice: of the four candidates written before the numbers (section 17.1), it is the only one that
  passes the leave-one-sequence-out check on tuning with 0 wrong places and 0 control answers (all six folds chose
  f = 0.30). Tuning: scale space 822 / 23 / 0 (reference 780 / 23 / 0), objects 852 / 7 / 0 (764 / 6 / 0), 0
  control answers. Margin: the first wrong place or control answer appears at f = 0.274 (scale space) and 0.263
  (objects); f = 0.30 is the strictest value of the grid.

**Result of the validation run (section 17.5): the rule is not safe.** Objects: 2 wrong places on validation.

### 17.1 Set-up

- **Quantities** (no ground truth; `tls_e2e.py seqwin --rich --tag _r8`, the frozen row rerun with a fuller record;
  answers identical to the stored round-7 row in 1,294 of 1,294 tuning queries and control queries, both
  front-ends): all groups in the decision order (count, votes, member pairs, position, heading); the terms of the
  reference rule (bound without the local term, local term, bound with it, ratio against the best group farther
  than 5 m); views and landmarks of the joined query; the verified count, its fraction of the query landmarks, and
  per view the verified landmarks of the first hypothesis (from the matches of the top group; their sum equals the
  count in 5,175 of 5,176 tuning rows, queries and control queries of both front-ends). The spread of the votes inside a group is not in the stored output; the
  votes and the member pairs are.
- **Labels** (evaluation only; first hypothesis against the truth, found = within 2 m and 5 deg): true first and
  refused; true first and accepted; false first (near or wrong place, accepted or not); control (every first
  hypothesis against the map of another site). The labels use the full found tolerance; the round-7 miss count
  "first refused" uses the position only (280 against 276 here, scale space).
- **Reference rule**: ratio count / best count farther than 5 m >= 3, and log10 NFA (with the local term) < -2.
  A second group within 5 m of the first never counts against it.
- **Candidates** (forms and grids written in `tls_refusals.py` before the labelled numbers were read; the bound is
  kept in all; the value is one for both front-ends):

| rule | condition | reason | grid |
|---|---|---|---|
| merge | ratio 3 against the groups farther than D | a second group near the first is the same place | D = 5-30 m |
| support | reference, or >= 2 verified landmarks in at least k views | a true place is verified in many views of the walk, a chance match in few | k = 2-7 |
| fraction | reference, or verified count >= f x landmarks | a true pose explains a large share of the landmarks | f = 0.05-0.30 |
| ratio | ratio r against the groups farther than 5 m | the reference with another ratio (check of the margin) | r = 1.25-3 |

- **Choice on tuning**: the value of the grid with the most found answers (both front-ends together) at 0 wrong
  places and 0 control answers for both front-ends. **Leave-one-sequence-out**: for each of the 6 tuning sequences,
  the value is chosen on the other 5 (their queries and control queries) and applied to the left-out sequence; the
  sums over the 6 folds are reported. A candidate passes if the sums have 0 wrong places and 0 control answers.
- Full tables (all quantities, both front-ends): `e2e/r8report_tune.md`; validation: `e2e/r8apply_val.md`.

### 17.2 Cause of the refusals (true first hypotheses, tuning)

| front-end | refused true first | outdoor / indoor | ratio only | bound only | ratio and bound |
|---|---|---|---|---|---|
| scale space | 276 | 205 / 71 | 272 | 0 | 4 |
| objects | 214 | 156 / 58 | 210 | 0 | 4 |

Validation (reference rule): scale space 318 refused (317 ratio only, 1 both), objects 206 (204, 2).

**The ratio refuses them, not the bound.** Distance from the first hypothesis to the group that refuses it (the best
group farther than 5 m), and its heading against the first:

| distance | scale space: refusals | same heading (within 20 deg) | opposite heading (160-200 deg) | objects: refusals | same heading | opposite heading |
|---|---|---|---|---|---|---|
| 5-10 m | 30 | 29 | 0 | 57 | 56 | 1 |
| 10-15 m | 10 | 4 | 3 | 7 | 3 | 2 |
| 15-30 m | 28 | 1 | 14 | 23 | 6 | 12 |
| 30-60 m | 84 | 4 | 3 | 38 | 8 | 17 |
| 60 m or more | 124 | 4 | 64 | 89 | 8 | 32 |

- A second group within the found tolerance (2 m) of the first never causes a refusal: the reference rule merges
  every group within 5 m (52 of 276 and 66 of 214 refused queries have their second group within 2 m).
- **The same place a little farther (5-10 m, same heading) causes 30 of 276 refusals (11%, scale space) and 57 of
  214 (27%, objects).**
- Most refusals come from a group at another place: 236 of 276 and 150 of 214 lie 15 m or more away, many with the
  opposite heading (81 and 61); a probable cause is symmetric buildings and repeated facades (not checked).

### 17.3 Quantities per label (tuning; median (p10, p90))

Outdoor:

| front-end | quantity | true, refused | true, accepted | false first | control |
|---|---|---|---|---|---|
| scale space | queries | 205 | 702 | 66 | 973 |
| scale space | count of the first | 69 (34, 120) | 122 (71, 201) | 58 (24, 98) | 20 (13, 31) |
| scale space | ratio | 1.64 (1.21, 2.75) | 5.29 (3.55, 13.84) | 1.32 (1.03, 5.26) | 1.17 (1.03, 1.59) |
| scale space | log10 NFA | -20.7 (-42.8, -8.6) | -53.1 (-94.8, -24.8) | -11.3 (-34.5, -0.7) | 1.8 (-0.6, 3.8) |
| scale space | verified fraction | 0.241 (0.178, 0.326) | 0.298 (0.210, 0.365) | 0.211 (0.104, 0.307) | 0.051 (0.032, 0.101) |
| scale space | views with >= 2 verified | 7 (2, 7) | 7 (5, 7) | 7 (2, 7) | 5 (2, 7) |
| scale space | median verified count per view | 11 (5, 22) | 18 (11, 28) | 8 (4.5, 14) | 3 (1, 5) |
| objects | queries | 156 | 695 | 122 | 973 |
| objects | count of the first | 74 (37, 274) | 137 (71, 252) | 29 (17, 52) | 25 (14, 42) |
| objects | ratio | 2.16 (1.46, 2.82) | 5.04 (3.49, 9.24) | 1.26 (1.05, 2.12) | 1.17 (1.03, 1.57) |
| objects | log10 NFA | -25.8 (-71.7, -7.3) | -44.9 (-79.6, -22.0) | -2.3 (-13.9, 0.9) | 2.7 (-0.2, 4.2) |
| objects | verified fraction | 0.294 (0.192, 0.434) | 0.378 (0.294, 0.461) | 0.120 (0.075, 0.202) | 0.073 (0.047, 0.116) |
| objects | views with >= 2 verified | 7 (3, 7) | 7 (4, 7) | 6 (2, 7) | 5 (2, 7) |
| objects | median verified count per view | 11 (3.5, 44) | 20 (12, 34.6) | 4 (2, 8.9) | 4 (1.5, 6) |

Indoor:

| front-end | quantity | true, refused | true, accepted | false first | control |
|---|---|---|---|---|---|
| scale space | queries | 71 | 78 | 172 | 321 |
| scale space | count of the first | 72 (32, 111) | 88 (60, 119) | 21 (16, 29) | 21 (14, 29) |
| scale space | ratio | 2.21 (1.60, 2.86) | 3.94 (3.19, 5.89) | 1.16 (1.00, 1.56) | 1.16 (1.00, 1.53) |
| scale space | log10 NFA | -15.9 (-37.2, -4.4) | -29.5 (-45.4, -17.1) | 2.1 (-0.6, 3.8) | 1.5 (-0.6, 3.5) |
| scale space | verified fraction | 0.199 (0.100, 0.250) | 0.228 (0.168, 0.302) | 0.050 (0.037, 0.077) | 0.052 (0.038, 0.078) |
| scale space | views with >= 2 verified | 6 (3, 7) | 7 (5, 7) | 5 (3, 7) | 5 (3, 6) |
| scale space | median verified count per view | 8 (1, 15) | 13 (4.7, 17) | 3 (2, 5) | 3 (1, 4.5) |
| objects | queries | 58 | 69 | 194 | 321 |
| objects | count of the first | 56 (37, 79) | 65 (47, 113) | 35 (20, 49) | 28 (17, 49) |
| objects | ratio | 2.33 (1.69, 2.84) | 3.92 (3.06, 5.54) | 1.13 (1.03, 1.40) | 1.12 (1.02, 1.45) |
| objects | log10 NFA | -14.9 (-33.5, -5.5) | -18.9 (-43.3, -10.0) | -0.3 (-1.4, 0.8) | 0.1 (-0.9, 2.8) |
| objects | verified fraction | 0.265 (0.201, 0.346) | 0.310 (0.261, 0.409) | 0.152 (0.112, 0.219) | 0.143 (0.075, 0.208) |
| objects | views with >= 2 verified | 7 (4, 7) | 6 (4, 7) | 5 (2, 7) | 5 (2, 7) |
| objects | median verified count per view | 7.5 (2, 11.3) | 9 (1.8, 21.2) | 5 (1, 8) | 3 (0, 8) |

"False first" holds the near first hypotheses (2-15 m) too: outdoors 27 of 66 (scale space) and 27 of 122
(objects), indoors 4 of 172 and 7 of 194. The near ones lie at the true place and have high counts; they widen the
outdoor spread of this column.

### 17.4 Candidate rules (tuning)

| rule | value chosen | front-end | found / near / wrong | control answers | first wrong place or control answer at | leave-one-sequence-out: found / near / wrong, control | passes |
|---|---|---|---|---|---|---|---|
| reference | - | scale space | 780 / 23 / 0 | 0 | - | - | - |
| reference | - | objects | 764 / 6 / 0 | 0 | - | - | - |
| merge | D = 5 m (= reference) | scale space | 780 / 23 / 0 | 0 | D = 7.1 m | 787 / 23 / 0, 1 | no |
| merge | D = 5 m | objects | 764 / 6 / 0 | 0 | D = 23.9 m | 765 / 6 / 0, 0 | |
| support | none: every k gives wrong places or control answers | scale space | - | - | k = 7 (all views) | - | no |
| support | none | objects | - | - | k = 7 | - | |
| fraction | f = 0.30 | scale space | 822 / 23 / 0 | 0 | f = 0.274 | 822 / 23 / 0, 0 | yes |
| fraction | f = 0.30 | objects | 852 / 7 / 0 | 0 | f = 0.263 | 852 / 7 / 0, 0 | |
| ratio | r = 3 (= reference) | scale space | 780 / 23 / 0 | 0 | r = 2.25 | 799 / 23 / 0, 0 | no |
| ratio | r = 3 | objects | 764 / 6 / 0 | 0 | r = 2.67 | 794 / 6 / 1, 0 | |

- "First wrong place or control answer at": the exact value of the rule's quantity at which the first one is
  accepted (rows that pass the bound).
- Values chosen in the folds: merge 5 m in five folds, 7.5 m in one (christ-church-02; 1 control answer in that
  sequence); fraction 0.30 in all six; ratio 3 in five folds, 2.5 in one (christ-church-02; 1 wrong place with the
  objects).
- Support fails because control queries have many supported views too (median 5 of 7 views with >= 2 verified
  landmarks): with 7 views of 300-500 landmarks, 2 chance matches per view are common.

### 17.5 Validation (run once with the frozen rule; 928 queries)

| rule | front-end | all | indoor | outdoor | control answers |
|---|---|---|---|---|---|
| reference | scale space | 537 / 13 / 0 | 123 / 1 / 0 | 414 / 12 / 0 | 0 of 928 |
| **fraction 0.30** | scale space | **637 / 13 / 0** | 127 / 1 / 0 | 510 / 12 / 0 | 0 of 928 |
| reference | objects | 567 / 6 / 0 | 163 / 3 / 0 | 404 / 3 / 0 | 0 of 928 |
| **fraction 0.30** | objects | **698 / 7 / 2** | 213 / 4 / 2 | 485 / 3 / 0 | 0 of 928 |

The 2 wrong places (objects, christ-church-05, indoors) are queries near the start of a walk: 1 and 2 views, 40 and
75 landmarks, verified fraction 0.50 and 0.41 (count 20 and 31; ratio 1.33 and 1.63). On validation the first
wrong place or control answer of the rule lies at f = 0.50 (objects) and 0.28 (scale space).

### 17.6 Reading

1. **The ratio causes the refusals, not the bound**: 272 of 276 (scale space) and 210 of 214 (objects) refused true
   first hypotheses fail the ratio only; the bound holds for them (median log10 NFA -21 and -26 outdoors).
2. **A second hypothesis at the same place is a cause only between 5 and 10 m**: within 5 m the reference rule
   merges it already; at 5-10 m with the same heading it causes 11% (scale space) and 27% (objects) of the
   refusals. Merging farther is not safe: a control answer appears at D = 7.1 m (scale space).
3. **Most refusals have a strong second place 15 m or more away** (86% and 70%), often with the opposite heading:
   repeated and symmetric structure. The quantities of a single first hypothesis do not separate these true answers
   from the false ones with a margin.
4. **No candidate is safe.** Support and ratio fail the leave-one-out check; merge fails it with 1 control answer.
   The verified fraction passes it on tuning (scale space +42, objects +88 found, 0 wrong) but with a thin margin
   (0.30 against 0.274 and 0.263), and on validation it gives 2 wrong places with the objects (+100 and +131
   found). As with the line rule of round 4, a rule that is clean on tuning without a clear margin is not a result.
5. The 2 wrong places show the weak point of the fraction: a small joined query (1-2 views, 40-75 landmarks) at
   the start of a walk reaches a high fraction with a small count. A rule with a minimum count or a minimum number
   of views would need a new tuning cycle; the validation set is now spent for this question.

## 18. Round 9: check of the top hypotheses with the points of the query

Task of the lead (2026-12-02, the user's task for the night): raise the single view towards the fine-tuned
BEVPlace++ (validation 601 / 36 / 5) at zero wrong places, with a check of the top hypotheses against the TLS
points. Offline on stored hypothesis lists; no engine change; the reported pose is the hypothesis pose of the vote
(no ICP, no refinement). Front-ends: the objects only (the scale space is dropped by the user).

**Summary (final values; round 9 parts 1, 2 and 3).**
- **ORACLE (tuning)**: the share s1 of the query points (above the ground, 1 s submap) within 0.3 m of the TLS cloud
  at the hypothesis pose separates true and false hypotheses well: median 0.88-0.96 against 0.09-0.18.
- **Validation (once, six frozen rows; the set is closed since then)**: objects + top-view corners, single view,
  s1: **771 / 1 / 0 with 0 control answers** (83%; BEVPlace++ fine-tuned 601 / 36 / 5; vote ratio rule 116);
  growing horizon with tolerance 770 / 0 / 0, 0. The other four rows give 1-2 wrong places or 4 control answers.
  No frozen row was clean in both the leave-one-out check and validation; the margins were 0.01-0.03.
- **Part 2 (tuning)**: all 303 high-scoring negatives (s1 >= 0.6) are in christ-church-02: 295 poses turned by 90
  or 180 deg in the symmetric quadrangle and 8 control hypotheses (Christ Church queries against Keble College).
  The two-sided check and the evidence conditions do not remove them; no rule with a margin above the largest
  negative passes the leave-one-out check (both other sites as controls). Margin 0.05 on all of tuning: 837 found.
- **Part 3 (tuning)**: symmetry partners from the map alone (virtual scans of the TLS viewpoints against their own
  map) find the quadrangle: 129 of 359 Christ Church viewpoints, turns by 90, 180 and 270 deg about one centre; none
  at Keble College and Observatory Quarter; 7-18 s per site, 51 kB. With a margin delta to the best other place,
  own-site turned poses give 0 wrong places in every fold; the single view still fails in the fold without
  christ-church-02 by **control answers against the look-alike quadrangle of Keble College** (11 with s1 at 0.3 m).
  **The growing horizon (objects + 64 top-view corners per view), s1 at 0.15 m, delta 0.20, theta = largest
  remaining negative + 0.05, passes: 0 wrong places and 0 control answers in every fold, 1,052 / 1 / 0 of 1,294
  on tuning (81%).** Not validated (closed).
- **Lean**: the top-view corners alone give 94-98% of the found answers of objects + top-view corners.
- **Single scans (tuning)**: part 1 rule a passed the leave-one-out check (819 / 1 / 0, 0); with the enlarged
  negatives of part 3 they fail (2-24 wrong places in the fold without christ-church-02).
- **Cost on the graphics processor**: 0.17-0.24 ms per query for 5 hypotheses (+0.26-0.28 ms with 27 offsets),
  about 0.1 ms per partner candidate; sparse grid 231 MB, dense bit grid 769 MB per site, built in 0.6 s each.
- **Recommendation**: the growing horizon with the tight-tau check and the margin is the candidate design; it
  needs data that has not seen a dense rule. For the single view, a cross-site look-alike test is the next step.

### 18.0 Frozen rules (written on 2026-12-03 after the tuning runs, before the validation run)

Score: s1 = share of the query points (1 s submap, 0.25 m voxels, 1-60 m, above the ground) within 0.3 m of the TLS
cloud at the hypothesis pose; "with tolerance" = the largest s1 over 27 pose offsets (x, y +-0.4 m, heading
+-1.5 deg; the reported pose stays the hypothesis pose). Rules: a = the vote order stays, accept the first hypothesis
if the reference bound holds, s >= theta and s - (best s farther than 5 m) >= delta; b = s re-ranks the list, accept
the best-scored hypothesis if its vote bound holds, s >= theta and the same margin delta.

Choice per variant and score: the rule and selection with 0 wrong places and 0 control answers in the
leave-one-sequence-out check on tuning, else the fewest of them; ties: the most found on tuning.

| variant | score | rule | theta | delta | tuning | leave-one-out: wrong + control | first false answer at theta, delta |
|---|---|---|---|---|---|---|---|
| objects, 8 groups, single view | s1 | b (margin selection) | 0.65 | 0.20 | 562 / 2 / 0 | 1 + 0 | 0.506, - |
| objects, 8 groups, single view | s1 with tolerance | b (margin selection) | 0.75 | 0.25 | 566 / 0 / 0 | **0 + 0** | 0.518, - |
| objects + top-view corners, 50 groups, top 5, single view | s1 | a | 0.75 | 0.05 | 967 / 1 / 0 | 0 + 2 | 0.739, 0.035 |
| objects + top-view corners, 50 groups, top 5, single view | s1 with tolerance | a | 0.75 | 0.05 | 978 / 1 / 0 | **0 + 0** | 0.738, 0.018 |
| objects + 64 top-view corners per view, 50 groups, top 5, growing horizon | s1 | b | 0.70 | 0.05 | 1070 / 0 / 0 | 0 + 2 | 0.677, - |
| objects + 64 top-view corners per view, 50 groups, top 5, growing horizon | s1 with tolerance | a | 0.75 | 0.05 | 1001 / 1 / 0 | 0 + 2 | 0.727, - |

Only two rows pass the leave-one-out check; the other four fail it in one fold (christ-church-02, section 18.3).
The margins of the objects + top-view rows are small (0.01-0.03 in theta).

### 18.1 Set-up

- **Hypothesis lists** (`tls_dense.py hyps`; vote and reference decision unchanged, configs/spires/e2e.toml, triples
  `ours_gpu_tri_comb`, TLS virtual-scan maps of the 5 m grid, 1 s submaps, forms B and Bc):
  1. objects, the reference list (8 groups; all 8 kept; first hypotheses equal to round 3 in 1,294 of 1,294);
  2. objects + top-view corners in one landmark set (candidate study, `docs/spires_candidates.md`, map of the
     candidate study), `engine.groups` = 50, top 5 kept; ORACLE coverage here 76.4% at K = 1 and 78.9% at K = 5
     (candidate study: 76.8 and 79.4%);
  3. growing horizon (round-7 values, L_max 60 m, d 10 m) of objects + the strongest 64 top-view corners per view,
     50 groups, top 5; coverage 84.4 / 87.4% (candidate study 85.1 / 87.5%);
  4. (tuning only) the growing horizon of the objects alone (8 groups).
- **Map side** (per site, built once): a nearest-neighbour tree (scipy cKDTree, processor) of the TLS cloud in
  0.05 m voxels (10.8-17.2 million points; build 1.1-3.3 s; 335-532 MB) and of the cloud in 0.5 m voxels (free
  space). Not the occupancy grid on the graphics processor of the brief: the tree gives exact distances and was
  faster to build for an offline test.
- **Query side**: the points of the 1 s submap that the front-end sees, 0.25 m voxels, 1-60 m from the sensor
  (median 34,800 points), and the range image of the query scan (64 rows over -52.1 to 52.1 deg, 1 deg columns,
  nearest return); `tls_dense.py qpts`. Above the ground: levelled height > (5th percentile within 15 m) + 0.5 m.
- **Scores** of every hypothesis at its pose (`tls_dense.py score`): s1 for tau 0.15, 0.3, 0.5 m and tau = 0.15 m
  + range x tan(2 deg), points within 20, 40, 60 m, all points or above the ground; the same with tolerance (the
  largest s1 over 27 pose offsets, x and y -0.4 / 0 / +0.4 m, heading -1.5 / 0 / +1.5 deg; 2,000 points); s2 free
  space (TLS points within 40 m put into the range image of the query scan: share in front of the measured surface
  by more than 0.3 m + 2% of the range, and share within that margin). s3 (top-view correlation) not done.
- **Labels** (evaluation only): class of a hypothesis against the truth (found: 2 m and 5 deg; wrong place: beyond
  15 m; near: between); control: every hypothesis against the map and the TLS cloud of another site.
- **Rules** a, b, c (c = reference rule or rule a) with theta 0.20-0.95 (step 0.05) and delta 0-0.30 (step 0.05).
  Selection on tuning: "max" = the strictest setting with at least 99% of the most found at 0 wrong places and 0
  control answers; "margin" = theta at least 0.1 above the highest wrong or control score that the rule could
  accept, then the delta with the most found (declared after the first leave-one-out run, which failed).
  Leave-one-sequence-out: the selection on 5 of the 6 tuning sequences, applied to the sixth; sums of the folds.
- Code: [tls_dense.py](../scripts/spires/tls_dense.py), [tls_dense_rules.py](../scripts/spires/tls_dense_rules.py)
  (new files; no change of `tls_e2e.py`, `tls_bench.py`, the engine or a method). Reports:
  `e2e/r9report_<list>.md` (tuning), `e2e/r9apply_val.md` (validation).

### 18.2 ORACLE: score of the first hypothesis by its class (tuning; median (p10, p90))

Objects, 8 groups, single view (first hypotheses: 641 true, 70 at 2-15 m, 565 false, 1,276 control):

| score | true | 2-15 m | false (beyond 15 m) | control | highest false or control | true above it |
|---|---|---|---|---|---|---|
| s1, tau 0.15 m, 60 m, above ground | 0.713 (0.339, 0.892) | 0.108 (0.033, 0.232) | 0.049 (0.016, 0.108) | 0.042 (0.017, 0.078) | 0.344 | 572 |
| **s1, tau 0.3 m, 60 m, above ground** | 0.941 (0.605, 0.987) | 0.224 (0.072, 0.425) | 0.100 (0.036, 0.212) | 0.091 (0.038, 0.160) | 0.509 | 606 |
| s1, tau 0.3 m, 60 m, all points | 0.938 (0.576, 0.987) | 0.194 (0.066, 0.422) | 0.110 (0.035, 0.222) | 0.091 (0.037, 0.173) | 0.583 | 574 |
| s1, tau 0.3 m, 20 m, above ground | 0.931 (0.587, 0.991) | 0.232 (0.062, 0.500) | 0.107 (0.017, 0.238) | 0.096 (0.021, 0.195) | 0.867 | 429 |
| s1, tau 0.5 m, 60 m, above ground | 0.975 (0.786, 0.996) | 0.352 (0.125, 0.575) | 0.168 (0.065, 0.330) | 0.152 (0.066, 0.254) | 0.741 | 594 |
| s1, tau growing with range, 60 m, above ground | 0.980 (0.851, 0.999) | 0.439 (0.148, 0.671) | 0.209 (0.093, 0.372) | 0.213 (0.109, 0.336) | 0.838 | 582 |
| s1 with tolerance, tau 0.3 m, 60 m, above ground | 0.944 (0.733, 0.987) | 0.280 (0.092, 0.488) | 0.120 (0.047, 0.252) | 0.106 (0.046, 0.184) | 0.641 | 610 |
| s2, free space: agree share | 0.185 (0.097, 0.336) | 0.030 (0.005, 0.092) | 0.018 (0.004, 0.043) | 0.021 (0.006, 0.044) | 0.207 | 262 |

s1 (tau 0.3 m, 60 m, above the ground) on the other lists:

| list | first hypotheses: true / 2-15 m / false / control | true | false | control | highest false or control | true above it |
|---|---|---|---|---|---|---|
| objects, growing horizon | 978 / 34 / 282 / 1294 | 0.882 (0.665, 0.969) | 0.160 (0.040, 0.292) | 0.089 (0.024, 0.179) | 0.675 | 866 |
| objects + top-view, single view | 989 / 20 / 285 / 1294 | 0.961 (0.904, 0.986) | 0.184 (0.114, 0.693) | 0.179 (0.104, 0.298) | 0.885 | 910 |
| objects + 64 top-view, growing horizon | 1092 / 17 / 185 / 1294 | 0.885 (0.738, 0.962) | 0.160 (0.080, 0.723) | 0.157 (0.079, 0.275) | 0.882 | 559 |

- **The score separates true and false first hypotheses well**: medians 0.88-0.96 against 0.09-0.18. The free-space
  share separates less (262 true first hypotheses above the highest false one, against 606 for s1).
- **The overlap is symmetry**: the false hypotheses with high scores are poses turned by 180 deg (some by 90 deg)
  about the centre of the large quadrangle of Christ Church, 60-100 m from the truth (for example truth (-89, -43),
  hypothesis (-16, -12), heading error 179.7 deg). With the objects they score up to 0.51; with the top-view
  corners, which find the turned pose often, up to 0.89 (true pose of the same query 0.90-0.97). In the tuning set
  only christ-church-02 has outdoor queries at Christ Church.
- **Re-ranking**: true places in the list but not first: 11 (objects, 8 groups), 32 (objects + top-view, top 5), 39
  (growing horizon, top 5); s1 puts 8, 31 and 38 of them first, and keeps 638 of 641, 989 of 989 and 1,091 of
  1,092 true first hypotheses first.

### 18.3 Rules on tuning, and the leave-one-sequence-out check

Score s1 (tau 0.3 m, 60 m, above the ground) without and with tolerance; found / near / wrong place; control
answers; "first false at": the highest theta (at the chosen delta) and the highest delta (at the chosen theta) at
which a wrong place or a control answer is accepted ("-": none at any delta):

| list | score | rule (selection) | theta, delta | tuning | control | first false at | leave-one-out: found / near / wrong, control |
|---|---|---|---|---|---|---|---|
| objects, single view | - | reference (vote ratio) | - | 440 / 1 / 0 | 0 | - | - |
| objects, single view | s1 | a (max) | 0.55, 0.30 | 579 / 2 / 0 | 0 | 0.506, - | 580 / 2 / 3, 0 |
| objects, single view | s1 | b (max) | 0.55, 0.30 | 593 / 4 / 0 | 0 | 0.506, - | 594 / 4 / 2, 0 |
| objects, single view | s1 | b (margin) | 0.65, 0.20 | 562 / 2 / 0 | 0 | 0.506, - | 567 / 3 / 1, 0 |
| objects, single view | s1 tol. | b (max) | 0.55, 0.30 | 628 / 5 / 0 | 0 | 0.518, 0.153 | 629 / 6 / 2, 0 |
| objects, single view | s1 tol. | **b (margin)** | 0.75, 0.25 | 566 / 0 / 0 | 0 | 0.518, - | **572 / 2 / 0, 0** |
| objects + top-view, single view | - | reference (vote ratio) | - | 164 / 0 / 0 | 0 | - | - |
| objects + top-view, single view | s1 | a (max) | 0.75, 0.05 | 967 / 1 / 0 | 0 | 0.739, 0.035 | 894 / 1 / 0, 2 |
| objects + top-view, single view | s1 | b (max) | 0.75, 0.05 | 993 / 1 / 0 | 0 | 0.739, 0.035 | 888 / 1 / 0, 6 |
| objects + top-view, single view | s1 | a (margin) | 0.90, 0.05 | 894 / 0 / 0 | 0 | 0.739, - | 861 / 1 / 0, 2 |
| objects + top-view, single view | s1 tol. | **a (max)** | 0.75, 0.05 | 978 / 1 / 0 | 0 | 0.738, 0.018 | **896 / 1 / 0, 0** |
| objects + top-view, single view | s1 tol. | b (max) | 0.75, 0.05 | 1007 / 1 / 0 | 0 | 0.738, 0.018 | 902 / 1 / 0, 2 |
| objects + top-view, single view | s1 tol. | a (margin) | 0.90, 0.05 | 901 / 0 / 0 | 0 | 0.738, - | 844 / 1 / 0, 5 |
| objects + 64 top-view, growing horizon | - | reference (vote ratio) | - | 135 / 2 / 0 | 0 | - | - |
| objects + 64 top-view, growing horizon | s1 | a (max) | 0.70, 0.05 | 1002 / 0 / 0 | 0 | 0.677, - | 950 / 0 / 0, 5 |
| objects + 64 top-view, growing horizon | s1 | b (max) | 0.70, 0.05 | 1070 / 0 / 0 | 0 | 0.677, - | 969 / 0 / 0, 2 |
| objects + 64 top-view, growing horizon | s1 | b (margin) | 0.80, 0 | 962 / 0 / 0 | 0 | 0.695, - | 914 / 0 / 0, 3 |
| objects + 64 top-view, growing horizon | s1 tol. | a (max) | 0.75, 0.05 | 1001 / 1 / 0 | 0 | 0.727, - | 921 / 1 / 0, 2 |
| objects + 64 top-view, growing horizon | s1 tol. | b (max) | 0.75, 0.05 | 1080 / 1 / 0 | 0 | 0.727, 0.025 | 972 / 1 / 0, 3 |
| objects, growing horizon | - | reference (vote ratio) | - | 764 / 6 / 0 | 0 | - | - |
| objects, growing horizon | s1 | b (max) | 0.70, 0.30 | 869 / 0 / 0 | 0 | 0.674, - | 897 / 1 / 5, 0 |
| objects, growing horizon | s1 | c (max) | 0.75, 0.15 | 919 / 6 / 0 | 0 | 0.675, - | 929 / 6 / 1, 0 |

All rows: `e2e/r9report_tune_*.md` (rules a, b, c; both selections).

- **On the whole tuning set every rule is clean** at its setting, and the gain is large: objects 440 to 562-628
  found; objects + top-view 164 (vote ratio) to 967-1,007; growing horizon 135 to 1,001-1,080 (of 1,294).
- **The leave-one-out check fails in one fold for most rows**: the fold that leaves out christ-church-02 chooses a
  lower theta (0.35-0.75) on the other five sequences, which have no symmetric quadrangle, and accepts 1-20 turned
  poses or control answers in christ-church-02. Only two rows pass (bold); the "margin" selection does not help,
  because the fold does not see the high false scores.
- **Margins**: with the top-view corners the first false answer lies at theta 0.68-0.74, close to the chosen 0.70-0.75.

### 18.4 Validation (run once with the frozen rules of section 18.0; 928 queries, 309 indoor, 619 outdoor)

Six frozen rows (three variants, each without and with the tolerance) were evaluated on the one validation run. The
validation set is closed for this question since then (lead, 2026-12-03): nothing after this section uses it.

| variant | score | rule | found / near / wrong | indoor | outdoor | control answers | vote ratio rule (reference) |
|---|---|---|---|---|---|---|---|
| objects, 8 groups, single view | s1 | b, 0.65 / 0.20 | 425 / 0 / **2** | 82 / 0 / 0 | 343 / 0 / 2 | 0 | 298 / 0 / 0, 0 |
| objects, 8 groups, single view | s1 tol. | b, 0.75 / 0.25 | 431 / 0 / **1** | 82 / 0 / 0 | 349 / 0 / 1 | 0 | 298 / 0 / 0, 0 |
| objects + top-view, 50 groups, single view | s1 | a, 0.75 / 0.05 | **771 / 1 / 0** | 206 / 1 / 0 | 565 / 0 / 0 | 0 | 116 / 0 / 0, 0 |
| objects + top-view, 50 groups, single view | s1 tol. | a, 0.75 / 0.05 | 778 / 1 / 0 | 208 / 1 / 0 | 570 / 0 / 0 | **4** | 116 / 0 / 0, 0 |
| objects + 64 top-view, growing horizon | s1 | b, 0.70 / 0.05 | 823 / 0 / **2** | 233 / 0 / 0 | 590 / 0 / 2 | 0 | 127 / 0 / 0, 0 |
| objects + 64 top-view, growing horizon | s1 tol. | a, 0.75 / 0.05 | **770 / 0 / 0** | 229 / 0 / 0 | 541 / 0 / 0 | 0 | 127 / 0 / 0, 0 |

For comparison (single view, validation, section 18 brief): BEVPlace++ fine-tuned on the development data
601 / 36 / 5; KISS-Matcher 295 / 3 / 0; our objects with the vote ratio rule 298 / 0 / 0.

- **Two rows are clean, four are not.** Clean: objects + top-view, single view, s1 (771 / 1 / 0, 83% found) and the
  growing horizon with tolerance (770 / 0 / 0). Neither of them passed the leave-one-out check on tuning (2 control
  answers each), and both rows that passed it fail on validation (objects 1 wrong place; objects + top-view with
  tolerance 4 control answers). The result at zero wrong places is not stable.
- **All 9 false answers are in christ-church-05, outdoors** (counted and classified once, before the lead closed
  the set; not used for any design): the 5 wrong places are poses turned by 180 deg, 65-79 m from the truth; the 4
  control answers are Christ Church queries against the Keble College cloud with tolerance.
- The free-space share does not separate the turned poses from the true ones (tuning, hypotheses with s1 > 0.6:
  violation share median 0.025 for true, 0.033 for wrong places; agree share 0.19 and 0.16); a tighter tau (0.15 m)
  separates them a little (median 0.81 against 0.47, but p10 0.44 against p90 0.62).

### 18.5 By distance to the nearest viewpoint of the TLS map, and single scans

Found / near / wrong of the frozen rules by the distance of the query to the nearest viewpoint (evaluation only):

| variant | score | tuning 0-2 m (440) | 2-5 m (678) | > 5 m (176) | validation 0-2 m (332) | 2-5 m (470) | > 5 m (126) |
|---|---|---|---|---|---|---|---|
| objects, single view | s1 | 249 / 1 / 0 | 296 / 1 / 0 | 17 / 0 / 0 | 186 / 0 / 2 | 217 / 0 / 0 | 22 / 0 / 0 |
| objects, single view | s1 tol. | 247 / 0 / 0 | 297 / 0 / 0 | 22 / 0 / 0 | 187 / 0 / 1 | 219 / 0 / 0 | 25 / 0 / 0 |
| objects + top-view, single view | s1 | 400 / 1 / 0 | 524 / 0 / 0 | 43 / 0 / 0 | 304 / 0 / 0 | 394 / 1 / 0 | 73 / 0 / 0 |
| objects + top-view, single view | s1 tol. | 402 / 1 / 0 | 531 / 0 / 0 | 45 / 0 / 0 | 305 / 0 / 0 | 398 / 1 / 0 | 75 / 0 / 0 |
| objects + 64 top-view, growing horizon | s1 | 405 / 0 / 0 | 571 / 0 / 0 | 94 / 0 / 0 | 309 / 0 / 1 | 415 / 0 / 1 | 99 / 0 / 0 |
| objects + 64 top-view, growing horizon | s1 tol. | 370 / 1 / 0 | 538 / 0 / 0 | 93 / 0 / 0 | 286 / 0 / 0 | 391 / 0 / 0 | 93 / 0 / 0 |

Single scans (tuning only; objects + top-view corners, scan map of the 5 m grid, 50 groups, top 5; the score uses
the points of the scan): first hypotheses 890 true, 19 at 2-15 m, 382 false, 1,291 control; s1 median 0.961 true
against 0.226 false and 0.224 control (highest false or control 0.867).

| score | rule (selection) | theta, delta | tuning | control | first false at | leave-one-out: found / near / wrong, control |
|---|---|---|---|---|---|---|
| - | vote ratio rule | - | 10 / 0 / 0 | 0 | - | - |
| s1 | a (max) | 0.65, 0.15 | 843 / 1 / 0 | 0 | 0.533, 0.142 | **819 / 1 / 0, 0** |
| s1 | b (max) | 0.85, 0.10 | 818 / 0 / 0 | 0 | 0.825, 0.057 | 795 / 1 / 1, 2 |
| s1 tol. | a (max) | 0.80, 0.10 | 833 / 1 / 0 | 0 | 0.794, 0.077 | **795 / 2 / 0, 0** |
| s1 tol. | b (max) | 0.85, 0.05 | 861 / 1 / 0 | 0 | 0.836, 0.020 | 811 / 2 / 2, 5 |

With single scans, rule a passes the leave-one-out check with both scores (no validation run for single scans).

### 18.6 Time and memory of the check (offline, processor)

- Map: nearest-neighbour tree of the 0.05 m TLS cloud, 335-532 MB per site, built in 1.1-3.3 s (plus the 0.5 m
  tree for the free space, under 10 MB).
- Query: about 34,700 points (0.25 m voxels, 1-60 m). s1 of one hypothesis: 15-30 ms median (4 threads of a
  shared processor; 15.4 ms on the validation run); the tolerance variant adds 24-70 ms (27 offsets, 2,000 points);
  the free space 4 ms. Per query (5 hypotheses): s1 80-160 ms, with tolerance 230-520 ms. Vote: 2.0 ms (objects,
  8 groups), 3.3 ms (objects + top-view, 50 groups), 22 ms (growing horizon).
- **Graphics processor** (part 2, item 5; [tls_dense_gpu.py](../scripts/spires/tls_dense_gpu.py), a benchmark, not
  used by any result; Christ Church, the largest site, 150 tuning queries): grid of 0.1 m cells, a cell is "near" if
  its centre lies within 0.3 m of an occupied 0.1 m voxel of the TLS cloud (4.5 million voxels, 30.3 million near
  cells). Sparse grid (sorted keys, binary search): 231 MB, built in 0.6 s. Dense grid (one bit per cell of the
  bounding box): 769 MB, built in 0.6 s more. Per query (K = 5, about 22,500 points above the ground): s1 0.24 ms
  (sparse) and 0.17 ms (dense); the 27 offsets add 0.28 and 0.26 ms. Against the processor tree: mean absolute
  difference of s1 0.022, correlation 0.997. The build peaks at 17 GB of graphics memory (dilation in chunks of 2
  million voxels; smaller chunks lower it). The reverse check (projection of 20,000-50,000 map points per
  hypothesis into the range image) is not measured on the graphics processor; it is of the same kind of work.

### 18.7 Part 2 (tuning only): enlarged negatives, two-sided score, margin policy, top-view corners alone

Request of the lead after the validation run (2026-12-03). All on the 1,294 tuning queries; the top 5 hypotheses of
every query ([tls_dense_part2.py](../scripts/spires/tls_dense_part2.py), `tls_dense.py score2` and `table2`; s1 on
a fixed subsample of 8,000 query points).

- **Negatives**: every hypothesis of the top 5 more than 15 m from the truth at the own site, and every hypothesis of
  the top 5 of the control queries against **both** other sites (forms Bc and Bc2).
- **Reverse check**: the TLS points (0.5 m voxels) above the ground within 40 m of the pose, put into the range
  image of the query scan: confirmed (within 0.3 m + 2% of the range of the measured surface), in free space (in
  front of it, or in a cell without a return), occluded (behind it; not counted). Shares of confirmed and free.
- **Evidence** of the query: points above the ground within 60 m, azimuth sectors of 10 deg with at least 10 of
  them, and the ratio of the horizontal eigenvalues of their spread (about 0 for one wall).
- **Rule** (one threshold): accept the hypothesis with the highest score S of the top 5 if its vote bound holds and
  S >= theta, with theta = the largest negative S of the calibration sequences + a margin of 0.05 or 0.10.
  Scores: S1 = s1; S1t = s1 with tolerance; S2 = min(s1, confirmed share); S3 = s1 x (1 - free share);
  S4 = min(s1, s1 of the points more than 4 m above the ground). Leave-one-sequence-out: theta from the negatives of
  5 sequences, applied to the sixth.

Hypotheses of the top 5 by label, objects + top-view corners, single view (median (p10, p90)):

| quantity | true (2,000) | 2-15 m (1,396) | wrong, own site (3,074) | control, both sites (12,940) | largest negative |
|---|---|---|---|---|---|
| s1 (0.3 m) | 0.875 (0.368, 0.979) | 0.309 (0.161, 0.462) | 0.194 (0.100, 0.585) | 0.160 (0.084, 0.258) | 0.880 |
| s1 (0.15 m) | 0.632 (0.193, 0.883) | 0.166 (0.078, 0.280) | 0.097 (0.048, 0.358) | 0.079 (0.040, 0.138) | 0.700 |
| s1 with tolerance | 0.915 (0.498, 0.980) | 0.356 (0.188, 0.510) | 0.222 (0.119, 0.657) | 0.181 (0.099, 0.298) | 0.899 |
| s1, points 4 m above the ground | 0.907 (0.282, 0.990) | 0.230 (0.103, 0.428) | 0.138 (0.052, 0.528) | 0.090 (0.039, 0.194) | 0.887 |
| map points confirmed | 0.500 (0.253, 0.698) | 0.193 (0.089, 0.344) | 0.159 (0.054, 0.483) | 0.076 (0.033, 0.215) | 0.804 |
| map points in free space | 0.500 (0.302, 0.747) | 0.807 (0.656, 0.911) | 0.841 (0.517, 0.946) | 0.924 (0.785, 0.967) | - |

**Largest negative per fold** (calibration on the other 5 sequences), s1: 0.88 in the five folds whose calibration
holds christ-church-02, **0.51 in the fold that leaves christ-church-02 out**; the same pattern for every list and
score (S1t 0.90 / 0.54; growing horizon 0.88 / 0.49; top-view corners alone 0.89 / 0.54).

**What the high-scoring negatives are**: of the 303 negatives with s1 >= 0.6, **all 303 are in christ-church-02;
295 are own-site poses turned by 90 or 180 deg** (the symmetric quadrangle) **and 8 are control hypotheses** of
the same sequence. They are not queries that see one wall:

| quantity (median (p10, p90)) | true hypotheses with s1 >= 0.6 | negatives with s1 >= 0.6 |
|---|---|---|
| s1 (0.3 m) | 0.954 (0.717, 0.984) | 0.728 (0.625, 0.819) |
| s1 (0.15 m) | 0.807 (0.440, 0.896) | 0.465 (0.349, 0.612) |
| s1, points 4 m above the ground | 0.968 (0.740, 0.993) | 0.698 (0.552, 0.795) |
| map points confirmed | 0.595 (0.367, 0.720) | 0.498 (0.364, 0.687) |
| map points in free space | 0.405 (0.280, 0.633) | 0.502 (0.313, 0.636) |
| query points above the ground | 30,180 (19,318, 38,120) | 22,408 (19,282, 25,108) |
| azimuth sectors with points (of 36) | 36 (35, 36) | 36 (33, 36) |
| horizontal spread ratio | 0.378 (0.227, 0.742) | 0.267 (0.153, 0.376) |

The turned pose agrees with the map from both sides: the reverse check confirms 50% of the map points it should
see (true pose 60%) and sees through 50% (true 41%). The queries see all directions. Every quantity overlaps.

Rule with a margin above the largest negative (found / near / wrong place on tuning, 0 control answers in every
row on the whole set; leave-one-out sums):

| list | score | margin | largest negative | theta | tuning | leave-one-out: found / near / wrong, control |
|---|---|---|---|---|---|---|
| objects + top-view, single view | S1 | 0.05 | 0.880 | 0.930 | **837 / 0 / 0** | 900 / 1 / 5, 9 |
| objects + top-view, single view | S1 | 0.10 | 0.880 | 0.980 | 184 / 0 / 0 | 404 / 1 / 5, 7 |
| objects + top-view, single view | S1t | 0.05 | 0.899 | 0.949 | 700 / 0 / 0 | 805 / 1 / 5, 21 |
| objects + top-view, single view | S2 | 0.05 | 0.766 | 0.816 | 6 / 0 / 0 | 185 / 0 / 25, 0 |
| objects + top-view, single view | S3 | 0.05 | 0.614 | 0.664 | 193 / 0 / 0 | 344 / 0 / 7, 1 |
| objects + top-view, single view | S4 | 0.05 | 0.880 | 0.930 | 815 / 0 / 0 | 894 / 1 / 5, 7 |
| top-view corners alone (96), single view | S1 | 0.05 | 0.890 | 0.940 | **786 / 0 / 0** | 856 / 0 / 6, 9 |
| top-view corners alone (96), single view | S1t | 0.05 | 0.903 | 0.953 | 656 / 0 / 0 | 767 / 0 / 5, 24 |
| top-view corners alone (96), single view | S3 | 0.05 | 0.596 | 0.646 | 272 / 0 / 0 | 408 / 0 / 4, 4 |
| objects + 64 top-view, growing horizon | S1 | 0.05 | 0.876 | 0.926 | 398 / 0 / 0 | 581 / 0 / 1, 5 |
| objects + 64 top-view, growing horizon | S1t | 0.05 | 0.888 | 0.938 | 363 / 0 / 0 | 531 / 0 / 3, 17 |
| objects + 64 top-view, growing horizon | S3 | 0.05 | 0.545 | 0.595 | 288 / 0 / 0 | 460 / 0 / 1, 1 |

All rows and the evidence variants: `e2e/r9p2_tune_*.md`.

- **No rule passes the leave-one-out check.** In the fold without christ-church-02 the calibration holds no
  symmetric place (largest negative 0.21-0.59, by score and list), so theta stays far below the turned poses of
  christ-church-02 (up to 0.88), and they pass. No condition of this round removes them: the two-sided scores (S2, S3) make the separation
  worse (S2: true median 0.48 against negatives up to 0.77), and the evidence quantities do not differ.
- **The price of the margin on the whole tuning set**: theta = 0.93 (largest negative 0.88 + 0.05) keeps 837 of
  1,294 found (65%; 0 near, 0 wrong, 0 control) for objects + top-view, single view; a margin of 0.10 keeps 184.
  The growing horizon keeps fewer (398): its hypothesis poses are less precise (s1 of the true hypotheses 0.64
  median, single view 0.88).
- **Top-view corners alone** (strongest 96 per query, 50 groups): 786 found at the same rule against 837 with the
  objects (94%); ORACLE coverage 75.4 / 78.4% against 76.8 / 79.4% at K = 1 / 5 (candidate study). The objects
  front-end (198 ms per submap) adds about 6% found at this rule.

### 18.8 Part 3 (tuning only): symmetry partners from the map, checked with the query points

Request of the lead (2026-12-03): recommendation (a) of the part-2 reading, extended. Code:
[tls_dense_part3.py](../scripts/spires/tls_dense_part3.py) (`partners`, `score3`, `table3`).

**Map-only step** (per site; no query, no ground truth of a query): the virtual 1 s submaps of the TLS viewpoints
(5 m grid) as queries against their own map (objects + top-view corners, 50 groups, top 10). A hypothesis more than
5 m or 30 deg from the viewpoint pose with s1 >= 0.5 (virtual-scan points against the TLS cloud) gives a partner
transform S = T_partner T_viewpoint^-1.

| site | viewpoints | marked (s1 >= 0.5) | marked (s1 >= 0.6) | partner transforms | build time |
|---|---|---|---|---|---|
| Christ Church | 359 | 129 (36%) | 87 (24%) | 397 (167 at 0.6) | 18 s |
| Keble College | 217 | 0 | 0 | 0 | 10 s |
| Observatory Quarter | 134 | 0 | 0 | 0 | 7 s |

The partners of Christ Church cluster into turns by -90, +90 and 180 deg about one centre, (-50 to -55, -25 to
-30) in site coordinates: the large quadrangle (median s1 of the partners 0.58 at 0.3 m, 0.45 at 0.15 m; median
distance to the viewpoint 49 m). The map-only step finds the quadrangle; the direct diagnosis of the brief was
not needed. Storage: 397 transforms of 128 bytes (about 51 kB) for the site.

**Query step**: for each of the top 5 hypotheses T of a query, the partner transforms S of the viewpoints within 5
or 10 m of T give the candidates S T (duplicates within 2 m and 10 deg removed); all candidates are scored with
the query points: s1 at 0.3 and 0.15 m, each without and with the 27 pose offsets. Rule: the best candidate
(refuse-only: among the top 5; answer: among all candidates) is accepted if its vote bound holds, s >= theta and
s - (best candidate more than 5 m away, partners included) >= delta. Calibration: delta from the grid 0-0.30 (most
found), theta = the largest negative that passes the margin delta + 0.05. Negatives as in part 2 (own-site
hypotheses beyond 15 m; control queries against both other sites).

Objects + top-view corners, single view (1,294 tuning queries; 0 control answers on the whole set in every row):

| score | variant | partners (radius, s1 >=) | delta | largest remaining negative | theta | tuning | leave-one-out: found / near / wrong, control | fold without christ-church-02: wrong, control, largest negative |
|---|---|---|---|---|---|---|---|---|
| s1 0.3 m | refuse | none | 0.05 | 0.743 | 0.793 | 980 / 0 / 0 | 904 / 1 / 0, 11 | 0, 11, 0.45 |
| s1 0.3 m | refuse | 10 m, 0.5 | 0 | 0.743 | 0.793 | 983 / 0 / 0 | 904 / 1 / 0, 11 | 0, 11, 0.45 |
| s1 0.3 m | answer | 10 m, 0.5 | 0 | 0.743 | 0.793 | 984 / 0 / 0 | 904 / 1 / 0, 11 | 0, 11, 0.45 |
| s1 0.15 m | refuse | none | 0.15 | 0.492 | 0.542 | 974 / 0 / 0 | 991 / 1 / 5, 13 | 5, 13, 0.27 |
| s1 0.15 m | answer | 10 m, 0.5 | 0.15 | 0.492 | 0.542 | 974 / 0 / 0 | 991 / 1 / 2, 12 | 2, 12, 0.27 |
| s1 0.3 m, tol. | refuse | none | 0.05 | 0.761 | 0.811 | 986 / 0 / 0 | 997 / 1 / 5, 23 | 5, 23, 0.53 |
| s1 0.3 m, tol. | answer | 10 m, 0.5 | 0 | 0.761 | 0.811 | 991 / 0 / 0 | 998 / 1 / 4, 19 | 4, 19, 0.55 |
| s1 0.15 m, tol. | refuse | 10 m, 0.5 | 0.15 | 0.496 | 0.546 | 983 / 0 / 0 | 982 / 1 / 1, 19 | 1, 19, 0.30 |
| s1 0.15 m, tol. | answer | 10 m, 0.5 | 0.15 | 0.496 | 0.546 | 983 / 0 / 0 | 983 / 1 / 1, 19 | 1, 19, 0.30 |

All rows (5 m radius, partner s1 >= 0.6): `e2e/r9p3_tune_objects+topview@r03_g50_sub.md`. In the five other folds
every row gives 0 wrong places and 0 control answers.

- **Own-site symmetry is handled**: with the margin delta against the best other place, s1 at 0.3 m gives 0 wrong
  places in every fold, also in the fold without christ-church-02. The partners add little on tuning (980 to 984
  found; 1 answer from a partner pose, found), because the true pose and the turned pose are both in the top 5 in
  most queries; they matter only when the true pose is missing from the list.
- **The remaining failure is another site**: the 11 control answers of the fold without christ-church-02 are
  Christ Church queries of the quadrangle against the map of **Keble College** (form Bc), most of them at one
  area of Keble (x -14 to -36, y -37 to -58), s1 0.52-0.72 at 0.3 m with gaps of 0.08-0.42 to the next place: a
  similar quadrangle of another college, not a symmetry of one map. Keble College has no partners, so the map-only step
  cannot mark it. The largest remaining negative on the whole set (0.743) is an own-site pose turned by 90 deg with
  a gap of 0.09.
- **Tighter tau**: at 0.15 m these control hypotheses drop to 0.27-0.49 (true poses: median 0.81 among the high
  ones), but the calibration of the fold without christ-church-02 (largest negative 0.27) is still below them:
  12-13 control answers and 2-5 wrong places.
- **Price**: theta 0.793 and delta 0.05 keep 980-984 of 1,294 found (76%) at 0 wrong and 0 control on the whole
  tuning set (part 2 without the margin delta: 837).
- **Cost**: partner poses for 1,101 of 3,882 query-map pairs (median 17, p90 32 extra candidates there; none away
  from Christ Church); on the processor 15.6 ms per candidate with both taus and the 27 offsets (4 threads); on the
  graphics processor about 0.1 ms per candidate (section 18.6).

Other lists (tuning; same rule and calibration; selected rows, all rows in `e2e/r9p3_tune_*.md`):

| list | score | variant | partners | delta | largest remaining negative | theta | tuning | leave-one-out: found / near / wrong, control | fold without christ-church-02: wrong, control |
|---|---|---|---|---|---|---|---|---|---|
| top-view corners alone (96), single view | s1 0.3 m | refuse | none | 0 | 0.788 | 0.838 | 967 / 0 / 0 | 976 / 0 / 6, 16 | 6, 16 |
| top-view corners alone (96), single view | s1 0.15 m | refuse | 10 m, 0.5 | 0.15 | 0.524 | 0.574 | 958 / 0 / 0 | 963 / 0 / 1, 7 | 1, 7 |
| top-view corners alone (96), single view | s1 0.3 m, tol. | refuse | none | 0 | 0.797 | 0.847 | 971 / 0 / 0 | 873 / 0 / 0, 9 | 0, 9 |
| objects + top-view, single scans | s1 0.3 m | refuse | 10 m, 0.5 | 0.10 | 0.782 | 0.832 | 821 / 0 / 0 | 848 / 2 / 8, 5 | 8, 5 |
| objects + top-view, single scans | s1 0.15 m, tol. | refuse | 10 m, 0.5 | 0.20 | 0.518 | 0.568 | 793 / 1 / 0 | 818 / 2 / 2, 4 | 2, 4 |
| top-view corners alone (96), single scans | s1 0.3 m | refuse | 10 m, 0.5 | 0.05 | 0.836 | 0.886 | 704 / 0 / 0 | 717 / 0 / 6, 11 | 6, 11 |
| objects + 64 top-view, growing horizon | s1 0.3 m | refuse | none | 0.05 | 0.667 | 0.717 | 1063 / 0 / 0 | 1081 / 0 / 1, 5 | 1, 5 |
| objects + 64 top-view, growing horizon | **s1 0.15 m** | **refuse** | **none** | **0.20** | **0.246** | **0.296** | **1052 / 1 / 0** | **1018 / 0 / 0, 0** | **0, 0** |
| objects + 64 top-view, growing horizon | s1 0.15 m | refuse | 10 m, 0.5 | 0.20 | 0.000 | 0.050 | 1053 / 2 / 0 | 1056 / 1 / 0, 9 | 0, 9 |
| objects + 64 top-view, growing horizon | s1 0.15 m, tol. | refuse | 10 m, 0.5 | 0.10 | 0.459 | 0.509 | 1041 / 0 / 0 | 1000 / 0 / 0, 6 | 0, 6 |

- **One row passes the leave-one-out check with the enlarged negatives**: the growing horizon (objects + 64
  top-view corners per view), s1 at 0.15 m, margin delta 0.20 to the best other place, theta = largest remaining
  negative + 0.05 (0.30 on the whole set; 0.26-0.47 in the folds), without partners: 0 wrong places and 0 control
  answers in every fold (1,018 found in the folds); on the whole tuning set 1,052 / 1 / 0 (81% of 1,294). The joined
  query of the walk sees beyond the quadrangle, and the tight tau separates the turned and the similar places.
  Not validated (the validation set is closed for this question).
- With partners in that row, no negative passes the margin any more, so theta falls to the safety value 0.05 and
  the fold without christ-church-02 accepts 9 control answers: a rule that rests on the margin alone is not safe.
- The single view (with or without objects) and the single scans keep failing in the fold without
  christ-church-02 (0-24 wrong places and 2-36 control answers, by row): the other-college quadrangle (control) and,
  for single scans, turned poses that the partners do not reach.
- Top-view corners alone, single view: 958-971 found on tuning against 974-991 with the objects (97-98%).

### 18.9 Reading and recommendation

1. **The points carry the missing information.** At the true pose 88-96% of the query points (above the ground)
   lie within 0.3 m of the TLS cloud; at a false pose or against another site 9-18% (medians). Validation (closed
   since): single view, objects + top-view corners, 771 / 1 / 0 with 0 control answers in one frozen row
   (BEVPlace++ fine-tuned 601 / 36 / 5), but 4 of 6 frozen rows were not clean.
2. **Two kinds of look-alike places** give the high negatives, both in the one tuning sequence christ-church-02:
   poses turned by 90 or 180 deg in the symmetric quadrangle of Christ Church (own site), and the quadrangle of
   Keble College for Christ Church queries (control). Two-sided and evidence conditions do not remove them (part 2).
3. **Own-site symmetry is solved by a margin to the best other place**; the map-only partners find the quadrangle
   (Christ Church: turns by 90, 180, 270 deg about one centre; none at the other sites) and add rivals where the
   true pose is missing, but on tuning they change little (part 3).
4. **The other-college look-alike is the remaining risk for the single view**: no score separates it with a margin
   that a calibration without christ-church-02 can set.
5. **The growing horizon passes**: objects + 64 top-view corners per view, s1 at 0.15 m, margin 0.20 to the best
   other place, theta = largest remaining negative + 0.05: 0 wrong places and 0 control answers in every
   leave-one-out fold, 1,052 of 1,294 found on tuning (81%). It is the only rule of the night with a demonstrated
   margin; it needs a fair test on data that has not seen a dense rule (the validation set is closed).
6. **Lean system**: the top-view corners alone reach 94-98% of the found answers of objects + top-view.
7. **Recommendation** (the user decides the design; nothing is in the engine): take the growing horizon with the
   tight-tau check and the margin as the candidate design; test it on new data (or the locked sites, when the user
   opens them); for the single view, a cross-site look-alike test (the virtual scans of each map against the other
   maps, as the partners within one map) is the next step; check on the graphics processor (about 0.1 ms per
   candidate).

## 19. Round 10: decision rules from the landmark map and the hypothesis list only

User decision of 2026-12-03: the full point cloud is not wanted on the robot. Rules may use only the landmark map
and the engine's hypothesis list; no TLS points. The scan-point check of round 9 stays as an upper reference.
Tuning set only (1,294 queries); the validation set is closed; offline
([tls_lmrules.py](../scripts/spires/tls_lmrules.py)); no engine change.

### 19.0 Rules and policy (written before the first rule run)

- **Variants** (single view unless noted; triples `ours_gpu_tri_comb`, TLS virtual-scan maps of the 5 m grid, 1 s
  submaps): A objects, list of 8; B top-view corners alone (strongest 96 per query), list of 50; C objects +
  top-view corners, list of 50; D growing horizon (round-7 values), objects + 64 top-view corners per view, list
  of 50. Full lists stored (`tls_dense.py hyps --k 50 --suffix _k50`).
- **Test 1, vote margin.** v = the group's count: the number of unique matched landmarks at the group's pose
  (engine count radius), the quantity of the present ratio rule. Other place: a group more than 5 m from the first
  (also reported: or turned by more than 30 deg). Rules on the first hypothesis: v >= theta and v - v_other >=
  delta; v >= theta and v / v_other >= rho (v_other = best v at another place, 0 if none).
- **Test 2, landmark count at a tight radius.** At each of the top 5 hypothesis poses (engine pose, no re-fit):
  c_r = number of map landmarks of the merged site map (same landmark type) that are the nearest neighbour of a
  query landmark within r (each map landmark counted once), r = 0.3, 0.5, 1.0 m. Scores: c; c / n (n = query
  landmarks); excess = c - chance, chance = mean c_r at 8 moved copies of the pose (shifts of 6 m in 4
  directions and one diagonal, turns of 90, 180, 270 deg about the pose). Rule a: the vote order stays; rule b:
  the score re-ranks the top 5; accept if s >= theta and s - (best s at another place among the top 5) >= delta.
- **Combined**: test 1 (v - v_other >= delta1) and test 2 rule a with the best test-2 score (s >= theta, gap >=
  delta2).
- **Policy (as round 9)**: delta (or rho) from a fixed grid, the value with the most found answers; theta = the
  largest negative score that passes the delta (or rho) condition, plus a margin: +2 for counts and excess, +0.05
  for shares. Negatives: own-site hypotheses more than 15 m from the truth, and control queries against both
  other sites. Grids: delta1 0-30, rho 1.0-4.0, delta for counts 0-12, for shares 0-0.2.
- **Leave-one-sequence-out**: delta and theta calibrated on 5 of the 6 tuning sequences (queries and their control
  queries), applied to the sixth. A rule passes only with 0 wrong places and 0 control answers in every fold.
- **Report**: found / near / wrong, control answers, indoor / outdoor, leave-one-out, oracle medians of the score
  (first hypothesis: true / wrong own site / control), type of the strongest negatives (own-site turn in the
  Christ Church quadrangle, Keble look-alike, other). References: the present vote rule; the scan-point rows of
  round 9 (967 / 1 / 0 single view, 1,052 / 1 / 0 growing horizon).

### 19.1 The fall from 456 to 164 (variant C, present rule, list of 8 against list of 50)

295 queries are accepted with the list of 8 and refused with the list of 50. In all 295 the first hypothesis is
the same place (< 2 m), and the ratio refuses them (the bound holds). The second group of the list is at the same
place (within 5 m) in 249 of the 295, but such groups do not count against the ratio (it merges 5 m). The group
that refuses them lies more than 5 m away (median 28 m) and is among the first 8 groups of the list of 50 in 287
of 295: the longer list changes the groups and their counts, and a group at another place reaches a third of
the first count.

### 19.2 Results (tuning; found / near / wrong place; 0 control answers on the whole set in every row)

Best rows that pass the leave-one-out check (0 wrong places and 0 control answers in every fold); all rows,
including those that fail: `e2e/r10report_tune.md`.

| variant | rule | value, theta | tuning | indoor / outdoor | leave-one-out | oracle median: true / wrong / control | strongest negatives |
|---|---|---|---|---|---|---|---|
| A objects, 8 | present vote rule | - | 440 / 1 / 0 | | - | | |
| A objects, 8 | test 1, v - v_other | 15, 22 | 508 / 4 / 0 | 4 / 504 | fails: 1 control | 34 / 9 / 9 | controls (Christ Church on Observatory) |
| A objects, 8 | **test 2 b, c at 1.0 m** | 12, 30 | **466 / 5 / 0** | 1 / 465 | 467 / 6 / 0, 0 | 38 / 11 / 11 | controls (Observatory on Keble, Keble on Observatory), own site |
| B top-view alone, 50 | present vote rule | - | 1 / 0 / 0 | | - | | |
| B top-view alone, 50 | test 1, v - v_other | 15, 48 | 795 / 0 / 0 | 41 / 754 | fails: 2 control | 72 / 35 / 35 | controls (Christ Church on Observatory) |
| B top-view alone, 50 | **test 2 b, excess at 0.3 m** | 8, 20.6 | **891 / 0 / 0** | 42 / 849 | 896 / 0 / 0, 0 | 38.4 / 8.8 / 9.1 | Keble look-alike, controls |
| C objects + top-view, 50 | present vote rule (list of 8) | - | 164 / 0 / 0 (456 / 1 / 0) | | - | | |
| C objects + top-view, 50 | test 1, v - v_other | 15, 102 | 791 / 6 / 0 | 15 / 776 | fails: 2 wrong | 140 / 54 / 50 | own site (Observatory), controls |
| C objects + top-view, 50 | test 2 a, c at 0.3 m | 8, 20 | 927 / 2 / 0 | 55 / 872 | 927 / 2 / 0, 0 | 60 / 7 / 7 | Keble look-alike, own site |
| C objects + top-view, 50 | **test 2 b, excess at 0.3 m** | 5, 18.8 | **953 / 1 / 0** | 55 / 898 | 942 / 1 / 0, 0 | 57.1 / 7.9 / 7.8 | controls, Keble look-alike |
| C objects + top-view, 50 | combined (test 1 and test 2 a) | 0 / 5, 18.8 | 934 / 1 / 0 | 55 / 879 | fails: 1 control | | |
| D growing horizon, 50 | present vote rule | - | 135 / 2 / 0 | | - | | |
| D growing horizon, 50 | test 1, v - v_other | 30, 250 | 861 / 6 / 0 | 95 / 766 | fails: 2 wrong, 27 control | 367 / 147 / 122 | own-site turns at Christ Church, Keble look-alike |
| D growing horizon, 50 | test 2 b, c at 0.3 m | 8, 41 | 1078 / 4 / 0 | 144 / 934 | 1072 / 4 / 0, 0 | 116 / 20 / 16 | Keble look-alike |
| D growing horizon, 50 | **test 2 b, excess at 0.3 m** | 8, 35.9 | **1086 / 4 / 0** | 144 / 942 | 1079 / 4 / 0, 0 | 110 / 15.2 / 12.2 | Keble look-alike |
| reference: scan points, round 9 | single view, s1 | | 967 / 1 / 0 | | fails | | |
| reference: scan points, round 9 | growing horizon, s1 at 0.15 m | | 1052 / 1 / 0 | | passes | | |

- **Test 1 (vote margin) never passes**: the vote count at the engine radius does not separate the look-alike
  places with a margin (true 34-367 against wrong and control 9-147, medians). The turn condition (other place
  also when turned by more than 30 deg) changes at most 1 found and 1 control answer.
- **Test 2 at a tight radius passes** for every variant: the counts within 0.3 m (or 1.0 m for the objects alone)
  at the engine pose separate the true place (median 38-116) from the look-alikes (7-20). Several neighbouring
  rows pass too (variant C: 4 rows with 909-953 found), so the best row is not an isolated choice; it is still the
  best of 18 rows per variant, chosen on tuning.
- **The landmark rule matches the scan-point check**: C 953 against 967 (single view; the scan-point row failed
  the leave-one-out check), D 1,086 against 1,052. Without the objects (B) 891, 93% of C.
- The combined row (test 1 and test 2) gives no gain and fails by 1 control answer.
- Indoors stays weak: 1-144 found of 321 indoor queries.

### 19.3 Cost

- Test 2 on the processor (cKDTree of the map landmarks per type; 5 poses and 40 moved copies for the chance
  count; the time includes reading the query landmarks): median 1.3 ms (A), 1.7 ms (B), 3.1 ms (C), 8.3 ms (D)
  per query. The count c alone needs the 5 poses only.
- An engine option would need: the unique-match count of `kernels_tri` at a second, tight radius (0.3 m) for the
  top 5 groups at their pooled poses, and for the excess the moved copies (as the shifts of the local term);
  no new data on the robot beyond the landmark map.

### 19.4 Follow-up ideas (not started)

- Frozen test-2 rule on new data (the validation set is closed for this question).
- Indoor queries: the counts stay low indoors; a denser indoor landmark set is needed.
- The engine option of 19.3 with the timing on the graphics processor.

## 20. Round 11: a likelihood-ratio decision rule from the landmark map and the hypothesis list

User direction of 2026-12-03: a principled vote decision rule; no TLS points on the robot (final); objects and
top-view corners both stay. Tuning only, offline ([tls_llr.py](../scripts/spires/tls_llr.py)), variants A-D of
section 19, no engine change.

### 20.0 Rule and policy (written before the first rule run)

- **Model** per query landmark i at a hypothesis pose T (engine pose, no re-fit): d_i = offset to the nearest map
  landmark of the same type in the merged site map, each map landmark used once (the closest query landmark keeps
  it), assignment gate 1.5 m. Inlier with probability p_d and offset density N(0, sigma^2 I) (3-D; for the top-view
  corners also the 2-D form, horizontal offsets); otherwise clutter, a Poisson process of map landmarks of the type
  with the local density lambda_i at T q_i.
- **Score**: l_i = log((1 - p_d) + p_d f(d_i) / lambda_i) if d_i <= 3 sigma, else log(1 - p_d); S(T) = sum of l_i.
  Under the clutter null E[exp(S)] = 1 (for independent l_i).
- **Decision**: accept the candidate if S_c - logsumexp(S of the top-5 hypotheses at other places (more than 5 m
  from the candidate), log H) >= log((1 - eps) / eps). H = the number of tests of the engine's present bound
  (decide_nfa: the larger of the fits and the map views), recovered from the stored bound. Rule a: candidate = the
  first hypothesis of the vote; rule b: the hypothesis with the largest S among the top 5. eps = 1e-2, 1e-3, 1e-4;
  no other threshold.
- **Detector statistics** p_d and sigma per landmark type (objects, top-view corners), measured on tuning at the
  true pose (evaluation quantity): sigma = median offset of the assigned pairs within 1 m divided by 1.538 (3-D;
  1.177 for 2-D); p_d = (share within 3 sigma - expected clutter share) / (1 - clutter share). Also measured at the
  engine pose of true first hypotheses (the rule runs at the engine pose; its pose error adds to the offsets).
  Leave-one-sequence-out: statistics from 5 sequences, rule applied to the sixth.
- **Local density** lambda_i: map landmarks of the type within 3 m of T q_i (including a matched one), per m^3
  (per m^2 for the 2-D form); compared with the density from the moved copies of round 10.
- **Growing horizon (D)**: the same sum over the landmarks of all views. Labelled correction for the dependence of
  views (stated reason: one landmark seen from several views is counted several times): effective landmarks = one
  per cluster of query landmarks of the same type within 0.5 m.
- **Report**: found / near / wrong, control answers (both other sites), indoor / outdoor, leave-one-out (pass: 0
  wrong and 0 control in every fold), calibration (observed false-answer shares against eps), the strongest
  negatives (margin, type), time per query; beside the present vote rule and the best test-2 rows of round 10.

### 20.1 Part 0: found and chance counts of test 2 (round 10; first hypothesis; medians)

| variant | r (m) | c, true first | chance (8 moved copies) | ratio | c, wrong own site | c, control |
|---|---|---|---|---|---|---|
| A objects, 8 | 0.3 / 0.5 / 1.0 | 12 / 23 / 39 | 0.25 / 1.12 / 5.50 | 48 / 20 / 7.1 | 3 / 7 / 10 | 3 / 6 / 10 |
| B top-view alone, 50 | 0.3 / 0.5 / 1.0 | 40 / 59 / 76 | 1.38 / 4.75 / 16.75 | 29 / 12 / 4.5 | 8 / 19 / 40 | 8 / 19 / 40 |
| C objects + top-view, 50 | 0.3 / 0.5 / 1.0 | 60 / 100 / 142 | 2.12 / 7.00 / 27.75 | 28 / 14 / 5.1 | 7 / 19 / 50 | 7 / 18 / 51 |
| D growing horizon, 50 | 0.3 / 0.5 / 1.0 | 116 / 227 / 364 | 5.12 / 17.88 / 73.00 | 23 / 13 / 5.0 | 17 / 47 / 127 | 13 / 38 / 119 |

The count at a false place (own site or another site) is 1.8-12 times the chance count of the moved copies at the
true place (more at the tight radius): the false places of the list are structured, not clutter.

### 20.2 Detector statistics (tuning, true pose; also the engine pose of true first hypotheses)

| variant | objects: sigma, p_d (3-D) | corners: sigma, p_d (3-D) | corners: sigma, p_d (2-D) |
|---|---|---|---|
| A | 0.295 m, 0.46 (engine pose 0.272 m, 0.50) | - | - |
| B | - | 0.232 m, 0.54 (engine pose 0.184 m, 0.61) | 0.203 m, 0.39 |
| C | 0.295 m, 0.46 (engine pose 0.286 m, 0.51) | 0.238 m, 0.53 (engine pose 0.202 m, 0.57) | 0.208 m, 0.34 |
| D | 0.340 m, 0.19 (engine pose 0.315 m, 0.26) | 0.289 m, 0.20 (engine pose 0.230 m, 0.33) | 0.223 m, 0.01 (lower limit) |

p_d = (share within 3 sigma - expected clutter share) / (1 - clutter share); clutter share 0.12-0.21 (3-D) and
0.40-0.46 (2-D). In the growing horizon the earlier views carry the odometry drift, so p_d is low. Local density
of map landmarks (median, per m^3): within 3 m 0.018 (A), 0.080 (B), 0.062 (C), 0.044 (D); from the moved copies
0.021, 0.057, 0.042, 0.023. The local estimate is used.

### 20.3 Results (tuning; found / near / wrong place; all rows in `e2e/r11report_tune.md`)

Rows with the true-pose statistics; "pass" = 0 wrong places and 0 control answers in every leave-one-out fold:

| variant | model | rule | eps | tuning | indoor / outdoor | control | leave-one-out | pass |
|---|---|---|---|---|---|---|---|---|
| A objects, 8 | 3-D | b | 1e-4 | 561 / 0 / 3 | 8 / 553 | 7 | 564 / 1 / 2, 9 | no |
| A objects, 8 | 3-D, structure cells | b | 1e-4 | 557 / 0 / 1 | 7 / 550 | 4 | 562 / 0 / 0, 6 | no |
| B top-view alone, 50 | 3-D | b | 1e-4 | 985 / 3 / 7 | 69 / 916 | 94 | 987 / 3 / 7, 99 | no |
| B top-view alone, 50 | corners 2-D | a | 1e-2 | 876 / 0 / 0 | 34 / 842 | 0 | 869 / 0 / 0, 0 | yes |
| B top-view alone, 50 | corners 2-D | b | 1e-3 | 879 / 0 / 0 | 30 / 849 | 0 | 857 / 0 / 0, 0 | yes |
| B top-view alone, 50 | **corners 2-D** | **b** | **1e-4** | **847 / 0 / 0** | 28 / 819 | 0 | 819 / 0 / 0, 0 | yes |
| C objects + top-view, 50 | 3-D | b | 1e-4 | 995 / 2 / 5 | 75 / 920 | 16 | 994 / 2 / 6, 15 | no |
| C objects + top-view, 50 | 3-D, structure cells | b | 1e-4 | 992 / 2 / 4 | 75 / 917 | 7 | 990 / 2 / 4, 5 | no |
| C objects + top-view, 50 | corners 2-D | b | 1e-2 | 977 / 0 / 2 | 62 / 915 | 0 | 975 / 0 / 2, 0 | no |
| C objects + top-view, 50 | **corners 2-D** | **b** | **1e-4** | **960 / 0 / 1** | 58 / 902 | 0 | 960 / 0 / 1, 0 | no (1 turn) |
| D growing horizon, 50 | 3-D | a | 1e-4 | 1081 / 9 / 0 | 152 / 929 | 0 | 1081 / 9 / 0, 0 | yes |
| D growing horizon, 50 | 3-D | b | 1e-4 | 1112 / 9 / 0 | 153 / 959 | 4 | 1112 / 9 / 0, 4 | no |
| D growing horizon, 50 | 3-D, structure cells | b | 1e-3 | 1113 / 8 / 0 | 152 / 961 | 1 | 1111 / 8 / 0, 1 | no |
| D growing horizon, 50 | **3-D, structure cells** | **b** | **1e-4** | **1110 / 8 / 0** | 150 / 960 | 0 | 1108 / 8 / 0, 0 | yes |
| D growing horizon, 50 | corners 2-D | b | 1e-2 | 1087 / 8 / 0 | 139 / 948 | 0 | 1088 / 8 / 0, 0 | yes |
| references | present vote rule | | | A 440 / 1 / 0, B 1 / 0 / 0, C 164 / 0 / 0, D 135 / 2 / 0 | | 0 | | |
| references | round 10, best test 2 | b | | B 891 / 0 / 0, C 953 / 1 / 0, D 1086 / 4 / 0 | | 0 | | yes |

Time per query (processor): offsets and densities 0.7 ms (A), 1.2 ms (B), 2.1 ms (C), 9.9 ms (D; up to 7 views),
including the reading of the query landmarks; the rule itself 0.05-0.26 ms.

### 20.4 Calibration and the look-alike places

- **The 3-D model with independent landmarks is over-confident for single views**: B, rule a, eps 1e-4: 4 wrong
  of 1,294 (0.003) and 68 control answers of 2,588 (0.026), 30-260 times eps. The strongest negatives keep
  margins of 15-27 (natural log) against log(1e4) = 9.2: Keble look-alikes, Christ Church queries against
  Observatory Quarter, Christ Church turns. Their landmarks are structure, not clutter (section 20.1).
- **Corrections** (labelled, with a stated reason, no threshold fitted): structure cells of 2 m (one mean log
  ratio per cell: landmarks of one structure element are not independent) lower the margins by 10-30% but do not
  remove the single-view false answers; effective landmarks of 0.5 m (growing horizon: one landmark seen from
  several views) change little.
- **The 2-D form of the corners is the better-calibrated model for single views**: the horizontal density of the
  map corners is high (2-D clutter share 0.40), so a corner match gives less evidence; B has 0 false answers at
  every eps and passes the leave-one-out check; C keeps 1-2 own-site turns in the Christ Church quadrangle
  (margins 4-10), no control answers. Observed false share C (2-D, b): 0.0015 at eps 1e-2 and 1e-3, 0.0008 at
  1e-4: below eps at 1e-2, above it at 1e-3 and 1e-4 (the turned pose is not clutter).
- **Growing horizon**: 3-D with structure cells is calibrated on tuning (false shares 0.0012, 0.0004, 0 at eps
  1e-2, 1e-3, 1e-4) and passes at 1e-4. The 2-D form passes at every eps but its corner p_d is at the lower limit
  (the corners carry no information there).
- Changes against the design of the lead: one-to-one assignment without a second choice (the closest query
  landmark keeps a map landmark); p_d corrected for the clutter share inside 3 sigma; a floor of 1 landmark per
  density volume; the 2-D corner form as the single-view model; the structure-cell correction for D.

### 20.5 Frozen rows for the fair test (written on 2026-12-03; tuning only; nothing run on a locked site)

Common to all rows: triples `ours_gpu_tri_comb` (configs/spires/e2e.toml), `engine.groups` 50, TLS virtual-scan
maps of the 5 m grid of the candidate study (`cand_cover.py build_map`, map variant `v5sub`), 1 s submaps,
landmarks levelled with the IMU; top 5 hypotheses for the checks; "other place" = more than 5 m from the
candidate. B: strongest 96 top-view corners per query (`topview@r03#96`). C: objects + top-view corners
(`objects+topview@r03`). D: growing horizon L_max 60 m, d 10 m (walk odometry), objects + the strongest 64
top-view corners per view (`objects+topview@r03#64`).

| row | variant | rule and every value | tuning (found / near / wrong, control) |
|---|---|---|---|
| 1 | B, C, D | present vote rule: ratio count / best count farther than 5 m >= 3, log10 NFA with the local term < -2 | B 1 / 0 / 0, 0; C 164 / 0 / 0, 0; D 135 / 2 / 0, 0 |
| 2 | B | round 10 test 2, rule b: excess at 0.3 m (map landmarks of the same type that are the nearest neighbour of a query landmark within 0.3 m, each once, minus the mean of 8 moved copies: shifts of 6 m in x and y both ways, (4.2, 4.2) m, turns of 90, 180, 270 deg); re-rank the top 5; accept if excess >= 20.6 and excess - best excess at another place >= 8 | 891 / 0 / 0, 0 |
| 3 | C | as row 2 with excess >= 18.8 and margin >= 5 | 953 / 1 / 0, 0 |
| 4 | D | as row 2 with excess >= 35.9 and margin >= 8 | 1086 / 4 / 0, 0 |
| 5 | B | round 11, rule b, eps = 1e-4; corners 2-D: sigma 0.203 m, p_d 0.39; gate 3 sigma; assignment gate 1.5 m; density = map corners within 3 m horizontally per m^2 (floor 1 per disc); H from the engine bound | 847 / 0 / 0, 0 |
| 6 | C | round 11, rule b, eps = 1e-4; objects 3-D: sigma 0.295 m, p_d 0.46, density per m^3 within 3 m; corners 2-D: sigma 0.208 m, p_d 0.34; other values as row 5 | 960 / 0 / 1, 0 |
| 7 | D | round 11, rule b, eps = 1e-4; 3-D for both types: objects sigma 0.340 m, p_d 0.19; corners sigma 0.289 m, p_d 0.20; structure cells of 2 m in the levelled query frame (one mean log ratio per cell); other values as row 5 | 1110 / 8 / 0, 0 |

Reason for eps = 1e-4 (one value for all round-11 rows): the target is zero wrong places, and on tuning the rule
is over-confident for look-alike places at the larger values (observed false shares above eps at 1e-3); 1e-4 is
the strictest value of the grid. Reason for the 3-D model in D: the 2-D form gives the corners p_d at its lower
limit there.

### 20.6 Follow-up ideas (not started)

- Fair test of rows 1-7 on the site the lead sends.
- A model of the look-alike places (the map-only symmetry partners of round 9 as named alternatives in the
  denominator), instead of clutter only.
- The engine option: the unique-match count kernel with offsets returned, for the log ratios on the graphics
  processor.

## 21. Round 12: the look-alike place as the null, with its statistics from the map

Reason (lead): false places are structure, not clutter (section 20.1), so the clutter null of round 11 is the wrong
null. Tuning only, offline ([tls_lookalike.py](../scripts/spires/tls_lookalike.py)); rows 1-7 of 20.5 stay frozen.

### 21.0 Rule and policy (written before the first rule run)

- **Map-only step** (no query, no ground truth of a query): the landmarks of the virtual 1 s submap of every TLS
  viewpoint (5 m grid; objects + top-view corners) as a query against the map of its own site and of the two other
  sites (50 groups, top 10). Look-alike hypotheses: those more than 5 m or 30 deg from the viewpoint pose (every
  hypothesis against another site). Per view, the strongest look-alike (most landmarks within 0.5 m); at it, the
  offsets of the landmarks (model of round 11). Look-alike statistics per landmark type with the formulas of p_d
  and sigma: p_L, sigma_L, site-wide (all strongest look-alikes posed in that map) and per viewpoint (those posed
  within 10 m of the viewpoint; the site-wide value with fewer than 50 landmarks of a type).
- **Score against the look-alike null**: l_i = log(((1 - p_d) + p_d f(d_i) / lambda_i) / ((1 - p_L) + p_L f_L(d_i)
  / lambda_i)) inside the gates (3 sigma for f, 3 sigma_L for f_L), log((1 - p_d) / (1 - p_L)) outside; 3-D for
  both types in every variant; p_d, sigma at the true pose (round 11, leave-one-sequence-out); lambda_i local (3 m).
  Growing horizon: the structure cells of round 11 (2 m).
- **Decision** as round 11: S_c - logsumexp(S at other places, log H) >= log((1 - eps) / eps), eps = 1e-2, 1e-3,
  1e-4; rule a (vote order) and rule b (S re-ranks the top 5). p_L site-wide or per viewpoint (the viewpoint
  nearest to the hypothesis).
- **Named alternatives** (option): the partner poses (round 9 part 3, the map's own symmetries; Christ Church
  only) of the viewpoint nearest to each of the top 5 hypotheses (within 10 m) are scored and enter the
  denominator; they are never answered.
- **Leave-one-sequence-out**: p_d and sigma from 5 sequences, rule on the sixth; p_L and sigma_L come from the map
  alone and are the same in every fold. Pass: 0 wrong places and 0 control answers in every fold.
- **Report** as round 11, beside rows 2-7 of 20.5; then rows 8-10 (B, C, D; one eps) frozen.

### 21.1 Look-alike statistics from the map (3-D; strongest look-alike per view)

| map site | look-alikes (own-site views / other-site views) | objects: sigma_L, p_L | corners: sigma_L, p_L | per viewpoint p_L, objects / corners (median, p90) |
|---|---|---|---|---|
| Christ Church | 359 / 351 | 0.410 m, 0.02 | 0.295 m, 0.22 | 0.03 (0.06) / 0.22 (0.39) |
| Keble College | 213 / 493 | 0.400 m, 0.01 | 0.319 m, 0.17 | 0.01 (0.05) / 0.18 (0.29) |
| Observatory Quarter | 134 / 576 | 0.411 m, 0.01 | 0.351 m, 0.13 | 0.01 (0.04) / 0.12 (0.18) |

- Christ Church turns (strongest look-alike turned by 60 deg or more, 260 views): objects p_L 0.07 (sigma_L 0.399
  m), corners p_L 0.40 (sigma_L 0.251 m): the quadrangle repeats the corners, hardly the objects.
- Real queries at false places (evaluation only; top 5 of variant C): own site objects p 0.05 (sigma 0.422 m),
  corners 0.17 (0.349 m); control objects 0.01 (0.437 m), corners 0.07 (0.380 m). The map-only site-wide values
  agree with the own-site values of real queries.
- Storage: site-wide 16 bytes per site (2 types x p_L, sigma_L, float32); per viewpoint 16 bytes x 710 viewpoints
  = 11,360 bytes for the 3 sites (19,880 bytes with the viewpoint positions). Map-only step: 4 s per map site.

### 21.2 Results (tuning; found / near / wrong place; all rows in `e2e/r12report_tune.md`)

| variant | p_L | rule, eps | tuning, control | indoor / outdoor | leave-one-out | pass |
|---|---|---|---|---|---|---|
| A objects, 8 | site | a, 1e-4 | 551 / 0 / 1, 7 | 6 / 545 | 554 / 0 / 1, 7 | no |
| B top-view alone, 50 | site | a, 1e-3 | 919 / 0 / 1, 3 | 41 / 878 | 920 / 0 / 1, 2 | no |
| B top-view alone, 50 | **site** | **a, 1e-4** | **907 / 0 / 1, 0** | 40 / 867 | **909 / 0 / 0, 0** | yes |
| B top-view alone, 50 | site | b, 1e-4 | 921 / 0 / 1, 1 | 40 / 881 | 923 / 0 / 0, 1 | no |
| B top-view alone, 50 | viewpoint | a, 1e-4 | 906 / 0 / 7, 4 | 60 / 846 | 905 / 0 / 7, 3 | no |
| C objects + top-view, 50 | site | a, 1e-2 | 951 / 1 / 7, 0 | 64 / 887 | 953 / 1 / 7, 0 | no |
| C objects + top-view, 50 | **site** | **a, 1e-4** | **939 / 1 / 4, 0** | 57 / 882 | 940 / 1 / 4, 0 | no |
| C objects + top-view, 50 | site | b, 1e-4 | 951 / 1 / 4, 0 | 57 / 894 | 952 / 1 / 4, 0 | no |
| C objects + top-view, 50 | viewpoint | b, 1e-4 | 942 / 1 / 14, 0 | 70 / 872 | 942 / 1 / 14, 0 | no |
| D growing horizon, 50 (cells) | site | a, 1e-2 | 929 / 5 / 0, 0 | 97 / 832 | 913 / 5 / 0, 0 | yes |
| D growing horizon, 50 (cells) | site | b, 1e-2 | 937 / 5 / 0, 0 | 97 / 840 | 921 / 5 / 0, 0 | yes |
| D growing horizon, 50 (cells) | **site** | **a, 1e-4** | **857 / 4 / 0, 0** | 72 / 785 | 850 / 4 / 0, 0 | yes |
| D growing horizon, 50 (cells) | viewpoint | a, 1e-4 | 919 / 1 / 4, 26 | 119 / 800 | 915 / 1 / 4, 32 | no |
| frozen rows 5-7 (round 11, b, 1e-4) | | | B 847 / 0 / 0, C 960 / 0 / 1, D 1110 / 8 / 0 | | | B yes, C no, D yes |
| frozen rows 2-4 (round 10, test 2) | | | B 891 / 0 / 0, C 953 / 1 / 0, D 1086 / 4 / 0 | | | yes |

- **The look-alike null removes the cross-site false answers**: C has 0 control answers in every row (round 11
  3-D: 7-16), B 0-5 with eps <= 1e-3. The strongest negatives now have margins of 8-12 (B, C) and below 1
  (D) against 9.2 for eps 1e-4.
- **It does not remove the Christ Church turns** (C: 4-9 wrong places; all in christ-church-02): at a turned pose
  the corners match with p_L 0.40 (above the site-wide 0.22), and the objects add little against it.
- **The per-viewpoint p_L is worse than the site-wide p_L** (C: 9-20 wrong; D: 26-203 control answers): few
  look-alikes per viewpoint make p_L and sigma_L noisy, and a high p_L at the candidate lowers the score of the true
  pose as much as that of the look-alike.
- **Named alternatives (partner poses) change nothing** (at most 1 found or 1 wrong place). A probable cause (not
  measured): a partner pose S T lies some decimetres and degrees from the true pose, outside 3 sigma for most
  landmarks, so it scores low. Rows with the
  option: `e2e/r12report_tune.md`.
- **The growing horizon becomes conservative**: 0 false answers at every eps, but 857-937 found against 1,110 with
  the clutter null (round 11): the look-alike null takes the evidence of the corners (p_d 0.20 against p_L 0.13-0.22).
- Calibration (observed false shares against eps): C, site, a: 0.0054, 0.0046, 0.0031 wrong and 0 control at
  eps 1e-2, 1e-3, 1e-4 (calibrated at 1e-2, over-confident below it for the turns); B, site, a: 0.0008 wrong at
  every eps, control 0.0039, 0.0012, 0; D: 0 at every eps.
- Time per query (processor): the rule 0.07-0.29 ms (0.10-0.42 ms with the partner poses), plus the offsets and
  densities of round 11 (1.2-9.9 ms).
- Change against the design of the lead: the look-alike statistics come from the strongest look-alike per view (the
  one with the most landmarks within 0.5 m), not from every look-alike hypothesis; they were measured with the
  objects + top-view map and are used for every variant (B uses the corner values).

### 21.3 Frozen rows 8-10 (written on 2026-12-03; tuning only; nothing run on a locked site)

Common values as rows 5-7 (section 20.5): triples `ours_gpu_tri_comb`, `engine.groups` 50, the candidate-study maps
`v5sub`, top 5, other place more than 5 m from the candidate, assignment gate 1.5 m, local density of the type
within 3 m (3-D, floor 1 per ball), H from the engine bound; **rule a** (the first hypothesis of the vote),
**eps = 1e-4** (threshold 9.21); site-wide look-alike statistics of 21.1 per map site (objects sigma_L, p_L: Christ
Church 0.410 m, 0.02; Keble College 0.400 m, 0.01; Observatory Quarter 0.411 m, 0.01; corners: 0.295 m, 0.22;
0.319 m, 0.17; 0.351 m, 0.13); 3-D for both types; inlier gate 3 sigma, look-alike gate 3 sigma_L; no partner poses.

| row | variant | detector statistics (true pose, tuning) | tuning (found / near / wrong, control) |
|---|---|---|---|
| 8 | B | corners sigma 0.232 m, p_d 0.54 | 907 / 0 / 1, 0 (leave-one-out 909 / 0 / 0, 0) |
| 9 | C | objects sigma 0.295 m, p_d 0.46; corners sigma 0.238 m, p_d 0.53 | 939 / 1 / 4, 0 (leave-one-out 940 / 1 / 4, 0) |
| 10 | D | objects sigma 0.340 m, p_d 0.19; corners sigma 0.289 m, p_d 0.20; structure cells of 2 m | 857 / 4 / 0, 0 (leave-one-out 850 / 4 / 0, 0) |

Reason for eps = 1e-4 and rule a: the zero-wrong target and one value for the three variants (as rows 5-7); rule a
at 1e-4 is the only setting that passes the leave-one-out check for B; for D every setting passes.

### 21.4 Follow-up ideas (not started)

- A look-alike null per place class (the quadrangle turns) instead of one site-wide value: the turns have p_L
  0.40 for the corners.
- Partner poses refined to the map landmarks before scoring (a small search), so that they compete at full score.

## 22. Fair test: Bodleian Library (sequence bodleian-library-02)

User approval of 2026-12-03; the lead chose the site. Bodleian Library is opened for this one test. Blenheim Palace
and New College stay locked (never read, parsed or run); the Spires validation sequences stay closed.

### 22.0 Protocol (written before any run)

- **Rows**: rows 1-10 as frozen in sections 20.5 and 21.3, no value changed: 1 present vote rule; 2-4 round 10
  test 2 (B, C, D); 5-7 round 11 likelihood-ratio rule (B, C, D); 8-10 round 12 look-alike null (B, C, D).
  Variants: B top-view corners alone (strongest 96 per query), C objects + top-view corners, D growing horizon
  (objects + strongest 64 top-view corners per view, L_max 60 m, d 10 m); all with triples `ours_gpu_tri_comb`,
  `engine.groups` 50.
- **Pipeline, every value as on the development sites**:
  - TLS map: the E57 cloud (`ground_truth_map/bodleian-library/merged-cloud-1cm.e57`) converted once with a
    temporary environment (`uv run --with pye57`, no change of pyproject or lock file), thinned to 0.05 m voxel
    centroids (stored) and 0.10 m (detector input), as `spires_tls.thin_file` does for the PCD clouds.
  - Queries: one per 2 m of travel of the ground truth, not in the first and the last second; 1 s submaps by the
    scan-to-scan GICP chain (`spires_submap.chain`); levelled with the IMU; indoor label = TLS points above the
    true position (`spires_tls.covered`, evaluation only).
  - Map: viewpoints on the 5 m grid of every floor, 1.6 m above it (`spires_tls.viewpoints`); virtual 1 s submaps
    (5 virtual QT64 scans on 1 m, range 60 m, the 0.05 m cloud); detectors `objects` (frozen values) and
    `topview@r03`; map builder of the candidate study (`cand_cover.build_map`, merge 0.6 m, seen in at least 2
    views). For the baselines also the virtual scans of the round-1 viewpoints (range 40 m).
  - Query landmarks: the same detectors on the 1 s query submaps (hand-held values, 1-60 m).
  - Growing horizon: walk odometry (scan-to-scan GICP over the whole sequence), views every 0.5 m of odometry
    path with their 1 s submaps from the odometry, horizon L_max 60 m, d 10 m.
  - Rows 8-10: the look-alike statistics of the development maps as frozen (21.1); for the Bodleian map the same
    map-only step (the virtual-submap landmarks of the Bodleian viewpoints and of the viewpoints of the three
    development sites against the Bodleian map; strongest look-alike per view; site-wide p_L, sigma_L).
- **Evaluation** (ground truth in the evaluation only): found within 2 m and 5 deg, wrong place beyond 15 m, near
  between; indoor / outdoor. Control both ways: the Bodleian queries against the maps of the three development
  sites, and the 1,294 development tuning queries against the Bodleian map (B, C single view; D growing horizon).
  Also reported: the first-hypothesis coverage (ORACLE: true place first; true place in the top 5), time per query.
- **Allowed checks (not tuning)**: the alignment of the ground truth with the TLS frame (share of the 1 s submap
  points within 0.3 m of the TLS cloud at the true pose, against the development sites; evaluation side only);
  counts of scans, queries and views. With a wrong alignment the test stops; no repair by fitting to results.
- **Once**: rows 1-10 run once; no value changed after the first run, no rule added, no row re-run with other
  values; a technical crash is fixed and the run repeated with the same values, and reported.

### 22.1 Data and checks

- TLS map: 191 million points (E57, one merged cloud, identity pose) converted once with `uv run --no-project
  --with pye57 --with numpy` ([tls_fair_e57.py](../scripts/spires/tls_fair_e57.py), the chunked thinning of
  `spires_tls.thin_file`; 86 s): 33.8 million voxels of 0.05 m, 10.4 million of 0.10 m; extent x -254 to 212 m,
  y 112 to 549 m, z -10 to 109 m. No change of pyproject.toml or of the lock file.
- Sequence: 5,007 scans, 4,985 with ground truth, 689 m of path; 333 queries (291 outdoor, 42 indoor); walk
  odometry 699 m, 1,209 views; 538 viewpoints on the 5 m grid (64,264 object and 38,829 corner landmarks from the
  virtual submaps); 395 round-1 viewpoints with virtual scans (for the baselines).
- **Alignment of the ground truth with the TLS frame** (share of the 1 s submap points within 0.3 m of the TLS
  cloud at the true pose, 40 random queries, evaluation side only): Bodleian median 0.972 (p10 0.929, minimum
  0.092 at one query); development sites 0.988 (Christ Church), 0.987 (Keble College), 0.932 (Observatory
  Quarter). The alignment is correct; the test went on.
- Look-alike statistics of the Bodleian map (rows 8-10; map only, 1,247 look-alikes, 7 s): objects sigma_L 0.393
  m, p_L 0.02; corners sigma_L 0.319 m, p_L 0.12.
- The run went through once without a crash; no value was changed ([tls_fair.py](../scripts/spires/tls_fair.py)).

### 22.2 Results (333 queries; found / near / wrong place)

| row | variant | rule | found / near / wrong | indoor / outdoor found | control: Bodleian queries on the 3 development maps (999) | control: development tuning queries on Bodleian (1,294) |
|---|---|---|---|---|---|---|
| 1 | B top-view alone | present vote rule | 11 / 0 / 0 | 0 / 11 | 0 | 0 |
| 2 | B | round 10, test 2 | 227 / 0 / 0 | 14 / 213 | 0 | 0 |
| 5 | B | round 11, likelihood ratio | 225 / 1 / 0 | 17 / 208 | 0 | 0 |
| 8 | B | round 12, look-alike null | **243 / 0 / 0** | 17 / 226 | 0 | 0 |
| 1 | C objects + top-view | present vote rule | 126 / 0 / 0 | 4 / 122 | 0 | 0 |
| 3 | C | round 10, test 2 | 243 / 0 / 0 | 17 / 226 | 0 | 0 |
| 6 | C | round 11, likelihood ratio | **251 / 0 / 0** | 22 / 229 | 0 | 0 |
| 9 | C | round 12, look-alike null | 247 / 0 / 0 | 18 / 229 | 0 | 0 |
| 1 | D growing horizon | present vote rule | 145 / 1 / 0 | 15 / 130 | 0 | 0 |
| 4 | D | round 10, test 2 | 304 / 3 / 0 | 34 / 270 | 0 | 0 |
| 7 | D | round 11, likelihood ratio | **319 / 3 / 0** | 41 / 278 | 0 | 0 |
| 10 | D | round 12, look-alike null | 284 / 3 / 0 | 29 / 255 | 0 | 0 |

- **No row gives a wrong place or a control answer**, in either direction. The near answers (1-3) are within 15 m.
- ORACLE first-hypothesis coverage (true place first / in the top 5): B 268 / 271, C 269 / 271, D 326 / 330 of 333.
  The best rows find 243 of 268 (B), 251 of 269 (C) and 319 of 326 (D) of the true first hypotheses.
- Time per query (processor; median): vote 3.0 ms (B, C) and 15.4 ms (D); the counts and offsets of rows 2-10
  2.9 ms (B), 5.3 ms (C), 18.0 ms (D), including the reading of the landmarks; the rules themselves below 0.3 ms.

### 22.3 Products for the baselines (shared work folder `data/work/demos/spires_tls/`)

`tls/bodleian-library_005.npz` and `_010.npz` (thinned clouds), `vscan/bodleian-library_grid5.npy` (viewpoints of
the 5 m grid), `vscan/bodleian-library_viewpoints.npy` and `vscan/bodleian-library/*.npz` (round-1 viewpoints and
virtual scans), `tlsmap/v5sub/{objects,topview@r03}/bodleian-library.npz` (virtual-submap landmarks; the submap
points are not stored, as for the development sites: `spires_tls.virtual_submap` on the grid), `fair/items.csv`,
`fair/truth.npz`, `fair/labels.csv` (queries with ground truth and indoor label), `chain/<uid>.npz` (1 s submap
chains), `odo/2024-05-20-bodleian-library-02.npz` and `fair/items_views.csv` (walk odometry and views).

## 23. Round 13: the present rule with the count at a tight radius (rule S)

Goal (user): a decision rule without the point cloud that is as simple as possible. Tuning set only (1,294
queries; control = the tuning queries against both other sites); variants A, B, C, D; scores of round 10
(`e2e/dense/r10_<variant>.pkl`); offline ([tls_rule_s.py](../scripts/spires/tls_rule_s.py)); no engine change.

### 23.0 Rule and policy (written before the first rule run)

- **Rule S** (all values a priori; nothing fitted to the negatives): c_r = the one-to-one count of round 10 (map
  landmarks of the same type that are the nearest neighbour of a query landmark within r, each once) at each of
  the top 5 hypothesis poses; r = 0.3 m. Candidate = the hypothesis with the largest c_r of the top 5. Accept if
  (1) c_r >= 3 x the best c_r at another place of the top 5 (more than 5 m from the candidate; 0 if none), and
  (2) H x P(Binomial(n, p0) >= c_r) <= 1e-2, with n = the number of query landmarks, p0 = mean chance count of the
  candidate (8 moved copies of round 10) / n, floor 0.5 / n, H = the number of tests of the present engine bound
  (recovered from the stored lists as in `tls_llr.py`).
- **Sensitivity rows** (reported, not used to choose): r = 0.5 m; ratio 2 and 4; condition (1) alone; condition
  (2) alone; no re-ranking (candidate = the first hypothesis of the vote).
- **Evaluation**: found within 2 m and 5 deg, wrong place beyond 15 m, near between; control answers; indoor /
  outdoor. Type of every wrong or control answer of rule S: Christ Church turn, Keble look-alike, other.
- **Fair test**: only if rule S has 0 wrong places and 0 control answers on tuning for B, C and D, it becomes
  frozen row 11 and runs once on Bodleian Library (fair-test products of section 22, both control directions).

### 23.1 Results (tuning; found / near / wrong place, control; all rows and types in `e2e/r13report_tune.md`)

| variant | rule S (r 0.3, ratio 3) | r 0.5 | ratio 2 | ratio 4 | (1) alone | (2) alone | no re-ranking | best of rounds 10-12 | present rule |
|---|---|---|---|---|---|---|---|---|---|
| A | 302 / 1 / 5, 7 | 403 / 2 / 0, 1 | 474 / 5 / 20, 38 | 179 / 1 / 0, 2 | 304 / 2 / 21, 33 | 577 / 21 / 69, 202 | 302 / 1 / 3, 3 | 466 / 5 / 0, 0 | 440 / 1 / 0, 0 |
| B | 575 / 0 / 1, 4 | 245 / 0 / 0, 7 | 791 / 2 / 5, 32 | 350 / 0 / 1, 4 | 575 / 0 / 5, 16 | 992 / 7 / 80, 994 | 574 / 0 / 0, 4 | 907 / 0 / 1, 0 (row 8) | 1 / 0 / 0, 0 |
| C | 768 / 1 / 0, 2 | 640 / 2 / 0, 2 | 845 / 2 / 6, 56 | 661 / 1 / 0, 0 | 768 / 1 / 1, 26 | 993 / 7 / 44, 545 | 767 / 1 / 0, 2 | 953 / 1 / 0, 0 (row 3) | 164 / 0 / 0, 0 |
| D | 909 / 3 / 0, 3 | 837 / 4 / 0, 4 | 965 / 3 / 1, 39 | 852 / 3 / 0, 2 | 909 / 3 / 0, 11 | 1121 / 8 / 58, 794 | 905 / 5 / 0, 3 | 1110 / 8 / 0, 0 (row 7) | 135 / 2 / 0, 0 |

- **Rule S fails the 0 / 0 condition** for B (1 wrong, 4 control), C (2 control) and D (3 control). The fair test
  on Bodleian Library was not run.
- Types of the false answers of rule S: B Christ Church turn 1, Keble look-alike 2, other controls 2
  (Keble on Christ Church, Observatory on Keble); C Keble look-alike 1, Keble on Christ Church 1; D Keble
  look-alike 2, Keble on Christ Church 1.
- The binomial bound alone accepts almost every control (B 994): with p0 from the chance count, H x P is far
  below 1e-2 also at look-alike places. The ratio 3 does the work; the bound removes few further answers.
- Rule S finds fewer than the fitted rows of rounds 10-12 (C 768 against 953) and more than the present rule.

### 23.2 Frozen row 11 (written on 2026-12-04 before the run; values of round 10, not changed)

Row 11 = round 10, test 2, rule b, plain count c at r = 0.3 m (no chance copies, no model): candidate = the
hypothesis with the largest c of the top 5; accept if c >= theta and c - (best c at another place of the top 5,
more than 5 m from the candidate; 0 if none) >= delta. Common values as rows 2-4 (section 20.5).

| row | variant | theta, delta | tuning (found / near / wrong, control) |
|---|---|---|---|
| 11 | B | 22, 12 | 860 / 0 / 0, 0 (leave-one-out: 1 control answer) |
| 11 | C | 20, 8 | 942 / 2 / 0, 0 (leave-one-out passes) |
| 11 | D | 41, 8 | 1078 / 4 / 0, 0 (leave-one-out passes) |

User approval of 2026-12-04: one run on Bodleian Library with the fair-test products of section 22, both control
directions; labelled "second use of the opened site; values from round 10".

### 23.3 Row 11 on Bodleian Library (second use of the opened site; values from round 10)

Run once ([tls_fair_row11.py](../scripts/spires/tls_fair_row11.py), fair-test products of section 22); 333 queries.

| row | variant | found / near / wrong | indoor / outdoor found | control: Bodleian on development maps (999) | control: development on Bodleian (1,294) |
|---|---|---|---|---|---|
| 11 | B | 221 / 0 / 0 | 11 / 210 | 0 | 0 |
| 11 | C | 243 / 0 / 0 | 17 / 226 | 0 | 0 |
| 11 | D | 297 / 3 / 0 | 32 / 265 | 0 | 0 |

- No wrong place and no control answer. Rows 2-4 (excess): B 227, C 243, D 304; best rows: B 243 (row 8),
  C 251 (row 6), D 319 (row 7).

## Code

- New: [spires_tls.py](../src/ellipse_recog/spires_tls.py) (TLS reader, thinning, tiles, viewpoints, virtual
  scans, indoor label); [topview_corners.py](../src/ellipse_recog/landmarks/topview_corners.py),
  [scale_space.py](../src/ellipse_recog/landmarks/scale_space.py),
  [ellipsoids.py](../src/ellipse_recog/landmarks/ellipsoids.py) (front-ends, kinds of `make_extractor`; tuned
  values of the bench: top-view `min_response=0.3`, scale space `trunc=0.5`; the module defaults are the start
  values); [scripts/spires/](../scripts/spires/) (download, bench, tables, figures);
  [test_tls_bench.py](../tests/test_tls_bench.py).
- Round 2: `spires_tls.virtual_scan_torch` and `virtual_submap` (graphics processor); `scale_space.py` options
  `response`, `min_scale`, `nms_scale`, `gamma`, `max_points=None` (defaults keep round 1); bench command `vmap`
  (maps `v<spacing><scan|sub>`), evaluation maps `v5{cloud}` and `v3{cloud}`, selective variants `ss_*@D...`;
  tables `--round2`; figure `sweep_<split>.png`.
- Round 6: `tls_bench.py` commands `odo` (walk odometry) and `views` (view grid, `extract --role view`);
  `tls_e2e.py` commands `seqfirst`, `seqwin`, `seqreport`, `drift`; core: `gpu/backend_tri.py` (`run_compact(views=)`,
  `_pool_views`) and `methods/ours_gpu.py` (`query_views`), both off by default (section 15.1).
- Round 7: `tls_e2e.py` only: growing horizon (`_horizon_grow`, `seqwin --grow-d`), `seqwin --n12-only-at` and
  `--tag`, command `r7report` (`--bins-for`), `drift --win-l`. No change of the engine, a method or the map builder.
- Round 8: `tls_e2e.py seqwin --rich` (`_rich`: the decision quantities of the first hypotheses);
  [tls_refusals.py](../scripts/spires/tls_refusals.py) (labels, distributions, candidate rules, leave-one-sequence-out,
  `apply` of the frozen rule). Analysis only: no change of the engine, a method or the map builder.
- Fair test: [tls_fair.py](../scripts/spires/tls_fair.py) (Bodleian pipeline with the frozen values, rows 1-10) and
  [tls_fair_e57.py](../scripts/spires/tls_fair_e57.py) (one-time E57 conversion in a temporary environment).
- Round 12: [tls_lookalike.py](../scripts/spires/tls_lookalike.py) (map-only look-alike statistics, partner-pose
  offsets, rule against the look-alike null). Offline; no engine change.
- Round 11: [tls_llr.py](../scripts/spires/tls_llr.py) (part 0 ratios, offsets and densities, likelihood-ratio
  rule, calibration, leave-one-out). Offline; no engine change.
- Round 10: [tls_lmrules.py](../scripts/spires/tls_lmrules.py) (tests 1 and 2, calibration, leave-one-out);
  `tls_dense.py hyps --suffix` (full lists). Offline; no engine change.
- Round 9: [tls_dense.py](../scripts/spires/tls_dense.py) (hypothesis lists, query points, dense scores) and
  [tls_dense_rules.py](../scripts/spires/tls_dense_rules.py) (ORACLE table, rules, leave-one-out, `apply`),
  [tls_dense_part2.py](../scripts/spires/tls_dense_part2.py) (part 2: enlarged negatives, two-sided score, margin
  policy), [tls_dense_part3.py](../scripts/spires/tls_dense_part3.py) (part 3: map-only symmetry partners) and
  [tls_dense_gpu.py](../scripts/spires/tls_dense_gpu.py) (cost on the graphics processor); new files,
  offline; the branch `spires-candidates` (candidate study, `cand_cover.py`) is merged (fast-forward).
- Round 5: `tls_e2e.py`: edge front-ends (`edges:curv`, `edges:occv`, `edges:vert`) and the combined front-end
  `comb:curv+ss` (two landmark types with `Landmarks.tag`, merged per type), command `doctables5`.
- Round 4: [range_edges.py](../src/ellipse_recog/landmarks/range_edges.py) (edge detector, new);
  `spires_tls.virtual_scan_torch(cells=True)` (rows and columns of a virtual scan); `tls_bench.py` (detector
  `edges`, variants `edges@c05`, `edges@c20`, evaluation names `edges:<part>`); `tls_e2e.py` commands `decision`,
  `visviews`, `doctables4` and the option `--patch` (a merged method configuration, existing keys only). No change of
  the engine, the methods or the map builder.
- Round 3: [tls_e2e.py](../scripts/spires/tls_e2e.py) (map folders of forms A, B and the mobile reference;
  runs of the methods of configs/spires/e2e.toml; tables; map cost). No change of the engine or of a method.
- Changed: `landmarks/objects.py`: option `link_slope` (range slope of the cluster link; default 0.012 as before,
  stored only when changed, so the cache key of the default is the same). `landmarks/planes.py`: a cloud without
  any plane patch raised an `IndexError` (seen on small TLS tiles); it now gives no planes. No other change; the
  reference numbers of today's objects and of the plane extractors do not change (tests pass).

## Commands

    export SPIRES_ROOT=<main checkout>/data/datasets/oxford_spires WORK_ROOT=<main checkout>/data/work
    env -u PYTHONPATH HF_HUB_DISABLE_TELEMETRY=1 uv run python scripts/spires/download_tls.py $SPIRES_ROOT
    B="scripts/tools/mem_run.sh 10 env -u PYTHONPATH OMP_NUM_THREADS=1 uv run python scripts/spires/tls_bench.py"
    $B items; $B chains --workers 5
    $B tls --site christ-church          # also keble-college, observatory-quarter
    $B vscans --site christ-church --workers 2
    $B extract --dets objects,corners16,topview@r03,ell --split tune --workers 5
    scripts/tools/gpu_lock.sh shared $B extract --dets ss_tsdf@t05,ss_occ --split tune --workers 4
    $B tlsmap --dets objects,corners16,topview@r03,ell --site christ-church --variant tiles --workers 3   # and vscan
    scripts/tools/gpu_lock.sh shared $B tlsmap --dets ss_tsdf@t05,ss_occ --site christ-church --variant tiles
    $B evaluate --dets objects,corners16,topview@r03,ss_tsdf@t05,ss_occ,ell,ellplane --split tune   # then val
    $B ellcheck --split tune
    $B timing --dets objects,corners16,topview@r03,ell --tag cpu
    scripts/tools/gpu_lock.sh exclusive $B timing --dets ss_tsdf@t05,ss_occ --tag gpu
    env -u PYTHONPATH uv run python scripts/spires/tls_bench_tables.py --split tune
    env -u PYTHONPATH uv run python scripts/spires/tls_bench_fig.py --split tune
    # round 2: virtual-scan maps (graphics processor for the virtual scans), sweep, tables
    scripts/tools/gpu_lock.sh shared $B vmap --dets objects,corners16,topview@r03,ell --site christ-church \
        --spacing 5 --kind sub --workers 5          # also --kind scan, --spacing 3, the other sites
    scripts/tools/gpu_lock.sh shared $B extract --dets ss_tsdf@D030 --split tune --workers 4
    $B evaluate --dets objects,ss_tsdf@D030,ell --split tune --maps "tls,v5{cloud},v3{cloud},mobile"
    env -u PYTHONPATH uv run python scripts/spires/tls_bench_tables.py --round2 --split tune
    # round 3: end-to-end (exclusive lock: engine times are reported)
    E="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_e2e.py"
    $E maps
    scripts/tools/gpu_lock.sh exclusive $E run --split tune --det ss_tsdf@D030 --cloud sub   # each front-end, cloud
    scripts/tools/gpu_lock.sh exclusive $E mapcost --det ss_tsdf@D030 --site christ-church
    $E report --split tune; $E doctables
    # round 7: fixed and growing horizon of the rolling-window vote (forms B and Bc, both front-ends)
    scripts/tools/gpu_lock.sh exclusive $E seqwin --split tune --det ss_tsdf@D030 --cloud sub --forms B \
        --win-l 60 80 --win-n 4 6 8 12 --n12-only-at 80 --tag _r7fix
    scripts/tools/gpu_lock.sh exclusive $E seqwin --split tune --det ss_tsdf@D030 --cloud sub --forms B \
        --win-l 40 60 80 --grow-d 7 10 13 20 --tag _r7grow      # validation: --win-l 60 --grow-d 10
    $E drift --win-l 5 10 20 40 60 80
    $E r7report --splits tune val --dets ss_tsdf@D030,objects --clouds sub scan --tag _final --bins-for 60 10
    # round 8: decision quantities of the frozen row (forms B and Bc, both front-ends), analysis, frozen rule
    scripts/tools/gpu_lock.sh exclusive $E seqwin --split tune --det ss_tsdf@D030 --cloud sub --forms B \
        --win-l 60 --grow-d 10 --rich --tag _r8
    env -u PYTHONPATH uv run python scripts/spires/tls_refusals.py table --split tune
    env -u PYTHONPATH uv run python scripts/spires/tls_refusals.py apply --split val
    # round 9: dense check of the top hypotheses (offline; at most 4 processor threads)
    D="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_dense.py"
    scripts/tools/gpu_lock.sh shared $D hyps --split tune            # objects, 8 groups
    scripts/tools/gpu_lock.sh shared $D hyps --split tune --spec objects+topview@r03 --groups 50 --k 5
    scripts/tools/gpu_lock.sh shared $D hyps --split tune --spec "objects+topview@r03#64" --groups 50 --k 5 --grow
    $D qpts --split tune --workers 4
    $D score --split tune --threads 4                                 # same arguments as hyps
    $D table --split tune --key s1,1,2,1                              # same arguments as hyps
    $D apply --split val
    # part 2 (tuning): forms B, Bc, Bc2 (both other sites), two-sided scores, margin policy; graphics-processor cost
    scripts/tools/gpu_lock.sh shared $D hyps --split tune --spec "topview@r03#96" --groups 50 --k 5 --forms B Bc Bc2
    $D score2 --split tune --spec "topview@r03#96" --groups 50 --forms B Bc Bc2 --threads 4
    $D table2 --split tune --spec "topview@r03#96" --groups 50
    scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python \
        scripts/spires/tls_dense_gpu.py bench --site christ-church --queries 150
    # fair test (Bodleian Library): conversion, pipeline, the one run of rows 1-10
    env -u PYTHONPATH uv run --no-project --with pye57 --with numpy python scripts/spires/tls_fair_e57.py \
        $SPIRES_ROOT/ground_truth_map/bodleian-library/merged-cloud-1cm.e57 $WORK_ROOT/demos/spires_tls/tls/bodleian-library_005.npz
    FT="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_fair.py"
    for c in tls items chains labels align vmap maps odo extract vscans hyps lookalike prep table; do $FT $c; done
    # round 12 (tuning): look-alike null from the map
    R12="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_lookalike.py"
    scripts/tools/gpu_lock.sh shared $R12 lookalike; $R12 stats
    $R12 partners --variant C; $R12 table                    # partners for A, B, C, D
    # round 11 (tuning): likelihood-ratio rule
    R11="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_llr.py"
    $R11 ratios; $R11 prep --variant C; $R11 table           # prep for A, B, C, D
    # round 10 (tuning): full lists, landmark counts, rules
    scripts/tools/gpu_lock.sh shared $D hyps --split tune --spec objects+topview@r03 --groups 50 --k 50 \
        --suffix _k50 --forms B Bc Bc2                     # also topview@r03#96; objects+topview@r03#64 --grow
    L10="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_lmrules.py"
    $L10 score --variant C; $L10 table                     # score for A, B, C, D
    # part 3 (tuning): partners from the map, candidates with partner poses, rule table
    P3="scripts/tools/mem_run.sh 10 env -u PYTHONPATH uv run python scripts/spires/tls_dense_part3.py"
    scripts/tools/gpu_lock.sh shared $P3 partners --threads 4
    $P3 score3 --split tune --threads 4; $P3 table3 --split tune          # also --spec "topview@r03#96",
    $P3 score3 --split tune --spec "objects+topview@r03#64" --grow --threads 4   # --clouds scan
