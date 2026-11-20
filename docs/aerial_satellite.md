# Aerial demo: nadir drone images against a map from satellite data (MARS-LVIG AMtown)

Agent `aerial`, 2026-11-20. Brief: place recognition of nadir drone images in a map built from satellite data,
no position prior, a new front-end, the shared engine (`src/ellipse_recog/core/`). Progress log:
`data/work/demos/_status/aerial.md`. Outputs: `data/work/demos/aerial/`.

## 1. Data (verified from the bag, the dataset page and the paper)

- Sequence AMtown01 of MARS-LVIG (HKU MaRS lab; Li et al., IJRR 2024, DOI 10.1177/02783649241227968). Place:
  Urtsadzor, Ararat province, Armenia (paper section 4.3: 39.9218 N, 44.8229 E). Dataset page: 1354 s, cruise
  4 m/s at 80 m; paper: path 5.109 km. Licence of the dataset: CC BY-NC-SA 4.0, academic use.
- The bag (`AMtown01.bag`, 29.88 GiB = 32.08 GB, ROS1 bag 2.0, uncompressed chunks) was read while the browser
  still downloaded it, with a sequential chunk reader (`src/ellipse_recog/aerial/bag.py`), never written.
- Topics used: `/left_camera/image/compressed` (10 Hz JPEG, 2448 x 2048, Hikvision CA-050-11UC4, global shutter,
  5 mm lens, rigid next to the LiDAR, not on the gimbal; the gimbal carries the DJI L1),
  `/dji_osdk_ros/rtk_position` (5 Hz; 1 cm + 1 ppm), `/dji_osdk_ros/attitude` (100 Hz quaternion, body FLU in
  ENU), `/livox/lidar` (Livox Avia, 10 Hz; used only for the height above ground of the truth).
- Intrinsics (AMtown block of the FAST-LIVO2 config `camera_MARS_LVIG.yaml`, GPL-2.0 repository; copy in
  `data/datasets/mars_lvig/calib/`): fx 1453.88, fy 1452.85, cx 1182.53, cy 1045.82, radial-tangential
  -0.052, 0.1168, 0.0015, 0.00013. Image time offset -0.1 s (same config).

## 2. Geometry and truth

- Frame: local east-north-up tangent frame at 39.92 N, 44.825 E (`aerial/geo.py`); the map, the truth and the
  answers are in its east and north metres.
- Camera pose (truth): RTK position at the image time (linear interpolation of the 5 Hz fixes), attitude
  quaternion (100 Hz), mount `R_body_cam = Rz(phi) diag(1, -1, -1)` (optical axis down). The mount heading phi was
  measured from the images: image-to-image similarity (SIFT, RANSAC) of image pairs 2 s apart against the RTK
  displacement, both images levelled with the attitude (`scripts/aerial/calib_mount.py`, 400 pairs over the whole
  flight): **phi = 179.3 deg** (median absolute deviation 1.3 deg per pair). The same pairs give the height from
  the image motion: 1.018 times the LiDAR height (scale check of f and of the LiDAR height).
- Height above ground (truth): median LiDAR range near the optical axis (Livox x axis points down).
- Query image: undistorted, levelled with the tilt from gravity only (roll and pitch; the heading is removed
  before use), resampled to 0.25 m per pixel for an assumed height of 80 m. The query frame is x right, y up,
  origin at the nadir point, in metres at the assumed height. The true image-to-map similarity is
  `p = s R q + t` with R the camera heading, t the RTK east-north position and s = true height / 80.
- Constant offsets of the truth, fitted on the tune part only (`scripts/aerial/truth_offset.py`, 1,275 pairs of
  drone roof centroid and footprint centroid within 6 m, robust joint fit `d = a + R b`): map shift a = (0.57, 0.15) m
  east-north (georeference of the footprints against RTK), nadir shift b = (1.51, -0.80) m in the image frame
  (a mount tilt of about 1.2 deg or an image time offset; the two cannot be told apart at constant speed). Median
  pair distance 3.02 m before, 2.37 m after. Stored in `data/work/demos/aerial/mount.json`, used for both parts.
- Check by eye: building footprints drawn into 5 levelled drone images with the truth sit on the roofs within about
  1-3 m (`fig/truth_overlay_{2500,5000,7500,9000,11200}.png`).
- **Nadir assumption.** Body tilt over the cruise: median 3.5 deg, 95th percentile 6.5 deg, up to 21 deg in the
  turns. At 80 m, 3.5 deg moves the nadir point by 4.9 m, so the query image is levelled with roll and pitch (an
  IMU gives them without GNSS); without levelling the image-to-map map is not a similarity.
- **Flatness.** Height above ground at cruise (constant altitude above take-off): 78 m median, 50-88 m. The ground
  rises by about 35 m to the south-east. Inside one image the relief is small, but the planned 80 m does not give
  the scale to 10% everywhere: case (b) uses the measured height above ground (the LiDAR range plays a downward
  laser rangefinder) with a prior of 10%.
- **Relief displacement.** With 80 x 70 deg field of view at 80 m, a point h above the ground at distance r from
  the nadir point appears r h / H further out: a 6 m roof at 60 m from the nadir point moves 4.5 m. The satellite
  shows roofs shifted by its own lean. Two passes of opposite heading over the same roof therefore disagree by up to
  9 m (see the drone-to-drone repeatability in section 4).
- Ground sampling distance: 5.5 cm at 80 m (native); queries are resampled to 0.25 m (segments) and 0.5 m
  (keypoints, the satellite resolution). One image covers about 135 m x 113 m (0.015 km2).

## 3. Satellite source and terms of use

Need: imagery at 0.3 to 1 m per pixel over the flight and up to 50 km around it, with terms that allow storing
it for offline processing. Candidates checked on 2026-11-20 (requests carried only the coordinates of this public
dataset):

| Source | Resolution here | Terms | Usable |
|---|---|---|---|
| Esri World Imagery (Vantor/Maxar, Earthstar) | 0.3-1.2 m (Vivid) | Esri Master License Agreement; item page: "This layer is not intended to be used to export tiles for offline"; export only through the "World Imagery (for Export)" layer inside ArcGIS apps with an account; Esri's terms summary forbids systematic harvesting of basemap tiles | no bulk download, no offline store |
| Google Maps / Map Tiles API | about 0.3-0.6 m | Google Maps Platform terms: no scraping, no bulk download, no storing outside the service; needs an API key | no |
| Bing Maps, Mapbox Satellite, Yandex | about 0.3-1 m | storing / bulk download of tiles forbidden; key needed | no |
| OpenAerialMap (CC BY 4.0) | drone maps | nothing within 50 km (only Yerevan city drone maps) | no cover |
| Maxar Open Data (CC BY-NC 4.0) | 0.3-0.5 m | events only; no Armenia event | no cover |
| Satellogic EarthView (CC BY 4.0) | 1 m | scattered 384 m patches, 12.9 TB, gated; no contiguous cover known | not useful |
| Copernicus VHR mosaics | 2-4 m | EEA countries only | no cover |
| Armenian national geoportal (Cadastre Committee) | orthophoto, unknown | viewing free; download terms not published | unclear, not used |
| Sentinel-2 (Copernicus, open) | 10 m | open | too coarse (one image = 13 x 11 pixels) |
| **Microsoft Global ML Building Footprints** | polygons detected in satellite imagery | **ODbL; bulk download offered by the provider** | **yes, 50 km and more** |

Result: no image source at 0.3-1 m allows a stored map of 50 km (nor of the flight area). This was reported to the
lead at 12:24 (question for the user: which source does the student use, under which terms?). Until an answer the
map is built from the building footprints: objects that Microsoft detected in satellite imagery (Bing / Maxar,
2014-2024), as polygons with no image. 67 MB for the 15 files that touch the 50 km box
(`data/datasets/mars_lvig/buildings_ms/`), 548,389 buildings within +-60 km, 481,082 within +-50 km.
The satellite-image code path is ready (`aerial/satellite.py`, `aerial/satmap.py`, `scripts/aerial/roma_oracle.py`)
and runs once a source is cleared.

**Update (2026-11-20 afternoon, part 2):** the user's student supplied the tiles he uses (Google imagery, faint
watermark), unpacked by the lead under `data/datasets/mars_lvig/AMtown01/maps/student_tiles/` (zoom 19: 374 tiles,
0.229 m per pixel; zoom 20: 1,496 tiles, 0.114 m per pixel; the same box of 1.29 km x 0.99 km, the flight area only).
They are used on this machine only; no tile was downloaded from any provider and no tile or crop was sent to an outside
service; figures with tiles stay under `data/work/demos/aerial/`. A 50 km satellite map still needs tiles of the
surroundings from a source the user clears (section 13).

## 4. Landmarks before hashing

Drone side (`scripts/aerial/drone_frontend.py`, every 25th image = every 2.5 s of the cruise, 498 images): the
levelled image at 0.25 m per pixel goes through SAM ViT-B automatic masks (`facebook/sam-vit-base`, Apache-2.0;
transformers pipeline, 32 x 32 points); per mask: centroid, area, rectangularity, solidity, elongation, colour,
excess green, the share on the image border and the outline vertices (Douglas-Peucker, 0.75 m). The same image at
0.5 m per pixel goes through SuperPoint, ALIKED and DISK (`lightglue` package; weights: SuperPoint Magic Leap
non-commercial, ALIKED BSD-3, DISK as published by kornia). CLIP ViT-B-16 (LAION-2B, open_clip) gives a zero-shot
class per segment (`scripts/aerial/clip_segments.py`). Descriptors are never used for the lookup.

Map side: building footprint centroids (`msb`) or footprint vertices merged within 1.5 m (`msbc`).

Measurements (`scripts/aerial/diag.py`, tune part, per query in `data/work/demos/aerial/diag/*.csv`): found-again
share at the true pose within r, chance level (`core/diagnose.chance_level`, 100 random turns and placements on map
landmarks), pose-search bound (headings every 5 deg, translations binned at r over the 1 km map, true scale; the
truth must beat every pose more than 10 m or 10 deg away).

### 4.1 Drone landmarks against the building map (tune part, 204 images, map 1 km2, r = 3 m)

| Candidate (variant) | landmarks per image | found again | chance (mean / max) | pose-search bound | verdict |
|---|---|---|---|---|---|
| roof centroids, shape rule (`seg_roof30`) | 15 | 0.26 | 0.02 / 0.17 | 69 / 204 (34%) | kept (strips) |
| large roof centroids (`seg_roof60`) | 10 | 0.33 | 0.02 / 0.21 | 63 / 204 | too few per image |
| all roof-like parts (`seg_roof`) | 38 | 0.15 | 0.02 / 0.11 | 75 / 204 | roof parts, not roofs |
| all segments >= 30 m2 (`seg_big`) | 65 | 0.08 | 0.02 / 0.08 | 42 / 204 | dropped: clutter |
| roof corners vs footprint vertices (`cor_roof30`) | 71 | 0.40 | 0.11 / 0.28 | **165 / 204 (81%)** | kept |
| roof corners, CLIP roof class (`cor_roofc`) | 112 | 0.37 | 0.11 / 0.27 | **182 / 204 (89%)** | kept (single images, row A) |
| tree crowns vs footprint centroids (`seg_tree`, control) | 80 | 0.005 | 0.02 | 0 / 204 | control: below chance, as it must be |

Roof detections lie on a footprint in 62% (`seg_roof30`) and 66% of the footprints in view get one; the CLIP roof
class does not raise this precision (60%) but raises the recall to 79% (`seg_roofc`). Centroid noise after the
truth offsets: 2.4 m median; it does not grow with the distance from the nadir point, so it is segmentation
against footprint shape more than relief.

### 4.2 Drone-to-drone repeatability (an upper bound for any satellite map)

Without satellite images, the same detectors were run on two drone images of the same ground from different
passes (150 tune pairs, nadir points less than 80 m apart, mostly neighbouring or opposite flight lines,
minutes apart), both placed with the truth (`scripts/aerial/repeat_drone.py`, r = 3 m):

| Detector | landmarks in the common part | found again | chance |
|---|---|---|---|
| SuperPoint at 0.5 m | 18 | 0.25 | 0.07 |
| ALIKED at 0.5 m | 22 | 0.15 | 0.07 |
| DISK at 0.5 m | 22 | 0.19 | 0.09 |
| roof centroids | 9 | 0.36 | 0.03 |
| tree crowns (SAM, green) | 40 | 0.48 | 0.10 |
| roof corners (CLIP roof) | 54 | 0.51 | 0.15 |

Learned keypoints at the satellite resolution repeat worst even between two drone images of the same day and
camera; objects repeat best. Against a satellite image (other sensor, season, lean) the shares can only drop. This
is the first measured answer to the user's question about the landmark kind: objects (tree crowns, roofs, roof
corners) rather than keypoints. RoMa v2 (installed, `data/work/envs/romav2`, 0.8 s per pair at 640 px) could not be
run as the oracle at the true place without satellite images.

## 5. Place recognition with the shared engine

Setup (`scripts/aerial/run.py`, one CSV per run under `data/work/demos/aerial/results/<run id>.csv`, one row per
query; `scripts/aerial/summary.py` recomputes the table from these files):

- Engine: `core/engine.py` unchanged, 2D (`dim = 2`, astrometry quad of `tuplehash`), normalised descriptor with
  scale votes (similarity), decision without a line (`decision = "nfa"`, local term on). No engine code was
  changed; only values in `configs/aerial/*.toml`. The engine is the PyTorch one of all 2D demos.
- Heading unknown always. Scale (a) unknown: the query (metres at 80 m) is multiplied by a random log-uniform factor
  in [0.5, 2] per query, no prior (`e2d_unknown_d.toml`); (b) known to about 10%: query in metres from the height
  above ground measured on board (the LiDAR range plays a downward laser rangefinder), prior 0.1 with the scale
  gate at 2 sigma (`e2d_known_d.toml`).
- Queries: one every 2.5 s of the cruise (every 25th image): 204 tune, 204 report (report part fixed before the
  first run, see the split above). (i) one image; (ii) a strip of 7 images (15 s, about 60 m of flight) joined by
  the image-to-image motion (SIFT similarities between consecutive levelled images, chained to the middle image;
  repeated detections merged within 3 m).
- Found = answer within 10 m and 5 deg of the true nadir point and heading (also 5 m and 25 m); wrong place =
  answered more than 50 m away; near = answered, neither. Not-in-map test: the same queries against the 5 km map
  with every map landmark within 150 m of the flight removed.
- Values chosen on the tune part only (sweeps `aerial-tune-e2d_*`, configs in `configs/aerial/sweep/`): take 8
  nearest, lookup radius 4 m, count radius 3 m, vote cell 5 m and 20 deg, 24 groups, ratio rule 1.5 (ratio 3 refused
  every tune query), eps 0.001 (eps 0.01 answered 3 of 204 not-in-map tune queries at log10 NFA -2.0 to -2.5).

### 5.1 Results (A: single images, roof corners against footprint vertices; B: strips of 7 images, roof centroids against footprint centroids)

Counts per run from `results/aerial-<part>-<row>.csv`; "first" = the best group of the engine is within 10 m and
5 deg of the truth (answered or not). Engine time = median per query, under load (other agents ran), PyTorch
engine; map MB/km2 = tuples, descriptors and landmarks of the PyTorch engine.

| Part | Row | Map | Queries | Landmarks | Found 10 m (5 m / 25 m) | Near | Wrong place | Refused | First | Engine ms | Map MB/km2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tune | A known scale | 1 km2 (1,913 vertices) | 204 | 112 | 18 (18 / 18) | 0 | 0 | 186 | 43 | 28 | 2.64 |
| tune | A known scale | 5 x 5 km | 204 | 112 | 8 (8 / 8) | 0 | 0 | 196 | 25 | 26 | 0.34 |
| tune | A known scale | 25 x 25 km | 204 | 112 | 2 (2 / 2) | 0 | 0 | 202 | 5 | 31 | 0.15 |
| tune | A unknown scale | 1 km2 | 204 | 112 | 12 (12 / 12) | 0 | 0 | 192 | 24 | 28 | 2.67 |
| tune | A not in map | 5 x 5 km without the flight | 204 | 112 | - | - | 0 | 204 | - | 28 | 0.23 |
| tune | B known scale | 1 km2 (382 buildings) | 204 | 38 | 15 (15 / 15) | 0 | 0 | 189 | 40 | 18 | 0.51 |
| tune | B known scale | 5 x 5 km | 204 | 38 | 8 (8 / 8) | 0 | 0 | 196 | 26 | 19 | 0.07 |
| tune | B known scale | 100 x 100 km (461,866 buildings) | 204 | 38 | 0 | 0 | 0 | 204 | 0 | 25 | 0.06 |
| tune | B unknown scale | 1 km2 | 204 | 38 | 9 (9 / 9) | 0 | 0 | 195 | 35 | 19 | 0.58 |
| tune | B not in map | 5 x 5 km without the flight | 204 | 38 | - | - | 0 | 204 | - | 19 | 0.05 |
| **report** | A known scale | 1 km2 | 203 | 42 | **4** (4 / 4) | 0 | **0** | 199 | 19 | 23 | 2.64 |
| **report** | A known scale | 5 x 5 km | 203 | 42 | **3** (3 / 3) | 0 | **0** | 200 | 11 | 23 | 0.34 |
| **report** | A known scale | 25 x 25 km | 203 | 42 | **1** (1 / 1) | 0 | **0** | 202 | 2 | 28 | 0.15 |
| **report** | A unknown scale | 1 km2 | 203 | 42 | **2** (2 / 2) | 0 | **0** | 201 | 13 | 26 | 2.67 |
| **report** | A not in map | 5 x 5 km without the flight | 203 | 42 | - | - | **0** | 203 | - | 23 | 0.23 |
| **report** | B known scale | 1 km2 | 203 | 31 | **4** (4 / 4) | 0 | **0** | 199 | 19 | 17 | 0.51 |
| **report** | B known scale | 5 x 5 km | 203 | 31 | **2** (2 / 2) | 0 | **0** | 201 | 16 | 19 | 0.07 |
| **report** | B known scale | 100 x 100 km | 203 | 31 | **0** | 0 | **0** | 203 | 0 | 24 | 0.06 |
| **report** | B unknown scale | 1 km2 | 203 | 31 | **2** (2 / 2) | 0 | **0** | 201 | 12 | 17 | 0.58 |
| **report** | B not in map | 5 x 5 km without the flight | 203 | 31 | - | - | **1** | 202 | - | 17 | 0.05 |

Reading:

- Every found answer (90 over all rows) is 0.2-2.3 m and 0.0-2.4 deg from the truth; found at 5 m = found at 10 m = found at 25 m:
  there are no near answers. Wrong places: 0 among all in-map queries of both parts; 1 of 203 not-in-map report
  queries (strip of frame 3116, 1,573 m away, count 10 against 6, log10 NFA -3.1).
- **The report part has far fewer buildings**: footprint buildings per image median 3 (39 images with none, 112
  with fewer than 5) against 8 on the tune part (16 with fewer than 5); the south-east of the report part is a bare
  hillside (`buildings_per_frame.csv`). Even among images with 10 or more buildings the report part finds less
  (A: 3 of 42 against 13 of 84 on tune; B: 2 of 42 against 15 of 84), so the tune values transfer only in part.
- The engine proposes the right pose (true group first in 19-43 of about 200 at 1 km2) but refuses most of them:
  found answers count 9-17 matches against 6-10 for the best group elsewhere (strips, B) and 29-69 against 13-43
  (corners, A); the right groups that were refused had a median count of 10 against 7 (B) and 37.5 against 25 (A).
  The ratio rule at 1.5 and eps 0.001 keep the answers clean and cost most of the found.
- **Map size**: the right group falls from first place quickly as the map grows: corners 43 (1 km2), 25 (25 km2),
  5 (625 km2) of 204 tune queries; centroid strips 40, 26, 0 (10,000 km2). Building corners and centroids are too
  regular (rectangles in rows along streets) to tell one town from the next without more landmarks per query.
- The pose-search bound of the corners (182 of 204 tune queries) is far above what the engine finds (43 first):
  a quad needs four found-again corners in matching neighbourhoods (0.4^4 of the quads), while the bound counts
  single points. The votes show it: in the debug files the median query has 18 candidate poses within 5 m and
  10 deg of the truth among 89,000.
- Unknown scale (factor 0.5-2) costs about a third of the found answers (A 18 to 12, B 15 to 9 on tune).
- Time: drone front-end 3.2 s per image under load (SAM ViT-B on 0.25 m images, three keypoint nets, SIFT for the
  motion; 498 images in 1,610 s); engine 17-31 ms per query (PyTorch, under load). Map build of the 100 km box:
  466 s for 9.6 million tuples (once, then loaded from `maps/msb_h50000_*.npz`, 621 MB).
- Map memory (PyTorch engine arrays; the compact kernel layout of the Boreas work would be smaller): 0.06 MB/km2
  for the building centroids of the 100 km box, 0.15 MB/km2 for the footprint vertices of the 25 km box; the cost
  per query does not grow with the map (candidate cap 400,000), the map cost grows with the number of buildings.

## 6. Figures (`data/work/demos/aerial/fig/`)

| File | Shows |
|---|---|
| `track.png` | flight track over the building footprints, the split line and the margin, scale bar, north |
| `truth_overlay_{2500,5000,7500,7716,9000,11200}.png` | footprints drawn into the levelled drone image with the truth (truth check); 11200 is the bare hillside |
| `landmarks_2516.png`, `landmarks_4241.png` | what the front-end detects (corners, roof centroids) against the map at the true pose; found again filled |
| `found_again.png` | found-again share, chance level and pose-search bound per candidate (tune part) |
| `query_aerial-report-A-known-25km_4241.png` | found query: one image, map 25 x 25 km, matched pairs |
| `query_aerial-report-B-known-1km_4741.png` | found query: a strip of 7 images, matched pairs |
| `track_A-known-1km.png`, `track_B-known-1km.png` | every query of both parts on the map: found / near / wrong / refused |
| `query_aerial-report-A-known-1km_7716.png` | failure: best group 432 m away, refused |
| `query_aerial-report-A-known-1km_7516.png` | failure: right group (0.3 m) refused by the ratio rule |

## 7. What the LiDAR could add (not part of this task)

- **True orthophoto of the query.** At 80 m with an 80 x 70 deg field of view, a 6 m roof at the image edge is
  displaced by up to 5 m outward (relief displacement); the satellite shows the same roof shifted by its own,
  different lean. The Livox Avia gives the surface heights under the drone, so the drone image can be
  orthorectified onto the ground (or onto the roofs) before detection; centroids then agree to the
  satellite's own lean only.
- **Height above ground per image** (used here as a stand-in for a downward rangefinder): the ground under
  AMtown rises by about 35 m to the south-east, so the planned altitude does not give the scale.
- **Object kinds without appearance**: height and shape of each object (roof, tree crown, wall) from the
  points, a kind that does not depend on light or season (engine option `kind_match`).
- **3D landmarks for a 3D map**: with a digital surface model of the map area the same objects could be matched
  as 3D points (the 3D path of the engine) or with the known vertical (triples).
- **Ground-only landmarks**: points of the ground (road crossings, field corners) are where the two views agree
  exactly; the LiDAR separates ground from objects.

## 8. Commands

Everything from the bag (read only) to the figures: `bash scripts/aerial/run_all.sh` (index, frame table, mount,
drone front-end on the GPU, truth overlays, then `scripts/aerial/experiments.sh`: CLIP classes, truth offsets,
diagnosis, repeatability, the frozen engine runs of both parts, figures). The split
(`configs/aerial/split.toml`) is never rewritten. Single steps:

    export WORK_ROOT=/home/leonard/git/ellipse-recog/data/work
    scripts/tools/mem_run.sh 4 env -u PYTHONPATH uv run python scripts/aerial/bag_index.py
    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/frames.py
    /home/leonard/git/ellipse-recog/scripts/tools/gpu_lock.sh shared scripts/tools/mem_run.sh 8 \
        env -u PYTHONPATH HF_HUB_OFFLINE=1 uv run python scripts/aerial/drone_frontend.py
    PART=tune bash scripts/aerial/runs_final.sh ; PART=report bash scripts/aerial/runs_final.sh
    env -u PYTHONPATH uv run python scripts/aerial/summary.py 'aerial-report-*'

Satellite path, once a source is cleared (not run): put the tiles under
`data/datasets/mars_lvig/satellite/<source>/<z>/<x>/<y>.jpg` (or call `aerial.satellite.fetch` with an allowed
source), set `AERIAL_SAT_SOURCE` / `AERIAL_SAT_ZOOM`, then `--map sat_<variant>` in `diag.py` / `run.py` (map
landmarks detected per 500 m chunk by `aerial/satmap.py`), and the RoMa oracle:
`scripts/aerial/roma_oracle.py prepare`, `scripts/aerial/roma_pairs.py` in `data/work/envs/romav2`,
`roma_oracle.py analyse`.

## 9. Open points and decisions for the user

(First part; the answers of part 2 are in sections 10-14.)

- Satellite source: answered in part 2 (the student's tiles, flight area only; section 3).
- The building map is a weak map for this flight: the report part is mostly fields and hillside (median 3 buildings
  per image). Tree crowns did not carry over to the satellite image (section 11).
- The engine found far less than the pose-search bound of the corners: the 2D quad needs four found-again points.
  The user approved 2D triples as an engine option (part 2, section 12).

# Part 2 (2026-11-20 afternoon): the satellite tiles of the user's student, and triples

## 10. Satellite map and georeference check (A)

- **Mosaic.** The tiles are read into the local ENU frame north up (`aerial/satellite.py`: `student_cache`, `raster`;
  `scripts/aerial/sat_mosaic.py`). Usable box: east -358 to 929 m, north -260 to 730 m, **1.27 km2**.
- **Zoom.** Zoom 20 holds real detail beyond zoom 19: on 120 m windows at 0.114 m per pixel the high-frequency
  energy (variance of the Laplacian) of zoom 20 is 1.8 times that of zoom 19 resampled; both zooms have the same
  georeference (phase correlation 0.00 m). Choice: **zoom 20 resampled to 0.25 m per pixel**, the resolution of the
  drone segment images (keypoints at 0.5 m), so that the same detector sees the same scale on both sides.
- **Georeference** (`scripts/aerial/roma_oracle.py prepare | analyse --save-shift`, tune part only): RoMa v2 between
  the drone image (levelled, true height, turned north up with the true heading: an oracle) and the tile crop at the
  true place, 160 m boxes at 0.25 m, 68 tune images. 715 confident matches per pair (certainty >= 0.9), 78% of them
  within 3 m of the truth. Per image, the median offset of the confident matches: **(-1.34, -0.62) m east-north**
  (satellite minus truth), spread of the per-image offsets around it 0.57 m (median), 1.34 m (90th percentile); the
  same in every flight direction (east -1.1 to -1.7 m). One constant shift, so it is applied to the satellite map
  landmarks as a calibration of the evaluation (`demos/aerial/sat/sat_shift.json`); it never reaches a method. The
  truth is the one of part 1 (RTK, attitude, mount, the tune-part offsets of section 2).

## 11. Landmarks from the satellite image (B)

The satellite front-end (`scripts/aerial/sat_frontend.py`) runs the drone detectors unchanged on 99 chunks of 160 m
(120 m core, 20 m overlap) of the mosaic: SAM ViT-B segments with outline vertices, CLIP classes, SuperPoint / ALIKED
/ DISK at 0.5 m. Each map point comes from the core of one chunk. Build time 93 s for the 1.27 km2 (under load).
Found again drone to satellite at the true pose within 3 m, tune part (204 images; `diag/sat_*_tune_r3_h650.csv`):

| Landmark (same detector both sides) | per image | map per km2 | found again | chance (mean / max) | pose-search bound |
|---|---|---|---|---|---|
| roof centroids (`seg_roof30`) | 15 | 669 | **0.37** | 0.035 / 0.21 | 107 / 204 (strips of 7: 156 / 204) |
| roof corners, CLIP roof class (`cor_roofc`) | 112 | 1,652 | 0.27 | 0.10 / 0.26 | 129 / 204 |
| SuperPoint at 0.5 m | 34 | 2,929 | 0.28 | 0.09 / 0.26 | 80 / 204 |
| ALIKED at 0.5 m | 40 | 3,570 | 0.16 | 0.11 / 0.26 | - |
| DISK at 0.5 m | 36 | 3,734 | 0.18 | 0.14 / 0.34 | - |
| all segments | 156 | 3,126 | 0.25 | 0.11 / 0.22 | - |
| corners of all non-green segments (`cor_ground`) | 184 | 11,217 | 0.65 | 0.32 / 0.56 | - |
| tree crowns (SAM, green) | 80 | 286 | 0.03 | 0.02 / 0.09 | - (dropped) |
| tree crowns (SAM, CLIP tree class) | 59 | 106 | 0.006 | 0.008 | - (dropped) |

- **Roof centroids** are the landmark kept for the engine: the best share against chance (10 times), and the engine
  puts the true group first more often with them than with corners or keypoints (tune: 46-57 of 204 single images
  against 26-42 for corners and 7-17 for SuperPoint, section 12).
- **Tree crowns do not carry over:** SAM splits the drone's 5.5 cm image into single crowns (60-80 per image) but
  the satellite canopy into few large blobs (286 tree segments per km2 in the map against about 5,000 per km2 seen
  from the drone). A crown detector that works at the satellite resolution would be needed (not done).
- **RoMa v2 as the oracle** (`roma_oracle.py structure`, 64 tune images, 42,277 confident correct matches): they lie
  on roofs 35%, on trees 16%, on the ground 50% (roads, walls, field edges; by the drone segment that holds the
  point). Within 3 m of a confident match lie 55% of the drone roof centroids, 50% of the roof corners, 47%
  (SuperPoint) to 53% (DISK) of the keypoints and 23-25% of the tree crowns. So the structure that survives the
  change of view is roofs and ground lines; the ground lines are not point landmarks yet (corners of ground segments
  repeat at 0.65 but against a chance of 0.32: too dense).
- **The two map sources** (satellite roofs and Microsoft footprints, inside the tile box; `scripts/aerial/source_agreement.py`):
  21% of the 853 satellite roof centroids have a footprint centroid within 3 m (30% within 5 m), 41% of the 445
  footprints have a satellite roof within 3 m; 46% of the satellite roof centroids lie on a footprint polygon (2 m).
  Footprint vertices against satellite roof corners: 45% / 37% within 3 m. They are different landmark sets of the
  same buildings.
