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

## 5. Place recognition with the shared engine

## 6. Figures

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
